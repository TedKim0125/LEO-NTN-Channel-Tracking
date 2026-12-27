"""Verify native observations, indexing, causal feedback and the 7-method paired sweep."""
import torch

from leo_channel_tracking.doppler_aided import estimators, exp_transition
from leo_channel_tracking.doppler_aided.config import Paper2Config
from leo_channel_tracking.doppler_aided.exp_kalman_hypothesis import run_group2_comp_y_kalman


def test_transition_uses_raw_y_and_prior(monkeypatch):
    S, L, T = 15, 26, Paper2Config().ofdm_symbol_duration_s
    xi = torch.tensor(
        [complex(i, j) for i in (-3, -1, 1, 3) for j in (-3, -1, 1, 3)],
        dtype=torch.complex128,
    ) / (10 ** 0.5)
    nu = torch.tensor([-13_400.0, 0.0, 22_000.0], dtype=torch.float64)
    alpha = torch.tensor([1.2j, 1.0 - 0.3j, -0.6 + 0.8j], dtype=torch.complex128)
    A = torch.exp(2j * torch.pi * nu * T)
    t = torch.arange(1, L + 1, dtype=torch.float64)
    h = alpha[:, None] * A[:, None] ** t
    stage = estimators.Stage1Result(h[:, :S], nu, alpha, h)
    y = h * xi[torch.arange(L) % len(xi)] * torch.exp(0.012j * (t - 8))
    xp, r = torch.ones_like(h[:, :S]), torch.full_like(nu, 0.03)
    old, decisions = run_group2_comp_y_kalman(
        y, xp, None, None, stage, r, xi, T, "closed_loop", return_symbols=True,
    )
    calls = []
    original_step = estimators.kalman_step

    def observe(prev, P, received, H, transition, Q, R):
        calls.append((received.flatten(), transition.flatten(), H.flatten(), Q.flatten()))
        return original_step(prev, P, received, H, transition, Q, R)

    monkeypatch.setattr(estimators, "kalman_step", observe)

    def track(received):
        return estimators.kalman_beamspace_tracker(
            received, xp, None, stage, r, xi, T, mode="dd_kalman", doppler_aided_a=True, record_prior=True,
        )

    new = track(y)
    assert len(calls) == L - S
    for i, (received, transition, H, Q) in enumerate(calls):
        assert torch.equal(received, y[:, S + i])
        torch.testing.assert_close(transition, A)
        assert torch.equal(H, new.syms_hat[:, i])
        torch.testing.assert_close(Q.real, (64 if i == 0 else 1) * estimators.legacy_q_step(r, S, T))
    torch.testing.assert_close(new.h_prior_data[:, 0], alpha * A ** 16, atol=1e-12, rtol=0)
    torch.testing.assert_close(new.h_prior_data[:, 1:], A[:, None] * new.h_hat_all[:, S:-1])
    torch.testing.assert_close(new.h_hat_all, old, atol=1e-12, rtol=0)
    assert torch.equal(new.syms_hat, decisions)

    change = y.clone()
    change[:, S + 3:] *= -1j
    other = track(change)
    assert torch.equal(new.h_prior_data[:, :4], other.h_prior_data[:, :4])
    assert torch.equal(new.syms_hat[:, :3], other.syms_hat[:, :3])
    assert not torch.equal(new.syms_hat[:, 3:], other.syms_hat[:, 3:])


def test_paired_transition_partial_batch(tmp_path):
    cfg = Paper2Config(channel_backend="paper2_analytic", snr_db_list=(5.0, 10.0))
    data, checks = exp_transition.simulate(cfg, "cpu", 3, 2, 42)
    rows = exp_transition.save(data, checks, tmp_path)
    exp_transition.plot(rows, tmp_path)
    assert (tmp_path / "comparison.png").exists()
    assert [r["method"] for r in rows[:8]] == [*exp_transition.METHODS, "Perfect CSI"]
    assert checks[0]["compared_symbols"] == 2250
    assert checks[0]["mismatch_symbols"] == 0
    assert checks[0]["max_posterior_abs_diff"] < 1e-10
    for row in rows:
        assert row["bits"] == 9000
        assert row["ber"] == row["bit_errors"] / row["bits"]
        assert 0.0 < row["ber_analytic"] <= row["ser_analytic"] <= 1.0
        if row["method"] == "Perfect CSI":
            assert row["frame_nmse"] is None
        elif row["method"] in ("DD-MMSE", "Soft-EM (10)"):
            assert row["data_prior_nmse"] is None
        else:
            assert row["data_prior_nmse"] is not None
