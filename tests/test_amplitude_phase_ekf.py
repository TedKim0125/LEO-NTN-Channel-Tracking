"""Regression tests for the symbol-by-symbol EKF and unified benchmark reporting."""

import numpy as np
import pytest
import torch

from leo_channel_tracking.doppler_aided import Paper2Config, Stage1Result, amplitude_phase_ekf
from leo_channel_tracking.doppler_aided import exp_kalman_hypothesis as experiment


def _link():
    cfg = Paper2Config(num_pilots=5, frame_length=13)
    xi = torch.tensor(
        [complex(i, j) for i in (-3, -1, 1, 3) for j in (-3, -1, 1, 3)],
        dtype=torch.complex128,
    ) / np.sqrt(10)
    t = torch.arange(1, 14, dtype=torch.float64)
    phase = 2 * np.pi * 12_000 * cfg.ofdm_symbol_duration_s * t
    h = torch.exp(1j * phase)[None, :]
    stage = Stage1Result(h[:, :5], torch.tensor([12_000.0]), torch.ones(1, dtype=h.dtype), h)
    y = h * torch.exp(0.014j * (t - 3))[None, :] * xi[11]
    inputs = (
        stage,
        torch.tensor([0.03], dtype=torch.float64),
        xi,
        cfg,
        torch.ones(1),
        torch.tensor(36.6815, dtype=torch.float64),
    )
    return y, inputs


@pytest.mark.parametrize("rho_a,rho_omega", [(1.0, 1.0), (0.0, 0.0), (0.7, 0.98)])
def test_ekf_matches_dense_real_recursion(rho_a, rho_omega):
    """Verify symbol-by-symbol EKF matches dense 4x4 real state-space recursion."""
    y, args = _link()
    result = amplitude_phase_ekf(y, *args, rho_a=rho_a, rho_omega=rho_omega)
    stage, r, xi, cfg, _, power = args
    r, xi, T = r.item(), xi.numpy(), cfg.ofdm_symbol_duration_s
    rotation = stage.h_pred_all[0].numpy()
    data = (y.numpy()[0] * rotation.conj())[5:]
    q_ut = (2 * np.pi * T) ** 2 * power.item()
    v = q_ut / 2
    w = 6 * r / (5 * 24) + q_ut / 2
    x = np.array([1.0, 0.0, 0.0, 0.0])
    P = np.diag([r / 10, v, r / 10, w])
    Q = np.diag([0.0, (1 - rho_a**2) * v, 0.0, (1 - rho_omega**2) * w])
    for idx in range(len(data)):
        D = 3.0 if idx == 0 else 1.0  # (S + 1) / 2 = (5 + 1) / 2 = 3.0 on first data symbol
        F = np.array([[1, D, 0, 0], [0, rho_a, 0, 0], [0, 0, 1, D], [0, 0, 0, rho_omega]])
        P = F @ P @ F.T + Q
        x = F @ x
        g = x[0] * np.exp(1j * x[2])
        yy = data[idx]
        xe = yy * g.conjugate() / (abs(g) ** 2 + r)
        d = xi[np.abs(xe - xi).argmin()]
        assert result.syms_hat.numpy()[0, idx] == d
        E = abs(d) ** 2
        z = (d.conjugate() * yy) / E * np.exp(-1j * x[2])
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, x[0], 0.0]])
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.eye(2) * r / (2 * E))
        x += K @ np.array([z.real - x[0], z.imag])
        P = (np.eye(4) - K @ H) @ P
        expected = rotation[5 + idx] * x[0] * np.exp(1j * x[2])
        np.testing.assert_allclose(result.h_hat_all.numpy()[0, 5 + idx], expected, atol=1e-12, rtol=0)
    assert result.nu_hat_hz.item() == pytest.approx(12_000 + x[3] / (2 * np.pi * T))


def test_ekf_future_payload_cannot_change_earlier_decisions():
    y, args = _link()
    base = amplitude_phase_ekf(y, *args)
    changed = y.clone()
    changed[:, 8:] *= -1j
    other = amplitude_phase_ekf(changed, *args)
    assert torch.equal(other.h_hat_all[:, :8], base.h_hat_all[:, :8])
    assert torch.equal(other.syms_hat[:, :3], base.syms_hat[:, :3])
    assert not torch.equal(other.syms_hat[:, 3:], base.syms_hat[:, 3:])
    assert base.nu_hat_hz.item() > 12_000
    with pytest.raises(ValueError):
        amplitude_phase_ekf(y, *args, rho_omega=1.1)


def test_paired_ekf_reports(tmp_path, monkeypatch):
    cfg = Paper2Config(channel_backend="paper2_analytic", snr_db_list=(5.0,))
    monkeypatch.setattr(experiment, "plot_hypothesis_figures", lambda *a, **kw: None)
    result = experiment.run_hypothesis_ablation(cfg, "cpu", 2, 2, 45, tmp_path)
    rows = list(experiment._comparison_rows(result, cfg, 20))
    assert len(rows) == 10
    methods = [row["method"] for row in rows]
    assert methods == [
        "PB-MMSE",
        "PB-Kalman",
        "DD-MMSE",
        "Soft-EM · 1 iter",
        "Soft-EM · 3 iters",
        "Soft-EM · 5 iters",
        "Soft-EM · 10 iters",
        "DD-Kalman",
        "GA-Kalman",
        "EKF",
    ]
    assert not any(tag in m for m in methods for tag in ("SB-Kalman", "BB-Kalman", "B="))
    for row in rows:
        assert row["ber"] == pytest.approx(row["bit_errors"] / 6000)
        assert row["ser"] == pytest.approx(row["symbol_errors"] / 1500)
    summary_text = (tmp_path / "kalman_hypothesis_summary.csv").read_text()
    tracking_text = (tmp_path / "tracking_comparison.csv").read_text()
    assert "nmse_ekf" in summary_text and "nmse_pb_kalman" in summary_text and "nmse_dd_kalman" in summary_text
    assert "EKF" in tracking_text and "SB-Kalman" not in tracking_text and "BB-Kalman" not in tracking_text
    assert result["sym5db_ekf"].shape == (90,)
    assert np.isfinite(result["nmse_ekf"]).all()
