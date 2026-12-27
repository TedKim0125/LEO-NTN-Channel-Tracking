"""Regression and measurement checks for the paired BB-Kalman Q experiment."""

import math

import numpy as np
import pytest
import torch

from leo_channel_tracking.doppler_aided import estimators
from leo_channel_tracking.doppler_aided.config import Paper2Config
from leo_channel_tracking.doppler_aided.exp_kalman_hypothesis import run_group2_comp_y_bb_kalman
from leo_channel_tracking.doppler_aided.exp_process_noise import (
    simulate,
    summarize,
    ut_differential_power,
)
from leo_channel_tracking.doppler_aided.openntn_channel import OpenNTNPaper2Channel
from leo_channel_tracking.doppler_aided.residual_doppler import _drift_powers


def test_process_noise_statistics():
    cfg = Paper2Config()
    ch = OpenNTNPaper2Channel(cfg)
    powers = ch.cdl.mean_powers.clone()
    elevation = torch.tensor([30., 60.])
    power = ut_differential_power(ch, elevation)
    assert power.item() == pytest.approx(36.6815, rel=1e-5)
    torch.testing.assert_close(powers, ch.cdl.mean_powers)
    cfg.max_ut_speed_kmh /= 2
    torch.testing.assert_close(ut_differential_power(ch, elevation), power / 4)
    cfg.max_ut_speed_kmh = 0
    assert ut_differential_power(ch, elevation).item() == 0
    s2 = torch.tensor([.01, .01], dtype=torch.float64)
    beta = torch.tensor([0., 2.], dtype=torch.float64)
    q_ls, q_ut = _drift_powers(s2, beta, power, cfg)
    expected = 6 * s2 / (15 * 224) + beta * (2 * math.pi * cfg.ofdm_symbol_duration_s)**2 * power
    torch.testing.assert_close(q_ls + q_ut, expected, atol=1e-14, rtol=1e-12)


def test_empirical_tracker_reproduces_exp2c_and_scales_new_q(monkeypatch):
    cfg = Paper2Config()
    ch = OpenNTNPaper2Channel(cfg, seed=19)
    batch = ch.sample_batch(2)
    y, s2 = ch.add_awgn_and_decouple(batch, snr_db=5)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    y, s2 = y.reshape(-1, L), s2.flatten()
    xp, xd = batch.x_pilots.reshape(-1, S), batch.x_data.reshape(-1, L-S)
    stage1 = estimators.Paper2Estimators(S, L, T, ch.xi_16qam).stage1_pb_mmse(y, xp, s2)
    h_old, x_old = run_group2_comp_y_bb_kalman(
        y, xp, xd, xd, stage1, s2, ch.xi_16qam, T, 3, "closed_loop", return_symbols=True,
    )

    def track(**kwargs):
        return estimators.kalman_beamspace_tracker(
            y, xp, None, stage1, s2, ch.xi_16qam, T, block_size=3,
            mode="dd_kalman", doppler_aided_a=True, **kwargs,
        )

    original = track()
    assert torch.equal(original.h_hat_all, h_old)
    assert torch.equal(original.syms_hat, x_old)
    q_used = []
    step = estimators.kalman_step

    def record_q(*args):
        q_used.append(args[5].real.flatten())
        return step(*args)

    monkeypatch.setattr(estimators, "kalman_step", record_q)
    q_step = torch.linspace(1e-5, 2e-5, len(s2), dtype=torch.float64)
    new = track(q_step=q_step)
    torch.testing.assert_close(q_used[0], q_step * 9**2)
    for q in q_used[1:]:
        torch.testing.assert_close(q, q_step * 3**2)
    assert torch.equal(new.syms_hat[:, :3], x_old[:, :3])
    assert not torch.equal(new.h_hat_all[:, S:], h_old[:, S:])
    with pytest.raises(ValueError, match="q_step"):
        track(q_var=s2, q_step=q_step)


def test_paired_metric_denominators_and_partial_batch():
    cfg = Paper2Config(channel_backend="paper2_analytic", snr_db_list=(0.,))
    data = simulate(cfg, "cpu", num_frames=3, batch_size=2, seed=7)
    assert data["errors"].shape == (1, 1, 2, 3, 3)
    assert data["models"].tolist() == ["empirical", "ekf"]
    assert data["blocks"].tolist() == [3]
    rows = summarize(data)
    assert len(rows) == 1
    row = rows[0]
    assert row["block_size"] == 3 and row["symbols"] == 2250 and row["bits"] == 9000
    for k, model in enumerate(("empirical", "ekf")):
        sse, bits, syms = data["errors"][0, 0, k].sum(axis=0)
        assert syms <= bits <= 4 * syms
        assert row[f"{model}_nmse"] == pytest.approx(sse / data["channel_energy"].sum())
        assert row[f"{model}_ber"] == pytest.approx(bits / 9000)
        assert row[f"{model}_ser"] == pytest.approx(syms / 2250)
        np.testing.assert_allclose(data["symbol_metrics"][0, k, :, 1:].mean(0), [bits / 9000, syms / 2250])
    assert not any("ls_ut" in k for k in row)
    assert row["delta_ekf_ber"] == pytest.approx(row["ekf_ber"] - row["empirical_ber"])
    # Prior feedback is identical for the first block for both trackers.
    np.testing.assert_array_equal(data["symbol_metrics"][0, 1, :3, 1:], data["symbol_metrics"][0, 0, :3, 1:])
