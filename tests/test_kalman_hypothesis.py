"""Unit tests for the controlled Kalman Doppler hypothesis & Exp-2C-CL vs. Soft-EM comparison."""

import time
import torch

from leo_channel_tracking.doppler_aided.config import Paper2Config
from leo_channel_tracking.doppler_aided.estimators import Paper2Estimators, compute_nmse
from leo_channel_tracking.doppler_aided.exp_kalman_hypothesis import (
    _compute_ser,
    _detect_pb_mmse_symbols,
    _hard_16qam_data,
    run_group1_raw_y_sb_kalman,
    run_group2_comp_y_bb_kalman,
)
from leo_channel_tracking.doppler_aided.openntn_channel import OpenNTNPaper2Channel


def test_kalman_doppler_hypothesis_group1_and_group2():
    """Verify Hypothesis 1 (A=I vs A=exp(j2pi*nu*T)) and Hypothesis 2 (y_comp + BB-Kalman)."""
    cfg = Paper2Config(channel_backend="openntn_cdl")
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, "cpu")

    batch = ch.sample_batch(batch_size=12)
    yt, s2 = ch.add_awgn_and_decouple(batch, snr_db=5.0)
    N = batch.h_true.shape[0] * batch.h_true.shape[1]
    h_ref = batch.h_true.reshape(N, cfg.frame_length)
    yf = yt.reshape(N, cfg.frame_length)
    xp = batch.x_pilots.reshape(N, cfg.num_pilots)
    xd = batch.x_data.reshape(N, cfg.num_data_symbols)
    s2f = s2.reshape(N)
    T_sd = cfg.ofdm_symbol_duration_s

    st1 = est.stage1_pb_mmse(yf, xp, s2f)
    xd_pb = _detect_pb_mmse_symbols(yf, st1, s2f, ch.xi_16qam, cfg.num_pilots)
    nmse_pb = compute_nmse(h_ref, st1.h_pred_all)

    # Group 1: Raw y, SB-Kalman (B=1)
    h_g1_eye_pb = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "pb_mmse", 2.0)
    h_g1_eye_ga = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 2.0)
    h_g1_rot_pb = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, True, "pb_mmse")
    h_g1_rot_ga = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, True, "perfect")

    # Group 2: Pre-compensated y, SB/BB-Kalman (A=I)
    h_g2_b1_pb = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 1, "pb_mmse")
    h_g2_b1_ga = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 1, "perfect")
    h_g2_b3_pb = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "pb_mmse")
    h_g2_b3_ga = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "perfect")
    h_g2_b3_cl = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "closed_loop")

    # 1. Exact unitary equivalence at B=1 between (Raw y, A=rot) and (Comp y, A=I)
    assert torch.allclose(h_g1_rot_pb, h_g2_b1_pb, atol=1e-5)
    assert torch.allclose(h_g1_rot_ga, h_g2_b1_ga, atol=1e-5)

    # 2. Hypothesis 1 ordering at 5 dB
    nmse_g1_eye_pb = compute_nmse(h_ref, h_g1_eye_pb)
    nmse_g1_eye_ga = compute_nmse(h_ref, h_g1_eye_ga)
    nmse_g1_rot_pb = compute_nmse(h_ref, h_g1_rot_pb)
    nmse_g1_rot_ga = compute_nmse(h_ref, h_g1_rot_ga)
    assert nmse_g1_rot_pb < nmse_pb < nmse_g1_eye_pb
    assert nmse_g1_rot_ga * 5.0 < nmse_g1_eye_ga

    # 3. Hypothesis 2 ordering at 5 dB
    nmse_g2_b3_pb = compute_nmse(h_ref, h_g2_b3_pb)
    nmse_g2_b3_ga = compute_nmse(h_ref, h_g2_b3_ga)
    nmse_g2_b3_cl = compute_nmse(h_ref, h_g2_b3_cl)
    assert nmse_g2_b3_pb < nmse_pb
    assert nmse_g2_b3_ga * 5.0 < nmse_g2_b3_pb
    assert nmse_g2_b3_cl * 5.0 < nmse_g2_b3_pb


def test_exp2c_closed_loop_vs_soft_em_nmse_ser_runtime():
    """Verify Exp-2C-CL (B=3) vs. Soft-EM (10 iters) NMSE, 16-QAM SER, and runtime."""
    cfg = Paper2Config(channel_backend="openntn_cdl")
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, "cpu")

    batch = ch.sample_batch(batch_size=20)
    N = batch.h_true.shape[0] * batch.h_true.shape[1]
    h_ref = batch.h_true.reshape(N, cfg.frame_length)
    xp = batch.x_pilots.reshape(N, cfg.num_pilots)
    xd = batch.x_data.reshape(N, cfg.num_data_symbols)
    T_sd = cfg.ofdm_symbol_duration_s

    # At 2.5 dB, causal closed-loop Exp-2C-CL (B=3) consistently beats 10-iter Soft-EM in both NMSE and SER
    yt25, s2_25 = ch.add_awgn_and_decouple(batch, snr_db=2.5)
    yf25, s2f25 = yt25.reshape(N, cfg.frame_length), s2_25.reshape(N)
    st1_25 = est.stage1_pb_mmse(yf25, xp, s2f25)
    xd_pb25 = _detect_pb_mmse_symbols(yf25, st1_25, s2f25, ch.xi_16qam, cfg.num_pilots)
    h_cl25, xd_cl25 = run_group2_comp_y_bb_kalman(
        yf25, xp, xd, xd_pb25, st1_25, s2f25, ch.xi_16qam, T_sd, 3, "closed_loop", return_symbols=True
    )
    res_em25 = est.stage2_em(yf25, xp, st1_25, s2f25, num_iters=10)
    xd_em25 = _hard_16qam_data(yf25[:, cfg.num_pilots :], res_em25.h_hat_all[:, cfg.num_pilots :], s2f25, ch.xi_16qam)
    assert xd_cl25.shape == xd.shape
    assert compute_nmse(h_ref, h_cl25) < compute_nmse(h_ref, res_em25.h_hat_all)
    assert _compute_ser(xd, xd_cl25) < _compute_ser(xd, xd_em25)

    # At 5.0 dB, verify < 0.005 NMSE, < 0.005 SER, and faster wall-clock runtime than 10-iter Soft-EM
    yt5, s2_5 = ch.add_awgn_and_decouple(batch, snr_db=5.0)
    yf5, s2f5 = yt5.reshape(N, cfg.frame_length), s2_5.reshape(N)
    st1_5 = est.stage1_pb_mmse(yf5, xp, s2f5)
    xd_pb5 = _detect_pb_mmse_symbols(yf5, st1_5, s2f5, ch.xi_16qam, cfg.num_pilots)

    # Warm-up before timing
    _ = run_group2_comp_y_bb_kalman(yf5, xp, xd, xd_pb5, st1_5, s2f5, ch.xi_16qam, T_sd, 3, "closed_loop")
    _ = est.stage2_em(yf5, xp, st1_5, s2f5, num_iters=10)

    t0 = time.perf_counter()
    for _ in range(4):
        h_cl5, xd_cl5 = run_group2_comp_y_bb_kalman(
            yf5, xp, xd, xd_pb5, st1_5, s2f5, ch.xi_16qam, T_sd, 3, "closed_loop", return_symbols=True
        )
    dt_cl3 = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(4):
        _ = est.stage2_em(yf5, xp, st1_5, s2f5, num_iters=10)
    dt_em10 = time.perf_counter() - t0

    assert compute_nmse(h_ref, h_cl5) < 0.005
    assert _compute_ser(xd, xd_cl5) < 0.005
    assert dt_cl3 < dt_em10
