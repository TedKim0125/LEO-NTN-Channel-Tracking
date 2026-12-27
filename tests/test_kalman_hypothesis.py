"""Unit tests for the symbol-by-symbol Kalman ablation & unified comparison benchmark."""

import time
import torch

from leo_channel_tracking.doppler_aided.config import Paper2Config
from leo_channel_tracking.doppler_aided.estimators import (
    Paper2Estimators,
    compute_nmse,
    kalman_beamspace_tracker,
)
from leo_channel_tracking.doppler_aided.exp_kalman_hypothesis import (
    _compute_ser,
    _detect_pb_mmse_symbols,
    _hard_16qam_data,
    run_group1_raw_y_kalman,
    run_group2_comp_y_kalman,
)
from leo_channel_tracking.doppler_aided.openntn_channel import OpenNTNPaper2Channel
from leo_channel_tracking.doppler_aided.residual_doppler import (
    amplitude_phase_ekf,
    ut_differential_power,
)


def test_symbol_kalman_transition_ablation_and_equivalence():
    """Verify state-transition Doppler ablation and native-vs-derotated unitary equivalence."""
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

    # Group 1 literature controls (A = I) vs. Doppler-aware A = exp(j 2*pi*nu*T)
    h_g1_eye_pb = run_group1_raw_y_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "pb_mmse", 2.0)
    h_g1_eye_ga = run_group1_raw_y_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 2.0)

    res_pb_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman")
    res_dd_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman")
    res_ga_kf = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman")

    # Group 2 derotated controls (A = 1 on y_comp)
    h_g2_pb, x_g2_pb = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "pb_mmse", return_symbols=True)
    h_g2_dd, x_g2_dd = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "closed_loop", return_symbols=True)
    h_g2_ga, x_g2_ga = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "perfect", return_symbols=True)

    # 1. Exact unitary equivalence between native Doppler-in-A and derotated A=1 across all 3 feedback modes
    assert torch.allclose(res_pb_kf.h_hat_all, h_g2_pb, atol=1e-5)
    assert torch.allclose(res_dd_kf.h_hat_all, h_g2_dd, atol=1e-5)
    assert torch.allclose(res_ga_kf.h_hat_all, h_g2_ga, atol=1e-5)
    assert torch.equal(res_pb_kf.syms_hat, x_g2_pb)
    assert torch.equal(res_dd_kf.syms_hat, x_g2_dd)
    assert torch.equal(res_ga_kf.syms_hat, x_g2_ga)

    # 2. Ordering at 5 dB
    nmse_g1_eye_pb = compute_nmse(h_ref, h_g1_eye_pb)
    nmse_g1_eye_ga = compute_nmse(h_ref, h_g1_eye_ga)
    nmse_pb_kf = compute_nmse(h_ref, res_pb_kf.h_hat_all)
    nmse_dd_kf = compute_nmse(h_ref, res_dd_kf.h_hat_all)
    nmse_ga_kf = compute_nmse(h_ref, res_ga_kf.h_hat_all)

    assert nmse_pb_kf < nmse_pb < nmse_g1_eye_pb
    assert nmse_ga_kf * 5.0 < nmse_g1_eye_ga
    assert nmse_dd_kf * 5.0 < nmse_pb_kf


def test_dd_kalman_and_ekf_vs_soft_em_nmse_ser_runtime():
    """Verify symbol-by-symbol DD-Kalman & EKF vs. Soft-EM (10 iters) NMSE, SER, and runtime."""
    cfg = Paper2Config(channel_backend="openntn_cdl")
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, "cpu")

    batch = ch.sample_batch(batch_size=20)
    N = batch.h_true.shape[0] * batch.h_true.shape[1]
    h_ref = batch.h_true.reshape(N, cfg.frame_length)
    xp = batch.x_pilots.reshape(N, cfg.num_pilots)
    xd = batch.x_data.reshape(N, cfg.num_data_symbols)
    T_sd = cfg.ofdm_symbol_duration_s
    power = ut_differential_power(ch, batch.elev_deg).flatten()
    beta = batch.beta_norm.flatten()

    # At 2.5 dB, both DD-Kalman and EKF beat 10-iter Soft-EM, and EKF beats DD-Kalman
    yt25, s2_25 = ch.add_awgn_and_decouple(batch, snr_db=2.5)
    yf25, s2f25 = yt25.reshape(N, cfg.frame_length), s2_25.reshape(N)
    st1_25 = est.stage1_pb_mmse(yf25, xp, s2f25)
    dd_kf25 = kalman_beamspace_tracker(yf25, xp, None, st1_25, s2f25, ch.xi_16qam, T_sd, mode="dd_kalman")
    ekf25 = amplitude_phase_ekf(yf25, st1_25, s2f25, ch.xi_16qam, cfg, beta, power)
    res_em25 = est.stage2_em(yf25, xp, st1_25, s2f25, num_iters=10)
    xd_em25 = _hard_16qam_data(yf25[:, cfg.num_pilots:], res_em25.h_hat_all[:, cfg.num_pilots:], s2f25, ch.xi_16qam)

    assert compute_nmse(h_ref, ekf25.h_hat_all) < compute_nmse(h_ref, dd_kf25.h_hat_all) < compute_nmse(h_ref, res_em25.h_hat_all)
    assert _compute_ser(xd, ekf25.syms_hat) < _compute_ser(xd, dd_kf25.syms_hat) < _compute_ser(xd, xd_em25)

    # At 5.0 dB, verify < 0.005 NMSE, < 0.005 SER, and faster wall-clock runtime than 10-iter Soft-EM
    yt5, s2_5 = ch.add_awgn_and_decouple(batch, snr_db=5.0)
    yf5, s2f5 = yt5.reshape(N, cfg.frame_length), s2_5.reshape(N)
    st1_5 = est.stage1_pb_mmse(yf5, xp, s2f5)

    _ = amplitude_phase_ekf(yf5, st1_5, s2f5, ch.xi_16qam, cfg, beta, power)
    _ = est.stage2_em(yf5, xp, st1_5, s2f5, num_iters=10)

    t0 = time.perf_counter()
    for _ in range(4):
        ekf5 = amplitude_phase_ekf(yf5, st1_5, s2f5, ch.xi_16qam, cfg, beta, power)
    dt_ekf = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(4):
        _ = est.stage2_em(yf5, xp, st1_5, s2f5, num_iters=10)
    dt_em10 = time.perf_counter() - t0

    assert compute_nmse(h_ref, ekf5.h_hat_all) < 0.0025
    assert _compute_ser(xd, ekf5.syms_hat) < 0.0025
    assert dt_ekf < dt_em10
