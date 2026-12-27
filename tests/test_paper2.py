"""Unit & integration tests for Uplink data-aided & symbol-by-symbol Kalman/EKF estimators."""

import torch

from leo_channel_tracking.doppler_aided.config import Paper2Config
from leo_channel_tracking.doppler_aided.openntn_channel import (
    OpenNTNPaper2Channel,
    generate_zadoff_chu_pilots,
)
from leo_channel_tracking.doppler_aided.estimators import (
    Paper2Estimators,
    compute_doppler_mae,
    compute_nmse,
    estimate_doppler_cb,
    estimate_doppler_esprit,
    kalman_beamspace_tracker,
    make_legendre_projector,
)
from leo_channel_tracking.doppler_aided.residual_doppler import (
    amplitude_phase_ekf,
    ut_differential_power,
)


def test_zadoff_chu_and_legendre_projector():
    """Verify ZC pilots have unit modulus and Legendre projector is rank-2 idempotent."""
    zc = generate_zadoff_chu_pilots(10, 15, device="cpu", cdtype=torch.complex64)
    assert zc.shape == (10, 15)
    assert torch.allclose(zc.abs(), torch.ones(10, 15), atol=1e-5)

    P = make_legendre_projector(90, device="cpu")
    assert P.shape == (90, 90)
    assert torch.allclose(P @ P, P, atol=1e-10)
    assert torch.allclose(P, P.mH, atol=1e-10)
    assert abs(torch.trace(P).real.item() - 2.0) < 1e-10


def test_openntn_channel_and_beamspace_pseudoinverse():
    """Verify OpenNTN NTN-CDL-C channel sampling and A^dagger A == I_K."""
    cfg = Paper2Config(channel_backend="openntn_cdl")
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=7)
    batch = ch.sample_batch(batch_size=4)

    assert batch.h_true.shape == (4, 10, 90)
    assert batch.A_steer.shape == (4, 256, 10)
    assert batch.A_pinv.shape == (4, 10, 256)
    assert batch.y_array_clean.shape == (4, 90, 256)
    assert batch.elev_deg.min().item() >= 30.0 - 1e-3
    assert batch.elev_deg.max().item() <= 90.0 + 1e-3

    prod = torch.matmul(batch.A_pinv, batch.A_steer)
    eye = torch.eye(10, dtype=prod.dtype).unsqueeze(0).expand_as(prod)
    assert torch.allclose(prod, eye, atol=1e-4)

    y_tilde, sig2 = ch.add_awgn_and_decouple(batch, snr_db=100.0)
    x_all = torch.cat([batch.x_pilots, batch.x_data], dim=-1)
    assert torch.allclose(y_tilde, batch.h_true * x_all, atol=1e-3)
    assert sig2.shape == (4, 10)


def test_estimators_and_symbol_kalman_ekf_hierarchy():
    """Verify PB-MMSE, PB-Kalman, DD-MMSE, Soft-EM, DD-Kalman, GA-Kalman, and EKF hierarchy at 5 dB."""
    cfg = Paper2Config(channel_backend="openntn_cdl")
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, "cpu")

    batch = ch.sample_batch(batch_size=12)
    y_tilde, sig2 = ch.add_awgn_and_decouple(batch, snr_db=5.0)
    N = batch.h_true.shape[0] * batch.h_true.shape[1]
    h_ref = batch.h_true.reshape(N, cfg.frame_length)
    y_flat = y_tilde.reshape(N, cfg.frame_length)
    xp_flat = batch.x_pilots.reshape(N, cfg.num_pilots)
    xd_flat = batch.x_data.reshape(N, cfg.num_data_symbols)
    s2_flat = sig2.reshape(N)
    nu_ref = est.reference_doppler(h_ref)
    T_sd = cfg.ofdm_symbol_duration_s

    st1 = est.stage1_pb_mmse(y_flat, xp_flat, s2_flat)
    res_dd = est.stage2_dd_mmse(y_flat, xp_flat, st1, s2_flat)
    res_em = est.stage2_em(y_flat, xp_flat, st1, s2_flat, num_iters=6, record_history=True)

    nmse_pb = compute_nmse(h_ref, st1.h_pred_all)
    nmse_dd = compute_nmse(h_ref, res_dd.h_hat_all)
    nmse_em = compute_nmse(h_ref, res_em.h_hat_all)
    assert nmse_em < nmse_dd < nmse_pb < 0.15

    em_curve = [compute_nmse(h_ref, h_i) for h_i in res_em.h_iter_history]
    assert em_curve[-1] <= em_curve[0]

    mae_pb = compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd)
    mae_em = compute_doppler_mae(nu_ref, res_em.nu_hat_hz, T_sd)
    nu_cb = estimate_doppler_cb(st1.h_pilot_mmse, T_sd)
    nu_esp = estimate_doppler_esprit(st1.h_pilot_mmse, T_sd)
    assert mae_em < mae_pb
    assert torch.isfinite(nu_cb).all() and torch.isfinite(nu_esp).all()

    # Symbol-by-symbol Doppler-aware trackers: PB-Kalman, DD-Kalman, GA-Kalman, and EKF
    res_pb_kf = kalman_beamspace_tracker(y_flat, xp_flat, None, st1, s2_flat, ch.xi_16qam, T_sd, mode="pb_kalman")
    res_dd_kf = kalman_beamspace_tracker(y_flat, xp_flat, None, st1, s2_flat, ch.xi_16qam, T_sd, mode="dd_kalman")
    res_ga_kf = kalman_beamspace_tracker(y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, T_sd, mode="ga_kalman")
    power = ut_differential_power(ch, batch.elev_deg).flatten()
    res_ekf = amplitude_phase_ekf(y_flat, st1, s2_flat, ch.xi_16qam, cfg, batch.beta_norm.flatten(), power)

    nmse_pb_kf = compute_nmse(h_ref, res_pb_kf.h_hat_all)
    nmse_dd_kf = compute_nmse(h_ref, res_dd_kf.h_hat_all)
    nmse_ga_kf = compute_nmse(h_ref, res_ga_kf.h_hat_all)
    nmse_ekf = compute_nmse(h_ref, res_ekf.h_hat_all)

    assert nmse_pb_kf < nmse_pb
    assert nmse_ga_kf <= nmse_dd_kf + 1e-4
    assert nmse_dd_kf < nmse_em
    assert nmse_ekf < nmse_dd_kf

    mae_dd_kf = compute_doppler_mae(nu_ref, res_dd_kf.nu_hat_hz, T_sd)
    mae_ekf = compute_doppler_mae(nu_ref, res_ekf.nu_hat_hz, T_sd)
    assert mae_dd_kf < mae_pb
    assert mae_ekf < mae_pb
