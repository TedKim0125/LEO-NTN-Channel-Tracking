"""Unit & integration tests for Paper 2 (OpenNTN + Sionna 2) reproduction."""

import math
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

    # Exact left pseudo-inverse identity A^dagger @ A == I_K
    prod = torch.matmul(batch.A_pinv, batch.A_steer)
    eye = torch.eye(10, dtype=prod.dtype).unsqueeze(0).expand_as(prod)
    assert torch.allclose(prod, eye, atol=1e-4)

    # Noiseless decoupling must recover h_true * x_all exactly
    y_tilde, sig2 = ch.add_awgn_and_decouple(batch, snr_db=100.0)
    x_all = torch.cat([batch.x_pilots, batch.x_data], dim=-1)
    assert torch.allclose(y_tilde, batch.h_true * x_all, atol=1e-3)
    assert sig2.shape == (4, 10)


def test_paper2_estimators_hierarchy_and_kalman_bb_interface():
    """Verify PB-MMSE -> DD-MMSE -> EM hierarchy, EM convergence, and BB-Kalman B>=1 interface."""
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

    st1 = est.stage1_pb_mmse(y_flat, xp_flat, s2_flat)
    res_dd = est.stage2_dd_mmse(y_flat, xp_flat, st1, s2_flat)
    res_em = est.stage2_em(y_flat, xp_flat, st1, s2_flat, num_iters=6, record_history=True)

    nmse_pb = compute_nmse(h_ref, st1.h_pred_all)
    nmse_dd = compute_nmse(h_ref, res_dd.h_hat_all)
    nmse_em = compute_nmse(h_ref, res_em.h_hat_all)
    assert nmse_em < nmse_dd < nmse_pb < 0.15

    # EM convergence across iterations
    em_curve = [compute_nmse(h_ref, h_i) for h_i in res_em.h_iter_history]
    assert em_curve[-1] <= em_curve[0]

    # Doppler MAE: EM < PB-MMSE, CB & ESPRIT return finite estimates
    mae_pb = compute_doppler_mae(nu_ref, st1.nu_hat_hz, cfg.ofdm_symbol_duration_s)
    mae_em = compute_doppler_mae(nu_ref, res_em.nu_hat_hz, cfg.ofdm_symbol_duration_s)
    nu_cb = estimate_doppler_cb(st1.h_pilot_mmse, cfg.ofdm_symbol_duration_s)
    nu_esp = estimate_doppler_esprit(st1.h_pilot_mmse, cfg.ofdm_symbol_duration_s)
    assert mae_em < mae_pb
    assert torch.isfinite(nu_cb).all() and torch.isfinite(nu_esp).all()

    # Kalman interface: B=1 (SB-Kalman & GA-Kalman) and B>1 (BB-Kalman)
    res_kf1 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=1, mode="dd_kalman", h_true_for_q=h_ref,
    )
    res_ga1 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=1, mode="ga_kalman", h_true_for_q=h_ref,
    )
    res_bb3 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=3, mode="dd_kalman", h_true_for_q=h_ref,
    )
    nmse_kf1 = compute_nmse(h_ref, res_kf1.h_hat_all)
    nmse_ga1 = compute_nmse(h_ref, res_ga1.h_hat_all)
    nmse_bb3 = compute_nmse(h_ref, res_bb3.h_hat_all)
    assert nmse_ga1 <= nmse_kf1 + 1e-3
    # Under rapid uncompensated Doppler, BB-Kalman (B=3) degrades vs SB-Kalman (B=1) as noted in Paper 2 Sec. IV
    assert nmse_bb3 > nmse_kf1
    assert nmse_em < nmse_kf1

    # NEW: Paper 2 Eqs. (6)-(12) Doppler-Compensated SB-Kalman (B=1) & BB-Kalman (B=2,3,5)
    res_p2_b1 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=1, mode="dd_kalman", doppler_aided_a=True,
    )
    res_p2_b3 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=3, mode="dd_kalman", doppler_aided_a=True,
    )
    res_p2_b5 = kalman_beamspace_tracker(
        y_flat, xp_flat, xd_flat, st1, s2_flat, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
        block_size=5, mode="dd_kalman", doppler_aided_a=True,
    )
    nmse_p2_b1 = compute_nmse(h_ref, res_p2_b1.h_hat_all)
    nmse_p2_b3 = compute_nmse(h_ref, res_p2_b3.h_hat_all)
    nmse_p2_b5 = compute_nmse(h_ref, res_p2_b5.h_hat_all)
    # Full Eqs. (6)-(12) compensation must dramatically beat uncompensated Kalman AND Stage-1 PB-MMSE
    assert nmse_p2_b1 < nmse_pb < nmse_kf1
    assert nmse_p2_b3 < nmse_pb < nmse_bb3
    assert nmse_p2_b5 < 0.08
    # Refined full-frame Doppler MAE from compensated Kalman must improve over Stage-1 PB-MMSE
    mae_p2_b1 = compute_doppler_mae(nu_ref, res_p2_b1.nu_hat_hz, cfg.ofdm_symbol_duration_s)
    assert mae_p2_b1 < mae_pb

