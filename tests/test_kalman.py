"""Unit and integration tests for SB-Kalman channel tracking on OpenNTN + Sionna 2."""

import torch

from leo_channel_tracking.kalman.channel_wrapper import OpenNTNChannelWrapper, configure_sionna
from leo_channel_tracking.kalman.config import ChannelConfig, FrameConfig, KalmanConfig
from leo_channel_tracking.kalman.tracker import SBKalmanTracker, kalman_step


def test_kalman_step_exact_numerical_example():
    """Verify kalman_step matches the exact hand-worked 2x1 MIMO example (< 1e-6)."""
    cdtype = torch.complex128
    H_prev_T = torch.tensor([[[1.0 + 0.0j], [0.5 + 0.5j]]], dtype=cdtype)  # [1, 2, 1]
    P_prev = torch.tensor([[[0.05, 0.0], [0.0, 0.05]]], dtype=cdtype)      # [1, 2, 2]
    A = torch.eye(2, dtype=cdtype)
    Q = torch.tensor([[0.05, 0.0], [0.0, 0.05]], dtype=cdtype)
    R = torch.tensor([[0.20]], dtype=cdtype)
    D_k_T = torch.tensor([[[1.0 + 0.0j, 0.0 - 1.0j]]], dtype=cdtype)       # [1, 1, 2]
    Y_k_T = torch.tensor([[[1.1 - 0.4j]]], dtype=cdtype)                   # [1, 1, 1]

    H_hat_T, P_k, H_minus_T, P_minus, K_k = kalman_step(
        H_prev_T, P_prev, Y_k_T, D_k_T, A, Q, R
    )

    expected_K = torch.tensor([[[0.25 + 0.0j], [0.0 + 0.25j]]], dtype=cdtype)
    expected_H = torch.tensor([[[0.9 + 0.025j], [0.475 + 0.4j]]], dtype=cdtype)
    expected_P = torch.tensor(
        [[[0.075 + 0.0j, 0.0 + 0.025j], [0.0 - 0.025j, 0.075 + 0.0j]]],
        dtype=cdtype,
    )

    assert torch.allclose(H_minus_T, H_prev_T, atol=1e-6)
    assert torch.allclose(P_minus, torch.eye(2, dtype=cdtype) * 0.10, atol=1e-6)
    assert torch.allclose(K_k, expected_K, atol=1e-6)
    assert torch.allclose(H_hat_T, expected_H, atol=1e-6)
    assert torch.allclose(P_k, expected_P, atol=1e-6)


def test_openntn_small_mimo_sb_kalman_vs_ga():
    """Verify SB-Kalman tracks OpenNTN 2x2 dual-pol CDL-C channel closely to GA-Kalman."""
    device = configure_sionna("auto", precision="single", seed=42)
    ch_cfg = ChannelConfig(
        model_type="cdl",
        cdl_profile="C",
        carrier_frequency=20e9,
        satellite_height=500e3,
        elevation_angle=30.0,
        k_factor_db=10.0,
        ut_speed_kmh=5.0,
        bs_rows=1,
        bs_cols=1,
        bs_polarization="dual",
        bs_polarization_type="cross",
        ut_rows=1,
        ut_cols=1,
        ut_polarization="dual",
        ut_polarization_type="cross",
        doppler_mode="doppler_aware",
        doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    batch_size = 32
    H_true = wrapper.sample_channel(batch_size, frame_cfg.frame_length)
    assert H_true.shape == (batch_size, frame_cfg.frame_length, 2, 2)

    bits_true, syms_true = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 2)
    ut_fd = ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0
    A = tracker.build_transition_matrix(
        num_tx_ant=2,
        symbol_duration_s=frame_cfg.symbol_duration_s,
        estimated_sat_doppler_hz=wrapper.estimated_sat_doppler_hz,
        ut_max_doppler_hz=ut_fd,
        device=device,
        cdtype=wrapper.cdtype,
    )

    res_perf = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="perfect_csi"
    )
    res_ga = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="ga_kalman"
    )
    res_sb = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="sb_kalman"
    )

    assert res_sb.avg_mse < 0.15, f"SB-Kalman NMSE too high at 12 dB: {res_sb.avg_mse:.4f}"
    assert res_sb.ber < 0.05, f"SB-Kalman BER too high at 12 dB: {res_sb.ber:.4f}"
    assert res_perf.ber <= res_ga.ber + 1e-3
    assert res_ga.avg_mse <= res_sb.avg_mse + 1e-2


def test_openntn_leo_miso_upa_sb_kalman():
    """Verify SB-Kalman tracks OpenNTN 4x4 UPA -> single-antenna UT LEO downlink."""
    device = configure_sionna("auto", precision="single", seed=42)
    ch_cfg = ChannelConfig(
        model_type="cdl",
        cdl_profile="C",
        carrier_frequency=20e9,
        satellite_height=500e3,
        elevation_angle=30.0,
        k_factor_db=10.0,
        ut_speed_kmh=5.0,
        bs_rows=4,
        bs_cols=4,
        bs_polarization="single",
        bs_polarization_type="V",
        ut_rows=1,
        ut_cols=1,
        ut_polarization="single",
        ut_polarization_type="V",
        doppler_mode="doppler_aware",
        doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    batch_size = 16
    H_true = wrapper.sample_channel(batch_size, frame_cfg.frame_length)
    assert H_true.shape == (batch_size, frame_cfg.frame_length, 1, 16)

    bits_true, syms_true = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 1)
    ut_fd = ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0
    A = tracker.build_transition_matrix(
        num_tx_ant=16,
        symbol_duration_s=frame_cfg.symbol_duration_s,
        estimated_sat_doppler_hz=wrapper.estimated_sat_doppler_hz,
        ut_max_doppler_hz=ut_fd,
        device=device,
        cdtype=wrapper.cdtype,
    )

    res_perf = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="perfect_csi"
    )
    res_ga = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="ga_kalman"
    )
    res_sb = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="sb_kalman"
    )

    assert res_sb.avg_mse < 0.15, f"MISO SB-Kalman NMSE too high at 12 dB: {res_sb.avg_mse:.4f}"
    assert res_sb.ber < 0.02, f"MISO SB-Kalman BER too high at 12 dB: {res_sb.ber:.4f}"
    assert res_perf.ber <= res_ga.ber + 1e-3


def test_openntn_random_topology_system_level_mmimo():
    """Verify Exp. 4 random-topology DenseUrban 8x8 mMIMO with batched A & per-link Q."""
    device = configure_sionna("auto", precision="single", seed=7)
    ch_cfg = ChannelConfig(
        model_type="dense_urban",
        carrier_frequency=20e9,
        satellite_height=500e3,
        elevation_angle=30.0,
        bs_rows=8,
        bs_cols=8,
        bs_polarization="single",
        bs_polarization_type="V",
        bs_antenna_pattern="38.901",
        ut_rows=1,
        ut_cols=1,
        ut_polarization="single",
        ut_polarization_type="V",
        ut_antenna_pattern="omni",
        doppler_mode="doppler_aware",
        doppler_residual_ratio=0.005,
        num_ut=4,
        ut_speed_min_kmh=0.0,
        ut_speed_max_kmh=120.0,
        indoor_probability=0.0,
        sys_los=None,
        point_bs_at_ut=True,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    num_topologies = 4
    H_true = wrapper.sample_channel(num_topologies, frame_cfg.frame_length)
    num_links = num_topologies * ch_cfg.num_ut
    assert H_true.shape == (num_links, frame_cfg.frame_length, 1, 64)

    info = wrapper.last_link_info
    A = tracker.build_batched_transition_matrix(
        num_tx_ant=64,
        symbol_duration_s=frame_cfg.symbol_duration_s,
        estimated_sat_doppler_hz=info["est_sat_doppler_hz"],
        ut_max_doppler_hz=info["ut_max_doppler_hz"],
        cdtype=wrapper.cdtype,
    )
    assert A.shape == (num_links, 64, 64)

    q_link = tracker.estimate_q_var_from_channel(H_true, A, coherent_beam=True, per_link=True)
    assert q_link.shape == (num_links,)

    bits_true, syms_true = wrapper.generate_qpsk_symbols(num_links, frame_cfg.frame_length, 1)
    res_ga = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 15.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, q_var=q_link, mode="ga_kalman"
    )
    res_sb = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 15.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, q_var=q_link, mode="sb_kalman"
    )

    assert res_sb.nmse_per_link is not None and res_sb.nmse_per_link.shape == (num_links,)
    assert res_sb.ber_per_link is not None and res_sb.ber_per_link.shape == (num_links,)
    assert float(res_ga.nmse_per_link.median().item()) < 0.1
    assert float(res_sb.nmse_per_link.median().item()) < 0.15


def test_bb_kalman_b1_equals_sb_kalman_exactly():
    """Verify BB-Kalman with block_size=1 matches SB-Kalman to machine precision."""
    device = configure_sionna("auto", precision="single", seed=123)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=40)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="doppler_aware", init_csi_mode="perfect_t0")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    H_true = wrapper.sample_channel(8, frame_cfg.frame_length)
    bits_true, syms_true = wrapper.generate_qpsk_symbols(8, frame_cfg.frame_length, 2)
    ut_fd = ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0
    A = tracker.build_transition_matrix(
        2, frame_cfg.symbol_duration_s, wrapper.estimated_sat_doppler_hz, ut_fd, device, wrapper.cdtype
    )
    q_val = tracker.estimate_q_var_from_channel(H_true, A, step=1)

    # Identical RNG seed before both calls ensures identical AWGN
    torch.manual_seed(999)
    res_sb = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, q_var=q_val, mode="sb_kalman",
    )
    torch.manual_seed(999)
    res_bb1 = tracker.run_mimo_block_kalman(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, block_size=1, q_var=q_val, mode="bb_kalman",
    )

    assert torch.allclose(res_bb1.h_hat_seq, res_sb.h_hat_seq, atol=1e-5)
    assert torch.equal(res_bb1.bits_hat, res_sb.bits_hat)
    assert abs(res_bb1.avg_mse - res_sb.avg_mse) < 1e-6


def test_bb_kalman_2x2_mimo_block_tracking():
    """Verify BB-Kalman (B=5) tracks 2x2 CDL-C accurately at 15 dB while large B=50 fails."""
    device = configure_sionna("auto", precision="single", seed=42)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=5, a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    H_true = wrapper.sample_channel(32, frame_cfg.frame_length)
    bits_true, syms_true = wrapper.generate_qpsk_symbols(32, frame_cfg.frame_length, 2)
    ut_fd = ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0
    A = tracker.build_transition_matrix(
        2, frame_cfg.symbol_duration_s, wrapper.estimated_sat_doppler_hz, ut_fd, device, wrapper.cdtype
    )

    res_b5 = tracker.run_mimo_block_kalman(
        H_true, bits_true, syms_true, 15.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, block_size=5, mode="bb_kalman",
    )
    res_b50 = tracker.run_mimo_block_kalman(
        H_true, bits_true, syms_true, 15.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, block_size=50, mode="bb_kalman",
    )

    assert res_b5.avg_mse < 0.05, f"BB-Kalman (B=5) NMSE too high at 15 dB: {res_b5.avg_mse:.4f}"
    assert res_b5.ber < 5e-3, f"BB-Kalman (B=5) BER too high at 15 dB: {res_b5.ber:.4f}"
    assert res_b5.avg_mse < res_b50.avg_mse, "Expected moderate B=5 to beat overly large B=50"


def test_miso_bb_kalman_b1_equals_sb_kalman():
    """Verify MISO BB-Kalman (B=1) matches SB-Kalman bit-for-bit on 4x4 UPA."""
    device = configure_sionna("auto", precision="single", seed=77)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=4, bs_cols=4, bs_polarization="single", bs_polarization_type="V",
        ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=40)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="doppler_aware", init_csi_mode="perfect_t0")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    H_true = wrapper.sample_channel(8, frame_cfg.frame_length)
    bits_true, syms_true = wrapper.generate_qpsk_symbols(8, frame_cfg.frame_length, 1)
    ut_fd = ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0
    A = tracker.build_transition_matrix(
        16, frame_cfg.symbol_duration_s, wrapper.estimated_sat_doppler_hz, ut_fd, device, wrapper.cdtype
    )
    q_val = tracker.estimate_q_var_from_channel(H_true, A, coherent_beam=True, step=1)

    torch.manual_seed(321)
    res_sb = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, q_var=q_val, mode="sb_kalman",
    )
    torch.manual_seed(321)
    res_bb1 = tracker.run_miso_block_kalman(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber,
        A, block_size=1, q_var=q_val, mode="bb_kalman",
    )

    assert torch.allclose(res_bb1.h_hat_seq, res_sb.h_hat_seq, atol=1e-5)
    assert torch.equal(res_bb1.bits_hat, res_sb.bits_hat)
    assert abs(res_bb1.avg_mse - res_sb.avg_mse) < 1e-6


def test_paper2_pilot_doppler_comp_mimo_and_miso_kalman():
    """Verify Paper 2 Eqs. (6)-(12) pilot Doppler estimation + compensation drives SB/BB-Kalman with ZERO oracle."""
    device = configure_sionna("auto", precision="single", seed=2026)
    S_p = 15
    F = 120
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=F)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=S_p, init_csi_mode="pilot_ls")

    # 1) 2x2 dual-pol MIMO under full 20 GHz Ka-band LEO Doppler (~408 kHz, aliased cleanly mod 480 kHz)
    ch_mimo = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.0,
    )
    w_mimo = OpenNTNChannelWrapper(ch_mimo, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    H_full = w_mimo.sample_channel(16, S_p + F)
    H_pil, H_data = H_full[:, :S_p], H_full[:, S_p:]
    bits, syms = w_mimo.generate_qpsk_symbols(16, F, 2)
    A_est, q_sym, est = tracker.estimate_paper2_doppler_and_transition(
        H_pil, snr_db=15.0, symbol_duration_s=frame_cfg.symbol_duration_s,
        beamformer=None, ut_max_doppler_hz=93.0, block_size=1, coherent_beam=False,
    )
    # Check circular Doppler MAE modulo 1/T_s = 480 kHz is accurate (< 2.5 kHz at 15 dB)
    f_nyq = 0.5 / frame_cfg.symbol_duration_s
    err_hz = ((est.nu_hat_hz - w_mimo.full_sat_doppler_hz + f_nyq) % (2.0 * f_nyq)) - f_nyq
    assert float(err_hz.abs().mean().item()) < 2500.0

    res_sb = tracker.run_mimo_block_kalman(
        H_data, bits, syms, 15.0, w_mimo.hard_detect_qpsk, w_mimo.calc_ber,
        A_est, block_size=1, q_var=q_sym, mode="bb_kalman",
    )
    res_bb5 = tracker.run_mimo_block_kalman(
        H_data, bits, syms, 15.0, w_mimo.hard_detect_qpsk, w_mimo.calc_ber,
        A_est, block_size=5, q_var=q_sym * 25.0, mode="bb_kalman",
    )
    assert res_sb.avg_mse < 0.05, f"Paper-2-comp MIMO SB-Kalman NMSE too high: {res_sb.avg_mse:.4f}"
    assert res_bb5.avg_mse < 0.06, f"Paper-2-comp MIMO BB-Kalman (B=5) NMSE too high: {res_bb5.avg_mse:.4f}"
    assert res_sb.ber < 5e-3 and res_bb5.ber < 5e-3

    # 2) 4x4 UPA MISO downlink with zero oracle Doppler
    ch_miso = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=4, bs_cols=4, bs_polarization="single", bs_polarization_type="V",
        ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.0,
    )
    w_miso = OpenNTNChannelWrapper(ch_miso, frame_cfg, device=device, precision="single")
    H_full_m = w_miso.sample_channel(12, S_p + F)
    H_pil_m, H_data_m = H_full_m[:, :S_p], H_full_m[:, S_p:]
    bits_m, syms_m = w_miso.generate_qpsk_symbols(12, F, 1)
    from leo_channel_tracking.kalman.tracker import pilot_ls_init
    H_hat_0, P_0 = pilot_ls_init(H_data_m[:, 0], 10.0 ** (-15.0 / 10.0))
    h0 = H_hat_0[:, 0, :]
    w_0 = (h0.conj() / h0.norm(dim=-1, keepdim=True).clamp_min(1e-12)).unsqueeze(-1)
    A_m, q_m, _ = tracker.estimate_paper2_doppler_and_transition(
        H_pil_m, snr_db=15.0, symbol_duration_s=frame_cfg.symbol_duration_s,
        beamformer=w_0, ut_max_doppler_hz=93.0, block_size=5, coherent_beam=True,
    )
    res_miso_bb5 = tracker.run_miso_block_kalman(
        H_data_m, bits_m, syms_m, 15.0, w_miso.hard_detect_qpsk, w_miso.calc_ber,
        A_m, block_size=5, q_var=q_m, mode="bb_kalman", init_state=(H_hat_0, P_0),
    )
    assert res_miso_bb5.avg_mse < 0.08, f"Paper-2-comp MISO BB-Kalman (B=5) NMSE too high: {res_miso_bb5.avg_mse:.4f}"
    assert res_miso_bb5.ber < 5e-3



