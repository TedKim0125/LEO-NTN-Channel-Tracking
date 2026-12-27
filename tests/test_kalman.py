"""Unit and integration tests for symbol-by-symbol Kalman channel tracking on OpenNTN + Sionna 2."""

import torch

from leo_channel_tracking.kalman.channel_wrapper import OpenNTNChannelWrapper, configure_sionna
from leo_channel_tracking.kalman.config import ChannelConfig, FrameConfig, KalmanConfig
from leo_channel_tracking.kalman.tracker import KalmanTracker, kalman_step, pilot_ls_init


def test_kalman_step_exact_numerical_example():
    """Verify kalman_step matches the exact hand-worked 2x1 MIMO example (< 1e-6)."""
    cdtype = torch.complex128
    H_prev_T = torch.tensor([[[1.0 + 0.0j], [0.5 + 0.5j]]], dtype=cdtype)
    P_prev = torch.tensor([[[0.05, 0.0], [0.0, 0.05]]], dtype=cdtype)
    A = torch.eye(2, dtype=cdtype)
    Q = torch.tensor([[0.05, 0.0], [0.0, 0.05]], dtype=cdtype)
    R = torch.tensor([[0.20]], dtype=cdtype)
    D_k_T = torch.tensor([[[1.0 + 0.0j, 0.0 - 1.0j]]], dtype=cdtype)
    Y_k_T = torch.tensor([[[1.1 - 0.4j]]], dtype=cdtype)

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


def test_openntn_small_mimo_kalman_modes():
    """Verify symbol-by-symbol DD-Kalman, PB-Kalman, and GA-Kalman on OpenNTN 2x2 CDL-C."""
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
    kalman_cfg = KalmanConfig(a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = KalmanTracker(kalman_cfg)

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
    res_dd = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="dd_kalman"
    )
    res_pb = tracker.run_mimo_multiplexing(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="pb_kalman"
    )

    assert res_dd.avg_mse < 0.15, f"DD-Kalman NMSE too high at 12 dB: {res_dd.avg_mse:.4f}"
    assert res_dd.ber < 0.05, f"DD-Kalman BER too high at 12 dB: {res_dd.ber:.4f}"
    assert res_perf.ber <= res_ga.ber + 1e-3
    assert res_ga.avg_mse <= res_dd.avg_mse + 1e-2
    assert res_dd.avg_mse < res_pb.avg_mse


def test_openntn_leo_miso_upa_kalman():
    """Verify symbol-by-symbol Kalman tracks OpenNTN 4x4 UPA -> single-antenna UT."""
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
    kalman_cfg = KalmanConfig(a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = KalmanTracker(kalman_cfg)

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
    res_dd = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="dd_kalman"
    )

    assert res_dd.avg_mse < 0.15, f"MISO DD-Kalman NMSE too high at 12 dB: {res_dd.avg_mse:.4f}"
    assert res_dd.ber < 0.02, f"MISO DD-Kalman BER too high at 12 dB: {res_dd.ber:.4f}"
    assert res_perf.ber <= res_ga.ber + 1e-3


def test_openntn_random_topology_system_level_mmimo():
    """Verify random-topology DenseUrban 8x8 mMIMO with batched A & per-link Q."""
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
    kalman_cfg = KalmanConfig(a_mode="doppler_aware", init_csi_mode="pilot_ls")

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = KalmanTracker(kalman_cfg)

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
    res_dd = tracker.run_miso_beamformed(
        H_true, bits_true, syms_true, 15.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, q_var=q_link, mode="dd_kalman"
    )

    assert res_dd.nmse_per_link is not None and res_dd.nmse_per_link.shape == (num_links,)
    assert res_dd.ber_per_link is not None and res_dd.ber_per_link.shape == (num_links,)
    assert float(res_ga.nmse_per_link.median().item()) < 0.1
    assert float(res_dd.nmse_per_link.median().item()) < 0.15


def test_pilot_doppler_comp_mimo_and_miso_kalman():
    """Verify pilot PB-MMSE + Phase-Time LS Doppler estimation drives symbol-by-symbol Kalman with ZERO oracle."""
    device = configure_sionna("auto", precision="single", seed=2026)
    S_p = 15
    F = 120
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=F)
    kalman_cfg = KalmanConfig(a_mode="paper2_ls", num_doppler_pilots=S_p, init_csi_mode="pilot_ls")

    ch_mimo = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.0,
    )
    w_mimo = OpenNTNChannelWrapper(ch_mimo, frame_cfg, device=device, precision="single")
    tracker = KalmanTracker(kalman_cfg)

    H_full = w_mimo.sample_channel(16, S_p + F)
    H_pil, H_data = H_full[:, :S_p], H_full[:, S_p:]
    bits, syms = w_mimo.generate_qpsk_symbols(16, F, 2)
    A_est, q_sym, est = tracker.estimate_paper2_doppler_and_transition(
        H_pil, snr_db=15.0, symbol_duration_s=frame_cfg.symbol_duration_s,
        beamformer=None, ut_max_doppler_hz=93.0, coherent_beam=False,
    )
    f_nyq = 0.5 / frame_cfg.symbol_duration_s
    err_hz = ((est.nu_hat_hz - w_mimo.full_sat_doppler_hz + f_nyq) % (2.0 * f_nyq)) - f_nyq
    assert float(err_hz.abs().mean().item()) < 2500.0

    res_dd = tracker.run_mimo_multiplexing(
        H_data, bits, syms, 15.0, w_mimo.hard_detect_qpsk, w_mimo.calc_ber,
        A_est, q_var=q_sym, mode="dd_kalman",
    )
    assert res_dd.avg_mse < 0.05, f"Pilot-Doppler MIMO DD-Kalman NMSE too high: {res_dd.avg_mse:.4f}"
    assert res_dd.ber < 5e-3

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
    H_hat_0, P_0 = pilot_ls_init(H_data_m[:, 0], 10.0 ** (-15.0 / 10.0))
    h0 = H_hat_0[:, 0, :]
    w_0 = (h0.conj() / h0.norm(dim=-1, keepdim=True).clamp_min(1e-12)).unsqueeze(-1)
    A_m, q_m, _ = tracker.estimate_paper2_doppler_and_transition(
        H_pil_m, snr_db=15.0, symbol_duration_s=frame_cfg.symbol_duration_s,
        beamformer=w_0, ut_max_doppler_hz=93.0, coherent_beam=True,
    )
    res_miso_dd = tracker.run_miso_beamformed(
        H_data_m, bits_m, syms_m, 15.0, w_miso.hard_detect_qpsk, w_miso.calc_ber,
        A_m, q_var=q_m, mode="dd_kalman", init_state=(H_hat_0, P_0),
    )
    assert res_miso_dd.avg_mse < 0.08, f"Pilot-Doppler MISO DD-Kalman NMSE too high: {res_miso_dd.avg_mse:.4f}"
    assert res_miso_dd.ber < 5e-3
