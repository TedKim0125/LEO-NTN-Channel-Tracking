"""Run SB-Kalman channel tracking experiments on OpenNTN (3GPP TR 38.811) + Sionna 2.

Compared methods (identical pilot initialisation, A, Q, R for both Kalman variants):
- Perfect CSI  : genie-known H_k at every symbol (BER lower bound; Paper 1 Fig. 3, Ref. [14]).
- GA-Kalman    : SB-Kalman whose measurement matrix D_k uses the TRUE transmitted
                 symbols (genie-aided upper bound of SB-Kalman; Paper 2 Fig. 1(b)).
- SB-Kalman    : decision-directed SB-Kalman (Paper 1 / Ref. [14]); D_k is built
                 from hard-detected QPSK symbols, i.e. the practical receiver.

Experiments (each produces at most 3 figures):
- Exp. 1: 2x2 dual-pol MIMO, OpenNTN NTN-CDL-C, h = 500 km (tracking vs. SNR).
- Exp. 2: LEO UPA -> 1-antenna UT downlink, NTN-CDL-C, h = 500 km vs 1000 km.
- Exp. 3: SB-Kalman complexity scaling N_t = 2 ... 256.
- Exp. 4: mMIMO + random system-level topologies (OpenNTN DenseUrban / Urban /
          SubUrban, gen_single_sector_topology), statistics over random drops.

Usage (from repository root):
    python -m leo_channel_tracking.run_project --stage kalman --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
    python -m leo_channel_tracking.kalman.exp_kalman --exps 4,5 --mode full --device auto
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .channel_wrapper import OpenNTNChannelWrapper, configure_sionna
from .config import ChannelConfig, FrameConfig, KalmanConfig
from .tracker import SBKalmanTracker, pilot_ls_init


RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "kalman"

METHODS = ["perfect_csi", "ga_kalman", "sb_kalman"]
LABEL = {
    "perfect_csi": "Perfect CSI",
    "ga_kalman": "GA-Kalman (true symbols)",
    "sb_kalman": "SB-Kalman (Phase-Time LS comp.)",
}
MARKER = {"perfect_csi": "o", "ga_kalman": "^", "sb_kalman": "s"}
LSTYLE = {"perfect_csi": ":", "ga_kalman": "--", "sb_kalman": "-"}


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _pick_dominant_path(H_sample: torch.Tensor) -> tuple[int, int]:
    """Return (rx_idx, tx_idx) of the strongest co-polarized channel entry.

    In dual-polarized NTN-CDL-C, cross-pol entries are ~10 dB weaker than
    co-polarized entries; the strongest entry is used for trajectory plots.
    """
    avg_pow = H_sample.abs().square().mean(dim=0)  # [N_r, N_t]
    flat_idx = int(torch.argmax(avg_pow).item())
    n_t = avg_pow.shape[1]
    return flat_idx // n_t, flat_idx % n_t


def _ut_doppler(ch_cfg: ChannelConfig) -> float:
    return ch_cfg.ut_speed_ms * ch_cfg.carrier_frequency / 299792458.0


def _doppler_mae_hz(nu_true_hz, nu_hat_hz: torch.Tensor, symbol_duration_s: float) -> float:
    """Circularly wrapped Doppler MAE [Hz] modulo symbol rate 1/T_s."""
    f_nyq = 0.5 / symbol_duration_s
    if isinstance(nu_true_hz, torch.Tensor):
        ref = nu_true_hz.to(device=nu_hat_hz.device, dtype=torch.float64)
    else:
        ref = torch.full_like(nu_hat_hz, float(nu_true_hz), dtype=torch.float64)
    diff = ((nu_hat_hz.to(torch.float64) - ref + f_nyq) % (2.0 * f_nyq)) - f_nyq
    return float(diff.abs().mean().item())


def _mimo_init_and_paper2_doppler(
    tracker: SBKalmanTracker,
    H_pilot: torch.Tensor,
    H_data: torch.Tensor,
    snr_db: float,
    symbol_duration_s: float,
    ut_max_doppler_hz: float,
):
    """Causal MIMO frame-start spatial LS + Paper 2 Eqs. (6)-(12) pilot Doppler estimation."""
    noise_var = 10.0 ** (-snr_db / 10.0)
    H_hat_0, P_0 = pilot_ls_init(H_data[:, 0], noise_var)
    A_sym, q_sym, est = tracker.estimate_paper2_doppler_and_transition(
        H_pilot=H_pilot,
        snr_db=snr_db,
        symbol_duration_s=symbol_duration_s,
        beamformer=None,
        ut_max_doppler_hz=ut_max_doppler_hz,
        block_size=1,
        coherent_beam=False,
    )
    return A_sym, q_sym, (H_hat_0, P_0), est


def _miso_init_and_paper2_doppler(
    tracker: SBKalmanTracker,
    H_pilot: torch.Tensor,
    H_data: torch.Tensor,
    snr_db: float,
    symbol_duration_s: float,
    ut_max_doppler_hz,
):
    """Causal MISO frame-start spatial LS + MRT beamformer + Paper 2 Eqs. (6)-(12) Doppler est."""
    noise_var = 10.0 ** (-snr_db / 10.0)
    H_hat_0, P_0 = pilot_ls_init(H_data[:, 0], noise_var)
    h0 = H_hat_0[:, 0, :]
    w_0 = (h0.conj() / h0.norm(dim=-1, keepdim=True).clamp_min(1e-12)).unsqueeze(-1)
    A_sym, q_sym, est = tracker.estimate_paper2_doppler_and_transition(
        H_pilot=H_pilot,
        snr_db=snr_db,
        symbol_duration_s=symbol_duration_s,
        beamformer=w_0,
        ut_max_doppler_hz=ut_max_doppler_hz,
        block_size=1,
        coherent_beam=True,
    )
    return A_sym, q_sym, (H_hat_0, P_0), est


def collect_environment(device: str) -> Dict[str, str]:
    """Software / hardware environment used for the run."""
    def _ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "n/a"

    env = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "sionna": _ver("sionna-no-rt") if _ver("sionna") == "n/a" else _ver("sionna"),
        "openntn": _ver("openntn"),
        "numpy": np.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else "none",
        "precision": "single (complex64)",
    }
    return env


# =============================================================================
# Experiment 1: 2x2 dual-pol MIMO (NTN-CDL-C)
# =============================================================================
def run_experiment_1_small_mimo(
    device: str,
    snr_db_list: List[float],
    batch_size: int,
    num_batches: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 1: 2x2 dual-pol MIMO SB-Kalman vs GA-Kalman on OpenNTN NTN-CDL-C.

    Figures (3):
    - exp1_fig1_tracking_trajectory.png : one figure, one panel per SNR (6/12/20 dB),
      True channel vs GA-Kalman vs SB-Kalman on the dominant co-pol entry.
    - exp1_fig2_nmse_per_symbol.png     : one axes, per-symbol NMSE for all SNRs and
      both Kalman variants.
    - exp1_fig3_ber_nmse_vs_snr.png     : BER and NMSE vs. SNR (Perfect / GA / SB).
    """
    print("\n" + "=" * 76)
    print("Experiment 1: 2x2 Dual-Pol MIMO SB-Kalman (OpenNTN NTN-CDL-C, h=500 km)")
    print("=" * 76)

    configure_sionna(device, precision="single", seed=seed)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.005,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)
    ut_fd = _ut_doppler(ch_cfg)
    print(
        f"  fc=20 GHz | True Full Sat Doppler={wrapper.full_sat_doppler_hz/1e3:.2f} kHz | "
        f"Doppler Est=Paper 2 Eqs.(6)-(12) (S={S_p} ZC pilots, ZERO oracle) | "
        f"UT Doppler={ut_fd:.1f} Hz"
    )

    # --- Part A: same channel realisation, three SNRs ---
    traj_snrs = [6.0, 12.0, 20.0]
    snr_colors = {6.0: "tab:orange", 12.0: "tab:blue", 20.0: "tab:purple"}
    H_full_traj = wrapper.sample_channel(batch_size, S_p + frame_cfg.frame_length)
    H_pil_traj, H_traj = H_full_traj[:, :S_p], H_full_traj[:, S_p:]
    bits_traj, syms_traj = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 2)
    r_dom, t_dom = _pick_dominant_path(H_traj[0])

    k_idx = torch.arange(frame_cfg.frame_length, device=device, dtype=torch.float64)
    derot_true = torch.exp(
        -1j * 2.0 * np.pi * wrapper.full_sat_doppler_hz * frame_cfg.symbol_duration_s * k_idx
    ).to(wrapper.cdtype)
    z_true = (H_traj[0, :, r_dom, t_dom] * derot_true).cpu().numpy()

    traj = {}
    for snr_t in traj_snrs:
        A_est, q_est, init_st, _ = _mimo_init_and_paper2_doppler(
            tracker, H_pil_traj, H_traj, snr_t, frame_cfg.symbol_duration_s, ut_fd
        )
        traj[snr_t] = {
            m: tracker.run_mimo_multiplexing(
                H_traj, bits_traj, syms_traj, snr_t, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_est, q_var=q_est, mode=m, init_state=init_st,
            )
            for m in ("ga_kalman", "sb_kalman")
        }

    # Fig. 1: one figure, one panel per SNR (vivid colors, no black/grey lines)
    fig, axes = plt.subplots(1, len(traj_snrs), figsize=(15.0, 5.4), sharex=True, sharey=True)
    for ax, snr_t in zip(axes, traj_snrs):
        z_ga = (traj[snr_t]["ga_kalman"].h_hat_seq[0, :, r_dom, t_dom] * derot_true).cpu().numpy()
        z_sb = (traj[snr_t]["sb_kalman"].h_hat_seq[0, :, r_dom, t_dom] * derot_true).cpu().numpy()
        ax.plot(z_true.real, z_true.imag, color="#00a8b5", linestyle="-", lw=1.5, alpha=0.80,
                zorder=2, label="True OpenNTN channel")
        ax.plot(z_ga.real, z_ga.imag, color="#2ca02c", linestyle="--", lw=2.0, alpha=0.92,
                zorder=3, label=LABEL["ga_kalman"])
        ax.plot(z_sb.real, z_sb.imag, color="#d62728", linestyle="-", lw=2.3, alpha=0.98,
                zorder=4, label=LABEL["sb_kalman"])
        ax.plot(z_true.real[0], z_true.imag[0], "o", color="#9467bd", ms=5.5, zorder=5)
        res_sb, res_ga = traj[snr_t]["sb_kalman"], traj[snr_t]["ga_kalman"]
        ax.set_title(
            f"SNR = {snr_t:.0f} dB\nNMSE: SB={res_sb.avg_mse:.3f}, GA={res_ga.avg_mse:.3f} | "
            f"BER: SB={res_sb.ber:.1e}",
            fontsize=10,
        )
        ax.set_xlabel("Re{h} (Doppler de-rotated)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Im{h} (Doppler de-rotated)")
    axes[0].legend(fontsize=8.5, loc="best")
    fig.suptitle(
        f"Exp. 1: Tracking of dominant co-pol h[{r_dom},{t_dom}] with Phase-Time LS Doppler Comp. "
        "(2x2 dual-pol, NTN-CDL-C, 500 km)",
        fontsize=11.3,
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.91])
    fig.savefig(RESULTS_DIR / "exp1_fig1_tracking_trajectory.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # --- Part B: SNR sweep ---
    ber = {m: np.zeros(len(snr_db_list)) for m in METHODS}
    mse = {m: np.zeros(len(snr_db_list)) for m in METHODS}
    dop_mae = np.zeros(len(snr_db_list))
    for s_idx, snr_db in enumerate(snr_db_list):
        for _ in range(num_batches):
            H_full = wrapper.sample_channel(batch_size, S_p + frame_cfg.frame_length)
            H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
            bits_true, syms_true = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 2)
            A_est, q_est, init_st, est = _mimo_init_and_paper2_doppler(
                tracker, H_pil, H_true, snr_db, frame_cfg.symbol_duration_s, ut_fd
            )
            dop_mae[s_idx] += _doppler_mae_hz(
                wrapper.full_sat_doppler_hz, est.nu_hat_hz, frame_cfg.symbol_duration_s
            ) / num_batches
            for m in METHODS:
                res = tracker.run_mimo_multiplexing(
                    H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                    wrapper.calc_ber, A_est, q_var=q_est, mode=m, init_state=init_st,
                )
                ber[m][s_idx] += res.ber / num_batches
                mse[m][s_idx] += res.avg_mse / num_batches
        print(
            f"  SNR={snr_db:4.1f} dB | BER: Perf={ber['perfect_csi'][s_idx]:.2e}, "
            f"GA={ber['ga_kalman'][s_idx]:.2e}, SB={ber['sb_kalman'][s_idx]:.2e} | "
            f"NMSE: GA={mse['ga_kalman'][s_idx]:.4f}, SB={mse['sb_kalman'][s_idx]:.4f} | "
            f"LS Doppler MAE={dop_mae[s_idx]:6.1f} Hz"
        )

    # Fig. 2 (combined): Per-symbol NMSE | BER vs. SNR | Frame-average NMSE vs. SNR
    snr_arr = np.asarray(snr_db_list)
    k_axis = np.arange(1, frame_cfg.frame_length + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))

    # Panel 1: Per-symbol NMSE across the frame
    ax0 = axes[0]
    for snr_t in traj_snrs:
        c = snr_colors[snr_t]
        ax0.semilogy(k_axis, traj[snr_t]["sb_kalman"].mse_per_symbol.cpu().numpy(), "-",
                     color=c, lw=2.1, label=f"SB-Kalman, {snr_t:.0f} dB")
        ax0.semilogy(k_axis, traj[snr_t]["ga_kalman"].mse_per_symbol.cpu().numpy(), "--",
                     color=c, lw=1.7, label=f"GA-Kalman, {snr_t:.0f} dB")
    ax0.set_title(f"(a) Per-symbol NMSE across frame (avg. {batch_size} ch.)")
    ax0.set_xlabel("Symbol index $k$ ($F=200$)")
    ax0.set_ylabel("NMSE $\\|\\mathbf{H}_k-\\hat{\\mathbf{H}}_k\\|_F^2/\\|\\mathbf{H}_k\\|_F^2$")
    ax0.set_ylim(top=ax0.get_ylim()[1] * 3.5)
    ax0.grid(True, which="both", linestyle="--", alpha=0.45)
    ax0.legend(fontsize=7.6, ncol=2, loc="upper center")

    # Panel 2: Uncoded QPSK BER vs. SNR
    ax1 = axes[1]
    styles_m = {
        "perfect_csi": ("#1f77b4", "-.", "o", 2.2),
        "ga_kalman": ("#2ca02c", "--", "^", 2.0),
        "sb_kalman": ("#d62728", "-", "s", 2.2),
    }
    for m in METHODS:
        c, ls, mk, lw = styles_m[m]
        ax1.semilogy(snr_arr, np.clip(ber[m], 1e-6, 1.0), linestyle=ls, marker=mk,
                     color=c, lw=lw, ms=5.5, label=LABEL[m])
    ax1.set_title("(b) Uncoded QPSK BER vs. SNR")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("BER")
    ax1.set_ylim(1e-5, 1.0)
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.4, loc="lower left")

    # Panel 3: Frame-average NMSE vs. SNR
    ax2 = axes[2]
    for m in ("ga_kalman", "sb_kalman"):
        c, ls, mk, lw = styles_m[m]
        ax2.semilogy(snr_arr, mse[m], linestyle=ls, marker=mk,
                     color=c, lw=lw, ms=5.5, label=LABEL[m])
    ax2.set_title("(c) Frame-average channel NMSE vs. SNR")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("Frame-average NMSE")
    ax2.grid(True, which="both", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.4, loc="upper right")
    ax2.text(
        0.04, 0.06, "Note: Perfect CSI has NMSE $\\equiv 0$\n(cannot be shown on log scale)",
        transform=ax2.transAxes, fontsize=8.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
    )

    fig.suptitle("Exp. 1: 2x2 Dual-Pol MIMO Tracking Performance (OpenNTN NTN-CDL-C, h = 500 km)",
                 fontsize=12.0, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp1_fig2_tracking_performance.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr}
    out.update({f"ber_{m}": ber[m] for m in METHODS})
    out.update({f"mse_{m}": mse[m] for m in METHODS})
    for snr_t in traj_snrs:
        for m in ("ga_kalman", "sb_kalman"):
            out[f"traj_mse_{m}_{int(snr_t)}dB"] = traj[snr_t][m].mse_per_symbol.cpu().numpy()
    return out


# =============================================================================
# Experiment 2(a): LEO UPA -> single-antenna UT (NTN-CDL-C), 500 km vs 1000 km
# =============================================================================
def run_experiment_2a_leo_mmimo(
    device: str,
    snr_db_list: List[float],
    upa_side: int,
    batch_size: int,
    num_batches: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 2(a): LEO UPA downlink (Paper 1 Sec. IV). Figure (1): BER & NMSE vs. SNR."""
    print("\n" + "=" * 76)
    print(f"Experiment 2(a): LEO Downlink ({upa_side}x{upa_side} UPA -> 1-Ant UT, NTN-CDL-C, 20 GHz)")
    print("=" * 76)

    altitudes_km = [500, 1000]
    alt_color = {500: "tab:red", 1000: "tab:blue"}
    all_ber = {h: {m: np.zeros(len(snr_db_list)) for m in METHODS} for h in altitudes_km}
    all_mse = {h: {m: np.zeros(len(snr_db_list)) for m in METHODS} for h in altitudes_km}
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots

    for h_km in altitudes_km:
        configure_sionna(device, precision="single", seed=seed + h_km)
        ch_cfg = ChannelConfig(
            model_type="cdl", cdl_profile="C", carrier_frequency=20e9,
            satellite_height=h_km * 1e3, elevation_angle=30.0, k_factor_db=10.0,
            ut_speed_kmh=5.0, bs_rows=upa_side, bs_cols=upa_side,
            bs_polarization="single", bs_polarization_type="V",
            ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
            doppler_mode="doppler_aware", doppler_residual_ratio=0.005,
        )
        wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
        tracker = SBKalmanTracker(kalman_cfg)
        ut_fd = _ut_doppler(ch_cfg)
        print(
            f"\n  [h = {h_km} km] True Full Sat Doppler = {wrapper.full_sat_doppler_hz/1e3:.2f} kHz | "
            f"Doppler Est = Paper 2 Eqs. (6)-(12) (S={S_p} ZC pilots, ZERO oracle)"
        )
        for s_idx, snr_db in enumerate(snr_db_list):
            dop_mae = 0.0
            for _ in range(num_batches):
                H_full = wrapper.sample_channel(batch_size, S_p + frame_cfg.frame_length)
                H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
                bits_true, syms_true = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 1)
                A_est, q_est, init_st, est = _miso_init_and_paper2_doppler(
                    tracker, H_pil, H_true, snr_db, frame_cfg.symbol_duration_s, ut_fd
                )
                dop_mae += _doppler_mae_hz(
                    wrapper.full_sat_doppler_hz, est.nu_hat_hz, frame_cfg.symbol_duration_s
                ) / num_batches
                for m in METHODS:
                    res = tracker.run_miso_beamformed(
                        H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                        wrapper.calc_ber, A_est, q_var=q_est, mode=m, init_state=init_st,
                    )
                    all_ber[h_km][m][s_idx] += res.ber / num_batches
                    all_mse[h_km][m][s_idx] += res.avg_mse / num_batches
            print(
                f"    SNR={snr_db:4.1f} dB | BER: Perf={all_ber[h_km]['perfect_csi'][s_idx]:.2e}, "
                f"GA={all_ber[h_km]['ga_kalman'][s_idx]:.2e}, SB={all_ber[h_km]['sb_kalman'][s_idx]:.2e} | "
                f"NMSE: GA={all_mse[h_km]['ga_kalman'][s_idx]:.4f}, SB={all_mse[h_km]['sb_kalman'][s_idx]:.4f} | "
                f"P2 MAE={dop_mae:5.1f} Hz"
            )

    snr_arr = np.asarray(snr_db_list)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    ls_exp2 = {"perfect_csi": "-.", "ga_kalman": "--", "sb_kalman": "-"}
    for h_km in altitudes_km:
        c = alt_color[h_km]
        for m in METHODS:
            lw = 2.2 if m != "ga_kalman" else 1.9
            axes[0].semilogy(snr_arr, np.clip(all_ber[h_km][m], 1e-6, 1.0), ls_exp2[m],
                             marker=MARKER[m], color=c, lw=lw, ms=5.5,
                             label=f"{LABEL[m]}, h={h_km} km")
        for m in ("ga_kalman", "sb_kalman"):
            axes[1].semilogy(snr_arr, all_mse[h_km][m], ls_exp2[m], marker=MARKER[m],
                             color=c, lw=2.0, ms=5.5, label=f"{LABEL[m]}, h={h_km} km")
    axes[0].set_title(f"Exp. 2(a): BER vs. SNR ({upa_side}x{upa_side} UPA, Phase-Time LS Comp.)")
    axes[0].set_ylabel("Uncoded QPSK BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("Exp. 2(a): Channel NMSE vs. SNR (Phase-Time LS Comp.)")
    axes[1].set_ylabel("Frame-average NMSE")
    axes[1].text(
        0.04, 0.06, "Note: Perfect CSI has NMSE $\\equiv 0$\n(ideal lower bound; not plottable on log scale)",
        transform=axes[1].transAxes, fontsize=8.2, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
    )
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.0)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2a_fig1_ber_nmse_vs_snr.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr}
    for h_km in altitudes_km:
        for m in METHODS:
            out[f"ber_h{h_km}_{m}"] = all_ber[h_km][m]
            out[f"mse_h{h_km}_{m}"] = all_mse[h_km][m]
    return out


# =============================================================================
# Experiment 2(b): SB-Kalman complexity scaling
# =============================================================================
def run_experiment_2b_complexity(device: str, seed: int) -> Dict[str, np.ndarray]:
    """Exp. 2(b): SB-Kalman vs. Perfect CSI per-frame runtime & P_k memory, N_t = 2 ... 256."""
    print("\n" + "=" * 76)
    print(f"Experiment 2(b): SB-Kalman Complexity Scaling on {device} (F=200)")
    print("=" * 76)

    configs = [("1x1 dual-pol (N_t=2)", 1, 1, "dual"), ("2x2 UPA (N_t=4)", 2, 2, "single"),
               ("4x4 UPA (N_t=16)", 4, 4, "single"), ("8x8 UPA (N_t=64)", 8, 8, "single"),
               ("16x16 UPA (N_t=256)", 16, 16, "single")]
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots
    nt_list, time_list, time_perf_list, cov_list = [], [], [], []

    for label, rows, cols, pol in configs:
        configure_sionna(device, precision="single", seed=seed)
        ch_cfg = ChannelConfig(
            model_type="cdl", cdl_profile="C", satellite_height=500e3,
            bs_rows=rows, bs_cols=cols, bs_polarization=pol,
            bs_polarization_type="cross" if pol == "dual" else "V",
        )
        wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
        tracker = SBKalmanTracker(kalman_cfg)
        n_t = ch_cfg.num_tx_ant
        b_bench = 4
        H_full = wrapper.sample_channel(b_bench, S_p + frame_cfg.frame_length)
        H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
        bits_true, syms_true = wrapper.generate_qpsk_symbols(b_bench, frame_cfg.frame_length, 1)
        A_est, q_est, init_st, _ = _miso_init_and_paper2_doppler(
            tracker, H_pil, H_true, 10.0, frame_cfg.symbol_duration_s, _ut_doppler(ch_cfg)
        )

        def _run(mode: str):
            tracker.run_miso_beamformed(
                H_true, bits_true, syms_true, 10.0, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_est, q_est, mode=mode, init_state=init_st,
            )

        _run("sb_kalman")
        _run("perfect_csi")
        _sync_if_cuda(device)
        n_trials = 3 if n_t >= 256 else 5

        t0 = time.perf_counter()
        for _ in range(n_trials):
            _run("sb_kalman")
        _sync_if_cuda(device)
        elapsed_sb = (time.perf_counter() - t0) * 1e3 / (n_trials * b_bench)

        t0 = time.perf_counter()
        for _ in range(n_trials):
            _run("perfect_csi")
        _sync_if_cuda(device)
        elapsed_perf = (time.perf_counter() - t0) * 1e3 / (n_trials * b_bench)

        cov_kb = n_t * n_t * 8 / 1024.0
        nt_list.append(n_t)
        time_list.append(elapsed_sb)
        time_perf_list.append(elapsed_perf)
        cov_list.append(cov_kb)
        print(f"  {label:22s} | P_k {n_t:3d}x{n_t:<3d} ({cov_kb:8.2f} KB) | "
              f"SB-Kalman {elapsed_sb:7.2f} ms | Perfect CSI {elapsed_perf:6.2f} ms/frame")

    nt_arr, t_arr, tp_arr, cov_arr = map(np.asarray, (nt_list, time_list, time_perf_list, cov_list))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    axes[0].loglog(nt_arr, t_arr, color="#d62728", ls="-", marker="o", lw=2.3, ms=7, label=f"SB-Kalman ({device})")
    axes[0].loglog(nt_arr, tp_arr, color="#1f77b4", ls="-.", marker="^", lw=2.0, ms=6.5, label=f"Perfect CSI (no tracking, {device})")
    ref = t_arr[-1] * (nt_arr / nt_arr[-1]) ** 2
    axes[0].loglog(nt_arr, ref, color="#9467bd", linestyle=":", lw=1.8, label="$\\mathcal{O}(N_t^2)$ reference")
    axes[0].set_title("Exp. 2(b): Per-frame runtime vs. $N_t$ ($F=200$)")
    axes[0].set_ylabel("Wall-clock time per frame (ms)")
    axes[1].loglog(nt_arr, cov_arr, color="#2ca02c", ls="-", marker="s", lw=2.3, ms=7, label="SB-Kalman $\\mathbf{P}_k$ (complex64)")
    axes[1].set_title("Exp. 2(b): Covariance $\\mathbf{P}_k$ memory per user ($\\mathcal{O}(N_t^2)$)")
    axes[1].set_ylabel("Memory (KB)")
    axes[1].text(
        0.05, 0.72, "Note: Perfect CSI requires 0 KB\n(no Kalman covariance $\\mathbf{P}_k$)",
        transform=axes[1].transAxes, fontsize=8.4, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
    )
    for ax in axes:
        ax.set_xlabel("Number of satellite Tx antennas $N_t$")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2b_fig1_complexity_scaling.png", dpi=170)
    plt.close(fig)
    return {
        "nt": nt_arr,
        "time_sb_ms_per_frame": t_arr,
        "time_perf_ms_per_frame": tp_arr,
        "cov_kb": cov_arr,
    }


# =============================================================================
# Experiment 3: mMIMO + random system-level topologies (DenseUrban/Urban/SubUrban)
# =============================================================================
def run_experiment_3_random_mmimo(
    device: str,
    snr_db_list: List[float],
    upa_side: int,
    num_topologies: int,
    num_ut: int,
    num_drops: int,
    seed: int,
    snr_ref_db: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Exp. 3: Satellite UPA (mMIMO) with random OpenNTN system-level channels."""
    n_t = upa_side * upa_side
    print("\n" + "=" * 76)
    print(f"Experiment 3: Random-topology LEO mMIMO ({upa_side}x{upa_side}={n_t} Tx ant., "
          f"{num_ut} UTs/topology, DenseUrban/Urban/SubUrban)")
    print("=" * 76)

    scenarios = [("dense_urban", "Dense Urban"), ("urban", "Urban"), ("sub_urban", "Sub-Urban")]
    sc_color = {"dense_urban": "tab:red", "urban": "tab:blue", "sub_urban": "tab:green"}
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots
    tracker = SBKalmanTracker(kalman_cfg)
    snr_arr = np.asarray(snr_db_list)
    if snr_ref_db not in snr_db_list:
        raise ValueError("snr_ref_db must be one of snr_db_list")
    i_ref = snr_db_list.index(snr_ref_db)

    store: Dict[str, Dict[str, np.ndarray]] = {}
    for sc_idx, (sc, sc_name) in enumerate(scenarios):
        configure_sionna(device, precision="single", seed=seed + 100 * sc_idx)
        ch_cfg = ChannelConfig(
            model_type=sc, carrier_frequency=20e9, satellite_height=500e3,
            elevation_angle=30.0, bs_rows=upa_side, bs_cols=upa_side,
            bs_polarization="single", bs_polarization_type="V", bs_antenna_pattern="38.901",
            ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
            ut_antenna_pattern="omni", doppler_mode="doppler_aware",
            doppler_residual_ratio=0.005, num_ut=num_ut, ut_speed_min_kmh=0.0,
            ut_speed_max_kmh=120.0, indoor_probability=0.0, sys_los=None, point_bs_at_ut=True,
        )
        wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
        nmse = {m: [[] for _ in snr_db_list] for m in METHODS}
        berl = {m: [[] for _ in snr_db_list] for m in METHODS}
        speeds, los_l, nu_l = [], [], []
        dop_mae_snr = np.zeros(len(snr_db_list))
        t_start = time.perf_counter()
        for _ in range(num_drops):
            H_full = wrapper.sample_channel(num_topologies, S_p + frame_cfg.frame_length)
            H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
            info = wrapper.last_link_info  # Ground-truth telemetry ONLY (never fed to Kalman!)
            n_links = H_true.shape[0]
            bits_true, syms_true = wrapper.generate_qpsk_symbols(n_links, frame_cfg.frame_length, 1)
            for s_idx, snr_db in enumerate(snr_db_list):
                A_est, q_est, init_st, est = _miso_init_and_paper2_doppler(
                    tracker, H_pil, H_true, snr_db, frame_cfg.symbol_duration_s,
                    ut_max_doppler_hz=0.0,
                )
                dop_mae_snr[s_idx] += _doppler_mae_hz(
                    info["sat_doppler_hz"], est.nu_hat_hz, frame_cfg.symbol_duration_s
                ) / num_drops
                for m in METHODS:
                    res = tracker.run_miso_beamformed(
                        H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                        wrapper.calc_ber, A_est, q_var=q_est, mode=m, init_state=init_st,
                    )
                    nmse[m][s_idx].append(res.nmse_per_link.cpu().numpy())
                    berl[m][s_idx].append(res.ber_per_link.cpu().numpy())
            speeds.append(info["ut_speed_ms"].cpu().numpy() * 3.6)
            los_l.append(info["los"].cpu().numpy())
            nu_l.append(info["sat_doppler_hz"].cpu().numpy())
        d = {"speed_kmh": np.concatenate(speeds), "los": np.concatenate(los_l),
             "sat_doppler_hz": np.concatenate(nu_l), "doppler_mae_hz": dop_mae_snr}
        for m in METHODS:
            d[f"nmse_{m}"] = np.stack([np.concatenate(x) for x in nmse[m]])
            d[f"ber_{m}"] = np.stack([np.concatenate(x) for x in berl[m]])
        store[sc] = d
        print(f"  [{sc_name}] links={d['speed_kmh'].size}, LoS fraction={d['los'].mean():.2f}, "
              f"|nu_sat| in [{np.abs(d['sat_doppler_hz']).min()/1e3:.1f}, "
              f"{np.abs(d['sat_doppler_hz']).max()/1e3:.1f}] kHz (Phase-Time LS, ZERO oracle), "
              f"time={time.perf_counter()-t_start:.1f}s")
        for s_idx, snr_db in enumerate(snr_db_list):
            print(f"    SNR={snr_db:4.1f} dB | mean BER: "
                  + ", ".join(f"{m.split('_')[0]}={d[f'ber_{m}'][s_idx].mean():.2e}" for m in METHODS)
                  + " | mean NMSE: "
                  + ", ".join(f"{m.split('_')[0]}={d[f'nmse_{m}'][s_idx].mean():.4f}"
                              for m in ("ga_kalman", "sb_kalman"))
                  + f" | LS MAE={dop_mae_snr[s_idx]:6.1f} Hz")

    # ---- Fig. 1: BER vs SNR split into 3 clean panels (one per scenario, vivid colors) ----
    m_style = {
        "perfect_csi": ("#1f77b4", "-.", "o", 2.4),
        "ga_kalman": ("#2ca02c", "--", "^", 2.2),
        "sb_kalman": ("#d62728", "-", "s", 2.4),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), sharey=True)
    for ax, (sc, sc_name) in zip(axes, scenarios):
        d = store[sc]
        los_pct = 100.0 * d["los"].mean()
        for m in METHODS:
            c, ls, mk, lw = m_style[m]
            ax.semilogy(snr_arr, np.clip(d[f"ber_{m}"].mean(axis=1), 1e-6, 1.0),
                        linestyle=ls, marker=mk, color=c, lw=lw, ms=6.2, label=LABEL[m])
        ax.set_title(f"{sc_name} (LoS = {los_pct:.0f}%, {d['speed_kmh'].size} links)", fontsize=10.5)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylim(1e-5, 1.0)
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].set_ylabel("Uncoded QPSK BER (mean over links)")
    axes[0].legend(fontsize=8.8, loc="lower left")
    fig.suptitle(
        f"Exp. 3: Random-Topology LEO mMIMO BER vs. SNR ({upa_side}x{upa_side} UPA, OpenNTN System-Level)",
        fontsize=12.0, y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(RESULTS_DIR / "exp3_fig1_ber_vs_snr.png", dpi=170)
    plt.close(fig)

    # ---- Fig. 2: Mean NMSE vs Median NMSE across scenarios ----
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
    for sc, sc_name in scenarios:
        d, c = store[sc], sc_color[sc]
        for m in ("ga_kalman", "sb_kalman"):
            ls = "--" if m == "ga_kalman" else "-"
            lw = 2.0 if m == "ga_kalman" else 2.3
            axes[0].semilogy(snr_arr, d[f"nmse_{m}"].mean(axis=1), linestyle=ls, marker=MARKER[m],
                             color=c, lw=lw, ms=5.5, label=f"{LABEL[m]}, {sc_name}")
            axes[1].semilogy(snr_arr, np.median(d[f"nmse_{m}"], axis=1), linestyle=ls, marker=MARKER[m],
                             color=c, lw=lw, ms=5.5, label=f"{LABEL[m]}, {sc_name}")
    axes[0].set_title("(a) Mean channel NMSE vs. SNR (sensitive to NLoS tail)")
    axes[1].set_title("(b) Median channel NMSE vs. SNR (typical link performance)")
    axes[0].set_ylabel("Frame-average NMSE")
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.8, loc="upper right")
        ax.text(
            0.04, 0.06, "Note: Perfect CSI has NMSE $\\equiv 0$",
            transform=ax.transAxes, fontsize=8.0, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
        )
    fig.suptitle(f"Exp. 3: Random-Topology mMIMO Channel NMSE ({upa_side}x{upa_side} UPA)", fontsize=12.0, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp3_fig2_nmse_vs_snr.png", dpi=170)
    plt.close(fig)

    # ---- Fig. 3: Empirical CDF of per-link NMSE @ snr_ref ----
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for sc, sc_name in scenarios:
        d, c = store[sc], sc_color[sc]
        for m in ("ga_kalman", "sb_kalman"):
            ls = "--" if m == "ga_kalman" else "-"
            lw = 2.0 if m == "ga_kalman" else 2.3
            v = np.sort(d[f"nmse_{m}"][i_ref])
            ax.semilogx(v, np.arange(1, v.size + 1) / v.size, linestyle=ls, color=c, lw=lw,
                        label=f"{LABEL[m]}, {sc_name}")
    ax.set_title(f"Exp. 3: Empirical CDF of per-link NMSE (SNR = {snr_ref_db:.0f} dB, {upa_side}x{upa_side} UPA)")
    ax.set_xlabel("Per-link frame-average NMSE")
    ax.set_ylabel("CDF")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_fig3_statistics.png", dpi=170)
    plt.close(fig)

    # ---- Statistics table ----
    rows = []
    for sc, sc_name in scenarios:
        d = store[sc]
        for m in METHODS:
            nm, br = d[f"nmse_{m}"][i_ref], d[f"ber_{m}"][i_ref]
            rows.append({
                "scenario": sc_name, "method": LABEL[m], "links": nm.size,
                "los_frac": float(d["los"].mean()),
                "nmse_mean": float(nm.mean()), "nmse_median": float(np.median(nm)),
                "nmse_p5": float(np.percentile(nm, 5)), "nmse_p95": float(np.percentile(nm, 95)),
                "ber_mean": float(br.mean()), "ber_median": float(np.median(br)),
                "ber_p95": float(np.percentile(br, 95)),
                "frac_links_ber_gt_1e-2": float((br > 1e-2).mean()),
            })
    keys = list(rows[0].keys())
    with open(RESULTS_DIR / "exp3_statistics.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(RESULTS_DIR / "exp3_statistics.md", "w") as f:
        f.write(f"SNR = {snr_ref_db:.0f} dB, {upa_side}x{upa_side} UPA\n\n")
        f.write("| Scenario | Method | Links | LoS | NMSE mean | NMSE median | NMSE p5 | NMSE p95 "
                "| BER mean | BER median | BER p95 | P(BER>1e-2) |\n")
        f.write("|" + "---|" * 12 + "\n")
        for r in rows:
            nm_cells = ("— | — | — | —" if r["method"] == LABEL["perfect_csi"] else
                        f"{r['nmse_mean']:.4f} | {r['nmse_median']:.4f} | "
                        f"{r['nmse_p5']:.4f} | {r['nmse_p95']:.4f}")
            f.write(f"| {r['scenario']} | {r['method']} | {r['links']} | {r['los_frac']:.2f} | "
                    f"{nm_cells} | {r['ber_mean']:.2e} | {r['ber_median']:.2e} | "
                    f"{r['ber_p95']:.2e} | {r['frac_links_ber_gt_1e-2']:.3f} |\n")
    print("\n  Statistics @ SNR = %.0f dB written to exp3_statistics.md / .csv" % snr_ref_db)
    print(open(RESULTS_DIR / "exp3_statistics.md").read())

    out = {"snr_db": snr_arr}
    for sc, _ in scenarios:
        for k, v in store[sc].items():
            out[f"{sc}_{k}"] = v
    return out


# =============================================================================
# Experiment 4 (NEW): Paper 1 BB-Kalman verification on simple 2x2 MIMO
# =============================================================================
def run_experiment_4_bb_kalman_small_mimo(
    device: str,
    snr_db_list: List[float],
    batch_size: int,
    num_batches: int,
    seed: int,
    results_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Exp. 4: Paper 1 Block-Based (BB) Kalman verification on 2x2 dual-pol MIMO (NTN-CDL-C).

    Starts from the simple 2x2 communication structure (same OpenNTN CDL-C channel as Exp. 1)
    to verify BB-Kalman correctness before scaling to Massive MIMO:
    - Fig. 1: BER & NMSE vs. SNR comparing Perfect CSI, SB-Kalman (B=1), and BB-Kalman
      (B=2, 5, 10, 20) — reproducing Paper 1 Fig. 3 & Fig. 5 trends.
    - Fig. 2: Block-length tradeoff (BER vs. B, NMSE vs. B, Runtime & Updates vs. B)
      across B in {1, 2, 4, 5, 8, 10, 20, 40, 50, 100} — reproducing Paper 1 Fig. 4.
    """
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 76)
    print("Experiment 4: Paper 1 BB-Kalman Verification on 2x2 Dual-Pol MIMO (NTN-CDL-C)")
    print("=" * 76)

    configure_sionna(device, precision="single", seed=seed)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.001,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots

    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)
    ut_fd = _ut_doppler(ch_cfg)
    print(
        f"  fc=20 GHz | True Full Sat Doppler={wrapper.full_sat_doppler_hz/1e3:.2f} kHz | "
        f"Doppler Est=Paper 2 Eqs.(6)-(12) (S={S_p} ZC pilots, ZERO oracle)"
    )

    # --- Part A: SNR sweep comparing Perfect CSI, SB-Kalman (B=1), BB-Kalman (B=2,5,10,20) ---
    b_snr_list = [1, 2, 5, 10, 20]
    ber_perf = np.zeros(len(snr_db_list))
    ber_b = {B: np.zeros(len(snr_db_list)) for B in b_snr_list}
    mse_b = {B: np.zeros(len(snr_db_list)) for B in b_snr_list}
    dop_mae = np.zeros(len(snr_db_list))

    for s_idx, snr_db in enumerate(snr_db_list):
        for _ in range(num_batches):
            H_full = wrapper.sample_channel(batch_size, S_p + frame_cfg.frame_length)
            H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
            bits_true, syms_true = wrapper.generate_qpsk_symbols(batch_size, frame_cfg.frame_length, 2)
            A_est, q_sym, init_st, est = _mimo_init_and_paper2_doppler(
                tracker, H_pil, H_true, snr_db, frame_cfg.symbol_duration_s, ut_fd
            )
            dop_mae[s_idx] += _doppler_mae_hz(
                wrapper.full_sat_doppler_hz, est.nu_hat_hz, frame_cfg.symbol_duration_s
            ) / num_batches
            res_p = tracker.run_mimo_block_kalman(
                H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_est, block_size=1, mode="perfect_csi",
            )
            ber_perf[s_idx] += res_p.ber / num_batches
            for B in b_snr_list:
                q_blk = (q_sym * float(B ** 2)).clamp_min(1e-7)
                res = tracker.run_mimo_block_kalman(
                    H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                    wrapper.calc_ber, A_est, block_size=B, q_var=q_blk, mode="bb_kalman",
                    init_state=init_st,
                )
                ber_b[B][s_idx] += res.ber / num_batches
                mse_b[B][s_idx] += res.avg_mse / num_batches
        print(
            f"  SNR={snr_db:4.1f} dB | BER: Perf={ber_perf[s_idx]:.2e}, "
            + ", ".join(f"B={B}:{ber_b[B][s_idx]:.2e}" for B in b_snr_list)
            + " | NMSE: "
            + ", ".join(f"B={B}:{mse_b[B][s_idx]:.4f}" for B in (1, 5, 10))
            + f" | P2 MAE={dop_mae[s_idx]:5.1f} Hz"
        )

    snr_arr = np.asarray(snr_db_list)
    b_styles = {
        1: ("#c00000", "-", "s", 2.3, "SB-Kalman ($B=1$, 200 upd)"),
        2: ("#1f77b4", "--", "o", 2.0, "BB-Kalman ($B=2$, 100 upd)"),
        5: ("#0b6623", "-", "^", 2.3, "BB-Kalman ($B=5$, 40 upd)"),
        10: ("#9467bd", "-.", "d", 2.1, "BB-Kalman ($B=10$, 20 upd)"),
        20: ("#ff7f0e", ":", "v", 2.0, "BB-Kalman ($B=20$, 10 upd)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    axes[0].semilogy(snr_arr, np.clip(ber_perf, 1e-6, 1.0), color="#3b4cc0", ls="-.", marker="o", lw=2.3, ms=5.5,
                     label="Perfect CSI")
    for B in b_snr_list:
        c, ls, mk, lw, lbl = b_styles[B]
        axes[0].semilogy(snr_arr, np.clip(ber_b[B], 1e-6, 1.0), linestyle=ls, marker=mk,
                         color=c, lw=lw, ms=5.5, label=lbl)
        axes[1].semilogy(snr_arr, mse_b[B], linestyle=ls, marker=mk,
                         color=c, lw=lw, ms=5.5, label=lbl)
    axes[0].set_title("Exp. 4: 2x2 MIMO BER vs. SNR (Phase-Time LS Comp. SB vs. BB-Kalman)")
    axes[0].set_ylabel("Uncoded QPSK BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("Exp. 4: 2x2 MIMO NMSE vs. SNR (Phase-Time LS Comp. SB vs. BB-Kalman)")
    axes[1].set_ylabel("Frame-average NMSE")
    axes[1].text(
        0.04, 0.06, "Note: Perfect CSI has NMSE $\\equiv 0$\n(ideal lower bound; not plottable on log scale)",
        transform=axes[1].transAxes, fontsize=8.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
    )
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.0)
    plt.tight_layout()
    fig.savefig(out_dir / "exp4_fig1_bb_vs_sb_ber_nmse.png", dpi=170)
    plt.close(fig)

    # --- Part B: Block-length sweep (BER / NMSE / runtime speedup) ---
    b_sweep = [1, 2, 4, 5, 8, 10, 20, 40, 50, 100]
    sweep_snrs = [8.0, 12.0, 15.0]
    sweep_ber = {s: np.zeros(len(b_sweep)) for s in sweep_snrs}
    sweep_mse = {s: np.zeros(len(b_sweep)) for s in sweep_snrs}
    sweep_ms = np.zeros(len(b_sweep))

    H_sw_full = wrapper.sample_channel(batch_size * 2, S_p + frame_cfg.frame_length)
    H_sw_pil, H_sw = H_sw_full[:, :S_p], H_sw_full[:, S_p:]
    bits_sw, syms_sw = wrapper.generate_qpsk_symbols(batch_size * 2, frame_cfg.frame_length, 2)
    sw_prep = {
        s_db: _mimo_init_and_paper2_doppler(
            tracker, H_sw_pil, H_sw, s_db, frame_cfg.symbol_duration_s, ut_fd
        )
        for s_db in sweep_snrs
    }
    print("\n  [Block-Length Tradeoff Sweep (F=200, Phase-Time LS Doppler Comp.)]")
    for b_idx, B in enumerate(b_sweep):
        for s_db in sweep_snrs:
            A_s, q_s, init_s, _ = sw_prep[s_db]
            q_blk = (q_s * float(B ** 2)).clamp_min(1e-7)
            res = tracker.run_mimo_block_kalman(
                H_sw, bits_sw, syms_sw, s_db, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_s, block_size=B, q_var=q_blk, mode="bb_kalman",
                init_state=init_s,
            )
            sweep_ber[s_db][b_idx] = res.ber
            sweep_mse[s_db][b_idx] = res.avg_mse
        # Wall-clock timing at SNR = 15 dB
        A_15, q_15, init_15, _ = sw_prep[15.0]
        q_blk15 = (q_15 * float(B ** 2)).clamp_min(1e-7)
        _sync_if_cuda(device)
        n_rep = 3
        t0 = time.perf_counter()
        for _ in range(n_rep):
            tracker.run_mimo_block_kalman(
                H_sw, bits_sw, syms_sw, 15.0, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_15, block_size=B, q_var=q_blk15, mode="bb_kalman",
                init_state=init_15,
            )
        _sync_if_cuda(device)
        sweep_ms[b_idx] = (time.perf_counter() - t0) * 1e3 / (n_rep * H_sw.shape[0])
        print(
            f"    B={B:3d} ({200//B:3d} upd) | BER@12dB={sweep_ber[12.0][b_idx]:.2e}, "
            f"BER@15dB={sweep_ber[15.0][b_idx]:.2e} | NMSE@15dB={sweep_mse[15.0][b_idx]:.4f} | "
            f"Time={sweep_ms[b_idx]:.3f} ms/frame"
        )

    b_arr = np.asarray(b_sweep)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))
    snr_sty = {8.0: ("tab:orange", "--", "^"), 12.0: ("tab:blue", "-.", "o"), 15.0: ("#c00000", "-", "s")}
    for s_db in sweep_snrs:
        c, ls, mk = snr_sty[s_db]
        ber_sb_ref = float(np.clip(sweep_ber[s_db][0], 1e-5, 1.0))
        mse_sb_ref = float(sweep_mse[s_db][0])
        axes[0].semilogy(b_arr, np.clip(sweep_ber[s_db], 1e-5, 1.0), linestyle=ls, marker=mk,
                         color=c, lw=2.2, ms=5.5, label=f"BB-Kalman ({s_db:.0f} dB)")
        axes[0].axhline(ber_sb_ref, color=c, linestyle=":", lw=1.7, alpha=0.85,
                        label=f"SB-Kalman ref ({s_db:.0f} dB)")
        axes[1].semilogy(b_arr, sweep_mse[s_db], linestyle=ls, marker=mk,
                         color=c, lw=2.2, ms=5.5, label=f"BB-Kalman ({s_db:.0f} dB)")
        axes[1].axhline(mse_sb_ref, color=c, linestyle=":", lw=1.7, alpha=0.85,
                        label=f"SB-Kalman ref ({s_db:.0f} dB)")
    axes[0].set_title("(a) BER vs. block length $B$ (with SB-Kalman ref)")
    axes[0].set_ylabel("Uncoded QPSK BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("(b) Channel NMSE vs. block length $B$ (with SB-Kalman ref)")
    axes[1].set_ylabel("Frame-average NMSE")
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xticks(b_sweep, [str(b) for b in b_sweep])
        ax.set_xlabel("Block length $B$ (symbols)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.3, ncol=2, loc="upper left")

    ax2 = axes[2]
    ax2.plot(b_arr, sweep_ms, "r-o", lw=2.2, ms=6, label=f"Runtime ({device})")
    ax2.set_xscale("log")
    ax2.set_xticks(b_sweep, [str(b) for b in b_sweep])
    ax2.set_xlabel("Block length $B$ (symbols)")
    ax2.set_ylabel("Wall-clock time per frame (ms)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.grid(True, which="both", linestyle="--", alpha=0.45)
    ax2.set_title("(c) Runtime & tracking updates ($F/B$) vs. $B$")
    ax2_r = ax2.twinx()
    ax2_r.semilogy(b_arr, 200.0 / b_arr, "b--s", lw=1.8, ms=5, label="Updates per frame ($F/B$)")
    ax2_r.set_ylabel("Kalman updates per frame ($F/B$)", color="tab:blue")
    ax2_r.tick_params(axis="y", labelcolor="tab:blue")
    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_l + lines_r, labels_l + labels_r, fontsize=8.2, loc="upper right")

    fig.suptitle("Exp. 4: BB-Kalman Block-Length Tradeoff on 2x2 Dual-Pol MIMO (NTN-CDL-C, h = 500 km)",
                 fontsize=12.0, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp4_fig2_block_length_tradeoff.png", dpi=170)
    plt.close(fig)

    out = {
        "snr_db": snr_arr, "ber_perfect_csi": ber_perf,
        "b_sweep": b_arr, "sweep_ms_per_frame": sweep_ms,
    }
    for B in b_snr_list:
        out[f"ber_B{B}"] = ber_b[B]
        out[f"mse_B{B}"] = mse_b[B]
    for s_db in sweep_snrs:
        out[f"sweep_ber_{int(s_db)}dB"] = sweep_ber[s_db]
        out[f"sweep_mse_{int(s_db)}dB"] = sweep_mse[s_db]
    return out


# =============================================================================
# Experiment 5 (NEW): Paper 1 Fig. 5 — MSE vs. SNR on Random-Topology mMIMO
# =============================================================================
def run_experiment_5_mmimo_random_bb_mse_vs_snr(
    device: str,
    snr_db_list: List[float],
    upa_side: int,
    num_topologies: int,
    num_ut: int,
    num_drops: int,
    seed: int,
    snr_ref_db: float = 10.0,
    results_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Exp. 5: Paper 1 Fig. 5 (MSE vs. SNR) on OpenNTN random-topology mMIMO.

    Mirrors Exp. 3's OpenNTN 3GPP TR 38.811 system-level random-topology setup
    (SubUrban, gen_single_sector_topology + pointed_at_the_ut, random UT positions,
    random UT speeds [0, 30] km/h, random LoS/NLoS, random orbital azimuth) with
    0.1% ephemeris-assisted residual Doppler, comparing SB-Kalman (B=1) against
    BB-Kalman (B=5, 10, 20, 40, 50, 100) across SNR = 0..20 dB.
    """
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    n_t = upa_side * upa_side
    b_list = [1, 5, 10, 20, 40, 50, 100]
    print("\n" + "=" * 76)
    print(f"Experiment 5: Paper 1 Fig. 5 — MSE vs. SNR on Random-Topology mMIMO "
          f"({upa_side}x{upa_side}={n_t} UPA, SubUrban)")
    print("=" * 76)

    configure_sionna(device, precision="single", seed=seed + 500)
    ch_cfg = ChannelConfig(
        model_type="sub_urban", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, bs_rows=upa_side, bs_cols=upa_side,
        bs_polarization="single", bs_polarization_type="V", bs_antenna_pattern="38.901",
        ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
        ut_antenna_pattern="omni", doppler_mode="doppler_aware",
        doppler_residual_ratio=0.001, num_ut=num_ut, ut_speed_min_kmh=0.0,
        ut_speed_max_kmh=30.0, indoor_probability=0.0, sys_los=None, point_bs_at_ut=True,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=200)
    kalman_cfg = KalmanConfig(block_size=1, a_mode="paper2_ls", num_doppler_pilots=15, init_csi_mode="pilot_ls")
    S_p = kalman_cfg.num_doppler_pilots
    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = SBKalmanTracker(kalman_cfg)

    snr_arr = np.asarray(snr_db_list)
    i_ref = snr_db_list.index(snr_ref_db)

    nmse_store = {B: [[] for _ in snr_db_list] for B in b_list}
    ber_store = {B: [[] for _ in snr_db_list] for B in b_list}
    ber_perf_store = [[] for _ in snr_db_list]
    los_list = []
    dop_mae = np.zeros(len(snr_db_list))
    time_ms = {B: 0.0 for B in b_list}
    total_links = 0

    for _ in range(num_drops):
        H_full = wrapper.sample_channel(num_topologies, S_p + frame_cfg.frame_length)
        H_pil, H_true = H_full[:, :S_p], H_full[:, S_p:]
        info = wrapper.last_link_info  # Ground-truth telemetry ONLY (never fed to Kalman!)
        n_links = H_true.shape[0]
        total_links += n_links
        los_list.append(info["los"].cpu().numpy())
        bits_true, syms_true = wrapper.generate_qpsk_symbols(n_links, frame_cfg.frame_length, 1)

        for s_idx, snr_db in enumerate(snr_db_list):
            A_est, q_sym, init_st, est = _miso_init_and_paper2_doppler(
                tracker, H_pil, H_true, snr_db, frame_cfg.symbol_duration_s,
                ut_max_doppler_hz=0.0,
            )
            dop_mae[s_idx] += _doppler_mae_hz(
                info["sat_doppler_hz"], est.nu_hat_hz, frame_cfg.symbol_duration_s
            ) / num_drops
            res_p = tracker.run_miso_block_kalman(
                H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                wrapper.calc_ber, A_est, block_size=1, mode="perfect_csi",
            )
            ber_perf_store[s_idx].append(res_p.ber_per_link.cpu().numpy())
            for B in b_list:
                q_blk = (q_sym * float(B ** 2)).clamp_min(1e-7)
                _sync_if_cuda(device)
                t0 = time.perf_counter()
                res = tracker.run_miso_block_kalman(
                    H_true, bits_true, syms_true, snr_db, wrapper.hard_detect_qpsk,
                    wrapper.calc_ber, A_est, block_size=B, q_var=q_blk, mode="bb_kalman",
                    init_state=init_st,
                )
                _sync_if_cuda(device)
                if s_idx == i_ref:
                    time_ms[B] += (time.perf_counter() - t0) * 1e3
                nmse_store[B][s_idx].append(res.nmse_per_link.cpu().numpy())
                ber_store[B][s_idx].append(res.ber_per_link.cpu().numpy())

    los_all = np.concatenate(los_list)
    ber_perf = np.array([np.concatenate(x).mean() for x in ber_perf_store])
    nmse_mat = {B: np.stack([np.concatenate(x) for x in nmse_store[B]]) for B in b_list}  # [S, L]
    ber_mat = {B: np.stack([np.concatenate(x) for x in ber_store[B]]) for B in b_list}
    for B in b_list:
        time_ms[B] /= float(total_links)

    print(f"  [SubUrban Random Topologies] total links={total_links}, LoS={los_all.mean():.2f} "
          f"(Phase-Time LS Doppler Comp., S={S_p} ZC pilots, ZERO oracle)")
    for s_idx, snr_db in enumerate(snr_db_list):
        print(
            f"    SNR={snr_db:4.1f} dB | mean NMSE: "
            + ", ".join(f"B={B}:{nmse_mat[B][s_idx].mean():.4f}" for B in b_list)
            + f" | LS MAE={dop_mae[s_idx]:5.1f} Hz"
        )

    # ---- Fig. 1: Mean NMSE vs. SNR & BER vs. SNR (vivid colors, no black/grey lines) ----
    styles_5 = {
        1: ("#e31a8c", "-", "s", 2.4, "SB-Kalman ($B=1$, 200 upd)"),
        5: ("#1f77b4", "--", "o", 2.1, "BB-Kalman ($B=5$, 40 upd)"),
        10: ("#2ca02c", "-", "^", 2.3, "BB-Kalman ($B=10$, 20 upd)"),
        20: ("#d62728", "-.", "d", 2.2, "BB-Kalman ($B=20$, 10 upd)"),
        40: ("#9467bd", "--", "v", 2.0, "BB-Kalman ($B=40$, 5 upd)"),
        50: ("#ff7f0e", ":", "p", 2.1, "BB-Kalman ($B=50$, 4 upd)"),
        100: ("#a65628", ":", "x", 2.1, "BB-Kalman ($B=100$, 2 upd)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.3))
    for B in b_list:
        c, ls, mk, lw, lbl = styles_5[B]
        axes[0].semilogy(snr_arr, nmse_mat[B].mean(axis=1), linestyle=ls, marker=mk,
                         color=c, lw=lw, ms=5.5, label=lbl)
    axes[0].set_title(f"(a) Channel NMSE vs. SNR — Phase-Time LS Comp. ({upa_side}x{upa_side} UPA)")
    axes[0].set_ylabel("Mean Frame-Average NMSE")
    axes[0].text(
        0.04, 0.06, "Note: Perfect CSI has NMSE $\\equiv 0$\n(not plottable on log scale)",
        transform=axes[0].transAxes, fontsize=8.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f4f4", edgecolor="#bbbbbb"),
    )

    axes[1].semilogy(snr_arr, np.clip(ber_perf, 1e-6, 1.0), color="#00a8b5", linestyle="-.",
                     marker="o", lw=2.2, ms=5.5, label="Perfect CSI")
    for B in b_list:
        c, ls, mk, lw, lbl = styles_5[B]
        axes[1].semilogy(snr_arr, np.clip(ber_mat[B].mean(axis=1), 1e-6, 1.0), linestyle=ls,
                         marker=mk, color=c, lw=lw, ms=5.5, label=lbl)
    axes[1].set_title(f"(b) Uncoded QPSK BER vs. SNR ({total_links} random links, LoS={100*los_all.mean():.0f}%)")
    axes[1].set_ylabel("Mean Uncoded QPSK BER")
    axes[1].set_ylim(1e-5, 1.0)

    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.8, loc="upper right" if ax is axes[0] else "lower left")

    fig.suptitle(
        f"Exp. 5: Random-Topology mMIMO BB vs. SB-Kalman with Phase-Time LS Doppler Comp. ({upa_side}x{upa_side} UPA)",
        fontsize=11.4, y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp5_fig1_mmimo_random_mse_vs_snr.png", dpi=170)
    plt.close(fig)

    # ---- Statistics summary at SNR = snr_ref_db ----
    rows = []
    for B in b_list:
        nm, br = nmse_mat[B][i_ref], ber_mat[B][i_ref]
        rows.append({
            "block_size": B, "updates_per_frame": 200 // B,
            "nmse_mean": float(nm.mean()), "nmse_median": float(np.median(nm)),
            "nmse_p95": float(np.percentile(nm, 95)),
            "ber_mean": float(br.mean()),
            "time_ms_per_frame": float(time_ms[B]),
            "speedup_vs_sb": float(time_ms[1] / time_ms[B]),
        })
    keys = list(rows[0].keys())
    with open(out_dir / "exp5_statistics.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(out_dir / "exp5_statistics.md", "w") as f:
        f.write(f"SNR = {snr_ref_db:.0f} dB, {upa_side}x{upa_side} UPA, SubUrban ({total_links} links)\n\n")
        f.write("| Block $B$ | Updates $F/B$ | NMSE mean | NMSE median | NMSE p95 | BER mean | Time (ms/frame) | Speedup |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['block_size']} | {r['updates_per_frame']} | {r['nmse_mean']:.4f} | "
                    f"{r['nmse_median']:.4f} | {r['nmse_p95']:.4f} | {r['ber_mean']:.2e} | "
                    f"{r['time_ms_per_frame']:.2f} | {r['speedup_vs_sb']:.1f}x |\n")
    print("\n  Exp. 5 Statistics @ SNR = %.0f dB:" % snr_ref_db)
    print(open(out_dir / "exp5_statistics.md").read())

    out = {"snr_db": snr_arr, "ber_perfect_csi": ber_perf, "los": los_all}
    for B in b_list:
        out[f"nmse_B{B}"] = nmse_mat[B]
        out[f"ber_B{B}"] = ber_mat[B]
        out[f"time_ms_B{B}"] = np.array(time_ms[B])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="SB-Kalman & BB-Kalman on OpenNTN + Sionna 2")
    parser.add_argument("--device", type=str, default="auto",
                        help="'auto' (CUDA RTX GPU if available, else CPU), 'cpu', or 'cuda:0'.")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' for fast CPU verification; 'full' for GPU Monte Carlo.")
    parser.add_argument("--upa-side", type=int, default=None,
                        help="UPA side Nx=Ny for Exp. 2(a) / 3 / 5 (default 4/8/8 quick, 16 full).")
    parser.add_argument("--exps", type=str, default="1,2,3,4,5", help="Comma list, e.g. '4,5'.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    exps = {int(e) for e in args.exps.split(",") if e.strip()}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = configure_sionna(args.device, precision="single", seed=args.seed)
    env = collect_environment(device)
    print("Environment:", json.dumps(env, indent=2))
    with open(RESULTS_DIR / "environment.json", "w") as f:
        json.dump(env, f, indent=2)

    snr_db_list = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    snr_db_list_3 = [0.0, 5.0, 10.0, 15.0, 20.0]
    if args.mode == "quick":
        exp1_batch, exp1_nb = 64, 3
        exp2_batch, exp2_nb = 48, 3
        upa2 = args.upa_side or 4
        upa3, exp3_topo, exp3_ut, exp3_drops = args.upa_side or 8, 16, 4, 2
        exp4_batch, exp4_nb = 64, 3
        upa5, exp5_topo, exp5_ut, exp5_drops = args.upa_side or 8, 16, 4, 2
    else:
        exp1_batch, exp1_nb = 256, 10
        exp2_batch, exp2_nb = 128, 8
        upa2 = args.upa_side or 16
        upa3, exp3_topo, exp3_ut, exp3_drops = args.upa_side or 16, 32, 4, 8
        exp4_batch, exp4_nb = 256, 10
        upa5, exp5_topo, exp5_ut, exp5_drops = args.upa_side or 16, 32, 4, 4

    results = {}
    t0 = time.perf_counter()
    if 1 in exps:
        results.update({f"exp1_{k}": v for k, v in run_experiment_1_small_mimo(
            device, snr_db_list, exp1_batch, exp1_nb, args.seed).items()})
    if 2 in exps:
        results.update({f"exp2a_{k}": v for k, v in run_experiment_2a_leo_mmimo(
            device, snr_db_list, upa2, exp2_batch, exp2_nb, args.seed).items()})
        results.update({f"exp2b_{k}": v for k, v in run_experiment_2b_complexity(
            device, args.seed).items()})
    if 3 in exps:
        results.update({f"exp3_{k}": v for k, v in run_experiment_3_random_mmimo(
            device, snr_db_list_3, upa3, exp3_topo, exp3_ut, exp3_drops, args.seed).items()})
    if 4 in exps:
        results.update({f"exp4_{k}": v for k, v in run_experiment_4_bb_kalman_small_mimo(
            device, snr_db_list, exp4_batch, exp4_nb, args.seed).items()})
    if 5 in exps:
        results.update({f"exp5_{k}": v for k, v in run_experiment_5_mmimo_random_bb_mse_vs_snr(
            device, snr_db_list, upa5, exp5_topo, exp5_ut, exp5_drops, args.seed).items()})

    np.savez(RESULTS_DIR / f"sb_kalman_results_{args.mode}.npz", **results)
    print(f"\nTotal time {time.perf_counter()-t0:.1f}s. Figures and results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
