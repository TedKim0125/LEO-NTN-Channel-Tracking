"""Unified Uplink mMIMO-OFDM Symbol-by-Symbol Kalman & EKF Tracking Experiments (OpenNTN + Sionna 2).

All experiments (Exp. 1-3) run symbol-by-symbol on the 3GPP TR 38.811 OpenNTN NTN-CDL-C
**Uplink** mMIMO-OFDM system model (2 GHz, 600 km, 16x16 UPA, K=10 single-antenna UTs,
f_s=60 kHz, S=15 Zadoff-Chu pilots + 75 16-QAM data = 90 OFDM symbols, uncompensated
LEO Doppler, offline left pseudo-inverse beamspace decoupling A^dagger), comparing:
  `PB-MMSE`, `PB-Kalman`, `DD-MMSE`, `Soft-EM`, `DD-Kalman`, `GA-Kalman`, and `EKF`
  (plus `Perfect CSI` bound on BER/SER):

  - Exp. 1   : Uplink tracking trajectory (de-rotated complex plane), per-symbol NMSE,
               16-QAM BER/SER, and frame-average NMSE vs. SNR.
  - Exp. 2(a): Uplink orbital altitude comparison (H = 600 km vs. 1000 km).
  - Exp. 2(b): Uplink UPA array complexity scaling (M = 4x4, 8x8, 12x12, 16x16 UPA).
  - Exp. 3   : Random multi-UT Uplink topology statistics — empirical CDF & tail
               percentiles (p5 / median / mean / p95) at SNR = 5 dB.

All plots strictly use vivid non-black color palettes and methodology-only naming.

Usage (from repository root):
    python -m leo_channel_tracking.run_project --stage kalman --mode quick --device auto
    python -m leo_channel_tracking.kalman.exp_kalman --exps 1,2,3 --mode quick --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..doppler_aided.config import Paper2Config
from ..doppler_aided.estimators import (
    Paper2Estimators,
    compute_doppler_mae,
    compute_nmse,
    conditional_16qam_ber_ser,
    kalman_beamspace_tracker,
)
from ..doppler_aided.openntn_channel import OpenNTNPaper2Channel
from ..doppler_aided.residual_doppler import amplitude_phase_ekf, ut_differential_power
from .channel_wrapper import resolve_device

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "kalman"


def _sync_if_cuda(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_16qam_bit_lut(ch: OpenNTNPaper2Channel) -> torch.Tensor:
    """Build exact [16, 4] bit lookup table aligned with `ch.xi_16qam` order."""
    m = ch.cfg.num_bits_per_symbol
    vals = torch.arange(1 << m, device=ch.device, dtype=torch.long)
    bits_all = torch.stack([(vals >> (m - 1 - b)) & 1 for b in range(m)], dim=-1).to(ch.rdtype)
    pts = ch.mapper(bits_all.reshape(1, -1)).reshape(-1).to(ch.cdtype)
    idx_match = (ch.xi_16qam[:, None] - pts[None, :]).abs().argmin(dim=-1)
    return bits_all[idx_match]


def _detect_16qam_syms_and_bits(
    y_d: torch.Tensor,
    h_d: torch.Tensor,
    sig2: torch.Tensor,
    xi: torch.Tensor,
    bit_lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MMSE scalar equalization + minimum-distance 16-QAM symbol & Gray bit detection."""
    y64 = y_d.to(torch.complex128)
    h64 = h_d.to(torch.complex128)
    s2 = sig2.to(torch.float64)[:, None]
    xi64 = xi.to(torch.complex128)
    x_eq = (h64.conj() / (h64.abs().square() + s2)) * y64
    idx = (x_eq[:, :, None] - xi64[None, None, :]).abs().argmin(dim=-1)
    return xi64[idx].to(y_d.dtype), bit_lut[idx]


def _syms_to_bits(x_hat: torch.Tensor, xi: torch.Tensor, bit_lut: torch.Tensor) -> torch.Tensor:
    idx = (x_hat[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)
    return bit_lut[idx]


def _calc_ber(bits_true: torch.Tensor, bits_hat: torch.Tensor) -> float:
    return float((bits_true != bits_hat).float().mean().item())


def _per_link_nmse(h_true: torch.Tensor, h_hat: torch.Tensor) -> np.ndarray:
    num = (h_true - h_hat).abs().square().sum(dim=-1)
    den = h_true.abs().square().sum(dim=-1).clamp_min(1e-18)
    return (num / den).cpu().numpy()


def _per_symbol_nmse(h_true: torch.Tensor, h_hat: torch.Tensor) -> np.ndarray:
    num = (h_true - h_hat).abs().square().sum(dim=0)
    den = h_true.abs().square().sum(dim=0).clamp_min(1e-18)
    return (num / den).cpu().numpy()


def _per_link_ber(bits_true: torch.Tensor, bits_hat: torch.Tensor) -> np.ndarray:
    return (bits_true != bits_hat).float().reshape(bits_true.shape[0], -1).mean(dim=-1).cpu().numpy()


def collect_environment(device: str) -> Dict[str, str]:
    """Software / hardware environment used for the run."""
    def _ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "n/a"

    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "sionna": _ver("sionna-no-rt") if _ver("sionna") == "n/a" else _ver("sionna"),
        "openntn": _ver("openntn"),
        "numpy": np.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "none",
        "link_direction": "uplink symbol-by-symbol (2 GHz, 600 km, 16x16 UPA, K=10 UTs, OFDM 60 kHz, 16-QAM)",
    }


def _make_uplink_cfg(
    satellite_height_km: float = 600.0,
    upa_side: int = 16,
    snr_db_list: Optional[Tuple[float, ...]] = None,
) -> Paper2Config:
    """Build Uplink mMIMO-OFDM config with exact orbit-dependent max Doppler scaling."""
    Re = 6371.0
    v_ratio = math.sqrt((Re + 600.0) / (Re + satellite_height_km))
    los_ratio = (Re + 600.0) / (Re + satellite_height_km)
    max_dop = 48e3 * v_ratio * los_ratio
    kwargs = dict(
        satellite_height_km=satellite_height_km,
        max_sat_doppler_hz=max_dop,
        upa_mx=upa_side,
        upa_my=upa_side,
        channel_backend="openntn_cdl",
    )
    if snr_db_list is not None:
        kwargs["snr_db_list"] = snr_db_list
    return Paper2Config(**kwargs)


# =============================================================================
# Experiment 1: Uplink Tracking Trajectory, Per-Symbol NMSE & SNR Sweep
# =============================================================================
@torch.no_grad()
def run_experiment_1_uplink_tracking(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 1: Uplink symbol-by-symbol channel tracking trajectory & SNR performance."""
    print("\n" + "=" * 78)
    print("Experiment 1: Uplink Symbol-by-Symbol Channel Tracking (2 GHz, 600 km, 16x16 UPA, K=10, 16-QAM)")
    print("=" * 78)

    cfg = _make_uplink_cfg(600.0, 16)
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
    bit_lut = _build_16qam_bit_lut(ch)

    T_sd = cfg.ofdm_symbol_duration_s
    S = cfg.num_pilots
    S_tot = cfg.frame_length
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
    nu_refs = [est.reference_doppler(b.h_true.reshape(-1, S_tot)) for b in batches]

    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(num_batches * batch_size, cfg.num_ut).reshape(num_batches, -1)

    # --- Part A: Shared channel realization across 3 SNRs (0, 5, 10 dB) ---
    traj_snrs = [0.0, 5.0, 10.0]
    b0 = batches[0]
    N0 = b0.h_true.shape[0] * b0.h_true.shape[1]
    h0_ref = b0.h_true.reshape(N0, S_tot)
    xp0 = b0.x_pilots.reshape(N0, S)
    xd0 = b0.x_data.reshape(N0, cfg.num_data_symbols)
    nu0_ref = nu_refs[0]
    cand = (nu0_ref.abs() > 12e3) & (nu0_ref.abs() < 21e3)
    pick = int(torch.nonzero(cand, as_tuple=False)[0].item()) if cand.any() else 0

    t_all = torch.arange(1, S_tot + 1, device=device, dtype=torch.float64) * T_sd
    derot_pick = torch.exp(-1j * 2.0 * math.pi * nu0_ref[pick] * t_all)
    z_true = (h0_ref[pick].to(torch.complex128) * derot_pick).cpu().numpy()

    traj_res = {}
    for snr_t in traj_snrs:
        yt, s2 = ch.add_awgn_and_decouple(b0, snr_t)
        yf, s2f = yt.reshape(N0, S_tot), s2.reshape(N0)
        st1 = est.stage1_pb_mmse(yf, xp0, s2f)
        res_pb = kalman_beamspace_tracker(yf, xp0, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman")
        res_dd = kalman_beamspace_tracker(yf, xp0, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman")
        res_ga = kalman_beamspace_tracker(yf, xp0, xd0, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman")
        res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, b0.beta_norm.flatten(), ut_hz2[0])
        traj_res[snr_t] = {
            "pb": res_pb,
            "dd": res_dd,
            "ga": res_ga,
            "ekf": res_ekf,
            "nmse_pb": compute_nmse(h0_ref, res_pb.h_hat_all),
            "nmse_dd": compute_nmse(h0_ref, res_dd.h_hat_all),
            "nmse_ga": compute_nmse(h0_ref, res_ga.h_hat_all),
            "nmse_ekf": compute_nmse(h0_ref, res_ekf.h_hat_all),
            "sym_pb": _per_symbol_nmse(h0_ref, res_pb.h_hat_all),
            "sym_dd": _per_symbol_nmse(h0_ref, res_dd.h_hat_all),
            "sym_ga": _per_symbol_nmse(h0_ref, res_ga.h_hat_all),
            "sym_ekf": _per_symbol_nmse(h0_ref, res_ekf.h_hat_all),
        }

    # Fig. 1: Complex-plane tracking trajectory (de-rotated by true Doppler, vivid colors)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.1), sharex=True, sharey=True, dpi=170)
    for ax, snr_t in zip(axes, traj_snrs):
        r = traj_res[snr_t]
        z_pb = (r["pb"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        z_dd = (r["dd"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        z_ga = (r["ga"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        z_ekf = (r["ekf"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        ax.plot(z_true.real, z_true.imag, color="#00A8B5", ls="-", lw=1.8, alpha=0.85, zorder=2, label="True OpenNTN uplink channel")
        ax.plot(z_pb.real, z_pb.imag, color="#A65628", ls="--", lw=1.8, alpha=0.88, zorder=3, label="PB-Kalman")
        ax.plot(z_ga.real, z_ga.imag, color="#009E73", ls=":", lw=2.0, alpha=0.92, zorder=4, label="GA-Kalman")
        ax.plot(z_dd.real, z_dd.imag, color="#006ABD", ls="-.", lw=2.1, alpha=0.95, zorder=5, label="DD-Kalman")
        ax.plot(z_ekf.real, z_ekf.imag, color="#D43D0B", ls="-", lw=2.1, zorder=6, label="EKF")
        ax.plot(z_true.real[0], z_true.imag[0], "o", color="#9467BD", ms=6.0, zorder=7)
        ax.set_title(
            f"SNR = {snr_t:.0f} dB\nNMSE: PB-KF={r['nmse_pb']:.4f}, DD-KF={r['nmse_dd']:.4f}, EKF={r['nmse_ekf']:.4f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Re{h} (Doppler de-rotated)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Im{h} (Doppler de-rotated)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.8, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(
        f"Exp. 1: Uplink Symbol-by-Symbol Channel Tracking Trajectory (True Doppler = {nu0_ref[pick].item()/1e3:+.2f} kHz, "
        "OpenNTN NTN-CDL-C, 16x16 UPA)",
        fontsize=11.3, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    fig.savefig(RESULTS_DIR / "exp1_fig1_tracking_trajectory.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # --- Part B: Full SNR sweep (-5 .. 10 dB) ---
    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    keys = ["perfect_csi", "pb_ls", "pb_kalman", "dd_leg", "em_leg", "dd_kalman", "ga_kalman", "ekf"]
    ber = {k: np.zeros(n_snr) for k in keys}
    ser = {k: np.zeros(n_snr) for k in keys}
    nmse = {k: np.zeros(n_snr) for k in keys if k != "perfect_csi"}
    dop_mae = np.zeros(n_snr)

    for s_idx, snr_db in enumerate(snr_list):
        for b_idx, batch in enumerate(batches):
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, cfg.num_data_symbols)
            bd = batch.bits_data.reshape(N, cfg.num_data_symbols, 4)
            nu_ref = nu_refs[b_idx]

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
            yd = yf[:, S:]

            st1 = est.stage1_pb_mmse(yf, xp, s2f)
            res_pb_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman", record_prior=True)
            res_dd_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman", record_prior=True)
            res_ga_kf = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman", record_prior=True)
            res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, batch.beta_norm.flatten(), ut_hz2[b_idx], record_prior=True)
            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

            ht_d = h_ref[:, S:]
            det_channels = {
                "perfect_csi": ht_d,
                "pb_ls": st1.h_pred_all[:, S:],
                "pb_kalman": res_pb_kf.h_prior_data,
                "dd_leg": res_dd.h_hat_all[:, S:],
                "em_leg": res_em.h_hat_all[:, S:],
                "dd_kalman": res_dd_kf.h_prior_data,
                "ga_kalman": res_ga_kf.h_prior_data,
                "ekf": res_ekf.h_prior_data,
            }
            for method, h_det in det_channels.items():
                ber_m, ser_m = conditional_16qam_ber_ser(ht_d, h_det, xd, s2f, ch.xi_16qam, bd, bit_lut)
                ber[method][s_idx] += ber_m.mean().item() / num_batches
                ser[method][s_idx] += ser_m.mean().item() / num_batches

            nmse["pb_ls"][s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse["pb_kalman"][s_idx] += compute_nmse(h_ref, res_pb_kf.h_hat_all) / num_batches
            nmse["dd_leg"][s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse["em_leg"][s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            nmse["dd_kalman"][s_idx] += compute_nmse(h_ref, res_dd_kf.h_hat_all) / num_batches
            nmse["ga_kalman"][s_idx] += compute_nmse(h_ref, res_ga_kf.h_hat_all) / num_batches
            nmse["ekf"][s_idx] += compute_nmse(h_ref, res_ekf.h_hat_all) / num_batches
            dop_mae[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd) / num_batches

        print(
            f"  SNR={snr_db:5.1f} dB | BER: Perf={ber['perfect_csi'][s_idx]:.2e}, EKF={ber['ekf'][s_idx]:.2e}, "
            f"GA-KF={ber['ga_kalman'][s_idx]:.2e}, DD-KF={ber['dd_kalman'][s_idx]:.2e}, EM={ber['em_leg'][s_idx]:.2e} | "
            f"NMSE: EKF={nmse['ekf'][s_idx]:.4f}, DD-KF={nmse['dd_kalman'][s_idx]:.4f}, PB-KF={nmse['pb_kalman'][s_idx]:.4f}"
        )

    snr_arr = np.asarray(snr_list)
    s_axis = np.arange(1, S_tot + 1)
    fig, panels = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=160)
    axes = panels.ravel()

    snr_c = {0.0: "#FF7F0E", 5.0: "#006ABD", 10.0: "#8E44AD"}
    axes[0].axvspan(1, S, color="#FFF3CD", alpha=0.4)
    for snr_t in traj_snrs:
        c = snr_c[snr_t]
        axes[0].semilogy(s_axis, traj_res[snr_t]["sym_pb"], "--", color=c, lw=1.7, label=f"PB-Kalman, {snr_t:.0f} dB")
        axes[0].semilogy(s_axis, traj_res[snr_t]["sym_dd"], "-.", color=c, lw=2.0, label=f"DD-Kalman, {snr_t:.0f} dB")
        axes[0].semilogy(s_axis, traj_res[snr_t]["sym_ekf"], "-", color=c, lw=2.2, label=f"EKF, {snr_t:.0f} dB")
    axes[0].set_title(f"(a) Per-symbol NMSE across Uplink frame ({N0} links)")
    axes[0].set_xlabel("OFDM symbol index $s$ ($S=15$ pilots + $75$ data)")
    axes[0].set_ylabel("Per-symbol NMSE")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(top=high * (high / low) ** 0.28)
    axes[0].legend(fontsize=7.4, ncol=3, loc="upper right")

    m_styles = {
        "perfect_csi": ("#3B4CC0", "-.", "*", 2.1, "Perfect CSI (16-QAM)"),
        "pb_ls": ("#D49B00", "-.", "^", 1.9, "PB-MMSE"),
        "pb_kalman": ("#A65628", "--", "s", 2.0, "PB-Kalman"),
        "dd_leg": ("#7B3FBF", "-.", "h", 2.0, "DD-MMSE"),
        "em_leg": ("#E31A8C", "--", "v", 2.2, "Soft-EM (10 iters)"),
        "dd_kalman": ("#006ABD", "-", "o", 2.2, "DD-Kalman"),
        "ga_kalman": ("#009E73", ":", "P", 2.2, "GA-Kalman"),
        "ekf": ("#D43D0B", "-", "D", 2.4, "EKF"),
    }
    for ax, values, title in (
        (axes[1], nmse, "(b) Frame-average channel NMSE"),
        (axes[2], ber, "(c) Uncoded 16-QAM BER"),
        (axes[3], ser, "(d) Uncoded 16-QAM SER"),
    ):
        for k, rates in values.items():
            c, ls, mk, lw, lbl = m_styles[k]
            ax.semilogy(snr_arr, rates, linestyle=ls, marker=mk, color=c, lw=lw, ms=5.2, label=lbl)
        ax.set_title(title)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.8, loc="lower left", ncol=2)
    fig.text(0.5, 0.01, "BER and SER curves show conditional Gaussian expectation across −5..10 dB.", ha="center", fontsize=9)

    fig.suptitle(
        "Exp. 1: Uplink Symbol-by-Symbol Channel Tracking Performance (OpenNTN NTN-CDL-C, 2 GHz, 600 km, 16x16 UPA)",
        fontsize=11.6, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp1_fig2_tracking_performance.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr, "dop_mae_hz": dop_mae}
    for k in keys:
        out[f"ber_{k}"] = ber[k]
        out[f"ser_{k}"] = ser[k]
        if k in nmse:
            out[f"nmse_{k}"] = nmse[k]
    return out


# =============================================================================
# Experiment 2(a): Uplink Altitude Comparison (H = 600 km vs. 1000 km)
# =============================================================================
@torch.no_grad()
def run_experiment_2a_uplink_altitude(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 2(a): Uplink symbol-by-symbol tracking at H = 600 km vs. 1000 km."""
    print("\n" + "=" * 78)
    print("Experiment 2(a): Uplink Orbit Altitude Comparison (H = 600 km vs. 1000 km, 16x16 UPA)")
    print("=" * 78)

    altitudes_km = [600, 1000]
    snr_list = list(Paper2Config().snr_db_list)
    n_snr = len(snr_list)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    methods = ["perfect_csi", "pb_kalman", "dd_kalman", "ga_kalman", "ekf", "em_leg"]
    all_ber = {h: {m: np.zeros(n_snr) for m in methods} for h in altitudes_km}
    all_nmse = {h: {m: np.zeros(n_snr) for m in methods if m != "perfect_csi"} for h in altitudes_km}

    for h_km in altitudes_km:
        cfg = _make_uplink_cfg(float(h_km), 16)
        ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed + h_km)
        est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
        bit_lut = _build_16qam_bit_lut(ch)
        T_sd, S, S_tot = cfg.ofdm_symbol_duration_s, cfg.num_pilots, cfg.frame_length
        batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
        ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
        ut_hz2 = ut_hz2.expand(num_batches * batch_size, cfg.num_ut).reshape(num_batches, -1)
        print(f"\n  [Uplink H = {h_km} km] Max Sat Doppler = {cfg.max_sat_doppler_hz/1e3:.2f} kHz")

        for s_idx, snr_db in enumerate(snr_list):
            for b_idx, batch in enumerate(batches):
                N = batch.h_true.shape[0] * batch.h_true.shape[1]
                h_ref = batch.h_true.reshape(N, S_tot)
                xp = batch.x_pilots.reshape(N, S)
                xd = batch.x_data.reshape(N, cfg.num_data_symbols)
                bd = batch.bits_data.reshape(N, cfg.num_data_symbols, 4)

                yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
                yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
                ht_d = h_ref[:, S:]

                st1 = est.stage1_pb_mmse(yf, xp, s2f)
                res_pb = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman", record_prior=True)
                res_dd = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman", record_prior=True)
                res_ga = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman", record_prior=True)
                res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, batch.beta_norm.flatten(), ut_hz2[b_idx], record_prior=True)
                res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

                all_ber[h_km]["perfect_csi"][s_idx] += conditional_16qam_ber_ser(ht_d, ht_d, xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches
                all_ber[h_km]["pb_kalman"][s_idx] += conditional_16qam_ber_ser(ht_d, res_pb.h_prior_data, xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches
                all_ber[h_km]["dd_kalman"][s_idx] += conditional_16qam_ber_ser(ht_d, res_dd.h_prior_data, xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches
                all_ber[h_km]["ga_kalman"][s_idx] += conditional_16qam_ber_ser(ht_d, res_ga.h_prior_data, xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches
                all_ber[h_km]["ekf"][s_idx] += conditional_16qam_ber_ser(ht_d, res_ekf.h_prior_data, xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches
                all_ber[h_km]["em_leg"][s_idx] += conditional_16qam_ber_ser(ht_d, res_em.h_hat_all[:, S:], xd, s2f, ch.xi_16qam, bd, bit_lut)[0].mean().item() / num_batches

                all_nmse[h_km]["pb_kalman"][s_idx] += compute_nmse(h_ref, res_pb.h_hat_all) / num_batches
                all_nmse[h_km]["dd_kalman"][s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
                all_nmse[h_km]["ga_kalman"][s_idx] += compute_nmse(h_ref, res_ga.h_hat_all) / num_batches
                all_nmse[h_km]["ekf"][s_idx] += compute_nmse(h_ref, res_ekf.h_hat_all) / num_batches
                all_nmse[h_km]["em_leg"][s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            print(
                f"    SNR={snr_db:5.1f} dB | BER: Perf={all_ber[h_km]['perfect_csi'][s_idx]:.2e}, "
                f"DD-KF={all_ber[h_km]['dd_kalman'][s_idx]:.2e}, EKF={all_ber[h_km]['ekf'][s_idx]:.2e} | "
                f"NMSE: PB-KF={all_nmse[h_km]['pb_kalman'][s_idx]:.4f}, DD-KF={all_nmse[h_km]['dd_kalman'][s_idx]:.4f}, "
                f"EKF={all_nmse[h_km]['ekf'][s_idx]:.4f}"
            )

    snr_arr = np.asarray(snr_list)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=170)
    alt_colors = {
        (600, "pb_kalman"): "#A65628",  (1000, "pb_kalman"): "#D49B00",
        (600, "em_leg"): "#E31A8C",     (1000, "em_leg"): "#8E44AD",
        (600, "dd_kalman"): "#006ABD",  (1000, "dd_kalman"): "#00A8B5",
        (600, "ekf"): "#D43D0B",        (1000, "ekf"): "#2CA02C",
    }
    m_meta = {
        "pb_kalman": ("--", "s", "PB-Kalman"),
        "em_leg": ("-.", "v", "Soft-EM"),
        "dd_kalman": ("-", "o", "DD-Kalman"),
        "ekf": ("-", "D", "EKF"),
    }
    for h_km in altitudes_km:
        for m in ("pb_kalman", "em_leg", "dd_kalman", "ekf"):
            ls, mk, lbl = m_meta[m]
            c = alt_colors[(h_km, m)]
            ber_v = all_ber[h_km][m]
            axes[0].semilogy(snr_arr, ber_v, linestyle=ls, marker=mk,
                             color=c, lw=2.0, ms=5.2, label=f"{lbl}, H={h_km} km")
            axes[1].semilogy(snr_arr, all_nmse[h_km][m], linestyle=ls, marker=mk,
                             color=c, lw=2.0, ms=5.2, label=f"{lbl}, H={h_km} km")
    axes[0].semilogy(
        snr_arr, all_ber[600]["perfect_csi"], linestyle="-.", marker="*",
        color="#3B4CC0", lw=2.0, ms=5.8, label="Perfect CSI Bound"
    )
    axes[0].set_title("(a) Uplink 16-QAM BER vs. SNR (H = 600 km vs. 1000 km)")
    axes[0].set_ylabel("Uncoded 16-QAM BER")
    axes[0].set_ylim(2e-10, 1.0)
    axes[1].set_title("(b) Uplink Channel NMSE vs. SNR (H = 600 km vs. 1000 km)")
    axes[1].set_ylabel("Channel NMSE")
    axes[1].set_ylim(1e-4, 1.0)
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.1, loc="lower left", ncol=2)
    fig.suptitle("Exp. 2(a): Uplink Orbit Altitude Sensitivity (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp2a_fig1_ber_nmse_vs_snr.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr}
    for h_km in altitudes_km:
        for m in methods:
            out[f"ber_h{h_km}_{m}"] = all_ber[h_km][m]
            if m != "perfect_csi":
                out[f"nmse_h{h_km}_{m}"] = all_nmse[h_km][m]
    return out


# =============================================================================
# Experiment 2(b): Uplink Beamspace Complexity Scaling Across UPA Sizes
# =============================================================================
@torch.no_grad()
def run_experiment_2b_uplink_complexity(device: str, seed: int) -> Dict[str, np.ndarray]:
    """Exp. 2(b): Uplink per-frame runtime scaling across UPA antenna counts M = 16..256."""
    print("\n" + "=" * 78)
    print(f"Experiment 2(b): Uplink Beamspace Complexity Scaling on {device} (M = 16..256, K=10)")
    print("=" * 78)

    upa_sides = [4, 8, 12, 16]
    m_list = []
    t_ls, t_pb_kf, t_dd_kf, t_ekf, t_dd, t_em = [], [], [], [], [], []

    for side in upa_sides:
        k_use = 6 if side == 4 else 10
        cfg = Paper2Config(upa_mx=side, upa_my=side, num_ut=k_use, channel_backend="openntn_cdl")
        ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
        est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
        b_bench = 20
        batch = ch.sample_batch(b_bench)
        N = b_bench * k_use
        xp = batch.x_pilots.reshape(N, cfg.num_pilots)
        T_sd = cfg.ofdm_symbol_duration_s
        beta = batch.beta_norm.flatten()
        power = ut_differential_power(ch, batch.elev_deg).flatten()

        yt, s2 = ch.add_awgn_and_decouple(batch, 5.0)
        yf, s2f = yt.reshape(N, cfg.frame_length), s2.reshape(N)
        st1 = est.stage1_pb_mmse(yf, xp, s2f)

        def _bench(fn, n_rep=5):
            fn()
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn()
            _sync_if_cuda(device)
            return (time.perf_counter() - t0) * 1e3 / (n_rep * b_bench)

        ms_proj = _bench(lambda: torch.matmul(batch.A_pinv, batch.y_array_clean.transpose(1, 2)))
        ms_ls = _bench(lambda: est.stage1_pb_mmse(yf, xp, s2f))
        ms_pb_kf = _bench(lambda: kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman"))
        ms_dd_kf = _bench(lambda: kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman"))
        ms_ekf = _bench(lambda: amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, beta, power))
        ms_dd = _bench(lambda: est.stage2_dd_mmse(yf, xp, st1, s2f))
        ms_em = _bench(lambda: est.stage2_em(yf, xp, st1, s2f, num_iters=10), n_rep=3)

        M = side * side
        m_list.append(M)
        t_ls.append(ms_proj + ms_ls)
        t_pb_kf.append(ms_proj + ms_ls + ms_pb_kf)
        t_dd_kf.append(ms_proj + ms_ls + ms_dd_kf)
        t_ekf.append(ms_proj + ms_ls + ms_ekf)
        t_dd.append(ms_proj + ms_ls + ms_dd)
        t_em.append(ms_proj + ms_ls + ms_em)
        print(
            f"  {side:2d}x{side:<2d} UPA (M={M:3d}, K={k_use:2d}) | "
            f"PB-MMSE={t_ls[-1]:.2f} ms | EKF={t_ekf[-1]:.2f} ms | DD-KF={t_dd_kf[-1]:.2f} ms | "
            f"PB-KF={t_pb_kf[-1]:.2f} ms | DD-MMSE={t_dd[-1]:.2f} ms | EM(10it)={t_em[-1]:.2f} ms"
        )

    m_arr = np.asarray(m_list)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=170)
    axes[0].plot(m_arr, t_ls, color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.8, label="PB-MMSE")
    axes[0].plot(m_arr, t_dd, color="#7B3FBF", ls="-.", marker="h", lw=2.0, ms=5.8, label="DD-MMSE")
    axes[0].plot(m_arr, t_ekf, color="#D43D0B", ls="-", marker="D", lw=2.3, ms=5.6, label="EKF")
    axes[0].plot(m_arr, t_dd_kf, color="#006ABD", ls="-", marker="o", lw=2.2, ms=5.8, label="DD-Kalman")
    axes[0].plot(m_arr, t_pb_kf, color="#A65628", ls="--", marker="s", lw=2.0, ms=5.6, label="PB-Kalman")
    axes[0].plot(m_arr, t_em, color="#E31A8C", ls="--", marker="v", lw=2.3, ms=5.8, label="Soft-EM (10 iters)")
    axes[0].set_title(f"(a) Total Uplink Runtime vs. UPA Antennas $M$ ({device})")
    axes[0].set_xlabel("Satellite UPA antennas $M$")
    axes[0].set_ylabel("Wall-clock time per frame (ms)")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.8, loc="upper left", ncol=2)

    names = ["PB-MMSE", "DD-MMSE", "EKF", "DD-Kalman", "PB-Kalman", "Soft-EM\n(10 iters)"]
    vals_256 = [t_ls[-1], t_dd[-1], t_ekf[-1], t_dd_kf[-1], t_pb_kf[-1], t_em[-1]]
    bar_colors = ["#D49B00", "#7B3FBF", "#D43D0B", "#006ABD", "#A65628", "#E31A8C"]
    bars = axes[1].bar(names, vals_256, color=bar_colors, edgecolor="#FFFFFF", linewidth=1.2)
    for bar, v in zip(bars, vals_256):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, v * 1.03, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_title("(b) Per-Frame Runtime Breakdown at $M=256$ (16x16 UPA, $K=10$)")
    axes[1].set_ylabel("Wall-clock time per frame (ms)")
    axes[1].set_ylim(0, max(vals_256) * 1.22)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("Exp. 2(b): Uplink Symbol-by-Symbol Runtime Scaling (OpenNTN + Sionna 2)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp2b_fig1_complexity_scaling.png", dpi=170)
    plt.close(fig)
    return {
        "M": m_arr,
        "t_ls_ms": np.asarray(t_ls),
        "t_pb_kf_ms": np.asarray(t_pb_kf),
        "t_dd_kf_ms": np.asarray(t_dd_kf),
        "t_ekf_ms": np.asarray(t_ekf),
        "t_dd_ms": np.asarray(t_dd),
        "t_em_ms": np.asarray(t_em),
    }


# =============================================================================
# Experiment 3: Uplink Random Multi-UT Topology Statistics (CDF & Percentiles)
# =============================================================================
@torch.no_grad()
def run_experiment_3_uplink_statistics(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    snr_ref_db: float = 5.0,
) -> Dict[str, np.ndarray]:
    """Exp. 3: Random multi-UT Uplink statistics (empirical CDF & tail percentiles)."""
    print("\n" + "=" * 78)
    print(f"Experiment 3: Random Multi-UT Uplink Statistics (16x16 UPA, K=10, SNR = {snr_ref_db:.0f} dB)")
    print("=" * 78)

    cfg = _make_uplink_cfg(600.0, 16)
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed + 300)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
    bit_lut = _build_16qam_bit_lut(ch)
    T_sd, S, S_tot = cfg.ofdm_symbol_duration_s, cfg.num_pilots, cfg.frame_length
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)

    m_keys = ["pb_ls", "pb_kalman", "dd_leg", "em_leg", "dd_kalman", "ga_kalman", "ekf"]
    m_labels = {
        "pb_ls": "PB-MMSE",
        "pb_kalman": "PB-Kalman",
        "dd_leg": "DD-MMSE",
        "em_leg": "Soft-EM (10 iters)",
        "dd_kalman": "DD-Kalman",
        "ga_kalman": "GA-Kalman",
        "ekf": "EKF",
    }
    nmse_links = {k: [] for k in m_keys}
    ber_links = {k: [] for k in m_keys}
    ber_perf_links = []

    for _ in range(num_batches):
        batch = ch.sample_batch(batch_size)
        N = batch.h_true.shape[0] * batch.h_true.shape[1]
        h_ref = batch.h_true.reshape(N, S_tot)
        xp = batch.x_pilots.reshape(N, S)
        xd = batch.x_data.reshape(N, cfg.num_data_symbols)
        bd = batch.bits_data.reshape(N, cfg.num_data_symbols, 4)
        power = ut_differential_power(ch, batch.elev_deg).flatten()

        yt, s2 = ch.add_awgn_and_decouple(batch, snr_ref_db)
        yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
        yd = yf[:, S:]

        st1 = est.stage1_pb_mmse(yf, xp, s2f)
        res_pb_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman")
        res_dd_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman")
        res_ga_kf = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman")
        res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, batch.beta_norm.flatten(), power)
        res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
        res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

        _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_pb = _detect_16qam_syms_and_bits(yd, st1.h_pred_all[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_dd = _detect_16qam_syms_and_bits(yd, res_dd.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_em = _detect_16qam_syms_and_bits(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)

        ber_perf_links.append(_per_link_ber(bd, b_perf))
        res_map = {
            "pb_ls": (st1.h_pred_all, b_pb),
            "pb_kalman": (res_pb_kf.h_hat_all, _syms_to_bits(res_pb_kf.syms_hat, ch.xi_16qam, bit_lut)),
            "dd_leg": (res_dd.h_hat_all, b_dd),
            "em_leg": (res_em.h_hat_all, b_em),
            "dd_kalman": (res_dd_kf.h_hat_all, _syms_to_bits(res_dd_kf.syms_hat, ch.xi_16qam, bit_lut)),
            "ga_kalman": (res_ga_kf.h_hat_all, _syms_to_bits(res_ga_kf.syms_hat, ch.xi_16qam, bit_lut)),
            "ekf": (res_ekf.h_hat_all, _syms_to_bits(res_ekf.syms_hat, ch.xi_16qam, bit_lut)),
        }
        for k, (hh, bh) in res_map.items():
            nmse_links[k].append(_per_link_nmse(h_ref, hh))
            ber_links[k].append(_per_link_ber(bd, bh))

    nmse_arr = {k: np.concatenate(v) for k, v in nmse_links.items()}
    ber_arr = {k: np.concatenate(v) for k, v in ber_links.items()}
    ber_perf_arr = np.concatenate(ber_perf_links)
    total_links = ber_perf_arr.size

    c_styles = {
        "pb_ls": ("#D49B00", "-.", 2.0),
        "pb_kalman": ("#A65628", "--", 2.0),
        "dd_leg": ("#7B3FBF", "-.", 2.1),
        "em_leg": ("#E31A8C", "--", 2.2),
        "dd_kalman": ("#006ABD", "-", 2.2),
        "ga_kalman": ("#009E73", ":", 2.2),
        "ekf": ("#D43D0B", "-", 2.4),
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=170)
    for k in m_keys:
        c, ls, lw = c_styles[k]
        v = np.sort(nmse_arr[k])
        axes[0].semilogx(v, np.arange(1, v.size + 1) / v.size, color=c, ls=ls, lw=lw, label=m_labels[k])
    axes[0].set_title(f"(a) Empirical CDF of Per-Link Uplink NMSE (SNR = {snr_ref_db:.0f} dB, {total_links} links)")
    axes[0].set_xlabel("Per-link frame-average NMSE")
    axes[0].set_ylabel("CDF")
    axes[0].set_xlim(1e-4, 2.0)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.6, loc="lower right")

    x_pos = np.arange(len(m_keys))
    w = 0.25
    meds = [float(np.median(nmse_arr[k])) for k in m_keys]
    means = [float(np.mean(nmse_arr[k])) for k in m_keys]
    p95s = [float(np.percentile(nmse_arr[k], 95)) for k in m_keys]
    axes[1].bar(x_pos - w, meds, width=w, color="#2CA02C", label="Median (p50)")
    axes[1].bar(x_pos, means, width=w, color="#1F77B4", label="Mean")
    axes[1].bar(x_pos + w, p95s, width=w, color="#D62728", label="Tail (p95)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_pos, ["PB-\nMMSE", "PB-\nKalman", "DD-\nMMSE", "Soft-\nEM", "DD-\nKalman", "GA-\nKalman", "EKF"], fontsize=8.0)
    axes[1].set_ylabel("Channel NMSE")
    axes[1].set_title(f"(b) Median vs. Mean vs. p95 Tail NMSE (SNR = {snr_ref_db:.0f} dB)")
    axes[1].grid(True, which="both", axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.2, loc="upper right")

    fig.suptitle(f"Exp. 3: Random Multi-UT Uplink Statistical Distribution ({total_links} Links, 16x16 UPA)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp3_fig3_statistics.png", dpi=170)
    plt.close(fig)

    md_lines = [
        f"SNR = {snr_ref_db:.0f} dB, Uplink 16x16 UPA, K=10 UTs ({total_links} random links)\n",
        "| Methodology | NMSE mean | NMSE median | NMSE p5 | NMSE p95 | BER mean | P(BER > 1e-2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Perfect CSI | — | — | — | — | {ber_perf_arr.mean():.2e} | {(ber_perf_arr > 1e-2).mean():.3f} |",
    ]
    for k in m_keys:
        nm, br = nmse_arr[k], ber_arr[k]
        md_lines.append(
            f"| {m_labels[k]} | {nm.mean():.4f} | {np.median(nm):.4f} | "
            f"{np.percentile(nm, 5):.4f} | {np.percentile(nm, 95):.4f} | "
            f"{br.mean():.2e} | {(br > 1e-2).mean():.3f} |"
        )
    (RESULTS_DIR / "exp3_statistics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n  " + "\n  ".join(md_lines))
    return {f"nmse_{k}": nmse_arr[k] for k in m_keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Uplink Symbol-by-Symbol Kalman & EKF Experiments on OpenNTN + Sionna 2")
    parser.add_argument("--device", type=str, default="auto",
                        help="'auto' (CUDA GPU if available, else CPU), 'cpu', or 'cuda:0'.")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' (60 frames = 600 links/SNR) or 'full' (500 frames = 5000 links/SNR).")
    parser.add_argument("--exps", type=str, default="1,2,3", help="Comma list of experiments (1,2,3).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    exps = {int(e) for e in args.exps.split(",") if e.strip()}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    env = collect_environment(device)
    print("Environment:", json.dumps(env, indent=2))
    (RESULTS_DIR / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    if args.mode == "quick":
        num_frames, batch_size = 60, 20
        num_frames_stat = 100
    else:
        num_frames, batch_size = 500, 50
        num_frames_stat = 1000

    results = {}
    t0 = time.perf_counter()
    if 1 in exps:
        results.update({f"exp1_{k}": v for k, v in run_experiment_1_uplink_tracking(
            device, num_frames, batch_size, args.seed).items()})
    if 2 in exps:
        results.update({f"exp2a_{k}": v for k, v in run_experiment_2a_uplink_altitude(
            device, num_frames, batch_size, args.seed).items()})
        results.update({f"exp2b_{k}": v for k, v in run_experiment_2b_uplink_complexity(
            device, args.seed).items()})
    if 3 in exps:
        results.update({f"exp3_{k}": v for k, v in run_experiment_3_uplink_statistics(
            device, num_frames_stat, batch_size, args.seed).items()})

    np.savez(RESULTS_DIR / f"uplink_kalman_results_{args.mode}.npz", **results)
    print(f"\nTotal time {time.perf_counter()-t0:.1f}s. Uplink figures & results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
