"""Unified Uplink mMIMO-OFDM Kalman Channel Tracking Experiments (OpenNTN + Sionna 2).

All experiments (Exp. 1-5) run on the exact same 3GPP TR 38.811 OpenNTN NTN-CDL-C
**Uplink** mMIMO-OFDM system model (2 GHz, 600 km, 16x16 UPA, K=10 single-antenna UTs,
f_s=60 kHz, S=15 Zadoff-Chu pilots + 75 16-QAM data = 90 OFDM symbols, uncompensated
LEO Doppler, offline left pseudo-inverse beamspace decoupling A^dagger), driven by
Phase-Time Linear-Regression (LS) Doppler estimation & compensation (ZERO oracle Doppler):

  - Exp. 1   : Uplink tracking trajectory (de-rotated complex plane) & per-symbol NMSE,
               16-QAM BER, and frame-average NMSE vs. SNR (Perfect CSI, GA-Kalman,
               LS-Comp. SB-Kalman, PB-MMSE + Phase-Time LS, DD-MMSE + Legendre,
               Soft-Decision EM + Legendre).
  - Exp. 2(a): Uplink orbital altitude comparison (H = 600 km vs. 1000 km).
  - Exp. 2(b): Uplink UPA array complexity scaling (M = 4x4, 8x8, 12x12, 16x16 UPA).
  - Exp. 3   : Random multi-UT Uplink topology statistics — empirical CDF & tail
               percentiles (p5 / median / mean / p95) at SNR = 5 dB.
  - Exp. 4   : Uplink Block-Based (BB) vs. Symbol-Based (SB) Kalman verification &
               block-length tradeoff sweep B in {1, 2, 3, 5, 10, 15, 25, 75}.
  - Exp. 5   : Uplink massive MIMO random-UT NMSE & 16-QAM BER vs. SNR across block
               lengths B in {1, 2, 3, 5, 15, 25, 75} with runtime speedup table.

All plots strictly use vivid non-black color palettes and methodology-only naming.

Usage (from repository root):
    python -m leo_channel_tracking.run_project --stage kalman --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
    python -m leo_channel_tracking.kalman.exp_kalman --exps 1,2,3,4,5 --mode quick --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    kalman_beamspace_tracker,
)
from ..doppler_aided.openntn_channel import OpenNTNPaper2Channel
from .channel_wrapper import resolve_device

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "kalman"


def _sync_if_cuda(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_16qam_bit_lut(ch: OpenNTNPaper2Channel) -> torch.Tensor:
    """Build exact [16, 4] bit lookup table aligned with `ch.xi_16qam` order."""
    m = ch.cfg.num_bits_per_symbol
    vals = torch.arange(1 << m, device=ch.device, dtype=torch.long)
    bits_all = torch.stack([(vals >> (m - 1 - b)) & 1 for b in range(m)], dim=-1).to(ch.rdtype)  # [16, 4]
    pts = ch.mapper(bits_all.reshape(1, -1)).reshape(-1).to(ch.cdtype)  # [16]
    # Align each point in ch.xi_16qam to its exact bit vector in bits_all
    idx_match = (ch.xi_16qam[:, None] - pts[None, :]).abs().argmin(dim=-1)
    return bits_all[idx_match]  # [16, 4]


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
    idx = (x_eq[:, :, None] - xi64[None, None, :]).abs().argmin(dim=-1)  # [N, S_d]
    return xi64[idx].to(y_d.dtype), bit_lut[idx]  # [N, S_d], [N, S_d, 4]


def _syms_to_bits(x_hat: torch.Tensor, xi: torch.Tensor, bit_lut: torch.Tensor) -> torch.Tensor:
    idx = (x_hat[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)
    return bit_lut[idx]


def _calc_ber(bits_true: torch.Tensor, bits_hat: torch.Tensor) -> float:
    return float((bits_true != bits_hat).float().mean().item())


def _calc_ser(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    return float(((x_true - x_hat).abs() > 1e-3).float().mean().item())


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
        "link_direction": "uplink (2 GHz, 600 km, 16x16 UPA, K=10 UTs, OFDM 60 kHz, 16-QAM)",
    }


def _make_uplink_cfg(
    satellite_height_km: float = 600.0,
    upa_side: int = 16,
    snr_db_list: Optional[Tuple[float, ...]] = None,
) -> Paper2Config:
    """Build Uplink mMIMO-OFDM config with exact orbit-dependent max Doppler scaling."""
    # Scale max Doppler from 600 km reference (48 kHz) via circular orbital speed sqrt(mu / (Re+H))
    Re = 6371.0
    v_ratio = math.sqrt((Re + 600.0) / (Re + satellite_height_km))
    # Max LoS projection factor at min elevation 30 deg scales with Re/(Re+H)
    los_ratio = ((Re + 600.0) / (Re + satellite_height_km))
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
def run_experiment_1_uplink_tracking(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 1: Uplink mMIMO-OFDM channel tracking trajectory & SNR performance."""
    print("\n" + "=" * 78)
    print("Experiment 1: Uplink Beamspace Channel Tracking (2 GHz, 600 km, 16x16 UPA, K=10, 16-QAM)")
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

    # --- Part A: Shared channel realization across 3 SNRs (0, 5, 10 dB) ---
    traj_snrs = [0.0, 5.0, 10.0]
    b0 = batches[0]
    N0 = b0.h_true.shape[0] * b0.h_true.shape[1]
    h0_ref = b0.h_true.reshape(N0, S_tot)
    xp0 = b0.x_pilots.reshape(N0, S)
    xd0 = b0.x_data.reshape(N0, cfg.num_data_symbols)
    bd0 = b0.bits_data.reshape(N0, cfg.num_data_symbols, 4)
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
        res_ga = kalman_beamspace_tracker(yf, xp0, xd0, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="ga_kalman", doppler_aided_a=True)
        res_sb = kalman_beamspace_tracker(yf, xp0, xd0, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="dd_kalman", doppler_aided_a=True)
        res_bb3 = kalman_beamspace_tracker(yf, xp0, xd0, st1, s2f, ch.xi_16qam, T_sd, block_size=3, mode="dd_kalman", doppler_aided_a=True)
        traj_res[snr_t] = {
            "ga": res_ga, "sb": res_sb, "bb3": res_bb3,
            "nmse_ga": compute_nmse(h0_ref, res_ga.h_hat_all),
            "nmse_sb": compute_nmse(h0_ref, res_sb.h_hat_all),
            "nmse_bb3": compute_nmse(h0_ref, res_bb3.h_hat_all),
            "ber_sb": _calc_ber(bd0, _syms_to_bits(res_sb.syms_hat, ch.xi_16qam, bit_lut)),
            "sym_ga": _per_symbol_nmse(h0_ref, res_ga.h_hat_all),
            "sym_sb": _per_symbol_nmse(h0_ref, res_sb.h_hat_all),
            "sym_bb3": _per_symbol_nmse(h0_ref, res_bb3.h_hat_all),
        }

    # Fig. 1: Complex-plane tracking trajectory (de-rotated by true Doppler, vivid colors)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.1), sharex=True, sharey=True, dpi=170)
    for ax, snr_t in zip(axes, traj_snrs):
        r = traj_res[snr_t]
        z_ga = (r["ga"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        z_sb = (r["sb"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        z_bb3 = (r["bb3"].h_hat_all[pick].to(torch.complex128) * derot_pick).cpu().numpy()
        ax.plot(z_true.real, z_true.imag, color="#00a8b5", ls="-", lw=1.8, alpha=0.85, zorder=2, label="True OpenNTN uplink channel")
        ax.plot(z_ga.real, z_ga.imag, color="#2ca02c", ls="--", lw=2.0, alpha=0.92, zorder=3, label="LS-Comp. GA-Kalman (B=1)")
        ax.plot(z_sb.real, z_sb.imag, color="#d62728", ls="-", lw=2.1, alpha=0.95, zorder=4, label="LS-Comp. SB-Kalman (B=1)")
        ax.plot(z_bb3.real, z_bb3.imag, color="#1f77b4", ls="-.", lw=2.1, alpha=0.95, zorder=5, label="LS-Comp. BB-Kalman (B=3)")
        ax.plot(z_true.real[0], z_true.imag[0], "o", color="#9467bd", ms=6.0, zorder=6)
        ax.set_title(
            f"SNR = {snr_t:.0f} dB\nNMSE: SB={r['nmse_sb']:.4f}, BB3={r['nmse_bb3']:.4f} | BER={r['ber_sb']:.1e}",
            fontsize=9.8,
        )
        ax.set_xlabel("Re{h} (Doppler de-rotated)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Im{h} (Doppler de-rotated)")
    axes[0].legend(fontsize=7.8, loc="best")
    fig.suptitle(
        f"Exp. 1: Uplink Beamspace Channel Tracking Trajectory (True Doppler = {nu0_ref[pick].item()/1e3:+.2f} kHz, "
        "OpenNTN NTN-CDL-C, 16x16 UPA)",
        fontsize=11.4, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    fig.savefig(RESULTS_DIR / "exp1_fig1_tracking_trajectory.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # --- Part B: Full SNR sweep (-5 .. 10 dB) ---
    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    keys = ["perfect_csi", "pb_ls", "ga_kalman", "sb_comp", "bb3_comp", "dd_leg", "em_leg"]
    ber = {k: np.zeros(n_snr) for k in keys}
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
            res_ga = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="ga_kalman", doppler_aided_a=True)
            res_sb = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="dd_kalman", doppler_aided_a=True)
            res_bb3 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=3, mode="dd_kalman", doppler_aided_a=True)
            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

            _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
            _, b_pb = _detect_16qam_syms_and_bits(yd, st1.h_pred_all[:, S:], s2f, ch.xi_16qam, bit_lut)
            _, b_dd = _detect_16qam_syms_and_bits(yd, res_dd.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)
            _, b_em = _detect_16qam_syms_and_bits(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)

            ber["perfect_csi"][s_idx] += _calc_ber(bd, b_perf) / num_batches
            ber["pb_ls"][s_idx] += _calc_ber(bd, b_pb) / num_batches
            ber["ga_kalman"][s_idx] += _calc_ber(bd, _syms_to_bits(res_ga.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
            ber["sb_comp"][s_idx] += _calc_ber(bd, _syms_to_bits(res_sb.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
            ber["bb3_comp"][s_idx] += _calc_ber(bd, _syms_to_bits(res_bb3.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
            ber["dd_leg"][s_idx] += _calc_ber(bd, b_dd) / num_batches
            ber["em_leg"][s_idx] += _calc_ber(bd, b_em) / num_batches

            nmse["pb_ls"][s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse["ga_kalman"][s_idx] += compute_nmse(h_ref, res_ga.h_hat_all) / num_batches
            nmse["sb_comp"][s_idx] += compute_nmse(h_ref, res_sb.h_hat_all) / num_batches
            nmse["bb3_comp"][s_idx] += compute_nmse(h_ref, res_bb3.h_hat_all) / num_batches
            nmse["dd_leg"][s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse["em_leg"][s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            dop_mae[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd) / num_batches

        print(
            f"  SNR={snr_db:5.1f} dB | BER: Perf={ber['perfect_csi'][s_idx]:.2e}, GA={ber['ga_kalman'][s_idx]:.2e}, "
            f"SB={ber['sb_comp'][s_idx]:.2e}, BB3={ber['bb3_comp'][s_idx]:.2e}, EM={ber['em_leg'][s_idx]:.2e} | "
            f"NMSE: SB={nmse['sb_comp'][s_idx]:.4f}, BB3={nmse['bb3_comp'][s_idx]:.4f}, EM={nmse['em_leg'][s_idx]:.4f}"
        )

    # Fig. 2 (1x3): Per-symbol NMSE | 16-QAM BER vs. SNR | Frame-average NMSE vs. SNR
    snr_arr = np.asarray(snr_list)
    s_axis = np.arange(1, S_tot + 1)
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=170)

    snr_c = {0.0: "#ff7f0e", 5.0: "#1f77b4", 10.0: "#9467bd"}
    axes[0].axvspan(1, S, color="#fff3cd", alpha=0.4)
    for snr_t in traj_snrs:
        c = snr_c[snr_t]
        axes[0].semilogy(s_axis, traj_res[snr_t]["sym_sb"], "-", color=c, lw=2.1, label=f"LS-Comp. SB, {snr_t:.0f} dB")
        axes[0].semilogy(s_axis, traj_res[snr_t]["sym_bb3"], "--", color=c, lw=2.0, label=f"LS-Comp. BB (B=3), {snr_t:.0f} dB")
    axes[0].set_title(f"(a) Per-symbol NMSE across Uplink frame ({N0} links)")
    axes[0].set_xlabel("OFDM symbol index $s$ ($S=15$ pilots + $75$ data)")
    axes[0].set_ylabel("Per-symbol NMSE")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.3, ncol=2, loc="upper right")

    m_styles = {
        "perfect_csi": ("#3b4cc0", "-.", "o", 2.2, "Perfect CSI (16-QAM)"),
        "pb_ls": ("#d4a017", "-.", "^", 1.9, "PB-MMSE + Phase-Time LS"),
        "ga_kalman": ("#9467bd", ":", "d", 2.1, "LS-Comp. GA-Kalman (B=1)"),
        "sb_comp": ("#00a8b5", "-", "D", 2.2, "LS-Comp. SB-Kalman (B=1)"),
        "bb3_comp": ("#2ca02c", "--", "^", 2.2, "LS-Comp. BB-Kalman (B=3)"),
        "dd_leg": ("#1f77b4", "-", "o", 2.0, "DD-MMSE + Legendre"),
        "em_leg": ("#e31a8c", "-", "s", 2.3, "Soft-Decision EM + Legendre"),
    }
    for k in keys:
        c, ls, mk, lw, lbl = m_styles[k]
        axes[1].semilogy(snr_arr, np.clip(ber[k], 1e-6, 1.0), linestyle=ls, marker=mk, color=c, lw=lw, ms=5.2, label=lbl)
    axes[1].set_title("(b) Uncoded 16-QAM BER vs. SNR (Uplink)")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded 16-QAM BER")
    axes[1].set_ylim(1e-5, 1.0)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.4, loc="lower left")

    for k in keys:
        if k == "perfect_csi":
            continue
        c, ls, mk, lw, lbl = m_styles[k]
        axes[2].semilogy(snr_arr, nmse[k], linestyle=ls, marker=mk, color=c, lw=lw, ms=5.2, label=lbl)
    axes[2].set_title("(c) Frame-Average Channel NMSE vs. SNR (Uplink)")
    axes[2].set_xlabel("SNR (dB)")
    axes[2].set_ylabel("Channel NMSE")
    axes[2].set_ylim(1e-4, 1.0)
    axes[2].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=7.4, loc="lower left")

    fig.suptitle(
        "Exp. 1: Uplink mMIMO-OFDM Channel Tracking Performance (OpenNTN NTN-CDL-C, 2 GHz, 600 km, 16x16 UPA)",
        fontsize=11.6, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp1_fig2_tracking_performance.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr, "dop_mae_hz": dop_mae}
    for k in keys:
        out[f"ber_{k}"] = ber[k]
        if k in nmse:
            out[f"nmse_{k}"] = nmse[k]
    return out


# =============================================================================
# Experiment 2(a): Uplink Altitude Comparison (H = 600 km vs. 1000 km)
# =============================================================================
def run_experiment_2a_uplink_altitude(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Exp. 2(a): Uplink mMIMO-OFDM tracking at H = 600 km vs. 1000 km."""
    print("\n" + "=" * 78)
    print("Experiment 2(a): Uplink Orbit Altitude Comparison (H = 600 km vs. 1000 km, 16x16 UPA)")
    print("=" * 78)

    altitudes_km = [600, 1000]
    snr_list = list(Paper2Config().snr_db_list)
    n_snr = len(snr_list)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    methods = ["perfect_csi", "ga_kalman", "sb_comp", "bb3_comp", "em_leg"]
    all_ber = {h: {m: np.zeros(n_snr) for m in methods} for h in altitudes_km}
    all_nmse = {h: {m: np.zeros(n_snr) for m in methods if m != "perfect_csi"} for h in altitudes_km}

    for h_km in altitudes_km:
        cfg = _make_uplink_cfg(float(h_km), 16)
        ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed + h_km)
        est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
        bit_lut = _build_16qam_bit_lut(ch)
        T_sd, S, S_tot = cfg.ofdm_symbol_duration_s, cfg.num_pilots, cfg.frame_length
        batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
        print(f"\n  [Uplink H = {h_km} km] Max Sat Doppler = {cfg.max_sat_doppler_hz/1e3:.2f} kHz")

        for s_idx, snr_db in enumerate(snr_list):
            for batch in batches:
                N = batch.h_true.shape[0] * batch.h_true.shape[1]
                h_ref = batch.h_true.reshape(N, S_tot)
                xp = batch.x_pilots.reshape(N, S)
                xd = batch.x_data.reshape(N, cfg.num_data_symbols)
                bd = batch.bits_data.reshape(N, cfg.num_data_symbols, 4)

                yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
                yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
                yd = yf[:, S:]

                st1 = est.stage1_pb_mmse(yf, xp, s2f)
                res_ga = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="ga_kalman", doppler_aided_a=True)
                res_sb = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, mode="dd_kalman", doppler_aided_a=True)
                res_bb3 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=3, mode="dd_kalman", doppler_aided_a=True)
                res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

                _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
                _, b_em = _detect_16qam_syms_and_bits(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)

                all_ber[h_km]["perfect_csi"][s_idx] += _calc_ber(bd, b_perf) / num_batches
                all_ber[h_km]["ga_kalman"][s_idx] += _calc_ber(bd, _syms_to_bits(res_ga.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
                all_ber[h_km]["sb_comp"][s_idx] += _calc_ber(bd, _syms_to_bits(res_sb.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
                all_ber[h_km]["bb3_comp"][s_idx] += _calc_ber(bd, _syms_to_bits(res_bb3.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
                all_ber[h_km]["em_leg"][s_idx] += _calc_ber(bd, b_em) / num_batches

                all_nmse[h_km]["ga_kalman"][s_idx] += compute_nmse(h_ref, res_ga.h_hat_all) / num_batches
                all_nmse[h_km]["sb_comp"][s_idx] += compute_nmse(h_ref, res_sb.h_hat_all) / num_batches
                all_nmse[h_km]["bb3_comp"][s_idx] += compute_nmse(h_ref, res_bb3.h_hat_all) / num_batches
                all_nmse[h_km]["em_leg"][s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            print(
                f"    SNR={snr_db:5.1f} dB | BER: Perf={all_ber[h_km]['perfect_csi'][s_idx]:.2e}, "
                f"SB={all_ber[h_km]['sb_comp'][s_idx]:.2e}, BB3={all_ber[h_km]['bb3_comp'][s_idx]:.2e} | "
                f"NMSE: SB={all_nmse[h_km]['sb_comp'][s_idx]:.4f}, BB3={all_nmse[h_km]['bb3_comp'][s_idx]:.4f}, "
                f"EM={all_nmse[h_km]['em_leg'][s_idx]:.4f}"
            )

    snr_arr = np.asarray(snr_list)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=170)
    alt_colors = {
        (600, "perfect_csi"): "#3b4cc0", (1000, "perfect_csi"): "#00a8b5",
        (600, "sb_comp"): "#d62728",     (1000, "sb_comp"): "#ff7f0e",
        (600, "bb3_comp"): "#2ca02c",    (1000, "bb3_comp"): "#9467bd",
        (600, "em_leg"): "#e31a8c",      (1000, "em_leg"): "#1f77b4",
    }
    m_meta = {
        "perfect_csi": ("-.", "o", "Perfect CSI"),
        "sb_comp": ("-", "s", "LS-Comp. SB-Kalman (B=1)"),
        "bb3_comp": ("--", "^", "LS-Comp. BB-Kalman (B=3)"),
        "em_leg": (":", "d", "Soft-Decision EM + Leg."),
    }
    for h_km in altitudes_km:
        for m in ("perfect_csi", "sb_comp", "bb3_comp", "em_leg"):
            ls, mk, lbl = m_meta[m]
            c = alt_colors[(h_km, m)]
            axes[0].semilogy(snr_arr, np.clip(all_ber[h_km][m], 1e-6, 1.0), linestyle=ls, marker=mk,
                             color=c, lw=2.0, ms=5.2, label=f"{lbl}, H={h_km} km")
            if m != "perfect_csi":
                axes[1].semilogy(snr_arr, all_nmse[h_km][m], linestyle=ls, marker=mk,
                                 color=c, lw=2.0, ms=5.2, label=f"{lbl}, H={h_km} km")
    axes[0].set_title("(a) Uplink 16-QAM BER vs. SNR (H = 600 km vs. 1000 km)")
    axes[0].set_ylabel("Uncoded 16-QAM BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("(b) Uplink Channel NMSE vs. SNR (H = 600 km vs. 1000 km)")
    axes[1].set_ylabel("Channel NMSE")
    axes[1].set_ylim(1e-4, 1.0)
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.3, loc="lower left")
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
def run_experiment_2b_uplink_complexity(device: str, seed: int) -> Dict[str, np.ndarray]:
    """Exp. 2(b): Uplink per-frame runtime scaling across UPA antenna counts M = 16..256."""
    print("\n" + "=" * 78)
    print(f"Experiment 2(b): Uplink Beamspace Complexity Scaling on {device} (M = 16..256, K=10)")
    print("=" * 78)

    upa_sides = [4, 8, 12, 16]
    m_list = []
    t_proj, t_ls, t_sb, t_bb3, t_dd, t_em = [], [], [], [], [], []

    for side in upa_sides:
        # Keep K=6 for 4x4 (M=16) so beam separation max|a_i^H a_j| <= 0.5 always succeeds cleanly
        k_use = 6 if side == 4 else 10
        cfg = Paper2Config(upa_mx=side, upa_my=side, num_ut=k_use, channel_backend="openntn_cdl")
        ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
        est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
        b_bench = 20
        batch = ch.sample_batch(b_bench)
        N = b_bench * k_use
        xp = batch.x_pilots.reshape(N, cfg.num_pilots)
        xd = batch.x_data.reshape(N, cfg.num_data_symbols)
        T_sd = cfg.ofdm_symbol_duration_s

        # Time beamspace projection A^dagger y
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
        ms_sb = _bench(lambda: kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, doppler_aided_a=True))
        ms_bb3 = _bench(lambda: kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=3, doppler_aided_a=True))
        ms_dd = _bench(lambda: est.stage2_dd_mmse(yf, xp, st1, s2f))
        ms_em = _bench(lambda: est.stage2_em(yf, xp, st1, s2f, num_iters=10), n_rep=3)

        M = side * side
        m_list.append(M)
        t_proj.append(ms_proj)
        t_ls.append(ms_proj + ms_ls)
        t_sb.append(ms_proj + ms_ls + ms_sb)
        t_bb3.append(ms_proj + ms_ls + ms_bb3)
        t_dd.append(ms_proj + ms_ls + ms_dd)
        t_em.append(ms_proj + ms_ls + ms_em)
        print(
            f"  {side:2d}x{side:<2d} UPA (M={M:3d}, K={k_use:2d}) | "
            f"LS={t_ls[-1]:.2f} ms | BB3={t_bb3[-1]:.2f} ms | SB={t_sb[-1]:.2f} ms | "
            f"DD={t_dd[-1]:.2f} ms | EM(10it)={t_em[-1]:.2f} ms"
        )

    m_arr = np.asarray(m_list)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=170)
    axes[0].plot(m_arr, t_ls, color="#d4a017", ls="-.", marker="^", lw=2.1, ms=6.0, label="PB-MMSE + Phase-Time LS")
    axes[0].plot(m_arr, t_dd, color="#1f77b4", ls="-", marker="o", lw=2.1, ms=6.0, label="DD-MMSE + Legendre")
    axes[0].plot(m_arr, t_bb3, color="#2ca02c", ls="--", marker="^", lw=2.2, ms=6.2, label="LS-Comp. BB-Kalman (B=3)")
    axes[0].plot(m_arr, t_sb, color="#00a8b5", ls="-", marker="D", lw=2.1, ms=5.8, label="LS-Comp. SB-Kalman (B=1)")
    axes[0].plot(m_arr, t_em, color="#e31a8c", ls="-", marker="s", lw=2.3, ms=6.0, label="Soft-Decision EM + Legendre (10 iters)")
    axes[0].set_title(f"(a) Total Uplink Runtime vs. UPA Antennas $M$ ({device})")
    axes[0].set_xlabel("Satellite UPA antennas $M$")
    axes[0].set_ylabel("Wall-clock time per frame (ms)")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.8, loc="upper left")

    # Panel (b): Bar comparison at M=256 (16x16 UPA, K=10)
    names = ["PB-MMSE\n+ LS", "DD-MMSE\n+ Leg.", "LS-Comp.\nBB (B=3)", "LS-Comp.\nSB (B=1)", "Soft-EM\n(10 iters)"]
    vals_256 = [t_ls[-1], t_dd[-1], t_bb3[-1], t_sb[-1], t_em[-1]]
    bar_colors = ["#d4a017", "#1f77b4", "#2ca02c", "#00a8b5", "#e31a8c"]
    bars = axes[1].bar(names, vals_256, color=bar_colors, edgecolor="#ffffff", linewidth=1.2)
    for bar, v in zip(bars, vals_256):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, v * 1.03, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    axes[1].set_title(f"(b) Per-Frame Runtime Breakdown at $M=256$ (16x16 UPA, $K=10$)")
    axes[1].set_ylabel("Wall-clock time per frame (ms)")
    axes[1].set_ylim(0, max(vals_256) * 1.22)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("Exp. 2(b): Uplink Beamspace Computational Runtime Scaling (OpenNTN + Sionna 2)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp2b_fig1_complexity_scaling.png", dpi=170)
    plt.close(fig)
    return {
        "M": m_arr, "t_ls_ms": np.asarray(t_ls), "t_sb_ms": np.asarray(t_sb),
        "t_bb3_ms": np.asarray(t_bb3), "t_dd_ms": np.asarray(t_dd), "t_em_ms": np.asarray(t_em),
    }


# =============================================================================
# Experiment 3: Uplink Random Multi-UT Topology Statistics (CDF & Percentiles)
# =============================================================================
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

    m_keys = ["uncomp_sb", "pb_ls", "dd_leg", "sb_comp", "bb3_comp", "bb5_comp", "em_leg"]
    m_labels = {
        "uncomp_sb": "Uncomp. SB-Kalman (B=1)",
        "pb_ls": "PB-MMSE + Phase-Time LS",
        "dd_leg": "DD-MMSE + Legendre",
        "sb_comp": "LS-Comp. SB-Kalman (B=1)",
        "bb3_comp": "LS-Comp. BB-Kalman (B=3)",
        "bb5_comp": "LS-Comp. BB-Kalman (B=5)",
        "em_leg": "Soft-Decision EM + Legendre",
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

        yt, s2 = ch.add_awgn_and_decouple(batch, snr_ref_db)
        yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
        yd = yf[:, S:]

        st1 = est.stage1_pb_mmse(yf, xp, s2f)
        res_u1 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, doppler_aided_a=False)
        res_c1 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, doppler_aided_a=True)
        res_c3 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=3, doppler_aided_a=True)
        res_c5 = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=5, doppler_aided_a=True)
        res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
        res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)

        _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_u1 = _detect_16qam_syms_and_bits(yd, res_u1.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_pb = _detect_16qam_syms_and_bits(yd, st1.h_pred_all[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_dd = _detect_16qam_syms_and_bits(yd, res_dd.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)
        _, b_em = _detect_16qam_syms_and_bits(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)

        ber_perf_links.append(_per_link_ber(bd, b_perf))
        res_map = {
            "uncomp_sb": (res_u1.h_hat_all, b_u1),
            "pb_ls": (st1.h_pred_all, b_pb),
            "dd_leg": (res_dd.h_hat_all, b_dd),
            "sb_comp": (res_c1.h_hat_all, _syms_to_bits(res_c1.syms_hat, ch.xi_16qam, bit_lut)),
            "bb3_comp": (res_c3.h_hat_all, _syms_to_bits(res_c3.syms_hat, ch.xi_16qam, bit_lut)),
            "bb5_comp": (res_c5.h_hat_all, _syms_to_bits(res_c5.syms_hat, ch.xi_16qam, bit_lut)),
            "em_leg": (res_em.h_hat_all, b_em),
        }
        for k, (hh, bh) in res_map.items():
            nmse_links[k].append(_per_link_nmse(h_ref, hh))
            ber_links[k].append(_per_link_ber(bd, bh))

    nmse_arr = {k: np.concatenate(v) for k, v in nmse_links.items()}
    ber_arr = {k: np.concatenate(v) for k, v in ber_links.items()}
    ber_perf_arr = np.concatenate(ber_perf_links)
    total_links = ber_perf_arr.size

    # Fig. 1 (1x2): Empirical CDF of per-link NMSE | Tail comparison (Median vs Mean vs p95)
    c_styles = {
        "uncomp_sb": ("#a65628", "--", 2.0),
        "pb_ls": ("#d4a017", "-.", 2.0),
        "dd_leg": ("#1f77b4", "-", 2.1),
        "sb_comp": ("#00a8b5", "-", 2.2),
        "bb3_comp": ("#2ca02c", "--", 2.3),
        "bb5_comp": ("#ff7f0e", ":", 2.2),
        "em_leg": ("#e31a8c", "-", 2.3),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=170)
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

    # Panel (b): Grouped bar chart of Median vs Mean vs p95 NMSE (log y-axis)
    x_pos = np.arange(len(m_keys))
    w = 0.25
    meds = [float(np.median(nmse_arr[k])) for k in m_keys]
    means = [float(np.mean(nmse_arr[k])) for k in m_keys]
    p95s = [float(np.percentile(nmse_arr[k], 95)) for k in m_keys]
    axes[1].bar(x_pos - w, meds, width=w, color="#2ca02c", label="Median (p50)")
    axes[1].bar(x_pos, means, width=w, color="#1f77b4", label="Mean")
    axes[1].bar(x_pos + w, p95s, width=w, color="#d62728", label="Tail (p95)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_pos, ["Uncomp.\nSB", "PB-MMSE\n+ LS", "DD-MMSE\n+ Leg.", "Comp.\nSB", "Comp.\nBB3", "Comp.\nBB5", "Soft-EM\n+ Leg."], fontsize=8.0)
    axes[1].set_ylabel("Channel NMSE")
    axes[1].set_title(f"(b) Median vs. Mean vs. p95 Tail NMSE (SNR = {snr_ref_db:.0f} dB)")
    axes[1].grid(True, which="both", axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.2, loc="upper right")

    fig.suptitle(f"Exp. 3: Random Multi-UT Uplink Statistical Distribution ({total_links} Links, 16x16 UPA)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(RESULTS_DIR / "exp3_fig3_statistics.png", dpi=170)
    plt.close(fig)

    # Save Markdown & CSV statistics table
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


# =============================================================================
# Experiment 4: Uplink BB-Kalman vs. SB-Kalman Verification & Block-Length Tradeoff
# =============================================================================
def run_experiment_4_uplink_bb_tradeoff(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    results_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Exp. 4: Uplink BB-Kalman vs. SB-Kalman SNR sweep & block-length tradeoff."""
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 78)
    print("Experiment 4: Uplink BB-Kalman vs. SB-Kalman Verification & Block-Length Tradeoff")
    print("=" * 78)

    cfg = _make_uplink_cfg(600.0, 16)
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed + 400)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
    bit_lut = _build_16qam_bit_lut(ch)
    T_sd, S, S_tot, S_d = cfg.ofdm_symbol_duration_s, cfg.num_pilots, cfg.frame_length, cfg.num_data_symbols

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]

    # --- Part A: SNR sweep for B in {1, 3, 5, 15, 25} vs Perfect CSI & Soft-EM ---
    b_snr_list = [1, 3, 5, 15, 25]
    ber_perf = np.zeros(n_snr)
    ber_em = np.zeros(n_snr)
    nmse_em = np.zeros(n_snr)
    ber_b = {B: np.zeros(n_snr) for B in b_snr_list}
    nmse_b = {B: np.zeros(n_snr) for B in b_snr_list}

    for s_idx, snr_db in enumerate(snr_list):
        for batch in batches:
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, S_d)
            bd = batch.bits_data.reshape(N, S_d, 4)

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
            yd = yf[:, S:]
            st1 = est.stage1_pb_mmse(yf, xp, s2f)

            _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
            ber_perf[s_idx] += _calc_ber(bd, b_perf) / num_batches
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)
            _, b_em = _detect_16qam_syms_and_bits(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam, bit_lut)
            ber_em[s_idx] += _calc_ber(bd, b_em) / num_batches
            nmse_em[s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches

            for B in b_snr_list:
                res = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=B, doppler_aided_a=True)
                ber_b[B][s_idx] += _calc_ber(bd, _syms_to_bits(res.syms_hat, ch.xi_16qam, bit_lut)) / num_batches
                nmse_b[B][s_idx] += compute_nmse(h_ref, res.h_hat_all) / num_batches
        print(
            f"  SNR={snr_db:5.1f} dB | BER: Perf={ber_perf[s_idx]:.2e}, "
            + ", ".join(f"B={B}:{ber_b[B][s_idx]:.2e}" for B in b_snr_list)
            + " | NMSE: "
            + ", ".join(f"B={B}:{nmse_b[B][s_idx]:.4f}" for B in (1, 3, 5, 15, 25))
        )

    snr_arr = np.asarray(snr_list)
    b_styles = {
        1: ("#00a8b5", "-", "s", 2.3, "LS-Comp. SB-Kalman ($B=1$, 75 upd)"),
        3: ("#2ca02c", "--", "^", 2.3, "LS-Comp. BB-Kalman ($B=3$, 25 upd)"),
        5: ("#1f77b4", "-", "o", 2.2, "LS-Comp. BB-Kalman ($B=5$, 15 upd)"),
        15: ("#9467bd", "-.", "d", 2.1, "LS-Comp. BB-Kalman ($B=15$, 5 upd)"),
        25: ("#ff7f0e", ":", "v", 2.1, "LS-Comp. BB-Kalman ($B=25$, 3 upd)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=170)
    axes[0].semilogy(snr_arr, np.clip(ber_perf, 1e-6, 1.0), color="#3b4cc0", ls="-.", marker="o", lw=2.2, ms=5.4, label="Perfect CSI (16-QAM)")
    for B in b_snr_list:
        c, ls, mk, lw, lbl = b_styles[B]
        axes[0].semilogy(snr_arr, np.clip(ber_b[B], 1e-6, 1.0), linestyle=ls, marker=mk, color=c, lw=lw, ms=5.2, label=lbl)
        axes[1].semilogy(snr_arr, nmse_b[B], linestyle=ls, marker=mk, color=c, lw=lw, ms=5.2, label=lbl)
    axes[0].semilogy(snr_arr, np.clip(ber_em, 1e-6, 1.0), color="#e31a8c", ls="-", marker="s", lw=2.2, ms=5.2, label="Soft-Decision EM + Legendre")
    axes[1].semilogy(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.2, ms=5.2, label="Soft-Decision EM + Legendre")
    axes[0].set_title("(a) Uplink 16-QAM BER vs. SNR (SB vs. BB-Kalman)")
    axes[0].set_ylabel("Uncoded 16-QAM BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("(b) Uplink Channel NMSE vs. SNR (SB vs. BB-Kalman)")
    axes[1].set_ylabel("Channel NMSE")
    axes[1].set_ylim(1e-4, 1.0)
    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.6, loc="lower left")
    fig.suptitle("Exp. 4: Uplink BB-Kalman vs. SB-Kalman Performance (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp4_fig1_bb_vs_sb_ber_nmse.png", dpi=170)
    plt.close(fig)

    # --- Part B: Block-length tradeoff sweep B in {1, 2, 3, 5, 10, 15, 25, 75} ---
    b_sweep = [1, 2, 3, 5, 10, 15, 25, 75]
    sweep_snrs = [0.0, 5.0, 10.0]
    sweep_ber = {s: np.zeros(len(b_sweep)) for s in sweep_snrs}
    sweep_nmse = {s: np.zeros(len(b_sweep)) for s in sweep_snrs}
    sweep_ms = np.zeros(len(b_sweep))

    sw_batch = ch.sample_batch(batch_size * 2)
    N_sw = sw_batch.h_true.shape[0] * sw_batch.h_true.shape[1]
    h_sw = sw_batch.h_true.reshape(N_sw, S_tot)
    xp_sw = sw_batch.x_pilots.reshape(N_sw, S)
    xd_sw = sw_batch.x_data.reshape(N_sw, S_d)
    bd_sw = sw_batch.bits_data.reshape(N_sw, S_d, 4)

    sw_obs = {}
    for s_db in sweep_snrs:
        yt, s2 = ch.add_awgn_and_decouple(sw_batch, s_db)
        yf, s2f = yt.reshape(N_sw, S_tot), s2.reshape(N_sw)
        st1 = est.stage1_pb_mmse(yf, xp_sw, s2f)
        sw_obs[s_db] = (yf, s2f, st1)

    print("\n  [Uplink Block-Length Tradeoff Sweep (S_d = 75 data OFDM symbols)]")
    for b_idx, B in enumerate(b_sweep):
        for s_db in sweep_snrs:
            yf, s2f, st1 = sw_obs[s_db]
            res = kalman_beamspace_tracker(yf, xp_sw, xd_sw, st1, s2f, ch.xi_16qam, T_sd, block_size=B, doppler_aided_a=True)
            sweep_ber[s_db][b_idx] = _calc_ber(bd_sw, _syms_to_bits(res.syms_hat, ch.xi_16qam, bit_lut))
            sweep_nmse[s_db][b_idx] = compute_nmse(h_sw, res.h_hat_all)
        yf5, s2f5, st15 = sw_obs[5.0]
        _sync_if_cuda(device)
        n_rep = 3
        t0 = time.perf_counter()
        for _ in range(n_rep):
            kalman_beamspace_tracker(yf5, xp_sw, xd_sw, st15, s2f5, ch.xi_16qam, T_sd, block_size=B, doppler_aided_a=True)
        _sync_if_cuda(device)
        sweep_ms[b_idx] = (time.perf_counter() - t0) * 1e3 / (n_rep * sw_batch.h_true.shape[0])
        upd = (S_d + B - 1) // B
        print(
            f"    B={B:2d} ({upd:2d} upd) | BER@5dB={sweep_ber[5.0][b_idx]:.2e} | "
            f"NMSE@0dB={sweep_nmse[0.0][b_idx]:.4f}, @5dB={sweep_nmse[5.0][b_idx]:.4f}, "
            f"@10dB={sweep_nmse[10.0][b_idx]:.4f} | Time={sweep_ms[b_idx]:.3f} ms/frame"
        )

    b_arr = np.asarray(b_sweep)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), dpi=170)
    snr_sty = {0.0: ("#ff7f0e", "--", "^"), 5.0: ("#1f77b4", "-.", "o"), 10.0: ("#d62728", "-", "s")}
    for s_db in sweep_snrs:
        c, ls, mk = snr_sty[s_db]
        ber_ref = float(np.clip(sweep_ber[s_db][0], 1e-5, 1.0))
        mse_ref = float(sweep_nmse[s_db][0])
        axes[0].semilogy(b_arr, np.clip(sweep_ber[s_db], 1e-5, 1.0), linestyle=ls, marker=mk, color=c, lw=2.2, ms=5.5, label=f"BB-Kalman ({s_db:.0f} dB)")
        axes[0].axhline(ber_ref, color=c, linestyle=":", lw=1.7, alpha=0.85, label=f"SB-Kalman ref ({s_db:.0f} dB)")
        axes[1].semilogy(b_arr, sweep_nmse[s_db], linestyle=ls, marker=mk, color=c, lw=2.2, ms=5.5, label=f"BB-Kalman ({s_db:.0f} dB)")
        axes[1].axhline(mse_ref, color=c, linestyle=":", lw=1.7, alpha=0.85, label=f"SB-Kalman ref ({s_db:.0f} dB)")
    axes[0].set_title("(a) 16-QAM BER vs. block length $B$ (with SB ref)")
    axes[0].set_ylabel("Uncoded 16-QAM BER")
    axes[0].set_ylim(1e-5, 1.0)
    axes[1].set_title("(b) Channel NMSE vs. block length $B$ (with SB ref)")
    axes[1].set_ylabel("Channel NMSE")
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xticks(b_sweep, [str(b) for b in b_sweep])
        ax.set_xlabel("Block length $B$ (OFDM symbols)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.3, ncol=2, loc="upper left")

    ax2 = axes[2]
    ax2.plot(b_arr, sweep_ms, color="#d62728", ls="-", marker="o", lw=2.2, ms=6, label=f"Runtime ({device})")
    ax2.set_xscale("log")
    ax2.set_xticks(b_sweep, [str(b) for b in b_sweep])
    ax2.set_xlabel("Block length $B$ (OFDM symbols)")
    ax2.set_ylabel("Wall-clock time per 10-UT frame (ms)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.grid(True, which="both", linestyle="--", alpha=0.45)
    ax2.set_title("(c) Runtime & tracking updates ($\\lceil S_d/B \\rceil$) vs. $B$")
    ax2_r = ax2.twinx()
    ax2_r.semilogy(b_arr, np.ceil(float(S_d) / b_arr), color="#1f77b4", ls="--", marker="s", lw=1.9, ms=5, label="Updates per UT ($\\lceil S_d/B \\rceil$)")
    ax2_r.set_ylabel("Kalman updates per UT", color="#1f77b4")
    ax2_r.tick_params(axis="y", labelcolor="#1f77b4")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="upper right")

    fig.suptitle("Exp. 4: Uplink BB-Kalman Block-Length Tradeoff (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)", fontsize=11.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp4_fig2_block_length_tradeoff.png", dpi=170)
    plt.close(fig)

    out = {"snr_db": snr_arr, "ber_perfect_csi": ber_perf, "b_sweep": b_arr, "sweep_ms_per_frame": sweep_ms}
    for B in b_snr_list:
        out[f"ber_B{B}"] = ber_b[B]
        out[f"nmse_B{B}"] = nmse_b[B]
    return out


# =============================================================================
# Experiment 5: Uplink Random-UT mMIMO Full Block-Length Sweep (NMSE & BER vs. SNR)
# =============================================================================
def run_experiment_5_uplink_random_bb_sweep(
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    snr_ref_db: float = 5.0,
    results_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Exp. 5: Uplink mMIMO random-UT NMSE & 16-QAM BER vs. SNR across B in {1,2,3,5,15,25,75}."""
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    b_list = [1, 2, 3, 5, 15, 25, 75]
    print("\n" + "=" * 78)
    print("Experiment 5: Uplink mMIMO Random-UT BB-Kalman vs. SB-Kalman Sweep (16x16 UPA, K=10)")
    print("=" * 78)

    cfg = _make_uplink_cfg(600.0, 16)
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed + 500)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device)
    bit_lut = _build_16qam_bit_lut(ch)
    T_sd, S, S_tot, S_d = cfg.ofdm_symbol_duration_s, cfg.num_pilots, cfg.frame_length, cfg.num_data_symbols

    snr_list = list(cfg.snr_db_list)
    snr_arr = np.asarray(snr_list)
    i_ref = snr_list.index(snr_ref_db)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]

    nmse_store = {B: [[] for _ in snr_list] for B in b_list}
    ber_store = {B: [[] for _ in snr_list] for B in b_list}
    ber_perf_store = [[] for _ in snr_list]
    time_ms = {B: 0.0 for B in b_list}
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut

    for s_idx, snr_db in enumerate(snr_list):
        for batch in batches:
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, S_d)
            bd = batch.bits_data.reshape(N, S_d, 4)

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf, s2f = yt.reshape(N, S_tot), s2.reshape(N)
            yd = yf[:, S:]
            st1 = est.stage1_pb_mmse(yf, xp, s2f)

            _, b_perf = _detect_16qam_syms_and_bits(yd, h_ref[:, S:], s2f, ch.xi_16qam, bit_lut)
            ber_perf_store[s_idx].append(_per_link_ber(bd, b_perf))

            for B in b_list:
                _sync_if_cuda(device)
                t0 = time.perf_counter()
                res = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=B, doppler_aided_a=True)
                _sync_if_cuda(device)
                if s_idx == i_ref:
                    time_ms[B] += (time.perf_counter() - t0) * 1e3
                nmse_store[B][s_idx].append(_per_link_nmse(h_ref, res.h_hat_all))
                ber_store[B][s_idx].append(_per_link_ber(bd, _syms_to_bits(res.syms_hat, ch.xi_16qam, bit_lut)))

    ber_perf = np.array([np.concatenate(x).mean() for x in ber_perf_store])
    nmse_mat = {B: np.stack([np.concatenate(x) for x in nmse_store[B]]) for B in b_list}
    ber_mat = {B: np.stack([np.concatenate(x) for x in ber_store[B]]) for B in b_list}
    for B in b_list:
        time_ms[B] /= float(total_frames)

    print(f"  [Uplink Random UTs] total links={total_links}/SNR (16x16 UPA, K=10, Phase-Time LS Comp.)")
    for s_idx, snr_db in enumerate(snr_list):
        print(
            f"    SNR={snr_db:5.1f} dB | mean NMSE: "
            + ", ".join(f"B={B}:{nmse_mat[B][s_idx].mean():.4f}" for B in b_list)
        )

    styles_5 = {
        1: ("#e31a8c", "-", "s", 2.3, "LS-Comp. SB-Kalman ($B=1$, 75 upd)"),
        2: ("#00a8b5", "--", "o", 2.0, "LS-Comp. BB-Kalman ($B=2$, 38 upd)"),
        3: ("#2ca02c", "-", "^", 2.3, "LS-Comp. BB-Kalman ($B=3$, 25 upd)"),
        5: ("#1f77b4", "-.", "d", 2.2, "LS-Comp. BB-Kalman ($B=5$, 15 upd)"),
        15: ("#9467bd", "--", "v", 2.0, "LS-Comp. BB-Kalman ($B=15$, 5 upd)"),
        25: ("#ff7f0e", ":", "p", 2.1, "LS-Comp. BB-Kalman ($B=25$, 3 upd)"),
        75: ("#d62728", ":", "x", 2.1, "LS-Comp. BB-Kalman ($B=75$, 1 upd)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=170)
    for B in b_list:
        c, ls, mk, lw, lbl = styles_5[B]
        axes[0].semilogy(snr_arr, nmse_mat[B].mean(axis=1), linestyle=ls, marker=mk, color=c, lw=lw, ms=5.4, label=lbl)
    axes[0].set_title(f"(a) Uplink Channel NMSE vs. SNR ({total_links} random UT links/SNR)")
    axes[0].set_ylabel("Mean Frame-Average NMSE")
    axes[0].set_ylim(2e-4, 1.0)

    axes[1].semilogy(snr_arr, np.clip(ber_perf, 1e-6, 1.0), color="#3b4cc0", linestyle="-.", marker="o", lw=2.2, ms=5.4, label="Perfect CSI (16-QAM)")
    for B in b_list:
        c, ls, mk, lw, lbl = styles_5[B]
        axes[1].semilogy(snr_arr, np.clip(ber_mat[B].mean(axis=1), 1e-6, 1.0), linestyle=ls, marker=mk, color=c, lw=lw, ms=5.4, label=lbl)
    axes[1].set_title("(b) Uplink Uncoded 16-QAM BER vs. SNR")
    axes[1].set_ylabel("Mean Uncoded 16-QAM BER")
    axes[1].set_ylim(1e-5, 1.0)

    for ax in axes:
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(
        "Exp. 5: Uplink mMIMO Random-UT BB-Kalman vs. SB-Kalman Sweep (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)",
        fontsize=11.4, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp5_fig1_mmimo_random_mse_vs_snr.png", dpi=170)
    plt.close(fig)

    # Save statistics summary at SNR = snr_ref_db
    rows = []
    for B in b_list:
        nm, br = nmse_mat[B][i_ref], ber_mat[B][i_ref]
        rows.append({
            "block_size": B, "updates_per_ut": (S_d + B - 1) // B,
            "nmse_mean": float(nm.mean()), "nmse_median": float(np.median(nm)),
            "nmse_p95": float(np.percentile(nm, 95)),
            "ber_mean": float(br.mean()),
            "time_ms_per_frame": float(time_ms[B]),
            "speedup_vs_sb": float(time_ms[1] / max(time_ms[B], 1e-9)),
        })
    keys = list(rows[0].keys())
    with open(out_dir / "exp5_statistics.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(out_dir / "exp5_statistics.md", "w") as f:
        f.write(f"SNR = {snr_ref_db:.0f} dB, Uplink 16x16 UPA, K=10 UTs ({total_links} random links)\n\n")
        f.write("| Block $B$ | Updates $\\lceil S_d/B \\rceil$ | NMSE mean | NMSE median | NMSE p95 | BER mean | Time (ms/frame) | Speedup |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['block_size']} | {r['updates_per_ut']} | {r['nmse_mean']:.4f} | "
                f"{r['nmse_median']:.4f} | {r['nmse_p95']:.4f} | {r['ber_mean']:.2e} | "
                f"{r['time_ms_per_frame']:.2f} | {r['speedup_vs_sb']:.2f}x |\n"
            )
    print("\n  Exp. 5 Uplink Statistics @ SNR = %.0f dB:" % snr_ref_db)
    print(open(out_dir / "exp5_statistics.md").read())

    out = {"snr_db": snr_arr, "ber_perfect_csi": ber_perf}
    for B in b_list:
        out[f"nmse_B{B}"] = nmse_mat[B]
        out[f"ber_B{B}"] = ber_mat[B]
        out[f"time_ms_B{B}"] = np.array(time_ms[B])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Uplink SB/BB-Kalman Experiments on OpenNTN + Sionna 2")
    parser.add_argument("--device", type=str, default="auto",
                        help="'auto' (CUDA RTX GPU if available, else CPU), 'cpu', or 'cuda:0'.")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' (60 frames = 600 links/SNR) or 'full' (500 frames = 5000 links/SNR).")
    parser.add_argument("--exps", type=str, default="1,2,3,4,5", help="Comma list, e.g. '4,5'.")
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
    if 4 in exps:
        results.update({f"exp4_{k}": v for k, v in run_experiment_4_uplink_bb_tradeoff(
            device, num_frames, batch_size, args.seed).items()})
    if 5 in exps:
        results.update({f"exp5_{k}": v for k, v in run_experiment_5_uplink_random_bb_sweep(
            device, num_frames_stat, batch_size, args.seed).items()})

    np.savez(RESULTS_DIR / f"uplink_kalman_results_{args.mode}.npz", **results)
    print(f"\nTotal time {time.perf_counter()-t0:.1f}s. Uplink figures & results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
