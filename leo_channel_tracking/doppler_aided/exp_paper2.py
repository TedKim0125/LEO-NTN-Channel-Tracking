"""Full Reproduction of Paper 2 (Darya & Abdallah, IEEE WCL 2026) on OpenNTN + Sionna 2.

Reproduces Fig. 1(a), Fig. 1(b), Fig. 1(c), runtime benchmarks, and the BB-Kalman (B>=1)
comparison interface + downstream 16-QAM SER evaluation using OpenNTN 3GPP TR 38.811
NTN-CDL-C + Sionna 2 OFDM/16-QAM.

Usage:
    python -m leo_channel_tracking.run_project --stage paper2 --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
    python -m leo_channel_tracking.doppler_aided.exp_paper2 --mode quick --backend paper2_analytic
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

import openntn
import sionna.phy

from .config import Paper2Config
from .estimators import (
    Paper2Estimators,
    compute_doppler_mae,
    compute_nmse,
    estimate_doppler_cb,
    estimate_doppler_esprit,
    kalman_beamspace_tracker,
)
from .openntn_channel import OpenNTNPaper2Channel

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "paper2"


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return req


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _symbol_error_rate(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    return float(((x_true - x_hat).abs() > 1e-3).float().mean().item())


def _hard_16qam(y_tilde_d: torch.Tensor, h_d: torch.Tensor, sig2: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    y64 = y_tilde_d.to(torch.complex128)
    h64 = h_d.to(torch.complex128)
    s2 = sig2.to(torch.float64)[:, None]
    xi64 = xi.to(torch.complex128)
    x_eq = (h64.conj() / (h64.abs().square() + s2)) * y64
    idx = (x_eq[:, :, None] - xi64[None, None, :]).abs().argmin(dim=-1)
    return xi64[idx].to(y_tilde_d.dtype)


def run_reproduction(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Run all Paper 2 experiments and generate publication-quality figures & tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut

    print("=" * 78)
    print(f"Paper 2 Reproduction on OpenNTN ({cfg.channel_backend}) + Sionna 2")
    print(f"Device={device} | M={cfg.upa_mx}x{cfg.upa_my}={cfg.num_rx_ant} UPA, K={cfg.num_ut} UTs | "
          f"S={cfg.num_pilots}, S_tot={cfg.frame_length}, 16-QAM")
    print(f"T_sd={cfg.ofdm_symbol_duration_s*1e6:.2f} us, Nyquist={cfg.nyquist_doppler_hz/1e3:.2f} kHz | "
          f"Monte Carlo={total_frames} frames ({total_links} UT links) / SNR")
    print("=" * 78)

    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(
        cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s, ch.xi_16qam, device=device
    )

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    n_em = cfg.num_em_iters

    # Accumulators
    nmse_pb = np.zeros(n_snr)
    nmse_dd = np.zeros(n_snr)
    nmse_em = np.zeros(n_snr)
    nmse_kf1 = np.zeros(n_snr)
    nmse_ga1 = np.zeros(n_snr)
    nmse_bb = {B: np.zeros(n_snr) for B in cfg.kalman_block_sizes}
    nmse_kf_da = {B: np.zeros(n_snr) for B in (1, 2, 3, 5)}  # Paper-2 Eqs. (6)-(12) compensated Kalman

    mae_pb = np.zeros(n_snr)
    mae_dd = np.zeros(n_snr)
    mae_em = np.zeros(n_snr)
    mae_cb = np.zeros(n_snr)
    mae_esp = np.zeros(n_snr)
    mae_kf_da = {B: np.zeros(n_snr) for B in (1, 3, 5)}

    ser_perf = np.zeros(n_snr)
    ser_pb = np.zeros(n_snr)
    ser_kf1 = np.zeros(n_snr)
    ser_kf_da1 = np.zeros(n_snr)
    ser_kf_da3 = np.zeros(n_snr)
    ser_dd = np.zeros(n_snr)
    ser_em = np.zeros(n_snr)

    em_conv = {s_db: np.zeros(n_em) for s_db in cfg.em_conv_snr_db}

    # Pre-sample OpenNTN channel batches so all SNRs & methods evaluate on shared geometries
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
    nu_refs = [
        est.reference_doppler(b.h_true.reshape(-1, cfg.frame_length)) for b in batches
    ]

    # Timing accumulators (ms per 10-UT frame) at SNR = 5 dB
    t_dd_ms, t_em1_ms, t_kf1_ms, t_bb3_ms = 0.0, 0.0, 0.0, 0.0
    t_cnt = 0

    for s_idx, snr_db in enumerate(snr_list):
        is_conv_snr = snr_db in em_conv
        is_time_snr = abs(snr_db - 5.0) < 1e-6

        for b_idx, batch in enumerate(batches):
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, cfg.frame_length)
            xp = batch.x_pilots.reshape(N, cfg.num_pilots)
            xd = batch.x_data.reshape(N, cfg.num_data_symbols)
            nu_ref = nu_refs[b_idx]

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf = yt.reshape(N, cfg.frame_length)
            s2f = s2.reshape(N)

            # Stage 1: PB-MMSE + Phase-Time LS Doppler + Future CSI Prediction
            st1 = est.stage1_pb_mmse(yf, xp, s2f)

            # Stage 2A: DD-MMSE + Legendre Regularization
            _sync(device)
            t0 = time.perf_counter()
            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            _sync(device)
            if is_time_snr:
                t_dd_ms += (time.perf_counter() - t0) * 1e3 / batch_size

            # Stage 2B: Soft-Decision EM + Legendre Regularization
            _sync(device)
            t0 = time.perf_counter()
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=n_em, record_history=is_conv_snr)
            _sync(device)
            if is_time_snr:
                t_em1_ms += (time.perf_counter() - t0) * 1e3 / (batch_size * n_em)

            # Paper 1 [4] SB-Kalman (B=1) & GA-Kalman (B=1) + BB-Kalman (B>1) interface
            _sync(device)
            t0 = time.perf_counter()
            res_kf1 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
                block_size=1, mode="dd_kalman", doppler_aided_a=False,
            )
            _sync(device)
            if is_time_snr:
                t_kf1_ms += (time.perf_counter() - t0) * 1e3 / batch_size

            res_ga1 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
                block_size=1, mode="ga_kalman", doppler_aided_a=False,
            )

            # BB-Kalman (B >= 1) sweep
            nmse_bb[1][s_idx] += compute_nmse(h_ref, res_kf1.h_hat_all) / num_batches
            for B in cfg.kalman_block_sizes:
                if B == 1:
                    continue
                _sync(device)
                t0 = time.perf_counter()
                res_b = kalman_beamspace_tracker(
                    yf, xp, xd, st1, s2f, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
                    block_size=B, mode="dd_kalman", doppler_aided_a=False,
                )
                _sync(device)
                if is_time_snr and B == 3:
                    t_bb3_ms += (time.perf_counter() - t0) * 1e3 / batch_size
                nmse_bb[B][s_idx] += compute_nmse(h_ref, res_b.h_hat_all) / num_batches

            # Paper 2 Eqs. (6)-(12) Doppler-Compensated SB/BB-Kalman (B=1,2,3,5)
            res_da_map = {}
            for B in nmse_kf_da:
                res_da = kalman_beamspace_tracker(
                    yf, xp, xd, st1, s2f, ch.xi_16qam, cfg.ofdm_symbol_duration_s,
                    block_size=B, mode="dd_kalman", doppler_aided_a=True,
                )
                res_da_map[B] = res_da
                nmse_kf_da[B][s_idx] += compute_nmse(h_ref, res_da.h_hat_all) / num_batches
                if B in mae_kf_da:
                    mae_kf_da[B][s_idx] += (
                        compute_doppler_mae(nu_ref, res_da.nu_hat_hz, cfg.ofdm_symbol_duration_s)
                        / num_batches
                    )

            if is_time_snr:
                t_cnt += 1

            # Doppler Baselines: CB [7] & ESPRIT [5]
            nu_cb = estimate_doppler_cb(st1.h_pilot_mmse, cfg.ofdm_symbol_duration_s)
            nu_esp = estimate_doppler_esprit(st1.h_pilot_mmse, cfg.ofdm_symbol_duration_s)

            # Accumulate NMSE & MAE
            nmse_pb[s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse_dd[s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse_em[s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            nmse_kf1[s_idx] += compute_nmse(h_ref, res_kf1.h_hat_all) / num_batches
            nmse_ga1[s_idx] += compute_nmse(h_ref, res_ga1.h_hat_all) / num_batches

            mae_pb[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, cfg.ofdm_symbol_duration_s) / num_batches
            mae_dd[s_idx] += compute_doppler_mae(nu_ref, res_dd.nu_hat_hz, cfg.ofdm_symbol_duration_s) / num_batches
            mae_em[s_idx] += compute_doppler_mae(nu_ref, res_em.nu_hat_hz, cfg.ofdm_symbol_duration_s) / num_batches
            mae_cb[s_idx] += compute_doppler_mae(nu_ref, nu_cb, cfg.ofdm_symbol_duration_s) / num_batches
            mae_esp[s_idx] += compute_doppler_mae(nu_ref, nu_esp, cfg.ofdm_symbol_duration_s) / num_batches

            if is_conv_snr and res_em.h_iter_history is not None:
                for it_idx, h_it in enumerate(res_em.h_iter_history):
                    em_conv[snr_db][it_idx] += compute_nmse(h_ref, h_it) / num_batches

            # Downstream 16-QAM uncoded SER (strictly causal online symbols for P2-Comp. Kalman)
            yd = yf[:, cfg.num_pilots :]
            x_hat_perf = _hard_16qam(yd, h_ref[:, cfg.num_pilots :], s2f, ch.xi_16qam)
            x_hat_pb = _hard_16qam(yd, st1.h_pred_all[:, cfg.num_pilots :], s2f, ch.xi_16qam)
            x_hat_kf1 = _hard_16qam(yd, res_kf1.h_hat_all[:, cfg.num_pilots :], s2f, ch.xi_16qam)
            x_hat_kf_da1 = res_da_map[1].syms_hat
            x_hat_kf_da3 = res_da_map[3].syms_hat
            x_hat_dd = _hard_16qam(yd, res_dd.h_hat_all[:, cfg.num_pilots :], s2f, ch.xi_16qam)
            x_hat_em = _hard_16qam(yd, res_em.h_hat_all[:, cfg.num_pilots :], s2f, ch.xi_16qam)
            ser_perf[s_idx] += _symbol_error_rate(xd, x_hat_perf) / num_batches
            ser_pb[s_idx] += _symbol_error_rate(xd, x_hat_pb) / num_batches
            ser_kf1[s_idx] += _symbol_error_rate(xd, x_hat_kf1) / num_batches
            ser_kf_da1[s_idx] += _symbol_error_rate(xd, x_hat_kf_da1) / num_batches
            ser_kf_da3[s_idx] += _symbol_error_rate(xd, x_hat_kf_da3) / num_batches
            ser_dd[s_idx] += _symbol_error_rate(xd, x_hat_dd) / num_batches
            ser_em[s_idx] += _symbol_error_rate(xd, x_hat_em) / num_batches

        print(
            f"  SNR={snr_db:5.1f} dB | NMSE: KF1={nmse_kf1[s_idx]:.4f}, PB={nmse_pb[s_idx]:.4f}, "
            f"P2-KF(B=1/3/5)={nmse_kf_da[1][s_idx]:.4f}/{nmse_kf_da[3][s_idx]:.4f}/{nmse_kf_da[5][s_idx]:.4f}, "
            f"DD={nmse_dd[s_idx]:.4f}, EM={nmse_em[s_idx]:.4f} | "
            f"MAE(Hz): PB={mae_pb[s_idx]:5.1f}, P2-KF1={mae_kf_da[1][s_idx]:4.1f}, "
            f"DD={mae_dd[s_idx]:5.1f}, EM={mae_em[s_idx]:4.1f}"
        )

    t_dd_ms /= max(t_cnt, 1)
    t_em1_ms /= max(t_cnt, 1)
    t_kf1_ms /= max(t_cnt, 1)
    t_bb3_ms /= max(t_cnt, 1)
    print(
        f"\n  Runtime per 10-UT frame ({device}): DD-MMSE={t_dd_ms:.3f} ms, "
        f"EM (1 iter)={t_em1_ms:.3f} ms, SB-Kalman (B=1)={t_kf1_ms:.3f} ms, BB-Kalman (B=3)={t_bb3_ms:.3f} ms"
    )

    # =========================================================================
    # Figure 1: EM Convergence, Channel NMSE vs. SNR & Doppler MAE vs. SNR
    # Strictly vivid color palette — NO black or grey lines!
    # =========================================================================
    snr_arr = np.asarray(snr_list)
    iters = np.arange(1, n_em + 1)

    fig = plt.figure(figsize=(12.6, 8.6), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.15], hspace=0.32, wspace=0.26)

    # Panel (a): EM Convergence (spans top row)
    ax_a = fig.add_subplot(gs[0, :])
    conv_styles = {
        0.0: ("#1f77b4", "-o", "SNR = 0 dB"),
        5.0: ("#2ca02c", "--s", "SNR = 5 dB"),
        10.0: ("#d62728", "-.^", "SNR = 10 dB"),
    }
    for s_db in cfg.em_conv_snr_db:
        c, fmt, lbl = conv_styles.get(s_db, ("#9467bd", "-o", f"SNR = {s_db:.0f} dB"))
        ax_a.semilogy(iters, em_conv[s_db], fmt, color=c, lw=2.2, ms=6.0, label=lbl)
    ax_a.set_xticks(iters)
    ax_a.set_xlabel(r"EM iterations ($\iota$)")
    ax_a.set_ylabel("Channel NMSE")
    ax_a.set_ylim(1e-4, 1.0)
    ax_a.set_title("(a) Soft-Decision EM + Legendre Convergence vs. Iterations (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)")
    ax_a.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_a.legend(fontsize=9.2, ncol=3, loc="upper right")

    # Panel (b): Channel Estimation NMSE vs. SNR
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.semilogy(snr_arr, nmse_kf1, color="#a65628", ls="--", marker="x", lw=2.0, ms=6.0, label="Uncomp. SB-Kalman (B=1)")
    ax_b.semilogy(snr_arr, nmse_pb, color="#d62728", ls="-.", marker="^", lw=2.0, ms=5.8, label="PB-MMSE + Phase-Time LS")
    ax_b.semilogy(snr_arr, nmse_dd, color="#1f77b4", ls="-", marker="o", lw=2.2, ms=5.8, label="DD-MMSE + Legendre")
    ax_b.semilogy(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=6.0, label="Soft-Decision EM + Legendre (10 iters)")
    ax_b.semilogy(snr_arr, nmse_ga1, color="#2ca02c", ls=":", marker="d", lw=2.2, ms=5.8, label="Uncomp. GA-Kalman (B=1)")
    ax_b.set_xlabel("SNR (dB)")
    ax_b.set_ylabel("Channel NMSE")
    ax_b.set_ylim(1e-4, 1.0)
    ax_b.set_title("(b) Channel Estimation NMSE vs. SNR")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_b.legend(fontsize=8.0, loc="lower left")

    # Panel (c): Doppler Estimation MAE vs. SNR
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.semilogy(snr_arr, mae_esp, color="#ff7f0e", ls="--", marker="v", lw=2.0, ms=5.8, label="Subspace ESPRIT")
    ax_c.semilogy(snr_arr, mae_pb, color="#d62728", ls="-.", marker="^", lw=2.0, ms=5.8, label="PB-MMSE + Phase-Time LS")
    ax_c.semilogy(snr_arr, mae_cb, color="#9467bd", ls=":", marker="*", lw=2.2, ms=7.2, label="Correlation-Based (CB)")
    ax_c.semilogy(snr_arr, mae_dd, color="#1f77b4", ls="-", marker="o", lw=2.2, ms=5.8, label="DD-MMSE + Legendre")
    ax_c.semilogy(snr_arr, mae_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=6.0, label="Soft-Decision EM + Legendre")
    ax_c.set_xlabel("SNR (dB)")
    ax_c.set_ylabel("Doppler Estimation MAE (Hz)")
    ax_c.set_ylim(1.0, 2e4)
    ax_c.set_title("(c) Doppler Estimation MAE vs. SNR")
    ax_c.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_c.legend(fontsize=8.1, loc="lower left")

    fig.suptitle(
        f"Uplink Data-Aided Channel & Doppler Estimation on OpenNTN ({cfg.channel_backend}) + Sionna 2 — "
        f"Uncompensated LEO Doppler (2 GHz, 600 km, 16x16 UPA, K=10)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    fig.savefig(out_dir / "paper2_fig1_reproduction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: LS-Compensated vs. Uncompensated SB/BB-Kalman (B>=1) & 16-QAM SER
    # Strictly vivid color palette — NO black or grey lines!
    # =========================================================================
    fig2, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180)

    # Panel (a): Uncompensated vs. Phase-Time LS Compensated SB/BB-Kalman vs. DD-MMSE / EM
    axes[0].semilogy(snr_arr, nmse_bb[1], color="#a65628", ls="--", marker="x", lw=1.9, ms=5.5,
                     label="Uncomp. SB-Kalman (B=1)")
    axes[0].semilogy(snr_arr, nmse_bb[2], color="#d62728", ls=":", marker="v", lw=1.9, ms=5.5,
                     label="Uncomp. BB-Kalman (B=2)")
    axes[0].semilogy(snr_arr, nmse_pb, color="#d4a017", ls="-.", marker="^", lw=2.0, ms=5.2,
                     label="PB-MMSE + Phase-Time LS")
    axes[0].semilogy(snr_arr, nmse_kf_da[1], color="#00a8b5", ls="-", marker="d", lw=2.2, ms=5.5,
                     label="LS-Comp. SB-Kalman (B=1)")
    axes[0].semilogy(snr_arr, nmse_kf_da[2], color="#9467bd", ls="--", marker="o", lw=2.0, ms=5.0,
                     label="LS-Comp. BB-Kalman (B=2)")
    axes[0].semilogy(snr_arr, nmse_kf_da[3], color="#2ca02c", ls="-.", marker="^", lw=2.1, ms=5.2,
                     label="LS-Comp. BB-Kalman (B=3)")
    axes[0].semilogy(snr_arr, nmse_kf_da[5], color="#ff7f0e", ls=":", marker="p", lw=2.1, ms=5.5,
                     label="LS-Comp. BB-Kalman (B=5)")
    axes[0].semilogy(snr_arr, nmse_dd, color="#1f77b4", ls="-", marker="o", lw=2.0, ms=5.2,
                     label="DD-MMSE + Legendre")
    axes[0].semilogy(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.6,
                     label="Soft-Decision EM + Legendre")
    axes[0].set_title("(a) Uplink Phase-Time LS Doppler-Compensated SB/BB-Kalman (B>=1)")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Channel NMSE")
    axes[0].set_ylim(1e-4, 1.5)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.3, loc="lower left", ncol=1)

    # Panel (b): Downstream 16-QAM Uncoded SER vs. SNR + Runtime box
    axes[1].semilogy(snr_arr, np.clip(ser_perf, 1e-6, 1.0), color="#3b4cc0", ls="-.", marker="o", lw=2.2, ms=5.5,
                     label="Perfect CSI (16-QAM)")
    axes[1].semilogy(snr_arr, np.clip(ser_kf1, 1e-6, 1.0), color="#a65628", ls="--", marker="x", lw=1.9, ms=5.8,
                     label="Uncomp. SB-Kalman (B=1)")
    axes[1].semilogy(snr_arr, np.clip(ser_pb, 1e-6, 1.0), color="#d4a017", ls="-.", marker="^", lw=1.9, ms=5.5,
                     label="PB-MMSE + Phase-Time LS")
    axes[1].semilogy(snr_arr, np.clip(ser_kf_da1, 1e-6, 1.0), color="#00a8b5", ls="-", marker="d", lw=2.1, ms=5.4,
                     label="LS-Comp. SB-Kalman (B=1)")
    axes[1].semilogy(snr_arr, np.clip(ser_kf_da3, 1e-6, 1.0), color="#2ca02c", ls="--", marker="^", lw=2.0, ms=5.2,
                     label="LS-Comp. BB-Kalman (B=3)")
    axes[1].semilogy(snr_arr, np.clip(ser_dd, 1e-6, 1.0), color="#1f77b4", ls="-", marker="o", lw=2.1, ms=5.4,
                     label="DD-MMSE + Legendre")
    axes[1].semilogy(snr_arr, np.clip(ser_em, 1e-6, 1.0), color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.8,
                     label="Soft-Decision EM + Legendre")
    axes[1].set_title("(b) Uplink 16-QAM Uncoded Symbol Error Rate (SER)")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded 16-QAM SER")
    axes[1].set_ylim(1e-5, 1.0)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.6, loc="lower left")
    axes[1].text(
        0.97, 0.96,
        f"Runtime / 10-UT frame ({device}):\n"
        f"DD-MMSE + Leg.: {t_dd_ms:.2f} ms\n"
        f"EM + Leg. (1 iter): {t_em1_ms:.2f} ms\n"
        f"SB-Kalman (B=1): {t_kf1_ms:.2f} ms\n"
        f"BB-Kalman (B=3): {t_bb3_ms:.2f} ms",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f7f9fc", edgecolor="#bbbbbb"),
    )

    fig2.suptitle(
        "Uplink Doppler-Compensated SB/BB-Kalman (B>=1) vs. Data-Aided Estimators & 16-QAM SER",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "paper2_fig2_bb_kalman_and_ser.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # Save CSV, Markdown Summary & NPZ
    # =========================================================================
    csv_lines = [
        "snr_db,nmse_uncomp_sb_b1,nmse_pb_ls,nmse_comp_sb_b1,nmse_comp_bb_b3,nmse_comp_bb_b5,"
        "nmse_dd_legendre,nmse_em_legendre,nmse_ga_kalman,nmse_uncomp_bb_b2,"
        "mae_esprit_hz,mae_pb_ls_hz,mae_cb_hz,mae_comp_sb_b1_hz,mae_dd_hz,mae_em_hz,"
        "ser_perf,ser_uncomp_sb_b1,ser_pb_ls,ser_comp_sb_b1,ser_comp_bb_b3,ser_dd,ser_em"
    ]
    md_lines = [
        f"# Beamspace Channel & Doppler Estimation Summary (`{cfg.channel_backend}`, {total_links} UT links/SNR, {device})\n",
        "| SNR (dB) | Uncomp. SB ($B=1$) | PB-MMSE + LS | **LS-Comp. SB ($B=1$)** | **LS-Comp. BB ($B=3$)** | **LS-Comp. BB ($B=5$)** | DD-MMSE + Leg. | **EM + Leg. (10 it)** | LS MAE (Hz) | Comp-SB MAE (Hz) | EM MAE (Hz) | Comp-SB SER | EM SER |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s_db in enumerate(snr_list):
        csv_lines.append(
            f"{s_db:.1f},{nmse_kf1[i]:.6f},{nmse_pb[i]:.6f},"
            f"{nmse_kf_da[1][i]:.6f},{nmse_kf_da[3][i]:.6f},{nmse_kf_da[5][i]:.6f},"
            f"{nmse_dd[i]:.6f},{nmse_em[i]:.6f},{nmse_ga1[i]:.6f},{nmse_bb[2][i]:.6f},"
            f"{mae_esp[i]:.2f},{mae_pb[i]:.2f},{mae_cb[i]:.2f},{mae_kf_da[1][i]:.2f},"
            f"{mae_dd[i]:.2f},{mae_em[i]:.2f},"
            f"{ser_perf[i]:.6f},{ser_kf1[i]:.6f},{ser_pb[i]:.6f},"
            f"{ser_kf_da1[i]:.6f},{ser_kf_da3[i]:.6f},{ser_dd[i]:.6f},{ser_em[i]:.6f}"
        )
        md_lines.append(
            f"| {s_db:4.1f} | {nmse_kf1[i]:.4f} | {nmse_pb[i]:.4f} | "
            f"**{nmse_kf_da[1][i]:.4f}** | **{nmse_kf_da[3][i]:.4f}** | **{nmse_kf_da[5][i]:.4f}** | "
            f"{nmse_dd[i]:.4f} | **{nmse_em[i]:.4f}** | "
            f"{mae_pb[i]:.1f} | {mae_kf_da[1][i]:.1f} | **{mae_em[i]:.1f}** | "
            f"{ser_kf_da1[i]:.2e} | {ser_em[i]:.2e} |"
        )
    (out_dir / "paper2_results_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "paper2_results_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    out_dict: Dict[str, np.ndarray] = {
        "snr_db": snr_arr,
        "em_iters": iters,
        "nmse_kalman_b1": nmse_kf1,
        "nmse_pb_mmse": nmse_pb,
        "nmse_dd_mmse": nmse_dd,
        "nmse_em": nmse_em,
        "nmse_ga_kalman": nmse_ga1,
        "mae_esprit_hz": mae_esp,
        "mae_pb_hz": mae_pb,
        "mae_cb_hz": mae_cb,
        "mae_dd_hz": mae_dd,
        "mae_em_hz": mae_em,
        "ser_perfect": ser_perf,
        "ser_kalman_b1": ser_kf1,
        "ser_pb_mmse": ser_pb,
        "ser_p2_kf_b1": ser_kf_da1,
        "ser_p2_kf_b3": ser_kf_da3,
        "ser_dd_mmse": ser_dd,
        "ser_em": ser_em,
        "runtime_ms_dd": np.array(t_dd_ms),
        "runtime_ms_em1": np.array(t_em1_ms),
        "runtime_ms_kf1": np.array(t_kf1_ms),
        "runtime_ms_bb3": np.array(t_bb3_ms),
    }
    for s_db, arr in em_conv.items():
        out_dict[f"em_conv_{int(s_db)}dB"] = arr
    for B, arr in nmse_bb.items():
        out_dict[f"nmse_bb_B{B}"] = arr
    for B, arr in nmse_kf_da.items():
        out_dict[f"nmse_kf_da_B{B}"] = arr
    for B, arr in mae_kf_da.items():
        out_dict[f"mae_kf_da_B{B}"] = arr
    plot_paper2_linear_figures(out_dict, out_dir, cfg.channel_backend, device)
    return out_dict


def plot_paper2_linear_figures(
    res: Dict[str, np.ndarray],
    out_dir: Path,
    channel_backend: str = "openntn_cdl",
    device: str = "cpu",
) -> None:
    """Render companion linear-Y-axis figures from identical data without altering log-Y plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snr_arr = np.asarray(res["snr_db"], dtype=float)
    iters = np.asarray(res["em_iters"], dtype=int)

    nmse_kf1 = np.asarray(res["nmse_kalman_b1"], dtype=float)
    nmse_pb = np.asarray(res["nmse_pb_mmse"], dtype=float)
    nmse_dd = np.asarray(res["nmse_dd_mmse"], dtype=float)
    nmse_em = np.asarray(res["nmse_em"], dtype=float)
    nmse_ga1 = np.asarray(res["nmse_ga_kalman"], dtype=float)

    mae_esp = np.asarray(res["mae_esprit_hz"], dtype=float)
    mae_pb = np.asarray(res["mae_pb_hz"], dtype=float)
    mae_cb = np.asarray(res["mae_cb_hz"], dtype=float)
    mae_dd = np.asarray(res["mae_dd_hz"], dtype=float)
    mae_em = np.asarray(res["mae_em_hz"], dtype=float)

    nmse_bb1 = np.asarray(res["nmse_bb_B1"], dtype=float)
    nmse_bb2 = np.asarray(res["nmse_bb_B2"], dtype=float)
    nmse_kf_da1 = np.asarray(res["nmse_kf_da_B1"], dtype=float)
    nmse_kf_da2 = np.asarray(res["nmse_kf_da_B2"], dtype=float)
    nmse_kf_da3 = np.asarray(res["nmse_kf_da_B3"], dtype=float)
    nmse_kf_da5 = np.asarray(res["nmse_kf_da_B5"], dtype=float)

    ser_perf = np.asarray(res["ser_perfect"], dtype=float)
    ser_kf1 = np.asarray(res["ser_kalman_b1"], dtype=float)
    ser_pb = np.asarray(res["ser_pb_mmse"], dtype=float)
    ser_kf_da1 = np.asarray(res["ser_p2_kf_b1"], dtype=float)
    ser_kf_da3 = np.asarray(res["ser_p2_kf_b3"], dtype=float)
    ser_dd = np.asarray(res["ser_dd_mmse"], dtype=float)
    ser_em = np.asarray(res["ser_em"], dtype=float)

    t_dd_ms = float(np.asarray(res["runtime_ms_dd"]).item())
    t_em1_ms = float(np.asarray(res["runtime_ms_em1"]).item())
    t_kf1_ms = float(np.asarray(res["runtime_ms_kf1"]).item())
    t_bb3_ms = float(np.asarray(res["runtime_ms_bb3"]).item())

    # =========================================================================
    # Companion Figure 1 (Linear Y-Axis): EM Convergence, Channel NMSE & Doppler MAE
    # =========================================================================
    fig = plt.figure(figsize=(12.6, 8.8), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.18], hspace=0.34, wspace=0.26)

    # Panel (a): EM Convergence (Linear Y-Axis)
    ax_a = fig.add_subplot(gs[0, :])
    conv_specs = [
        (0, "#1f77b4", "-o", "SNR = 0 dB"),
        (5, "#2ca02c", "--s", "SNR = 5 dB"),
        (10, "#d62728", "-.^", "SNR = 10 dB"),
    ]
    for s_int, c, fmt, lbl in conv_specs:
        key = f"em_conv_{s_int}dB"
        if key in res:
            ax_a.plot(iters, np.asarray(res[key], dtype=float), fmt, color=c, lw=2.2, ms=6.0, label=lbl)
    ax_a.set_xticks(iters)
    ax_a.set_xlabel(r"EM iterations ($\iota$)")
    ax_a.set_ylabel("Channel NMSE (Linear Scale)")
    ax_a.set_ylim(-0.004, 0.132)
    ax_a.set_title(
        "(a) Soft-Decision EM + Legendre Convergence vs. Iterations — Linear Y-Axis (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)"
    )
    ax_a.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_a.legend(fontsize=9.2, ncol=3, loc="upper right")

    # Zoomed linear inset in Panel (a) for SNR = 5 dB & 10 dB convergence detail
    ax_a_in = ax_a.inset_axes([0.45, 0.19, 0.51, 0.36])
    for s_int, c, fmt, _ in conv_specs[1:]:
        key = f"em_conv_{s_int}dB"
        if key in res:
            ax_a_in.plot(iters, np.asarray(res[key], dtype=float), fmt, color=c, lw=1.8, ms=4.5)
    ax_a_in.set_xticks(iters)
    ax_a_in.set_ylim(-0.0008, 0.028)
    ax_a_in.set_title("Linear Zoom: SNR = 5 dB & 10 dB", fontsize=8.0, pad=2.5)
    ax_a_in.tick_params(labelsize=7.5)
    ax_a_in.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Channel Estimation NMSE vs. SNR (Linear Y-Axis)
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.plot(snr_arr, nmse_kf1, color="#a65628", ls="--", marker="x", lw=2.0, ms=6.0, label="Uncomp. SB-Kalman (B=1)")
    ax_b.plot(snr_arr, nmse_pb, color="#d62728", ls="-.", marker="^", lw=2.0, ms=5.8, label="PB-MMSE + Phase-Time LS")
    ax_b.plot(snr_arr, nmse_dd, color="#1f77b4", ls="-", marker="o", lw=2.2, ms=5.8, label="DD-MMSE + Legendre")
    ax_b.plot(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=6.0, label="Soft-Decision EM + Legendre (10 iters)")
    ax_b.plot(snr_arr, nmse_ga1, color="#2ca02c", ls=":", marker="d", lw=2.2, ms=5.8, label="Uncomp. GA-Kalman (B=1)")
    ax_b.set_xlabel("SNR (dB)")
    ax_b.set_ylabel("Channel NMSE (Linear Scale)")
    ax_b.set_ylim(-0.018, 0.59)
    ax_b.set_title("(b) Channel Estimation NMSE vs. SNR (Linear Y-Axis)")
    ax_b.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_b.legend(fontsize=7.5, loc="upper right")

    # Zoomed linear inset in Panel (b) for SNR >= 2.5 dB (placed in clear right-middle whitespace)
    ax_b_in = ax_b.inset_axes([0.52, 0.31, 0.44, 0.31])
    mask_hi = snr_arr >= 2.5
    ax_b_in.plot(snr_arr[mask_hi], nmse_kf1[mask_hi], color="#a65628", ls="--", marker="x", lw=1.6, ms=4.3)
    ax_b_in.plot(snr_arr[mask_hi], nmse_pb[mask_hi], color="#d62728", ls="-.", marker="^", lw=1.6, ms=4.0)
    ax_b_in.plot(snr_arr[mask_hi], nmse_dd[mask_hi], color="#1f77b4", ls="-", marker="o", lw=1.7, ms=4.0)
    ax_b_in.plot(snr_arr[mask_hi], nmse_em[mask_hi], color="#e31a8c", ls="-", marker="s", lw=1.9, ms=4.3)
    ax_b_in.plot(snr_arr[mask_hi], nmse_ga1[mask_hi], color="#2ca02c", ls=":", marker="d", lw=1.7, ms=4.0)
    ax_b_in.set_ylim(-0.003, 0.138)
    ax_b_in.set_xticks([2.5, 5.0, 7.5, 10.0])
    ax_b_in.set_title("Linear Zoom (2.5–10 dB)", fontsize=7.6, pad=2.0)
    ax_b_in.tick_params(labelsize=7.0)
    ax_b_in.grid(True, linestyle=":", alpha=0.5)

    # Panel (c): Doppler Estimation MAE vs. SNR (Linear Y-Axis + Linear Zoom excluding ESPRIT outlier scale)
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.plot(snr_arr, mae_esp, color="#ff7f0e", ls="--", marker="v", lw=2.0, ms=5.8, label="Subspace ESPRIT")
    ax_c.plot(snr_arr, mae_pb, color="#d62728", ls="-.", marker="^", lw=2.0, ms=5.8, label="PB-MMSE + Phase-Time LS")
    ax_c.plot(snr_arr, mae_cb, color="#9467bd", ls=":", marker="*", lw=2.2, ms=7.2, label="Correlation-Based (CB)")
    ax_c.plot(snr_arr, mae_dd, color="#1f77b4", ls="-", marker="o", lw=2.2, ms=5.8, label="DD-MMSE + Legendre")
    ax_c.plot(snr_arr, mae_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=6.0, label="Soft-Decision EM + Legendre")
    ax_c.set_xlabel("SNR (dB)")
    ax_c.set_ylabel("Doppler Estimation MAE (Hz, Linear)")
    ax_c.set_ylim(-200.0, 6500.0)
    ax_c.set_title("(c) Doppler Estimation MAE vs. SNR (Linear Y-Axis)")
    ax_c.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_c.legend(fontsize=7.5, loc="upper right")

    # Linear zoomed inset for the 0–125 Hz algorithms placed cleanly below ESPRIT curve
    ax_c_in = ax_c.inset_axes([0.11, 0.14, 0.52, 0.35])
    ax_c_in.plot(snr_arr, mae_pb, color="#d62728", ls="-.", marker="^", lw=1.7, ms=4.2)
    ax_c_in.plot(snr_arr, mae_cb, color="#9467bd", ls=":", marker="*", lw=1.9, ms=5.4)
    ax_c_in.plot(snr_arr, mae_dd, color="#1f77b4", ls="-", marker="o", lw=1.8, ms=4.2)
    ax_c_in.plot(snr_arr, mae_em, color="#e31a8c", ls="-", marker="s", lw=2.0, ms=4.4)
    ax_c_in.set_ylim(-4.0, 126.0)
    ax_c_in.set_title("Linear Zoom: 0–125 Hz (Excl. ESPRIT)", fontsize=7.6, pad=2.0)
    ax_c_in.tick_params(labelsize=7.0)
    ax_c_in.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(
        f"Uplink Data-Aided Channel & Doppler Estimation on OpenNTN ({channel_backend}) + Sionna 2 — "
        f"Linear Y-Axis View (2 GHz, 600 km, 16x16 UPA, K=10)",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    fig.savefig(out_dir / "paper2_fig1_reproduction_linear.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Companion Figure 2 (Linear Y-Axis): SB/BB-Kalman (B>=1) & 16-QAM SER
    # =========================================================================
    fig2, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=180)

    # Panel (a): Channel NMSE vs. SNR (Linear Y-Axis)
    axes[0].plot(snr_arr, nmse_bb1, color="#a65628", ls="--", marker="x", lw=1.9, ms=5.5,
                 label="Uncomp. SB-Kalman (B=1)")
    axes[0].plot(snr_arr, nmse_bb2, color="#d62728", ls=":", marker="v", lw=1.9, ms=5.5,
                 label="Uncomp. BB-Kalman (B=2)")
    axes[0].plot(snr_arr, nmse_pb, color="#d4a017", ls="-.", marker="^", lw=2.0, ms=5.2,
                 label="PB-MMSE + Phase-Time LS")
    axes[0].plot(snr_arr, nmse_kf_da1, color="#00a8b5", ls="-", marker="d", lw=2.2, ms=5.5,
                 label="LS-Comp. SB-Kalman (B=1)")
    axes[0].plot(snr_arr, nmse_kf_da2, color="#9467bd", ls="--", marker="o", lw=2.0, ms=5.0,
                 label="LS-Comp. BB-Kalman (B=2)")
    axes[0].plot(snr_arr, nmse_kf_da3, color="#2ca02c", ls="-.", marker="^", lw=2.1, ms=5.2,
                 label="LS-Comp. BB-Kalman (B=3)")
    axes[0].plot(snr_arr, nmse_kf_da5, color="#ff7f0e", ls=":", marker="p", lw=2.1, ms=5.5,
                 label="LS-Comp. BB-Kalman (B=5)")
    axes[0].plot(snr_arr, nmse_dd, color="#1f77b4", ls="-", marker="o", lw=2.0, ms=5.2,
                 label="DD-MMSE + Legendre")
    axes[0].plot(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.6,
                 label="Soft-Decision EM + Legendre")
    axes[0].set_title("(a) Uplink Phase-Time LS Doppler-Compensated SB/BB-Kalman (Linear Y-Axis)")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Channel NMSE (Linear Scale)")
    axes[0].set_ylim(-0.025, 1.12)
    axes[0].grid(True, which="major", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=6.8, loc="upper right", ncol=2, columnspacing=0.9, handlelength=2.1)

    # Linear zoomed inset in Panel (a) placed cleanly between Uncomp. B=2 (y>=0.665) and lower curves
    ax2a_in = axes[0].inset_axes([0.45, 0.22, 0.51, 0.32])
    mask_0 = snr_arr >= 0.0
    ax2a_in.plot(snr_arr[mask_0], nmse_bb1[mask_0], color="#a65628", ls="--", marker="x", lw=1.5, ms=4.0)
    ax2a_in.plot(snr_arr[mask_0], nmse_pb[mask_0], color="#d4a017", ls="-.", marker="^", lw=1.5, ms=3.9)
    ax2a_in.plot(snr_arr[mask_0], nmse_dd[mask_0], color="#1f77b4", ls="-", marker="o", lw=1.6, ms=3.9)
    ax2a_in.plot(snr_arr[mask_0], nmse_em[mask_0], color="#e31a8c", ls="-", marker="s", lw=1.9, ms=4.2)
    ax2a_in.plot(snr_arr[mask_0], nmse_kf_da1[mask_0], color="#00a8b5", ls="-", marker="d", lw=1.7, ms=4.0)
    ax2a_in.plot(snr_arr[mask_0], nmse_kf_da3[mask_0], color="#2ca02c", ls="-.", marker="^", lw=1.7, ms=3.9)
    ax2a_in.plot(snr_arr[mask_0], nmse_kf_da5[mask_0], color="#ff7f0e", ls=":", marker="p", lw=1.7, ms=4.0)
    ax2a_in.set_ylim(-0.005, 0.215)
    ax2a_in.set_xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ax2a_in.set_title("Linear Zoom (0–10 dB, Excl. Uncomp. B=2)", fontsize=7.4, pad=2.0)
    ax2a_in.tick_params(labelsize=6.9)
    ax2a_in.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Downstream 16-QAM Uncoded SER vs. SNR (Linear Y-Axis) + Runtime box
    axes[1].plot(snr_arr, ser_perf, color="#3b4cc0", ls="-.", marker="o", lw=2.2, ms=5.5,
                 label="Perfect CSI (16-QAM)")
    axes[1].plot(snr_arr, ser_kf1, color="#a65628", ls="--", marker="x", lw=1.9, ms=5.8,
                 label="Uncomp. SB-Kalman (B=1)")
    axes[1].plot(snr_arr, ser_pb, color="#d4a017", ls="-.", marker="^", lw=1.9, ms=5.5,
                 label="PB-MMSE + Phase-Time LS")
    axes[1].plot(snr_arr, ser_kf_da1, color="#00a8b5", ls="-", marker="d", lw=2.1, ms=5.4,
                 label="LS-Comp. SB-Kalman (B=1)")
    axes[1].plot(snr_arr, ser_kf_da3, color="#2ca02c", ls="--", marker="^", lw=2.0, ms=5.2,
                 label="LS-Comp. BB-Kalman (B=3)")
    axes[1].plot(snr_arr, ser_dd, color="#1f77b4", ls="-", marker="o", lw=2.1, ms=5.4,
                 label="DD-MMSE + Legendre")
    axes[1].plot(snr_arr, ser_em, color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.8,
                 label="Soft-Decision EM + Legendre")
    axes[1].set_title("(b) Uplink 16-QAM Uncoded Symbol Error Rate (Linear Y-Axis)")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded 16-QAM SER (Linear Scale)")
    axes[1].set_ylim(-0.02, 0.70)
    axes[1].grid(True, which="major", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].text(
        0.97, 0.56,
        f"Runtime / 10-UT frame ({device}):\n"
        f"DD-MMSE + Leg.: {t_dd_ms:.2f} ms\n"
        f"EM + Leg. (1 iter): {t_em1_ms:.2f} ms\n"
        f"SB-Kalman (B=1): {t_kf1_ms:.2f} ms\n"
        f"BB-Kalman (B=3): {t_bb3_ms:.2f} ms",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#f7f9fc", edgecolor="#bbbbbb"),
    )

    fig2.suptitle(
        "Uplink Doppler-Compensated SB/BB-Kalman (B>=1) vs. Data-Aided Estimators & 16-QAM SER — Linear Y-Axis View",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "paper2_fig2_bb_kalman_and_ser_linear.png", dpi=180)
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Paper 2 (Darya & Abdallah, IEEE WCL 2026) on OpenNTN + Sionna 2"
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' (100 frames = 1000 UT links/SNR) or 'full' (1000 frames = 10000 UT links/SNR).")
    parser.add_argument("--backend", type=str, choices=["openntn_cdl", "paper2_analytic"],
                        default="openntn_cdl", help="Channel backend: OpenNTN NTN-CDL-C (default) or Paper 2 analytic.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--plot-linear-only", action="store_true",
                        help="Generate linear-Y companion plots from existing saved NPZ without re-running or altering log-Y plots.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = RESULTS_DIR / f"paper2_results_{args.mode}_{args.backend}.npz"

    if args.plot_linear_only:
        if not npz_path.exists():
            raise FileNotFoundError(f"Saved NPZ not found: {npz_path}")
        env_path = RESULTS_DIR / "environment.json"
        saved_dev = "cpu"
        if env_path.exists():
            saved_dev = json.loads(env_path.read_text(encoding="utf-8")).get("device", "cpu")
        with np.load(npz_path) as data:
            res_dict = {k: data[k] for k in data.files}
        plot_paper2_linear_figures(res_dict, RESULTS_DIR, args.backend, saved_dev)
        print(f"Linear-Y companion figures generated from {npz_path} into {RESULTS_DIR}")
        return

    device = _resolve_device(args.device)
    cfg = Paper2Config(channel_backend=args.backend)
    num_frames, batch_size = (100, 25) if args.mode == "quick" else (1000, 50)

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "openntn": openntn.__version__,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "mode": args.mode,
        "backend": args.backend,
    }
    (RESULTS_DIR / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    res = run_reproduction(cfg, device, num_frames, batch_size, args.seed, RESULTS_DIR)
    np.savez(npz_path, **res)
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s. Outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

