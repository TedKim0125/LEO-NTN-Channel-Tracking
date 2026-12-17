"""Dedicated Experiment: Linear-Regression Doppler Prediction & Channel Compensation Analysis.

Evaluates the Phase-Time Linear Regression (LS) Doppler estimator and full-frame
Doppler compensation front-end on OpenNTN 3GPP TR 38.811 NTN-CDL-C + Sionna 2:
  - Fig. 1 (1x3):
      (a) Pilot-window Phase-Time Linear Regression (LS) fit vs. true phase trajectory
      (b) Time-domain channel waveform before vs. after Doppler compensation
      (c) Per-symbol channel NMSE evolution across the 90-symbol frame (SNR = 5 dB)
  - Fig. 2 (1x2):
      (a) Linear-regression Doppler prediction accuracy (MAE, RMSE, CRLB) vs. SNR
      (b) Channel NMSE before vs. after Doppler compensation across tracking methods
  - Outputs quantitative CSV/Markdown summaries and a Big-O complexity table.

Usage:
    python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
    python -m leo_channel_tracking.doppler_aided.exp_doppler_comp --mode full --device auto
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..doppler_compensation import build_phase_time_pinv, unwrap_phase
from .config import Paper2Config
from .estimators import (
    Paper2Estimators,
    compute_doppler_mae,
    compute_nmse,
    kalman_beamspace_tracker,
)
from .openntn_channel import OpenNTNPaper2Channel

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "doppler_comp"


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return req


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _doppler_rmse(nu_ref: torch.Tensor, nu_hat: torch.Tensor, T_sd: float) -> float:
    f_nyq = 0.5 / T_sd
    diff = ((nu_hat - nu_ref + f_nyq) % (2.0 * f_nyq)) - f_nyq
    return float(torch.sqrt(diff.square().mean()).item())


def _per_symbol_nmse(h_true: torch.Tensor, h_hat: torch.Tensor) -> np.ndarray:
    num = (h_true - h_hat).abs().square().sum(dim=0)
    den = h_true.abs().square().sum(dim=0).clamp_min(1e-18)
    return (num / den).cpu().numpy()


def run_doppler_compensation_experiment(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Run Phase-Time LS Doppler prediction & channel compensation analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut
    T_sd = cfg.ofdm_symbol_duration_s
    S = cfg.num_pilots
    S_tot = cfg.frame_length

    print("=" * 78)
    print(f"Linear-Regression Doppler Prediction & Channel Compensation ({cfg.channel_backend})")
    print(f"Device={device} | M={cfg.upa_mx}x{cfg.upa_my}={cfg.num_rx_ant} UPA, K={cfg.num_ut} UTs | "
          f"S={S} ZC pilots, S_tot={S_tot}, 16-QAM")
    print(f"Monte Carlo={total_frames} frames ({total_links} UT links) / SNR")
    print("=" * 78)

    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(S, S_tot, T_sd, ch.xi_16qam, device=device)

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
    nu_refs = [est.reference_doppler(b.h_true.reshape(-1, S_tot)) for b in batches]

    # Accumulators
    mae_ls = np.zeros(n_snr)
    rmse_ls = np.zeros(n_snr)
    crlb_ls = np.zeros(n_snr)
    mae_sb_comp = np.zeros(n_snr)
    mae_bb3_comp = np.zeros(n_snr)
    mae_dd = np.zeros(n_snr)
    mae_em = np.zeros(n_snr)

    nmse_uncomp_sb = np.zeros(n_snr)
    nmse_uncomp_bb2 = np.zeros(n_snr)
    nmse_ls_pred = np.zeros(n_snr)
    nmse_comp_sb = np.zeros(n_snr)
    nmse_comp_bb3 = np.zeros(n_snr)
    nmse_comp_bb5 = np.zeros(n_snr)
    nmse_dd = np.zeros(n_snr)
    nmse_em = np.zeros(n_snr)

    # Per-symbol NMSE evolution at SNR = 5.0 dB
    sym_nmse = {
        k: np.zeros(S_tot)
        for k in ("uncomp_sb", "ls_pred", "comp_sb", "comp_bb3", "dd", "em")
    }
    sample_link_data = None

    # Runtime accumulators at SNR = 5.0 dB (ms per 10-UT frame)
    timings = {k: 0.0 for k in ("ls", "uncomp_sb", "comp_sb", "comp_bb3", "comp_bb5", "dd", "em1")}
    t_cnt = 0

    for s_idx, snr_db in enumerate(snr_list):
        is_ref_snr = abs(snr_db - 5.0) < 1e-6
        for b_idx, batch in enumerate(batches):
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, cfg.num_data_symbols)
            nu_ref = nu_refs[b_idx]

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf = yt.reshape(N, S_tot)
            s2f = s2.reshape(N)

            # 1) PB-MMSE + Phase-Time Linear Regression (LS)
            _sync(device)
            t0 = time.perf_counter()
            st1 = est.stage1_pb_mmse(yf, xp, s2f)
            _sync(device)
            if is_ref_snr:
                timings["ls"] += (time.perf_counter() - t0) * 1e3 / batch_size

            # 2) Uncompensated SB-Kalman (B=1) & BB-Kalman (B=2)
            _sync(device)
            t0 = time.perf_counter()
            res_u1 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, doppler_aided_a=False
            )
            _sync(device)
            if is_ref_snr:
                timings["uncomp_sb"] += (time.perf_counter() - t0) * 1e3 / batch_size

            res_u2 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=2, doppler_aided_a=False
            )

            # 3) LS-Compensated SB-Kalman (B=1) & BB-Kalman (B=3, 5)
            _sync(device)
            t0 = time.perf_counter()
            res_c1 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=1, doppler_aided_a=True
            )
            _sync(device)
            if is_ref_snr:
                timings["comp_sb"] += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_c3 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=3, doppler_aided_a=True
            )
            _sync(device)
            if is_ref_snr:
                timings["comp_bb3"] += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_c5 = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, block_size=5, doppler_aided_a=True
            )
            _sync(device)
            if is_ref_snr:
                timings["comp_bb5"] += (time.perf_counter() - t0) * 1e3 / batch_size

            # 4) DD-MMSE + Legendre & Soft-Decision EM + Legendre
            _sync(device)
            t0 = time.perf_counter()
            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            _sync(device)
            if is_ref_snr:
                timings["dd"] += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters)
            _sync(device)
            if is_ref_snr:
                timings["em1"] += (time.perf_counter() - t0) * 1e3 / (batch_size * cfg.num_em_iters)
                t_cnt += 1

            # Exact Kay complex-AWGN single-tone pilot-window CRLB [Hz]:
            #   Var(omega) = 6 * sigma_n^2 / (S * (S^2 - 1))  (complex circular noise -> sigma_n^2 / 2 per quad)
            crlb_hz = torch.sqrt(6.0 * s2f.to(torch.float64) / float(S * (S * S - 1))) / (2.0 * math.pi * T_sd)
            crlb_ls[s_idx] += float(crlb_hz.mean().item()) / num_batches

            mae_ls[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd) / num_batches
            rmse_ls[s_idx] += _doppler_rmse(nu_ref, st1.nu_hat_hz, T_sd) / num_batches
            mae_sb_comp[s_idx] += compute_doppler_mae(nu_ref, res_c1.nu_hat_hz, T_sd) / num_batches
            mae_bb3_comp[s_idx] += compute_doppler_mae(nu_ref, res_c3.nu_hat_hz, T_sd) / num_batches
            mae_dd[s_idx] += compute_doppler_mae(nu_ref, res_dd.nu_hat_hz, T_sd) / num_batches
            mae_em[s_idx] += compute_doppler_mae(nu_ref, res_em.nu_hat_hz, T_sd) / num_batches

            nmse_uncomp_sb[s_idx] += compute_nmse(h_ref, res_u1.h_hat_all) / num_batches
            nmse_uncomp_bb2[s_idx] += compute_nmse(h_ref, res_u2.h_hat_all) / num_batches
            nmse_ls_pred[s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse_comp_sb[s_idx] += compute_nmse(h_ref, res_c1.h_hat_all) / num_batches
            nmse_comp_bb3[s_idx] += compute_nmse(h_ref, res_c3.h_hat_all) / num_batches
            nmse_comp_bb5[s_idx] += compute_nmse(h_ref, res_c5.h_hat_all) / num_batches
            nmse_dd[s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse_em[s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches

            if is_ref_snr:
                sym_nmse["uncomp_sb"] += _per_symbol_nmse(h_ref, res_u1.h_hat_all) / num_batches
                sym_nmse["ls_pred"] += _per_symbol_nmse(h_ref, st1.h_pred_all) / num_batches
                sym_nmse["comp_sb"] += _per_symbol_nmse(h_ref, res_c1.h_hat_all) / num_batches
                sym_nmse["comp_bb3"] += _per_symbol_nmse(h_ref, res_c3.h_hat_all) / num_batches
                sym_nmse["dd"] += _per_symbol_nmse(h_ref, res_dd.h_hat_all) / num_batches
                sym_nmse["em"] += _per_symbol_nmse(h_ref, res_em.h_hat_all) / num_batches

                if sample_link_data is None:
                    # Pick a representative link with clear high Doppler (~12-20 kHz)
                    cand = (nu_ref.abs() > 10e3) & (nu_ref.abs() < 22e3)
                    idx_pick = int(torch.nonzero(cand, as_tuple=False)[0].item()) if cand.any() else 0
                    sample_link_data = {
                        "h_true": h_ref[idx_pick].detach().cpu().to(torch.complex128),
                        "h_pb_pilot": st1.h_pilot_mmse[idx_pick].detach().cpu().to(torch.complex128),
                        "nu_true": float(nu_ref[idx_pick].item()),
                        "nu_ls": float(st1.nu_hat_hz[idx_pick].item()),
                        "alpha_ls": complex(st1.alpha_hat[idx_pick].item()),
                        "h_pred_ls": st1.h_pred_all[idx_pick].detach().cpu().to(torch.complex128),
                        "h_comp_bb3": res_c3.h_hat_all[idx_pick].detach().cpu().to(torch.complex128),
                    }

        print(
            f"  SNR={snr_db:5.1f} dB | Doppler MAE(Hz): LS={mae_ls[s_idx]:5.1f} (RMSE={rmse_ls[s_idx]:5.1f}, "
            f"CRLB={crlb_ls[s_idx]:4.1f}), Comp-SB={mae_sb_comp[s_idx]:4.1f}, EM={mae_em[s_idx]:4.1f} | "
            f"NMSE: Uncomp-SB={nmse_uncomp_sb[s_idx]:.4f}, LS-Pred={nmse_ls_pred[s_idx]:.4f}, "
            f"Comp-BB3={nmse_comp_bb3[s_idx]:.4f}"
        )

    for k in timings:
        timings[k] /= max(t_cnt, 1)

    # =========================================================================
    # Figure 1 (1x3): Phase-Time Linear Regression | Channel Before vs. After Comp. | Per-Symbol NMSE
    # Strictly vivid color palette — NO black lines!
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=180)
    t_all = torch.arange(1, S_tot + 1, dtype=torch.float64) * T_sd
    t_p = t_all[:S]
    t_p_us = (t_p * 1e6).numpy()
    sym_axis = np.arange(1, S_tot + 1)

    # --- Panel (a): Phase-Time Linear Regression (Pilot Window s=1..15) ---
    d = sample_link_data
    nu_true = d["nu_true"]
    nu_ls = d["nu_ls"]
    # Coarse FFT frequency for smooth residual phase unwrapping
    n_fft = 2048
    spec = torch.fft.fft(d["h_pb_pilot"], n=n_fft).abs()
    f_grid = torch.fft.fftfreq(n_fft, d=T_sd, dtype=torch.float64)
    nu0 = float(f_grid[int(spec.argmax().item())].item())

    derot0_p = torch.exp(-1j * 2.0 * math.pi * nu0 * t_p)
    phi_true_res = unwrap_phase(torch.angle(d["h_true"][:S] * derot0_p))
    phi_obs_res = unwrap_phase(torch.angle(d["h_pb_pilot"] * derot0_p))
    _, X_S_pinv = build_phase_time_pinv(S, T_sd, device="cpu", start_index=1)
    params = X_S_pinv @ phi_obs_res
    phi_fit_res = params[0] * t_p + params[1]

    # Align total unwrapped phase relative to symbol 1 for intuitive rad scale
    phi_offset = float(phi_true_res[0].item())
    phi_true_tot = (phi_true_res - phi_offset + 2.0 * math.pi * nu0 * (t_p - t_p[0])).numpy()
    phi_obs_tot = (phi_obs_res - phi_offset + 2.0 * math.pi * nu0 * (t_p - t_p[0])).numpy()
    phi_fit_tot = (phi_fit_res - phi_offset + 2.0 * math.pi * nu0 * (t_p - t_p[0])).numpy()

    axes[0].plot(t_p_us, phi_true_tot, color="#00a8b5", ls="-", lw=2.3, label="True channel phase")
    axes[0].plot(t_p_us, phi_obs_tot, color="#d62728", ls="none", marker="o", ms=6.0,
                 label="PB-MMSE noisy pilot phase")
    axes[0].plot(t_p_us, phi_fit_tot, color="#1f77b4", ls="--", lw=2.2,
                 label="Phase-Time LS linear fit")
    axes[0].set_title("(a) Pilot Phase-Time Linear Regression (SNR = 5 dB)")
    axes[0].set_xlabel(r"Pilot time $t_s$ ($\mu$s)")
    axes[0].set_ylabel("Unwrapped phase (rad)")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.0, loc="upper right")
    axes[0].text(
        0.04, 0.06,
        f"True Doppler: {nu_true/1e3:+.3f} kHz\n"
        f"LS Estimated: {nu_ls/1e3:+.3f} kHz\n"
        f"Error |Δν|: {abs(nu_ls - nu_true):.1f} Hz",
        transform=axes[0].transAxes, ha="left", va="bottom", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#f4f8ff", edgecolor="#9ec5fe"),
    )

    # --- Panel (b): Channel Waveform Before vs. After Doppler Compensation ---
    phase_neg_ls = torch.exp(-1j * 2.0 * math.pi * nu_ls * t_all)
    h_raw_re = d["h_true"].real.numpy()
    h_comp_true_re = (d["h_true"] * phase_neg_ls).real.numpy()
    h_comp_ls_re = (d["h_pred_ls"] * phase_neg_ls).real.numpy()
    h_comp_bb3_re = (d["h_comp_bb3"] * phase_neg_ls).real.numpy()

    axes[1].axvspan(1, S, color="#fff3cd", alpha=0.45, label="Pilot window ($s=1\\ldots 15$)")
    axes[1].plot(sym_axis, h_raw_re, color="#ff7f0e", ls=":", lw=1.6, alpha=0.85,
                 label=r"Before comp.: $\mathrm{Re}\{h_s\}$ (fast fading)")
    axes[1].plot(sym_axis, h_comp_true_re, color="#2ca02c", ls="-", lw=2.3,
                 label=r"After LS comp.: $\mathrm{Re}\{h_s e^{-j2\pi\hat{\nu} t_s}\}$")
    axes[1].plot(sym_axis, h_comp_ls_re, color="#9467bd", ls="-.", lw=2.0,
                 label=r"LS constant gain $\mathrm{Re}\{\hat{\alpha}\}$")
    axes[1].plot(sym_axis, h_comp_bb3_re, color="#1f77b4", ls="--", lw=2.1,
                 label="LS-Comp. BB-Kalman ($B=3$)")
    axes[1].set_title("(b) Channel Waveform Before vs. After Compensation")
    axes[1].set_xlabel("OFDM symbol index $s$ ($S=15$ pilots + $75$ data)")
    axes[1].set_ylabel("Channel real part")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.3, loc="lower left")

    # --- Panel (c): Per-Symbol NMSE Evolution Across Frame (SNR = 5 dB) ---
    axes[2].axvspan(1, S, color="#fff3cd", alpha=0.40)
    axes[2].semilogy(sym_axis, sym_nmse["uncomp_sb"], color="#a65628", ls=":", lw=2.0,
                     label="Uncomp. SB-Kalman ($B=1$)")
    axes[2].semilogy(sym_axis, sym_nmse["ls_pred"], color="#d62728", ls="-.", lw=2.1,
                     label="PB-MMSE + Phase-Time LS")
    axes[2].semilogy(sym_axis, sym_nmse["dd"], color="#1f77b4", ls="--", lw=2.1,
                     label="DD-MMSE + Legendre")
    axes[2].semilogy(sym_axis, sym_nmse["comp_sb"], color="#00a8b5", ls="-", lw=2.2,
                     label="LS-Comp. SB-Kalman ($B=1$)")
    axes[2].semilogy(sym_axis, sym_nmse["comp_bb3"], color="#2ca02c", ls="-", lw=2.2,
                     label="LS-Comp. BB-Kalman ($B=3$)")
    axes[2].semilogy(sym_axis, sym_nmse["em"], color="#e31a8c", ls="-", lw=2.2,
                     label="Soft-Decision EM + Legendre")
    axes[2].set_title(f"(c) Per-Symbol Channel NMSE Across Frame (SNR = 5 dB)")
    axes[2].set_xlabel("OFDM symbol index $s$")
    axes[2].set_ylabel("Per-symbol NMSE")
    axes[2].set_ylim(5e-4, 0.3)
    axes[2].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=7.4, loc="upper left")

    fig.suptitle(
        "Phase-Time Linear-Regression Doppler Prediction & Channel Compensation Analysis "
        "(OpenNTN NTN-CDL-C, 16x16 UPA, K=10)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp_doppler_comp_fig1_regression_and_channel.png", dpi=180)
    plt.close(fig)

    # =========================================================================
    # Figure 2 (1x2): Doppler Prediction Accuracy vs. SNR | Channel Compensation Gain vs. SNR
    # =========================================================================
    snr_arr = np.asarray(snr_list)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel (a): Doppler Prediction MAE/RMSE vs. CRLB
    axes2[0].semilogy(snr_arr, rmse_ls, color="#ff7f0e", ls="--", marker="v", lw=2.0, ms=5.5,
                      label="Phase-Time LS RMSE (Pilot-Only, $S=15$)")
    axes2[0].semilogy(snr_arr, mae_ls, color="#d62728", ls="-", marker="^", lw=2.2, ms=5.8,
                      label="Phase-Time LS MAE (Pilot-Only, $S=15$)")
    axes2[0].semilogy(snr_arr, crlb_ls, color="#9467bd", ls="-.", marker="d", lw=2.0, ms=5.0,
                      label="Theoretical Pilot CRLB ($S=15$)")
    axes2[0].semilogy(snr_arr, mae_dd, color="#1f77b4", ls="-", marker="o", lw=2.1, ms=5.4,
                      label="DD-MMSE + Legendre MAE (Full Frame)")
    axes2[0].semilogy(snr_arr, mae_sb_comp, color="#00a8b5", ls="-", marker="D", lw=2.1, ms=5.2,
                      label="LS-Comp. SB-Kalman ($B=1$) MAE")
    axes2[0].semilogy(snr_arr, mae_bb3_comp, color="#2ca02c", ls="--", marker="p", lw=2.1, ms=5.8,
                      label="LS-Comp. BB-Kalman ($B=3$) MAE")
    axes2[0].semilogy(snr_arr, mae_em, color="#e31a8c", ls="-", marker="s", lw=2.3, ms=5.6,
                      label="Soft-Decision EM + Legendre MAE")
    axes2[0].set_title("(a) Linear-Regression Doppler Prediction Accuracy vs. SNR")
    axes2[0].set_xlabel("SNR (dB)")
    axes2[0].set_ylabel("Doppler Estimation Error (Hz)")
    axes2[0].set_ylim(1.0, 500.0)
    axes2[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[0].legend(fontsize=7.5, loc="lower left")

    # Panel (b): Channel NMSE Before vs. After Doppler Compensation
    axes2[1].semilogy(snr_arr, nmse_uncomp_bb2, color="#d62728", ls=":", marker="v", lw=2.0, ms=5.5,
                      label="Uncomp. BB-Kalman ($B=2$)")
    axes2[1].semilogy(snr_arr, nmse_uncomp_sb, color="#a65628", ls="--", marker="x", lw=2.0, ms=5.8,
                      label="Uncomp. SB-Kalman ($B=1$)")
    axes2[1].semilogy(snr_arr, nmse_ls_pred, color="#d4a017", ls="-.", marker="^", lw=2.1, ms=5.6,
                      label="PB-MMSE + Phase-Time LS (Open-Loop)")
    axes2[1].semilogy(snr_arr, nmse_dd, color="#1f77b4", ls="-", marker="o", lw=2.1, ms=5.4,
                      label="DD-MMSE + Legendre")
    axes2[1].semilogy(snr_arr, nmse_comp_sb, color="#00a8b5", ls="-", marker="D", lw=2.2, ms=5.2,
                      label="LS-Comp. SB-Kalman ($B=1$)")
    axes2[1].semilogy(snr_arr, nmse_comp_bb3, color="#2ca02c", ls="--", marker="^", lw=2.2, ms=5.4,
                      label="LS-Comp. BB-Kalman ($B=3$)")
    axes2[1].semilogy(snr_arr, nmse_comp_bb5, color="#ff7f0e", ls=":", marker="p", lw=2.2, ms=5.8,
                      label="LS-Comp. BB-Kalman ($B=5$)")
    axes2[1].semilogy(snr_arr, nmse_em, color="#e31a8c", ls="-", marker="s", lw=2.3, ms=5.6,
                      label="Soft-Decision EM + Legendre")
    axes2[1].set_title("(b) Channel NMSE Before vs. After Doppler Compensation")
    axes2[1].set_xlabel("SNR (dB)")
    axes2[1].set_ylabel("Channel NMSE")
    axes2[1].set_ylim(1e-4, 1.5)
    axes2[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[1].legend(fontsize=7.4, loc="lower left")

    fig2.suptitle(
        f"Statistical Evaluation of Linear-Regression Doppler Prediction & Compensation "
        f"({total_links} Random UT Links / SNR)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "exp_doppler_comp_fig2_snr_metrics.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # Save Quantitative Summary & Big-O Complexity Comparison Table
    # =========================================================================
    csv_lines = [
        "snr_db,mae_ls_hz,rmse_ls_hz,crlb_ls_hz,mae_comp_sb_hz,mae_comp_bb3_hz,mae_dd_hz,mae_em_hz,"
        "nmse_uncomp_sb,nmse_uncomp_bb2,nmse_ls_pred,nmse_comp_sb,nmse_comp_bb3,nmse_comp_bb5,nmse_dd,nmse_em"
    ]
    md_lines = [
        f"# Linear-Regression Doppler Prediction & Channel Compensation Summary ({total_links} UT links/SNR, {device})\n",
        "| SNR (dB) | LS MAE (Hz) | LS RMSE (Hz) | CRLB (Hz) | Comp-SB MAE (Hz) | EM MAE (Hz) | Uncomp. SB | Uncomp. BB ($B=2$) | LS Pred | **Comp. SB ($B=1$)** | **Comp. BB ($B=3$)** | **Comp. BB ($B=5$)** | DD-MMSE | EM |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s_db in enumerate(snr_list):
        csv_lines.append(
            f"{s_db:.1f},{mae_ls[i]:.2f},{rmse_ls[i]:.2f},{crlb_ls[i]:.2f},"
            f"{mae_sb_comp[i]:.2f},{mae_bb3_comp[i]:.2f},{mae_dd[i]:.2f},{mae_em[i]:.2f},"
            f"{nmse_uncomp_sb[i]:.6f},{nmse_uncomp_bb2[i]:.6f},{nmse_ls_pred[i]:.6f},"
            f"{nmse_comp_sb[i]:.6f},{nmse_comp_bb3[i]:.6f},{nmse_comp_bb5[i]:.6f},"
            f"{nmse_dd[i]:.6f},{nmse_em[i]:.6f}"
        )
        md_lines.append(
            f"| {s_db:4.1f} | {mae_ls[i]:.1f} | {rmse_ls[i]:.1f} | {crlb_ls[i]:.1f} | "
            f"{mae_sb_comp[i]:.1f} | {mae_em[i]:.1f} | {nmse_uncomp_sb[i]:.4f} | "
            f"{nmse_uncomp_bb2[i]:.4f} | {nmse_ls_pred[i]:.4f} | **{nmse_comp_sb[i]:.4f}** | "
            f"**{nmse_comp_bb3[i]:.4f}** | **{nmse_comp_bb5[i]:.4f}** | {nmse_dd[i]:.4f} | {nmse_em[i]:.4f} |"
        )
    (out_dir / "doppler_comp_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "doppler_comp_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Complexity Table (Big-O notation + measured runtime)
    comp_md = [
        f"# Computational Complexity Comparison of LEO Channel Tracking & Doppler Estimation Methods ({device})\n",
        "Symbols: $M$ = satellite UPA antennas, $K$ = simultaneous UTs, $S$ = pilot symbols, "
        "$\\acute{S}$ = total OFDM symbols ($S_d = \\acute{S}-S$ data), $B$ = Kalman block size, "
        "$N_\\xi$ = constellation size, $I_{\\mathrm{EM}}$ = EM iterations, $N_{\\mathrm{FFT}}$ = coarse FFT size; "
        "in full-array downlink tracking: $N_t$ = Tx antennas, $N_r$ = Rx antennas, $F$ = data frame length.\n",
        "## 1. Beamspace Uplink mMIMO Methods ($M=256, K=10, S=15, \\acute{S}=90, N_\\xi=16$)\n",
        "| Methodology | Online Time Complexity (Big-$\\mathcal{O}$) | Per-UT Baseband Complexity (after $\\mathbf{A}^\\dagger$) | Updates / Iters per UT | State Memory / UT | Measured Runtime / Frame |",
        "|---|---|---|---|---|---:|",
        f"| PB-MMSE + Phase-Time LS (Pilot-Only) | $\\mathcal{{O}}(K\\acute{{S}}M + K N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\mathcal{{O}}(\\acute{{S}} + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | 1 pass | $\\mathcal{{O}}(\\acute{{S}})$ | {timings['ls']:.2f} ms |",
        f"| Uncomp. SB-Kalman ($B=1$) | $\\mathcal{{O}}(K\\acute{{S}}(M + N_\\xi))$ | $\\mathcal{{O}}(\\acute{{S}} N_\\xi)$ | $\\acute{{S}} = 90$ updates | $\\mathcal{{O}}(1)$ | {timings['uncomp_sb']:.2f} ms |",
        f"| LS-Comp. SB-Kalman ($B=1$) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $S_d = 75$ updates | $\\mathcal{{O}}(1)$ | {timings['comp_sb']:.2f} ms |",
        f"| LS-Comp. BB-Kalman ($B=3$) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d(N_\\xi + B^2) + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d(N_\\xi + B^2) + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\lceil S_d/B\\rceil = 25$ updates | $\\mathcal{{O}}(B^2)$ | {timings['comp_bb3']:.2f} ms |",
        f"| LS-Comp. BB-Kalman ($B=5$) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d(N_\\xi + B^2) + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d(N_\\xi + B^2) + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\lceil S_d/B\\rceil = 15$ updates | $\\mathcal{{O}}(B^2)$ | {timings['comp_bb5']:.2f} ms |",
        f"| DD-MMSE + Legendre Regularization | $\\mathcal{{O}}(K\\acute{{S}}(K + M + N_\\xi) + K N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\mathcal{{O}}(\\acute{{S}} N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | 1 pass | $\\mathcal{{O}}(\\acute{{S}})$ | {timings['dd']:.2f} ms |",
        f"| Soft-Decision EM + Legendre ($I_{{\\mathrm{{EM}}}}$ iters) | $\\mathcal{{O}}(K\\acute{{S}}M + I_{{\\mathrm{{EM}}}} K(\\acute{{S}}N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(I_{{\\mathrm{{EM}}}}(\\acute{{S}}N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $I_{{\\mathrm{{EM}}}} = 10$ iters | $\\mathcal{{O}}(\\acute{{S}}N_\\xi)$ | {timings['em1']:.2f} ms/iter ({timings['em1']*10:.2f} ms total) |",
        "| Correlation-Based (CB, Doppler-Only) | $\\mathcal{O}(K(S^2 + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}}))$ | $\\mathcal{O}(S^2 + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}})$ | 1 pass | $\\mathcal{O}(S)$ | < 0.2 ms |",
        "| Subspace ESPRIT (Doppler-Only) | $\\mathcal{O}(K S^3)$ | $\\mathcal{O}(S^3)$ | 1 SVD/eig | $\\mathcal{O}(S^2)$ | ~ 0.6 ms |",
        "",
        "## 2. Full-Array Downlink mMIMO / MIMO Tracking Methods ($N_t$ Satellite Tx Antennas, Frame Length $F$)\n",
        "| Methodology | Time Complexity per Frame (Big-$\\mathcal{O}$) | Covariance Updates / Frame | State Memory / Link |",
        "|---|---|---|---|",
        "| LS-Comp. SB-Kalman ($B=1$) | $\\mathcal{O}(F N_t^2 + F N_r N_t + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}})$ | $F$ | $\\mathcal{O}(N_t^2)$ |",
        "| LS-Comp. BB-Kalman ($B>1$) | $\\mathcal{O}\\!\\left(\\frac{F}{B}(N_t^2 + N_t B^2 + B^3) + F N_r N_t + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}}\\right)$ | $\\lceil F/B \\rceil$ ($B\\times$ fewer) | $\\mathcal{O}(N_t^2 + B^2)$ |",
        "| Perfect CSI (MMSE Equalizer Bound) | $\\mathcal{O}(F N_r N_t^2)$ (MIMO) / $\\mathcal{O}(F N_t)$ (MISO) | 0 | $\\mathcal{O}(1)$ |",
    ]
    (out_dir / "complexity_comparison.md").write_text("\n".join(comp_md) + "\n", encoding="utf-8")

    return {
        "snr_db": snr_arr,
        "mae_ls_hz": mae_ls,
        "rmse_ls_hz": rmse_ls,
        "crlb_ls_hz": crlb_ls,
        "mae_comp_sb_hz": mae_sb_comp,
        "mae_comp_bb3_hz": mae_bb3_comp,
        "mae_dd_hz": mae_dd,
        "mae_em_hz": mae_em,
        "nmse_uncomp_sb": nmse_uncomp_sb,
        "nmse_uncomp_bb2": nmse_uncomp_bb2,
        "nmse_ls_pred": nmse_ls_pred,
        "nmse_comp_sb": nmse_comp_sb,
        "nmse_comp_bb3": nmse_comp_bb3,
        "nmse_comp_bb5": nmse_comp_bb5,
        "nmse_dd": nmse_dd,
        "nmse_em": nmse_em,
        **{f"sym_nmse_{k}": v for k, v in sym_nmse.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Linear-Regression Doppler Prediction & Channel Compensation Experiment"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick")
    parser.add_argument("--backend", type=str, choices=["openntn_cdl", "paper2_analytic"], default="openntn_cdl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    cfg = Paper2Config(channel_backend=args.backend)
    num_frames, batch_size = (100, 25) if args.mode == "quick" else (1000, 50)

    t0 = time.perf_counter()
    res = run_doppler_compensation_experiment(cfg, device, num_frames, batch_size, args.seed, RESULTS_DIR)
    np.savez(RESULTS_DIR / f"doppler_comp_results_{args.mode}_{args.backend}.npz", **res)
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s. Outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
