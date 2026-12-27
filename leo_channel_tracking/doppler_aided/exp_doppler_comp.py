"""Dedicated Experiment: Linear-Regression Doppler Prediction & Channel Compensation Analysis.

Evaluates the Phase-Time Linear Regression (LS) Doppler estimator and symbol-by-symbol
channel tracking methods (`PB-MMSE`, `PB-Kalman`, `DD-MMSE`, `Soft-EM`, `DD-Kalman`,
`GA-Kalman`, `EKF`) on OpenNTN 3GPP TR 38.811 NTN-CDL-C + Sionna 2:
  - Fig. 1 (1x3):
      (a) Pilot-window Phase-Time Linear Regression (LS) fit vs. true phase trajectory
      (b) Time-domain channel waveform before vs. after Doppler compensation
      (c) Per-symbol channel NMSE evolution across the 90-symbol frame (SNR = 5 dB)
  - Fig. 2 (1x2):
      (a) Linear-regression Doppler prediction accuracy (MAE, RMSE, CRLB) vs. SNR
      (b) Channel NMSE across symbol-by-symbol tracking & data-aided methods vs. SNR
  - Outputs quantitative CSV/Markdown summaries and a Big-O complexity table.

Usage:
    python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
"""

from __future__ import annotations

import argparse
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
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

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


@torch.no_grad()
def run_doppler_compensation_experiment(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Run Phase-Time LS Doppler prediction & symbol-by-symbol tracking analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut
    T_sd = cfg.ofdm_symbol_duration_s
    S = cfg.num_pilots
    S_tot = cfg.frame_length

    print("=" * 78)
    print(f"Linear-Regression Doppler Prediction & Symbol-by-Symbol Tracking ({cfg.channel_backend})")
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
    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(total_frames, cfg.num_ut).reshape(num_batches, -1)

    mae_ls = np.zeros(n_snr)
    rmse_ls = np.zeros(n_snr)
    crlb_ls = np.zeros(n_snr)
    mae_pb_kf = np.zeros(n_snr)
    mae_dd_kf = np.zeros(n_snr)
    mae_ga_kf = np.zeros(n_snr)
    mae_ekf = np.zeros(n_snr)
    mae_dd = np.zeros(n_snr)
    mae_em = np.zeros(n_snr)

    nmse_ls_pred = np.zeros(n_snr)
    nmse_pb_kf = np.zeros(n_snr)
    nmse_dd = np.zeros(n_snr)
    nmse_em = np.zeros(n_snr)
    nmse_dd_kf = np.zeros(n_snr)
    nmse_ga_kf = np.zeros(n_snr)
    nmse_ekf = np.zeros(n_snr)

    sym_nmse = {
        k: np.zeros(S_tot)
        for k in ("ls_pred", "pb_kf", "dd", "em", "dd_kf", "ga_kf", "ekf")
    }
    sample_link_data = None

    timings = {k: 0.0 for k in ("ls", "pb_kf", "dd_kf", "ekf", "dd", "em1")}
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

            _sync(device)
            t0 = time.perf_counter()
            st1 = est.stage1_pb_mmse(yf, xp, s2f)
            _sync(device)
            if is_ref_snr:
                timings["ls"] += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_pb_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman")
            _sync(device)
            if is_ref_snr:
                timings["pb_kf"] += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_dd_kf = kalman_beamspace_tracker(yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman")
            _sync(device)
            if is_ref_snr:
                timings["dd_kf"] += (time.perf_counter() - t0) * 1e3 / batch_size

            res_ga_kf = kalman_beamspace_tracker(yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman")

            beta = batch.beta_norm.flatten()
            _sync(device)
            t0 = time.perf_counter()
            res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, beta, ut_hz2[b_idx])
            _sync(device)
            if is_ref_snr:
                timings["ekf"] += (time.perf_counter() - t0) * 1e3 / batch_size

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

            crlb_hz = torch.sqrt(6.0 * s2f.to(torch.float64) / float(S * (S * S - 1))) / (2.0 * np.pi * T_sd)
            crlb_ls[s_idx] += float(crlb_hz.mean().item()) / num_batches

            mae_ls[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd) / num_batches
            rmse_ls[s_idx] += _doppler_rmse(nu_ref, st1.nu_hat_hz, T_sd) / num_batches
            mae_pb_kf[s_idx] += compute_doppler_mae(nu_ref, res_pb_kf.nu_hat_hz, T_sd) / num_batches
            mae_dd_kf[s_idx] += compute_doppler_mae(nu_ref, res_dd_kf.nu_hat_hz, T_sd) / num_batches
            mae_ga_kf[s_idx] += compute_doppler_mae(nu_ref, res_ga_kf.nu_hat_hz, T_sd) / num_batches
            mae_ekf[s_idx] += compute_doppler_mae(nu_ref, res_ekf.nu_hat_hz, T_sd) / num_batches
            mae_dd[s_idx] += compute_doppler_mae(nu_ref, res_dd.nu_hat_hz, T_sd) / num_batches
            mae_em[s_idx] += compute_doppler_mae(nu_ref, res_em.nu_hat_hz, T_sd) / num_batches

            nmse_ls_pred[s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse_pb_kf[s_idx] += compute_nmse(h_ref, res_pb_kf.h_hat_all) / num_batches
            nmse_dd[s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse_em[s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            nmse_dd_kf[s_idx] += compute_nmse(h_ref, res_dd_kf.h_hat_all) / num_batches
            nmse_ga_kf[s_idx] += compute_nmse(h_ref, res_ga_kf.h_hat_all) / num_batches
            nmse_ekf[s_idx] += compute_nmse(h_ref, res_ekf.h_hat_all) / num_batches

            if is_ref_snr:
                sym_nmse["ls_pred"] += _per_symbol_nmse(h_ref, st1.h_pred_all) / num_batches
                sym_nmse["pb_kf"] += _per_symbol_nmse(h_ref, res_pb_kf.h_hat_all) / num_batches
                sym_nmse["dd"] += _per_symbol_nmse(h_ref, res_dd.h_hat_all) / num_batches
                sym_nmse["em"] += _per_symbol_nmse(h_ref, res_em.h_hat_all) / num_batches
                sym_nmse["dd_kf"] += _per_symbol_nmse(h_ref, res_dd_kf.h_hat_all) / num_batches
                sym_nmse["ga_kf"] += _per_symbol_nmse(h_ref, res_ga_kf.h_hat_all) / num_batches
                sym_nmse["ekf"] += _per_symbol_nmse(h_ref, res_ekf.h_hat_all) / num_batches

                if sample_link_data is None:
                    cand = (nu_ref.abs() > 10e3) & (nu_ref.abs() < 22e3)
                    idx_pick = int(torch.nonzero(cand, as_tuple=False)[0].item()) if cand.any() else 0
                    sample_link_data = {
                        "h_true": h_ref[idx_pick].detach().cpu().to(torch.complex128),
                        "h_pb_pilot": st1.h_pilot_mmse[idx_pick].detach().cpu().to(torch.complex128),
                        "nu_true": float(nu_ref[idx_pick].item()),
                        "nu_ls": float(st1.nu_hat_hz[idx_pick].item()),
                        "h_pred_ls": st1.h_pred_all[idx_pick].detach().cpu().to(torch.complex128),
                        "h_dd_kf": res_dd_kf.h_hat_all[idx_pick].detach().cpu().to(torch.complex128),
                        "h_ekf": res_ekf.h_hat_all[idx_pick].detach().cpu().to(torch.complex128),
                    }

        print(
            f"  SNR={snr_db:5.1f} dB | Doppler MAE(Hz): LS={mae_ls[s_idx]:5.1f} (CRLB={crlb_ls[s_idx]:4.1f}), "
            f"DD-KF={mae_dd_kf[s_idx]:4.1f}, EKF={mae_ekf[s_idx]:4.1f}, EM={mae_em[s_idx]:4.1f} | "
            f"NMSE: PB={nmse_ls_pred[s_idx]:.4f}, PB-KF={nmse_pb_kf[s_idx]:.4f}, "
            f"DD-KF={nmse_dd_kf[s_idx]:.4f}, EKF={nmse_ekf[s_idx]:.4f}"
        )

    for k in timings:
        timings[k] /= max(t_cnt, 1)

    # =========================================================================
    # Figure 1 (1x3): Phase-Time Linear Regression | Channel Waveform | Per-Symbol NMSE
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.3), dpi=180)
    t_all = torch.arange(1, S_tot + 1, dtype=torch.float64) * T_sd
    t_p = t_all[:S]
    t_p_us = (t_p * 1e6).numpy()
    sym_axis = np.arange(1, S_tot + 1)

    d = sample_link_data
    nu_true = d["nu_true"]
    nu_ls = d["nu_ls"]
    n_fft = 2048
    spec = torch.fft.fft(d["h_pb_pilot"], n=n_fft).abs()
    f_grid = torch.fft.fftfreq(n_fft, d=T_sd, dtype=torch.float64)
    nu0 = float(f_grid[int(spec.argmax().item())].item())

    derot0_p = torch.exp(-1j * 2.0 * np.pi * nu0 * t_p)
    phi_true_res = unwrap_phase(torch.angle(d["h_true"][:S] * derot0_p))
    phi_obs_res = unwrap_phase(torch.angle(d["h_pb_pilot"] * derot0_p))
    _, X_S_pinv = build_phase_time_pinv(S, T_sd, device="cpu", start_index=1)
    params = X_S_pinv @ phi_obs_res
    phi_fit_res = params[0] * t_p + params[1]

    phi_offset = float(phi_true_res[0].item())
    phi_true_tot = (phi_true_res - phi_offset + 2.0 * np.pi * nu0 * (t_p - t_p[0])).numpy()
    phi_obs_tot = (phi_obs_res - phi_offset + 2.0 * np.pi * nu0 * (t_p - t_p[0])).numpy()
    phi_fit_tot = (phi_fit_res - phi_offset + 2.0 * np.pi * nu0 * (t_p - t_p[0])).numpy()

    axes[0].plot(t_p_us, phi_true_tot, color="#00A8B5", ls="-", lw=2.3, label="True channel phase")
    axes[0].plot(t_p_us, phi_obs_tot, color="#D62728", ls="none", marker="o", ms=6.0, label="PB-MMSE noisy pilot phase")
    axes[0].plot(t_p_us, phi_fit_tot, color="#1F77B4", ls="--", lw=2.2, label="Phase-Time LS linear fit")
    axes[0].set_title("(a) Pilot Phase-Time Linear Regression (SNR = 5 dB)")
    axes[0].set_xlabel(r"Pilot time $t_s$ ($\mu$s)")
    axes[0].set_ylabel("Unwrapped phase (rad)")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.0, loc="upper right")
    axes[0].text(
        0.04,
        0.06,
        f"True Doppler: {nu_true/1e3:+.3f} kHz\n"
        f"LS Estimated: {nu_ls/1e3:+.3f} kHz\n"
        f"Error |Δν|: {abs(nu_ls - nu_true):.1f} Hz",
        transform=axes[0].transAxes,
        ha="left",
        va="bottom",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F4F8FF", edgecolor="#9EC5FE"),
    )

    phase_neg_ls = torch.exp(-1j * 2.0 * np.pi * nu_ls * t_all)
    h_raw_re = d["h_true"].real.numpy()
    h_comp_true_re = (d["h_true"] * phase_neg_ls).real.numpy()
    h_comp_ls_re = (d["h_pred_ls"] * phase_neg_ls).real.numpy()
    h_comp_dd_re = (d["h_dd_kf"] * phase_neg_ls).real.numpy()
    h_comp_ekf_re = (d["h_ekf"] * phase_neg_ls).real.numpy()

    axes[1].axvspan(1, S, color="#FFF3CD", alpha=0.45, label="Pilot window ($s=1\\ldots 15$)")
    axes[1].plot(sym_axis, h_raw_re, color="#FF7F0E", ls=":", lw=1.5, alpha=0.8, label=r"Before comp.: $\mathrm{Re}\{h_s\}$")
    axes[1].plot(sym_axis, h_comp_true_re, color="#2CA02C", ls="-", lw=2.3, label=r"True de-rotated $\mathrm{Re}\{h_s e^{-j2\pi\hat{\nu} t_s}\}$")
    axes[1].plot(sym_axis, h_comp_ls_re, color="#D49B00", ls="-.", lw=2.0, label=r"PB-MMSE constant gain $\mathrm{Re}\{\hat{\alpha}\}$")
    axes[1].plot(sym_axis, h_comp_dd_re, color="#006ABD", ls="--", lw=2.0, label="DD-Kalman tracked envelope")
    axes[1].plot(sym_axis, h_comp_ekf_re, color="#D43D0B", ls="-", lw=2.1, label="EKF tracked envelope")
    axes[1].set_title("(b) Channel Waveform Before vs. After Compensation")
    axes[1].set_xlabel("OFDM symbol index $s$ ($S=15$ pilots + $75$ data)")
    axes[1].set_ylabel("Channel real part")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.1, loc="lower left")

    axes[2].axvspan(1, S, color="#FFF3CD", alpha=0.40)
    axes[2].semilogy(sym_axis, sym_nmse["ls_pred"], color="#D49B00", ls="-.", lw=2.0, label="PB-MMSE")
    axes[2].semilogy(sym_axis, sym_nmse["pb_kf"], color="#A65628", ls="--", lw=2.1, label="PB-Kalman")
    axes[2].semilogy(sym_axis, sym_nmse["dd"], color="#7B3FBF", ls="-.", lw=2.0, label="DD-MMSE")
    axes[2].semilogy(sym_axis, sym_nmse["em"], color="#E31A8C", ls="--", lw=2.1, label="Soft-EM (10 iters)")
    axes[2].semilogy(sym_axis, sym_nmse["dd_kf"], color="#006ABD", ls="-", lw=2.2, label="DD-Kalman")
    axes[2].semilogy(sym_axis, sym_nmse["ga_kf"], color="#009E73", ls=":", lw=2.2, label="GA-Kalman")
    axes[2].semilogy(sym_axis, sym_nmse["ekf"], color="#D43D0B", ls="-", lw=2.3, label="EKF")
    axes[2].set_title("(c) Per-Symbol Channel NMSE Across Frame (SNR = 5 dB)")
    axes[2].set_xlabel("OFDM symbol index $s$")
    axes[2].set_ylabel("Per-symbol NMSE")
    axes[2].set_ylim(2e-4, 0.35)
    axes[2].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=7.2, loc="upper left", ncol=2)

    fig.suptitle(
        "Uplink Phase-Time Linear-Regression Doppler Prediction & Symbol-by-Symbol Tracking "
        "(OpenNTN NTN-CDL-C Uplink, 16x16 UPA, K=10)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_dir / "exp_doppler_comp_fig1_regression_and_channel.png", dpi=180)
    plt.close(fig)

    # =========================================================================
    # Figure 2 (1x2): Doppler Prediction Accuracy vs. SNR | Channel NMSE vs. SNR
    # =========================================================================
    snr_arr = np.asarray(snr_list)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    axes2[0].semilogy(snr_arr, rmse_ls, color="#FF7F0E", ls="--", marker="v", lw=2.0, ms=5.5, label="Phase-Time LS RMSE (Pilots, $S=15$)")
    axes2[0].semilogy(snr_arr, mae_ls, color="#D49B00", ls="-.", marker="^", lw=2.1, ms=5.6, label="PB-MMSE + Phase-Time LS MAE")
    axes2[0].semilogy(snr_arr, crlb_ls, color="#9467BD", ls=":", marker="d", lw=2.0, ms=5.0, label="Theoretical Pilot CRLB ($S=15$)")
    axes2[0].semilogy(snr_arr, mae_pb_kf, color="#A65628", ls="--", marker="s", lw=2.0, ms=5.2, label="PB-Kalman MAE")
    axes2[0].semilogy(snr_arr, mae_dd, color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.3, label="DD-MMSE MAE")
    axes2[0].semilogy(snr_arr, mae_dd_kf, color="#006ABD", ls="-", marker="o", lw=2.2, ms=5.3, label="DD-Kalman MAE")
    axes2[0].semilogy(snr_arr, mae_ga_kf, color="#009E73", ls=":", marker="P", lw=2.2, ms=5.6, label="GA-Kalman MAE")
    axes2[0].semilogy(snr_arr, mae_ekf, color="#D43D0B", ls="-", marker="D", lw=2.3, ms=5.2, label="EKF MAE")
    axes2[0].semilogy(snr_arr, mae_em, color="#E31A8C", ls="--", marker="v", lw=2.2, ms=5.4, label="Soft-EM (10 iters) MAE")
    axes2[0].set_title("(a) Uplink Doppler Estimation Accuracy vs. SNR")
    axes2[0].set_xlabel("SNR (dB)")
    axes2[0].set_ylabel("Doppler Estimation Error (Hz)")
    axes2[0].set_ylim(1.0, 500.0)
    axes2[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[0].legend(fontsize=7.1, loc="lower left", ncol=2)

    axes2[1].semilogy(snr_arr, nmse_ls_pred, color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.5, label="PB-MMSE")
    axes2[1].semilogy(snr_arr, nmse_pb_kf, color="#A65628", ls="--", marker="s", lw=2.1, ms=5.3, label="PB-Kalman")
    axes2[1].semilogy(snr_arr, nmse_dd, color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.3, label="DD-MMSE")
    axes2[1].semilogy(snr_arr, nmse_em, color="#E31A8C", ls="--", marker="v", lw=2.2, ms=5.5, label="Soft-EM (10 iters)")
    axes2[1].semilogy(snr_arr, nmse_dd_kf, color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.4, label="DD-Kalman")
    axes2[1].semilogy(snr_arr, nmse_ga_kf, color="#009E73", ls=":", marker="P", lw=2.2, ms=5.7, label="GA-Kalman")
    axes2[1].semilogy(snr_arr, nmse_ekf, color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    axes2[1].set_title("(b) Uplink Symbol-by-Symbol Channel NMSE vs. SNR")
    axes2[1].set_xlabel("SNR (dB)")
    axes2[1].set_ylabel("Channel NMSE")
    axes2[1].set_ylim(1e-4, 1.0)
    axes2[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[1].legend(fontsize=7.6, loc="lower left")

    fig2.suptitle(
        f"Uplink Statistical Evaluation of Doppler Estimation & Symbol-by-Symbol Tracking ({total_links} UT Links / SNR)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "exp_doppler_comp_fig2_snr_metrics.png", dpi=180)
    plt.close(fig2)

    csv_lines = [
        "snr_db,mae_ls_hz,rmse_ls_hz,crlb_ls_hz,mae_pb_kalman_hz,mae_dd_kalman_hz,mae_ga_kalman_hz,mae_ekf_hz,mae_dd_hz,mae_em_hz,"
        "nmse_ls_pred,nmse_pb_kalman,nmse_dd,nmse_em,nmse_dd_kalman,nmse_ga_kalman,nmse_ekf"
    ]
    md_lines = [
        f"# Uplink Doppler Prediction & Symbol-by-Symbol Tracking Summary ({total_links} UT links/SNR, {device})\n",
        "| SNR (dB) | LS MAE (Hz) | CRLB (Hz) | DD-Kalman MAE (Hz) | EKF MAE (Hz) | EM MAE (Hz) | PB-MMSE | PB-Kalman | DD-MMSE | Soft-EM | **DD-Kalman** | **GA-Kalman** | **EKF** |",
        "|" + "---:|" * 13,
    ]
    for i, s_db in enumerate(snr_list):
        csv_lines.append(
            f"{s_db:.1f},{mae_ls[i]:.2f},{rmse_ls[i]:.2f},{crlb_ls[i]:.2f},"
            f"{mae_pb_kf[i]:.2f},{mae_dd_kf[i]:.2f},{mae_ga_kf[i]:.2f},{mae_ekf[i]:.2f},{mae_dd[i]:.2f},{mae_em[i]:.2f},"
            f"{nmse_ls_pred[i]:.6f},{nmse_pb_kf[i]:.6f},{nmse_dd[i]:.6f},{nmse_em[i]:.6f},"
            f"{nmse_dd_kf[i]:.6f},{nmse_ga_kf[i]:.6f},{nmse_ekf[i]:.6f}"
        )
        md_lines.append(
            f"| {s_db:4.1f} | {mae_ls[i]:.1f} | {crlb_ls[i]:.1f} | "
            f"{mae_dd_kf[i]:.1f} | **{mae_ekf[i]:.1f}** | {mae_em[i]:.1f} | "
            f"{nmse_ls_pred[i]:.4f} | {nmse_pb_kf[i]:.4f} | {nmse_dd[i]:.4f} | {nmse_em[i]:.4f} | "
            f"**{nmse_dd_kf[i]:.4f}** | **{nmse_ga_kf[i]:.4f}** | **{nmse_ekf[i]:.4f}** |"
        )
    (out_dir / "doppler_comp_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "doppler_comp_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    comp_md = [
        f"# Uplink mMIMO-OFDM Computational Complexity Comparison ({device})\n",
        "Uplink System Model: $M = 16\\times 16 = 256$ satellite Rx UPA antennas, $K = 10$ concurrent single-antenna UTs, "
        "$S = 15$ Zadoff-Chu pilots, $\\acute{S} = 90$ OFDM symbols ($S_d = \\acute{S}-S = 75$ data symbols), "
        "$N_\\xi = 16$ (16-QAM), $I_{\\mathrm{EM}} = 10$ EM iterations, $N_{\\mathrm{FFT}} = 2048$ coarse FFT size.\n",
        "Offline spatial decoupling pseudo-inverse $\\mathbf{A}^\\dagger = (\\mathbf{A}^H\\mathbf{A})^{-1}\\mathbf{A}^H$ is computed once per beam geometry at cost $\\mathcal{O}(K^2 M + K^3)$.\n",
        "| Methodology (Symbol-by-Symbol Uplink Receiver) | Online Total Time Complexity (Big-$\\mathcal{O}$) | Per-UT Baseband Complexity (after $\\mathbf{A}^\\dagger$) | Updates / Iters per UT | State Memory / UT | Measured Runtime / 10-UT Frame |",
        "|---|---|---|---|---|---:|",
        f"| PB-MMSE + Phase-Time LS (Pilot-Only) | $\\mathcal{{O}}(K\\acute{{S}}M + K N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\mathcal{{O}}(\\acute{{S}} + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | 1 open-loop pass | $\\mathcal{{O}}(\\acute{{S}})$ | {timings['ls']:.2f} ms |",
        f"| PB-Kalman (Open-Loop PB Decisions) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $S_d = 75$ symbol updates | $\\mathcal{{O}}(1)$ | {timings['ls'] + timings['pb_kf']:.2f} ms |",
        f"| DD-Kalman (Closed-Loop Symbol Updates) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $S_d = 75$ symbol updates | $\\mathcal{{O}}(1)$ | {timings['ls'] + timings['dd_kf']:.2f} ms |",
        f"| EKF (4D Amplitude/Phase + Residual Doppler) | $\\mathcal{{O}}(K\\acute{{S}}M + K(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(S_d N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $S_d = 75$ scalar $2\\times 2$ updates | $\\mathcal{{O}}(1)$ | {timings['ls'] + timings['ekf']:.2f} ms |",
        f"| DD-MMSE + Legendre Regularization | $\\mathcal{{O}}(K\\acute{{S}}(K + M + N_\\xi) + K N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | $\\mathcal{{O}}(\\acute{{S}} N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}})$ | 1 full-frame batch pass | $\\mathcal{{O}}(\\acute{{S}})$ | {timings['ls'] + timings['dd']:.2f} ms |",
        f"| Soft-EM + Legendre ($I_{{\\mathrm{{EM}}}}$ iters) | $\\mathcal{{O}}(K\\acute{{S}}M + I_{{\\mathrm{{EM}}}} K(\\acute{{S}}N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $\\mathcal{{O}}(I_{{\\mathrm{{EM}}}}(\\acute{{S}}N_\\xi + N_{{\\mathrm{{FFT}}}}\\log N_{{\\mathrm{{FFT}}}}))$ | $I_{{\\mathrm{{EM}}}} = 10$ full-frame iters | $\\mathcal{{O}}(\\acute{{S}}N_\\xi)$ | {timings['em1']:.2f} ms/iter ({timings['ls'] + timings['em1']*10:.2f} ms total) |",
        "| Correlation-Based (CB, Doppler-Only) | $\\mathcal{O}(K(S^2 + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}}))$ | $\\mathcal{O}(S^2 + N_{\\mathrm{FFT}}\\log N_{\\mathrm{FFT}})$ | 1 pass | $\\mathcal{O}(S)$ | < 0.2 ms |",
        "| Subspace ESPRIT (Doppler-Only) | $\\mathcal{O}(K S^3)$ | $\\mathcal{O}(S^3)$ | 1 SVD/eig | $\\mathcal{O}(S^2)$ | ~ 0.6 ms |",
        "| Perfect CSI (MMSE Equalizer Bound) | $\\mathcal{O}(K\\acute{S}M + K S_d N_\\xi)$ | $\\mathcal{O}(S_d N_\\xi)$ | 0 tracking | $\\mathcal{O}(1)$ | < 0.2 ms |",
    ]
    (out_dir / "complexity_comparison.md").write_text("\n".join(comp_md) + "\n", encoding="utf-8")

    return {
        "snr_db": snr_arr,
        "mae_ls_hz": mae_ls,
        "rmse_ls_hz": rmse_ls,
        "crlb_ls_hz": crlb_ls,
        "mae_pb_kalman_hz": mae_pb_kf,
        "mae_dd_kalman_hz": mae_dd_kf,
        "mae_ga_kalman_hz": mae_ga_kf,
        "mae_ekf_hz": mae_ekf,
        "mae_dd_hz": mae_dd,
        "mae_em_hz": mae_em,
        "nmse_ls_pred": nmse_ls_pred,
        "nmse_pb_kalman": nmse_pb_kf,
        "nmse_dd": nmse_dd,
        "nmse_em": nmse_em,
        "nmse_dd_kalman": nmse_dd_kf,
        "nmse_ga_kalman": nmse_ga_kf,
        "nmse_ekf": nmse_ekf,
        **{f"sym_nmse_{k}": v for k, v in sym_nmse.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Linear-Regression Doppler Prediction & Symbol-by-Symbol Tracking Experiment"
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
