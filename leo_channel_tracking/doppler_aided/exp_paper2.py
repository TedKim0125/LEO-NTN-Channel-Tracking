"""Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Channel & Doppler Estimation Benchmark.

Evaluates EM convergence, Channel NMSE, Doppler Estimation MAE, runtime benchmarks, and
downstream 16-QAM SER across the unified symbol-by-symbol comparison group:
  `PB-MMSE`, `PB-Kalman`, `DD-MMSE`, `Soft-EM`, `DD-Kalman`, `GA-Kalman`, and `EKF`
  (plus Doppler baselines `CB` and `ESPRIT`, and `Perfect CSI` 16-QAM SER bound)
on OpenNTN 3GPP TR 38.811 NTN-CDL-C + Sionna 2.

Usage:
    python -m leo_channel_tracking.run_project --stage paper2 --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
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

from .config import Paper2Config
from .estimators import (
    Paper2Estimators,
    compute_doppler_mae,
    compute_nmse,
    conditional_16qam_ber_ser,
    estimate_doppler_cb,
    estimate_doppler_esprit,
    kalman_beamspace_tracker,
)
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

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


@torch.no_grad()
def run_reproduction(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Run Uplink data-aided & symbol-by-symbol Kalman/EKF experiments and generate figures & tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut
    T_sd = cfg.ofdm_symbol_duration_s

    print("=" * 78)
    print(f"Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Benchmark ({cfg.channel_backend})")
    print(f"Device={device} | M={cfg.upa_mx}x{cfg.upa_my}={cfg.num_rx_ant} UPA, K={cfg.num_ut} UTs | "
          f"S={cfg.num_pilots}, S_tot={cfg.frame_length}, 16-QAM")
    print(f"T_sd={T_sd*1e6:.2f} us, Nyquist={cfg.nyquist_doppler_hz/1e3:.2f} kHz | "
          f"Monte Carlo={total_frames} frames ({total_links} UT links) / SNR")
    print("=" * 78)

    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, T_sd, ch.xi_16qam, device=device)

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)
    n_em = cfg.num_em_iters

    nmse_pb = np.zeros(n_snr)
    nmse_pb_kf = np.zeros(n_snr)
    nmse_dd = np.zeros(n_snr)
    nmse_em = np.zeros(n_snr)
    nmse_dd_kf = np.zeros(n_snr)
    nmse_ga_kf = np.zeros(n_snr)
    nmse_ekf = np.zeros(n_snr)

    mae_pb = np.zeros(n_snr)
    mae_pb_kf = np.zeros(n_snr)
    mae_dd = np.zeros(n_snr)
    mae_em = np.zeros(n_snr)
    mae_cb = np.zeros(n_snr)
    mae_esp = np.zeros(n_snr)
    mae_dd_kf = np.zeros(n_snr)
    mae_ekf = np.zeros(n_snr)

    ser_perf = np.zeros(n_snr)
    ser_pb = np.zeros(n_snr)
    ser_pb_kf = np.zeros(n_snr)
    ser_dd = np.zeros(n_snr)
    ser_em = np.zeros(n_snr)
    ser_dd_kf = np.zeros(n_snr)
    ser_ga_kf = np.zeros(n_snr)
    ser_ekf = np.zeros(n_snr)

    em_conv = {s_db: np.zeros(n_em) for s_db in cfg.em_conv_snr_db}

    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]
    nu_refs = [est.reference_doppler(b.h_true.reshape(-1, cfg.frame_length)) for b in batches]
    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(total_frames, cfg.num_ut).reshape(num_batches, -1)

    t_dd_ms, t_em1_ms, t_pb_kf_ms, t_dd_kf_ms, t_ekf_ms = 0.0, 0.0, 0.0, 0.0, 0.0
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

            st1 = est.stage1_pb_mmse(yf, xp, s2f)

            _sync(device)
            t0 = time.perf_counter()
            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            _sync(device)
            if is_time_snr:
                t_dd_ms += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=n_em, record_history=is_conv_snr)
            _sync(device)
            if is_time_snr:
                t_em1_ms += (time.perf_counter() - t0) * 1e3 / (batch_size * n_em)

            _sync(device)
            t0 = time.perf_counter()
            res_pb_kf = kalman_beamspace_tracker(
                yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman", doppler_aided_a=True, record_prior=True
            )
            _sync(device)
            if is_time_snr:
                t_pb_kf_ms += (time.perf_counter() - t0) * 1e3 / batch_size

            _sync(device)
            t0 = time.perf_counter()
            res_dd_kf = kalman_beamspace_tracker(
                yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman", doppler_aided_a=True, record_prior=True
            )
            _sync(device)
            if is_time_snr:
                t_dd_kf_ms += (time.perf_counter() - t0) * 1e3 / batch_size

            res_ga_kf = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman", doppler_aided_a=True, record_prior=True
            )

            beta = batch.beta_norm.flatten()
            _sync(device)
            t0 = time.perf_counter()
            res_ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, beta, ut_hz2[b_idx], record_prior=True)
            _sync(device)
            if is_time_snr:
                t_ekf_ms += (time.perf_counter() - t0) * 1e3 / batch_size
                t_cnt += 1

            nu_cb = estimate_doppler_cb(st1.h_pilot_mmse, T_sd)
            nu_esp = estimate_doppler_esprit(st1.h_pilot_mmse, T_sd)

            nmse_pb[s_idx] += compute_nmse(h_ref, st1.h_pred_all) / num_batches
            nmse_pb_kf[s_idx] += compute_nmse(h_ref, res_pb_kf.h_hat_all) / num_batches
            nmse_dd[s_idx] += compute_nmse(h_ref, res_dd.h_hat_all) / num_batches
            nmse_em[s_idx] += compute_nmse(h_ref, res_em.h_hat_all) / num_batches
            nmse_dd_kf[s_idx] += compute_nmse(h_ref, res_dd_kf.h_hat_all) / num_batches
            nmse_ga_kf[s_idx] += compute_nmse(h_ref, res_ga_kf.h_hat_all) / num_batches
            nmse_ekf[s_idx] += compute_nmse(h_ref, res_ekf.h_hat_all) / num_batches

            mae_pb[s_idx] += compute_doppler_mae(nu_ref, st1.nu_hat_hz, T_sd) / num_batches
            mae_pb_kf[s_idx] += compute_doppler_mae(nu_ref, res_pb_kf.nu_hat_hz, T_sd) / num_batches
            mae_dd[s_idx] += compute_doppler_mae(nu_ref, res_dd.nu_hat_hz, T_sd) / num_batches
            mae_em[s_idx] += compute_doppler_mae(nu_ref, res_em.nu_hat_hz, T_sd) / num_batches
            mae_cb[s_idx] += compute_doppler_mae(nu_ref, nu_cb, T_sd) / num_batches
            mae_esp[s_idx] += compute_doppler_mae(nu_ref, nu_esp, T_sd) / num_batches
            mae_dd_kf[s_idx] += compute_doppler_mae(nu_ref, res_dd_kf.nu_hat_hz, T_sd) / num_batches
            mae_ekf[s_idx] += compute_doppler_mae(nu_ref, res_ekf.nu_hat_hz, T_sd) / num_batches

            if is_conv_snr and res_em.h_iter_history is not None:
                for it_idx, h_it in enumerate(res_em.h_iter_history):
                    em_conv[snr_db][it_idx] += compute_nmse(h_ref, h_it) / num_batches

            ht_d = h_ref[:, cfg.num_pilots:]
            ser_perf[s_idx] += conditional_16qam_ber_ser(ht_d, ht_d, xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_pb[s_idx] += conditional_16qam_ber_ser(ht_d, st1.h_pred_all[:, cfg.num_pilots:], xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_pb_kf[s_idx] += conditional_16qam_ber_ser(ht_d, res_pb_kf.h_prior_data, xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_dd[s_idx] += conditional_16qam_ber_ser(ht_d, res_dd.h_hat_all[:, cfg.num_pilots:], xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_em[s_idx] += conditional_16qam_ber_ser(ht_d, res_em.h_hat_all[:, cfg.num_pilots:], xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_dd_kf[s_idx] += conditional_16qam_ber_ser(ht_d, res_dd_kf.h_prior_data, xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_ga_kf[s_idx] += conditional_16qam_ber_ser(ht_d, res_ga_kf.h_prior_data, xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches
            ser_ekf[s_idx] += conditional_16qam_ber_ser(ht_d, res_ekf.h_prior_data, xd, s2f, ch.xi_16qam)[1].mean().item() / num_batches

        print(
            f"  SNR={snr_db:5.1f} dB | NMSE: PB={nmse_pb[s_idx]:.4f}, PB-KF={nmse_pb_kf[s_idx]:.4f}, "
            f"DD={nmse_dd[s_idx]:.4f}, EM={nmse_em[s_idx]:.4f}, DD-KF={nmse_dd_kf[s_idx]:.4f}, "
            f"GA-KF={nmse_ga_kf[s_idx]:.4f}, EKF={nmse_ekf[s_idx]:.4f} | "
            f"MAE(Hz): PB={mae_pb[s_idx]:5.1f}, DD-KF={mae_dd_kf[s_idx]:4.1f}, EKF={mae_ekf[s_idx]:4.1f}, EM={mae_em[s_idx]:4.1f}"
        )

    t_dd_ms /= max(t_cnt, 1)
    t_em1_ms /= max(t_cnt, 1)
    t_pb_kf_ms /= max(t_cnt, 1)
    t_dd_kf_ms /= max(t_cnt, 1)
    t_ekf_ms /= max(t_cnt, 1)
    print(
        f"\n  Runtime per 10-UT frame ({device}): DD-MMSE={t_dd_ms:.3f} ms, "
        f"EM (1 iter)={t_em1_ms:.3f} ms, PB-Kalman={t_pb_kf_ms:.3f} ms, "
        f"DD-Kalman={t_dd_kf_ms:.3f} ms, EKF={t_ekf_ms:.3f} ms"
    )

    out_dict: Dict[str, np.ndarray] = {
        "snr_db": np.asarray(snr_list),
        "em_iters": np.arange(1, n_em + 1),
        "nmse_pb_mmse": nmse_pb,
        "nmse_pb_kalman": nmse_pb_kf,
        "nmse_dd_mmse": nmse_dd,
        "nmse_em": nmse_em,
        "nmse_dd_kalman": nmse_dd_kf,
        "nmse_ga_kalman": nmse_ga_kf,
        "nmse_ekf": nmse_ekf,
        "mae_esprit_hz": mae_esp,
        "mae_pb_hz": mae_pb,
        "mae_pb_kalman_hz": mae_pb_kf,
        "mae_cb_hz": mae_cb,
        "mae_dd_hz": mae_dd,
        "mae_em_hz": mae_em,
        "mae_dd_kalman_hz": mae_dd_kf,
        "mae_ekf_hz": mae_ekf,
        "ser_perfect": ser_perf,
        "ser_pb_mmse": ser_pb,
        "ser_pb_kalman": ser_pb_kf,
        "ser_dd_mmse": ser_dd,
        "ser_em": ser_em,
        "ser_dd_kalman": ser_dd_kf,
        "ser_ga_kalman": ser_ga_kf,
        "ser_ekf": ser_ekf,
        "runtime_ms_dd": np.array(t_dd_ms),
        "runtime_ms_em1": np.array(t_em1_ms),
        "runtime_ms_pb_kf": np.array(t_pb_kf_ms),
        "runtime_ms_dd_kf": np.array(t_dd_kf_ms),
        "runtime_ms_ekf": np.array(t_ekf_ms),
    }
    for s_db, arr in em_conv.items():
        out_dict[f"em_conv_{int(s_db)}dB"] = arr

    _save_summary_tables(out_dict, out_dir, cfg.channel_backend, total_links, device)
    plot_paper2_log_figures(out_dict, out_dir, cfg.channel_backend, device)
    plot_paper2_linear_figures(out_dict, out_dir, cfg.channel_backend, device)
    return out_dict


def _save_summary_tables(
    res: Dict[str, np.ndarray],
    out_dir: Path,
    channel_backend: str,
    total_links: int,
    device: str,
) -> None:
    snr_list = res["snr_db"]
    csv_lines = [
        "snr_db,nmse_pb_ls,nmse_pb_kalman,nmse_dd_legendre,nmse_em_legendre,"
        "nmse_dd_kalman,nmse_ga_kalman,nmse_ekf,"
        "mae_esprit_hz,mae_pb_ls_hz,mae_cb_hz,mae_pb_kalman_hz,mae_dd_hz,mae_em_hz,mae_dd_kalman_hz,mae_ekf_hz,"
        "ser_perf,ser_pb_ls,ser_pb_kalman,ser_dd,ser_em,ser_dd_kalman,ser_ga_kalman,ser_ekf"
    ]
    md_lines = [
        f"# Beamspace Channel & Doppler Estimation Summary (`{channel_backend}`, {total_links} UT links/SNR, {device})\n",
        "| SNR (dB) | PB-MMSE | PB-Kalman | DD-MMSE | Soft-EM (10) | **DD-Kalman** | **GA-Kalman** | **EKF** | LS MAE (Hz) | DD-Kalman MAE (Hz) | EKF MAE (Hz) | EM MAE (Hz) | DD-Kalman SER | EKF SER | EM SER |",
        "|" + "---:|" * 15,
    ]
    for i, s_db in enumerate(snr_list):
        csv_lines.append(
            f"{s_db:.1f},{res['nmse_pb_mmse'][i]:.6f},{res['nmse_pb_kalman'][i]:.6f},"
            f"{res['nmse_dd_mmse'][i]:.6f},{res['nmse_em'][i]:.6f},"
            f"{res['nmse_dd_kalman'][i]:.6f},{res['nmse_ga_kalman'][i]:.6f},{res['nmse_ekf'][i]:.6f},"
            f"{res['mae_esprit_hz'][i]:.2f},{res['mae_pb_hz'][i]:.2f},{res['mae_cb_hz'][i]:.2f},"
            f"{res['mae_pb_kalman_hz'][i]:.2f},{res['mae_dd_hz'][i]:.2f},{res['mae_em_hz'][i]:.2f},"
            f"{res['mae_dd_kalman_hz'][i]:.2f},{res['mae_ekf_hz'][i]:.2f},"
            f"{res['ser_perfect'][i]:.6f},{res['ser_pb_mmse'][i]:.6f},{res['ser_pb_kalman'][i]:.6f},"
            f"{res['ser_dd_mmse'][i]:.6f},{res['ser_em'][i]:.6f},"
            f"{res['ser_dd_kalman'][i]:.6f},{res['ser_ga_kalman'][i]:.6f},{res['ser_ekf'][i]:.6f}"
        )
        md_lines.append(
            f"| {s_db:4.1f} | {res['nmse_pb_mmse'][i]:.4f} | {res['nmse_pb_kalman'][i]:.4f} | "
            f"{res['nmse_dd_mmse'][i]:.4f} | {res['nmse_em'][i]:.4f} | "
            f"**{res['nmse_dd_kalman'][i]:.4f}** | **{res['nmse_ga_kalman'][i]:.4f}** | **{res['nmse_ekf'][i]:.4f}** | "
            f"{res['mae_pb_hz'][i]:.1f} | {res['mae_dd_kalman_hz'][i]:.1f} | **{res['mae_ekf_hz'][i]:.1f}** | "
            f"{res['mae_em_hz'][i]:.1f} | {res['ser_dd_kalman'][i]:.2e} | **{res['ser_ekf'][i]:.2e}** | {res['ser_em'][i]:.2e} |"
        )
    (out_dir / "paper2_results_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "paper2_results_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def plot_paper2_log_figures(
    res: Dict[str, np.ndarray],
    out_dir: Path,
    channel_backend: str = "openntn_cdl",
    device: str = "cpu",
) -> None:
    """Render logarithmic-Y figures for EM convergence, Channel NMSE, Doppler MAE, and 16-QAM SER."""
    snr_arr = np.asarray(res["snr_db"], dtype=float)
    iters = np.asarray(res["em_iters"], dtype=int)

    fig = plt.figure(figsize=(12.8, 8.8), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.15], hspace=0.33, wspace=0.26)

    ax_a = fig.add_subplot(gs[0, :])
    conv_styles = [
        (0, "#1F77B4", "-o", "SNR = 0 dB"),
        (5, "#2CA02C", "--s", "SNR = 5 dB"),
        (10, "#D62728", "-.^", "SNR = 10 dB"),
    ]
    for s_int, c, fmt, lbl in conv_styles:
        key = f"em_conv_{s_int}dB"
        if key in res:
            ax_a.semilogy(iters, np.asarray(res[key], dtype=float), fmt, color=c, lw=2.2, ms=6.0, label=lbl)
    ax_a.set_xticks(iters)
    ax_a.set_xlabel(r"EM iterations ($\iota$)")
    ax_a.set_ylabel("Channel NMSE")
    ax_a.set_ylim(1e-4, 1.0)
    ax_a.set_title("(a) Soft-Decision EM + Legendre Convergence vs. Iterations (OpenNTN NTN-CDL-C, 16x16 UPA, K=10)")
    ax_a.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_a.legend(fontsize=9.2, ncol=3, loc="upper right")

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.semilogy(snr_arr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.6, label="PB-MMSE")
    ax_b.semilogy(snr_arr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.0, ms=5.4, label="PB-Kalman")
    ax_b.semilogy(snr_arr, res["nmse_dd_mmse"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.5, label="DD-MMSE")
    ax_b.semilogy(snr_arr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.3, ms=5.6, label="Soft-EM (10 iters)")
    ax_b.semilogy(snr_arr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.4, label="DD-Kalman")
    ax_b.semilogy(snr_arr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.2, ms=5.8, label="GA-Kalman")
    ax_b.semilogy(snr_arr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    ax_b.set_xlabel("SNR (dB)")
    ax_b.set_ylabel("Channel NMSE")
    ax_b.set_ylim(1e-4, 1.0)
    ax_b.set_title("(b) Channel Estimation NMSE vs. SNR")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_b.legend(fontsize=7.6, loc="lower left", ncol=2)

    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.semilogy(snr_arr, res["mae_esprit_hz"], color="#FF7F0E", ls="--", marker="v", lw=2.0, ms=5.6, label="Subspace ESPRIT")
    ax_c.semilogy(snr_arr, res["mae_pb_hz"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.6, label="PB-MMSE + Phase-Time LS")
    ax_c.semilogy(snr_arr, res["mae_cb_hz"], color="#9467BD", ls=":", marker="*", lw=2.1, ms=6.8, label="Correlation-Based (CB)")
    ax_c.semilogy(snr_arr, res["mae_dd_hz"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.4, label="DD-MMSE + Legendre")
    ax_c.semilogy(snr_arr, res["mae_dd_kalman_hz"], color="#006ABD", ls="-", marker="o", lw=2.2, ms=5.4, label="DD-Kalman")
    ax_c.semilogy(snr_arr, res["mae_ekf_hz"], color="#D43D0B", ls="-", marker="D", lw=2.3, ms=5.2, label="EKF")
    ax_c.semilogy(snr_arr, res["mae_em_hz"], color="#E31A8C", ls="--", marker="s", lw=2.3, ms=5.6, label="Soft-EM + Legendre")
    ax_c.set_xlabel("SNR (dB)")
    ax_c.set_ylabel("Doppler Estimation MAE (Hz)")
    ax_c.set_ylim(1.0, 2e4)
    ax_c.set_title("(c) Doppler Estimation MAE vs. SNR")
    ax_c.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_c.legend(fontsize=7.6, loc="lower left")

    fig.suptitle(
        f"Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Estimation on OpenNTN ({channel_backend}) — "
        "Uncompensated LEO Doppler (2 GHz, 600 km, 16x16 UPA, K=10)",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    fig.savefig(out_dir / "paper2_fig1_reproduction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Symbol-by-Symbol Kalman/EKF vs. Data-Aided Estimators & 16-QAM SER
    t_dd_ms = float(np.asarray(res["runtime_ms_dd"]).item())
    t_em1_ms = float(np.asarray(res["runtime_ms_em1"]).item())
    t_pb_kf_ms = float(np.asarray(res["runtime_ms_pb_kf"]).item())
    t_dd_kf_ms = float(np.asarray(res["runtime_ms_dd_kf"]).item())
    t_ekf_ms = float(np.asarray(res["runtime_ms_ekf"]).item())

    fig2, axes = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=180)
    axes[0].semilogy(snr_arr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.3, label="PB-MMSE")
    axes[0].semilogy(snr_arr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.0, ms=5.3, label="PB-Kalman")
    axes[0].semilogy(snr_arr, res["nmse_dd_mmse"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.3, label="DD-MMSE")
    axes[0].semilogy(snr_arr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.3, ms=5.5, label="Soft-EM (10 iters)")
    axes[0].semilogy(snr_arr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.4, label="DD-Kalman")
    axes[0].semilogy(snr_arr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.2, ms=5.7, label="GA-Kalman")
    axes[0].semilogy(snr_arr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    axes[0].set_title("(a) Uplink Symbol-by-Symbol Kalman/EKF vs. Data-Aided Channel NMSE")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Channel NMSE")
    axes[0].set_ylim(1e-4, 1.0)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.7, loc="lower left")

    ser_items = [
        ("Perfect CSI (16-QAM)", res["ser_perfect"], "#3B4CC0", "-.", "*", 2.1),
        ("PB-MMSE", res["ser_pb_mmse"], "#D49B00", "-.", "^", 2.0),
        ("PB-Kalman", res["ser_pb_kalman"], "#A65628", "--", "s", 2.0),
        ("DD-MMSE", res["ser_dd_mmse"], "#7B3FBF", "-.", "h", 2.0),
        ("Soft-EM (10 iters)", res["ser_em"], "#E31A8C", "--", "v", 2.3),
        ("DD-Kalman", res["ser_dd_kalman"], "#006ABD", "-", "o", 2.3),
        ("GA-Kalman", res["ser_ga_kalman"], "#009E73", ":", "P", 2.2),
        ("EKF", res["ser_ekf"], "#D43D0B", "-", "D", 2.4),
    ]
    for lbl, vals, col, ls, mk, lw in ser_items:
        v = np.asarray(vals, dtype=float)
        axes[1].semilogy(snr_arr, v, color=col, ls=ls, marker=mk, lw=lw, ms=5.4, label=lbl)
    axes[1].set_title("(b) Uplink 16-QAM Uncoded Symbol Error Rate (SER)")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded 16-QAM SER")
    axes[1].set_ylim(1e-9, 1.0)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.5, loc="lower left")
    axes[1].text(
        0.37,
        0.03,
        f"Runtime / 10-UT frame ({device}):\n"
        f"EKF: {t_ekf_ms:.2f} ms\n"
        f"DD-Kalman: {t_dd_kf_ms:.2f} ms\n"
        f"PB-Kalman: {t_pb_kf_ms:.2f} ms\n"
        f"DD-MMSE: {t_dd_ms:.2f} ms\n"
        f"Soft-EM (1 iter): {t_em1_ms:.2f} ms",
        transform=axes[1].transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F7F9FC", edgecolor="#BBBBBB"),
    )

    fig2.suptitle(
        "Uplink Symbol-by-Symbol Kalman & EKF vs. Data-Aided Estimators & 16-QAM SER",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "paper2_fig2_kalman_and_ser.png", dpi=180)
    plt.close(fig2)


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

    t_dd_ms = float(np.asarray(res["runtime_ms_dd"]).item())
    t_em1_ms = float(np.asarray(res["runtime_ms_em1"]).item())
    t_pb_kf_ms = float(np.asarray(res["runtime_ms_pb_kf"]).item())
    t_dd_kf_ms = float(np.asarray(res["runtime_ms_dd_kf"]).item())
    t_ekf_ms = float(np.asarray(res["runtime_ms_ekf"]).item())

    fig = plt.figure(figsize=(12.8, 8.8), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.18], hspace=0.34, wspace=0.26)

    ax_a = fig.add_subplot(gs[0, :])
    conv_specs = [
        (0, "#1F77B4", "-o", "SNR = 0 dB"),
        (5, "#2CA02C", "--s", "SNR = 5 dB"),
        (10, "#D62728", "-.^", "SNR = 10 dB"),
    ]
    for s_int, c, fmt, lbl in conv_specs:
        key = f"em_conv_{s_int}dB"
        if key in res:
            ax_a.plot(iters, np.asarray(res[key], dtype=float), fmt, color=c, lw=2.2, ms=6.0, label=lbl)
    ax_a.set_xticks(iters)
    ax_a.set_xlabel(r"EM iterations ($\iota$)")
    ax_a.set_ylabel("Channel NMSE (Linear Scale)")
    ax_a.set_ylim(-0.004, 0.138)
    ax_a.set_title("(a) Soft-Decision EM + Legendre Convergence vs. Iterations — Linear Y-Axis")
    ax_a.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_a.legend(fontsize=9.2, ncol=3, loc="upper right")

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

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.plot(snr_arr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.6, label="PB-MMSE")
    ax_b.plot(snr_arr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.0, ms=5.4, label="PB-Kalman")
    ax_b.plot(snr_arr, res["nmse_dd_mmse"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.5, label="DD-MMSE")
    ax_b.plot(snr_arr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.3, ms=5.6, label="Soft-EM (10 iters)")
    ax_b.plot(snr_arr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.4, label="DD-Kalman")
    ax_b.plot(snr_arr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.2, ms=5.8, label="GA-Kalman")
    ax_b.plot(snr_arr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    ax_b.set_xlabel("SNR (dB)")
    ax_b.set_ylabel("Channel NMSE (Linear Scale)")
    ax_b.set_ylim(-0.018, 0.56)
    ax_b.set_title("(b) Channel Estimation NMSE vs. SNR (Linear Y-Axis)")
    ax_b.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_b.legend(fontsize=7.3, loc="upper right", ncol=2)

    ax_b_in = ax_b.inset_axes([0.48, 0.25, 0.48, 0.31])
    mask_hi = snr_arr >= 2.5
    for key, col, ls, mk in [
        ("nmse_pb_mmse", "#D49B00", "-.", "^"),
        ("nmse_pb_kalman", "#A65628", "--", "s"),
        ("nmse_dd_mmse", "#7B3FBF", "-.", "h"),
        ("nmse_em", "#E31A8C", "--", "v"),
        ("nmse_dd_kalman", "#006ABD", "-", "o"),
        ("nmse_ga_kalman", "#009E73", ":", "P"),
        ("nmse_ekf", "#D43D0B", "-", "D"),
    ]:
        ax_b_in.plot(snr_arr[mask_hi], np.asarray(res[key])[mask_hi], color=col, ls=ls, marker=mk, lw=1.6, ms=3.8)
    ax_b_in.set_ylim(-0.003, 0.095)
    ax_b_in.set_xticks([2.5, 5.0, 7.5, 10.0])
    ax_b_in.set_title("Linear Zoom (2.5–10 dB)", fontsize=7.6, pad=2.0)
    ax_b_in.tick_params(labelsize=7.0)
    ax_b_in.grid(True, linestyle=":", alpha=0.5)

    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.plot(snr_arr, res["mae_esprit_hz"], color="#FF7F0E", ls="--", marker="v", lw=2.0, ms=5.6, label="Subspace ESPRIT")
    ax_c.plot(snr_arr, res["mae_pb_hz"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.6, label="PB-MMSE + Phase-Time LS")
    ax_c.plot(snr_arr, res["mae_cb_hz"], color="#9467BD", ls=":", marker="*", lw=2.1, ms=6.8, label="Correlation-Based (CB)")
    ax_c.plot(snr_arr, res["mae_dd_hz"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.4, label="DD-MMSE + Legendre")
    ax_c.plot(snr_arr, res["mae_dd_kalman_hz"], color="#006ABD", ls="-", marker="o", lw=2.2, ms=5.4, label="DD-Kalman")
    ax_c.plot(snr_arr, res["mae_ekf_hz"], color="#D43D0B", ls="-", marker="D", lw=2.3, ms=5.2, label="EKF")
    ax_c.plot(snr_arr, res["mae_em_hz"], color="#E31A8C", ls="--", marker="s", lw=2.3, ms=5.6, label="Soft-EM + Legendre")
    ax_c.set_xlabel("SNR (dB)")
    ax_c.set_ylabel("Doppler Estimation MAE (Hz, Linear)")
    ax_c.set_ylim(-200.0, 6500.0)
    ax_c.set_title("(c) Doppler Estimation MAE vs. SNR (Linear Y-Axis)")
    ax_c.grid(True, which="major", linestyle="--", alpha=0.45)
    ax_c.legend(fontsize=7.3, loc="upper right")

    ax_c_in = ax_c.inset_axes([0.11, 0.14, 0.52, 0.34])
    for key, col, ls, mk in [
        ("mae_pb_hz", "#D49B00", "-.", "^"),
        ("mae_cb_hz", "#9467BD", ":", "*"),
        ("mae_dd_hz", "#7B3FBF", "-.", "h"),
        ("mae_dd_kalman_hz", "#006ABD", "-", "o"),
        ("mae_ekf_hz", "#D43D0B", "-", "D"),
        ("mae_em_hz", "#E31A8C", "--", "s"),
    ]:
        ax_c_in.plot(snr_arr, np.asarray(res[key]), color=col, ls=ls, marker=mk, lw=1.7, ms=4.0)
    ax_c_in.set_ylim(-4.0, 126.0)
    ax_c_in.set_title("Linear Zoom: 0–125 Hz (Excl. ESPRIT)", fontsize=7.6, pad=2.0)
    ax_c_in.tick_params(labelsize=7.0)
    ax_c_in.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(
        f"Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Estimation on OpenNTN ({channel_backend}) — Linear Y-Axis View",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    fig.savefig(out_dir / "paper2_fig1_reproduction_linear.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Companion Figure 2 (Linear Y-Axis)
    fig2, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=180)
    axes[0].plot(snr_arr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.3, label="PB-MMSE")
    axes[0].plot(snr_arr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.0, ms=5.3, label="PB-Kalman")
    axes[0].plot(snr_arr, res["nmse_dd_mmse"], color="#7B3FBF", ls="-.", marker="h", lw=2.1, ms=5.3, label="DD-MMSE")
    axes[0].plot(snr_arr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.3, ms=5.5, label="Soft-EM (10 iters)")
    axes[0].plot(snr_arr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.4, label="DD-Kalman")
    axes[0].plot(snr_arr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.2, ms=5.7, label="GA-Kalman")
    axes[0].plot(snr_arr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    axes[0].set_title("(a) Uplink Symbol-by-Symbol Kalman/EKF Channel NMSE (Linear Y-Axis)")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Channel NMSE (Linear Scale)")
    axes[0].set_ylim(-0.018, 0.56)
    axes[0].grid(True, which="major", linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)

    ax2a_in = axes[0].inset_axes([0.46, 0.24, 0.50, 0.32])
    mask_0 = snr_arr >= 0.0
    for key, col, ls, mk in [
        ("nmse_pb_mmse", "#D49B00", "-.", "^"),
        ("nmse_pb_kalman", "#A65628", "--", "s"),
        ("nmse_dd_mmse", "#7B3FBF", "-.", "h"),
        ("nmse_em", "#E31A8C", "--", "v"),
        ("nmse_dd_kalman", "#006ABD", "-", "o"),
        ("nmse_ga_kalman", "#009E73", ":", "P"),
        ("nmse_ekf", "#D43D0B", "-", "D"),
    ]:
        ax2a_in.plot(snr_arr[mask_0], np.asarray(res[key])[mask_0], color=col, ls=ls, marker=mk, lw=1.6, ms=3.8)
    ax2a_in.set_ylim(-0.004, 0.16)
    ax2a_in.set_xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ax2a_in.set_title("Linear Zoom (0–10 dB)", fontsize=7.4, pad=2.0)
    ax2a_in.tick_params(labelsize=6.9)
    ax2a_in.grid(True, linestyle=":", alpha=0.5)

    for lbl, key, col, ls, mk, lw in [
        ("Perfect CSI (16-QAM)", "ser_perfect", "#3B4CC0", "-.", "*", 2.1),
        ("PB-MMSE", "ser_pb_mmse", "#D49B00", "-.", "^", 2.0),
        ("PB-Kalman", "ser_pb_kalman", "#A65628", "--", "s", 2.0),
        ("DD-MMSE", "ser_dd_mmse", "#7B3FBF", "-.", "h", 2.0),
        ("Soft-EM (10 iters)", "ser_em", "#E31A8C", "--", "v", 2.3),
        ("DD-Kalman", "ser_dd_kalman", "#006ABD", "-", "o", 2.3),
        ("GA-Kalman", "ser_ga_kalman", "#009E73", ":", "P", 2.2),
        ("EKF", "ser_ekf", "#D43D0B", "-", "D", 2.4),
    ]:
        axes[1].plot(snr_arr, res[key], color=col, ls=ls, marker=mk, lw=lw, ms=5.4, label=lbl)
    axes[1].set_title("(b) Uplink 16-QAM Uncoded Symbol Error Rate (Linear Y-Axis)")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded 16-QAM SER (Linear Scale)")
    axes[1].set_ylim(-0.02, 0.70)
    axes[1].grid(True, which="major", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.4, loc="upper right")
    axes[1].text(
        0.97,
        0.52,
        f"Runtime / 10-UT frame ({device}):\n"
        f"EKF: {t_ekf_ms:.2f} ms\n"
        f"DD-Kalman: {t_dd_kf_ms:.2f} ms\n"
        f"PB-Kalman: {t_pb_kf_ms:.2f} ms\n"
        f"DD-MMSE: {t_dd_ms:.2f} ms\n"
        f"Soft-EM (1 iter): {t_em1_ms:.2f} ms",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F7F9FC", edgecolor="#BBBBBB"),
    )

    fig2.suptitle(
        "Uplink Symbol-by-Symbol Kalman & EKF vs. Data-Aided Estimators & 16-QAM SER — Linear Y-Axis View",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "paper2_fig2_kalman_and_ser_linear.png", dpi=180)
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Benchmark on OpenNTN + Sionna 2"
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' (100 frames = 1000 UT links/SNR) or 'full' (1000 frames = 10000 UT links/SNR).")
    parser.add_argument("--backend", type=str, choices=["openntn_cdl", "paper2_analytic"],
                        default="openntn_cdl", help="Channel backend: OpenNTN NTN-CDL-C (default) or analytic.")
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
