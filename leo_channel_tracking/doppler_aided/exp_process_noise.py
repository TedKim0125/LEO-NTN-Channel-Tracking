"""Paired symbol-by-symbol comparison of PB-Kalman, DD-Kalman, GA-Kalman, and EKF."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch

from ..kalman.channel_wrapper import resolve_device
from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits
from .config import Paper2Config
from .estimators import Paper2Estimators, conditional_16qam_ber_ser, kalman_beamspace_tracker, legacy_q_step
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "process_noise"
MODELS = ("pb_kalman", "dd_kalman", "ga_kalman", "ekf")
METRICS = ("nmse", "ber", "ser")


@torch.no_grad()
def simulate(cfg: Paper2Config, device: str, num_frames: int, batch_size: int, seed: int) -> dict:
    """Keep paired per-frame sufficient statistics across all symbol-by-symbol Kalman trackers."""
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    est = Paper2Estimators(S, L, T, ch.xi_16qam, device=device)
    lut = _build_16qam_bit_lut(ch)
    batches = [ch.sample_batch(min(batch_size, num_frames - i)) for i in range(0, num_frames, batch_size)]
    # Axis order: SNR, model, frame, metric.
    errors = np.empty((len(cfg.snr_db_list), len(MODELS), num_frames, 3))
    analytic_frames = np.empty((len(cfg.snr_db_list), len(MODELS), num_frames, 2))
    energy = torch.cat([b.h_true.abs().square().sum((1, 2), dtype=torch.float64) for b in batches])
    q_sum = torch.zeros((len(cfg.snr_db_list),), dtype=torch.float64, device=device)
    by_symbol = torch.zeros((len(cfg.snr_db_list), len(MODELS), L - S, 3), dtype=torch.float64, device=device)
    analytic_by_symbol = torch.zeros((len(cfg.snr_db_list), len(MODELS), L - S, 2), dtype=torch.float64, device=device)
    drift_stats = torch.zeros((len(cfg.snr_db_list), 4), dtype=torch.float64, device=device)
    n_steps = (L - S) - 1
    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(num_frames, cfg.num_ut)

    for i, snr in enumerate(cfg.snr_db_list):
        for j, batch in enumerate(batches):
            y, s2 = ch.add_awgn_and_decouple(batch, snr)
            n = y.shape[0]
            frames = slice(j * batch_size, j * batch_size + n)
            y, s2 = y.reshape(-1, L), s2.flatten()
            xp = batch.x_pilots.reshape(-1, S)
            xd = batch.x_data.reshape(-1, L - S)
            bd = batch.bits_data.reshape(-1, L - S, cfg.num_bits_per_symbol)
            ht_d = batch.h_true.reshape(-1, L)[:, S:]
            stage1 = est.stage1_pb_mmse(y, xp, s2)
            beta, power = batch.beta_norm.flatten(), ut_hz2[frames].flatten()
            q_sum[i] += legacy_q_step(s2, S, T).sum()

            pb_kf = kalman_beamspace_tracker(
                y, xp, None, stage1, s2, ch.xi_16qam, T, mode="pb_kalman", doppler_aided_a=True, record_prior=True
            )
            dd_kf = kalman_beamspace_tracker(
                y, xp, None, stage1, s2, ch.xi_16qam, T, mode="dd_kalman", doppler_aided_a=True, record_prior=True
            )
            ga_kf = kalman_beamspace_tracker(
                y, xp, xd, stage1, s2, ch.xi_16qam, T, mode="ga_kalman", doppler_aided_a=True, record_prior=True
            )
            ekf = amplitude_phase_ekf(y, stage1, s2, ch.xi_16qam, cfg, beta, power, record_prior=True)

            for im, result in enumerate((pb_kf, dd_kf, ga_kf, ekf)):
                h_err = result.h_hat_all.reshape_as(batch.h_true) - batch.h_true
                bits = _syms_to_bits(result.syms_hat, ch.xi_16qam, lut)
                bit_err = bits.reshape_as(batch.bits_data) != batch.bits_data
                ber_m, ser_m = conditional_16qam_ber_ser(ht_d, result.h_prior_data, xd, s2, ch.xi_16qam, bd, lut)
                errors[i, im, frames] = torch.stack([
                    h_err.abs().square().sum((1, 2), dtype=torch.float64),
                    bit_err.sum((1, 2, 3)),
                    bit_err.any(dim=-1).sum((1, 2)),
                ], dim=-1).cpu().numpy()
                analytic_frames[i, im, frames] = torch.stack([
                    ber_m.reshape(n, -1).mean(1),
                    ser_m.reshape(n, -1).mean(1),
                ], dim=-1).cpu().numpy()
                by_symbol[i, im, :, 0] += h_err[:, :, S:].abs().square().sum((0, 1))
                by_symbol[i, im, :, 1] += bit_err.sum((0, 1, 3))
                by_symbol[i, im, :, 2] += bit_err.any(dim=-1).sum((0, 1))
                analytic_by_symbol[i, im, :, 0] += ber_m.sum(0)
                analytic_by_symbol[i, im, :, 1] += ser_m.sum(0)

            # Post-run diagnostic: symbol-by-symbol compensated-channel increment persistence
            phase = 2 * math.pi * stage1.nu_hat_hz[:, None] * est.t_all[None, S:]
            g = batch.h_true.reshape(-1, L)[:, S:] * torch.exp(-1j * phase)
            dg = g.diff(dim=1)
            left, right = dg[:, :-1], dg[:, 1:]
            drift_stats[i] += torch.stack([
                dg.abs().square().sum(),
                (left.conj() * right).real.sum(),
                left.abs().square().sum(),
                right.abs().square().sum(),
            ])
        print(f"SNR {snr:5.1f} dB complete", flush=True)

    symbol_energy = sum(b.h_true[:, :, S:].abs().square().sum((0, 1)) for b in batches)
    by_symbol[..., 0] /= symbol_energy
    by_symbol[..., 1] /= num_frames * cfg.num_ut * cfg.num_bits_per_symbol
    by_symbol[..., 2] /= num_frames * cfg.num_ut
    analytic_by_symbol /= num_frames * cfg.num_ut
    power, cross, left_power, right_power = drift_stats.cpu().numpy().T
    return dict(
        snr_db=np.asarray(cfg.snr_db_list),
        models=np.asarray(MODELS),
        errors=errors,
        analytic_frames=analytic_frames,
        channel_energy=energy.cpu().numpy(),
        symbols_per_frame=cfg.num_ut * cfg.num_data_symbols,
        bits_per_symbol=cfg.num_bits_per_symbol,
        mean_q_step=(q_sum / (num_frames * cfg.num_ut)).cpu().numpy(),
        mean_ut_hz2=ut_hz2.mean().item(),
        seed=seed,
        batch_size=batch_size,
        backend=cfg.channel_backend,
        device=device,
        num_pilots=S,
        num_ut=cfg.num_ut,
        symbol_metrics=by_symbol.cpu().numpy(),
        analytic_symbol_metrics=analytic_by_symbol.cpu().numpy(),
        drift_power=power / (num_frames * cfg.num_ut * n_steps),
        drift_lag1=cross / np.sqrt(left_power * right_power).clip(min=1e-30),
    )


def summarize(data: dict) -> list[dict]:
    """Point estimates and pointwise paired frame-bootstrap 95% CIs for (EKF - DD-Kalman)."""
    ids = [list(data["models"]).index(m) for m in MODELS]
    errors = data["errors"][:, ids]
    energy = data["channel_energy"]
    n = len(energy)
    symbols = int(data["symbols_per_frame"]) * n
    bits = symbols * int(data["bits_per_symbol"])
    totals = errors.sum(axis=-2)
    rates = totals / np.array([energy.sum(), bits, symbols])
    has_an = "analytic_frames" in data
    an_rates = data["analytic_frames"][:, ids].mean(axis=-2) if has_an else rates[..., 1:]

    i_dd = MODELS.index("dd_kalman")
    i_ekf = MODELS.index("ekf")
    rng = np.random.default_rng(int(data["seed"]))
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    delta = errors[:, i_ekf] - errors[:, i_dd]
    samples = weights @ delta.transpose(1, 0, 2).reshape(n, -1)
    samples = samples.reshape(len(weights), len(data["snr_db"]), len(METRICS))
    samples[..., 0] /= (weights @ energy)[:, None]
    samples[..., 1:] /= np.array([bits, symbols])
    lo, hi = np.quantile(samples, (0.025, 0.975), axis=0)

    rows = []
    for i, snr in enumerate(data["snr_db"]):
        row = dict(
            snr_db=snr,
            frames=n,
            bits=bits,
            symbols=symbols,
            drift_power=data["drift_power"][i],
            drift_lag1=data["drift_lag1"][i],
            empirical_q_step=float(np.asarray(data["mean_q_step"]).reshape(-1)[i]),
        )
        for k, model in enumerate(MODELS):
            row[f"{model}_bit_errors"] = int(totals[i, k, 1])
            row[f"{model}_symbol_errors"] = int(totals[i, k, 2])
            for m, metric in enumerate(METRICS):
                row[f"{model}_{metric}"] = rates[i, k, m]
            row[f"{model}_ber_analytic"] = float(an_rates[i, k, 0])
            row[f"{model}_ser_analytic"] = float(an_rates[i, k, 1])
        for m, metric in enumerate(METRICS):
            key = f"delta_ekf_vs_dd_{metric}"
            row[key] = rates[i, i_ekf, m] - rates[i, i_dd, m]
            observed = np.any(delta[i, :, m] != 0)
            row[key + "_lo95"] = lo[i, m] if observed else None
            row[key + "_hi95"] = hi[i, m] if observed else None
        rows.append(row)
    return rows


def plot_comparison(data: dict, rows: list[dict], path: Path) -> None:
    """Symbol-by-symbol SNR curves plus per-data-symbol profiles at 5 dB."""
    import matplotlib.pyplot as plt

    snr = data["snr_db"]
    i = int(np.argmin(abs(snr - 5.0)))
    ids = [list(data["models"]).index(m) for m in MODELS]
    profile_nmse = data["symbol_metrics"][i, ids, :, 0]
    if "analytic_symbol_metrics" in data:
        profile_err = data["analytic_symbol_metrics"][i, ids]
    else:
        profile_err = np.clip(data["symbol_metrics"][i, ids, :, 1:], 1e-6, None)
    styles = [
        ("#A65628", "s", "--", "PB-Kalman"),
        ("#0864C5", "o", "-", "DD-Kalman"),
        ("#009E73", "P", ":", "GA-Kalman"),
        ("#D43D0B", "D", "-", "EKF"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8))
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.09, top=0.83, hspace=0.58, wspace=0.28)
    fig.suptitle("Uplink Symbol-by-Symbol Kalman & EKF Tracking Comparison", y=0.98, fontsize=15.5, weight="bold")
    for m, name in enumerate(("Channel NMSE", "Bit error rate", "Symbol error rate")):
        top, bottom = axes[:, m]
        top.set_title(name, fontsize=12, pad=8, weight="bold")
        top.set_yscale("log")
        col_suffix = "nmse" if m == 0 else f"{METRICS[m]}_analytic"
        values = np.array([
            [r[f"{model}_{col_suffix}" if f"{model}_{col_suffix}" in r else f"{model}_{METRICS[m]}"] for r in rows]
            for model in MODELS
        ])
        for k, (color, marker, ls, label) in enumerate(styles):
            y = values[k]
            top.plot(
                snr,
                y,
                color=color,
                marker=marker,
                ls=ls,
                lw=2.1 if model_is_strong(k) else 1.75,
                ms=5.2,
                markerfacecolor="white",
                markeredgewidth=1.5,
                label=label,
            )
            sym_y = profile_nmse[k] if m == 0 else profile_err[k, :, m - 1]
            bottom.semilogy(
                np.arange(1, len(sym_y) + 1),
                sym_y,
                color=color,
                ls=ls,
                lw=1.85,
            )
        top.set_xticks(snr, [f"{s:g}" for s in snr])
        top.set_xlabel("SNR (dB)")
        bottom.set_xlabel("Data symbol index (1 .. 75)")
        bottom.set_xlim(1, profile_nmse.shape[1])
        bottom.set_xticks([1, 15, 30, 45, 60, 75])
        bottom.set_title(f"Per-symbol {name.lower()} at {snr[i]:g} dB", fontsize=11, pad=9, weight="bold")
        for ax in (top, bottom):
            ax.grid(True, which="both", alpha=0.24)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        frameon=False,
        fontsize=10.8,
    )
    fig.text(
        0.5,
        0.468,
        "BER and SER curves evaluate conditional Gaussian expectation across −5..10 dB and symbols 1..75.",
        ha="center",
        fontsize=8.8,
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def model_is_strong(idx: int) -> bool:
    return idx in (1, 3)


def run(mode: str, device: str, backend: str, seed: int) -> None:
    cfg = Paper2Config(channel_backend=backend)
    n, batch_size = (100, 25) if mode == "quick" else (1000, 50)
    out = RESULTS_DIR / f"{mode}_{backend}_seed{seed}" / "with_ekf"
    out.mkdir(parents=True, exist_ok=True)
    data = simulate(cfg, resolve_device(device), n, batch_size, seed)
    np.savez_compressed(out / "paired_frames.npz", **data)
    rows = summarize(data)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot_comparison(data, rows, out / "comparison.png")
    print(f"Saved {len(rows)} paired comparisons in {out}")
