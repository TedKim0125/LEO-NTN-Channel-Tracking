"""Paired comparison of empirical BB-Kalman and amplitude/phase EKF at B=3."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch

from ..kalman.channel_wrapper import resolve_device
from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits
from .config import Paper2Config
from .estimators import Paper2Estimators, kalman_beamspace_tracker, legacy_q_step
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "process_noise"
MAIN_B = 3
BLOCKS = (MAIN_B,)
MODELS = ("empirical", "ekf")
METRICS = ("nmse", "ber", "ser")


@torch.no_grad()
def simulate(cfg: Paper2Config, device: str, num_frames: int, batch_size: int, seed: int) -> dict:
    """Keep paired per-frame sufficient statistics, including all UTs in a frame."""
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    est = Paper2Estimators(S, L, T, ch.xi_16qam, device=device)
    lut = _build_16qam_bit_lut(ch)
    batches = [ch.sample_batch(min(batch_size, num_frames - i)) for i in range(0, num_frames, batch_size)]
    # Axis order: SNR, block length, model, frame, metric.
    errors = np.empty((len(cfg.snr_db_list), len(BLOCKS), len(MODELS), num_frames, 3))
    energy = torch.cat([b.h_true.abs().square().sum((1, 2), dtype=torch.float64) for b in batches])
    q_sum = torch.zeros((len(cfg.snr_db_list), 1), dtype=torch.float64, device=device)
    by_symbol = torch.zeros((len(cfg.snr_db_list), len(MODELS), L - S, 3), dtype=torch.float64, device=device)
    drift_stats = torch.zeros((len(cfg.snr_db_list), 4), dtype=torch.float64, device=device)
    centers = slice(S + MAIN_B // 2, L, MAIN_B)
    n_steps = len(range(centers.start, L, MAIN_B)) - 1
    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(num_frames, cfg.num_ut)

    for i, snr in enumerate(cfg.snr_db_list):
        for j, batch in enumerate(batches):
            # Generate noise and solve the pilot LS problem only once for both models.
            y, s2 = ch.add_awgn_and_decouple(batch, snr)
            n = y.shape[0]
            frames = slice(j * batch_size, j * batch_size + n)
            y, s2 = y.reshape(-1, L), s2.flatten()
            xp = batch.x_pilots.reshape(-1, S)
            stage1 = est.stage1_pb_mmse(y, xp, s2)
            beta, power = batch.beta_norm.flatten(), ut_hz2[frames].flatten()
            q_sum[i, 0] += legacy_q_step(s2, S, T).sum()

            kalman = kalman_beamspace_tracker(
                y, xp, None, stage1, s2, ch.xi_16qam, T, block_size=MAIN_B,
                mode="dd_kalman", doppler_aided_a=True,
            )
            ekf = amplitude_phase_ekf(y, stage1, s2, ch.xi_16qam, cfg, beta, power, block_size=MAIN_B)
            for im, result in enumerate((kalman, ekf)):
                # Only scoring sees the true full-frame channel and payload bits.
                h_err = result.h_hat_all.reshape_as(batch.h_true) - batch.h_true
                bits = _syms_to_bits(result.syms_hat, ch.xi_16qam, lut)
                bit_err = bits.reshape_as(batch.bits_data) != batch.bits_data
                errors[i, 0, im, frames] = torch.stack([
                    h_err.abs().square().sum((1, 2), dtype=torch.float64),
                    bit_err.sum((1, 2, 3)), bit_err.any(dim=-1).sum((1, 2)),
                ], dim=-1).cpu().numpy()
                by_symbol[i, im, :, 0] += h_err[:, :, S:].abs().square().sum((0, 1))
                by_symbol[i, im, :, 1] += bit_err.sum((0, 1, 3))
                by_symbol[i, im, :, 2] += bit_err.any(dim=-1).sum((0, 1))

            # Post-run diagnostic only: measure the energy and persistence of the
            # actual compensated-channel increments between successive B=3 centers.
            phase = 2 * math.pi * stage1.nu_hat_hz[:, None] * est.t_all[None, centers]
            g = batch.h_true.reshape(-1, L)[:, centers] * torch.exp(-1j * phase)
            dg = g.diff(dim=1)
            left, right = dg[:, :-1], dg[:, 1:]
            drift_stats[i] += torch.stack([
                dg.abs().square().sum(), (left.conj() * right).real.sum(),
                left.abs().square().sum(), right.abs().square().sum(),
            ])
        print(f"SNR {snr:5.1f} dB complete", flush=True)

    symbol_energy = sum(b.h_true[:, :, S:].abs().square().sum((0, 1)) for b in batches)
    by_symbol[..., 0] /= symbol_energy
    by_symbol[..., 1] /= num_frames * cfg.num_ut * cfg.num_bits_per_symbol
    by_symbol[..., 2] /= num_frames * cfg.num_ut
    power, cross, left_power, right_power = drift_stats.cpu().numpy().T
    return dict(
        snr_db=np.asarray(cfg.snr_db_list), blocks=np.asarray(BLOCKS), models=np.asarray(MODELS),
        errors=errors, channel_energy=energy.cpu().numpy(), symbols_per_frame=cfg.num_ut * cfg.num_data_symbols,
        bits_per_symbol=cfg.num_bits_per_symbol, mean_q_step=q_sum.cpu().numpy() / (num_frames * cfg.num_ut),
        mean_ut_hz2=ut_hz2.mean().item(), seed=seed, batch_size=batch_size, backend=cfg.channel_backend,
        device=device, num_pilots=S, num_ut=cfg.num_ut,
        main_b=MAIN_B, symbol_metrics=by_symbol.cpu().numpy(),
        drift_power=power / (num_frames * cfg.num_ut * n_steps),
        drift_lag1=cross / np.sqrt(left_power * right_power).clip(min=1e-30),
    )


def summarize(data: dict) -> list[dict]:
    """Point estimates and pointwise paired frame-bootstrap intervals for new minus old."""
    # Index by labels so an older archive cannot silently swap the EKF
    # with another model or report a different block size.
    ib = list(data["blocks"]).index(MAIN_B)
    ids = [list(data["models"]).index(m) for m in MODELS]
    errors = data["errors"][:, ib][:, ids]
    energy = data["channel_energy"]
    n = len(energy)
    symbols = int(data["symbols_per_frame"]) * n
    bits = symbols * int(data["bits_per_symbol"])
    totals = errors.sum(axis=-2)
    rates = totals / np.array([energy.sum(), bits, symbols])

    rng = np.random.default_rng(int(data["seed"]))
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    delta = errors[:, 1] - errors[:, 0]
    samples = weights @ delta.transpose(1, 0, 2).reshape(n, -1)
    samples = samples.reshape(len(weights), len(data["snr_db"]), len(METRICS))
    samples[..., 0] /= (weights @ energy)[:, None]
    samples[..., 1:] /= np.array([bits, symbols])
    lo, hi = np.quantile(samples, (0.025, 0.975), axis=0)

    rows = []
    for i, snr in enumerate(data["snr_db"]):
        row = dict(snr_db=snr, block_size=MAIN_B, frames=n, bits=bits, symbols=symbols,
                   drift_power=data["drift_power"][i], drift_lag1=data["drift_lag1"][i],
                   empirical_q_step=data["mean_q_step"][i, 0])
        for k, model in enumerate(MODELS):
            row[f"{model}_bit_errors"] = int(totals[i, k, 1])
            row[f"{model}_symbol_errors"] = int(totals[i, k, 2])
            for m, metric in enumerate(METRICS):
                row[f"{model}_{metric}"] = rates[i, k, m]
        for m, metric in enumerate(METRICS):
            key = f"delta_ekf_{metric}"
            row[key] = rates[i, 1, m] - rates[i, 0, m]
            observed = np.any(delta[i, :, m] != 0)
            row[key + "_lo95"] = lo[i, m] if observed else None
            row[key + "_hi95"] = hi[i, m] if observed else None
        rows.append(row)
    return rows


def plot_comparison(data: dict, rows: list[dict], path: Path) -> None:
    """B=3 aggregate curves plus data-symbol profiles at the nearest SNR to 5 dB."""
    import matplotlib.pyplot as plt

    main = [r for r in rows if r["block_size"] == MAIN_B]
    snr = data["snr_db"]
    i = np.argmin(abs(snr - 5))
    profile = data["symbol_metrics"][i, [list(data["models"]).index(m) for m in MODELS]]
    styles = [
        ("#0864C5", "o", "BB-Kalman"),
        ("#008568", "D", "Amplitude/phase EKF"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    fig.subplots_adjust(left=.075, right=.98, bottom=.09, top=.83, hspace=.68, wspace=.28)
    fig.suptitle(f"Uplink channel tracking  ·  BB-Kalman and EKF  ·  B = {MAIN_B}", y=.98, fontsize=16, weight="bold")
    has_zero = False
    for m, name in enumerate(("Channel NMSE", "Bit error rate", "Symbol error rate")):
        top, bottom = axes[:, m]
        top.set_title(name, fontsize=12, pad=8, weight="bold")
        top.set_yscale("log")
        values = np.array([[r[f"{model}_{METRICS[m]}"] for r in main] for model in MODELS])
        for k, (color, marker, label) in enumerate(styles):
            y = values[k]
            top.plot(snr, np.where(y > 0, y, np.nan), color=color, marker=marker, lw=2,
                     markerfacecolor="white", markeredgewidth=1.6, label=label)
            if m and (y == 0).any():
                has_zero = True
                floor = 0.5 / main[0]["bits" if m == 1 else "symbols"]
                # Separate coincident zeros without assigning them a nonzero rate.
                rank = np.sum(values[:k] == 0, axis=0)
                height = floor * 0.27**rank
                top.scatter(snr[y == 0], height[y == 0], color=color, marker="v", s=50, zorder=4)
            bottom.plot(np.arange(1, profile.shape[1] + 1), profile[k, :, m], color=color, lw=1.8)
        top.set_xticks(snr, [f"{s:g}" for s in snr])
        top.set_xlabel("SNR (dB)")
        bottom.set_xlabel("Data symbol index")
        bottom.set_xlim(1, profile.shape[1])
        bottom.set_xticks([1, 15, 30, 45, 60, 75])
        bottom.set_ylim(bottom=0)
        bottom.set_title(f"{name} at {snr[i]:g} dB", fontsize=11, pad=9, weight="bold")
        for ax in (top, bottom):
            ax.grid(alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .948), frameon=False, fontsize=11)
    if has_zero:
        fig.text(.5, .465, "Downward triangles indicate zero observed errors. Their heights are for display only.",
                 ha="center", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
