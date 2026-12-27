"""Paired B=1 experiment with Doppler in A and an independent derotated control."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from ..kalman.channel_wrapper import resolve_device
from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits
from .config import Paper2Config
from .estimators import Paper2Estimators, kalman_beamspace_tracker
from .exp_kalman_hypothesis import (
    _hard_16qam_data, run_group1_raw_y_sb_kalman, run_group2_comp_y_bb_kalman,
)
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "transition"
METHODS = ("PB-MMSE", "DD-MMSE", "Soft-EM (10)", "Doppler DD-KF", "Proposed EKF")


@torch.no_grad()
def simulate(cfg: Paper2Config, device: str, num_frames: int, batch_size: int, seed: int):
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    xi = ch.xi_16qam
    est = Paper2Estimators(S, L, T, xi, device=device)
    lut = _build_16qam_bit_lut(ch)
    batches = [ch.sample_batch(min(batch_size, num_frames - i)) for i in range(0, num_frames, batch_size)]
    # Shape: SNR, method, frame, metric (CSI SSE, bit errors, symbol errors,
    # prior SSE on data, final CSI SSE on data). A frame includes all users.
    stats = np.empty((len(cfg.snr_db_list), len(METHODS), num_frames, 5))
    energy = torch.cat([b.h_true.abs().square().double().sum((1, 2)) for b in batches]).cpu().numpy()
    denergy = torch.cat([b.h_true[:, :, S:].abs().square().double().sum((1, 2)) for b in batches]).cpu().numpy()
    audit = []
    for i, snr in enumerate(cfg.snr_db_list):
        max_prior, max_post, mismatches = 0., 0., 0
        fixed_sse, comp_sse = 0., 0.
        for j, b in enumerate(batches):
            y, r = ch.add_awgn_and_decouple(b, snr)
            y, r = y.reshape(-1, L), r.flatten()
            xp = b.x_pilots.reshape(-1, S)
            st = est.stage1_pb_mmse(y, xp, r)
            dd = est.stage2_dd_mmse(y, xp, st, r)
            em = est.stage2_em(y, xp, st, r, num_iters=10)

            def detect(h):
                return _hard_16qam_data(y[:, S:], h, r, xi)

            pb = st.h_pred_all[:, S:]
            pb_x = detect(pb)
            # Retain complex128 outputs in the audit, before casting to the channel dtype.
            kf = kalman_beamspace_tracker(
                y.cdouble(), xp, None, st, r, xi, T, block_size=1, mode="dd_kalman",
                doppler_aided_a=True, record_prior=True,
            )
            ekf = amplitude_phase_ekf(
                y, st, r, xi, cfg, b.beta_norm.flatten(), ut_differential_power(ch, b.elev_deg).flatten(),
                block_size=1, record_prior=True,
            )
            hk, he = kf.h_prior_data, ekf.h_prior_data
            torch.testing.assert_close(hk[:, 0], he[:, 0], atol=1e-10, rtol=1e-10)
            for tracker in (kf, ekf):
                if not torch.equal(detect(tracker.h_prior_data).to(y.dtype), tracker.syms_hat.to(y.dtype)):
                    raise AssertionError("Online decisions disagree with their recorded priors")

            # Original Exp-2C-CL and Exp-1B-PB. Neither receives transmitted data.
            old_h, old_x, old_prior = run_group2_comp_y_bb_kalman(
                y.cdouble(), xp, None, None, st, r, xi, T, 1, "closed_loop", return_priors=True,
            )
            fixed_h = run_group1_raw_y_sb_kalman(y, xp, None, pb_x, st, r, T, True, "pb_mmse")
            max_prior = max(max_prior, (hk - old_prior).abs().max().item())
            max_post = max(max_post, (kf.h_hat_all - old_h).abs().max().item())
            mismatches += (kf.syms_hat != old_x).sum().item()
            fixed_sse += (fixed_h.reshape_as(b.h_true) - b.h_true).abs().square().double().sum().item()
            comp_sse += (old_h.to(y.dtype).reshape_as(b.h_true) - b.h_true).abs().square().double().sum().item()

            # DD-MMSE and EM re-detect using the final batch CSI. KF and EKF
            # keep the online decisions used for feedback, before the update.
            outputs = [(st.h_pred_all, pb_x, pb),
                       (dd.h_hat_all, detect(dd.h_hat_all[:, S:]), None),
                       (em.h_hat_all, detect(em.h_hat_all[:, S:]), None),
                       (kf.h_hat_all.to(y.dtype), kf.syms_hat, hk), (ekf.h_hat_all, ekf.syms_hat, he)]
            for m, (h, x, prior) in enumerate(outputs):
                err = _syms_to_bits(x, xi, lut).reshape_as(b.bits_data) != b.bits_data
                sq = (h.reshape_as(b.h_true) - b.h_true).abs().square().double()
                dp = b.h_true[:, :, S:]
                if prior is None:
                    pe = sq.new_full((dp.shape[0],), float("nan"))
                else:
                    pe = (prior.reshape_as(dp) - dp).abs().square().double().sum((1, 2))
                stats[i, m, j * batch_size:j * batch_size + dp.shape[0]] = torch.stack(
                    [sq.sum((1, 2)), err.sum((1, 2, 3)), err.any(-1).sum((1, 2)), pe, sq[:, :, S:].sum((1, 2))],
                    dim=-1,
                ).cpu().numpy()
        audit.append(dict(snr_db=snr, compared_symbols=num_frames * cfg.num_ut * (L - S),
                          mismatch_symbols=mismatches, max_prior_abs_diff=max_prior, max_posterior_abs_diff=max_post,
                          exp1b_pb_nmse=fixed_sse / energy.sum(), exp2c_cl_nmse=comp_sse / energy.sum(),
                          exp1b_cl_nmse=stats[i, 3, :, 0].sum() / energy.sum()))
        print(snr, "bit errors", stats[i].sum(1)[:, 1].astype(int), "mismatches", mismatches, flush=True)
    return dict(stats=stats, snrs=cfg.snr_db_list, methods=METHODS, energy=energy, denergy=denergy,
                seed=seed, backend=cfg.channel_backend, pilots=S, users=cfg.num_ut, data=L-S, bps=cfg.num_bits_per_symbol), audit


def summarize(data):
    ns = int(len(data["energy"]) * data["users"] * data["data"])
    nb = int(ns * data["bps"])
    den, dden = data["energy"].sum(), data["denergy"].sum()
    rows = []
    for i, snr in enumerate(data["snrs"]):
        for m, name in enumerate(data["methods"]):
            sse, be, se, pe, de = data["stats"][i, m].sum(0)
            rows.append(dict(snr_db=snr, method=name, frame_nmse=sse/den, ber=be/nb, ser=se/ns,
                             data_prior_nmse=pe/dden if np.isfinite(pe) else None, data_final_nmse=de/dden,
                             bit_errors=int(be), bits=nb, symbol_errors=int(se), symbols=ns))
    return rows


def save(data, audit, out):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "frames.npz", **data)
    rows = summarize(data)
    for filename, table in (("comparison.csv", rows), ("equivalence.csv", audit)):
        with (out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print(f"Saved {len(rows)} results and {len(audit)} equivalence checks in {out}")
    return rows


def plot(rows, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    styles = [
        ("#545E6B", "s", (0, (1.4, 1.6)), 5.8),
        ("#00815E", "^", (0, (5, 1.6, 1.3, 1.6)), 5.2),
        ("#8943AE", "v", (0, (5.5, 2)), 4.9),
        ("#006ABD", "o", (0, (3, 1.35)), 5.25),
        ("#D43D0B", "D", "-", 3.95),
    ]
    snrs = sorted({float(r["snr_db"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.52))
    fig.subplots_adjust(left=.078, right=.979, wspace=.265, top=.813, bottom=.22)
    for ax, key, title in zip(axes, ("frame_nmse", "ber"), ("(a) Full-frame channel NMSE", "(b) Uncoded 16-QAM BER")):
        for name, (color, marker, style, size) in zip(METHODS, styles):
            data = sorted([r for r in rows if r["method"] == name], key=lambda r: float(r["snr_db"]))
            values = np.array([float(r[key]) for r in data])
            ax.plot(snrs, np.where(values > 0, values, np.nan), label=name, color=color,
                    ls=style, lw=1.55 if marker == "D" else 1.24, marker=marker, markersize=size,
                    markerfacecolor=color if marker == "D" else "white", markeredgewidth=1.06)
        ax.set_yscale("log")
        ax.set_xticks(snrs, [f"{s:g}".replace("-", "−") for s in snrs])
        ax.tick_params(labelsize=8, length=3)
        ax.set_xlabel("SNR per antenna (dB)", fontsize=9, labelpad=2)
        ax.set_title(title, fontsize=9.6, pad=6)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2., 5.), numticks=24))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", color="#D6DEE5", lw=.5)
        ax.grid(which="minor", axis="y", color="#EBF0F3", lw=.35)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set(color="#303949", linewidth=.65)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1),
               ncol=5, frameon=False, fontsize=8.4, handlelength=2.4, handletextpad=.5, columnspacing=1.12)
    note = f"{int(rows[0]['bits']):,} bits per SNR. KF and EKF use one-step predictions."
    if any(int(r["bit_errors"]) == 0 for r in rows):
        note += " Points with zero observed errors are omitted on the log scale."
    fig.text(.5, .031, note, ha="center", fontsize=7.55, color="#303949")
    for ext in ("png", "svg"):
        fig.savefig(out / f"comparison.{ext}", dpi=400)
    plt.close(fig)


def run(mode: str, device: str, backend: str, seed: int) -> None:
    cfg = Paper2Config(channel_backend=backend)
    n, batch_size = (100, 25) if mode == "quick" else (1000, 50)
    out = RESULTS_DIR / f"{mode}_{backend}_seed{seed}"
    data, audit = simulate(cfg, resolve_device(device), n, batch_size, seed)
    rows = save(data, audit, out)
    plot(rows, out)
    if any(row["mismatch_symbols"] or max(row["max_prior_abs_diff"], row["max_posterior_abs_diff"]) > 1e-9
           for row in audit):
        raise AssertionError(f"Check the discrepancy between KF formulations in {out / 'equivalence.csv'}")
