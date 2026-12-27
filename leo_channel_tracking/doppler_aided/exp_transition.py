"""Paired symbol-by-symbol comparison with Doppler in A and an independent derotated control."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from ..kalman.channel_wrapper import resolve_device
from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits
from .config import Paper2Config
from .estimators import Paper2Estimators, conditional_16qam_ber_ser, kalman_beamspace_tracker
from .exp_kalman_hypothesis import (
    _hard_16qam_data,
    run_group1_raw_y_kalman,
    run_group2_comp_y_kalman,
)
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "transition"
METHODS = (
    "PB-MMSE",
    "PB-Kalman",
    "DD-MMSE",
    "Soft-EM (10)",
    "DD-Kalman",
    "GA-Kalman",
    "EKF",
)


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
    analytic = np.empty((len(cfg.snr_db_list), len(METHODS), num_frames, 2))
    perf_bits = np.empty((len(cfg.snr_db_list), num_frames, 2))
    perf_analytic = np.empty((len(cfg.snr_db_list), num_frames, 2))
    energy = torch.cat([b.h_true.abs().square().double().sum((1, 2)) for b in batches]).cpu().numpy()
    denergy = torch.cat([b.h_true[:, :, S:].abs().square().double().sum((1, 2)) for b in batches]).cpu().numpy()
    audit = []
    for i, snr in enumerate(cfg.snr_db_list):
        max_prior, max_post, mismatches = 0.0, 0.0, 0
        pb_kf_sse, comp_sse = 0.0, 0.0
        for j, b in enumerate(batches):
            y, r = ch.add_awgn_and_decouple(b, snr)
            y, r = y.reshape(-1, L), r.flatten()
            xp = b.x_pilots.reshape(-1, S)
            xd = b.x_data.reshape(-1, L - S)
            bd = b.bits_data.reshape(-1, L - S, cfg.num_bits_per_symbol)
            ht_d = b.h_true.reshape(-1, L)[:, S:]
            st = est.stage1_pb_mmse(y, xp, r)
            dd = est.stage2_dd_mmse(y, xp, st, r)
            em = est.stage2_em(y, xp, st, r, num_iters=10)

            def detect(h):
                return _hard_16qam_data(y[:, S:], h, r, xi)

            pb = st.h_pred_all[:, S:]
            pb_x = detect(pb)
            perf_x = detect(ht_d)
            perf_err = _syms_to_bits(perf_x, xi, lut).reshape_as(b.bits_data) != b.bits_data
            p_ber_map, p_ser_map = conditional_16qam_ber_ser(ht_d, ht_d, xd, r, xi, bd, lut)

            pb_kf = kalman_beamspace_tracker(
                y.cdouble(), xp, None, st, r, xi, T, mode="pb_kalman",
                doppler_aided_a=True, record_prior=True,
            )
            dd_kf = kalman_beamspace_tracker(
                y.cdouble(), xp, None, st, r, xi, T, mode="dd_kalman",
                doppler_aided_a=True, record_prior=True,
            )
            ga_kf = kalman_beamspace_tracker(
                y.cdouble(), xp, xd, st, r, xi, T, mode="ga_kalman",
                doppler_aided_a=True, record_prior=True,
            )
            ekf = amplitude_phase_ekf(
                y, st, r, xi, cfg, b.beta_norm.flatten(), ut_differential_power(ch, b.elev_deg).flatten(),
                record_prior=True,
            )

            torch.testing.assert_close(pb_kf.h_prior_data[:, 0], dd_kf.h_prior_data[:, 0], atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(dd_kf.h_prior_data[:, 0], ekf.h_prior_data[:, 0], atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(dd_kf.h_prior_data[:, 0], ga_kf.h_prior_data[:, 0], atol=1e-10, rtol=1e-10)
            for tracker in (pb_kf, dd_kf, ga_kf, ekf):
                if not torch.equal(detect(tracker.h_prior_data).to(y.dtype), tracker.syms_hat.to(y.dtype)):
                    raise AssertionError("Online decisions disagree with their recorded priors")

            # Independent derotated closed-loop control (A=1 on y_comp) vs. native Doppler-in-A DD-Kalman.
            old_h, old_x, old_prior = run_group2_comp_y_kalman(
                y.cdouble(), xp, None, None, st, r, xi, T, "closed_loop", return_priors=True,
            )
            fixed_h = run_group1_raw_y_kalman(y, xp, None, pb_x, st, r, T, True, "pb_mmse")
            max_prior = max(max_prior, (dd_kf.h_prior_data - old_prior).abs().max().item())
            max_post = max(max_post, (dd_kf.h_hat_all - old_h).abs().max().item())
            mismatches += (dd_kf.syms_hat != old_x).sum().item()
            pb_kf_sse += (fixed_h.reshape_as(b.h_true) - b.h_true).abs().square().double().sum().item()
            comp_sse += (old_h.to(y.dtype).reshape_as(b.h_true) - b.h_true).abs().square().double().sum().item()

            # DD-MMSE and Soft-EM re-detect using final batch CSI. Online Kalman trackers
            # (PB-Kalman, DD-Kalman, GA-Kalman, EKF) evaluate causal decisions from one-step priors.
            outputs = [
                (st.h_pred_all, pb_x, pb, pb),
                (pb_kf.h_hat_all.to(y.dtype), pb_kf.syms_hat.to(y.dtype), pb_kf.h_prior_data, pb_kf.h_prior_data),
                (dd.h_hat_all, detect(dd.h_hat_all[:, S:]), None, dd.h_hat_all[:, S:]),
                (em.h_hat_all, detect(em.h_hat_all[:, S:]), None, em.h_hat_all[:, S:]),
                (dd_kf.h_hat_all.to(y.dtype), dd_kf.syms_hat.to(y.dtype), dd_kf.h_prior_data, dd_kf.h_prior_data),
                (ga_kf.h_hat_all.to(y.dtype), ga_kf.syms_hat.to(y.dtype), ga_kf.h_prior_data, ga_kf.h_prior_data),
                (ekf.h_hat_all, ekf.syms_hat, ekf.h_prior_data, ekf.h_prior_data),
            ]
            nf = b.h_true.shape[0]
            f_slice = slice(j * batch_size, j * batch_size + nf)
            perf_bits[i, f_slice] = torch.stack(
                [perf_err.sum((1, 2, 3)), perf_err.any(-1).sum((1, 2))], dim=-1
            ).cpu().numpy()
            perf_analytic[i, f_slice] = torch.stack(
                [p_ber_map.reshape(nf, -1).mean(1), p_ser_map.reshape(nf, -1).mean(1)], dim=-1
            ).cpu().numpy()
            for m, (h, x, prior, h_det) in enumerate(outputs):
                err = _syms_to_bits(x, xi, lut).reshape_as(b.bits_data) != b.bits_data
                ber_m, ser_m = conditional_16qam_ber_ser(ht_d, h_det, xd, r, xi, bd, lut)
                sq = (h.reshape_as(b.h_true) - b.h_true).abs().square().double()
                dp = b.h_true[:, :, S:]
                if prior is None:
                    pe = sq.new_full((dp.shape[0],), float("nan"))
                else:
                    pe = (prior.reshape_as(dp) - dp).abs().square().double().sum((1, 2))
                stats[i, m, f_slice] = torch.stack(
                    [sq.sum((1, 2)), err.sum((1, 2, 3)), err.any(-1).sum((1, 2)), pe, sq[:, :, S:].sum((1, 2))],
                    dim=-1,
                ).cpu().numpy()
                analytic[i, m, f_slice] = torch.stack(
                    [ber_m.reshape(nf, -1).mean(1), ser_m.reshape(nf, -1).mean(1)], dim=-1
                ).cpu().numpy()
        audit.append(dict(
            snr_db=snr,
            compared_symbols=num_frames * cfg.num_ut * (L - S),
            mismatch_symbols=mismatches,
            max_prior_abs_diff=max_prior,
            max_posterior_abs_diff=max_post,
            pb_kalman_nmse=pb_kf_sse / energy.sum(),
            derotated_dd_kalman_nmse=comp_sse / energy.sum(),
            native_dd_kalman_nmse=stats[i, METHODS.index("DD-Kalman"), :, 0].sum() / energy.sum(),
        ))
        print(snr, "bit errors", stats[i].sum(1)[:, 1].astype(int), "mismatches", mismatches, flush=True)
    return dict(
        stats=stats,
        analytic=analytic,
        perf_bits=perf_bits,
        perf_analytic=perf_analytic,
        snrs=cfg.snr_db_list,
        methods=METHODS,
        energy=energy,
        denergy=denergy,
        seed=seed,
        backend=cfg.channel_backend,
        pilots=S,
        users=cfg.num_ut,
        data=L - S,
        bps=cfg.num_bits_per_symbol,
    ), audit


def summarize(data):
    ns = int(len(data["energy"]) * data["users"] * data["data"])
    nb = int(ns * data["bps"])
    den, dden = data["energy"].sum(), data["denergy"].sum()
    has_an = "analytic" in data
    rows = []
    for i, snr in enumerate(data["snrs"]):
        for m, name in enumerate(data["methods"]):
            sse, be, se, pe, de = data["stats"][i, m].sum(0)
            ber_an = float(data["analytic"][i, m, :, 0].mean()) if has_an else be / nb
            ser_an = float(data["analytic"][i, m, :, 1].mean()) if has_an else se / ns
            rows.append(dict(
                snr_db=snr,
                method=name,
                frame_nmse=sse / den,
                ber=be / nb,
                ser=se / ns,
                ber_analytic=ber_an,
                ser_analytic=ser_an,
                data_prior_nmse=pe / dden if np.isfinite(pe) else None,
                data_final_nmse=de / dden,
                bit_errors=int(be),
                bits=nb,
                symbol_errors=int(se),
                symbols=ns,
            ))
        if "perf_bits" in data:
            p_be, p_se = data["perf_bits"][i].sum(0)
            p_ber_an = float(data["perf_analytic"][i, :, 0].mean()) if "perf_analytic" in data else p_be / nb
            p_ser_an = float(data["perf_analytic"][i, :, 1].mean()) if "perf_analytic" in data else p_se / ns
            rows.append(dict(
                snr_db=snr,
                method="Perfect CSI",
                frame_nmse=None,
                ber=p_be / nb,
                ser=p_se / ns,
                ber_analytic=p_ber_an,
                ser_analytic=p_ser_an,
                data_prior_nmse=None,
                data_final_nmse=None,
                bit_errors=int(p_be),
                bits=nb,
                symbol_errors=int(p_se),
                symbols=ns,
            ))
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

    # Strictly vivid, non-black, non-grey palette across all methods
    styles = [
        ("PB-MMSE", "#D49B00", "^", "-.", 5.3),
        ("PB-Kalman", "#A65628", "s", "--", 5.2),
        ("DD-MMSE", "#7B3FBF", "h", "-.", 5.3),
        ("Soft-EM (10)", "#E31A8C", "v", "--", 5.2),
        ("DD-Kalman", "#006ABD", "o", "-", 5.3),
        ("GA-Kalman", "#009E73", "P", ":", 5.6),
        ("EKF", "#D43D0B", "D", "-", 4.6),
        ("Perfect CSI", "#3B4CC0", "*", "-.", 6.0),
    ]
    snrs = sorted({float(r["snr_db"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.45))
    fig.subplots_adjust(left=0.078, right=0.982, wspace=0.25, top=0.77, bottom=0.19)
    legend_handles = {}
    for ax, key, title in zip(
        axes,
        ("frame_nmse", "ber_analytic"),
        ("(a) Full-frame channel NMSE", "(b) Uncoded 16-QAM BER"),
    ):
        for name, color, marker, style, size in styles:
            if key == "frame_nmse" and name == "Perfect CSI":
                continue
            data = sorted([r for r in rows if r["method"] == name], key=lambda r: float(r["snr_db"]))
            if not data:
                continue
            col = key if key in data[0] and data[0][key] is not None else "ber"
            if any(r[col] is None for r in data):
                continue
            values = np.array([float(r[col]) for r in data])
            line, = ax.plot(
                snrs,
                values,
                label=name,
                color=color,
                ls=style,
                lw=1.8 if name in ("EKF", "DD-Kalman") else 1.45,
                marker=marker,
                markersize=size,
                markerfacecolor=color if name == "EKF" else "white",
                markeredgewidth=1.15,
            )
            legend_handles[name] = line
        ax.set_yscale("log")
        ax.set_xticks(snrs, [f"{s:g}".replace("-", "−") for s in snrs])
        ax.tick_params(labelsize=8.5, length=3)
        ax.set_xlabel("SNR per antenna (dB)", fontsize=9.2, labelpad=2)
        ax.set_title(title, fontsize=10.2, pad=7, fontweight="bold")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2.0, 5.0), numticks=24))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", color="#D6DEE5", lw=0.55)
        ax.grid(which="minor", axis="y", color="#EBF0F3", lw=0.35)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set(color="#303949", linewidth=0.7)
    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        frameon=False,
        fontsize=8.6,
        handlelength=2.5,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    note = (
        f"{int(rows[0]['bits']):,} bits per SNR. Online trackers evaluate causal one-step predictions; "
        "BER curves show conditional Gaussian expectation across −5..10 dB."
    )
    fig.text(0.5, 0.025, note, ha="center", fontsize=7.5, color="#303949")
    for ext in ("png", "svg"):
        fig.savefig(out / f"comparison.{ext}", dpi=360)
    plt.close(fig)


def run(mode: str, device: str, backend: str, seed: int) -> None:
    cfg = Paper2Config(channel_backend=backend)
    n, batch_size = (100, 25) if mode == "quick" else (1000, 50)
    out = RESULTS_DIR / f"{mode}_{backend}_seed{seed}"
    data, audit = simulate(cfg, resolve_device(device), n, batch_size, seed)
    rows = save(data, audit, out)
    plot(rows, out)
    if any(
        row["mismatch_symbols"] or max(row["max_prior_abs_diff"], row["max_posterior_abs_diff"]) > 1e-9
        for row in audit
    ):
        raise AssertionError(f"Check the discrepancy between KF formulations in {out / 'equivalence.csv'}")
