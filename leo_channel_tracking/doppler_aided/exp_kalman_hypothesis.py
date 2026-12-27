"""Controlled Ablation & Symbol-by-Symbol Uplink Tracking Benchmark.

Evaluates on the Uplink mMIMO-OFDM LEO channel (OpenNTN 3GPP TR 38.811 NTN-CDL-C + Sionna 2,
2 GHz, 600 km, 16x16 UPA, K=10 UTs, 16-QAM, S=15 ZC pilots + 75 data symbols):

1. Group 1 Ablation (State Transition Matrix A without vs. with Doppler):
   Isolates the effect of embedding the pilot-estimated Doppler rotation A = exp(j 2*pi*nu_hat_PB*T_sd)
   into the symbol-by-symbol Kalman transition vs. uncompensated A = I (`Exp-1A` literature control).

2. Group 2 Equivalence & Symbol-Feedback Mechanism:
   Verifies exact unitary equivalence between native Doppler-in-A tracking and derotated-observation
   tracking (A = 1 on y_comp), and contrasts open-loop symbol feedback (`PB-Kalman`) against
   symbol-by-symbol closed-loop feedback (`DD-Kalman`), genie-aided feedback (`GA-Kalman`), and
   4D amplitude/phase `EKF` across SNR and per-symbol frame positions (s = 1..90).

3. Unified Symbol-by-Symbol Benchmark:
   Compares `PB-MMSE`, `PB-Kalman`, `DD-MMSE`, `Soft-EM (1, 3, 5, 10 iters)`, `DD-Kalman`,
   `GA-Kalman`, and `EKF` across Channel NMSE, Uncoded 16-QAM BER, SER, and per-frame runtime.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits
from ..kalman.tracker import kalman_step
from .config import Paper2Config
from .estimators import (
    Paper2Estimators,
    Stage1Result,
    compute_nmse,
    conditional_16qam_ber_ser,
    kalman_beamspace_tracker,
)
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "kalman_hypothesis"


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return req


def _per_symbol_nmse(h_true: torch.Tensor, h_hat: torch.Tensor) -> np.ndarray:
    num = (h_true - h_hat).abs().square().sum(dim=0)
    den = h_true.abs().square().sum(dim=0).clamp_min(1e-18)
    return (num / den).detach().cpu().numpy()


def _detect_pb_mmse_symbols(
    y_tilde: torch.Tensor,
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    constellation: torch.Tensor,
    num_pilots: int,
) -> torch.Tensor:
    """Open-loop 16-QAM symbol detection on data window using Stage-1 PB-MMSE predicted CSI."""
    cdtype = torch.complex128
    y_d = y_tilde[:, num_pilots:].to(cdtype)
    h_pred_d = stage1.h_pred_all[:, num_pilots:].to(cdtype)
    sig2 = sigma_n2.to(torch.float64)[:, None]
    xi = constellation.to(device=y_tilde.device, dtype=cdtype)
    x_eq = (h_pred_d.conj() / (h_pred_d.abs().square() + sig2)) * y_d
    idx = (x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)
    return xi[idx]  # [N, S_d]


def _analytical_step_q_base(sigma_n2: torch.Tensor, num_pilots: int, T_sd: float) -> torch.Tensor:
    """Analytical non-oracle residual phase-drift variance per symbol from Phase-Time LS CRLB + UT mobility."""
    sig2 = sigma_n2.to(torch.float64)
    var_omega_crlb = (12.0 * sig2 / float(num_pilots * max(num_pilots * num_pilots - 1, 1))).clamp_min(1e-10)
    var_omega_ut = (2.0 * math.pi * 50.0 * T_sd) ** 2
    return 2.5 * (var_omega_crlb + var_omega_ut)


def run_group1_raw_y_kalman(
    y_tilde: torch.Tensor,
    x_pilots: torch.Tensor,
    x_data_true: torch.Tensor | None,
    x_data_pb: torch.Tensor,
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    T_sd: float,
    include_doppler_in_A: bool,
    symbol_mode: str,
    uncomp_q_val: float = 2.0,
) -> torch.Tensor:
    """Group 1: Uncompensated observation y_tilde, symbol-by-symbol Kalman recursion."""
    if symbol_mode not in ("pb_mmse", "perfect"):
        raise ValueError(f"Unsupported symbol_mode: {symbol_mode!r}")

    cdtype = torch.complex128
    device = y_tilde.device
    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]

    y64 = y_tilde.to(cdtype)
    xp = x_pilots.to(cdtype)
    if symbol_mode == "perfect" and x_data_true is None:
        raise ValueError("perfect mode requires transmitted symbols")
    xd_use = x_data_true.to(cdtype) if symbol_mode == "perfect" else x_data_pb.to(cdtype)
    sig2 = sigma_n2.to(torch.float64)
    R_1 = sig2.to(cdtype).view(N, 1, 1)

    if not include_doppler_in_A:
        A_eye = torch.ones((N, 1, 1), device=device, dtype=cdtype)
        Q_const = torch.full((N, 1, 1), uncomp_q_val, device=device, dtype=cdtype)
        h_hat_T = stage1.h_pilot_mmse[:, :1].to(cdtype).unsqueeze(-1)
        P_curr = (sig2 / (1.0 + sig2)).to(cdtype).view(N, 1, 1)
        chunks = []
        for s in range(S_tot):
            Q_use = torch.zeros_like(Q_const) if s == 0 else Q_const
            x_s = xp[:, s : s + 1] if s < S else xd_use[:, s - S : s - S + 1]
            h_hat_T, P_curr, _, _, _ = kalman_step(
                h_hat_T, P_curr, y64[:, s : s + 1].unsqueeze(-1), x_s.unsqueeze(-1), A_eye, Q_use, R_1
            )
            chunks.append(h_hat_T.squeeze(-1))
        return torch.cat(chunks, dim=1).to(y_tilde.dtype)

    nu_pb = stage1.nu_hat_hz.to(torch.float64)
    A_rot = torch.exp(1j * 2.0 * math.pi * nu_pb * T_sd).view(N, 1, 1)
    q_base = _analytical_step_q_base(sigma_n2, S, T_sd)

    h_hat_T = (
        stage1.alpha_hat.to(cdtype) * torch.exp(1j * 2.0 * math.pi * nu_pb * float(S) * T_sd)
    ).view(N, 1, 1)
    P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)

    chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
    for s in range(S, S_tot):
        eff_step = (0.5 * S + 0.5) if s == S else 1.0
        Q_use = (q_base * (eff_step ** 2)).clamp_min(1e-6).to(cdtype).view(N, 1, 1)
        x_s = xd_use[:, s - S : s - S + 1]
        h_hat_T, P_curr, _, _, _ = kalman_step(
            h_hat_T, P_curr, y64[:, s : s + 1].unsqueeze(-1), x_s.unsqueeze(-1), A_rot, Q_use, R_1
        )
        chunks.append(h_hat_T.squeeze(-1))
    return torch.cat(chunks, dim=1).to(y_tilde.dtype)


def _sync_device(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _hard_16qam_data(
    y_data: torch.Tensor,
    h_data: torch.Tensor,
    sigma_n2: torch.Tensor,
    constellation: torch.Tensor,
) -> torch.Tensor:
    cdtype = torch.complex128
    yd = y_data.to(cdtype)
    hd = h_data.to(cdtype)
    sig2 = sigma_n2.to(torch.float64)[:, None]
    xi = constellation.to(device=y_data.device, dtype=cdtype)
    x_eq = (hd.conj() / (hd.abs().square() + sig2)) * yd
    return xi[(x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]


def _compute_ser(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    return float(((x_hat.to(torch.complex128) - x_true.to(torch.complex128)).abs() > 1e-3).to(torch.float64).mean().item())


def run_group2_comp_y_kalman(
    y_tilde: torch.Tensor,
    x_pilots: torch.Tensor,
    x_data_true: torch.Tensor | None,
    x_data_pb: torch.Tensor | None,
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    constellation: torch.Tensor,
    T_sd: float,
    symbol_mode: str,
    return_symbols: bool = False,
    *,
    return_priors: bool = False,
):
    """Group 2: Doppler-derotated observation y_comp, symbol-by-symbol Kalman (A = 1)."""
    if symbol_mode not in ("pb_mmse", "perfect", "closed_loop"):
        raise ValueError(f"Unsupported symbol_mode: {symbol_mode!r}")

    cdtype = torch.complex128
    device = y_tilde.device
    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]

    y64 = y_tilde.to(cdtype)
    if symbol_mode == "perfect" and x_data_true is None:
        raise ValueError("perfect mode requires transmitted symbols")
    if symbol_mode == "pb_mmse" and x_data_pb is None:
        raise ValueError("pb_mmse mode requires PB decisions")
    xd_true = x_data_true.to(cdtype) if symbol_mode == "perfect" else None
    xd_pb = x_data_pb.to(cdtype) if symbol_mode == "pb_mmse" else None
    xi = constellation.to(device=device, dtype=cdtype)
    sig2 = sigma_n2.to(torch.float64)

    nu_pb = stage1.nu_hat_hz.to(torch.float64)
    t_all = torch.arange(1, S_tot + 1, device=device, dtype=torch.float64) * T_sd
    phase_pos = torch.exp(1j * 2.0 * math.pi * nu_pb[:, None] * t_all[None, :])
    y_comp = y64 * phase_pos.conj()

    q_base = _analytical_step_q_base(sigma_n2, S, T_sd)
    h_hat_T = stage1.alpha_hat.to(cdtype).view(N, 1, 1)
    P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)
    A_eye = torch.ones((N, 1, 1), device=device, dtype=cdtype)
    R_sym = sig2.to(cdtype).view(N, 1, 1)

    chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
    sym_chunks = []
    prior_chunks = []
    for s in range(S, S_tot):
        y_s_comp = y_comp[:, s : s + 1]
        eff_step = (0.5 * S + 0.5) if s == S else 1.0
        Q_use = (q_base * (eff_step ** 2)).clamp_min(1e-6).to(cdtype).view(N, 1, 1)

        d_idx = s - S
        h_prior = h_hat_T.squeeze(-1)
        if return_priors:
            prior_chunks.append(h_prior * phase_pos[:, s : s + 1])

        x_eq = (h_prior.conj() / (h_prior.abs().square() + sig2[:, None])) * y_s_comp
        x_det = xi[(x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]
        sym_chunks.append(x_det)

        if symbol_mode == "perfect":
            assert xd_true is not None
            x_fb = xd_true[:, d_idx : d_idx + 1]
        elif symbol_mode == "pb_mmse":
            assert xd_pb is not None
            x_fb = xd_pb[:, d_idx : d_idx + 1]
        else:
            x_fb = x_det

        h_hat_T, P_curr, _, _, _ = kalman_step(
            h_hat_T, P_curr, y_s_comp.unsqueeze(-1), x_fb.unsqueeze(-1), A_eye, Q_use, R_sym
        )
        chunks.append(h_hat_T.squeeze(-1) * phase_pos[:, s : s + 1])

    h_out = torch.cat(chunks, dim=1).to(y_tilde.dtype)
    if return_symbols or return_priors:
        syms_out = torch.cat(sym_chunks, dim=1).to(y_tilde.dtype)
        if return_priors:
            return h_out, syms_out, torch.cat(prior_chunks, dim=1)
        return h_out, syms_out
    return h_out


_BASE_SER_KEYS = [
    "ser_perfect_csi",
    "ser_pb_openloop",
    "ser_pb_kalman",
    "ser_dd_mmse",
    "ser_em_1it",
    "ser_em_3it",
    "ser_em_5it",
    "ser_em_10it",
    "ser_dd_kalman",
    "ser_ga_kalman",
    "ser_ekf",
]
_METRICS = [
    "nmse_pb_mmse",
    "nmse_pb_kalman",
    "nmse_dd_mmse",
    "nmse_em_1it",
    "nmse_em_3it",
    "nmse_em_5it",
    "nmse_em",
    # Group 1 literature ablation controls (Raw y, A = I vs. A = rot)
    "nmse_g1_A_eye_pb",
    "nmse_g1_A_eye_ga",
    "nmse_g1_A_eye_smallQ_ga",
    # Group 2 derotated-y equivalence checks
    "nmse_g2_pb",
    "nmse_g2_ga",
    # Unified symbol-by-symbol trackers
    "nmse_dd_kalman",
    "nmse_ga_kalman",
    "nmse_ekf",
    *_BASE_SER_KEYS,
    *[k.replace("ser_", "ber_", 1) for k in _BASE_SER_KEYS],
    *[k.replace("ser_", "ser_an_", 1) for k in _BASE_SER_KEYS],
    *[k.replace("ser_", "ber_an_", 1) for k in _BASE_SER_KEYS],
]


@torch.no_grad()
def run_hypothesis_ablation(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Execute controlled state-transition ablation and symbol-by-symbol tracking benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut
    S = cfg.num_pilots
    S_tot = cfg.frame_length
    T_sd = cfg.ofdm_symbol_duration_s

    print("=" * 82)
    print(f"Symbol-by-Symbol Kalman Ablation & Unified Benchmark ({cfg.channel_backend})")
    print(f"Device={device} | M={cfg.upa_mx}x{cfg.upa_my}={cfg.num_rx_ant} UPA, K={cfg.num_ut} UTs | "
          f"S={S} ZC pilots, S_tot={S_tot}, 16-QAM")
    print(f"Monte Carlo={total_frames} frames ({total_links} UT links) / SNR")
    print("=" * 82)

    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(S, S_tot, T_sd, ch.xi_16qam, device=device)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]

    bit_lut = _build_16qam_bit_lut(ch)
    ut_hz2 = ut_differential_power(ch, torch.cat([b.elev_deg for b in batches]))
    ut_hz2 = ut_hz2.expand(total_frames, cfg.num_ut).reshape(num_batches, -1)

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)

    acc: Dict[str, np.ndarray] = {k: np.zeros(n_snr, dtype=np.float64) for k in _METRICS}
    max_equiv_diff_pb = 0.0
    max_equiv_diff_dd = 0.0
    max_equiv_diff_ga = 0.0

    sym_keys = [
        "pb_mmse",
        "g1_A_eye_pb",
        "g1_A_eye_ga",
        "pb_kalman",
        "dd_mmse",
        "em",
        "dd_kalman",
        "ga_kalman",
        "ekf",
    ]
    sym_nmse_5db: Dict[str, np.ndarray] = {k: np.zeros(S_tot, dtype=np.float64) for k in sym_keys}

    for s_idx, snr_db in enumerate(snr_list):
        is_5db = abs(snr_db - 5.0) < 1e-6
        for batch_idx, batch in enumerate(batches):
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, cfg.num_data_symbols)

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf = yt.reshape(N, S_tot)
            yd = yf[:, S:]
            s2f = s2.reshape(N)

            st1 = est.stage1_pb_mmse(yf, xp, s2f)
            xd_pb = _detect_pb_mmse_symbols(yf, st1, s2f, ch.xi_16qam, S)
            xd_perf = _hard_16qam_data(yd, h_ref[:, S:], s2f, ch.xi_16qam)

            res_dd = est.stage2_dd_mmse(yf, xp, st1, s2f)
            res_em = est.stage2_em(yf, xp, st1, s2f, num_iters=cfg.num_em_iters, record_history=True)
            h_em1 = res_em.h_iter_history[0]
            h_em3 = res_em.h_iter_history[2]
            h_em5 = res_em.h_iter_history[4]
            xd_dd = _hard_16qam_data(yd, res_dd.h_hat_all[:, S:], s2f, ch.xi_16qam)
            xd_em1 = _hard_16qam_data(yd, h_em1[:, S:], s2f, ch.xi_16qam)
            xd_em3 = _hard_16qam_data(yd, h_em3[:, S:], s2f, ch.xi_16qam)
            xd_em5 = _hard_16qam_data(yd, h_em5[:, S:], s2f, ch.xi_16qam)
            xd_em10 = _hard_16qam_data(yd, res_em.h_hat_all[:, S:], s2f, ch.xi_16qam)

            # Group 1 literature ablation controls (A = I)
            h_g1_eye_pb = run_group1_raw_y_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "pb_mmse", 2.0)
            h_g1_eye_ga = run_group1_raw_y_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 2.0)
            h_g1_eye_sq_ga = run_group1_raw_y_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 0.01)

            # Unified symbol-by-symbol Doppler-aware Kalman trackers (A = exp(j 2*pi*nu_hat_PB*T_sd))
            res_pb_kf = kalman_beamspace_tracker(
                yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="pb_kalman", doppler_aided_a=True, record_prior=True
            )
            res_dd_kf = kalman_beamspace_tracker(
                yf, xp, None, st1, s2f, ch.xi_16qam, T_sd, mode="dd_kalman", doppler_aided_a=True, record_prior=True
            )
            res_ga_kf = kalman_beamspace_tracker(
                yf, xp, xd, st1, s2f, ch.xi_16qam, T_sd, mode="ga_kalman", doppler_aided_a=True, record_prior=True
            )

            # Group 2 derotated-observation controls (A = 1 on y_comp) for unitary equivalence audit
            h_g2_pb = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "pb_mmse")
            h_g2_dd = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "closed_loop")
            h_g2_ga = run_group2_comp_y_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, "perfect")

            beta = batch.beta_norm.flatten()
            power = ut_hz2[batch_idx]
            ekf = amplitude_phase_ekf(yf, st1, s2f, ch.xi_16qam, cfg, beta, power, record_prior=True)

            max_equiv_diff_pb = max(max_equiv_diff_pb, float((res_pb_kf.h_hat_all - h_g2_pb).abs().max().item()))
            max_equiv_diff_dd = max(max_equiv_diff_dd, float((res_dd_kf.h_hat_all - h_g2_dd).abs().max().item()))
            max_equiv_diff_ga = max(max_equiv_diff_ga, float((res_ga_kf.h_hat_all - h_g2_ga).abs().max().item()))

            nmse_pairs = [
                ("nmse_pb_mmse", st1.h_pred_all),
                ("nmse_pb_kalman", res_pb_kf.h_hat_all),
                ("nmse_dd_mmse", res_dd.h_hat_all),
                ("nmse_em_1it", h_em1),
                ("nmse_em_3it", h_em3),
                ("nmse_em_5it", h_em5),
                ("nmse_em", res_em.h_hat_all),
                ("nmse_g1_A_eye_pb", h_g1_eye_pb),
                ("nmse_g1_A_eye_ga", h_g1_eye_ga),
                ("nmse_g1_A_eye_smallQ_ga", h_g1_eye_sq_ga),
                ("nmse_g2_pb", h_g2_pb),
                ("nmse_g2_ga", h_g2_ga),
                ("nmse_dd_kalman", res_dd_kf.h_hat_all),
                ("nmse_ga_kalman", res_ga_kf.h_hat_all),
                ("nmse_ekf", ekf.h_hat_all),
            ]
            for k, h_est in nmse_pairs:
                acc[k][s_idx] += compute_nmse(h_ref, h_est) / num_batches

            ht_d = h_ref[:, S:]
            ser_pairs = [
                ("perfect_csi", xd_perf, ht_d),
                ("pb_openloop", xd_pb, st1.h_pred_all[:, S:]),
                ("pb_kalman", res_pb_kf.syms_hat, res_pb_kf.h_prior_data),
                ("dd_mmse", xd_dd, res_dd.h_hat_all[:, S:]),
                ("em_1it", xd_em1, h_em1[:, S:]),
                ("em_3it", xd_em3, h_em3[:, S:]),
                ("em_5it", xd_em5, h_em5[:, S:]),
                ("em_10it", xd_em10, res_em.h_hat_all[:, S:]),
                ("dd_kalman", res_dd_kf.syms_hat, res_dd_kf.h_prior_data),
                ("ga_kalman", res_ga_kf.syms_hat, res_ga_kf.h_prior_data),
                ("ekf", ekf.syms_hat, ekf.h_prior_data),
            ]
            bits = batch.bits_data.reshape(N, cfg.num_data_symbols, cfg.num_bits_per_symbol)
            for sfx, x_est, h_det in ser_pairs:
                bit_errors = _syms_to_bits(x_est, ch.xi_16qam, bit_lut) != bits
                acc[f"ser_{sfx}"][s_idx] += bit_errors.any(dim=-1).double().mean().item() / num_batches
                acc[f"ber_{sfx}"][s_idx] += bit_errors.double().mean().item() / num_batches
                ber_m, ser_m = conditional_16qam_ber_ser(ht_d, h_det, xd, s2f, ch.xi_16qam, bits, bit_lut)
                acc[f"ber_an_{sfx}"][s_idx] += ber_m.mean().item() / num_batches
                acc[f"ser_an_{sfx}"][s_idx] += ser_m.mean().item() / num_batches

            if is_5db:
                sym_pairs = [
                    ("pb_mmse", st1.h_pred_all),
                    ("g1_A_eye_pb", h_g1_eye_pb),
                    ("g1_A_eye_ga", h_g1_eye_ga),
                    ("pb_kalman", res_pb_kf.h_hat_all),
                    ("dd_mmse", res_dd.h_hat_all),
                    ("em", res_em.h_hat_all),
                    ("dd_kalman", res_dd_kf.h_hat_all),
                    ("ga_kalman", res_ga_kf.h_hat_all),
                    ("ekf", ekf.h_hat_all),
                ]
                for sk, h_est in sym_pairs:
                    sym_nmse_5db[sk] += _per_symbol_nmse(h_ref, h_est) / num_batches

        print(
            f"  SNR={snr_db:4.1f} dB | EKF NMSE/BER/SER={acc['nmse_ekf'][s_idx]:.5g}/"
            f"{acc['ber_ekf'][s_idx]:.4g}/{acc['ser_ekf'][s_idx]:.4g} | "
            f"DD-Kalman NMSE/SER={acc['nmse_dd_kalman'][s_idx]:.4f}/{acc['ser_dd_kalman'][s_idx]:.2e} | "
            f"PB-Kalman NMSE/SER={acc['nmse_pb_kalman'][s_idx]:.4f}/{acc['ser_pb_kalman'][s_idx]:.2e} | "
            f"Soft-EM(10it) NMSE/SER={acc['nmse_em'][s_idx]:.4f}/{acc['ser_em_10it'][s_idx]:.2e}"
        )

    # -------------------------------------------------------------------------
    # Warmed-up Wall-Clock Runtime Benchmark per 10-UT Frame (ms) at SNR = 5 dB
    # -------------------------------------------------------------------------
    yt_rt, s2_rt = ch.add_awgn_and_decouple(batches[0], 5.0)
    N_rt = batches[0].h_true.shape[0] * batches[0].h_true.shape[1]
    yf_rt = yt_rt.reshape(N_rt, S_tot)
    xp_rt = batches[0].x_pilots.reshape(N_rt, S)
    xd_rt = batches[0].x_data.reshape(N_rt, cfg.num_data_symbols)
    s2f_rt = s2_rt.reshape(N_rt)
    st1_rt = est.stage1_pb_mmse(yf_rt, xp_rt, s2f_rt)
    beta_rt = batches[0].beta_norm.flatten()

    def run_ekf():
        return amplitude_phase_ekf(yf_rt, st1_rt, s2f_rt, ch.xi_16qam, cfg, beta_rt, ut_hz2[0])

    def run_pb_kf():
        return kalman_beamspace_tracker(yf_rt, xp_rt, None, st1_rt, s2f_rt, ch.xi_16qam, T_sd, mode="pb_kalman")

    def run_dd_kf():
        return kalman_beamspace_tracker(yf_rt, xp_rt, None, st1_rt, s2f_rt, ch.xi_16qam, T_sd, mode="dd_kalman")

    def run_ga_kf():
        return kalman_beamspace_tracker(yf_rt, xp_rt, xd_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, mode="ga_kalman")

    # Warm-up pass
    run_ekf()
    run_pb_kf()
    run_dd_kf()
    run_ga_kf()
    _ = est.stage1_pb_mmse(yf_rt, xp_rt, s2f_rt)
    _ = est.stage2_dd_mmse(yf_rt, xp_rt, st1_rt, s2f_rt)
    _ = est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=10)

    n_rep = 8

    def _bench_ms_per_frame(fn) -> float:
        _sync_device(device)
        t_start = time.perf_counter()
        for _ in range(n_rep):
            fn()
        _sync_device(device)
        return (time.perf_counter() - t_start) * 1e3 / float(n_rep * batch_size)

    rt_stage1 = _bench_ms_per_frame(lambda: est.stage1_pb_mmse(yf_rt, xp_rt, s2f_rt))
    rt_pb_kf = _bench_ms_per_frame(run_pb_kf)
    rt_dd_kf = _bench_ms_per_frame(run_dd_kf)
    rt_ga_kf = _bench_ms_per_frame(run_ga_kf)
    rt_ekf = _bench_ms_per_frame(run_ekf)
    rt_dd = _bench_ms_per_frame(lambda: est.stage2_dd_mmse(yf_rt, xp_rt, st1_rt, s2f_rt))
    rt_em1 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=1))
    rt_em3 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=3))
    rt_em5 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=5))
    rt_em10 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=10))

    print(
        f"  Runtime / 10-UT frame ({device}): Stage1={rt_stage1:.2f} ms | EKF={rt_ekf:.2f} ms | "
        f"DD-Kalman={rt_dd_kf:.2f} ms | PB-Kalman={rt_pb_kf:.2f} ms | "
        f"DD-MMSE={rt_dd:.2f} ms | Soft-EM(1/3/5/10it)={rt_em1:.2f}/{rt_em3:.2f}/{rt_em5:.2f}/{rt_em10:.2f} ms"
    )
    print(
        f"  Unitary equivalence check (Native A=rot vs Derotated y_comp A=1): "
        f"max|diff|_PB={max_equiv_diff_pb:.2e}, max|diff|_DD={max_equiv_diff_dd:.2e}, max|diff|_GA={max_equiv_diff_ga:.2e}"
    )

    out_dict: Dict[str, np.ndarray] = {
        "snr_db": np.array(snr_list, dtype=np.float64),
        "max_equiv_diff_pb": np.array(max_equiv_diff_pb),
        "max_equiv_diff_dd": np.array(max_equiv_diff_dd),
        "max_equiv_diff_ga": np.array(max_equiv_diff_ga),
        "rt_ms_stage1": np.array(rt_stage1),
        "rt_ms_pb_kalman": np.array(rt_pb_kf),
        "rt_ms_dd_kalman": np.array(rt_dd_kf),
        "rt_ms_ga_kalman": np.array(rt_ga_kf),
        "rt_ms_ekf": np.array(rt_ekf),
        "rt_ms_dd": np.array(rt_dd),
        "rt_ms_em1": np.array(rt_em1),
        "rt_ms_em3": np.array(rt_em3),
        "rt_ms_em5": np.array(rt_em5),
        "rt_ms_em10": np.array(rt_em10),
        "seed": np.array(seed),
        "ut_links_per_snr": np.array(total_links),
        **acc,
        **{f"sym5db_{k}": v for k, v in sym_nmse_5db.items()},
    }

    _write_summary_files(out_dict, out_dir, cfg, total_links, device)
    plot_hypothesis_figures(out_dict, out_dir, cfg, device=device)
    return out_dict


# label, NMSE suffix, BER/SER suffix, tracking time suffix, vivid color, marker, line style
_COMPARISONS = (
    ("PB-MMSE", "pb_mmse", "pb_openloop", None, "#D49B00", "^", "-."),
    ("PB-Kalman", "pb_kalman", "pb_kalman", "pb_kalman", "#A65628", "s", "--"),
    ("DD-MMSE", "dd_mmse", "dd_mmse", "dd", "#7244B1", "h", "--"),
    ("Soft-EM · 1 iter", "em_1it", "em_1it", "em1", "#E1709D", "s", ":"),
    ("Soft-EM · 3 iters", "em_3it", "em_3it", "em3", "#B02780", "D", "--"),
    ("Soft-EM · 5 iters", "em_5it", "em_5it", "em5", "#9B248B", "v", "-."),
    ("Soft-EM · 10 iters", "em", "em_10it", "em10", "#D32061", "s", "-"),
    ("DD-Kalman", "dd_kalman", "dd_kalman", "dd_kalman", "#006ABD", "o", "-"),
    ("GA-Kalman", "ga_kalman", "ga_kalman", "ga_kalman", "#009E73", "P", ":"),
    ("EKF", "ekf", "ekf", "ekf", "#D43D0B", "D", "-"),
)


def _comparison_rows(res, cfg, total_links):
    """One row per SNR/method. Times are measured separately at 5 dB."""
    symbols = total_links * cfg.num_data_symbols
    bits = symbols * cfg.num_bits_per_symbol
    shared = float(res["rt_ms_stage1"])
    for i, snr in enumerate(res["snr_db"]):
        for name, nmse, errors, timing, *_ in _COMPARISONS:
            if f"nmse_{nmse}" not in res:
                continue
            ber = res[f"ber_{errors}"][i] if f"ber_{errors}" in res else None
            ser = res[f"ser_{errors}"][i]
            ber_an = res[f"ber_an_{errors}"][i] if f"ber_an_{errors}" in res else ber
            ser_an = res[f"ser_an_{errors}"][i] if f"ser_an_{errors}" in res else ser
            stage2 = float(res[f"rt_ms_{timing}"]) if timing else None
            yield dict(
                snr_db=snr,
                method=name,
                nmse=res[f"nmse_{nmse}"][i],
                ber=ber,
                ser=ser,
                ber_analytic=ber_an,
                ser_analytic=ser_an,
                bits=bits,
                bit_errors=round(ber * bits) if ber is not None else None,
                symbols=symbols,
                symbol_errors=round(ser * symbols),
                pilot_ms_5db=shared,
                tracking_ms_5db=stage2,
                total_ms_5db=shared + stage2 if timing else None,
            )


def _write_summary_files(
    res: Dict[str, np.ndarray],
    out_dir: Path,
    cfg: Paper2Config,
    total_links: int,
    device: str,
) -> None:
    snr_arr = res["snr_db"]
    csv_cols = ["snr_db"] + [k for k in _METRICS if k in res]
    csv_lines = [",".join(csv_cols)]
    md_lines = [
        f"# Symbol-by-Symbol Kalman Ablation & Unified Benchmark Summary (`{cfg.channel_backend}`, {total_links} UT links/SNR, {device})",
        "",
        "| SNR (dB) | `PB-MMSE` | `Exp-1A-PB` (`A=I`) | `Exp-1A-GA` (`A=I`) | `PB-Kalman` | `DD-MMSE` | `Soft-EM (10)` | **`DD-Kalman`** | **`GA-Kalman`** | **`EKF`** |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s_db in enumerate(snr_arr):
        csv_lines.append(",".join(f"{res[c][i]:.12g}" if c != "snr_db" else f"{s_db:.1f}" for c in csv_cols))
        md_lines.append(
            f"| {s_db:4.1f} | {res['nmse_pb_mmse'][i]:.4f} | "
            f"{res['nmse_g1_A_eye_pb'][i]:.4f} | {res['nmse_g1_A_eye_ga'][i]:.4f} | "
            f"{res['nmse_pb_kalman'][i]:.4f} | {res['nmse_dd_mmse'][i]:.4f} | "
            f"{res['nmse_em'][i]:.4f} | **{res['nmse_dd_kalman'][i]:.4f}** | "
            f"**{res['nmse_ga_kalman'][i]:.4f}** | **{res['nmse_ekf'][i]:.4f}** |"
        )
    (out_dir / "kalman_hypothesis_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    md_lines += ["", "See [the paired tracking comparison](tracking_comparison.md) for BER, SER, and runtime tables."]
    (out_dir / "kalman_hypothesis_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    rows = list(_comparison_rows(res, cfg, total_links))
    with (out_dir / "tracking_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    cmp_lines = [
        f"# Uplink symbol-by-symbol channel tracking ({cfg.channel_backend}, {total_links:,} links/SNR, {device})",
        "",
        "PB-Kalman, DD-Kalman, GA-Kalman, and EKF operate symbol-by-symbol and evaluate causal 16-QAM decisions on one-step predicted priors.",
        "DD-MMSE and Soft-EM evaluate full-frame batch estimates. BER/SER tables report conditional Gaussian expectation across -5..10 dB.",
    ]
    for metric, col in (("nmse", "nmse"), ("ber", "ber_analytic"), ("ser", "ser_analytic")):
        if rows[0][col] is None:
            continue
        cmp_lines.extend([
            "", f"## {metric.upper()} by SNR (dB)", "",
            "| Method | " + " | ".join(f"{v:g}" for v in snr_arr) + " |",
            "|---|" + "---:|" * len(snr_arr),
        ])
        for name, *_ in _COMPARISONS:
            vals = [r[col] for r in rows if r["method"] == name]
            if vals:
                cmp_lines.append(f"| {name} | " + " | ".join(f"{v:.5g}" for v in vals) + " |")
        if metric in ("ber", "ser") and f"{metric}_an_perfect_csi" in res:
            p_vals = res[f"{metric}_an_perfect_csi"]
            cmp_lines.append("| Perfect CSI | " + " | ".join(f"{v:.5g}" for v in p_vals) + " |")
    cmp_lines.extend([
        "", f"## Average time per {cfg.num_ut}-UT frame at 5 dB ({device})", "",
        "Batched pilot estimation plus tracking or refinement. Scoring is excluded.", "",
        "| Method | Pilot (ms) | Tracking (ms) | Total (ms) | Speedup vs. EM-10 |",
        "|---|---:|---:|---:|---:|",
    ])
    ref_time = float(res["rt_ms_stage1"] + res["rt_ms_em10"])
    for row in rows:
        total = row["total_ms_5db"]
        if row["snr_db"] == snr_arr[0] and total is not None and row["method"] != "GA-Kalman":
            cmp_lines.append(
                f"| {row['method']} | {row['pilot_ms_5db']:.3f} | {row['tracking_ms_5db']:.3f} | "
                f"{total:.3f} | {ref_time/total:.2f}x |"
            )
    (out_dir / "tracking_comparison.md").write_text("\n".join(cmp_lines) + "\n", encoding="utf-8")


def plot_hypothesis_figures(
    res: Dict[str, np.ndarray], out_dir: Path, cfg: Paper2Config, device: str = "cpu"
) -> None:
    """Render Figure 1 (Transition A ablation), Figure 2 (Feedback & Per-Symbol Evolution), and Figure 3 (Unified Benchmark)."""
    snr = res["snr_db"]
    S = cfg.num_pilots
    S_tot = cfg.frame_length

    # =========================================================================
    # Figure 1 (1x2): State Transition Without (Exp-1A, A = I) vs. With Doppler (A = exp(j2πν̂T))
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=180)

    def _plot_g1(ax, is_log: bool) -> None:
        fn = ax.semilogy if is_log else ax.plot
        fn(snr, res["nmse_g1_A_eye_pb"], color="#C75C1E", ls="--", marker="x", lw=2.0, ms=5.8,
           label="[Exp-1A-PB] A = I, PB-MMSE Decisions (Lit. Control)")
        fn(snr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.5,
           label="PB-MMSE + Phase-Time LS")
        fn(snr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.1, ms=5.2,
           label="PB-Kalman (A = exp(j2πν̂T), PB Decisions)")
        fn(snr, res["nmse_g1_A_eye_ga"], color="#8E44AD", ls=":", marker="P", lw=2.1, ms=5.8,
           label="[Exp-1A-GA] A = I, Known Symbols (Lit. Control)")
        fn(snr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.2, ms=5.3,
           label="Soft-EM + Legendre (10 iters)")
        fn(snr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.3,
           label="DD-Kalman (A = exp(j2πν̂T), Online Decisions)")
        fn(snr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.3, ms=5.7,
           label="GA-Kalman (A = exp(j2πν̂T), Known Symbols)")
        fn(snr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2,
           label="EKF (4D Amplitude/Phase + Residual Doppler)")
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.45)

    _plot_g1(axes1[0], is_log=True)
    axes1[0].set_title("(a) State Transition Without vs. With Doppler — Log Y")
    axes1[0].set_ylabel("Channel NMSE (Log Scale)")
    axes1[0].set_ylim(1e-4, 1.0)
    axes1[0].legend(fontsize=7.0, loc="lower left")

    _plot_g1(axes1[1], is_log=False)
    axes1[1].set_title("(b) State Transition Without vs. With Doppler — Linear Y")
    axes1[1].set_ylabel("Channel NMSE (Linear Scale)")
    axes1[1].set_ylim(-0.015, 0.58)
    axes1[1].legend(fontsize=6.9, loc="upper right")

    ax1_in = axes1[1].inset_axes([0.50, 0.30, 0.47, 0.27])
    m0 = snr >= 0.0
    ax1_in.plot(snr[m0], res["nmse_g1_A_eye_pb"][m0], color="#C75C1E", ls="--", marker="x", lw=1.5, ms=4.0)
    ax1_in.plot(snr[m0], res["nmse_pb_mmse"][m0], color="#D49B00", ls="-.", marker="^", lw=1.5, ms=3.8)
    ax1_in.plot(snr[m0], res["nmse_pb_kalman"][m0], color="#A65628", ls="--", marker="s", lw=1.6, ms=3.8)
    ax1_in.plot(snr[m0], res["nmse_em"][m0], color="#E31A8C", ls="--", marker="v", lw=1.7, ms=3.8)
    ax1_in.plot(snr[m0], res["nmse_dd_kalman"][m0], color="#006ABD", ls="-", marker="o", lw=1.8, ms=3.8)
    ax1_in.plot(snr[m0], res["nmse_ga_kalman"][m0], color="#009E73", ls=":", marker="P", lw=1.8, ms=4.0)
    ax1_in.plot(snr[m0], res["nmse_ekf"][m0], color="#D43D0B", ls="-", marker="D", lw=1.9, ms=3.8)
    ax1_in.set_ylim(-0.004, 0.23)
    ax1_in.set_xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ax1_in.set_title("Linear Zoom (0–10 dB)", fontsize=7.4, pad=2.0)
    ax1_in.tick_params(labelsize=6.9)
    ax1_in.grid(True, linestyle=":", alpha=0.5)

    fig1.suptitle(
        f"Controlled Ablation: Symbol-by-Symbol Kalman State Transition Without vs. With Doppler ({cfg.channel_backend})",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig1.savefig(out_dir / "kalman_hypothesis_fig1_transition_A.png", dpi=180)
    plt.close(fig1)

    # =========================================================================
    # Figure 2 (1x3): Symbol Feedback Comparison & Intra-Frame Per-Symbol NMSE Evolution
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(18.6, 5.6), dpi=180)

    # Panel (a): Channel NMSE across all 7 methods
    axes2[0].semilogy(snr, res["nmse_pb_mmse"], color="#D49B00", ls="-.", marker="^", lw=2.0, ms=5.2, label="PB-MMSE")
    axes2[0].semilogy(snr, res["nmse_pb_kalman"], color="#A65628", ls="--", marker="s", lw=2.1, ms=5.2, label="PB-Kalman")
    axes2[0].semilogy(snr, res["nmse_dd_mmse"], color="#7244B1", ls="-.", marker="h", lw=2.0, ms=5.2, label="DD-MMSE")
    axes2[0].semilogy(snr, res["nmse_em"], color="#E31A8C", ls="--", marker="v", lw=2.2, ms=5.3, label="Soft-EM (10 iters)")
    axes2[0].semilogy(snr, res["nmse_dd_kalman"], color="#006ABD", ls="-", marker="o", lw=2.3, ms=5.3, label="DD-Kalman")
    axes2[0].semilogy(snr, res["nmse_ga_kalman"], color="#009E73", ls=":", marker="P", lw=2.3, ms=5.7, label="GA-Kalman")
    axes2[0].semilogy(snr, res["nmse_ekf"], color="#D43D0B", ls="-", marker="D", lw=2.4, ms=5.2, label="EKF")
    axes2[0].set_title("(a) Full-Frame Channel NMSE vs. SNR")
    axes2[0].set_xlabel("SNR (dB)")
    axes2[0].set_ylabel("Channel NMSE (Log Scale)")
    axes2[0].set_ylim(1e-4, 1.0)
    axes2[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[0].legend(fontsize=7.6, loc="lower left")

    # Panel (b): Uncoded 16-QAM SER across all 7 methods + Perfect CSI bound
    ser_curves = [
        ("PB-MMSE", res.get("ser_an_pb_openloop", res["ser_pb_openloop"]), "#D49B00", "-.", "^", 2.0),
        ("PB-Kalman", res.get("ser_an_pb_kalman", res["ser_pb_kalman"]), "#A65628", "--", "s", 2.1),
        ("DD-MMSE", res.get("ser_an_dd_mmse", res["ser_dd_mmse"]), "#7244B1", "-.", "h", 2.0),
        ("Soft-EM (10 iters)", res.get("ser_an_em_10it", res["ser_em_10it"]), "#E31A8C", "--", "v", 2.2),
        ("DD-Kalman", res.get("ser_an_dd_kalman", res["ser_dd_kalman"]), "#006ABD", "-", "o", 2.3),
        ("GA-Kalman", res.get("ser_an_ga_kalman", res["ser_ga_kalman"]), "#009E73", ":", "P", 2.3),
        ("EKF", res.get("ser_an_ekf", res["ser_ekf"]), "#D43D0B", "-", "D", 2.4),
        ("Perfect CSI", res.get("ser_an_perfect_csi", res["ser_perfect_csi"]), "#3B4CC0", "-.", "*", 2.1),
    ]
    for lbl, vals, col, ls, mk, lw in ser_curves:
        axes2[1].semilogy(snr, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.3, label=lbl)
    axes2[1].set_title("(b) Uncoded 16-QAM SER vs. SNR")
    axes2[1].set_xlabel("SNR (dB)")
    axes2[1].set_ylabel("Uncoded 16-QAM SER (Log Scale)")
    axes2[1].set_ylim(1e-9, 1.0)
    axes2[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[1].legend(fontsize=7.5, loc="lower left")

    # Panel (c): Intra-Frame Per-Symbol NMSE Evolution (s = 1..90) at SNR = 5 dB
    sym_idx = np.arange(1, S_tot + 1)
    axes2[2].axvspan(1, S, color="#FFF3CD", alpha=0.55, label=f"Pilot Window (s=1..{S})")
    axes2[2].axvline(S + 0.5, color="#D49B00", ls="--", lw=1.3)
    axes2[2].semilogy(sym_idx, res["sym5db_pb_mmse"], color="#D49B00", ls="-.", lw=2.0, label="PB-MMSE")
    axes2[2].semilogy(sym_idx, res["sym5db_pb_kalman"], color="#A65628", ls="--", lw=2.1, label="PB-Kalman")
    axes2[2].semilogy(sym_idx, res["sym5db_dd_mmse"], color="#7244B1", ls="-.", lw=2.0, label="DD-MMSE")
    axes2[2].semilogy(sym_idx, res["sym5db_em"], color="#E31A8C", ls="--", lw=2.1, label="Soft-EM (10 iters)")
    axes2[2].semilogy(sym_idx, res["sym5db_dd_kalman"], color="#006ABD", ls="-", lw=2.2, label="DD-Kalman")
    axes2[2].semilogy(sym_idx, res["sym5db_ga_kalman"], color="#009E73", ls=":", lw=2.3, label="GA-Kalman")
    axes2[2].semilogy(sym_idx, res["sym5db_ekf"], color="#D43D0B", ls="-", lw=2.4, label="EKF")
    axes2[2].set_title("(c) Per-Symbol NMSE Across Frame (SNR = 5 dB)")
    axes2[2].set_xlabel("OFDM Symbol Index (s = 1 .. 90)")
    axes2[2].set_ylabel("Per-Symbol Channel NMSE")
    axes2[2].set_xlim(1, S_tot)
    axes2[2].set_ylim(2e-4, 0.35)
    axes2[2].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[2].legend(fontsize=7.2, loc="upper left", ncol=2)

    fig2.suptitle(
        f"Symbol-by-Symbol Feedback Mechanism & Per-Symbol Tracking Evolution ({cfg.channel_backend})",
        fontsize=11.3, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "kalman_hypothesis_fig2_feedback_and_symbol_nmse.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # Figure 3 (2x2): Unified Accuracy (NMSE, BER, SER) & Runtime Comparison
    # =========================================================================
    fig3, axs = plt.subplots(2, 2, figsize=(14.4, 10.2))
    fig3.subplots_adjust(left=0.075, right=0.975, bottom=0.075, top=0.81, hspace=0.36, wspace=0.32)
    metrics = ["nmse", "ber", "ser"]
    curves = {}
    for ax, metric in zip(axs.flat, metrics):
        for name, nmse, error, timing, color, marker, style in _COMPARISONS:
            if metric == "nmse":
                key = f"nmse_{nmse}"
            else:
                key = f"{metric}_an_{error}" if f"{metric}_an_{error}" in res else f"{metric}_{error}"
            if key not in res:
                continue
            vals = res[key]
            strong = name in ("EKF", "DD-Kalman", "Soft-EM · 10 iters")
            curves[name], = ax.semilogy(
                snr,
                vals,
                marker=marker,
                ls=style,
                color=color,
                lw=2.4 if strong else 1.6,
                ms=5.2,
                markerfacecolor="white",
                markeredgewidth=1.6 if strong else 1.1,
                zorder=4 if strong else 2,
            )
        if metric in ("ber", "ser"):
            b_key = f"{metric}_an_perfect_csi" if f"{metric}_an_perfect_csi" in res else f"{metric}_perfect_csi"
            bound = res[b_key]
            curves["Perfect CSI (BER, SER)"], = ax.semilogy(
                snr,
                bound,
                color="#3B4CC0",
                ls="-.",
                marker="*",
                lw=2.0,
                ms=6.0,
            )
        title = "Channel NMSE" if metric == "nmse" else f"Uncoded 16-QAM {metric.upper()}"
        ax.set_title(title, weight="bold", fontsize=12)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snr, [f"{x:g}" for x in snr])
        ax.grid(True, which="both", alpha=0.25)

    rt = axs.flat[-1]
    pilot = float(res["rt_ms_stage1"])
    timed = [
        (name, float(res["rt_ms_" + t]), color)
        for name, _, _, t, color, *_ in _COMPARISONS
        if t and ("rt_ms_" + t in res) and name != "GA-Kalman"
    ]
    names, costs, colors = zip(*sorted(timed, key=lambda item: item[1]))
    totals = np.array(costs) + pilot
    rt.barh(names, pilot, height=0.65, color="#EAB124")
    rt.barh(names, costs, left=pilot, height=0.65, color=colors)
    rt.tick_params(axis="y", labelsize=8.8)
    rt.invert_yaxis()
    rt.set_xlim(0, totals.max() * 1.2)
    rt.set_title(f"Mean time per {cfg.num_ut}-UT frame at 5 dB ({device})", weight="bold", fontsize=12)
    rt.set_xlabel("Pilot estimation (gold) + symbol tracking or refinement (ms)")
    rt.grid(axis="x", alpha=0.22)
    for k, total in enumerate(totals):
        rt.text(total + totals.max() * 0.013, k, f"{total:.3f}", va="center", fontsize=9)
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig3.suptitle(f"Uplink symbol-by-symbol channel tracking   /   {cfg.channel_backend}", y=0.982, weight="bold", fontsize=15.5)
    fig3.legend(
        curves.values(),
        curves.keys(),
        ncol=4,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.945),
        fontsize=9.3,
        handlelength=2.8,
    )
    fig3.text(
        0.5,
        0.012,
        "BER and SER curves show conditional Gaussian expectation across −5..10 dB; empirical counts are in tracking_comparison.csv.",
        ha="center",
        color="#33546B",
        fontsize=9,
    )
    fig3.savefig(out_dir / "kalman_hypothesis_fig3_tracking_comparison.png", dpi=160)
    plt.close(fig3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled ablation & symbol-by-symbol Uplink channel tracking benchmark"
    )
    parser.add_argument("--mode", type=str, choices=["quick", "full"], default="quick",
                        help="'quick' (100 frames = 1,000 UT links/SNR) or 'full' (1,000 frames = 10,000 UT links/SNR).")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    parser.add_argument("--backend", type=str, choices=["openntn_cdl", "paper2_analytic"],
                        default="openntn_cdl", help="Channel backend: OpenNTN NTN-CDL-C (default) or analytic.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--plot-only", action="store_true",
                        help="Regenerate figures and summary markdown from existing saved NPZ without re-running simulation.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Paper2Config(channel_backend=args.backend)
    npz_path = RESULTS_DIR / f"kalman_hypothesis_results_{args.mode}_{args.backend}.npz"

    if args.plot_only:
        if not npz_path.exists():
            raise FileNotFoundError(f"Saved NPZ not found: {npz_path}")
        env_path = RESULTS_DIR / "environment.json"
        saved_dev = "cpu"
        total_links = (100 if args.mode == "quick" else 1000) * cfg.num_ut
        if env_path.exists():
            meta = json.loads(env_path.read_text(encoding="utf-8"))
            saved_dev = meta.get("device", "cpu")
            total_links = meta.get("ut_links_per_snr", total_links)
        with np.load(npz_path) as data:
            res_dict = {k: data[k] for k in data.files}
        total_links = int(res_dict.get("ut_links_per_snr", total_links))
        _write_summary_files(res_dict, RESULTS_DIR, cfg, total_links, saved_dev)
        plot_hypothesis_figures(res_dict, RESULTS_DIR, cfg, device=saved_dev)
        print(f"Regenerated summary and figures from {npz_path} into {RESULTS_DIR}")
        return

    device = _resolve_device(args.device)
    num_frames, batch_size = (100, 25) if args.mode == "quick" else (1000, 50)

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "cuda_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
        "mode": args.mode,
        "seed": args.seed,
        "channel_backend": args.backend,
        "num_frames_per_snr": num_frames,
        "ut_links_per_snr": num_frames * cfg.num_ut,
    }
    (RESULTS_DIR / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    res = run_hypothesis_ablation(cfg, device, num_frames, batch_size, args.seed, RESULTS_DIR)
    np.savez(npz_path, **res)
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s. Outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
