"""Controlled Ablation Experiment: Verifying State-Transition Doppler Modeling vs. Observation Pre-Compensation in SB/BB-Kalman.

Designed to test two core hypotheses on the Uplink mMIMO-OFDM LEO channel
(OpenNTN 3GPP TR 38.811 NTN-CDL-C + Sionna 2, 2 GHz, 600 km, 16x16 UPA, K=10 UTs, 16-QAM):

1. Hypothesis 1 (Group 1 — Uncompensated observation y, SB-Kalman B=1 ONLY):
   Tests whether the literature Kalman [4] and GA-Kalman baselines omit Doppler rotation
   from the state transition matrix (using A = I as in pre-compensated terrestrial/satellite
   tracking) vs. embedding the Stage-1 PB-MMSE Doppler shift A = exp(j 2*pi*nu_hat_PB*T_sd)
   directly into the state transition equation, under two symbol modes:
     - PB-MMSE open-loop pre-detected 16-QAM symbols (x_hat_PB)
     - Perfectly known 16-QAM data symbols (Genie-Aided, x_true)

2. Hypothesis 2 (Group 2 — Stage-1 PB-MMSE Doppler pre-compensated observation y_comp, BB-Kalman A = I):
   Pre-compensates the received observation y_comp = y * exp(-j 2*pi*nu_hat_PB * s * T_sd)
   and runs SB/BB-Kalman (B = 1, 3, 5) with A = I in the quasi-static compensated domain,
   comparing against Group 1 under the exact same two symbol modes (PB-MMSE pre-detected
   symbols vs. Perfectly known symbols), plus Closed-Loop Kalman-prior symbol detection.

Outputs are saved to an isolated directory `results/kalman_hypothesis/` without overwriting
any existing experiment summaries.

Usage:
    python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto
"""

from __future__ import annotations

import argparse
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

from ..kalman.tracker import kalman_step
from .config import Paper2Config
from .estimators import Paper2Estimators, Stage1Result, compute_nmse
from .openntn_channel import OpenNTNPaper2Channel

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
    return 2.5 * (var_omega_crlb + var_omega_ut)  # [N]


def run_group1_raw_y_sb_kalman(
    y_tilde: torch.Tensor,
    x_pilots: torch.Tensor,
    x_data_true: torch.Tensor,
    x_data_pb: torch.Tensor,
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    T_sd: float,
    include_doppler_in_A: bool,
    symbol_mode: str,
    uncomp_q_val: float = 2.0,
) -> torch.Tensor:
    """Group 1: Uncompensated observation y_tilde, strictly SB-Kalman (B=1).

    Parameters
    ----------
    include_doppler_in_A : bool
        - False: A = I (assumes Doppler was already pre-compensated; no Doppler term in A).
        - True : A = exp(j 2*pi * nu_hat_PB * T_sd) (embeds Stage-1 PB-MMSE Doppler into A).
    symbol_mode : {'pb_mmse', 'perfect'}
        - 'pb_mmse': uses open-loop PB-MMSE pre-detected symbols x_data_pb.
        - 'perfect': uses perfectly known transmitted symbols x_data_true (GA-Kalman).
    uncomp_q_val : float
        Process noise variance when `include_doppler_in_A=False` (default 2.0 = E[|e^{j dphi}-1|^2];
        can be set small e.g. 0.01 to demonstrate filter divergence under un-inflated Q).
    """
    if symbol_mode not in ("pb_mmse", "perfect"):
        raise ValueError(f"Unsupported symbol_mode: {symbol_mode!r}")

    cdtype = torch.complex128
    device = y_tilde.device
    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]

    y64 = y_tilde.to(cdtype)
    xp = x_pilots.to(cdtype)
    xd_use = x_data_true.to(cdtype) if symbol_mode == "perfect" else x_data_pb.to(cdtype)
    sig2 = sigma_n2.to(torch.float64)
    R_1 = sig2.to(cdtype).view(N, 1, 1)

    if not include_doppler_in_A:
        # Case 1A: A = I (no Doppler shift in state transition), stepping s = 1..S_tot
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

    # Case 1B: A = exp(j 2*pi * nu_hat_PB * T_sd) WITH Doppler in state transition, raw y_tilde
    nu_pb = stage1.nu_hat_hz.to(torch.float64)
    A_rot = torch.exp(1j * 2.0 * math.pi * nu_pb * T_sd).view(N, 1, 1)
    q_base = _analytical_step_q_base(sigma_n2, S, T_sd)

    # Exact pilot-boundary posterior at s = S: alpha_hat * exp(j 2*pi*nu_pb * S * T_sd), P_0 = sigma_n^2 / S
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


def run_group2_comp_y_bb_kalman(
    y_tilde: torch.Tensor,
    x_pilots: torch.Tensor,
    x_data_true: torch.Tensor,
    x_data_pb: torch.Tensor,
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    constellation: torch.Tensor,
    T_sd: float,
    block_size: int,
    symbol_mode: str,
    return_symbols: bool = False,
):
    """Group 2: Doppler-pre-compensated observation y_comp, followed by SB/BB-Kalman (A = I, B >= 1).

    Parameters
    ----------
    block_size : int
        Block length B >= 1 (B=1 is SB-Kalman; B>1 is BB-Kalman).
    symbol_mode : {'pb_mmse', 'perfect', 'closed_loop'}
        - 'pb_mmse'    : uses open-loop PB-MMSE pre-detected symbols x_data_pb.
        - 'perfect'    : uses perfectly known transmitted symbols x_data_true (GA-BB-Kalman).
        - 'closed_loop': uses causal block-by-block Kalman-prior MMSE symbol detection.
    return_symbols : bool
        If True, returns `(h_hat_all, syms_hat)` where `syms_hat` has shape `[N, S_d]`.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if symbol_mode not in ("pb_mmse", "perfect", "closed_loop"):
        raise ValueError(f"Unsupported symbol_mode: {symbol_mode!r}")

    cdtype = torch.complex128
    device = y_tilde.device
    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]

    y64 = y_tilde.to(cdtype)
    xd_true = x_data_true.to(cdtype)
    xd_pb = x_data_pb.to(cdtype)
    xi = constellation.to(device=device, dtype=cdtype)
    sig2 = sigma_n2.to(torch.float64)

    # Step 1: Full-frame observation Doppler pre-compensation using Stage-1 nu_hat_PB
    nu_pb = stage1.nu_hat_hz.to(torch.float64)
    t_all = torch.arange(1, S_tot + 1, device=device, dtype=torch.float64) * T_sd
    phase_pos = torch.exp(1j * 2.0 * math.pi * nu_pb[:, None] * t_all[None, :])
    y_comp = y64 * phase_pos.conj()

    # Step 2: Quasi-static compensated-domain state model A = I
    q_base = _analytical_step_q_base(sigma_n2, S, T_sd)
    h_hat_T = stage1.alpha_hat.to(cdtype).view(N, 1, 1)
    P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)
    A_eye = torch.ones((N, 1, 1), device=device, dtype=cdtype)

    chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
    sym_chunks = []
    for start in range(S, S_tot, block_size):
        end = min(start + block_size, S_tot)
        b_len = end - start
        Y_comp_blk = y_comp[:, start:end].unsqueeze(-1)

        eff_step = (0.5 * S + 0.5 * b_len) if start == S else float(b_len)
        Q_use = (q_base * (eff_step ** 2)).clamp_min(1e-6).to(cdtype).view(N, 1, 1)
        R_blk = torch.eye(b_len, device=device, dtype=cdtype).unsqueeze(0) * sig2.view(N, 1, 1)

        d0, d1 = start - S, end - S
        if symbol_mode == "perfect":
            x_blk = xd_true[:, d0:d1]
        elif symbol_mode == "pb_mmse":
            x_blk = xd_pb[:, d0:d1]
        else:
            h_prior = h_hat_T.squeeze(-1)
            x_eq = (h_prior.conj() / (h_prior.abs().square() + sig2[:, None])) * y_comp[:, start:end]
            x_blk = xi[(x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]
        sym_chunks.append(x_blk)

        h_hat_T, P_curr, _, _, _ = kalman_step(
            h_hat_T, P_curr, Y_comp_blk, x_blk.unsqueeze(-1), A_eye, Q_use, R_blk
        )
        chunks.append(h_hat_T.squeeze(-1) * phase_pos[:, start:end])

    h_out = torch.cat(chunks, dim=1).to(y_tilde.dtype)
    if return_symbols:
        syms_out = torch.cat(sym_chunks, dim=1).to(y_tilde.dtype)
        return h_out, syms_out
    return h_out


def run_hypothesis_ablation(
    cfg: Paper2Config,
    device: str,
    num_frames: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> Dict[str, np.ndarray]:
    """Execute controlled Group 1 vs. Group 2 Kalman Doppler hypothesis + Exp-2C vs. EM benchmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_batches = max(1, (num_frames + batch_size - 1) // batch_size)
    total_frames = num_batches * batch_size
    total_links = total_frames * cfg.num_ut
    S = cfg.num_pilots
    S_tot = cfg.frame_length
    T_sd = cfg.ofdm_symbol_duration_s

    print("=" * 82)
    print(f"Kalman Doppler Hypothesis & Exp-2C vs. Soft-EM Benchmark ({cfg.channel_backend})")
    print(f"Device={device} | M={cfg.upa_mx}x{cfg.upa_my}={cfg.num_rx_ant} UPA, K={cfg.num_ut} UTs | "
          f"S={S} ZC pilots, S_tot={S_tot}, 16-QAM")
    print(f"Monte Carlo={total_frames} frames ({total_links} UT links) / SNR")
    print("=" * 82)

    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(S, S_tot, T_sd, ch.xi_16qam, device=device)
    batches = [ch.sample_batch(batch_size) for _ in range(num_batches)]

    snr_list = list(cfg.snr_db_list)
    n_snr = len(snr_list)

    keys = [
        "nmse_pb_mmse",
        "nmse_dd_mmse",
        "nmse_em_1it",
        "nmse_em_3it",
        "nmse_em_5it",
        "nmse_em",
        # Group 1: Raw y, SB-Kalman (B=1) ONLY
        "nmse_g1_A_eye_pb",
        "nmse_g1_A_eye_ga",
        "nmse_g1_A_eye_smallQ_ga",
        "nmse_g1_A_rot_pb",
        "nmse_g1_A_rot_ga",
        # Group 2: Pre-compensated y, SB/BB-Kalman (A = I)
        "nmse_g2_b1_pb",
        "nmse_g2_b1_ga",
        "nmse_g2_b3_pb",
        "nmse_g2_b5_pb",
        "nmse_g2_b3_ga",
        "nmse_g2_b5_ga",
        # Closed-Loop Exp-2C-CL across B = 1, 2, 3, 5
        "nmse_g2_b1_closed",
        "nmse_g2_b2_closed",
        "nmse_g2_b3_closed",
        "nmse_g2_b5_closed",
        # Downstream 16-QAM Uncoded SER comparisons
        "ser_perfect_csi",
        "ser_pb_openloop",
        "ser_dd_mmse",
        "ser_em_1it",
        "ser_em_3it",
        "ser_em_5it",
        "ser_em_10it",
        "ser_g2_b1_closed",
        "ser_g2_b2_closed",
        "ser_g2_b3_closed",
        "ser_g2_b5_closed",
    ]
    acc: Dict[str, np.ndarray] = {k: np.zeros(n_snr, dtype=np.float64) for k in keys}
    max_equiv_diff_pb = 0.0
    max_equiv_diff_ga = 0.0

    # Per-symbol NMSE trajectory at SNR = 5.0 dB
    sym_keys = [
        "pb_mmse",
        "g1_A_eye_pb",
        "g1_A_eye_ga",
        "g1_A_rot_pb",
        "g1_A_rot_ga",
        "g2_b3_pb",
        "g2_b3_ga",
        "g2_b3_closed",
    ]
    sym_nmse_5db: Dict[str, np.ndarray] = {k: np.zeros(S_tot, dtype=np.float64) for k in sym_keys}

    for s_idx, snr_db in enumerate(snr_list):
        is_5db = abs(snr_db - 5.0) < 1e-6
        for batch in batches:
            N = batch.h_true.shape[0] * batch.h_true.shape[1]
            h_ref = batch.h_true.reshape(N, S_tot)
            xp = batch.x_pilots.reshape(N, S)
            xd = batch.x_data.reshape(N, cfg.num_data_symbols)

            yt, s2 = ch.add_awgn_and_decouple(batch, snr_db)
            yf = yt.reshape(N, S_tot)
            yd = yf[:, S:]
            s2f = s2.reshape(N)

            # Shared Stage-1 PB-MMSE front-end & open-loop pre-detected 16-QAM symbols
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

            # Group 1: Raw y, SB-Kalman (B=1) ONLY
            h_g1_eye_pb = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "pb_mmse", 2.0)
            h_g1_eye_ga = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 2.0)
            h_g1_eye_sq_ga = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, False, "perfect", 0.01)
            h_g1_rot_pb = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, True, "pb_mmse")
            h_g1_rot_ga = run_group1_raw_y_sb_kalman(yf, xp, xd, xd_pb, st1, s2f, T_sd, True, "perfect")

            # Group 2: Pre-compensated y, SB/BB-Kalman (A = I)
            h_g2_b1_pb = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 1, "pb_mmse")
            h_g2_b1_ga = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 1, "perfect")
            h_g2_b3_pb = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "pb_mmse")
            h_g2_b5_pb = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 5, "pb_mmse")
            h_g2_b3_ga = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "perfect")
            h_g2_b5_ga = run_group2_comp_y_bb_kalman(yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 5, "perfect")

            # Closed-Loop Exp-2C-CL (B = 1, 2, 3, 5) returning strictly causal online symbols
            h_g2_b1_cl, xd_cl_b1 = run_group2_comp_y_bb_kalman(
                yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 1, "closed_loop", return_symbols=True
            )
            h_g2_b2_cl, xd_cl_b2 = run_group2_comp_y_bb_kalman(
                yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 2, "closed_loop", return_symbols=True
            )
            h_g2_b3_cl, xd_cl_b3 = run_group2_comp_y_bb_kalman(
                yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 3, "closed_loop", return_symbols=True
            )
            h_g2_b5_cl, xd_cl_b5 = run_group2_comp_y_bb_kalman(
                yf, xp, xd, xd_pb, st1, s2f, ch.xi_16qam, T_sd, 5, "closed_loop", return_symbols=True
            )

            max_equiv_diff_pb = max(max_equiv_diff_pb, float((h_g1_rot_pb - h_g2_b1_pb).abs().max().item()))
            max_equiv_diff_ga = max(max_equiv_diff_ga, float((h_g1_rot_ga - h_g2_b1_ga).abs().max().item()))

            nmse_pairs = [
                ("nmse_pb_mmse", st1.h_pred_all),
                ("nmse_dd_mmse", res_dd.h_hat_all),
                ("nmse_em_1it", h_em1),
                ("nmse_em_3it", h_em3),
                ("nmse_em_5it", h_em5),
                ("nmse_em", res_em.h_hat_all),
                ("nmse_g1_A_eye_pb", h_g1_eye_pb),
                ("nmse_g1_A_eye_ga", h_g1_eye_ga),
                ("nmse_g1_A_eye_smallQ_ga", h_g1_eye_sq_ga),
                ("nmse_g1_A_rot_pb", h_g1_rot_pb),
                ("nmse_g1_A_rot_ga", h_g1_rot_ga),
                ("nmse_g2_b1_pb", h_g2_b1_pb),
                ("nmse_g2_b1_ga", h_g2_b1_ga),
                ("nmse_g2_b3_pb", h_g2_b3_pb),
                ("nmse_g2_b5_pb", h_g2_b5_pb),
                ("nmse_g2_b3_ga", h_g2_b3_ga),
                ("nmse_g2_b5_ga", h_g2_b5_ga),
                ("nmse_g2_b1_closed", h_g2_b1_cl),
                ("nmse_g2_b2_closed", h_g2_b2_cl),
                ("nmse_g2_b3_closed", h_g2_b3_cl),
                ("nmse_g2_b5_closed", h_g2_b5_cl),
            ]
            for k, h_est in nmse_pairs:
                acc[k][s_idx] += compute_nmse(h_ref, h_est) / num_batches

            ser_pairs = [
                ("ser_perfect_csi", xd_perf),
                ("ser_pb_openloop", xd_pb),
                ("ser_dd_mmse", xd_dd),
                ("ser_em_1it", xd_em1),
                ("ser_em_3it", xd_em3),
                ("ser_em_5it", xd_em5),
                ("ser_em_10it", xd_em10),
                ("ser_g2_b1_closed", xd_cl_b1),
                ("ser_g2_b2_closed", xd_cl_b2),
                ("ser_g2_b3_closed", xd_cl_b3),
                ("ser_g2_b5_closed", xd_cl_b5),
            ]
            for k, x_est in ser_pairs:
                acc[k][s_idx] += _compute_ser(xd, x_est) / num_batches

            if is_5db:
                sym_pairs = [
                    ("pb_mmse", st1.h_pred_all),
                    ("g1_A_eye_pb", h_g1_eye_pb),
                    ("g1_A_eye_ga", h_g1_eye_ga),
                    ("g1_A_rot_pb", h_g1_rot_pb),
                    ("g1_A_rot_ga", h_g1_rot_ga),
                    ("g2_b3_pb", h_g2_b3_pb),
                    ("g2_b3_ga", h_g2_b3_ga),
                    ("g2_b3_closed", h_g2_b3_cl),
                ]
                for sk, h_est in sym_pairs:
                    sym_nmse_5db[sk] += _per_symbol_nmse(h_ref, h_est) / num_batches

        print(
            f"  SNR={snr_db:4.1f} dB | Exp-2C(B=3) NMSE/SER={acc['nmse_g2_b3_closed'][s_idx]:.4f}/"
            f"{acc['ser_g2_b3_closed'][s_idx]:.2e} | Soft-EM(10it) NMSE/SER={acc['nmse_em'][s_idx]:.4f}/"
            f"{acc['ser_em_10it'][s_idx]:.2e}"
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
    xd_pb_rt = _detect_pb_mmse_symbols(yf_rt, st1_rt, s2f_rt, ch.xi_16qam, S)

    # Warm-up pass
    _ = est.stage1_pb_mmse(yf_rt, xp_rt, s2f_rt)
    _ = est.stage2_dd_mmse(yf_rt, xp_rt, st1_rt, s2f_rt)
    _ = est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=10)
    for b_w in (1, 2, 3, 5):
        _ = run_group2_comp_y_bb_kalman(yf_rt, xp_rt, xd_rt, xd_pb_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, b_w, "closed_loop")

    n_rep = 8

    def _bench_ms_per_frame(fn) -> float:
        _sync_device(device)
        t_start = time.perf_counter()
        for _ in range(n_rep):
            fn()
        _sync_device(device)
        return (time.perf_counter() - t_start) * 1e3 / float(n_rep * batch_size)

    rt_stage1 = _bench_ms_per_frame(lambda: est.stage1_pb_mmse(yf_rt, xp_rt, s2f_rt))
    rt_dd = _bench_ms_per_frame(lambda: est.stage2_dd_mmse(yf_rt, xp_rt, st1_rt, s2f_rt))
    rt_em1 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=1))
    rt_em3 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=3))
    rt_em5 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=5))
    rt_em10 = _bench_ms_per_frame(lambda: est.stage2_em(yf_rt, xp_rt, st1_rt, s2f_rt, num_iters=10))
    rt_cl_b1 = _bench_ms_per_frame(
        lambda: run_group2_comp_y_bb_kalman(yf_rt, xp_rt, xd_rt, xd_pb_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, 1, "closed_loop")
    )
    rt_cl_b2 = _bench_ms_per_frame(
        lambda: run_group2_comp_y_bb_kalman(yf_rt, xp_rt, xd_rt, xd_pb_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, 2, "closed_loop")
    )
    rt_cl_b3 = _bench_ms_per_frame(
        lambda: run_group2_comp_y_bb_kalman(yf_rt, xp_rt, xd_rt, xd_pb_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, 3, "closed_loop")
    )
    rt_cl_b5 = _bench_ms_per_frame(
        lambda: run_group2_comp_y_bb_kalman(yf_rt, xp_rt, xd_rt, xd_pb_rt, st1_rt, s2f_rt, ch.xi_16qam, T_sd, 5, "closed_loop")
    )

    print(
        f"  Runtime / 10-UT frame ({device}): Stage1={rt_stage1:.2f} ms | "
        f"Exp-2C(B=5/3/2/1) Stage2={rt_cl_b5:.2f}/{rt_cl_b3:.2f}/{rt_cl_b2:.2f}/{rt_cl_b1:.2f} ms | "
        f"DD-MMSE={rt_dd:.2f} ms | Soft-EM(1/3/5/10it)={rt_em1:.2f}/{rt_em3:.2f}/{rt_em5:.2f}/{rt_em10:.2f} ms"
    )
    print(
        f"  Unitary equivalence check (B=1, G1 A=rot vs G2 y_comp A=I): "
        f"max|diff|_PB = {max_equiv_diff_pb:.2e}, max|diff|_GA = {max_equiv_diff_ga:.2e}"
    )

    out_dict: Dict[str, np.ndarray] = {
        "snr_db": np.array(snr_list, dtype=np.float64),
        "max_equiv_diff_pb": np.array(max_equiv_diff_pb),
        "max_equiv_diff_ga": np.array(max_equiv_diff_ga),
        "rt_ms_stage1": np.array(rt_stage1),
        "rt_ms_dd": np.array(rt_dd),
        "rt_ms_em1": np.array(rt_em1),
        "rt_ms_em3": np.array(rt_em3),
        "rt_ms_em5": np.array(rt_em5),
        "rt_ms_em10": np.array(rt_em10),
        "rt_ms_cl_b1": np.array(rt_cl_b1),
        "rt_ms_cl_b2": np.array(rt_cl_b2),
        "rt_ms_cl_b3": np.array(rt_cl_b3),
        "rt_ms_cl_b5": np.array(rt_cl_b5),
        **acc,
        **{f"sym5db_{k}": v for k, v in sym_nmse_5db.items()},
    }

    _write_summary_files(out_dict, out_dir, cfg, total_links, device)
    plot_hypothesis_figures(out_dict, out_dir, cfg, device=device)
    return out_dict


def _write_summary_files(
    res: Dict[str, np.ndarray],
    out_dir: Path,
    cfg: Paper2Config,
    total_links: int,
    device: str,
) -> None:
    snr_arr = res["snr_db"]
    csv_cols = [
        "snr_db",
        "nmse_pb_mmse",
        "nmse_dd_mmse",
        "nmse_em_1it",
        "nmse_em_3it",
        "nmse_em_5it",
        "nmse_em",
        "nmse_g1_A_eye_pb",
        "nmse_g1_A_eye_ga",
        "nmse_g1_A_eye_smallQ_ga",
        "nmse_g1_A_rot_pb",
        "nmse_g1_A_rot_ga",
        "nmse_g2_b1_pb",
        "nmse_g2_b1_ga",
        "nmse_g2_b3_pb",
        "nmse_g2_b5_pb",
        "nmse_g2_b3_ga",
        "nmse_g2_b5_ga",
        "nmse_g2_b1_closed",
        "nmse_g2_b2_closed",
        "nmse_g2_b3_closed",
        "nmse_g2_b5_closed",
        "ser_perfect_csi",
        "ser_pb_openloop",
        "ser_dd_mmse",
        "ser_em_1it",
        "ser_em_3it",
        "ser_em_5it",
        "ser_em_10it",
        "ser_g2_b1_closed",
        "ser_g2_b2_closed",
        "ser_g2_b3_closed",
        "ser_g2_b5_closed",
    ]
    csv_lines = [",".join(csv_cols)]
    md_lines = [
        f"# Kalman Doppler Hypothesis & Controlled Ablation Summary (`{cfg.channel_backend}`, {total_links} UT links/SNR, {device})",
        "",
        "| SNR (dB) | `Ref-Stage1` (PB-MMSE) | `Exp-1A-PB` (`A=I`, PB) | `Exp-1A-GA` (`A=I`, GA) | `Exp-1B-PB` (`A=rot`, PB) | `Exp-1B-GA` (`A=rot`, GA) | `Exp-2A-PB` (`B=3`, PB) | `Exp-2B-GA` (`B=3`, GA) | `Exp-2C-CL` (`B=3`, Closed-Loop) | `Ref-Stage2B` (Soft-EM 10it) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s_db in enumerate(snr_arr):
        csv_lines.append(",".join(f"{res[c][i]:.6f}" if c != "snr_db" else f"{s_db:.1f}" for c in csv_cols))
        md_lines.append(
            f"| {s_db:4.1f} | {res['nmse_pb_mmse'][i]:.4f} | "
            f"{res['nmse_g1_A_eye_pb'][i]:.4f} | {res['nmse_g1_A_eye_ga'][i]:.4f} | "
            f"**{res['nmse_g1_A_rot_pb'][i]:.4f}** | **{res['nmse_g1_A_rot_ga'][i]:.4f}** | "
            f"{res['nmse_g2_b3_pb'][i]:.4f} | **{res['nmse_g2_b3_ga'][i]:.4f}** | "
            f"**{res['nmse_g2_b3_closed'][i]:.4f}** | {res['nmse_em'][i]:.4f} |"
        )
    (out_dir / "kalman_hypothesis_summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "kalman_hypothesis_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Dedicated Exp-2C-CL vs. Soft-EM (NMSE + SER + Runtime) comparison summary
    rt_s1 = float(res["rt_ms_stage1"])
    em_cmp_lines = [
        f"# Closed-Loop Kalman (`Exp-2C-CL`) vs. Soft-Decision EM (`Ref-Stage2B`) — NMSE, 16-QAM SER & Runtime (`{cfg.channel_backend}`, {total_links} UT links/SNR, {device})",
        "",
        "## 1. NMSE & Uncoded 16-QAM SER Across SNR",
        "",
        "| SNR (dB) | `Exp-2C-CL B=1` NMSE | `Exp-2C-CL B=3` NMSE | `Exp-2C-CL B=5` NMSE | `Soft-EM 3it` NMSE | `Soft-EM 10it` NMSE | `Perfect CSI` SER | `Exp-2C-CL B=1` SER | `Exp-2C-CL B=3` SER | `Exp-2C-CL B=5` SER | `Soft-EM 3it` SER | `Soft-EM 10it` SER |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, s_db in enumerate(snr_arr):
        em_cmp_lines.append(
            f"| {s_db:4.1f} | {res['nmse_g2_b1_closed'][i]:.4f} | **{res['nmse_g2_b3_closed'][i]:.4f}** | "
            f"{res['nmse_g2_b5_closed'][i]:.4f} | {res['nmse_em_3it'][i]:.4f} | **{res['nmse_em'][i]:.4f}** | "
            f"{res['ser_perfect_csi'][i]:.2e} | {res['ser_g2_b1_closed'][i]:.2e} | **{res['ser_g2_b3_closed'][i]:.2e}** | "
            f"{res['ser_g2_b5_closed'][i]:.2e} | {res['ser_em_3it'][i]:.2e} | **{res['ser_em_10it'][i]:.2e}** |"
        )
    rt_em10_tot = rt_s1 + float(res["rt_ms_em10"])
    em_cmp_lines.extend([
        "",
        f"## 2. Wall-Clock Runtime per 10-UT Frame ({device})",
        "",
        "| Method | Shared Stage-1 (ms) | Stage-2 Tracking / Refinement (ms) | End-to-End Total (ms) | Speedup vs. `Soft-EM (10 iters)` | Streaming / Buffering Latency |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| `[Exp-2C-CL, B=5]` | {rt_s1:.2f} | {float(res['rt_ms_cl_b5']):.2f} | **{rt_s1 + float(res['rt_ms_cl_b5']):.2f}** | **{rt_em10_tot / (rt_s1 + float(res['rt_ms_cl_b5'])):.1f}x** | Causal online (every 5 syms = 0.089 ms) |",
        f"| `[Exp-2C-CL, B=3]` | {rt_s1:.2f} | {float(res['rt_ms_cl_b3']):.2f} | **{rt_s1 + float(res['rt_ms_cl_b3']):.2f}** | **{rt_em10_tot / (rt_s1 + float(res['rt_ms_cl_b3'])):.1f}x** | Causal online (every 3 syms = 0.054 ms) |",
        f"| `[Exp-2C-CL, B=2]` | {rt_s1:.2f} | {float(res['rt_ms_cl_b2']):.2f} | **{rt_s1 + float(res['rt_ms_cl_b2']):.2f}** | **{rt_em10_tot / (rt_s1 + float(res['rt_ms_cl_b2'])):.1f}x** | Causal online (every 2 syms = 0.036 ms) |",
        f"| `[Exp-2C-CL, B=1]` | {rt_s1:.2f} | {float(res['rt_ms_cl_b1']):.2f} | **{rt_s1 + float(res['rt_ms_cl_b1']):.2f}** | **{rt_em10_tot / (rt_s1 + float(res['rt_ms_cl_b1'])):.1f}x** | Causal online (every 1 sym = 0.018 ms) |",
        f"| `[Ref-Stage2A] DD-MMSE` | {rt_s1:.2f} | {float(res['rt_ms_dd']):.2f} | {rt_s1 + float(res['rt_ms_dd']):.2f} | {rt_em10_tot / (rt_s1 + float(res['rt_ms_dd'])):.1f}x | Non-causal full-frame wait (90 syms = 1.61 ms) |",
        f"| `[Ref-Stage2B] Soft-EM (1 iter)` | {rt_s1:.2f} | {float(res['rt_ms_em1']):.2f} | {rt_s1 + float(res['rt_ms_em1']):.2f} | {rt_em10_tot / (rt_s1 + float(res['rt_ms_em1'])):.1f}x | Non-causal full-frame wait (90 syms = 1.61 ms) |",
        f"| `[Ref-Stage2B] Soft-EM (3 iters)` | {rt_s1:.2f} | {float(res['rt_ms_em3']):.2f} | {rt_s1 + float(res['rt_ms_em3']):.2f} | {rt_em10_tot / (rt_s1 + float(res['rt_ms_em3'])):.1f}x | Non-causal full-frame wait (90 syms = 1.61 ms) |",
        f"| `[Ref-Stage2B] Soft-EM (5 iters)` | {rt_s1:.2f} | {float(res['rt_ms_em5']):.2f} | {rt_s1 + float(res['rt_ms_em5']):.2f} | {rt_em10_tot / (rt_s1 + float(res['rt_ms_em5'])):.1f}x | Non-causal full-frame wait (90 syms = 1.61 ms) |",
        f"| `[Ref-Stage2B] Soft-EM (10 iters)` | {rt_s1:.2f} | {float(res['rt_ms_em10']):.2f} | **{rt_em10_tot:.2f}** | 1.0x | Non-causal full-frame wait (90 syms = 1.61 ms) |",
    ])
    (out_dir / "exp2c_vs_em_comparison.md").write_text("\n".join(em_cmp_lines) + "\n", encoding="utf-8")


def plot_hypothesis_figures(
    res: Dict[str, np.ndarray], out_dir: Path, cfg: Paper2Config, device: str = "cpu"
) -> None:
    """Render Figure 1 (Exp-1A vs Exp-1B), Figure 2 (Exp-2 vs Exp-1), and Figure 3 (Exp-2C-CL vs Soft-EM)."""
    snr = res["snr_db"]
    S = cfg.num_pilots
    S_tot = cfg.frame_length

    # =========================================================================
    # Figure 1 (1x2): Group 1 — Raw-y SB-Kalman (B=1): Exp-1A (A = I) vs. Exp-1B (A = exp(j2πν̂T))
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=180)

    def _plot_g1(ax, is_log: bool) -> None:
        fn = ax.semilogy if is_log else ax.plot
        fn(snr, res["nmse_g1_A_eye_pb"], color="#a65628", ls="--", marker="x", lw=2.1, ms=5.8,
           label="[Exp-1A-PB] Raw-y SB (B=1, A = I, PB-MMSE Syms)")
        fn(snr, res["nmse_pb_mmse"], color="#d4a017", ls="-.", marker="^", lw=2.1, ms=5.5,
           label="[Ref-Stage1] PB-MMSE + Phase-Time LS")
        fn(snr, res["nmse_g1_A_rot_pb"], color="#1f77b4", ls="-", marker="o", lw=2.2, ms=5.3,
           label="[Exp-1B-PB] Raw-y SB (B=1, A = exp(j2πν̂T), PB-MMSE Syms)")
        fn(snr, res["nmse_g1_A_eye_ga"], color="#9467bd", ls=":", marker="P", lw=2.2, ms=5.8,
           label="[Exp-1A-GA] Raw-y SB (B=1, A = I, Perfect Syms)")
        fn(snr, res["nmse_em"], color="#e31a8c", ls="-", marker="s", lw=2.3, ms=5.3,
           label="[Ref-Stage2B] Soft-Decision EM + Legendre (10 iters)")
        fn(snr, res["nmse_g1_A_rot_ga"], color="#00a8b5", ls="-", marker="v", lw=2.4, ms=5.7,
           label="[Exp-1B-GA] Raw-y SB (B=1, A = exp(j2πν̂T), Perfect Syms)")
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both" if is_log else "major", linestyle="--", alpha=0.45)

    _plot_g1(axes1[0], is_log=True)
    axes1[0].set_title("(a) Group 1 (Raw-y, B=1): Exp-1A (A = I) vs. Exp-1B (Doppler A) — Log Y")
    axes1[0].set_ylabel("Channel NMSE (Log Scale)")
    axes1[0].set_ylim(1e-4, 1.0)
    axes1[0].legend(fontsize=7.3, loc="lower left")

    _plot_g1(axes1[1], is_log=False)
    axes1[1].set_title("(b) Group 1 (Raw-y, B=1): Exp-1A (A = I) vs. Exp-1B (Doppler A) — Linear Y")
    axes1[1].set_ylabel("Channel NMSE (Linear Scale)")
    axes1[1].set_ylim(-0.015, 0.58)
    axes1[1].legend(fontsize=7.1, loc="upper right")

    # Zoomed linear inset for 0..10 dB on Panel (b) placed cleanly above all curves for SNR >= 2.5 dB
    ax1_in = axes1[1].inset_axes([0.46, 0.30, 0.50, 0.30])
    m0 = snr >= 0.0
    ax1_in.plot(snr[m0], res["nmse_g1_A_eye_pb"][m0], color="#a65628", ls="--", marker="x", lw=1.6, ms=4.2)
    ax1_in.plot(snr[m0], res["nmse_pb_mmse"][m0], color="#d4a017", ls="-.", marker="^", lw=1.6, ms=4.0)
    ax1_in.plot(snr[m0], res["nmse_g1_A_rot_pb"][m0], color="#1f77b4", ls="-", marker="o", lw=1.7, ms=4.0)
    ax1_in.plot(snr[m0], res["nmse_g1_A_eye_ga"][m0], color="#9467bd", ls=":", marker="P", lw=1.7, ms=4.2)
    ax1_in.plot(snr[m0], res["nmse_em"][m0], color="#e31a8c", ls="-", marker="s", lw=1.8, ms=4.0)
    ax1_in.plot(snr[m0], res["nmse_g1_A_rot_ga"][m0], color="#00a8b5", ls="-", marker="v", lw=1.9, ms=4.2)
    ax1_in.set_ylim(-0.004, 0.24)
    ax1_in.set_xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ax1_in.set_title("Linear Zoom (0–10 dB)", fontsize=7.5, pad=2.0)
    ax1_in.tick_params(labelsize=7.0)
    ax1_in.grid(True, linestyle=":", alpha=0.5)

    fig1.suptitle(
        f"Group 1 Verification (Exp-1A vs. Exp-1B) — Raw-y SB-Kalman (B=1): State Transition Without vs. With Doppler ({cfg.channel_backend})",
        fontsize=11.1, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig1.savefig(out_dir / "kalman_hypothesis_fig1_transition_A.png", dpi=180)
    plt.close(fig1)

    # =========================================================================
    # Figure 2 (1x3): Group 2 (Exp-2A / Exp-2B / Exp-2C: Comp-y + BB-Kalman A=I) vs. Group 1
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(18.6, 5.6), dpi=180)

    # Panel (a): PB-MMSE Pre-Detected Symbols (Exp-1A-PB, Exp-1B-PB, Exp-2A-PB) + Closed-Loop (Exp-2C-CL)
    axes2[0].semilogy(snr, res["nmse_g1_A_eye_pb"], color="#a65628", ls="--", marker="x", lw=2.0, ms=5.6,
                      label="[Exp-1A-PB] Raw-y SB (B=1, A = I, PB-MMSE Syms)")
    axes2[0].semilogy(snr, res["nmse_pb_mmse"], color="#d4a017", ls="-.", marker="^", lw=2.0, ms=5.2,
                      label="[Ref-Stage1] PB-MMSE + Phase-Time LS")
    axes2[0].semilogy(snr, res["nmse_g1_A_rot_pb"], color="#1f77b4", ls="-", marker="o", lw=2.3, ms=5.5,
                      label="[Exp-1B-PB] Raw-y SB (B=1, A = exp(j2πν̂T), PB Syms)")
    axes2[0].semilogy(snr, res["nmse_g2_b1_pb"], color="#00a8b5", ls=":", marker="d", lw=2.2, ms=5.0,
                      label="[Exp-2A-PB, B=1] Comp-y SB (A = I, PB-MMSE Syms)")
    axes2[0].semilogy(snr, res["nmse_g2_b3_pb"], color="#2ca02c", ls="--", marker="^", lw=2.1, ms=5.3,
                      label="[Exp-2A-PB, B=3] Comp-y BB (A = I, PB-MMSE Syms)")
    axes2[0].semilogy(snr, res["nmse_g2_b5_pb"], color="#ff7f0e", ls="-.", marker="p", lw=2.0, ms=5.4,
                      label="[Exp-2A-PB, B=5] Comp-y BB (A = I, PB-MMSE Syms)")
    axes2[0].semilogy(snr, res["nmse_g2_b3_closed"], color="#d62728", ls="-", marker="*", lw=2.3, ms=6.8,
                      label="[Exp-2C-CL, B=3] Comp-y BB (A = I, Closed-Loop Syms)")
    axes2[0].set_title("(a) PB-MMSE Symbols (Exp-2A-PB) vs. Closed-Loop (Exp-2C-CL)")
    axes2[0].set_xlabel("SNR (dB)")
    axes2[0].set_ylabel("Channel NMSE (Log Scale)")
    axes2[0].set_ylim(3e-4, 1.0)
    axes2[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[0].legend(fontsize=6.9, loc="lower left")

    # Panel (b): Perfectly Known Symbols (Exp-1A-GA, Exp-1B-GA, Exp-2B-GA)
    axes2[1].semilogy(snr, res["nmse_g1_A_eye_ga"], color="#9467bd", ls=":", marker="P", lw=2.2, ms=5.8,
                      label="[Exp-1A-GA] Raw-y SB (B=1, A = I, Perfect Syms)")
    axes2[1].semilogy(snr, res["nmse_dd_mmse"], color="#5e3c99", ls="-.", marker="h", lw=1.9, ms=5.1,
                      label="[Ref-Stage2A] DD-MMSE + Legendre")
    axes2[1].semilogy(snr, res["nmse_em"], color="#e31a8c", ls="-", marker="s", lw=2.1, ms=5.1,
                      label="[Ref-Stage2B] Soft-Decision EM + Legendre (10 iters)")
    axes2[1].semilogy(snr, res["nmse_g1_A_rot_ga"], color="#1f77b4", ls="-", marker="v", lw=2.3, ms=5.5,
                      label="[Exp-1B-GA] Raw-y SB (B=1, A = exp(j2πν̂T), Perfect Syms)")
    axes2[1].semilogy(snr, res["nmse_g2_b1_ga"], color="#00a8b5", ls=":", marker="d", lw=2.2, ms=5.0,
                      label="[Exp-2B-GA, B=1] Comp-y SB (A = I, Perfect Syms)")
    axes2[1].semilogy(snr, res["nmse_g2_b3_ga"], color="#2ca02c", ls="--", marker="^", lw=2.2, ms=5.3,
                      label="[Exp-2B-GA, B=3] Comp-y BB (A = I, Perfect Syms)")
    axes2[1].semilogy(snr, res["nmse_g2_b5_ga"], color="#ff7f0e", ls="-.", marker="p", lw=2.0, ms=5.4,
                      label="[Exp-2B-GA, B=5] Comp-y BB (A = I, Perfect Syms)")
    axes2[1].set_title("(b) Perfectly Known Symbols (Exp-1A/1B-GA vs. Exp-2B-GA)")
    axes2[1].set_xlabel("SNR (dB)")
    axes2[1].set_ylabel("Channel NMSE (Log Scale)")
    axes2[1].set_ylim(1e-4, 1.0)
    axes2[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[1].legend(fontsize=6.9, loc="lower left")

    # Panel (c): Intra-Frame Per-Symbol NMSE Evolution (s = 1..90) at SNR = 5 dB
    sym_idx = np.arange(1, S_tot + 1)
    axes2[2].axvspan(1, S, color="#fff3cd", alpha=0.55, label=f"Pilot Window (s=1..{S})")
    axes2[2].axvline(S + 0.5, color="#d4a017", ls="--", lw=1.3)
    axes2[2].semilogy(sym_idx, res["sym5db_g1_A_eye_pb"], color="#a65628", ls="--", lw=1.9,
                      label="[Exp-1A-PB] Raw-y SB (A = I, PB Syms)")
    axes2[2].semilogy(sym_idx, res["sym5db_pb_mmse"], color="#d4a017", ls="-.", lw=2.0,
                      label="[Ref-Stage1] PB-MMSE Open-Loop")
    axes2[2].semilogy(sym_idx, res["sym5db_g2_b3_pb"], color="#1f77b4", ls="-", lw=2.0,
                      label="[Exp-2A-PB, B=3] Comp-y BB (PB Syms)")
    axes2[2].semilogy(sym_idx, res["sym5db_g1_A_eye_ga"], color="#9467bd", ls=":", lw=2.1,
                      label="[Exp-1A-GA] Raw-y SB (A = I, Perfect Syms)")
    axes2[2].semilogy(sym_idx, res["sym5db_g2_b3_closed"], color="#d62728", ls="-", lw=2.3,
                      label="[Exp-2C-CL, B=3] Comp-y BB (Closed-Loop)")
    axes2[2].semilogy(sym_idx, res["sym5db_g2_b3_ga"], color="#2ca02c", ls="--", lw=2.2,
                      label="[Exp-2B-GA, B=3] Comp-y BB (Perfect Syms)")
    axes2[2].set_title("(c) Per-Symbol NMSE Across Frame (SNR = 5 dB)")
    axes2[2].set_xlabel("OFDM Symbol Index (s = 1 .. 90)")
    axes2[2].set_ylabel("Per-Symbol Channel NMSE")
    axes2[2].set_xlim(1, S_tot)
    axes2[2].set_ylim(5e-4, 0.4)
    axes2[2].grid(True, which="both", linestyle="--", alpha=0.45)
    axes2[2].legend(fontsize=6.9, loc="upper left", ncol=1)

    fig2.suptitle(
        f"Group 2 Verification (Exp-2A / Exp-2B / Exp-2C) — Pre-Compensated Observation y + BB-Kalman (A = I) vs. Group 1 ({cfg.channel_backend})",
        fontsize=11.1, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig2.savefig(out_dir / "kalman_hypothesis_fig2_ycomp_bb_kalman.png", dpi=180)
    plt.close(fig2)

    # =========================================================================
    # Figure 3 (1x3): Direct Head-to-Head — Closed-Loop Kalman [Exp-2C-CL] vs. Soft-EM [Ref-Stage2B]
    #                 (a) Channel NMSE vs. SNR, (b) 16-QAM Uncoded SER vs. SNR, (c) Wall-Clock Runtime
    # =========================================================================
    fig3, axes3 = plt.subplots(1, 3, figsize=(18.8, 5.7), dpi=180)

    # Panel (a): Channel NMSE vs. SNR (Exp-2C-CL B=1,3,5 vs. Soft-EM 1,3,10 iters & DD-MMSE)
    axes3[0].semilogy(snr, res["nmse_pb_mmse"], color="#d4a017", ls="-.", marker="^", lw=1.9, ms=5.1,
                      label="[Ref-Stage1] PB-MMSE + Phase-Time LS")
    axes3[0].semilogy(snr, res["nmse_dd_mmse"], color="#5e3c99", ls="-.", marker="h", lw=2.0, ms=5.2,
                      label="[Ref-Stage2A] DD-MMSE + Legendre")
    axes3[0].semilogy(snr, res["nmse_em_1it"], color="#f768a1", ls=":", marker="s", lw=1.9, ms=4.8,
                      label="[Ref-Stage2B] Soft-EM + Legendre (1 iter)")
    axes3[0].semilogy(snr, res["nmse_em_3it"], color="#ae017e", ls="--", marker="D", lw=2.0, ms=4.9,
                      label="[Ref-Stage2B] Soft-EM + Legendre (3 iters)")
    axes3[0].semilogy(snr, res["nmse_em"], color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.5,
                      label="[Ref-Stage2B] Soft-EM + Legendre (10 iters)")
    axes3[0].semilogy(snr, res["nmse_g2_b1_closed"], color="#00a8b5", ls="--", marker="d", lw=2.1, ms=5.2,
                      label="[Exp-2C-CL, B=1] Closed-Loop SB-Kalman")
    axes3[0].semilogy(snr, res["nmse_g2_b3_closed"], color="#d62728", ls="-", marker="*", lw=2.4, ms=7.0,
                      label="[Exp-2C-CL, B=3] Closed-Loop BB-Kalman")
    axes3[0].semilogy(snr, res["nmse_g2_b5_closed"], color="#ff7f0e", ls=":", marker="p", lw=2.1, ms=5.4,
                      label="[Exp-2C-CL, B=5] Closed-Loop BB-Kalman")
    axes3[0].semilogy(snr, res["nmse_g2_b3_ga"], color="#2ca02c", ls="-.", marker="^", lw=1.9, ms=4.9,
                      label="[Exp-2B-GA, B=3] Comp-y GA-BB Bound")
    axes3[0].set_title("(a) Channel NMSE: Closed-Loop Exp-2C-CL vs. Soft-EM")
    axes3[0].set_xlabel("SNR (dB)")
    axes3[0].set_ylabel("Channel NMSE (Log Scale)")
    axes3[0].set_ylim(1e-4, 1.0)
    axes3[0].grid(True, which="both", linestyle="--", alpha=0.45)
    axes3[0].legend(fontsize=6.8, loc="lower left")

    # Panel (b): Uncoded 16-QAM SER vs. SNR (Causal Online Exp-2C-CL vs. Non-Causal Soft-EM)
    def _clip_ser(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(arr, dtype=float), 1e-6, 1.0)

    axes3[1].semilogy(snr, _clip_ser(res["ser_pb_openloop"]), color="#d4a017", ls="-.", marker="^", lw=1.9, ms=5.1,
                      label="[Ref-Stage1] PB-MMSE Open-Loop")
    axes3[1].semilogy(snr, _clip_ser(res["ser_dd_mmse"]), color="#5e3c99", ls="-.", marker="h", lw=2.0, ms=5.2,
                      label="[Ref-Stage2A] DD-MMSE + Legendre")
    axes3[1].semilogy(snr, _clip_ser(res["ser_em_1it"]), color="#f768a1", ls=":", marker="s", lw=1.9, ms=4.8,
                      label="[Ref-Stage2B] Soft-EM (1 iter)")
    axes3[1].semilogy(snr, _clip_ser(res["ser_em_3it"]), color="#ae017e", ls="--", marker="D", lw=2.0, ms=4.9,
                      label="[Ref-Stage2B] Soft-EM (3 iters)")
    axes3[1].semilogy(snr, _clip_ser(res["ser_em_10it"]), color="#e31a8c", ls="-", marker="s", lw=2.4, ms=5.5,
                      label="[Ref-Stage2B] Soft-EM (10 iters)")
    axes3[1].semilogy(snr, _clip_ser(res["ser_g2_b1_closed"]), color="#00a8b5", ls="--", marker="d", lw=2.1, ms=5.2,
                      label="[Exp-2C-CL, B=1] Closed-Loop SB-Kalman")
    axes3[1].semilogy(snr, _clip_ser(res["ser_g2_b3_closed"]), color="#d62728", ls="-", marker="*", lw=2.4, ms=7.0,
                      label="[Exp-2C-CL, B=3] Closed-Loop BB-Kalman")
    axes3[1].semilogy(snr, _clip_ser(res["ser_g2_b5_closed"]), color="#ff7f0e", ls=":", marker="p", lw=2.1, ms=5.4,
                      label="[Exp-2C-CL, B=5] Closed-Loop BB-Kalman")
    axes3[1].semilogy(snr, _clip_ser(res["ser_perfect_csi"]), color="#1f77b4", ls="-.", marker="o", lw=2.2, ms=5.2,
                      label="Perfect CSI (16-QAM Bound)")
    axes3[1].set_title("(b) Uncoded 16-QAM SER: Exp-2C-CL vs. Soft-EM")
    axes3[1].set_xlabel("SNR (dB)")
    axes3[1].set_ylabel("Uncoded 16-QAM SER (Log Scale)")
    axes3[1].set_ylim(1e-5, 1.0)
    axes3[1].grid(True, which="both", linestyle="--", alpha=0.45)
    axes3[1].legend(fontsize=6.9, loc="lower left")

    # Panel (c): End-to-End Runtime per 10-UT Frame (Shared Stage-1 + Stage-2 Tracking/Refinement)
    rt_s1 = float(res["rt_ms_stage1"])
    methods = [
        "[Exp-2C-CL, B=5]\n(Causal Online)",
        "[Exp-2C-CL, B=3]\n(Causal Online)",
        "[Exp-2C-CL, B=2]\n(Causal Online)",
        "[Exp-2C-CL, B=1]\n(Causal Online)",
        "[Ref-Stage2A]\nDD-MMSE",
        "[Ref-Stage2B]\nSoft-EM (1 it)",
        "[Ref-Stage2B]\nSoft-EM (3 it)",
        "[Ref-Stage2B]\nSoft-EM (5 it)",
        "[Ref-Stage2B]\nSoft-EM (10 it)",
    ]
    st2_vals = np.array([
        float(res["rt_ms_cl_b5"]),
        float(res["rt_ms_cl_b3"]),
        float(res["rt_ms_cl_b2"]),
        float(res["rt_ms_cl_b1"]),
        float(res["rt_ms_dd"]),
        float(res["rt_ms_em1"]),
        float(res["rt_ms_em3"]),
        float(res["rt_ms_em5"]),
        float(res["rt_ms_em10"]),
    ])
    bar_colors = [
        "#ff7f0e",
        "#d62728",
        "#2ca02c",
        "#00a8b5",
        "#5e3c99",
        "#f768a1",
        "#c51b8a",
        "#980043",
        "#e31a8c",
    ]
    y_pos = np.arange(len(methods))
    s1_arr = np.full_like(st2_vals, rt_s1)
    tot_vals = s1_arr + st2_vals
    em10_tot = tot_vals[-1]

    axes3[2].barh(y_pos, s1_arr, color="#f0c808", edgecolor="#c29d00", height=0.62,
                  label="Shared Stage-1 (PB-MMSE + LS)")
    axes3[2].barh(y_pos, st2_vals, left=s1_arr, color=bar_colors, height=0.62, alpha=0.92,
                  label="Stage-2 Tracking / EM Iterations")
    axes3[2].set_yticks(y_pos)
    axes3[2].set_yticklabels(methods, fontsize=7.6)
    axes3[2].invert_yaxis()
    axes3[2].set_xlabel(f"Execution Time per 10-UT Frame on {device} (ms)")
    axes3[2].set_title(f"(c) Runtime per 10-UT Frame ({device}) & Speedup vs. EM-10")
    axes3[2].set_xlim(0.0, em10_tot * 1.32)
    axes3[2].grid(True, axis="x", linestyle="--", alpha=0.45)
    axes3[2].legend(fontsize=7.5, loc="upper right")

    for idx_b, tot_v in enumerate(tot_vals):
        spd = em10_tot / max(tot_v, 1e-9)
        axes3[2].text(
            tot_v + em10_tot * 0.018,
            y_pos[idx_b],
            f"{tot_v:.2f} ms ({spd:.1f}x)",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if idx_b in (0, 1, 8) else "normal",
            color="#b30000" if idx_b == 1 else "#1f4e78",
        )

    fig3.suptitle(
        f"Closed-Loop BB-Kalman [Exp-2C-CL] vs. Soft-Decision EM [Ref-Stage2B] — NMSE, 16-QAM SER & Runtime ({cfg.channel_backend})",
        fontsize=11.2, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig3.savefig(out_dir / "kalman_hypothesis_fig3_exp2c_vs_em.png", dpi=180)
    plt.close(fig3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled ablation verifying Kalman state-transition Doppler modeling vs. observation pre-compensation"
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
