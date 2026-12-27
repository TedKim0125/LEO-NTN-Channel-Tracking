"""Paper 2 Channel & Doppler Estimators + Baselines (PyTorch, Vectorized).

Implements all algorithms from Darya & Abdallah (IEEE WCL 2026) and its baselines:
  1. Stage 1 — PB-MMSE + Phase-Time LS Doppler Estimation & Channel Prediction (Eqs. 6-12)
  2. Stage 2A — Decision-Directed MMSE (DD-MMSE) + Legendre Regularization (Algorithm 1, Eqs. 13-17)
  3. Stage 2B — Data-Aided Expectation-Maximization (EM) + Legendre Regularization (Algorithm 2, Eqs. 18-22)
  4. Kalman Channel Tracking Baseline (Paper 1 [4] SB-Kalman B=1 & GA-Kalman, reusing
     `kalman_step` from `leo_channel_tracking.kalman.tracker`, with a future-ready `block_size=B`
     interface for BB-Kalman B > 1 comparisons!)
  5. Doppler Baselines: Correlation-Based `CB [7]` (Vincent et al., IEEE SPL 2023) and
     Subspace `ESPRIT [5]` (Lin et al., IEEE TWC 2024).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..doppler_compensation import (
    build_phase_time_pinv,
    compensate_doppler,
    estimate_doppler_phase_ls,
    reconstruct_doppler,
    unwrap_phase as _unwrap_last,
)
from ..kalman.tracker import kalman_step


@dataclass
class Stage1Result:
    h_pilot_mmse: torch.Tensor   # [N, S] raw pilot PB-MMSE estimates (Eq. 6)
    nu_hat_hz: torch.Tensor      # [N] Stage-1 estimated Doppler [Hz] (Eq. 10)
    alpha_hat: torch.Tensor      # [N] Stage-1 de-rotated complex gain (Eq. 11)
    h_pred_all: torch.Tensor     # [N, S_tot] predicted channel across full frame (Eq. 12)


@dataclass
class EstimatorResult:
    h_hat_all: torch.Tensor      # [N, S_tot] reconstructed full-frame CSI
    nu_hat_hz: torch.Tensor      # [N] final Doppler estimate [Hz]
    syms_hat: Optional[torch.Tensor] = None  # [N, S_d] hard detected 16-QAM data symbols
    h_iter_history: Optional[List[torch.Tensor]] = None   # per-iteration CSI (EM Fig. 1a)
    nu_iter_history: Optional[List[torch.Tensor]] = None  # per-iteration Doppler (EM)
    h_prior_data: Optional[torch.Tensor] = None  # Native channel before each data decision


def make_legendre_projector(frame_length: int, device: str) -> torch.Tensor:
    """Construct Paper 2 Eqs. (15)-(16) rank-2 orthonormal Legendre projector psi @ psi^T."""
    s = torch.arange(1, frame_length + 1, device=device, dtype=torch.float64)
    p0 = torch.ones_like(s) / math.sqrt(float(frame_length))
    denom = math.sqrt(frame_length * (frame_length + 1.0) / (3.0 * (frame_length - 1.0)))
    p1 = (1.0 - 2.0 * (s - 1.0) / (frame_length - 1.0)) / denom
    psi = torch.stack([p0, p1], dim=-1)  # [S_tot, 2]
    return (psi @ psi.T).to(torch.complex128)  # [S_tot, S_tot]


class Paper2Estimators:
    """Vectorized PyTorch implementation of Paper 2 PB-MMSE, DD-MMSE (Alg. 1) & EM (Alg. 2)."""

    def __init__(
        self,
        num_pilots: int,
        frame_length: int,
        T_sd: float,
        constellation: torch.Tensor,
        device: str = "cpu",
    ) -> None:
        self.S = num_pilots
        self.S_tot = frame_length
        self.T_sd = T_sd
        self.device = device
        self.xi = constellation.to(device=device, dtype=torch.complex128)  # [N_xi]
        self.xi_pow = self.xi.abs().square()

        self.t_all = torch.arange(1, frame_length + 1, device=device, dtype=torch.float64) * T_sd
        self.t_p = self.t_all[:num_pilots]

        X_S = torch.stack([self.t_p, torch.ones_like(self.t_p)], dim=-1)
        X_tot = torch.stack([self.t_all, torch.ones_like(self.t_all)], dim=-1)
        self.X_S_pinv = torch.linalg.pinv(X_S)       # [2, S]
        self.X_tot_pinv = torch.linalg.pinv(X_tot)   # [2, S_tot]
        self.P_leg = make_legendre_projector(frame_length, device)  # [S_tot, S_tot]

    def reference_doppler(self, h_true: torch.Tensor) -> torch.Tensor:
        """Compute reference Doppler nu_ref by plugging true channel into Eq. (10) (Sec. IV)."""
        flat = h_true.reshape(-1, self.S_tot)
        return estimate_doppler_phase_ls(flat, self.X_tot_pinv, self.t_all, self.T_sd).reshape(
            h_true.shape[:-1]
        )

    def stage1_pb_mmse(
        self,
        y_tilde: torch.Tensor,
        x_pilots: torch.Tensor,
        sigma_n2: torch.Tensor,
        sigma_h2: float = 1.0,
    ) -> Stage1Result:
        """Paper 2 Section III-A (Eqs. 6-12): PB-MMSE + Doppler est. + channel prediction."""
        N = y_tilde.shape[0]
        y_p = y_tilde[:, : self.S].to(torch.complex128)
        x_p = x_pilots.to(torch.complex128)
        sig2 = sigma_n2.to(torch.float64)[:, None]  # [N, 1]

        # Eq. (6): PB-MMSE pilot channel estimate
        h_pb = (sigma_h2 * x_p.conj() / (sigma_h2 * x_p.abs().square() + sig2)) * y_p

        # Eq. (10): Phase-time linear LS Doppler estimate on pilot window
        nu_hat = estimate_doppler_phase_ls(h_pb, self.X_S_pinv, self.t_p, self.T_sd)  # [N]

        # Eq. (11): De-rotate (Doppler compensation) & average complex gain alpha_k
        alpha_hat = (
            h_pb * torch.exp(-1j * 2.0 * math.pi * nu_hat[:, None] * self.t_p[None, :])
        ).mean(dim=-1)  # [N]

        # Eq. (12): Extrapolate / predict channel across entire frame s = 1..S_tot
        h_pred_all = alpha_hat[:, None] * torch.exp(
            1j * 2.0 * math.pi * nu_hat[:, None] * self.t_all[None, :]
        )
        return Stage1Result(
            h_pilot_mmse=h_pb.to(y_tilde.dtype),
            nu_hat_hz=nu_hat,
            alpha_hat=alpha_hat.to(y_tilde.dtype),
            h_pred_all=h_pred_all.to(y_tilde.dtype),
        )

    def stage2_dd_mmse(
        self,
        y_tilde: torch.Tensor,
        x_pilots: torch.Tensor,
        stage1: Stage1Result,
        sigma_n2: torch.Tensor,
        sigma_h2: float = 1.0,
    ) -> EstimatorResult:
        """Paper 2 Algorithm 1 (Eqs. 13-17): DD-MMSE + Full-Frame Doppler + Legendre Regularization."""
        y64 = y_tilde.to(torch.complex128)
        x_p = x_pilots.to(torch.complex128)
        h_pred_d = stage1.h_pred_all[:, self.S :].to(torch.complex128)
        sig2 = sigma_n2.to(torch.float64)[:, None]

        # Line 1 (Eq. 13): MMSE equalization (conjugate h_pred^* compensates Doppler!)
        x_eq = (h_pred_d.conj() / (h_pred_d.abs().square() + sig2)) * y64[:, self.S :]

        # Line 2: Minimum-distance 16-QAM hard detection
        idx = (x_eq[:, :, None] - self.xi[None, None, :]).abs().argmin(dim=-1)
        x_det = self.xi[idx]  # [N, S_d]

        # Line 3-4 (Eq. 14): Combine pilots & detected data -> full-frame DD-MMSE
        x_comb = torch.cat([x_p, x_det], dim=-1)  # [N, S_tot]
        h_dd_raw = (sigma_h2 * x_comb.conj() / (sigma_h2 * x_comb.abs().square() + sig2)) * y64

        # Line 5: Full-frame Doppler re-estimation (window expanded from S=15 to S_tot=90)
        nu_dd = estimate_doppler_phase_ls(h_dd_raw, self.X_tot_pinv, self.t_all, self.T_sd)

        # Line 6 (Eq. 15): De-rotate & project onto rank-2 Legendre basis psi @ psi^T
        phase_neg = torch.exp(-1j * 2.0 * math.pi * nu_dd[:, None] * self.t_all[None, :])
        alpha_dd = torch.matmul(h_dd_raw * phase_neg, self.P_leg.T)

        # Line 7 (Eq. 17): Reconstruct regularized full-frame CSI
        h_dd = alpha_dd * phase_neg.conj()
        return EstimatorResult(
            h_hat_all=h_dd.to(y_tilde.dtype),
            nu_hat_hz=nu_dd,
            syms_hat=x_det.to(y_tilde.dtype),
        )

    def stage2_em(
        self,
        y_tilde: torch.Tensor,
        x_pilots: torch.Tensor,
        stage1: Stage1Result,
        sigma_n2: torch.Tensor,
        num_iters: int = 10,
        record_history: bool = False,
    ) -> EstimatorResult:
        """Paper 2 Algorithm 2 (Eqs. 18-22): Iterative Soft-Decision EM + Legendre Regularization."""
        y64 = y_tilde.to(torch.complex128)
        y_d = y64[:, self.S :]  # [N, S_d]
        x_p = x_pilots.to(torch.complex128)
        sig2 = sigma_n2.to(torch.float64)[:, None, None]  # [N, 1, 1]

        # Line 2: Pilot-based LS estimate (used inside EM Eq. 20)
        h_p_ls = y64[:, : self.S] / x_p  # [N, S]

        # Initialization: h^(1) = h_pred_MMSE (from Stage 1)
        h_curr = stage1.h_pred_all.to(torch.complex128)
        nu_curr = stage1.nu_hat_hz
        h_hist: List[torch.Tensor] = []
        nu_hist: List[torch.Tensor] = []

        for _ in range(num_iters):
            h_d_curr = h_curr[:, self.S :]  # [N, S_d]

            # Line 3 (Eq. 18): E-step — symbol posterior probabilities over N_xi=16 points
            diff2 = (y_d[:, :, None] - h_d_curr[:, :, None] * self.xi[None, None, :]).abs().square()
            log_w = -diff2 / sig2
            log_w = log_w - log_w.max(dim=-1, keepdim=True).values  # numerical stability
            post = torch.softmax(log_w, dim=-1)  # [N, S_d, N_xi]

            # Line 4 (Eq. 19): M-step — soft-decision weighted channel update
            num = (post * y_d[:, :, None] * self.xi[None, None, :].conj()).sum(dim=-1)
            den = (post * self.xi_pow[None, None, :]).sum(dim=-1).clamp_min(1e-12)
            h_d_upd = num / den  # [N, S_d]

            # Line 5 (Eq. 20): Combine pilot LS & data-aided EM estimates
            h_comb = torch.cat([h_p_ls, h_d_upd], dim=-1)  # [N, S_tot]

            # Line 6: Full-frame Doppler re-estimation
            nu_curr = estimate_doppler_phase_ls(h_comb, self.X_tot_pinv, self.t_all, self.T_sd)

            # Line 7 (Eq. 21): De-rotate & Legendre projection
            phase_neg = torch.exp(-1j * 2.0 * math.pi * nu_curr[:, None] * self.t_all[None, :])
            alpha_em = torch.matmul(h_comb * phase_neg, self.P_leg.T)

            # Line 8 (Eq. 22): Reconstruct CSI for next iteration
            h_curr = alpha_em * phase_neg.conj()
            if record_history:
                h_hist.append(h_curr.to(y_tilde.dtype))
                nu_hist.append(nu_curr.clone())

        # Final hard 16-QAM symbol decision using converged EM CSI
        h_final_d = h_curr[:, self.S :]
        x_eq = (h_final_d.conj() / (h_final_d.abs().square() + sigma_n2.to(torch.float64)[:, None])) * y_d
        x_det = self.xi[(x_eq[:, :, None] - self.xi[None, None, :]).abs().argmin(dim=-1)]

        return EstimatorResult(
            h_hat_all=h_curr.to(y_tilde.dtype),
            nu_hat_hz=nu_curr,
            syms_hat=x_det.to(y_tilde.dtype),
            h_iter_history=h_hist if record_history else None,
            nu_iter_history=nu_hist if record_history else None,
        )


def legacy_q_step(sigma_n2: torch.Tensor, num_pilots: int, T_sd: float) -> torch.Tensor:
    """Original empirical process noise before scaling by squared block spacing."""
    S = num_pilots
    phase_var = (12.0 * sigma_n2.double() / float(S * max(S * S - 1, 1))).clamp_min(1e-10)
    return 2.5 * (phase_var + (2.0 * math.pi * 50.0 * T_sd) ** 2)


def kalman_beamspace_tracker(
    y_tilde: torch.Tensor,
    x_pilots: torch.Tensor,
    x_data_true: Optional[torch.Tensor],
    stage1: Stage1Result,
    sigma_n2: torch.Tensor,
    constellation: torch.Tensor,
    T_sd: float,
    block_size: int = 1,
    mode: str = "dd_kalman",
    doppler_aided_a: bool = False,
    q_var: Optional[torch.Tensor] = None,
    h_true_for_q: Optional[torch.Tensor] = None,
    *,
    q_step: Optional[torch.Tensor] = None,
    record_prior: bool = False,
) -> EstimatorResult:
    """Beamspace SB/BB-Kalman tracker reusing `leo_channel_tracking.kalman.tracker.kalman_step`.

    With doppler_aided_a=True, B=1 uses the raw spatially separated observations
    and A=exp(j*2*pi*nu_hat*T_sd). B>1 retains within-block derotation because
    one state per block cannot describe its individual symbol phases.
    In both cases the data detector uses the prior. Only ga_kalman feeds back
    known data. record_prior returns the actual pre-detection CSI in the original
    phase convention. q_step is scaled by the squared distance between centers,
    whereas q_var overrides the final process variance directly.

    With doppler_aided_a=False, the legacy A=0.99, Q=2 control uses PB decisions.
    These parameters are project choices, not published values from Fig. 1(b).
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if mode not in ("dd_kalman", "ga_kalman"):
        raise ValueError(f"mode must be 'dd_kalman' or 'ga_kalman', got {mode!r}")
    if mode == "ga_kalman" and x_data_true is None:
        raise ValueError("ga_kalman requires x_data_true")
    if q_step is not None and (q_var is not None or not doppler_aided_a):
        raise ValueError("q_step requires Doppler-aware tracking without q_var")

    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]
    device = y_tilde.device
    cdtype = torch.complex128

    y64 = y_tilde.to(cdtype)
    x_p = x_pilots.to(cdtype)
    x_d_true = x_data_true.to(cdtype) if mode == "ga_kalman" else None
    xi = constellation.to(device=device, dtype=cdtype)
    sig2 = sigma_n2.to(torch.float64)  # [N]

    if doppler_aided_a:
        omega = 2.0 * math.pi * stage1.nu_hat_hz.double() * T_sd
        alpha = stage1.alpha_hat.to(cdtype)
        if block_size == 1:
            # Exp-1B-CL: initialize at s=S (one-based), then rotate by one step.
            # No derotation or re-rotation of the received payload is needed.
            transition = torch.exp(1j * omega).view(N, 1, 1)
            initial = alpha * torch.exp(1j * omega * S)
            observations = y64
            phase_pos = None
        else:
            transition = torch.ones((N, 1, 1), device=device, dtype=cdtype)
            initial = alpha
            t_all = torch.arange(1, S_tot + 1, device=device, dtype=torch.float64) * T_sd
            phase_pos = torch.exp(2j * math.pi * stage1.nu_hat_hz.double()[:, None] * t_all)
            observations = y64 * phase_pos.conj()

        q_step_base = (
            legacy_q_step(sig2, S, T_sd)
            if q_step is None else q_step.to(device=device, dtype=torch.float64).reshape(N)
        )

        h_hat_T = initial.view(N, 1, 1)
        P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)
        h_chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
        syms_hat_list = []
        priors = []

        for start in range(S, S_tot, block_size):
            end = min(start + block_size, S_tot)
            b_len = end - start
            y_blk = observations[:, start:end]
            phase = None if phase_pos is None else phase_pos[:, start:end]

            if q_var is not None:
                q_blk = q_var.to(device=device, dtype=torch.float64).view(N, 1, 1)
            else:
                # First data block bridges from pilot midpoint (S+1)/2 to block midpoint
                eff_step = (0.5 * S + 0.5 * b_len) if start == S else float(b_len)
                q_blk = (q_step_base * (eff_step ** 2)).clamp_min(1e-6).view(N, 1, 1)
            Q_use = q_blk.to(cdtype)

            # kalman_step predicts internally from the previous posterior. Use
            # the same prediction here for detection, without rotating twice.
            h_prior = (transition * h_hat_T).squeeze(-1)
            if record_prior:
                priors.append(h_prior if phase is None else h_prior * phase)
            x_eq = (h_prior.conj() / (h_prior.abs().square() + sig2[:, None])) * y_blk
            idx = (x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)
            x_det_blk = xi[idx]  # [N, b_len]
            syms_hat_list.append(x_det_blk)

            d_idx0, d_idx1 = start - S, end - S
            d_fb = x_d_true[:, d_idx0:d_idx1] if mode == "ga_kalman" else x_det_blk
            D_blk = d_fb.unsqueeze(-1)  # [N, b_len, 1]
            R_blk = torch.eye(b_len, device=device, dtype=cdtype).unsqueeze(0) * sig2.view(N, 1, 1)

            h_hat_T, P_curr, _, _, _ = kalman_step(
                h_hat_T, P_curr, y_blk.unsqueeze(-1), D_blk, transition, Q_use, R_blk
            )
            h_post = h_hat_T.squeeze(-1)
            h_chunks.append(h_post if phase is None else h_post * phase)

        h_hat_all = torch.cat(h_chunks, dim=1)  # [N, S_tot]
        syms_hat = torch.cat(syms_hat_list, dim=1) if syms_hat_list else None
        # Refine full-frame Doppler estimate via Paper 2 Eq. (10) on tracked CSI
        t_tot, X_tot_pinv = build_phase_time_pinv(S_tot, T_sd, device=device, start_index=1)
        nu_refined = estimate_doppler_phase_ls(h_hat_all, X_tot_pinv, t_tot, T_sd)
        return EstimatorResult(
            h_hat_all=h_hat_all.to(y_tilde.dtype),
            nu_hat_hz=nu_refined,
            h_prior_data=torch.cat(priors, dim=1) if record_prior else None,
            syms_hat=syms_hat.to(y_tilde.dtype) if syms_hat is not None else None,
        )

    # ------------------------------------------------------------------
    # Standard Paper 1 [4] Uncompensated Kalman (Paper 2 Fig. 1(b) baseline)
    # ------------------------------------------------------------------
    phi_step = torch.full((N,), 0.99, device=device, dtype=cdtype)
    A_blk = torch.full((N, 1, 1), 0.99**block_size, device=device, dtype=cdtype)
    if q_var is not None:
        q_blk = q_var.to(device=device, dtype=torch.float64).view(N, 1, 1)
    else:
        # Uncompensated phase jump E[|e^{j dphi} - 1|^2] ~= 2.0 per symbol
        q_blk = torch.full((N, 1, 1), 2.0, device=device, dtype=torch.float64)
    Q_blk = q_blk.to(cdtype)

    # Pre-detect data symbols using Stage-1 prediction (Paper 2 Sec. IV p. 3730:
    # "The Kalman approach utilizes detected data symbols (detected using h_hat_MMSE)")
    h_pred_d = stage1.h_pred_all[:, S:].to(cdtype)
    x_eq_pb = (h_pred_d.conj() / (h_pred_d.abs().square() + sig2[:, None])) * y64[:, S:]
    x_det_pb = xi[(x_eq_pb[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]

    # Initial state from first pilot MMSE estimate
    h_hat_T = stage1.h_pilot_mmse[:, :1].to(cdtype).unsqueeze(-1)  # [N, 1, 1]
    P_curr = (sig2 / (1.0 + sig2)).to(cdtype).view(N, 1, 1)

    h_chunks = []
    syms_hat_list = []

    for start in range(0, S_tot, block_size):
        end = min(start + block_size, S_tot)
        b_len = end - start
        Y_blk = y64[:, start:end].unsqueeze(-1)  # [N, b_len, 1]

        A_use = torch.ones((N, 1, 1), device=device, dtype=cdtype) if start == 0 else (
            A_blk if b_len == block_size else torch.pow(phi_step, float(b_len)).view(N, 1, 1)
        )
        Q_use = torch.zeros_like(Q_blk) if start == 0 else Q_blk

        # Build feedback symbol block D_k^T in C^{N x b_len x 1}
        d_cols = []
        for s_idx in range(start, end):
            if s_idx < S:
                d_cols.append(x_p[:, s_idx])
            else:
                d_idx = s_idx - S
                if mode == "ga_kalman":
                    d_cols.append(x_d_true[:, d_idx])
                else:
                    d_cols.append(x_det_pb[:, d_idx])
                syms_hat_list.append(x_det_pb[:, d_idx])
        D_blk = torch.stack(d_cols, dim=1).unsqueeze(-1)  # [N, b_len, 1]
        R_blk = torch.eye(b_len, device=device, dtype=cdtype).unsqueeze(0) * sig2.view(N, 1, 1)

        # Call shared `kalman_step` from leo_channel_tracking.kalman.tracker
        h_hat_T, P_curr, _, _, _ = kalman_step(h_hat_T, P_curr, Y_blk, D_blk, A_use, Q_use, R_blk)

        # Hold block posterior estimate across the b_len symbols in the block
        h_chunks.append(h_hat_T.squeeze(-1).expand(N, b_len))

    h_hat_all = torch.cat(h_chunks, dim=1)  # [N, S_tot]
    syms_hat = torch.stack(syms_hat_list, dim=1) if syms_hat_list else None
    return EstimatorResult(
        h_hat_all=h_hat_all.to(y_tilde.dtype),
        nu_hat_hz=stage1.nu_hat_hz,
        h_prior_data=h_pred_d if record_prior else None,
        syms_hat=syms_hat.to(y_tilde.dtype) if syms_hat is not None else None,
    )


def estimate_doppler_cb(h_pilot: torch.Tensor, T_sd: float) -> torch.Tensor:
    """Correlation-Based (CB) single-frequency Doppler estimator (Vincent et al. [7], IEEE SPL 2023).

    Computes multi-lag sample autocorrelations R(m) = (1/(S-m)) sum_{s} h_{s+m} h_s^*
    (Fitz / Luise-Reggiannini / Vincent [7] weighted correlation principle), with coarse
    FFT de-rotation to remain alias-free up to +/- 1/(2*T_sd) and weighted lag-phase combining
    achieving near-CRLB accuracy on the S=15 pilot sequence.
    """
    h64 = h_pilot.to(torch.complex128)  # [N, S]
    N, S = h64.shape
    device = h64.device
    t_p = torch.arange(1, S + 1, device=device, dtype=torch.float64) * T_sd

    # Coarse FFT peak + de-rotation so multi-lag autocorrelations R(m) have small angles (no wrap!)
    n_fft = 2048
    spec = torch.fft.fft(h64, n=n_fft, dim=-1).abs()
    freq_grid = torch.fft.fftfreq(n_fft, d=T_sd, device=device, dtype=torch.float64)
    nu0 = freq_grid[spec.argmax(dim=-1)]  # [N]
    h_derot = h64 * torch.exp(-1j * 2.0 * math.pi * nu0[:, None] * t_p[None, :])

    # Multi-lag weighted correlation estimator (L = S // 2 lags, Luise-Reggiannini / Vincent [7])
    M_lag = max(1, S // 2)
    r_sum = torch.zeros(N, device=device, dtype=torch.complex128)
    for m in range(1, M_lag + 1):
        # Unbiased sum of lag-m correlations (automatically weights lags by (S - m))
        r_m = (h_derot[:, m:] * h_derot[:, :-m].conj()).sum(dim=-1)
        r_sum = r_sum + r_m
    # For small residual angle d_omega, arg(sum_{m=1}^{M} sum_s h_{s+m} h_s^*) ~= d_omega * sum m(S-m) / sum(S-m)
    m_idx = torch.arange(1, M_lag + 1, device=device, dtype=torch.float64)
    eff_lag = (m_idx * (S - m_idx)).sum() / (S - m_idx).sum()
    d_nu = torch.angle(r_sum) / (2.0 * math.pi * T_sd * eff_lag)
    nu_est = nu0 + d_nu
    f_nyq = 0.5 / T_sd
    return ((nu_est + f_nyq) % (2.0 * f_nyq)) - f_nyq


def estimate_doppler_esprit(
    h_pilot: torch.Tensor,
    T_sd: float,
    num_sources: int = 5,
) -> torch.Tensor:
    """Subspace ESPRIT Doppler estimator (Ref. [5], Lin et al., IEEE TWC 2024).

    Builds a Hankel snapshot matrix from the S=15 pilot channel estimates, extracts the
    signal subspace via SVD (default `num_sources = 1 + P_k = 5` matching Table I's
    1 LoS + 4 NLoS paths), solves the rotational invariance equation U1^dagger U2 = Psi,
    and maps the dominant eigenvalue phase to Doppler frequency.
    As noted in Paper 2 Sec. IV (p. 3730), ESPRIT is designed for multipath channels where
    paths have comparable Dopplers; in LoS-dominated LEO channels with short S=15 pilots,
    weak NLoS eigenmodes degrade subspace separation.
    """
    h64 = h_pilot.to(torch.complex128)  # [N, S]
    N, S = h64.shape
    device = h64.device
    L = S // 2  # subarray length = 7
    K_snap = S - L + 1  # snapshots = 9

    # Build Hankel matrix H_mat[n, i, j] = h[n, i + j] of shape [N, L, K_snap]
    idx = (
        torch.arange(L, device=device)[:, None]
        + torch.arange(K_snap, device=device)[None, :]
    )  # [L, K_snap]
    H_mat = h64[:, idx]  # [N, L, K_snap]

    # Sample covariance with forward-backward smoothing: [N, L, L]
    R_f = torch.matmul(H_mat, H_mat.mH) / float(K_snap)
    J = torch.flip(torch.eye(L, device=device, dtype=torch.complex128), dims=[0])
    R_fb = 0.5 * (R_f + torch.matmul(torch.matmul(J, R_f.conj()), J))

    # Eigendecomposition (ascending eigenvalues -> take top `num_sources` eigenvectors)
    _, evecs = torch.linalg.eigh(R_fb)  # [N, L, L]
    U_s = evecs[:, :, -num_sources:]    # [N, L, p]
    U1 = U_s[:, :-1, :]                 # [N, L-1, p]
    U2 = U_s[:, 1:, :]                  # [N, L-1, p]

    # Least-squares rotational invariance operator Psi = pinv(U1) @ U2: [N, p, p]
    Psi = torch.linalg.pinv(U1) @ U2
    eigvals = torch.linalg.eigvals(Psi)  # [N, p]

    # Pick eigenvalue closest to the unit circle (or highest amplitude among sources)
    best_idx = (eigvals.abs() - 1.0).abs().argmin(dim=-1)
    lam = eigvals[torch.arange(N, device=device), best_idx]
    nu_est = torch.angle(lam) / (2.0 * math.pi * T_sd)
    f_nyq = 0.5 / T_sd
    return ((nu_est + f_nyq) % (2.0 * f_nyq)) - f_nyq


def compute_nmse(h_true: torch.Tensor, h_hat: torch.Tensor) -> float:
    """Paper 2 Eq. (24): NMSE = ||vec(h_ref) - vec(h_hat)||^2 / ||vec(h_ref)||^2."""
    num = (h_true - h_hat).abs().square().sum().item()
    den = h_true.abs().square().sum().item()
    return float(num / max(den, 1e-18))


def compute_doppler_mae(nu_ref: torch.Tensor, nu_hat: torch.Tensor, T_sd: float) -> float:
    """Paper 2 Eq. (23): Mean Absolute Error of Doppler estimate [Hz] (circularly wrapped)."""
    f_nyq = 0.5 / T_sd
    diff = ((nu_hat - nu_ref + f_nyq) % (2.0 * f_nyq)) - f_nyq
    return float(diff.abs().mean().item())
