"""Uplink Beamspace Channel & Doppler Estimators + Symbol-by-Symbol Kalman Trackers (PyTorch).

Implements data-aided and symbol-by-symbol Kalman tracking algorithms:
  1. Stage 1 — PB-MMSE + Phase-Time LS Doppler Estimation & Channel Prediction (Eqs. 6-12)
  2. Stage 2A — Decision-Directed MMSE (DD-MMSE) + Legendre Regularization (Algorithm 1, Eqs. 13-17)
  3. Stage 2B — Data-Aided Expectation-Maximization (Soft-EM) + Legendre Regularization (Algorithm 2, Eqs. 18-22)
  4. Symbol-by-Symbol Kalman Channel Trackers (`PB-Kalman`, `DD-Kalman`, `GA-Kalman`), reusing
     `kalman_step` from `leo_channel_tracking.kalman.tracker`.
  5. Doppler Baselines: Correlation-Based `CB` (Vincent et al., IEEE SPL 2023) and
     Subspace `ESPRIT` (Lin et al., IEEE TWC 2024).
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
    feedback_data: Optional[torch.Tensor] = None  # Actual Kalman update symbols, when auditing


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
    """Analytical + empirical per-symbol residual phase-drift process variance."""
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
    mode: str = "dd_kalman",
    doppler_aided_a: bool = True,
    q_var: Optional[torch.Tensor] = None,
    *,
    q_step: Optional[torch.Tensor] = None,
    record_prior: bool = False,
) -> EstimatorResult:
    """Symbol-by-symbol beamspace Kalman tracker reusing `kalman_step`.

    Modes (`doppler_aided_a=True`, state transition A = exp(j 2*pi*nu_hat_PB*T_sd)):
      - ``"pb_kalman"``: PB-Kalman — measurement update feeds back open-loop 16-QAM symbols
        pre-detected solely from the Stage-1 PB-MMSE predicted channel.
      - ``"dd_kalman"``: DD-Kalman — symbol-by-symbol closed-loop tracking: predicts one-step
        channel prior, detects the current 16-QAM symbol, and feeds it back to update the channel.
      - ``"ga_kalman"``: GA-Kalman — genie-aided upper bound feeding true transmitted data symbols
        into the measurement update while evaluating causal equalization on the one-step prior.

    With ``doppler_aided_a=False``, runs the uncompensated control without Doppler rotation in A
    (A = 0.99, Q = 2.0) for controlled literature ablation.
    """
    if mode not in ("pb_kalman", "dd_kalman", "ga_kalman"):
        raise ValueError(f"mode must be 'pb_kalman', 'dd_kalman', or 'ga_kalman', got {mode!r}")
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

    h_pred_d = stage1.h_pred_all[:, S:].to(cdtype)
    x_det_pb: Optional[torch.Tensor] = None
    if mode == "pb_kalman" or not doppler_aided_a:
        x_eq_pb = (h_pred_d.conj() / (h_pred_d.abs().square() + sig2[:, None])) * y64[:, S:]
        x_det_pb = xi[(x_eq_pb[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]

    if doppler_aided_a:
        omega = 2.0 * math.pi * stage1.nu_hat_hz.double() * T_sd
        alpha = stage1.alpha_hat.to(cdtype)
        transition = torch.exp(1j * omega).view(N, 1, 1)
        initial = alpha * torch.exp(1j * omega * S)

        q_step_base = (
            legacy_q_step(sig2, S, T_sd)
            if q_step is None else q_step.to(device=device, dtype=torch.float64).reshape(N)
        )

        h_hat_T = initial.view(N, 1, 1)
        P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)
        R_sym = sig2.to(cdtype).view(N, 1, 1)
        h_chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
        syms_hat_list = []
        priors = []
        feedback = []

        for s in range(S, S_tot):
            y_s = y64[:, s : s + 1]  # [N, 1]

            if q_var is not None:
                q_sym = q_var.to(device=device, dtype=torch.float64).view(N, 1, 1)
            else:
                # First data symbol bridges from pilot midpoint (S+1)/2 to s=S+1; thereafter step=1.
                eff_step = (0.5 * S + 0.5) if s == S else 1.0
                q_sym = (q_step_base * (eff_step ** 2)).clamp_min(1e-6).view(N, 1, 1)
            Q_use = q_sym.to(cdtype)

            h_prior = (transition * h_hat_T).squeeze(-1)  # [N, 1]
            if record_prior:
                priors.append(h_prior)
            x_eq = (h_prior.conj() / (h_prior.abs().square() + sig2[:, None])) * y_s
            idx = (x_eq[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)
            x_det = xi[idx]  # [N, 1]
            syms_hat_list.append(x_det)

            d_idx = s - S
            if mode == "ga_kalman":
                d_fb = x_d_true[:, d_idx : d_idx + 1]
            elif mode == "pb_kalman":
                assert x_det_pb is not None
                d_fb = x_det_pb[:, d_idx : d_idx + 1]
            else:
                d_fb = x_det

            if record_prior:
                feedback.append(d_fb)
            h_hat_T, P_curr, _, _, _ = kalman_step(
                h_hat_T, P_curr, y_s.unsqueeze(-1), d_fb.unsqueeze(-1), transition, Q_use, R_sym
            )
            h_chunks.append(h_hat_T.squeeze(-1))

        h_hat_all = torch.cat(h_chunks, dim=1)  # [N, S_tot]
        syms_hat = torch.cat(syms_hat_list, dim=1) if syms_hat_list else None
        t_tot, X_tot_pinv = build_phase_time_pinv(S_tot, T_sd, device=device, start_index=1)
        nu_refined = estimate_doppler_phase_ls(h_hat_all, X_tot_pinv, t_tot, T_sd)
        return EstimatorResult(
            h_hat_all=h_hat_all.to(y_tilde.dtype),
            nu_hat_hz=nu_refined,
            h_prior_data=torch.cat(priors, dim=1) if record_prior else None,
            feedback_data=torch.cat(feedback, dim=1) if record_prior else None,
            syms_hat=syms_hat.to(y_tilde.dtype) if syms_hat is not None else None,
        )

    # ------------------------------------------------------------------
    # Uncompensated symbol-by-symbol Kalman control (no Doppler in A)
    # ------------------------------------------------------------------
    assert x_det_pb is not None
    A_step = torch.full((N, 1, 1), 0.99, device=device, dtype=cdtype)
    A_one = torch.ones((N, 1, 1), device=device, dtype=cdtype)
    if q_var is not None:
        q_sym = q_var.to(device=device, dtype=torch.float64).view(N, 1, 1)
    else:
        q_sym = torch.full((N, 1, 1), 2.0, device=device, dtype=torch.float64)
    Q_sym = q_sym.to(cdtype)
    R_sym = sig2.to(cdtype).view(N, 1, 1)

    h_hat_T = stage1.h_pilot_mmse[:, :1].to(cdtype).unsqueeze(-1)  # [N, 1, 1]
    P_curr = (sig2 / (1.0 + sig2)).to(cdtype).view(N, 1, 1)

    h_chunks = []
    syms_hat_list = []

    for s_idx in range(S_tot):
        Y_sym = y64[:, s_idx : s_idx + 1].unsqueeze(-1)  # [N, 1, 1]
        A_use = A_one if s_idx == 0 else A_step
        Q_use = torch.zeros_like(Q_sym) if s_idx == 0 else Q_sym

        if s_idx < S:
            d_col = x_p[:, s_idx : s_idx + 1]
        else:
            d_idx = s_idx - S
            d_col = x_d_true[:, d_idx : d_idx + 1] if mode == "ga_kalman" else x_det_pb[:, d_idx : d_idx + 1]
            syms_hat_list.append(x_det_pb[:, d_idx])

        h_hat_T, P_curr, _, _, _ = kalman_step(
            h_hat_T, P_curr, Y_sym, d_col.unsqueeze(-1), A_use, Q_use, R_sym
        )
        h_chunks.append(h_hat_T.squeeze(-1))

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


def conditional_16qam_ber_ser(
    h_true_data: torch.Tensor,
    h_det_data: torch.Tensor,
    x_data: torch.Tensor,
    sigma2_eff: torch.Tensor,
    xi_16qam: torch.Tensor,
    bits_data: Optional[torch.Tensor] = None,
    bit_lut: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rao-Blackwellized conditional Gaussian 16-QAM (BER, SER) per symbol of shape ``(N, S_d)``.

    Conditioned on the realized true channel ``h_true_data``, detector channel estimate
    ``h_det_data`` (one-step prior for causal online filters, batch CSI for DD-MMSE/Soft-EM,
    or ``h_true_data`` for Perfect CSI), and transmitted symbol ``x_data``, the MMSE-equalized
    sample ``x_eq = (h_det^* / (|h_det|^2 + sigma2_eff)) * (h_true * x_data + z)`` is complex
    Gaussian with mean ``g * x_data`` and per-real-dimension std ``|h_det| * sqrt(sigma2_eff/2)
    / (|h_det|^2 + sigma2_eff)``. Analytically integrating over the rectangular 4-PAM x 4-PAM
    decision thresholds ``{-2/sqrt(10), 0, +2/sqrt(10)}`` via ``erfc`` yields exact positive
    high-SNR BER and SER down to float64 precision without finite-sample zero dropouts.
    """
    ht = h_true_data.to(torch.complex128)
    hd = h_det_data.to(torch.complex128)
    x = x_data.to(torch.complex128)
    r = sigma2_eff.to(device=ht.device, dtype=torch.float64).reshape(-1, 1)
    xi = xi_16qam.to(device=ht.device, dtype=torch.complex128)

    denom = (hd.abs().square() + r).clamp_min(1e-30)
    mu = ((hd.conj() * ht) / denom) * x  # [N, S_d]
    sig1d = ((hd.abs() * r.clamp_min(0.0).sqrt()) / (math.sqrt(2.0) * denom)).clamp_min(1e-15)
    scale = math.sqrt(2.0) * sig1d
    d = 1.0 / math.sqrt(10.0)

    def _pam4_probs(m_1d: torch.Tensor) -> torch.Tensor:
        c0 = 0.5 * torch.erfc(-(-2.0 * d - m_1d) / scale)
        c1 = 0.5 * torch.erfc(-(0.0 - m_1d) / scale)
        c2 = 0.5 * torch.erfc(-(2.0 * d - m_1d) / scale)
        return torch.stack(
            [
                c0.clamp(0.0, 1.0),
                (c1 - c0).clamp(0.0, 1.0),
                (c2 - c1).clamp(0.0, 1.0),
                (1.0 - c2).clamp(0.0, 1.0),
            ],
            dim=-1,
        )

    levels = torch.tensor([-3.0 * d, -d, d, 3.0 * d], device=ht.device, dtype=torch.float64)
    p_i = _pam4_probs(mu.real)  # [N, S_d, 4]
    p_q = _pam4_probs(mu.imag)  # [N, S_d, 4]
    i_idx = torch.argmin((xi.real[:, None] - levels[None, :]).abs(), dim=-1)
    q_idx = torch.argmin((xi.imag[:, None] - levels[None, :]).abs(), dim=-1)
    p_xi = p_i[..., i_idx] * p_q[..., q_idx]  # [N, S_d, 16]

    true_idx = torch.argmin((x[..., None] - xi[None, None, :]).abs(), dim=-1)
    p_correct = p_xi.gather(-1, true_idx.unsqueeze(-1)).squeeze(-1)
    ser_map = (1.0 - p_correct).clamp_min(1e-300)

    if bits_data is not None and bit_lut is not None:
        lut = bit_lut.to(device=ht.device, dtype=torch.float64)
        bd = bits_data.to(device=ht.device, dtype=torch.float64)
        ham = (bd.unsqueeze(-2) != lut[None, None, :, :]).to(torch.float64).mean(dim=-1)
        ber_map = (p_xi * ham).sum(dim=-1).clamp_min(1e-300)
    else:
        ber_map = torch.zeros_like(ser_map)
    return ber_map, ser_map
