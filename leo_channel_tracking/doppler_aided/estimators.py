"""Uplink Beamspace Channel & Doppler Estimators + Symbol-by-Symbol Kalman Trackers (PyTorch).

Implements data-aided and symbol-by-symbol Kalman tracking algorithms:
  1. Stage 1 — PB-MMSE + Phase-Time LS Doppler Estimation & Channel Prediction (Eqs. 6-12)
  2. Stage 2A — Decision-Directed MMSE (DD-MMSE) + Legendre Regularization (Algorithm 1, Eqs. 13-17)
  3. Stage 2B — Data-Aided Expectation-Maximization (Soft-EM) + Legendre Regularization (Algorithm 2, Eqs. 18-22)
  4. Symbol-by-Symbol Kalman Channel Trackers (`PB-Kalman`, `DD-Kalman`, `GA-Kalman`), reusing
     `kalman_step` from `leo_channel_tracking.kalman.tracker`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import torch

from ..doppler_compensation import (
    build_phase_time_pinv,
    compensate_doppler,
    estimate_doppler_phase_ls,
    reconstruct_doppler,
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
    h_iter_history: Optional[List[torch.Tensor]] = None   # per-iteration CSI (EM)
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
        num_iters: int = 3,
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
    *,
    record_prior: bool = False,
) -> EstimatorResult:
    """Symbol-by-symbol beamspace Kalman tracker reusing `kalman_step`.

    Modes (state transition A = exp(j 2*pi*nu_hat_PB*T_sd)):
      - ``"pb_kalman"``: PB-Kalman — measurement update feeds back open-loop 16-QAM symbols
        pre-detected solely from the Stage-1 PB-MMSE predicted channel.
      - ``"dd_kalman"``: DD-Kalman — symbol-by-symbol closed-loop tracking: predicts one-step
        channel prior, detects the current 16-QAM symbol, and feeds it back to update the channel.
      - ``"ga_kalman"``: GA-Kalman — genie-aided upper bound feeding true transmitted data symbols
        into the measurement update while evaluating causal equalization on the one-step prior.
    """
    if mode not in ("pb_kalman", "dd_kalman", "ga_kalman"):
        raise ValueError(f"mode must be 'pb_kalman', 'dd_kalman', or 'ga_kalman', got {mode!r}")
    if mode == "ga_kalman" and x_data_true is None:
        raise ValueError("ga_kalman requires x_data_true")
    N, S_tot = y_tilde.shape
    S = x_pilots.shape[1]
    device = y_tilde.device
    cdtype = torch.complex128

    y64 = y_tilde.to(cdtype)
    x_d_true = x_data_true.to(cdtype) if mode == "ga_kalman" else None
    xi = constellation.to(device=device, dtype=cdtype)
    sig2 = sigma_n2.to(torch.float64)  # [N]

    x_det_pb: Optional[torch.Tensor] = None
    if mode == "pb_kalman":
        h_pred_d = stage1.h_pred_all[:, S:].to(cdtype)
        x_eq_pb = (h_pred_d.conj() / (h_pred_d.abs().square() + sig2[:, None])) * y64[:, S:]
        x_det_pb = xi[(x_eq_pb[:, :, None] - xi[None, None, :]).abs().argmin(dim=-1)]

    omega = 2.0 * math.pi * stage1.nu_hat_hz.double() * T_sd
    alpha = stage1.alpha_hat.to(cdtype)
    transition = torch.exp(1j * omega).view(N, 1, 1)
    initial = alpha * torch.exp(1j * omega * S)

    q_step_base = legacy_q_step(sig2, S, T_sd)
    h_hat_T = initial.view(N, 1, 1)
    P_curr = (sig2 / float(S)).to(cdtype).view(N, 1, 1)
    R_sym = sig2.to(cdtype).view(N, 1, 1)
    h_chunks = [stage1.h_pred_all[:, :S].to(cdtype)]
    syms_hat_list = []
    priors = []
    feedback = []

    for s in range(S, S_tot):
        y_s = y64[:, s : s + 1]  # [N, 1]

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
