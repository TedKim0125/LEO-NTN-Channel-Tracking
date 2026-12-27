"""Vectorized PyTorch Symbol-by-Symbol Kalman Channel Tracker.

Implements exact complex-matrix symbol-by-symbol Kalman recursions:
    State:       H_k^T  in C^{B_batch x N_t x N_r}
    Observation: Y_k^T  in C^{B_batch x 1 x N_r}
    Meas. mat.:  D_k^T  in C^{B_batch x 1 x N_t}

    Predict:
        H_minus^T = A @ H_{k-1}^T
        P_minus   = A @ P_{k-1} @ A^H + Q
    Update:
        S_k       = D_k^T @ P_minus @ (D_k^T)^H + R
        K_k       = P_minus @ (D_k^T)^H @ S_k^{-1}
        H_k^T     = H_minus^T + K_k @ (Y_k^T - D_k^T @ H_minus^T)
        P_k       = (I - K_k @ D_k^T) @ P_minus
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

from ..doppler_compensation import (
    Paper2PilotDopplerEstimate,
    run_pilot_preamble_paper2,
)
from .config import KalmanConfig


@dataclass
class TrackingResult:
    """Outputs of one batched symbol-by-symbol tracking run across a data frame."""

    h_hat_seq: torch.Tensor      # [batch, F, N_r, N_t] estimated channel per symbol
    bits_hat: torch.Tensor       # [batch, F, num_streams, m] detected hard bits
    syms_hat: torch.Tensor       # [batch, F, num_streams] detected hard symbols
    mse_per_symbol: torch.Tensor # [F] average MSE across batch & antennas at each symbol
    avg_mse: float               # scalar frame-average MSE (NMSE-comparable)
    ber: float                   # scalar frame BER
    nmse_per_link: Optional[torch.Tensor] = None  # [batch] frame-average NMSE per link
    ber_per_link: Optional[torch.Tensor] = None   # [batch] BER per link


def make_orthogonal_pilots(
    num_tx_ant: int,
    num_pilots: int,
    device: str,
    cdtype: torch.dtype,
) -> torch.Tensor:
    """Generate unit-power orthogonal DFT pilot matrix P in C^{N_t x N_p}.

    Satisfies P @ P^H = N_p * I_{N_t} when N_p >= N_t.
    """
    if num_pilots < num_tx_ant:
        raise ValueError(f"num_pilots ({num_pilots}) must be >= num_tx_ant ({num_tx_ant})")
    t = torch.arange(num_tx_ant, device=device, dtype=torch.float64).unsqueeze(1)
    n = torch.arange(num_pilots, device=device, dtype=torch.float64).unsqueeze(0)
    phase = -2.0 * math.pi * (t * n) / float(num_pilots)
    pilots = torch.exp(1j * phase).to(dtype=cdtype)
    return pilots


def pilot_ls_init(
    H_pilot: torch.Tensor,
    noise_var: float,
    num_pilots: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform orthogonal pilot LS initial channel estimation at frame start."""
    batch_size, num_rx, num_tx = H_pilot.shape
    device = H_pilot.device
    cdtype = H_pilot.dtype
    rdtype = H_pilot.real.dtype

    n_p = max(num_tx, num_pilots or num_tx)
    P_mat = make_orthogonal_pilots(num_tx, n_p, str(device), cdtype)
    Y_clean = torch.matmul(H_pilot, P_mat.unsqueeze(0))
    std = math.sqrt(noise_var / 2.0)
    N_p = torch.complex(
        torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
    )
    Y_p = Y_clean + N_p

    H_hat_0 = torch.matmul(Y_p, P_mat.conj().T.unsqueeze(0)) / float(n_p)
    err_var = noise_var / float(n_p)
    eye_nt = torch.eye(num_tx, dtype=cdtype, device=device)
    P_0 = eye_nt.unsqueeze(0).expand(batch_size, -1, -1).clone() * err_var
    return H_hat_0, P_0


def kalman_step(
    H_hat_prev_T: torch.Tensor,
    P_prev: torch.Tensor,
    Y_k_T: torch.Tensor,
    D_k_T: torch.Tensor,
    A: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one exact symbol-by-symbol Kalman predict + update step in transposed matrix form.

    Parameters
    ----------
    H_hat_prev_T : [batch, N_t, N_r], complex
    P_prev       : [batch, N_t, N_t], complex
    Y_k_T        : [batch, 1, N_r], complex
    D_k_T        : [batch, 1, N_t], complex
    A            : [N_t, N_t] or [batch, N_t, N_t], complex
    Q            : [N_t, N_t] or [batch, N_t, N_t], complex
    R            : [1, 1] or [batch, 1, 1], complex

    Returns
    -------
    H_hat_T   : [batch, N_t, N_r] posterior channel estimate
    P_k       : [batch, N_t, N_t] posterior error covariance
    H_minus_T : [batch, N_t, N_r] prior predicted channel
    P_minus   : [batch, N_t, N_t] prior error covariance
    K_k       : [batch, N_t, 1] Kalman gain
    """
    # 1. Predict
    H_minus_T = torch.matmul(A, H_hat_prev_T)
    P_minus = torch.matmul(torch.matmul(A, P_prev), A.mH) + Q

    # 2. Kalman Gain
    D_H = D_k_T.mH                                      # [batch, N_t, 1]
    Pm_DH = torch.matmul(P_minus, D_H)                  # [batch, N_t, 1]
    S_k = torch.matmul(D_k_T, Pm_DH) + R                # [batch, 1, 1]

    if S_k.shape[-1] == 1:
        K_k = Pm_DH / S_k
    else:
        K_k = torch.linalg.solve(S_k.mH, Pm_DH.mH).mH

    # 3. Measurement Update
    innovation = Y_k_T - torch.matmul(D_k_T, H_minus_T) # [batch, 1, N_r]
    H_hat_T = H_minus_T + torch.matmul(K_k, innovation)

    D_Pm = torch.matmul(D_k_T, P_minus)                 # [batch, 1, N_t]
    P_k = P_minus - torch.matmul(K_k, D_Pm)
    P_k = 0.5 * (P_k + P_k.mH)

    return H_hat_T, P_k, H_minus_T, P_minus, K_k


class KalmanTracker:
    """Symbol-by-Symbol Kalman Channel Tracker."""

    def __init__(self, kalman_cfg: KalmanConfig) -> None:
        self.cfg = kalman_cfg

    def build_transition_matrix(
        self,
        num_tx_ant: int,
        symbol_duration_s: float,
        estimated_sat_doppler_hz: float,
        ut_max_doppler_hz: float,
        device: str,
        cdtype: torch.dtype,
    ) -> torch.Tensor:
        """Build state transition matrix A in C^{N_t x N_t}."""
        eye = torch.eye(num_tx_ant, dtype=cdtype, device=device)
        if self.cfg.a_mode == "identity":
            return eye
        if self.cfg.a_mode in ("doppler_aware", "paper2_ls"):
            x = 2.0 * math.pi * ut_max_doppler_hz * symbol_duration_s
            alpha_ut = float(torch.special.bessel_j0(torch.tensor(x, dtype=torch.float64)).item())
            phase = 2.0 * math.pi * estimated_sat_doppler_hz * symbol_duration_s
            coeff = alpha_ut * complex(math.cos(phase), math.sin(phase))
            return eye * coeff
        raise ValueError(f"Unsupported a_mode: {self.cfg.a_mode}")

    def build_batched_transition_matrix(
        self,
        num_tx_ant: int,
        symbol_duration_s: float,
        estimated_sat_doppler_hz: torch.Tensor,
        ut_max_doppler_hz: torch.Tensor,
        cdtype: torch.dtype,
    ) -> torch.Tensor:
        """Build per-link state transition matrices A_b in C^{batch x N_t x N_t}."""
        device = estimated_sat_doppler_hz.device
        eye = torch.eye(num_tx_ant, dtype=cdtype, device=device).unsqueeze(0)
        batch = estimated_sat_doppler_hz.shape[0]
        if self.cfg.a_mode == "identity":
            return eye.expand(batch, -1, -1).clone()
        nu = estimated_sat_doppler_hz.to(torch.float64)
        fd = ut_max_doppler_hz.to(torch.float64)
        alpha_ut = torch.special.bessel_j0(2.0 * math.pi * fd * symbol_duration_s)
        phase = 2.0 * math.pi * nu * symbol_duration_s
        coeff = (alpha_ut * torch.exp(1j * phase)).to(cdtype)
        return eye * coeff.view(batch, 1, 1)

    def estimate_paper2_doppler_and_transition(
        self,
        H_pilot: torch.Tensor,
        snr_db: float,
        symbol_duration_s: float,
        beamformer: Optional[torch.Tensor] = None,
        ut_max_doppler_hz: float | torch.Tensor = 0.0,
        coherent_beam: bool = False,
        inflation: float = 2.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, Paper2PilotDopplerEstimate]:
        """Estimate satellite Doppler via pilot PB-MMSE + Phase-Time LS & build (A_sym, q_sym)."""
        batch_size, _, _, num_tx = H_pilot.shape
        device = H_pilot.device
        cdtype = H_pilot.dtype

        est = run_pilot_preamble_paper2(
            H_pilot=H_pilot,
            snr_db=snr_db,
            symbol_duration_s=symbol_duration_s,
            beamformer=beamformer,
            ut_max_doppler_hz=ut_max_doppler_hz,
        )

        if isinstance(ut_max_doppler_hz, torch.Tensor):
            fd_ut = ut_max_doppler_hz.to(device=device, dtype=torch.float64).reshape(batch_size)
        else:
            fd_ut = torch.full((batch_size,), float(ut_max_doppler_hz), device=device, dtype=torch.float64)

        A_sym = self.build_batched_transition_matrix(
            num_tx_ant=num_tx,
            symbol_duration_s=symbol_duration_s,
            estimated_sat_doppler_hz=est.nu_hat_hz,
            ut_max_doppler_hz=fd_ut,
            cdtype=cdtype,
        )

        scale_ant = 1.0 if coherent_beam else (1.0 / float(num_tx))
        q_sym = (inflation * scale_ant * est.q_sym_per_link).clamp_min(1e-7)
        return A_sym, q_sym, est

    @staticmethod
    def _make_q_matrix(q_var, num_tx: int, cdtype: torch.dtype, device: str) -> torch.Tensor:
        """Q = q * I_{N_t}; q is a scalar (shared) or a [batch] tensor (per link)."""
        eye = torch.eye(num_tx, dtype=cdtype, device=device)
        if isinstance(q_var, torch.Tensor):
            return eye.unsqueeze(0) * q_var.to(device=device).to(cdtype).view(-1, 1, 1)
        return eye * float(q_var)

    @staticmethod
    def estimate_q_var_from_channel(
        H_true: torch.Tensor,
        A: torch.Tensor,
        coherent_beam: bool = False,
        inflation: float = 5.0,
        per_link: bool = False,
    ):
        """Offline calibration of single-symbol scalar process noise variance Q = q_var * I."""
        H_T = H_true.transpose(-1, -2)
        A_k = A.unsqueeze(1) if A.dim() == 3 else A
        diff = H_T[:, 1:] - torch.matmul(A_k, H_T[:, :-1])
        if coherent_beam:
            step_sq = diff.abs().square().sum(dim=-2)
        else:
            step_sq = diff.abs().square()
        if per_link:
            q_emp = step_sq.reshape(step_sq.shape[0], -1).mean(dim=1)
            return (q_emp * inflation).clamp_min(1e-8)
        q_emp = float(step_sq.mean().item())
        return max(q_emp * inflation, 1e-8)

    def run_mimo_multiplexing(
        self,
        H_true: torch.Tensor,
        bits_true: torch.Tensor,
        syms_true: torch.Tensor,
        snr_db: float,
        hard_detect_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        ber_fn: Callable[[torch.Tensor, torch.Tensor], float],
        A: torch.Tensor,
        q_var=None,
        mode: str = "dd_kalman",
        num_pilots: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run symbol-by-symbol transmission & tracking for MIMO (N_r >= N_t).

        Supported modes:
        - "perfect_csi": Genie-known H_true at every symbol (lower bound on BER).
        - "pb_kalman":   Open-loop pilot-predicted channel decides feedback symbols.
        - "dd_kalman":   Decision-directed symbol-by-symbol Kalman tracking.
        - "ga_kalman":   Genie-aided Kalman: D_k built from true transmitted symbols.
        """
        if mode not in ("perfect_csi", "pb_kalman", "dd_kalman", "ga_kalman"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        batch_size, F, num_rx, num_tx = H_true.shape
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        Y_clean = torch.matmul(H_true, syms_true.unsqueeze(-1)).squeeze(-1)  # [batch, F, N_r]
        noise = torch.complex(
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        )
        Y_rx = Y_clean + noise

        if init_state is not None and mode != "perfect_csi":
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi" or self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        q_val = q_var if q_var is not None else self.estimate_q_var_from_channel(H_true, A)
        Q = self._make_q_matrix(q_val, num_tx, cdtype, device)
        R = torch.tensor([[noise_var]], dtype=cdtype, device=device)
        eye_nt = torch.eye(num_tx, dtype=cdtype, device=device).unsqueeze(0)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, N_r]
        H_open_T = H_hat_T.clone()
        P_curr = P_0

        h_hat_list = []
        syms_hat_list = []
        bits_hat_list = []

        for k in range(F):
            y_k = Y_rx[:, k]  # [batch, N_r]

            if mode == "perfect_csi":
                H_eq = H_true[:, k]
                H_minus_T = H_eq.transpose(-1, -2)
                P_minus = P_curr
            else:
                if k == 0:
                    H_minus_T = H_hat_T
                    P_minus = P_curr
                else:
                    H_minus_T = torch.matmul(A, H_hat_T)
                    P_minus = torch.matmul(torch.matmul(A, P_curr), A.mH) + Q
                    if mode == "pb_kalman":
                        H_open_T = torch.matmul(A, H_open_T)
                H_eq = H_minus_T.transpose(-1, -2)

            gram = torch.matmul(H_eq.mH, H_eq) + noise_var * eye_nt
            rhs = torch.matmul(H_eq.mH, y_k.unsqueeze(-1))
            d_soft = torch.linalg.solve(gram, rhs).squeeze(-1)

            d_hard, b_hard = hard_detect_fn(d_soft)
            syms_hat_list.append(d_hard)
            bits_hat_list.append(b_hard)

            if mode in ("pb_kalman", "dd_kalman", "ga_kalman"):
                if mode == "ga_kalman":
                    d_fb = syms_true[:, k]
                elif mode == "pb_kalman":
                    H_open_eq = H_open_T.transpose(-1, -2)
                    gram_pb = torch.matmul(H_open_eq.mH, H_open_eq) + noise_var * eye_nt
                    rhs_pb = torch.matmul(H_open_eq.mH, y_k.unsqueeze(-1))
                    d_fb, _ = hard_detect_fn(torch.linalg.solve(gram_pb, rhs_pb).squeeze(-1))
                else:
                    d_fb = d_hard
                D_k_T = d_fb.unsqueeze(1)   # [batch, 1, N_t]
                Y_k_T = y_k.unsqueeze(1)    # [batch, 1, N_r]

                H_hat_T, P_curr, _, _, _ = kalman_step(H_hat_T if k > 0 else H_minus_T, P_curr, Y_k_T, D_k_T, A if k > 0 else eye_nt, Q if k > 0 else torch.zeros_like(Q), R)
                h_hat_list.append(H_hat_T.transpose(-1, -2))
            else:
                h_hat_list.append(H_eq)

        h_hat_seq = torch.stack(h_hat_list, dim=1)
        syms_hat = torch.stack(syms_hat_list, dim=1)
        bits_hat = torch.stack(bits_hat_list, dim=1)
        return _finalize_result(H_true, h_hat_seq, bits_true, bits_hat, syms_hat, ber_fn)

    def run_miso_beamformed(
        self,
        H_true: torch.Tensor,
        bits_true: torch.Tensor,
        syms_true: torch.Tensor,
        snr_db: float,
        hard_detect_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        ber_fn: Callable[[torch.Tensor, torch.Tensor], float],
        A: torch.Tensor,
        q_var: Optional[float] = None,
        mode: str = "dd_kalman",
        num_pilots: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run symbol-by-symbol beamformed MISO tracking."""
        if mode not in ("perfect_csi", "pb_kalman", "dd_kalman", "ga_kalman"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        batch_size, F, num_rx, num_tx = H_true.shape
        assert num_rx == 1, f"MISO mode expects num_rx=1, got {num_rx}"
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        if init_state is not None and mode != "perfect_csi":
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi" or self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        h0_ref = H_true[:, 0, 0, :] if mode == "perfect_csi" else H_hat_0[:, 0, :]
        w_0 = h0_ref.conj() / h0_ref.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        w_0 = w_0.unsqueeze(-1)  # [batch, N_t, 1]

        S_tx = w_0.squeeze(-1).unsqueeze(1) * syms_true  # [batch, F, N_t]
        Y_clean = torch.matmul(H_true, S_tx.unsqueeze(-1)).squeeze(-1)  # [batch, F, 1]
        noise = torch.complex(
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        )
        Y_rx = Y_clean + noise

        q_val = (
            q_var
            if q_var is not None
            else self.estimate_q_var_from_channel(H_true, A, coherent_beam=True)
        )
        Q = self._make_q_matrix(q_val, num_tx, cdtype, device)
        R = torch.tensor([[noise_var]], dtype=cdtype, device=device)
        eye_nt = torch.eye(num_tx, dtype=cdtype, device=device).unsqueeze(0)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, 1]
        H_open_T = H_hat_T.clone()
        P_curr = P_0

        h_hat_list = []
        syms_hat_list = []
        bits_hat_list = []

        for k in range(F):
            y_k = Y_rx[:, k]  # [batch, 1]

            if mode == "perfect_csi":
                H_eq = H_true[:, k]
                H_minus_T = H_eq.transpose(-1, -2)
            else:
                if k == 0:
                    H_minus_T = H_hat_T
                else:
                    H_minus_T = torch.matmul(A, H_hat_T)
                    if mode == "pb_kalman":
                        H_open_T = torch.matmul(A, H_open_T)
                H_eq = H_minus_T.transpose(-1, -2)

            h_eff = torch.matmul(H_eq, w_0).squeeze(-1)
            x_soft = (h_eff.conj() / (h_eff.abs().square() + noise_var)) * y_k

            x_hard, b_hard = hard_detect_fn(x_soft)
            syms_hat_list.append(x_hard)
            bits_hat_list.append(b_hard)

            if mode in ("pb_kalman", "dd_kalman", "ga_kalman"):
                if mode == "ga_kalman":
                    x_fb = syms_true[:, k]
                elif mode == "pb_kalman":
                    h_open_eff = torch.matmul(H_open_T.transpose(-1, -2), w_0).squeeze(-1)
                    x_fb, _ = hard_detect_fn((h_open_eff.conj() / (h_open_eff.abs().square() + noise_var)) * y_k)
                else:
                    x_fb = x_hard
                d_fb = w_0.squeeze(-1) * x_fb
                D_k_T = d_fb.unsqueeze(1)
                Y_k_T = y_k.unsqueeze(1)

                H_hat_T, P_curr, _, _, _ = kalman_step(H_hat_T if k > 0 else H_minus_T, P_curr, Y_k_T, D_k_T, A if k > 0 else eye_nt, Q if k > 0 else torch.zeros_like(Q), R)
                h_hat_list.append(H_hat_T.transpose(-1, -2))
            else:
                h_hat_list.append(H_eq)

        h_hat_seq = torch.stack(h_hat_list, dim=1)
        syms_hat = torch.stack(syms_hat_list, dim=1)
        bits_hat = torch.stack(bits_hat_list, dim=1)
        return _finalize_result(H_true, h_hat_seq, bits_true, bits_hat, syms_hat, ber_fn)


def _finalize_result(
    H_true: torch.Tensor,
    h_hat_seq: torch.Tensor,
    bits_true: torch.Tensor,
    bits_hat: torch.Tensor,
    syms_hat: torch.Tensor,
    ber_fn: Callable[[torch.Tensor, torch.Tensor], float],
) -> TrackingResult:
    """Compute NMSE (per symbol / per link) and BER (overall / per link)."""
    err_sq = (H_true - h_hat_seq).abs().square().sum(dim=(-1, -2))
    sig_sq = H_true.abs().square().sum(dim=(-1, -2)).clamp_min(1e-12)
    nmse_bf = err_sq / sig_sq
    mse_per_symbol = nmse_bf.mean(dim=0)
    avg_mse = float(mse_per_symbol.mean().item())
    ber = ber_fn(bits_true, bits_hat)
    nmse_per_link = nmse_bf.mean(dim=1)
    ber_per_link = (bits_true != bits_hat).to(H_true.real.dtype).reshape(
        bits_true.shape[0], -1
    ).mean(dim=1)
    return TrackingResult(
        h_hat_seq=h_hat_seq,
        bits_hat=bits_hat,
        syms_hat=syms_hat,
        mse_per_symbol=mse_per_symbol,
        avg_mse=avg_mse,
        ber=ber,
        nmse_per_link=nmse_per_link,
        ber_per_link=ber_per_link,
    )
