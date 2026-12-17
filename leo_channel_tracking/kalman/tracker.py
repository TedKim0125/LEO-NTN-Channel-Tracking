"""Vectorized PyTorch Symbol-Based (SB) Kalman Channel Tracker.

Implements the exact transposed block/symbol-based Kalman recursions from:
- Paper 1: T. Yue et al., IEEE Commun. Lett., 2023, Eqs. (8)-(12)
- Ref. [14]: J. Zhu et al., IEEE SPAWC, 2007, Eqs. (8.1)-(8.5)

State-space convention (matching Ref. [14] Eq. (7) & Paper 1 Eqs. (8)-(12)):
    State:       H_k^T  in C^{B_batch x N_t x N_r}
    Observation: Y_k^T  in C^{B_batch x B_blk x N_r}   (B_blk = 1 for SB-Kalman)
    Meas. mat.:  D_k^T  in C^{B_batch x B_blk x N_t}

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
    """Outputs of one batched tracking run across a data frame."""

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
    """Perform orthogonal pilot LS initial channel estimation at frame start.

    Parameters
    ----------
    H_pilot : [batch, N_r, N_t], complex
        True channel at the start of the frame (k = 0).
    noise_var : float
        AWGN variance per Rx antenna.
    num_pilots : int, optional
        Length of orthogonal pilot sequence (>= N_t).

    Returns
    -------
    H_hat_0 : [batch, N_r, N_t], complex
        Initial channel estimate.
    P_0 : [batch, N_t, N_t], complex
        Theoretical LS initial estimation error covariance (noise_var / N_p) * I.
    """
    batch_size, num_rx, num_tx = H_pilot.shape
    device = H_pilot.device
    cdtype = H_pilot.dtype
    rdtype = H_pilot.real.dtype

    n_p = max(num_tx, num_pilots or num_tx)
    # Orthogonal DFT pilots with unit amplitude per entry (|p_{t,n}|^2 = 1).
    # Since H is normalized to E[|h_{r,t}|^2] = 1/N_t, each pilot slot has unit
    # average received signal power E[||H p_n||^2 / N_r] = 1.0, matching data SNR.
    P_mat = make_orthogonal_pilots(num_tx, n_p, str(device), cdtype)
    # Received pilot matrix Y_p = H_pilot @ P_mat + N_p: [batch, N_r, n_p]
    Y_clean = torch.matmul(H_pilot, P_mat.unsqueeze(0))
    std = math.sqrt(noise_var / 2.0)
    N_p = torch.complex(
        torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
    )
    Y_p = Y_clean + N_p

    # Since P_mat @ P_mat^H = n_p * I, LS estimate is H_hat_0 = Y_p @ P_mat^H / n_p
    H_hat_0 = torch.matmul(Y_p, P_mat.conj().T.unsqueeze(0)) / float(n_p)
    # Theoretical per-entry error variance = noise_var / n_p
    # (so total vector NMSE = N_t * noise_var / n_p = noise_var when n_p == N_t)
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
    """Execute one exact Kalman predict + update step in transposed matrix form.

    Parameters
    ----------
    H_hat_prev_T : [batch, N_t, N_r], complex
    P_prev       : [batch, N_t, N_t], complex
    Y_k_T        : [batch, B_blk, N_r], complex
    D_k_T        : [batch, B_blk, N_t], complex
    A            : [N_t, N_t] or [batch, N_t, N_t], complex
    Q            : [N_t, N_t] or [batch, N_t, N_t], complex
    R            : [B_blk, B_blk] or [batch, B_blk, B_blk], complex

    Returns
    -------
    H_hat_T   : [batch, N_t, N_r] posterior channel estimate
    P_k       : [batch, N_t, N_t] posterior error covariance
    H_minus_T : [batch, N_t, N_r] prior predicted channel
    P_minus   : [batch, N_t, N_t] prior error covariance
    K_k       : [batch, N_t, B_blk] Kalman gain
    """
    # 1. Predict (Eqs. 8-9 / Ref. [14] Eqs. 8.1-8.2)
    H_minus_T = torch.matmul(A, H_hat_prev_T)
    P_minus = torch.matmul(torch.matmul(A, P_prev), A.mH) + Q

    # 2. Kalman Gain (Eq. 10 / Ref. [14] Eq. 8.3)
    D_H = D_k_T.mH                                      # [batch, N_t, B_blk]
    Pm_DH = torch.matmul(P_minus, D_H)                  # [batch, N_t, B_blk]
    S_k = torch.matmul(D_k_T, Pm_DH) + R                # [batch, B_blk, B_blk]

    if S_k.shape[-1] == 1:
        # Fast scalar division for SB-Kalman (B_blk == 1)
        K_k = Pm_DH / S_k
    else:
        # General B_blk x B_blk solve (future-ready for BB-Kalman)
        K_k = torch.linalg.solve(S_k.mH, Pm_DH.mH).mH

    # 3. Measurement Update (Eqs. 11-12 / Ref. [14] Eqs. 8.4-8.5)
    innovation = Y_k_T - torch.matmul(D_k_T, H_minus_T) # [batch, B_blk, N_r]
    H_hat_T = H_minus_T + torch.matmul(K_k, innovation)

    # Numerically stable covariance update: P_k = P_minus - K_k @ (D_k^T @ P_minus)
    D_Pm = torch.matmul(D_k_T, P_minus)                 # [batch, B_blk, N_t]
    P_k = P_minus - torch.matmul(K_k, D_Pm)
    # Enforce Hermitian symmetry against float32 rounding drift
    P_k = 0.5 * (P_k + P_k.mH)

    return H_hat_T, P_k, H_minus_T, P_minus, K_k


class SBKalmanTracker:
    """Symbol-Based (B=1) & Block-Based (B>=1) Kalman Channel Tracker (Paper 1 Eqs. 8-12)."""

    def __init__(self, kalman_cfg: KalmanConfig) -> None:
        if kalman_cfg.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {kalman_cfg.block_size}")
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
            # Jakes temporal autocorrelation J_0(2 pi f_d_ut T_s) approx 1 - (pi f_d T_s)^2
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
        """Build per-link state transition matrices A_b in C^{batch x N_t x N_t}.

        Needed for OpenNTN system-level models (DenseUrban / Urban / SubUrban) and for
        per-link Paper 2 Eqs. (6)-(12) pilot Doppler estimation, where every link b has
        its own estimated Doppler nu_hat_b:
            A_b = J_0(2 pi f_{d,b}^{UT} T_s) * exp(j 2 pi nu_hat_b T_s) * I_{N_t}
        """
        device = estimated_sat_doppler_hz.device
        eye = torch.eye(num_tx_ant, dtype=cdtype, device=device).unsqueeze(0)
        batch = estimated_sat_doppler_hz.shape[0]
        if self.cfg.a_mode == "identity":
            return eye.expand(batch, -1, -1).clone()
        nu = estimated_sat_doppler_hz.to(torch.float64)
        fd = ut_max_doppler_hz.to(torch.float64)
        alpha_ut = torch.special.bessel_j0(2.0 * math.pi * fd * symbol_duration_s)
        phase = 2.0 * math.pi * nu * symbol_duration_s
        coeff = (alpha_ut * torch.exp(1j * phase)).to(cdtype)  # [batch]
        return eye * coeff.view(batch, 1, 1)

    def estimate_paper2_doppler_and_transition(
        self,
        H_pilot: torch.Tensor,
        snr_db: float,
        symbol_duration_s: float,
        beamformer: Optional[torch.Tensor] = None,
        ut_max_doppler_hz: float | torch.Tensor = 0.0,
        block_size: int = 1,
        coherent_beam: bool = False,
        inflation: float = 2.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, Paper2PilotDopplerEstimate]:
        """Estimate satellite Doppler via Paper 2 Eqs. (6)-(12) & build Kalman (A_sym, Q_blk).

        Replaces oracle/ephemeris Doppler knowledge completely: transmits S Zadoff-Chu
        pilot symbols through `H_pilot` with AWGN at `snr_db`, estimates per-link
        Doppler `nu_hat_hz` via PB-MMSE (Eq. 6) + Phase-Time Linear LS (Eq. 10) +
        de-rotation/prediction (Eqs. 11-12), and returns:
          - `A_sym`  : [batch, N_t, N_t] transition matrix carrying the estimated Doppler
                       compensation phase `exp(j 2*pi*nu_hat*T_s) * alpha_ut * I`.
          - `q_blk`  : [batch] analytical non-oracle block process noise variance from
                       Eq. (10)'s CRLB + UT mobility (no oracle `H_true` required!).
          - `est`    : full `Paper2PilotDopplerEstimate` (nu_hat_hz, alpha_hat, h_pred_eff).
        """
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

        # Analytical non-oracle block process noise Q_blk from Eq. (10) CRLB + UT mobility
        scale_ant = 1.0 if coherent_beam else (1.0 / float(num_tx))
        q_blk = (inflation * scale_ant * est.q_sym_per_link * float(block_size ** 2)).clamp_min(1e-7)
        return A_sym, q_blk, est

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
        step: int = 1,
    ):
        """Offline calibration of scalar process noise variance Q = q_var * I.

        Follows Ref. [14] ('off-line sample measurements and fine-tunings'):
        - MIMO multiplexing (coherent_beam=False): per-entry step variance
          E[|H_k^T - A H_{k-step}^T|^2].
        - Coherent UPA MISO (coherent_beam=True): total vector step variance
          E[||h_k - A h_{k-step}||^2] = N_t * q_entry, matching the effective
          variance w^T Q w^* along the unit-norm beamformer w when all N_t
          UPA elements rotate coherently (Paper 1 Eq. (6)).
        - `step`: 1 for SB-Kalman; B for BB-Kalman (with A = A_blk = A_sym^B).
        - `inflation`: standard Kalman process-noise inflation factor (>1) so a
          1st-order tracker follows deterministic residual Doppler phase ramps
          without phase-lag cycle slips.
        - `per_link=True`: return a [batch] tensor (one q per link), used for random
          system-level topologies whose UT speeds / Doppler differ per link.
        """
        # H_true: [batch, F, N_r, N_t] -> transpose last two: [batch, F, N_t, N_r]
        H_T = H_true.transpose(-1, -2)
        A_k = A.unsqueeze(1) if A.dim() == 3 else A  # broadcast batched A over time
        diff = H_T[:, step:] - torch.matmul(A_k, H_T[:, :-step])
        if coherent_beam:
            step_sq = diff.abs().square().sum(dim=-2)  # [batch, F-step, N_r]
        else:
            step_sq = diff.abs().square()              # [batch, F-step, N_t, N_r]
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
        mode: str = "sb_kalman",
        num_pilots: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run symbol-by-symbol transmission & tracking for MIMO (N_r >= N_t).

        Supported modes:
        - "perfect_csi": Genie-known H_true at every symbol (lower bound on BER).
        - "sb_kalman":   Decision-directed SB-Kalman: D_k built from hard-detected
                         QPSK symbols (the practical receiver; D_k is unknown).
        - "ga_kalman":   Genie-aided SB-Kalman: D_k built from the true transmitted
                         symbols (upper bound of SB-Kalman, no decision errors).
        """
        batch_size, F, num_rx, num_tx = H_true.shape
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        # Generate full received signal sequence Y[b, k] = H[b, k] @ d[b, k] + n[b, k]
        # syms_true: [batch, F, N_t] -> [batch, F, N_t, 1]
        Y_clean = torch.matmul(H_true, syms_true.unsqueeze(-1)).squeeze(-1)  # [batch, F, N_r]
        noise = torch.complex(
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        )
        Y_rx = Y_clean + noise

        # Frame-start initial CSI
        if init_state is not None and mode != "perfect_csi":
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        elif self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        # Process & measurement noise covariances
        q_val = q_var if q_var is not None else self.estimate_q_var_from_channel(H_true, A)
        Q = self._make_q_matrix(q_val, num_tx, cdtype, device)
        R = torch.tensor([[noise_var]], dtype=cdtype, device=device)
        eye_nt = torch.eye(num_tx, dtype=cdtype, device=device).unsqueeze(0)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, N_r]
        P_curr = P_0

        h_hat_list = []
        syms_hat_list = []
        bits_hat_list = []

        for k in range(F):
            y_k = Y_rx[:, k]  # [batch, N_r]

            # 1. Choose channel used for equalization at symbol k
            if mode == "perfect_csi":
                H_eq = H_true[:, k]
                H_minus_T = H_eq.transpose(-1, -2)
                P_minus = P_curr
            else:
                # Prior prediction for symbol k
                if k == 0:
                    H_minus_T = H_hat_T
                    P_minus = P_curr
                else:
                    H_minus_T = torch.matmul(A, H_hat_T)
                    P_minus = torch.matmul(torch.matmul(A, P_curr), A.mH) + Q
                H_eq = H_minus_T.transpose(-1, -2)  # [batch, N_r, N_t]

            # 2. MMSE MIMO Equalizer: (H^H H + sigma^2 I)^{-1} H^H y
            gram = torch.matmul(H_eq.mH, H_eq) + noise_var * eye_nt
            rhs = torch.matmul(H_eq.mH, y_k.unsqueeze(-1))
            d_soft = torch.linalg.solve(gram, rhs).squeeze(-1)  # [batch, N_t]

            # 3. Hard QPSK Detection
            d_hard, b_hard = hard_detect_fn(d_soft)
            syms_hat_list.append(d_hard)
            bits_hat_list.append(b_hard)

            # 4. Kalman Measurement Update
            if mode in ("sb_kalman", "ga_kalman"):
                d_fb = syms_true[:, k] if mode == "ga_kalman" else d_hard
                D_k_T = d_fb.unsqueeze(1)   # [batch, 1, N_t]
                Y_k_T = y_k.unsqueeze(1)    # [batch, 1, N_r]

                D_H = D_k_T.mH
                Pm_DH = torch.matmul(P_minus, D_H)
                S_k = torch.matmul(D_k_T, Pm_DH) + R
                K_k = Pm_DH / S_k

                innov = Y_k_T - torch.matmul(D_k_T, H_minus_T)
                H_hat_T = H_minus_T + torch.matmul(K_k, innov)
                P_curr = P_minus - torch.matmul(K_k, torch.matmul(D_k_T, P_minus))
                P_curr = 0.5 * (P_curr + P_curr.mH)
                h_hat_list.append(H_hat_T.transpose(-1, -2))
            else:
                h_hat_list.append(H_eq)

        h_hat_seq = torch.stack(h_hat_list, dim=1)     # [batch, F, N_r, N_t]
        syms_hat = torch.stack(syms_hat_list, dim=1)   # [batch, F, N_t]
        bits_hat = torch.stack(bits_hat_list, dim=1)   # [batch, F, N_t, m]
        return _finalize_result(H_true, h_hat_seq, bits_true, bits_hat, syms_hat, ber_fn)

    def run_mimo_block_kalman(
        self,
        H_true: torch.Tensor,
        bits_true: torch.Tensor,
        syms_true: torch.Tensor,
        snr_db: float,
        hard_detect_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        ber_fn: Callable[[torch.Tensor, torch.Tensor], float],
        A_sym: torch.Tensor,
        block_size: int = 10,
        q_var=None,
        mode: str = "bb_kalman",
        num_pilots: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run Block-Based (BB) Kalman channel tracking for MIMO (Paper 1 Sec. III, Eqs. 8-12).

        Groups `block_size = B` consecutive symbols into a block and executes ONE
        block-level Kalman predict+update per block (ceil(F / B) updates per frame
        instead of F). Reduces identically to SB-Kalman when B = 1.

        Inside block m (symbols j = 0, ..., b_len - 1), the known coarse orbital
        Doppler phase factor phi_j = (A_sym[0,0] / |A_sym[0,0]|)^j is compensated
        before MMSE equalization and block Kalman update, so intra-block channel
        aging is governed solely by residual satellite Doppler + UT mobility.

        Supported modes:
        - "perfect_csi"  : Genie-known H_true at every symbol.
        - "bb_kalman"    : Decision-directed BB-Kalman (D_m built from hard QPSK decisions).
        - "ga_bb_kalman" : Genie-aided BB-Kalman (D_m built from true transmitted symbols).
        """
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        batch_size, F, num_rx, num_tx = H_true.shape
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        # Received signal sequence Y[b, k] = H[b, k] @ d[b, k] + n[b, k]
        Y_clean = torch.matmul(H_true, syms_true.unsqueeze(-1)).squeeze(-1)  # [batch, F, N_r]
        if noise is None:
            noise = torch.complex(
                torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
                torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            )
        Y_rx = Y_clean + noise

        # Frame-start initial CSI
        if init_state is not None:
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi" or self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        # Per-symbol unit-magnitude coarse orbital phase factor & block transition matrix A^B
        a00 = A_sym[0, 0] if A_sym.dim() == 2 else A_sym[:, 0, 0]
        phi_step = a00 / a00.abs().clamp_min(1e-12)
        A_blk = torch.linalg.matrix_power(A_sym, block_size)

        # Calibrate block process noise Q_blk over step = B symbols
        if q_var is not None:
            q_val = q_var
        elif block_size < F:
            q_val = self.estimate_q_var_from_channel(H_true, A_blk, step=block_size)
        else:
            q_val = self.estimate_q_var_from_channel(H_true, A_sym, step=1) * float(block_size)
        Q_blk = self._make_q_matrix(q_val, num_tx, cdtype, device)
        eye_nt = torch.eye(num_tx, dtype=cdtype, device=device).unsqueeze(0)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, N_r]
        P_curr = P_0

        h_hat_chunks = []
        syms_hat_chunks = []
        bits_hat_chunks = []

        for start in range(0, F, block_size):
            end = min(start + block_size, F)
            b_len = end - start
            Y_blk = Y_rx[:, start:end]  # [batch, b_len, N_r]

            if mode == "perfect_csi":
                H_eq_blk = H_true[:, start:end]  # [batch, b_len, N_r, N_t]
                gram = torch.matmul(H_eq_blk.mH, H_eq_blk) + noise_var * eye_nt.unsqueeze(1)
                rhs = torch.matmul(H_eq_blk.mH, Y_blk.unsqueeze(-1))
                d_soft = torch.linalg.solve(gram, rhs).squeeze(-1)  # [batch, b_len, N_t]
                d_hard, b_hard = hard_detect_fn(d_soft)
                h_hat_chunks.append(H_eq_blk)
                syms_hat_chunks.append(d_hard)
                bits_hat_chunks.append(b_hard)
                continue

            # 1. Block Prior Prediction (Paper 1 Eqs. 8-9, once per block!)
            if start == 0:
                H_minus_T = H_hat_T
                P_minus = P_curr
            else:
                H_minus_T = torch.matmul(A_blk, H_hat_T)
                P_minus = torch.matmul(torch.matmul(A_blk, P_curr), A_blk.mH) + Q_blk

            H_eq_ref = H_minus_T.transpose(-1, -2)  # [batch, N_r, N_t]

            # Intra-block known coarse orbital phase factors phi_j = phi_step^j (j=0..b_len-1)
            j_idx = torch.arange(b_len, device=device, dtype=rdtype)
            if phi_step.dim() == 0:
                phi = torch.pow(phi_step, j_idx).view(1, b_len, 1)         # [1, b_len, 1]
            else:
                phi = torch.pow(phi_step.unsqueeze(1), j_idx.unsqueeze(0)).unsqueeze(-1)

            # De-rotate received block back to block reference instant:
            # Y_tilde[:, j] = conj(phi_j) * Y_blk[:, j]
            Y_tilde_T = Y_blk * phi.conj()  # [batch, b_len, N_r]

            # 2. Vectorized MMSE Equalization for all b_len symbols using ONE Gram solve!
            # (H^H H + sigma^2 I)^{-1} H^H Y_tilde^T  -> [batch, N_t, b_len]
            gram = torch.matmul(H_eq_ref.mH, H_eq_ref) + noise_var * eye_nt
            rhs = torch.matmul(H_eq_ref.mH, Y_tilde_T.transpose(-1, -2))   # [batch, N_t, b_len]
            d_soft = torch.linalg.solve(gram, rhs).transpose(-1, -2)       # [batch, b_len, N_t]

            # 3. Hard QPSK Detection for the entire block
            d_hard, b_hard = hard_detect_fn(d_soft)
            syms_hat_chunks.append(d_hard)
            bits_hat_chunks.append(b_hard)

            # 4. Block-Based Kalman Measurement Update (Paper 1 Eqs. 10-12)
            D_m_T = syms_true[:, start:end] if mode == "ga_bb_kalman" else d_hard  # [batch, b_len, N_t]
            R_blk = torch.eye(b_len, dtype=cdtype, device=device) * noise_var      # [b_len, b_len]

            D_H = D_m_T.mH                                      # [batch, N_t, b_len]
            Pm_DH = torch.matmul(P_minus, D_H)                  # [batch, N_t, b_len]
            S_m = torch.matmul(D_m_T, Pm_DH) + R_blk            # [batch, b_len, b_len]
            if b_len == 1:
                K_m = Pm_DH / S_m
            else:
                K_m = torch.linalg.solve(S_m.mH, Pm_DH.mH).mH   # [batch, N_t, b_len]

            innov = Y_tilde_T - torch.matmul(D_m_T, H_minus_T)  # [batch, b_len, N_r]
            H_hat_T = H_minus_T + torch.matmul(K_m, innov)      # [batch, N_t, N_r]
            P_curr = P_minus - torch.matmul(K_m, torch.matmul(D_m_T, P_minus))
            P_curr = 0.5 * (P_curr + P_curr.mH)

            # Reconstruct per-symbol channel estimates across the block: phi_j * H_hat_m
            H_post = H_hat_T.transpose(-1, -2).unsqueeze(1) * phi.unsqueeze(-1)  # [batch, b_len, N_r, N_t]
            h_hat_chunks.append(H_post)

        h_hat_seq = torch.cat(h_hat_chunks, dim=1)     # [batch, F, N_r, N_t]
        syms_hat = torch.cat(syms_hat_chunks, dim=1)   # [batch, F, N_t]
        bits_hat = torch.cat(bits_hat_chunks, dim=1)   # [batch, F, N_t, m]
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
        mode: str = "sb_kalman",
        num_pilots: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run symbol-by-symbol downlink tracking for LEO mMIMO UPA -> single-antenna UT.

        Paper 1 downlink model: y_k = h_k^H s_k + n_k (here written via H_true[:, k, 0, :]
        as y_k = h_row_k @ s_k + n_k, with single-stream MRT precoder s_k = w_0 * x_k,
        where w_0 = h_hat_0^H / ||h_hat_0|| is the unit-norm transmit beamformer computed
        from initial CSI). The UT equalizes scalar x_k, forms d_hat_k = w_0 * x_hat_k,
        and updates the full N_t-dimensional channel vector via SB-Kalman.
        """
        batch_size, F, num_rx, num_tx = H_true.shape
        assert num_rx == 1, f"MISO mode expects num_rx=1, got {num_rx}"
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        # Frame-start initial CSI
        if init_state is not None and mode != "perfect_csi":
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        elif self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        # Unit-norm downlink MRT beamformer aligned with initial channel (constant over frame)
        # w_0: [batch, N_t, 1]
        h0_ref = H_true[:, 0, 0, :] if mode == "perfect_csi" else H_hat_0[:, 0, :]
        w_0 = h0_ref.conj() / h0_ref.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        w_0 = w_0.unsqueeze(-1)  # [batch, N_t, 1]

        # Transmitted precoded signal vector s_k = w_0 * x_k -> [batch, F, N_t]
        # syms_true: [batch, F, 1]
        S_tx = w_0.squeeze(-1).unsqueeze(1) * syms_true  # [batch, F, N_t]
        # Received scalar signal y_k = h_row_k @ s_k + n_k: [batch, F, 1]
        Y_clean = torch.matmul(H_true, S_tx.unsqueeze(-1)).squeeze(-1)  # [batch, F, 1]
        # Normalize noise relative to unit average effective power E[|h @ w|^2] ~ 1
        noise = torch.complex(
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        )
        Y_rx = Y_clean + noise

        # Process & measurement noise covariances
        q_val = (
            q_var
            if q_var is not None
            else self.estimate_q_var_from_channel(H_true, A, coherent_beam=True)
        )
        Q = self._make_q_matrix(q_val, num_tx, cdtype, device)
        R = torch.tensor([[noise_var]], dtype=cdtype, device=device)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, 1]
        P_curr = P_0

        h_hat_list = []
        syms_hat_list = []
        bits_hat_list = []

        for k in range(F):
            y_k = Y_rx[:, k]  # [batch, 1]

            # 1. Predicted channel for equalization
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
                H_eq = H_minus_T.transpose(-1, -2)  # [batch, 1, N_t]

            # 2. Effective scalar channel h_eff = H_eq @ w_0 -> [batch, 1]
            h_eff = torch.matmul(H_eq, w_0).squeeze(-1)  # [batch, 1]
            # MMSE scalar equalizer
            x_soft = (h_eff.conj() / (h_eff.abs().square() + noise_var)) * y_k

            # 3. Hard QPSK detection
            x_hard, b_hard = hard_detect_fn(x_soft)
            syms_hat_list.append(x_hard)
            bits_hat_list.append(b_hard)

            # 4. Full N_t-dimensional SB-Kalman update
            if mode in ("sb_kalman", "ga_kalman"):
                x_fb = syms_true[:, k] if mode == "ga_kalman" else x_hard  # [batch, 1]
                # Reconstructed precoded transmit vector d_fb = w_0 * x_fb -> [batch, N_t]
                d_fb = w_0.squeeze(-1) * x_fb
                D_k_T = d_fb.unsqueeze(1)  # [batch, 1, N_t]
                Y_k_T = y_k.unsqueeze(1)   # [batch, 1, 1]

                D_H = D_k_T.mH
                Pm_DH = torch.matmul(P_minus, D_H)
                S_k = torch.matmul(D_k_T, Pm_DH) + R
                K_k = Pm_DH / S_k

                innov = Y_k_T - torch.matmul(D_k_T, H_minus_T)
                H_hat_T = H_minus_T + torch.matmul(K_k, innov)
                P_curr = P_minus - torch.matmul(K_k, torch.matmul(D_k_T, P_minus))
                P_curr = 0.5 * (P_curr + P_curr.mH)
                h_hat_list.append(H_hat_T.transpose(-1, -2))
            else:
                h_hat_list.append(H_eq)

        h_hat_seq = torch.stack(h_hat_list, dim=1)    # [batch, F, 1, N_t]
        syms_hat = torch.stack(syms_hat_list, dim=1)  # [batch, F, 1]
        bits_hat = torch.stack(bits_hat_list, dim=1)  # [batch, F, 1, m]
        return _finalize_result(H_true, h_hat_seq, bits_true, bits_hat, syms_hat, ber_fn)

    def run_miso_block_kalman(
        self,
        H_true: torch.Tensor,
        bits_true: torch.Tensor,
        syms_true: torch.Tensor,
        snr_db: float,
        hard_detect_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        ber_fn: Callable[[torch.Tensor, torch.Tensor], float],
        A_sym: torch.Tensor,
        block_size: int = 10,
        q_var=None,
        mode: str = "bb_kalman",
        num_pilots: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> TrackingResult:
        """Run Block-Based (BB) Kalman downlink tracking for LEO mMIMO UPA -> 1-Ant UT.

        Implements Paper 1 Sec. III (Eqs. 8-12) for the downlink UPA model:
            y_k = h_k @ (w_0 x_k) + n_k
        Grouping `block_size = B` symbols reduces the number of N_t x N_t covariance
        updates per frame from F down to ceil(F / B). Reduces identically to
        `run_miso_beamformed(..., mode="sb_kalman")` when B = 1.
        """
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        batch_size, F, num_rx, num_tx = H_true.shape
        assert num_rx == 1, f"MISO BB-Kalman expects num_rx=1, got {num_rx}"
        device = str(H_true.device)
        cdtype = H_true.dtype
        rdtype = H_true.real.dtype

        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)

        # Frame-start initial CSI
        if init_state is not None and mode != "perfect_csi":
            H_hat_0, P_0 = init_state[0].clone(), init_state[1].clone()
        elif mode == "perfect_csi" or self.cfg.init_csi_mode == "perfect_t0":
            H_hat_0 = H_true[:, 0].clone()
            P_0 = torch.zeros(batch_size, num_tx, num_tx, dtype=cdtype, device=device)
        else:
            H_hat_0, P_0 = pilot_ls_init(H_true[:, 0], noise_var, num_pilots=num_pilots)
            if self.cfg.init_p_mode == "zero":
                P_0 = torch.zeros_like(P_0)

        # Unit-norm downlink MRT beamformer from initial CSI: w_0 [batch, N_t, 1]
        h0_ref = H_true[:, 0, 0, :] if mode == "perfect_csi" else H_hat_0[:, 0, :]
        w_0 = h0_ref.conj() / h0_ref.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        w_0 = w_0.unsqueeze(-1)  # [batch, N_t, 1]

        # Transmitted precoded vectors s_k = w_0 * x_k -> received scalar y_k
        S_tx = w_0.squeeze(-1).unsqueeze(1) * syms_true  # [batch, F, N_t]
        Y_clean = torch.matmul(H_true, S_tx.unsqueeze(-1)).squeeze(-1)  # [batch, F, 1]
        noise = torch.complex(
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
            torch.randn(Y_clean.shape, dtype=rdtype, device=device) * std,
        )
        Y_rx = Y_clean + noise

        # Coarse orbital phase step & block transition matrix A_blk = A_sym^B
        a00 = A_sym[0, 0] if A_sym.dim() == 2 else A_sym[:, 0, 0]
        phi_step = a00 / a00.abs().clamp_min(1e-12)
        A_blk = torch.linalg.matrix_power(A_sym, block_size)

        # Calibrate coherent-beam block process noise Q_blk over step = B symbols
        if q_var is not None:
            q_val = q_var
        elif block_size < F:
            q_val = self.estimate_q_var_from_channel(
                H_true, A_blk, coherent_beam=True, step=block_size
            )
        else:
            q_val = (
                self.estimate_q_var_from_channel(H_true, A_sym, coherent_beam=True, step=1)
                * float(block_size)
            )
        Q_blk = self._make_q_matrix(q_val, num_tx, cdtype, device)

        H_hat_T = H_hat_0.transpose(-1, -2).contiguous()  # [batch, N_t, 1]
        P_curr = P_0

        h_hat_chunks = []
        syms_hat_chunks = []
        bits_hat_chunks = []

        for start in range(0, F, block_size):
            end = min(start + block_size, F)
            b_len = end - start
            Y_blk = Y_rx[:, start:end]  # [batch, b_len, 1]

            if mode == "perfect_csi":
                H_eq_blk = H_true[:, start:end]  # [batch, b_len, 1, N_t]
                h_eff = torch.matmul(H_eq_blk, w_0.unsqueeze(1)).squeeze(-1)  # [batch, b_len, 1]
                x_soft = (h_eff.conj() / (h_eff.abs().square() + noise_var)) * Y_blk
                x_hard, b_hard = hard_detect_fn(x_soft)
                h_hat_chunks.append(H_eq_blk)
                syms_hat_chunks.append(x_hard)
                bits_hat_chunks.append(b_hard)
                continue

            # 1. Block Prior Prediction (Paper 1 Eqs. 8-9, once per B symbols!)
            if start == 0:
                H_minus_T = H_hat_T
                P_minus = P_curr
            else:
                H_minus_T = torch.matmul(A_blk, H_hat_T)
                P_minus = torch.matmul(torch.matmul(A_blk, P_curr), A_blk.mH) + Q_blk

            H_eq_ref = H_minus_T.transpose(-1, -2)  # [batch, 1, N_t]

            # Intra-block known coarse orbital phase factor phi_j = phi_step^j
            j_idx = torch.arange(b_len, device=device, dtype=rdtype)
            if phi_step.dim() == 0:
                phi = torch.pow(phi_step, j_idx).view(1, b_len, 1)  # [1, b_len, 1]
            else:
                phi = torch.pow(phi_step.unsqueeze(1), j_idx.unsqueeze(0)).unsqueeze(-1)

            # De-rotate received block back to block reference instant
            Y_tilde_T = Y_blk * phi.conj()  # [batch, b_len, 1]

            # 2. Vectorized MMSE scalar equalization for all b_len symbols in the block
            h_eff = torch.matmul(H_eq_ref, w_0)  # [batch, 1, 1]
            x_soft = (h_eff.conj() / (h_eff.abs().square() + noise_var)) * Y_tilde_T

            # 3. Hard QPSK detection for the entire block
            x_hard, b_hard = hard_detect_fn(x_soft)
            syms_hat_chunks.append(x_hard)
            bits_hat_chunks.append(b_hard)

            # 4. Block-Based Kalman Measurement Update (Paper 1 Eqs. 10-12)
            x_fb = syms_true[:, start:end] if mode == "ga_bb_kalman" else x_hard  # [batch, b_len, 1]
            # Reconstructed block transmit matrix D_m^T = x_fb * w_0^T: [batch, b_len, N_t]
            D_m_T = x_fb * w_0.transpose(-1, -2)
            R_blk = torch.eye(b_len, dtype=cdtype, device=device) * noise_var

            D_H = D_m_T.mH                                      # [batch, N_t, b_len]
            Pm_DH = torch.matmul(P_minus, D_H)                  # [batch, N_t, b_len]
            S_m = torch.matmul(D_m_T, Pm_DH) + R_blk            # [batch, b_len, b_len]
            if b_len == 1:
                K_m = Pm_DH / S_m
            else:
                K_m = torch.linalg.solve(S_m.mH, Pm_DH.mH).mH   # [batch, N_t, b_len]

            innov = Y_tilde_T - torch.matmul(D_m_T, H_minus_T)  # [batch, b_len, 1]
            H_hat_T = H_minus_T + torch.matmul(K_m, innov)      # [batch, N_t, 1]
            P_curr = P_minus - torch.matmul(K_m, torch.matmul(D_m_T, P_minus))
            P_curr = 0.5 * (P_curr + P_curr.mH)

            H_post = H_hat_T.transpose(-1, -2).unsqueeze(1) * phi.unsqueeze(-1)  # [batch, b_len, 1, N_t]
            h_hat_chunks.append(H_post)

        h_hat_seq = torch.cat(h_hat_chunks, dim=1)    # [batch, F, 1, N_t]
        syms_hat = torch.cat(syms_hat_chunks, dim=1)  # [batch, F, 1]
        bits_hat = torch.cat(bits_hat_chunks, dim=1)  # [batch, F, 1, m]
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
    # Normalized MSE per symbol: ||H - H_hat||_F^2 / ||H||_F^2, averaged over batch
    err_sq = (H_true - h_hat_seq).abs().square().sum(dim=(-1, -2))   # [batch, F]
    sig_sq = H_true.abs().square().sum(dim=(-1, -2)).clamp_min(1e-12)
    nmse_bf = err_sq / sig_sq                                        # [batch, F]
    mse_per_symbol = nmse_bf.mean(dim=0)                             # [F]
    avg_mse = float(mse_per_symbol.mean().item())
    ber = ber_fn(bits_true, bits_hat)
    nmse_per_link = nmse_bf.mean(dim=1)                              # [batch]
    ber_per_link = (bits_true != bits_hat).to(H_true.real.dtype).reshape(
        bits_true.shape[0], -1
    ).mean(dim=1)                                                    # [batch]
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
