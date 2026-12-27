"""Shared Paper 2 (Eqs. 6-12) Pilot-Based Doppler Estimation, Prediction & Compensation.

Implements the data-independent Stage-1 Doppler estimation & compensation front-end
from Darya & Abdallah, "Data-Aided Channel and Doppler Estimation for mMIMO LEO
SatComs With Uncompensated Doppler," IEEE WCL, 2026 (Section III-A, Eqs. 6-12):

  1. Eq. (6)  PB-MMSE pilot channel estimation:
         h_hat_s = (sigma_h^2 * x_s^* / (sigma_h^2 * |x_s|^2 + sigma_n^2)) * y_s
  2. Eqs. (8)-(10) Phase-Time Linear Regression (LS) Doppler estimation:
         [2*pi*nu_hat, phi_hat]^T = X_S^dagger @ unwrap(angle(h_hat))
     (preceded by zero-padded FFT coarse de-rotation so large uncompensated LEO
     Doppler up to +/- 1/(2*T_s) never suffers 2*pi phase-wrapping cycle slips).
  3. Eq. (11) Doppler de-rotation & complex channel gain estimation:
         alpha_hat = (1/S) * sum_{s=1}^S h_hat_s * exp(-j 2*pi*nu_hat * s * T_s)
  4. Eq. (12) Full-frame channel prediction:
         h_pred_k = alpha_hat * exp(+j 2*pi*nu_hat * k * T_s)

Used identically by BOTH:
  - `leo_channel_tracking/kalman/`: replaces oracle/ephemeris satellite Doppler in
    symbol-by-symbol Kalman tracking with pilot-based Doppler estimation + compensation.
  - `leo_channel_tracking/doppler_aided/`: drives Stage-1 PB-MMSE and Doppler-aware
    symbol-by-symbol Kalman (`PB-Kalman`, `DD-Kalman`, `GA-Kalman`) and EKF trackers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Paper2PilotDopplerEstimate:
    """Outputs of Paper 2 Eqs. (6)-(12) pilot Doppler estimation & compensation."""

    h_pilot_mmse: torch.Tensor       # [N, ..., S] Eq. (6) PB-MMSE pilot channel
    nu_hat_hz: torch.Tensor          # [N] Eq. (10) estimated Doppler [Hz] in [-1/(2T), +1/(2T))
    alpha_hat: torch.Tensor          # [N, ...] Eq. (11) de-rotated complex channel gain
    h_pred_eff: torch.Tensor         # [N, ..., S_tot] Eq. (12) predicted channel across frame
    sigma_nu_crlb_hz: torch.Tensor   # [N] analytical CRLB std of residual Doppler error [Hz]
    q_sym_per_link: torch.Tensor     # [N] analytical per-symbol residual drift variance (non-oracle)


def unwrap_phase(angles: torch.Tensor) -> torch.Tensor:
    """Vectorized 1D phase unwrap along the last dimension (float64)."""
    diff = angles[..., 1:] - angles[..., :-1]
    diff_mod = (diff + math.pi) % (2.0 * math.pi) - math.pi
    diff_mod = torch.where(
        (diff_mod == -math.pi) & (diff > 0),
        torch.full_like(diff_mod, math.pi),
        diff_mod,
    )
    return torch.cat(
        [angles[..., :1], angles[..., :1] + torch.cumsum(diff_mod, dim=-1)],
        dim=-1,
    )


def generate_zc_sequence(
    num_pilots: int,
    root: int = 1,
    device: str = "cpu",
    cdtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Generate a unit-modulus Zadoff-Chu pilot sequence of length S (Paper 2 Sec. III)."""
    n = torch.arange(num_pilots, device=device, dtype=torch.float64)
    if num_pilots % 2 == 1:
        phase = -math.pi * float(root) * n * (n + 1.0) / float(num_pilots)
    else:
        phase = -math.pi * float(root) * (n ** 2) / float(num_pilots)
    return torch.exp(1j * phase).to(dtype=cdtype)


def build_phase_time_pinv(
    num_samples: int,
    T_step: float,
    device: str | torch.device = "cpu",
    start_index: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct time vector t_s and pseudo-inverse X_S^dagger for Paper 2 Eq. (10).

    Parameters
    ----------
    num_samples : int
        Number of consecutive temporal samples S.
    T_step : float
        Sampling period between consecutive samples [s].
    start_index : int
        Starting time index (1 matches Paper 2's s = 1..S; 0 for 0..S-1).

    Returns
    -------
    t_vec  : [S], float64
    X_pinv : [2, S], float64  where X = [t_vec, 1]
    """
    t_vec = (
        torch.arange(start_index, start_index + num_samples, device=device, dtype=torch.float64)
        * float(T_step)
    )
    X = torch.stack([t_vec, torch.ones_like(t_vec)], dim=-1)  # [S, 2]
    X_pinv = torch.linalg.pinv(X)  # [2, S]
    return t_vec, X_pinv


def estimate_doppler_phase_ls(
    h_seq: torch.Tensor,
    X_pinv: torch.Tensor,
    t_vec: torch.Tensor,
    T_step: float,
    n_fft: int = 2048,
) -> torch.Tensor:
    """Paper 2 Eq. (10) Phase-Time Linear Regression LS Doppler Estimator.

    Supports BOTH:
      - 2D scalar sequences `h_seq` of shape `[N, L]` (exact Paper 2 Eq. 10)
      - 3D multi-branch / multi-antenna sequences `h_seq` of shape `[N, C, L]`
        sharing a common satellite orbital Doppler (coherently sums power spectra
        across branches for coarse FFT peak, then power-weights Eq. (10) slopes).

    Uses zero-padded FFT coarse de-rotation before `unwrap(angle(.))` + exact Eq. (10)
    linear regression `[2*pi*d_nu, phi]^T = X^dagger @ angle(h_derot)` so high
    uncompensated LEO Doppler up to +/- 1/(2*T_step) never suffers 2*pi cycle slips.
    """
    h64 = h_seq.to(torch.complex128)
    is_3d = h64.dim() == 3
    if not is_3d:
        h64 = h64.unsqueeze(1)  # [N, 1, L]

    # Non-coherent power spectrum accumulation across Rx branches C
    spec = torch.fft.fft(h64, n=n_fft, dim=-1).abs().square().sum(dim=1)  # [N, n_fft]
    freq_grid = torch.fft.fftfreq(n_fft, d=T_step, device=h64.device, dtype=torch.float64)
    nu0 = freq_grid[spec.argmax(dim=-1)]  # [N]

    # De-rotate by coarse frequency so residual phase is smoothly centered near 0
    phase_coarse = torch.exp(-1j * 2.0 * math.pi * nu0[:, None, None] * t_vec[None, None, :])
    h_derot = h64 * phase_coarse  # [N, C, L]
    ang_unwrap = unwrap_phase(torch.angle(h_derot))  # [N, C, L]

    # Exact Eq. (10): [2*pi*d_nu, phi]^T = X^dagger @ ang_unwrap
    params = torch.matmul(ang_unwrap, X_pinv.T)  # [N, C, 2]
    d_nu_branch = params[..., 0] / (2.0 * math.pi)  # [N, C]

    if is_3d:
        # Power-weighted combine across Rx branches (strong co-pol dominates)
        weights = h64.abs().square().sum(dim=-1)  # [N, C]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-18)
        d_nu = (weights * d_nu_branch).sum(dim=-1)  # [N]
    else:
        d_nu = d_nu_branch.squeeze(1)  # [N]

    nu_est = nu0 + d_nu
    # Fold into principal Nyquist interval [-1/(2*T_step), +1/(2*T_step))
    f_nyq = 0.5 / T_step
    nu_est = ((nu_est + f_nyq) % (2.0 * f_nyq)) - f_nyq
    return nu_est


def compensate_doppler(
    signal: torch.Tensor,
    nu_hat_hz: torch.Tensor,
    t_vec: torch.Tensor,
    time_dim: int = 1,
) -> torch.Tensor:
    """Apply Doppler compensation (de-rotation) exp(-j 2*pi*nu_hat*t) along `time_dim`."""
    nu = nu_hat_hz.to(device=signal.device, dtype=torch.float64)
    t = t_vec.to(device=signal.device, dtype=torch.float64)
    phase = torch.exp(-1j * 2.0 * math.pi * nu[:, None] * t[None, :])  # [N, T]
    # Reshape phase to broadcast with `signal`
    nd = signal.dim()
    td = time_dim % nd
    shape = [1] * nd
    shape[0] = signal.shape[0]
    shape[td] = signal.shape[td]
    return (signal.to(torch.complex128) * phase.reshape(shape)).to(signal.dtype)


def reconstruct_doppler(
    signal_comp: torch.Tensor,
    nu_hat_hz: torch.Tensor,
    t_vec: torch.Tensor,
    time_dim: int = 1,
) -> torch.Tensor:
    """Re-apply Doppler phase exp(+j 2*pi*nu_hat*t) to reconstruct time-varying CSI."""
    return compensate_doppler(signal_comp, -nu_hat_hz, t_vec, time_dim=time_dim)


def estimate_doppler_paper2_from_pilots(
    y_pilot: torch.Tensor,
    x_pilots: torch.Tensor,
    sigma_n2: torch.Tensor,
    T_step: float,
    sigma_h2: float = 1.0,
    frame_length: Optional[int] = None,
    ut_max_doppler_hz: float | torch.Tensor = 0.0,
    n_fft: int = 2048,
) -> Paper2PilotDopplerEstimate:
    """Run Paper 2 Eqs. (6)-(12) on noisy pilot observations `[N, S]` or `[N, C, S]`.

    Parameters
    ----------
    y_pilot : [N, S] or [N, C, S], complex
        Noisy received pilot symbols.
    x_pilots : [S] or [N, S], complex
        Unit-modulus pilot symbols (e.g. Zadoff-Chu).
    sigma_n2 : float or [N] tensor
        AWGN noise variance per Rx branch.
    T_step : float
        Pilot symbol period [s].
    sigma_h2 : float
        Prior average channel gain power (Eq. 6).
    frame_length : int, optional
        Total length for Eq. (12) channel prediction (defaults to S).
    ut_max_doppler_hz : float or [N] tensor
        Optional UT mobility Doppler [Hz] for analytical residual Q calculation.
    """
    device = y_pilot.device
    orig_dtype = y_pilot.dtype
    is_3d = y_pilot.dim() == 3
    N = y_pilot.shape[0]
    C = y_pilot.shape[1] if is_3d else 1
    S = y_pilot.shape[-1]
    S_tot = frame_length if frame_length is not None else S

    y64 = y_pilot.to(torch.complex128)
    x_p = x_pilots.to(device=device, dtype=torch.complex128)
    if x_p.dim() == 1:
        x_p = x_p.unsqueeze(0).expand(N, -1)  # [N, S]
    if isinstance(sigma_n2, torch.Tensor):
        sig2 = sigma_n2.to(device=device, dtype=torch.float64).reshape(N)
    else:
        sig2 = torch.full((N,), float(sigma_n2), device=device, dtype=torch.float64)

    # Eq. (6): PB-MMSE pilot channel estimate
    if is_3d:
        xp_b = x_p[:, None, :]         # [N, 1, S]
        s2_b = sig2[:, None, None]     # [N, 1, 1]
    else:
        xp_b = x_p                     # [N, S]
        s2_b = sig2[:, None]           # [N, 1]
    h_pb = (sigma_h2 * xp_b.conj() / (sigma_h2 * xp_b.abs().square() + s2_b)) * y64

    # Eqs. (8)-(10): Phase-Time Linear LS Doppler estimate
    t_p, X_S_pinv = build_phase_time_pinv(S, T_step, device=device, start_index=1)
    nu_hat = estimate_doppler_phase_ls(h_pb, X_S_pinv, t_p, T_step, n_fft=n_fft)  # [N]

    # Eq. (11): Doppler de-rotation & complex channel gain alpha_hat
    if is_3d:
        derot_p = torch.exp(-1j * 2.0 * math.pi * nu_hat[:, None, None] * t_p[None, None, :])
    else:
        derot_p = torch.exp(-1j * 2.0 * math.pi * nu_hat[:, None] * t_p[None, :])
    alpha_hat = (h_pb * derot_p).mean(dim=-1)  # [N] or [N, C]

    # Eq. (12): Full-frame channel prediction h_pred_k = alpha_hat * exp(+j 2*pi*nu_hat*t_k)
    t_all = torch.arange(1, S_tot + 1, device=device, dtype=torch.float64) * float(T_step)
    if is_3d:
        rot_all = torch.exp(1j * 2.0 * math.pi * nu_hat[:, None, None] * t_all[None, None, :])
        h_pred = alpha_hat[:, :, None] * rot_all
    else:
        rot_all = torch.exp(1j * 2.0 * math.pi * nu_hat[:, None] * t_all[None, :])
        h_pred = alpha_hat[:, None] * rot_all

    # Analytical CRLB of Paper 2 Eq. (10) frequency estimation error:
    #   Var(2*pi*d_nu*T_step) = 12 * sigma_n^2 / (C * S * (S^2 - 1))
    denom_crlb = float(C * S * max(S * S - 1, 1))
    var_omega_crlb = (12.0 * sig2 / denom_crlb).clamp_min(1e-10)  # [N] rad^2 / sym^2
    sigma_nu_crlb_hz = torch.sqrt(var_omega_crlb) / (2.0 * math.pi * T_step)

    if isinstance(ut_max_doppler_hz, torch.Tensor):
        fd_ut = ut_max_doppler_hz.to(device=device, dtype=torch.float64).reshape(N)
    else:
        fd_ut = torch.full((N,), float(ut_max_doppler_hz), device=device, dtype=torch.float64)
    var_omega_ut = (2.0 * math.pi * fd_ut * T_step) ** 2
    q_sym_per_link = (var_omega_crlb + var_omega_ut).clamp_min(1e-7)

    return Paper2PilotDopplerEstimate(
        h_pilot_mmse=h_pb.to(orig_dtype),
        nu_hat_hz=nu_hat,
        alpha_hat=alpha_hat.to(orig_dtype),
        h_pred_eff=h_pred.to(orig_dtype),
        sigma_nu_crlb_hz=sigma_nu_crlb_hz,
        q_sym_per_link=q_sym_per_link,
    )


def run_pilot_preamble_paper2(
    H_pilot: torch.Tensor,
    snr_db: float,
    symbol_duration_s: float,
    beamformer: Optional[torch.Tensor] = None,
    ut_max_doppler_hz: float | torch.Tensor = 0.0,
    frame_length: Optional[int] = None,
    sigma_h2: float = 1.0,
    n_fft: int = 2048,
) -> Paper2PilotDopplerEstimate:
    """Transmit S Zadoff-Chu pilot symbols over OpenNTN channel `H_pilot` and run Paper 2 Eqs. (6)-(12).

    Completely eliminates oracle Doppler assumptions: the receiver observes ONLY
    the AWGN-corrupted pilot signal `Y_p` and estimates the satellite Doppler shift
    `nu_hat_hz` (exact modulo 1/T_s at every symbol instant) via PB-MMSE + Phase-Time LS.

    Parameters
    ----------
    H_pilot : [batch, S, N_r, N_t], complex
        True time-varying OpenNTN channel over the S-symbol Doppler pilot preamble.
    snr_db : float
        Received SNR [dB] (matching data payload SNR).
    symbol_duration_s : float
        Symbol duration T_s [s].
    beamformer : [batch, N_t, 1], complex, optional
        Unit-norm downlink MRT beamformer for MISO UPA (N_r = 1). If None (MIMO),
        transmits unit-power ZC pilot vector `s_p[s] = 1_{N_t} * x_p[s]` across all Tx antennas.
    """
    batch_size, S, num_rx, num_tx = H_pilot.shape
    device = H_pilot.device
    cdtype = H_pilot.dtype
    rdtype = H_pilot.real.dtype

    noise_var = 10.0 ** (-snr_db / 10.0)
    std = math.sqrt(noise_var / 2.0)

    x_zc = generate_zc_sequence(S, root=1, device=str(device), cdtype=cdtype)  # [S]

    if beamformer is not None:
        # MISO UPA downlink: y_p[b, s] = (H_pilot[b, s, 0, :] @ w_0[b]) * x_zc[s] + n
        h_eff = torch.matmul(H_pilot, beamformer.unsqueeze(1)).squeeze(-1).squeeze(-1)  # [batch, S]
        y_clean = h_eff * x_zc[None, :]  # [batch, S]
    else:
        # MIMO multiplexing: s_p[s] = 1_{N_t} * x_zc[s] (unit power per Tx antenna -> unit Rx power)
        ones_tx = torch.ones((num_tx, 1), device=device, dtype=cdtype)
        h_eff = torch.matmul(H_pilot, ones_tx).squeeze(-1).transpose(1, 2).contiguous()  # [batch, N_r, S]
        y_clean = h_eff * x_zc[None, None, :]  # [batch, N_r, S]

    noise = torch.complex(
        torch.randn(y_clean.shape, dtype=rdtype, device=device) * std,
        torch.randn(y_clean.shape, dtype=rdtype, device=device) * std,
    )
    y_pilot = y_clean + noise

    return estimate_doppler_paper2_from_pilots(
        y_pilot=y_pilot,
        x_pilots=x_zc,
        sigma_n2=noise_var,
        T_step=symbol_duration_s,
        sigma_h2=sigma_h2,
        frame_length=frame_length or S,
        ut_max_doppler_hz=ut_max_doppler_hz,
        n_fft=n_fft,
    )
