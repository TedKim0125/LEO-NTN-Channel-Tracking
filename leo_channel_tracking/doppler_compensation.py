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

"""

from __future__ import annotations

import math

import torch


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
