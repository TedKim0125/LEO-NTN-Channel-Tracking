"""Statistical residual Doppler priors and a decision-directed amplitude/phase EKF."""

from __future__ import annotations

import math

import torch

from .config import SPEED_OF_LIGHT, Paper2Config
from .estimators import EstimatorResult, Stage1Result
from .openntn_channel import OpenNTNPaper2Channel


def ut_differential_power(ch: OpenNTNPaper2Channel, elev_deg: torch.Tensor) -> torch.Tensor:
    """Power-weighted E[(nu_ray - nu_LoS)^2] in Hz², using channel statistics only."""
    cfg = ch.cfg
    max_hz = cfg.carrier_frequency_hz / SPEED_OF_LIGHT * (cfg.max_ut_speed_kmh / 3.6)
    if cfg.channel_backend == "paper2_analytic":
        # The analytic model uses a common random sign and a uniform [0, pi/2] ray angle.
        cos_los = torch.deg2rad(elev_deg.double()).cos()
        diffuse_power = 1.0 / (1.0 + 10 ** (cfg.k_factor_db / 10.0))
        return max_hz**2 / 3 * diffuse_power * (0.5 - 4 / math.pi * cos_los + cos_los.square())

    # The CDL profile is fixed at 60 deg in the channel generator. Average over
    # all azimuth/zenith pairings within each independently shuffled cluster.
    cdl = ch.cdl
    az = torch.deg2rad(cdl.aoa)[:, :, None]
    ze = torch.deg2rad(cdl.zoa)[:, None, :]
    a0, z0 = math.radians(cdl.los_aoa), math.radians(cdl.los_zoa)
    dx = ze.sin() * az.cos() - math.sin(z0) * math.cos(a0)
    dy = ze.sin() * az.sin() - math.sin(z0) * math.sin(a0)
    dz = ze.cos() - math.cos(z0)
    # Uniform speed, azimuth and zenith give Cov(v) = vmax² diag(1,1,2) / 12.
    weighted_norm = (dx.square() + dy.square() + 2 * dz.square()).mean(dim=(-2, -1))
    powers = cdl.mean_powers.detach().cpu().double().clone()
    powers[0] -= cdl.mean_power_los.item()  # Specular ray has zero relative Doppler.
    return (max_hz**2 / 12 * powers.dot(weighted_norm)).to(elev_deg.device)


def _drift_powers(
    sigma_eff2: torch.Tensor, beta: torch.Tensor, ut_hz2: torch.Tensor, cfg: Paper2Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LS common-phase and UT differential powers per squared symbol interval."""
    S = cfg.num_pilots
    q_ls = 6 * sigma_eff2.double() / (S * (S**2 - 1))
    q_ut = beta.double() * (2 * math.pi * cfg.ofdm_symbol_duration_s) ** 2 * ut_hz2
    return q_ls, q_ut


def amplitude_phase_ekf(
    y_tilde: torch.Tensor,
    stage1: Stage1Result,
    sigma_eff2: torch.Tensor,
    constellation: torch.Tensor,
    cfg: Paper2Config,
    beta: torch.Tensor,
    ut_hz2: torch.Tensor,
    *,
    block_size: int = 3,
    rho_a: float = 1.0,
    rho_omega: float = 1.0,
    record_prior: bool = False,
) -> EstimatorResult:
    """Track [amplitude, amplitude slope, phase, residual radians/symbol].

    y_tilde is [links, symbols], beta and sigma_eff2 are per link, and ut_hz2
    is a statistical scalar or a value per link. Only pilot estimates and
    previous blocks feed the current block's hard decisions. nu_hat_hz is
    the final posterior frequency, never used to re-detect past symbols.

    Rotating the observation by the predicted phase makes the real Jacobian
    [[1,0,0,0], [0,0,a,0]]. Thus the two 2x2 covariance blocks stay independent.
    Each column of p, c, u holds the position variance, cross covariance and
    slope variance for one pair (amplitude or phase).
    """
    if block_size < 1 or not (0 <= rho_a <= 1 and 0 <= rho_omega <= 1):
        raise ValueError("block_size must be positive and slope correlations must be in [0, 1]")
    S, T = cfg.num_pilots, cfg.ofdm_symbol_duration_s
    links, length = y_tilde.shape
    if not 1 < S < length:
        raise ValueError("EKF requires at least two pilots and one data symbol")
    r = sigma_eff2.reshape(links).double()
    q_ls, q_ut = _drift_powers(r, beta.reshape(links), ut_hz2.expand(links), cfg)
    xi = constellation.to(device=y_tilde.device, dtype=torch.complex128)
    times = torch.arange(1, length + 1, dtype=torch.float64, device=y_tilde.device) * T
    nu_p = stage1.nu_hat_hz.double()
    rotation = torch.exp(2j * math.pi * nu_p[:, None] * times)
    y = y_tilde * rotation.conj()

    alpha = stage1.alpha_hat.to(torch.complex128)
    a = alpha.abs().clamp_min(1e-8)
    theta = alpha.angle()
    slope = r.new_zeros((links, 2))
    rho = r.new_tensor([rho_a, rho_omega])
    p0 = r / (2 * S)
    p = torch.stack((p0, p0 / a.square()), dim=1)
    c = torch.zeros_like(p)
    u = torch.stack((q_ut / 2, (q_ls + q_ut / 2) / a.square()), dim=1)
    drive = (1 - rho.square()) * u
    h_hat = torch.empty_like(y_tilde)
    h_hat[:, :S] = stage1.h_pred_all[:, :S]
    detected = torch.empty_like(y_tilde[:, S:])
    priors = []
    previous_length = S

    for start in range(S, length, block_size):
        end = min(start + block_size, length)
        # Distance between actual centers, including a shortened final block.
        D = (previous_length + end - start) / 2
        previous_length = end - start
        a = (a + D * slope[:, 0]).clamp_min(1e-8)
        theta = theta + D * slope[:, 1]
        slope = rho * slope
        # F = [[1,D],[0,rho]], P_pred = F P F^T + diag(0,drive).
        p = p + 2 * D * c + D**2 * u
        c = rho * (c + D * u)
        u = rho.square() * u + drive

        block = y[:, start:end]
        unit = torch.exp(1j * theta)
        if record_prior:
            priors.append((a * unit)[:, None] * rotation[:, start:end])
        equalized = block * (a * unit.conj() / (a.square() + r))[:, None]
        decisions = xi[(equalized[:, :, None] - xi).abs().argmin(dim=-1)]
        detected[:, start-S:end-S] = decisions

        # Conditional on correct decisions the projected observation has
        # complex variance r/E, split equally between the two quadratures.
        energy = decisions.abs().square().sum(dim=1)
        z = (decisions.conj() * block).sum(dim=1) * unit.conj() / energy
        innovation = torch.stack((z.real - a, z.imag), dim=1)
        jac = torch.stack((torch.ones_like(a), a), dim=1)
        noise = (r / (2 * energy))[:, None]
        denom = jac.square() * p + noise
        correction = jac * innovation / denom
        slope = slope + c * correction
        delta = p * correction
        a = (a + delta[:, 0]).clamp_min(1e-8)
        theta = theta + delta[:, 1]
        u = (u - (jac * c).square() / denom).clamp_min(0)
        p, c = p * noise / denom, c * noise / denom
        h_hat[:, start:end] = (a * torch.exp(1j * theta))[:, None] * rotation[:, start:end]

    return EstimatorResult(
        h_hat_all=h_hat, syms_hat=detected, nu_hat_hz=nu_p + slope[:, 1] / (2 * math.pi * T),
        h_prior_data=torch.cat(priors, dim=1) if record_prior else None,
    )
