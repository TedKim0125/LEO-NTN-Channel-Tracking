"""Doppler statistics and a decision-directed EKF on uncompensated observations."""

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
    rho_a: float = 1.0,
    rho_omega: float = 1.0,
    record_prior: bool = False,
) -> EstimatorResult:
    """Native EKF on [a, da, total phase, total rad/symbol], one prediction per decision.

    Pilot estimates define the posterior at symbol S. Data observations remain
    in the original beamspace coordinates. The hard decision is fixed for the
    measurement update, and never used to re-detect the current symbol.
    """
    if not (0 <= rho_a <= 1 and 0 <= rho_omega <= 1):
        raise ValueError("slope correlations must be in [0, 1]")
    S, T = cfg.num_pilots, cfg.ofdm_symbol_duration_s
    links, length = y_tilde.shape
    if not 1 < S < length:
        raise ValueError("EKF requires at least two pilots and one data symbol")
    r = sigma_eff2.reshape(links).double()
    q_ls, q_ut = _drift_powers(r, beta.reshape(links), ut_hz2.expand(links), cfg)
    xi = constellation.to(device=y_tilde.device, dtype=torch.complex128)

    # Same Eq. (12) state at the LAST pilot as DD-Kalman. Compute in
    # complex128 rather than reading the rounded complex64 h_pred_all.
    omega = 2 * math.pi * stage1.nu_hat_hz.double() * T
    h_last = stage1.alpha_hat.cdouble() * torch.exp(1j * S * omega)
    a = h_last.abs().clamp_min(1e-8)
    phi = h_last.angle()
    rate = torch.stack((torch.zeros_like(omega), omega), dim=1)
    rho = r.new_tensor([rho_a, rho_omega])
    # Optional damping applies to the deviation from the pilot Doppler only.
    offset = (1 - rho) * rate

    # Two 2x2 blocks [[p,c],[c,u]]. Transport the pilot-fit uncertainty
    # once to the endpoint. For S=15 the terms are 49*u and 7*u.
    var = r / (2 * S)
    p_fit = torch.stack((var, var / a.square()), dim=1)
    u = torch.stack((q_ut / 2, (q_ls + q_ut / 2) / a.square()), dim=1)
    lag = (S - 1) / 2
    p, c = p_fit + lag**2 * u, lag * u
    drive = (1 - rho.square()) * u

    h_hat = torch.empty_like(y_tilde)
    h_hat[:, :S] = stage1.h_pred_all[:, :S]
    detected = torch.empty_like(y_tilde[:, S:])
    priors = []
    for s in range(S, length):
        # Identical unit step for symbols S+1 through L (16 through 90).
        a = (a + rate[:, 0]).clamp_min(1e-8)
        phi = phi + rate[:, 1]
        rate = rho * rate + offset
        p, c, u = p + 2*c + u, rho * (c + u), rho.square() * u + drive

        y = y_tilde[:, s]
        unit = torch.exp(1j * phi)
        prior = a * unit
        if record_prior:
            priors.append(prior)
        equalized = y * (prior.conj() / (a.square() + r))
        d = xi[(equalized[:, None] - xi).abs().argmin(dim=-1)]
        detected[:, s - S] = d

        # Raw I/Q innovation. The two nonzero Jacobian columns are b
        # and j*a*b (complex notation), orthogonal with noise (r/2)*I.
        # Apply the gain in that basis without forming a batched inverse.
        error = y - d * prior
        b = d * unit
        proj = b.conj() * error
        jac_error = torch.stack((proj.real, a * proj.imag), dim=1)
        energy = d.abs().square()
        jac2 = torch.stack((energy, a.square() * energy), dim=1)
        noise = r[:, None] / 2
        denom = jac2 * p + noise
        correction = jac_error / denom
        rate = rate + c * correction
        delta = p * correction
        a = (a + delta[:, 0]).clamp_min(1e-8)
        phi = phi + delta[:, 1]
        u = (u - jac2 * c.square() / denom).clamp_min(0)
        p, c = p * noise / denom, c * noise / denom
        h_hat[:, s] = a * torch.exp(1j * phi)

    return EstimatorResult(
        h_hat_all=h_hat,
        syms_hat=detected,
        nu_hat_hz=rate[:, 1] / (2 * math.pi * T),
        h_prior_data=torch.stack(priors, dim=1) if record_prior else None,
    )
