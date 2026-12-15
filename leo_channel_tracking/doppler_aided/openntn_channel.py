"""OpenNTN + Sionna 2 Uplink mMIMO-OFDM Channel & Missing-Feature Bridge for Paper 2.

Bridges OpenNTN 2.1.0 (3GPP TR 38.811) + Sionna 2.2.0 to Paper 2's multi-UT LEO
mMIMO-OFDM uplink system model (Darya & Abdallah, IEEE WCL 2026, Sec. II & IV) by
implementing the missing components not natively included in OpenNTN / Sionna:
  1. Multi-UT random elevation/angle geometry (theta_x, theta_y -> nadir vartheta_k,
     elevation varphi_k in [30, 90] deg) and elevation-dependent slant range beta_k.
  2. Per-UT uncompensated satellite Doppler nu_k^SAT = m_k |nu_max^SAT|(1 - phi_k/phi_max)
     applied cleanly on top of OpenNTN's 3GPP TR 38.811 NTN-CDL-C multipath + UT mobility.
  3. 16x16 UPA steering vectors a_k (Eqs. 4-5, aligned with OpenNTN AntennaArray) and
     multi-user uplink signal superposition y_{s,c} = sum_k h_{k,s,c} (sqrt(M) a_k) x_{k,s,c} + z.
  4. Offline Moore-Penrose left pseudo-inverse beamspace decoupling A^dagger = (A^H A)^{-1} A^H
     transforming M=256 antennas into K=10 decoupled scalar user streams y_tilde_{k,s,c}.
  5. Unit-modulus Zadoff-Chu pilot sequence generator (S=15 pilot OFDM symbols).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

import sionna.phy
from sionna.phy.mapping import BinarySource, Constellation, Mapper
from sionna.phy.ofdm import ResourceGrid

from openntn import Antenna, AntennaArray, CDL
from openntn.utils import cir_to_ofdm_channel, subcarrier_frequencies

from .config import Paper2Config, SPEED_OF_LIGHT


@dataclass
class Paper2Batch:
    """One batched multi-UT mMIMO-OFDM frame ready for all estimators & baselines."""

    h_true: torch.Tensor          # [B, K, S_tot] true scalar channel per UT on selected subcarrier(s)
    x_pilots: torch.Tensor        # [B, K, S] unit-modulus Zadoff-Chu pilots
    x_data: torch.Tensor          # [B, K, S_tot - S] 16-QAM data symbols (unit avg power)
    bits_data: torch.Tensor       # [B, K, S_tot - S, 4] transmitted 16-QAM bits
    A_steer: torch.Tensor         # [B, M, K] unit-norm UPA steering matrix [a_1, ..., a_K]
    A_pinv: torch.Tensor          # [B, K, M] offline left pseudo-inverse A^dagger
    beta_norm: torch.Tensor       # [B, K] normalized elevation-dependent large-scale fading (mean=1)
    nu_sat_hz: torch.Tensor       # [B, K] true uncompensated satellite Doppler [Hz]
    elev_deg: torch.Tensor        # [B, K] UT elevation angles [deg]
    y_array_clean: torch.Tensor   # [B, S_tot, M] noise-free M-antenna uplink received signal
    t_all: torch.Tensor           # [S_tot] symbol timestamps [T_sd, ..., S_tot * T_sd]


def generate_zadoff_chu_pilots(
    num_ut: int,
    num_pilots: int,
    device: str,
    cdtype: torch.dtype,
) -> torch.Tensor:
    """Generate unit-modulus Zadoff-Chu pilot sequences for K users (length S=15).

    Uses root indices u_k coprime to N_zc = num_pilots (or smallest odd prime >= S
    truncated to S, matching standard 3GPP ZC sequences).
    Returns tensor of shape [K, S] with |x_{k,s}| = 1.
    """
    # Find smallest odd prime >= num_pilots so every root u in 1..N_zc-1 is coprime
    n_zc = num_pilots if num_pilots % 2 == 1 else num_pilots + 1
    while any(n_zc % d == 0 for d in range(3, int(math.sqrt(n_zc)) + 1, 2)):
        n_zc += 2
    s = torch.arange(num_pilots, device=device, dtype=torch.float64)  # [S]
    roots = torch.tensor(
        [(k % (n_zc - 1)) + 1 for k in range(num_ut)],
        device=device,
        dtype=torch.float64,
    )  # [K]
    phase = -math.pi * roots[:, None] * s[None, :] * (s[None, :] + 1.0) / float(n_zc)
    return torch.exp(1j * phase).to(dtype=cdtype)


class OpenNTNPaper2Channel:
    """OpenNTN (3GPP TR 38.811) + Sionna 2 channel wrapper reproducing Paper 2 Table I."""

    def __init__(self, cfg: Paper2Config, device: str = "cpu", seed: int = 42) -> None:
        self.cfg = cfg
        self.device = device
        self.cdtype = torch.complex64
        self.rdtype = torch.float32

        sionna.phy.config.device = device
        sionna.phy.config.precision = "single"
        sionna.phy.config.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Sionna 2 OFDM ResourceGrid matching Table I (f_s = 60 kHz, B = 15 MHz, S_tot = 90)
        self.rg = ResourceGrid(
            num_ofdm_symbols=cfg.frame_length,
            fft_size=cfg.fft_size,
            subcarrier_spacing=cfg.subcarrier_spacing_hz,
            num_tx=cfg.num_ut,
            num_streams_per_tx=1,
            cyclic_prefix_length=cfg.cyclic_prefix_length,
            device=device,
        )
        self.subcarrier_freqs = subcarrier_frequencies(
            cfg.fft_size, cfg.subcarrier_spacing_hz, device=device
        )

        # Sionna 2 16-QAM constellation & mapper (unit average energy, N_xi = 16)
        self.binary_source = BinarySource(device=device)
        self.constellation = Constellation(
            "qam", cfg.num_bits_per_symbol, normalize=True, device=device
        )
        self.mapper = Mapper(constellation=self.constellation, device=device)
        self.xi_16qam = self.constellation().detach().to(device=device, dtype=self.cdtype)  # [16]

        # OpenNTN AntennaArray (16x16 half-wavelength UPA at 2 GHz) & single-antenna UT
        self.bs_upa = AntennaArray(
            num_rows=cfg.upa_mx,
            num_cols=cfg.upa_my,
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=cfg.carrier_frequency_hz,
            device=device,
        )
        self.ut_ant = Antenna(
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=cfg.carrier_frequency_hz,
            device=device,
        )
        self.bs_single_ant = Antenna(
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=cfg.carrier_frequency_hz,
            device=device,
        )

        # OpenNTN 3GPP TR 38.811 NTN-CDL-C link-level model (uplink, 2 GHz, 600 km, K=10 dB,
        # tau_rms=250 ns, UT speed in [0, 100] km/h; doppler_shift=0 internally so we inject
        # exact per-UT elevation-dependent uncompensated satellite Doppler externally).
        self.cdl = CDL(
            model=cfg.cdl_profile,
            delay_spread=cfg.delay_spread_s,
            carrier_frequency=cfg.carrier_frequency_hz,
            elevation_angle=60.0,
            satellite_height=cfg.satellite_height_km * 1e3,
            ut_array=self.ut_ant,
            bs_array=self.bs_single_ant,
            direction="uplink",
            doppler_shift=0.0,
            k_factor=cfg.k_factor_db,
            min_speed=0.0,
            max_speed=cfg.max_ut_speed_kmh / 3.6,
            device=device,
        )

        # Precompute Zadoff-Chu pilots [K, S] and OFDM symbol timestamps [S_tot]
        self.zc_pilots = generate_zadoff_chu_pilots(
            cfg.num_ut, cfg.num_pilots, device=device, cdtype=self.cdtype
        )
        self.t_all = (
            torch.arange(1, cfg.frame_length + 1, device=device, dtype=torch.float64)
            * cfg.ofdm_symbol_duration_s
        )

    def _sample_geometry_and_steering(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample K UTs' (theta_x, theta_y) -> elevation, slant-range beta_norm, nu_sat, UPA A_steer."""
        cfg = self.cfg
        K = cfg.num_ut
        Re = cfg.earth_radius_km
        H = cfg.satellite_height_km
        phi_min_rad = math.radians(cfg.elev_min_deg)
        phi_max_rad = math.radians(cfg.elev_max_deg)

        # Sample K UTs per frame with realistic multi-beam separation (Paper 2 Sec. II & Ref. [8]):
        # co-scheduled UTs occupy distinct satellite beams so max_{i != j} |a_i^H a_j| <= 0.5,
        # preventing ill-conditioned A^H A blow-up when two random draws fall in the same beam.
        max_nu_allowed = 0.96 * cfg.nyquist_doppler_hz
        mx = torch.arange(cfg.upa_mx, device=self.device, dtype=torch.float64)
        my = torch.arange(cfg.upa_my, device=self.device, dtype=torch.float64)

        th_x = torch.empty((batch_size, K), device=self.device, dtype=torch.float64)
        th_y = torch.empty((batch_size, K), device=self.device, dtype=torch.float64)
        phi = torch.empty((batch_size, K), device=self.device, dtype=torch.float64)
        A_steer = torch.empty((batch_size, cfg.num_rx_ant, K), device=self.device, dtype=torch.complex128)

        def _draw_valid_pool(n_draw: int):
            tx = (torch.rand(n_draw, device=self.device, dtype=torch.float64) * 2.0 - 1.0) * cfg.max_nadir_rad + 0.5 * math.pi
            ty = (torch.rand(n_draw, device=self.device, dtype=torch.float64) * 2.0 - 1.0) * cfg.max_nadir_rad + 0.5 * math.pi
            vth = torch.acos((torch.sin(tx) * torch.sin(ty)).clamp(-1.0, 1.0))
            sin_arg = ((Re + H) / Re) * torch.sin(vth)
            ph = torch.acos(sin_arg.clamp(-1.0, 1.0))
            nu_mag = cfg.max_sat_doppler_hz * (1.0 - ph / phi_max_rad)
            valid = (sin_arg <= 1.0) & (ph >= phi_min_rad) & (ph <= phi_max_rad) & (nu_mag <= max_nu_allowed)
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            tx, ty, ph = tx[idx], ty[idx], ph[idx]
            Dx = torch.sin(ty) * torch.cos(tx)
            Dy = torch.cos(ty)
            vx = torch.exp(-1j * math.pi * Dx[:, None] * mx[None, :]) / math.sqrt(cfg.upa_mx)
            vy = torch.exp(-1j * math.pi * Dy[:, None] * my[None, :]) / math.sqrt(cfg.upa_my)
            vecs = (vx[:, :, None] * vy[:, None, :]).reshape(-1, cfg.num_rx_ant)  # [P, M]
            return tx, ty, ph, vecs

        for b in range(batch_size):
            chosen_vecs = []
            chosen_tx, chosen_ty, chosen_ph = [], [], []
            while len(chosen_vecs) < K:
                tx_p, ty_p, ph_p, vecs_p = _draw_valid_pool(K * 4)
                for j in range(vecs_p.shape[0]):
                    v = vecs_p[j]
                    if chosen_vecs:
                        prev = torch.stack(chosen_vecs, dim=0)  # [c, M]
                        if (prev.conj() @ v).abs().max().item() > 0.5:
                            continue
                    chosen_vecs.append(v)
                    chosen_tx.append(tx_p[j])
                    chosen_ty.append(ty_p[j])
                    chosen_ph.append(ph_p[j])
                    if len(chosen_vecs) == K:
                        break
            th_x[b] = torch.stack(chosen_tx)
            th_y[b] = torch.stack(chosen_ty)
            phi[b] = torch.stack(chosen_ph)
            A_steer[b] = torch.stack(chosen_vecs, dim=1)  # [M, K]

        # Satellite Doppler shift (Paper 2 Sec. IV): nu_k^SAT = m_k |nu_max^SAT| (1 - phi_k/phi_max)
        mk = torch.where(
            torch.rand(batch_size, K, device=self.device) < 0.5, -1.0, 1.0
        ).to(torch.float64)
        nu_sat = mk * cfg.max_sat_doppler_hz * (1.0 - phi / phi_max_rad)  # [B, K]

        # Free-space pathloss variation with elevation slant range d_k(phi_k)
        sin_phi = torch.sin(phi)
        d_km = torch.sqrt((Re * sin_phi) ** 2 + H**2 + 2.0 * Re * H) - Re * sin_phi
        beta_rel = (H / d_km) ** 2
        beta_norm = beta_rel / beta_rel.mean()  # E[beta_norm] = 1.0 -> sigma_h^2 = 1.0

        # Offline left pseudo-inverse A^dagger = (A^H A)^{-1} A^H in C^{B x K x M}
        gram = torch.matmul(A_steer.mH, A_steer)  # [B, K, K]
        A_pinv = torch.linalg.solve(gram, A_steer.mH)  # [B, K, M]

        return (
            A_steer.to(self.cdtype),
            A_pinv.to(self.cdtype),
            beta_norm.to(self.rdtype),
            nu_sat,
            torch.rad2deg(phi).to(self.rdtype),
        )

    def _sample_small_scale_fading(
        self, batch_size: int, phi_deg: torch.Tensor, subcarrier_idx: int
    ) -> torch.Tensor:
        """Sample small-scale time-frequency fading h_ss(s T_sd, c f_s) of shape [B, K, S_tot]."""
        cfg = self.cfg
        K = cfg.num_ut
        S_tot = cfg.frame_length

        if cfg.channel_backend == "openntn_cdl":
            # Sample B*K independent OpenNTN 3GPP TR 38.811 NTN-CDL-C uplink CIRs
            # (includes Rician K=10 dB LoS + TR 38.811 NLoS clusters + UT mobility up to 100 km/h)
            a, tau = self.cdl(
                batch_size=batch_size * K,
                num_time_steps=S_tot,
                sampling_frequency=cfg.ofdm_sampling_freq_hz,
            )
            # Evaluate CFR on the selected subcarrier via OpenNTN's cir_to_ofdm_channel
            freq_sel = self.subcarrier_freqs[subcarrier_idx : subcarrier_idx + 1]
            h_f = cir_to_ofdm_channel(freq_sel, a, tau, normalize=True)  # [B*K, 1,1,1,1, S_tot, 1]
            return h_f.reshape(batch_size, K, S_tot).to(torch.complex128)

        if cfg.channel_backend == "paper2_analytic":
            # Exact Paper 2 Eqs. (1)-(2) analytic Rician channel for cross-verification
            kappa = 10.0 ** (cfg.k_factor_db / 10.0)
            phi_rad = torch.deg2rad(phi_deg.to(torch.float64))
            mk = torch.where(torch.rand(batch_size, K, device=self.device) < 0.5, -1.0, 1.0).double()
            v_ut = torch.rand(batch_size, K, device=self.device, dtype=torch.float64) * (cfg.max_ut_speed_kmh / 3.6)
            nu_ut_los = mk * cfg.carrier_frequency_hz * v_ut * torch.cos(phi_rad) / SPEED_OF_LIGHT
            P = cfg.num_nlos_paths
            rho_nlos = torch.rand(batch_size, K, P, device=self.device, dtype=torch.float64) * (0.5 * math.pi)
            nu_ut_nlos = mk[:, :, None] * cfg.carrier_frequency_hz * v_ut[:, :, None] * torch.cos(rho_nlos) / SPEED_OF_LIGHT
            # Equal-power Rayleigh taps summing to 1
            g_nlos = (
                torch.randn(batch_size, K, P, device=self.device, dtype=torch.float64)
                + 1j * torch.randn(batch_size, K, P, device=self.device, dtype=torch.float64)
            ) / math.sqrt(2.0 * P)
            # Random initial phase per path / LoS
            tau_mp = (-cfg.delay_spread_s * torch.log(
                torch.rand(batch_size, K, P, device=self.device, dtype=torch.float64).clamp_min(1e-6)
            )).clamp_max(cfg.max_mp_delay_s)
            f_c_sub = float(self.subcarrier_freqs[subcarrier_idx].item())
            phi0 = torch.rand(batch_size, K, device=self.device, dtype=torch.float64) * 2.0 * math.pi
            h_los = math.sqrt(kappa / (kappa + 1.0)) * torch.exp(
                1j * (phi0[:, :, None] + 2.0 * math.pi * nu_ut_los[:, :, None] * self.t_all[None, None, :])
            )
            h_nlos = math.sqrt(1.0 / (kappa + 1.0)) * (
                g_nlos[:, :, :, None]
                * torch.exp(
                    1j * 2.0 * math.pi * (
                        nu_ut_nlos[:, :, :, None] * self.t_all[None, None, None, :]
                        - f_c_sub * tau_mp[:, :, :, None]
                    )
                )
            ).sum(dim=2)
            return h_los + h_nlos

        raise ValueError(f"Unsupported channel_backend: {cfg.channel_backend!r}")

    def sample_batch(self, batch_size: int, subcarrier_idx: int = 128) -> Paper2Batch:
        """Generate one multi-UT mMIMO-OFDM uplink batch with uncompensated satellite Doppler."""
        cfg = self.cfg
        K = cfg.num_ut
        S = cfg.num_pilots
        S_d = cfg.num_data_symbols

        A_steer, A_pinv, beta_norm, nu_sat, elev_deg = self._sample_geometry_and_steering(batch_size)
        h_ss = self._sample_small_scale_fading(batch_size, elev_deg, subcarrier_idx)  # [B, K, S_tot]

        # Apply elevation-dependent pathloss and uncompensated per-UT satellite Doppler exp(j 2pi t nu_k^SAT)
        sat_phase = torch.exp(1j * 2.0 * math.pi * nu_sat[:, :, None] * self.t_all[None, None, :])
        h_true = (torch.sqrt(beta_norm.to(torch.float64))[:, :, None] * sat_phase * h_ss).to(self.cdtype)

        # Pilots [B, K, S] and Sionna 16-QAM data [B, K, S_d]
        x_pilots = self.zc_pilots.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        bits_flat = self.binary_source([batch_size, K, S_d * cfg.num_bits_per_symbol])
        x_data = self.mapper(bits_flat).to(self.cdtype)  # [B, K, S_d]
        bits_data = bits_flat.reshape(batch_size, K, S_d, cfg.num_bits_per_symbol)
        x_all = torch.cat([x_pilots, x_data], dim=-1)  # [B, K, S_tot]

        # Physical M=256 UPA uplink superposition (each antenna element receives unit-scale pathloss beta_k,
        # so total vector is sqrt(M) * A_steer @ u_{s}, delivering realistic M/K Massive MIMO array gain).
        u_all = h_true * x_all  # [B, K, S_tot]
        sqrt_m = math.sqrt(cfg.num_rx_ant)
        # [B, M, K] @ [B, K, S_tot] -> [B, M, S_tot] -> transpose to [B, S_tot, M]
        y_array_clean = (sqrt_m * torch.matmul(A_steer, u_all)).transpose(1, 2).contiguous()

        return Paper2Batch(
            h_true=h_true,
            x_pilots=x_pilots,
            x_data=x_data,
            bits_data=bits_data,
            A_steer=A_steer,
            A_pinv=A_pinv,
            beta_norm=beta_norm,
            nu_sat_hz=nu_sat,
            elev_deg=elev_deg,
            y_array_clean=y_array_clean,
            t_all=self.t_all,
        )

    def add_awgn_and_decouple(
        self, batch: Paper2Batch, snr_db: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add per-antenna AWGN at array-aperture SNR and apply offline pseudo-inverse A^dagger.

        Per-antenna average received signal power from K users is E[|y_m|^2] = K * E[beta_norm] = K.
        Therefore per-antenna noise variance is sigma_ant^2 = K / 10^(SNR_dB/10).
        After beamspace decoupling y_tilde = (1/sqrt(M)) A^dagger y, each user's effective
        beamspace noise variance is:
            sigma_eff_k^2 = (sigma_ant^2 / M) * [(A^H A)^{-1}]_{k,k}.
        """
        cfg = self.cfg
        M = cfg.num_rx_ant
        K = cfg.num_ut
        snr_lin = 10.0 ** (snr_db / 10.0)
        sigma_ant2 = float(K) / snr_lin
        std = math.sqrt(sigma_ant2 / 2.0)

        noise = torch.complex(
            torch.randn(batch.y_array_clean.shape, device=self.device, dtype=self.rdtype) * std,
            torch.randn(batch.y_array_clean.shape, device=self.device, dtype=self.rdtype) * std,
        )
        y_rx = batch.y_array_clean + noise  # [B, S_tot, M]

        # Offline pseudo-inverse beamspace decoupling: [B, K, M] @ [B, M, S_tot] -> [B, K, S_tot]
        y_tilde = torch.matmul(batch.A_pinv, y_rx.transpose(1, 2)) / math.sqrt(M)

        # Exact per-user effective beamspace noise variance: (sigma_ant^2 / M) * ||row_k(A^dagger)||_2^2
        row_norm2 = batch.A_pinv.abs().square().sum(dim=-1)  # [B, K]
        sigma_eff2 = (sigma_ant2 / float(M)) * row_norm2     # [B, K]
        return y_tilde, sigma_eff2
