"""Configuration dataclasses matching Paper 2 Table I (Darya & Abdallah, IEEE WCL 2026)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

SPEED_OF_LIGHT: float = 299_792_458.0


@dataclass
class Paper2Config:
    """Exact Paper 2 Table I reference parameters for OpenNTN + Sionna 2 simulation."""

    # --- RF & OFDM parameters (Table I) ---
    bandwidth_hz: float = 15e6                # B = 15 MHz
    carrier_frequency_hz: float = 2.0e9       # f_c = 2 GHz (S-band)
    subcarrier_spacing_hz: float = 60e3       # f_s = 60 kHz (5G NR mu=2)
    fft_size: int = 256                       # N_sc = 256 (15.36 MHz nominal; 250 active @ 15 MHz)
    cyclic_prefix_length: int = 18            # Normal CP (~7% -> T_sd = 17.8385 us)

    # --- Orbit & Massive MIMO geometry (Table I) ---
    earth_radius_km: float = 6371.0           # R_e = 6371 km
    satellite_height_km: float = 600.0        # H = 600 km
    satellite_speed_mps: float = 7500.0       # 7.5 km/s orbital speed
    max_sat_doppler_hz: float = 48e3          # |nu_max^SAT| = 48 kHz
    upa_mx: int = 16                          # M_x = 16
    upa_my: int = 16                          # M_y = 16 (M = 256 UPA)
    num_ut: int = 10                          # K = 10 concurrent single-antenna UTs
    max_nadir_rad: float = math.pi / 5.0      # vartheta_max = pi / 5 (36 deg)
    elev_min_deg: float = 30.0                # varphi_min = 30 deg
    elev_max_deg: float = 90.0                # varphi_max = 90 deg

    # --- Propagation / OpenNTN NTN-CDL-C parameters (Table I) ---
    channel_backend: str = "openntn_cdl"      # "openntn_cdl" (OpenNTN 3GPP TR 38.811) or "paper2_analytic"
    cdl_profile: str = "C"                    # NTN-CDL-C (LoS Rician)
    k_factor_db: float = 10.0                 # kappa_k = 10 dB
    delay_spread_s: float = 250e-9            # tau_rms = 250 ns
    max_mp_delay_s: float = 1.0e-6            # tau_max^MP = 1 us
    num_nlos_paths: int = 4                   # P_k = 4 (used in analytic backend)
    max_ut_speed_kmh: float = 100.0           # max UT speed = 100 km/h

    # --- Frame, modulation & algorithm settings (Table I) ---
    num_bits_per_symbol: int = 4              # 16-QAM (N_xi = 16)
    num_pilots: int = 15                      # S = 15 Zadoff-Chu pilot OFDM symbols
    frame_length: int = 90                    # S_acute = 90 total OFDM symbols (75 data)
    num_em_iters: int = 10                    # N_EM = 10
    snr_db_list: Tuple[float, ...] = (-5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0)
    em_conv_snr_db: Tuple[float, ...] = (0.0, 5.0, 10.0)

    # --- Future-ready BB-Kalman comparison interface ---
    kalman_block_sizes: Tuple[int, ...] = (1, 2, 3, 5)  # B=1 is SB-Kalman (Paper 2 baseline); B>1 BB-Kalman

    @property
    def num_rx_ant(self) -> int:
        return self.upa_mx * self.upa_my

    @property
    def ofdm_symbol_duration_s(self) -> float:
        """Total OFDM symbol duration T_sd = (N_sc + N_cp) / (N_sc * f_s)."""
        return (self.fft_size + self.cyclic_prefix_length) / (
            self.fft_size * self.subcarrier_spacing_hz
        )

    @property
    def ofdm_sampling_freq_hz(self) -> float:
        """OFDM symbol rate 1 / T_sd [Hz]."""
        return 1.0 / self.ofdm_symbol_duration_s

    @property
    def nyquist_doppler_hz(self) -> float:
        """Maximum unambiguous Doppler |nu| < 1 / (2 * T_sd) [Hz]."""
        return 0.5 / self.ofdm_symbol_duration_s

    @property
    def num_data_symbols(self) -> int:
        return self.frame_length - self.num_pilots
