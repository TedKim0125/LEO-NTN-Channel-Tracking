"""Configuration dataclasses for SB-Kalman channel tracking on OpenNTN + Sionna 2.

Default parameters align with:
- Paper 1: T. Yue, A. Liu, and X. Liang, "Block-Based Kalman Channel Tracking for
  LEO Satellite Communication With Massive MIMO," IEEE Commun. Lett., 2023.
- Ref. [14]: J. Zhu, M. Fei Siyau, and K. Keong Loo, "Channel Tracking Scheme Using
  Block-Based Kalman Algorithm for MIMO Wireless Systems," IEEE SPAWC, 2007.
"""

from dataclasses import dataclass, field
from typing import List, Literal, Optional


@dataclass
class ChannelConfig:
    """OpenNTN 3GPP TR 38.811 channel configuration."""

    # Channel model: "cdl" (NTN-CDL-C, LoS Rician, link-level) or system-level
    # "dense_urban" / "urban" / "sub_urban" (TR 38.811 Sec. 6.7, random topology)
    model_type: Literal["cdl", "dense_urban", "urban", "sub_urban"] = "cdl"
    cdl_profile: Literal["A", "B", "C", "D"] = "C"

    # Paper 1 Section IV LEO parameters
    carrier_frequency: float = 20e9         # 20 GHz (Ka-band)
    satellite_height: float = 500e3         # 500 km or 1000 km [m]
    elevation_angle: float = 30.0           # 30 deg minimum elevation
    k_factor_db: float = 10.0               # Rician K-factor = 10 dB
    delay_spread: float = 30e-9             # 30 ns RMS delay spread (Ka-band LoS)
    ut_speed_kmh: float = 5.0               # Pedestrian UT speed = 5 km/h (~93 Hz at 20 GHz)
    direction: Literal["downlink", "uplink"] = "downlink"

    # Antenna arrays (satellite = bs_array, UT = ut_array)
    bs_rows: int = 4
    bs_cols: int = 4
    bs_polarization: Literal["single", "dual"] = "single"
    bs_polarization_type: Literal["V", "H", "VH", "cross"] = "V"
    bs_antenna_pattern: Literal["omni", "38.901", "aperture", "dlp"] = "omni"

    ut_rows: int = 1
    ut_cols: int = 1
    ut_polarization: Literal["single", "dual"] = "single"
    ut_polarization_type: Literal["V", "H", "VH", "cross"] = "V"
    ut_antenna_pattern: Literal["omni", "38.901", "aperture", "dlp"] = "omni"

    # Doppler handling:
    # - "doppler_aware": OpenNTN applies full orbital Doppler; Kalman A includes
    #   estimated satellite phase rotation with optional fractional residual error.
    # - "residual_only": OpenNTN applies only the residual uncompensated satellite
    #   Doppler (plus UT Doppler); Kalman A uses identity/AR(1) (Ref. [14] style).
    doppler_mode: Literal["doppler_aware", "residual_only"] = "doppler_aware"
    # Fractional Doppler estimation / pre-compensation residual (e.g., 0.005 = 0.5% residual)
    # At 500 km (407 kHz) -> ~2.0 kHz residual; at 1000 km (360 kHz) -> ~1.8 kHz residual.
    # Set to 0.0 for ideal satellite Doppler compensation (leaving only UT Doppler).
    doppler_residual_ratio: float = 0.005

    # --- System-level random topology (model_type in dense_urban/urban/sub_urban) ---
    # Follows OpenNTN example/BER_sims.ipynb & channel_response.ipynb:
    # gen_single_sector_topology + satellite pointed at the (first) UT.
    num_ut: int = 1                          # UTs dropped per topology (each = 1 link)
    ut_speed_min_kmh: float = 0.0            # Random UT speed range [km/h]
    ut_speed_max_kmh: float = 120.0
    indoor_probability: float = 0.0          # 0 => all UTs outdoor (Ka-band)
    sys_los: Optional[bool] = None           # None => 3GPP random LoS/NLoS per link
    point_bs_at_ut: bool = True              # BER_sims.ipynb `pointed_at_the_ut`

    @property
    def ut_speed_ms(self) -> float:
        return self.ut_speed_kmh / 3.6

    @property
    def is_system_level(self) -> bool:
        return self.model_type in ("dense_urban", "urban", "sub_urban")

    @property
    def num_tx_ant(self) -> int:
        p = 1 if self.bs_polarization == "single" else 2
        return self.bs_rows * self.bs_cols * p

    @property
    def num_rx_ant(self) -> int:
        p = 1 if self.ut_polarization == "single" else 2
        return self.ut_rows * self.ut_cols * p


@dataclass
class FrameConfig:
    """Data frame and modulation configuration."""

    data_rate_bps: float = 960e3            # Paper 1 & Ref. [14]: 960 kbps
    num_bits_per_symbol: int = 2            # QPSK (Ref. [14] Table I)
    frame_length: int = 200                 # Paper 1 & Ref. [14]: F = 200 data symbols
    num_pilot_symbols: Optional[int] = None # Default: max(2, num_tx_ant) orthogonal pilots

    @property
    def symbol_rate_hz(self) -> float:
        return self.data_rate_bps / self.num_bits_per_symbol

    @property
    def symbol_duration_s(self) -> float:
        return 1.0 / self.symbol_rate_hz


@dataclass
class KalmanConfig:
    """SB-Kalman tracker parameters (block_size=1; extensible to BB-Kalman)."""

    block_size: int = 1                     # 1 => Symbol-Based (SB) Kalman
    # State transition matrix mode:
    # - "identity": A = I (Ref. [14] random walk)
    # - "doppler_aware": A = alpha_ut * exp(j 2 pi nu_sat_hat T_s) * I (ephemeris/oracle ref)
    # - "paper2_ls": A built from Paper 2 Eqs. (6)-(12) pilot PB-MMSE + Phase-Time LS
    #   Doppler estimation & compensation (zero oracle Doppler knowledge)
    a_mode: Literal["identity", "doppler_aware", "paper2_ls"] = "doppler_aware"
    # Length S of frame-start Zadoff-Chu pilot preamble for Paper 2 Eqs. (6)-(12) (Table I: S=15)
    num_doppler_pilots: int = 15
    # Process noise covariance Q = q_var * I; if None, automatically calibrated
    # from the channel step variance over one symbol period.
    q_var: Optional[float] = None
    # Initial covariance P_0: "pilot_cov" (theoretical LS error cov) or "zero" (Ref. [14])
    init_p_mode: Literal["pilot_cov", "zero"] = "pilot_cov"
    # Initial CSI at frame start: "pilot_ls" or "perfect_t0"
    init_csi_mode: Literal["pilot_ls", "perfect_t0"] = "pilot_ls"


@dataclass
class SimConfig:
    """Top-level simulation configuration."""

    snr_db_list: List[float] = field(default_factory=lambda: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
    batch_size: int = 128
    num_batches: int = 4
    seed: int = 42
    device: str = "auto"                    # "auto" (CUDA if available else CPU), "cpu", "cuda:0"
    precision: Literal["single", "double"] = "single"
