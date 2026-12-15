"""OpenNTN 3GPP TR 38.811 channel and Sionna 2 PHY wrapper.

Device-agnostic: automatically selects CUDA (e.g. local NVIDIA RTX GPU) when
available and falls back to CPU in CPU-only environments. Follows OpenNTN 2.x
conventions by passing `device` and `precision` at construction time.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import sionna.phy
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.utils import compute_ber

from openntn import Antenna, AntennaArray, CDL, DenseUrban, SubUrban, Urban
import openntn.system_level_channel as _slc
from openntn.channel_coefficients import _satellite_doppler_speed
from openntn.utils import cir_to_ofdm_channel, gen_single_sector_topology

from .config import ChannelConfig, FrameConfig

SPEED_OF_LIGHT = 299792458.0

_SYSTEM_LEVEL_MODELS = {
    "dense_urban": (DenseUrban, "dur"),
    "urban": (Urban, "urb"),
    "sub_urban": (SubUrban, "sur"),
}


class _RecordingTopology(_slc.Topology):
    """Read-only recorder of OpenNTN's per-batch satellite LoS speed.

    OpenNTN's system-level models draw, inside every channel call, a random orbital
    direction per batch example: sat_speed_b = v_max cos(2 pi U_b) (Topology.__init__).
    The value is not returned to the user, so this subclass only *copies* it after the
    original constructor ran (no change of OpenNTN's behaviour or random stream). It
    plays the role of the ephemeris-based Doppler knowledge of a real LEO receiver.
    """

    last_sat_speed = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _RecordingTopology.last_sat_speed = self.sat_speed.detach().clone()


def _install_topology_recorder() -> None:
    if _slc.Topology is not _RecordingTopology:
        _slc.Topology = _RecordingTopology


def pointed_at_the_ut(ut_loc: torch.Tensor, bs_loc: torch.Tensor) -> torch.Tensor:
    """Satellite orientation pointing at the first UT (copied from OpenNTN BER_sims.ipynb)."""
    d = ut_loc[:, :1, :] - bs_loc
    bearing = torch.atan2(d[..., 1], d[..., 0])
    downtilt = torch.atan2(-d[..., 2], torch.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2))
    return torch.stack([bearing, downtilt, torch.zeros_like(bearing)], dim=-1)


def resolve_device(device_arg: str = "auto") -> str:
    """Resolve compute device ('auto' -> 'cuda:0' if available else 'cpu')."""
    if device_arg == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{device_arg}', but CUDA is not available in this environment."
        )
    return device_arg


def configure_sionna(device_arg: str = "auto", precision: str = "single", seed: int = 42) -> str:
    """Configure Sionna global device, precision, and RNG seed before building models."""
    device = resolve_device(device_arg)
    sionna.phy.config.device = device
    sionna.phy.config.precision = precision
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    return device


def compute_theoretical_sat_doppler(
    satellite_height_m: float,
    elevation_angle_deg: float,
    carrier_frequency_hz: float,
    device: str = "cpu",
) -> float:
    """Compute OpenNTN / 3GPP TR 38.811 Eq. (6.9-2) max satellite Doppler shift [Hz]."""
    c = 299792458.0
    v_los = _satellite_doppler_speed(
        torch.tensor([satellite_height_m], dtype=torch.float64, device=device),
        elevation_angle_deg,
        dtype=torch.float64,
        device=device,
    )
    return float(v_los.item() * carrier_frequency_hz / c)


class OpenNTNChannelWrapper:
    """Wraps OpenNTN channel models (CDL-C / Urban) and Sionna 2 QPSK PHY blocks."""

    def __init__(
        self,
        ch_cfg: ChannelConfig,
        frame_cfg: FrameConfig,
        device: str,
        precision: str = "single",
    ) -> None:
        self.ch_cfg = ch_cfg
        self.frame_cfg = frame_cfg
        self.device = device
        self.precision = precision
        self.rdtype = torch.float32 if precision == "single" else torch.float64
        self.cdtype = torch.complex64 if precision == "single" else torch.complex128

        # Theoretical full satellite Doppler from OpenNTN TR 38.811 formula
        self.full_sat_doppler_hz = compute_theoretical_sat_doppler(
            ch_cfg.satellite_height,
            ch_cfg.elevation_angle,
            ch_cfg.carrier_frequency,
            device=device,
        )
        # Actual Doppler injected into OpenNTN CDL
        if ch_cfg.doppler_mode == "doppler_aware":
            self.applied_sat_doppler_hz = self.full_sat_doppler_hz
            # Estimated Doppler known to tracker (with optional small fractional residual)
            self.estimated_sat_doppler_hz = self.full_sat_doppler_hz * (
                1.0 - ch_cfg.doppler_residual_ratio
            )
        elif ch_cfg.doppler_mode == "residual_only":
            self.applied_sat_doppler_hz = self.full_sat_doppler_hz * ch_cfg.doppler_residual_ratio
            self.estimated_sat_doppler_hz = 0.0
        else:
            raise ValueError(f"Unsupported doppler_mode: {ch_cfg.doppler_mode}")

        # Build OpenNTN antenna arrays (half-wavelength spacing by default)
        self.bs_array = self._build_array(
            rows=ch_cfg.bs_rows,
            cols=ch_cfg.bs_cols,
            polarization=ch_cfg.bs_polarization,
            polarization_type=ch_cfg.bs_polarization_type,
            antenna_pattern=ch_cfg.bs_antenna_pattern,
        )
        self.ut_array = self._build_array(
            rows=ch_cfg.ut_rows,
            cols=ch_cfg.ut_cols,
            polarization=ch_cfg.ut_polarization,
            polarization_type=ch_cfg.ut_polarization_type,
            antenna_pattern=ch_cfg.ut_antenna_pattern,
        )

        # Build OpenNTN channel model
        if ch_cfg.model_type == "cdl":
            self.channel_model = CDL(
                model=ch_cfg.cdl_profile,
                delay_spread=ch_cfg.delay_spread,
                carrier_frequency=ch_cfg.carrier_frequency,
                elevation_angle=ch_cfg.elevation_angle,
                satellite_height=ch_cfg.satellite_height,
                ut_array=self.ut_array,
                bs_array=self.bs_array,
                direction=ch_cfg.direction,
                doppler_shift=self.applied_sat_doppler_hz,
                k_factor=ch_cfg.k_factor_db if ch_cfg.cdl_profile in ("C", "D") else None,
                min_speed=ch_cfg.ut_speed_ms,
                max_speed=ch_cfg.ut_speed_ms,
                precision=precision,
                device=device,
            )
        elif ch_cfg.is_system_level:
            if ch_cfg.doppler_mode != "doppler_aware":
                raise ValueError(
                    "System-level models apply OpenNTN's own random per-batch satellite "
                    "Doppler; use doppler_mode='doppler_aware'."
                )
            _install_topology_recorder()
            model_cls, self.scenario_code = _SYSTEM_LEVEL_MODELS[ch_cfg.model_type]
            self.channel_model = model_cls(
                carrier_frequency=ch_cfg.carrier_frequency,
                ut_array=self.ut_array,
                bs_array=self.bs_array,
                direction=ch_cfg.direction,
                elevation_angle=ch_cfg.elevation_angle,
                enable_pathloss=False,
                enable_shadow_fading=False,
                doppler_enabled=True,
                precision=precision,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported model_type: {ch_cfg.model_type}")
        # Per-link metadata of the last system-level sample (filled by sample_channel)
        self.last_link_info: dict = {}

        # Single narrowband subcarrier frequency for flat-fading baseband equivalent
        self._freq_dc = torch.zeros(1, dtype=self.rdtype, device=device)

        # Sionna 2 PHY blocks (BinarySource, QPSK Mapper & Demapper)
        self.binary_source = BinarySource(precision=precision, device=device)
        self.mapper = Mapper("qam", frame_cfg.num_bits_per_symbol, precision=precision, device=device)
        self.demapper = Demapper("app", "qam", frame_cfg.num_bits_per_symbol, precision=precision, device=device)
        # QPSK constellation points in Sionna's exact Gray-coded order (length 2^m)
        constellation = self.mapper.constellation.points
        self.constellation_points = constellation.to(device=device, dtype=self.cdtype)

    def _build_array(
        self,
        rows: int,
        cols: int,
        polarization: str,
        polarization_type: str,
        antenna_pattern: str,
    ):
        if rows == 1 and cols == 1:
            return Antenna(
                polarization=polarization,
                polarization_type=polarization_type,
                antenna_pattern=antenna_pattern,
                carrier_frequency=self.ch_cfg.carrier_frequency,
                precision=self.precision,
                device=self.device,
            )
        return AntennaArray(
            num_rows=rows,
            num_cols=cols,
            polarization=polarization,
            polarization_type=polarization_type,
            antenna_pattern=antenna_pattern,
            carrier_frequency=self.ch_cfg.carrier_frequency,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            precision=self.precision,
            device=self.device,
        )

    def sample_channel(self, batch_size: int, num_time_steps: int) -> torch.Tensor:
        """Sample time-varying OpenNTN channel matrices.

        For the CDL model, `batch_size` channel realizations are returned. For the
        system-level models, `batch_size` random topologies with `num_ut` UTs each are
        dropped, and every (topology, UT) pair is returned as one independent link,
        i.e. the leading dimension is batch_size * num_ut.

        Returns
        -------
        H : torch.Tensor, shape [num_links, num_time_steps, num_rx_ant, num_tx_ant], complex
            OpenNTN-normalized (unit average energy per Tx-Rx antenna pair over the
            frame, `cir_to_ofdm_channel(normalize=True)`), then scaled by 1/sqrt(N_t)
            so that E[||H||_F^2] = N_r.
        """
        fs = self.frame_cfg.symbol_rate_hz
        if self.ch_cfg.model_type == "cdl":
            a, tau = self.channel_model(
                batch_size=batch_size,
                num_time_steps=num_time_steps,
                sampling_frequency=fs,
            )
            h_freq = cir_to_ofdm_channel(self._freq_dc, a, tau, normalize=True)
            # [batch, 1, N_r, 1, N_t, T, 1] -> [batch, T, N_r, N_t]
            H = h_freq[:, 0, :, 0, :, :, 0].permute(0, 3, 1, 2).contiguous()
        else:
            H = self._sample_system_level(batch_size, num_time_steps, fs)

        # Scale by 1/sqrt(num_tx_ant) so that with unit-power symbols per stream
        # (MIMO) or unit-norm beamformer (MISO), average received signal power per
        # Rx antenna is ~1.0, making SNR directly comparable across array sizes.
        H = H / math.sqrt(self.ch_cfg.num_tx_ant)
        return H

    def _sample_system_level(self, batch_size: int, num_time_steps: int, fs: float) -> torch.Tensor:
        """Random-topology DenseUrban / Urban / SubUrban sample (OpenNTN examples style)."""
        cfg = self.ch_cfg
        ut_loc, bs_loc, ut_orient, bs_orient, ut_vel, in_state = gen_single_sector_topology(
            batch_size=batch_size,
            num_ut=cfg.num_ut,
            scenario=self.scenario_code,
            bs_height=cfg.satellite_height,
            elevation_angle=cfg.elevation_angle,
            indoor_probability=cfg.indoor_probability,
            min_ut_velocity=cfg.ut_speed_min_kmh / 3.6,
            max_ut_velocity=cfg.ut_speed_max_kmh / 3.6,
            precision=self.precision,
            device=self.device,
        )
        if cfg.point_bs_at_ut:
            bs_orient = pointed_at_the_ut(ut_loc, bs_loc)
        self.channel_model.set_topology(
            ut_loc, bs_loc, ut_orient, bs_orient, ut_vel, in_state, los=cfg.sys_los
        )
        a, tau = self.channel_model(num_time_steps, fs)

        # [batch, K, N_r, 1, N_t, T, 1] (downlink: rx = UTs, tx = satellite)
        h_freq = cir_to_ofdm_channel(self._freq_dc, a, tau, normalize=True)
        K = cfg.num_ut
        H = h_freq[:, :, :, 0, :, :, 0]                       # [batch, K, N_r, N_t, T]
        H = H.permute(0, 1, 4, 2, 3).reshape(batch_size * K, num_time_steps,
                                             H.shape[2], H.shape[3]).contiguous()

        # Per-link metadata: satellite Doppler (recorded from OpenNTN), UT speed, LoS
        sat_speed = _RecordingTopology.last_sat_speed.to(self.device)       # [batch]
        nu_sat = (sat_speed.to(torch.float64) * cfg.carrier_frequency / SPEED_OF_LIGHT)
        nu_sat = nu_sat.unsqueeze(1).expand(batch_size, K).reshape(-1)
        ut_speed = ut_vel.norm(dim=-1).to(torch.float64).reshape(-1)         # [batch*K]
        los = self.channel_model._scenario.los                              # [batch, 1, K]
        self.last_link_info = {
            "sat_doppler_hz": nu_sat,
            "est_sat_doppler_hz": nu_sat * (1.0 - cfg.doppler_residual_ratio),
            "ut_speed_ms": ut_speed,
            "ut_max_doppler_hz": ut_speed * cfg.carrier_frequency / SPEED_OF_LIGHT,
            "los": los.reshape(batch_size, K).reshape(-1).clone(),
        }
        return H

    def generate_qpsk_symbols(
        self, batch_size: int, num_symbols: int, num_streams: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate random bits and QPSK symbols using Sionna BinarySource + Mapper.

        Returns
        -------
        bits : [batch_size, num_symbols, num_streams, num_bits_per_symbol]
        syms : [batch_size, num_symbols, num_streams], complex
        """
        m = self.frame_cfg.num_bits_per_symbol
        bits = self.binary_source([batch_size, num_symbols, num_streams, m])
        # Sionna Mapper maps last dim of length m -> last dim of length 1
        syms = self.mapper(bits).squeeze(-1)
        return bits, syms

    def hard_detect_qpsk(self, x_soft: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimum-distance hard detection to Sionna's QPSK constellation and bits.

        Parameters
        ----------
        x_soft : [..., num_streams], complex

        Returns
        -------
        x_hard : same shape as x_soft, complex (snapped to constellation points)
        bits_hard : [..., num_streams, m], float32 (0.0 / 1.0 hard bits)
        """
        m = self.frame_cfg.num_bits_per_symbol
        # Distance to all constellation points: [..., num_streams, 2^m]
        dists = (x_soft.unsqueeze(-1) - self.constellation_points).abs()
        idx = torch.argmin(dists, dim=-1)
        x_hard = self.constellation_points[idx]

        # Recover Gray-coded hard bits via Sionna Demapper:
        # Demapper maps [..., num_streams] -> [..., num_streams * m]
        llrs = self.demapper(x_hard, torch.tensor(1e-2, dtype=self.rdtype, device=self.device))
        bits_hard = (llrs > 0).to(dtype=self.rdtype).reshape(*x_hard.shape, m)
        return x_hard, bits_hard

    def add_awgn(self, y_clean: torch.Tensor, snr_db: float) -> Tuple[torch.Tensor, float]:
        """Add complex circular AWGN matching received SNR (unit signal power per Rx)."""
        noise_var = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(noise_var / 2.0)
        noise = torch.complex(
            torch.randn(y_clean.shape, dtype=self.rdtype, device=self.device) * std,
            torch.randn(y_clean.shape, dtype=self.rdtype, device=self.device) * std,
        )
        return y_clean + noise, noise_var

    @staticmethod
    def calc_ber(bits_true: torch.Tensor, bits_hat: torch.Tensor) -> float:
        """Compute BER using Sionna's `compute_ber`."""
        return float(compute_ber(bits_true, bits_hat).item())
