"""Stage 2 (Core Study): Paper 2 Data-Aided Channel & Doppler Estimation (Uncompensated Doppler)."""

from .config import Paper2Config
from .openntn_channel import OpenNTNPaper2Channel, Paper2Batch, generate_zadoff_chu_pilots
from .residual_doppler import amplitude_phase_ekf
from .estimators import (
    EstimatorResult,
    Paper2Estimators,
    Stage1Result,
    compute_doppler_mae,
    compute_nmse,
    estimate_doppler_cb,
    estimate_doppler_esprit,
    kalman_beamspace_tracker,
)

__all__ = [
    "Paper2Config",
    "OpenNTNPaper2Channel",
    "Paper2Batch",
    "generate_zadoff_chu_pilots",
    "EstimatorResult",
    "Paper2Estimators",
    "Stage1Result",
    "compute_doppler_mae",
    "compute_nmse",
    "estimate_doppler_cb",
    "estimate_doppler_esprit",
    "kalman_beamspace_tracker",
    "amplitude_phase_ekf",
]
