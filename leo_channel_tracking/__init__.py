"""Unified LEO Satellite Channel Tracking & Doppler Estimation Project (OpenNTN + Sionna 2).

Modules:
  - `kalman/`:
      Symbol-by-symbol Uplink mMIMO-OFDM Kalman channel tracking experiments (Exp. 1–3).
  - `doppler_aided/`:
      Uplink data-aided channel & Doppler estimation (`PB-MMSE`, `DD-MMSE`, `Soft-EM` + Legendre)
      and symbol-by-symbol Kalman trackers (`PB-Kalman`, `DD-Kalman`, `GA-Kalman`, and
      4D amplitude/phase `EKF`) under uncompensated LEO Doppler.
"""

from .doppler_compensation import (
    Paper2PilotDopplerEstimate,
    compensate_doppler,
    estimate_doppler_paper2_from_pilots,
    estimate_doppler_phase_ls,
    reconstruct_doppler,
    run_pilot_preamble_paper2,
)
from .kalman import KalmanTracker, kalman_step
from .doppler_aided import (
    Paper2Config,
    OpenNTNPaper2Channel,
    Paper2Estimators,
    amplitude_phase_ekf,
    kalman_beamspace_tracker,
)

__all__ = [
    "Paper2PilotDopplerEstimate",
    "compensate_doppler",
    "estimate_doppler_paper2_from_pilots",
    "estimate_doppler_phase_ls",
    "reconstruct_doppler",
    "run_pilot_preamble_paper2",
    "KalmanTracker",
    "kalman_step",
    "Paper2Config",
    "OpenNTNPaper2Channel",
    "Paper2Estimators",
    "amplitude_phase_ekf",
    "kalman_beamspace_tracker",
]
