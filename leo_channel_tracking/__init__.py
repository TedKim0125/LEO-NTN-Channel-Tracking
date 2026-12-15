"""Unified LEO Satellite Channel Tracking & Doppler Estimation Project (OpenNTN + Sionna 2).

Research progression:
  - Stage 1 (Preliminary Study — `kalman/`):
      Paper 1 (Yue et al., IEEE CL 2023) Block-Based Kalman (`BB-Kalman`, B >= 1) and its
      special case Symbol-Based Kalman (`SB-Kalman`, B = 1) under ephemeris-assisted
      residual Doppler (Exp. 1–5).
  - Stage 2 (Core Study — `doppler_aided/`):
      Paper 2 (Darya & Abdallah, IEEE WCL 2026) Data-Aided Channel & Doppler Estimation
      (`PB-MMSE`, `DD-MMSE`, `EM` + Legendre regularization) under uncompensated LEO Doppler,
      benchmarked directly against Stage 1's `SB-Kalman (B=1)` / `BB-Kalman (B>1)`,
      `GA-Kalman`, `CB [7]`, and `ESPRIT [5]`.
"""

from .kalman import BBKalmanTracker, SBKalmanTracker, kalman_step
from .doppler_aided import (
    Paper2Config,
    OpenNTNPaper2Channel,
    Paper2Estimators,
    kalman_beamspace_tracker,
)

__all__ = [
    "BBKalmanTracker",
    "SBKalmanTracker",
    "kalman_step",
    "Paper2Config",
    "OpenNTNPaper2Channel",
    "Paper2Estimators",
    "kalman_beamspace_tracker",
]
