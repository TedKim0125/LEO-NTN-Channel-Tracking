"""Stage 1 (Preliminary Study): Paper 1 BB-Kalman (B >= 1) & SB-Kalman (B = 1)."""

from .config import ChannelConfig, FrameConfig, KalmanConfig
from .channel_wrapper import OpenNTNChannelWrapper, configure_sionna
from .tracker import SBKalmanTracker, TrackingResult, kalman_step

# SB-Kalman is the B = 1 special case of BB-Kalman; expose both names cleanly.
BBKalmanTracker = SBKalmanTracker

__all__ = [
    "ChannelConfig",
    "FrameConfig",
    "KalmanConfig",
    "OpenNTNChannelWrapper",
    "configure_sionna",
    "BBKalmanTracker",
    "SBKalmanTracker",
    "TrackingResult",
    "kalman_step",
]
