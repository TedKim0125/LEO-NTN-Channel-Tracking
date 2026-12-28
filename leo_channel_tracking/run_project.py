"""Unified CLI entry point for the LEO Channel Tracking & Doppler Estimation project.

Stages:
  - ``--stage core`` (default)       : native DD-EKF, matched channel NMSE, BER and runtime only.
  - ``--stage kalman``            : Uplink mMIMO-OFDM symbol-by-symbol tracking suite (Exp. 1-3),
                                    saved under ``results/kalman/``.
  - ``--stage doppler_comp``      : Phase-Time LS Doppler regression, compensation & Big-O complexity,
                                    saved under ``results/doppler_comp/``.
  - ``--stage paper2``            : Uplink data-aided (PB-MMSE / DD-MMSE / Soft-EM) vs. symbol-by-symbol
                                    Kalman (PB-Kalman / DD-Kalman / GA-Kalman / EKF), CB, and ESPRIT,
                                    saved under ``results/paper2/``.
  - ``--stage kalman_hypothesis`` : Controlled state-transition & symbol-feedback ablation + full
                                    NMSE / BER / SER / runtime benchmark, saved under ``results/kalman_hypothesis/``.
  - ``--stage process_noise``     : Paired symbol-by-symbol comparison of PB-Kalman, DD-Kalman, GA-Kalman,
                                    and EKF with per-symbol profiles, saved under ``results/process_noise/``.
  - ``--stage transition``        : Paired 7-method comparison with raw-vs-derotated KF equivalence audit,
                                    saved under ``results/transition/``.
  - ``--stage all``               : Run ``kalman`` (Exp. 1-3), ``doppler_comp``, and ``paper2`` end-to-end.

Usage:
    python -m leo_channel_tracking.run_project --stage transition --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage all --mode full --device auto
"""

from __future__ import annotations

import argparse
import sys

from .kalman import exp_kalman
from .doppler_aided import exp_paper2, exp_doppler_comp, exp_kalman_hypothesis, exp_process_noise


def _run_with_argv(fn, argv: list[str]) -> None:
    old = sys.argv
    try:
        sys.argv = [old[0], *argv]
        fn()
    finally:
        sys.argv = old


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified LEO Symbol-by-Symbol Channel Tracking & Doppler Estimation Suite (OpenNTN + Sionna 2)"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["core", "kalman", "doppler_comp", "paper2", "kalman_hypothesis", "process_noise", "transition", "all"],
        default="core",
        help="Experiment stage. Run kalman_hypothesis, transition and process_noise separately from 'all'.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "full"],
        default="quick",
        help="'quick' (CPU-friendly verification) or 'full' (large Monte Carlo).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto' (CUDA GPU if available, else CPU), 'cpu', or 'cuda:0'.",
    )
    parser.add_argument(
        "--exps",
        type=str,
        default=None,
        help="Optional comma list of Kalman experiments (e.g. '1,2,3') when --stage is kalman/all.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["openntn_cdl", "paper2_analytic"],
        default="openntn_cdl",
        help="Channel backend for beamspace Doppler experiments (default: 'openntn_cdl').",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    if args.stage == "core":
        from .doppler_aided import exp_core
        exp_core.run(args.mode, args.device, args.backend, args.seed)

    if args.stage == "transition":
        from .doppler_aided import exp_transition
        exp_transition.run(args.mode, args.device, args.backend, args.seed)

    if args.stage == "process_noise":
        exp_process_noise.run(args.mode, args.device, args.backend, args.seed)

    if args.stage in ("kalman", "all"):
        exps_arg = args.exps or "1,2,3"
        _run_with_argv(
            exp_kalman.main,
            [
                "--mode", args.mode,
                "--device", args.device,
                "--exps", exps_arg,
                "--seed", str(args.seed),
            ],
        )

    if args.stage in ("doppler_comp", "all"):
        _run_with_argv(
            exp_doppler_comp.main,
            [
                "--mode", args.mode,
                "--device", args.device,
                "--backend", args.backend,
                "--seed", str(args.seed),
            ],
        )

    if args.stage in ("paper2", "all"):
        _run_with_argv(
            exp_paper2.main,
            [
                "--mode", args.mode,
                "--device", args.device,
                "--backend", args.backend,
                "--seed", str(args.seed),
            ],
        )

    if args.stage == "kalman_hypothesis":
        _run_with_argv(
            exp_kalman_hypothesis.main,
            [
                "--mode", args.mode,
                "--device", args.device,
                "--backend", args.backend,
                "--seed", str(args.seed),
            ],
        )


if __name__ == "__main__":
    main()
