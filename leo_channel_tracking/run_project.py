"""Unified CLI entry point for the LEO Channel Tracking & Doppler Estimation project.

Stages:
  - ``--stage kalman``    : Stage 1 Preliminary Study — Paper 1 SB-Kalman (B=1) & BB-Kalman (B=3)
                            all experiments (Exp. 1-5), saved under ``results/kalman/``.
  - ``--stage bb_kalman`` : Stage 1 subset — Paper 1 BB-Kalman experiments (Exp. 4-5 only).
  - ``--stage paper2``    : Stage 2 Core Study — Paper 2 Uncompensated Doppler PB-MMSE / DD-MMSE / EM
                            vs. SB/BB-Kalman, GA-Kalman, CB [7], ESPRIT [5], saved under ``results/paper2/``.
  - ``--stage all``       : Run both Stage 1 (Exp. 1-5) and Stage 2 (Paper 2) end-to-end.
  - ``--stage transition`` : Five-way B=1 comparison and a raw vs. derotated KF equivalence check.
  - ``--stage process_noise`` : BB-Kalman and amplitude/phase EKF paired at B=3.
  - ``--stage kalman_hypothesis`` : Kalman, EKF and MMSE/EM benchmarks including BER, SER and runtime.

Usage:
    python -m leo_channel_tracking.run_project --stage paper2 --mode quick --device auto
    python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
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
        description="Unified LEO Channel Tracking & Doppler Estimation Suite (OpenNTN + Sionna 2)"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["kalman", "bb_kalman", "doppler_comp", "paper2", "kalman_hypothesis", "process_noise", "transition", "all"],
        default="paper2",
        help="Experiment stage. Run kalman_hypothesis, transition and process_noise separately from 'all'.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "full"],
        default="quick",
        help="'quick' (CPU-friendly verification) or 'full' (RTX GPU large Monte Carlo).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto' (CUDA RTX GPU if available, else CPU), 'cpu', or 'cuda:0'.",
    )
    parser.add_argument(
        "--exps",
        type=str,
        default=None,
        help="Optional comma list of Kalman experiments (e.g. '4,5') when --stage is kalman/all.",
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

    if args.stage == "transition":
        from .doppler_aided import exp_transition
        exp_transition.run(args.mode, args.device, args.backend, args.seed)

    if args.stage == "process_noise":
        exp_process_noise.run(args.mode, args.device, args.backend, args.seed)

    if args.stage in ("kalman", "bb_kalman", "all"):
        exps_arg = args.exps or ("4,5" if args.stage == "bb_kalman" else "1,2,3,4,5")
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
