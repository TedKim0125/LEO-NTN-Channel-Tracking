# LEO-NTN-Channel-Tracking

LEO Satellite Massive MIMO **Channel Tracking & Uncompensated Doppler Estimation** built on **3GPP TR 38.811 (`openntn` v2.1.0)** + **Sionna 2 (PyTorch)**.

## Research Stages & Algorithms

- **Channel Tracking Suite (`leo_channel_tracking/kalman/`)**:
  - Implements vectorized **Block-Based Kalman (`BB-Kalman`, $B \ge 1$)** and **Symbol-Based Kalman (`SB-Kalman`, $B=1$)** unified on the **Uplink mMIMO-OFDM** model ($2\text{ GHz}, 600\text{ km}, 16\times 16\text{ UPA}, K=10\text{ UTs}, 16\text{-QAM}$, OpenNTN `NTN-CDL-C`) with **Phase-Time LS Doppler estimation & compensation** across `Exp. 1–5`.
- **Data-Aided Doppler & Channel Estimation (`leo_channel_tracking/doppler_aided/`)**:
  - Implements **uncompensated LEO Doppler** Uplink mMIMO-OFDM with Zadoff-Chu pilots, offline left pseudo-inverse beamspace decoupling ($\mathbf{A}^\dagger$), `PB-MMSE + Phase-Time LS`, `DD-MMSE + Legendre`, `Soft-Decision EM + Legendre`, `Correlation-Based (CB)`, `Subspace ESPRIT`, and both uncompensated and `LS-Comp. SB/BB-Kalman (B>=1)` baselines.

## Repository Layout

```text
LEO-NTN-Channel-Tracking/
├── openntn/                      # Embedded 3GPP TR 38.811 OpenNTN 2.1.0 channel library
├── leo_channel_tracking/
│   ├── run_project.py            # Unified CLI (--stage kalman|bb_kalman|doppler_comp|paper2|kalman_hypothesis|all)
│   ├── doppler_compensation.py   # Shared PB-MMSE + Phase-Time LS Doppler estimation & compensation
│   ├── kalman/                   # Unified Uplink SB/BB-Kalman tracking suite (Exp. 1-5)
│   └── doppler_aided/            # Uplink Doppler regression/comp. + DD-MMSE / Soft-EM / Kalman + controlled ablations
├── docs/                         # Bilingual methodology review, reports, handoff memory & interactive HTML diagrams
│   ├── AGENT_HANDOFF_MEMORY.md   # Complete research context, constraints & results for cross-agent continuity
│   ├── complete_reproduction_and_methodology_review.md
│   ├── doppler_compensation_and_complexity_report.md
│   ├── kalman_doppler_hypothesis_ablation_report.md
│   ├── uplink_unified_experiments_report.md
│   ├── uplink_timeline_flowchart.html
│   ├── elevation_zenith_laplace_diagram.html
│   ├── cluster_ray_diagram.html
│   └── figures/                  # Log-Y & Linear-Y figures embedded in docs/*.md
├── tests/                        # Unified unit & integration tests (13 tests)
├── pyproject.toml
├── LICENSE / LICENSE-APACHE      # OpenNTN & Sionna upstream licenses
└── CITATION.cff                  # OpenNTN upstream citation
```

## Quick Start (Local PC / NVIDIA RTX GPU)

```bash
# 1. Clone (or pull latest) repository
git clone https://github.com/TedKim0125/LEO-NTN-Channel-Tracking.git
cd LEO-NTN-Channel-Tracking

# 2. Install dependencies (Python 3.11 / 3.12 + CUDA PyTorch)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "sionna-no-rt>=2.2.0,<3.0" matplotlib numpy scipy pytest
pip install --no-deps -e .

# 3. Verify installation (13/13 tests)
pytest -v

# 4. Run experiments (Markdown/CSV reports + PNG figures saved to results/{kalman,doppler_comp,paper2,kalman_hypothesis}/)
python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto
python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
python -m leo_channel_tracking.run_project --stage all --mode full --device auto

# 5. Fast plot-only regeneration from saved NPZ caches
python -m leo_channel_tracking.doppler_aided.exp_paper2 --mode quick --plot-linear-only
python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --plot-only
```

## Output Reports & Interactive Visualizations

- **Curated Reports, Handoff Memory & Interactive Diagrams (`docs/`)**:
  - `docs/AGENT_HANDOFF_MEMORY.md`: Complete structured research memory, hard project rules, mathematical architecture, and quantitative findings for seamless handoff across AI agents.
  - `docs/complete_reproduction_and_methodology_review.md`: Full bilingual (Chinese & English) methodology review, timeline Mermaid flowchart, mathematical derivations, and comparative evaluation.
  - `docs/kalman_doppler_hypothesis_ablation_report.md`: Controlled ablation proving state-transition Doppler modeling vs. observation pre-compensation (`Exp-1A/1B` vs. `Exp-2A/2B/2C`) and head-to-head `Exp-2C-CL` vs. `Soft-EM` (NMSE, 16-QAM SER, and Runtime).
  - `docs/doppler_compensation_and_complexity_report.md`: Phase-Time LS Doppler regression/compensation, Big-O complexity comparison, and log-Y / linear-Y evaluations.
  - `docs/uplink_unified_experiments_report.md`: Unified Uplink mMIMO-OFDM `SB-Kalman` / `BB-Kalman` (`Exp. 1–5`) evaluation report.
  - `docs/*.html`: Open directly in any web browser for interactive timeline swimlanes and 3GPP TR 38.811 geometry / multipath visualizations.
- **Auto-Generated Simulation Reports (`results/`, created on local run)**:
  - `results/doppler_comp/`: `doppler_comp_summary.md`, `complexity_comparison.md`, `doppler_comp_summary.csv`, `exp_doppler_comp_fig1_*.png`, `exp_doppler_comp_fig2_*.png`.
  - `results/paper2/`: `paper2_results_summary.md`, `paper2_results_summary.csv`, log-Y (`paper2_fig1_reproduction.png`, `paper2_fig2_bb_kalman_and_ser.png`) and linear-Y (`*_linear.png`) figures, `environment.json`, `*.npz`.
  - `results/kalman_hypothesis/`: `kalman_hypothesis_summary.md`, `exp2c_vs_em_comparison.md`, `kalman_hypothesis_summary.csv`, `kalman_hypothesis_fig1_transition_A.png`, `kalman_hypothesis_fig2_ycomp_bb_kalman.png`, `kalman_hypothesis_fig3_exp2c_vs_em.png`, `*.npz`.
  - `results/kalman/`: `exp3_statistics.md`, `exp5_statistics.md`, `exp5_statistics.csv`, `exp1`–`exp5` figures, `environment.json`, `*.npz`.

## Acknowledgements & License

The bundled `openntn/` 3GPP TR 38.811 channel models are derived from [ant-uni-bremen/OpenNTN](https://github.com/ant-uni-bremen/OpenNTN) (MIT / Apache-2.0, see `LICENSE`, `LICENSE-APACHE`, and `CITATION.cff`).
