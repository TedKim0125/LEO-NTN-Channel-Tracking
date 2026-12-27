# LEO-NTN-Channel-Tracking

LEO Satellite Massive MIMO **Symbol-by-Symbol Channel Tracking & Uncompensated Doppler Estimation** built on **3GPP TR 38.811 (`openntn` v2.1.0)** + **Sionna 2 (PyTorch)**.

## Research Stages & Unified Symbol-by-Symbol Baselines

All estimators and trackers operate on the unified **Uplink mMIMO-OFDM** model ($2\text{ GHz}, 600\text{ km}, 16\times 16\text{ UPA}, K=10\text{ UTs}, 16\text{-QAM}, S=15\text{ Zadoff-Chu pilots} + S_d=75\text{ data symbols} = 90\text{ symbols}$, OpenNTN `NTN-CDL-C`). All Kalman and EKF trackers process incoming data symbols **symbol-by-symbol by default** and perform causal 16-QAM detection on one-step predicted channel priors:

- **`PB-MMSE`**: Pilot-based `PB-MMSE + Phase-Time LS` Doppler estimation and open-loop full-frame channel extrapolation.
- **`PB-Kalman`**: Linear Kalman filter with pilot-estimated Doppler embedded in the state transition ($A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$), updated symbol-by-symbol using open-loop `PB-MMSE` pre-detected symbols.
- **`DD-Kalman`**: Closed-loop linear Kalman filter ($A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$) that predicts the next symbol's channel, equalizes and detects the symbol causally, and feeds back the detected symbol to update the channel state.
- **`EKF`**: Symbol-by-symbol 4D amplitude/phase Extended Kalman Filter tracking envelope amplitude, amplitude slope, residual phase, and residual Doppler angular rate ($[a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$) to suppress residual Doppler drift and decision-feedback error propagation.
- **`DD-MMSE`**: Non-causal full-frame single-pass `DD-MMSE + Rank-2 Legendre` batch refinement.
- **`Soft-EM`**: Non-causal full-frame iterative `Soft-Decision EM + Rank-2 Legendre` batch estimator ($1, 3, 5, 10$ iterations).
- **`GA-Kalman`**: Ideal known-symbol Genie-Aided Kalman benchmark ($A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$) + **`Perfect CSI`** demodulation lower bound.

The [symbol-by-symbol state-transition & 7-method comparison](docs/transition.md) embeds the pilot-estimated Doppler directly in the linear Kalman transition and verifies exact unitary equivalence with de-rotated residual-domain tracking.

The [amplitude/phase EKF comparison](docs/ekf_comparison.md) covers full-frame channel NMSE, causal 16-QAM BER/SER, per-symbol error evolution, and runtime across the unified comparison set.

### Reproducing the tracking diagnostics

Run these experiments from the repository root with the project environment activated:

- [Feedback sources](experiments/ga_review/README.md) compares open-loop `PB-MMSE` decisions (`PB-Kalman`), online closed-loop decisions (`DD-Kalman`), and known symbols (`GA-Kalman`).
- [First-error replay](experiments/feedback_path/README.md) measures how a single feedback error propagates through subsequent `DD-Kalman` decisions.
- [Model attribution](experiments/attribution/README.md) isolates the effects of symbol feedback, residual Doppler rate tracking, and amplitude slope in `DD-Kalman` and `EKF` at 0 and 5 dB.
- [Paired confidence intervals](docs/transition_paired.csv) can be regenerated with `python experiments/paired.py` after running the `transition` stage.

## Repository Layout

```text
LEO-NTN-Channel-Tracking/
├── openntn/                      # Embedded 3GPP TR 38.811 OpenNTN 2.1.0 channel library
├── leo_channel_tracking/
│   ├── run_project.py            # Unified CLI (--stage kalman|doppler_comp|paper2|kalman_hypothesis|process_noise|transition|all)
│   ├── doppler_compensation.py   # Shared PB-MMSE + Phase-Time LS Doppler estimation
│   ├── kalman/                   # Unified Uplink symbol-by-symbol Kalman/EKF suite (Exp. 1-3)
│   └── doppler_aided/            # Uplink Doppler regression/comp. + PB-Kalman / DD-Kalman / EKF / DD-MMSE / Soft-EM / GA-Kalman
├── docs/                         # Bilingual methodology review, reports, handoff memory & interactive HTML diagrams
│   ├── AGENT_HANDOFF_MEMORY.md   # Complete research context, constraints & results for cross-agent continuity
│   ├── complete_reproduction_and_methodology_review.md
│   ├── doppler_compensation_and_complexity_report.md
│   ├── kalman_doppler_hypothesis_ablation_report.md
│   ├── transition.md
│   ├── ekf_comparison.md
│   ├── uplink_unified_experiments_report.md
│   ├── uplink_timeline_flowchart.html
│   ├── elevation_zenith_laplace_diagram.html
│   ├── cluster_ray_diagram.html
│   └── figures/                  # Log-Y & Linear-Y figures embedded in docs/*.md
├── experiments/                  # Paired diagnostics and measured results
├── tests/                        # Unified unit & integration tests (20 tests)
├── pyproject.toml
├── LICENSE / LICENSE-APACHE      # OpenNTN & Sionna upstream licenses
└── CITATION.cff                  # OpenNTN upstream citation
```

## Quick Start (Local PC / NVIDIA RTX GPU or CPU)

```bash
# 1. Clone (or pull latest) repository
git clone https://github.com/TedKim0125/LEO-NTN-Channel-Tracking.git
cd LEO-NTN-Channel-Tracking

# 2. Install dependencies (Python 3.11 / 3.12)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "sionna-no-rt>=2.2.0,<3.0" matplotlib numpy scipy pytest
pip install --no-deps -e .

# 3. Verify installation
pytest -v

# 4. Run experiments (Markdown/CSV reports + PNG figures saved to results/{kalman,doppler_comp,paper2,kalman_hypothesis,process_noise,transition}/)
python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto
python -m leo_channel_tracking.run_project --stage kalman --exps 1,2,3 --mode quick --device auto
python -m leo_channel_tracking.run_project --stage transition --mode full --device cpu --backend openntn_cdl --seed 42
python -m leo_channel_tracking.run_project --stage process_noise --mode full --device auto --seed 42
python -m leo_channel_tracking.run_project --stage all --mode full --device auto

# 5. Fast plot-only regeneration from saved NPZ caches
python -m leo_channel_tracking.doppler_aided.exp_paper2 --mode quick --plot-linear-only
python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --plot-only
```

## Output Reports & Interactive Visualizations

- **Curated Reports, Handoff Memory & Interactive Diagrams (`docs/`)**:
  - `docs/AGENT_HANDOFF_MEMORY.md`: Complete structured research memory, hard project rules, mathematical architecture, and quantitative findings for seamless handoff across AI agents.
  - `docs/complete_reproduction_and_methodology_review.md`: Full bilingual (Chinese & English) methodology review, timeline Mermaid flowchart, mathematical derivations, and comparative evaluation.
  - `docs/kalman_doppler_hypothesis_ablation_report.md`: Controlled ablation of Doppler state-transition modeling (`A = I` vs. `A = exp(j2πν̂T)`), feedback mechanism (`PB-Kalman` vs. `DD-Kalman` vs. `GA-Kalman`), and unified `EKF` vs. `Soft-EM` evaluation (NMSE, 16-QAM BER/SER, and Runtime).
  - `docs/doppler_compensation_and_complexity_report.md`: Phase-Time LS Doppler regression/compensation, Big-O complexity comparison, and log-Y / linear-Y evaluations.
  - [Symbol-by-symbol state-transition & 7-method comparison](docs/transition.md) includes [full metrics CSV](docs/transition_comparison.csv), [unitary equivalence CSV](docs/transition_equivalence.csv), and [paired bootstrap CIs](docs/transition_paired.csv).
  - [Amplitude/phase EKF benchmark](docs/ekf_comparison.md) includes the [10-configuration SNR sweep](docs/ekf_tracking_comparison.csv) and [paired symbol-by-symbol Kalman vs. EKF comparison](docs/ekf_paired_comparison.csv).
  - `docs/uplink_unified_experiments_report.md`: Unified Uplink mMIMO-OFDM symbol-by-symbol tracking evaluation (`Exp. 1–3`).
  - `docs/*.html`: Open directly in any web browser for interactive timeline swimlanes and 3GPP TR 38.811 geometry / multipath visualizations.
- **Auto-Generated Simulation Reports (`results/`, created on run)**:
  - `results/doppler_comp/`: `doppler_comp_summary.md`, `complexity_comparison.md`, `doppler_comp_summary.csv`, `exp_doppler_comp_fig1_*.png`, `exp_doppler_comp_fig2_*.png`.
  - `results/paper2/`: `paper2_results_summary.md`, `paper2_results_summary.csv`, log-Y (`paper2_fig1_reproduction.png`, `paper2_fig2_kalman_and_ser.png`) and linear-Y (`*_linear.png`) figures, `environment.json`, `*.npz`.
  - `results/kalman_hypothesis/`: `tracking_comparison.csv`, `tracking_comparison.md`, `kalman_hypothesis_summary.md`, `kalman_hypothesis_summary.csv`, `kalman_hypothesis_fig1_transition_A.png`, `kalman_hypothesis_fig2_feedback_and_symbol_nmse.png`, `kalman_hypothesis_fig3_tracking_comparison.png`, `*.npz`.
  - `results/process_noise/{mode}_{backend}_seed{seed}/with_ekf/`: `comparison.csv`, `comparison.png`, and `paired_frames.npz`.
  - `results/transition/{mode}_{backend}_seed{seed}/`: `comparison.csv`, `equivalence.csv`, `comparison.png`, and `frames.npz`.
  - `results/kalman/`: `exp3_statistics.md`, `exp1`–`exp3` figures, `environment.json`, `*.npz`.

## Acknowledgements & License

The bundled `openntn/` 3GPP TR 38.811 channel models are derived from [ant-uni-bremen/OpenNTN](https://github.com/ant-uni-bremen/OpenNTN) (MIT / Apache-2.0, see `LICENSE`, `LICENSE-APACHE`, and `CITATION.cff`).
