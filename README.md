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
│   ├── run_project.py            # Unified CLI (--stage kalman|bb_kalman|doppler_comp|paper2|all)
│   ├── doppler_compensation.py   # Shared PB-MMSE + Phase-Time LS Doppler estimation & compensation
│   ├── kalman/                   # Unified Uplink SB/BB-Kalman tracking suite (Exp. 1-5)
│   └── doppler_aided/            # Uplink Doppler regression/comp. + DD-MMSE / Soft-EM / Kalman
├── tests/                        # Unified unit & integration tests (11 tests)
├── pyproject.toml
├── LICENSE / LICENSE-APACHE      # OpenNTN & Sionna upstream licenses
└── CITATION.cff                  # OpenNTN upstream citation
```

## Quick Start (Local PC / NVIDIA RTX GPU)

```bash
# 1. Clone repository
git clone https://github.com/TedKim0125/LEO-NTN-Channel-Tracking.git
cd LEO-NTN-Channel-Tracking

# 2. Install dependencies (Python 3.11 / 3.12 + CUDA PyTorch)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "sionna-no-rt>=2.2.0,<3.0" matplotlib numpy scipy pytest
pip install --no-deps -e .

# 3. Verify installation (11/11 tests)
pytest -v

# 4. Run experiments (outputs saved to results/{kalman,doppler_comp,paper2}/)
python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
python -m leo_channel_tracking.run_project --stage all --mode full --device auto
```

## Acknowledgements & License

The bundled `openntn/` 3GPP TR 38.811 channel models are derived from [ant-uni-bremen/OpenNTN](https://github.com/ant-uni-bremen/OpenNTN) (MIT / Apache-2.0, see `LICENSE`, `LICENSE-APACHE`, and `CITATION.cff`).
