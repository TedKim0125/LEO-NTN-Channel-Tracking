# LEO-NTN-Channel-Tracking

LEO Satellite Massive MIMO **Channel Tracking & Uncompensated Doppler Estimation** built on **3GPP TR 38.811 (`openntn` v2.1.0)** + **Sionna 2 (PyTorch)**.

## Research Stages & Algorithms

- **Stage 1 — Preliminary Study (`leo_channel_tracking/kalman/`)**:
  - **Paper 1**: T. Yue, A. Liu, and X. Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* *IEEE Commun. Lett.*, vol. 27, no. 2, pp. 645–649, Feb. 2023.
  - Implements vectorized **Block-Based Kalman (`BB-Kalman`, $B \ge 1$)** and its $B=1$ special case **Symbol-Based Kalman (`SB-Kalman`)** under ephemeris-assisted residual Doppler across `Exp. 1–5` ($2\times 2$ MIMO to $16\times 16$ UPA random-topology OpenNTN `SubUrban`/`Urban`/`DenseUrban`).
- **Stage 2 — Core Study (`leo_channel_tracking/doppler_aided/`)**:
  - **Paper 2**: A. M. Darya and S. Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* *IEEE Wireless Commun. Lett.*, vol. 15, pp. 3726–3730, 2026.
  - Implements **uncompensated LEO Doppler** ($2\text{ GHz}, 600\text{ km}, 16\times 16\text{ UPA}, K=10\text{ UTs}, 16\text{-QAM}$) with custom Zadoff-Chu pilots, offline left pseudo-inverse beamspace decoupling ($\mathbf{A}^\dagger$), Stage-1 `PB-MMSE` + Phase-Time LS Doppler estimation/compensation, Stage-2 `DD-MMSE` (Alg. 1) & soft-decision `EM` (Alg. 2) with rank-2 Legendre regularization, `CB [7]`, `ESPRIT [5]`, and Stage-1 `SB/BB-Kalman` baselines.

## Repository Layout

```text
LEO-NTN-Channel-Tracking/
├── openntn/                  # Embedded 3GPP TR 38.811 OpenNTN 2.1.0 channel library
├── leo_channel_tracking/
│   ├── run_project.py        # Unified CLI entry point (--stage kalman|bb_kalman|paper2|all)
│   ├── kalman/               # Stage 1: Paper 1 SB/BB-Kalman (Exp. 1-5)
│   └── doppler_aided/        # Stage 2: Paper 2 Uncompensated Doppler (Fig. 1 & Fig. 2)
├── tests/                    # Unified unit & integration tests (10 tests)
├── pyproject.toml
├── LICENSE / LICENSE-APACHE  # OpenNTN & Sionna upstream licenses
└── CITATION.cff              # OpenNTN upstream citation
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

# 3. Verify installation (10/10 tests)
pytest -v

# 4. Run experiments (outputs saved to results/{kalman,paper2}/)
python -m leo_channel_tracking.run_project --stage paper2 --mode quick --device auto
python -m leo_channel_tracking.run_project --stage paper2 --mode full --device auto
python -m leo_channel_tracking.run_project --stage bb_kalman --mode full --device auto
python -m leo_channel_tracking.run_project --stage all --mode full --device auto
```

## Acknowledgements & License

The bundled `openntn/` 3GPP TR 38.811 channel models are derived from [ant-uni-bremen/OpenNTN](https://github.com/ant-uni-bremen/OpenNTN) (MIT / Apache-2.0, see `LICENSE`, `LICENSE-APACHE`, and `CITATION.cff`).
