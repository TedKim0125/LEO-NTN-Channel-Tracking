# Research & Agent Handoff Memory — `LEO-NTN-Channel-Tracking`

> **Purpose**: Complete, self-contained technical handoff memory for any AI coding agent or researcher continuing work on `https://github.com/TedKim0125/LEO-NTN-Channel-Tracking`. Reading this document provides 100% of the theoretical background, hard user constraints, codebase architecture, experimental findings, and paper-writing guidance accumulated so far.

---

## 1. Project Identity & Core Research Goal

- **Repository**: `https://github.com/TedKim0125/LEO-NTN-Channel-Tracking` (public, standalone repository; branch `main`).
- **Simulation Stack**: Bundled **OpenNTN v2.1.0** (`openntn/`, 3GPP TR 38.811 `NTN-CDL-C`, `direction="uplink"`) + **Sionna 2 (`sionna.phy`, PyTorch backend)**.
- **Core Research Progression & Unified Symbol-by-Symbol Baselines**:
  All channel trackers in this repository operate **symbol-by-symbol by default** on **Uplink Massive MIMO-OFDM LEO Satellite Communications with Uncompensated Doppler**:
  1. **`PB-MMSE`** (Stage-1 open-loop baseline): Estimates initial Doppler $\hat{\nu}_k^{\mathrm{PB}}$ and de-rotated gain $\hat{\alpha}_k$ from $S=15$ Zadoff-Chu pilots via `PB-MMSE` + coarse-FFT-assisted Phase-Time LS, then extrapolates open-loop across $S_d = 75$ data symbols.
  2. **`PB-Kalman`** (Open-loop-decision linear Kalman): Embeds $\hat{\nu}_k^{\mathrm{PB}}$ into the scalar state transition $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}$, but updates the Kalman state using symbols pre-detected from the open-loop `PB-MMSE` extrapolation (suffers late-frame drift contamination).
  3. **`DD-Kalman`** (Closed-loop symbol-by-symbol linear Kalman): Initializes from `PB-MMSE` to predict the first data symbol ($s = 16$), equalizes and detects each symbol causally on the one-step prior $\hat{h}_s^-$, and feeds that decision back into the Kalman update before predicting symbol $s+1$.
  4. **`EKF`** (Proposed symbol-by-symbol 4D Amplitude/Phase Extended Kalman Filter): Overcomes decision-feedback error propagation and fixed-Doppler prediction lag in `DD-Kalman` by tracking a 4D polar state $\mathbf{z}_s = [a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$ (envelope amplitude, amplitude slope, residual phase, and residual Doppler angular rate) on de-rotated observations $y_{k,s}^{\mathrm{comp}} = \tilde{y}_{k,s}e^{-j2\pi\hat{\nu}_k^{\mathrm{PB}}sT_{\mathrm{sd}}}$.
  5. **`DD-MMSE` & `Soft-EM`** (Non-causal full-frame batch baselines): Single-pass `DD-MMSE + Rank-2 Legendre` and iterative `Soft-Decision EM + Rank-2 Legendre` ($1, 3, 5, 10$ iterations).
  6. **`GA-Kalman` & `Perfect CSI`** (Idealized benchmarks): Genie-aided linear Kalman ($A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}$) fed with true transmitted data symbols for measurement updates (still outputting causal decisions on its one-step prior), plus `Perfect CSI` MMSE demodulation lower bound.

---

## 2. Non-Negotiable User Rules & Project Constraints

Every future agent MUST strictly enforce these rules:

1. **NEVER modify `openntn/` core library files**: `openntn/` is the embedded upstream 3GPP TR 38.811 library. All project logic lives exclusively in `leo_channel_tracking/`, `experiments/`, `tests/`, and `docs/`.
2. **100% Pure Uplink (`direction="uplink"`)**: Every experiment, figure title, axis label, table, and report must be **purely Uplink** ($K=10$ single-antenna UTs transmitting to an $M = 16\times 16 = 256$ UPA LEO satellite). Never re-introduce Downlink settings or labels.
3. **Pure Symbol-by-Symbol Tracking Only (No Block-Based Kalman)**:
   - Do **NOT** use block-based Kalman experiments or block-length sweeps, and do **NOT** use expressions like `SB-Kalman`, `BB-Kalman`, `B=1`, or `B=3` anywhere in code, CLI flags, plot legends, CSVs, or documentation. Symbol-by-symbol is the implicit default across all trackers (`PB-Kalman`, `DD-Kalman`, `GA-Kalman`, `EKF`).
4. **Methodology Names ONLY in Plots & Reports**: Do **NOT** label curves or sections as "Paper 1" or "Paper 2". Use the unified comparison names (`PB-MMSE`, `PB-Kalman`, `DD-Kalman`, `EKF`, `DD-MMSE`, `Soft-EM`, `GA-Kalman`, `Perfect CSI`).
5. **Plot Styling Rules**:
   - Use **vivid, high-contrast colors ONLY** — **NEVER use black (`#000000` / `'k'`) or grey curves** in any plot.
   - Check every generated PNG visually to guarantee zero overlapping legends, insets, or text boxes.
   - `exp_paper2.py` generates **both** logarithmic-Y (`paper2_fig1_reproduction.png`, `paper2_fig2_kalman_and_ser.png`) and linear-Y (`*_linear.png`) figures.
6. **Zero Oracle / No Cheat Information in Practical Trackers**: `PB-Kalman`, `DD-Kalman`, and `EKF` must never read `h_true` or `x_data_true`.
7. **Language & Editing Conventions**:
   - Respond to the user in **Chinese** (concise, without appending an English translation to chat messages).
   - **Exception for `docs/complete_reproduction_and_methodology_review.md`**: Must remain bilingual (Chinese section first, followed by complete English translation).

---

## 3. Unified Physical System & Signal Model

| Parameter | Symbol | Value | Notes |
| :--- | :---: | :--- | :--- |
| Carrier frequency & bandwidth | $f_c, B_{\mathrm{bw}}$ | $2.0\text{ GHz}$ (S-band), $15\text{ MHz}$ | 3GPP NTN S-band |
| Subcarrier spacing & FFT / CP | $f_s, N_{\mathrm{sc}}, N_{\mathrm{cp}}$ | $60\text{ kHz}$, $256$, $18$ | OFDM symbol duration $T_{\mathrm{sd}} = (256+18)/(256\times 60\text{ kHz}) = 17.8385\,\mu\text{s}$ |
| Orbit altitude & speed | $H, v_{\mathrm{sat}}$ | $600\text{ km}$, $7.5\text{ km/s}$ | Max satellite Doppler $|\nu_{\max}^{\mathrm{SAT}}| = 48\text{ kHz}$; unambiguous Nyquist limit $1/(2T_{\mathrm{sd}}) \approx 28.03\text{ kHz}$ |
| Satellite Rx antenna array | $M = M_x \times M_y$ | $16 \times 16 = 256$ UPA | Half-wavelength spacing, single vertical polarization |
| Concurrent UTs | $K$ | $10$ single-antenna UTs | Elevation $\varphi_k \in [30^\circ, 90^\circ]$, speed $v_k \sim \mathcal{U}[0, 100]\text{ km/h}$, beam isolation $\max_{i\neq j}|\mathbf{a}_i^H\mathbf{a}_j| \le 0.5$ |
| Multipath channel model | — | OpenNTN `NTN-CDL-C` (Uplink) | Rician $K = 10\text{ dB}$, $\tau_{\mathrm{rms}} = 250\text{ ns}$ |
| Frame structure & modulation | $\acute{S} = S + S_d$ | $90 = 15\text{ ZC pilots} + 75\text{ data}$ | Unit-modulus Zadoff-Chu pilots; **16-QAM** data ($N_\xi = 16$) |
| Spatial decoupling | $\mathbf{A}^\dagger$ | $(\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{10\times 256}$ | $\tilde{\mathbf{y}}_s = \frac{1}{\sqrt{M}}\mathbf{A}^\dagger \mathbf{y}_s \implies \tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}$, $\sigma_{\mathrm{eff},k}^2 = \frac{\sigma_{\mathrm{ant}}^2}{M}\|[\mathbf{A}^\dagger]_{k,:}\|_2^2$ |

---

## 4. Repository Architecture & CLI Entry Points

```text
LEO-NTN-Channel-Tracking/
├── openntn/                                           # Embedded 3GPP TR 38.811 library (DO NOT MODIFY)
├── leo_channel_tracking/
│   ├── run_project.py                                 # Unified CLI (--stage kalman|doppler_comp|paper2|kalman_hypothesis|process_noise|transition|all)
│   ├── doppler_compensation.py                        # Shared coarse-FFT + Phase-Time LS Doppler estimation & de-rotation
│   ├── kalman/
│   │   ├── config.py                                  # Uplink Exp. 1-3 configs (600 km / 1000 km, UPA sizes)
│   │   ├── channel_wrapper.py                         # OpenNTN Uplink MIMO/MISO/multi-UT wrappers
│   │   ├── tracker.py                                 # Exact complex `kalman_step` + symbol-by-symbol `KalmanTracker`
│   │   └── exp_kalman.py                              # Uplink Exp. 1-3 trajectory, altitude/array scaling & 1000-link CDF statistics
│   └── doppler_aided/
│       ├── config.py                                  # `Paper2Config` dataclass
│       ├── openntn_channel.py                         # `OpenNTNPaper2Channel`, Zadoff-Chu generator, UPA steering & A^dagger decoupling
│       ├── estimators.py                              # `Paper2Estimators` (PB-MMSE, DD-MMSE, Soft-EM), `kalman_beamspace_tracker`, CB, ESPRIT
│       ├── residual_doppler.py                        # Symbol-by-symbol 4D polar `amplitude_phase_ekf`
│       ├── exp_transition.py                          # Symbol-by-symbol unitary equivalence & 7-method paired comparison
│       ├── exp_process_noise.py                       # Symbol-by-symbol paired Kalman vs. EKF SNR sweep & per-symbol 5 dB profile
│       ├── exp_doppler_comp.py                        # Linear-regression Doppler fit, before/after waveforms, CRLB & Big-O table
│       ├── exp_paper2.py                              # Unified data-aided vs. Kalman/EKF benchmark (Log-Y + Linear-Y)
│       └── exp_kalman_hypothesis.py                   # Controlled ablation (A=I vs. Doppler A, feedback modes, 10-row EKF vs. EM benchmark)
├── experiments/                                       # Paired diagnostics (ga_review, feedback_path, attribution, paired.py)
├── docs/                                              # Curated reports, CSVs, interactive HTML diagrams & `docs/figures/`
└── tests/                                             # 20 unit & integration tests (`pytest -v` -> 20/20 passed)
```

---

## 5. Key Quantitative Benchmarks (1,000 UT Links / SNR, OpenNTN `NTN-CDL-C`, Seed 42)

| Metric @ `SNR = 5.0 dB` | `PB-MMSE` | `PB-Kalman` | `DD-MMSE` | `Soft-EM (10)` | `DD-Kalman` | `GA-Kalman` | **`EKF`** | `Perfect CSI` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full-Frame Channel NMSE** | `0.04525` | `0.03241` | `0.02618` | `0.00483` | `0.00213` | `0.00199` | **`0.000945`** | — |
| **Data One-Step Prior NMSE** | `0.05402` | `0.03825` | — | — | `0.00260` | `0.00243` | **`0.000937`** | — |
| **Uncoded 16-QAM BER** | `3.71e-02` | `2.62e-02` | `2.24e-02` | `2.67e-03` | `3.23e-04` | `1.97e-04` | **`1.00e-04`** | `6.33e-05` |
| **Uncoded 16-QAM SER** | `1.36e-01` | `9.16e-02` | `8.03e-02` | `7.67e-03` | `1.19e-03` | `7.87e-04` | **`4.00e-04`** | `2.53e-04` |
| **Doppler Estimation MAE (Hz)** | `33.6` | `25.5` | `24.5` | `4.8` | `4.3` | `4.2` | **`2.4`** | — |
| **Total Runtime / 10-UT Frame (CPU)** | `0.60 ms` | `3.25 ms` | `1.61 ms` | `12.02 ms` | `3.15 ms` | — | **`2.71 ms`** | — |
