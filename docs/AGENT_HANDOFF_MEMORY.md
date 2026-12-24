# Research & Agent Handoff Memory — `LEO-NTN-Channel-Tracking`

> **Purpose**: Complete, self-contained technical handoff memory for any AI coding agent or researcher continuing work on `https://github.com/TedKim0125/LEO-NTN-Channel-Tracking`. Reading this document provides 100% of the theoretical background, hard user constraints, codebase architecture, experimental findings, resolved pitfalls, and paper-writing guidance accumulated so far.

---

## 1. Project Identity & Core Research Goal

- **Repository**: `https://github.com/TedKim0125/LEO-NTN-Channel-Tracking` (public, standalone repository; branch `main`).
- **Simulation Stack**: Bundled **OpenNTN v2.1.0** (`openntn/`, 3GPP TR 38.811 `NTN-CDL-C`, `direction="uplink"`) + **Sionna 2 (`sionna.phy`, PyTorch backend)**.
- **Core Research Thesis (Proposed Method)**:
  Combine **Pilot-Based Phase-Time Linear-Regression (LS) Doppler Estimation & Full-Frame Observation Pre-Compensation** with **Causal Closed-Loop Block-Based Kalman Channel Tracking (`LS-Comp. BB-Kalman` / `[Exp-2C-CL]`, $B \ge 1$)** for **Uplink Massive MIMO-OFDM LEO Satellite Communications with Uncompensated Doppler**:
  1. **Literature Gap 1 — Traditional Block/Symbol Kalman Trackers** (e.g., Yue, Liu, & Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Massive MIMO,"* *IEEE Commun. Lett.*, vol. 27, no. 2, pp. 645–649, Feb. 2023):
     Assumes bulk orbital Doppler is already pre-compensated ($\mathbf{A} = \mathbf{I}$). Under tens of kHz of uncompensated LEO Doppler ($\pm 26.9\text{ kHz}$), `SB-Kalman` ($B=1$) requires a huge process noise variance ($Q \approx 2.0$), losing all cross-symbol Markov smoothing (degenerating to memoryless single-symbol estimation), while `BB-Kalman` ($B \ge 2$) suffers catastrophic intra-block destructive phase cancellation (`NMSE ~ 0.66–0.90`).
  2. **Literature Gap 2 — Full-Frame Batch Data-Aided Estimators** (e.g., Darya & Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* *IEEE Wireless Commun. Lett.*, vol. 15, pp. 3726–3730, 2026):
     Proposes Stage-1 `PB-MMSE + Phase-Time LS` open-loop prediction followed by non-causal full-frame `DD-MMSE + Legendre` or 10-iteration `Soft-Decision EM + Legendre`. Drawbacks:
     - **Non-causal full-frame buffering latency**: Must buffer all $\acute{S} = 90$ OFDM symbols ($1.606\text{ ms}$) before starting even Iteration 1;
     - **High iterative complexity**: 10-iteration `Soft-EM` repeats $16$-point soft posteriors, $2048$-point coarse FFT, phase unwrapping, and $90\times 90$ rank-2 Legendre projection every iteration (`15.86 ms` per 10-UT frame on CPU);
     - **Open-loop initialization vulnerability**: Iteration 1 initializes from open-loop `PB-MMSE` extrapolation; residual pilot Doppler error ($\sim 30\text{–}60\text{ Hz}$) accumulates across $75$ data symbols and occasionally crosses 16-QAM quadrant boundaries ($\pm 90^\circ$ phase slip), causing burst frame errors even at $5\text{–}7.5\text{ dB}$.
  3. **Our Synthesized Solution (`LS-Comp. BB-Kalman` / `[Exp-2C-CL]`)**:
     - Estimate initial Doppler $\hat{\nu}_k^{\mathrm{PB}}$ and de-rotated gain $\hat{\alpha}_k$ from the $S=15$ Zadoff-Chu pilots via `PB-MMSE` + coarse-FFT-assisted Phase-Time LS;
     - Pre-compensate incoming beamspace observations $y_{k,s}^{\mathrm{comp}} = \tilde{y}_{k,s} e^{-j 2\pi \hat{\nu}_k^{\mathrm{PB}} s T_{\mathrm{sd}}}$, transforming the fast-rotating channel into a quasi-static residual domain ($< 0.4^\circ$/symbol) where $\mathbf{A}_{\mathrm{comp}} = \mathbf{I}$ holds **both inter-block and intra-block** (unlocking $B = 2, 3, 5$);
     - Drive `BB-Kalman` with **analytical non-oracle CRLB process noise $Q_{\mathrm{blk}}$** (zero oracle knowledge of $h_{\mathrm{true}}$ or $x_{\mathrm{true}}$) and **causal block-by-block closed-loop 16-QAM symbol feedback** ($\hat{h}_{m-1|m-1}^{\mathrm{comp}} \to \text{equalize block } m \to \hat{\mathbf{d}}_m^{\mathrm{CL}} \to \text{Kalman update } \hat{h}_{m|m}^{\mathrm{comp}}$), acting as an online digital phase-locked loop that clears residual phase drift every $B$ symbols.

---

## 2. Non-Negotiable User Rules & Project Constraints

Every future agent MUST strictly enforce these rules:

1. **NEVER modify `openntn/` core library files**: `openntn/` is the embedded upstream 3GPP TR 38.811 library. All project logic lives exclusively in `leo_channel_tracking/`, `tests/`, and `docs/`.
2. **100% Pure Uplink (`direction="uplink"`)**: Every experiment, figure title, axis label, table, and report must be **purely Uplink** ($K=10$ single-antenna UTs transmitting to an $M = 16\times 16 = 256$ UPA LEO satellite). Never re-introduce Downlink settings or labels.
3. **Methodology / Experiment Names ONLY in Plots & Reports**: Do **NOT** label curves or sections as "Paper 1" or "Paper 2" in plots or technical reports (only cite bibliographic authors in background/references when needed). Use methodology names (`LS-Comp. BB-Kalman (B=3)`, `Soft-Decision EM + Legendre`, `DD-MMSE + Legendre`, `PB-MMSE + Phase-Time LS`, `Uncomp. SB-Kalman (B=1)`) or unified ablation codes (`[Exp-1A-PB]`, `[Exp-1B-GA]`, `[Exp-2C-CL, B=3]`, etc.).
4. **Plot Styling Rules**:
   - Use **vivid, high-contrast colors ONLY** — **NEVER use black (`#000000` / `'k'`) or grey curves** in any plot.
   - Check every generated PNG visually to guarantee zero overlapping legends, insets, or text boxes.
   - Note that `exp_paper2.py` generates **both** logarithmic-Y (`paper2_fig1_reproduction.png`, `paper2_fig2_bb_kalman_and_ser.png`) and linear-Y (`*_linear.png`) figures; never overwrite or delete the log-Y plots when updating linear-Y plots (`--plot-linear-only`).
5. **Zero Oracle / No Cheat Information in Proposed Tracker**: `LS-Comp. SB/BB-Kalman` (`[Exp-2C-CL]`) must never use `h_true` or `x_data_true`; process noise $Q_{\mathrm{blk}}$ uses the analytical Phase-Time LS CRLB + UT mobility variance, and data symbols are causally detected online.
6. **Language & Editing Conventions**:
   - Respond to the user in **Chinese** (concise, without appending an English translation to chat messages).
   - **Exception for `docs/complete_reproduction_and_methodology_review.md`**: That specific master review document is bilingual (Chinese first, followed by a complete English translation). Any future edit to `complete_reproduction_and_methodology_review.md` MUST update both Chinese and English sections together.
   - Do not overwrite existing experiment reports when adding new standalone studies unless explicitly asked.

---

## 3. Unified Physical System & Signal Model

| Parameter | Symbol | Value | Notes |
| :--- | :---: | :--- | :--- |
| Carrier frequency & bandwidth | $f_c, B_{\mathrm{bw}}$ | $2.0\text{ GHz}$ (S-band), $15\text{ MHz}$ | 3GPP NTN S-band |
| Subcarrier spacing & FFT / CP | $f_s, N_{\mathrm{sc}}, N_{\mathrm{cp}}$ | $60\text{ kHz}$, $256$, $18$ | OFDM symbol duration $T_{\mathrm{sd}} = (256+18)/(256\times 60\text{ kHz}) = 17.8385\,\mu\text{s}$ |
| Orbit altitude & speed | $H, v_{\mathrm{sat}}$ | $600\text{ km}$, $7.5\text{ km/s}$ | Max satellite Doppler $|\nu_{\max}^{\mathrm{SAT}}| = 48\text{ kHz}$; unambiguous Nyquist limit $1/(2T_{\mathrm{sd}}) \approx 28.03\text{ kHz}$ |
| Satellite Rx antenna array | $M = M_x \times M_y$ | $16 \times 16 = 256$ UPA | Half-wavelength spacing, single vertical polarization |
| Concurrent UTs | $K$ | $10$ single-antenna UTs | Elevation $\varphi_k \in [30^\circ, 90^\circ]$, speed $v_k \sim \mathcal{U}[0, 100]\text{ km/h}$, beam scheduling constraint $\max_{i\neq j}|\mathbf{a}_i^H\mathbf{a}_j| \le 0.5$ |
| Multipath channel model | — | OpenNTN `NTN-CDL-C` (Uplink) | Rician $K = 10\text{ dB}$, $\tau_{\mathrm{rms}} = 250\text{ ns}$; analytic Rician backend `paper2_analytic` also available for cross-check |
| Frame structure & modulation | $\acute{S} = S + S_d$ | $90 = 15\text{ ZC pilots} + 75\text{ data}$ | Unit-modulus Zadoff-Chu pilots (distinct roots per UT); **16-QAM** data ($N_\xi = 16$) |
| Spatial decoupling | $\mathbf{A}^\dagger$ | $(\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{10\times 256}$ | Applied to $\mathbf{y}_s \in \mathbb{C}^{256\times 1}$: $\tilde{\mathbf{y}}_s = \frac{1}{\sqrt{M}}\mathbf{A}^\dagger \mathbf{y}_s \implies \tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}$ with exact effective noise variance $\sigma_{\mathrm{eff},k}^2 = \frac{\sigma_{\mathrm{ant}}^2}{M}\|[\mathbf{A}^\dagger]_{k,:}\|_2^2$, $\sigma_{\mathrm{ant}}^2 = K/\mathrm{SNR}$ |

---

## 4. Repository Architecture & CLI Entry Points

```text
LEO-NTN-Channel-Tracking/
├── openntn/                                           # Embedded 3GPP TR 38.811 library (DO NOT MODIFY)
├── leo_channel_tracking/
│   ├── run_project.py                                 # Unified CLI (--stage kalman|bb_kalman|doppler_comp|paper2|kalman_hypothesis|all)
│   ├── doppler_compensation.py                        # Shared coarse-FFT + Phase-Time LS Doppler est., de-rotation & reconstruction
│   ├── kalman/
│   │   ├── config.py                                  # Uplink Exp. 1-5 configs (600 km / 1000 km, UPA sizes, block lengths)
│   │   ├── channel_wrapper.py                         # OpenNTN Uplink MIMO/MISO/multi-UT wrappers
│   │   ├── tracker.py                                 # Exact complex matrix `kalman_step` + SB/BB-Kalman tracker classes
│   │   └── exp_kalman.py                              # Uplink Exp. 1-5 trajectory, array scaling, statistics & B* sweep
│   └── doppler_aided/
│       ├── config.py                                  # `Paper2Config` dataclass (Table I exact parameters)
│       ├── openntn_channel.py                         # `OpenNTNPaper2Channel`, Zadoff-Chu generator, UPA steering & A^dagger decoupling
│       ├── estimators.py                              # `Paper2Estimators` (PB-MMSE, DD-MMSE, Soft-EM), `kalman_beamspace_tracker`, CB, ESPRIT
│       ├── exp_doppler_comp.py                        # Linear-regression Doppler fit, before/after waveforms, CRLB & Big-O table
│       ├── exp_paper2.py                              # Main data-aided vs. LS-Comp. SB/BB-Kalman benchmark (Log-Y + Linear-Y + `--plot-linear-only`)
│       └── exp_kalman_hypothesis.py                   # Controlled ablation (Exp-1A/1B vs. Exp-2A/2B/2C + Exp-2C vs. Soft-EM NMSE/SER/Runtime)
├── docs/
│   ├── AGENT_HANDOFF_MEMORY.md                        # This complete research & handoff memory file
│   ├── complete_reproduction_and_methodology_review.md # Bilingual (CN + EN) full technical review + timeline Mermaid flowchart
│   ├── doppler_compensation_and_complexity_report.md  # Phase-Time LS regression, compensation & Big-O complexity report
│   ├── uplink_unified_experiments_report.md           # Unified Uplink Exp. 1-5 SB/BB-Kalman report
│   ├── kalman_doppler_hypothesis_ablation_report.md   # Controlled ablation report (Exp-1A/1B vs. Exp-2A/2B/2C + Exp-2C vs. Soft-EM)
│   ├── uplink_timeline_flowchart.html                 # Interactive bilingual swimlane timeline visualization
│   ├── elevation_zenith_laplace_diagram.html          # Interactive elevation/zenith & Laplace angular spread diagram
│   ├── cluster_ray_diagram.html                       # Interactive 3GPP TR 38.811 cluster & ray CIR diagram
│   └── figures/                                       # All 17 PNG figures referenced by docs/*.md (portable relative paths)
└── tests/                                             # 13 unit & integration tests (`pytest -v` -> 13/13 passed)
    ├── test_kalman.py                                 # 8 tests: kalman_step exact math, B=1==SB identity, Uplink MIMO/MISO/topology
    ├── test_paper2.py                                 # 3 tests: ZC & idempotent rank-2 Legendre, A^dagger A == I_K, estimator hierarchy
    └── test_kalman_hypothesis.py                      # 2 tests: Exp-1A/1B/2A/2B/2C unitary equivalence & Exp-2C vs. Soft-EM NMSE/SER/runtime
```

### Standard Commands
```bash
# Run full test suite (13 tests)
pytest -v

# Individual experiment stages (--mode quick = 100 frames / 1,000 UT links per SNR; --mode full = 1,000 frames / 10,000 UT links per SNR)
python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto
python -m leo_channel_tracking.run_project --stage paper2 --mode quick --device auto
python -m leo_channel_tracking.run_project --stage kalman --mode quick --device auto
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto

# Fast plot-only regeneration from saved .npz caches
python -m leo_channel_tracking.doppler_aided.exp_paper2 --mode quick --plot-linear-only
python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --plot-only
```

---

## 5. Key Experimental Findings & Quantitative Benchmarks (1,000 UT Links / SNR, OpenNTN `NTN-CDL-C`)

### 5.1 Proof of Hypothesis 1 (`[Exp-1A]` vs. `[Exp-1B]` — Raw Uncompensated $y$, `SB-Kalman` $B=1$ Only)
- **Question resolved**: Did the literature `Kalman [4]` and `GA-Kalman` baselines include the `PB-MMSE` Doppler estimate in the Kalman state transition matrix $\mathbf{A}$, or did they keep $\mathbf{A} = \mathbf{I}$ (only using `PB-MMSE` externally to pre-detect open-loop data symbols $\hat{x}^{\mathrm{PB}}$)?
- **Three conclusive proofs that literature `Kalman [4]` / `GA-Kalman` used $\mathbf{A} = \mathbf{I}$ (no Doppler in $\mathbf{A}$)**:
  1. **Relative ordering vs. `PB-MMSE`**: `[Exp-1A-PB]` ($\mathbf{A} = \mathbf{I}$, open-loop $\hat{x}^{\mathrm{PB}}$) stays strictly **worse** than `PB-MMSE` at all SNRs (`5 dB`: `0.0654` vs. `0.0453`), matching Fig. 1(b) of Darya & Abdallah (2026). Once $\mathbf{A} = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$ is inserted (`[Exp-1B-PB]`, still using the exact same open-loop $\hat{x}^{\mathrm{PB}}$!), the curve immediately drops **below** `PB-MMSE` for $\mathrm{SNR} \ge 0\text{ dB}$ (`5 dB`: `0.0324`; `10 dB`: `0.0064` vs. `0.0164`).
  2. **Closed-form `GA-Kalman` asymptote**: With $\mathbf{A} = \mathbf{I}$ and matched rotation variance $Q = 2.0 \gg \sigma_{\mathrm{eff}}^2$, `[Exp-1A-GA]` loses cross-symbol memory ($K_s \approx x_s^*/(|x_s|^2+\sigma_{\mathrm{eff}}^2)$), yielding closed-form $\mathrm{NMSE} \approx 1.74\,\sigma_{\mathrm{eff}}^2 \approx 0.076/\mathrm{SNR}_{\mathrm{lin}}$ (`-5, 0, 5, 10 dB`: measured `0.1871, 0.0666, 0.0216, 0.0070`), matching the published `GA-Kalman` curve (`~0.20, 0.07, 0.026, 0.0085`). Adding Doppler to $\mathbf{A}$ (`[Exp-1B-GA]`) activates multi-symbol smoothing and slashes NMSE by **$7.1\times\text{–}11.9\times$** (`-5 dB`: `0.0263`; `5 dB`: `0.0020`).
  3. **Un-inflated $Q$ divergence (`[Exp-1A-GA-SmallQ]`)**: Keeping terrestrial $Q = 0.01$ with $\mathbf{A} = \mathbf{I}$ causes severe phase-lag divergence (`NMSE = 0.7721` at `-5 dB`, `0.4035` at `5 dB`) even with perfect symbols.

### 5.2 Proof of Hypothesis 2 (`[Exp-2A]` / `[Exp-2B]` / `[Exp-2C]` — Doppler Pre-Compensated $y_{\mathrm{comp}}$ + `BB-Kalman` $\mathbf{A} = \mathbf{I}$)
1. **Exact unitary equivalence at $B=1$**: `[Exp-2A-PB, B=1]` (pre-compensate $y$, $\mathbf{A}=\mathbf{I}$) and `[Exp-1B-PB]` (raw $y$, $\mathbf{A}=e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$) produce identical complex channel estimates to machine precision (`max |diff| = 0.00e+00` across 7,000 links); likewise `[Exp-2B-GA, B=1] == [Exp-1B-GA]`.
2. **Why pre-compensating $y$ is mandatory for `BB-Kalman` ($B > 1$)**: Modifying only the inter-block transition $\mathbf{A}_{\mathrm{blk}}$ leaves fast phase rotation **inside** each $B$-symbol vector observation $\mathbf{y}_m$, causing destructive cancellation. Pre-compensating $y_{k,s}^{\mathrm{comp}}$ removes both inter-block and intra-block rotation simultaneously, unlocking `BB-Kalman` ($B = 3, 5$). Under perfect symbols (`[Exp-2B-GA]`), $B=3, 5$ even outperform $B=1$ at low-to-medium SNR (`-5 dB`: `0.0178 / 0.0167` vs. `0.0263`) via intra-block coherent combining while cutting Kalman updates by $3\text{–}5\times$.
3. **Open-loop symbol bottleneck (`[Exp-2A-PB]` vs. Closed-loop `[Exp-2C-CL]`)**: With open-loop $\hat{x}^{\mathrm{PB}}$ (`[Exp-2A-PB, B=3]`), per-symbol NMSE at `5 dB` starts at `0.0017` right after the pilots ($s=16\dots 25$) but climbs to `0.13` by $s=90$ because residual pilot Doppler drift ($\sim 33.6\text{ Hz} \implies 16^\circ\text{–}35^\circ$ at frame tail) causes `13.57%` open-loop 16-QAM symbol errors that pull the Kalman state off track (`full-frame NMSE = 0.0349`). Replacing open-loop symbols with **causal block-by-block closed-loop equalization (`[Exp-2C-CL, B=3]`)** resets phase drift every $B=3$ symbols ($\sim 0.65^\circ$/block $\ll$ 16-QAM decision boundary), achieving **`NMSE = 0.00167`** at `5 dB` — virtually identical to the perfect-symbol Genie-Aided bound `[Exp-2B-GA, B=3]` (**`0.00164`**)!

### 5.3 Head-to-Head Benchmark: Proposed `[Exp-2C-CL]` vs. `[Ref-Stage2B] Soft-Decision EM`

| Metric / Operating Regime | `[Exp-2C-CL, B=3]` (Causal Online BB-Kalman) | `[Ref-Stage2B] Soft-EM (10 iters)` (Non-Causal Batch) | `[Ref-Stage2B] Soft-EM (3 iters)` | Winner & Physical Reason |
| :--- | :---: | :---: | :---: | :--- |
| **NMSE @ `-5.0 dB`** | `0.5295` | **`0.3739`** | `0.3796` | `Soft-EM` (soft posteriors mitigate $>55\%$ hard-decision SER) |
| **NMSE @ `0.0 dB`** | **`0.0533`** (`B=5`: **`0.0526`**) | `0.0879` | `0.1035` | **`Exp-2C-CL` by `1.6x`** (avoids open-loop tail drift) |
| **NMSE @ `2.5 dB`** | **`0.0081`** | `0.0372` | `0.0482` | **`Exp-2C-CL` by `4.6x`** |
| **NMSE @ `5.0 dB`** | **`0.0017`** (`B=5`: **`0.0016`**) | `0.0048` | `0.0118` | **`Exp-2C-CL` by `2.9x`** (matches GA bound `0.0016`) |
| **NMSE @ `7.5 / 10.0 dB`** | `0.0010 / 0.0006` | **`0.0006 / 0.0002`** | `0.0026 / 0.0008` | `EM-10` lower offline NMSE via 90-to-2 Legendre projection (`Exp-2C-CL` still beats `EM-3`) |
| **16-QAM SER @ `2.5 dB`** | **`2.40e-2`** | `6.13e-2` | `1.14e-1` | **`Exp-2C-CL` by `2.6x`** |
| **16-QAM SER @ `5.0 dB`** | **`9.20e-4`** | `7.67e-3` | `3.23e-2` | **`Exp-2C-CL` by `8.3x`** ($\sim 0.8\text{ dB}$ from `Perfect CSI`) |
| **16-QAM SER @ `7.5 dB`** | **`2.67e-5`** (`B=1`: **`1.33e-5`**) | `9.47e-4` | `6.49e-3` | **`Exp-2C-CL` by `35x`** (zero $\pm 90^\circ$ tail quadrant slips!) |
| **16-QAM SER @ `10.0 dB`** | **`0.00e+00`** | **`0.00e+00`** | `2.27e-3` | Tied at **0 errors** across 75,000 symbols |
| **End-to-End Runtime / 10-UT Frame (CPU)** | **`2.03 ms`** (`0.87 + 1.16 ms`; `B=5`: **`1.93 ms`**) | `15.86 ms` (`0.87 + 14.99 ms`) | `5.64 ms` | **`Exp-2C-CL` is `7.8x` faster** (`Stage-2` is **`12.9x` faster**) |
| **First-Symbol Buffering Latency** | **`0.054 ms` / block** ($B=3$ streaming) | `1.606 ms` (must wait for all 90 symbols) | `1.606 ms` | **`Exp-2C-CL` is strictly causal online** |

---

## 6. Important Conceptual Q&A & Resolved Subtle Points

1. **Multi-UT $256 \times 1$ spatial superposition & $\mathbf{A}^\dagger$ decoupling**:
   - At each OFDM symbol $s$, $K=10$ single-antenna UTs transmit simultaneously; the satellite's $256$ UPA elements receive $\mathbf{y}_s = \sum_{k=1}^K \sqrt{M}\mathbf{a}_k h_{k,s} x_{k,s} + \mathbf{z}_s \in \mathbb{C}^{256\times 1}$.
   - Because LEO satellite altitude ($600\text{ km}$) yields near-zero angular spread at the satellite (3GPP TR 38.811 Note 8), all multipath rays of UT $k$ share one deterministic UPA steering vector $\mathbf{a}_k(\vartheta_k, \varphi_k)$ slowly varying with geometry. Applying $\frac{1}{\sqrt{M}}\mathbf{A}^\dagger = \frac{1}{\sqrt{M}}(\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{10\times 256}$ achieves zero-forcing inter-user spatial separation ($\mathbf{A}^\dagger \mathbf{A} = \mathbf{I}_{10}$) while harvesting $M/K \approx 14\text{ dB}$ array aperture gain.
2. **Subcarrier handling & OpenNTN CIR `(a, tau)`**:
   - OpenNTN's `CDL.__call__()` generates continuous-delay multipath impulse responses `(a, tau)` in the time-delay domain **independently of subcarriers**; subcarriers only enter in `cir_to_ofdm_channel(frequencies, a, tau, normalize=True)` via Fourier evaluation $H(t, f_c) = \sum_\ell a_\ell(t) e^{-j2\pi f_c \tau_\ell}$.
   - Evaluating on a single representative subcarrier (`subcarrier_idx = 128`) is statistically exact for per-subcarrier narrowband estimators under WSSUS uniform random path phases; in wideband deployment, pilot Doppler $\hat{\nu}_k^{\mathrm{PB}}$ can be averaged across $N_{\mathrm{sc}}$ subcarriers (further reducing Doppler estimation variance by up to $N_{\mathrm{sc}}$), while scalar `BB-Kalman` runs in parallel across subcarriers.
3. **Optimal block length $B^*$**:
   - Yue et al.'s discrete optimization $\min_B \mathrm{BER}$ has no closed-form gradient step; $B^*$ is determined via offline sweep over channel dynamics. After Phase-Time LS Doppler pre-compensation at $f_c = 2\text{ GHz}, H = 600\text{ km}$, residual Doppler is $\sim 20\text{–}60\text{ Hz}$, making $B^* \in \{3, 5\}$ the sweet spot (matching $B=1$ accuracy while cutting Stage-2 Kalman runtime by $41\%\text{–}45\%$).
4. **Paper Positioning & Title Guidance**:
   - Do **NOT** frame the manuscript as a "Survey" — this work proposes a concrete algorithmic synthesis and controlled theoretical/experimental ablation suitable for an *IEEE Wireless Communications Letters (WCL)* / *IEEE Communications Letters (CL)* / *IEEE TVT* research article.
   - Recommended English title candidates previously discussed:
     - *"Doppler-Compensated Block-Based Kalman Channel Tracking for Uplink mMIMO LEO Satellite Communications"*
     - *"Low-Latency Closed-Loop Block Kalman Channel Tracking for Uplink Massive MIMO LEO SatComs With Uncompensated Doppler"*
     - *"Bridging Pilot Doppler Pre-Compensation and Block-Based Kalman Filtering for Uplink LEO Satellite Massive MIMO"*
