# 统一上行（Uplink）mMIMO-OFDM 模型全套实验报告（Exp. 1–5）

> [!NOTE]
> 所有实验（[exp_kalman.py](../leo_channel_tracking/kalman/exp_kalman.py)）现已完全统一至 **Uplink mMIMO-OFDM** 信道模型：OpenNTN 3GPP TR 38.811 `NTN-CDL-C`（`direction="uplink"`，$f_c = 2\text{ GHz}$，$H = 600\text{ km}$，$16 \times 16 = 256$ UPA，$K = 10$ 随机单天线 UT，OFDM $f_s = 60\text{ kHz}$，$T_{sd} = 17.84\,\mu\text{s}$，$S = 15$ Zadoff-Chu 导频 + $S_d = 75$ 16-QAM 数据符号 = $90$ 符号，未预补偿 LEO 多普勒，离线左伪逆波束空间解耦 $\mathbf{A}^\dagger$），零先知多普勒，全部采用 **Phase-Time LS 多普勒估计与补偿**，全彩色无黑线。

---

## 一、核心对比结论：改为 Uplink 后，是否得到了相同的结果？

| 实验维度 | 是否复现相同核心规律？ | 上行（Uplink）统一模型下的关键现象与机理差异 |
|---|---|---|
| **Exp. 1 追踪轨迹与 SNR 收敛** | **完全一致** | **LS-Comp. SB/BB-Kalman** 紧贴真实去旋信道与 `GA-Kalman`；SNR $\ge 5\text{ dB}$ 时 16-QAM BER 逼近 `Perfect CSI`（`0.00e+00` @ 7.5–10 dB），NMSE 收敛至 `0.0006` @ 10 dB。 |
| **Exp. 4–5 块长 $B$ 的 U 形权衡** | **完全一致（且更清晰）** | 在上行 $S_d = 75$ 数据符号上完美复现 **BB-Kalman 存在最优块长区间 $B \in [3, 5]$**：SNR = 5 dB 时 `B=5` 相比 `SB (B=1)` 平均 NMSE 降低 **1.7×**（`0.0018` vs. `0.0031`）、BER 降低 **2.2×**、p95 尾误差减半、提速 **1.74×**；当 $B \ge 15\text{–}75$ 时残余多普勒老化主导，NMSE 回升至 `0.0340`，且 $B=75$ 时 $\mathcal{O}(B^3)$ 矩阵求逆使耗时反增。 |
| **Exp. 3 随机多用户统计分布（CDF）** | **揭示核心优势（新亮点）** | 在 1,000 条随机上行链路（SNR = 5 dB）中，**Soft-Decision EM + Legendre** 中位数极低（`0.0004`），但 **1.7% 的尾部链路**因开环初始化发生 $90^\circ$ 相位滑移导致均值被拉高到 `0.0085`、BER 为 `4.12e-3`；而 **LS-Comp. BB-Kalman ($B=3, 5$)** 彻底消除尾部相位滑移，均值与中位数几乎重合（`0.0017` vs. `0.0016`），BER 骤降 **18 倍**至 `2.27e-4`！ |
| **Exp. 2(a) 轨道高度（600 vs. 1000 km）** | **出现关键良性变化** | 此前下行模型因固定按百分比残留频偏，低轨明显劣于高轨；改为上行 + Phase-Time LS 补偿后，线性回归误差仅取决于导频 SNR 与导频数 $S=15$（CRLB），**对绝对轨道多普勒大小不敏感**，600 km 与 1000 km 两条曲线几乎完全重合（5 dB NMSE `0.0016` vs. `0.0017`）。 |
| **Exp. 2(b) 天线规模复杂度扩展** | **显著优于旧下行模型** | 此前全阵列下行卡尔曼受限于 $\mathcal{O}(N_t^2)$ 协方差爆炸；上行模型经离线 $\mathbf{A}^\dagger$ 投影到 $K=10$ 标量波束域后，从 $M=64$ 扩至 $M=256$ 时卡尔曼单帧耗时保持平坦（`2.34–3.25 ms`），比 10 轮 **Soft-Decision EM**（`16.84 ms`）快 **5–7 倍**。 |

---

## 二、上行统一实验结果与图表

### 2.1 Exp. 1：上行波束空间信道追踪轨迹与 SNR 性能

![Exp 1 Uplink Tracking Trajectory](./figures/exp1_fig1_tracking_trajectory.png)

![Exp 1 Uplink Tracking Performance](./figures/exp1_fig2_tracking_performance.png)

### 2.2 Exp. 2(a) & 2(b)：轨道高度敏感性与阵列规模计算复杂度扩展

![Exp 2a Uplink Altitude Comparison](./figures/exp2a_fig1_ber_nmse_vs_snr.png)

![Exp 2b Uplink Complexity Scaling](./figures/exp2b_fig1_complexity_scaling.png)

### 2.3 Exp. 3：1,000 条随机上行链路统计分布（经验 CDF 与尾部 p95 对比，SNR = 5 dB）

![Exp 3 Uplink Statistics CDF](./figures/exp3_fig3_statistics.png)

| Methodology | NMSE mean | NMSE median | NMSE p5 | NMSE p95 | 16-QAM BER mean | P(BER > $10^{-2}$) |
|---|---:|---:|---:|---:|---:|---:|
| Perfect CSI | — | — | — | — | `8.00e-05` | 0.000 |
| Uncomp. SB-Kalman ($B=1$) | 0.0698 | 0.0321 | 0.0157 | 0.2339 | `3.83e-02` | 0.478 |
| PB-MMSE + Phase-Time LS | 0.0480 | 0.0227 | 0.0010 | 0.1807 | `3.83e-02` | 0.478 |
| DD-MMSE + Legendre | 0.0285 | 0.0022 | 0.0003 | 0.1363 | `2.31e-02` | 0.285 |
| LS-Comp. SB-Kalman ($B=1$) | 0.0021 | 0.0015 | 0.0006 | 0.0057 | `2.80e-04` | 0.001 |
| **LS-Comp. BB-Kalman ($B=3$)** | **0.0017** | 0.0016 | 0.0009 | **0.0032** | **`2.27e-04`** | **0.002** |
| **LS-Comp. BB-Kalman ($B=5$)** | **0.0017** | 0.0016 | 0.0009 | **0.0031** | `3.00e-04` | **0.002** |
| Soft-Decision EM + Legendre | 0.0085 | **0.0004** | **0.0001** | **0.0015** | `4.12e-03` | 0.017 |

### 2.4 Exp. 4 & Exp. 5：上行 BB-Kalman vs. SB-Kalman 块长权衡与随机用户 NMSE/BER 扫描

![Exp 4 Uplink BB vs SB BER and NMSE](./figures/exp4_fig1_bb_vs_sb_ber_nmse.png)

![Exp 4 Uplink Block Length Tradeoff](./figures/exp4_fig2_block_length_tradeoff.png)

![Exp 5 Uplink Random UT BB Sweep](./figures/exp5_fig1_mmimo_random_mse_vs_snr.png)

| Block $B$ | Updates $\lceil S_d/B \rceil$ | NMSE mean (5 dB) | NMSE median | NMSE p95 | BER mean (5 dB) | Time (ms/frame) | Speedup vs. SB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0.0031 | 0.0015 | 0.0058 | `1.00e-03` | 2.77 | 1.00× |
| 2 | 38 | 0.0024 | 0.0015 | 0.0038 | `7.13e-04` | 2.24 | 1.24× |
| 3 | 25 | 0.0023 | 0.0015 | 0.0032 | `6.60e-04` | 1.84 | 1.51× |
| **5** | **15** | **0.0018** | **0.0016** | **0.0028** | **`4.50e-04`** | **1.59** | **1.74×** |
| 15 | 5 | 0.0054 | 0.0011 | 0.0054 | `4.58e-03` | 1.22 | 2.26× |
| 25 | 3 | 0.0154 | 0.0011 | 0.1039 | `1.53e-02` | 1.39 | 1.99× |
| 75 | 1 | 0.0340 | 0.0043 | 0.1708 | `3.91e-02` | 3.53 | 0.78× |
