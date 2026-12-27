# 统一上行（Uplink）mMIMO-OFDM 逐符号信道跟踪实验报告（Exp. 1–3）

> [!NOTE]
> 所有实验（[exp_kalman.py](../leo_channel_tracking/kalman/exp_kalman.py)）运行在统一 **Uplink mMIMO-OFDM** 信道模型：OpenNTN 3GPP TR 38.811 `NTN-CDL-C`（`direction="uplink"`，$f_c = 2\text{ GHz}$，$H = 600\text{ km}$，$16 \times 16 = 256$ UPA，$K = 10$ 随机单天线 UT，OFDM $f_s = 60\text{ kHz}$，$T_{\mathrm{sd}} = 17.84\,\mu\text{s}$，$S = 15$ Zadoff-Chu 导频 + $S_d = 75$ 16-QAM 数据符号 = $90$ 符号，未预补偿 LEO 多普勒，离线左伪逆波束空间解耦 $\mathbf{A}^\dagger$）。全部跟踪方法均默认以**逐符号（Symbol-by-Symbol）**方式运行，统一对比 `PB-MMSE`、`PB-Kalman`、`DD-Kalman`、`EKF`、`DD-MMSE`、`Soft-EM`、`GA-Kalman` 及 `Perfect CSI`。

---

## 一、三组核心实验结论概览

| 实验维度 | 上行（Uplink）逐符号统一对照组下的关键现象与物理机理 |
|---|---|
| **Exp. 1 复平面跟踪轨迹与 SNR 收敛** | 在去旋复平面上，`DD-Kalman` 与 `EKF` 紧密贴合真实信道轨迹与理想已知符号 `GA-Kalman`，而仅用开环判决符号的 `PB-Kalman` 在帧尾偏离；在 `-2.5 ~ 7.5 dB` 全区间内，`EKF` 取得所有实用无先知方法中的最低 NMSE 与 BER/SER（`5 dB` NMSE: `EKF = 0.0010` vs. `DD-Kalman = 0.0022` vs. `Soft-EM = 0.015` vs. `PB-Kalman = 0.033`）。 |
| **Exp. 2(a) 轨道高度敏感性（600 vs. 1000 km）** | 无论在 $H = 600\text{ km}$（最大卫星多普勒 $48.00\text{ kHz}$）还是 $H = 1000\text{ km}$（最大卫星多普勒 $44.15\text{ kHz}$）下，导频 Phase-Time LS 的频偏初估误差仅取决于导频信噪比与导频长度 $S=15$（CRLB），对绝对卫星多普勒大小不敏感；两条轨道高度下 `PB-Kalman`、`DD-Kalman` 与 `EKF` 的 BER/NMSE 曲线高度一致（`5 dB` 下 `600 km` 与 `1000 km` 的 `EKF` NMSE 均为 **`0.0009`**）。 |
| **Exp. 2(b) 阵列规模计算耗时扩展（$M = 16 \dots 256$）** | 上行接收端经离线伪逆 $\mathbf{A}^\dagger \in \mathbb{C}^{K\times M}$ 投影至 $K=10$ 路标量波束流后，当卫星 UPA 规模从 $8\times 8$（$M=64$）扩展至 $16\times 16$（$M=256$）时，`EKF`（`2.52–2.73 ms`）、`DD-Kalman`（`2.66–3.13 ms`）与 `PB-Kalman`（`3.04–3.20 ms`）的单帧耗时对天线数 $M$ 保持平坦，且显著快于 10 轮 `Soft-EM`（`6.35–7.34 ms`）。 |
| **Exp. 3 随机多用户统计分布（1,000 条链路 CDF）** | 在 `SNR = 5 dB` 的 1,000 条随机链路上，`Soft-EM (10 iters)` 中位数为 `0.0004`，但 `1.7%` 尾部链路因开环初始化发生 $\pm 90^\circ$ 象限滑移（`P(BER > 10^-2) = 0.017`），使均值升至 `0.0085`；逐符号闭环 `DD-Kalman` 将 `P(BER > 10^-2)` 压至 `0.001`（均值 `0.0021`），四维幅相 `EKF` 更将尾部 `p95` 压低至 **`0.0020`**、均值降至 **`0.0010`**、`P(BER > 10^-2)` 降至 **`0.000`**！ |

---

## 二、上行统一实验结果与图表

### 2.1 Exp. 1：上行波束空间逐符号信道跟踪轨迹与 SNR 性能

![Exp 1 Uplink Tracking Trajectory](./figures/exp1_fig1_tracking_trajectory.png)

![Exp 1 Uplink Tracking Performance](./figures/exp1_fig2_tracking_performance.png)

### 2.2 Exp. 2(a) & 2(b)：轨道高度敏感性与阵列规模计算耗时扩展

![Exp 2a Uplink Altitude Comparison](./figures/exp2a_fig1_ber_nmse_vs_snr.png)

![Exp 2b Uplink Complexity Scaling](./figures/exp2b_fig1_complexity_scaling.png)

### 2.3 Exp. 3：1,000 条随机上行链路统计分布（经验 CDF 与尾部 p95 对比，SNR = 5 dB）

![Exp 3 Uplink Statistics CDF](./figures/exp3_fig3_statistics.png)

| 方法（全部逐符号 / 整帧批处理对照） | NMSE 均值 | NMSE 中位数 | NMSE p5 | NMSE p95 | 16-QAM BER 均值 | `P(BER > 10^-2)` |
|---|---:|---:|---:|---:|---:|---:|
| `Perfect CSI` | — | — | — | — | `8.00e-05` | 0.000 |
| `PB-MMSE` | 0.0480 | 0.0227 | 0.0010 | 0.1807 | `3.83e-02` | 0.478 |
| `PB-Kalman` | 0.0348 | 0.0029 | 0.0006 | 0.1700 | `2.67e-02` | 0.333 |
| `DD-MMSE` | 0.0285 | 0.0022 | 0.0003 | 0.1363 | `2.31e-02` | 0.285 |
| `Soft-EM (10 iters)` | 0.0085 | **0.0004** | **0.0001** | **0.0015** | `4.12e-03` | 0.017 |
| `DD-Kalman` | 0.0021 | 0.0015 | 0.0006 | 0.0057 | `2.80e-04` | 0.001 |
| `GA-Kalman` | 0.0021 | 0.0015 | 0.0006 | 0.0053 | `2.70e-04` | 0.000 |
| **`EKF`** | **0.0010** | 0.0009 | 0.0004 | 0.0020 | **`1.47e-04`** | **0.000** |
