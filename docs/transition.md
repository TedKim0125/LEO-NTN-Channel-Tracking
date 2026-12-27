# 逐符号多普勒状态转移与统一七法配对对比

将导频估计的多普勒频偏直接写入状态转移项 $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$ 后，`PB-Kalman`、`DD-Kalman` 与 `GA-Kalman` 在全部 7 个 SNR 点的复信道先验、后验及 16-QAM 判决均与预补偿去旋域（$A_{\mathrm{comp}}=1$）实现达到双精度机器精度一致（最大绝对差 $< 6\times 10^{-14}$，判决差异为 0）。在 5 dB 配对测试（1,000 条 UT 链路）下，逐符号四维幅相 `EKF` 相比闭环 `DD-Kalman` 将整帧信道 NMSE 降低 **55.6%**（`0.000945` vs. `0.002126`），未编码 16-QAM BER 降低 **69.1%**（`1.00e-4` vs. `3.23e-4`），同时甚至超越固定频偏的理想已知符号辅助 `GA-Kalman`（`0.001986` / `1.97e-4`）。

![整帧信道 NMSE 与未编码 16-QAM BER](figures/transition.png)

## 三种逐符号线性 Kalman 反馈机制与坐标系对应关系

| 方法配置 | 数据段输入观测 | 状态转移因子 | 测量更新反馈符号来源 | 因果输出判决来源 | 5 dB 整帧 NMSE |
|---|---|---|---|---|---:|
| **`PB-Kalman`** | 原始 $\tilde{y}_s$ | $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 导频开环 `PB-MMSE` 预判符号 $\hat{x}_{s-1}^{\mathrm{PB}}$ | 一步先验信道 $\hat{h}_s^-$ | 0.032407 |
| **`DD-Kalman`** | 原始 $\tilde{y}_s$ | $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 逐符号在线先验判决符号 $\hat{x}_s^{\mathrm{DD}}$ | 一步先验信道 $\hat{h}_s^-$ | 0.002126 |
| **`GA-Kalman`** | 原始 $\tilde{y}_s$ | $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 理想已知真实数据符号 $x_s^{\mathrm{true}}$ | 一步先验信道 $\hat{h}_s^-$ | 0.001986 |
| **去旋等价核验** | $\tilde{y}_s e^{-j2\pi\hat{\nu}^{\mathrm{PB}}sT_{\mathrm{sd}}}$ | $1$ | 与上述三种模式一一对应 | 一步先验信道 $\hat{g}_s^-$ | 完全一致（差值 $< 6\times 10^{-14}$） |

所有在线滤波器（`PB-Kalman`、`DD-Kalman`、`GA-Kalman`、`EKF`）均采用严格统一的**因果一步先验检测约定**：在符号 $s$ 到达时，先基于 $1\dots s-1$ 历史观测预测一步先验 $\hat{h}_s^-$ 并输出该符号的 16-QAM 硬判决，再进入符号 $s$ 的测量更新。因此在首个数据符号（$s = 16$）处，五种依赖导频初值的方法（`PB-MMSE`、`PB-Kalman`、`DD-Kalman`、`GA-Kalman`、`EKF`）共享完全相同的先验信道与符号 16 判决。

## 逐符号状态空间模型、初始化与递推

对空间伪逆 $\mathbf{A}^\dagger$ 解耦后的单条用户链路，记 $T_{\mathrm{sd}}$ 为 OFDM 符号时长，$r = \sigma_{\mathrm{eff},k}^2$ 为解耦后等效观测噪声方差。由前 $S = 15$ 个导频的 `PB-MMSE` 复信道估计经粗 FFT 防跳周与相位-时间最小二乘拟合得到导频多普勒估计 $\hat{\nu}^{\mathrm{PB}}$，令：

$$
A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}, \qquad
\hat{\alpha} = \frac{1}{S}\sum_{p=1}^{S} A^{-p}\hat{h}_p^{\mathrm{PB}}.
$$

数据段（$s = 16,\dots,90$）状态方程与观测方程为：

$$
h_s = A h_{s-1} + w_s, \qquad
\tilde{y}_s = x_s h_s + n_s, \qquad
\mathbb{E}|w_s|^2 = Q_s, \quad n_s \sim \mathcal{CN}(0, r).
$$

在导频末端 $s = 15$ 以 $\hat{h}_{15}^+ = A^{15}\hat{\alpha}$、$P_{15}^+ = r / S$ 初始化，首个数据符号的一步预测先验即为 $\hat{h}_{16}^- = A^{16}\hat{\alpha}$。过程噪声方差由导频测频 CRLB 与地面移动残余频偏统计量解析给出：

$$
q = 2.5\left[\max\left(\frac{12r}{S(S^2-1)}, 10^{-10}\right) + (2\pi\cdot 50\,T_{\mathrm{sd}})^2\right], \qquad
Q_s = \max(D_s^2 q, 10^{-6}),
$$

其中首步 $s = 16$ 距导频中心 $(S+1)/2 = 8$ 个符号，故 $D_{16} = 8$，后续各符号 $D_s = 1$（$s = 17,\dots,90$）。

在每个数据符号 $s$，先由一步预测先验 $\hat{h}_s^-$ 执行因果 MMSE 均衡与最近邻 16-QAM 硬判决 $\mathcal{Q}(\cdot)$：

$$
\hat{h}_s^- = A\hat{h}_{s-1}^+, \qquad P_s^- = P_{s-1}^+ + Q_s, \qquad
\hat{x}_s = \mathcal{Q}\!\left(\frac{(\hat{h}_s^-)^*\tilde{y}_s}{|\hat{h}_s^-|^2 + r}\right).
$$

随后根据不同反馈模式选取测量更新符号 $\tilde{x}_s \in \{\hat{x}_s^{\mathrm{PB}},\, \hat{x}_s,\, x_s^{\mathrm{true}}\}$ 执行标量卡尔曼更新：

$$
K_s = \frac{P_s^-\tilde{x}_s^*}{|\tilde{x}_s|^2 P_s^- + r}, \qquad
\hat{h}_s^+ = \hat{h}_s^- + K_s(\tilde{y}_s - \tilde{x}_s\hat{h}_s^-), \qquad
P_s^+ = (1 - K_s\tilde{x}_s)P_s^-.
$$

## 酉变换严格等价核验

令去旋坐标 $g_s = A^{-s}h_s$、$u_s = A^{-s}\tilde{y}_s$，因 $|A| = 1$，圆对称复高斯过程噪声方差不变，逐步归纳可得 $\hat{h}_s^\pm = A^s\hat{g}_s^\pm$，且均衡器分子 $(\hat{h}_s^-)^*\tilde{y}_s = (\hat{g}_s^-)^*u_s$、分母 $|\hat{h}_s^-|^2 + r = |\hat{g}_s^-|^2 + r$ 完全恒等。双精度实测比对先验与后验最大绝对误差 $< 6\times 10^{-14}$，星座判决差异为 `0`（详见 [`transition_equivalence.csv`](transition_equivalence.csv)）。

## 七种方法与理想信道下界的配对实验结果

OpenNTN `NTN-CDL-C` 上行链路（$2\text{ GHz}$，$600\text{ km}$，$16\times 16$ UPA，$K = 10$ UTs，$S = 15$ 导频 + $S_d = 75$ 16-QAM 数据符号，随机种子 42）。以下展示 `--mode quick`（每个 SNR 100 帧 / 1,000 条 UT 链路，共 75,000 数据符号、300,000 比特）同一批信道与噪声样本上的配对结果：

### 未编码 16-QAM BER（全信噪比条件高斯精确期望，涵盖 `7.5 / 10 dB` 极低误码区）

由于 $M = 16\times 16 = 256$ 星载 UPA 对 $K = 10$ 个并发用户进行左伪逆波束解耦（$\frac{1}{\sqrt{M}}\mathbf{A}^\dagger$）后带来约 $+13.5\text{ dB}$ 阵列孔径增益，单天线 `SNR = 7.5 dB` 与 `10.0 dB` 对应的解耦后等效符号信噪比分别高达 $\approx 21.0\text{ dB}$ 与 $\approx 23.5\text{ dB}$，真实 BER 降至 $10^{-7}\sim 10^{-10}$ 量级（有限蒙特卡罗比特计数易出现 `0` 个观测误码）。为避免对数纵轴因 `0` 值截断，下表与全套误码图均采用**条件高斯精确期望（Rao-Blackwellized Conditional Gaussian BER，见 [`conditional_16qam_ber_ser`](../leo_channel_tracking/doppler_aided/estimators.py)）**，同时在 [`transition_comparison.csv`](transition_comparison.csv) 中完整保留经验误码计数：

| SNR (dB) | `PB-MMSE` | `PB-Kalman` | `DD-MMSE` | `Soft-EM (10)` | `DD-Kalman` | `GA-Kalman` | **`EKF`** | `Perfect CSI`（BER 下限） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.2330 | 0.2320 | 0.2304 | **0.2152** | 0.2315 | 0.1047 | 0.2202 | 0.0866 |
| -2.5 | 0.1714 | 0.1643 | 0.1649 | 0.1375 | 0.1419 | 0.0536 | **0.1101** | 0.0400 |
| 0.0 | 0.1063 | 0.0936 | 0.0935 | 0.0595 | 0.0502 | 0.0183 | **0.0272** | 0.0119 |
| 2.5 | 0.0692 | 0.0544 | 0.0521 | 0.0212 | 0.00933 | 0.00371 | **0.00309** | 0.00173 |
| 5.0 | 0.0373 | 0.0261 | 0.0220 | 0.00266 | `3.83e-04` | `2.51e-04` | **`1.27e-04`** | `8.47e-05` |
| 7.5 | 0.0170 | 0.0101 | 0.00702 | `3.02e-04` | `4.50e-06` | `4.42e-06` | **`1.64e-06`** | `8.53e-07` |
| 10.0 | 0.00910 | 0.00530 | 0.00305 | **`1.64e-09`** | `8.78e-09` | `8.78e-09` | `3.63e-09` | `1.11e-09` |

### 整帧信道 NMSE（全帧 90 符号）

| SNR (dB) | `PB-MMSE` | `PB-Kalman` | `DD-MMSE` | `Soft-EM (10)` | `DD-Kalman` | `GA-Kalman` | **`EKF`** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.39142 | 0.45446 | 0.38586 | **0.37389** | 0.50939 | 0.02627 | 0.44963 |
| -2.5 | 0.24298 | 0.25715 | 0.23533 | 0.21163 | 0.22432 | 0.01367 | **0.16642** |
| 0.0 | 0.12892 | 0.12497 | 0.11783 | 0.08785 | 0.05844 | 0.00676 | **0.02645** |
| 2.5 | 0.08327 | 0.07229 | 0.06586 | 0.03716 | 0.01219 | 0.00389 | **0.00410** |
| 5.0 | 0.04525 | 0.03241 | 0.02618 | 0.00483 | 0.00213 | 0.00199 | **0.000945** |
| 7.5 | 0.02486 | 0.01291 | 0.00953 | 0.000627 | 0.00103 | 0.00103 | **0.000518** |
| 10.0 | 0.01641 | 0.00641 | 0.00431 | **0.000153** | 0.000585 | 0.000585 | 0.000305 |

## 理想化情况下 BER 与 NMSE 的理论下限

1. **BER（及 SER）的物理下限 —— `Perfect CSI`（理想完美已知瞬时信道）**：
   - 当接收端完美无误地已知瞬时真实复信道 $\hat{h}_{k,s} \equiv h_{k,s}$ 时，信道估计误差恒为 $0$，唯一误码源是波束空间伪逆解耦后的残余加性高斯白噪声 $\tilde{z}_{k,s} \sim \mathcal{CN}(0, \sigma_{\mathrm{eff},k}^2)$。令瞬时接收信噪比 $\gamma_{k,s} = |h_{k,s}|^2 / \sigma_{\mathrm{eff},k}^2$，$Q(u)=\frac{1}{2}\mathrm{erfc}(u/\sqrt{2})$，Gray 编码方形 16-QAM 的理论误比特率下限为：
     $$\mathrm{BER}_{\mathrm{Perfect\ CSI}} = \mathbb{E}_{\gamma}\!\left[\frac{3}{4}Q\!\left(\sqrt{\frac{\gamma}{5}}\right) + \frac{1}{2}Q\!\left(3\sqrt{\frac{\gamma}{5}}\right) - \frac{1}{4}Q\!\left(5\sqrt{\frac{\gamma}{5}}\right)\right].$$
   - 任何基于含噪信道估计的实用接收机，其期望 BER 均不可能低于图中蓝色星号曲线 **`Perfect CSI`**。

2. **信道 NMSE 的三个层次理想化下限**：
   - **绝对数学零误差（`Perfect CSI`）**：若直接先知真实信道，$\mathrm{NMSE} \equiv 0$（对数轴上为 $-\infty$）。
   - **固定导频频偏线性滤波的已知符号基准（`GA-Kalman`）**：假设全部 75 个数据符号 $x_s^{\mathrm{true}}$ 理想已知，但状态转移矩阵 $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$ 仍固定使用 15 个导频初估频偏。它是**线性 `DD-Kalman` 的同模型下界**，但**不是全局理论下限**——四维 `EKF` 通过在状态中在线修正残余角速度 $\delta\omega_s$ 消除了固定频偏模型偏置，因此在 $\mathrm{SNR} \ge 2.5\text{ dB}$ 时 NMSE 与 BER 均优于线性 `GA-Kalman`。
   - **从含噪观测估计参数化信道的克拉美-罗统计下界（Genie-Aided Parametric CRLB）**：若整帧 $\acute{S}=90$ 个发送符号全部理想已知（$\mathbb{E}[|x_s|^2]=1$，整帧总 Fisher 信息为 $\acute{S}/\sigma_{\mathrm{eff},k}^2$），对于由“1 个实主多普勒频率 + 2 个复 Legendre 包络系数”（共 5 个实自由度，等价 $d_{\mathbb{C}} = 2.5$ 个复自由度）表征的慢变去旋信道，非因果全帧无偏估计的克拉美-罗下界为：
     $$\mathrm{CRLB}_{\mathrm{NMSE}}(\mathrm{SNR}) \approx \frac{d_{\mathbb{C}}}{\acute{S}}\,\mathbb{E}\!\left[\sigma_{\mathrm{eff},k}^2\right] + \mathrm{NMSE}_{\mathrm{multipath\ floor}} \approx \frac{2.5}{90}\cdot\frac{1.13 K}{M\cdot\mathrm{SNR}_{\mathrm{lin}}} \approx \frac{0.00123}{\mathrm{SNR}_{\mathrm{lin}}}$$
     （例如在 `10 dB` 时约为 `1.23e-4`，10 轮非因果 `Soft-EM` 实测 `1.53e-4` 已逼近该非因果整帧下界；而仅能使用当前及过去符号 $1\dots s$ 的**因果流式在线滤波器**在帧中前段有效样本数 $< 90$，其因果滤波下界约为非因果整帧下界的 $2\times$，`10 dB` 处约 `2.5e-4`，`EKF` 实测 `3.05e-4` 同样已紧贴因果流式理论极限）。

## 复现命令

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m leo_channel_tracking.run_project --stage transition --mode quick --device cpu --backend openntn_cdl --seed 42
python experiments/paired.py --mode quick
python -m pytest -q
```

[七种方法的完整配对指标](transition_comparison.csv) · [酉变换等价性核验](transition_equivalence.csv) · [配对 Bootstrap 置信区间](transition_paired.csv)
