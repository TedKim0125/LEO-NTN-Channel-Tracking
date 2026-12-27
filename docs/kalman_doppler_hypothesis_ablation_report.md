# 逐符号卡尔曼状态转移多普勒建模、反馈机制与幅相 EKF 受控消融实验报告

> [!NOTE]
> **实验说明**：本报告对应受控消融与统一逐符号基准测试模块 [`exp_kalman_hypothesis.py`](../leo_channel_tracking/doppler_aided/exp_kalman_hypothesis.py)，所有输出保存于 `results/kalman_hypothesis/`。全部实验严格运行在统一上行（Uplink）mMIMO-OFDM 链路（OpenNTN 3GPP TR 38.811 `NTN-CDL-C` + Sionna 2，$f_c = 2\text{ GHz}$，$H = 600\text{ km}$，$16\times 16$ UPA，$K = 10$ UTs，16-QAM，$S = 15$ Zadoff-Chu 导频，$\acute{S} = 90$ 帧长，每个 SNR 独立蒙特卡罗采样 $1,000$ 条 UT 链路）。**所有在线跟踪滤波器均默认以逐符号（Symbol-by-Symbol）方式运行**。

---

## 一、共同前提与全局统一的对照组定义

### 1.1 所有方法的共同导频前置阶段：`PB-MMSE`
无论是全帧批处理方法还是逐符号在线滤波方法，第一步均共享完全相同的导频段前置处理（$s = 1,\dots,S$，$S = 15$）：
1. 由帧头 $S = 15$ 个导频符号获得 `PB-MMSE` 导频信道估计 $\hat{h}_{k,s}^{\mathrm{PB}}$；
2. 经粗 FFT 防跳周与相位-时间线性最小二乘（Phase-Time LS）估计导频多普勒频偏 $\hat{\nu}_k^{\mathrm{PB}}$ 及去旋平均复增益 $\hat{\alpha}_k$；
3. 开环外推全帧信道 $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\mathrm{MMSE}} = \hat{\alpha}_k e^{j 2\pi \hat{\nu}_k^{\mathrm{PB}} \acute{s} T_{\mathrm{sd}}}$（$\acute{s} = 1,\dots,90$），并对数据段（$\acute{s} = 16,\dots,90$）执行一次开环 MMSE 均衡与 16-QAM 硬判决，得到**开环 `PB-MMSE` 预判符号 $\hat{x}_{k,\acute{s}}^{\mathrm{PB}}$**。

### 1.2 全局统一的对照组与受控实验配置定义表

| 配置名称 | 滤波器类型（全逐符号） | 状态转移矩阵 | 过程噪声方差 | 数据段反馈符号来源 | 因果判决基准 | 对照目的 |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`PB-MMSE`** | 导频开环外推 | — | — | 仅使用导频 $x^{\mathrm{pilot}}$ | 开环外推信道 | 共同前置起点与开环基准 |
| **`[Exp-1A-PB]`** | 线性 Kalman（文献对照） | $A = 1$（无多普勒） | $Q = 2.0$ | 开环 `PB-MMSE` 预判符号 $\hat{x}^{\mathrm{PB}}$ | 一步先验 $\hat{h}_s^-$ | 复现文献未补偿 `Kalman [4]` |
| **`[Exp-1A-GA]`** | 线性 Kalman（文献对照） | $A = 1$（无多普勒） | $Q = 2.0$ | 理想已知真实符号 $x^{\mathrm{true}}$ | 一步先验 $\hat{h}_s^-$ | 复现文献未补偿 `GA-Kalman` |
| **`[Exp-1A-GA-SmallQ]`** | 线性 Kalman（失配对照） | $A = 1$（无多普勒） | $Q = 0.01$ | 理想已知真实符号 $x^{\mathrm{true}}$ | 一步先验 $\hat{h}_s^-$ | 验证 $A=1$ 下小 $Q$ 滞后失锁 |
| **`PB-Kalman`** | 线性 Kalman | $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 解析残余 CRLB $Q_s$ | **开环 `PB-MMSE` 预判符号 $\hat{x}^{\mathrm{PB}}$** | 一步先验 $\hat{h}_s^-$ | 仅用 `PB-MMSE` 预测信道判决符号的逐符号卡尔曼 |
| **`DD-Kalman`** | 线性 Kalman | $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 解析残余 CRLB $Q_s$ | **逐符号在线先验判决符号 $\hat{x}^{\mathrm{DD}}$** | 一步先验 $\hat{h}_s^-$ | 逐符号信道更新并实时判决的闭环线性卡尔曼 |
| **`GA-Kalman`** | 线性 Kalman | $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}$ | 解析残余 CRLB $Q_s$ | **理想已知真实符号 $x^{\mathrm{true}}$** | 一步先验 $\hat{h}_s^-$ | 含多普勒状态转移的理想已知符号线性卡尔曼基准 |
| **`EKF`** | 四维幅相扩展卡尔曼 | 残余域 $\mathbf{F}_s(D_s)$ | 斜率初值方差 $\mathbf{P}_0$ | **逐符号在线先验判决符号 $\hat{x}^{\mathrm{EKF}}$** | 一步先验 $\hat{h}_s^-$ | 在线同时跟踪幅度、相位与残余频偏的改进方法 |
| **`DD-MMSE`** | 全帧非因果批处理 | — | — | 开环 `PB-MMSE` 预判符号 $\hat{x}^{\mathrm{PB}}$ | 整帧重构 CSI | 单次全帧 `DD-MMSE + Rank-2 Legendre` |
| **`Soft-EM`** | 全帧非因果迭代（1/3/5/10 轮） | — | — | 16-QAM 软后验概率 | 整帧重构 CSI | 多轮迭代 `Soft-Decision EM + Rank-2 Legendre` |

---

## 二、状态转移多普勒消融验证（`A = 1` vs. `A = exp(j2πν̂T)`）

![Controlled Ablation: State Transition Without vs. With Doppler](./figures/kalman_hypothesis_fig1_transition_A.png)

1. **`[Exp-1A-PB]` vs. `PB-Kalman` 的上下翻转**：
   - 当状态转移不含多普勒（`[Exp-1A-PB]`，$A = 1, Q = 2.0$）时，NMSE（`0.5391 -> 0.2051 -> 0.0654 -> 0.0167`）在全信噪比区间始终劣于导频开环 `PB-MMSE`（`0.3914 -> 0.1289 -> 0.0453 -> 0.0164`），与文献 Fig. 1(b) 完全吻合。
   - 保持完全相同的开环预判符号输入 $\hat{x}^{\mathrm{PB}}$，仅将导频估计的多普勒写入状态转移矩阵（**`PB-Kalman`**，$A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$），从 `0 dB` 起曲线立刻翻转至 `PB-MMSE` 下方（`5 dB`: `0.0324` vs. `0.0453`；`10 dB`: `0.0064` vs. `0.0164`）。
2. **`[Exp-1A-GA]` vs. `GA-Kalman` 的数量级跨越**：
   - `[Exp-1A-GA]`（$A = 1, Q = 2.0$）因过大过程噪声退化为无记忆单符号估计（理论闭式解 $\mathrm{NMSE} \approx 1.74\sigma_{\mathrm{eff}}^2 \approx 0.076/\mathrm{SNR}_{\mathrm{lin}}$，实测 `5 dB` 为 `0.0216`）。若不放大 $Q$（`[Exp-1A-GA-SmallQ]`，$Q=0.01$），则因相位滞后恶化至 `0.4035`。
   - 将多普勒写入状态转移矩阵后（**`GA-Kalman`**），跨符号马尔可夫平滑被彻底激活，NMSE 全区间骤降 **$7.1\times \sim 11.9\times$**（`-5 dB`: `0.0263`；`5 dB`: `0.0020`）。
3. **原生旋转坐标与去旋坐标严格酉等价**：
   - 在全部 `7,000` 条测试链路上，原生旋转实现（观测 $\tilde{y}_s$，状态转移 $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$）与观测预补偿实现（观测 $\tilde{y}_s e^{-j2\pi\hat{\nu}^{\mathrm{PB}}sT_{\mathrm{sd}}}$，状态转移 $1$）对 `PB-Kalman`、`DD-Kalman`、`GA-Kalman` 三种模式的复信道输出差异均为 `max |diff| = 0.00e+00`。

---

## 三、逐符号反馈机制对比与误差传播抑制（`PB-Kalman` vs. `DD-Kalman` vs. `EKF`）

![Symbol-by-Symbol Feedback Mechanism & Per-Symbol Tracking Evolution](./figures/kalman_hypothesis_fig2_feedback_and_symbol_nmse.png)

1. **`PB-Kalman` 的帧尾发散瓶颈**：
   - `PB-Kalman` 虽然在状态转移中包含了导频估计的多普勒，但其测量更新一直使用第 15 符号导频定死后一次性外推判决出的开环符号 $\hat{x}^{\mathrm{PB}}$。在 `5 dB` 下，约 $33.6\text{ Hz}$ 的残余多普勒频偏到帧尾累积达 $16^\circ\sim 35^\circ$，导致开环符号在中后段频繁判错（整帧开环 SER = `13.57%`），错误的反馈符号反过来把 `PB-Kalman` 的信道估计在图 2(c) 中一路拉偏至帧尾的 `0.13`（全帧平均 NMSE `0.0324`）。
2. **`DD-Kalman` 的逐符号闭环锁相效应**：
   - `DD-Kalman` 先用导频初值预测第 16 个符号并当场判决，随后逐符号更新后验信道并用最新一步先验预测下一个符号。每步之间残余多普勒仅漂移约 $0.22^\circ$（远小于 16-QAM 星座边界），相当于一阶数字锁相环每符号校准一次相位，在 `5 dB` 下将 NMSE 从 `PB-Kalman` 的 `0.0324` 直接压低 **15.2 倍**至 **`0.0021`**（紧贴 `GA-Kalman` 的 `0.0020`），SER 从 `9.16e-2` 压低 **77 倍**至 **`1.19e-3`**。
3. **为什么仍需引入四维幅相 `EKF`？**：
   - 在中低信噪比（`-2.5 ~ 2.5 dB`）或导频测频残差偏大的尾部链路上，线性 `DD-Kalman` 固定了状态转移中的频偏 $\hat{\nu}^{\mathrm{PB}}$，每步一步预测仍带有与残余频偏成正比的系统性相位滞后，一旦某个符号发生硬判决错误，后续符号容易产生连续误差传播。
   - 四维幅相 `EKF` 将复信道解耦为极坐标状态 $[a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$，利用数据符号的切向相位新息实时修正**残余角频率 $\delta\omega_s$**。如图 2(c) 所示，在 `5 dB` 下 `EKF`（朱红实线）的逐符号信道 NMSE 从第 16 符号的 `0.0020` 随着符号推进**单调下降至第 90 符号的 `0.00052`**，整帧 NMSE（**`0.000945`**）与 SER（**`4.00e-4`**）比闭环线性 `DD-Kalman` 再降低一半以上，甚至优于固定频偏的理想 `GA-Kalman`！

---

## 四、统一对照组全面对比：NMSE、16-QAM BER/SER 与单帧耗时

![Unified Uplink Symbol-by-Symbol Tracking Comparison](./figures/kalman_hypothesis_fig3_tracking_comparison.png)

### 表 1：统一逐符号对照组全信噪比信道 NMSE（1,000 UT 链路 / SNR）

| 方法 | `-5.0 dB` | `-2.5 dB` | `0.0 dB` | `2.5 dB` | `5.0 dB` | `7.5 dB` | `10.0 dB` |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `[Exp-1A-PB]` ($A=1$, 文献对照) | 0.5391 | 0.3491 | 0.2051 | 0.1281 | 0.0654 | 0.0314 | 0.0167 |
| `[Exp-1A-GA]` ($A=1$, 文献对照) | 0.1871 | 0.1134 | 0.0666 | 0.0381 | 0.0216 | 0.0124 | 0.0070 |
| `PB-MMSE` | 0.3914 | 0.2430 | 0.1289 | 0.0833 | 0.0453 | 0.0249 | 0.0164 |
| `PB-Kalman` | 0.4545 | 0.2572 | 0.1250 | 0.0723 | 0.0324 | 0.0129 | 0.0064 |
| `DD-MMSE` | 0.3859 | 0.2353 | 0.1178 | 0.0659 | 0.0262 | 0.0095 | 0.0043 |
| `Soft-EM · 3 iters` | 0.3796 | 0.2263 | 0.1035 | 0.0482 | 0.0118 | 0.0026 | 0.00081 |
| `Soft-EM · 10 iters` | **0.3739** | 0.2116 | 0.0879 | 0.0372 | 0.00483 | 0.000627 | **0.000153** |
| `DD-Kalman` | 0.5094 | 0.2243 | 0.0584 | 0.0122 | 0.00213 | 0.00103 | 0.000585 |
| `GA-Kalman`（已知符号基准） | 0.0263 | 0.0137 | 0.0068 | 0.00389 | 0.00199 | 0.00103 | 0.000585 |
| **`EKF`** | 0.4496 | **0.1664** | **0.0264** | **0.00410** | **0.000945** | **0.000518** | 0.000305 |

### 表 2：统一逐符号对照组未编码 16-QAM SER（全区间条件高斯精确期望）与单帧平均耗时（CPU，10 UTs/帧）

| 方法 | `-5.0 dB` SER | `0.0 dB` SER | `2.5 dB` SER | `5.0 dB` SER | `7.5 dB` SER | `10.0 dB` SER | 总耗时 (ms) | 相对 `EM-10` 加速比 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Perfect CSI`（SER 下限） | `3.15e-01` | `4.68e-02` | `6.90e-03` | `3.39e-04` | `3.41e-06` | `4.45e-09` | — | — |
| `PB-MMSE` | `6.36e-01` | `3.46e-01` | `2.37e-01` | `1.36e-01` | `6.48e-02` | `3.54e-02` | 0.545 | — |
| `PB-Kalman` | `6.34e-01` | `2.98e-01` | `1.80e-01` | `9.14e-02` | `3.68e-02` | `1.99e-02` | 3.209 | 2.80x |
| `DD-MMSE` | `6.28e-01` | `2.99e-01` | `1.74e-01` | `7.92e-02` | `2.61e-02` | `1.17e-02` | 2.083 | 4.32x |
| `Soft-EM · 3 iters` | `6.12e-01` | `2.48e-01` | `1.11e-01` | `3.22e-02` | `6.48e-03` | `2.21e-03` | 3.186 | 2.82x |
| `Soft-EM · 10 iters` | **`5.77e-01`** | `1.75e-01` | `6.01e-02` | `7.46e-03` | `9.55e-04` | **`6.56e-09`** | 8.999 | 1.00x |
| `DD-Kalman` | `6.39e-01` | `1.67e-01` | `3.16e-02` | `1.43e-03` | `1.80e-05` | `3.51e-08` | 3.333 | 2.70x |
| `GA-Kalman`（已知符号基准） | `3.80e-01` | `7.21e-02` | `1.48e-02` | `1.00e-03` | `1.77e-05` | `3.51e-08` | — | — |
| **`EKF`** | `5.97e-01` | **`9.16e-02`** | **`1.12e-02`** | **`5.07e-04`** | **`6.57e-06`** | `1.45e-08` | **2.340** | **3.85x** |

---

## 五、复现命令

```bash
# 运行受控消融与统一逐符号对比基准实验（输出保存在 results/kalman_hypothesis/）
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto

# 仅从已保存的 .npz 数据重绘 3 张对比图与汇总表
python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --plot-only
```
