# LEO 卫星上行逐符号信道跟踪与线性回归多普勒估计报告（含计算复杂度对比）

> [!NOTE]
> 本文档中的全部实验、信道模型、多普勒估计/补偿、逐符号卡尔曼与扩展卡尔曼（EKF）跟踪及复杂度分析均运行在统一上行（Uplink）mMIMO-OFDM 模型（`direction="uplink"`），所有跟踪器默认以**逐符号（Symbol-by-Symbol）**方式运行，所有图表均采用统一方法论对照组命名与高对比度全彩色配色。

---

## 一、统一上行（Uplink）系统与信道模型

- **仿真平台**：OpenNTN 2.1.0（3GPP TR 38.811 `NTN-CDL-C`，`direction="uplink"`）+ Sionna 2（PyTorch）。
- **上行阵列与多用户拓扑**：$K = 10$ 个单天线地面用户终端（UT）同时向 LEO 卫星发送上行信号，卫星端配备 $M = 16 \times 16 = 256$ 半波长均匀平面阵列（UPA），仰角随机分布于 $[30^\circ, 90^\circ]$（满足多波束隔离约束 $\max_{i \neq j} |\mathbf{a}_i^H \mathbf{a}_j| \le 0.5$）。
- **载频、轨道与上行多普勒**：$f_c = 2\text{ GHz}$（S 频段），轨道高度 $H = 600\text{ km}$，UT 移动速度随机分布于 $[0, 100]\text{ km/h}$，最大卫星多普勒 $48\text{ kHz}$，单符号无模糊奈奎斯特上限约 $\pm 28.03\text{ kHz}$。
- **OFDM 帧结构与调制**：带宽 $15\text{ MHz}$，子载波间隔 $f_s = 60\text{ kHz}$，FFT 点数 $256$，CP 长度 $18$，OFDM 符号时长 $T_{\mathrm{sd}} = 17.84\,\mu\text{s}$；每帧 $\acute{S} = 90$ 个 OFDM 符号，包含 $S = 15$ 个单位模 Zadoff-Chu 导频符号与 $S_d = 75$ 个 16-QAM 数据符号。
- **卫星端上行接收与波束空间解耦**：卫星接收阵列信号 $\mathbf{y}_{s} = \sum_{k=1}^{K} h_{k,s} (\sqrt{M}\mathbf{a}_k) x_{k,s} + \mathbf{z}_s \in \mathbb{C}^{M \times 1}$，通过离线左伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H \mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K \times M}$ 解耦为 $K = 10$ 路标量用户流 $\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}$。

---

## 二、上行相位-时间线性回归多普勒估计与逐符号跟踪实验

对应脚本：[exp_doppler_comp.py](../leo_channel_tracking/doppler_aided/exp_doppler_comp.py)（CLI：`python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto`）

### 2.1 导频线性回归拟合、去旋前后信道波形与帧内逐符号 NMSE 演化

![Uplink Phase-Time Linear Regression and Symbol-by-Symbol Tracking](./figures/exp_doppler_comp_fig1_regression_and_channel.png)

- **图 (a) 导频相位-时间线性回归（SNR = 5 dB）**：在真实上行多普勒为 $-16.203\text{ kHz}$ 的链路下，仅用 $S=15$ 个含噪导频符号拟合出的线性回归频偏为 $-16.218\text{ kHz}$，误差仅 **$14.8\text{ Hz}$**（$< 0.09\%$）。
- **图 (b) 上行信道去旋前后实部对比**：补偿前（橙色点线）每符号跳变超 $100^\circ$、在 $[-1,+1]$ 间剧烈振荡；去旋后（绿色实线）变为平缓慢变包络，`DD-Kalman`（蓝色虚线）与 `EKF`（朱红实线）全程紧密跟踪残余包络变化。
- **图 (c) 帧内逐符号 NMSE 演化（SNR = 5 dB，1,000 条上行链路平均）**：开环 `PB-MMSE` 与使用开环判决的 `PB-Kalman` 随符号序号 $s$ 向帧尾发散；`DD-Kalman` 与 `GA-Kalman` 全程稳定在 `~0.002`；`EKF` 凭借在线残余频偏跟踪使逐符号 NMSE 随符号推进单调下降至 **`0.00052`**。

### 2.2 上行多普勒估计精度（MAE/RMSE vs. CRLB）与逐符号信道 NMSE 统计

![Uplink Statistical Evaluation of Doppler Estimation and Symbol-by-Symbol Tracking](./figures/exp_doppler_comp_fig2_snr_metrics.png)

| SNR (dB) | `PB-MMSE` LS MAE (Hz) | LS RMSE (Hz) | 理论导频 CRLB (Hz) | `DD-Kalman` MAE (Hz) | **`EKF` MAE (Hz)** | `Soft-EM` MAE (Hz) | `PB-MMSE` NMSE | `PB-Kalman` NMSE | `DD-MMSE` NMSE | `Soft-EM (10)` NMSE | `DD-Kalman` NMSE | `GA-Kalman` NMSE | **`EKF` NMSE** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 116.2 | 147.7 | 134.6 | 112.2 | 110.2 | **107.2** | 0.3914 | 0.4545 | 0.3859 | **0.3739** | 0.5094 | 0.0263 | 0.4496 |
| -2.5 | 85.9 | 106.8 | 100.9 | 69.2 | **49.9** | 70.0 | 0.2430 | 0.2572 | 0.2353 | 0.2116 | 0.2243 | 0.0137 | **0.1664** |
| 0.0 | 59.0 | 74.2 | 75.7 | 27.8 | **12.1** | 34.6 | 0.1289 | 0.1250 | 0.1178 | 0.0879 | 0.0584 | 0.0068 | **0.0264** |
| 2.5 | 46.5 | 58.8 | 56.7 | 9.7 | **3.9** | 16.6 | 0.0833 | 0.0723 | 0.0659 | 0.0372 | 0.0122 | 0.0039 | **0.0041** |
| 5.0 | 33.6 | 42.4 | 42.6 | 4.3 | **2.4** | 4.8 | 0.0453 | 0.0324 | 0.0262 | 0.0048 | 0.0021 | 0.0020 | **0.0009** |
| 7.5 | 24.6 | 31.1 | 31.9 | 2.7 | **1.7** | 2.4 | 0.0249 | 0.0129 | 0.0095 | 0.0006 | 0.0010 | 0.0010 | **0.0005** |
| 10.0 | 19.9 | 25.3 | 23.9 | 2.0 | **1.3** | 1.6 | 0.0164 | 0.0064 | 0.0043 | **0.0002** | 0.0006 | 0.0006 | 0.0003 |

---

## 三、上行数据辅助与逐符号 Kalman / EKF 综合对比（对数与线性纵轴）

### 3.1 EM 收敛轨迹、信道 NMSE 与多普勒估计 MAE（含 CB 与 ESPRIT 基线）

- **对数纵轴**：

![Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Estimation Overview](./figures/paper2_fig1_reproduction.png)

- **线性纵轴**：

![Uplink Data-Aided & Symbol-by-Symbol Kalman/EKF Estimation Linear Y-Axis View](./figures/paper2_fig1_reproduction_linear.png)

### 3.2 统一七法信道 NMSE 与 16-QAM 未编码 SER 对照

- **对数纵轴**：

![Uplink Symbol-by-Symbol Kalman & EKF vs Data-Aided Estimators and 16-QAM SER](./figures/paper2_fig2_kalman_and_ser.png)

- **线性纵轴**：

![Uplink Symbol-by-Symbol Kalman & EKF vs Data-Aided Estimators and 16-QAM SER Linear Y-Axis View](./figures/paper2_fig2_kalman_and_ser_linear.png)

### 3.3 1,000 条随机 UT 链路统计分布（经验 CDF 与尾部 p95 对比，SNR = 5 dB）

![Uplink Random Multi-UT Statistics CDF](./figures/exp3_fig3_statistics.png)

- 在 `SNR = 5 dB` 的 1,000 条随机链路上，`Soft-EM (10 iters)` 中位数虽低（`0.0004`），但约 `1.7%` 的尾部链路因导频开环外推初值发生 $\pm 90^\circ$ 象限滑移，拉高平均 NMSE 至 `0.0085`、平均 BER 至 `4.12e-3`；而逐符号闭环 `DD-Kalman`（均值 `0.0021`，BER `2.80e-4`）与 `EKF`（均值 **`0.0010`**，p95 **`0.0020`**，BER **`1.47e-4`**，`P(BER > 10^-2) = 0.000`）彻底消除了尾部象限滑移。

---

## 四、上行 mMIMO-OFDM 逐符号与批处理方法计算复杂度对比表（$\mathcal{O}(\cdot)$ 表示）

**系统符号定义**：$M = 16 \times 16 = 256$ 卫星接收 UPA 天线数，$K = 10$ 同时接入单天线 UT 数，$S = 15$ Zadoff-Chu 导频符号数，$\acute{S} = 90$ 上行 OFDM 符号数（$S_d = \acute{S} - S = 75$ 数据符号），$N_\xi = 16$（16-QAM 星座点数），$I_{\mathrm{EM}} = 10$ EM 迭代次数，$N_{\mathrm{FFT}} = 2048$ 粗频偏 FFT 点数。卫星端离线波束解耦伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H \mathbf{A})^{-1}\mathbf{A}^H$ 按波束几何一次性离线计算，复杂度为 $\mathcal{O}(K^2 M + K^3)$。

| 方法论（逐符号上行波束空间接收机） | 在线总时间复杂度（Big-$\mathcal{O}$） | 单用户基带复杂度（$\mathbf{A}^\dagger$ 解耦后） | 每用户更新 / 迭代次数 | 单用户状态存储 | 实测单帧耗时（CPU, 10 UT） |
|---|---|---|---|---|---:|
| **`PB-MMSE`**（纯导频开环） | $\mathcal{O}\!\left(K\acute{S}M + K N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\mathcal{O}\!\left(\acute{S} + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次开环外推 | $\mathcal{O}(\acute{S})$ | 0.41–0.60 ms |
| **`PB-Kalman`**（开环预判符号更新） | $\mathcal{O}\!\left(K\acute{S}M + K(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $S_d = 75$ 次标量更新 | $\mathcal{O}(1)$ | 2.52–2.78 ms |
| **`DD-Kalman`**（逐符号闭环更新） | $\mathcal{O}\!\left(K\acute{S}M + K(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $S_d = 75$ 次标量更新 | $\mathcal{O}(1)$ | 2.45–2.57 ms |
| **`EKF`**（四维幅相 + 残余频偏） | $\mathcal{O}\!\left(K\acute{S}M + K(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $S_d = 75$ 次双 $2\times 2$ 标量更新 | $\mathcal{O}(1)$ | 2.11–2.57 ms |
| **`DD-MMSE`**（全帧批处理 + Legendre） | $\mathcal{O}\!\left(K\acute{S}(K + M + N_\xi) + K N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\mathcal{O}\!\left(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次整帧批处理 | $\mathcal{O}(\acute{S})$ | 1.03–1.61 ms |
| **`Soft-EM`**（全帧迭代 + Legendre） | $\mathcal{O}\!\left(K\acute{S}M + I_{\mathrm{EM}} K(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(I_{\mathrm{EM}}(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $I_{\mathrm{EM}} = 10$ 次整帧迭代 | $\mathcal{O}(\acute{S} N_\xi)$ | 7.84–12.02 ms |
| **`Correlation-Based (CB)`**（仅多普勒） | $\mathcal{O}\!\left(K(S^2 + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S^2 + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次自相关 | $\mathcal{O}(S)$ | $< 0.2$ ms |
| **`Subspace ESPRIT`**（仅多普勒） | $\mathcal{O}(K S^3)$ | $\mathcal{O}(S^3)$ | 1 次特征分解 | $\mathcal{O}(S^2)$ | $\sim 0.6$ ms |
| **`Perfect CSI`**（MMSE 均衡下界） | $\mathcal{O}\!\left(K\acute{S}M + K S_d N_\xi\right)$ | $\mathcal{O}(S_d N_\xi)$ | 0 次跟踪 | $\mathcal{O}(1)$ | $< 0.2$ ms |
