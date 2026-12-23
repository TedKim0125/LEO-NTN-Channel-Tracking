# LEO 卫星信道追踪与线性回归多普勒补偿实验报告（纯上行 Uplink 统一版，含复杂度对比）

> [!NOTE]
> 本文档中的**全部实验、信道模型、多普勒估计/补偿、卡尔曼追踪及复杂度分析均已 100% 统一至上行（Uplink）mMIMO-OFDM 模型**（`direction="uplink"`，不再包含任何下行 Downlink 设定），所有图表均采用**方法论命名**与**高对比度全彩色配色**（不使用黑色/灰色曲线）。

---

## 一、统一上行（Uplink）系统与信道模型

- **仿真平台**：OpenNTN 2.1.0（3GPP TR 38.811 `NTN-CDL-C`，**`direction="uplink"`**）+ Sionna 2（PyTorch）。
- **上行阵列与多用户拓扑**：$K = 10$ 个单天线地面用户终端（UT）同时向 LEO 卫星发送上行信号，卫星端配备 $M = 16 \times 16 = 256$ 半波长均匀平面阵列（UPA），仰角随机分布于 $[30^\circ, 90^\circ]$（满足多波束隔离约束 $\max_{i \neq j} |\mathbf{a}_i^H \mathbf{a}_j| \le 0.5$）。
- **载频、轨道与上行多普勒**：$f_c = 2\text{ GHz}$（S 频段），轨道高度 $H = 600\text{ km}$（并额外测试 $1000\text{ km}$ 对比），UT 移动速度随机分布于 $[0, 100]\text{ km/h}$，卫星未预补偿上行多普勒范围为 $\pm 22\text{ kHz}$（$\nu_k^{\text{SAT}} = m_k |\nu_{\max}^{\text{SAT}}|(1 - \varphi_k/\varphi_{\max})$，最大卫星多普勒 $48\text{ kHz}$）。
- **OFDM 帧结构与调制**：带宽 $15\text{ MHz}$，子载波间隔 $f_s = 60\text{ kHz}$，FFT 点数 $256$，CP 长度 $18$，OFDM 符号时长 $T_{sd} = 17.84\,\mu\text{s}$；每帧 $\acute{S} = 90$ 个 OFDM 符号，包含 $S = 15$ 个单位模 Zadoff-Chu 导频符号与 $S_d = 75$ 个 16-QAM 数据符号。
- **卫星端上行接收与波束空间解耦**：卫星接收阵列信号 $\mathbf{y}_{s} = \sum_{k=1}^{K} h_{k,s} (\sqrt{M}\mathbf{a}_k) x_{k,s} + \mathbf{z}_s \in \mathbb{C}^{M \times 1}$，通过离线左伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H \mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K \times M}$ 将 $256$ 维上行信号解耦为 $K = 10$ 路标量用户流 $\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}$。

---

## 二、上行相位-时间线性回归多普勒预测与信道补偿实验

对应脚本：[exp_doppler_comp.py](../leo_channel_tracking/doppler_aided/exp_doppler_comp.py)（CLI：`python -m leo_channel_tracking.run_project --stage doppler_comp --mode quick --device auto`）

### 2.1 算法串联流程（全上行、零先知多普勒）
1. **导频段 PB-MMSE**：基于 $S = 15$ 个上行含噪 Zadoff-Chu 导频观测，计算 $\hat{h}_{k,s}^{\text{MMSE}}$；
2. **粗 FFT 去旋 + 相位-时间线性回归（Phase-Time LS）**：消除大频偏相位卷绕跳周后，通过伪逆 $\mathbf{X}_S^\dagger \angle\hat{\mathbf{h}}_k$ 线性回归求解导频频偏估计 $\hat{\tilde{\nu}}_k$；
3. **上行全帧多普勒补偿（去旋）**：对整帧 90 个上行 OFDM 符号执行 $\tilde{y}_{k,s}^{\text{comp}} = \tilde{y}_{k,s} e^{-j 2\pi \hat{\tilde{\nu}}_k s T_{sd}}$，将高速旋转的上行信道压平为准静态慢变包络；
4. **残余域上行卡尔曼追踪与相位重构**：在去旋域以 $\mathbf{A}_{\text{comp}} = \mathbf{I}$、初值 $\hat{\alpha}_k$（协方差 $P_0 = \sigma_n^2/S$）及解析 CRLB 过程噪声 $Q_{\text{blk}}$ 运行 **LS-Comp. SB-Kalman ($B=1$)** 或 **LS-Comp. BB-Kalman ($B=2, 3, 5, \dots$)**，随后乘回 $e^{+j 2\pi \hat{\tilde{\nu}}_k s T_{sd}}$ 恢复全帧时变上行信道并复估全帧多普勒。

### 2.2 上行线性回归拟合、补偿前后信道波形与帧内 NMSE 演化

![Uplink Phase-Time Linear Regression and Channel Compensation](./figures/exp_doppler_comp_fig1_regression_and_channel.png)

- **图 (a) 导频相位-时间线性回归（SNR = 5 dB）**：在真实上行多普勒为 $-16.203\text{ kHz}$ 的链路下，仅用 $S=15$ 个含噪导频符号拟合出的线性回归频偏为 $-16.218\text{ kHz}$，误差仅 **$14.8\text{ Hz}$**（$< 0.09\%$）。
- **图 (b) 上行信道补偿前后实部对比**：补偿前（橙色虚线）每符号跳变约 $104^\circ$、在 $[-1,+1]$ 间剧烈振荡；线性回归补偿后（绿色实线）变为平缓的准静态包络，**LS-Comp. BB-Kalman ($B=3$)**（蓝色虚线）全程紧密追踪残余变化。
- **图 (c) 帧内逐符号 NMSE 演化（SNR = 5 dB，1,000 条上行链路平均）**：开环 **PB-MMSE + Phase-Time LS**（红色点划线）随符号序号 $s$ 不断发散，而 **LS-Comp. SB/BB-Kalman**（青色/绿色实线）在整个 90 符号上行帧内稳定保持在 **`0.0016–0.0025`**。

### 2.3 上行多普勒预测精度（MAE/RMSE vs. CRLB）与补偿前后 NMSE 统计

![Uplink Statistical Evaluation of Doppler Prediction and Channel Compensation](./figures/exp_doppler_comp_fig2_snr_metrics.png)

| SNR (dB) | Phase-Time LS MAE (Hz) | Phase-Time LS RMSE (Hz) | 理论导频 CRLB (Hz) | LS-Comp. SB MAE (Hz) | Soft-EM MAE (Hz) | Uncomp. SB ($B=1$) | Uncomp. BB ($B=2$) | PB-MMSE + LS | **LS-Comp. SB ($B=1$)** | **LS-Comp. BB ($B=3$)** | **LS-Comp. BB ($B=5$)** | DD-MMSE + Leg. | Soft-EM + Leg. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 116.2 | 147.7 | 134.6 | 112.2 | 107.2 | 0.5388 | 0.9032 | 0.3914 | 0.5094 | 0.5295 | 0.5289 | 0.3859 | **0.3739** |
| -2.5 | 85.9 | 106.8 | 100.9 | 69.2 | 70.0 | 0.3490 | 0.8165 | 0.2430 | 0.2243 | 0.2221 | 0.2287 | 0.2353 | **0.2116** |
| 0.0 | 59.0 | 74.2 | 75.7 | 27.8 | 34.6 | 0.2050 | 0.7453 | 0.1289 | 0.0584 | 0.0533 | **0.0526** | 0.1178 | 0.0879 |
| 2.5 | 46.5 | 58.8 | 56.7 | 9.7 | 16.6 | 0.1281 | 0.7131 | 0.0833 | 0.0122 | **0.0081** | 0.0092 | 0.0659 | 0.0372 |
| 5.0 | 33.6 | 42.4 | 42.6 | 4.3 | 4.8 | 0.0654 | 0.6848 | 0.0453 | 0.0021 | 0.0017 | **0.0016** | 0.0262 | 0.0048 |
| 7.5 | 24.6 | 31.1 | 31.9 | 2.7 | 2.4 | 0.0314 | 0.6731 | 0.0249 | 0.0010 | 0.0010 | 0.0010 | 0.0095 | **0.0006** |
| 10.0 | 19.9 | 25.3 | 23.9 | 2.0 | 1.6 | 0.0167 | 0.6626 | 0.0164 | 0.0006 | 0.0006 | 0.0006 | 0.0043 | **0.0002** |

---

## 三、上行多方法综合对比、块长权衡与随机多用户统计

### 3.1 上行数据辅助信道与多普勒估计基线（EM / DD-MMSE / PB-MMSE / CB / ESPRIT）

- **对数纵轴（原图保留）**：

![Uplink Data-Aided Channel and Doppler Estimation Overview](./figures/paper2_fig1_reproduction.png)

- **线性纵轴（新增对比图，数据完全相同）**：

![Uplink Data-Aided Channel and Doppler Estimation Linear Y-Axis View](./figures/paper2_fig1_reproduction_linear.png)

### 3.2 上行多普勒补偿 SB/BB-Kalman vs. 数据辅助方法与 16-QAM SER

- **对数纵轴（原图保留）**：

![Uplink Doppler-Compensated SB/BB-Kalman vs Data-Aided Estimators and 16-QAM SER](./figures/paper2_fig2_bb_kalman_and_ser.png)

- **线性纵轴（新增对比图，数据完全相同）**：

![Uplink Doppler-Compensated SB/BB-Kalman vs Data-Aided Estimators and 16-QAM SER Linear Y-Axis View](./figures/paper2_fig2_bb_kalman_and_ser_linear.png)

### 3.3 上行 BB-Kalman 块长 $B$ 权衡与 1,000 条随机 UT 链路 CDF 统计

![Uplink Block-Length Tradeoff](./figures/exp4_fig2_block_length_tradeoff.png)

![Uplink Random Multi-UT Statistics CDF](./figures/exp3_fig3_statistics.png)

- **最优块长区间（$B = 3\sim 5$）**：在 $S_d = 75$ 上行数据符号上，SNR = 5 dB 时 `B=5` 相比 `SB-Kalman (B=1)` 平均 NMSE 降低 **1.7×**（`0.0018` vs. `0.0031`）、16-QAM BER 降低 **2.2×**、p95 尾误差减半、速度提升 **1.74×**；$B \ge 25$ 后残余频偏老化导致性能退化，且 $B=75$ 因 $\mathcal{O}(B^3)$ 创新矩阵求逆耗时反升。
- **CDF 尾部抗相位滑移验证（SNR = 5 dB，1,000 条上行链路）**：`Soft-Decision EM + Legendre` 中位数最低（`0.0004`），但在约 1.7% 尾部链路上因导频开环外推漂移引发 $90^\circ$ 相位滑移，拉高均值至 `0.0085`、BER 至 `4.12e-3`；而 `LS-Comp. BB-Kalman (B=3, 5)` 闭环逐块修正相偏，均值与中位数几乎重合（`0.0017 / 0.0016`），BER 低 **18 倍**（`2.27e-4`）。

---

## 四、上行 mMIMO-OFDM 各方法计算复杂度对比表（$\mathcal{O}(\cdot)$ 表示）

**上行系统符号定义**：$M = 16 \times 16 = 256$ 卫星接收 UPA 天线数，$K = 10$ 同时接入单天线 UT 数，$S = 15$ Zadoff-Chu 导频符号数，$\acute{S} = 90$ 上行 OFDM 符号数（$S_d = \acute{S} - S = 75$ 数据符号），$B$ = 块卡尔曼块长，$N_\xi = 16$（16-QAM 星座点数），$I_{\mathrm{EM}} = 10$ EM 迭代次数，$N_{\mathrm{FFT}} = 2048$ 粗频偏 FFT 点数。卫星端离线波束解耦伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H \mathbf{A})^{-1}\mathbf{A}^H$ 按波束几何一次性离线计算，复杂度为 $\mathcal{O}(K^2 M + K^3)$。

| 方法论（Uplink 波束空间接收机） | 在线总时间复杂度（Big-$\mathcal{O}$） | 单用户基带复杂度（$\mathbf{A}^\dagger$ 解耦后） | 每用户更新 / 迭代次数 | 单用户状态存储 | 实测单帧耗时（CPU, 10 UT） |
|---|---|---|---|---|---:|
| **PB-MMSE + Phase-Time LS**（纯导频） | $\mathcal{O}\!\left(K\acute{S}M + K N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\mathcal{O}\!\left(\acute{S} + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次开环 | $\mathcal{O}(\acute{S})$ | 0.54–0.59 ms |
| **Uncomp. SB-Kalman ($B=1$)** | $\mathcal{O}\!\left(K\acute{S}(M + N_\xi)\right)$ | $\mathcal{O}(\acute{S} N_\xi)$ | $\acute{S} = 90$ 次更新 | $\mathcal{O}(1)$ | 1.45 ms |
| **LS-Comp. SB-Kalman ($B=1$)** | $\mathcal{O}\!\left(K\acute{S}M + K(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $S_d = 75$ 次更新 | $\mathcal{O}(1)$ | 2.42 ms |
| **LS-Comp. BB-Kalman ($B=3$)** | $\mathcal{O}\!\left(K\acute{S}M + K(S_d(N_\xi + B^2) + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d(N_\xi + B^2) + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\lceil S_d/B\rceil = 25$ 次更新 | $\mathcal{O}(B^2)$ | 1.70 ms |
| **LS-Comp. BB-Kalman ($B=5$)** | $\mathcal{O}\!\left(K\acute{S}M + K(S_d(N_\xi + B^2) + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S_d(N_\xi + B^2) + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\lceil S_d/B\rceil = 15$ 次更新 | $\mathcal{O}(B^2)$ | 1.45 ms |
| **DD-MMSE + Legendre** | $\mathcal{O}\!\left(K\acute{S}(K + M + N_\xi) + K N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | $\mathcal{O}\!\left(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次批处理 | $\mathcal{O}(\acute{S})$ | 0.76 ms |
| **Soft-Decision EM + Legendre** | $\mathcal{O}\!\left(K\acute{S}M + I_{\mathrm{EM}} K(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(I_{\mathrm{EM}}(\acute{S} N_\xi + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $I_{\mathrm{EM}} = 10$ 次迭代 | $\mathcal{O}(\acute{S} N_\xi)$ | 1.42 ms/次（共 14.23 ms） |
| **Correlation-Based (CB)**（仅多普勒） | $\mathcal{O}\!\left(K(S^2 + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}})\right)$ | $\mathcal{O}\!\left(S^2 + N_{\mathrm{FFT}}\log N_{\mathrm{FFT}}\right)$ | 1 次自相关 | $\mathcal{O}(S)$ | $< 0.2$ ms |
| **Subspace ESPRIT**（仅多普勒） | $\mathcal{O}(K S^3)$ | $\mathcal{O}(S^3)$ | 1 次特征分解 | $\mathcal{O}(S^2)$ | $\sim 0.6$ ms |
| **Perfect CSI**（MMSE 均衡下界） | $\mathcal{O}\!\left(K\acute{S}M + K S_d N_\xi\right)$ | $\mathcal{O}(S_d N_\xi)$ | 0 次追踪 | $\mathcal{O}(1)$ | $< 0.2$ ms |

---

## 五、上行核心机理总结

1. **多普勒补偿与卡尔曼的结合方式（[`kalman_beamspace_tracker`](../leo_channel_tracking/doppler_aided/estimators.py#L282-L353)）**：在上行波束空间解耦后，先在外部用导频线性回归频偏 $\hat{\tilde{\nu}}_k$ 对整帧做去旋补偿 $\tilde{y}_{k,s}^{\text{comp}} = \tilde{y}_{k,s} e^{-j 2\pi \hat{\tilde{\nu}}_k s T_{sd}}$，随后在准静态残余域以状态转移 $\mathbf{A}_{\text{comp}} = \mathbf{I}$ 执行 SB/BB-Kalman，最后乘回 $e^{+j 2\pi \hat{\tilde{\nu}}_k s T_{sd}}$ 重构时变信道。由于相位旋转是单位模酉变换（$\mathbf{A}\mathbf{P}\mathbf{A}^H = \mathbf{P}$），该结构与“写入状态转移矩阵 $\mathbf{A} = e^{j 2\pi \hat{\tilde{\nu}}_k T_{sd}}\mathbf{I}$ + 块内去旋/复旋”在数学上严格等价。
2. **三段 SNR 优势划分与 SOTA 定位**：
   - **极低 SNR（$-5\text{ dB}$）**：**Soft-Decision EM + Legendre** 凭借软后验概率抗误码传播占优（`0.3739` vs. `0.5094`）；
   - **中低 SNR（$0 \sim 5\text{ dB}$）**：**LS-Comp. BB-Kalman ($B=3, 5$)** 凭借闭环逐块修正残余相偏 + 块内 $B$ 倍相干降噪，彻底消除 EM 的尾部 $90^\circ$ 相位滑移，均值 NMSE、16-QAM SER 与多普勒 MAE 全面胜出，且速度比 10 轮 EM 快 **8–10 倍**，构成该工作区间的 **Pareto-Optimal 低复杂度非机器学习 SOTA**；
   - **高 SNR（$7.5 \sim 10\text{ dB}$）**：**Soft-Decision EM + Legendre** 借助非因果全帧 90 符号 2 阶 Legendre 平滑获得最低渐近 NMSE（`0.0002` vs. `0.0006`）。
