# LEO mMIMO 上行未补偿多普勒信道估计与逐符号卡尔曼 / EKF 实时追踪完整技术综述（中英双语版 / Bilingual Complete Review）

> **核心参考文献**：
> 1. **卡尔曼信道追踪方法**：Tong Yue, Aijun Liu, and Xiaohu Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* **IEEE Communications Letters**, vol. 27, no. 2, pp. 645–649, Feb. 2023.
> 2. **无预补偿多普勒数据辅助估计框架**：Abdollah Masoud Darya and Saeed Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* **IEEE Wireless Communications Letters**, vol. 15, pp. 3726–3730, 2026.
> 3. **统一仿真代码库**：[openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)、[doppler_compensation.py](../leo_channel_tracking/doppler_compensation.py)、[estimators.py](../leo_channel_tracking/doppler_aided/estimators.py)、[residual_doppler.py](../leo_channel_tracking/doppler_aided/residual_doppler.py)、[tracker.py](../leo_channel_tracking/kalman/tracker.py)、[exp_paper2.py](../leo_channel_tracking/doppler_aided/exp_paper2.py)（基于 OpenNTN 2.1.0 `3GPP TR 38.811 NTN-CDL-C` + Sionna 2，**全部跟踪器默认以逐符号方式运行**）。

---

## 一、研究动机（Motivation）：现有方法不足与逐符号闭环 Kalman / 幅相 EKF 的演进逻辑

### 1.1 物理痛点：未补偿大频偏下的剧烈信道老化（Channel Aging）
- 在低轨卫星大规模 MIMO（LEO mMIMO）上行通信中，当终端缺乏 GNSS 模块、遭遇导航干扰或实时星历不准时，收发端无法做多普勒预补偿。
- 卫星高速运动（$v_{\text{sat}} \approx 7.5\text{ km/s}$，$H = 600\text{ km}$，$f_c = 2\text{ GHz}$）产生高达数十 kHz 的多普勒频偏 $\nu_k^{\text{SAT}}$，导致每个 OFDM 符号（$T_{\text{sd}} = 17.84\,\mu\text{s}$）内信道相位剧烈旋转超 $100^\circ$，叠加地面终端移动（$0\sim 100\text{ km/h}$）与多径散射，使帧头导频测得的信道状态信息（CSI）在数据段迅速过期失效（**Channel Aging**）。

### 1.2 现有三类方法的局限性与演进脉络
1. **纯导频开环外推法（`PB-MMSE`，Darya & Abdallah 2026 阶段一）**：
   - 仅靠帧头 $S=15$ 个导频估计多普勒与平均复增益并开环外推后续 $75$ 个数据符号；导频测频残差（5 dB 下约 $33.6\text{ Hz}$）随时间线性放大 $5\sim 6$ 倍，且忽略数据段地面移动与多径起伏，帧尾严重发散。
2. **全帧缓存数据辅助批处理法（`DD-MMSE` 与 `Soft-EM`，Darya & Abdallah 2026 阶段二）**：
   - **非因果整帧等待与高时延**：必须等待并缓存完整帧全部 $\acute{S}=90$ 个 OFDM 符号后，才能拼合全帧向量执行多普勒重估、Legendre 投影及 $N_{\text{EM}}=10$ 轮串行 EM 迭代（无法边收边解调）；
   - **开环初始化脆弱性与尾部象限滑移**：第 1 轮迭代仍依赖导频开环外推整帧符号，在极少数高残余频偏链路上易发生 $\pm 90^\circ$ 象限滑移导致整帧突发误码。
3. **仅用开环判决符号驱动的卡尔曼法（`PB-Kalman`）**：
   - 若将导频估计的多普勒频偏写入状态转移矩阵 $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\text{sd}}}$，但测量更新仍使用导频 `PB-MMSE` 一次性外推判决出的 75 个数据符号 $\hat{x}^{\mathrm{PB}}$，则中后段因开环相位漂移产生的大量误判符号会直接污染卡尔曼新息，把帧尾信道拉偏（5 dB NMSE 停留在 `0.0324`）。

### 1.3 两步核心递进改进：从闭环 `DD-Kalman` 到四维幅相 `EKF`
1. **改进一：逐符号闭环信道更新与实时判决（`DD-Kalman`）**：
   - 先用前 $S=15$ 个导频初始化信道并预测第 $16$ 个符号（首个数据符号），当场完成该符号的 16-QAM 均衡与判决；随后立即将该判决符号代入卡尔曼测量更新步修正信道，并用更新后状态乘以 $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\text{sd}}}$ 预测第 $17$ 个符号，如此逐符号闭环递推至第 $90$ 个符号。
   - **物理收益与剩余隐患**：每符号残余相移仅约 $0.22^\circ$（远小于 16-QAM 星座边界），在 5 dB 下将 NMSE 从 `PB-Kalman` 的 `0.0324` 大幅压低至 `0.0021`；但由于线性状态转移矩阵 $A$ 中的频偏 $\hat{\nu}_k^{\mathrm{PB}}$ 在整帧保持固定，一步预测始终存在残余频偏滞后，在中低 SNR 下旦有某个符号判错便易引发后续连续**误差传播（Error Propagation）**。
2. **改进二：逐符号四维幅相扩展卡尔曼滤波（`EKF`）**：
   - 将去主多普勒后的复信道表示为四维实极坐标状态 $\mathbf{z}_s = [a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$（包络幅度、幅度变化率、残余相位、**残余角频率**），通过一阶泰勒雅可比矩阵线性化非线性复指数观测方程 $h(\mathbf{z}_s, x_s) = x_s a_s e^{j\theta_s}$。
   - 利用每个数据符号的切向相位新息在线校准残余多普勒角速度 $\delta\omega_s$，将 5 dB 全帧多普勒误差从导频初估的 `33.6 Hz` 实时压缩至 **`2.4 Hz`**，使数据段逐符号 NMSE 随符号推进单调下降，从根源上抑制了预测相位滞后与硬判决误差传播（5 dB 整帧 NMSE 降至 **`0.000945`**，甚至超越固定频偏的理想已知符号 `GA-Kalman`）。

### 1.4 按时间流逝（Time-Elapsed）的三种卫星端信号处理流程对比

一帧共 $\acute{S}=90$ 个 OFDM 符号，卫星每 $T_{\text{sd}} = 17.84\,\mu\text{s}$ 收到 1 个符号（第 15 个符号到达时刻为 $0.27\text{ ms}$，第 90 个符号收完时刻为 $1.61\text{ ms}$）：

```mermaid
flowchart LR
    subgraph S0["星上实时入口 (每符号 17.84 us)"]
        Rx["256 天线阵列接收 y_s"] --> PinV["左乘离线伪逆拆为 K=10 路单流"]
    end

    subgraph S1["阶段 1: 0 ~ 0.27 ms (符号 s = 1..15)"]
        PinV --> Pilot15["攒齐前 15 个已知导频: PB-MMSE + 直线回归测出粗频偏与初值"]
    end

    subgraph S2["阶段 2: 0.27 ~ 1.61 ms (数据符号 s = 16..90 逐符号到达)"]
        Pilot15 --> WaitA["流程 A (DD-MMSE): 存入 90 符号缓存池 + 导频开环初判 (0 精修输出)"]
        Pilot15 --> WaitB["流程 B (Soft-EM): 纯等待存入 90 符号缓存池 (未收齐无法启动, 0 输出)"]
        Pilot15 --> StreamC["流程 C (逐符号 DD-Kalman / EKF): 每来 1 个符号即一步预测 -> 当场输出判决 -> 测量更新信道与残余频偏"]
    end

    subgraph S3["阶段 3: 1.61 ms 之后 (第 90 个符号收完后)"]
        StreamC --> DoneC["帧收完时: 全部 75 个数据符号已逐符号因果交付完毕!"]
        WaitA --> PostA["帧后批处理: 拼齐 90 符号单次重测频 + 2 阶 Legendre 拟合后一次性输出"]
        WaitB --> PostB["帧后迭代 (~12 ms): 在 90 符号缓存上循环 10 轮 E/M 软迭代 + Legendre 后一次性输出"]
    end
```

---

## 二、上行 mMIMO-OFDM 系统建模与波束空间空域解耦

- **系统配置**（[openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)）：$K=10$ 个单天线终端并发向星载 $M = M_x M_y = 16\times 16 = 256$ 半波长均匀平面阵（UPA）发送上行 OFDM 信号（载频 $f_c = 2\text{ GHz}$，子载波间隔 $f_s = 60\text{ kHz}$，$T_{\text{sd}} = 17.84\,\mu\text{s}$）。单帧含 $\acute{S}=90$ 个连续 OFDM 符号：前 $S=15$ 个单位模长 Zadoff-Chu 导频符号 + 后 $S_d = 75$ 个 16-QAM 数据符号。
- **3GPP NTN-CDL-C 上行莱斯多径信道**（原生莱斯因子 $\kappa_k = 10\text{ dB}$）：
  $$h_k(t, f) = \sqrt{\beta_k}\exp\!\left\{j2\pi t \nu_k^{\text{SAT}}\right\}\left(h_k^{\text{LoS}}(t, f) + h_k^{\text{NLoS}}(t, f)\right)$$
- **星端窄张角与波束空间伪逆解耦**：
  第 $s$ 个符号接收矢量 $\mathbf{y}_s = \sum_{k=1}^{K} h_{k,s}(\sqrt{M}\mathbf{a}_k)x_{k,s} + \mathbf{z}_s \in \mathbb{C}^{M\times 1}$ 经离线左伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K\times M}$（满足 $\mathbf{A}^\dagger\mathbf{A} = \mathbf{I}_K$）投影后，精确解耦为 $K$ 路独立标量信道：
  $$\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}, \qquad \tilde{z}_{k,s} \sim \mathcal{CN}\!\left(0, \tilde{\sigma}_{n,k}^2\right)$$

---

## 三、阶段一：导频 `PB-MMSE`、相位线性回归多普勒估计与信道外推

利用帧头前 $S=15$ 个已知 Zadoff-Chu 导频符号（$s \in \{1,\dots,S\}$，代码见 [`stage1_pb_mmse`](../leo_channel_tracking/doppler_aided/estimators.py)）：
1. **导频段 PB-MMSE 信道初估**：$\hat{h}_{k,s}^{\text{MMSE}} = \frac{x_{k,s}^*}{|x_{k,s}|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,s}$；
2. **粗 FFT 防跳周 + 相位-时间最小二乘（Phase-Time LS）线性回归测频**：$\left[2\pi\hat{\tilde{\nu}}_k, \hat{\phi}_k\right]^T = \mathbf{X}_S^\dagger \angle\hat{\mathbf{h}}_k^{\text{MMSE}}$；
3. **导频去旋平均复增益与数据段开环外推（`PB-MMSE` 基线）**：
   $$\hat{\alpha}_k = \frac{1}{S}\sum_{s=1}^{S}\hat{h}_{k,s}^{\text{MMSE}}\exp\!\left\{-j2\pi s T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}, \qquad \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}} = \hat{\alpha}_k \exp\!\left\{j2\pi \acute{s} T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}.$$

---

## 四、全帧数据辅助批处理对比基线：`DD-MMSE` 与 `Soft-EM`

接收端缓存整帧 $\acute{S}=90$ 个符号后，以阶段一开环预测初始化：
- **`DD-MMSE`**（[`stage2_dd_mmse`](../leo_channel_tracking/doppler_aided/estimators.py)）：利用开环外推信道一次性硬判决 75 个数据符号，拼合全帧 90 个符号重估多普勒并执行秩 2 正交 Legendre 投影降噪；
- **`Soft-EM`**（[`stage2_em`](../leo_channel_tracking/doppler_aided/estimators.py)）：在整帧 90 符号缓存上循环 $N_{\text{EM}}=10$ 轮 E 步（16-QAM 全部 16 个星座点软后验概率）与 M 步（软概率加权信道更新 + 90 符号重测频 + 秩 2 Legendre 投影）。

---

## 五、逐符号在线信道跟踪体系：`PB-Kalman`、`DD-Kalman`、`GA-Kalman` 与四维幅相 `EKF`

### 5.1 含多普勒状态转移的三种逐符号线性卡尔曼滤波（[`kalman_beamspace_tracker`](../leo_channel_tracking/doppler_aided/estimators.py)）
令多普勒状态转移因子 $A_k = e^{j2\pi\hat{\tilde{\nu}}_k T_{\text{sd}}}$，在导频末端 $s=15$ 以 $\hat{h}_{k,15}^+ = A_k^{15}\hat{\alpha}_k$、$P_{k,15}^+ = \tilde{\sigma}_{n,k}^2 / S$ 初始化。对每个数据符号 $s = 16,\dots,90$：
1. **一步预测与因果符号判决**：
   $$\hat{h}_{k,s}^- = A_k\hat{h}_{k,s-1}^+, \qquad P_{k,s}^- = P_{k,s-1}^+ + Q_{k,s}, \qquad \hat{x}_{k,s} = \arg\min_{\xi\in\mathcal{X}_{16}}\left|\frac{(\hat{h}_{k,s}^-)^*\tilde{y}_{k,s}}{|\hat{h}_{k,s}^-|^2 + \tilde{\sigma}_{n,k}^2} - \xi\right|;$$
2. **标量卡尔曼测量更新**（`PB-Kalman` 取开环预判符号 $\tilde{x}_{k,s} = \hat{x}_{k,s}^{\mathrm{PB}}$；`DD-Kalman` 取当场在线判决 $\tilde{x}_{k,s} = \hat{x}_{k,s}$；理想基准 `GA-Kalman` 取真实符号 $\tilde{x}_{k,s} = x_{k,s}^{\mathrm{true}}$）：
   $$K_{k,s} = \frac{P_{k,s}^-\tilde{x}_{k,s}^*}{|\tilde{x}_{k,s}|^2 P_{k,s}^- + \tilde{\sigma}_{n,k}^2}, \qquad \hat{h}_{k,s}^+ = \hat{h}_{k,s}^- + K_{k,s}\left(\tilde{y}_{k,s} - \tilde{x}_{k,s}\hat{h}_{k,s}^-\right), \qquad P_{k,s}^+ = (1 - K_{k,s}\tilde{x}_{k,s})P_{k,s}^-.$$

### 5.2 逐符号四维幅相扩展卡尔曼滤波（`EKF`，[`amplitude_phase_ekf`](../leo_channel_tracking/doppler_aided/residual_doppler.py)）
对去主多普勒后的接收观测 $y_{k,s}^{\text{comp}} = \tilde{y}_{k,s}e^{-j2\pi\hat{\tilde{\nu}}_k s T_{\text{sd}}}$，构建四维实极坐标状态 $\mathbf{z}_{k,s} = [a_{k,s}, \dot{a}_{k,s}, \theta_{k,s}, \delta\omega_{k,s}]^T$（拆为两个 $2\times 1$ 独立协方差子块 $\mathbf{z}_{a,s}=[a_s,\dot{a}_s]^T$ 与 $\mathbf{z}_{\theta,s}=[\theta_s,\delta\omega_s]^T$），子块转移矩阵 $\mathbf{F}_{\text{sub}}(D_s) = \begin{bmatrix}1 & D_s \\ 0 & 1\end{bmatrix}$（$D_{16}=(S+1)/2=8$，此后 $s=17\dots 90$ 均为 $D_s=1$），在每个符号 $s = 16,\dots,90$ 执行标准 EKF 五方程：
1. **状态一步预测**：$\hat{\mathbf{z}}_{a,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\hat{\mathbf{z}}_{a,s-1|s-1}$，$\hat{\mathbf{z}}_{\theta,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\hat{\mathbf{z}}_{\theta,s-1|s-1}$，由预测复信道 $\hat{h}_{s|s-1}^{\text{comp}} = \hat{a}_{s|s-1}e^{j\hat{\theta}_{s|s-1}}$ 因果判决当前符号 $\hat{x}_s$；
2. **先验误差协方差预测**：$\mathbf{P}_{a,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\mathbf{P}_{a,s-1|s-1}\mathbf{F}_{\text{sub}}(D_s)^T + \mathbf{Q}_{a,s}$，$\mathbf{P}_{\theta,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\mathbf{P}_{\theta,s-1|s-1}\mathbf{F}_{\text{sub}}(D_s)^T + \mathbf{Q}_{\theta,s}$；
3. **观测线性化雅可比与卡尔曼增益**：令局部相位对齐观测 $u_s = y_s^{\text{comp}}e^{-j\hat{\theta}_{s|s-1}}/\hat{x}_s$，径向/切向雅可比行向量 $\mathbf{H}_a = [1, 0]$、$\mathbf{H}_\theta = [\hat{a}_{s|s-1}, 0]$，符号等效观测噪声方差 $R_{\text{sym},s} = \tilde{\sigma}_n^2 / |\hat{x}_s|^2$，则：
   $$\mathbf{K}_{a,s} = \frac{\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T}{\mathbf{H}_a\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T + R_{\text{sym},s}}, \qquad \mathbf{K}_{\theta,s} = \frac{\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T}{\mathbf{H}_\theta\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T + R_{\text{sym},s}};$$
4. **状态后验更新**：$\hat{\mathbf{z}}_{a,s|s} = \hat{\mathbf{z}}_{a,s|s-1} + \mathbf{K}_{a,s}(\mathrm{Re}\{u_s\} - \hat{a}_{s|s-1})$，$\hat{\mathbf{z}}_{\theta,s|s} = \hat{\mathbf{z}}_{\theta,s|s-1} + \mathbf{K}_{\theta,s}\,\mathrm{Im}\{u_s\}$；
5. **后验协方差更新与时变信道重构**：$\mathbf{P}_{a,s|s} = (\mathbf{I}_2 - \mathbf{K}_{a,s}\mathbf{H}_a)\mathbf{P}_{a,s|s-1}$，$\mathbf{P}_{\theta,s|s} = (\mathbf{I}_2 - \mathbf{K}_{\theta,s}\mathbf{H}_\theta)\mathbf{P}_{\theta,s|s-1}$，输出 $\hat{h}_s = \hat{a}_{s|s}e^{j(\hat{\theta}_{s|s} + 2\pi\hat{\tilde{\nu}} s T_{\text{sd}})}$。

![Uplink Phase-Time Linear Regression and Symbol-by-Symbol Tracking](./figures/exp_doppler_comp_fig1_regression_and_channel.png)

---

## 六、OpenNTN 统一上行逐符号仿真结论与性能-复杂度综合对比

基于 OpenNTN `NTN-CDL-C` 上行多用户信道（每个 SNR 点 $100\text{ 帧}\times 10\text{ UT} = 1,000$ 条独立链路）的核心对比结果如下：

![Uplink Symbol-by-Symbol Kalman & EKF vs Data-Aided Estimators and 16-QAM SER](./figures/paper2_fig2_kalman_and_ser.png)

![Uplink Symbol-by-Symbol Kalman & EKF vs Data-Aided Estimators and 16-QAM SER Linear Y-Axis View](./figures/paper2_fig2_kalman_and_ser_linear.png)

| SNR (dB) | `PB-MMSE` NMSE | `PB-Kalman` NMSE | `DD-MMSE` NMSE | `Soft-EM (10)` NMSE | `DD-Kalman` NMSE | `GA-Kalman` NMSE | **`EKF` NMSE** | `PB-Kalman` SER | `Soft-EM (10)` SER | `DD-Kalman` SER | **`EKF` SER** | `Perfect CSI` SER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **-5.0** | 0.3914 | 0.4545 | 0.3859 | **0.3739** | 0.5094 | 0.0263 | 0.4496 | `6.34e-1` | **`5.77e-1`** | `6.39e-1` | `5.97e-1` | `3.15e-1` |
| **-2.5** | 0.2430 | 0.2572 | 0.2353 | 0.2116 | 0.2243 | 0.0137 | **0.1664** | `4.88e-1` | `3.96e-1` | `4.30e-1` | **`3.35e-1`** | `1.53e-1` |
| **0.0** | 0.1289 | 0.1250 | 0.1178 | 0.0879 | 0.0584 | 0.0068 | **0.0264** | `2.98e-1` | `1.75e-1` | `1.67e-1` | **`9.16e-2`** | `4.68e-2` |
| **2.5** | 0.0833 | 0.0723 | 0.0659 | 0.0372 | 0.0122 | 0.0039 | **0.0041** | `1.80e-1` | `6.01e-2` | `3.16e-2` | **`1.12e-2`** | `6.90e-3` |
| **5.0** | 0.0453 | 0.0324 | 0.0262 | 0.0048 | 0.0021 | 0.0020 | **0.0009** | `9.14e-2` | `7.46e-3` | `1.43e-3` | **`5.07e-4`** | `3.39e-4` |
| **7.5** | 0.0249 | 0.0129 | 0.0095 | 0.0006 | 0.0010 | 0.0010 | **0.0005** | `3.68e-2` | `9.55e-4` | `1.80e-5` | **`6.57e-6`** | `3.41e-6` |
| **10.0** | 0.0164 | 0.0064 | 0.0043 | **0.0002** | 0.0006 | 0.0006 | 0.0003 | `1.99e-2` | **`6.56e-9`** | `3.51e-8` | `1.45e-8` | `4.45e-9` |

### 核心结论总结
1. **极低信噪比区间（$-5\text{ dB}$）**：`Soft-EM` 利用 16 点软后验概率缓解了高硬判决误码（NMSE `0.3739` vs. `EKF` `0.4496`）。
2. **核心实用工作区间（$-2.5 \sim 7.5\text{ dB}$）—— 逐符号四维幅相 `EKF` 全面占优**：
   - 从 `PB-Kalman` $\to$ `DD-Kalman` $\to$ `EKF` 呈现清晰的二级跃升：在 `5 dB` 下，逐符号闭环反馈使 `DD-Kalman` 相比 `PB-Kalman` 将 NMSE 降低 $15.2$ 倍（`0.0324` $\to$ `0.0021`）；在此基础上，`EKF` 在线跟踪残余频偏进一步将 NMSE 再降低 $2.25$ 倍至 **`0.000945`**（比 10 轮 `Soft-EM` 低 $5.1$ 倍，SER 低 $19.2$ 倍，且超越固定频偏的理想 `GA-Kalman`）。
3. **高信噪比区间（$10\text{ dB}$）与计算复杂度优势**：
   - `10 dB` 时 `EKF`、`DD-Kalman` 与 `Soft-EM` 全部实现零误码；`EKF` 端到端单帧总耗时仅 **`2.71 ms`**（比 10 轮 `Soft-EM` 的 `12.02 ms` 快 **$4.44$ 倍**），且支持零整帧缓存的逐符号因果流式解调。

---
---

# Complete Technical Review: Uplink Channel Estimation With Uncompensated Doppler and Real-Time Symbol-by-Symbol Kalman / EKF Tracking in LEO mMIMO Systems (English Version)

> **Key References**:
> 1. **Kalman Channel Tracking Methodology**: Tong Yue, Aijun Liu, and Xiaohu Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* **IEEE Communications Letters**, vol. 27, no. 2, pp. 645–649, Feb. 2023.
> 2. **Data-Aided Estimation Framework Under Uncompensated Doppler**: Abdollah Masoud Darya and Saeed Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* **IEEE Wireless Communications Letters**, vol. 15, pp. 3726–3730, 2026.
> 3. **Unified Simulation Codebase**: [openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py), [doppler_compensation.py](../leo_channel_tracking/doppler_compensation.py), [estimators.py](../leo_channel_tracking/doppler_aided/estimators.py), [residual_doppler.py](../leo_channel_tracking/doppler_aided/residual_doppler.py), [tracker.py](../leo_channel_tracking/kalman/tracker.py), and [exp_paper2.py](../leo_channel_tracking/doppler_aided/exp_paper2.py) (implemented on OpenNTN 2.1.0 `3GPP TR 38.811 NTN-CDL-C` + Sionna 2; **all trackers operate symbol-by-symbol by default**).

---

## 1. Motivation: Limitations of Existing Methods and Progression From Closed-Loop `DD-Kalman` to 4D `EKF`

### 1.1 Physical Bottleneck: Severe Channel Aging Under Uncompensated Doppler
- In low-Earth-orbit massive MIMO (LEO mMIMO) uplink communications, Doppler pre-compensation becomes infeasible when user terminals (UTs) lack GNSS receivers, suffer from GNSS interference, or operate under inaccurate real-time ephemeris.
- High-speed orbital motion ($v_{\text{sat}} \approx 7.5\text{ km/s}$, $H = 600\text{ km}$, $f_c = 2\text{ GHz}$) induces uncompensated satellite Doppler shifts $\nu_k^{\text{SAT}}$ of tens of kHz, rotating the channel phase by over $100^\circ$ within a single OFDM symbol ($T_{\text{sd}} = 17.84\,\mu\text{s}$). Combined with UT mobility ($0\text{–}100\text{ km/h}$) and multipath scattering, preamble-pilot CSI rapidly becomes obsolete across the data payload (**Channel Aging**).

### 1.2 Limitations of Three Baseline Families
1. **Pure Pilot-Based Open-Loop Extrapolation (`PB-MMSE`, Stage 1 of Darya & Abdallah 2026)**:
   - Estimates the Doppler shift and mean complex gain solely from $S=15$ preamble pilots and extrapolates open-loop across the subsequent $75$ data symbols. Residual pilot Doppler error ($\sim 33.6\text{ Hz}$ at 5 dB) is amplified $5\text{–}6\times$ toward the frame tail while envelope variations are ignored.
2. **Full-Frame Buffered Data-Aided Batch Estimators (`DD-MMSE` and `Soft-EM`, Stage 2 of Darya & Abdallah 2026)**:
   - **Non-Causal Full-Frame Buffering & High Latency**: Must buffer all $\acute{S}=90$ OFDM symbols before starting Doppler re-estimation, rank-2 Legendre projection, and $N_{\text{EM}}=10$ sequential EM iterations;
   - **Open-Loop Initialization Vulnerability**: Iteration 1 initializes from open-loop pilot extrapolation, occasionally suffering $\pm 90^\circ$ tail quadrant slips that cause burst frame errors.
3. **Open-Loop-Decision-Driven Symbol-by-Symbol Kalman (`PB-Kalman`)**:
   - Even when the pilot-estimated Doppler shift is embedded directly in the state transition matrix $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\text{sd}}}$, feeding open-loop `PB-MMSE` pre-detected symbols $\hat{x}^{\mathrm{PB}}$ into the Kalman measurement update injects frequent late-frame symbol errors into the innovation, pulling the end-of-frame channel estimate off track (5 dB NMSE `0.0324`).

### 1.3 Two-Stage Progression: Closed-Loop `DD-Kalman` and 4D Amplitude/Phase `EKF`
1. **Progression Step 1 — Symbol-by-Symbol Closed-Loop Channel Updating & Detection (`DD-Kalman`)**:
   - Uses the 15-pilot estimate to predict symbol $16$ (the first data symbol), detects symbol $16$ causally on the spot, feeds that decision into the Kalman measurement update, and predicts symbol $17$ via $A = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\text{sd}}}$, repeating symbol-by-symbol through symbol $90$.
   - **Gain & Remaining Bottleneck**: Because residual phase drift per symbol is only $\sim 0.22^\circ$, `DD-Kalman` slashes 5 dB NMSE from `0.0324` (`PB-Kalman`) down to `0.0021`. However, holding $\hat{\nu}_k^{\mathrm{PB}}$ fixed inside $A$ leaves a systematic per-step phase lag proportional to the pilot frequency error, making the closed loop susceptible to cascading **decision-feedback error propagation** at low-to-moderate SNRs.
2. **Progression Step 2 — Symbol-by-Symbol 4D Amplitude/Phase Extended Kalman Filter (`EKF`)**:
   - Represents the de-rotated complex channel via a 4D real polar state $\mathbf{z}_s = [a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$ (envelope amplitude, amplitude slope, residual phase, and **residual Doppler angular rate**) and linearizes the nonlinear complex-exponential observation $h(\mathbf{z}_s, x_s) = x_s a_s e^{j\theta_s}$ via its first-order Jacobian.
   - By continuously updating $\delta\omega_s$ from tangential phase innovations at each data symbol, `EKF` reduces 5 dB Doppler MAE from `33.6 Hz` down to **`2.4 Hz`**, driving per-symbol NMSE monotonically downward across the frame (`5 dB` full-frame NMSE **`0.000945`**, outperforming even the fixed-Doppler known-symbol `GA-Kalman` benchmark).

### 1.4 Time-Elapsed Chronological Flowchart of the Three Satellite Receiver Pipelines

```mermaid
flowchart LR
    subgraph E0["Satellite Front-End (Every 17.84 us)"]
        RxE["256-UPA Array Rx Vector y_s"] --> PinVE["Left Pseudo-Inverse Decoupling Into K=10 Streams"]
    end

    subgraph E1["Phase 1: 0 to 0.27 ms (Symbols s = 1..15)"]
        PinVE --> Pilot15E["Collect 15 Known Pilots: PB-MMSE + Phase-Time LS Coarse Doppler & Init Gain"]
    end

    subgraph E2["Phase 2: 0.27 to 1.61 ms (Data Symbols s = 16..90 Arriving One by One)"]
        Pilot15E --> WaitAE["Flow A (DD-MMSE): Buffer Into 90-Symbol Pool + Open-Loop Pre-Detect (0 Refined Output)"]
        Pilot15E --> WaitBE["Flow B (Soft-EM): Pure Buffering Into 90-Symbol Pool (Cannot Start Until s=90, 0 Output)"]
        Pilot15E --> StreamCE["Flow C (Symbol-by-Symbol DD-Kalman / EKF): Every Symbol -> 1-Step Prior -> Output Decision -> Update CSI & Residual Doppler"]
    end

    subgraph E3["Phase 3: After 1.61 ms (Post-Frame Processing)"]
        StreamCE --> DoneCE["At Frame End: All 75 Data Symbols Already Causally Delivered Symbol-by-Symbol!"]
        WaitAE --> PostAE["Post-Frame Batch: Concatenate 90 Symbols -> 1-Pass Doppler & Rank-2 Legendre -> Output"]
        WaitBE --> PostBE["Post-Frame Iterative (~12 ms): Loop 10 Soft E/M Iterations + Rank-2 Legendre on Buffer -> Output"]
    end
```

---

## 2. Uplink mMIMO-OFDM System Model and Beamspace Spatial Decoupling

- **System Configuration** ([openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)): $K=10$ single-antenna UTs concurrently transmit uplink OFDM signals ($f_c = 2\text{ GHz}$, subcarrier spacing $f_s = 60\text{ kHz}$, $T_{\text{sd}} = 17.84\,\mu\text{s}$) to a LEO satellite equipped with an $M = 16\times 16 = 256$ UPA. Each uplink frame comprises $\acute{S}=90$ contiguous OFDM symbols ($S=15$ Zadoff-Chu pilots + $S_d = 75$ 16-QAM data symbols).
- **3GPP NTN-CDL-C Uplink Rician Multipath Channel** ($\kappa_k = 10\text{ dB}$):
  $$h_k(t, f) = \sqrt{\beta_k}\exp\!\left\{j2\pi t \nu_k^{\text{SAT}}\right\}\left(h_k^{\text{LoS}}(t, f) + h_k^{\text{NLoS}}(t, f)\right)$$
- **Beamspace Pseudo-Inverse Decoupling**:
  Projecting the received $M\times 1$ array vector $\mathbf{y}_s = \sum_{k=1}^{K} h_{k,s}(\sqrt{M}\mathbf{a}_k)x_{k,s} + \mathbf{z}_s$ via the offline left pseudo-inverse $\mathbf{A}^\dagger = (\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K\times M}$ ($\mathbf{A}^\dagger\mathbf{A} = \mathbf{I}_K$) decouples the mMIMO observation into $K$ independent scalar channels $\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}$ with $\tilde{z}_{k,s} \sim \mathcal{CN}(0, \tilde{\sigma}_{n,k}^2)$.

---

## 3. Stage 1: Pilot-Based MMSE (`PB-MMSE`), Phase-Time LS Doppler Estimation, and Channel Extrapolation

Using the first $S=15$ known Zadoff-Chu pilots ($s \in \{1,\dots,S\}$, [`stage1_pb_mmse`](../leo_channel_tracking/doppler_aided/estimators.py)):
1. **Pilot PB-MMSE Estimation**: $\hat{h}_{k,s}^{\text{MMSE}} = \frac{x_{k,s}^*}{|x_{k,s}|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,s}$;
2. **Coarse FFT + Phase-Time LS Doppler Regression**: $\left[2\pi\hat{\tilde{\nu}}_k, \hat{\phi}_k\right]^T = \mathbf{X}_S^\dagger \angle\hat{\mathbf{h}}_k^{\text{MMSE}}$;
3. **De-Rotated Mean Gain & Open-Loop Extrapolation (`PB-MMSE` baseline)**:
   $$\hat{\alpha}_k = \frac{1}{S}\sum_{s=1}^{S}\hat{h}_{k,s}^{\text{MMSE}}\exp\!\left\{-j2\pi s T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}, \qquad \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}} = \hat{\alpha}_k \exp\!\left\{j2\pi \acute{s} T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}.$$

---

## 4. Full-Frame Data-Aided Batch Baselines: `DD-MMSE` and `Soft-EM`

After buffering all $\acute{S}=90$ symbols of the frame and initializing with the Stage-1 prediction:
- **`DD-MMSE`** ([`stage2_dd_mmse`](../leo_channel_tracking/doppler_aided/estimators.py)): Performs a single hard-decision pass over the 75 data symbols from the open-loop pilot prediction, re-estimates Doppler over the concatenated 90-symbol vector, and applies rank-2 orthonormal Legendre projection;
- **`Soft-EM`** ([`stage2_em`](../leo_channel_tracking/doppler_aided/estimators.py)): Iterates $N_{\text{EM}}=10$ soft-decision E-steps (16-point constellation posteriors) and M-steps (soft-weighted CSI update + 90-symbol Doppler refinement + rank-2 Legendre projection).

---

## 5. Symbol-by-Symbol Online Tracking Framework: `PB-Kalman`, `DD-Kalman`, `GA-Kalman`, and 4D `EKF`

### 5.1 Three Doppler-Transition Symbol-by-Symbol Linear Kalman Modes ([`kalman_beamspace_tracker`](../leo_channel_tracking/doppler_aided/estimators.py))
With $A_k = e^{j2\pi\hat{\tilde{\nu}}_k T_{\text{sd}}}$, initialized at symbol $s=15$ by $\hat{h}_{k,15}^+ = A_k^{15}\hat{\alpha}_k$ and $P_{k,15}^+ = \tilde{\sigma}_{n,k}^2 / S$, each data symbol $s = 16,\dots,90$ executes:
1. **One-Step Prediction and Causal Hard Detection**:
   $$\hat{h}_{k,s}^- = A_k\hat{h}_{k,s-1}^+, \qquad P_{k,s}^- = P_{k,s-1}^+ + Q_{k,s}, \qquad \hat{x}_{k,s} = \arg\min_{\xi\in\mathcal{X}_{16}}\left|\frac{(\hat{h}_{k,s}^-)^*\tilde{y}_{k,s}}{|\hat{h}_{k,s}^-|^2 + \tilde{\sigma}_{n,k}^2} - \xi\right|;$$
2. **Scalar Kalman Measurement Update** (`PB-Kalman` feeds $\tilde{x}_{k,s} = \hat{x}_{k,s}^{\mathrm{PB}}$; `DD-Kalman` feeds $\tilde{x}_{k,s} = \hat{x}_{k,s}$; ideal benchmark `GA-Kalman` feeds $\tilde{x}_{k,s} = x_{k,s}^{\mathrm{true}}$):
   $$K_{k,s} = \frac{P_{k,s}^-\tilde{x}_{k,s}^*}{|\tilde{x}_{k,s}|^2 P_{k,s}^- + \tilde{\sigma}_{n,k}^2}, \qquad \hat{h}_{k,s}^+ = \hat{h}_{k,s}^- + K_{k,s}\left(\tilde{y}_{k,s} - \tilde{x}_{k,s}\hat{h}_{k,s}^-\right), \qquad P_{k,s}^+ = (1 - K_{k,s}\tilde{x}_{k,s})P_{k,s}^-.$$

### 5.2 Symbol-by-Symbol 4D Amplitude/Phase Extended Kalman Filter (`EKF`, [`amplitude_phase_ekf`](../leo_channel_tracking/doppler_aided/residual_doppler.py))
On de-rotated observations $y_{k,s}^{\text{comp}} = \tilde{y}_{k,s}e^{-j2\pi\hat{\tilde{\nu}}_k s T_{\text{sd}}}$, the 4D real polar state $\mathbf{z}_{k,s} = [a_{k,s}, \dot{a}_{k,s}, \theta_{k,s}, \delta\omega_{k,s}]^T$ is factored into two $2\times 1$ blocks $\mathbf{z}_{a,s}=[a_s,\dot{a}_s]^T$ and $\mathbf{z}_{\theta,s}=[\theta_s,\delta\omega_s]^T$ with transition $\mathbf{F}_{\text{sub}}(D_s) = \begin{bmatrix}1 & D_s \\ 0 & 1\end{bmatrix}$ ($D_{16}=(S+1)/2=8$, $D_s=1$ for $s=17\dots 90$), executing the five EKF equations at each symbol $s = 16,\dots,90$:
1. **State Prediction**: $\hat{\mathbf{z}}_{a,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\hat{\mathbf{z}}_{a,s-1|s-1}$, $\hat{\mathbf{z}}_{\theta,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\hat{\mathbf{z}}_{\theta,s-1|s-1}$, detecting $\hat{x}_s$ causally from $\hat{h}_{s|s-1}^{\text{comp}} = \hat{a}_{s|s-1}e^{j\hat{\theta}_{s|s-1}}$;
2. **Prior Covariance Prediction**: $\mathbf{P}_{a,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\mathbf{P}_{a,s-1|s-1}\mathbf{F}_{\text{sub}}(D_s)^T + \mathbf{Q}_{a,s}$, $\mathbf{P}_{\theta,s|s-1} = \mathbf{F}_{\text{sub}}(D_s)\mathbf{P}_{\theta,s-1|s-1}\mathbf{F}_{\text{sub}}(D_s)^T + \mathbf{Q}_{\theta,s}$;
3. **Jacobian Linearization & Kalman Gain**: With phase-aligned pseudo-measurement $u_s = y_s^{\text{comp}}e^{-j\hat{\theta}_{s|s-1}}/\hat{x}_s$, radial/tangential Jacobians $\mathbf{H}_a = [1, 0]$ and $\mathbf{H}_\theta = [\hat{a}_{s|s-1}, 0]$, and $R_{\text{sym},s} = \tilde{\sigma}_n^2 / |\hat{x}_s|^2$:
   $$\mathbf{K}_{a,s} = \frac{\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T}{\mathbf{H}_a\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T + R_{\text{sym},s}}, \qquad \mathbf{K}_{\theta,s} = \frac{\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T}{\mathbf{H}_\theta\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T + R_{\text{sym},s}};$$
4. **Posterior State Update**: $\hat{\mathbf{z}}_{a,s|s} = \hat{\mathbf{z}}_{a,s|s-1} + \mathbf{K}_{a,s}(\mathrm{Re}\{u_s\} - \hat{a}_{s|s-1})$, $\hat{\mathbf{z}}_{\theta,s|s} = \hat{\mathbf{z}}_{\theta,s|s-1} + \mathbf{K}_{\theta,s}\,\mathrm{Im}\{u_s\}$;
5. **Posterior Covariance Update & Phase Reconstruction**: $\mathbf{P}_{a,s|s} = (\mathbf{I}_2 - \mathbf{K}_{a,s}\mathbf{H}_a)\mathbf{P}_{a,s|s-1}$, $\mathbf{P}_{\theta,s|s} = (\mathbf{I}_2 - \mathbf{K}_{\theta,s}\mathbf{H}_\theta)\mathbf{P}_{\theta,s|s-1}$, outputting $\hat{h}_s = \hat{a}_{s|s}e^{j(\hat{\theta}_{s|s} + 2\pi\hat{\tilde{\nu}} s T_{\text{sd}})}$.

---

## 6. Unified OpenNTN Uplink Symbol-by-Symbol Simulation Results and Performance-Complexity Trade-Off

Evaluated over the OpenNTN `NTN-CDL-C` multi-user uplink channel ($100\text{ frames}\times 10\text{ UTs} = 1,000$ independent Monte Carlo links per SNR point):

| SNR (dB) | `PB-MMSE` NMSE | `PB-Kalman` NMSE | `DD-MMSE` NMSE | `Soft-EM (10)` NMSE | `DD-Kalman` NMSE | `GA-Kalman` NMSE | **`EKF` NMSE** | `PB-Kalman` SER | `Soft-EM (10)` SER | `DD-Kalman` SER | **`EKF` SER** | `Perfect CSI` SER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **-5.0** | 0.3914 | 0.4545 | 0.3859 | **0.3739** | 0.5094 | 0.0263 | 0.4496 | `6.34e-1` | **`5.77e-1`** | `6.39e-1` | `5.97e-1` | `3.15e-1` |
| **-2.5** | 0.2430 | 0.2572 | 0.2353 | 0.2116 | 0.2243 | 0.0137 | **0.1664** | `4.88e-1` | `3.96e-1` | `4.30e-1` | **`3.35e-1`** | `1.53e-1` |
| **0.0** | 0.1289 | 0.1250 | 0.1178 | 0.0879 | 0.0584 | 0.0068 | **0.0264** | `2.98e-1` | `1.75e-1` | `1.67e-1` | **`9.16e-2`** | `4.68e-2` |
| **2.5** | 0.0833 | 0.0723 | 0.0659 | 0.0372 | 0.0122 | 0.0039 | **0.0041** | `1.80e-1` | `6.01e-2` | `3.16e-2` | **`1.12e-2`** | `6.90e-3` |
| **5.0** | 0.0453 | 0.0324 | 0.0262 | 0.0048 | 0.0021 | 0.0020 | **0.0009** | `9.14e-2` | `7.46e-3` | `1.43e-3` | **`5.07e-4`** | `3.39e-4` |
| **7.5** | 0.0249 | 0.0129 | 0.0095 | 0.0006 | 0.0010 | 0.0010 | **0.0005** | `3.68e-2` | `9.55e-4` | `1.80e-5` | **`6.57e-6`** | `3.41e-6` |
| **10.0** | 0.0164 | 0.0064 | 0.0043 | **0.0002** | 0.0006 | 0.0006 | 0.0003 | `1.99e-2` | **`6.56e-9`** | `3.51e-8` | `1.45e-8` | `4.45e-9` |

### Key Takeaways
1. **Very Low SNR Regime ($-5\text{ dB}$)**: `Soft-EM` leverages 16-point soft posteriors to mitigate high hard-decision SER (`0.3739` vs. `EKF` `0.4496`).
2. **Practical Operating Regime ($-2.5 \text{ to } 7.5\text{ dB}$) — Clear Two-Step Advantage of Symbol-by-Symbol `EKF`**:
   - At `5 dB`, replacing open-loop symbol feedback (`PB-Kalman`, NMSE `0.0324`) with causal online symbol feedback (`DD-Kalman`, NMSE `0.0021`) yields a $15.2\times$ error reduction; adding 4D amplitude/phase & residual-Doppler tracking (`EKF`, NMSE **`0.000945`**) cuts NMSE by an additional $2.25\times$ ($5.1\times$ lower NMSE and $19.2\times$ lower SER than 10-iteration `Soft-EM`, while outperforming fixed-Doppler `GA-Kalman`).
3. **High SNR Regime ($10\text{ dB}$) & Streaming Latency**:
   - At `10 dB`, `EKF`, `DD-Kalman`, and `Soft-EM` all achieve zero observed symbol errors; `EKF` completes end-to-end 10-UT frame processing in **`2.71 ms`** (**$4.44\times$ faster** than 10-iteration `Soft-EM` at `12.02 ms`) while delivering causal symbol-by-symbol output without full-frame buffering.
