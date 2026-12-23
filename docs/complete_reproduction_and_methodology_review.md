# LEO mMIMO 上行未补偿多普勒信道估计与块级卡尔曼实时追踪完整技术综述（中英双语版 / Bilingual Complete Review）

> **核心参考文献**：
> 1. **块级卡尔曼追踪方法**：Tong Yue, Aijun Liu, and Xiaohu Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* **IEEE Communications Letters**, vol. 27, no. 2, pp. 645–649, Feb. 2023.
> 2. **无预补偿多普勒数据辅助估计框架**：Abdollah Masoud Darya and Saeed Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* **IEEE Wireless Communications Letters**, vol. 15, pp. 3726–3730, 2026.
> 3. **统一仿真代码库**：[openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)、[doppler_compensation.py](../leo_channel_tracking/doppler_compensation.py)、[estimators.py](../leo_channel_tracking/doppler_aided/estimators.py)、[tracker.py](../leo_channel_tracking/kalman/tracker.py)、[exp_paper2.py](../leo_channel_tracking/doppler_aided/exp_paper2.py)（基于 OpenNTN 2.1.0 `3GPP TR 38.811 NTN-CDL-C` + Sionna 2）。

---

## 一、研究动机（Motivation）：现有方法不足与引入马尔可夫卡尔曼追踪的核心依据

### 1.1 物理痛点：未补偿大频偏下的剧烈信道老化（Channel Aging）
- 在低轨卫星大规模 MIMO（LEO mMIMO）上行通信中，当终端缺乏 GNSS 模块、遭遇导航干扰或实时星历不准时，收发端无法做多普勒预补偿。
- 卫星高速运动（$v_{\text{sat}} \approx 7.5\text{ km/s}$，$H = 600\text{ km}$，$f_c = 2\text{ GHz}$）产生高达数十 kHz 的多普勒频偏 $\nu_k^{\text{SAT}}$，导致每个 OFDM 符号（$T_{\text{sd}} = 17.84\,\mu\text{s}$）内信道相位剧烈旋转超 $100^\circ$，叠加地面终端移动（$0\sim 100\text{ km/h}$）与多径散射，使帧头导频测得的信道状态信息（CSI）在数据段迅速过期失效（即 **Channel Aging**）。

### 1.2 现有三类代表性方法的局限性
1. **纯导频开环外推法（`PB-MMSE + Phase-Time LS`，Darya & Abdallah 2026 阶段一）**：
   - 仅靠帧头 $S=15$ 个导频估计多普勒与平均复增益并开环外推后续 $75$ 个数据符号；导频测频残差随时间线性放大 $5\sim 6$ 倍，且完全忽略数据段地面移动与多径干涉引起的包络慢变，帧尾严重发散。
2. **全帧缓存数据辅助批处理法（`DD-MMSE + Legendre` 与 `Soft-Decision EM + Legendre`，Darya & Abdallah 2026 阶段二）**：
   - **非因果整帧等待与高时延**：必须等待并缓存完整帧全部 $\acute{S}=90$ 个 OFDM 符号后，才能拼合全帧向量执行多普勒重估、Legendre 矩阵投影及 $N_{\text{EM}}=10$ 轮串行 EM 迭代（无法边收边解调，单帧 10 轮 EM 耗时达 $14.4\text{ ms}$）；
   - **开环初始化脆弱性与尾部象限滑移**：第 1 轮迭代仍依赖导频开环预测整帧符号，在中低信噪比（$0\sim 5\text{ dB}$）下帧尾初值相位一旦漂移越过 $\pm 45^\circ$（16-QAM 象限边界），会导致 `DD-MMSE` 大面积硬判决错误、或使 `EM` 陷入 $90^\circ$ 相位滑移的错误局部极值；
   - **全局低阶基函数刚性约束**：假定整帧去旋包络严格落在 2 阶 Legendre 直线子空间内，当帧长增加或多径起伏增强时易出现欠拟合误差平底。
3. **传统卡尔曼信道追踪法（`SB/BB-Kalman`，Yue et al. 2023）**：
   - 原算法默认卫星主多普勒已由星历先验精确补偿；一旦面对未补偿的数十 kHz 大频偏，无频偏先验的 `SB-Kalman (B=1)` 预测步严重滞后，而 `BB-Kalman (B >= 2)` 更会因块内相邻符号相位相差 $>100^\circ$、违背块内准静态前提而相消崩溃（实测 NMSE 停滞在 $0.66\sim 0.98$）。

### 1.3 为什么要融合“导频多普勒补偿”与“块级卡尔曼（BB-Kalman）”？（三大理论与工程动机）
1. **利用一阶马尔可夫链显式刻画信道时间相关性（Temporal Correlation）**：
   - 未来时刻的信道与当前信道存在强物理关联：① 主相位在单帧（$1.61\text{ ms}$）内按恒定角速度确定性递推 $\mathfrak{h}_{k,s+1} \approx \mathfrak{h}_{k,s} e^{j2\pi T_{\text{sd}}\tilde{\nu}_k}$；② 剥离卫星主多普勒后，地面移动（最大残余多普勒 $f_{d,\max}^{\text{UT}} \approx 185.2\text{ Hz}$）引起的慢变包络在相邻符号上的归一化时间自相关系数高达：
     $$\rho(T_{\text{sd}}) = J_0\!\left(2\pi f_{d,\max}^{\text{UT}} T_{\text{sd}}\right) = J_0(0.0208) \approx \mathbf{0.9999}$$
   - 状态空间**一阶高斯-马尔可夫链（Gauss-Markov Chain）**天然契合这一物理演化特性：卡尔曼递推将过去所有观测的历史统计信息无损浓缩在当前后验状态与误差协方差 $(\hat{h}_{m-1}, P_{m-1})$ 中，把预测跨度（CSI 保鲜年龄）永久锁死在 $\le B$ 个符号内，彻底根除长期外推漂移。
2. **因果流式处理，无需积攒整帧符号**：
   - 仅需收完前 $S=15$ 个导频符号完成粗频偏估计与初值标定，从第 $16$ 个数据符号起即可每收满 $B$ 个符号（如 $B=3$，仅 $53.5\,\mu\text{s}$）当场输出解调符号并更新信道，状态存储仅 $\mathcal{O}(1)$，支持任意长数据帧持续跟踪。
3. **导频去旋重塑“块内准静态” + 块级联合观测降复杂度抗误码传播**：
   - 前端导频去旋剥离了 $>99\%$ 的快变卫星多普勒，使残余复包络在 $B=3\sim 5$ 个符号内重新满足局部准静态；将每帧滤波更新次数从 $75$ 次压缩至 $\lceil 75/B\rceil$ 次（耗时降至 $1.00\text{ ms}$），同时利用块内 $B$ 个符号联合新息平均有效抑制了单符号硬判决误差传播。

### 1.4 按时间流逝（Time-Elapsed）的三种卫星端信号处理流程图解

一帧共 $\acute{S}=90$ 个 OFDM 符号，卫星每 $T_{\text{sd}} = 17.84\,\mu\text{s}$ 收到 1 个符号（第 15 个符号到达时刻为 $0.27\text{ ms}$，第 90 个符号收完时刻为 $1.61\text{ ms}$）：

```mermaid
flowchart LR
    subgraph S0["星上实时入口 (每符号 17.84 us)"]
        Rx["256 天线阵列接收 y_s"] --> PinV["左乘离线伪逆拆为 K=10 路单流"]
    end

    subgraph S1["阶段 1: 0 ~ 0.27 ms (符号 s = 1..15)"]
        PinV --> Pilot15["攒齐前 15 个已知导频: PB-MMSE + 直线回归测出粗频偏与初值"]
    end

    subgraph S2["阶段 2: 0.27 ~ 1.61 ms (数据符号 s = 16..90 陆续到达)"]
        Pilot15 --> WaitA["流程 A (DD-MMSE): 存入 90 符号缓存池 + 导频开环初判 (0 精修输出)"]
        Pilot15 --> WaitB["流程 B (Soft-EM): 纯等待存入 90 符号缓存池 (未收齐无法启动, 0 输出)"]
        Pilot15 --> StreamC["流程 C (BB-Kalman): 每来 B=3 符号即去旋 -> 当场输出 3 符号 -> 新息闭环校准状态"]
    end

    subgraph S3["阶段 3: 1.61 ms 之后 (第 90 个符号收完后)"]
        StreamC --> DoneC["1.61 ms 帧结束瞬间: 全部 75 个数据符号已实时交付完毕!"]
        WaitA --> PostA["1.61 ~ 2.69 ms (+1.08 ms): 拼齐 90 符号单次重测频 + 2 阶 Legendre 拟合后一次性输出"]
        WaitB --> PostB["1.61 ~ 16.05 ms (+14.4 ms): 在 90 符号缓存上循环 10 轮 E/M 软迭代 + Legendre 后一次性输出"]
    end
```

| 真实时间流逝节点 | 到达符号进度 | 流程 A：`DD-MMSE + Legendre` | 流程 B：`Soft-EM + Legendre` | 流程 C：`LS-Comp. BB-Kalman (B=3)` |
| :--- | :--- | :--- | :--- | :--- |
| **$0 \sim 0.27\text{ ms}$** | 导频 $s = 1\dots 15$ | 攒齐 15 导频，算出粗多普勒 $\hat{\tilde{\nu}}_k$ 与平均增益 $\hat{\alpha}_k$ | 同左（共用阶段一导频前端） | 同左，并将去旋域初值设为 $\hat{h}_0 = \hat{\alpha}_k$ |
| **$0.27 \sim 1.61\text{ ms}$** | 数据 $s = 16\dots 90$ 飞抵中 | **整帧积攒等待**：边缓存边用导频开环盲猜初判（帧尾老化，**0 精修输出**） | **纯整帧缓存干等**：收满第 90 符号前无法启动第 1 轮迭代（**0 输出**） | **流式边收边出**：每 $0.054\text{ ms}$（$B=3$ 符号）实时去旋、解调交付并闭环更新（接力 25 块） |
| **$1.61\text{ ms}$ 瞬间** | 第 $90$ 个符号刚收完 | 刚开始拼合 90 符号做批处理（已输出 `0/75`） | 刚开始进入第 1 轮 EM 迭代（已输出 `0/75`） | **✅ `75/75` 数据符号已全部实时输出完毕！** |
| **$1.61 \sim 16.05\text{ ms}$** | 帧结束后的离线计算期 | 算 1 遍全帧测频 + Legendre 斜线，**`2.69 ms`** 吐出 75 符号 | 原地串行循环 10 轮软概率 + Legendre，**`16.05 ms`** 才吐出 75 符号 | 早已空闲，无缝处理下一帧（零帧尾积压延迟） |

---

## 二、上行 mMIMO-OFDM 系统建模与波束空间空域解耦

- **系统配置**（[openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)）：$K=10$ 个单天线终端并发向星载 $M = M_x M_y = 16\times 16 = 256$ 半波长均匀平面阵（UPA）发送上行 OFDM 信号（载频 $f_c = 2\text{ GHz}$，子载波间隔 $f_s = 60\text{ kHz}$，$T_{\text{sd}} = 17.84\,\mu\text{s}$）。单帧含 $\acute{S}=90$ 个连续 OFDM 符号：前 $S=15$ 个单位模长 Zadoff-Chu 导频符号 + 后 $S_d = 75$ 个 16-QAM 数据符号。
- **3GPP NTN-CDL-C 上行莱斯多径信道**（原生莱斯因子 $\kappa_k = 10\text{ dB}$）：
  $$h_k(t, f) = \sqrt{\beta_k}\exp\!\left\{j2\pi t \nu_k^{\text{SAT}}\right\}\left(h_k^{\text{LoS}}(t, f) + h_k^{\text{NLoS}}(t, f)\right)$$
  $$\begin{aligned}
  h_k^{\text{LoS}}(t, f) &= \sqrt{\frac{\kappa_k}{\kappa_k + 1}}\exp\!\left\{j2\pi\left(t\nu_k^{\text{UT-LoS}} - f\tau_k^{\text{LoS}}\right)\right\} \\
  h_k^{\text{NLoS}}(t, f) &= \sqrt{\frac{1}{\kappa_k + 1}}\sum_{p=1}^{P_k} g_{k,p}\exp\!\left\{j2\pi\left(t\nu_{k,p}^{\text{UT-NLoS}} - f\tau_{k,p}^{\text{NLoS}}\right)\right\}
  \end{aligned}$$
- **星端窄张角与波束空间伪逆解耦**：
  - 地面散射环相对于 $600\text{ km}$ 轨道高度的空间张角近似为 $0^\circ$（`cASD = cZSD = 0°`），故用户 $k$ 的全部多径在卫星阵列上共享同一空间导向矢量 $\mathbf{a}_k = \mathbf{v}_x(\sin\theta_k^y\cos\theta_k^x)\otimes \mathbf{v}_y(\cos\theta_k^y) \in \mathbb{C}^{M\times 1}$。
  - 第 $s$ 个符号接收矢量 $\mathbf{y}_s = \sum_{k=1}^{K} h_{k,s}(\sqrt{M}\mathbf{a}_k)x_{k,s} + \mathbf{z}_s \in \mathbb{C}^{M\times 1}$ 经离线左伪逆 $\mathbf{A}^\dagger = (\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K\times M}$（满足 $\mathbf{A}^\dagger\mathbf{A} = \mathbf{I}_K$）投影后，精确解耦为 $K$ 路独立标量信道：
    $$\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}, \qquad \tilde{z}_{k,s} \sim \mathcal{CN}\!\left(0, \tilde{\sigma}_{n,k}^2\right)$$

---

## 三、阶段一：导频 `PB-MMSE`、相位线性回归多普勒估计与信道外推

利用帧头前 $S=15$ 个已知 Zadoff-Chu 导频符号（$s \in \{1,\dots,S\}$，代码见 [`stage1_pb_mmse`](../leo_channel_tracking/doppler_aided/estimators.py#L93-L126)）：

1. **导频段 PB-MMSE 信道初估**（已知慢变归一化统计功率 $\sigma_h^2 = 1$ 与等效噪声方差 $\tilde{\sigma}_{n,k}^2$）：
   $$\hat{h}_{k,s}^{\text{MMSE}} = \frac{\sigma_h^2 x_{k,s}^*}{\sigma_h^2 |x_{k,s}|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,s}, \qquad s = 1,\dots,S$$
2. **强 LoS 主多普勒低维参数化近似**：
   因 $\kappa_k = 10\text{ dB} \gg 1$ 且卫星多普勒远大于地面多径差频（$|\nu_k^{\text{SAT}}| \gg |\delta_k|$），导频观测窗内信道近似为恒定复增益乘单频旋转：
   $$\mathfrak{h}_{k,s} \approx \alpha_k \exp\!\left\{j2\pi s T_{\text{sd}}\tilde{\nu}_k\right\}, \qquad \alpha_k = |\alpha_k|e^{j\phi_k}$$
3. **相位-时间最小二乘（Phase-Time LS）线性回归测频**：
   经粗 FFT 防跳周去旋与相位解卷绕后，导频估计相位满足关于采样时刻 $t_s = s T_{\text{sd}}$ 的线性回归模型 $\angle\hat{h}_{k,s}^{\text{MMSE}} \approx 2\pi \tilde{\nu}_k (s T_{\text{sd}}) + \phi_k$。记 $\mathbf{X}_S = \left[[T_{\text{sd}},\dots,S T_{\text{sd}}]^T, \mathbf{1}_{S\times 1}\right] \in \mathbb{R}^{S\times 2}$，最小二乘闭式解为：
   $$\begin{bmatrix} 2\pi\hat{\tilde{\nu}}_k \\ \hat{\phi}_k \end{bmatrix} = \mathbf{X}_S^\dagger \angle\hat{\mathbf{h}}_k^{\text{MMSE}}$$
   其中回归直线斜率除以 $2\pi$ 即为合成主导多普勒频偏估计 $\hat{\tilde{\nu}}_k$。
4. **导频去旋求平均复增益与数据段开环外推（$\acute{s} \in \{S+1,\dots,\acute{S}\}$）**：
   $$\hat{\alpha}_k = \frac{1}{S}\sum_{s=1}^{S}\hat{h}_{k,s}^{\text{MMSE}}\exp\!\left\{-j2\pi s T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}, \qquad \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}} = \hat{\alpha}_k \exp\!\left\{j2\pi \acute{s} T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}$$

---

## 四、阶段二对比基线：全帧数据辅助批处理与 Legendre 子空间正则化

接收端缓存整帧 $\acute{S}=90$ 个符号后，以阶段一预测 $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}$ 初始化，分硬判决单次批处理与软判决多轮迭代两种方案：

### 4.1 方案 A：`DD-MMSE + Legendre`（单次硬判决批处理，[`stage2_dd_mmse`](../leo_channel_tracking/doppler_aided/estimators.py#L128-L166)）
- **MMSE 均衡与最近邻硬判决**：
  $$\hat{x}_{k,\acute{s}} = \frac{\left(\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}\right)^*}{\left|\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}\right|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,\acute{s}} \;\xrightarrow{\arg\min_{\xi\in\mathcal{X}}}\; \hat{\bar{x}}_{k,\acute{s}}$$
- **拼合全帧符号重算 DD-MMSE 信道**：令 $\hat{\bar{x}}_{k,\breve{s}}$ 在前 $S$ 位取已知导频、后 $75$ 位取硬判决符号 $\hat{\bar{x}}_{k,\acute{s}}$，计算全帧粗信道估计：
  $$\hat{h}_{k,\breve{s}}^{\text{DD}} = \frac{\sigma_h^2 \hat{\bar{x}}_{k,\breve{s}}^*}{\sigma_h^2 \left|\hat{\bar{x}}_{k,\breve{s}}\right|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,\breve{s}}, \qquad \breve{s} = 1,\dots,\acute{S}$$

### 4.2 方案 B：`Soft-Decision EM + Legendre`（$N_{\text{EM}}=10$ 轮软判决循环迭代，[`stage2_em`](../leo_channel_tracking/doppler_aided/estimators.py#L168-L233)）
在第 $\imath = 1,\dots,N_{\text{EM}}$ 轮迭代中（初值 $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(1)} = \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}$）：
- **E 步（计算 16-QAM 全部 $N_\xi = 16$ 个候选星座点 $\xi_{\mathfrak{n}}$ 的软后验概率）**：
  $$P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right) = \frac{\exp\!\left(-\left|\tilde{y}_{k,\acute{s}} - \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\xi_{\mathfrak{n}}\right|^2 / \tilde{\sigma}_{n,k}^2\right)}{\sum_{\acute{\mathfrak{n}}=1}^{N_\xi}\exp\!\left(-\left|\tilde{y}_{k,\acute{s}} - \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\xi_{\acute{\mathfrak{n}}}\right|^2 / \tilde{\sigma}_{n,k}^2\right)}$$
- **M 步（按软后验概率加权更新数据段信道，并拼合导频段 LS 估计 $\hat{h}_{k,s}^P = \tilde{y}_{k,s}/x_{k,s}$）**：
  $$\hat{h}_{k,\acute{s}}^{(\imath)} = \frac{\sum_{\mathfrak{n}=1}^{N_\xi} P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right)\tilde{y}_{k,\acute{s}}\xi_{\mathfrak{n}}^*}{\sum_{\mathfrak{n}=1}^{N_\xi} P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right)\left|\xi_{\mathfrak{n}}\right|^2}, \qquad \hat{\mathbf{h}}_k^{(\imath)} = \left[\hat{h}_{k,1}^P,\dots,\hat{h}_{k,S}^P, \hat{h}_{k,S+1}^{(\imath)},\dots,\hat{h}_{k,\acute{S}}^{(\imath)}\right]^T$$

### 4.3 全帧多普勒重估与 2 阶 Legendre 正交投影（`DD-MMSE` 与 `EM` 共用）
1. **扩展至 90 符号长窗口重估多普勒**：$\left[2\pi\hat{\tilde{\nu}}_k, \hat{\phi}_k\right]^T = \mathbf{X}_{\acute{S}}^\dagger \angle\hat{\mathbf{h}}_k$；
2. **秩 2 Legendre 投影降噪并保留残余线性时变性**（[`make_legendre_projector`](../leo_channel_tracking/doppler_aided/estimators.py#L49-L56)）：构造标准正交基矩阵 $\boldsymbol{\psi} = [\mathbf{p}_0, \mathbf{p}_1] \in \mathbb{R}^{\acute{S}\times 2}$（第 1 列常数基提取帧中心均值，第 2 列中心化线性斜坡基保留残余多普勒与多径慢变的一阶泰勒斜率，同时将白噪声方差压缩 $\acute{S}/2 = 45$ 倍），最后复旋重构全帧信道：
   $$\psi(\breve{s}) = \left[\frac{1}{\sqrt{\acute{S}}},\; \frac{1 - \frac{2(\breve{s}-1)}{\acute{S}-1}}{\sqrt{\frac{\acute{S}(\acute{S}+1)}{3(\acute{S}-1)}}}\right]^T, \qquad \hat{\boldsymbol{\alpha}}_k = \boldsymbol{\psi}\boldsymbol{\psi}^T\!\left(\hat{\mathbf{h}}_k \odot e^{-j2\pi\hat{\tilde{\nu}}_k \mathbf{t}}\right), \qquad \hat{\bar{\boldsymbol{\mathfrak{h}}}}_k = \hat{\boldsymbol{\alpha}}_k \odot e^{+j2\pi\hat{\tilde{\nu}}_k \mathbf{t}}$$

---

## 五、本文融合方案：`LS-Comp. SB/BB-Kalman`（导频去旋补偿 + 块级卡尔曼流式闭环追踪）

对应实现：[`kalman_beamspace_tracker(..., doppler_aided_a=True)`](../leo_channel_tracking/doppler_aided/estimators.py#L290-L360) 与 [`kalman_step`](../leo_channel_tracking/kalman/tracker.py#L122-L173)。

1. **实时接收去旋与残余域初始化**：
   前 $S=15$ 个导频收完即得 $\hat{\tilde{\nu}}_k$ 与 $\hat{\alpha}_k$。对后续到达的第 $s$ 个接收数据符号实时去旋：
   $$\tilde{y}_{k,s}^{\text{comp}} = \tilde{y}_{k,s}\exp\!\left\{-j2\pi \hat{\tilde{\nu}}_k s T_{\text{sd}}\right\}$$
   初始化去旋域状态 $\hat{h}_0 = \hat{\alpha}_k$，初始误差方差 $P_0 = \tilde{\sigma}_{n,k}^2 / S$。由于主旋转相位已在入口被抵消、且强 LoS 莱斯包络无均值收缩衰减，去旋残余域的一阶马尔可夫状态转移系数严格简化为无偏随机游走 **$A_{\text{comp}} = 1$**。
2. **按块长 $B$ 因果闭环检测与卡尔曼递推（第 $m = 1,\dots,\lceil S_d/B\rceil$ 块，每块含 $B$ 个符号；$B=1$ 退化为 `SB-Kalman`，$B>1$ 为 `BB-Kalman`）**：
   - **状态与协方差一步预测**（过程噪声 $Q_m$ 由导频测频 CRLB 方差与地面残余多普勒方差之和乘以块步长平方解析确定，无需真实信道先知）：
     $$\hat{h}_m^- = A_{\text{comp}}\hat{h}_{m-1} = \hat{h}_{m-1}, \qquad P_m^- = P_{m-1} + Q_m$$
   - **块内因果 MMSE 均衡与硬判决（构造虚拟导频向量 $\hat{\mathbf{d}}_m \in \mathbb{C}^{B\times 1}$）**：
     $$\hat{\mathbf{x}}_{\text{eq}, m} = \frac{(\hat{h}_m^-)^*}{|\hat{h}_m^-|^2 + \tilde{\sigma}_{n,k}^2}\,\mathbf{y}_m^{\text{comp}} \;\xrightarrow{\text{最近邻硬判决}}\; \hat{\mathbf{d}}_m$$
   - **块级卡尔曼增益与后验状态更新**（观测噪声协方差 $\mathbf{R}_m = \tilde{\sigma}_{n,k}^2 \mathbf{I}_B$）：
     $$\mathbf{k}_m^H = P_m^- \hat{\mathbf{d}}_m^H \left(\hat{\mathbf{d}}_m P_m^- \hat{\mathbf{d}}_m^H + \mathbf{R}_m\right)^{-1}$$
     $$\hat{h}_m = \hat{h}_m^- + \mathbf{k}_m^H \left(\mathbf{y}_m^{\text{comp}} - \hat{\mathbf{d}}_m \hat{h}_m^-\right), \qquad P_m = \left(1 - \mathbf{k}_m^H \hat{\mathbf{d}}_m\right) P_m^-$$
3. **时变信道相位重构**：对第 $m$ 块内各符号 $s$ 乘回旋转相位 $\hat{h}_{k,s} = \hat{h}_m \exp\!\left\{+j2\pi \hat{\tilde{\nu}}_k s T_{\text{sd}}\right\}$。

![Uplink Phase-Time Linear Regression and Channel Compensation](./figures/exp_doppler_comp_fig1_regression_and_channel.png)

---

## 六、OpenNTN 统一上行仿真结论与性能-复杂度综合对比

基于 OpenNTN `NTN-CDL-C` 上行多用户信道（每个 SNR 点 $100\text{ 帧}\times 10\text{ UT} = 1,000$ 条独立蒙特卡罗链路）的核心结果如下：

![Uplink Doppler-Compensated BB-Kalman Interface Check and 16-QAM SER](./figures/paper2_fig2_bb_kalman_and_ser.png)

![Uplink Doppler-Compensated SB/BB-Kalman and 16-QAM SER Linear Y-Axis View](./figures/paper2_fig2_bb_kalman_and_ser_linear.png)

| SNR (dB) | Uncomp. SB ($B=1$) NMSE | Uncomp. BB ($B=2$) NMSE | PB-MMSE + LS NMSE | DD-MMSE + Leg. NMSE | Soft-EM + Leg. NMSE | **LS-Comp. BB ($B=3$) NMSE** | DD-MMSE SER | Soft-EM SER | **LS-Comp. BB ($B=3$) SER** | Perfect CSI SER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **-5.0** | 0.5388 | 0.8860 | 0.3914 | 0.3859 | **0.3739** | 0.5296 | `6.28e-1` | **`5.74e-1`** | `6.42e-1` | `3.13e-1` |
| **-2.5** | 0.3490 | 0.8000 | 0.2430 | 0.2353 | **0.2116** | 0.2221 | `4.94e-1` | **`4.00e-1`** | `4.24e-1` | `1.56e-1` |
| **0.0** | 0.2050 | 0.7395 | 0.1289 | 0.1178 | 0.0879 | **0.0534** | `3.02e-1` | `1.77e-1` | **`1.52e-1`** | `4.64e-2` |
| **2.5** | 0.1281 | 0.7098 | 0.0833 | 0.0659 | 0.0372 | **0.0081** | `1.76e-1` | `6.13e-2` | **`2.40e-2`** | `7.35e-3` |
| **5.0** | 0.0654 | 0.6848 | 0.0453 | 0.0262 | 0.0048 | **0.0017** | `8.03e-2` | `7.67e-3` | **`9.20e-4`** | `2.50e-4` |
| **7.5** | 0.0314 | 0.6709 | 0.0249 | 0.0095 | **0.0006** | 0.0010 | `2.65e-2` | `9.50e-4` | **`2.70e-5`** | `< 1e-5` |
| **10.0** | 0.0167 | 0.6648 | 0.0164 | 0.0043 | **0.0002** | 0.0006 | `1.19e-2` | **`< 1e-5`** | **`< 1e-5`** | `< 1e-5` |

### 核心规律与三段式总结
1. **极低信噪比区间（$-5\sim -2.5\text{ dB}$）**：16-QAM 硬判决错误率超过 $40\%$，`Soft-Decision EM + Legendre` 利用 16 点软后验概率避免了硬判决误差反馈，NMSE 与 SER 略优于卡尔曼追踪。
2. **中低实用信噪比区间（$0\sim 5\text{ dB}$）—— 融合块卡尔曼全面占优**：
   - `LS-Comp. BB-Kalman (B=3~5)` 在 **信道 NMSE 与 16-QAM SER 两项指标上均大幅优于 `DD-MMSE` 和 `Soft-EM`**（$5\text{ dB}$ 时 NMSE 比 `DD-MMSE` 低 $15.7$ 倍、比 `EM` 低 $2.9$ 倍；SER 比 `DD-MMSE` 低 $87$ 倍、比 `EM` 低 $8.3$ 倍）。
   - 同时 `BB-Kalman (B=3~5)` 相比逐符号 `SB-Kalman (B=1)` 进一步利用块内联合观测降低了误差传播（$5\text{ dB}$ 时 NMSE 从 `0.0021` 降至 `0.0017`，SER 从 `1.19e-3` 降至 `9.20e-4`，耗时减少约 $31\%$）。
3. **高信噪比区间（$7.5\sim 10\text{ dB}$）—— “NMSE 被反超但 SER 依然更低/持平”的物理机理**：
   - 在 $7.5\sim 10\text{ dB}$ 时，`Soft-EM + Legendre` 依靠整帧 $90$ 个符号投影到秩 2 Legendre 子空间（$45$ 倍白噪声抑制），平均 NMSE 反超局部滤波的 `BB-Kalman`（$7.5\text{ dB}$ 时 `0.0006` vs. `0.0010`；$10\text{ dB}$ 时 `0.0002` vs. `0.0006`）。
   - **然而在 $7.5\text{ dB}$ 处，`LS-Comp. BB-Kalman` 的 SER（`2.7e-5`）依然比 `Soft-EM`（`9.5e-4`）低 $35$ 倍**！原因在于：在 $99.8\%$ 的常规链路上，`NMSE = 0.0010` 早已远低于 16-QAM 解调门限（零误码）；而在极少数（约 $0.2\%$）高残余频偏尾部链路上，`EM` 的导频开环外推初值仍会偶发 $90^\circ$ 象限滑移导致整帧误码，因果闭环的 `BB-Kalman` 则彻底杜绝了相位滑移。到 $10\text{ dB}$ 时两者 SER 均收敛至 `< 1e-5`（与 `Perfect CSI` 重合）。
4. **在线计算复杂度与流式实时性优势**：
   - 解耦后单用户基带复杂度：`LS-Comp. BB-Kalman` 为 $\mathcal{O}\!\left(S_d(N_\xi + B^2) + N_{\text{FFT}}\log N_{\text{FFT}}\right)$（每帧仅更新 $\lceil S_d/B\rceil = 25$ 次，CPU 单帧 10 用户总耗时 **`1.00 ms`**，小于 $1.61\text{ ms}$ 帧时长，可严格实时流式运行）；
   - 相比之下，`Soft-Decision EM + Legendre` 复杂度为 $\mathcal{O}\!\left(I_{\text{EM}}(\acute{S}N_\xi + N_{\text{FFT}}\log N_{\text{FFT}})\right)$，10 轮迭代耗时约 **`14.4 ms`**（慢约 **$14$ 倍**）且必须整帧缓存。

---
---

# Complete Technical Review: Uplink Channel Estimation With Uncompensated Doppler and Real-Time Block-Based Kalman Tracking in LEO mMIMO Systems (English Version)

> **Key References**:
> 1. **Block-Based Kalman Tracking Methodology**: Tong Yue, Aijun Liu, and Xiaohu Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* **IEEE Communications Letters**, vol. 27, no. 2, pp. 645–649, Feb. 2023.
> 2. **Data-Aided Estimation Framework Under Uncompensated Doppler**: Abdollah Masoud Darya and Saeed Abdallah, *"Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler,"* **IEEE Wireless Communications Letters**, vol. 15, pp. 3726–3730, 2026.
> 3. **Unified Simulation Codebase**: [openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py), [doppler_compensation.py](../leo_channel_tracking/doppler_compensation.py), [estimators.py](../leo_channel_tracking/doppler_aided/estimators.py), [tracker.py](../leo_channel_tracking/kalman/tracker.py), and [exp_paper2.py](../leo_channel_tracking/doppler_aided/exp_paper2.py) (implemented on OpenNTN 2.1.0 `3GPP TR 38.811 NTN-CDL-C` + Sionna 2).

---

## 1. Motivation: Limitations of Existing Methods and Rationale for Gauss-Markov Kalman Tracking

### 1.1 Physical Bottleneck: Severe Channel Aging Under Uncompensated Doppler
- In low-Earth-orbit massive MIMO (LEO mMIMO) uplink communications, Doppler pre-compensation becomes infeasible when user terminals (UTs) lack GNSS receivers due to cost/power constraints, suffer from GNSS jamming/spoofing, or operate under inaccurate real-time satellite ephemeris.
- High-speed orbital motion ($v_{\text{sat}} \approx 7.5\text{ km/s}$, $H = 600\text{ km}$, $f_c = 2\text{ GHz}$) induces uncompensated satellite Doppler shifts $\nu_k^{\text{SAT}}$ of tens of kHz, rotating the channel phase by over $100^\circ$ within a single OFDM symbol ($T_{\text{sd}} = 17.84\,\mu\text{s}$). Combined with terrestrial UT mobility ($0\text{–}100\text{ km/h}$) and multipath scattering, pilot-based channel state information (CSI) acquired at the beginning of a frame rapidly becomes obsolete across the data payload (**Channel Aging**).

### 1.2 Limitations of Three Representative Existing Approaches
1. **Pure Pilot-Based Open-Loop Extrapolation (`PB-MMSE + Phase-Time LS`, Stage 1 of Darya & Abdallah 2026)**:
   - Estimates the Doppler shift and average complex gain solely from $S=15$ preamble pilots and extrapolates open-loop across the subsequent $75$ data symbols. Pilot frequency estimation errors are linearly amplified by $5\text{–}6\times$ toward the end of the frame, while slow envelope variations from UT mobility and multipath interference are completely ignored, causing severe end-of-frame divergence.
2. **Full-Frame Buffered Data-Aided Batch Estimators (`DD-MMSE + Legendre` and `Soft-Decision EM + Legendre`, Stage 2 of Darya & Abdallah 2026)**:
   - **Non-Causal Full-Frame Buffering & High Latency**: The receiver must wait for and buffer all $\acute{S}=90$ OFDM symbols of the entire frame before concatenating the full-frame vector for Doppler re-estimation, Legendre matrix projection, and $N_{\text{EM}}=10$ sequential EM iterations (precluding symbol-streaming output and requiring $14.4\text{ ms}$ per frame for 10 EM iterations).
   - **Vulnerability to Open-Loop Initialization & Tail Quadrant Phase Slips**: Iteration 1 still relies on open-loop pilot extrapolation across the entire frame. At low-to-medium SNRs ($0\text{–}5\text{ dB}$), whenever residual phase drift at the frame tail exceeds $\pm 45^\circ$ (the 16-QAM quadrant decision boundary), `DD-MMSE` suffers widespread hard-decision errors while `EM` can become trapped in a $90^\circ$ phase-slipped local optimum.
   - **Rigidity of Global Low-Order Basis Functions**: Constraining the de-rotated full-frame envelope to a global rank-2 linear Legendre subspace leads to model-mismatch error floors when the frame length increases or multipath fluctuations intensify.
3. **Conventional Uncompensated Kalman Channel Tracking (`SB/BB-Kalman`, Yue et al. 2023)**:
   - Originally assumes that dominant satellite Doppler has already been compensated via prior ephemeris knowledge. Under uncompensated tens-of-kHz Doppler shifts, `SB-Kalman (B=1)` without Doppler prior suffers severe prediction lag, whereas `BB-Kalman (B >= 2)` collapses completely due to destructive intra-block phase cancellation ($>100^\circ$ rotation per symbol violating the intra-block quasi-static assumption, yielding stagnant NMSE of $0.66\text{–}0.98$).

### 1.3 Why Integrate Pilot Doppler Compensation With Block-Based Kalman (`BB-Kalman`)? (Three Core Motivations)
1. **Explicitly Exploiting Temporal Correlation via a First-Order Gauss-Markov Chain**:
   - Future channel states exhibit strong physical correlation with the current state: (i) within a $1.61\text{ ms}$ frame, the dominant phase evolves deterministically at a nearly constant angular rate $\mathfrak{h}_{k,s+1} \approx \mathfrak{h}_{k,s} e^{j2\pi T_{\text{sd}}\tilde{\nu}_k}$; (ii) once dominant satellite Doppler is stripped away, the residual slow-fading envelope induced by UT mobility (maximum residual UT Doppler $f_{d,\max}^{\text{UT}} \approx 185.2\text{ Hz}$) exhibits a normalized symbol-to-symbol temporal autocorrelation of:
     $$\rho(T_{\text{sd}}) = J_0\!\left(2\pi f_{d,\max}^{\text{UT}} T_{\text{sd}}\right) = J_0(0.0208) \approx \mathbf{0.9999}$$
   - A state-space **first-order Gauss-Markov chain** naturally captures this temporal correlation: Kalman recursion summarizes all historical observations into the posterior state and error covariance $(\hat{h}_{m-1}, P_{m-1})$, permanently bounding the prediction horizon (CSI age) to $\le B$ symbols and eliminating long-range extrapolation drift.
2. **Causal Streaming Execution Without Buffering the Entire Frame**:
   - Only the first $S=15$ pilot symbols are needed for coarse Doppler estimation and state initialization. Starting from symbol $16$, every incoming block of $B$ symbols (e.g., $B=3$, spanning just $53.5\,\mu\text{s}$) is equalized, detected, and used to update the channel on the fly with $\mathcal{O}(1)$ state memory and arbitrary frame-length scalability.
3. **Restoring Intra-Block Quasi-Stationarity + Suppressing Error Propagation at Lower Complexity**:
   - Front-end pilot de-rotation removes $>99\%$ of rapid satellite Doppler rotation, restoring local quasi-stationarity over blocks of $B=3\text{–}5$ symbols. Grouping $B$ symbols cuts the number of Kalman updates per frame from $75$ down to $\lceil 75/B\rceil$ ($1.00\text{ ms}$ runtime) while leveraging joint $B$-symbol innovation averaging to suppress single-symbol hard-decision error propagation.

### 1.4 Time-Elapsed Chronological Flowchart of the Three Satellite Receiver Pipelines

Each frame spans $\acute{S}=90$ OFDM symbols arriving at the satellite every $T_{\text{sd}} = 17.84\,\mu\text{s}$ (pilot symbol $15$ finishes at $0.27\text{ ms}$; final data symbol $90$ finishes at $1.61\text{ ms}$):

```mermaid
flowchart LR
    subgraph E0["Satellite Front-End (Every 17.84 us)"]
        RxE["256-UPA Array Rx Vector y_s"] --> PinVE["Left Pseudo-Inverse Decoupling Into K=10 Streams"]
    end

    subgraph E1["Phase 1: 0 to 0.27 ms (Symbols s = 1..15)"]
        PinVE --> Pilot15E["Collect 15 Known Pilots: PB-MMSE + Phase-Time LS Coarse Doppler & Init Gain"]
    end

    subgraph E2["Phase 2: 0.27 to 1.61 ms (Data Symbols s = 16..90 Arriving)"]
        Pilot15E --> WaitAE["Flow A (DD-MMSE): Buffer Into 90-Symbol Pool + Open-Loop Pre-Detect (0 Refined Output)"]
        Pilot15E --> WaitBE["Flow B (Soft-EM): Pure Buffering Into 90-Symbol Pool (Cannot Start Until s=90, 0 Output)"]
        Pilot15E --> StreamCE["Flow C (BB-Kalman): Every B=3 Symbols -> De-Rotate -> Output 3 Symbols -> Innovation Update"]
    end

    subgraph E3["Phase 3: After 1.61 ms (Post-Frame Processing)"]
        StreamCE --> DoneCE["At 1.61 ms Frame End: All 75 Data Symbols Already Delivered in Real Time!"]
        WaitAE --> PostAE["1.61 to 2.69 ms (+1.08 ms): Concatenate 90 Symbols -> 1-Pass Doppler & Rank-2 Legendre -> Output"]
        WaitBE --> PostBE["1.61 to 16.05 ms (+14.4 ms): Loop 10 Soft E/M Iterations + Rank-2 Legendre on Buffer -> Output"]
    end
```

| Elapsed Time Milestone | Arriving Symbol Progress | Flow A: `DD-MMSE + Legendre` | Flow B: `Soft-EM + Legendre` | Flow C: `LS-Comp. BB-Kalman (B=3)` |
| :--- | :--- | :--- | :--- | :--- |
| **$0 \sim 0.27\text{ ms}$** | Pilots $s = 1\dots 15$ | Collect 15 pilots; estimate coarse Doppler $\hat{\tilde{\nu}}_k$ and mean gain $\hat{\alpha}_k$ | Identical shared Stage-1 pilot front-end | Identical front-end; initialize de-rotated state $\hat{h}_0 = \hat{\alpha}_k$ |
| **$0.27 \sim 1.61\text{ ms}$** | Data $s = 16\dots 90$ in flight | **Full-frame buffering**: buffer symbols while pre-detecting open-loop (ages at tail; **0 refined output**) | **Pure buffering wait**: cannot start Iteration 1 before symbol 90 arrives (**0 output**) | **Real-time streaming**: every $0.054\text{ ms}$ ($B=3$ syms), de-rotate, detect/output, and update state (25 blocks) |
| **At $1.61\text{ ms}$** | Final symbol $90$ received | Just begins 90-symbol batch concatenation (output `0/75`) | Just begins EM Iteration 1 on buffered frame (output `0/75`) | **✅ `75/75` data symbols already output in real time!** |
| **$1.61 \sim 16.05\text{ ms}$** | Post-frame offline compute | 1-pass full-frame Doppler + Legendre ramp fit; outputs all 75 symbols at **`2.69 ms`** | Runs 10 sequential soft E/M + Legendre iterations; outputs all 75 symbols at **`16.05 ms`** | Already idle and ready for the next frame (zero post-frame backlog) |

---

## 2. Uplink mMIMO-OFDM System Model and Beamspace Spatial Decoupling

- **System Configuration** ([openntn_channel.py](../leo_channel_tracking/doppler_aided/openntn_channel.py)): $K=10$ single-antenna UTs concurrently transmit uplink OFDM signals ($f_c = 2\text{ GHz}$, subcarrier spacing $f_s = 60\text{ kHz}$, $T_{\text{sd}} = 17.84\,\mu\text{s}$) to a LEO satellite equipped with an $M = M_x M_y = 16\times 16 = 256$ half-wavelength uniform planar array (UPA). Each uplink frame comprises $\acute{S}=90$ contiguous OFDM symbols: $S=15$ unit-modulus Zadoff-Chu pilot symbols followed by $S_d = 75$ 16-QAM data symbols.
- **3GPP NTN-CDL-C Uplink Rician Multipath Channel** (native Rician K-factor $\kappa_k = 10\text{ dB}$):
  $$h_k(t, f) = \sqrt{\beta_k}\exp\!\left\{j2\pi t \nu_k^{\text{SAT}}\right\}\left(h_k^{\text{LoS}}(t, f) + h_k^{\text{NLoS}}(t, f)\right)$$
  $$\begin{aligned}
  h_k^{\text{LoS}}(t, f) &= \sqrt{\frac{\kappa_k}{\kappa_k + 1}}\exp\!\left\{j2\pi\left(t\nu_k^{\text{UT-LoS}} - f\tau_k^{\text{LoS}}\right)\right\} \\
  h_k^{\text{NLoS}}(t, f) &= \sqrt{\frac{1}{\kappa_k + 1}}\sum_{p=1}^{P_k} g_{k,p}\exp\!\left\{j2\pi\left(t\nu_{k,p}^{\text{UT-NLoS}} - f\tau_{k,p}^{\text{NLoS}}\right)\right\}
  \end{aligned}$$
- **Narrow Angular Spread at Satellite & Beamspace Pseudo-Inverse Decoupling**:
  - Because near-ground scatterers subtend a negligible angle from $600\text{ km}$ orbit (`cASD = cZSD = 0°`), all multipath rays of UT $k$ share a common satellite UPA steering vector $\mathbf{a}_k = \mathbf{v}_x(\sin\theta_k^y\cos\theta_k^x)\otimes \mathbf{v}_y(\cos\theta_k^y) \in \mathbb{C}^{M\times 1}$.
  - Projecting the received $M\times 1$ array vector $\mathbf{y}_s = \sum_{k=1}^{K} h_{k,s}(\sqrt{M}\mathbf{a}_k)x_{k,s} + \mathbf{z}_s$ via the offline left pseudo-inverse $\mathbf{A}^\dagger = (\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H \in \mathbb{C}^{K\times M}$ ($\mathbf{A}^\dagger\mathbf{A} = \mathbf{I}_K$) decouples the mMIMO observation into $K$ independent scalar channels:
    $$\tilde{y}_{k,s} = h_{k,s} x_{k,s} + \tilde{z}_{k,s}, \qquad \tilde{z}_{k,s} \sim \mathcal{CN}\!\left(0, \tilde{\sigma}_{n,k}^2\right)$$

---

## 3. Stage 1: Pilot-Based MMSE (`PB-MMSE`), Phase-Time LS Doppler Estimation, and Channel Extrapolation

Using the first $S=15$ known Zadoff-Chu pilot symbols ($s \in \{1,\dots,S\}$, see [`stage1_pb_mmse`](../leo_channel_tracking/doppler_aided/estimators.py#L93-L126)):

1. **Pilot-Window PB-MMSE Estimation** (with slow-varying normalized power $\sigma_h^2 = 1$ and decoupled noise variance $\tilde{\sigma}_{n,k}^2$):
   $$\hat{h}_{k,s}^{\text{MMSE}} = \frac{\sigma_h^2 x_{k,s}^*}{\sigma_h^2 |x_{k,s}|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,s}, \qquad s = 1,\dots,S$$
2. **Low-Dimensional LoS-Dominated Representation**:
   Since $\kappa_k = 10\text{ dB} \gg 1$ and satellite Doppler dominates UT multipath spread ($|\nu_k^{\text{SAT}}| \gg |\delta_k|$), the channel over the pilot window is approximated as a quasi-static complex gain multiplied by a single-frequency phase rotation:
   $$\mathfrak{h}_{k,s} \approx \alpha_k \exp\!\left\{j2\pi s T_{\text{sd}}\tilde{\nu}_k\right\}, \qquad \alpha_k = |\alpha_k|e^{j\phi_k}$$
3. **Phase-Time Least-Squares (LS) Linear Regression for Doppler Estimation**:
   After coarse FFT de-rotation and phase unwrapping to prevent phase wrapping, the pilot phase follows a linear model in sampling time $t_s = s T_{\text{sd}}$: $\angle\hat{h}_{k,s}^{\text{MMSE}} \approx 2\pi \tilde{\nu}_k (s T_{\text{sd}}) + \phi_k$. Defining $\mathbf{X}_S = \left[[T_{\text{sd}},\dots,S T_{\text{sd}}]^T, \mathbf{1}_{S\times 1}\right] \in \mathbb{R}^{S\times 2}$, the closed-form LS solution is:
   $$\begin{bmatrix} 2\pi\hat{\tilde{\nu}}_k \\ \hat{\phi}_k \end{bmatrix} = \mathbf{X}_S^\dagger \angle\hat{\mathbf{h}}_k^{\text{MMSE}}$$
   where dividing the fitted slope by $2\pi$ yields the effective dominant Doppler estimate $\hat{\tilde{\nu}}_k$.
4. **De-Rotated Mean Complex Gain and Open-Loop Prediction Across Data Symbols ($\acute{s} \in \{S+1,\dots,\acute{S}\}$)**:
   $$\hat{\alpha}_k = \frac{1}{S}\sum_{s=1}^{S}\hat{h}_{k,s}^{\text{MMSE}}\exp\!\left\{-j2\pi s T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}, \qquad \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}} = \hat{\alpha}_k \exp\!\left\{j2\pi \acute{s} T_{\text{sd}}\hat{\tilde{\nu}}_k\right\}$$

---

## 4. Stage 2 Baselines: Full-Frame Data-Aided Batch Estimation and Legendre Regularization

After buffering all $\acute{S}=90$ symbols of the frame and initializing with the Stage-1 prediction $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}$, two batch data-aided estimators are considered:

### 4.1 Baseline A: `DD-MMSE + Legendre` (Single-Pass Hard-Decision Batch Processing, [`stage2_dd_mmse`](../leo_channel_tracking/doppler_aided/estimators.py#L128-L166))
- **MMSE Equalization and Minimum-Distance Hard Detection**:
  $$\hat{x}_{k,\acute{s}} = \frac{\left(\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}\right)^*}{\left|\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}\right|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,\acute{s}} \;\xrightarrow{\arg\min_{\xi\in\mathcal{X}}}\; \hat{\bar{x}}_{k,\acute{s}}$$
- **Full-Frame DD-MMSE Channel Update**: Concatenating the $S$ known pilots and $75$ detected symbols into $\hat{\bar{x}}_{k,\breve{s}}$ yields the updated full-frame raw channel estimate:
  $$\hat{h}_{k,\breve{s}}^{\text{DD}} = \frac{\sigma_h^2 \hat{\bar{x}}_{k,\breve{s}}^*}{\sigma_h^2 \left|\hat{\bar{x}}_{k,\breve{s}}\right|^2 + \tilde{\sigma}_{n,k}^2}\,\tilde{y}_{k,\breve{s}}, \qquad \breve{s} = 1,\dots,\acute{S}$$

### 4.2 Baseline B: `Soft-Decision EM + Legendre` ($N_{\text{EM}}=10$ Soft-Decision Iterations, [`stage2_em`](../leo_channel_tracking/doppler_aided/estimators.py#L168-L233))
At iteration $\imath = 1,\dots,N_{\text{EM}}$ (initialized at $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(1)} = \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\text{MMSE}}$):
- **E-Step (Posterior Probabilities Over All $N_\xi = 16$ Constellation Hypotheses $\xi_{\mathfrak{n}}$)**:
  $$P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right) = \frac{\exp\!\left(-\left|\tilde{y}_{k,\acute{s}} - \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\xi_{\mathfrak{n}}\right|^2 / \tilde{\sigma}_{n,k}^2\right)}{\sum_{\acute{\mathfrak{n}}=1}^{N_\xi}\exp\!\left(-\left|\tilde{y}_{k,\acute{s}} - \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\xi_{\acute{\mathfrak{n}}}\right|^2 / \tilde{\sigma}_{n,k}^2\right)}$$
- **M-Step (Soft-Probability-Weighted Data CSI Update Concatenated With Pilot LS $\hat{h}_{k,s}^P = \tilde{y}_{k,s}/x_{k,s}$)**:
  $$\hat{h}_{k,\acute{s}}^{(\imath)} = \frac{\sum_{\mathfrak{n}=1}^{N_\xi} P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right)\tilde{y}_{k,\acute{s}}\xi_{\mathfrak{n}}^*}{\sum_{\mathfrak{n}=1}^{N_\xi} P\!\left(\xi_{\mathfrak{n}} \mid \tilde{y}_{k,\acute{s}}, \hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{(\imath)}\right)\left|\xi_{\mathfrak{n}}\right|^2}, \qquad \hat{\mathbf{h}}_k^{(\imath)} = \left[\hat{h}_{k,1}^P,\dots,\hat{h}_{k,S}^P, \hat{h}_{k,S+1}^{(\imath)},\dots,\hat{h}_{k,\acute{S}}^{(\imath)}\right]^T$$

### 4.3 Full-Frame Doppler Re-Estimation and Rank-2 Orthonormal Legendre Projection (Shared by `DD-MMSE` & `EM`)
1. **90-Symbol Window Doppler Refinement**: $\left[2\pi\hat{\tilde{\nu}}_k, \hat{\phi}_k\right]^T = \mathbf{X}_{\acute{S}}^\dagger \angle\hat{\mathbf{h}}_k$;
2. **Rank-2 Legendre Subspace Regularization** ([`make_legendre_projector`](../leo_channel_tracking/doppler_aided/estimators.py#L49-L56)): Projecting the de-rotated vector onto the orthonormal basis $\boldsymbol{\psi} = [\mathbf{p}_0, \mathbf{p}_1] \in \mathbb{R}^{\acute{S}\times 2}$ (where $\mathbf{p}_0$ captures the frame-center mean and the centered linear ramp $\mathbf{p}_1$ preserves first-order temporal variations caused by residual uncompensated Doppler while suppressing white noise variance by $\acute{S}/2 = 45\times$), followed by phase reconstruction:
   $$\psi(\breve{s}) = \left[\frac{1}{\sqrt{\acute{S}}},\; \frac{1 - \frac{2(\breve{s}-1)}{\acute{S}-1}}{\sqrt{\frac{\acute{S}(\acute{S}+1)}{3(\acute{S}-1)}}}\right]^T, \qquad \hat{\boldsymbol{\alpha}}_k = \boldsymbol{\psi}\boldsymbol{\psi}^T\!\left(\hat{\mathbf{h}}_k \odot e^{-j2\pi\hat{\tilde{\nu}}_k \mathbf{t}}\right), \qquad \hat{\bar{\boldsymbol{\mathfrak{h}}}}_k = \hat{\boldsymbol{\alpha}}_k \odot e^{+j2\pi\hat{\tilde{\nu}}_k \mathbf{t}}$$

---

## 5. Proposed Hybrid Scheme: `LS-Comp. SB/BB-Kalman` (Pilot De-Rotation + Real-Time Streaming Block Kalman Tracking)

Implemented in [`kalman_beamspace_tracker(..., doppler_aided_a=True)`](../leo_channel_tracking/doppler_aided/estimators.py#L290-L360) and [`kalman_step`](../leo_channel_tracking/kalman/tracker.py#L122-L173):

1. **Real-Time De-Rotation and Residual-Domain Initialization**:
   Immediately upon receiving the $S=15$ pilots, $\hat{\tilde{\nu}}_k$ and $\hat{\alpha}_k$ are obtained. Each incoming data symbol $s$ is de-rotated on the fly:
   $$\tilde{y}_{k,s}^{\text{comp}} = \tilde{y}_{k,s}\exp\!\left\{-j2\pi \hat{\tilde{\nu}}_k s T_{\text{sd}}\right\}$$
   The compensated Kalman state is initialized at $\hat{h}_0 = \hat{\alpha}_k$ with error variance $P_0 = \tilde{\sigma}_{n,k}^2 / S$. Because the dominant phase rotation is canceled at the input and the LoS-dominated Rician envelope undergoes no zero-mean shrinkage decay, the first-order Markov state transition coefficient in the compensated residual domain reduces exactly to an unbiased random walk **$A_{\text{comp}} = 1$**.
2. **Blockwise Causal Detection and Kalman Recursion Over Blocks of Size $B$ ($m = 1,\dots,\lceil S_d/B\rceil$; $B=1$ yields `SB-Kalman`, $B>1$ yields `BB-Kalman`)**:
   - **One-Step State and Covariance Prediction** (where process noise $Q_m$ is analytically determined from the pilot frequency CRLB plus residual UT Doppler variance scaled by the squared block step, requiring no oracle CSI):
     $$\hat{h}_m^- = A_{\text{comp}}\hat{h}_{m-1} = \hat{h}_{m-1}, \qquad P_m^- = P_{m-1} + Q_m$$
   - **Intra-Block Causal MMSE Equalization and Hard Detection (Forming Virtual Pilot Vector $\hat{\mathbf{d}}_m \in \mathbb{C}^{B\times 1}$)**:
     $$\hat{\mathbf{x}}_{\text{eq}, m} = \frac{(\hat{h}_m^-)^*}{|\hat{h}_m^-|^2 + \tilde{\sigma}_{n,k}^2}\,\mathbf{y}_m^{\text{comp}} \;\xrightarrow{\text{Minimum-Distance Detection}}\; \hat{\mathbf{d}}_m$$
   - **Block Kalman Gain and Posterior State Update** (with measurement noise covariance $\mathbf{R}_m = \tilde{\sigma}_{n,k}^2 \mathbf{I}_B$):
     $$\mathbf{k}_m^H = P_m^- \hat{\mathbf{d}}_m^H \left(\hat{\mathbf{d}}_m P_m^- \hat{\mathbf{d}}_m^H + \mathbf{R}_m\right)^{-1}$$
     $$\hat{h}_m = \hat{h}_m^- + \mathbf{k}_m^H \left(\mathbf{y}_m^{\text{comp}} - \hat{\mathbf{d}}_m \hat{h}_m^-\right), \qquad P_m = \left(1 - \mathbf{k}_m^H \hat{\mathbf{d}}_m\right) P_m^-$$
3. **Time-Varying CSI Phase Reconstruction**: For each symbol $s$ within block $m$, the full time-varying channel is restored via $\hat{h}_{k,s} = \hat{h}_m \exp\!\left\{+j2\pi \hat{\tilde{\nu}}_k s T_{\text{sd}}\right\}$.

---

## 6. Unified OpenNTN Uplink Simulation Results and Performance-Complexity Trade-Off

Evaluated over the OpenNTN `NTN-CDL-C` multi-user uplink channel ($100\text{ frames}\times 10\text{ UTs} = 1,000$ independent Monte Carlo links per SNR point):

| SNR (dB) | Uncomp. SB ($B=1$) NMSE | Uncomp. BB ($B=2$) NMSE | PB-MMSE + LS NMSE | DD-MMSE + Leg. NMSE | Soft-EM + Leg. NMSE | **LS-Comp. BB ($B=3$) NMSE** | DD-MMSE SER | Soft-EM SER | **LS-Comp. BB ($B=3$) SER** | Perfect CSI SER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **-5.0** | 0.5388 | 0.8860 | 0.3914 | 0.3859 | **0.3739** | 0.5296 | `6.28e-1` | **`5.74e-1`** | `6.42e-1` | `3.13e-1` |
| **-2.5** | 0.3490 | 0.8000 | 0.2430 | 0.2353 | **0.2116** | 0.2221 | `4.94e-1` | **`4.00e-1`** | `4.24e-1` | `1.56e-1` |
| **0.0** | 0.2050 | 0.7395 | 0.1289 | 0.1178 | 0.0879 | **0.0534** | `3.02e-1` | `1.77e-1` | **`1.52e-1`** | `4.64e-2` |
| **2.5** | 0.1281 | 0.7098 | 0.0833 | 0.0659 | 0.0372 | **0.0081** | `1.76e-1` | `6.13e-2` | **`2.40e-2`** | `7.35e-3` |
| **5.0** | 0.0654 | 0.6848 | 0.0453 | 0.0262 | 0.0048 | **0.0017** | `8.03e-2` | `7.67e-3` | **`9.20e-4`** | `2.50e-4` |
| **7.5** | 0.0314 | 0.6709 | 0.0249 | 0.0095 | **0.0006** | 0.0010 | `2.65e-2` | `9.50e-4` | **`2.70e-5`** | `< 1e-5` |
| **10.0** | 0.0167 | 0.6648 | 0.0164 | 0.0043 | **0.0002** | 0.0006 | `1.19e-2` | **`< 1e-5`** | **`< 1e-5`** | `< 1e-5` |

### Key Takeaways Across Three SNR Regimes
1. **Very Low SNR Regime ($-5\text{ to }-2.5\text{ dB}$)**: Because uncoded 16-QAM hard-decision error rates exceed $40\%$, `Soft-Decision EM + Legendre` mitigates decision error feedback via 16-point soft posterior probabilities and achieves slightly lower NMSE and SER than hard-decision Kalman tracking.
2. **Practical Low-to-Medium SNR Regime ($0\text{ to }5\text{ dB}$) — Clear Superiority of Compensated Block Kalman**:
   - `LS-Comp. BB-Kalman (B=3–5)` substantially outperforms both `DD-MMSE` and `Soft-EM` in **both channel NMSE and 16-QAM SER** (at $5\text{ dB}$, NMSE is $15.7\times$ lower than `DD-MMSE` and $2.9\times$ lower than `Soft-EM`, while SER is $87\times$ lower than `DD-MMSE` and $8.3\times$ lower than `Soft-EM`).
   - Compared with symbol-by-symbol `SB-Kalman (B=1)`, `BB-Kalman (B=3–5)` further suppresses decision-feedback error propagation through joint $B$-symbol block updates (reducing $5\text{ dB}$ NMSE from `0.0021` to `0.0017`, SER from `1.19e-3` to `9.20e-4`, and execution time by $\sim 31\%$).
3. **High SNR Regime ($7.5\text{ to }10\text{ dB}$) — Why SER Remains Lower/Equal Despite Higher Average NMSE**:
   - At $7.5\text{–}10\text{ dB}$, `Soft-EM + Legendre` achieves lower asymptotic mean NMSE than local-window `BB-Kalman` (`0.0006` vs. `0.0010` at $7.5\text{ dB}$; `0.0002` vs. `0.0006` at $10\text{ dB}$) thanks to $45\times$ white-noise compression across the 90-symbol rank-2 Legendre projection.
   - **Nevertheless, at $7.5\text{ dB}$, `LS-Comp. BB-Kalman` still achieves a $35\times$ lower SER (`2.7e-5`) than `Soft-EM` (`9.5e-4`)**: on $99.8\%$ of nominal links, `NMSE = 0.0010` is already well below the 16-QAM error-free detection threshold, whereas on $\sim 0.2\%$ high-residual-Doppler tail links, `EM` still experiences occasional $90^\circ$ quadrant phase slips inherited from open-loop pilot initialization—an issue completely eliminated by causal closed-loop `BB-Kalman`. At $10\text{ dB}$, both methods converge to `< 1e-5` SER (matching `Perfect CSI`).
4. **Online Complexity and Streaming Latency Advantage**:
   - Post-decoupling per-UT baseband complexity of `LS-Comp. BB-Kalman` is $\mathcal{O}\!\left(S_d(N_\xi + B^2) + N_{\text{FFT}}\log N_{\text{FFT}}\right)$, requiring only $\lceil S_d/B\rceil = 25$ updates per frame and **`1.00 ms`** total CPU runtime per 10-UT frame (well within the $1.61\text{ ms}$ frame duration for strict real-time streaming).
   - By contrast, `Soft-Decision EM + Legendre` incurs $\mathcal{O}\!\left(I_{\text{EM}}(\acute{S}N_\xi + N_{\text{FFT}}\log N_{\text{FFT}})\right)$ complexity, taking **`14.4 ms`** ($\sim 14\times$ slower) while requiring full-frame buffering.
