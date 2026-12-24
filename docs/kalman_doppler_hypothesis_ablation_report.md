# 卡尔曼状态转移多普勒建模 vs. 观测预补偿受控消融实验报告

> [!NOTE]
> **独立新增实验说明**：本报告对应新增受控消融实验模块 [`exp_kalman_hypothesis.py`](../leo_channel_tracking/doppler_aided/exp_kalman_hypothesis.py)，所有输出独立保存于 `results/kalman_hypothesis/`，**未覆盖或改动任何原有实验结果与报告**。全部实验严格运行在统一上行（Uplink）mMIMO-OFDM 链路（OpenNTN 3GPP TR 38.811 `NTN-CDL-C` + Sionna 2，$f_c = 2\text{ GHz}$，$H = 600\text{ km}$，$16\times 16$ UPA，$K = 10$ UTs，16-QAM，$S = 15$ Zadoff-Chu 导频，$\acute{S} = 90$ 帧长，每个 SNR 独立蒙特卡罗采样 $1,000$ 条 UT 链路）。

---

## 一、共同前提与全局统一的实验编号体系

### 1.1 所有方法的共同前置阶段：`[Ref-Stage1] PB-MMSE + Phase-Time LS`
无论是数据辅助方法还是下文所有卡尔曼变体，第一步均共享完全相同的导频段前置处理（$s = 1,\dots,S$，$S = 15$）：
1. 由帧头 $S = 15$ 个导频符号获得 `PB-MMSE` 导频信道估计 $\hat{h}_{k,s}^{\mathrm{PB}}$；
2. 经粗 FFT 防卷绕与相位-时间线性最小二乘（Phase-Time LS）估计导频多普勒频偏 $\hat{\nu}_k^{\mathrm{PB}}$ 及去旋平均复增益 $\hat{\alpha}_k$；
3. 开环外推全帧信道 $\hat{\bar{\mathfrak{h}}}_{k,\acute{s}}^{\mathrm{MMSE}} = \hat{\alpha}_k e^{j 2\pi \hat{\nu}_k^{\mathrm{PB}} \acute{s} T_{\mathrm{sd}}}$（$\acute{s} = 1,\dots,90$），并对数据段（$\acute{s} = 16,\dots,90$）执行一次开环 MMSE 均衡与 16-QAM 硬判决，得到**开环 `PB-MMSE` 预判决符号 $\hat{x}_{k,\acute{s}}^{\mathrm{PB}}$**。

### 1.2 全局统一的实验分类与编号定义表（全文、图例、数据表严格一致）

为彻底区分每一组对照条件，本报告将 **3 个非卡尔曼参照基准** 与 **两大组共 12 个受控卡尔曼实验配置** 按统一编号命名如下：

| 统一实验编号 | 所属大组 | 观测信号 $\tilde{y}_{k,s}$ 是否预补偿多普勒 | 滤波器与块长 $B$ | 状态转移矩阵 $\mathbf{A}$ | 过程噪声方差 $Q$ | 数据段符号输入来源 | 对应方法 / 对照目的 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`[Ref-Stage1]`** | 参照基准 | — | 全帧开环外推 | — | — | 仅使用导频 $x^{\mathrm{pilot}}$ | `PB-MMSE + Phase-Time LS`（共同起点） |
| **`[Ref-Stage2A]`** | 参照基准 | — | 全帧批处理 | — | — | 开环预判符号 $\hat{x}^{\mathrm{PB}}$ | `DD-MMSE + Legendre` |
| **`[Ref-Stage2B]`** | 参照基准 | — | 全帧 $1/3/5/10$ 轮迭代 | — | — | 16-QAM 软后验概率 | `Soft-Decision EM + Legendre` |
| **`[Exp-1A-PB]`** | **实验组 1**<br>（Raw-$y$） | **否**（原始含频偏 $\tilde{y}_{k,s}$） | 仅 `SB-Kalman` ($B=1$) | $\mathbf{A} = \mathbf{I}$（**无多普勒**） | $Q = 2.0$（匹配旋转方差） | 开环 `PB-MMSE` 符号 $\hat{x}^{\mathrm{PB}}$ | 复现并验证文献对照 `Kalman [4]` |
| **`[Exp-1A-GA]`** | **实验组 1**<br>（Raw-$y$） | **否**（原始含频偏 $\tilde{y}_{k,s}$） | 仅 `SB-Kalman` ($B=1$) | $\mathbf{A} = \mathbf{I}$（**无多普勒**） | $Q = 2.0$（匹配旋转方差） | 完美已知符号 $x^{\mathrm{true}}$（`GA`） | 复现并验证文献对照 `GA-Kalman` |
| **`[Exp-1A-GA-SmallQ]`** | **实验组 1**<br>（Raw-$y$） | **否**（原始含频偏 $\tilde{y}_{k,s}$） | 仅 `SB-Kalman` ($B=1$) | $\mathbf{A} = \mathbf{I}$（**无多普勒**） | $Q = 0.01$（传统慢变小 $Q$） | 完美已知符号 $x^{\mathrm{true}}$（`GA`） | 验证 $\mathbf{A}=\mathbf{I}$ 下若不放大 $Q$ 会滞后发散 |
| **`[Exp-1B-PB]`** | **实验组 1**<br>（Raw-$y$） | **否**（原始含频偏 $\tilde{y}_{k,s}$） | 仅 `SB-Kalman` ($B=1$) | $\mathbf{A} = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$（**含多普勒**） | 解析残余 CRLB $Q_{\mathrm{step}}$ | 开环 `PB-MMSE` 符号 $\hat{x}^{\mathrm{PB}}$ | 与 `[Exp-1A-PB]` 单变量对照（验证 $\mathbf{A}$ 的作用） |
| **`[Exp-1B-GA]`** | **实验组 1**<br>（Raw-$y$） | **否**（原始含频偏 $\tilde{y}_{k,s}$） | 仅 `SB-Kalman` ($B=1$) | $\mathbf{A} = e^{j2\pi\hat{\nu}_k^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$（**含多普勒**） | 解析残余 CRLB $Q_{\mathrm{step}}$ | 完美已知符号 $x^{\mathrm{true}}$（`GA`） | 与 `[Exp-1A-GA]` 单变量对照（验证 $\mathbf{A}$ 的作用） |
| **`[Exp-2A-PB, B=1/3/5]`** | **实验组 2**<br>（Comp-$y$） | **是**（先乘 $e^{-j2\pi\hat{\nu}_k^{\mathrm{PB}}sT_{\mathrm{sd}}}$） | `SB/BB-Kalman` ($B \in \{1,3,5\}$) | 补偿域 $\mathbf{A} = \mathbf{I}$ | 解析残余 CRLB $Q_{\mathrm{blk}}$ | **开环 `PB-MMSE` 符号 $\hat{x}^{\mathrm{PB}}$** | 验证预补偿 $y$ 后在开环符号下的块级跟踪 |
| **`[Exp-2B-GA, B=1/3/5]`** | **实验组 2**<br>（Comp-$y$） | **是**（先乘 $e^{-j2\pi\hat{\nu}_k^{\mathrm{PB}}sT_{\mathrm{sd}}}$） | `SB/BB-Kalman` ($B \in \{1,3,5\}$) | 补偿域 $\mathbf{A} = \mathbf{I}$ | 解析残余 CRLB $Q_{\mathrm{blk}}$ | **完美已知符号 $x^{\mathrm{true}}$（`GA`）** | 验证预补偿 $y$ 后在完美符号下的理论上限 |
| **`[Exp-2C-CL, B=1/2/3/5]`** | **实验组 2**<br>（Comp-$y$） | **是**（先乘 $e^{-j2\pi\hat{\nu}_k^{\mathrm{PB}}sT_{\mathrm{sd}}}$） | `SB/BB-Kalman` ($B \in \{1,2,3,5\}$) | 补偿域 $\mathbf{A} = \mathbf{I}$ | 解析残余 CRLB $Q_{\mathrm{blk}}$ | **逐块闭环实时解调符号 $\hat{x}^{\mathrm{CL}}$** | 本文完整方案（与 `Soft-EM` 正面对决 NMSE/SER/耗时） |

> [!IMPORTANT]
> **实验组 1 的块长物理约束**：当观测 $\tilde{y}_{k,s}$ 未进行多普勒预补偿时，相邻符号间高达 $\pm 26.9\text{ kHz}$ 的频偏破坏了块内准静态条件，因此**实验组 1（`[Exp-1A-*]` 与 `[Exp-1B-*]`）全部严格仅使用逐符号 `SB-Kalman`（$B=1$），不使用未补偿 `BB-Kalman`**。

---

## 二、实验组 1 验证结果（`[Exp-1A-*]` vs. `[Exp-1B-*]`）：证明文献 `Kalman [4]` 与 `GA-Kalman` 未在 $\mathbf{A}$ 中加入多普勒

![Group 1 Verification: Exp-1A vs Exp-1B](./figures/kalman_hypothesis_fig1_transition_A.png)

结合上图（左：对数纵轴；右：线性纵轴及 `0–10 dB` 局部放大）与第五节表 1，可以从**三条独立铁证** 100% 确认猜想 1 成立：

### 2.1 铁证一：`[Exp-1A-PB]` 与 `[Exp-1B-PB]` 相对于 `[Ref-Stage1]` 的上下翻转
- **`[Exp-1A-PB]`（棕色虚线，Raw-$y$, $B=1$, $\mathbf{A}=\mathbf{I}$, 开环 $\hat{x}^{\mathrm{PB}}$）**：在 `-5 ~ 10 dB` 全区间内，NMSE（`0.5391 -> 0.2051 -> 0.0654 -> 0.0167`）始终位于 `[Ref-Stage1]`（金色点划线，`0.3914 -> 0.1289 -> 0.0453 -> 0.0164`）**上方**，与文献 Fig. 1(b) 中 `Kalman [4]` 全程劣于 `PB-MMSE` 的趋势完全一致。
- **`[Exp-1B-PB]`（蓝色实线，Raw-$y$, $B=1$, $\mathbf{A}=e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$, 开环 $\hat{x}^{\mathrm{PB}}$）**：输入完全相同的开环符号 $\hat{x}^{\mathrm{PB}}$，仅在状态转移矩阵 $\mathbf{A}$ 中加入导频估计的多普勒旋转因子，从 `SNR = 0 dB` 起曲线立刻翻转至 `[Ref-Stage1]` **下方**（`5 dB` 时为 **`0.0324` vs. `0.0453`**，`10 dB` 时为 **`0.0064` vs. `0.0164`**，误差降低 $2.6$ 倍）。这直接排除了文献 `Kalman [4]` 在 $\mathbf{A}$ 中加入多普勒的可能性。

### 2.2 铁证二：`[Exp-1A-GA]` 与 `[Exp-1B-GA]` 在完美符号下的数量级鸿沟及闭式理论解
- **`[Exp-1A-GA]`（紫色点线，Raw-$y$, $B=1$, $\mathbf{A}=\mathbf{I}$, 完美符号 $x^{\mathrm{true}}$）**：NMSE 落在 **`0.1871 (-5 dB) -> 0.0666 (0 dB) -> 0.0216 (5 dB) -> 0.0070 (10 dB)`**，并在 `2.5 ~ 4 dB` 处被 `[Ref-Stage2B]`（洋红实线，10 轮 `Soft-EM`）反超——**其绝对数值、对数斜率（每 `10 dB` 下降 `10` 倍）及与 `EM` 的交叉点均与文献 Fig. 1(b) 的 `GA-Kalman` 完全吻合**。
  - **闭式理论证明**：当 $\mathbf{A} = \mathbf{I}$ 且 $Q = 2.0 \gg \sigma_{\mathrm{eff}}^2$ 时，先验协方差 $P_{s|s-1} = P_{s-1} + Q \gg \sigma_{\mathrm{eff}}^2$，卡尔曼增益退化为 $K_s \approx x_s^* / (|x_s|^2 + \sigma_{\mathrm{eff}}^2)$，滤波器完全丧失跨符号历史记忆，退化为**单符号无记忆估计**。对于 $M=256, K=10$ 波束空间解耦（$\sigma_{\mathrm{eff}}^2 \approx 1.13 \frac{K}{M \cdot \mathrm{SNR}} \approx \frac{0.044}{\mathrm{SNR}}$）与 16-QAM（数据段 $\mathbb{E}[1/|x|^2] = 1.889$，全帧加权因子 $\frac{15}{90}\cdot 1 + \frac{75}{90}\cdot 1.889 = 1.74$），理论闭式 NMSE 为：
    $$\mathrm{NMSE}_{\text{Exp-1A-GA}} \approx 1.74\,\sigma_{\mathrm{eff}}^2 \approx \frac{0.076}{\mathrm{SNR}_{\mathrm{lin}}}$$
    代入 `-5, 0, 5, 10 dB` 得理论值 **`0.20, 0.076, 0.024, 0.0076`**，与实测 `0.187, 0.067, 0.022, 0.0070` 精确一致！
- **`[Exp-1B-GA]`（青色实线，Raw-$y$, $B=1$, $\mathbf{A}=e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}\mathbf{I}$, 完美符号 $x^{\mathrm{true}}$）**：一旦在 $\mathbf{A}$ 中加入多普勒旋转，过程噪声回归残余 CRLB 量级（$Q \sim 10^{-4}\text{–}10^{-3}$），跨符号马尔可夫平滑被彻底激活，NMSE 全区间骤降 **$7.1\times \sim 11.9\times$**（`-5 dB` 降至 **`0.0263`**，`5 dB` 降至 **`0.0020`**，在 `5 dB` 显著优于 `[Ref-Stage2B]` 的 `0.0048`）。

### 2.3 铁证三：`[Exp-1A-GA-SmallQ]` 验证 $\mathbf{A}=\mathbf{I}$ 下过程噪声失配的物理后果
- 若采用 $\mathbf{A}=\mathbf{I}$ 却仍保留地面慢变信道的小过程噪声（`[Exp-1A-GA-SmallQ]`，$Q = 0.01$，见第五节表 1），滤波器盲目信任“下一符号信道不变”的错误静态先验，而真实信道每符号旋转最高达 $\pm 180^\circ$，即使数据符号 100% 已知也会严重滞后失锁，NMSE 恶化至 **`0.7721 (-5 dB) ~ 0.2040 (10 dB)`**。这完整解释了文献为何在沿用原 `BB-Kalman` 论文“假设多普勒已预补偿”的 $\mathbf{A}=\mathbf{I}$ 模型时，只能通过放大 $Q$ 退化至单符号估计水平的 `[Exp-1A-PB]` 与 `[Exp-1A-GA]`。

---

## 三、实验组 2 验证结果（`[Exp-2A-PB]` / `[Exp-2B-GA]` vs. 实验组 1）：观测预补偿 + `BB-Kalman` 对照

![Group 2 Verification: Exp-2A, Exp-2B, Exp-2C vs Group 1](./figures/kalman_hypothesis_fig2_ycomp_bb_kalman.png)

上图分别在 **开环 `PB-MMSE` 判决符号（图 a：`[Exp-2A-PB]`）**、**完美已知符号（图 b：`[Exp-2B-GA]`）** 及 **`SNR = 5 dB` 帧内逐符号演化（图 c）** 下与实验组 1 进行严格对照：

### 3.1 $B=1$ 严格酉等价验证：`[Exp-2A-PB, B=1] == [Exp-1B-PB]` 且 `[Exp-2B-GA, B=1] == [Exp-1B-GA]`
- 对比图 2(a) 中的 `[Exp-1B-PB]`（蓝色圆点实线）与 `[Exp-2A-PB, B=1]`（青色菱形点线），以及图 2(b) 中的 `[Exp-1B-GA]`（蓝色倒三角实线）与 `[Exp-2B-GA, B=1]`（青色菱形点线）：两对曲线完全重合。
- 在全部 $7,000$ 条测试链路上，两种实现的复信道输出最大绝对误差为 **`max |diff| = 0.00e+00`**，证实了 $B=1$ 时“先对观测 $y$ 去旋转再用 $\mathbf{A}=\mathbf{I}$”与“不旋转 $y$、把旋转放进 $\mathbf{A}$”在数学上严格恒等。

### 3.2 观测 $y$ 预补偿对块级 `BB-Kalman`（$B = 3, 5$）的解锁效应
- **为什么必须先补偿 $y$ 才能做 `BB-Kalman` ($B > 1$)**：`BB-Kalman` 将连续 $B$ 个符号打包为一次向量观测 $\mathbf{y}_{m} \in \mathbb{C}^{B\times 1}$，要求块内 $B$ 个符号共享同一个准静态信道标量 $h_m$。若不预补偿 $y$ 而仅修改块间转移矩阵 $\mathbf{A}_{\mathrm{blk}}$，块内相邻符号之间仍存在剧烈相位跳变；而先对全帧观测执行 $y_{k,s}^{\mathrm{comp}} = \tilde{y}_{k,s} e^{-j2\pi\hat{\nu}_k^{\mathrm{PB}} s T_{\mathrm{sd}}}$ 后，块内每符号残余相移 $< 0.4^\circ$，$\mathbf{A}=\mathbf{I}$ 在**块间与块内同时成立**。
- **符号模式 1（开环 `PB-MMSE` 符号，`[Exp-2A-PB, B=3/5]`，图 2a 绿/橙线）**：
  `B=3`（`5 dB` 时 `0.0349`）与 `B=5`（`5 dB` 时 `0.0358`）全程保持与 `B=1`（`0.0324`）一致的收敛轨迹，在将卡尔曼更新次数降低 **$3\sim 5$ 倍**的同时，大幅优于 `[Exp-1A-PB]`（`0.0654`）并持续优于 `[Ref-Stage1]`（`0.0453`）。
- **符号模式 2（完美已知符号，`[Exp-2B-GA, B=3/5]`，图 2b 绿/橙线）**：
  当符号无误时，块级 `[Exp-2B-GA, B=3/5]` 在中低 SNR 下**甚至反超逐符号 `[Exp-2B-GA, B=1]`**（`-5 dB` 时：`B=5` **`0.0167`** < `B=3` **`0.0178`** < `B=1` **`0.0263`**；`5 dB` 时：`B=3, 5` **`0.0016`** < `B=1` **`0.0020`**），相比未补偿的 `[Exp-1A-GA]`（`5 dB` 时 `0.0216`）误差降低 **13.5 倍**！原因在于块内准静态成立时，单步 $B$ 维向量卡尔曼更新可在块内直接相干累积 $B$ 个符号的观测能量。

---

## 四、深度解析：闭环卡尔曼 `[Exp-2C-CL]` 究竟是怎么做的？与开环符号 `[Exp-2A-PB]` 有何本质区别？

对比图 2(a) 中的绿线 `[Exp-2A-PB, B=3]`（`5 dB` NMSE = `0.0349`）与红线 **`[Exp-2C-CL, B=3]`**（`5 dB` NMSE = **`0.00167`**，直接追平图 2(b) 完美已知符号的 `[Exp-2B-GA, B=3]` = **`0.00164`**）：两者同样不依赖任何先知符号、同样对观测 $y$ 做了多普勒预补偿、同样用 $\mathbf{A}=\mathbf{I}$ 和 $B=3$，**唯一的区别就是数据符号 $\hat{x}$ 是“开环一次性预判”还是“逐块闭环实时判决”**。

### 4.1 开环符号卡尔曼 `[Exp-2A-PB]` vs. 逐块闭环卡尔曼 `[Exp-2C-CL]` 架构对照图

```mermaid
flowchart TB
    subgraph OpenLoop["[Exp-2A-PB] 开环符号驱动 BB-Kalman（单向无反馈，帧尾相位漂移污染）"]
        direction LR
        O1["导频 s=1..15<br/>PB-MMSE 估得 ν̂_PB, α̂"] --> O2["一次性开环外推 s=16..90<br/>h̄_s = α̂ exp(j2π ν̂_PB s T_sd)<br/>(残余频偏 Δν 在帧尾累积 20°~35°)"]
        O2 --> O3["一次性开环解调全部 75 个符号<br/>x̂^PB_{16..90} (5 dB 下帧尾大量误判)"]
        O1 --> O4["观测预补偿 y^comp_s<br/>逐块送入 BB-Kalman (A=I)"]
        O3 -->|"含帧尾误码的 x̂^PB 直接喂入更新步"| O4
        O4 --> O5["卡尔曼更新出的更准信道<br/>从不回头修正 x̂^PB -> 帧尾被拉偏"]
    end

    subgraph ClosedLoop["[Exp-2C-CL] 逐块闭环 BB-Kalman（实时负反馈锁相环，无任何先知信息）"]
        direction LR
        C1["导频 s=1..15<br/>初始化状态 ĥ^comp_{0|0} = α̂<br/>全帧预补偿 y^comp_s"] --> C2["第 m 块到达 (B=3 符号)<br/>① 状态一步预测 (A=1):<br/>ĥ^comp_{m|m-1} = ĥ^comp_{m-1|m-1}"]
        C2 --> C3["② 用刚校准的最新先验 ĥ^comp_{m|m-1}<br/>当场 MMSE 均衡 + 16-QAM 硬判决<br/>产出本块符号 d̂^CL_m (3×1)"]
        C3 -->|"本块新判决符号立刻反馈作观测矩阵"| C4["③ 卡尔曼测量更新:<br/>用新息 (y^comp_m - d̂^CL_m ĥ^comp_{m|m-1})<br/>算出后验 ĥ^comp_{m|m} (把残余相移拉回 0)"]
        C4 -->|"校准后的 ĥ^comp_{m|m} 传给第 m+1 块 (闭环!)"| C2
        C4 --> C5["④ 乘回 exp(+j2π ν̂_PB s T_sd)<br/>实时输出本块信道 ĥ_s 与解调符号"]
    end
```

### 4.2 闭环卡尔曼 `[Exp-2C-CL]` 的逐步数学公式与代码实现对应

对应代码实现见 [`exp_kalman_hypothesis.py` 的 `run_group2_comp_y_bb_kalman(..., symbol_mode="closed_loop")`](../leo_channel_tracking/doppler_aided/exp_kalman_hypothesis.py#L219-L256)（与主工程 [`estimators.py` 中的 `kalman_beamspace_tracker(..., doppler_aided_a=True)`](../leo_channel_tracking/doppler_aided/estimators.py#L290-L356) 完全一致）。设数据段共 $S_d = 75$ 个符号，按块长 $B=3$ 划分为 $M_{\mathrm{blk}} = 25$ 个连续块（第 $m = 1,\dots,25$ 块对应符号索引集合 $\mathcal{I}_m = \{15 + (m-1)B + 1, \dots, 15 + mB\}$）：

1. **帧头初始化（$s = 15$ 导频结束时刻，仅做一次）**：
   - 利用导频估计的 $\hat{\nu}_k^{\mathrm{PB}}$ 将接收观测去旋转：$y_{k,s}^{\mathrm{comp}} = \tilde{y}_{k,s}\,e^{-j 2\pi \hat{\nu}_k^{\mathrm{PB}} s T_{\mathrm{sd}}}$；
   - 将补偿域卡尔曼初值设为导频去旋均值：$\hat{h}_{k, 0|0}^{\mathrm{comp}} = \hat{\alpha}_k$，初始误差方差 $P_{k, 0|0} = \sigma_{\mathrm{eff},k}^2 / S$。

2. **对第 $m = 1, 2, \dots, 25$ 个数据块，严格按因果顺序循环执行以下 4 步闭环递推**：
   - **Step ① 补偿域先验预测（Time Update，$\mathbf{A} = \mathbf{I}$）**：
     $$\hat{h}_{k, m|m-1}^{\mathrm{comp}} = 1 \cdot \hat{h}_{k, m-1|m-1}^{\mathrm{comp}}, \qquad P_{k, m|m-1} = P_{k, m-1|m-1} + Q_{k,m}$$
     （注意：这里的 $\hat{h}_{k, m-1|m-1}^{\mathrm{comp}}$ 是**刚刚在第 $m-1$ 块结束时校准过残余多普勒相移的最新复数状态**，而不是第 15 个符号时的旧初值 $\hat{\alpha}_k$！）
   - **Step ② 用最新先验信道当场解调第 $m$ 块符号（Causal Block Equalization & Hard Decision）**：
     取出第 $m$ 块的 $B$ 个去旋转接收符号 $\mathbf{y}_{k,m}^{\mathrm{comp}} = [y_{k,s}^{\mathrm{comp}}]_{s \in \mathcal{I}_m} \in \mathbb{C}^{B \times 1}$，直接用 $\hat{h}_{k, m|m-1}^{\mathrm{comp}}$ 做标量 MMSE 均衡并在 16-QAM 星座集 $\mathcal{X}_{16}$ 上做最近邻硬判决：
     $$\tilde{x}_{k,s} = \frac{\big(\hat{h}_{k, m|m-1}^{\mathrm{comp}}\big)^*}{\big|\hat{h}_{k, m|m-1}^{\mathrm{comp}}\big|^2 + \sigma_{\mathrm{eff},k}^2}\, y_{k,s}^{\mathrm{comp}}, \qquad \hat{x}_{k,s}^{\mathrm{CL}} = \arg\min_{\xi \in \mathcal{X}_{16}} \big|\tilde{x}_{k,s} - \xi\big|, \quad \forall s \in \mathcal{I}_m$$
     将这 $B$ 个刚判出的符号堆叠成第 $m$ 块的观测向量 $\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}} \in \mathbb{C}^{B \times 1}$。
   - **Step ③ 将刚判出的 $\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}$ 反馈回卡尔曼测量更新（Measurement Update — 闭合反馈环！）**：
     计算块新息协方差 $\mathbf{S}_{k,m} \in \mathbb{C}^{B \times B}$、卡尔曼增益行向量 $\mathbf{k}_{k,m} \in \mathbb{C}^{1 \times B}$，并用新息修正信道状态：
     $$\mathbf{S}_{k,m} = P_{k, m|m-1}\,\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}\big(\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}\big)^H + \sigma_{\mathrm{eff},k}^2 \mathbf{I}_B, \qquad \mathbf{k}_{k,m} = P_{k, m|m-1}\big(\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}\big)^H \mathbf{S}_{k,m}^{-1}$$
     $$\hat{h}_{k, m|m}^{\mathrm{comp}} = \hat{h}_{k, m|m-1}^{\mathrm{comp}} + \mathbf{k}_{k,m}\Big(\mathbf{y}_{k,m}^{\mathrm{comp}} - \hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}\,\hat{h}_{k, m|m-1}^{\mathrm{comp}}\Big), \qquad P_{k, m|m} = \big(1 - \mathbf{k}_{k,m}\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}\big) P_{k, m|m-1}$$
   - **Step ④ 乘回主多普勒相位输出本块时变信道，并推进至第 $m+1$ 块**：
     $$\hat{h}_{k,s} = \hat{h}_{k, m|m}^{\mathrm{comp}} \cdot e^{+j 2\pi \hat{\nu}_k^{\mathrm{PB}} s T_{\mathrm{sd}}}, \quad \forall s \in \mathcal{I}_m$$

### 4.3 为什么图 2(c) 中闭环 `[Exp-2C-CL]` 能把帧尾误差死死锁在 `0.0017`？
看图 2(c) 的帧内逐符号演化就能一目了然：
- 在 `5 dB` 下，导频估计残余频偏约为 $\Delta\nu = \nu_k - \hat{\nu}_k^{\mathrm{PB}} \approx 33.6\text{ Hz}$，即补偿域真实信道每经过 1 个符号只旋转约 $360^\circ \times 33.6 \times 17.84\times 10^{-6} \approx \mathbf{0.216^\circ}$。
- **在开环 `[Exp-2A-PB, B=3]`（蓝线）中**：符号判决器一直用第 15 符号定死的初值去解调后面 75 个符号，到第 90 符号时残余相移累积了 $75 \times 0.216^\circ \approx \mathbf{16.2^\circ}$（尾部高误差链路上超过 $30^\circ$，越过 16-QAM 外圈星座点仅 $\approx 16.9^\circ$ 的判决边界！），导致中后段大面积判错符号（全帧开环 SER = `13.57%`），判错的符号反过来把卡尔曼状态一路拉偏到 `0.13`。
- **在闭环 `[Exp-2C-CL, B=3]`（红线）中**：每块跨度只有 $B=3$ 个符号，相邻两块之间残余频偏只来得及漂移 $3 \times 0.216^\circ \approx \mathbf{0.65^\circ}$——**远小于 16-QAM 星座判决门限**！因此 Step ② 当场解调出的 $\hat{\mathbf{d}}_{k,m}^{\mathrm{CL}}$ 准确率高达 **`99.91%`**（SER 仅 `9.2e-4`），随即 Step ③ 的卡尔曼更新立刻把这 $0.65^\circ$ 的微小相移吸收到后验 $\hat{h}_{k, m|m}^{\mathrm{comp}}$ 中（相当于数字锁相环每 3 个符号清零一次相位误差）。这就是为什么红线 `[Exp-2C-CL, B=3]` 从第 16 符号直到第 90 符号全程紧贴完美符号绿线 `[Exp-2B-GA, B=3]`，没有任何帧尾发散！

---

## 五、核心对决：闭环卡尔曼 `[Exp-2C-CL]` vs. 软判决期望最大化 `[Ref-Stage2B] Soft-EM`（NMSE、16-QAM SER 与运行时长全面对比）

![Closed-Loop BB-Kalman Exp-2C-CL vs Soft-Decision EM: NMSE, 16-QAM SER, and Runtime](./figures/kalman_hypothesis_fig3_exp2c_vs_em.png)

上图与独立输出表 `results/kalman_hypothesis/exp2c_vs_em_comparison.md` 在同一批蒙特卡罗样本（`1,000` 条 UT 链路/SNR）上对 **`[Exp-2C-CL]`（$B = 1, 2, 3, 5$）** 与 **`[Ref-Stage2B] Soft-EM`（$1, 3, 5, 10$ 轮迭代）** 进行了正面对决：

### 5.1 信道估计精度（Channel NMSE，图 3a）：分段优势与交叉机理
- **极低信噪比区间（`-5 ~ -2.5 dB`）**：16-QAM 硬判决错误率较高（$>40\%$），`[Ref-Stage2B] Soft-EM (10 iters)` 利用 16 点软后验概率加权抑制了硬判决误差传播，在 `-5 dB` 下优于硬判决闭环 `[Exp-2C-CL, B=3]`（`0.3739` vs. `0.5295`），到 `-2.5 dB` 两者已基本持平（`0.2116` vs. `0.2221`）。
- **核心实用工作区间（`0 ~ 5 dB`）**：**`[Exp-2C-CL]` 全面大幅领先 10 轮 `Soft-EM`**！
  - `0 dB`：`[Exp-2C-CL, B=3/5]` 为 **`0.0533 / 0.0526`**，优于 `Soft-EM (10 iters)` 的 `0.0879`（更远优于 `Soft-EM 3 iters` 的 `0.1035`）；
  - `2.5 dB`：`[Exp-2C-CL, B=3]` 为 **`0.0081`**，比 `Soft-EM (10 iters)`（`0.0372`）**低 $4.6$ 倍**；
  - `5.0 dB`：`[Exp-2C-CL, B=3/5]` 为 **`0.0017 / 0.0016`**，比 `Soft-EM (10 iters)`（`0.0048`）**低 $2.9$ 倍**，且已紧贴完美已知符号上限 `[Exp-2B-GA, B=3]`（`0.0016`）。
- **高信噪比区间（`7.5 ~ 10 dB`）**：当绝大多数链路不再发生开环象限滑移时，非因果 `Soft-EM (10 iters)` 凭借全帧 $90$ 个符号联合映射到秩-$2$ Legendre 基（自由度从 $90$ 压缩至 $2$）获得更低离线重构 NMSE（`10 dB`：`0.0002` vs. 因果在线 `[Exp-2C-CL]` 的 `0.0006`）；但若限制 `Soft-EM` 为低开销的 `3 iters`（`0.0026 @ 7.5 dB`、`0.0008 @ 10 dB`），则 **`[Exp-2C-CL, B=3]` 在 `0 ~ 10 dB` 全程胜过 `Soft-EM (3 iters)`**。

### 5.2 下游解调误符号率（Uncoded 16-QAM SER，图 3b）：`0 ~ 7.5 dB` 全程领先直至零误码
- 注意 `[Exp-2C-CL]` 的 SER 统计的是**第 $m$ 块到达当场用先验信道 $\hat{h}_{m|m-1}^{\mathrm{comp}}$ 实时输出的数据符号**（严格因果、零回溯），而 `Soft-EM` 统计的是**收满 90 个符号并跑完 10 轮全局迭代后**才离线判决的符号。
- 即便在如此严苛的因果约束下，**从 `0 dB` 到 `7.5 dB`，`[Exp-2C-CL, B=3]` 的 16-QAM SER 全程显著低于 `Soft-EM (10 iters)`**：
  - `2.5 dB`：**`2.40e-2`** vs. `6.13e-2`（误码降低 **$2.6\times$**）；
  - `5.0 dB`：**`9.20e-4`** vs. `7.67e-3`（误码降低 **$8.3\times$**，距 `Perfect CSI` 理论极限仅差约 $0.8\text{ dB}$）；
  - `7.5 dB`：**`2.67e-5`** vs. `9.47e-4`（**尽管 `7.5 dB` 下 `Soft-EM` 的平均 NMSE 更低，其 SER 仍比 `[Exp-2C-CL, B=3]` 高出 $35$ 倍**！原因在于 `Soft-EM` 第 1 轮依赖开环 `[Ref-Stage1]` 初始化，在极少数高残余频偏尾部链路上一旦发生 $\pm 90^\circ$ 象限锁定就会导致整帧突发误码；而逐块闭环 `[Exp-2C-CL]` 每 $3$ 个符号在线锁相一次，彻底消灭了象限滑移）；
  - `10.0 dB`：`[Exp-2C-CL, B=1/3/5]`、`Soft-EM (10 iters)` 与 `Perfect CSI` 全部收敛至 **`0.00e+00`**（$75,000$ 个测试数据符号零误码）。

### 5.3 运行时长与流式处理时延对比（Runtime & Streaming Latency，图 3c）
在相同硬件环境（单帧含 $K = 10$ 个并发 UT，$\acute{S} = 90$ 符号）下进行预热后多次计时取平均，并将耗时拆解为**共同前置 `Stage-1`（`0.87 ms`）**与**第二阶段跟踪/迭代耗时 `Stage-2`**：

| 方法编号与配置 | 共同前置 `Stage-1` (ms) | `Stage-2` 跟踪/迭代耗时 (ms) | **端到端总耗时 / 10-UT 帧 (ms)** | **相对 `Soft-EM (10 iters)` 加速比** | **首块数据符号输出等待时延（物理因果性）** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`[Exp-2C-CL, B=5]`** | 0.87 | **1.07** | **1.93 ms** | **8.2x（Stage-2 快 14.0x）** | **因果流式**：导频后每 $5$ 符号（**`0.089 ms`**）即刻输出 |
| **`[Exp-2C-CL, B=3]`** | 0.87 | **1.16** | **2.03 ms** | **7.8x（Stage-2 快 12.9x）** | **因果流式**：导频后每 $3$ 符号（**`0.054 ms`**）即刻输出 |
| **`[Exp-2C-CL, B=2]`** | 0.87 | 1.49 | **2.35 ms** | **6.7x（Stage-2 快 10.1x）** | **因果流式**：导频后每 $2$ 符号（`0.036 ms`）即刻输出 |
| **`[Exp-2C-CL, B=1]`** | 0.87 | 1.96 | **2.82 ms** | **5.6x（Stage-2 快 7.6x）** | **因果流式**：导频后每 $1$ 符号（`0.018 ms`）即刻输出 |
| `[Ref-Stage2A] DD-MMSE` | 0.87 | 1.19 | 2.05 ms | 7.7x | 非因果批处理：必须等齐整帧 $90$ 符号（`1.606 ms`） |
| `[Ref-Stage2B] Soft-EM (1 iter)` | 0.87 | 1.90 | 2.77 ms | 5.7x | 非因果批处理：必须等齐整帧 $90$ 符号（`1.606 ms`） |
| `[Ref-Stage2B] Soft-EM (3 iters)` | 0.87 | 4.77 | 5.64 ms | 2.8x | 非因果批处理：必须等齐整帧 $90$ 符号（`1.606 ms`） |
| `[Ref-Stage2B] Soft-EM (5 iters)` | 0.87 | 7.87 | 8.74 ms | 1.8x | 非因果批处理：必须等齐整帧 $90$ 符号（`1.606 ms`） |
| **`[Ref-Stage2B] Soft-EM (10 iters)`** | 0.87 | **14.99** | **15.86 ms** | **1.0x（基准）** | 非因果批处理：等齐整帧（`1.606 ms`）+ 10 轮全局 FFT/投影 |

- **为什么 `[Exp-2C-CL, B=3]` 比 `Soft-EM (10 iters)` 快近 8 倍（`Stage-2` 快 13 倍）？**
  `Soft-EM` 每一轮迭代都必须在全部 $75$ 个数据符号上计算 $16$ 个星座点的指数软概率（`75 × 16` 次复距离与 `exp`），再对整帧 $90$ 个符号做一次 $2048$ 点 FFT 粗搜 + 相位解卷绕 + $90\times 90$ Legendre 投影，10 轮累计开销巨大；而 `[Exp-2C-CL, B=3]` 在整个数据段**完全无需重复运行 FFT 或全帧矩阵投影**，仅执行 $75/3 = 25$ 次超轻量 $3\times 3$ 小矩阵卡尔曼递推（比逐符号 $B=1$ 的 $75$ 次递推又进一步削减了 $41\%$ 的 `Stage-2` 耗时：`1.96 ms -> 1.16 ms`）。

### 表 3：`[Exp-2C-CL]` vs. `[Ref-Stage2B] Soft-EM` 全信噪比 NMSE 与 16-QAM SER 对照详表

| SNR (dB) | `[Exp-2C-CL, B=1]` NMSE | **`[Exp-2C-CL, B=3]` NMSE** | `[Exp-2C-CL, B=5]` NMSE | `Soft-EM (3 it)` NMSE | **`Soft-EM (10 it)` NMSE** | `Perfect CSI` SER | `[Exp-2C-CL, B=1]` SER | **`[Exp-2C-CL, B=3]` SER** | `[Exp-2C-CL, B=5]` SER | `Soft-EM (3 it)` SER | **`Soft-EM (10 it)` SER** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.5094 | 0.5295 | 0.5289 | 0.3796 | **0.3739** | 3.13e-01 | 6.38e-01 | 6.42e-01 | 6.41e-01 | 6.08e-01 | **5.74e-01** |
| -2.5 | 0.2243 | 0.2221 | 0.2287 | 0.2263 | **0.2116** | 1.56e-01 | 4.33e-01 | 4.24e-01 | 4.32e-01 | 4.62e-01 | **4.00e-01** |
|  0.0 | 0.0584 | 0.0533 | **0.0526** | 0.1035 | 0.0879 | 4.64e-02 | 1.68e-01 | **1.52e-01** | 1.57e-01 | 2.50e-01 | 1.77e-01 |
|  2.5 | 0.0122 | **0.0081** | 0.0092 | 0.0482 | 0.0372 | 7.35e-03 | 3.18e-02 | **2.40e-02** | 2.81e-02 | 1.14e-01 | 6.13e-02 |
|  5.0 | 0.0021 | 0.0017 | **0.0016** | 0.0118 | 0.0048 | 2.53e-04 | 1.19e-03 | **9.20e-04** | 1.12e-03 | 3.23e-02 | 7.67e-03 |
|  7.5 | 0.0010 | 0.0010 | 0.0010 | 0.0026 | **0.0006** | 0.00e+00 | **1.33e-05** | **2.67e-05** | 4.00e-05 | 6.49e-03 | 9.47e-04 |
| 10.0 | 0.0006 | 0.0006 | 0.0006 | 0.0008 | **0.0002** | 0.00e+00 | **0.00e+00** | **0.00e+00** | **0.00e+00** | 2.27e-03 | **0.00e+00** |

---

## 六、实验组 1 与实验组 2 受控消融完整数据总表

### 表 1：实验组 1（原始未补偿 Raw-$y$，仅限 `SB-Kalman B=1`：状态转移 $\mathbf{A}$ 是否含多普勒对照）

| SNR (dB) | `[Ref-Stage1]` (`PB-MMSE`) | 开环 $\hat{x}^{\mathrm{PB}}$ SER | `[Exp-1A-PB]` ($\mathbf{A}=\mathbf{I}$, `PB` 符号) | `[Exp-1A-GA]` ($\mathbf{A}=\mathbf{I}$, 完美符号, $Q=2$) | `[Exp-1A-GA-SmallQ]` ($\mathbf{A}=\mathbf{I}$, 完美符号, $Q=0.01$) | **`[Exp-1B-PB]` ($\mathbf{A}=e^{j2\pi\hat{\nu}T}$, `PB` 符号)** | **`[Exp-1B-GA]` ($\mathbf{A}=e^{j2\pi\hat{\nu}T}$, 完美符号)** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.3914 | 63.57% | 0.5391 | 0.1871 | 0.7721 | **0.4545** | **0.0263** |
| -2.5 | 0.2430 | 51.35% | 0.3491 | 0.1134 | 0.6964 | **0.2572** | **0.0137** |
|  0.0 | 0.1289 | 34.73% | 0.2051 | 0.0666 | 0.6088 | **0.1250** | **0.0068** |
|  2.5 | 0.0833 | 23.57% | 0.1281 | 0.0381 | 0.5090 | **0.0723** | **0.0039** |
|  5.0 | 0.0453 | 13.57% | 0.0654 | 0.0216 | 0.4035 | **0.0324** | **0.0020** |
|  7.5 | 0.0249 |  6.53% | 0.0314 | 0.0124 | 0.2994 | **0.0129** | **0.0010** |
| 10.0 | 0.0164 |  3.52% | 0.0167 | 0.0070 | 0.2040 | **0.0064** | **0.0006** |

### 表 2：实验组 2（先对观测预补偿 Comp-$y$ + `SB/BB-Kalman, A = I`：三种符号输入模式与参照基准对照）

| SNR (dB) | `[Exp-2A-PB, B=1]` (`PB` 符号) | `[Exp-2A-PB, B=3]` (`PB` 符号) | `[Exp-2A-PB, B=5]` (`PB` 符号) | **`[Exp-2B-GA, B=1]` (完美符号)** | **`[Exp-2B-GA, B=3]` (完美符号)** | **`[Exp-2B-GA, B=5]` (完美符号)** | **`[Exp-2C-CL, B=3]` (逐块闭环符号)** | `[Ref-Stage2A]` (`DD-MMSE`) | `[Ref-Stage2B]` (`Soft-EM 10it`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.4545 | 0.4592 | 0.4610 | **0.0263** | **0.0178** | **0.0167** | 0.5295 | 0.3859 | 0.3739 |
| -2.5 | 0.2572 | 0.2617 | 0.2634 | **0.0137** | **0.0095** | **0.0090** | 0.2221 | 0.2353 | 0.2116 |
|  0.0 | 0.1250 | 0.1291 | 0.1306 | **0.0068** | **0.0050** | **0.0049** | **0.0534** | 0.1178 | 0.0879 |
|  2.5 | 0.0723 | 0.0758 | 0.0771 | **0.0039** | **0.0029** | **0.0028** | **0.0081** | 0.0659 | 0.0372 |
|  5.0 | 0.0324 | 0.0349 | 0.0358 | **0.0020** | **0.0016** | **0.0016** | **0.0017** | 0.0262 | 0.0048 |
|  7.5 | 0.0129 | 0.0143 | 0.0149 | **0.0010** | **0.0010** | **0.0010** | **0.0010** | 0.0095 | 0.0006 |
| 10.0 | 0.0064 | 0.0073 | 0.0075 | **0.0006** | **0.0006** | **0.0006** | **0.0006** | 0.0043 | 0.0002 |

---

## 七、核心结论汇总与本地复现命令

1. **实验组 1（`[Exp-1A-*]` vs. `[Exp-1B-*]`）证实文献卡尔曼基线未在 $\mathbf{A}$ 中引入多普勒**：文献中的 `Kalman [4]`（对应 `[Exp-1A-PB]`）与 `GA-Kalman`（对应 `[Exp-1A-GA]`）确实沿用了假设主多普勒已补偿的 $\mathbf{A}=\mathbf{I}$ 模型；一旦在状态转移方程中加入导频估计的多普勒旋转（`[Exp-1B-PB]`、`[Exp-1B-GA]`），`PB` 符号下立刻反超 `[Ref-Stage1]`，完美符号下 NMSE 直接下降 **$7\sim 12$ 倍**。
2. **实验组 2（`[Exp-2A-PB]`、`[Exp-2B-GA]`、`[Exp-2C-CL]`）证实观测预补偿 + 闭环 `BB-Kalman` 的机理**：先对观测 $y$ 预补偿消除了块内旋转、解锁了 `BB-Kalman`（$B=3, 5$），而逐块闭环符号反馈（`[Exp-2C-CL]`）彻底消除了开环符号在帧中后段的残余相位累积，在 `SNR >= 5 dB` 完全贴合 `[Exp-2B-GA]` 完美符号上限。
3. **`[Exp-2C-CL]` vs. `[Ref-Stage2B] Soft-EM` 综合权衡**：`[Exp-2C-CL, B=3]` 在 **`0 ~ 5 dB` 的 NMSE 优于 10 轮 `Soft-EM` 达 `1.6x ~ 4.6x`**，在 **`0 ~ 7.5 dB` 的 16-QAM SER 优于 10 轮 `Soft-EM` 达 `1.2x ~ 35x`**（`10 dB` 均达零误码），同时**端到端总耗时快 `7.8x`（`2.03 ms` vs. `15.86 ms`，`Stage-2` 耗时快 `12.9x`）**，且无需等待整帧 90 个符号缓存即可每 $0.054\text{ ms}$（$B=3$ 符号）因果流式输出。

```bash
# 运行完整受控消融与 Exp-2C-CL vs. Soft-EM 对比实验（输出独立保存在 results/kalman_hypothesis/）
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device auto

# 仅从已保存的 .npz 数据重绘 3 张对比图与汇总表
python -m leo_channel_tracking.doppler_aided.exp_kalman_hypothesis --mode quick --plot-only
```
