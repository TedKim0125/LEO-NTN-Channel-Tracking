# 上行逐符号四维幅相 EKF 与各类信道跟踪/估计方法综合对比

在全部方法统一为**逐符号（Symbol-by-Symbol）**处理的 5 dB 配对仿真（1,000 条上行链路，300,000 比特）中，四维幅相 `EKF` 相比逐符号闭环线性 `DD-Kalman` 将整帧信道 NMSE 降低 **55.6%**（`0.000945` vs. `0.002126`），未编码 16-QAM BER 降低 **69.1%**（误比特数从 `97` 降至 `30`），SER 降低 **66.3%**（误符号数从 `89` 降至 `30`）；相比仅用 `PB-MMSE` 外推信道判决符号的 `PB-Kalman`，NMSE 降低 **34.3 倍**，SER 降低 **229 倍**；相比 10 轮非因果批处理 `Soft-EM`，NMSE 降低 **5.1 倍**，SER 降低 **19.2 倍**，且单帧端到端总耗时快 **4.44 倍**（`2.707 ms` vs. `12.020 ms`）。

## 一、十种配置综合对比（NMSE、16-QAM BER/SER 与单帧耗时）

[下载完整 CSV](ekf_tracking_comparison.csv) 可查看全部 10 种逐符号/批处理配置在 7 个信噪比下的指标、误码计数及 5 dB 耗时。`PB-Kalman`、`DD-Kalman`、`GA-Kalman` 与 `EKF` 全部按单符号因果一步预测判决，其中 `GA-Kalman` 与 `Perfect CSI` 仅作为理想已知信息参考基准，`EKF` 与 `DD-Kalman` 完全不接触任何真实信道或真实发送符号。

![上行逐符号信道跟踪、解调误码率与耗时综合对比](figures/ekf_tracking_comparison.png)

### 5 dB 核心结果汇总（CPU，每帧 10 个并发 UT）

| 方法 | 整帧信道 NMSE | 未编码 16-QAM BER | 未编码 16-QAM SER | 导频前端 (ms) | 跟踪/迭代 (ms) | 端到端总耗时 (ms) | 相对 `Soft-EM (10)` 加速比 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `PB-MMSE` | 0.045254 | 0.037143 | 0.135707 | 0.601 | — | 0.601 | — |
| `PB-Kalman` | 0.032407 | 0.026183 | 0.091613 | 0.601 | 2.651 | 3.252 | 3.70x |
| `DD-MMSE` | 0.026178 | 0.022427 | 0.080333 | 0.601 | 1.006 | 1.607 | 7.48x |
| `Soft-EM · 1 iter` | 0.025739 | 0.022157 | 0.079360 | 0.601 | 1.466 | 2.067 | 5.82x |
| `Soft-EM · 3 iters` | 0.011777 | 0.009520 | 0.032293 | 0.601 | 3.208 | 3.809 | 3.16x |
| `Soft-EM · 5 iters` | 0.007306 | 0.005617 | 0.018373 | 0.601 | 5.076 | 5.677 | 2.12x |
| `Soft-EM · 10 iters` | 0.004831 | 0.002673 | 0.007667 | 0.601 | 11.419 | 12.020 | 1.00x |
| `DD-Kalman` | 0.002126 | 0.000323 | 0.001187 | 0.601 | 2.552 | 3.153 | 3.81x |
| `GA-Kalman`（已知符号参考） | 0.001986 | 0.000197 | 0.000787 | — | — | — | — |
| **`EKF`（四维幅相扩展卡尔曼）** | **0.000945** | **0.000100** | **0.000400** | 0.601 | **2.106** | **2.707** | **4.44x** |

- **`-2.5 ~ 7.5 dB` 实用工作区间**：在全部实用无先知方法中，逐符号 `EKF` 持续取得最低的信道 NMSE（`-2.5 dB`: `0.1664`；`0 dB`: `0.0264`；`2.5 dB`: `0.0041`；`5 dB`: `0.000945`；`7.5 dB`: `0.000518`），并在 `2.5 ~ 5 dB` 下连 BER/SER 都低于固定导频频偏的理想 `GA-Kalman`。
- **`-5 dB` 极低信噪比区间**：`Soft-EM · 10 iters` 凭借 16 星座点软概率加权缓解了高硬判决误码（NMSE `0.3739` vs. `EKF` `0.4496` vs. `DD-Kalman` `0.5094`）。
- **`10 dB` 高信噪比区间**：`Soft-EM · 10 iters`、`DD-Kalman`、`GA-Kalman` 与 `EKF` 的观测误比特数均收敛至 **`0`**；`Soft-EM` 利用整帧 90 符号全局秩 2 Legendre 投影获得最低离线重构 NMSE（`0.000153`），而因果流式 `EKF`（`0.000305`）仍比线性 `DD-Kalman` / `GA-Kalman`（`0.000585`）低近一半。

## 二、逐符号在线跟踪器配对比较与帧内逐符号演化（`PB-Kalman` / `DD-Kalman` / `GA-Kalman` / `EKF`）

[配对结果 CSV](ekf_paired_comparison.csv) 记录了四种逐符号滤波器在同一批接收观测上的指标、误码计数以及 `EKF - DD-Kalman` 的整帧配对 Bootstrap（2,000 次重采样）95% 置信区间。

![逐符号 Kalman 与 EKF 信噪比扫描及 5 dB 帧内逐符号演化](figures/ekf_paired_comparison.png)

- **帧内逐符号（$1\dots 75$ 数据符号）演化机理（5 dB，下排三图）**：
  - 在第 1 个数据符号（帧内第 16 个 OFDM 符号）处，`PB-Kalman`、`DD-Kalman`、`GA-Kalman` 与 `EKF` 共享完全相同的导频外推一步先验。
  - `PB-Kalman`（棕色虚线）由于持续向测量更新喂入受帧尾相位漂移污染的开环 `PB-MMSE` 符号，从第 15 个数据符号之后逐符号 NMSE 从 `0.002` 单调恶化至帧尾的 `0.13`，帧尾 SER 飙升至 `> 25%`。
  - `DD-Kalman`（蓝色实线）通过逐符号闭环判决反馈实时锁定相位，整个 75 符号数据段与已知符号 `GA-Kalman`（绿色点线）紧密贴合，稳定在 `~0.002`。
  - `EKF`（朱红实线）进一步利用数据新息在线校准残余多普勒角速度 $\delta\omega_s$，使逐符号信道 NMSE 随符号推进**持续单调下降**（从首数据符号的 `0.0020` 一路收敛至第 75 个数据符号的 **`0.00052`**）！
- **5 dB 配对 Bootstrap 95% 置信区间（`EKF - DD-Kalman`）**：
  - $\Delta\mathrm{NMSE} = -1.18\times 10^{-3}$，95% CI 为 $[-1.45, -1.01]\times 10^{-3}$；
  - $\Delta\mathrm{BER} = -2.23\times 10^{-4}$，95% CI 为 $[-5.07, -0.60]\times 10^{-4}$；
  - $\Delta\mathrm{SER} = -7.87\times 10^{-4}$，95% CI 为 $[-1.71, -0.24]\times 10^{-3}$。

## 三、逐符号幅相 EKF 的五个核心递推方程

对应实现见 [`amplitude_phase_ekf`](../leo_channel_tracking/doppler_aided/residual_doppler.py)。先以导频估计 $\hat{\nu}^{\mathrm{PB}}$ 对接收信号去主频偏 $y_s^{\mathrm{comp}} = \tilde{y}_s e^{-j2\pi\hat{\nu}^{\mathrm{PB}}sT_{\mathrm{sd}}}$，在残余极坐标域定义四维实状态向量 $\mathbf{z}_s = [a_s, \dot{a}_s, \theta_s, \delta\omega_s]^T$（拆分为幅度子块 $\mathbf{z}_{a,s}=[a_s,\dot{a}_s]^T$ 与相位子块 $\mathbf{z}_{\theta,s}=[\theta_s,\delta\omega_s]^T$），状态转移矩阵为 $\mathbf{F}_s = \mathrm{blkdiag}(\mathbf{F}_{\mathrm{sub}}(D_s), \mathbf{F}_{\mathrm{sub}}(D_s))$，其中 $\mathbf{F}_{\mathrm{sub}}(D_s) = \begin{bmatrix}1 & D_s \\ 0 & 1\end{bmatrix}$（首步 $s=16$ 时 $D_{16}=(S+1)/2=8$，后续 $s=17\dots 90$ 均为逐符号步长 $D_s=1$）：

1. **状态一步预测**：$\hat{\mathbf{z}}_{s|s-1} = \mathbf{F}_s \hat{\mathbf{z}}_{s-1|s-1}$，对应去旋先验复信道 $\hat{h}_{s|s-1}^{\mathrm{comp}} = \hat{a}_{s|s-1}e^{j\hat{\theta}_{s|s-1}}$（先当场执行因果 MMSE 均衡与 16-QAM 硬判决产出 $\hat{x}_s$）；
2. **先验协方差预测**：$\mathbf{P}_{s|s-1} = \mathbf{F}_s \mathbf{P}_{s-1|s-1}\mathbf{F}_s^T + \mathbf{Q}_s$；
3. **雅可比线性化与卡尔曼增益**：将非线性观测 $h(\mathbf{z}_s, \hat{x}_s) = \hat{x}_s a_s e^{j\theta_s}$ 在先验点处投影到径向与切向正交基，等价观测 $u_s = y_s^{\mathrm{comp}} e^{-j\hat{\theta}_{s|s-1}} / \hat{x}_s$，径向/切向雅可比为 $\mathbf{H}_a = [1, 0]$、$\mathbf{H}_\theta = [\hat{a}_{s|s-1}, 0]$，观测方差 $R_{\mathrm{sym},s} = r / |\hat{x}_s|^2$，故：
   $$\mathbf{K}_{a,s} = \frac{\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T}{\mathbf{H}_a\mathbf{P}_{a,s|s-1}\mathbf{H}_a^T + R_{\mathrm{sym},s}}, \qquad \mathbf{K}_{\theta,s} = \frac{\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T}{\mathbf{H}_\theta\mathbf{P}_{\theta,s|s-1}\mathbf{H}_\theta^T + R_{\mathrm{sym},s}};$$
4. **状态后验测量更新**：$\hat{\mathbf{z}}_{a,s|s} = \hat{\mathbf{z}}_{a,s|s-1} + \mathbf{K}_{a,s}(\mathrm{Re}\{u_s\} - \hat{a}_{s|s-1})$，$\hat{\mathbf{z}}_{\theta,s|s} = \hat{\mathbf{z}}_{\theta,s|s-1} + \mathbf{K}_{\theta,s}\,\mathrm{Im}\{u_s\}$；
5. **后验误差协方差更新**：$\mathbf{P}_{a,s|s} = (\mathbf{I}_2 - \mathbf{K}_{a,s}\mathbf{H}_a)\mathbf{P}_{a,s|s-1}$，$\mathbf{P}_{\theta,s|s} = (\mathbf{I}_2 - \mathbf{K}_{\theta,s}\mathbf{H}_\theta)\mathbf{P}_{\theta,s|s-1}$，最后乘回 $e^{+j2\pi\hat{\nu}^{\mathrm{PB}}sT_{\mathrm{sd}}}$ 输出第 $s$ 符号时变信道并推进至符号 $s+1$。

## 四、复现命令

```bash
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode quick --device cpu --seed 42
python -m leo_channel_tracking.run_project --stage process_noise --mode quick --device cpu --seed 42
python -m leo_channel_tracking.run_project --stage kalman --exps 1,2,3 --mode quick --device cpu --seed 42
python -m pytest -q
```
