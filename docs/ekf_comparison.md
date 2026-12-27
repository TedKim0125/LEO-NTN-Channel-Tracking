# 上行幅相 EKF 与现有信道跟踪方法对比

在本次 5 dB、$B=3$ 的配对仿真中，四维幅相 EKF 相比原经验 BB-Kalman 将信道 NMSE 降低 **45.5%**，BER 降低 **35.7%**，SER 降低 **37.2%**。同一批 300 万个比特中，误比特数从 1,011 降至 650，误符号数从 944 降至 593。

## 综合对比

[下载完整 CSV](ekf_tracking_comparison.csv) 可查看 9 种配置在 7 个信噪比下的指标、错误计数及 5 dB 耗时。SB-Kalman 保留为逐符号基线（$B=1$），BB-Kalman 和幅相 EKF 均固定为 $B=3$。图中保留了已知数据辅助的 Kalman 和完美 CSI 作为参考。它们使用的真值信息不提供给 EKF。

![上行信道估计、数据判决与耗时](figures/ekf_tracking_comparison.png)

### 5 dB 结果

| 方法 | 信道 NMSE | BER | SER | 每帧用时 (ms) |
|:---|---:|---:|---:|---:|
| PB-MMSE | 0.046304 | 0.038094 | 0.138360 | — |
| DD-MMSE | 0.027469 | 0.022831 | 0.081008 | 1.391 |
| Soft-EM · 1 iter | 0.027025 | 0.022521 | 0.079749 | 1.746 |
| Soft-EM · 3 iters | 0.013296 | 0.010311 | 0.034553 | 3.853 |
| Soft-EM · 5 iters | 0.009332 | 0.006453 | 0.020193 | 5.587 |
| Soft-EM · 10 iters | 0.007743 | 0.004477 | 0.012704 | 10.924 |
| SB-Kalman · B=1 | 0.002266 | 0.000484 | 0.001752 | 1.145 |
| BB-Kalman · B=3 | 0.001773 | 0.000337 | 0.001259 | 1.087 |
| Amplitude/phase EKF · B=3 | 0.000967 | 0.000217 | 0.000791 | 0.963 |

耗时为 CPU 上每批 50 帧预热后重复 8 次的均值，按每帧 10 个 UT 折算。计入公共导频处理和跟踪或迭代，排除信道生成、性能计分和绘图。PB-MMSE 只测量了公共导频步骤，未单独计时其数据检测。EKF 采用两个独立的 $2\times2$ 协方差块，原 BB-Kalman 通过矩阵求解实现。两者本次批处理耗时接近，不能据此推断其他设备上的单帧时延。

- **−2.5 至 7.5 dB** 的五个采样点上，$B=3$ 的 EKF 在表中各配置中取得最低的三项指标。7.5 dB 仅观察到 8 个 EKF 误比特，罕见错误的比例有较大抽样不确定性。
- **−5 dB** 时，Soft-EM 迭代 10 轮的 NMSE 和 SER 更低，分别为 0.3582 和 0.5732。EKF 对应为 0.3947 和 0.5857。两者 BER 接近，分别为 0.2119 和 0.2102。
- **10 dB** 时，Soft-EM 迭代 10 轮的 NMSE 为 0.000153，EKF 为 0.000292。两者和原 BB-Kalman 都未观察到数据错误。图中对数轴省略零值，CSV 保留 0，有限样本无法确认真实误码率为零。

## 固定 $B=3$ 的配对比较

[配对结果 CSV](ekf_block_comparison.csv) 记录了原经验 BB-Kalman 和幅相 EKF 在相同接收样本上的指标、错误计数和差值区间。两者首个数据块的硬判决使用相同的导频先验。5 dB 时，最后 15 个数据符号中的误比特总数从 227 降至 147。

![BB-Kalman 与幅相 EKF 在 B=3 时的信噪比扫描和逐符号误差](figures/ekf_block_comparison.png)

以整帧为单位配对重采样 2,000 次，每次保留同一帧全部 UT。5 dB、$B=3$ 时，EKF 减去原经验模型的 NMSE、BER、SER 差值的逐点 95% 区间依次为 $[-9.75,-6.72]\times10^{-4}$、$[-2.08,-0.34]\times10^{-4}$、$[-6.95,-2.23]\times10^{-4}$。CSV 中 `delta_ekf_*` 表示这组差值。若没有任何帧出现差异，区间留空。

## 实现与比较条件

采用 OpenNTN NTN-CDL-C 上行链路，2 GHz、600 km、卫星端 $16\times16$ 阵列、10 个单天线 UT。每帧 15 个 ZC 导频和 75 个 16-QAM 数据符号。种子 42。综合对比与配对实验均使用每个 SNR 1,000 帧、10,000 条用户链路。同一方法在两个实验中使用同一批信道、数据和噪声。两个入口的 $B=3$ 结果已交叉核对。

[幅相 EKF 实现](../leo_channel_tracking/doppler_aided/residual_doppler.py) 先用 PB-MMSE 与导频相位最小二乘估计补偿公共多普勒。状态为幅度、幅度斜率、残余相位、残余角频率。令 $D_m$ 为前后两块中心的距离，首块从导频中心起算。两个状态子块的转移矩阵均为

$$
F_m(\rho)=\begin{bmatrix}1&D_m\\0&\rho\end{bmatrix}.
$$

实验固定 $\rho_a=\rho_\omega=1$，两种斜率的初值为零。假设帧内斜率近似恒定，利用导频估计误差与 UT 差分多普勒统计量初始化斜率协方差，不在每块重复加入相同漂移能量。EKF 使用仿真的归一化大尺度增益 $\beta_k$ 和 UT 移动性统计量。EKF 不读取真实瞬时信道、实际频偏、速度或发送数据。该对比同时改变了状态表示、协方差模型和更新方式，无法把全部增益单独归因于 $A_m$。

每个块先按预测信道做 MMSE 均衡和 16-QAM 硬判决，再将接收信号投影到判决符号上，分别用径向和切向残差更新两个子块。判决出错时，近似观测协方差可能低估实际误差。Kalman 与 EKF 的 BER、SER 来自更新前的判决，DD-MMSE 和 Soft-EM 采用整帧估计后判决。信道 NMSE 在恢复公共相位后与补偿前真实信道比较，含导频在内共 90 个符号。综合实验按等长批次平均 NMSE，配对实验用总误差能量除以总信道能量。

## 复现

```bash
python -m leo_channel_tracking.run_project --stage kalman_hypothesis --mode full --device cpu --seed 42
python -m leo_channel_tracking.run_project --stage process_noise --mode full --device cpu --seed 42
python -m leo_channel_tracking.run_project --stage kalman --exps 1 --mode full --device cpu --seed 42
python -m pytest -q
```

- `kalman_hypothesis` 在 `results/kalman_hypothesis/` 生成 `tracking_comparison.csv`、`exp2c_vs_em_comparison.md`、图表和 NPZ。
- `process_noise` 将 BB-Kalman 与幅相 EKF 的配对数据写入 `results/process_noise/full_openntn_cdl_seed42/with_ekf/`。
- `kalman --exps 1` 在 `results/kalman/` 生成信道轨迹、逐符号 NMSE 和三项性能曲线。NPZ 中对应 `exp1_nmse_ekf_b3`、`exp1_ber_ekf_b3` 和 `exp1_ser_ekf_b3`。该入口沿用原实验的 500 帧和轨迹采样流程，样本与上表不同。
