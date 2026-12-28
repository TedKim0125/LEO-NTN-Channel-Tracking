# LEO-NTN 逐符号直接观测 EKF

本版从 [aa8dbfd](https://github.com/TedKim0125/LEO-NTN-Channel-Tracking/tree/aa8dbfd) 的综合对比实验派生。核心实验以一张双栏组合图呈现 EKF 和六个对照的结果。

![Figure 1. 信道 NMSE、BER 和运行时间](results/core/full_openntn_cdl_seed42/figure1.png)

[矢量 PDF](results/core/full_openntn_cdl_seed42/figure1.pdf) · [可编辑 SVG](results/core/full_openntn_cdl_seed42/figure1.svg) · [300 dpi PNG](results/core/full_openntn_cdl_seed42/figure1.png)

**Figure 1**　左上 (a) 为全帧信道 NMSE，左下 (b) 为数据段实测 BER。虚线椭圆覆盖全部负 SNR 测量点（−5、−2.5 dB），放大图使用线性纵轴，聚焦不使用真实信道或发送符号的五种方法。右侧 (c) 采用统一纵轴，逐行展示每种估计器在 7 个 SNR 下的每帧摊销时间。柱高表示中位数，折线连接实测中位数，误差线表示四分位区间。它衡量批处理吞吐能力。评估在线反馈时，还需要单独测量逐符号时延。

## 实验结果

固定随机种子 42，使用 OpenNTN 的 NTN-CDL-C 模型。7 个信噪比下，EKF 的信道 NMSE 均低于 DD-Kalman。5 dB 时，EKF 的信道 NMSE 为 0.001043，BER 为 0.000215（645 / 3,000,000），相对 DD-Kalman 分别降低 54.0% 和 55.6%。单线程 CPU 每批处理 50 帧，EKF、DD-Kalman 和 PB-Kalman 的每帧摊销耗时中位数分别为 1.769 ms、2.991 ms 和 3.166 ms。7 个 SNR 下 EKF 的中位数在 1.626–1.984 ms 之间波动，未出现单调趋势。

**PB-Kalman 作为经验误差上界的范围**  在本次 7 个测试点上，PB-Kalman 的信道 NMSE 和 BER 均高于 EKF，适合作为 EKF 的高误差参考。这个排序仅适用于本次样本。在 −5 dB，DD-Kalman 的 NMSE 为 0.491386，已高于 PB-Kalman 的 0.439479。不能将这条曲线视为所有方法的理论上界。

5 dB 时 PB-Kalman 的 NMSE 为 0.033301，BER 为 0.026342（79,025 / 3,000,000）。仅把更新符号改为 DD-Kalman 的实时判决后，NMSE 降低 93.2%，误码数降至 1,453，BER 降低 98.2%。两组在 70,000 条用户链路的第 16 个符号上先验与输出判决全部一致。对 5,250,000 个数据符号的实际反馈核验均通过。

核心对比统一采用 **3 轮 EM**。5 dB 下 EM 的信道 NMSE 为 0.013296，BER 为 0.010311，每帧摊销耗时中位数为 5.566 ms。相同样本的旧版 10 轮 EM 测得 NMSE 0.007743、BER 0.004477，继续迭代仍能提升精度。此处 3 轮表示固定迭代预算。10 dB 下，3 轮 EM 的 NMSE 为 0.000438，EKF 为 0.000309，300 万比特中分别观测到 693 个和 0 个误码。

[各信噪比的实测结果](results/core/full_openntn_cdl_seed42/accuracy.csv) · [逐轮计时](results/core/full_openntn_cdl_seed42/runtime.csv) · [初始化与反馈校验](results/core/full_openntn_cdl_seed42/verification.csv)

## 为什么 −5 dB 时 DD-Kalman 的信道误差更大

第 16 个符号，两个线性滤波器的先验和判决相同，更新后的逐符号 NMSE 均为 0.033932。第 17 个符号，DD-Kalman 用上一步更新的信道外推后做判决，PB-Kalman 仍用仅从导频外推的信道生成反馈。此时两者的后验 NMSE 分别为 0.038962 和 0.036202。闭环使 DD-Kalman 能纠正导频预测偏差，也使错误判决能影响下一次反馈。PB-Kalman 的信道估计同样递推，但它的反馈序列不受跟踪误差影响。

−5 dB 时，DD-Kalman 在最后 15 个符号选中 16-QAM 最内层四个点的比例为 42.23%，PB-Kalman 为 27.08%。两组反馈符号的平均能量分别为 0.7185 和 0.9118，真实发送符号的平均能量为 1.0013。在观测模型 $y_s=d_s h_s+v_s$ 下，偏小的反馈幅度会使滤波器倾向于用偏大的信道幅度解释接收信号。对应的估计幅度均值与真实幅度均值之比分别为 1.1946 和 1.0666。DD-Kalman 的幅度偏高也容易使均衡后的下一个点更靠近星座中心。

仅在离线评分时，将每个数据符号的估计幅度替换为真实幅度，保留估计相位和原导频误差，DD-Kalman 的全帧 NMSE 变为 0.390275，PB-Kalman 为 0.405933。这个诊断表明，幅度误差及其与相位误差的相互作用改变了排序。真实幅度不参与滤波、判决或主结果统计。−5 dB 下全帧 NMSE 差（DD 减 PB）为 0.051907，按 1,000 帧配对重采样 5,000 次所得 95% 区间为 [0.048619, 0.055293]。在 −2.5 dB 时差值已变为 −0.025559。

## 复现

在项目根目录使用 Python 3.12 和 CPU 版 PyTorch 2.9.1。若依赖已安装，可跳过安装步骤。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install sionna-no-rt==2.2.1 numpy==2.5.5 scipy matplotlib pytest
python -m pip install --no-deps -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m leo_channel_tracking.run_project --stage core --mode full --backend openntn_cdl --device cpu --seed 42
```

完整实验每个 SNR 使用 1,000 帧，每批 50 帧。快速验证用 `--mode quick`，每个 SNR 使用 100 帧，每批 25 帧。结果分别写入 `results/core/full_openntn_cdl_seed42/` 和 `results/core/quick_openntn_cdl_seed42/`。从已有数据重绘 Figure 1 的 PNG、PDF 和 SVG 版本可执行

```bash
python -m leo_channel_tracking.doppler_aided.plot_core results/core/full_openntn_cdl_seed42
```

单独重放 −5 dB 样本，校验逐帧误差并在终端查看幅度诊断与配对区间，可执行

```bash
python -m leo_channel_tracking.doppler_aided.check_feedback results/core/full_openntn_cdl_seed42
```

`paired.npz` 中的 `profile_methods` 和 `data_symbols` 标识跟踪器和数据符号顺序。`profile_energy` 为逐符号真实信道能量，`profile_sse` 和 `profile_amplitude_sse` 分别是复信道与幅度的误差平方和，`profile_feedback_errors` 和 `profile_phase_over_45` 分别为错误反馈数与相位绝对误差超过 45° 的计数。诊断均在算法计时范围外进行。

## 接收机与时序

- 原项目参数为 2 GHz、600 km、16×16 UPA、10 名用户、NTN-CDL-C 上行、16-QAM。每帧有 15 个 ZC 导频和 75 个数据符号。SNR 为 −5 至 10 dB，间隔 2.5 dB。
- 沿用 Darya 与 Abdallah 的 *Data-Aided Channel and Doppler Estimation for mMIMO LEO SatComs With Uncompensated Doppler* (IEEE WCL, 2026) 公式 (6)–(12)。共用 `stage1_pb_mmse`，由全部导频估计复增益与多普勒。保留项目原有 FFT 粗估、相位解缠和时间最小二乘拟合，避免改变各对照组的导频前端。
- 令 ω = 2πν̂T，h₁₅ = α̂ exp(j15ω)。EKF、PB-Kalman、DD-Kalman 和 GA-Kalman 均在第 15 个符号初始化。EKF 初值为 [|h₁₅|, 0, arg(h₁₅), ω]。从 16 到 90 每次都先预测，再 MMSE 均衡与硬判决，最后用判决更新。第 16 个符号的先验等于 α̂ exp(j16ω)。共 75 次单位步长预测和 75 次更新。末端角速度直接除以 2πT 得到 Hz。
- `leo_channel_tracking/doppler_aided/residual_doppler.py` 跟踪幅度、幅度斜率、总相位、总角速度。观测是空间解耦后的原始复采样 y。数据段无公共多普勒预补偿和回乘。令 b = d exp(jφ⁻)，d 是当前先验判决。直接计算复新息 y − d h⁻。实观测雅可比的两个非零列对应 b 和 j a⁻ b，噪声协方差为 r I₂/2。利用两列正交性计算标量增益。测试以稠密 2×4 实雅可比和 Joseph 形式独立复核。
- 初始协方差沿用原项目统计模型。对幅度、相位两个子系统，若拟合位置与斜率方差为 p 和 u，第 15 个符号的协方差取 [[p+49u, 7u], [7u, u]]，由 15 个导频的拟合误差传播得到。该变换只执行一次。默认斜率相关系数均为 1，数据段 Q=0。三个线性 KF 共用原项目的噪声设置。论文的导频预测公式本身未规定 EKF 协方差。

## PB-Kalman 与 DD-Kalman 的唯一区别

[Data-Aided 论文](https://doi.org/10.1109/LWC.2026.3704614) 在第 3730 页图 1(b) 的讨论中说明，Kalman [4] 使用基于 PB-MMSE 预测信道检测的数据符号，GA-Kalman 使用已知数据符号。本实验采用该反馈规则和 [Yue 等人的文献（原文编号 4）](https://doi.org/10.1109/LCOMM.2022.3224910) 的预测、更新公式，保留项目中的多普勒旋转。Data-Aided 论文没有在该处给出具体的 $A$ 和 $Q$ 数值，本文的数值结果来自当前项目。

令 $r$ 为解耦后的噪声方差，$\mathcal{Q}_{16}$ 表示映射到最近的 16-QAM 星座点。定义均衡与判决函数

$$
g(y,h)=\mathcal{Q}_{16}\!\left(\frac{h^* y}{|h|^2+r}\right).
$$

只用导频估计得到的 $\hat\alpha$ 和 $\hat\nu$ 外推数据段信道。PB-Kalman 在更新前固定全部反馈符号，后续跟踪结果不会改变这些判决。

$$
\omega=2\pi\hat\nu T,\qquad
\hat h_s^{\mathrm{PB}}=\hat\alpha e^{js\omega},\qquad
d_s^{\mathrm{PB}}=g(y_s,\hat h_s^{\mathrm{PB}}),\quad s=16,\ldots,90.
$$

两种方法均令 $A=e^{j\omega}$，共用 $\hat h_{15|15}=\hat\alpha e^{j15\omega}$、$P_{15|15}=r/15$、过程噪声 $Q_s$ 和观测噪声 $R=r$。每一步先预测 $\hat h_s^-=A\hat h_{s-1|s-1}$，用各自的先验做输出判决 $\hat x_s=g(y_s,\hat h_s^-)$ 并统计 BER。用于测量更新的符号由下式决定。

$$
d_s=\begin{cases}
d_s^{\mathrm{PB}},&\text{PB-Kalman},\\
\hat x_s,&\text{DD-Kalman},\\
x_s^{\mathrm{true}},&\text{GA-Kalman}.
\end{cases}
\qquad
\hat h_{s|s}=\hat h_s^-+K_s(y_s-d_s\hat h_s^-).
$$

这一区分使 BER 可以衡量跟踪器的输出质量。直接用 $d_s^{\mathrm{PB}}$ 统计 BER 会得到 PB-MMSE 自身的误码率。程序在计时外逐符号检查传入 Kalman 更新的反馈值。

## 对照与统计

所有方法在每个 SNR 下共用同一批信道、噪声和发送比特。每个信噪比包含 10,000 条用户链路与 300 万个有效载荷比特。核心实验入口为 `leo_channel_tracking/doppler_aided/exp_core.py`。

| 名称 | 对照目的 | 使用的信息 |
|---|---|---|
| **EKF** | 本文提出的幅度与相位跟踪器 | 每个符号先估信道、再判决，用当前判决更新 |
| **DD-Kalman** | 主要基线，检验两种逐符号跟踪器的差异 | 线性复信道模型，与 EKF 共用导频估计和判决反馈流程 |
| **PB-Kalman** | 检验固定开环反馈的影响 | 用 PB-MMSE 外推信道一次性预判全部 75 个数据符号，按顺序用于更新 |
| DD-MMSE | 比较整帧硬判决辅助估计 | 数据初判后利用全帧重估信道，再做最终判决 |
| EM | 比较整帧软判决迭代估计 | 原项目 Soft-EM，固定 3 轮，使用第 3 轮的信道判决 |
| GA-Kalman | 与 DD-Kalman 配对评估反馈错误的影响 | 先用先验信道判决，更新时使用真实发送符号 |
| Perfect CSI | 理想信道已知时的 BER 参考 | 用真实信道和同一 MMSE 均衡器判决 |

GA-Kalman 具有额外的反馈信息，仍受线性信道模型限制。它只作为线性滤波的理想反馈参考。Perfect CSI 无需估计信道，因此不参与信道 NMSE 和估计运行时间比较。DD-Kalman 与 EKF 的状态、过程噪声建模和数值实现均有差别，直接比较反映的是整套算法的综合表现。

- **信道 NMSE** 将全帧 90 个符号的信道误差能量求和，除以对应真实信道总能量。在线滤波器的数据段使用测量更新后的信道。采用与配对实验一致的总能量比。
- **BER** 对 75 个数据符号的实际硬判决按原映射逐比特计数。在线滤波器使用更新前的先验完成判决。图中保留零误码点，低于 1 个误码对应的 BER 时坐标轴采用线性刻度。零计数只代表本次样本未出现误码。
- **运行时间** 每个信噪比取第一批相同的接收观测，每轮随机交错运行 42 组算法和信噪比组合，预热两轮后记录 11 轮的批耗时除以帧数，比较中位数和四分位区间。每次包含导频估计、调用原估计器和最终符号判决，不含信道生成、空间解耦、误码统计和画图。单次调用包含各算法原生返回的频率估计。该数值是批处理的摊销耗时，不等于单帧实时延迟。计时范围与旧报告不同，请在本次同机测量内比较。

`accuracy.csv` 含所有 SNR 的误比特数、总比特数、BER 和 NMSE，`runtime.csv` 包含每轮计时，`verification.csv` 记录第 16 个符号的先验与判决校验、每个信噪比核对的反馈符号数及 PB-Kalman 与 DD-Kalman 的反馈差异数。逐帧统计和参数分别在 `paired.npz` 和 `environment.json`。
