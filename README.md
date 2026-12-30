# LEO-NTN 上行信道跟踪

本项目只运行生成 Figure 1 的 `core` 实验。接收机使用同一批 16-QAM 上行观测，比较 EKF、DD-Kalman、PB-Kalman、DD-MMSE、三轮 EM 和 GA-Kalman。Perfect CSI 仅作为 BER 参考。

![Figure 1 上行信道 NMSE 和比特误码率](figure/figure1.png)

[高清 PNG](figure/figure1.png) · [矢量 PDF](figure/figure1.pdf) · [可编辑 SVG](figure/figure1.svg) · [曲线数据](results/core/full_openntn_cdl_seed42/accuracy.csv)

图 (a) 给出全帧信道 NMSE，图 (b) 给出数据段 BER。虚线框标出低信噪比区域。放大图沿用主图的曲线和坐标变换，显示框内的连续线段。

在 5 dB 下，EKF 的 NMSE 为 0.001043，BER 为 0.000215（645 / 3,000,000）。同一批样本上 DD-Kalman 的 NMSE 为 0.002266，BER 为 0.000484（1,453 / 3,000,000）。

## 复现 Figure 1

在项目根目录使用 Python 3.12。以下命令安装 CPU 版依赖并运行测试。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install sionna-no-rt==2.2.1 numpy==2.5.5 scipy matplotlib pytest
python -m pip install --no-deps -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
```

**只调整绘图**时，修改 [plot_core.py](leo_channel_tracking/doppler_aided/plot_core.py) 后执行下方命令。仓库已包含 `accuracy.csv` 和 `environment.json`，可直接重绘。

```bash
python -m leo_channel_tracking.doppler_aided.plot_core results/core/full_openntn_cdl_seed42
```

**重新仿真**时，执行以下命令。默认参数与命令中列出的选项相同。

```bash
python -m leo_channel_tracking.run_project --stage core --mode full --backend openntn_cdl --device cpu --seed 42
```

完整实验在 7 个信噪比点各运行 1,000 帧，每批 50 帧。默认配置将 Figure 1 的三种格式写入 [figure/](figure/)，将数据和参数写入 [results/core/full_openntn_cdl_seed42/](results/core/full_openntn_cdl_seed42/)。其中 `verification.csv` 记录初始化和判决反馈校验，`paired.npz` 保存逐帧误差与逐符号统计。

快速验证可用 `--mode quick`，每个信噪比点运行 100 帧，每批 25 帧。快速模式、其他随机种子或解析信道的输出保存在各自的 `results/core/` 子目录，不覆盖默认图。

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

这一区分使 BER 可以衡量跟踪器的输出质量。直接用 $d_s^{\mathrm{PB}}$ 统计 BER 会得到 PB-MMSE 自身的误码率。程序逐符号检查传入 Kalman 更新的反馈值。

## 对照与统计

所有方法在每个 SNR 下共用同一批信道、噪声和发送比特。每个信噪比包含 10,000 条用户链路与 300 万个有效载荷比特。核心实验入口为 `leo_channel_tracking/doppler_aided/exp_core.py`。

| 名称 | 对照目的 | 使用的信息 |
|---|---|---|
| **EKF** | 本文提出的幅度与相位跟踪器 | 每个符号先估信道、再判决，用当前判决更新 |
| **DD-Kalman** | 主要基线，检验两种逐符号跟踪器的差异 | 线性复信道模型，与 EKF 共用导频估计和判决反馈流程 |
| **PB-Kalman** | 检验固定开环反馈的影响 | 用 PB-MMSE 外推信道一次性预判全部 75 个数据符号，按顺序用于更新 |
| DD-MMSE | 比较整帧硬判决辅助估计 | 数据初判后利用全帧重估信道，再做最终判决 |
| EM | 比较整帧软判决迭代估计 | Soft-EM，固定 3 轮，使用第 3 轮的信道判决 |
| GA-Kalman | 与 DD-Kalman 配对评估反馈错误的影响 | 先用先验信道判决，更新时使用真实发送符号 |
| Perfect CSI | 理想信道已知时的 BER 参考 | 用真实信道和同一 MMSE 均衡器判决 |

GA-Kalman 具有额外的反馈信息，仍受线性信道模型限制。它只作为线性滤波的理想反馈参考。Perfect CSI 无需估计信道，因此不参与信道 NMSE 比较。DD-Kalman 与 EKF 的状态、过程噪声建模和数值实现均有差别，直接比较反映的是整套算法的综合表现。

- **信道 NMSE** 将全帧 90 个符号的信道误差能量求和，除以对应真实信道总能量。在线滤波器的数据段使用测量更新后的信道。采用与配对实验一致的总能量比。
- **BER** 对 75 个数据符号的实际硬判决按原映射逐比特计数。在线滤波器使用更新前的先验完成判决。图中保留零误码点，低于 1 个误码对应的 BER 时坐标轴采用线性刻度。零计数只代表本次样本未出现误码。
