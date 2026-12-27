# 逐符号 Kalman 反馈来源核验（`PB-Kalman` vs. `DD-Kalman` vs. `GA-Kalman`）

`DD-Kalman` 从当前一步预测信道先验当场判决符号，再将该判决反馈给测量更新步；`PB-Kalman` 使用导频 `PB-MMSE` 开环外推信道预先判决出的符号驱动测量更新；`GA-Kalman` 则用理想已知的真实发送符号执行测量更新。三条曲线均按**逐符号（Symbol-by-Symbol）**方式运行，并共享完全相同的多普勒状态转移 $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$。

![论文与项目的逐符号反馈方式对比](feedback.png)

## 原文基线与项目统一逐符号对照组的对应关系

- Darya & Abdallah (*IEEE Wireless Commun. Lett.*, 2026) Fig. 1(b) 中的 `Kalman [4]` 使用 `PB-MMSE` 外推信道预判符号且未在状态转移中嵌入多普勒（$A = 1$）；`GA-Kalman` 使用已知真实数据符号。
- 在本项目的统一逐符号对照组（图 b）中，`PB-Kalman`、`DD-Kalman` 与 `GA-Kalman` 共享完全相同的导频估计、过程噪声方差、观测噪声方差、导频末端初值以及含多普勒的状态转移因子 $A = e^{j2\pi\hat{\nu}^{\mathrm{PB}}T_{\mathrm{sd}}}$，仅改变数据段测量更新所使用的符号来源：
  - **`PB-Kalman`**（开环预判符号反馈）：在 $\mathrm{SNR} \ge 0\text{ dB}$ 时优于纯开环 `PB-MMSE`，但受帧尾残余频偏相位漂移导致的开环误判污染（图 c 中 5 dB 下帧尾开环判决 SER 升至 $>30\%$），整帧 NMSE 在 5 dB 停留在 `~0.033`。
  - **`DD-Kalman`**（逐符号闭环在线判决反馈）：每符号在线校准复信道相位，5 dB 下数据段全程判决 SER 稳定在 `~1e-3` 量级（图 c），整帧 NMSE 降至 `~0.0021`，在 $\mathrm{SNR} \ge 5\text{ dB}$ 与理想已知符号 **`GA-Kalman`** 完全贴合。

## 复现命令

```bash
PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 python experiments/ga_review/feedback.py
python experiments/ga_review/plot.py
```
