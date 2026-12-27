# Kalman 反馈来源核验

Doppler DD-KF 从当前信道先验判决符号，再把判决反馈给滤波器。与其匹配的 GA-KF 用真实符号更新。对一个用户的一帧数据，如果全部判对，这两条递推的观测矩阵、创新和后验都相同。

![论文与项目的反馈方式对比](feedback.png)

## 原文和项目的区别

Darya 与 Abdallah，IEEE Wireless Communications Letters，2026，第 3728 页式 (12)–(13)、第 3729 页式 (24) 及第 3730 页 Fig. 1(b) 下方正文。图中比较的是整帧信道 NMSE，Kalman [4] 使用 PB-MMSE 预测信道判决出来的数据，GA-Kalman 使用完全已知的真实数据。两者按单符号处理。论文没有提供完整的状态转移、过程噪声和初始化实现。图中曲线的高低不构成理论界。

Yue、Liu 与 Liang，IEEE Communications Letters，2023，第 647 页 Fig. 2、式 (8)–(12)。原跟踪器把检测结果和接收信号用于跟踪，再检测下一组数据。第 648 页讨论了判决错误传播。该文的反馈结构与项目闭环设计相近，不能据此忽略后来论文对判决来源的单独说明。

三条匹配的实验曲线使用相同导频估计、过程方差、噪声方差、导频末端初值和旋转系数。15 个导频拟合得到的频率在数据段保持固定。换成闭环后，每次校正的是复信道估计。前一次数据更新影响下一次判决。已核查新实验的闭环与预判决 NMSE 对应项目中 Exp-1B-CL 和 Exp-1B-PB。

## 实验与字段

使用 OpenNTN NTN-CDL-C，随机种子 42，1,000 帧，每帧 10 个用户，每用户 15 个导频、75 个 16-QAM 数据符号。SNR 为项目定义的接收阵列单天线总信号功率与噪声功率之比。跨论文对比还受信道生成和噪声归一化的影响。论文表 I 的四条非视距路径与本轮 OpenNTN 模型有区别。

- figure1b_approx.csv 从原论文矢量图按对数纵轴反算，数值仅为近似读数。
- feedback.csv 为项目配对仿真。pb_prediction 表示 PB-MMSE 外推。rotation_pb、rotation_dd、rotation_ga 对应固定 PB 判决、逐符号闭环判决、已知发送符号三组。其余 legacy 组采用项目早期 A=0.99 与 Q=2 的设定。rotation_Q2_pb 采用统一的旋转模型和导频初值，保留 Q=2。所有这些参数均为本项目设置。
- per_symbol.csv 按 SNR 和符号位置记录判错数。图 (c) 每 5 个符号汇总一次，第一列数据符号对应帧内第 16 个 OFDM 符号。所有 SER 均按判错符号数除以数据符号总数，未使用 BER 替代。
- 对照脚本使用 ga_kalman 分支作为外部指定反馈符号的接口。传入 pb 时只注入已检测到的符号，传入 x 时才是已知真实数据。实际闭环运行使用 dd_kalman，真实符号参数为空。每个 SNR 的第一批另用篡改过的符号验证这一点。

## 复现

在已安装项目依赖的仓库根目录运行以下命令。绘图可直接使用随附的 CSV。只有重新读取原图时才需要原论文 PDF 与 PyMuPDF，此时请将最后一条命令的 PDF 路径替换为本地文件路径。

    PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 python experiments/ga_review/feedback.py
    python experiments/ga_review/plot.py
    python experiments/ga_review/read_plot.py /path/to/Data-Aided.pdf
