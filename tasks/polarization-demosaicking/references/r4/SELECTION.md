# r4 公开候选预注册（2026-12-16，第一次加载图像前）

目标是提出**有出处的经典算法改造**，而不是复现某篇论文的数字，也不是重新给 LEIC 调参。所有参数都是全景共用的标量，不拟合卷积核、回归器或网络，不从图像预训练；只从本次输入按公式计算局部统计量。只做低优先级、单槽、单线程的开发筛选，不能用它设定正式锚点。

## 依据和备选设计

- Hamilton & Adams, *Adaptive color plane interpolation in single sensor color electronic camera*, US 5629734 (1997)：用同相二阶差分补偿邻点插值，比较方向变化量。Zhang & Wu, *Color demosaicking via directional linear minimum mean-square error estimation*, IEEE TIP 14(12), 2005：依方向误差的可靠性融合差分估计。
- Kiku, Monno, Tanaka & Okutomi, *Beyond Color Difference: Residual Interpolation for Color Image Demosaicking*, IEEE TIP 25(3), 2016；Monno et al., *Adaptive Residual Interpolation for Color and Multispectral Image Demosaicking*, Sensors 17(12):2787, 2017：以引导图预测各通道，只在测量点形成残差，然后插值回填。可选局部线性引导参考 He, Sun & Tang, *Guided Image Filtering*, IEEE TPAMI 35(6), 2013。
- DoFP 依据：理想线偏振分析片满足 \(I_0+I_{90}=I_{45}+I_{135}\)（Stokes），故原图可分成全分辨率公共强度和按行、列符号交替的两个相对平滑分量。真实传感器可能偏离该等式，故比较软约束和无约束。对照为原有人类双线性和 Liu 等 2024 的 LEIC（作者 [LEPD/LEIC](https://github.com/lgs195/LEIC-LEPD/tree/5590310ca08b59a93d37f8f9a1da7125378159d4)，本地 r3 冻结参数）。

拟从横、纵、两对角线的小支撑方向插值构造**相对观测的差值**。研究方向误差权重、相位解调后平滑、各通道差值的循环一致性或等价的公共强度估计、软 Stokes 校正。在此基础上比较直接输出和以公共强度为引导的残差插值，必要时用局部线性增益，观察细节、边缘和噪声的折中。以上组合是针对本题马赛克的设计，不把改造归给原作者。保留原测量值；按马赛克周期做镜像延拓；可在末端限幅到 [0,255]。优先用 float32 NumPy 向量化，避免假定运行镜像带有编译器。

## 选择和验证规则

1. **白名单**：只访问 v3 `feedback-split.json` 中的 `feedback` 16 项和 `samples/wen5/scenes.txt` 的五景。绝不遍历共享场景目录或读取计分图像。按现有 feedback 顺序（各库内每 4 个取第 4 个）留出第 4、8、12、16 景；另 12 景作开发集。Wen5 作为额外迁移检查。直到选定版本才比较两个留出集，不由它们决定参数。小样本只能初筛，报告配对胜负与去一景敏感性。（发布注：原名单随私有分区和实测明细保存，此处只保留原顺序和规则。）
2. **调参**：以 12 景等权平均四通道 RMSE 最低为主目标；先消融算法模块，按需在开发景或其子集上粗扫后坐标细化，不作笛卡尔积穷举。范围：同相二阶补偿相对 Hamilton–Adams 的 0–1.5；梯度/噪声底 0.25–32（8 bit 强度单位），方向权重幂 0–4 或同等软选择；平滑/引导半径 1–6（或可分离等效核）；一致性、引导、残差的混合 0–1，校正增益 0–1.5，细化 0–3 次。若 12 景 E 相差 <0.002，优先更轻、稳定的方案。记录实际走过的主要配置和误差，不追逐个别景最佳值。限约 20 核分钟。
3. **运行**：全部计算经指定的 `with_lease.py --kind grade --pin --memory-gib 2`，shared、nice 19、单线程。先看开发速度；冻结后 16+5 景每景至少做一次、目标三次独立进程，从启动前至正常退出（含 Python、导入、mmap、推理、形状/类型/有限性检查和 `.npy` 写出）。0.8 s 是留给 1 s 硬限的筛选线，逐次检查且保留异常值。共享主机非隔离环境，只能报告实测，不能作正式时间保证。
4. **对照与决策**：同机、同白名单重跑人类 `r2/references/bilinear` 和 `r3/source` 原始默认配置。每景先对每个方向按整幅图算 RMSE，再等权平均四个 RMSE，最后等权平均各景得到 E。16 景弱、强两者分别为 U、W；100 分制 \(E\ge U:0;\;W\le E<U:50(U-E)/(U-W);\;E<W:100-50E/W\)。同时报 E、公式及分数，不用历史标定。仅当反馈 16 景与其中未调参的四景均优于 r3，且冷启达标，才建议进入后续独立标定；否则保留为实验。如需额外验证另行授权，本次不运行正式评测，不要求机器空闲，不改 r3。
