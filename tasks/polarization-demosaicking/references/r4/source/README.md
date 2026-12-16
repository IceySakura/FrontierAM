# r4 候选：偏振差分融合与公共强度引导的残差插值

本目录是完整程序。把 `solution.py` 和本说明放在 `/workspace/submission/` 即可，入口为 `solution.reconstruct(raw)`。无需构建、外部权重、联网、跨景状态或编译器。只依赖 NumPy；使用 float32、保持相位的镜像边界和带重叠边缘的分块计算。输入 `[[90,45],[135,0]]`，输出通道顺序 `(0,45,90,135)`。只重建三个缺测分量，保留每个像素实际测到的值，最后限幅至 [0,255]。

这是对公开的方向插值、残差插值和局部线性引导的 **DoFP 改造**，不是声称照搬某一篇论文整套方法，也不是用 LEIC 输出做后处理。

## 从重复相位推导公共强度

若强度为 \(M\)，线偏振分析片输出 \(M+P,M+Q,M-P,M-Q\)。真实传感器未必严格满足这组关系，因此只把它用作构造引导图的近似，不强制投影输出。

1. 令 \(z\) 为中心读数，\(a,b\) 为某方向的相邻读数，\(l,r\) 为同方向距离 2 的读数。计算
   \(\Delta=z-(a+b)/2-gC,\ C=z-(l+r)/2\)，其中横纵 \(g=1/4\)，对角 \(g=1/2\)。可信度 \(w=(12+|a-b|+2|C|)^{-2}\)。估计的是**中心相位减去相邻相位**，而不是直接平均预测强度。
2. 两条对角线估计同一对正交通道，按可信度求和。对角线上邻点的通道顺序交换，因此对带权差分**减去**四个邻点的带权差分（系数 1/8），但分母用权重之**和**，得到 \(D\)。横纵各按相同原理用两个邻点（系数 1/4），得到 \(H,V\) 和各自总权重 \(W_h,W_v\)。
3. 用 \(A_h,A_v\) 表示对应方向两邻点均值。若模型严格成立，\(D/2,\ H+A_h D/2,\ V+A_v D/2\) 都估计同一个量：中心观测相对公共强度的偏差。后两者先以 \(W_h:W_v\) 融合，再与 \(D/2\) 以 0.48:0.52 混合。从所得偏差中减去一次可分离的 \([1,2,1]/4\) 低通，得到残差 \(s\)，引导图为 \(m=z-s\)。这样保留了真实偏振差随相位翻转的分量，并把慢变的非偏振信号送回引导图。

## 残差与引导图分开处理

用同相格上的可分离高通 \([-1/2,1,-1/2]\) 估计粗略噪声尺度 \(\sigma\)：取响应绝对值中位数，下限 0.35。只为节省工作量而每五个像素取一个中心，奇步长会轮流访问所有相位。这个量是局部滤波的量纲参考，并非无偏的传感器噪声标定。

- 对一个方向的两个邻点 \(u,v\)，以 \(\delta=(u+v)/2-z\) 计算修正量 \(\delta t^2/(t^2+\delta^2+(u-v)^2/4)\)。对两个轴的修正量取均值，乘增益后加到中心；强边缘上的修正会自动减小。对 \(s\) 在间隔 2 的同通道格点做两次（\(t=3\sigma\)，增益 0.875），对 \(m\) 在间隔 1 的全分辨率格点做一次（\(t=2.5\sigma\)，增益 0.625）。
- 缺测相位的两个最近同相观测残差 \(a,b\) 与对应引导值 \(u,v\) 给出斜率 \(k=(a-b)(u-v)/[(u-v)^2+32^2]\)。在中心预测 \(m+(a+b)/2+k[m-(u+v)/2]\)。对角缺测位置使用两条对角线预测的均值。每次只计算 128 行及上下各 11 行支撑域，不在块边界单独补值。

## 文献和改造边界

- Hamilton & Adams, [Adaptive color plane interpolation in single sensor color electronic camera](https://patents.google.com/patent/US5629734A/en), 1997；Zhang & Wu, *Color demosaicking via directional linear minimum mean-square error estimation*, IEEE TIP 14(12), 2005。同相二阶补偿和按方向不确定性融合的思路来自这里；上述符号翻转、权重和三条 Stokes 路径是这里的设计，并非原文 LMMSE。
- Kiku, Monno, Tanaka & Okutomi, *Beyond Color Difference: Residual Interpolation for Color Image Demosaicking*, IEEE TIP 25(3), 2016；Monno et al., [Adaptive Residual Interpolation for Color and Multispectral Image Demosaicking](https://doi.org/10.3390/s17122787), Sensors 17(12):2787, 2017。借用「构造引导估计、在采样点取残差、插值残差」的模式，不需要完整的绿色通道。
- He, Sun & Tang, *Guided Image Filtering*, IEEE TPAMI 35(6), 2013。使用小邻域、带正则的仿射关系；并非调用原论文的通用滤波器。
- Immerkaer, *Fast Noise Variance Estimation*, CVIU 64(2), 1996。同类二阶高通模板，这里改为在同相子格上取稳健中位数，后续收缩公式与增益为本实现选择。
