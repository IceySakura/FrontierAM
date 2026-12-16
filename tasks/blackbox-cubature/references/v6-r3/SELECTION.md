# v6-r3：独立文献参照选择约定

2026-12-16。此节写在首次计算和读取任何新测量之前。这里只开发候选，不改变已发布的 v6 及其参照。

## 数据边界、目标与对照

- 只用 v6 已发布的 samples（每维 8 例，共 32）做筛选，feedback（每维 32 例，共 128）做整批复核。批量研究封装只向这两个固定入口的 oracle 传递不透明对象；数值方法只接收标准 init、合法查询的应答。精确积分只在外部计分。不得读生成器或函数参数，不向方法传标识、划分、顺序、真值或其他方法的分数，不根据 seed 作选择。退化测试可用自行编写的解析函数，不计入公开结果。
- 同机按相同 init 跑 v4-r2 默认 CONFIG（2: 45² Gauss–Legendre；3: M52；5: ANOVA M32；8: 六核 REML）和公开的普通 MC，不能挪用既有测量。每方法每例至多 2048 点，每批 1–512，重复点计费；不同方案共享相同查询响应或独立计算所得中间量时，每方案仍按完整消耗计。1 CPU、2 GiB、24 s 资格线，30 s 硬限；不依赖墙钟选算法。任一失败或违规的配置不入选，失败提交为 0 分，基础设施故障未测，保留记录。
- `e = clip(log10(abs(estimate - exact)/abs(exact)), -15, 0)`，精确命中按 −15。`g = clip(e_r2 - e, -2, 2)`，`G` 为逐维平均后四维等权平均；`G0` 为同集 MC 的 G。分数（0–100）：`G >= 0` 时 `50 + 25 G`，否则 `max(0,50 (G-G0)/(-G0))`，参照 50、MC 0。主目标是提高相对 r2 的稳健配对增益，而非命中少数光滑函数的机器精度。

## 候选族与文献（工程组合，不宣称原作者给出本配置）

1. **投影寻踪控制变量**。Friedman & Stuetzle, *Projection Pursuit Regression*, JASA 76 (1981)；Friedman, *Multivariate Adaptive Regression Splines*, Ann. Statist. 19 (1991)；Barron, *Universal approximation bounds for superpositions of a sigmoidal function*, IEEE Trans. IT 39 (1993)。用函数值估计少量斜向脊、铰链或台阶；可用局部差分、回归残差或投影协方差找方向。有限 Fourier 脊与分段幂在立方体上有可直接计算的均值。可用一维样条、稳健重加权和局部径向基改善局部误差。
2. **连续谱匹配追踪与可分离非线性最小二乘**。Mallat & Zhang, *Matching pursuits with time-frequency dictionaries*, IEEE Trans. Signal Process. 41 (1993)；Mamandipoor, Ramasamy & Madhow, *Newtonized Orthogonal Matching Pursuit: Frequency Estimation over the Continuum*, IEEE Trans. Signal Process. 64 (2016)；Golub & Pereyra, *The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate*, SIAM J. Numer. Anal. 10 (1973)。将一维正弦字典推广到散点上的多维方向，连续优化方向和相位，解析积分；允许低阶趋势、稀疏项、分组、验证集早停与残差再积分。
3. **求积与残差**。O'Hagan, *Bayes–Hermite quadrature*, JSPI 29 (1991)；Oates, Girolami & Chopin, *Control functionals for Monte Carlo integration*, JRSS B 79 (2017)；Briol et al., *Probabilistic Integration*, Statistical Science 34 (2019)；Rasmussen & Williams, *Gaussian Processes for Machine Learning*, §§4–5 (2006)。使用随机化 Sobol' 设计、多尺度/各向异性核的后验均值、正则回归或样本均值修正；允许由残差估计粗糙度与非平稳性。拟合与积分复用点时不主张无偏。
4. **低维高阶与跳跃分辨**。Davis & Rabinowitz, *Methods of Numerical Integration*, 2nd ed. (1984)；Archibald, Gelb & Yoon, *Polynomial fitting for edge detection in irregularly sampled signals and images*, SIAM J. Numer. Anal. 43 (2005)；Gonnet, *Increasing the reliability of adaptive quadrature using explicit interpolants*, ACM TOMS 37 (2010)。用张量高阶节点、局部消去差分检测粗糙区，可在预算内追踪界面并用分段规则或校正项。必要时保留已发表的 r2 维度规则。

## 搜索及停止

- 初筛在 samples 上按维度分成两半交叉检查，报告整体均值与两半稳定性；分组仅由外部统计程序完成，不用于 solver。优先做前两类的统一代理积分，低维可单独用第 4 类；计算预算允许时再做残差核、设计点或模型容量消融。不按例看真值挑策略。候选数、优化步数、正则强度、探测与余量配比等细节及变更在这里追加；以约 30–45 核心分钟为限，优先完成对照与复核，未实施的设想不算实验。
- 在读取 feedback 结果前冻结按维度的方案。选择依据为样例两半平均配对增益，优先双半为正者，若小样本波动则偏好跨维一致、方法简单、耗时短的方案；无可信改进的维度允许沿用 r2。以一个主方案在完整 feedback 上复核，不用反馈回调连续参数。若有必要报告保守版，可在整维复核均值非正时保留 r2，必须分开列出复核前后结果及选择偏差，不能逐例切换。对未知数据不推断正式分数；报告按维分层配对抽样区间、失败数、时限与适用范围。
- 计算均在用户指定的低优先级 broker 单槽内运行。小型复现脚本、参数、汇总随本目录提供，过程数据仅存 `var/raw/cubature-v6-r3`。

### T1（首次查询前）

2048 点 LMS+shift Sobol'；前 1536 训练、512 验证，选择最多 12 个连续字典原子（正余弦对、铰链、台阶、局部高斯径向基），全量再拟合。前 1024 点用于粗筛；每轮归一化相关筛出 8 个波、各 5 个候选超平面和至多 4 个局部中心；以条件平方误差下降做向量化连续寻优，选后联合修正。剔除下降不足 1.2% 的新增原子或连续三轮验证无改善时停止。固定比较拟合控制量直接积分、将留出的均值残差加回训练模型、全量控制量叠加两尺度核残差三种估计；同点 QMC 均值作为消融。核为平滑平方指数与带常数项乘积 Matérn-3/2 的和（自动包含各阶交互），在 288 个残差上拟合，使用低阶矩约束。样例两半由外部 `default_rng(10717)` 在各维打乱，排序不传递给求解器。复核区间在维内独立重抽同例配对增益，重复 10000 次，固定统计随机化 18471。

### T2（留出数据解盲前）

测试响应式采样。二维以 39² Gauss–Legendre 为核心，高维以 1536 个 Sobol' 点为核心；用投影寻踪提出跳跃或折点界面，在剩余 527/512 点内选分散的短法线验证。用有向二分缩小跳跃区间，或多尺度四阶差分消去低阶光滑项以确认导数突变；只在多个截面的位置及幅度一致时采用解析校正。沿用上面的 Archibald–Gelb–Yoon、Friedman 等文献思想，截面选择参照 Fedorov, *Theory of Optimal Experiments* (1972)，位置拟合用正交距离最小二乘。这是对不光滑剩余误差的工程改进，非已证明的自适应误差界。比较解析代理、核残差，二维另比较仅校正经验证非光滑项的高阶估计。

### T3 / T4（仅据 T1、T2 样例追加，反馈误差尚未读取）

T2 的 39² 加界面校正在二维样例 `g=-0.0141`；三、五维直接积分的两半均优于 r2（`g=+0.4151,+0.4509`），但平均使用了 11.9、10.6 个原子，接近 12 的上限；八维核修正 `g=+0.4008` 但两半 `−0.040,+0.842`。以下针对分辨率和模型容量做一次追加筛查：

- 二维回到 45² 高斯网格，保留至多 23 点。以加权 Legendre 高通去除光滑背景，沿 180 个方向对投影排序并累积高通矩，追踪最能解释谱尾的直线奇异性；阶跃用两个分散截面的已知节点做二分端点，铰链从连续参数精化。比较只校正经核验的阶跃与连铰链一起校正，证据不足则不动 Gauss。参考 Candès, *Ridgelets: Theory and Applications*, Stanford PhD (1998) 和 Gelb & Tadmor, *Detection of Edges in Spectral Data*, ACHA 7 (1999)，核验和参数设置为这里的工程实现。
- 三、五、八维 T3 从相同主动探测分支继续，锁定经验证的界面，扩展控制量字典，最多 24/21/17 个原子，额外比较残差后验和联合广义最小二乘（趋势空间包含拟合出的原子，条件于非线性参数）。T4 作为设计敏感度检查，替换为 r2 所用的 QMCPy 随机化 Sobol' 设计，比较同源点上的主动估计，并检查先前表现能否跨实现重现。T3/T4 仍只用样例；若容量提升、设计变化的收益跨半不稳则优先固定简单方法。
- T3 的联合后验同时消融频率分量的线性幅度调制 `x_j cos(ωᵀx), x_j sin(ωᵀx)`，利用 sinc 导数的解析矩，共享协方差分解，用白化空间的广义交叉验证收缩这组附加列。参考 Craven & Wahba, *Smoothing noisy data with spline functions*, Numer. Math. 31 (1978/79)，以及上述可分离最小二乘文献。

### 追加轮开始前固定的机械选择

仅处理样例的整维汇总，不使用反馈统计。令 `u=0.70 g+0.30 min(g_A,g_B)−c`，其中 A、B 为上述两半；`u` 是兼顾小样本稳定性和复杂度的内部筛选量，不是得分。二维对照 Gauss `u=0`；E3 只修正阶跃 `c=.01`，连铰链 `c=.025`，任一半低于 `−.06` 则舍弃。三、五、八维从 T1 投影/核、T2 主动投影/核、T3 扩展投影/核/联合/调制、T4 主动投影/核中比较。额外计算开销折价：T3 加 `.03`、T4 加 `.02`，核后验加 `.012`、联合后验加 `.027`、调制后验加 `.047`，其他为 0。各维只取最高正 `u`；三、五、八维的 T2 已各自满足正 `u`。同值优先选择较早的简单配置。不合格者淘汰。程序在任何反馈统计被读取前写出 `FROZEN.md` 和只含四项固定选择的 `source/parameters.py`，然后用全新求解进程复核一次。若复核不佳，只报告，不据此继续调参。
