# 各题的理论开放问题复查（2026-12-01，按参考题标准）

背景：12-01 用户决定每道题的算法实验与理论脱钩，理论按参考题（FrontierOpt Q08、Q20）的路线出：从人类论文的强结果中抽取问题，让 agent 进一步加强或证明闭合（`tasks/blackbox-cubature/analysis/DUAL_PLAN.md` 9.23）。exponential 已选定（`tasks/exponential/analysis/THEORY_PROBLEM_LANCZOS.md`）。本页逐题检查其余九道。底稿是 11-24 的逐题调研（`results/THEORY_TRACK.md` 与各题 `analysis/THEORY.md`），这次按更严的标准重新核实。

**标准**

1. 有单一的强参照定理（新近或公认，已发表），原文写明、或文献公认开放的问题。
2. 截至 2026 年 11 月的检索没有看到解决（正面或反面）。
3. 与题面逻辑一致：同一计算问题，参照定理针对的算法类或实例类正是实验所体现的。
4. 改进或闭合都有可能，并且不能用标准技巧低价补上。

## 结论

| 题目 | 候选问题 | 判断 |
| --- | --- | --- |
| exponential | Lanczos 计算 \(e^{-tA}b\) 的近似实例最优（DGK 1998 式 (45)） | 已选 |
| conic | Dahl–Andersen 双割线 BFGS 缩放的有界性猜想；带三阶校正时的复杂度 | 中弱（12-01 下午复查：主问题 2026-08 已解决，剩下的子问题窄，且只涉及约 6% 的实例） |
| continuum-estimation | GRE 高阶加速定理推广到非多项式（分数阶）误差界与小设计 | 弱（12-01 傍晚复查：底层问题经典已解，空白只属于 GRE 的证明工具，很可能用标准技巧补上，重要性有限） |
| species-tree | 带基因树估计误差时加权四元组方法的一致性（更宽松的支持度条件、混合加权猜想）；TREE-QMC 框架的一致性 | 弱（12-01 傍晚复查：抽象误差模型下可低价闭合且评价主观；TREE-QMC 一致性有低价反例；对应实验的机理问题没有可加强的参照定理） |
| trajectory-covariance | 可逆链多元初始序列估计的一致性与速率 | 弱（12-01 复查：Song–Berg–Wu 2026-11 已拿下近参数速率 $(\log n)/n^{1/2}$，固定维多元可由极化恒等式低价闭合；非可逆链偏离实验且无强参照） |
| ihvp-sequence | 跨序列学习求解器参数 | 弱（主线已闭合） |
| galaxy-gravity | Plummer 软化核下 FMM 的严格误差界 | 弱（可能用标准技巧补上） |
| fluorescence-deconvolution | 加速 Richardson–Lucy 的收敛理论 | 弱（空白分散，实验分数已近饱和） |
| blackbox-cubature | 见 9.20–9.22 节：对数因子、匹配下界、非单调预积分 | 弱 |
| polarization-demosaicking | 无 | 不出 |

## 逐题

### conic

- **问题**：实用的非对称锥原始-对偶内点法（MOSEK、Clarabel 处理指数锥所用的方法）的迭代复杂度。
- **参照**：R. Badenbroek, J. Dahl, *An algorithm for nonsymmetric conic optimization inspired by MOSEK*, Optim. Methods Softw. (2022)（arXiv:2003.01546），定理 7.1：对允许 \(\nu\)-LHSCB 的真锥，用 MOSEK 的缩放矩阵、搜索方向与邻域求解齐次自对偶模型（线性目标），\(O(\nu\log(1/\epsilon))\) 次迭代。
- **开放的证据**：
  - Dahl, Andersen, Math. Program. 194 (2022)："Uniform boundedness of the scaling matrices is not established ... It is also possibility that future studies will prove a conjucture that the scaling matrices considered herein are bounded"；MOSEK 白皮书："We are optimistic that future work will prove that \(\xi=1.2532\) for the exponential cone"。
  - Badenbroek, Dahl："MOSEK uses a higher-order corrector that depends on the third derivative of the primal barrier, where we have used (21a)–(21c)"，即三阶校正项不在分析之内。
  - Clarabel（Goulart, Chen, Math. Program. Comput. 2026）："When \(P\ne0\) and the cone \(\mathcal K\) is nonsymmetric, we are not aware of any literature establishing a theoretical guarantee for the existence of a central path."
- **与题面一致**：题目包含指数锥与二次目标；参照 Clarabel 对非对称锥用的正是 Dahl–Andersen 的 BFGS 原始-对偶缩放与三阶校正（Clarabel 论文 3.1 节）。
- **12-01 下午复查**（结论降为中弱）：
  - arXiv:2608.09206（2026-08，*A primal–dual interior-point method for nonsymmetric conic optimization with conjugate-free scaling*）用单割线 BFGS 缩放，在齐次自对偶预测-校正框架下证明了一般非对称锥（含指数锥）的 \(O(\sqrt\nu\log(1/\varepsilon))\)，原文写明改进了 Badenbroek–Dahl 的 \(O(\nu\log(1/\varepsilon))\)。“实用非对称锥内点法能否达到 \(\sqrt\nu\)”这一主问题已经解决。
  - Dahl, Tunçel, Vandenberghe, arXiv:2509.10263（2025-09）只对负曲率障碍证明 \(\xi_F\le4/3\)；标准指数锥障碍不具有负曲率（Dahl–Andersen 2022 给出反例 \(\hat x=(1,e^{-2},0)\)、\(\hat u=(1,0,0)\)），所以指数锥不在其覆盖内，原文结论节把“每个锥是否有负曲率障碍或 \(\xi_F\le4/3\) 的障碍”列为开放问题。
  - 仍开放的只剩：Clarabel、MOSEK 实际用的双割线 BFGS 缩放全局有界（Dahl–Andersen 的猜想，观察到的最大值 1.72，最优缩放猜想为 1.2532）；带三阶校正时的复杂度。Badenbroek–Dahl 已在邻域内把该缩放夹在原始、对偶障碍的 Hessian 之间，与 2026-08 的分析拼接很可能就得到双割线版本的 \(\sqrt\nu\)，有低价闭合的风险。
  - 与题面的一致性只是部分：公开反馈集 145 例中指数锥只有 9 例（约 6%），全部是线性目标（\(P=0\)），所以 Clarabel 原文“二次目标加非对称锥时中心路径是否存在”的空白在实验里不出现；占主体的线性、二次规划（113 例）用对称锥，没有对应的开放问题。理论改进对成功率的实际影响也很小（实际迭代数与 \(\sqrt\nu\) 或 \(\nu\) 的界无关）。

### continuum-estimation

- **问题**：GRE（Gauss–Richardson 外推）的高阶收敛保证推广到非多项式误差界。
- **参照**：C. J. Oates 等, *Probabilistic Richardson extrapolation*, J. R. Stat. Soc. B（2025），定理 2（有限光滑）：\(|f(0)-m_n^h[f](0)|\le C_{r,s}\rho^s|f|_{H_k}h^s\|b\|_{L^\infty}\)，要求 \(b\in\pi_r\)（多项式误差界），且箱填充距离 \(\rho\le1/(\gamma_d(r+2s))\)。
- **开放的证据**：原文 "these results require the error bound \(b\) to be a polynomial; this is an intrinsic part of our proof strategy, which is based on local polynomial reproduction, and cannot easily be relaxed"；结论节把“回归模型错设时的理论”列为待做。未知阶时，原文的命题 12 只有单侧一致性，作者认为这已是能期待的最强结论，这一部分不再出题。
- **与题面一致**：题面写明“收敛阶未知且为正”，每例 4–5 个可能不均匀的层级。实验强参照 r2（`references/r2/source/gre_reference.py`）的模型是 \(y(x)=\mu+x^rg(x)\)，收敛阶 \(r\) 取自网格 \(\{0.5,0.75,1,1.25,1.5,1.75,2,2.5,3\}\)，大半非整数：参照算法实际运行的设置正是定理没有覆盖的部分。
- **12-01 下午复查**（确认为强）：
  - 2026 年的后续工作 C. J. Oates, R. Howey, T. Karvonen, *Sparse Probabilistic Richardson Extrapolation*（arXiv:2604.02072 v2）沿用同一定理，仍假设误差界为总次数 \(r\) 的多项式、设计满足箱填充距离条件，并写道 "it is possible that the data requirement in Theorem 2 could be reduced using a sharper argument"。没有找到推广到非多项式误差界的工作。
  - 一维时取得加速至少要 \(s\ge1\)，箱填充距离 \(\rho\le1/(2(r+2s))\le1/6\)；4–5 个点（尤其是几何网格，最大空隙约为区间一半）不满足，定理对实验的设计给不出保证。
  - 题目设计上应同时要求分数阶误差界、分数光滑度（归一化误差 \(x^{-r}(f(x)-f(0))\) 只有有限的分数阶光滑性）与小设计下的显式常数；未知阶部分（原文命题 12 的单侧一致性）作者认为已是最强，不再出题。
- **12-01 傍晚复查**（用户指出：定理没覆盖实验情形，不等于这一情形重要、没人做过或真的困难；还要考虑怎样评价结果），结论降为弱：
  - 已有结论：收敛阶已知时，任意实数指数的 Richardson 外推（\(A(y)\sim A+\sum\alpha_ky^{\sigma_k}\)）在几何网格上有完整的收敛与稳定性理论（实数指数 Bulirsch–Stoer；复数指数与对数项 Sidi；A. Sidi, *Practical Extrapolation Methods*, CUP 2003，第 1 章；GREP 的完整理论见 Sidi, SIAM J. Numer. Anal. 1995）。分数阶本身不是空白。
  - 收敛阶未知时，计分族有 6 个未知数而只有 4–5 个观测，不限制参数时最坏误差无界（二点论证；Delahaye–Germain-Bonne 1980、1982），没有可出的开放定理。
  - 难度：GRE 的证明基于局部多项式再现与范数集。*Generalized local polynomial reproductions*（Found. Comput. Math. 2026；arXiv:2410.12973）把范数集推广到任意满足倍增条件与 Markov 型不等式的有限维空间；Müntz 多项式有经典的 Newman 不等式。分数阶版本很可能是这些工具的组合。
  - 重要性：GRE 作者把多项式前提当作一个可用多项式上界规避的缺点；2026 年的后续工作把主要局限定位在维数依赖，而不是分数阶。
  - 评价：按参考题的细则，“分数阶版本的 GRE 定理”会算作范围推广且保证可比（约 66.7 分），但它可能只是标准工具的组合，容易高估。

### species-tree

- **问题**：带基因树估计误差时，加权四元组方法保持一致性的条件。
- **参照**：C. Zhang, S. Mirarab, Mol. Biol. Evol. 39 (2022) msac215，定理 1：在 MSC+Error+Support 模型下，支持度加权的 ASTRAL（精确求解）在严格更大的参数范围内一致。
- **开放的证据**：原文 "our assumptions are sufficient but not necessary ... Future work can seek more forgiving conditions for support that retain consistency, or conversely, conditions where the method is misleading"；2024–2026 年没有新定理（加权 TREE-QMC，Syst. Biol. 2025，只有经验结果）。
- **与题面一致**：强参照是加权 TREE-QMC，其目标正是按支持度与枝长加权的四元组分数；定理针对目标函数的精确最优解，与 TREE-QMC 的启发式求解在目标层一致。题面需要写清误差与支持度的模型。
- **12-01 傍晚复查**（按六条筛选，结论降为弱）：
  - 原文定理 1 的模型（MSC+Error+Support）假设四元组相互独立、支持度恰好等于估计误差分布。在这一模型下，一致性等价于每个四元组上期望加权支持度的一条不等式，“更宽松的支持度条件”与“误导条件”都能用几行代数得到（例如估错的拓扑集中在高支持度的基因上时，即使支持度校准，按支持度加权也会被误导）；放宽的方向彼此互不包含，难以排出强弱。
  - 原文明确留下的猜想：混合加权（wASTRAL-h，即强参照 TREE-QMC `--hybrid` 的目标）在类似定理 1、定理 2 的假设下一致（原文 "We conjecture that wASTRAL-h can also be proved statistically consistent ..."；Zhang 的博士论文 "hope that future works can prove wASTRAL-h is also consistent"）；加权 TREE-QMC（Syst. Biol. 2025）只引用、未推进。这个问题须先给出“拓扑估错时估计枝长服从什么分布”的模型，选了方便的模型后证明退化为一段计算，模型是否合理只能主观评判。模拟数据用了 SimPhy 的物种特异与基因×谱系速率异质性（`-hs`、`-hl`），也不在定理 2 的速率模型（各段倍数期望相同、方差很小）之内。
  - TREE-QMC 的分治框架没有一致性证明（Han–Molloy 2023 只说最优解一致；Davidson 等 2015 指出 wQMC 可能不一致）。12-01 的数值检查：无误差基因树的极限下，n1、n2 归一化使子问题的期望权重保持同形，整体一致性归结为第一刀；按源码的 α 二分规则并精确求解最大割，12 个物种的树 `(((5,(9,((3,6):2,11):0.0985):0.0383):0.1253,(0,8):2):0.0705,(4,(1,7):2):0.0041,(2,10):2);`（溯祖单位）第一刀返回非分裂 {1,2,7,10}（\(G/B=2.68597\)，最优分裂 {1,2,4,7,10} 为 2.67737）。这在期望权重下用精确有理数复核过，未用真实软件端到端复现。穷举几分钟即得否定答案，不够难；“无穷多无误差基因树”也不是实验情形。
  - 其余方向：带误差、加权情形的样本复杂度上界由 Hoeffding 不等式加并集界即得（Shekhar–Roch–Mirarab 2018 的直接推广），过于便宜；加权四元组共识的近似比与 RF 误差无关；真正对应实验的是机理层面的问题（有限序列长度、最大似然基因树、aBayes 支持度下加权方法是否一致；Roch–Nute–Warnow 2019 已证明序列长度有界时不加权的汇总方法存在不一致的情形），没有可加强的单一参照定理，几小时内难有实质进展。

### trajectory-covariance

- **问题**：可逆链上多元初始序列估计的强一致性与收敛速率，以及匹配下界。
- **参照候选**：A. Banerjee, D. Vats, arXiv:2406.15874（v3，2025-07；JCGS 2025）的多元初始序列估计（渐近保守性）；单变量初始序列估计的一致性与速率已由 H. Song, S. Berg, W. B. Wu, *Consistency and convergence rate bounds of initial sequence type variance estimators for reversible Markov chains*, J. Econometrics（2026-11-01，doi:10.1016/j.jeconom.2026.106352）给出。
- **12-01 复查**（结论降为弱）：
  - Song–Berg–Wu（2026-11）已对几何遍历可逆链上的 Geyer 初始正序列估计器（IPS）及改进截断规则证明了一致性与收敛速率界，两者均达到近参数速率 \((\log n)/n^{1/2}\)，与参数下界 \(\Omega(n^{-1/2})\) 只差单个对数因子，一维主问题基本闭合。
  - 本题维数固定且很小（\(d=4\text{--}6\)）：任意方向 \(v^\top X_t\) 仍是同一条 \(\pi\)-可逆几何遍历链的一维泛函，按极化恒等式 \(\Sigma_{ij}=\tfrac12(\sigma^2_{e_i+e_j}-\sigma^2_{e_i}-\sigma^2_{e_j})\) 对 \(d(d+1)/2\) 个方向套用一维结果加并集界，即可低价推出固定维多元的 \((\log n)/n^{1/2}\) 速率（固定正定 \(S\) 下仿射不变损失与 Frobenius 损失等价）。
  - 真正未解的“非可逆链上的初始序列估计”与“任意非平稳初分布渐近理论”均缺乏可加强的强参照定理，且与本题实验脱节（实验强参照是 VAR(1) 而非 ISE，6 类采样器中 VAR 型线性动态不可逆）。

### ihvp-sequence

- 参照：M. Khodak 等, ICLR 2024（arXiv:2310.02246）定理 2.3：用 Tsallis-INF 调 SSOR 预条件 CG，遗憾界依赖谱半径。原文列出的方向是“预条件 CG 的半随机结果、多参数（如 Chebyshev 谱界）、改进依赖谱与维数的因子”。
- 后续 *One-shot acceleration of transient PDE solvers via online-learned preconditioners*（arXiv:2509.08765，2025）对 \(d\) 个预条件器给出 \(O(\sqrt{dT})\) 遗憾，在 \(T\)、\(d\) 上都是最坏情形最优，主线已闭合。
- 题目只给 HVP，SOR 类参数用不上；能对上的只有 Chebyshev 谱界或回收子空间的在线选择，空白较散。

### galaxy-gravity

- 参照：Dehnen（2002；Comput. Astrophys. Cosmol. 2014）对无软化引力的严格界 \(\delta a\le\frac{M_A}{r^2}\frac{(p+1)\theta^p}{(1-\theta)^2}\)，作者说它比实际误差松 10–100 倍。
- 2014 年文章 7.2 节：软化后 Green 函数不再调和，调和 FMM 不能直接用。Plummer 核的严格界没有找到，但用等效半径 \(\sqrt{a^2+\epsilon^2}\) 的标准论证很可能直接推出，属于可用标准技巧补上的类型。

### fluorescence-deconvolution

- RL 就是 EMML，最坏情形 \(O(1/N)\)（mirror descent 解释，arXiv:2602.13063）；有正背景时缩放 heavy-ball 有 \(O(1/k^2)\)（IEEE TIP 2014，doi:10.1109/TIP.2013.2291324，即强参照 SHB 的来源）；RL 不收敛的 Cramér–Rao 论证（Nat. Commun. 2025）。
- 空白分散，没有一条明确写出的强定理改进问题；实验分数已近饱和（前列 93–96 分）。

### blackbox-cubature

见 `tasks/blackbox-cubature/analysis/DUAL_PLAN.md` 9.20–9.22 节：扰乱 Sobol' 对间断函数的方差界（Liu 2025 最新版）只剩 \((\log N)^{1-1/s}\) 的因子；单调预积分已被 Chen–Xu–Du–Wang 2025（arXiv:2510.06705）覆盖，含经最后一步增量的局部波动率；非单调预积分没有正面的参照定理；扰乱网的匹配下界很难也很窄。

### polarization-demosaicking

评价完全依赖真实图像集，已有理论（带限、平稳高斯）与数据不匹配，没有与题面对应的强定理。不出理论题。

## 建议

按“开放、与题面一致、实验情形重要、没有已有结论覆盖、确实困难、结果能公正评价”六条重新筛选：最初十道题中只有 exponential 全部满足（DGK 1998 的问题由该方向一线研究者在 2024–2026 年反复列为开放，参照组含 Lanczos，评价有明确的闭合定义）。其余九题经复查均不适合出理论题：continuum 降为弱；conic 降为中弱（主问题 2026-08 已解，剩下的子问题窄、只涉及少数实例，并有低价闭合风险）；species-tree 降为弱；trajectory-covariance 经核实 Song–Berg–Wu（J. Econometrics 2026-11）已拿下近参数速率 \((\log n)/n^{1/2}\)，固定维多元可由极化恒等式低价闭合，亦降为弱；ihvp、galaxy、fluorescence、blackbox 为弱，polarization 不出。每道新题出题前照 exponential 的流程：写出参照的准确陈述、复查开放性、登记平凡清单、试评。
