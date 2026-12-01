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
| conic | MOSEK/Clarabel 型非对称锥内点法的复杂度：三阶校正项、二次目标下的中心路径 | 强（出题前要排除 2025-09 一篇新工作的覆盖范围） |
| continuum-estimation | GRE 高阶加速定理推广到非多项式（分数阶）误差界 | 强 |
| species-tree | 带基因树估计误差时加权四元组方法的一致性条件 | 中强 |
| trajectory-covariance | 可逆链多元初始序列估计的一致性与速率 | 中（参照付费，空白待逐条核实） |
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
- **待查**：Dahl, Tunçel, Vandenberghe, arXiv:2509.10263（2025-09）对负曲率障碍给出复杂度量的渐近紧上界 4/3，得到对称与“一些非对称”原始-对偶算法的 \(O(\sqrt\vartheta\ln(1/\epsilon))\)，并以指数锥为例。缩放有界性这一层可能已部分解决；出题前必须逐条核对，剩下的应是三阶校正项与二次目标两部分。

### continuum-estimation

- **问题**：GRE（Gauss–Richardson 外推）的高阶收敛保证推广到非多项式误差界。
- **参照**：C. J. Oates 等, *Probabilistic Richardson extrapolation*, J. R. Stat. Soc. B（2025），定理 2（有限光滑）：\(|f(0)-m_n^h[f](0)|\le C_{r,s}\rho^s|f|_{H_k}h^s\|b\|_{L^\infty}\)，要求 \(b\in\pi_r\)（多项式误差界），且箱填充距离 \(\rho\le1/(\gamma_d(r+2s))\)。
- **开放的证据**：原文 "these results require the error bound \(b\) to be a polynomial; this is an intrinsic part of our proof strategy, which is based on local polynomial reproduction, and cannot easily be relaxed"；结论节把“回归模型错设时的理论”列为待做。未知阶时，原文的命题 12 只有单侧一致性，作者认为这已是能期待的最强结论，这一部分不再出题。
- **与题面一致**：计分族 \(y=t+ax^p+bx^q+cx^{q+3/2}\)，\(p,q\) 非整数，正是非多项式误差界；实验的强参照就是 GRE。定理还要求设计足够密，题目只有 4–5 个点，小样本版本也是自然的改进方向。

### species-tree

- **问题**：带基因树估计误差时，加权四元组方法保持一致性的条件。
- **参照**：C. Zhang, S. Mirarab, Mol. Biol. Evol. 39 (2022) msac215，定理 1：在 MSC+Error+Support 模型下，支持度加权的 ASTRAL（精确求解）在严格更大的参数范围内一致。
- **开放的证据**：原文 "our assumptions are sufficient but not necessary ... Future work can seek more forgiving conditions for support that retain consistency, or conversely, conditions where the method is misleading"；2024–2026 年没有新定理（加权 TREE-QMC，Syst. Biol. 2025，只有经验结果）。
- **与题面一致**：强参照是加权 TREE-QMC，其目标正是按支持度与枝长加权的四元组分数；定理针对目标函数的精确最优解，与 TREE-QMC 的启发式求解在目标层一致。题面需要写清误差与支持度的模型。

### trajectory-covariance

- **问题**：可逆链上多元初始序列估计的强一致性与收敛速率，以及匹配下界。
- **参照候选**：A. Banerjee, D. Vats, arXiv:2406.15874（v3，2025-07）的多元初始序列估计（渐近保守性）；单变量初始序列估计的一致性与速率已由 H. Song, S. Berg, W. B. Wu, J. Econometrics（2026-11）给出，该文付费，内容未核实。
- **开放的证据**：Banerjee–Vats："the strong consistency of the ISE has not been shown yet and remains an open question"（指单变量，已被 2026 年的工作推进）；多元情形、仿射不变损失下的速率与下界未见。
- **与题面一致**：题目是多元长期协方差、仿射不变 Frobenius 损失；六种采样器中 RWM、NUTS、数据增广 Gibbs 与有限状态链可逆，VAR 型线性动态不一定可逆。
- **需要**：拿到 2026 年那篇的定理，确认多元情形仍开放。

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

先出 conic（排除 2025-09 那篇的覆盖后）与 continuum-estimation，其次 species-tree；trajectory-covariance 等拿到 2026 年那篇的定理再定；其余暂不出。每道题出题前照 exponential 的流程：写出参照的准确陈述、复查开放性、登记平凡清单、试评。
