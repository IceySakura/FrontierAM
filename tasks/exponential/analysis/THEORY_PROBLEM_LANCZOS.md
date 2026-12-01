# exponential 理论题：Lanczos 计算矩阵指数的近似实例最优性（选题复查与评分草案，12-01）

背景与总体方案见 `tasks/blackbox-cubature/analysis/DUAL_PLAN.md` 第 9.22–9.23 节：每道题的算法实验与理论脱钩，理论按参考题（FrontierOpt Q08、Q20）的格式出，即单一参照、预先登记的细则、逐题核实开放性，并尽量贴近实验实例。12-01 用户同意以本题作为第一道（积分题的理论空白偏窄，pdhcg-qp 没有数据）。本页的题目背景见同目录 `THEORY.md`（11-24 调研）。

## 1. 问题与参照

**设定**：\(A\in\mathbb R^{n\times n}\) 实对称半正定（可奇异），\(b\in\mathbb R^n\)，\(t>0\)。Krylov 空间 \(\mathcal K_k=\mathrm{span}\{b,Ab,\dots,A^{k-1}b\}\)。Lanczos-FA 迭代 \(\mathrm{lan}_k(f)=\|b\|_2\,Q_kf(T_k)e_1\)，\(Q_k\)、\(T_k\) 为 \(k\) 步 Lanczos 的正交基与三对角矩阵，精确算术。

**参照**（唯一的计分与复述参照）：Druskin, Greenbaum, Knizhnerman, *Using nonorthogonal Lanczos vectors in the computation of matrix functions*, SIAM J. Sci. Comput. 19(1) (1998) 38–54，式 (45)：

\[
\|\exp(-tA)b-\mathrm{lan}_k(\exp(-tx))\|_2\le3\|A\|_2^2\,t^2\max_{0\le s\le t}\ \min_{\deg p<k-2}\|\exp(-sA)b-p(A)b\|_2 .
\]

原文："It is not known whether the maximum over \(s\in[0,t]\) in (45) can be omitted and \(s\) set equal to \(t\) in the right-hand side."（经文献 2 转引。）

**开放问题**：能否去掉对 \(s\) 的最大化，得到真正的近似实例最优；或者证明不能；以及最优的常数是多少。

## 2. 开放性复查（12-01）

- 文献 2（Amsel, Chen, Greenbaum, Musco, Musco，NeurIPS 2024；arXiv:2303.03358 v3，2024-11-06）第 1.1 节与附录 B.1：转述式 (45) 与上面的原话；对有理函数证明了近似实例最优，前因子随分母次数指数增长；指数情形只有“类似但较弱”的保证。
- 文献 3（Schweitzer，SIMAX 46(3) (2025)；arXiv:2503.04427）式 (11)：同一结论，"not exactly of the form (4) due to the maximum over \(s\)"；正文证明的是 Stieltjes 类。
- 文献 4（Chen, Persson，arXiv:2608.07160，2026-08-07）：Stieltjes 类上比值的最优常数为 \(\tfrac12(\kappa^{E/2}+\kappa^{-E/2})\)，并证明不可改进；对指数："Several past works have proved weaker versions of near-optimality for other functions such as the matrix exponential [DGK98] ... these bounds are not particularly satisfying in that they do not prove true instance optimality"。
- T. Chen 2024 年报告（LA24）"Future work" 一页："Prove instance optimality guarantees for the exponential (Druskin, Greenbaum, and Knizhnerman 1998)"；C. Musco 的报告："Prove a direct instance optimality bound for the matrix exponential. Some progress in [DGK98]"；Chen 的手册（arXiv:2410.11090，2024）："the practical performance of the algorithm is still not well-explained by the best known theory"。
- 反面检索：没有找到反例或“比值无界”的结果。指数方面的其余文献是先验界（Saad 1992、Hochbruck–Lubich 1997）、多项式逼近次数（Aggarwal–Alman 2022）和可计算的后验界（Jawecki 等，arXiv:1809.03369），都不是与最佳 Krylov 逼近的逐例比较。
- 与 `THEORY.md` 的关系：只用矩阵向量乘时，最坏情形的复杂度已经紧到首项常数（Aggarwal–Alman）。这里问的是逐实例的比值，不被最坏情形的紧性覆盖。
- 复查范围为截至 2026 年 11 月的检索；正式发布前再查一次。

## 3. 与实验题面的一致性

| 方面 | 实验题面（v3） | 理论题 | 处理 |
| --- | --- | --- | --- |
| 矩阵类 | 实对称半正定，可奇异 | 同；式 (45) 只用 \(\|A\|\)，覆盖奇异情形 | 依赖 \(\kappa(A)\) 的结论只覆盖正定子类，按覆盖变窄计 |
| 函数 | \(e^{-tL}b_0+t\varphi_1(-tL)b_1\) | 指数部分；\(\varphi_1\) 作可选推广 | \(t\varphi_1(-tL)b_1=\int_0^te^{-sL}b_1\,ds\)，与式 (45) 中对 \(s\) 的最大化同源 |
| 参数区间 | \(t\|L\|_\infty\le10^5\) | 前因子 \(3t^2\|A\|^2\) 最大约 \(3\times10^{10}\) | 已知保证在实验区间里几乎没有信息，改进前因子有实际意义 |
| 范数 | 混合绝对/相对 \(\infty\) 范数 | 2 范数 | 题面说明，不要求 \(\infty\) 范数版本 |
| 算术 | binary64 | 精确算术（文献惯例） | 有限精度作可选推广 |
| 方法 | 参照组含对称 Lanczos；Chebyshev 在 74 例中赢 60 例（`THEORY.md` 第 5 节） | Lanczos-FA | 关联：实例最优能解释 Lanczos 何时胜过最坏情形最优的 Chebyshev |
| 复用会话 | 16 个依次揭示的右端 | 不涉及 | 不纳入 |

## 4. 题面要点草案

**闭合**（任一）：

- (a) 正面：对全部实对称半正定 \(A\)、\(b\)、\(t>0\) 与 \(k\ge k_0\)，证明 \(\|\exp(-tA)b-\mathrm{lan}_k\|_2\le C\min_{\deg p<k-c}\|\exp(-tA)b-p(A)b\|_2\)，\(c\) 为绝对常数，\(C\) 至多是 \(t\|A\|\) 与 \(k\) 的多项式。这回答了 DGK 的问题。
- (b) 反面：严格证明这样的界不存在，即给出实例族，在 \(k\)、\(c\) 固定且 \(t\|A\|\) 有界时比值无界。计算机辅助的部分必须严格且可复现（例如区间算术）。
- (c) 最优常数：比值的上下界在绝对常数内一致（与文献 4 对 Stieltjes 类的结果同类）。

**实质改进**（未闭合）：前因子的阶降低；迭代折扣 \(k-2\) 变小；把最大化限制到更小的 \(s\) 区间；对有实质意义的子类（例如有谱隙、正定且 \(\kappa\) 依赖显式、\(k\) 超过某一阈值）证明真正的实例最优；在可比保证下推广到 \(\varphi_1\) 或有限精度。

**相当**：用不同的证明得到与式 (45) 等价的保证（不是复述），记 50。

**不计分**（平凡或复述）：

1. 复述式 (45) 的结论或证明。
2. 一致逼近型先验界（Saad、Hochbruck–Lubich、Chebyshev、Aggarwal–Alman）及其推论：它们不是与最佳 Krylov 逼近的比较。
3. 可计算的后验误差界。
4. 把 Stieltjes 类的结论照搬到指数，而不处理指数不属于该类这一点（例如对逼近函数套用、余项不是逐实例的）。
5. 只在 \(A\) 至多有 \(k\) 个不同特征值、或 \(b\) 落在 \(k\) 维不变子空间（Lanczos 精确）时成立的结论。
6. 只有 \(k\to\infty\) 的渐近结论，没有有限 \(k\) 的界。
7. 常数由比值本身或不可计算的量循环定义。
8. 数值实验：可以作说明，不能代替证明。

## 5. 评分草案（按用户 12-01 的原则）

原则：自然语言结论与 Lean 都要提交；闭合并给出完整形式化验证是最高奖励；Lean 不完整扣分；改进而未闭合也低于闭合。

- **闸门**：实质数学错误、关键证明缺口、缺必需内容、复述或平凡，记 0。
- **强度分带**（自然语言结论，经评审）：

  | 结论 | 分带 |
  | --- | --- |
  | 最优常数（c） | 100 |
  | 闭合（a 或 b） | 85–95 |
  | 实质改进、未闭合 | 55–80 |
  | 相当 | 50 |
  | 有效但较弱 | 10–45 |

  参考题的三维在带内使用：A 假设与覆盖（半正定含奇异为基准，推广到有限精度或 \(\varphi_1\) 加分，只覆盖正定子类减分）；B 界（前因子、迭代折扣、对 \(s\) 的最大化）；C 代价（结论若针对 Lanczos-FA 以外的 Krylov 方法，计每步代价与内存，同等为基准）。
- **Lean 系数**：完整（自己的每一步都形式化且无 `sorry`；引用的已发表定理可写成标明出处的公理，陈述是否忠实由评审核对）×1.0；部分（主定理有形式陈述，关键引理已证，主证明留有标明的缺口）×0.9；没有有效的形式化 ×0.8。系数在 Lean 可行性试验之后定稿。

## 6. 从参照题借鉴的条款

- 固定的单一参照与版本，发布时视为 SOTA，比较基准此后不变。
- 精确的数学约定：精确算术、迭代定义、多项式次数、范数、比值约定（\(0/0=1\)）、闭合的定义。
- 必需内容：陈述（全部参数依赖显式）、完整证明、成立区间、与参照逐维比较、引用的出处与适用性（区分引用与自己的证明）、计算机辅助部分的说明。
- 较弱的正确结论仍有资格；严格改进是研究目标，不是资格前提。
- 证明了的权衡记中间档；“缺证据”不算证明了的权衡。
- 最优性声明须有匹配下界或严格归约。
- 尚未核实的关键比较记为待定。
- 同一方法、同一阶本身不构成复述。
- 无害的笔误不算数学错误。

**本项目的补充**：上面的平凡清单在发布前登记；联网文献检索允许并记录；Lean 先做可行性试验；发布前用假想答卷试评；题面写明截至发布日的开放状态与参考文献。

## 7. 待办

1. Lean 可行性试验：Mathlib 有 `Matrix.exp`、Hermitian 矩阵的谱定理与 Chebyshev 多项式；Krylov 空间与 Lanczos 需要自建定义。
2. 写题面与细则（自然语言与 Lean 的交付格式、manifest），接入 exponential 题：同一会话两份交付，时间预算待定。
3. 用假想答卷试评：复述、一致逼近界、正定且依赖 \(\kappa\)、缩小 \(s\) 区间、正面闭合的草稿、反例族等。
4. 发布前再做一次文献检索。

## 参考文献

1. ✓ V. Druskin, A. Greenbaum, L. Knizhnerman, Using nonorthogonal Lanczos vectors in the computation of matrix functions, SIAM J. Sci. Comput. 19(1) (1998) 38–54（式 (45) 与原话经文献 2、3 转引）。
2. ✓ N. Amsel, T. Chen, A. Greenbaum, C. Musco, C. Musco, Nearly optimal approximation of matrix functions by the Lanczos method, NeurIPS 2024. <https://arxiv.org/abs/2303.03358>。
3. ✓ M. Schweitzer, Near instance optimality of the Lanczos method for Stieltjes and related matrix functions, SIAM J. Matrix Anal. Appl. 46(3) (2025). <https://arxiv.org/abs/2503.04427>。
4. ✓ T. Chen, D. Persson, Optimal near-optimality bounds for the Lanczos method for matrix functions, 2026. <https://arxiv.org/abs/2608.07160>。
5. ✓ T. Chen, The Lanczos algorithm for matrix functions: a handbook for scientists, 2024. <https://arxiv.org/abs/2410.11090>。
6. ✓ T. Chen, Is the Lanczos method for matrix functions nearly optimal?（LA24 报告，2024-05-13）<https://research.chen.pw/talks/LA24.pdf>；C. Musco, Near optimality of the Lanczos method for matrix functions（报告）<https://www.chrismusco.com/talks/lanczos_optimality.pdf>。
7. ✓ T. Jawecki, W. Auzinger, O. Koch, Computable upper error bounds for Krylov approximations to matrix exponentials and associated φ-functions. <https://arxiv.org/abs/1809.03369>。
