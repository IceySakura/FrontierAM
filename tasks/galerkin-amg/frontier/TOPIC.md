# AMG topic 定义（前沿标准 Phase 1）

按 `results/DUAL_TASK_FRONTIER_STANDARD_20261207.md` 第 1.1–1.3 节。

## 1. 基本问题

给定对称正定矩阵 $A \in \mathbb{R}^{n\times n}$，构造一个预条件子 $Z$，使预条件后的谱尽可能紧。

取宽的意思是：不规定用什么方法构造 $Z$。本题把 $Z$ 限制为**严格 Galerkin 代数多重网格循环**
——精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部稀疏光顺子、$n_L = O(1)$、
不使用几何坐标——这些是题目设定（计算模型），写在实验题面里，不是前提 tag。

矩阵类取**对称弱链式对角占优 M-矩阵（SWCDDM）**：这是 `NN12` 定理 3.2 原文的类
（"nonsingular symmetric M-matrix with nonnegative row sum"），也是本题六个实例族按构造满足的类。

## 2. 一个目标量 + 一维工作量前提

**质量目标**：预条件后的条件数 $\kappa(ZA)$，越小越强。

**工作量前提**：一次循环的作用代价 $W_0 / \operatorname{nnz}(A)$。

这个配对不是我们的选择，是程序侧已经这么度量的：实验把工作量预算**钉死**在
$\Gamma_{\max} = 7.5$（lean）与 $14.0$（standard），然后**测量** $\kappa(Z_iA_i)$。按规格第 1.2 节
"主要轴 = 程序分实际度量的那组量"，目标就是 $\kappa$，循环工作量是前提的一个坐标。

**但在前沿上这根轴是自由的，$\Gamma_{\max}$ 只属于程序侧。** 成员各自落在不同的工作量上，
F4 与 F6 就取 $\infty$。轴上按单调读：小代价上证到的界在大代价上都成立。

文献的框法一致：AMG 理论的标准追求是"optimal"——$\kappa$ 与 $n$、$L$ 无关，同时每次循环
$O(\operatorname{nnz})$。`NN12` 的标题就是 *An Algebraic Multigrid Method with **Guaranteed
Convergence Rate***，Simons Problem 2.3 问的也是"$O(\operatorname{nnz})$ 作用代价下能否
$\kappa = O(1)$"。两个量，一个被约束一个被优化，分工明确。

**辅助量一概不进比较**（规格第 1.2 节）：构图代价 $T_{\mathrm{setup}}$、确定性与否、
是否需要几何坐标、是否给出可计算的后验估计。它们可以记录，不参与支配判定。

## 3. 预登记的比较口径

**主尺度是 $n$**（矩阵阶）。本题矩阵类有界度稀疏，$\operatorname{nnz}(A) = \Theta(n)$，
所以"$O(\operatorname{nnz})$"与"$O(n)$"在本题口径下同义。

**层数 $L$ 不是独立参数**，它由粗化比决定；标准粗化下 $L = \Theta(\log n)$。文献把结果按对 $L$
的依赖分成三档，这是该领域现成的、无争议的比较口径：

| 档 | $\kappa$ 的形态 | 领域叫法 |
| --- | --- | --- |
| 最强 | 与 $n$、$L$ 均无关，$O(1)$ | level-independent / optimal |
| 中间 | 随层数增长，$O(L)$ 或 $O(L^2)$ | 次优，但仍可用 |
| 最弱 | $\operatorname{poly}(n)$ | 与不作预条件同阶，无内容 |

出处：这三档的区分在 AMG 收敛理论里是标准的。`BFV16`（Brousek–Fraňková–Vaněk,
*Czech. Math. J.* 66(3) 2016）的标题 *linear dependence of the convergence rate on the number
of levels* 就是在报自己落在中间那档；`NN12` 报的是最强那档；Simons Problem 2.3 把最强档
加 $O(\operatorname{nnz})$ 作用代价列为开放问题。

**没有约定的地方**：对比度参数（跳变系数的 $10^4$–$10^6$、各向异性的 $\epsilon$）在文献里**没有**
统一的渐近口径——有的论文把它当常数，有的显式追踪。本题的实例族把它固定在预登记区间内，
所以比较时**视为常数**；这一条是我们的选择，不是领域惯例，题面要如实写明。

## 4. 与规格第 2 节准则 3 的核对

**通过。** 一个目标量（$\kappa$）、一维工作量前提（循环工作量）。这正是 `memory-convex-opt`
没能通过的那一条——那道题有查询和内存**两个**预算旋钮，前沿从 $O(d)$ 内存铺到 $O(d^2)$ 内存，
界函数必然交叉。本题的工作量前提是一维的，前沿成员都在同一个预算区间里说话。
