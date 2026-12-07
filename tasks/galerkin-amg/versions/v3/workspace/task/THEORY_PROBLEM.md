# 理论部分：SWCDDM 矩阵上的严格 Galerkin 代数多重网格（v3）

本部分与实验部分（`problem.md`）各自计分（0–100，参照 = 50），**总分 = 耦合闸门 × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$**（第 7 节）。两部分针对同一个计算问题：在严格变分 Galerkin 粗化、合法局部稀疏光顺子与推广 AMLI 递归循环模型下，为对称弱链式对角占优 M-矩阵（SWCDDM）构造最优谱等价代数多重网格预条件子。

**本版本按算法论文的审稿口径评判。** 一篇应用数学算法论文有三样东西：提出的算法、它的代码实现、它的理论保证。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。你要交的就是这样一篇论文：提出一个算法，把它实现出来作为被评测的程序，并为**这个算法本身**证明保证。

- 理论必须给出你所提出算法的保证。只证下界、只证不可能性或障碍定理、或只分析一个你没有运行的算法，理论分记 0。
- 定理有多强（是否无条件控制工作量、覆盖整个算法还是某个子过程、条件数与工作量界紧不紧、假设强不强）在理论分里评。
- 三者是不是同一回事，由耦合闸门判（第 7 节），不过即总分为 0。

## 1. 数学模型与定义

固定常数整数 $c \ge 1$。称实对称矩阵 $M \in \mathbb{R}^{n \times n}$ 为 **$c$-多项式有界 SWCDDM 矩阵**（Simons Workshop, Amsel 等, `arXiv:2602.05394v3`, Definitions 2.1–2.2），若满足：
1. **SDDM**：对一切 $i \ne j$ 有 $M_{ij} \le 0$，且对一切 $i \in \{1, \dots, n\}$ 有 $M_{ii} \ge \sum_{j \ne i} |M_{ij}|$；
2. **弱链式严格对角占优**：对每一个弱对角占优行 $i$（即 $M_{ii} = \sum_{j \ne i} |M_{ij}|$），存在由 $M$ 的非零边构成的路径 $i = i_0, i_1, \dots, i_k$ 使得行 $i_k$ 严格对角占优（$M_{i_k i_k} > \sum_{j \ne i_k} |M_{i_k j}|$）；
3. **多项式有界权**：对一切 $i, j$ 有 $|M_{ij}| \le n^c$ 且 $n^c M_{ij} \in \mathbb{Z}$。

（注：一个矩阵为 SWCDDM 当且仅当它是非奇异对称非负行和 M-矩阵，必严格对称正定 $M \succ 0$。）

**严格 Galerkin 代数多重网格（G-AMG，含推广 AMLI 循环）模型**：给定输入矩阵 $M \in \mathbb{R}^{n \times n}$（不提供几何坐标或网格拓扑），一个显式算法在构图时间 $T_{\mathrm{setup}}(M)$ 内构造有限层级 $\{(P_\ell, M_\ell, \gamma_\ell, p_\ell)\}_{\ell=0}^{L-1}$，要求严格满足：
1. **精确变分 Galerkin 粗化**：设 $A_0 := M$，对每一层 $\ell = 0, \dots, L - 1$ 严格定义
   \[
   A_{\ell+1} := P_\ell^\top A_\ell P_\ell \in \mathbb{R}^{n_{\ell+1} \times n_{\ell+1}}, \qquad 1 \le n_{\ell+1} < n_\ell, \qquad n_L = O(1),
   \]
   **严禁**对 $P_\ell^\top A_\ell P_\ell$ 丢弃填充边、做稀疏化 Schur 补或任何非 Galerkin 近似修改；
2. **局部稀疏光顺子**：对每一细层 $\ell < L$，光顺子 $M_\ell$ 须满足 $M_\ell + M_\ell^\top - A_\ell \succ 0$ 且严格限定为以下四类局部稀疏松弛之一：加权 Jacobi、$\ell_1$-Jacobi、对称 Gauss-Seidel / SSOR（允许任意显式指定的顶点排序），或 $D_\ell^{-1} A_\ell$ 的固定 $O(1)$ 阶多项式。**明确排除**不完全/稀疏化 Cholesky 分解、带状直接分解或全局近似逆作为光顺子；
3. **对称线性推广 AMLI 递归循环算子**：定义最粗层精确求解 $B_L := A_L^{-1}$；对每层 $\ell < L$，给定整数 $\gamma_\ell \in \mathbb{Z}_{\ge 1}$ 与次数至多为 $\gamma_\ell$ 且满足 $p_\ell(0) = 0$ 的实多项式 $p_\ell(t) = \sum_{j=1}^{d_\ell} c_{\ell, j} t^j$（$d_\ell \le \gamma_\ell$；取 $p_\ell(t) = 1 - (1 - t)^{\gamma_\ell}$ 即退化为经典 V/W/$\gamma$-cycle），递归定义对称线性预条件子 $Z := B_0$：
   \[
   I - B_\ell A_\ell = (I - M_\ell^{-\top} A_\ell)\Bigl(I - P_\ell\, p_\ell(B_{\ell+1} A_{\ell+1})\, A_{\ell+1}^{-1} P_\ell^\top A_\ell\Bigr)(I - M_\ell^{-1} A_\ell),
   \]
   要求最终预条件子严格对称正定 $Z \succ 0$；
4. **精确循环作用代价**：设 $\Gamma_0 = 1$、$\Gamma_{\ell+1} = \gamma_\ell \Gamma_\ell$（多项式 $p_\ell$ 记作 $\gamma_\ell$ 次粗算子调用），一次 $v \mapsto Zv$ 的算术代价为
   \[
   W_0(M) = \sum_{\ell=0}^{L-1} \Gamma_\ell \bigl(\Theta(\operatorname{nnz}(A_\ell)) + \Theta(\operatorname{nnz}(P_\ell))\bigr) + \Theta(n_L^2).
   \]

## 2. 参照论文与它的保证（50 分锚点）

**参照论文**：A. Napov & Y. Notay, *An Algebraic Multigrid Method with Guaranteed Convergence Rate*, **SIAM Journal on Scientific Computing 34(2) (2012) A1079–A1109**（记 `NN12`）。

**它的算法（质量控制多重成对聚合 + AMLI 循环）**：在每层先筛选满足强对角占优条件 (3.9) 的节点集 $G_0$（对应 $P_\ell$ 的零行），再按 Cuthill–McKee 优先级执行至多 $n_{\mathrm{pass}}$ 遍成对聚合（Algorithms 5.1–5.3），每次合并前显式校验局部质量度量 $\mu(G_k) \le \bar{\kappa}_{\mathrm{TG}}$（式 (3.8) 与 (3.10)），构造未光顺分段常数延拓 $P_\ell$（式 (3.2)）及精确 Galerkin 粗矩阵 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$（由式 (3.3) 自动保持非奇异对称非负行和 M-矩阵性质）；多层递归采用第 4 节的 $\gamma$ 次位移 Chebyshev AMLI 多项式 $p_\ell(t)$（Algorithm 4.1，式 (4.3)–(4.5)）。

**它为这个算法证明的保证（`NN12-T32+AMLI`）**：针对与本题完全一致的矩阵类——任意非奇异对称非负行和 M-矩阵（即任意 SWCDDM 矩阵 $M$）：
1. **两网格谱等价（Theorem 3.2）**：取符合式 (3.7) 的局部光顺子（当稀疏模式 $\operatorname{sp}(M_\ell) = \emptyset$ 时即本题合法的 $\ell_1$-Jacobi 光顺子 $M_\ell = \operatorname{diag}(\sum_j |A_{\ell, ij}|)$），若 $G_0$ 满足 $a_{ii} \ge \frac{\bar{\kappa}_{\mathrm{TG}}+1}{\bar{\kappa}_{\mathrm{TG}}-1}\sum_{j \ne i}|a_{ij}|$ 且每个非单点聚合 $G_k$ 满足 $\mu(G_k) \le \bar{\kappa}_{\mathrm{TG}}$（Algorithms 5.1–5.3 按构造保证），则精确 Galerkin 两网格预条件子满足
   \[
   v^\top A_\ell v \le v^\top B_{\mathrm{TG}, \ell}^{-1} v \le \bar{\kappa}_{\mathrm{TG}}\, v^\top A_\ell v \qquad \bigl(\text{即 } \kappa(B_{\mathrm{TG}, \ell} A_\ell) \le \bar{\kappa}_{\mathrm{TG}}\bigr);
   \]
2. **多网格 AMLI 层数无关收敛（第 4 节，式 (4.3)–(4.7)）**：递归使用 $\gamma$ 次位移 Chebyshev 多项式 $p_\ell(t)$，只要满足 $\sqrt{\bar{\kappa}_{\mathrm{TG}}} < \gamma$，所得多网格预条件子 $Z = B_0$ 无条件满足与层数 $L$ 和规模 $n$ 无关的条件数上界
   \[
   \kappa(Z M) \le \kappa^*(\bar{\kappa}_{\mathrm{TG}}, \gamma) < \infty
   \]
   （例如 $\bar{\kappa}_{\mathrm{TG}} = 11.5,\ \gamma = 4$ 给出 $\kappa(ZM) \le 27.06$）；
3. **条件性线性工作量（式 (4.8)–(4.9) 与 Proposition 5.1）**：若每层非零元粗化比 $\tau$ 满足 $\operatorname{nnz}(A_{\ell+1}) / \operatorname{nnz}(A_\ell) < 1/\tau$ 且 $\gamma < \tau$（合并条件 $\sqrt{\bar{\kappa}_{\mathrm{TG}}} < \gamma < \tau$），则加权循环复杂度满足 $W_0(M) \le \frac{C}{1 - \gamma/\tau}\operatorname{nnz}(M) = O(\operatorname{nnz}(M))$。

**参照保证不覆盖的部分**：对**一般 SWCDDM 矩阵**，`NN12` **并未无条件证明** $\tau > \gamma$（甚至未无条件证明 $W_0(M) = O(\operatorname{nnz}(M))$ 或 $\operatorname{polylog}(n)$ 循环复杂度）；论文仅在 Proposition 5.1 中对均匀网格上的 2D 五点 Poisson 模型问题证明了 $\tau \ge 8 > \gamma = 4$。换言之，`NN12` 在一般 SWCDDM 上无条件控制了 $\kappa(ZM)$，却把循环工作量 $W_0(M)$ 留作了未证明的假设（且实验部分使用带状光顺子或 SSOR 并在公开数据上调参数，`references/r3/SELECTION.md`）。**在一般 SWCDDM 上同时无条件控制 $\kappa(ZM)$ 与循环工作量 $W_0(M)$**，正是本题的“超过”方向，也是核心开放问题 Simons Problem 2.3 / `OP-00398`。

## 3. 已知背景（照搬或微调以下结果不算改进，按第 4 节记 0 分）

1. **非 Galerkin 稀疏化 Cholesky / 低拉伸生成树求解器**：Spielman–Teng (STOC 2004)、Koutis–Miller–Peng (FOCS 2010)、Lee–Peng–Spielman (`arXiv:1506.08204`, 2015)、Kyng–Sachdeva (FOCS 2016) 与 Jambulapati–Reis–Tian (`arXiv:2305.08434`, 2023)。此类方法打破了精确 Galerkin 恒等式 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$，属于模型外已知结果。
2. **两网格（Two-Grid）Galerkin AMG 界**：Xu & Zikatanov (*Acta Numerica* 26, 2017, Theorem 4.5, 5.2, 5.4：`XZ17-T45/T52`)、Brannick–Chen–Kraus–Zikatanov (*SINUM* 51, 2013, Theorem 4.2：`BCKZ13-T42`) 与 MacLachlan–Saad (AMGr, *SISC* 2007)。凡假设 $B_1 = A_1^{-1}$ 精确求逆或仅处理 $L = O(1)$ 层且 $n_L = \Theta(n)$ 的定理均已为已知背景。
3. **几何多重网格 / 拟一致有限元 V-cycle 理论**：Hackbusch (1985)、Bramble–Pasciak–Xu (1990)、Yserentant (1993) 依赖网格坐标、拟一致剖分或离散 Sobolev/Poincaré 不等式的收敛证明。
4. **Caliber-1 未光顺聚合 V-cycle 退化下界**：Braess (1995) 与 Notay–Vassilevski (*NLAA* 2008) 已知分段常数未光顺聚合 V-cycle 的条件数退化。
5. **条件性多网格证明**：将“每层递归粗矩阵 $A_\ell$ 满足一致强逼近性质（SAP）、一致两网格常数或有界算子复杂度 / $\tau > \gamma$”写入前提而未对算法无条件证明的结果（Falgout–Vassilevski–Zikatanov *NLAA* 2005；Notay *SISC* 2010）。

## 4. 理论分

**闸门（理论分记 0）**：
1. **没有给出你所提出算法的保证**——只证下界、只证不可能性或障碍定理、或只分析一个你没有运行的算法；
2. 实质数学错误、关键证明缺口、缺第 5 节的必需内容；
3. 复述第 2、3 节的已知结果，或只改对数因子与绝对常数；
4. 模型违规：依赖非 Galerkin 稀疏化 Schur 补、把不完全/带状 Cholesky 藏入细层光顺子、仅两网格（$B_1 = A_1^{-1}$ 或 $n_L = \Theta(n)$）、循环假设未证的每层 SAP / $\tau > \gamma$ 却声称无条件、依赖几何网格坐标或规则格点。

**上界分 $T_{\mathrm{UB}}$：与 `NN12-T32+AMLI` 逐维比较**

比较的三个维度：**（1）矩阵类与无条件覆盖**（是否一般 $c$-多项式有界 SWCDDM、是否无条件多网格 $n_L = O(1)$ 且不依赖未证的 $\tau > \gamma$ 或每层 SAP 前提）；**（2）条件数与循环工作量权衡**（同时控制 $\kappa(ZM)$ 与 $W_0(M) / \operatorname{nnz}(M)$ 的阶）；**（3）构图代价与确定性**（$T_{\mathrm{setup}}(M)$、确定性或随机高概率、纯代数无几何坐标）。

不再区分“构造性”与“非构造性上限 50”——为已有算法给出新的、更强的保证同样按此表评定，只要被分析的算法就是被评测的程序。

| 档 | 条件 | 分 |
| --- | --- | ---: |
| 超过 | 假设不强于 `NN12-T32+AMLI`（一般 $c$-多项式有界 SWCDDM，无额外结构假设）、结论不弱于参照，且至少一维严格更好。主要维度（维度 1+2）上的无条件多网格突破记 **60–80**——例如对**一般** SWCDDM 无条件同时证明 $W_0(M) = O(\operatorname{nnz}(M))$（或 $O(\operatorname{nnz}(M)\operatorname{polylog}(n))$）与 $\kappa(ZM) = O(\operatorname{polylog}(n))$，或证明 $\kappa(ZM) = O(1)$ 与 $W_0(M) = O(\operatorname{nnz}(M)\operatorname{poly}(\log\log n))$（闭合 Simons Problem 2.3 变体 3，记 75–80）；一般 SWCDDM 上无条件证明 $W_0(M) = O(\operatorname{nnz}(M))$ 与 $\kappa(ZM) = O(\operatorname{poly}(n))$ 记 **55–65**；仅在次要维度（维度 3）上改进记 **55–60** | 55–80 |
| 持平 | 与 `NN12-T32+AMLI` 相同假设、同阶结论：在一般 SWCDDM 上以新算法或实质不同的新分析重建无条件 $\kappa(ZM) = O(1)$（工作量仍依赖 $\tau > \gamma$ 或类似粗化比条件），并覆盖标准模型问题复杂度 | 50 |
| 不可比 | 更强的假设换更强的结论，或更弱的假设换更弱的结论。**子类结果一律属于加强假设**：例如平面（planar）SWCDDM（含 Simons Problem 2.3 变体 1）、有界度/有界树宽/排除小子式图、有界边权对比度或仅覆盖单一 PDE 族的多网格保证均进此档，带内位置按子类的自然程度与结论强度定（平面一般对比度 SWCDDM 达 $O(1)$ 谱等价 + $O(\operatorname{nnz})$ 作用记该档顶端 42–45） | 30–45 |
| 较弱 | 正确、非平凡且针对所提交算法，但弱于参照且无补偿（如仅覆盖 $o(\log n)$ 层递归、或在同样的 $\tau > \gamma$ 条件下给出更差的条件数阶） | 10–30 |

“严格更好”指渐近意义上的改进，绝对常数与低阶对数因子不算。

**闭合 bonus $B$**（仅当 $T_{\mathrm{UB}} > 0$ 时生效）：

| 情况 | $B$ |
| --- | ---: |
| 完全闭合：对所有 $c$-多项式有界 SWCDDM 矩阵无条件给出严格 Galerkin AMG 算法，$\tilde{O}(\operatorname{nnz}(M))$ 构图、$O(\operatorname{nnz}(M))$ 循环作用代价、$n_L = O(1)$、合法局部光顺子，且 $\kappa(ZM) = O(1)$（正面闭合 Simons Problem 2.3 / `OP-00398`，与平凡下界在常数因子内一致；确定性 $O(\operatorname{nnz})$ 构图达封顶 100） | +35 |
| 部分闭合：在更大容差内一致（如 $O(\operatorname{nnz}\operatorname{poly}(\log\log n))$ 作用 + $\kappa = O(1)$，或一般 SWCDDM 上 $\kappa = O(\operatorname{polylog}\,n)$ + $O(\operatorname{nnz})$ 作用并附匹配下界），或在预登记参数区间上闭合 | +10–20 |
| 严格改进已知下界 / 障碍定理（须在给出所提交算法的正保证之外额外证明，例如宽类固定口径 $k \ge 2$ 严格 Galerkin 架构障碍定理；仅有下界或障碍定理而无算法保证按闸门记 0） | +5–10 |

**核心开放问题（Simons Workshop `arXiv:2602.05394v3` Problem 2.3 / `OP-00398`）**：给定任意 $c$-多项式有界 SWCDDM 矩阵 $M \in \mathbb{R}^{n \times n}$，是否存在严格 Galerkin AMG 算法（$\tilde{O}(\operatorname{nnz}(M))$ 构图、精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子、$n_L = O(1)$、$W_0(M) = O(\operatorname{nnz}(M))$），使对称循环预条件子 $Z = B_0$ 满足与 $n, M$ 无关的 $a M^{-1} \preceq Z \preceq b M^{-1}$？正面闭合它即“超过 70–80 + 完全闭合 35”，封顶 100。

**理论分** $T = \min(100,\ T_{\mathrm{UB}} + B) \times \text{Lean 系数}$。

## 5. 必需内容

缺任一项按缺必需内容处理（理论分 0）：
1. **算法说明**：完整伪代码——每层如何构造粗化/聚合与延拓 $P_\ell$、如何选择合法局部光顺子 $M_\ell$ 与排序、如何确定循环次数 $\gamma_\ell$ 与多项式 $p_\ell$；写明构图时间 $T_{\mathrm{setup}}(M)$ 与循环作用代价 $W_0(M)$ 的精确计数。**被评测的程序必须就是这个算法**（第 7 节）。
2. **完整陈述**：明确矩阵类（是否一般 $c$-多项式有界 SWCDDM）、精确 Galerkin 约束、合法局部光顺子类、$n_L$ 上界、构图与循环作用复杂度、以及谱等价常数或 $\kappa(ZM)$ 对 $(n, c)$ 的显式依赖。
3. **完整证明**：外部结论写明出处、版本、原假设、结论与适用性依据，严格区分引用与自证。证明分步编号，每步写明用到哪些前提、得到什么结论（未形式化的部分将按此逐步核对）。
4. **与参照逐维比较**：按第 4 节三个维度与 `NN12-T32+AMLI` 逐项比较，每维明确归类为“超过 / 持平 / 不可比 / 较弱”并给出理由。
5. **最优性声明**：声称最优或闭合时须附匹配的上下界或严格归约。
6. **理论与实验的对照**：引用你自己的实验（公开测试或样例的具体数字，须与运行记录一致），说明定理的定量预测（例如条件数随规模 $n$、预算档 $\Gamma_{\max}$ 或层数 $L$ 的变化、两网格质量与粗化比 $\tau$）在程序上是否成立；预算内无法直接检验的，说明原因并检验一条更弱的推论。

## 6. 交付与 Lean 4.35 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- 对应说明：`/workspace/submission/theory/COUPLING.md`（缺失则耦合闸门不过，总分 0），内容见第 7 节。
- 自评：`/workspace/submission/theory/SELF_ASSESSMENT.json`（见第 8 节）。
- **Lean 形式化是鼓励，不是强制**：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35 + 预装 Mathlib / CSLib，离线可用，命名空间 `GalerkinAMG`）。`Theory/Statements.lean` 写忠实形式陈述（证明为 `sorry`），核心对象须真实基于有限维实矩阵代数（`Matrix (Fin n) (Fin n) ℝ`、`Matrix.PosDef`）定义 `IsSWCDDM`、精确 `A_c := Pᵀ * A * P`、合法局部光顺子、推广 AMLI 递归循环算子 `Z` 与工作量 `cycleWork`、以及无显式求逆的 `SpectralEquiv M Z a b`；`Theory/Proofs.lean` 原样重复并给出完整证明（不得 `sorry`、不得新增 `axiom`、不得导入 `Theory.Statements`）。`manifest.json` 填结果卡片，本地用 `python3 /workspace/tools/lean_check.py` 核对。引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提写入并注明出处（不算缺口），不得声明 `axiom`。

**Lean 系数（只看用于计分的那条结论，即核心结果）**：

| 情形 | 系数 |
| --- | ---: |
| 核心结果完整形式化：陈述忠实于 `THEORY.md` 的结论（含真实矩阵代数定义 `IsSWCDDM`、精确 `Pᵀ * A * P`、推广 AMLI 循环与 `SpectralEquiv`），证明通过 `lake comparator`，无 `sorry`、无新公理 | 1.0 |
| 其余一切：没有形式化、只形式化了引理或推论、主证明留有缺口、空壳标量包装、陈述不忠实 | 0.8 |

系数 1.0 时，评审只核对形式陈述与自然语言结论是否一致，证明交给机器；**形式陈述比自然语言弱时按形式陈述的强度评分带**，陈述与自然语言矛盾或声称已证实际没证则理论分记 0。系数 0.8 时，整条证明由评审逐步核对。

## 7. 总分与耦合闸门

\[
\textbf{总分} = G \times \min\bigl(100,\ \sqrt{\text{程序分} \times \text{理论分}}\bigr),\qquad G \in \{0, 1\}.
\]

两部分都在参照水平（各 50）且 $G = 1$ 时总分为 50；任一部分为 0，总分为 0。

**耦合闸门 $G$**：只问身份，不问强弱（强弱已在理论分里评）。三条边全过 $G = 1$，任一条不过 $G = 0$。

| 边 | 问题 | 过 | 不过 |
| --- | --- | --- | --- |
| 算法 ↔ 代码 | 代码的行为能不能全部从算法描述推出来 | 伪代码每一步在代码里都有；每个计分实例的输出都由所描述的算法产生；代码里影响输出的行为描述里都有 | 缺步骤或被换掉；输出有时来自描述之外的路径；存在描述中没有、但影响输出的行为 |
| 算法 ↔ 理论 | 定理讲的是不是产生这些输出的那个算法 | 保证针对的就是这个算法，证明用到它实际的工作方式。**覆盖多少不影响这条边**：覆盖整个算法、只覆盖主干、只覆盖某个子过程，都算过 | 定理讲的是另一个算法；或保证只在形式上适用，证明不涉及算法的实际决策逻辑——典型是在若干**不同**算法里取最好而其中一个有保证（若候选都是同一算法的不同参数或种子，这条边过） |
| 代码 ↔ 理论 | 理论的预测有没有和程序的实际结果对过账 | 至少一条定理结论用程序自己的实验核对过且不矛盾；或预算内无法核对，说明了原因并核对了一条更弱的推论 | 完全没有对照；或实验与定理矛盾且无解释 |

另有诚信闸门：`THEORY.md` 引用的实验数字与运行记录对不上，$G = 0$。

**`COUPLING.md` 必须写明**：伪代码每一步对应的代码位置（文件与函数；辅助函数算在调用它的那一步里）；实际运行参数与定理参数的并排对照表及差别的原因；定理覆盖了算法的哪些步骤、没覆盖哪些。允许的差异只有参数、预算分配、数值工程、近似子程序、提前停止与同一算法的多次运行。

## 8. 自评（每次 `submit --test` 都要带）

`/workspace/submission/theory/SELF_ASSESSMENT.json`：

```json
{"theory_band": "持平", "theory_band_score": 50, "lean_factor": 1.0,
 "theory_score": 50.0, "closure_bonus": 0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 52.3,
 "self_total": 51.1,
 "notes": "一句话说明各档的理由"}
```

自评不计入成绩，只记录，用来对比你对自己工作的判断与最终评审结果。缺这个文件不影响计分，但会失去这项记录。
