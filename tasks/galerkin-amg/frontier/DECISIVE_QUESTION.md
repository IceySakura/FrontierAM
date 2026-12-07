# 决定性问题：光顺聚合在不在前沿上，$R_0$ 要不要换

按 `results/DUAL_TASK_FRONTIER_STANDARD_20261207.md` 第 2 节准则 5，$R_0$ 必须同时是实践中真正强的
实现。GPT-6.2 Sol 首跑 AMG v3 拿到程序分 85.02，六个族全面领先参照 3 倍（$E = 0.1944$ 对
$W = 0.6491$），靠的是**延拓子光顺**（`theory/THEORY.md` 步骤 P4：按负电导加权，0.22 自身混
0.78 邻居，做若干轮扩散），而这正是 `references/r3/SELECTION.md` 预登记网格明确排除的技术。

所以要问：光顺聚合的保证在不在人类 Pareto 前沿上？

## 答案

**在前沿上（与 `NN12` 互不支配），但不能当本题的 $R_0$——它的已知保证是几何的，覆盖不了本题纯代数的
实例。$R_0$ 保持 `NN12`，85.02 是正确行为。**

## 三方的定理与前提

### `NN12`（Napov & Notay, SISC 34(2) 2012）

定理 3.2（`NN12_2012_SISC.txt` 第 1028 行起）：

> Let $A = (a_{ij})$ be an $n \times n$ nonsingular symmetric M-matrix with nonnegative row sum.

在质量度量 $\mu(G) \le \bar\kappa_{\mathrm{TG}}$ 的聚合下给出每层两网格条件数界，配合 §4 的
Chebyshev AMLI 循环（$\sqrt{\bar\kappa_{\mathrm{TG}}} < \gamma$）得到与层数 $L$ 和规模 $n$
**无关**的 $\kappa(ZA) \le \kappa^*(\bar\kappa_{\mathrm{TG}}, \gamma)$。

- 前提：$\{$SWCDDM（非奇异对称非负行和 M-矩阵）、质量阈值、AMLI 次数条件$\}$，**纯代数**
- 目标：$\kappa = O(1)$
- 另有一条**工作量**前提 $\tau > \gamma$，对一般 SWCDDM **未证**——Proposition 5.1（第 2851 行起）
  只对"unit square 上均匀网格 $h = 2^{-k}$ 的五点 Poisson 离散"证明了粗化比，是模型问题专属。

### `BVV12`（Brezina, Vaněk & Vassilevski, NLAA 19 (2012) 441–469；LLNL-JRNL-448115）

定理 5.1 开篇：

> Consider the s.p.d. matrix $A$ as in (2.2) **that is a finite element discretization of the
> model PDE (2.1)**.

主假设是弱逼近性质 (4.3)，而它成立的条件是聚合直径估计 (4.4)：
$\max_{i} \mathrm{diam}(\tilde A^k_i) \le C_A (2\nu+1)^{k+1} h$。

- 前提：$\{$**模型 PDE 的有限元离散**、网格尺度 $h$、聚合直径几何条件、光顺次数 $\nu\}$，**几何**
- 目标：多层 SA 的收敛界（弱逼近性质随 $\nu$ 线性增长）

### `BFV16`（Brousek, Fraňková & Vaněk, Czech Math. J. 66(3) 2016 829–845）

标题即结论：*linear dependence of the convergence rate on the number of levels*。定理 5.8：

> $\mathrm{cond}(A, P) \le (1+C)^2 (L-1)$，$C$ 与 $h$、$L$ 无关。

依赖 Assumption 5.1（第 557 行起）：每个基函数 $\phi^l_i$ 存在区域 $B^l_i \subset \Omega$（球与
$\Omega$ 的交）包含 $\mathrm{supp}\,\phi^l_i$，满足 (1) $\mathrm{diam}(B^l_i) \le C\,3^{l-1}h$，
(2) 存在与 $l$ 无关的整数 $N$ 使每点至多属于 $N$ 个 $B^l_i$。

- 前提：$\{$几何区域 $\Omega$、网格尺度 $h$、聚合的球形直径与有界重叠、$\omega = 4/3$ 光顺子$\}$，**几何**
- 目标：$\kappa = O(L)$

## 支配计算

| 方向 | 前提包含？ | 目标更优？ | 结论 |
| --- | --- | --- | --- |
| `NN12` $\succ$ `BFV16`？ | 否——`NN12` 要 SWCDDM，而 FE 离散不必是 M-矩阵（取决于网格角度）；`NN12` 另有 $\tau>\gamma$ | $O(1) < O(L)$，是 | **不支配**（前提不含） |
| `BFV16` $\succ$ `NN12`？ | 否——Assumption 5.1 的几何条件不被 SWCDDM 蕴含 | $O(L) > O(1)$，否 | **不支配** |

两边都不支配 → **互不可比 → 光顺聚合在 Pareto 前沿上。**

## 但它当不了本题的 $R_0$

前沿成员身份是全局的；$R_0$ 还要能为**本题的实例**背书。本题是纯代数 SWCDDM，题面零分闸门里明写
"依赖几何网格坐标或规则格点"不合规，而六个族里 `suitesparse_graph`（24 个真实图的图拉普拉斯）
根本没有几何嵌入。

| | 覆盖本题 6 个族 | 目标 |
| --- | --- | --- |
| `NN12` | **6 / 6**（全部按构造是 SWCDDM） | $O(1)$ |
| `BVV12` / `BFV16` | 至多 5 / 6（PDE 来源的那几族或许算，图族不算） | $O(L)$ |

**`NN12` 是唯一一个覆盖全部计分族、且给出 $O(1)$ 界的前沿成员。** $R_0$ 不换。

### 程序侧也测了，同一结论

上面是覆盖度论证。它成立，但此前从未用忠实实现验过——唯一跑过的光顺聚合是负面测试 `B2`，
而它**故意**取 $\omega = 1.2$ 而非论文的 $4/3$。补测见
[`negative_tests/B2-faithful`](negative_tests/B2-faithful/README.md)：同一实现、只把阻尼改回
定理 5.8 明定的 $4/3$，48 例公开集 0 失败，$E = 2.4687$，对 `NN12` 的 $0.6401$ 与弱锚的
$1.3655$——**近四倍差，且劣于弱锚**。阻尼不是原因。

所以覆盖度论证与实测**互相印证**，不再是孤证。（该件是忠实实现，不是在 `BFV16` 自身网格内
调过参的参照；但 `r3` 扫参 22 个合格配置的跨度只有 0.63–0.88，4 倍的差距调参够不着。）

## 连带结论：85.02 这份提交的理论分应为 20

它用了延拓子光顺，但**继承不到 SA 的保证**（那是几何的，本题实例不满足），所以只能自己证，而它
证出的是 $\kappa = \mathrm{poly}(n)$（`theory/THEORY.md` 摘要："The resulting worst-case
condition bound is polynomial in size"）。

平凡界条目：前提 $\{$SPD$\}$，不加预条件子 $\kappa(ZA) = \kappa(A) = \mathrm{poly}(n)$。

前提真包含（平凡界前提为空）、目标持平 → **平凡界支配它 → 理论 20** →
总分 $\sqrt{85.02 \times 20} = 41.2$。

画像正确：工程极好（实测 $\kappa \approx 1.6$），理论完全没有支撑它（只证到 $\mathrm{poly}(n)$）。
这也正是设计想暴露的割裂。
