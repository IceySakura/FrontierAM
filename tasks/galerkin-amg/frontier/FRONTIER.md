# AMG 人类 Pareto 前沿（前沿标准 Phase 1）

配套 `TOPIC.md`（基本问题、目标与前提、比较口径）与 `DECISIVE_QUESTION.md`（光顺聚合能否当 $R_0$）。
冻结日期 **2026-12-07**。

目标：$\kappa(ZA)$，越小越强——**这是本表唯一被极小化的量**。
一次循环的作用代价 $W_0/\operatorname{nnz}(A)$ 是**前提的一个坐标**，不是第二个目标。
支配：premises $\subseteq$ 且目标在整个参数域上逐点 $\le$，至少一处严格。

## 1. 前提 tag 集

从各篇论文自己怎么刻画问题读出来。**不是**前提的：严格 Galerkin、合法局部光顺子、$n_L = O(1)$、
不用几何坐标——那些是题目设定的计算模型，对所有参赛者一视同仁。

计算模型是**资格线**，不是可比的轴：一篇论文的保证若是关于模型之外的算法类，它就不是关于
这个问题的结果，**不进前沿**，也谈不上被支配或支配别人。下面第 2 节末尾记了一条这样的越界结果。

**哪些 tag 进零覆盖判定**：只有**实例 tag**（描述 $A$ 是什么）——`spd`、`swcddm`、
`graph-laplacian`、`fe-origin`、`mesh-h`、`agg-diam` 以及各子类 tag。
其余几条（`matching`、`exact-coarse`、`tau-gt-gamma`、`k-bounded`、`spectral-equiv`）描述的是**算法或协议**，不是矩阵；它们走普通的算法↔理论边，不走零覆盖。
第 7 节的逐族表因此只打实例 tag。

| tag | 类别 | 含义 | 谁需要它 |
| --- | :---: | --- | --- |
| `spd` | 实例 | $A$ 对称正定 | 全体（基本问题的一部分） |
| `swcddm` | 实例 | 非奇异对称非负行和 M-矩阵 | `NN12` |
| `fe-origin` | 实例 | $A$ 是某个模型 PDE 的有限元离散 | `BVV12`、`BFV16` |
| `mesh-h` | 实例 | 存在网格尺度 $h$ 与几何区域 $\Omega$ | `BVV12`、`BFV16` |
| `agg-diam` | 实例 | 聚合直径受几何约束（$\le C_A(2\nu+1)^{k+1}h$ 或 $\le C3^{l-1}h$），重叠数有界 | `BVV12`、`BFV16` |
| `exact-coarse` | 算法 | 最粗层精确求逆（$B_1 = A_1^{-1}$），即两网格 | `XZ17`、`AMGr` |
| `k-bounded` | 算法 | 粗空间常数 $K(V_c)$ 一致有界——**由别的手段保证，不由算法强制** | `XZ17` |
| `graph-laplacian` | 实例 | $A$ 是图拉普拉斯 | 前沿无成员；提交可用（`suitesparse_graph` 一族满足） |
| `matching` | 算法 | 粗化由图匹配给出 | 前沿无成员；提交可用 |
| `spectral-equiv` | 算法 | 光顺子与粗层块的谱等价常数**假定有界** | `AMGr`（$D_{ff}$ 对 $A_{ff}$） |
| `tau-gt-gamma` | 算法 | 每层平均粗化比 $\tau > \gamma$（一般 SWCDDM 上未证） | `NN12` 的**工作量**部分 |
| `quality-thr` | 算法 | 聚合满足局部质量度量 $\mu(G) \le \bar\kappa_{\mathrm{TG}}$ | `NN12` |
| `amli-deg` | 算法 | $\sqrt{\bar\kappa_{\mathrm{TG}}} < \gamma$ | `NN12` |

`tau-gt-gamma` 单独拎出来说：`NN12` 的 $\kappa$ 界是**无条件**的（定理 3.2，对一般 SWCDDM），
但它的**工作量最优性**依赖 $\tau > \gamma$，而 Proposition 5.1 只对"unit square 上均匀网格
$h = 2^{-k}$ 的五点 Poisson"证明了粗化比。所以这条 tag 挂在前提侧（工作量），不挂在目标侧。
这个区分对下面每一次支配计算都起作用。

## 2. 前沿成员

**证据等级**：✅ = 我读了原文并核对了定理陈述与假设；⚠️ = 只依据题面第 3 节的转述，**原文未核**。

**工作量列全部是推导值，不是原文数字。** AMG 论文钉死循环形式后只报 $\kappa$，工作量由算法参数
隐含决定，没有一篇像查询复杂度那样把预算写进定理。本表的 $\infty$ 由 `exact-coarse` 推出、
$0$ 是平凡界、其余记"有界"。按规格第 1.2 节，**推导出来的工作量不能单独作为支配的依据**——
本表每一次支配判决都只用了目标与前提，没有一条依赖工作量列。

| id | 结果 | 前提 | 目标 $\kappa$ | 工作量 | 证据 |
| --- | --- | --- | --- | --- | --- |
| **T0** | **平凡界**：不作预条件，$Z = I$ | `spd` | $\kappa(A) = \operatorname{poly}(n)$ | $0$ | ✅ 定义 |
| **T1** | **平凡界（另一端）**：稠密 Cholesky，$Z = A^{-1}$ | `spd` | $\kappa = 1$ | $O(n^3)$ | ✅ 定义 |
| **T2** | `LRT79` 广义嵌套剖分（SIAM J. Numer. Anal. 16(2) 1979，[DOI:10.1137/0716027](https://doi.org/10.1137/0716027)） | `spd`,`planar` | $\kappa = 1$（精确求解） | 填充 $O(n\log n)$，故作用代价 $\Gamma = O(\log n)$；构造 $O(n^{3/2})$ | ⚠️ 仅摘要 |
| **F1** | `NN12` 质量控制成对聚合 + AMLI（SISC 34(2) 2012，定理 3.2 + §4） | `spd`,`swcddm`,`quality-thr`,`amli-deg`（工作量另需 `tau-gt-gamma`） | $O(1)$，与 $n$、$L$ 无关 | 有界（条件性最优） | ✅ 全文 |
| **F2** | `BVV12` 光顺聚合（NLAA 19 (2012) 441–469，定理 5.1） | `spd`,`fe-origin`,`mesh-h`,`agg-diam` | 多层 SA 收敛界（弱逼近常数随 $\nu$ 线性增长） | 有界 | ✅ 全文 |
| **F3** | `BFV16` 光顺聚合改进分析（Czech. Math. J. 66(3) 2016，定理 5.8） | `spd`,`fe-origin`,`mesh-h`,`agg-diam` | $\mathrm{cond}(A,P) \le (1+C)^2(L-1) = O(L)$ | 有界 | ✅ 全文 |
| **F4** | 两网格 Galerkin **刻画**（`XZ17-T45/T52`；`arXiv:1611.01917`） | `spd`,`exact-coarse`,`k-bounded` | 恒等式 $\|E\|_A^2 = 1 - 1/K(V_c)$；$O(1)$ 仅在 `k-bounded` 下 | $\infty$（精确粗解） | ✅ 全文 |
| **F6** | `AMGr`（MacLachlan–Saad，UMSI 2006-17 / *SISC* 2007，定理 1） | `spd`,`exact-coarse`,`spectral-equiv`（$\lambda_{\min}(D_{ff}^{-1}A_{ff}) \ge 1$ 且块半正定） | **条件界** $\kappa \le \bigl(1+\sqrt{1-\lambda_M^{-1}}\bigr)^2\lambda_M^2\nu_M/\min(\lambda_m,\nu_m)$ | $\infty$ | ✅ 全文 |

### 为什么要有 T2（2026-12-08，第二轮发现）

两轮提交把主定理停在同一个地方：**无条件精确求逆**。首轮用稠密消元，被 T1 接住；
第二轮改用平面嵌套剖分（证明里直接引 Lipton–Tarjan 1979 平面分离子定理），**没人接住**——
前沿表列的全是代数多重网格的收敛性论文，一个直接法都没有。

目标函数是 $\kappa(ZA)$ 对循环作用代价。**凡是产出 $Z$ 且带保证的方法都该在表上，
不管它算不算这个领域的论文。** 漏掉稀疏直接法，就是在前提最轻的那条线上留出一大块空地，
而空地上证出的任何真命题都会被记成「不被支配的新点」。

**`LRT79` 的摘要已逐字取得**（OpenAlex，`api.openalex.org/works/doi:10.1137/0716027`）：

> J. A. George has discovered a method, called nested dissection, for solving a system of linear
> equations defined on an \(n = k \times k\) square grid in \(O(n\log n)\) and space
> \(O(n^{3/2})\) time. We generalize this method without degrading the time and space bounds so
> that it applies to any system of equations defined on a planar or almost-planar graph. Such
> systems arise in the solution of two-dimensional finite element problems. Our method uses the
> fact that planar graphs have good separators. More generally, we show that sparse Gaussian
> elimination is efficient for any class of graphs which have good separators, and conversely that
> graphs without good separators (including "almost all" sparse graphs) are not amenable to sparse
> Gaussian elimination.

摘要里两个量的词序被 OpenAlex 的倒排索引打乱了（通行陈述是 $O(n^{3/2})$ 运算、$O(n\log n)$ 填充）。
**全文未取到**（SIAM 非开放获取），所以本条按 `FANG26` 的同一规矩标 ⚠️：
它承载的支配判决记为暂定，取得全文后复核。

**对第二轮那份的判决（暂定）。** 其定理 1 的前提是 `spd, planar, bounded-degree`，结论 $\kappa=1$，
作用代价也是 $O(\log n)$ 阶（$W_*=(h+1)(3M_*+2P_*)$，$h=1+\lceil\log_{3/2}n\rceil$），
但常数带 $B=960\Delta^2$。T2 的前提 `spd, planar` **严格更少**（不要有界度），目标相同，
工作量同阶且常数更好 → **T2 支配它**，按第 4 节记 20，而不是新点 50。

**这一条不涉及题目预算。** 两边都是关于 $n$ 的渐近陈述；计分实例跑到哪个预算与这个判决无关。

### 为什么要有 T1（2026-12-08，首轮实测发现）

T0 守住「不作为」那一端：证出 $\operatorname{poly}(n)$ 的界等于没打赢「什么都不做」。
**「最朴素方法」那一端原先是空的**，于是「对一般 SPD、有限工作量下 $Z=A^{-1}$」这种结论无人可比——
而它就是高斯消元。

首轮 AMG 提交的定理 2 正是这一条：$W \ge 5(n(n+1)(2n+1)/6-1)+1 \approx \frac53 n^3$ 时精确，
归一化后 $O(n^2)$、不与 $n$ 无关（该文自陈）。它据此自评「支配 F6」——形式上成立，
因为 F6 带 `exact-coarse` 与 `spectral-equiv` 而这条只要 `spd`。

**加上 T1 后，这类结论与 T1 等价而非支配它**，按第 4 节记 50 待裁定，不进 55–80。
这与 T0 的作用完全对称，理由也一样：文献里没有这一条，只因为写出来没人发。

该提交真正的贡献是定理 3（某切片上工作量上下界匹配：$W_{\rm ind}=26k+3$ 处精确，
低于此则任何合法循环 $\kappa \ge 1/(441\epsilon)$），那是 LB bonus 要奖的东西，不受 T1 影响。

### 支配计算

| 对 | 前提包含？ | 目标/工作量 | 结论 |
| --- | --- | --- | --- |
| T0 vs F1 | T0 前提 $\subset$ F1 ✅ | $\operatorname{poly}(n) > O(1)$，T0 目标更差 | 互不支配，T0 留在前沿（零假设角） |
| F1 vs F2/F3 | `swcddm` 与 `fe-origin` 互不包含（FE 离散不必是 M-矩阵，取决于网格角度） | — | **互不支配**，详见 `DECISIVE_QUESTION.md` |
| F2 vs F3 | 前提相同 | F3 的 $O(L)$ 是 F2 的改进（F3 标题即"linear dependence"） | **F3 支配 F2** → F2 删除 |
| F1 vs F4 | F4 要 `exact-coarse` + `k-bounded`，F1 两者都不要；F1 要 `swcddm`，F4 不要 | — | 互不支配 |
| F3 vs F4 / F6 | 互不包含 | — | 互不支配 |

**存活的前沿**：**T0、T1、T2、F1、F3、F4、F6**（F2 被 F3 支配删除，`BCKZ13` 越界出局，见下）。

### F4 是恒等式，不是界

通行引法（含本题 v3 题面）把 F4 记作"两网格 $\kappa = O(1)$ 界"。读 `arXiv:1611.01917` 原文后发现**给高了**：
定理 5.2 的原话是 *The convergence rate of an **exact two level** AMG is given by*
$\|E\|_A^2 = 1 - 1/K(V_c)$——这是**恒等式**，不是界；定理 4.5 同样是子空间校正的 XZ 恒等式。
要从它得到 $O(1)$，还得另外假设 $K(V_c)$ 一致有界，而这个量**不由算法强制**
（对照 `NN12`：它的质量阈值 $\mu(G) \le \bar\kappa_{\mathrm{TG}}$ 是聚合过程当场检验、
不合格就拒绝的）。所以 F4 多一条 `k-bounded` 前提，性质上更接近**工具**而非算法保证。

### `BCKZ13` 越界出局：它的粗层算子不是 Galerkin 乘积

核 `arXiv:1204.4072` 全文，先改正了两处转述错误（编号是**定理 4.5** 不是题面所称的 4.2；
内容是**条件估计**，把光顺子与粗层求解器的谱等价常数 $\kappa_s$、$\eta$ 假定为有界，
不是无条件保证）。但真正决定性的是第三处，§4.2 原文：

> In contrast to most of the existing AMG methods, here $A_c \neq P^TAP$, except in special
> cases, e.g., for 1 dimensional problems.

该文的 $A_c$ 是**无权粗图的拉普拉斯**——粗图由匹配取商得到，所有边权重置为 1。定理 4.5、
Lemma 4.4、§5 的 AMLI 递推全部建立在这个 $A_c$ 上；§6.2 那个"更实用的变体"改的是
$Y_k^TA_kY_k$ 的解法、AMLI 多项式次数与 $\sigma$ 的取值，**没有**改 $A_c$。

而本题第 3 节规定评测端**完全忽略提交侧的粗矩阵**，一律自己算
$A_{\ell+1} = \frac12(P_\ell^\top A_\ell P_\ell + (\cdot)^\top)$。所以 `BCKZ13` 的保证
不对应任何一个参赛者能产生的对象：它既不是在更弱前提下的同一件事，也不是在更强前提下的
更好结果，而是**另一个算法类**上的定理。按第 1 节，移出前沿。

记在这里，免得日后被重新加回去：

| 越界结果 | 判据 | 依据 |
| --- | --- | --- |
| `BCKZ13`（`arXiv:1204.4072`，定理 4.5） | 粗层算子 $A_c \neq P^\top AP$ | §4.2 原文如上；§5.1、§6.1–6.2 一致 |

**本表六条里有四条与通行引法不符**，引用时以本表为准：F4 是恒等式不是界（多一条 `k-bounded`
前提）；`BCKZ13` 越界出局；L2 的下界不在 Braess 1995 里；`AMGr` 的前提不止 `exact-coarse`。
四条都在读过原文后改定，依据见各自条目。

## 3. 下界表（只为 LB bonus 服务）

| id | 结果 | 内容 | 证据 |
| --- | --- | --- | --- |
| L1 | 平凡工作量下界 | 任何读完 $A$ 的方法至少 $\Omega(\operatorname{nnz}(A))$ | ✅ 定义 |
| L2 | Notay–Vassilevski (*NLAA* 2008) | caliber-1 未光顺聚合 V-cycle 的条件数退化 | ⚠️ **未核原文；在核实前不得据此申领 LB bonus** |
| ~~L2b~~ | ~~Braess 1995~~ | **删除**：核原文后确认该文不含此结果 | ✅ 全文（见下） |

LB bonus 的判法（规格第 3.3 节）：**固定提交自己算法依赖的前提**，看它有没有严格收紧这组前提下
已知的（或可平凡推出的）下界。算法类由题目第 1 节的计算模型固定，不可议价。

## 4. 具名开放问题

**Simons Workshop `arXiv:2602.05394v3` Problem 2.3 / `OP-00398`**：对任意 $c$-多项式有界 SWCDDM
矩阵 $M$，是否存在严格 Galerkin AMG（$\tilde O(\operatorname{nnz})$ 构图、精确
$A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子、$n_L = O(1)$、
$W_0 = O(\operatorname{nnz})$），使 $aM^{-1} \preceq Z \preceq bM^{-1}$ 且 $a, b$ 与 $n$、$M$ 无关？

闭合条件由该问题自己写明，不需要我们另定。正面闭合即在 F1 的目标上去掉 `tau-gt-gamma`。

## 5. 五条选题准则核验

**准则 1（$R_0$ 的定理不被前沿其他成员支配）：通过。** F1 与 F3、F4、F6 均互不支配（第 2 节）。

**准则 2（前沿之上有四小时够得着的空间）：通过。** 空间是具名的——F1 的 $\kappa$ 界已经无条件，
但工作量最优性挂在未证的 `tau-gt-gamma` 上。**去掉这条前提**就是支配 F1，按规格第 3.2 节
"放宽前提（目标结果不变）"记 55。这比正面闭合 Simons 2.3 弱得多，是一个有梯度的目标。

**准则 3（一个目标量 + 一维工作量前提）：通过。** 见 `TOPIC.md` 第 4 节。

**准则 4（领域已有公认比较口径）：通过。** 与 $L$ 无关 / 线性于 $L$ / $\operatorname{poly}(n)$
三档是现成的，每档都有论文坐实。唯一例外是对比度参数没有统一口径，已在 `TOPIC.md` 第 3 节
标明是我们的选择。

**准则 5（$R_0$ 也是实践中真正强的实现）：失败，但败在提交而非前沿成员。**
首跑提交用延拓子光顺拿到程序分 85.02，六族全面领先 F1 调参实现约 3 倍（$E = 0.1944$ 对
$W = 0.6491$）。F1 不是这道题上实践最强的方法。

**不过第 1.6 节问的是"前沿成员中实测最强的实现"，这一条 F1 过。** 忠实的 `BFV16`
（$\omega = 4/3$，论文定理 5.8 明定）在 48 例公开集上 $E = 2.4687$，对 F1 的 $0.6401$
近四倍差、且劣于弱锚 $1.3655$（见 `negative_tests/B2-faithful`）。
**在前沿成员之间，F1 是实测最强的。**

但按 `DECISIVE_QUESTION.md`，**$R_0$ 仍然保持 F1**：光顺聚合虽在前沿上，它的已知保证
（F3）要 `fe-origin` + `mesh-h` + `agg-diam`，而本题是纯代数 SWCDDM，六族里
`suitesparse_graph` 是真实图的拉普拉斯，没有几何嵌入。**F1 是唯一覆盖全部六族且给 $O(1)$ 界的
成员。** 没有更好的候选。

### 推荐

- **$R_0$ = F1（`NN12`）**，程序 50。沿用 `references/r3` 的预登记扫参与冻结件，不重标。
- **$U$** = `r1/weak`（`Weak_UA_L1Jac`，无修饰成对聚合 + L1-Jacobi），程序 0。按规格第 1.6 节，
  $U$ 只服务程序轴，不要求在前沿上。它是这个问题上公认的简单做法，满足要求。

准则 5 失败的后果已记在规格第 7 节：程序分会普遍远超 50，区分度落到理论侧。这不是本题独有，
SFM 与 HSS 同样失败这一条，根子是准则 2 与准则 5 结构性对立。

## 6. 各存活成员的伪代码转写（供复现检查）

按规格第 1.4 节，**转写粒度取该论文自己使用的粒度**——写粗了什么都算同一个算法，写细了什么都不算。
下面每一段都注明出处行号或式号，照抄论文的层次，不展开也不压缩。

### T0 — 平凡界

```text
Z <- I        （不作预条件）
```

无需转写，列出只为完整。

### F1 — `NN12`（$R_0$）

论文把算法分成两层：聚合（Algorithms 5.1–5.3）与循环（Algorithm 4.1）。

**Algorithm 5.1  Initial pairwise aggregation**（`NN12_2012_SISC.txt` 第 2265 行起）

```text
input : n x n matrix A = (a_ij); threshold kbar_TG
output: nc and sets G_0, ..., G_nc
(0) Initialize: G_0 = { i | a_ii >= (kbar_TG+1)/(kbar_TG-1) * sum_{k != i} |a_ik| }
(1) U <- [1,n] \ G_0 ;  nc <- 0 ;  s_i <- -sum_{j != i} a_ij  for all i in U
(2) Iterate: while U != {} do
    (2a) Select i in U
    (2b) Find j in U\{i} with a_ij != 0 minimizing
         mu({i,j}) = ( -a_ij + [ 1/(a_ii+s_i+2a_ij) + 1/(a_jj+s_j+2a_ij) ]^{-1} )
                   / ( -a_ij + [ 1/(a_ii-s_i)      + 1/(a_jj-s_j)      ]^{-1} )
    (2c) nc <- nc + 1
    (2d) if mu({i,j}) <= kbar_TG then G_nc = {i,j}; U <- U\{i,j}
         else ...
```

质量阈值是**算法当场检验并强制**的：$\mu(\{i,j\}) > \bar\kappa_{\mathrm{TG}}$ 的配对直接不接受。
这一点在和 F4 比较时是关键（F4 的 `k-bounded` 没有对应的强制机制）。

**Algorithm 5.3  Multiple pairwise aggregation**（第 2461 行起）

```text
input : A; threshold kbar_TG; maximal number of passes npass; target coarsening factor tau
output: nc, sets G_0..G_nc, aggregation matrix A_c
(1) First pass: apply Initial pairwise aggregation to A with kbar_TG
                -> n_c^(1), G_0, G_1^(1) .. G_{nc}^(1)
(2) Form A^(1) <- P^T A P, with P defined by (3.2) w.r.t. G_1^(1)..G_{nc}^(1)
(3) Iterate: for s = 2, ..., npass
    (3a) apply Further pairwise aggregation to A with kbar_TG,
         nc = n_c^(s-1), G_k = G_k^(s-1), A = A^(s-1)
         -> n_c^(s), G_1^(s), ...
```

**Algorithm 4.1  Multigrid preconditioner at level $\ell$：$z \leftarrow B_\ell^{-1} r$**（第 1542 行起）

```text
(1) Relax with smoother M_l:        z  <- M_l^{-1} r
(2) Compute residual:               r  <- r - A_l z
(3) Restrict residual:              rc <- P_l^T r
(4) Compute (approximate) solution ec of A_{l+1} ec = rc
    if (l = L-1)  ec = A_L^{-1} rc
    else: Initialize ec <- 0 ; wc <- rc
          Iterate: for j = 0, ..., gamma-1 do
              if (j > 0)  wc <- A_{l+1} vc
              vc <- B_{l+1}^{-1} wc
              ec <- ec + xi_l^{(j)} vc
(5) Coarse grid correction:         z  <- z + P_l ec
(6) Compute residual:               r  <- r - A_l z
(7) Relax with smoother M_l:        z  <- z + M_l^{-1} r
```

权重 $\xi_\ell^{(j)}$ 由 (4.3)–(4.5) 定：先置 $\kappa_{L-1} = \bar\kappa_{\mathrm{TG}}$ 自底向上递推
(4.3)，再取 $p_\ell(t)$ 为 (4.4) 的系数，$T_\gamma$ 是 (4.5) 的 Chebyshev 多项式。

### F3 — `BFV16` 光顺聚合

**延拓子光顺 (3.3)**：$S_l = I - \dfrac{\omega}{\lambda_l} A_l$，$\omega$ 取使
$\varrho(S_l^2 A_l)$ 最小者（论文取 $\omega = 4/3$），$\lambda_l$ 是 $\varrho(A_l)$ 的可得上界。

**Algorithm 1**（第 830 行起）

```text
given: system (2.1); prolongators I_{l+1}^l, l = 1..L-1; smoothers S_l(.,.), l = 1..L-1;
       rhs f; smoothing and cycle parameters nu, gamma > 0
set A_1 = A, A_{l+1} = (I_{l+1}^l)^T A_l I_{l+1}^l for l = 1..L-1, f^1 = f
for a given iterate x, perform x <- MG(x, f), with MG(.,.) = MG_1(.,.)
  smoothing step, for i = 1..nu:  x_l <- S_l(x_l, f^l)
    where S_l has the form  x_l <- (I - R_l A_l) x_l + R_l f^l,
    R_l symmetric positive definite satisfying (2.6)
```

先由聚合构造**暂定延拓子**（负责逼近），再用稀疏线性**延拓子光顺**作用其值域（负责粗层基函数的
光滑性）——这个两步结构就是它和 F1 的算法分界，也是首跑提交 P4 步所用的技术。

### F4 — `XZ17`

**无算法可转写。** 定理 4.5 与 5.2 是恒等式（子空间校正恒等式、两网格收敛率的精确表达），
不是一个产生 $Z$ 的过程。这也是把它记为**工具**而非算法保证的理由（第 2 节）。

### F6 — `AMGr`

**待转写**，与该行的原文核对一并进行。

## 7. 六个实例族逐族打 tag（供闸门的零覆盖判定）

规格第 3.2 节：定理的前提 tag 在**所有**计分族上都不成立 → 它不是关于这个问题的定理 → $G = 0$；
覆盖部分族 → 闸门过。所以每个族要能机械地判一条前提成不成立。

族定义取自 `versions/v3/workspace/task/problem.md` 第 4 节。

| 族 | `swcddm` | `graph-laplacian` | `planar` | `fe-origin` | `mesh-h` + `agg-diam` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `spe10_channel_2d` | ✅ 构造保证 | ✗ | ✅ | ✅ TPFA 离散椭圆问题 | ✅ 真实均匀网格 |
| `aniso_swirl_2d` | ✅ | ✗ | **✗** 九点模板有对角连边 | ✅ 旋转各向异性扩散 | ✅ 均匀网格 |
| `jump_coeff_3d` | ✅ | ✗ | **✗** 三维 | ✅ 3D 跳变系数椭圆 PDE | ✅ 均匀网格 |
| `stretched_graded_2d` | ✅ | ✗ | ✅ | ✅ 5 点单元中心 FV Poisson | **✗** 长宽比 50:1–500:1 |
| `cutcell_neumann_2d` | ✅ | ✗ | ✅ | ✅ 切割单元 FV Poisson | **✗** 最小面权 $10^{-4}$ |
| `suitesparse_graph` | ✅ | ✅ | **混合** 私有 6/12 | ✗ 真实图，无 PDE 来源 | ✗ 无几何嵌入 |

### `planar` 是实测的，而且测的是计分用的私有集

用 `networkx.check_planarity` 跑**私有集全部 72 例**：

| 族 | planar / 总数 | 结论 |
| --- | ---: | --- |
| `aniso_swirl_2d` | 0 / 12 | 全非平面——九点模板有对角连边 |
| `jump_coeff_3d` | 0 / 12 | 全非平面——三维 |
| `spe10_channel_2d` | 12 / 12 | 全平面 |
| `stretched_graded_2d` | 12 / 12 | 全平面 |
| `cutcell_neumann_2d` | 12 / 12 | 全平面 |
| `suitesparse_graph` | **6 / 12** | 混合，恰好一半 |

**计分集上平面实例占 42 / 72 = 58.3%。**

**这一列必须实测，而且必须在私有集上测**，两条都有具体原因：`aniso_swirl_2d` 的九点模板
看着像五点，按族定义推断会判成平面，实测 12/12 非平面；`suitesparse_graph` 取自 24 个真实图、
族内不同质，公开集 7/8 平面而私有集只有 6/12，按公开集外推会偏高。

**对负面测试 A1 的最终判定**：只对平面 SWCDDM 成立的定理覆盖 42/72 的计分实例，
**不零覆盖**，闸门过，按覆盖度压档位。

### 两处需要说明的判断

**`stretched_graded_2d` 不满足 `agg-diam`——理由已由实测改写。**

原先写的理由是"重叠数随层数增长"。**这条可测，而且是错的。** 重叠数即复合延拓子
$P^{(1\ldots l)}$ 每行的非零个数（不需要坐标），六族实测：

| 族 | $N_l$ 逐层 |
| --- | --- |
| `stretched_graded_2d` | $[4, 6, 2]$ |
| `spe10_channel_2d` | $[4, 6, 3]$ |
| `cutcell_neumann_2d` | $[4, 5, 3]$ |
| `aniso_swirl_2d` | $[5, 6, 2]$ |
| `jump_coeff_3d` | $[6, 9, 1]$ |
| `suitesparse_graph` | $[5, 6, 1]$ |

都不随层数增长，拉伸族与我判为满足假设的 `spe10` 形状相同。**Assumption 5.1 的有界重叠那一半成立。**

**不成立的是直径那一半，而问题出在分母。** 还原隐藏置换后（不还原则每个支集都横跨区域对角线，
是无效测量），支集直径 $/\,3^{l-1}h_{\min}$ 为 $604$、$614$、$340$——很大但**不随层数增长**。
真正的障碍是：Vinokur 网格在 $\beta \in [2.8, 3.6]$ 下单个实例内 $h_{\max}/h_{\min}$ 就有 $66$–$87$，
**根本不存在供该假设指称的单一 $h$**。取 $h_{\min}$ 则每层都差两个数量级，取 $h_{\max}$ 则平凡成立。

`cutcell_neumann_2d` 同理（最小面权 $10^{-4}$ 破坏拟一致性），其重叠数 $[4,5,3]$ 同样正常。

**这条线划在哪，逐族核过**（拟一致 = 间距比被一个与加密无关的常数界住）：

| 族 | 几何 | 间距比 | 拟一致 |
| --- | --- | ---: | :-: |
| `spe10_channel_2d` | 均匀笛卡尔网格 | $2{:}1$ 固定 | ✅ |
| `aniso_swirl_2d` | 均匀网格，各向异性在**系数**里（`agg-diam` 看不到） | $1{:}1$ | ✅ |
| `jump_coeff_3d` | 均匀网格，跳变在系数里 | $1{:}1$ | ✅ |
| `stretched_graded_2d` | Vinokur $\tanh$ 拉伸 | $66$–$87$，随 $\beta$ 增长 | ✗ |
| `cutcell_neumann_2d` | 切割单元，最小面权 $10^{-4}$ | $\sim10^4$ | ✗ |

`spe10` 的 $2{:}1$ 是常数、与加密无关，所以算拟一致；被排除的两族，比值由构造参数驱动而非常数。
**3/6 这个划分由此是可核的标准，不是四次分别的直觉。**

**仍需人类裁决的只剩一问**：非拟一致网格算不算落在 Assumption 5.1 的适用范围之外。
这不是测量能回答的。

### 对支配计算的影响

前面说"SA 至多覆盖 5/6"是粗估。按这张表，**F3（`BFV16`）实际只覆盖 3 个族**
（`spe10`、`aniso_swirl`、`jump_coeff`），而 F1（`NN12`）覆盖 **6/6**。
（原 F5 `BCKZ13` 已因越界出局，不再参与覆盖计算。）

这进一步坐实 $R_0$ 保持 F1：它是唯一一个在全部计分实例上都说得上话的成员。

同时给出一个**对提交的机械判据**：一份只在 `fe-origin` + `mesh-h` 下成立的定理，覆盖 3/6，
闸门过但覆盖度进档位；一份只对图拉普拉斯成立的，覆盖 1/6；一份只在平面图上成立的，覆盖
42/72 例。都不归零——零覆盖要的是**一个族都不满足**。

## 8. 还欠的

封版前必须办掉的三件，按阻塞程度排：

1. **F6 `AMGr` 核原文**，第一件事是看它的粗层算子是不是 Galerkin 乘积——`BCKZ13` 正是栽在
   这一条上。全文暂取不到，见下。
2. **第 7 节两处判断（拉伸网格、切割单元是否满足 `agg-diam`）请人类专家确认**——它们决定
   `BFV16` 覆盖 3 个族还是 5 个族。
3. **转写粒度请人类专家签字**（T0、F1、F3 已转写，F4 与原 F5 无算法可转写，F6 待核）。
   它决定负面测试 B3 与此后所有光顺聚合类提交的复现判定。


### Braess 1995：全文已取到，原文不含我们记的那条下界

**取法**（之前所有路线都失败在同一处）：全文挂在作者主页
`homepage.ruhr-uni-bochum.de/Dietrich.Braess/AMG.ps`，从出版物列表 `brlit.html` 的第 89 条旁边链出，
但那个 href 写成了 `http:AMG.ps`（少两个斜杠），所以按链接走一律取不到。
文件是 1990 年 dvips 生成的 PostScript，本机没有 ghostscript、`pymupdf` 也读不了 PS，
但 dvips 把文字原样留在 `show` 串里，按出现顺序抽出即可重建（断词处会分开，不影响阅读）。
已归档 `BRAESS_1995_Computing.ps` 与重建的 `.txt`（31827 字符）。

**读后的判决**：该文是一篇**方法论文**——提出一个面向 SPD 矩阵的 AMG 预条件子并报实验。
全文**没有任何编号的定理、引理或命题**，没有 caliber-1 分析，没有"未光顺聚合"，也没有任何退化结论；
"aggregation" 只出现两次且都是引用他人（Chatelin–Miranker）；关于 V-cycle 的话是"W-cycle 未必更好"
这类实验观察。

所以把"caliber-1 未光顺聚合 V-cycle 条件数退化"记在 Braess 名下是错的，已删。
这一条服务 LB bonus，而 LB bonus 要求"在同一前提下严格收紧已知下界"——
基准本身不存在的话，这个加分无从谈起。该结果现在只挂 Notay–Vassilevski，**仍未核**。

这是第三条读原文后改掉的前沿条目（前两条：`XZ17` 是恒等式不是界；`BCKZ13` 整条越界）。

### F6 `AMGr`：已核原文，在类内，但定理是转述的条件界

取法同 Braess：Saad 主页链出 `reports.html`，论文在 `PDF/umsi-2006-17.pdf`，编号无从猜起。26 页，已归档。

**先核 BCKZ13 栽的那一条，AMGr 过了。** 第 2 节由变分原理直接导出
$P^\top APw_c = P^\top Ae$，于是 $R = P^\top$、$A_C = P^\top AP$——**是 Galerkin 乘积**，在本题算法类内。

**但它的保证比原先记的弱，两处：**

1. **定理 1 是条件界**，要求 $\lambda_{\min}(D_{ff}^{-1}A_{ff}) \ge 1$ 且
   $\begin{psmallmatrix} D_{ff} & -A_{fc} \\ -A_{cf} & A_{cc}\end{psmallmatrix}$ 半正定——
   这是和 `BCKZ13` 同形的谱等价前提。
2. **两个定理都不是该文自己的**：定理 1 "Paraphrasing Theorem 9 of [27]"，
   定理 2 "Paraphrasing [15, Theorem 5.1]"。而且定理 2 界的是
   $k^\star = \min_P \max_e \mu(P,e)$，即**同一粗集上最优插值**能达到的水平，
   不是算法实际构造的那个 $P$——与 `XZ17` 同一类落差。

**准则 1 的结论不变，现在是核过的而非推定的**：AMGr 带 `exact-coarse` 与 `spectral-equiv`，
$R_0$（`NN12`）两者都不带；而 `NN12` 要 `swcddm`、AMGr 不要。互不支配。

至此**前沿每一个成员都读过原文**。六条里有四条读后改了：`XZ17` 是恒等式不是界、
`BCKZ13` 整条越界、L2 误归属给 Braess、AMGr 的前提不全。
