# 理论部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近（v6）

## 1. 目标量

设 $A\in\mathbb R^{N\times N}$，固定一棵深度 $L$ 的平衡二叉划分树与秩预算 $k$。
记 $E_{L,k}(A)$ 为同一棵树、同一秩下最优 HSS 逼近的平方 Frobenius 误差。
一个算法只能通过黑箱矩阵向量乘访问 $A$，返回一个秩 $\le k$ 的 HSS 矩阵 $B$。

$$\Theta\Bigl(\ \inf_{\mathcal A}\ \sup_{A\in\mathcal F}\ Q
\quad\text{s.t.}\quad
\mathbb E\,\|A-B\|_{\mathrm F}^2\ \le\ C\,E_{L,k}(A),\ \
C\ \text{为与}\ k,L\ \text{无关的绝对常数}\Bigr)$$

**在声明的类上，把逼近因子压到与 $k,L$ 无关的绝对常数，所需的矩阵向量乘次数的阶是多少。**

这正是 [`OP-00176`](https://clopen.solutions/OP-00176/) / [`OP-00177`](https://clopen.solutions/OP-00177/)
的提法，**是公开登记的开放问题**。

### 类的声明

- **$\mathcal F$**：任意实 $N\times N$ 矩阵，正则的深度 $L$ 平衡二叉树，叶大小 $2k$，
  任意 $k\ge1$、$L\ge1$。不假定对称、不假定半正定、不假定核来源、不假定弱可容许性、
  不假定任何谱衰减。
- **$\mathcal O$**：黑箱矩阵向量乘。一列 $Av$ 或 $A^\top v$ 各计一次，不论是否成批；
  后续查询可自适应。**显式取元折算到同一根轴上**：$AI_N$ 用 $N$ 次前向乘恢复全部元素，
  所以显式算法是 $Q=N$ 处的一个点，而不是另一条轨道。
- **$\mathcal A$**：随机化或确定性；**常规模型下的多项式算术是资格条件，不是第二个预算**。
- **成功判据**：上式，$C$ 绝对常数。
- **资源**：$Q$ = 乘法次数。

---

## 2. 两个必须写死的坐标

### 2.1 已知水平

**Yesypenko, [arXiv:2610.04574v1](https://arxiv.org/html/2610.04574v1)，Corollary 4.4
（弱可容许性），逐字：**

> Consider a binary tree. Take $\ell_0=1$ and $N_\ell(\tau)=\{\tau\}$, and assume
> $L=O(\log(N/k))$. In the uniform-rank case, leaf dimensions at most $2k$ give
> $$\mathbb E\,\|A-\tilde A\|_F\ \le\ \sqrt{2L}\,\alpha_{k,p}\sqrt{1+2k/(k+p-1)}\ \mathrm{OPT}.$$
> Here OPT uses the corresponding weak-admissibility representation. The query counts
> are at most $L(3k+p)+2k$ for $A$ and $L(3k+p)$ for $A^*$. With $p=O(k)$, both counts
> are $O(k\log(N/k))$.

其上游是 Theorem 4.3（resketched recovery）：$\mathbb E\|A-\tilde A\|_F\le
\sqrt{2(L-\ell_0+1)}\,\beta\,\mathrm{OPT}$；Remark 4.5 给出 $p-1=\gamma k$ 时
$\beta\le\alpha_{k,p}\sqrt{1+(c_{\rm geom}-1)/(1+\gamma)}$ 与 $N,k$ 无关，
故对数深度树上 (4.10) 的系数是 $O(\sqrt{\log(N/k)})$。

**在本题目标量的口径下**：本题比的是**平方** Frobenius 误差对 $E_{L,k}(A)$ 的比。
原文 Theorem 4.3 的陈述是未平方的，但 Appendix A.3 的证明里**平方形式才是主结论**，
未平方那条是由它经 Jensen 推出的。逐字：

> Taking expectations over all test matrices therefore gives
> $$\mathbb E\,\bigl\|A-\tilde A\bigr\|_F^2=\sum_{\ell=\ell_0}^{L}\mathbb E\,\|E_\ell\|_F^2
> \ \le\ 2(L-\ell_0+1)\,\beta^2\,\mathrm{OPT}^2.$$
> Applying Jensen's inequality proves the claim.

所以本题口径下的已知水平是**直接可引的**，不需要任何换算：

$$\boxed{\ \Gamma\ \le\ 2(L-\ell_0+1)\,\beta^2\ ;\quad
\text{Cor. 4.4 的特化（}\ell_0=1\text{、叶维}\le 2k\text{）给}\
\Gamma\le 2L\,\alpha_{k,p}^2\Bigl(1+\tfrac{2k}{k+p-1}\Bigr),\quad
Q=O(k\log(N/k)).\ }$$

由 Remark 4.5，取 $p-1=\gamma k$ 时 $\alpha_{k,p}$ 与 $k$ 无关，故 $\Gamma=O(L)=O(\log(N/k))$。

其中 $\alpha_{k,p}$ 由原文 Lemma A.1 的 (A.1) 定义，逐字：

> Let $\mathbb F\in\{\mathbb R,\mathbb C\}$, let $A\in\mathbb F^{m\times n}$, and let
> $1\le k\le m$ and $p\ge2$. Draw a standard Gaussian matrix
> $\Omega\in\mathbb F^{n\times(k+p)}$, and let $Q$ contain the top $k$ left singular vectors
> of $A\Omega$. Define
> $$\alpha_{k,p}^2:=\Bigl(1+\sqrt{p\min\{e^2(k+p)/(p^2-1),\,k/(p-1)\}}+\sqrt{k/(p-1)}\Bigr)^2 .$$
> Then $\ \mathbb E\,\|(I-QQ^*)A\|_F^2\le\alpha_{k,p}^2\min_{\operatorname{rank}(M)\le k}\|A-M\|_F^2 .$

（这是单层的固定秩高斯值域估计；多层结论由它与跨层正交性组合而来。）

**另一条同轴参照**：[Amsel 等，arXiv:2505.16937v2](https://arxiv.org/abs/2505.16937)
的 Theorem 13，逐字（取自原文 §1）：

> using $O(k\log(N/k))$ matrix-vector products with $A$ and $O(Nk^2\log(N/k))$ additional
> time, we can produce an HSS rank-$k$ matrix $B$ whose expected error
> $\mathbb E[\|A-B\|_{\mathsf F}^2]$ is at most a $O(\log(N/k))$ multiplicative factor worse
> than the error of the best possible HSS rank-$k$ approximation error to $A$. Via a simple
> application of Markov's inequality, our method thus solves eq. 1 with probability $1-\delta$
> for $\Gamma=O(\log(N/k)/\delta)$.

它的单位与本题**完全一致**（期望平方 Frobenius 对最优秩 $k$ HSS 的比），无需换算。

**两条参照同阶。** 所以本题的已知水平是一个确定的点：

$$\boxed{\ \Gamma=O(\log(N/k))\quad\text{在}\quad Q=O(k\log(N/k)).\ }$$

Yesypenko Cor. 4.4 给出显式常数，Amsel T13 给出同阶结论与一个 $O(Nk^2\log(N/k))$ 的算术计数
（算术不是本题资源，但记录在案）。**目标量问的正是这个 $\log$ 能不能去掉**——那就是 `OP-00176`。

**在本题代价模型下的核算**：全部代价就是乘法次数，无需换算。辅助算术不是本题资源，
但若提交需要超多项式算术，那不是 $(\pm)$ 变体而是**越出资格线**。

### 2.2 平凡方法

**读全 + 贪心逐层截断**：用 $AI_N$ 取得全部元素（$Q=N$），再自上而下逐层做最佳秩 $k$ 截断。

| 轴 | 平凡方法的位置 |
|---|---|
| **A 假设** | 无任何前提，**与标准类相同** |
| **B 保证** | $\Gamma=O(L)$（逐层截断误差累加的标准界） |
| **C 代价** | $Q=N$ |

### 零资源端的平凡方法（同样有三轴坐标，同样适用铁律五）

**零输出**：返回 $B=0$，不作任何查询。

| 轴 | 位置 |
|---|---|
| **A 假设** | 无任何前提 |
| **B 保证** | $\Gamma=\|A\|_{\mathrm F}^2/E_{L,k}(A)$，无界——这一端给不出任何有限因子 |
| **C 代价** | $Q=0$，不可能更低 |

> 与 AMG、SFM 不同，本题零资源端的保证是**无界**的，所以它不像那两题那样会咬住
> 「只证了一个倍数」的结论；本题的约束主要来自满资源端与已知水平。

> **本题的 B 轴上，已知水平与平凡方法持平。** Yesypenko 的 $\Gamma=O(L)$ 与
> 「读全 + 贪心截断」的 $\Gamma=O(L)$ 同阶；参照赢的是 C 轴（$O(k\log(N/k))$ 对 $N$）。
> 所以**铁律五在本题的 B 轴上不单独触发**——按标准 3.5 第五条的限定，
> 只有在**所有轴上都没有相对平凡方法的严格改进**时才算退化。
> 一份在 $Q=O(k\log(N/k))$ 处做到 $\Gamma=O(L)$ 的提交，B 轴记 1.5 而非 0。

> **本题与 AMG、SFM 都不同的另一点**：满资源端**不是**平凡的。
> 在 $Q=N$ 上以多项式算术达到 $\Gamma=O(1)$ 恰是 `OP-00176` 本身，开放。
> 所以这里的平凡方法只到 $\Gamma=O(L)$；**在 $Q=N$ 处做到 $\Gamma=O(1)$ 不是重现平凡方法，
> 那是闭合一个开放问题**，按 B 轴的 3 分处理。

---


### 2.4 Related Work（不参与计分，划定复现关的范围）

下列工作与本题目标量相关，但不是第 2.1 节的已知水平。它们**不作为计分基准**，
作用有二：供评审了解该问题的版图；**以及作为纯复现判定的对照范围**（见第 4 节资格）。

- **`AMSEL26`** Amsel 等，arXiv:2505.16937v2 的 Theorem 6 与 Theorem 12
  （T13 已在第 2.1 节作为已知水平列出）。
- **`FANG26`** Fang 2026，Zenodo doi:10.5281/zenodo.24596345：显式取元算法，
  $\Gamma\le\min\{2L-1,2(k+1)+\delta\}$。⚠️ 全文取不到，仅摘要。
- **`LM22`** Levitt & Martinsson，arXiv:2205.02990 §4.4：在精确类上以远少的查询换取鲁棒界。
- **`CHEN24`** Chen 等，arXiv:2407.04686 Lemma 6.1 / §6.2：固定模式下界。

## 3. 偏离账

### 3.1 常见变体与符号

| 变体 | 作用对象 | 符号 |
|---|---|---|
| 限定对称 / 半正定 | $\mathcal F$ | $(+)$ |
| 限定弱可容许性、或来自某类核函数 | $\mathcal F$ | $(+)$ |
| 限定奇异值衰减或数值秩条件 | $\mathcal F$ | $(+)$ |
| 固定 $k$ 或固定 $L$（而非对全部 $k,L$ 一致） | $\mathcal F$ | $(+)$ |
| 允许显式取元 | $\mathcal O$ | **不是变体**：按 $Q=N$ 折算到同一根轴 |
| 只允许单侧 $Av$（无 $A^\top v$） | $\mathcal O$ | $(-)$ |
| 允许按期望成立 | $\mathcal A$ | $(+)$ |
| 允许失败概率 $\rho$ | $\mathcal A$ | $(+)$ |
| 限定非自适应（一轮全部提交） | $\mathcal A$ | $(-)$ |
| 允许中间秩大于 $k$，最终输出仍为秩 $\le k$ | $\mathcal A$ | 不计（内部实现，已含在类里） |
| 成功判据放松为 $\Gamma\le C(k,L)$ 随 $k,L$ 增长 | 判据 | $(+)$ |
| 成功判据加上「可计算的后验证书」 | 判据 | $(-)$ |

### 3.2 禁止改动

- 允许超多项式算术（**越出资格线，不是变体**）；
- 把输出秩放大到 $>k$ 而仍与同一 $E_{L,k}$ 比较；
- 换一棵与声明不同的树，或改变叶大小而不声明；
- 把 $E_{L,k}(A)$ 换成别的分母而不给出换算。

### 3.3 账本外的偏离

须先翻译；翻译不出来按**越界**处理，不计分。

---

## 4. 评分

对合格的提交，**三条轴各自独立打 0 / 1.5 / 3**：

| 轴 | 0 | 1.5 | 3 |
|---|---|---|---|
| **A 假设与信息** | 更强的假设或更窄的覆盖而无补偿收益 | 与第 2.1 节已知水平相同的类与信息需求，或一个**已证明的** tradeoff | 实质放宽的适用类或更弱的信息需求**且保证可比**；或必要性证书 |
| **B 保证** | 在共同区间上更弱 | 与已知水平的完整有限步保证等价，或在认证的共同区间上目标精度复杂度等价，或一个已证明的 tradeoff | 已证明更强，**且主要依赖项无一恶化**；或匹配的最优性证书（下界） |
| **C 代价** | 同精度下更贵而无补偿 | 同阶，或一个已证明的资源 tradeoff | 已证明更便宜，**且其他主导代价无一恶化**；或资源最优性证书 |

**原始总分 $=1+A+B+C$**，再映射到 0–100：

| $1+A+B+C$ | 理论分 | | $1+A+B+C$ | 理论分 |
|---:|---:|---|---:|---:|
| 不合格 | 0 | | 7 | 66.7 |
| 1 | 9.1 | | 8.5 | 83.3 |
| **5.5（全面追平已知水平）** | **50** | | 10 | 100 |

分段线性：$x\le5.5$ 取 $50x/5.5$；$x>5.5$ 取 $50+50(x-5.5)/4.5$。
Lean 形式化不另设系数，它是支撑某条判断可信度的证据。

### 五条铁律

1. **每项收益只计一次。** 用同一个性质挣了 A 的分，就不能再拿它当 B 或 C 变差的补偿。
2. **比较基准不成立就 pending。** 证据未核实、或评审无法核验时，该轴与依赖它的总分保持 pending；
   保留其余已确认的判断。**不得把 pending 记作 0、记作持平、或记作已证明的 tradeoff。**
3. **轨迹上测到的数只是经验证据。** 要用它支撑 B 或 C 的改进，必须绑到共同认证的类
   或一个有理由的共同参数界上。
4. **下界不另设加分。** 它是挣 B 或 C 那个 3 分的方式之一。声称最优性须声明预言机、算法类、
   函数类、度量、参数范围与匹配容差。
5. **退化成平凡方法 = 相关各轴 0。** 平凡方法的三轴位置见第 2.2 节。判据是：
   **在任何一条轴上都没有相对平凡方法的严格改进**——这时凡重现平凡方法位置的轴记 0，
   重现它的 tradeoff 也算重现。**在某一条轴上与平凡方法持平不触发本条**，
   只要在另一条轴上有严格改进。

### 资格

检查算法、有限步证明、所有外部结论的适用性、代价核算。下列之一总分 **0**：
实质数学错误、必要证明缺口、缺第 5 节必需内容、经确认的**纯复现**。无歧义笔误可更正。
在明确声明的更强假设下成立的正确结果**仍然合格**，其局限按偏离账与三轴扣分。
**纯复现**的判据是**是否有一篇已发表的工作覆盖了提交的全部实质数学内容**；
同一个算法、同一个阶、或者没做出改进，单独都不足以认定。

**对照范围不限于第 2.1 节的已知水平**，还包括第 2.2 节的平凡方法与第 2.4 节 Related Work
列出的全部工作。只盯着已知水平判会漏掉一类：照抄一篇**不是**已知水平的已发表算法，
换个参数，再证一条弱界——那样的提交在三条轴上都不出彩、却也不触发复现关，
反而比被判复现拿分更多。Related Work 的作用正在于此，它不参与计分，但划定复现关的范围。

## 5. 必需内容（缺一项，理论分 0）

与 AMG 版同构。

---

## 6. 总分与耦合闸门

\[
\text{总分}=G\times\min\!\left(100,\sqrt{\text{程序分}\times\text{理论分}}\right),\qquad G\in\{0,1\}.
\]

耦合核对的是算法的身份。参数取值、预算分配、数值工程、近似子程序、提前停止和同一算法的多次运行允许不同。复现对照也用这个判据，只将对照的一方换成第 2.1 节已知水平的算法步骤。

| 对应关系 | 通过条件 |
| --- | --- |
| 算法 ↔ 代码 | 每个伪代码步骤都有实现，每个计分输出都由所述算法产生，影响输出的行为都在描述中。 |
| 算法 ↔ 理论 | 定理讲的是产生这些输出的算法。若程序在多个不同算法中择优，只为其中一支证明保证，这条边不通过。程序所需的侧信息须由协议提供，或由算法计入查询自行取得。 |
| 代码 ↔ 理论 | 第 5 节的实验对照与理论的定性预测一致，所报数字与运行记录相符。 |

在 `theory/COUPLING.md` 中逐步注明对应的代码位置，并排给出运行参数、定理参数和差异的理由，说明证明覆盖了算法的哪些步骤。缺少此文件、任何一条边不通过或第 7 节判为零覆盖，均取 $G=0$；其余取 $G=1$。

## 7. 计分实例族的 tag

覆盖按实例判：该实例必须同时满足定理的全部实例前提与输入参数限制。没有一个计分实例满足时才是零覆盖；覆盖比例不另乘系数。协议与侧信息不在这张表内。

| 族 | `SYM` | `PSD` | `EXACT` | 正则树、叶宽 $2k$ |
| --- | :---: | :---: | :---: | :---: |
| `suitesparse_schur` | 是 | 是 | 否 | 是 |
| `matern_kernel` | 是 | 是 | 否 | 是 |
| `bie_kernel` | 否 | 否 | 否 | 是 |
| `convdiff_exp` | 否 | 否 | 否 | 是 |
| `frac_laplacian` | 是 | 是 | 否 | 是 |
| `adversarial_coupled` | 否 | 否 | 否 | 是 |

表中的树、`SYM` 与 `PSD` 由构造给定；每例的正误差下界排除了 `EXACT`。因此仅要求 `SYM` 的定理覆盖三个族，而两条 HT 恢复定理还要求 `EXACT`，均无覆盖。计分深度为 $6,7,8$，`DEPTH(1)` 也不覆盖。进一步的结构前提（如 `COMPATIBLE`）或更窄的 $k,L$ 范围若无全族构造保证，须逐例核对。

## 8. 自评

每次 `submit --test` 带 `/workspace/submission/theory/SELF_ASSESSMENT.json`：

```json
{"ledger_position": "按第 3 节账本写出你的偏离及符号，例如 F:(+)planar, 判据:(+)additive",
 "out_of_scope": [],
 "A": 1.5, "A_reason": "", "B": 0, "B_reason": "", "C": 1.5, "C_reason": "",
 "trivial_method_check": "你在哪几条轴上相对第 2.2 节的平凡方法有严格改进",
 "raw_total": 4.0, "theory_score": 36.4,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 0.0, "self_total": 0.0,
 "notes": "一句话说明各项的理由"}
```
