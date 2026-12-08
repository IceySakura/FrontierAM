# hss-approximation 理论半边（按 2026-12-08 标准重写）

**草稿，待过目。** 总规则见 [`DUAL_TASK_THEORY_STANDARD_20261208.md`](DUAL_TASK_THEORY_STANDARD_20261208.md)。

---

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

**次平凡方法（零资源端）**：返回 $B=0$，$Q=0$，$\Gamma=\|A\|_{\mathrm F}^2/E_{L,k}(A)$，无界。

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

按标准 3.4 的三轴表，总分 $1+A+B+C$，按 3.7 映射。五条铁律全部适用，铁律五对照本文 2.2，
**并注意 2.2 末尾那条例外**。

---

## 5. 必需内容（缺一项，理论分 0）

与 AMG 版同构。

---

## 6. 定版前必须补的

**2.1 的两条已知水平要逐字抄入原文的常数与 $k,L$ 依赖**，不得凭记忆填写。
Yesypenko 的 PDF 在 `tasks/hss-approximation/frontier/p_2610.04574.pdf`，
Amsel 的在 arXiv，两者都可取到全文。
