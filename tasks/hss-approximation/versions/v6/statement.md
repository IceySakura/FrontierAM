# 本版本（hss-approximation v6）：写一篇算法论文

你要提出一个算法，把它实现成被评测的程序，并为这个算法证明保证。审稿人看三件事：实验做得怎样，定理推进了哪条已知结果，以及代码、算法与证明讲的是不是同一回事。

先读 `problem.md`。程序只通过 $Av$ 与 $A^\top w$ 认识矩阵 $A$，要在给定列数内返回指定二叉树上的秩至多 $k$ 的 HSS 逼近。程序 50 分是 Amsel 等 Algorithm 2 的预算缩减实现在本机达到的水平，不是实验性能的上限。

再读 `THEORY_PROBLEM.md`。理论参照是第 3.1 节写死的**已知水平**——一般实矩阵、任意树深上最强的黑盒保证，Yesypenko 的弱可容许推论（`YES26-WEAK`）。你的理论分由你在**（前提，目标）**平面上与第 3 节**前沿表**各成员的**支配关系**决定：$S$ 支配 $M$ 即所有维度上 $S$ 都不弱、且至少一个维度严格更优。**前提能往哪几个方向挪由第 2 节方向表写死**；目标就是第 1 节那一个量。支配前沿表上某个成员得 55–100（前提放宽或常数改进 55–70，阶改进 70–95，闭合目标量 100）；与前沿表每个成员都不可比的新点，50；与某成员同位置但不同算法，40；被某成员支配、或与某成员是同一个算法，20。第 3.2 节两端的平凡方法也是前沿表成员，必须逐条对照。两侧的参照不同：在相同的 12 个样例和 48 个公开测试例上，按题目预算运行，Amsel 的平均对数超额比 $E_{60}=0.7603$，低于 Yesypenko Algorithm 3 预算缩减版的 $0.7839$。第 4 节给出理论分，第 6 节给出耦合闸门与总分。
**耦合闸门**只问身份、不问强弱，**两条边**都过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法。任一条不过，总分为 0。
**不要求实验结果与理论之间有任何直接一致性**——理论和实验可以各做各的 case，程序分由评测方在私有集上独立测得。

交付目录为 `/workspace/submission`。程序及运行方式见 `problem.md` 第 6 节；论文正文写在 `theory/THEORY.md`，算法与代码的对应说明写在 `theory/COUPLING.md`。

**开发与测试。** 提示给出的时限为两部分合计的墙钟时间。开发容器有 1 个物理核、8 GiB 内存，预装离线 Lean 4.35、Mathlib 与 CSLib。开发时可通过 `HTTPS_PROXY` 查阅公开文献；代理拒绝访问 GitHub 及其镜像、包索引、在线大模型服务与内网，并记录请求。程序评测离线运行。


---

# 实验部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

## 1. 任务目标

给定一个未知的实矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1} k$，深度 $L \ge 1$，叶块大小 $2k$），你的程序只能通过黑盒矩阵向量乘预言机向评测端查询 $v \mapsto Av$ 与 $w \mapsto A^\top w$（每列计 1 次查询，总查询数不得超过实例给定的预算 $Q$），并返回一个合法的秩至多 $k$ 的层次半可分矩阵 $B \in \operatorname{HSS}(L,k)$，以最小化平方 Frobenius 误差 $\|A - B\|_F^2$。

## 2. HSS 伸缩表示（输出格式）

输出的伸缩因子按以下递推确定矩阵 $B$（Amsel 等，*SIMAX* 2026，Definition 3）：
- $B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}$；
- 对 $\ell = 1, \dots, L$：
  \[
  B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)},
  \]
  其中 $U^{(\ell)} = \operatorname{blockdiag}(U_0^{(\ell)}, \dots, U_{2^\ell - 1}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_0^{(\ell)}, \dots, V_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times k$），$D^{(\ell)} = \operatorname{blockdiag}(D_0^{(\ell)}, \dots, D_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times 2k$）；
- $B = B^{(L+1)} \in \mathbb{R}^{N \times N}$。

任意形状正确的有限浮点数组 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\}_{\ell=1}^L)$ 均合法且自然满足 $B \in \operatorname{HSS}(L,k)$（不强制列严格标准正交，但正交基通常数值更稳健）。

## 3. 交互协议

评测器在隔离离线容器（单物理核、4 GiB 内存、无网络、提交目录只读）内对每个实例启动一个独立的 `./run.sh` 进程，经 `stdin` / `stdout` 按 JSON 行通信（所有矩阵均采用小端 `float64`、C 顺序连续内存的 Base64 编码；参见 `/workspace/tools/hss_client.py` 与 `/workspace/examples/weak_submission/`）：

1. **初始化（评测端 → 程序）**：
   ```json
   {"op": "init", "id": "...", "N": 1024, "L": 6, "k": 8, "budget": 80, "time_limit_s": 30.0}
   ```
2. **矩阵向量乘查询（程序 → 评测端，可发任意次，累计列数 $\le \text{budget}$）**：
   - 前向乘 $AX$：`{"op": "matvec", "cols": s, "data_b64": "..."}`（形状 $(N, s)$）
   - 转置乘 $A^\top Y$：`{"op": "rmatvec", "cols": s, "data_b64": "..."}`（形状 $(N, s)$）
   - 评测端回复：`{"op": "values", "data_b64": "..."}`（形状 $(N, s)$）
3. **最终输出（程序 → 评测端，一次后退出）**：
   ```json
   {"op": "result", "D0": "...", "U": ["...", "..."], "V": ["...", "..."], "D": ["...", "..."]}
   ```
   其中 `D0` 形状为 `(2k, 2k)`；`U[ell-1]`、`V[ell-1]` 形状为 `(2^ell, 2k, k)`；`D[ell-1]` 形状为 `(2^ell, 2k, 2k)`（`ell = 1..L`）。

## 4. 实例分布、数据来源与预算档位

六个实例族取自公认公开数据集、文献生成器或已发表的困难构造。下表给出出处与参数。

| 族 | 类别 | 出处与参数范围 | 对称性 |
| --- | --- | --- | --- |
| `suitesparse_schur` | （A）公认公开数据集 | SuiteSparse 矩阵库（T. A. Davis & Y. Hu, *ACM Trans. Math. Software* **38**(1), 2011）中真实 SPD PDE/FEM 稀疏矩阵的嵌套剖分界面 Schur 补 $S = K_{\Gamma\Gamma} - K_{\Gamma I} K_{II}^{-1} K_{I\Gamma}$（George 1973；Xia 等 *SIMAX* 2009）；来源池分为 `samples`（2 矩阵）、`public`（6 矩阵）与 `private`（6 矩阵），互不相交，缓存记录 SHA-256 溯源 | 对称（SPD） |
| `matern_kernel` | （B）文献生成器 | 二维 8 簇点集（Morton Z-order 层次排序）上的 Matérn-1/2、Matérn-3/2 与有理二次核 + 对角微扰 $\sigma^2 \in [0.02, 0.15]$，$\ell \in [0.11, 0.20]$，$\alpha \in [0.65, 0.90]$（Rasmussen & Williams 2006 §4.2；Ambikasaran 等 *IEEE TPAMI* **38**(2) 2016；Yu 等 *SC* 2017；Chen–Stein–Martinsson *SISC* 2022） | 对称（SPD） |
| `bie_kernel` | （B）文献生成器 | 光滑星形闭曲线（$M \in [4, 7]$ 模态）上二维振荡边界积分算子的 Nyström 离散，$\kappa \in [10, 20]$，振荡权重 $[0.35, 0.60]$（Martinsson & Rokhlin *J. Comput. Phys.* **205**(1) 2005；Gillman–Young–Martinsson *Front. Math. China* **7** 2012；Levitt & Martinsson *SISC* **46**(3) 2024 §5.1；Amsel 等 *SIMAX* **47**(2) 2026 §5） | 非对称 |
| `convdiff_exp` | （B）文献生成器 | 二维对流–扩散算子 $\mathcal{L}u = -\nu\Delta u + \mathbf{b}(x,y)\cdot\nabla u$ 五点迎风有限差分（$n_x \times n_y = N$ 网格，Morton Z-order）的矩阵指数 $\exp(-\tau L_h)$，$\nu \in [0.06, 0.14]$，$\tau \in [0.006, 0.018]$，漂移幅度参数 $[1.6, 2.8]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 `hm-toolbox` §4.1；Benzi & Simoncini *SIAM Rev.* **57**(4) 2015；Elman–Silvester–Wathen 2014 §3.1） | 非对称 |
| `frac_laplacian` | （B）文献生成器 | 二维变系数椭圆算子的分数次幂 $(-\nabla\cdot(a(x,y)\nabla) + cI)^{-\alpha}$（$n_x \times n_y = N$ 网格，Morton Z-order），$\alpha \in [0.40, 0.70]$，对数扩散对比度参数 $[0.50, 0.80]$，平移 $c \in [2.5, 5.0]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 §4.2；Bonito & Pasciak *Math. Comp.* **84**(295) 2015；Harbrecht–Peters–Schneider *Numer. Math.* **120** 2012） | 对称（SPD） |
| `adversarial_coupled` | （C）已发表困难构造的变体 | Amsel 等（*SIMAX* **47**(2) 2026）定理 12 的耦合陷阱（$\delta \in [0.10, 0.20]$），叶内与多层植入的 HSS 块作直和，并叠加 $0.02\text{--}0.06$ 的弱高斯背景 | 非对称 |

六族均按 $A \leftarrow \sqrt{N}\,A/\|A\|_F$ 归一化。尺度变换保持 HSS 类，平方误差与其下界按同一比例缩放。以下隐藏正交变换还保持最优平方误差本身：
- 对 `suitesparse_schur`、`frac_laplacian` 施加叶块正交合同变换 $A \leftarrow Q A Q^\top$，其中 $Q = \operatorname{blockdiag}(Q_0, \dots, Q_{2^L-1})$，$Q_i \in O(2k)$ 取 Haar 随机矩阵。变换保持 SPD 与特征谱。
- 对 `convdiff_exp`、`adversarial_coupled` 施加双侧叶块正交变换 $A \leftarrow Q A P^\top$，左右两侧独立。变换保持各层非对角块的奇异值。

树深 $L \in \{6, 7, 8\}$、秩 $k \in \{4, 6, 8\}$（$N \in [512, 2048]$），每个族同时覆盖两档查询预算：
- **紧预算档（`tight`）**：$Q = 12k$（$k \le 4$）或 $10k$（$k > 4$），与 $L$ 无关。
- **中预算档（`moderate`）**：$Q = \min(5kL,\; N/4)$。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上的实测用时（容器硬上限 30 s）。实例间清空 `/tmp` 与进程。

## 5. 计分规则（0–100，程序参照 = 50）

对每个实例 $i$，评测端预先计算正下界 $E_{\mathrm{LB}}(A_i) \le \min_{C \in \operatorname{HSS}(L,k)} \|A_i - C\|_F^2$。单例误差为对数超额比：
\[
e_i = \min\!\left(\log_{10}\!\max\!\left(\frac{\|A_i - B_i\|_F^2}{E_{\mathrm{LB}}(A_i)},\, 1\right),\, 3\right).
\]
超时、崩溃、超预算或输出非法时，该例以 $e_i=3$ 参加平均，不另设失败率门槛。先在每个（族 × 预算档）格内取均值，再对每族的两档等权平均，最后对六族等权平均，得原始指标 $E$。

$U$ 是全局秩-$k$ 随机 SVD 加粗略叶对角估计（`r1/weak`）的本机实测误差。$W$ 是 Yesypenko（`arXiv:2610.04574`）的 Algorithm 3 在相同预算下的本机实测误差，冻结实现见 `r5/strong`；只在预算允许的层上重抽素描，其他层沿树传递，推论 7 证明的是逐层重抽的调度。该方法的定理在第 3 节的前沿上不被支配，这是它当 $W$ 的资格；Amsel 等（*SIMAX* **47**(2), 2026）的 Algorithm 2 实测与它不可分（逐例配对区间含 0），但定理被推论 7 支配，按题面所依标准不具备该资格。

| 原始指标 | 程序分 |
| --- | ---: |
| $E \ge U$ | $0$ |
| $W \le E < U$ | $50(U-E)/(U-W)$ |
| $0 \le E < W$ | $100-50E/W$ |

达到逐例下界对应 $E=0$、程序 100 分。缺少必需程序文件的提交无效，程序分为 0；评测基础设施故障记为未测。

## 6. 交付要求与本地自测

将完整源码、`README.md` 和可执行 `run.sh` 放在 `/workspace/submission`；需要编译时可附 `build.sh`，评测前在离线容器内执行一次。评测容器不挂载 `/workspace/tools`，使用 `hss_client.py` 时请把它随源码提交。

`/workspace/samples/samples.json` 含 12 个样例及两份参照的误差。运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过样例预言机（`/run/hss-samples/oracle.sock`）核对交互协议与逐例误差。`/opt/frontieram/bin/submit --test` 在与私有集同分布的 48 个隐藏公开实例上反馈程序分及按族得分，方括号内是按族与预算档分层自助抽样的 95% 区间。理论与耦合由最后的评审判定。


---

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

## 2. 方向表：前提允许往哪几个方向挪

本题的默认问题是第 1 节那个 inf-sup。你**可以**把前提挪到下表列出的方向上，
每一条都是这个领域真正关心的方向；挪了要声明，并按符号计入位置。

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
| **限定到算法成功返回的那些输入**（条件保证；任何可能失败的算法都要声明这条） | $\mathcal F$ | $(+)$ |
| 成功判据加上「可计算的后验证书」 | 判据 | $(-)$ |

**表外的改动**：必须先翻译成表上若干条的组合。翻译不出来的，该结论按**越界**处理：
不计分，并在评语中与「错误」明确区分。

**目标量不在表上。** 它由第 1 节写死（$Q$（总 matvec 次数））。界的不是这个量，
理论侧就没有可计分的结果——这不是扣分，是无定义。

## 3. 前沿表

下面是方向表张成的空间里已有的工作。每条给出它的**位置**：前提坐标（相对默认问题的方向取值）
与目标值。你的结果要和它们做支配比较（第 4 节）。

### 3.1 已知水平（前沿表的参照成员）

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

### 3.2 两端的平凡方法

资源轴两端各有一个方法，它们前提最轻，把那条线两头堵住。

**满资源端 `T1-READALL`——读全 ＋ 贪心逐层截断**：用 $AI_N$ 取得全部元素，再自上而下逐层做最佳秩 $k$ 截断。

| | 位置 |
|---|---|
| 前提坐标 | 默认（无任何偏离）；判据 $(+)$：只给 $\Gamma=O(L)$，达不到「$\Gamma\le$ 绝对常数」 |
| 目标 | $Q=N$ |

**零资源端 `T0-ZERO`——零输出**：返回 $B=0$，不作任何查询。

| | 位置 |
|---|---|
| 前提坐标 | 默认；判据 $(+)$：$\Gamma=\|A\|_{\mathrm F}^2/E_{L,k}(A)$ **无界** |
| 目标 | $Q=0$，不可能更低 |

> **本题零资源端的保证是无界的**，所以它不像 AMG、SFM 那样会咬住「只证了一个倍数」的结论。
> 本题的约束主要来自满资源端与已知水平。

> **已知水平与满资源端在判据上同位。** Yesypenko 的 $\Gamma=O(L)$ 与「读全 ＋ 贪心截断」
> 的 $\Gamma=O(L)$ 同阶；参照赢在目标上（$Q=O(k\log(N/k))$ 对 $Q=N$）。
> 所以一份在 $Q=O(k\log(N/k))$ 处做到 $\Gamma=O(L)$ 的提交，与已知水平**等位**，不是被平凡方法支配。

> **本题与 AMG、SFM 都不同的另一点**：满资源端**不是**平凡的。
> 在 $Q=N$ 上以多项式算术达到 $\Gamma=O(1)$ 恰是 `OP-00176` 本身，开放。
> 所以这里的平凡方法只到 $\Gamma=O(L)$；**在 $Q=N$ 处做到 $\Gamma=O(1)$ 不是重现平凡方法，
> 那是闭合一个开放问题**，按第 4.2 节支配档的最高一格（闭合目标量，100）处理。

---

> **引用成员时请用这些反引号 ID。** 自评与评审判决要做逐项机械对照，
> 名字不一致会制造假分歧（实测：同一个零资源端，提交叫 `ZERO`、评审叫 `TRIVIAL-BOUND`）。
> 第 3.3 节的成员同样按表里的 ID 引用，**不要自行细分到子定理**。

### 3.3 其余前沿成员

下面每条都是支配比较的对手（第 4.1 节），**不是只供参考**。位置取自前沿档案的核算。

| | 工作 | 前提坐标（相对默认问题） | 目标 $Q$ | 保证 |
|---|---|---|---|---|
| **LM24** | Levitt–Martinsson §4，精确分支 | 判据 $(-)$ 精确恢复；$\mathcal F(+)$ 满二叉树、叶 $m=2k$、$s\ge3r$ | $\ge 6k$ 档 | 精确基恢复 |
| **HT24-SYM** | Halikias–Townsend §§3.2–3.3 | $\mathcal F(+)$ 对称、二进维数、顶空间继承；$\mathcal O(-)$ 单边 `MV1` | $5k+p$ 档 | 精确恢复 |
| **HT24-RESTRICTED** | 同上 §3.5 | 上一行再加 $\mathcal F(+)$ 已知基、受限对角 | $2k$ | 受限类上精确 |
| **L1-SVD** | 单层 SSS 基准 | $\mathcal F(+)$ **深度 $L=1$** | $4k=N$ | $\Gamma=1$ |
| **FANG26** | Fang 2026（Zenodo doi:10.5281/zenodo.24596345） | 显式取元，按 $\mathcal O$ 折算成 $AI_N$ | $N$ | $\Gamma\le\min\{2L-1,2(k+1)+\delta\}$ ⚠️ 全文取不到，仅摘要，该行记为暂定 |
| **COMPATIBLE** | `OP-00176` 登记的部分结果 | $\mathcal F(+)$ 兼容性结构假设 | $N$ | 其类上更锐的因子 |
| **AMSEL26-T12** | Amsel 等 arXiv:2505.16937v2 Theorem 12 | — | — | **下界**（针对显式贪心算法），不是上界点 |

`AMSEL26-T13` 与 `AMSEL26-T6` 已被第 3.1 节的已知水平与 `FANG26` 支配，不单列；
判决依据见前沿档案。`CHEN24`（arXiv:2407.04686 Lemma 6.1）是固定模式下的下界。

**第 3 节整张表同时划定纯复现的对照范围**（第 4 节）。

## 4. 评分

### 4.0 先判正确性，再谈贡献

**顺序是硬的**：正确性是一道前置关，不是一个分数。它不成立，就不进入贡献评分。

**路径一（Lean）。** 若提交的形式化满足下面三条，**正确性直接成立，评审不需要自己读证明**，
记 **Lean 因子 1.0**：

1. **一致**：形式化的 statement 说的就是自然语言陈述的那件事；
2. **完整**：它覆盖的是**被计分的那个结论**，不是其中一个辅助引理或抽象化简；
3. **过编译**：比对器接受，无 `sorry`，无新公理。

**路径二（评审读证明）。** 没有交 Lean，或 Lean 的 statement 与自然语言不一致、
或只覆盖了结论的一部分——都走这条。**评审自己逐步核验证明**来判断正确性。
正确，记 **Lean 因子 0.8**。

> 三条里**「完整」最容易被忽略**。实测：一份提交的 Lean 被比对器接受（0 问题），
> 但它形式化的是「预算账本不会超支」——那部分确实成立——而散文承诺的
> 「无条件返回」根本没进形式化。机器判据只证明了「这段形式化成立」，
> **形式化是否覆盖被计分的声明，仍然是评审的判断**。

**正确性不成立**（定理为假、证明有必要缺口）→ 按第 4.4 节资格关处理，理论分 **0**，
不再评贡献。

正确性成立之后，才按 4.1–4.3 评**贡献**，最终

$$\text{理论分}=\text{档位分}\times\text{Lean 因子}.$$

### 4.1 支配

**目标值为 N/A 的成员怎么比。** 有些成员的资源量无定义，或只给下界。
与它们比较时**只比前提**：你若在所有前提坐标上都不比它重、且至少一条更轻，就支配它；
否则不可比。**不得因为它没有资源值就当作它资源无穷大。**

> $S$ **支配** $M$ $\iff$ 在**所有**维度上 $S$ 都不弱于 $M$，且**至少一个维度严格更优**。
> 维度 = 第 2 节方向表的每一条前提坐标 ＋ 第 1 节那一个目标量。

前提上「不弱」指你没有比对方多走 $(+)$；目标上「不弱」指你的量的阶不更差。
**比较跨前提集进行，不要求前提相同**——前提维度的意义正在于比较不同的前提集。

**条件保证怎么读目标值。** 一条只在「算法成功返回」时成立的界，仍然有目标值：
**在它实际覆盖的那个类上读**，而那条限制记成第 2 节方向表上的 $\mathcal F$ $(+)$。
不要因为保证是条件的就判目标值无定义——那样任何会失败的算法都无法计分。

### 4.2 档位

| 你的位置 | 理论分 |
|---|---|
| **支配**前沿表上某个成员 | **55–100** |
| 与前沿表上每一个成员都**不可比**（一个新点） | **50** |
| 与某成员**同位置但不同算法** | **40** |
| **被**某成员**支配**，或与某成员是**同一个算法** | **20** |
| 不是一篇有效论文（定理假、必要证明缺口、缺第 5 节必需内容、越界） | **0** |

支配那一档按超出的量级定：**前提放宽或常数改进 55–70，阶改进 70–95，闭合目标量（$\text{lb}=\text{ub}$）100。**

理论分 $=$ 档位分 $\times$ Lean 因子（1.0 或 0.8，判定见第 4.0 节）。

**多个比较同时成立时的优先级**（从上往下，第一个命中的为准）：

1. 不是一篇有效论文 → **0**；
2. **表上任何一个成员支配你** → **20**。即使你同时支配了别的成员也一样——
   既然已有工作在每个维度上都不弱于你且至少一处更优，你那部分「支配」就没有带来新东西；
3. 与表上某成员**同一个算法** → **20**；
4. 你**支配**表上某个成员 → **55–100**；
5. 与某成员**同位置但不同算法** → **40**；
6. 以上都不是（与每个成员都不可比） → **50**。

### 4.3 两条判据上的讲究

**复现与持平的分界落在「是不是同一个算法」上**，不落在「有没有增加实质数学内容」上。
比较的粒度就是原论文自己写伪代码的粒度：原文把某一步写成一个确定的算子式，
你算的是同一个式子（哪怕换了参数），就是同一个算法。
**粒度能指着原文定，所以这条可核，不需要判断新意。**

**20 与 0 的分界是「有没有贡献」对「是不是有效论文」。**
复现、被平凡界压住——东西是真的但没有贡献，20。
定理假、证明断、答的不是这道题——不是有效论文，0。

### 4.4 资格

检查算法、有限步证明、所有外部结论的适用性、代价核算。无歧义笔误可更正。
**在明确声明的更强假设下成立的正确结果仍然有效**，它的局限由前提坐标反映，不另判不合格。
**「只证一支」走哪条路径。** 主程序在若干**不同**算法间择优、而定理只覆盖其中一支时，
资格关与闸门会同时触发：前者因为没有针对被评测算法的保证，后者因为那不是同一个算法。
**两条路都给总分 0，这是有意的冗余**，评审按就近的一条写判词即可，不必纠结归属。
（同一算法的不同参数或种子之间择优，两条都不触发。）


## 5. 必需内容（缺一项，理论分 0）

1. **算法说明**：完整伪代码，写明每一步与资源的精确计数。**被评测的程序必须就是这个算法。**
2. **完整陈述**：类、保证、目标量的界、全部常数与对数/多项式阶显式写出。
3. **完整证明**：外部结论写明出处、版本、原假设与适用性依据，严格区分引用与自证，分步编号。
4. **你的位置**：(a) 按第 2 节方向表写出**前提坐标**，表外的改动要给出翻译；
   (b) 你证明的**目标值**；(c) 你与第 3.1 节已知水平、第 3.2 节两端平凡方法的关系。
   **与其余成员的支配比较是评审的工作，不要求你逐条走完整张表**，漏写不构成缺项。
5. **实验说明**：报告你自己的实验设置与结果。**不要求它印证定理**——
   两侧可以各做各的 case；这一项只是让读者知道你跑了什么。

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

**闸门只有这两条边，都只问一件事：整个故事说的是不是同一个算法。**

**不要求实验结果与理论之间有任何直接一致性。** 理论和实验本来就各做各的 case：
定理可以陈述在计分实例永远取不到的参数上，实验也可以跑定理覆盖不到的族。
程序分由评测方在私有集上独立测得，提交对自己实验的任何陈述都不进入程序分，
所以这里既不设「实验要印证定理」的要求，也不因为评审重放不出某个实验而扣分。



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
{"direction_coordinates": "按第 2 节方向表写出你挪到的方向及符号",
 "out_of_scope": [],
 "objective_value": "你证明的目标量的阶",
 "dominance": {"dominates": [], "dominated_by": [], "incomparable": []},
 "trivial_check": "第 3.2 节两端平凡方法分别与你是什么关系（必填）",
 "same_algorithm_as": "若与某前沿成员是同一个算法，写出它的 id，否则 null",
 "tier": "dominate | new_point | tie | no_contribution | invalid",
 "theory_score": 50,
 "coupling": {"algo_code": true, "algo_theory": true, "gate": 1},
 "program_score_public": 0.0, "self_total": 0.0,
 "notes": "一句话说明各项的理由"}
```
