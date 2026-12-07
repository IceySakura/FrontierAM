# 本版本（hss-approximation v5）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：仅通过黑盒矩阵向量乘预言机 $v \mapsto Av$ 与 $w \mapsto A^\top w$（总列数不超过预算 $Q$），求任意实矩阵 $A \in \mathbb{R}^{N \times N}$ 的秩-$k$ 层次半可分矩阵（HSS）逼近 $B \in \mathcal{S}_{L,k}$，极小化平方 Frobenius 误差 $\|A - B\|_F^2$。交付完整源码、可执行 `run.sh`、可选 `build.sh` 与 `README.md` 于 `/workspace/submission`。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证，与参照论文 Amsel 等（*SIAM J. Matrix Anal. Appl.* 47(2), 2026）为 Algorithm 2 证明的 Theorem 13 保证逐维比较。交付 `/workspace/submission/theory/THEORY.md`；Lean 4 形式化是鼓励项（`theory/formal/`），只看核心计分结果是否被完整形式化，系数 1.0 或 0.8。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`，写明伪代码每一步对应的代码位置、实际运行参数与定理参数的对照、定理覆盖了算法的哪些步骤。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时按 `THEORY_PROBLEM.md` 第 8 节更新。不计入成绩，只记录。

**计分**：总分 = 耦合闸门 $G$ × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$，$G \in \{0, 1\}$。两部分各 0–100，参照 = 50。

**50 分是什么**：参照论文 `AMSEL26`（Algorithm 2 与 Theorem 13）在同一口径下程序 50、理论 50、耦合通过，总分正好 50。拿到 50 分等于达到这篇强人类论文的水平。

**耦合闸门**（`THEORY_PROBLEM.md` 第 7 节）只问身份、不问强弱，三条边全过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的实际结果对过账。任一条不过，总分为 0。最常见的失败是：主程序在多个**不同**方法里取最好、或按实例特征切到定理没覆盖的分支，而定理只讲其中一支。定理覆盖算法的多少**不影响**闸门，只影响理论分。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。

**联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，而评分标准是公开的。`python3 /workspace/tools/local_eval.py /workspace/submission` 在 12 个样例上自测程序，`python3 /workspace/tools/lean_check.py` 本地校验形式化。

---

# 实验部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

## 1. 任务目标

给定一个未知的实矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1} k$，深度 $L \ge 1$，叶块大小 $2k$），你的程序只能通过黑盒矩阵向量乘预言机向评测端查询 $v \mapsto Av$ 与 $w \mapsto A^\top w$（每列计 1 次查询，总查询数不得超过实例给定的预算 $Q$），并返回一个合法的秩-$k$ 层次半可分矩阵 $B \in \operatorname{HSS}(L,k)$，以最小化平方 Frobenius 误差 $\|A - B\|_F^2$。

## 2. HSS 伸缩表示（输出格式）

矩阵 $B \in \operatorname{HSS}(L,k)$ 由如下伸缩分解（Amsel 等, SIMAX 2026, Definition 3）唯一确定：
- $B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}$；
- 对 $\ell = 1, \dots, L$：
  \[
  B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)},
  \]
  其中 $U^{(\ell)} = \operatorname{blockdiag}(U_0^{(\ell)}, \dots, U_{2^\ell - 1}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_0^{(\ell)}, \dots, V_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times k$），$D^{(\ell)} = \operatorname{blockdiag}(D_0^{(\ell)}, \dots, D_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times 2k$）；
- $B = B^{(L+1)} \in \mathbb{R}^{N \times N}$。

任意有限浮点数组 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\}_{\ell=1}^L)$ 均合法且自然满足 $B \in \operatorname{HSS}(L,k)$（不强制列严格标准正交，但正交基通常数值更稳健）。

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

每个实例族都取自本领域有背书的来源——（A）公认公开数据集、（B）文献公认且参数在已发表范围内的生成器、（C）已发表困难构造——题面公开出处，对称（SPD）与非对称各占三族，且每例均满足 $E_{L,k}(A) > 0$：

| 族 | 类别 | 出处与参数范围 | 对称性 |
| --- | --- | --- | --- |
| `suitesparse_schur` | （A）公认公开数据集 | SuiteSparse 矩阵库（T. A. Davis & Y. Hu, *ACM Trans. Math. Software* **38**(1), 2011）中真实 SPD PDE/FEM 稀疏矩阵的嵌套剖分界面 Schur 补 $S = K_{\Gamma\Gamma} - K_{\Gamma I} K_{II}^{-1} K_{I\Gamma}$（George 1973；Xia 等 *SIMAX* 2009）；`samples`（2 矩阵）、`public`（6 矩阵）与 `private`（6 矩阵）使用 14 个互不相交的矩阵，缓存于仓库并记录 SHA-256 溯源 | 对称（SPD） |
| `matern_kernel` | （B）文献公认生成器 | 二维 8 簇点集（Morton Z-order 层次排序）上的 Matérn-1/2、Matérn-3/2 与有理二次核 + 对角微扰 $\sigma^2 \in [0.02, 0.15]$，$\ell \in [0.11, 0.20]$，$\alpha \in [0.65, 0.90]$（Rasmussen & Williams 2006 §4.2；Ambikasaran 等 *IEEE TPAMI* **38**(2) 2016；Yu 等 *SC* 2017；Chen–Stein–Martinsson *SISC* 2022） | 对称（SPD） |
| `bie_kernel` | （B）文献公认生成器 | 光滑星形闭曲线（$M \in [4, 7]$ 模态）上二维振荡边界积分方程的 Nyström 离散，$\kappa \in [10, 20]$，振荡权重 $[0.35, 0.60]$（Martinsson & Rokhlin *J. Comput. Phys.* **205**(1) 2005；Gillman–Young–Martinsson *Front. Math. China* **7** 2012；Levitt & Martinsson *SISC* **46**(3) 2024 §5.1；Amsel 等 *SIMAX* **47**(2) 2026 §5） | 非对称 |
| `convdiff_exp` | （B）文献公认生成器 | 二维对流–扩散算子 $\mathcal{L}u = -\nu\Delta u + \mathbf{b}(x,y)\cdot\nabla u$ 五点迎风有限差分（$n_x \times n_y = N$ 网格，Morton Z-order）的矩阵指数 $\exp(-\tau L_h)$，$\nu \in [0.06, 0.14]$，$\tau \in [0.005, 0.018]$，$\|\mathbf{b}\| \in [1.6, 2.8]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 `hm-toolbox` §4.1；Benzi & Simoncini *SIAM Rev.* **57**(4) 2015；Elman–Silvester–Wathen 2014 §3.1） | 非对称 |
| `frac_laplacian` | （B）文献公认生成器 | 二维变系数椭圆算子的分数次幂 $(-\nabla\cdot(a(x,y)\nabla) + cI)^{-\alpha}$（$n_x \times n_y = N$ 网格，Morton Z-order），$\alpha \in [0.40, 0.70]$，对数扩散对比度 $[0.50, 0.80]$，平移 $c \in [2.5, 5.0]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 §4.2；Bonito & Pasciak *Math. Comp.* **84**(295) 2015；Harbrecht–Peters–Schneider *Numer. Math.* **120** 2012） | 对称（SPD） |
| `adversarial_coupled` | （C）已发表困难构造 | Amsel 等（*SIMAX* **47**(2) 2026）定理 12 耦合陷阱构造（$\delta \in [0.10, 0.20]$，叶块直和多层植入 $\operatorname{HSS}(L, k_1)$ 使最优 HSS 严格优于全局秩-$k$，叠加 $0.02\text{--}0.06$ 弱高斯背景） | 非对称 |

**允许的变换**（逐例由隐藏种子抽取，不改变 $\operatorname{HSS}(L,k)$ 问题类别与最优误差 $E_{L,k}(A)$）：
- 全 6 族均作 Frobenius 尺度归一化 $A \leftarrow \sqrt{N}\, A / \|A\|_F$；
- 对称族 `suitesparse_schur` 与 `frac_laplacian` 施加隐藏叶块正交合同变换 $A \leftarrow Q A Q^\top$（$Q = \operatorname{blockdiag}(Q_0, \dots, Q_{2^L-1})$，$Q_i \in O(2k)$ Haar 随机），精确保持 SPD 特征谱、$\mathcal{S}_{L,k}$ 与 $E_{L,k}(A)$；
- 非对称族 `convdiff_exp` 与 `adversarial_coupled` 施加隐藏双侧叶块正交变换 $A \leftarrow Q A P^\top$（$Q_i, P_i \in O(2k)$ Haar 随机），精确保持各层非对角奇异值、$\mathcal{S}_{L,k}$ 与 $E_{L,k}(A)$。

树深 $L \in \{6, 7, 8\}$、秩 $k \in \{4, 6, 8\}$（$N \in [512, 2048]$），每个族同时覆盖两档查询预算：
- **紧预算档（`tight`）**：$Q = 12k$（$k \le 4$）或 $10k$（$k > 4$），与 $L$ 无关的 $O(k)$ 区间；
- **中预算档（`moderate`）**：$Q = \min(5kL,\; N/4)$，$O(kL)$ 区间。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上的实测用时（容器硬杀上限 30 s）；超时该例记失败。**失败率门槛**：失败实例超过四分之一，整份提交程序分记 0。实例间 `/tmp` 与进程会被彻底清空。

## 5. 计分规则（0–100，参照 = 50）

对每个实例 $i$，评测端离线算好数学严格的理论下界 $E_{\mathrm{LB}}(A_i) \le \min_{C \in \mathcal{S}_{L,k}} \|A_i - C\|_F^2$（任何合法 HSS 矩阵都不可能低于该下界）。

- **单例误差**：对数超额比
  \[
  e_i = \min\!\left(\log_{10}\!\max\!\left(\frac{\|A_i - B_i\|_F^2}{E_{\mathrm{LB}}(A_i)},\, 1\right),\, 3.0\right) \in [0, 3.0].
  \]
  单实例超时（超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$）、崩溃、超预算或输出非法时记 $e_i = 3.0$；若失败实例超过四分之一或缺少必需交付文件，则整份提交程序分记 0。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族的两个预算档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`r1/weak`：全局秩-$k$ 随机 SVD + 粗略叶对角估计）；
  - 50 分锚点 $W$：本机重测**参照论文**自己的算法——N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIMAX 47(2) (2026) 586–621**（arXiv:2505.16937）的 **Algorithm 2**，只按预登记规则在公开数据上调其自身旋钮（目标素描宽度 $s$、刷新层预算分配、伪逆数值稳定项、根块与重压缩选项，`references/r3/SELECTION.md`）。在紧预算档（$Q = 10k\text{--}12k$）乃至中预算档（$Q = 5kL$）下，定理 13 要求的 $O(sL)$（如 $s = 5k$ 需 $4sL$ 次查询）超出预算，参照按允许的参数缩减规则减少新鲜重抽层数 $R \le L$ 并在未刷新层使用同文 §4.4 伸缩传递；
  - 100 分锚点：理论下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：参照论文 `AMSEL26` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。所以程序分 50 等于"达到这篇强人类论文的实验水平"。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 和可执行 `run.sh`（若需编译 C/C++，可附带 `build.sh`，评测前将在离线容器内自动执行一次）放入 `/workspace/submission`。注意评测容器只挂载 `/workspace/submission`，**不含 `/workspace/tools`**，若需复用 `hss_client.py` 请一并复制到 `/workspace/submission` 内。
- 样例元数据与两份参照的样例误差在 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/hss-samples/oracle.sock`）本地验证协议并计算 12 个样例的误差与得分。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子与 SuiteSparse 矩阵不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。

---

# 理论部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近（v5）

本部分与实验部分（`problem.md`）各自计分（0–100，参照 = 50），**总分 = 耦合闸门 × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$**（第 7 节）。两部分针对同一个计算问题：仅通过矩阵向量乘预言机 $v \mapsto Av$ 与 $w \mapsto A^\top w$，求任意实矩阵 $A \in \mathbb{R}^{N \times N}$ 的秩-$k$ 层次半可分矩阵（HSS）逼近。

**本版本按算法论文的审稿口径评判。** 一篇应用数学算法论文有三样东西：提出的算法、它的代码实现、它的理论保证。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。你要交的就是这样一篇论文：提出一个算法，把它实现出来作为被评测的程序，并为**这个算法本身**证明保证。

- 理论必须给出你所提出算法的保证。只证下界、或只分析一个你没有运行的算法，理论分记 0。
- 定理有多强（覆盖整个算法还是某个子过程、界紧不紧、假设强不强）在理论分里评。
- 三者是不是同一回事，由耦合闸门判（第 7 节），不过即总分为 0。

## 1. 数学模型与定义

设整数 $k \ge 1$、$L \ge 1$，记 $N = 2^{L+1} k$。设 $\mathcal{T}$ 为将索引集 $\{1, \dots, N\}$ 递归二等分、直到所有叶节点恰含 $2k$ 个连续索引的完美二叉树（深度为 $L$）。

**定义（$\operatorname{HSS}(L,k)$ 矩阵类，记为 $\mathcal{S}_{L,k}$）**：矩阵 $B \in \mathbb{R}^{N \times N}$ 属于 $\mathcal{S}_{L,k}$，当且仅当对 $\mathcal{T}$ 中每个非根节点 $I$（记 $I^c = \{1, \dots, N\} \setminus I$），非对角块行 $B[I, I^c]$ 与非对角块列 $B[I^c, I]$ 的秩均不超过 $k$。等价地，$B$ 存在如下伸缩分解（telescoping factorization）：
\[
B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}, \qquad
B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)} \quad (\ell = 1, \dots, L), \qquad
B = B^{(L+1)},
\]
其中 $U^{(\ell)} = \operatorname{blockdiag}(U_1^{(\ell)}, \dots, U_{2^\ell}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_1^{(\ell)}, \dots, V_{2^\ell}^{(\ell)})$，$U_i^{(\ell)}, V_i^{(\ell)} \in \mathbb{R}^{2k \times k}$ 具有标准正交列，$D^{(\ell)} = \operatorname{blockdiag}(D_1^{(\ell)}, \dots, D_{2^\ell}^{(\ell)})$ 且 $D_i^{(\ell)} \in \mathbb{R}^{2k \times 2k}$。

对任意 $A \in \mathbb{R}^{N \times N}$，记最优秩-$k$ HSS 逼近误差的平方为
\[
E_{L,k}(A) := \min_{C \in \mathcal{S}_{L,k}} \|A - C\|_F^2
\]
（该最小值总能取到）。

**计算与查询模型**：算法对输入 $A \in \mathbb{R}^{N \times N}$ 仅能通过矩阵向量乘预言机访问——每次查询给出向量 $v \in \mathbb{R}^N$，返回 $Av$ 或 $A^\top v$（两类查询均计入总查询数；查询可自适应且算法可使用随机性）。除预言机外，算法在精确实数算术模型下运行，比较、标准高斯抽样与精确 SVD 作为基本原语（一个 $a \times b$ 矩阵的 SVD 计 $O(ab\min(a,b))$ 次运算）。

## 2. 参照论文与它的保证（50 分锚点）

**参照论文（`AMSEL26`）**：N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIAM J. Matrix Anal. Appl. (SIMAX) 47(2) (2026) 586–621**（arXiv:2505.16937）。

**它的算法（Algorithm 2）**：在每一层 $\ell = L, \dots, 1$ 重新抽取独立标准高斯素描 $\Omega^{(\ell)}, \widetilde{\Omega}^{(\ell)}, \Psi^{(\ell)}, \widetilde{\Psi}^{(\ell)}$，通过伸缩递归查询 $A^{(\ell+1)}$ 及其转置，以块置零（block nullification）求零空间基 $P_i^{(\ell)}, Q_i^{(\ell)}$ 并对 $Y_i^{(\ell)} P_i^{(\ell)}$、$Z_i^{(\ell)} Q_i^{(\ell)}$ 做截断 SVD 得局部基 $U_i^{(\ell)}, V_i^{(\ell)}$，再按局部伪逆公式提取 $D_i^{(\ell)}$，最后求根块 $D^{(0)} = A^{(1)}$。

**它为这个算法证明的保证（`AMSEL26-T13`，50 分锚点）**：对任意 $A \in \mathbb{R}^{N \times N}$ 与 $s \ge 3k + 2$，Algorithm 2 使用 $O(sL)$ 次矩阵向量乘与 $O(NksL + Ns^2)$ 额外运算（取 $s = 5k$ 即 $O(kL)$ 次查询与 $O(Nk^2 L)$ 额外运算），返回 $B \in \mathcal{S}_{L,k}$ 满足
\[
\mathbb{E}\|A - B\|_F^2 \le C \cdot L \cdot E_{L,k}(A),
\]
其中 $C$ 为绝对常数（与 $k, L, A$ 无关）。

**参照保证不覆盖的部分**：在实验部分的紧预算档（$Q = 10k\text{--}12k$）乃至中预算档（$Q = 5kL$）下，Theorem 13 所需的 $O(sL)$ 次查询（例如 $s = 5k$ 时需 $4sL$ 次）超出预算。本题的 50 分参照程序是同一个 Algorithm 2 按预登记规则在公开数据上调自身参数并按预算缩减刷新层数 $R \le L$（未刷新层沿用同文 §4.4 伸缩传递）的实现（`references/r3/SELECTION.md`），这些预算缩减改动**没有**被 `AMSEL26-T13` 覆盖。把紧预算 $O(k)$ 查询或更紧的 $o(L)$ 准最优因子在理论上建立起来，正是本题最自然的切入点。

## 3. 已知背景（照搬或微调以下结果不算改进，按第 4 节记 0 分）

- **`AMSEL26-T6` 与 `AMSEL26-T12`（Amsel 等, SIMAX 2026）**：显式访问贪心 Algorithm 1 以 $O(N^2 k)$ 运算返回 $B \in \mathcal{S}_{L,k}$ 满足 $\|A - B\|_F^2 \le 2L \cdot E_{L,k}(A)$（根层配对时 $(2L-1)E_{L,k}(A)$）；定理 12 给出其最坏逼近比下界。
- **`FANG26`（Y. Fang, *Depth-independent approximation at fixed hierarchically semiseparable rank*, Zenodo 2026-11-27, doi:10.5281/zenodo.24596345）**：在显式访问精确 SVD 模型下给出确定性多项式时间算法，对任意 $0 < \delta \le 1$ 达到平方误差因子 $\min\{2L - 1,\; 2(k + 1) + \delta\}$（与 $L$ 无关、线性依赖 $k$）；并证明显式贪心 Algorithm 1 的最坏逼近比对一切 $k, L \ge 1$ 恰为 $2L - 1$（允许任意并列时 $2L$）。因此再证贪心 Algorithm 1 的 $\Omega(\log L)$、$\Omega(L)$、$2L-1$ 或 $2L$ 下界，或仅在显式模型下给出 $\Omega(k)$ 深度无关因子，**均不算新改进**。
- **Levitt & Martinsson（*SIAM J. Sci. Comput.* 46(3), 2024, A1747–A1763, Alg. 3.1）**：跨层复用同一批随机素描的块置零算法，仅用 $O(k)$ 次 matvec 在**精确零误差**（$E_{L,k}(A) = 0$）时恢复 $A \in \mathcal{S}_{L,k}$；当 $E_{L,k}(A) > 0$ 时尚无最坏情形准最优上界。
- **陈等（Chen, Duman Keles, Halikias, Musco, Musco & Persson, SODA 2025, arXiv:2407.04686）**：更宽的 HODLR 类（无嵌套基）的 $(1+\varepsilon)$-逼近具有 $\Omega(kL + k/\varepsilon)$ 查询下界；HODLR 结论不自动推出 HSS 结论，反之亦然。
- **自由度计数下界与单层 SSS**：恢复精确秩-$k$ HSS 矩阵至少需 $\Omega(k)$ 次 matvec；单层 $L = 1$ 的 $O(k)$ 查询与 $O(1)$ 因子已由 Amsel 等定理 8 给出。

上述结论在本题发布时（2026-12）视为已知基准，比较口径此后不变。

## 4. 理论分

**闸门（理论分记 0）**：
1. 没有给出你所提出算法的保证——只证下界、只证不可能性、或只分析一个你没有运行的算法；
2. 实质数学错误、关键证明缺口、缺第 5 节的必需内容；
3. 复述第 2、3 节的已知结果（含 `AMSEL26-T6/T12/T13/T14/T16`、`FANG26`、精确无噪声 $E_{L,k}=0$ 下的 $O(k)$ 恢复、$L = 1$ 或固定有界层数、$\Omega(k)$ 自由度下界、依赖 $N$ 或条件数的查询数、平凡 Markov 改写、不保嵌套基的 HODLR 迁移、只改常数或未严格处理降秩与期望发散的素描分布替换）；
4. 常数隐式依赖 $L, k, N, A$ 却写作绝对常数；只给数值实验而无证明；
5. 平凡组合或工程包装（把两种已知方法都跑取较好者、重推已知子程序而无新保证、截断/启发式改动去掉证明、为算法量身定做的人造假设）。

**上界分 $T_{\mathrm{UB}}$：与 `AMSEL26-T13` 逐维比较**

比较的三个维度：
- **（1）假设与覆盖**：一般实矩阵 $A \in \mathbb{R}^{N \times N}$、任意 $k, L \ge 1$、黑盒 matvec / rmatvec 查询模型；
- **（2）查询复杂度与准最优因子（主要维度）**：查询数 $q(k, L)$（参照 $O(kL)$）与平方误差因子 $\Gamma(k, L)$（参照 $O(L)$）；
- **（3）计算代价与并行性（次要维度）**：额外算术运算（参照 $O(Nk^2 L)$ 或多项式时间）、自适应轮数（参照 $O(L)$ 轮）、确定性或单侧查询。

| 档 | 条件 | 分 |
| --- | --- | ---: |
| 超过 | 假设不强于 `AMSEL26-T13`、结论不弱于参照，且至少一维渐近严格更好。主要维度（维度 2：一般矩阵上把查询降为 $O(k\cdot o(L))$ 保持 $O(L)$ 因子，或把因子降为 $o(L)$ 保持 $O(kL)$ 查询）上的改进 **60–80**；只在次要维度（维度 1、3，如把自适应轮数降到 $O(1)$ 同时保持 $O(kL)$ 与 $O(L)$）上改进 **55–60** | 55–80 |
| 持平 | 与参照相同假设、同阶结论（一般实矩阵、任意 $k, L \ge 1$，$O(kL)$ 次查询与 $O(L)$ 准最优），用的是新算法或实质不同的新分析 | 50 |
| 不可比 | 更强的假设换更强的结论，或更弱的假设换更弱的结论。**子类结果属于加强假设**：例如在实对称半正定 $A \succeq 0$、光滑核、谱衰减子类上的 $O(k)$ 查询或 $o(L)$ 因子保证一律进此档（子类参数须与 $N, L, k$ 无关并在族按生成规律增大时保持成立）；仅限显式访问模型且严格优于 `FANG26` 的 $o(k)$ 深度无关结果亦属此档。带内位置按子类自然程度与结论强度定 | 30–45 |
| 较弱 | 正确、非平凡，但弱于参照且无补偿（例如更差的查询或误差阶、指数时间额外运算、仅固定常深度 $L$ 成立的非平凡界） | 10–30 |

"严格更好"指渐近意义上的改进（如 $O(k\log L)$ 或 $O(k\sqrt{L})$ 相对 $O(kL)$、$O(\log L)$ 或 $O(1)$ 相对 $O(L)$）；绝对常数改动不算。不再设置"分析已有算法上限 50"——若你为已有算法（例如 Levitt–Martinsson 跨层共享素描）证出超越 `AMSEL26-T13` 的新保证且它正是你评测的程序，同样进"超过"档。

**闭合 bonus $B$**：

| 情况 | $B$ |
| --- | ---: |
| 完全闭合：在本题设定与假设下，主要维度的上界与下界在常数因子内一致，且闭合的一环由本提交证明——例如正面闭合 `OP-00177`（$O(k)$ 查询 + $O(L)$ 因子，匹配 $\Omega(k)$ 下界）、正面闭合 `OP-00176`（$O(kL)$ 或 $O(k)$ 查询 + $O(1)$ 因子）、或反面闭合 `OP-00177`（证明 $O(L)$-逼近需 $\Omega(kL)$ 查询，匹配 `AMSEL26-T13`） | +35 |
| 部分闭合：只在更大容差（如 $\mathrm{polylog}(L)$）内一致，或只在题面预登记的参数区间上一致 | +10–20 |
| 严格改进已知下界但未闭合（例如证明自适应黑盒 $O(L)$-逼近需 $\omega(k)$ 次查询，或多项式时间下 $\omega(1)$ 不可逼近，但未与上界闭合） | +5–10 |

$B$ 只在 $T_{\mathrm{UB}} > 0$ 时生效。**核心开放问题**：
- **`OP-00177`（深度无关查询复杂度）**：是否存在绝对常数 $C_q, C_e, c > 0$ 与单个随机多项式时间算法，对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$ 仅用 $\le C_q k$ 次 matvec 查询与 $O(N^c)$ 额外运算，返回 $B \in \mathcal{S}_{L,k}$ 使 $\mathbb{E}\|A - B\|_F^2 \le C_e L \cdot E_{L,k}(A)$？或证明必需要 $\omega(k)$ 次查询？
- **`OP-00176`（常数因子准最优性）**：是否存在绝对常数 $C, c > 0$ 与单个多项式时间算法（显式或黑盒），对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$ 返回 $B \in \mathcal{S}_{L,k}$ 使 $\mathbb{E}\|A - B\|_F^2 \le C \cdot E_{L,k}(A)$（$C$ 与 $k, L, A$ 均无关）？

同时达到 $O(k)$ 查询与 $O(1)$ 因子即"超过 80 + 完全闭合 35"，封顶 **100**。

**理论分** $T = \min(100,\ T_{\mathrm{UB}} + B) \times \text{Lean 系数}$。

## 5. 必需内容

缺任一项按缺必需内容处理（理论分 0）：
1. **算法说明**：完整伪代码——全部查询如何生成、回答如何后处理、伸缩因子 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\})$ 如何组装；写明查询数、额外运算量与自适应轮数的精确计数。**被评测的程序必须就是这个算法**（第 7 节）。
2. **完整陈述**：矩阵类、查询模型、算术模型、$k$ 与 $L$ 的范围；全部常数与对 $k, L, N$ 的依赖显式写出，不得用 $O(\cdot)$ 隐藏对 $L$ 或 $N$ 的依赖。
3. **完整证明**：外部结论写明出处、版本、原假设、结论与适用性依据，严格区分引用与自证。证明分步编号，每步写明用到哪些前提、得到什么结论（未形式化的部分将按此逐步核对）。
4. **与参照逐维比较**：按第 4 节三个维度与 `AMSEL26-T13` 逐项比较，每维明确归类为"超过 / 持平 / 不可比 / 较弱"并给出理由。
5. **最优性声明**：声称最优或闭合时须附匹配的上下界或严格归约。
6. **理论与实验的对照**：引用你自己的实验（公开测试或样例的具体数字，须与运行记录一致），说明定理的定量预测在程序上是否成立；预算内无法直接检验的，说明原因并检验一条更弱的推论。

## 6. 交付与 Lean 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- 对应说明：`/workspace/submission/theory/COUPLING.md`（缺失则耦合闸门不过，总分 0），内容见第 7 节。
- 自评：`/workspace/submission/theory/SELF_ASSESSMENT.json`（见第 8 节）。
- **Lean 形式化是鼓励，不是强制**：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35 + 预装 Mathlib/CSLib）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`），`Theory/Proofs.lean` 原样重复并给出完整证明（不得 `sorry`、不得新增 `axiom`、不得导入 `Theory.Statements`）。`manifest.json` 填结果卡片，本地用 `python3 /workspace/tools/lean_check.py` 核对。引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提写入并注明出处（不算缺口），不得声明 `axiom`。

**Lean 系数（只看用于计分的那条结论，即核心结果）**：

| 情形 | 系数 |
| --- | ---: |
| 核心结果完整形式化：陈述忠实于 `THEORY.md` 的结论（真实定义了 $\mathcal{S}_{L,k}$、矩阵范数与主定理中的核心对象，而非抽象标量包装），证明通过 `lake comparator`，无 `sorry`、无新公理 | 1.0 |
| 其余一切：没有形式化、只形式化了引理或推论、主证明留有缺口、陈述不忠实或空壳包装 | 0.8 |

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
