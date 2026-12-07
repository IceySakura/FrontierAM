# 本版本（hss-approximation v6）：写一篇算法论文

你要提出一个算法，把它实现成被评测的程序，并为这个算法证明保证。审稿人看三件事：实验做得怎样，定理推进了哪条已知结果，以及代码、算法与证明讲的是不是同一回事。

先读 `problem.md`。程序只通过 $Av$ 与 $A^\top w$ 认识矩阵 $A$，要在给定列数内返回指定二叉树上的秩至多 $k$ 的 HSS 逼近。程序 50 分是 Amsel 等 Algorithm 2 的预算缩减实现在本机达到的水平，不是实验性能的上限。

再读 `THEORY_PROBLEM.md`。理论参照是第 3 节冻结的人类前沿；其中，一般实矩阵、任意树深上的最强黑盒保证来自 Yesypenko 的弱可容许推论（`YES26-WEAK`）。两侧的参照不同：在相同的 12 个样例和 48 个公开测试例上，按题目预算运行，Amsel 的平均对数超额比 $E_{60}=0.7603$，低于 Yesypenko Algorithm 3 预算缩减版的 $0.7839$。第 4 节给出理论分，第 6 节给出耦合闸门与总分。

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

$U$ 是全局秩-$k$ 随机 SVD 加粗略叶对角估计（`r1/weak`）的本机实测误差。$W$ 是 Amsel 等（*SIMAX* **47**(2), 2026）的 Algorithm 2 在相同预算下的本机实测误差。其冻结实现（`r3/strong`）来自预登记的 42 个公开配置；只在预算允许的层上重抽素描，其他层沿树传递。定理 13 证明的是逐层重抽的调度。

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

## 1. 问题、目标与资源

给定实矩阵 $A$、索引集上的二叉划分与目标秩 $k$，求同一划分上的 HSS 逼近 $B$。记其可行类为 $\mathcal S_{L,k}$：对每个非根节点 $I$，$B[I,I^c]$ 和 $B[I^c,I]$ 的秩均不超过 $k$。本题取完美二叉树，深度 $L$、叶块大小 $2k$、$N=2^{L+1}k$。沿用 Amsel 等 Definition 3 的比较口径，$k,L$ 分别取任意正整数；深度由 $N/(2k)$ 决定，不另假定 $k$ 的增长率。

**质量目标**是最小化平方 Frobenius 误差的最坏情形因子 $\Gamma$。对定理覆盖的每个固定输入，要求
\[
\mathbb E\|A-B\|_F^2\le\Gamma\,E_{L,k}(A),\qquad
E_{L,k}(A)=\min_{C\in\mathcal S_{L,k}}\|A-C\|_F^2 .
\]
期望取自算法自身的随机性。有限因子要求最优误差为零时也精确恢复；在只含精确输入的子类上，直接比较零误差保证。实验分母是可计算的下界，理论分母是最优误差。

**计算模型**允许自适应查询 $Av$ 与 $A^\top w$，使用标准高斯抽样及多项式次精确实数运算，精确 SVD 按通常的多项式运算量计。计算模型是入场资格：无论花多少代价都不能在模型内实现的输出，不进前沿。显式输入的算法可以先查询 $AI_N$ 读出全部元素，故按 $N$ 次前向乘计入同一资源轴。

**唯一资源 $Q$** 是每次运行允许的总查询列数，两种方向合计。理论比较把 $Q$ 当作自由变量，不代入实验的紧预算档或中预算档。在较小代价处证明的保证，在一切较大预算处仍然成立；同一定理有多个合法参数时，取该预算容得下的最小已证因子。运算量在多项式范围内的差别、并行轮数、确定性、工作空间与后验证书均不参与比较。

## 2. 前提 tag

前提记录定理比基本问题多要求了什么。用逻辑蕴含比较强弱：能在更广的输入域、以更少的侧信息工作，前提就更弱。常用 tag 如下。

| 类别 | tag | 含义 |
| --- | --- | --- |
| 实例 | `EXACT`、`SYM`、`PSD` | 分别要求 $E_{L,k}(A)=0$、实对称、对称半正定；`PSD` 蕴含 `SYM`。 |
| 实例结构 | `STRUCT(·)` | `INHERITED` 要求后代的基空间来自顶层非对角块空间的限制；`RESTRICTED-DIAG` 还要求对角块落在指定空间；`COMPATIBLE` 要求按指定并列规则分别截断兄弟块后满足全部 HSS 割秩约束。 |
| 参数域 | `TREE`、`LEAF`、`DEPTH(·)`、`RANK(·)`、`RANGE(·)` | 记录树、叶宽、深度、秩，以及精度或素描宽度等适用范围。第 1 节已经给定的正则树是共同设定。 |
| 访问 | `MV1`、`MV2`、`ENTRY`、`HYB` | `MV1` 只需一个方向，`MV2` 需要两个方向；双侧预言机能运行单侧算法。`ENTRY` 表示原方法读取元素，兼用乘法时还标 `HYB`。 |
| 协议与算术 | `SIDEINFO(·)`、`ARITH(·)` | 说明是否给定基或坐标，以及所需的算术原语。空间存在是矩阵性质，空间已知是侧信息。 |

## 3. 人类 Pareto 前沿（冻结于 2026-12-07）

$X$ 支配 $Y$，是指 $X$ 的前提不强于 $Y$，在 $Y$ 整个参数域和每个有保证的预算处都能达到不劣的上界，并且前提或质量–预算关系至少一处严格改善。常数改进以明示的常数为准。

下表列出八项，包括零查询与单层边界。资源列均取原文算法或所列构造本身的查询数，显式输入按第 1 节的读入成本列示。目标列的数字均指 $\Gamma$，精确恢复项单列误差。

| 成员及出处 | 访问 | 共同设定以外的前提 | 目标 | 总列数 $Q$（原方法） |
| --- | --- | --- | --- | --- |
| `TRIVIAL-BOUND`，零矩阵 | 无 | 无 | 误差 $\|A\|_F^2$；一致因子 $+\infty$ | $0$ |
| `YES26-WEAK`，[Yesypenko，Algorithm 3、Corollary 7](https://arxiv.org/html/2610.04574v1)（PDF：B.3、推论 4.4） | `MV2` | 一般矩阵；$p\ge2,\ s\ge3k+p$，表列 $s=3k+p$ | $2L\alpha_{k,p}^2(1+2k/(k+p-1))$ | $2(3k+p)L+2k$ |
| `LM24-EXACT`，[Levitt–Martinsson，§4，Algorithm 2](https://arxiv.org/html/2205.02990v3) | `MV2` | `EXACT`；精确基与最小二乘；正则树上取 $r=k,\ s=3k$ | 误差 $0$ | $2s=6k$ |
| `HT24-SYM`，[Halikias–Townsend，§§3.2–3.3](https://arxiv.org/abs/2212.09841) | `MV1` | `EXACT`、`SYM`、`INHERITED`；原文二进尺度的叶宽在本树上要求 $k$ 为 2 的幂 | 误差 $0$（原文恢复条件见下） | $5k+p$ |
| `HT24-RESTRICTED`，同文 §3.5 | `MV1` | 同一树域、`EXACT`、`SYM`、`INHERITED`，另需 `RESTRICTED-DIAG`、`SIDEINFO(U,V)` | 误差 $0$ | $2k$ |
| `L1-SVD`，单层边界（`FANG26` 在这一深度也达到该界） | `MV1` | `DEPTH(1)` | $1$ | $4k=N$ |
| `FANG26`，[Fang，2026](https://doi.org/10.5281/zenodo.24596345) | `ENTRY` → `MV1` | 一般矩阵；$0<\delta\le1$，可由算法选取 | $\min\{2L-1,\,2(k+1)+\delta\}$ | $N$ |
| `COMPATIBLE`，[OP-00176 登记的部分结果](https://clopen.solutions/OP-00176/) | `ENTRY` → `MV1` | `STRUCT(COMPATIBLE)` | $1$ | $N$ |

**一般矩阵上的黑盒参照。** `YES26-WEAK` 取弱可容许划分（每个节点仅以自己为邻居），其嵌套矩阵类正是 $\mathcal S_{L,k}$。论文附录 A.3 先证平方误差界，再用 Jensen 不等式得到推论中的范数界，其中
\[
\alpha_{k,p}^{\,2}=1+\left(\sqrt{p\min\!\left\{\frac{e^2(k+p)}{p^2-1},\,\frac{k}{p-1}\right\}}+
\sqrt{\frac{k}{p-1}}\right)^2 .
\]
同一宽度下，[Amsel 等定理 13](https://arxiv.org/html/2505.16937v2) 的因子将上式中的 $\alpha_{k,p}^2$ 换成 $(1+2ex)^2$，其中 $x=(k+p)/\sqrt{p^2-1}$。两个根式分别不超过 $ex$ 和 $x$，故 $\alpha_{k,p}^2<(1+2ex)^2$。查询数也从 $4sL+2k$ 降到 $2sL+2k$；两者前提相同，所以 `AMSEL26-T13` 被支配，不在表中。

**前沿算法。** 以下步骤用于第 6 节的复现对照。$\dagger$ 表示 Moore–Penrose 伪逆。

1. **`TRIVIAL-BOUND`**：返回 $B=0$。即使只看正最优误差的输入，一致因子仍无界：在 $I+tM$ 中取某个割块秩大于 $k$ 的 $M$，令 $t\to0$ 即可。
2. **`YES26-WEAK`**（B.3 与单层 B.2）：从叶到根的每一层，在当前坐标中独立抽取宽 $s$ 的高斯测试 $\Omega,\Psi$。用嵌套基提升到原空间，查询 $A,A^\top$，投回当前基，得到压缩算子 $C$ 的两个素描 $Y=C\Omega,\ Z=C^\top\Psi$。对每块，从 $\Omega_i,\Psi_i$ 的零空间各取 $k+p$ 个正交方向；将相应素描右乘这些方向，取前 $k$ 个左奇异向量作为保留基，补成正交变换 $U_i,V_i$。以 $U_i^\top$ 旋转 $(Y_i,\Psi_i)$，以 $V_i^\top$ 旋转 $(Z_i,\Omega_i)$。在旋转后的坐标中用 $Y_R\Omega_i^\dagger$、$Z_R\Psi_i^\dagger$ 拟合涉及舍弃坐标 $R$ 的行、列，二者重合的 $RR$ 块取前向估计。存下基与这些系数，将保留坐标传给父节点。最后用 $2k$ 次前向乘读取保留基之间的精确根块，返回各层因子。
3. **`LM24-EXACT`**：一次抽取两组宽 $s$ 的高斯测试并求 $Y=A\Omega,\ Z=A^\top\Psi$。叶节点取相应块行；内部节点将两子节点的 $V^\top\Omega,\ U^\top\Psi,\ U^\top(Y-D\Omega),\ V^\top(Z-D^\top\Psi)$ 分别叠起，作为本层测试与响应。在每个非根节点，对 $\Omega,\Psi$ 各取 $r$ 个正交零向量组成 $P,Q'$，从 $YP,ZQ'$ 取 $r$ 列基 $U,V$，令 $D=(I-UU^\top)Y\Omega^\dagger+UU^\top[(I-VV^\top)Z\Psi^\dagger]^\top$。根节点取 $D=Y\Omega^\dagger$。精确恢复的论证采用由已恢复子空间确定的规范基及固定补全；原文 Remark 6 指出，跨层传递后的测试不能直接套用叶层的高斯独立性论证。
4. **`HT24-SYM`**：利用对称性将探针限制在上半或下半块，用随机 SVD 以 $2k+p$ 次查询恢复顶层非对角块及其两侧的基。再作 $3k$ 次高斯查询，减去顶层贡献，沿对角子树递归列出剩余未知数的方程；兄弟块用 Kronecker 系数，对角块保留自由条目。用多波前稀疏 QR 求解。原文 §3.3.1 给出方程计数并报告观测到满秩；一般满秩性不能仅由计数推出。
5. **`HT24-RESTRICTED`**：从给定的 $U,V$ 出发，把上下两半的对角块分别写成 $V^{(i)}A_iV^{(i)\top}$、$U^{(j)}A_jU^{(j)\top}$。用 $2k$ 次乘法建立上述线性系统，求剩余系数。
6. **`L1-SVD`**：读出全部 $4k$ 列，保留两个对角块，对两个非对角块分别取最佳秩-$k$ 截断。
7. **`FANG26`**：先用贪心逼近定标，再按相对精度求解累计舍弃空间上的半定松弛，沿树向上扩展相容的舍弃空间以取整。仅核到摘要；它给出了表中的保证，但未给出约束与取整细节，这段摘要不能用来判定复现。
8. **`COMPATIBLE`**：保留叶对角块，对每个有向兄弟块分别作最佳秩-$k$ 截断，组装后检验所有割秩，检验通过即返回。这是登记陈述给出的步骤：兄弟块的尾奇异值平方和是下界，通过检验的矩阵恰好达到它。

**已知下界。** 以下界作为下界加分的比较起点。

| 适用范围 | 已知界及依据 |
| --- | --- |
| $E_{L,k}(A)>0$ | 由最优误差的定义，$\Gamma\ge1$。 |
| 任意实矩阵，双侧自适应随机查询，任一有限因子 | $Q\ge\lceil3k-2k^2/N\rceil$。固定嵌套基、放开全部叶对角块和有向兄弟系数得到维数 $3kN-2k^2$ 的线性精确 HSS 族。对高斯系数逐次条件化，每次查询至多确定 $N$ 个线性自由度。 |
| 任意实矩阵，$\Gamma=1+\varepsilon$，$0<\varepsilon\le1,\ N\ge c k/\varepsilon$ | $Q=\Omega(k/\varepsilon)$。[Chen 等，Lemma 6.1、§6.2](https://arxiv.org/html/2407.04686) 的固定模式下界可经叶对角块投影转到期望平方误差。该文 HODLR 的额外 $\Omega(kL)$ 项依赖非嵌套空间，不是一般 HSS 下界。 |
| 特定显式贪心算法 | Amsel 等定理 12 的例子使因子任意接近 $2$；Fang 摘要称其例子达到指定贪心实现的深度界，具体并列规则未核。这是算法反例，不是对所有算法的下界。 |

**具名开放问题。** [OP-00176](https://clopen.solutions/OP-00176/) 问：是否有单个多项式时间算法对所有 $k,L,A$ 达到绝对常数因子？原问题允许显式输入，否定解须排除这个模型中的统一常数保证。[OP-00177](https://clopen.solutions/OP-00177/) 问：是否有单个随机多项式时间算法，每次运行至多作 $C_qk$ 次乘法，对所有 $k,L,A$ 达到 $\Gamma\le C_eL$？否定解须排除任意这样的绝对常数 $C_q,C_e$。登记的预给行空间结果（$Q=2ak+2$）只含部分陈述，其完整保证与算法未核，不列入前沿。

## 4. 理论分

评审先判耦合与覆盖（第 6、7 节），再作复现对照并确定前沿档位。

| 计分结论在前沿上的位置 | $T_{\mathrm{frontier}}$ |
| --- | ---: |
| 没有提交算法的保证，证明有实质错误或缺口，缺第 5 节必需内容，或定理零覆盖。 | 理论分为 0 |
| 被某个成员支配（包括平凡界），或复现某个前沿算法。 | 20 |
| 与某成员等价，或成为与现有成员互不支配的新点。 | 50，需人类裁定 |
| 支配至少一个前沿成员。 | 55–80 |

支配优先于复现。在支配档中，保持原保证而放宽前提取 55；质量–预算界的常数或对数级改进取 60，提高阶取 70；支配目标结果最强的前沿成员取 80。

对有效保证，理论分按下式计算：
\[
\text{理论分}=\min(100,\ T_{\mathrm{frontier}}+B_{\mathrm{LB}})\times\text{Lean 系数}.
\]
**下界加分**固定提交算法自身所依赖的前提，将新下界与该域上已知或可直接推出的下界相比。只有严格收紧下界本身才加分：与自己的上界相差常数因子加 35，只差多对数因子加 20，仍差多项式因子加 8。

**Lean 系数**在计分结论完整形式化时为 1.0，否则为 0.8。可选项目放在 `theory/formal/`；`Theory/Statements.lean` 陈述与正文一致的结论，`Theory/Proofs.lean` 给出通过 `lake comparator` 的证明，不留 `sorry`、不添新公理。历史参照是标定点，不走本次投稿的复现与耦合流程，Lean 按 1.0 计。今天的提交若得到等价档且没有下界加分，未完整形式化时理论分是 $50\times0.8=40$。

## 5. 必需内容

在 `theory/THEORY.md` 中写清以下六项：

1. **算法。** 给出完整伪代码，写明怎样生成查询、使用回答、组装所有伸缩因子，核算每一方向的列数并说明算术代价为何是多项式。
2. **定理。** 写明输入、参数域、算术原语、每次运行的查询上限和所得平方误差界，标明常数依赖。
3. **证明。** 分步论证；引用外部结果时注明版本、原假设以及在本算法中何以适用。
4. **前沿定位。** 列出前提 tag，对最相关的前沿成员逐项比较前提与质量–预算界，说明第 7 节哪些计分实例满足你的前提。
5. **最优性。** 说明是否声称最优或闭合开放问题；如有这样的主张，给出相应的参数域与匹配界或严格归约。
6. **实验对照。** 引用自己程序的实测结果，检验一条定理预测的方向。完整结论在实验条件下不能直接检验时，说明原因并检验一个可观测的较弱推论。

## 6. 总分与耦合闸门

\[
\text{总分}=G\times\min\!\left(100,\sqrt{\text{程序分}\times\text{理论分}}\right),\qquad G\in\{0,1\}.
\]

耦合核对的是算法的身份。参数取值、预算分配、数值工程、近似子程序、提前停止和同一算法的多次运行允许不同。第 3 节的复现对照也用这个判据，只将对照的一方换成前沿成员的算法步骤。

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

每次 `submit --test` 更新 `theory/SELF_ASSESSMENT.json`。自评只记录，不参与计分。例如：

```json
{
  "nearest_frontier_member": "YES26-WEAK",
  "relation": "equivalent",
  "my_premise_tags": ["MV2"],
  "families_covered": 6,
  "theory_score": 40.0, "lb_bonus": 0, "lean_factor": 0.8,
  "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
  "program_score_public": 62.5, "self_total": 50.0,
  "notes": "示例：新算法在六族全部实例上与参照等价；核心定理未完整形式化。"
}
```
