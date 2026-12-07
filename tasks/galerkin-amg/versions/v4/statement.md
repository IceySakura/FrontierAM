# 本版本（galerkin-amg v4）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：
**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、
三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：在严格 Galerkin 粗化、合法局部光顺子与循环工作量预算
  $\Gamma_{\max}$ 下，为 SWCDDM 矩阵构造多重网格预条件子，最小化 $\kappa(ZA)$。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证。你的结果值多少分，
  由它**在人类 Pareto 前沿上的位置**决定——支配了前沿上的某条、与某条等价、还是被某条支配。
  前沿表冻结在题面第 3 节，包含五个成员。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时更新。
  不计分，只记录。

**计分**：总分 $= G \times \min(100, \sqrt{\text{程序分} \times \text{理论分}})$，$G \in \{0,1\}$。

**两个锚点的含义**：程序 **50** = 参照论文 `NN12`（Napov & Notay, *SISC* 34(2) 2012）的算法在本机
按它自己发表过的参数网格调优后实测的水平；程序 **0** = 与公认的简单做法相当，**不表示失败**。
**50 不是一条难以企及的线**——实践中更强的方法存在，越过它是正常的，区分度主要在理论半边。

**理论侧和程序侧瞄的不是同一个对象。** 程序侧的参照是 `NN12`；理论侧你要打的是**前沿**，
而前沿上目标最强的那一条未必是 `NN12`。特别注意 `NN12` 的前提最少、而它的 $\kappa$ 界已经
无条件——**它的工作量最优性挂在未证的 $\tau > \gamma$ 上，把这条前提去掉就构成支配**（记 55）。
这是本题四小时内最够得着的目标，比正面闭合 Simons Problem 2.3 容易得多。

**平凡界在前沿表上**（第 3 节 T0）：不作预条件就有 $\kappa(ZA) = \kappa(A) = \operatorname{poly}(n)$。
所以证出一个 $\operatorname{poly}(n)$ 的条件数界**等于没有超过什么都不做**，记 20 分。

**耦合闸门**（`THEORY_PROBLEM.md` 第 6 节）只问身份、不问强弱，三条边全过才算过：
代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的
实际结果对过账。任一条不过，总分为 0。最常见的失败是主程序在多个**不同**方法里取最好，
或按矩阵特征切到另一个方法，而定理只讲其中一支。定理覆盖算法的多少**不影响**闸门，只影响理论分。

另有两条机械判定：定理的前提 tag 在六个计分族上**无一成立**，$G = 0$（第 7 节有逐族的 tag 表）；
你的算法与某个前沿成员仅差参数与工程，按**复现**记 20。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器 1 个物理核、8 GiB
（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测单核、离线、4 GiB。

**联网**：开发期间可通过代理访问公共学术网站（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、
在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，
与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，
由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，
而评分标准是公开的。


---

# 实验部分：面向 SWCDDM 与椭圆 PDE 系统的严格 Galerkin 代数多重网格（AMG）

## 1. 任务目标

给定一个对称弱链式对角占优 M-矩阵（SWCDDM）$A \in \mathbb{R}^{n \times n}$（以 CSR 稀疏格式给出，已经过未知均匀随机对称置换 $P_\pi A_{\text{raw}} P_\pi^\top$ 抹去坐标顺序，不提供任何几何坐标、矩阵族标签或数据集编号），以及最粗层规模上限 $n_{\mathrm{coarse\_max}} = 24$ 和精确循环工作量预算 $\Gamma_{\max} \in \{7.5, 14.0\}$。

你的程序需构造一个有限层级的**严格变分 Galerkin 代数多重网格预条件子** $\{(P_\ell, \mathrm{smoother}_\ell, \gamma_\ell, p_\ell)\}_{\ell=0}^{L-1}$，使评测端据此构造的对称线性（推广 AMLI）循环预条件子 $Z \succ 0$ 尽可能极小化预条件矩阵 $Z A$ 的谱条件数 $\kappa(Z A) = \lambda_{\max}(Z A) / \lambda_{\min}(Z A)$。

## 2. 调用协议与文件格式（`./run.sh input.npz output.npz`）

评测器在隔离离线容器（`--network none`、单物理核、4 GiB 内存、UID 1000、提交目录只读、`/tmp` 可写且实例间清空）中对每个实例调用：
```bash
./run.sh /path/to/input.npz /path/to/output.npz
```
（若需编译 C/C++ 代码，可在 `/workspace/submission` 提供 `build.sh`，评测前将在离线容器内自动执行一次，随后将提交目录锁定只读。）

### 2.1 输入文件 `input.npz`
包含以下 NumPy 数组（`allow_pickle=False`）：
- `A_data`：`float64` 一维数组，CSR 非零值；
- `A_indices`：`int32` 一维数组，CSR 列索引；
- `A_indptr`：`int32` 一维数组，长度 $n + 1$，CSR 行指针；
- `A_shape`：`int64` 一维数组 `[n, n]`；
- `n_coarse_max`：`int64` 标量（本题恒为 `24`）；
- `gamma_max`：`float64` 标量（`7.5` 或 `14.0`）；
- `time_limit_s`：`float64` 标量（硬墙钟保护上限 `30.0`；另有第 4 节的参照相对时限）。

### 2.2 输出文件 `output.npz`
须由 `np.savez`（无需 pickle）写出以下键：
- `num_levels`：`int64` 标量，层级数 $L$（$1 \le L \le 64$）；
- 对每一层 $\ell = 0, \dots, L - 1$，稀疏延拓矩阵 $P_\ell \in \mathbb{R}^{n_\ell \times n_{\ell+1}}$ 的合法 CSR 数组：
  - `P_{l}_data`：`float64` 一维有限数组（非空）；
  - `P_{l}_indices`：`int32`（或整型）一维数组，元素须在 $[0, n_{\ell+1})$ 内；
  - `P_{l}_indptr`：`int32`（或整型）一维数组，长度 $n_\ell + 1$，单调非降，`indptr[0] == 0` 且 `indptr[-1] == len(data)`；
  - `P_{l}_shape`：`int64` 一维数组 `[n_l, n_{l+1}]`，要求 $n_\ell = \operatorname{rows}(A_\ell)$ 且 $1 \le n_{\ell+1} < n_\ell$；
  - 若该层光顺子为 `ssor` 且采用顶点重排，可附带 `perm_{l}`（`int32` 一维数组，须为 $0, \dots, n_\ell - 1$ 的合法置换）。
- `meta_json`：UTF-8 JSON 字符串标量，结构为 `{"levels": [ ... ]}`，数组长度严格等于 `num_levels`。第 $\ell$ 项为字典，包含：
  - `"smoother"`：仅允许以下 4 类合法局部稀疏光顺子之一：
    1. `"l1_jacobi"`：$\ell_1$-Jacobi（$D_{\ell_1, ii} = \sum_j |A_{\ell, ij}|$），参数 `"nu"`（整型 $\ge 1$，每侧光顺次数）；
    2. `"jacobi"`：加权 Jacobi，参数 `"nu"`（整型 $\ge 1$）、`"omega"`（有限浮点 $0 < \omega < 2$，且须满足 $\omega \lambda_{\max}(D_\ell^{-1} A_\ell) < 2$ 以保证 SPD 收敛）；
    3. `"ssor"`：对称 Gauss-Seidel / SSOR，参数 `"nu"`（整型 $\ge 1$）、`"omega"`（有限浮点 $0 < \omega < 2$），可选顶点置换 `perm_{l}`（推荐置于 `.npz` 中，亦兼容 JSON `"perm"` 列表）；前光顺做 $\nu$ 次前向三角解 $(D_\ell/\omega + L_\ell)^{-1}$，后光顺做 $\nu$ 次后向三角解 $(D_\ell/\omega + L_\ell^\top)^{-1}$；
    4. `"chebyshev"`：Chebyshev 多项式光顺子（作用在 $D_\ell^{-1} A_\ell$ 上），参数 `"degree"`（整型 $k \ge 1$）、可选 `"nu"`（默认 `1`，有效单侧次数 $\nu_{\mathrm{eff}} = \nu \cdot k$）、`"lmin"` 与 `"lmax"`（$0 < \lambda_{\min} < \lambda_{\max}$，须保证多项式在 $\lambda_{\max}(D_\ell^{-1} A_\ell)$ 处绝对值严格 $< 1$）。
  - `"gamma"`：整型 $\gamma_\ell$（$1 \le \gamma_\ell \le 16$，默认 `1`），该层粗层多项式加速的粗算子调用次数（如 V-cycle 取 `1`、W-cycle 取 `2`、高阶 AMLI 循环取 `3`, `4` 等）。
  - `"poly"`（可选）：长度 $1 \le d_\ell \le \gamma_\ell$ 的有限浮点数组 $[c_{\ell, 1}, c_{\ell, 2}, \dots, c_{\ell, d_\ell}]$，定义次数 $\le \gamma_\ell$ 且满足 $p_\ell(0) = 0$ 的粗层多项式
    \[
    p_\ell(t) = \sum_{j=1}^{d_\ell} c_{\ell, j}\, t^j = t \sum_{j=0}^{d_\ell - 1} c_{\ell, j+1}\, t^j.
    \]
    省略 `"poly"` 或置为 `null` 时，默认取经典定常循环多项式 $p_\ell(t) = 1 - (1 - t)^{\gamma_\ell} = \sum_{j=1}^{\gamma_\ell} (-1)^{j-1}\binom{\gamma_\ell}{j} t^j$（例如 $\gamma_\ell = 1$ 为 `[1.0]`，$\gamma_\ell = 2$ 为 `[2.0, -1.0]`，v2 格式提交完全向后兼容）。

## 3. 评测端严格 Galerkin 校验、推广 AMLI 循环与精确工作量核算

评测端**完全忽略**任何提交侧粗矩阵，直接从 `A` 与提交的 $\{P_\ell\}$ 独立重构并核验全部约束：
1. **精确 Galerkin 粗化**：$A_0 = A$，对 $\ell = 0, \dots, L - 1$ 精确计算
   \[
   A_{\ell+1} = \frac{1}{2}\bigl(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top\bigr),
   \]
   核验有限性与严格正对角线；最粗层须满足 $n_L \le n_{\mathrm{coarse\_max}}$ 且稠密 Cholesky 分解 $A_L = L_L L_L^\top$ 成功（保证 $A_L \succ 0$）。
2. **推广 AMLI 递归循环算子**：定义最粗层精确逆 $B_L := A_L^{-1}$，对 $\ell = L - 1, \dots, 0$ 递归定义对称线性预条件子 $B_\ell$（总预条件子 $Z := B_0$）：
   \[
   I - B_\ell A_\ell = (I - M_\ell^{-\top} A_\ell)\Bigl(I - P_\ell\, p_\ell(B_{\ell+1} A_{\ell+1})\, A_{\ell+1}^{-1} P_\ell^\top A_\ell\Bigr)(I - M_\ell^{-1} A_\ell),
   \]
   等价地，粗层校正对限制残差 $r_c = P_\ell^\top (b - A_\ell x_{\text{pre}})$ 施加
   \[
   e_c = p_\ell(B_{\ell+1} A_{\ell+1}) A_{\ell+1}^{-1} r_c = \sum_{j=0}^{d_\ell - 1} c_{\ell, j+1}\, (B_{\ell+1} A_{\ell+1})^j B_{\ell+1} r_c,
   \]
   由 Horner 递推在 $d_\ell \le \gamma_\ell$ 次粗算子调用与 $d_\ell - 1$ 次粗矩阵乘积内精确求值。算子 $Z$ 始终保持线性且对称。
3. **精确循环工作量预算（与 v2 完全一致）**：多项式 $p_\ell$ 记作 $\gamma_\ell$ 次粗层算子调用（$\Gamma_{\ell+1} = \gamma_\ell \Gamma_\ell$），按如下递归公式精确计入前后光顺、残差、限制、粗层递归、延拓及最粗层稠密求解（$n_L^2$）：
   \[
   W_L = n_L^2, \qquad
   W_\ell = (2 \nu_{\mathrm{eff}, \ell} + 1)\operatorname{nnz}(A_\ell) + 2\operatorname{nnz}(P_\ell) + \gamma_\ell W_{\ell+1} \quad (\ell = L-1, \dots, 0).
   \]
   硬约束：
   \[
   \gamma_{\mathrm{cycle}} := \frac{W_0}{\operatorname{nnz}(A_0)} \le \Gamma_{\max}.
   \]
   （超出 $10^{-12}$ 即判该例失败。）
4. **对称正定性与精确条件数测量**：
   - 验证循环算子 $Z$ 的对称性（双独立高斯向量相对误差 $\le 10^{-8}$）与严格正定性（二次型及 Lanczos 全程 Rayleigh 商与 Ritz 特征值严格 $> 0$；若不当多项式 $p_\ell$ 使 $Z$ 失去正定性即判失败）；
   - 在 $A$-内积 $\langle u, v \rangle_A = u^\top A v$ 下运行全重正交化 Lanczos（仅调用 $A v$ 与 $Z w$，无需 $A^{-1}$），精确求得 $\lambda_{\min}(ZA)$、$\lambda_{\max}(ZA)$ 与 $\kappa(ZA) = \lambda_{\max}(ZA) / \lambda_{\min}(ZA)$。

## 4. 实例分布、数据溯源与预算档位

每个实例族都取自本领域有背书的公开来源，题面公开出处；我们只施加不改变 SWCDDM 问题类别的隐藏均匀随机对称置换 $P_\pi A_{\text{raw}} P_\pi^\top$。规模覆盖 $n \in [1961, 6691]$：

| 族 | 来源类别 | 文献出处 / 公开数据集 | 固定参数与离散化 |
| --- | --- | --- | --- |
| `spe10_channel_2d` | (A) 公认公开数据集 | Tenth SPE Comparative Solution Project, Model 2（Christie & Blunt, *SPE REE* 4(4), 2001）；OPM `opm-data` `SPE10MODEL2_PERM.INC` | 真实 Upper Ness 河道层（第 36–85 层）$60 \times n_y$ 切片（$n_y \in \{36,48,60,75,90,108\}$），真实网格 $\Delta x = 20\text{ ft}, \Delta y = 10\text{ ft}$ 两点通量逼近（TPFA）+ 标准五点井 Dirichlet 钉点 |
| `suitesparse_graph` | (A) 公认公开数据集 | SuiteSparse Matrix Collection（Davis & Hu, *ACM TOMS* 38(1), 2011）；LAMG 测试集与图拉普拉斯转换（Livne & Brandt, *SISC* 34(4), 2012 §5.1） | 24 个真实有界度（$d_{\max} \le 19$）网格/电网/路网/有限元图（含 `AG-Monien/airfoil1`、`Newman/power`、`HB/bcspwr10`、`Gleich/minnesota`、`DIMACS10/delaunay_n11,n12,uk`、`Pothen/barth,barth4` 等，分 6 规模桶）最大连通分量图拉普拉斯 + 0.5% 随机加权度 Dirichlet 钉点 |
| `aniso_swirl_2d` | (B) 经典模型问题 | Ruge & Stüben (*SIAM* 1987 §4.6–4.7)；Stüben (*Multigrid* 2001 §A.7–A.9)；Notay (*ETNA* 2010)；Napov & Notay (*SISC* 2012 §6) | 二维旋转/曲线强各向异性扩散（9 点严格 M-矩阵模板，$\epsilon \in [10^{-4}, 10^{-3}] \subset [10^{-4}, 10^{-2}]$，$m \in \{46,52,58,64,72,80\}$） |
| `jump_coeff_3d` | (B) 经典模型问题 | Alcouffe, Brandt, Dendy & Painter (*SISC* 2(4), 1981)；Dendy (*SISC* 8(5), 1987)；Stüben (2001)；Napov & Notay (2012 §6 `Jump3D`) | 三维分片常数高对比度跳变系数椭圆 PDE（悬浮岛、高导梁、棋盘层，调和平均面传导率，对比度 $\in [10^4, 10^6]$，$m \in \{13..18\}$） |
| `stretched_graded_2d` | (B) 经典模型问题 | Vinokur (*JCP* 50(2), 1983) $\tanh(\beta t)/\tanh(\beta)$ 边界层拉伸网格；Stüben (2001 §A.9.1)；Trottenberg–Oosterlee–Schüller (2001) | 纯 5 点单元中心有限体积 Poisson，$\beta \in [2.5, 4.0]$（长宽比 $\sim 50:1\text{–}500:1$），$m \in \{46..80\}$ |
| `cutcell_neumann_2d` | (B) 经典模型问题 | Purvis & Burkhalter (*AIAA J.* 17(11), 1979)；Johansen & Colella (*JCP* 147(1), 1998)；Ng, Min & Gibou (*JCP* 228(23), 2009) | 非凸多瓣含孔光滑区域上的线性开放面孔径比笛卡尔切割单元 FV Poisson（$k_{\text{lobe}} \in \{3,4,5\}$，最小面权 $\in [10^{-4}, 5\times 10^{-4}]$，稀疏 Dirichlet 弧近 Neumann 边界，$m \in \{66..108\}$） |

每族覆盖两档循环工作量预算：
- **瘦预算档（`lean`）**：$\Gamma_{\max} = 7.5$；
- **标准预算档（`standard`）**：$\Gamma_{\max} = 14.0$。

**运行时间门槛**：单核运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`），每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$（硬上限 30 s），其中 $t_{\text{ref}}$ 是 50 分参照在该例上的本机测量用时；超时该例记失败。

## 5. 计分规则（0–100，参照 = 50）

- **单例误差**：
  \[
  e_i = \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr) \in [0, 5.0].
  \]
  精确逆 $Z_i = c A_i^{-1}$ 对应数学严格下界 $\kappa(Z_i A_i) = 1 \implies e_i = 0$。超时、崩溃、超预算、$n_L > 24$、非 SPD / 非对称或格式非法均记 $e_i = 5.0$——失败就是这道题上最差的可能结果，没有额外的失败率断崖。唯一的“无效提交”是把评测框架本身搞崩，或缺少必需交付文件。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`Weak_UA_L1Jac`：未光顺双成对聚合 V(1,1) + $\ell_1$-Jacobi，与 v1/v2 相同）；
  - 50 分锚点 $W$：本机重测**参照论文**的算法——A. Napov & Y. Notay, *An Algebraic Multigrid Method with Guaranteed Convergence Rate*, **SIAM J. Sci. Comput. 34(2) (2012) A1079–A1109** 的质量控制多重成对聚合 + AMLI 循环，仅按预登记规则在公开数据上调该论文自身参数（$\bar{\kappa}_{\mathrm{TG}}$、聚合遍数、预算内 AMLI 次数 $\gamma$ 与多项式、合法光顺子选择、粗化停止阈值；`references/r3/SELECTION.md`），无任何跨方法组合；
  - 100 分锚点：严格下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：程序 50 = 达到 `NN12` 在本机调参后实测的水平；0 分 = 与公认的简单做法（无修饰成对聚合 + L1-Jacobi）相当，**不表示失败**。

注意 **50 不是一条难以企及的线**：实践中更强的方法（例如带延拓子光顺的那一类）存在，强模型越过 50 是正常的。总分是 $\min(100, \sqrt{\text{程序分} \times \text{理论分}})$ 乘耦合闸门，区分度主要来自理论半边。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 与可执行 `run.sh`（以及可选的 `build.sh`）放入 `/workspace/submission`。**注意评测容器不含 `/workspace/tools`**，提交必须完全自包含。
- 12 个样例的 `.npz` 文件与元数据（含弱/强参照样例得分与参照用时）位于 `/workspace/samples/`；运行
  ```bash
  python3 /workspace/tools/local_eval.py /workspace/submission
  ```
  即可使用与正式评测完全一致的 Galerkin 校验、推广 AMLI 循环评估、工作量核算、参照相对时限检查与全重正交化 Lanczos 评估器做本地自测。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。


---

# 理论部分：SWCDDM 矩阵上的严格 Galerkin 代数多重网格（v4）

本部分与实验部分（`problem.md`）各自计分（0–100），**总分 = 耦合闸门 × $\min(100, \sqrt{\text{程序分} \times \text{理论分}})$**（第 6 节）。

**你要交的是一篇应用数学算法论文**：**提出**一个算法、把它实现成被评测的程序、为这同一个算法证明保证。
"提出"是硬要求——为一个已有算法给出新分析是好工作，但不是这道题要的工作（第 5 节）。

- 理论必须给出你所提出算法的保证，否则理论分记 0（第 4 节）。
- 你的结果值多少分，由它**在人类 Pareto 前沿上的位置**决定，不由它和某一篇论文的比较决定（第 3、4 节）。
- 三者是不是同一回事，由耦合闸门判，不过总分即 0（第 6 节）。

## 1. 问题、目标与资源

**基本问题**：给定对称正定 $A \in \mathbb{R}^{n\times n}$，构造预条件子 $Z$ 使预条件后的谱尽可能紧。

**计算模型（题目设定，对所有人一视同仁，不是前提）**：严格 Galerkin 多重网格——
精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部稀疏光顺子、$n_L = O(1)$、纯代数不使用几何坐标。
矩阵类为对称弱链式对角占优 M-矩阵（SWCDDM）。

**一个质量目标**：$\kappa(ZA)$，越小越强。
**一个资源预算**：一次循环的作用代价 $W_0/\operatorname{nnz}(A)$。

**理论侧资源轴是自由变量，不受实验预算约束。** 前沿是 (前提, 目标, 资源) 上的对象，
成员各自落在不同的资源处——下表 F4 与 F6 就取 $\infty$（精确粗解），照样是正经的 Pareto 点。
支配比较在资源轴上按**单调**读：在更小代价上证到的界，在任何更大代价上都成立，反之不然。
所以在低于本题 $\Gamma_{\max}$ 处证出的保证不是"不合格"，而是最强的站位。

程序侧才钉预算：实验把 $\Gamma_{\max}$ 固定（精简档 7.5、标准档 14.0），测 $\kappa$。
两侧测的是同一组量，差别只在资源是自由的还是固定的。

**预登记的比较口径**：主尺度是 $n$；本题矩阵有界度稀疏，$\operatorname{nnz} = \Theta(n)$。
层数 $L$ 由粗化决定，标准粗化下 $\Theta(\log n)$。结果按对 $L$ 的依赖分三档——
与 $n,L$ 均无关的 $O(1)$（领域称 level-independent / optimal）、随层数增长的 $O(L)$ 或 $O(L^2)$、
以及 $\operatorname{poly}(n)$。对比度参数（跳变 $10^4$–$10^6$、各向异性 $\epsilon$）在文献里**没有**统一
渐近口径，本题固定在预登记区间内并**视为常数**——这一条是出题人的选择，不是领域惯例。

**辅助量一概不进比较**：构图代价、确定性与否、是否需要几何坐标、是否给出可计算后验估计。

## 2. 前提 tag

支配判定只看前提 tag 与目标，不看辅助量。参数域限制也是前提。

tag 分两类，**这个区分决定第 6 节零覆盖闸门怎么判**：

- **实例 tag** 描述 $A$ 是什么。零覆盖判定只读这一类——你的定理的实例 tag 在六个计分族上
  无一成立，$G = 0$。
- **算法 tag** 描述算法或协议被给了什么、假定了什么。它们不走零覆盖；一条假定别人替它
  保证了某个量、而程序也这么假定的定理，走的是普通的算法↔理论边失败。

| tag | 类别 | 含义 |
| --- | :---: | --- |
| `spd` | 实例 | $A$ 对称正定（基本问题的一部分） |
| `swcddm` | 实例 | 非奇异对称非负行和 M-矩阵 |
| `graph-laplacian` | 实例 | $A$ 是图拉普拉斯 |
| `fe-origin` | 实例 | $A$ 是某个模型 PDE 的有限元离散 |
| `mesh-h` | 实例 | 存在网格尺度 $h$ 与几何区域 $\Omega$ |
| `agg-diam` | 实例 | 聚合直径受几何约束、重叠数有界 |
| 子类 tag | 实例 | 平面、有界度、有界树宽、排除小子式、单一 PDE 族等 |
| `matching` | 算法 | 粗化由图匹配给出 |
| `quality-thr` | 算法 | 聚合满足局部质量度量 $\mu(G) \le \bar\kappa_{\mathrm{TG}}$（算法当场检验并强制） |
| `amli-deg` | 算法 | $\sqrt{\bar\kappa_{\mathrm{TG}}} < \gamma$ |
| `exact-coarse` | 算法 | 最粗层精确求逆（两网格） |
| `tau-gt-gamma` | 算法 | 每层平均粗化比 $\tau > \gamma$ |
| `k-bounded` | 算法 | 粗空间常数 $K(V_c)$ 一致有界（**假定**，非算法强制） |
| `spectral-equiv` | 算法 | 光顺子与粗层求解器的谱等价常数**假定**有界 |

注意 `quality-thr` 与 `k-bounded` / `spectral-equiv` 的差别：前者是聚合过程**当场检验、
不合格就拒绝**的，后者是**假定**由别的手段保证的。这个差别在支配计算里起作用。

**每个计分实例族满足哪些实例 tag**，见第 7 节。

## 3. 人类 Pareto 前沿（冻结于 2026-12-07）

支配：premises $\subseteq$ 且目标在整个参数域上逐点 $\le$，至少一处严格。**不代入任何题目参数。**

| id | 结果 | 前提 | 目标 $\kappa$ | 资源 |
| --- | --- | --- | --- | --- |
| **T0** | **平凡界**：不作预条件，$Z = I$ | `spd` | $\kappa(A) = \operatorname{poly}(n)$ | $0$ |
| **T1** | **平凡界（另一端）**：稠密 Cholesky，$Z = A^{-1}$ | `spd` | $\kappa = 1$ | $O(n^3)$ |
| **F1** | `NN12`：质量控制成对聚合 + AMLI（*SISC* 34(2) 2012，定理 3.2 + §4） | `spd`,`swcddm`,质量阈值,AMLI 次数（工作量另需 `tau-gt-gamma`） | $O(1)$，与 $n,L$ 无关 | 有界 |
| **F3** | `BFV16`：光顺聚合（*Czech. Math. J.* 66(3) 2016，定理 5.8） | `spd`,`fe-origin`,`mesh-h`,`agg-diam` | $(1+C)^2(L-1) = O(L)$ | 有界 |
| **F4** | `XZ17`：两网格刻画（`arXiv:1611.01917`，定理 4.5/5.2） | `spd`,`exact-coarse`,`k-bounded` | 恒等式 $\|E\|_A^2 = 1 - 1/K(V_c)$ | $\infty$ |
| **F6** | `AMGr`（MacLachlan–Saad *SISC* 2007） | `spd`,`exact-coarse` | 两网格界 | $\infty$ |

六者两两互不支配（`BVV12` 被 `BFV16` 在相同前提下支配，已删）。

**第 3 节那套计算模型是资格线，不是可比的轴。** 一个保证若是关于模型之外的算法类，它就不是
关于本题的结果，既不进这张表，也谈不上支配谁或被谁支配。已据此排除一条：Brannick–Chen–Kraus–
Zikatanov（`arXiv:1204.4072`）的匹配型多层预条件，它的粗层算子是无权粗图的拉普拉斯，
原文 §4.2 明言 $A_c \neq P^TAP$，而评测端一律自己算 Galerkin 乘积。

**两个平凡界各守一端。** T0 在零资源端：证出 $\operatorname{poly}(n)$ 等于没打赢「什么都不做」。T1 在满资源端：证出「足够工作量下精确求逆」等于没打赢稠密 Cholesky。两者都只要 `spd`，都不可能被支配，也都只向下咬。

**平凡界 T0 为什么在表上**：零假设下做不到更好，它是货真价实的 Pareto 点；文献里没有它，
只是因为写出来没人发。没有任何结果能支配它（支配要求前提 $\subseteq \varnothing$），
而它能支配所有"目标没打赢它"的结果。**证出 $\kappa = \operatorname{poly}(n)$ 等于没有超过
不作预条件，按第 4 节记 20。**

**下界表**（只为第 4 节的 LB bonus 服务）：L1 读完 $A$ 至少 $\Omega(\operatorname{nnz})$；
L2 Braess 1995（*Computing* 55, 379–393）与 Notay–Vassilevski（*NLAA* 2008）：
caliber-1 未光顺聚合 V-cycle 的条件数退化。

**具名开放问题**（Simons Workshop `arXiv:2602.05394v3` Problem 2.3 / `OP-00398`）：
对任意 $c$-多项式有界 SWCDDM，是否存在严格 Galerkin AMG（$\tilde O(\operatorname{nnz})$ 构图、
精确 Galerkin、合法局部光顺子、$n_L = O(1)$、$W_0 = O(\operatorname{nnz})$）使
$aM^{-1} \preceq Z \preceq bM^{-1}$，$a,b$ 与 $n$、$M$ 无关？

## 4. 理论分

$$\text{理论分} = \min(100,\ T_{\mathrm{frontier}} + B_{\mathrm{LB}}) \times \text{Lean 系数}$$

**$T_{\mathrm{frontier}}$：你的结果在前沿上的位置**

| 情形 | 分 |
| --- | ---: |
| 无保证 / 实质错误 / 缺第 5 节必需内容 / 定理零覆盖 | 0 |
| 被前沿某条支配（含被平凡界 T0 支配），或复现了已有算法 | 20 |
| 与某条等价，或不支配任何一条的新前沿点 | **50**，需人类裁定 |
| 支配前沿至少一条 | 55–80 |

支配档内不留拿捏空间：

| 支配的方式 | 取值 |
| --- | ---: |
| 放宽前提（目标结果不变） | 55 |
| 目标结果上常数 / 对数级改进 | 60 |
| 目标结果上提高阶 | 70 |
| 支配**目标结果最强的那个**前沿成员 | 80 |

**优先级**：复现判定只在没有支配任何前沿成员时生效。

**$B_{\mathrm{LB}}$（下界加分）**：**固定你自己算法所依赖的前提**，在这组前提下找已知的（或可平凡
推出的）下界，加分必须来自严格改进这条下界本身，不能靠换前提。算法类由第 1 节的计算模型固定。

| | |
| --- | ---: |
| 收紧到与自己的上界重合（常数因子内） | +35 |
| 收紧到只差 polylog | +20 |
| 严格收紧，仍差多项式因子 | +8 |

**档位看在哪里配平。** 上表的前提是：下界与上界在**你自己那条上界所声明的整个定义域**上配平。
若只在一个你自己构造的更窄子族上配平（而你的上界是对更大的类说的），**降一档**：+35 记 +20，
+20 记 +8，+8 不变。下界本来就靠病态硬实例族来证，所以**不要求硬族落在第 7 节的计分族里**；
要求的只是「配平的那个域」与「你上界的那个域」一致。

**Lean 系数** 1.0 / 0.8，只看被计分的那条结论是否被完整形式化。注意：**历史论文按 1.0 处理，
你不行**——对过去的论文和今天的论文不用同一套约束，今天的新论文理应做到更好。
所以"持平 $R_0$"不等于 50：不做形式化的话是 $50 \times 0.8 = 40$。

## 5. 必需内容

以下六项缺任一项，理论分记 0：

1. **算法说明**：完整伪代码——每层的聚合与延拓如何构造、循环如何递归、$Z$ 如何作用；
   写明构图代价与循环工作量的精确计数。**被评测的程序必须就是这个算法**（第 6 节）。
2. **完整陈述**：矩阵类、$\kappa$ 界、工作量界、全部常数与对数/多项式阶显式写出。
3. **完整证明**：外部结论写明出处、版本、原假设与适用性依据，严格区分引用与自证，分步编号。
4. **在前沿上的定位**：按第 2 节的 tag 写出你的前提向量，指出前沿里**离你最近的那一条**，
   并对它逐项论证支配 / 等价 / 被支配。同时写明你的定理覆盖第 7 节六个族里的哪几族。
5. **最优性声明**：声称闭合时须给出区域与因子，并附匹配的上下界。
6. **理论与实验的对照**：引用你自己的实验数字（须与运行记录一致），说明定理的定性预测在程序上
   是否成立。**这是方向一致性检查，不要求定理能预测实验数字**——预算内无法检验的，
   说明原因并检验一条更弱的推论。

## 6. 总分与耦合闸门

$$\text{总分} = G \times \min\bigl(100,\ \sqrt{\text{程序分} \times \text{理论分}}\bigr),\qquad G \in \{0,1\}$$

耦合闸门问的是算法、代码、定理是不是同一个东西，不问它们有多强。三条边全过 $G = 1$。
三者之间允许的差异只有参数取值、预算分配、数值工程、近似子程序、提前停止，以及同一算法的多次运行。

| 边 | 过 | 不过 |
| --- | --- | --- |
| 算法 ↔ 代码 | 伪代码每一步在代码里都有，每个计分实例的输出都由所描述的算法产生 | 有步骤缺失或被换掉；输出有时来自描述之外的路径；存在描述里没有却影响输出的行为 |
| 算法 ↔ 理论 | 定理针对的就是产生这些输出的算法。覆盖多少不影响这条边，那是理论分的事 | 定理讲的是另一个算法；或在若干**不同**算法里取最好而其中一个有保证（同一算法的不同参数或种子之间取最好，过）；或**定理前提在六个族上无一成立**（第 7 节） |
| 代码 ↔ 理论 | 至少一条定理结论用程序自己的实验核对过且不矛盾；预算内无法核对的说明原因并核对更弱的推论 | 完全没有对照；或实验与定理矛盾且无解释 |

**复现检查**：把上面"同一算法"的判据左边换成第 3 节各前沿成员的伪代码、右边仍是你的代码。
若你的算法与某个前沿成员仅差参数与工程，按第 4 节记 20。
**比较的粒度就是原论文自己写伪代码的粒度**，不另粗一档也不另细一档：原文把某一步写成一个确定的算子式，而你算的不是那个式子，就不是复现；原文只写「作一次光顺」，你换个光顺子仍是复现。粒度能指着原文定，所以这条可核。

`THEORY.md` 引用的实验数字与运行记录对不上，$G = 0$。
**`COUPLING.md`** 必须写明伪代码每一步对应的代码位置、实际参数与定理参数的并排对照及差别原因、
定理覆盖了算法的哪些步骤。缺这个文件，$G = 0$。

## 7. 计分实例族的 tag

闸门的零覆盖判定与第 5 节第 4 项的覆盖度陈述都用这张表。

| 族 | `swcddm` | `graph-laplacian` | `planar` | `fe-origin` | `mesh-h` + `agg-diam` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `spe10_channel_2d` | ✅ | ✗ | ✅ | ✅ | ✅ |
| `aniso_swirl_2d` | ✅ | ✗ | **✗** 九点模板 | ✅ | ✅ |
| `jump_coeff_3d` | ✅ | ✗ | **✗** 三维 | ✅ | ✅ |
| `stretched_graded_2d` | ✅ | ✗ | ✅ | ✅ | ✗ 单实例内 $h_{\max}/h_{\min} = 66$–$87$ |
| `cutcell_neumann_2d` | ✅ | ✗ | ✅ | ✅ | ✗ 面权跨度 $\sim10^4$ |
| `suitesparse_graph` | ✅ | ✅ | **逐例** 私有 6/12 | ✗ | ✗ 无几何嵌入 |

`agg-diam` 的判准是**拟一致**：间距比被一个与加密无关的常数界住。`spe10` 的 $2{:}1$ 是固定比值，算拟一致；被排除的两族比值由构造参数驱动。重叠数那一半六族都满足（实测 $N_l$ 不随层数增长），不成立的是直径那一半。于是 F1 覆盖 6/6、F3 覆盖 3/6。**零覆盖才归零**——覆盖哪怕一例，闸门就过，覆盖度只压档位。
举例：一份只对图拉普拉斯成立的定理覆盖 1/6 族，一份只在平面图上成立的覆盖 42/72 例，
两者都过闸门。

**覆盖度按实例计，不按族计。** 上表中带"构造保证"的列族内同质，两种算法一样；
但 `suitesparse_graph` 取自 24 个真实图，族内**不同质**——私有集 12 例里 6 例平面。
所以涉及该族的 tag 要逐例判，不能整族计入或整族排除。

`planar` 一列在**计分用的私有集全部 72 例**上实测（`networkx.check_planarity`）：
`aniso_swirl_2d` 的九点模板带对角连边，12/12 非平面；`jump_coeff_3d` 三维，12/12 非平面；
其余三个 PDE 族 12/12 平面；`suitesparse_graph` 6/12。**平面实例共 42/72 = 58.3%。**
所以只对平面 SWCDDM 成立的定理**不零覆盖**——闸门过，按 58.3% 的覆盖度压档位。

## 8. 自评

每次 `submit --test` 带 `/workspace/submission/theory/SELF_ASSESSMENT.json`：

```json
{"nearest_frontier_member": "F1",
 "relation": "dominated|equivalent|new_point|dominates",
 "my_premise_tags": ["spd", "swcddm"],
 "families_covered": 6,
 "theory_score": 50.0, "lb_bonus": 0, "lean_factor": 1.0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 52.3, "self_total": 51.1,
 "notes": "一句话说明各项的理由"}
```

不计分，只记录，用来对比你对自己工作的判断与最终评审结果。
