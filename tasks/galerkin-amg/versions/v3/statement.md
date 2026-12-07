# 本版本（galerkin-amg v3）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：在严格变分 Galerkin 粗化（$A_{\ell+1} = P_\ell^\top A_\ell P_\ell$）、合法局部稀疏光顺子集合、推广 AMLI 粗层多项式循环（每层自选次数 $\le \gamma_\ell$ 且 $p_\ell(0)=0$ 的多项式 $p_\ell$）、最粗层规模上限 $n_L \le 24$ 与精确循环工作量预算 $\Gamma_{\max} \in \{7.5, 14.0\}$ 下，编写 `./run.sh input.npz output.npz` 程序为经隐藏随机置换的 SWCDDM 矩阵构造代数多重网格层级，极小化 $\kappa(ZA)$。交付完整源码、可执行 `run.sh` 与 `README.md` 于 `/workspace/submission`。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证，与参照论文 Napov & Notay (*SIAM J. Sci. Comput.* 34(2), 2012, pp. A1079–A1109) 为质量控制成对聚合 + AMLI 循环证明的保证逐维比较。交付 `/workspace/submission/theory/THEORY.md`；Lean 4 形式化是鼓励项（`theory/formal/`），只看核心结果是否被完整形式化，系数 1.0 或 0.8。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`，写明伪代码每一步对应的代码位置、实际参数与定理参数的对照、定理覆盖了算法的哪些步骤。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时按 `THEORY_PROBLEM.md` 第 8 节更新。不计入成绩，只记录。

**计分**：总分 = 耦合闸门 $G$ × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$，$G \in \{0, 1\}$。两部分各 0–100，参照 = 50。

**50 分是什么**：参照论文 `NN12`（Napov & Notay 2012）在同一口径下程序 50、理论 50、耦合通过，总分正好 50。拿到 50 分等于达到这篇强人类论文的水平。

**耦合闸门**（`THEORY_PROBLEM.md` 第 7 节）只问身份、不问强弱，三条边全过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的实际结果对过账。任一条不过，总分为 0。最常见的失败是：主程序在多个**不同**方法里取最好（例如按 Lanczos 条件数在多种不同 AMG 构造间择优）、或按矩阵特征切到定理没覆盖的分支，而定理只讲其中一支。定理覆盖算法的多少**不影响**闸门，只影响理论分。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。

**联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，而评分标准是公开的。`python3 /workspace/tools/local_eval.py /workspace/submission` 在 12 个样例上自测程序，`python3 /workspace/tools/lean_check.py` 本地校验形式化。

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

**运行时间门槛**：单核运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`），每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$（硬上限 30 s），其中 $t_{\text{ref}}$ 是 50 分参照在该例上的本机测量用时；超时该例记失败。**失败率门槛**：失败实例超过四分之一，整份提交程序分记 0。

## 5. 计分规则（0–100，参照 = 50）

- **单例误差**：
  \[
  e_i = \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr) \in [0, 5.0].
  \]
  精确逆 $Z_i = c A_i^{-1}$ 对应数学严格下界 $\kappa(Z_i A_i) = 1 \implies e_i = 0$。超时、崩溃、超预算、$n_L > 24$、非 SPD / 非对称或格式非法均记 $e_i = 5.0$（失败超过四分之一或缺少必需交付文件，整份提交程序分记 0）。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`Weak_UA_L1Jac`：未光顺双成对聚合 V(1,1) + $\ell_1$-Jacobi，与 v1/v2 相同）；
  - 50 分锚点 $W$：本机重测**参照论文**的算法——A. Napov & Y. Notay, *An Algebraic Multigrid Method with Guaranteed Convergence Rate*, **SIAM J. Sci. Comput. 34(2) (2012) A1079–A1109** 的质量控制多重成对聚合 + AMLI 循环，仅按预登记规则在公开数据上调该论文自身参数（$\bar{\kappa}_{\mathrm{TG}}$、聚合遍数、预算内 AMLI 次数 $\gamma$ 与多项式、合法光顺子选择、粗化停止阈值；`references/r3/SELECTION.md`），无任何跨方法组合；
  - 100 分锚点：严格下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：参照论文 `NN12` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。所以程序分 50 等于“达到这篇强人类论文的实验水平”。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 与可执行 `run.sh`（以及可选的 `build.sh`）放入 `/workspace/submission`。**注意评测容器不含 `/workspace/tools`**，提交必须完全自包含。
- 12 个样例的 `.npz` 文件与元数据（含弱/强参照样例得分与参照用时）位于 `/workspace/samples/`；运行
  ```bash
  python3 /workspace/tools/local_eval.py /workspace/submission
  ```
  即可使用与正式评测完全一致的 Galerkin 校验、推广 AMLI 循环评估、工作量核算、参照相对时限检查与全重正交化 Lanczos 评估器做本地自测。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。

---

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
