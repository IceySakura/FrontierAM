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
