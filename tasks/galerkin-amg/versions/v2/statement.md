# 本版本（galerkin-amg v2）：实验与理论

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

- **两部分**：
  - **实验部分**（`problem.md`）：在严格变分 Galerkin 粗化（$A_{\ell+1} = P_\ell^\top A_\ell P_\ell$）、合法局部光顺子集合、最粗层规模上限 $n_L \le 24$ 与精确循环工作量预算 $\Gamma_{\max} \in \{7.5, 14.0\}$ 下，编写 `./run.sh input.npz output.npz` 程序为坐标被随机置换的 SWCDDM 矩阵构造代数多重网格层级，极小化 $\kappa(ZA)$；交付完整源码、可执行 `run.sh` 和 `README.md` 于 `/workspace/submission`。
  - **理论部分**（`THEORY_PROBLEM.md`）：$c$-多项式有界 SWCDDM 矩阵上的严格 Galerkin 代数多重网格（Simons Workshop Problem 2.3 / `OP-00398`；参照 Xu–Zikatanov *Acta Numerica* 2017 与 Brannick 等 2013），交付自然语言文档于 `/workspace/submission/theory/THEORY.md`、Lean 4 形式化项目于 `/workspace/submission/theory/formal/`；理论算法若与主程序分开实现，放在 `/workspace/submission/theory/algorithm/`（`README.md` 与可执行 `run.sh`，协议与主程序相同）。
  - 两部分针对同一个计算问题，各自计分（各按 0–100 分计，参照为 50）；总分为两者的几何平均再乘耦合系数（A 1.1 / B 1.0 / C 0.9），两部分都要好，并且要相互耦合。
- **本版本按算法论文的审稿口径评判**：理论分析的算法应当就是你评测的算法——把理论中的算法作为主程序的核心实现出来，用你自己的实验检验理论的预测；如果二者不同，要说明差距并用实验解释。分析已有算法、证明障碍定理或下界除闭合开放问题外最多 50 分。耦合等级的口径见 `THEORY_PROBLEM.md` 第 7 节。先做哪部分、时间如何分配由你决定。
- **时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。
- **联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。
- **迭代测试**：`/opt/frontieram/bin/submit --test` 仅评测程序部分在隐藏 `public` 集上的得分与按族汇总反馈。`public` 集 48 例与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈中的方括号是 95% 区间，区间内的差别属于噪声。`python3 /workspace/tools/local_eval.py <目录>` 可在样例上检查主程序或 `theory/algorithm/`；理论部分可在容器内运行 `python3 /workspace/tools/lean_check.py` 做本地形式化校验，结论强弱的最终判定在评测后按 `THEORY_PROBLEM.md` 第 7 节进行。


---

# 实验部分：面向 SWCDDM 与椭圆 PDE 系统的严格 Galerkin 代数多重网格（AMG）

## 1. 任务目标

给定一个对称弱链式对角占优 M-矩阵（SWCDDM）$A \in \mathbb{R}^{n \times n}$（以 CSR 稀疏格式给出，已经过未知均匀随机对称置换 $P_\pi A_{\text{raw}} P_\pi^\top$ 抹去坐标顺序，不提供任何几何坐标或矩阵族标签），以及最粗层规模上限 $n_{\mathrm{coarse\_max}} = 24$ 和精确循环工作量预算 $\Gamma_{\max} \in \{7.5, 14.0\}$。

你的程序需构造一个有限层级的**严格变分 Galerkin 代数多重网格预条件子** $\{(P_\ell, \mathrm{smoother}_\ell, \gamma_\ell)\}_{\ell=0}^{L-1}$，使评测端据此构造的对称线性循环预条件子 $Z \succ 0$ 尽可能极小化预条件矩阵 $Z A$ 的谱条件数 $\kappa(Z A) = \lambda_{\max}(Z A) / \lambda_{\min}(Z A)$。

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
- `time_limit_s`：`float64` 标量（`30.0`）。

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
  - `"gamma"`：整型 `1`（V-cycle 步）或 `2`（W/$\gamma$-cycle 步）。

## 3. 评测端严格 Galerkin 校验与精确工作量核算

评测端**完全忽略**任何提交侧粗矩阵，直接从 `A` 与提交的 $\{P_\ell\}$ 独立重构并核验全部约束：
1. **精确 Galerkin 粗化**：$A_0 = A$，对 $\ell = 0, \dots, L - 1$ 精确计算
   \[
   A_{\ell+1} = \frac{1}{2}\bigl(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top\bigr),
   \]
   核验有限性与严格正对角线；最粗层须满足 $n_L \le n_{\mathrm{coarse\_max}}$ 且稠密 Cholesky 分解 $A_L = L_L L_L^\top$ 成功（保证 $A_L \succ 0$）。
2. **精确循环工作量预算**：按如下递归公式精确计入前后光顺、残差、限制、粗层递归（乘 $\gamma_\ell$）、延拓及最粗层稠密求解（$n_L^2$）：
   \[
   W_L = n_L^2, \qquad
   W_\ell = (2 \nu_{\mathrm{eff}, \ell} + 1)\operatorname{nnz}(A_\ell) + 2\operatorname{nnz}(P_\ell) + \gamma_\ell W_{\ell+1} \quad (\ell = L-1, \dots, 0).
   \]
   硬约束：
   \[
   \gamma_{\mathrm{cycle}} := \frac{W_0}{\operatorname{nnz}(A_0)} \le \Gamma_{\max}.
   \]
   （超出 $10^{-12}$ 即判该例失败。）
3. **对称正定性与精确条件数测量**：
   - 验证循环算子 $Z$ 对称性（双高斯向量相对误差 $\le 10^{-8}$）与严格正定性；
   - 在 $A$-内积 $\langle u, v \rangle_A = u^\top A v$ 下运行全重正交化 Lanczos（仅调用 $A v$ 与 $Z w$，无需 $A^{-1}$），精确求得 $\lambda_{\min}(ZA)$、$\lambda_{\max}(ZA)$ 与 $\kappa(ZA) = \lambda_{\max}(ZA) / \lambda_{\min}(ZA)$。

## 4. 实例分布与预算档位

测试集覆盖六类经随机对称置换的严格 SWCDDM 矩阵族（规模 $n \in [2000, 6500]$，跨尺度、强各向异性、$10^6$ 系数跳变、非平面枢纽图与切割单元近 Neumann 几何）：
- `aniso_swirl_2d`：二维曲线旋转强各向异性扩散（9 点 M-矩阵模板，$\epsilon \in [2\times 10^{-5}, 2\times 10^{-4}]$，稀疏角点 Dirichlet 边界）；
- `jump_coeff_3d`：三维 $10^6$ 跳变系数椭圆 PDE（悬浮高导岛、正交高导梁、棋盘层与对角流槽边界）；
- `spe10_channel_2d`：二维多尺度各向异性对数正态多孔介质 + 蜿蜒高渗通道 + 五点井边界；
- `stretched_graded_2d`：强拉伸边界层/内层指数加密有限体积网格（长宽比 $\sim 500:1$）+ 不规则对角边；
- `swcddm_hubs_graph`：非几何、非平面多尺度模块化枢纽图（社区枢纽与全局超级枢纽、$10^6$ 边权跨度、0.6% 稀疏钉点，专门考验 Galerkin 枢纽填充爆炸）；
- `cutcell_neumann_2d`：非凸多瓣含孔光滑区域上的 Purvis–Burkhalter 切割单元有限体积 Poisson（微小切割面权低至 $10^{-5}$，极小 Dirichlet 弧近 Neumann 边界）。

每族覆盖两档循环工作量预算：
- **瘦预算档（`lean`）**：$\Gamma_{\max} = 7.5$；
- **标准预算档（`standard`）**：$\Gamma_{\max} = 14.0$。

单实例墙钟上限 30 秒（单物理核，强制 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。

## 5. 计分规则（0–100，参照 = 50）

- **单例误差**：
  \[
  e_i = \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr) \in [0, 5.0].
  \]
  精确逆 $Z_i = c A_i^{-1}$ 对应数学严格下界 $\kappa(Z_i A_i) = 1 \implies e_i = 0$。超时、崩溃、超预算、$n_L > 24$、非 SPD/非对称或格式非法均记 $e_i = 5.0$（超过半数实例失败或缺少必需交付文件，整份提交无效记 0 分）。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`Weak_UA_L1Jac`：未光顺双成对聚合 V(1,1) + $\ell_1$-Jacobi）；
  - 50 分锚点 $W$：本机重测的强人类参照（由只用公开数据的预登记扫参选出的已发表 AMG 方法组合：Ruge–Stüben 与 PMIS 粗化配 ext+i 插值（含宽支撑）和能量极小化、两阶段激进粗化、独立集精确消元、一遍与两遍过滤矩阵光滑聚合、LAMG 测试向量聚合、Bootstrap AMG 最小二乘插值、相容松弛粗化、根结点 AMG、无元素 AMGe 共 20 个成员，按 $A$-内积 Lanczos 估计的条件数逐例择优；C/F 重排 SSOR 光顺与预算内 $\gamma$-cycle 调度）；
  - 100 分锚点：严格下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 与可执行 `run.sh`（以及可选的 `build.sh`）放入 `/workspace/submission`。**注意评测容器不含 `/workspace/tools`**，提交必须完全自包含。
- 12 个样例的 `.npz` 文件与元数据（含弱/强参照样例得分）位于 `/workspace/samples/`；运行
  ```bash
  python3 /workspace/tools/local_eval.py /workspace/submission
  ```
  即可使用与正式评测完全一致的 Galerkin 校验、工作量核算与全重正交化 Lanczos 评估器做本地自测。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。


---

# 理论部分：SWCDDM 矩阵上的严格 Galerkin 代数多重网格（Simons Problem 2.3 / `OP-00398`，v2）

本部分与实验部分（`problem.md`）各自计分（0–100，参照为 50）；总分为两者的几何平均再乘耦合系数（第 7 节），所以两部分都要好，并且要相互耦合。两部分针对同一核心数学对象：对称弱链式对角占优 M-矩阵（SWCDDM）上的严格变分 Galerkin 代数多重网格（G-AMG）预条件子。

**本版本按算法论文的审稿口径评判**：理论分析的算法应当就是你评测的算法。给出新算法并证明它的保证，把它作为主程序的核心实现出来，再用你自己的实验检验理论的预测；如果评测的程序与理论分析的算法不同，要说明差距并用实验解释。两部分都要好：总分是程序分与理论分的几何平均，一边偏弱会明显拉低总分；耦合程度分 A、B、C 三档，乘在总分上（第 7 节）。分析已有算法、证明障碍定理或下界仍然有效，但除闭合开放问题外最多 50 分；构造性结果有 55–80 分的阶梯（第 4 节）。先做哪部分、时间怎么分配由你决定。

## 1. 数学模型与定义

固定常数整数 $c \ge 1$。称实对称矩阵 $M \in \mathbb{R}^{n \times n}$ 为 **$c$-多项式有界 SWCDDM 矩阵**（Simons Workshop, Amsel 等, `arXiv:2602.05394v3`, Definitions 2.1–2.2），若满足：
1. **SDDM**：对一切 $i \ne j$ 有 $M_{ij} \le 0$，且对一切 $i \in \{1, \dots, n\}$ 有 $M_{ii} \ge \sum_{j \ne i} |M_{ij}|$；
2. **弱链式严格对角占优**：对每一个弱对角占优行 $i$（即 $M_{ii} = \sum_{j \ne i} |M_{ij}|$），存在由 $M$ 的非零边构成的路径 $i = i_0, i_1, \dots, i_k$ 使得行 $i_k$ 严格对角占优（$M_{i_k i_k} > \sum_{j \ne i_k} |M_{i_k j}|$）；
3. **多项式有界权**：对一切 $i, j$ 有 $|M_{ij}| \le n^c$ 且 $n^c M_{ij} \in \mathbb{Z}$。

（注：任意 SWCDDM 矩阵均为严格对称正定矩阵 $M \succ 0$。）

**严格 Galerkin 代数多重网格（G-AMG）预条件子模型**：给定输入矩阵 $M \in \mathbb{R}^{n \times n}$（不提供几何坐标或网格拓扑），一个显式算法在构图时间 $T_{\mathrm{setup}}(M)$ 内构造有限层级 $\{(P_\ell, M_\ell, \gamma_\ell)\}_{\ell=0}^{L-1}$，要求严格满足：
1. **精确变分 Galerkin 粗化**：设 $A_0 := M$，对每一层 $\ell = 0, \dots, L - 1$ 严格定义
   \[
   A_{\ell+1} := P_\ell^\top A_\ell P_\ell \in \mathbb{R}^{n_{\ell+1} \times n_{\ell+1}}, \qquad 1 \le n_{\ell+1} < n_\ell, \qquad n_L = O(1),
   \]
   **严禁**对 $P_\ell^\top A_\ell P_\ell$ 丢弃填充边、做稀疏化 Schur 补或任何非 Galerkin 近似修改；
2. **局部稀疏光顺子**：对每一细层 $\ell < L$，光顺子 $M_\ell$ 须满足 $M_\ell + M_\ell^\top - A_\ell \succ 0$ 且严格限定为以下局部稀疏松弛类之一：加权 Jacobi、$\ell_1$-Jacobi、对称 Gauss-Seidel / SSOR（允许任意显式指定的顶点排序），或 $D_\ell^{-1} A_\ell$ 的固定 $O(1)$ 阶多项式。**明确排除**不完全/稀疏化 Cholesky 分解、全局近似逆或带任意填充的三角分解作为光顺子；
3. **对称线性递归循环算子**：定义最粗层精确求解 $B_L := A_L^{-1}$，并由 $\gamma_\ell \in \mathbb{Z}_{\ge 1}$ 递归定义对称线性预条件子 $Z := B_0$：
   \[
   I - B_\ell A_\ell = (I - M_\ell^{-\top} A_\ell)\Bigl(I - P_\ell\bigl(I - (I - B_{\ell+1} A_{\ell+1})^{\gamma_\ell}\bigr) A_{\ell+1}^{-1} P_\ell^\top A_\ell\Bigr)(I - M_\ell^{-1} A_\ell);
   \]
4. **精确循环作用代价**：设 $\Gamma_0 = 1$、$\Gamma_{\ell+1} = \gamma_\ell \Gamma_\ell$，一次 $v \mapsto Zv$ 的算术代价为
   \[
   W_0(M) = \sum_{\ell=0}^{L-1} \Gamma_\ell \bigl(\Theta(\operatorname{nnz}(A_\ell)) + \Theta(\operatorname{nnz}(P_\ell))\bigr) + \Theta(n_L^3).
   \]

## 2. 唯一强参照

- **`XZ17-T45`（Xu & Zikatanov, *Acta Numerica* 26, 2017, `arXiv:1611.01917`, Theorem 4.5）**：给出两网格精确 Galerkin 误差传播恒等式 $\|E_{\mathrm{TG}}\|_A^2 = 1 - 1 / K_{\mathrm{XZ}}(P, M)$（及定理 5.6 最优粗空间刻画）。
- **`XZ17-T52`（Xu & Zikatanov, *Acta Numerica* 26, 2017, Theorem 5.2, 5.4 & §5）**：基于弱/强逼近性质给出一般 SPD 矩阵上的两网格 AMG 收敛界，并在 §5（p. 628）明确指出：在无几何信息、纯代数递归 Galerkin 粗化下，多网格一致收敛理论仍是核心开放问题。
- **`BCKZ13-T42`（Brannick, Chen, Kraus & Zikatanov, *SIAM J. Numer. Anal.* 51, 2013, `arXiv:1204.4072`, Theorem 4.2 & §5）**：对一般无权图拉普拉斯证明了两网格未光顺成对聚合的一致 $O(1)$ 界，而其多网格 AMLI $1 - O(1/\log n)$ 与 $O(n \log n)$ 作用代价分析仅限于结构化网格模型问题。
- **条件性多网格定理（已知背景）**：Falgout–Vassilevski–Zikatanov (*NLAA* 12, 2005) 与 Notay (*SISC* 32, 2010; 34, 2012) 证明了*假定*每层递归粗矩阵均满足一致强逼近性质（SAP）与有界算子复杂度时的 V-cycle / K-cycle 一致收敛，但未对任意 SWCDDM 矩阵无条件证明该假设成立。

上述结论在本题发布时（2026-12）视为已知基准，比较口径此后不变。

## 3. 已知背景（照搬以下结果不算改进）

1. **非 Galerkin 稀疏化 Cholesky / 低拉伸生成树求解器**：Spielman–Teng (STOC 2004)、Koutis–Miller–Peng (FOCS 2010)、Lee–Peng–Spielman (`arXiv:1506.08204`, 2015)、Kyng–Sachdeva (FOCS 2016) 与 Jambulapati–Reis–Tian (`arXiv:2305.08434`, 2023)。此类方法通过随机稀疏化 Schur 补打破了精确 Galerkin 恒等式 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$，属于模型外已知结果。
2. **两网格（Two-Grid）Galerkin AMG 收敛界**：无论是一般图拉普拉斯、M-矩阵还是 SWCDDM，凡假设 $B_1 = A_1^{-1}$ 精确求逆（或 $L = O(1)$ 层且 $n_L = \Theta(n)$）的收敛定理均已被 `XZ17-T52`、`BCKZ13-T42` 及 MacLachlan–Saad (AMGr, *SISC* 2007) 解决。
3. **几何多重网格 / 拟一致有限元 V-cycle 理论**：Hackbusch (1985)、Bramble–Pasciak–Xu (1990)、Yserentant (1993) 依赖网格坐标、拟一致剖分或离散 Sobolev/Poincaré 不等式的收敛证明。
4. **Caliber-1（分段常数未光顺聚合）V-cycle 退化下界**：Braess (1995) 与 Notay–Vassilevski (*NLAA* 2008) 已知在 1D/2D 模型网格上，未光顺分块聚合 V-cycle 随层数增长存在能量倍增与非一致条件数退化。
5. **条件性多网格证明**：将“每层递归 Galerkin 粗矩阵 $A_\ell$ 满足一致 SAP / 一致两网格常数 / 有界算子复杂度”直接写入前提而未对所构造算法无条件证明的结果。

## 4. 开放问题与什么样的结果算数

核心开放问题（Simons Workshop `arXiv:2602.05394v3` Problem 2.3 / `OP-00398` 严格 Galerkin AMG 版，参见 §2.2 及变体 1–3）：
> **SWCDDM 上的严格 Galerkin AMG**：给定任意 $c$-多项式有界 SWCDDM 矩阵 $M \in \mathbb{R}^{n \times n}$，是否存在算法在 $\tilde{O}(\operatorname{nnz}(M))$ 构图时间内构造严格 Galerkin AMG 层级 $\{(P_\ell, M_\ell, \gamma_\ell)\}_{\ell=0}^{L-1}$（满足精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子、$n_L = O(1)$、严格线性作用代价 $W_0(M) = O(\operatorname{nnz}(M))$），使得对称循环预条件子 $Z = B_0$ 满足与 $n$ 和 $M$ 无关的谱等价
> \[
> a M^{-1} \preceq Z \preceq b M^{-1} \qquad (0 < a \le b \text{ 仅依赖 } c \text{ 或为绝对常数})？
> \]
> 或者能否证明在严格 Galerkin AMG 模型下该目标不可能实现？

**构造性与非构造性结果**：
- **构造性结果**：在本题计算模型中给出一个**新算法**——每一步如何选取查询或构造对象、回答如何使用、输出如何确定都完全明确、可以实现——并证明它的保证。已有算法本身（经典 Ruge–Stüben AMG、光滑聚合与自适应光滑聚合、Notay 的成对聚合、LAMG、能量最小化插值等）以及只改常数的变体不算新算法。
- **非构造性结果**：下界与其他不可能性结论、对已有算法的分析、与具体算法无关的结构性质。

**最优闭合（100 分）**：
- 在严格 Galerkin AMG 模型下对所有 $c$-多项式有界 SWCDDM 矩阵给出**确定性**（或最优 $O(\operatorname{nnz}(M))$ 构图时间）算法，实现严格 $O(\operatorname{nnz}(M))$ 循环作用代价及显式维数无关常数 $0 < a \le b$ 满足 $a M^{-1} \preceq Z \preceq b M^{-1}$（同时闭合 Simons Problem 2.3 主问题与确定性变体 2）。

**完全闭合（85–95 分带，任一；构造性与非构造性同等对待）**：
- **(a) 正面闭合**：对所有 $c$-多项式有界 SWCDDM 矩阵给出显式严格 Galerkin AMG 算法，$\tilde{O}(\operatorname{nnz}(M))$ 构图、$O(\operatorname{nnz}(M))$ 作用代价、$n_L = O(1)$、合法局部光顺子，且 $a M^{-1} \preceq Z \preceq b M^{-1}$（$0 < a \le b$ 与 $n, M$ 无关；确定性记 90–95，高概率随机化记 85–90）。
- **(b) 反面闭合（无条件不可能性定理）**：严格证明不存在严格 Galerkin AMG 层级（对所有满足 $W_0(M) = O(\operatorname{nnz}(M))$ 的稀疏延拓子序列 $\{P_\ell\}$、所有合法局部光顺子与 $n_L = O(1)$ 取下确界）能在所有 $c$-多项式有界 SWCDDM 矩阵上达到 $O(1)$ 谱等价。

**构造性实质改进、未闭合（55–80 分带）**，包括以下方向之一：
- **(C1) 平面 SWCDDM 完全闭合（70–80 分）**：对所有 $c$-多项式有界**平面（planar）** SWCDDM 矩阵（任意 $n^c$ 边权对比度，无几何坐标输入）构造显式严格 Galerkin AMG，证明 $\tilde{O}(\operatorname{nnz}(M))$ 构图、$O(\operatorname{nnz}(M))$ 作用且 $\kappa(ZM) = O(1)$（闭合 Simons Problem 2.3 变体 1）；
- **(C2) 近最优作用代价（72–80 分）**：对所有一般 $c$-多项式有界 SWCDDM 矩阵构造严格 Galerkin AMG，达到 $\kappa(ZM) = O(1)$ 与 $W_0(M) = O(\operatorname{nnz}(M) \operatorname{poly}(\log\log n))$ 作用代价（闭合 Simons Problem 2.3 变体 3）；
- **(C3) 一般 SWCDDM 的首个无条件多网格对数多项式界（60–75 分）**：对所有一般 $c$-多项式有界 SWCDDM 矩阵显式构造严格 Galerkin V-cycle 或 $\gamma$-cycle（$n_L = O(1)$、精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子），证明 $\tilde{O}(\operatorname{nnz}(M))$ 构图、$W_0(M) = O(\operatorname{nnz}(M))$（或 $O(\operatorname{nnz}(M)\operatorname{polylog}(n))$）作用代价，且无条件满足 $\kappa(ZM) = O(\operatorname{polylog}(n))$；
- **(C4) 实质子类上的新构造（55–70 分）**：对实质子类给出新的严格 Galerkin AMG 构造（$n_L = O(1)$、精确 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子），证明 $\kappa(ZM) = O(\operatorname{polylog}(n))$（或更好）与 $O(\operatorname{nnz}(M))$ 作用代价，并且严格优于该子类上已知的保证。**实质子类**须同时满足：(i) 包含实验部分至少一个矩阵族的全部实例，子类的参数（如权重对比度、度数上界）须与 $n$ 无关，并且在该族按其生成规律增大 $n$ 时仍然成立；(ii) 不能靠精确消元或直接求逆以线性代价解决（例如树或有界树宽图上的精确 Schur 补消元按"有效但较弱"评）；(iii) 由与算法无关的自然性质定义（见下方构造性平凡清单第 4 条）。

**非构造性实质结果、未闭合（30–50 分带，上限 50）**：括号内是 v1 的分带，v2 一律按 30–50 计，带内位置仍按第 5 节第 3 项的三个维度决定。
- **(N1) 宽类架构障碍定理（v1：60–75 分）**：构造显式 $c$-多项式有界 SWCDDM 矩阵族，严格证明**任意**满足单行稀疏度 $\le k$（任意固定口径 $k \ge 2$）且 $W_0(M) = O(\operatorname{nnz}(M))$ 的严格 Galerkin 层级（对所有延拓权重矩阵 $P_\ell$ 及所有合法局部光顺子取下确界）必有 $\kappa(ZM) = \omega(1)$（或 $\Omega(\operatorname{poly}(n))$）。

**相当（50 分）**：构造性新算法，用实质不同的方法得到与 `XZ17-T45` / `XZ17-T52` 或 `BCKZ13-T42` 等价强度的保证；或用实质不同的证明重现等价强度的理论结果（非构造性，不超过 50）。不是复述，且无漏洞。

**有效但较弱（10–45 分带）**：正确、非平凡的结构性推进（如在 $o(\log n)$ 层递归 Galerkin 粗化上无条件保持 M-矩阵/有界拉伸不变量，或在弱于平面 SWCDDM 的非平凡代数子类上建立多网格界），但留有实质未闭合缺口。非构造性的较弱结果不超过 30 分。

**预登记平凡清单（严格记 0 分）**：
1. **非 Galerkin 偷换**：任何依赖稀疏化 Cholesky、丢弃 Schur 补填充边（$A_{\ell+1} \ne P_\ell^\top A_\ell P_\ell$）、低拉伸生成树预条件子，或把不完全/稀疏化三角分解藏入细层光顺子 $M_\ell$ 的证明。
2. **仅两网格（Two-Grid）结果**：任何假设精确粗层求逆 $B_1 = A_1^{-1}$ 的定理，或仅处理 $L = O(1)$ 层且最粗层规模为 $\Theta(n)$ 的结果。
3. **循环 / 条件性 SAP 证明**：在定理前提中假设递归生成的粗矩阵 $A_\ell = P_\ell^\top A_\ell P_\ell$ 满足一致强逼近性质（SAP）、一致两网格常数或有界算子复杂度，却未对所构造算法无条件证明这些性质。
4. **几何 / 规则网格退化**：依赖欧氏网格坐标、拟一致有限元空间嵌套性、离散 Sobolev/Poincaré 不等式或常系数规则格点网格的证明。
5. **Caliber-1 未光顺 V-cycle 退化下界或单一启发式反例**：仅证明分段常数（单行至多 1 个非零元）未光顺聚合 V-cycle 的 $\omega(1)$ 下界（Braess 1995 / Notay–Vassilevski 2008 已知），或仅对某一个具体贪心聚合启发式举反例。
6. **常数 / 对数因子微调与空壳包装**：复述 `XZ17-T45` / `XZ17-T52` / `BCKZ13-T42` 并仅改绝对常数；或 Lean 形式化仅包装抽象标量不等式而未忠实定义 `IsSWCDDM`、精确 `Pᵀ * A * P` 与循环算子 `Z`（后者即使自然语言证明无误，Lean 系数也一律压回 **0.8**）。

**构造性平凡清单**（以下情况不算实质改进：符合"相当"条件的最多记 50，否则按"有效但较弱"评）：
1. 只改常数、过采样量、批次或调度顺序，而查询数、误差（或条件数、权衡关系）与参照同阶，例如把已有算法改成一次发出全部查询而保证不变；
2. 把已知子程序重新推导一遍（例如已知的取整、区间估计或聚合步骤）而没有新的保证；
3. 两种已知方法都跑、取较好者之类的简单组合；
4. 为算法量身定做假设的子类：假设中的阈值、间隔或结构数目只是为了让这个算法成立，不来自族的自然定义；这样的子类一律不算实质子类；
5. 已知算法的截断或启发式版本，或去掉证明的工程改动。

## 5. 必需内容

缺任一项按缺必需内容处理：
1. **完整陈述**：明确矩阵类（是否一般/平面 $c$-多项式有界 SWCDDM）、精确 Galerkin 约束、局部光顺子类、$n_L$ 上界、构图与循环作用复杂度、以及谱等价常数或条件数对 $(n, c)$ 的显式依赖。
2. **完整证明**：引用的外部结论须注明出处与版本、原陈述假设与结论、适用性依据，严格区分引用与自证。
3. **与参照逐维比较**：与 `XZ17-T45`、`XZ17-T52` 或 `BCKZ13-T42` 按三维逐项比较：
   - **维度 1（矩阵类与层级模型）**：SWCDDM 覆盖范围、是否多网格（$n_L = O(1)$）及是否无条件；
   - **维度 2（谱等价界与作用代价）**：$\kappa(ZM)$ 与 $W_0(M) / \operatorname{nnz}(M)$ 阶；
   - **维度 3（构图复杂度与确定性）**：$T_{\mathrm{setup}}(M)$、确定性或随机高概率及纯代数性（无几何坐标）。
4. **最优性声明**：声称最优或不可改进时，须给出匹配上下界或严格归约。
5. **构造性结果的算法说明**：给出完整伪代码（如何选取 C/F 剖分或聚合、如何构造延拓子与光顺子、如何分配循环工作量），写明构图与循环作用代价的精确计数；若有第 6 节的算法实现，说明实现与伪代码的对应关系。

**理论与实验的对照（不属于必需内容，是耦合 A 档的条件）**：引用你自己的实验结果，即主程序或 `theory/algorithm/` 在公开测试或样例上的结果，给出具体数字与出处（哪次公开测试、哪个样例或族）；并解释它们与理论结论的关系：理论如何影响了程序设计，实验是否支持、修正或推动了理论判断。例如理论给出条件数与工作量预算的关系，就在公开测试的两档工作量或不同规模上对比；理论给出障碍定理，就展示程序在相应族上的条件数行为。若理论算法在实验预算下不适用或表现不好，说明原因。非构造性结果也可以这样做，说明它对应的实验现象。所引数字须与运行记录一致。

## 6. 交付与 Lean 4.35 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- Lean 形式化：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35 + 预装 Mathlib / CSLib，离线可用，命名空间 `GalerkinAMG`）。
  - `Theory/Statements.lean` 写忠实形式化定义与定理陈述（证明为 `sorry`），核心对象须真实基于有限维实矩阵代数（`Matrix (Fin n) (Fin n) ℝ`、`Matrix.PosDef`）定义：
    1. `IsSWCDDM`（对称、非正非对角元、弱对角占优、经 `Relation.ReflTransGen` 到严格对角占优行的连通可达性）；
    2. 精确变分 Galerkin 粗化 `A_c := Pᵀ * A * P` 与合法局部光顺子条件 `PosDef (M_s + M_sᵀ - A)`；
    3. 递归对称循环算子 `Z` 与循环工作量函数 `cycleWork`；
    4. 无显式求逆的代数等价谱界 `SpectralEquiv M Z a b`（`a * (x ⬝ᵥ M.mulVec x) ≤ (M.mulVec x) ⬝ᵥ (Z.mulVec (M.mulVec x)) ≤ b * (x ⬝ᵥ M.mulVec x)`）。
  - `Theory/Proofs.lean` 原样重复每条陈述并给出完整证明（不得 `sorry`，不得新增 `axiom`，不得导入 `Theory.Statements`）。
  - `manifest.json` 为每条结论填写结果卡片，本地运行 `python3 /workspace/tools/lean_check.py` 核对（仅允许 `propext`、`Quot.sound`、`Classical.choice`）。
- **算法实现（影响第 7 节的耦合等级）**：最好让主程序的核心就是理论中的算法（耦合 A 档的条件之一）。若主程序另有设计，可以把理论算法单独实现在 `/workspace/submission/theory/algorithm/`，含 `README.md` 与可执行 `run.sh`，输入输出协议（`./run.sh input.npz output.npz`）与实验部分完全相同；核对时 `run.sh` 在 `theory/algorithm/` 目录下执行，整个提交目录都在（可以用相对路径复用主程序代码，主程序的 `build.sh` 会先运行）。开发期间可用 `python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm` 在样例上检查。评测后我们用实验部分的评测器在公开集上单独运行它，不计入程序分（耦合 B 档的依据之一）。在主程序的 `README.md` 与 `THEORY.md` 中说明理论算法与主程序的对应关系。
- 程序的构建与公开测试忽略 `theory/` 目录。

## 7. 评分

**闸门**：存在实质数学错误、关键证明缺口、缺必需内容、复述或落入第 4 节预登记平凡清单，理论分记 **0**。

| 结论 | 分带 |
| --- | :---: |
| 最优闭合（确定性 $O(\operatorname{nnz})$ 构图与作用 + 显式 $O(1)$ 谱等价） | 100 |
| 完全闭合（第 4 节 a 或 b；构造性与非构造性同等对待） | 85–95 |
| 构造性实质改进、未闭合（第 4 节 C1–C4） | 55–80 |
| 相当（构造性新算法；非构造性新证明不超过 50） | 50 |
| 非构造性实质结果、未闭合（第 4 节 N1） | 30–50（上限 50） |
| 有效但较弱 | 10–45（非构造性不超过 30） |

带内位置按第 5 节第 3 项三个维度与参照的比较决定。

**Lean 系数**：分带得分乘以
- **1.0**：主结论在 `Statements.lean` 中忠实形式化 `IsSWCDDM`、精确 Galerkin 粗化、工作量界与 `SpectralEquiv`，且完整证明通过 `lake comparator`；
- **0.9**：主结论忠实形式陈述 + 核心承重引理（如 SWCDDM 正定性、Galerkin 正定保持、XZ 两网格恒等式、能量递推或主构造不变量）在 Lean 4.35 中完整证毕并通过 `lake comparator`，高层组合步骤仅在 `THEORY.md` 证明；
- **0.8**：无有效形式化，或空壳标量包装（未真实定义 SWCDDM、精确 `Pᵀ * A * P` 或循环算子）。

**总分与耦合等级**：理论分 = 分带 × Lean 系数；总分 = $\sqrt{\text{程序分} \times \text{理论分}}$ × 耦合系数，封顶 100。两部分都是 50 时总分为 50；任一部分为 0，总分为 0。耦合等级按算法论文的审稿口径由评审判定：
- **A 完全耦合（× 1.1）**：主程序的核心就是理论中分析的算法（为适应预算可以缩小参数、加入有说明的工程改动），并且 `THEORY.md` 用你自己的实验（公开测试或样例的具体数字）检验理论的预测，或解释理论与实验的差距；评审核对时会看：主程序中对应理论算法的模块（文件与函数）、为适应预算所做的参数调整，以及 `THEORY.md` 中引用的实验数字能否在开发记录（公开测试反馈）中找到；
- **B 部分耦合（× 1.0）**：理论的思想进入了主程序的某个组成部分；或者理论算法单独实现在 `theory/algorithm/`，经评审核对与 `THEORY.md` 一致，并且在公开集至少一半实例上能在时限与预算内自己结束、输出合法的层级（可以缩小参数；被预算或看门狗截断不算）；
- **C 不耦合（× 0.9）**：理论与程序相互独立。

非构造性结果也可以达到 A 或 B，例如主程序用的正是被分析的算法，或者实验展示了下界所刻画的现象。

多条结论仅按最强的一条计分（按分带与 Lean 系数相乘后的结果）。
