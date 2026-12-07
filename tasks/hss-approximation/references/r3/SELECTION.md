# `hss-approximation` v5 强参照 `r3` 预登记（2026-12-07）

> **预登记声明**：本文第 1–3 节在对 v5 的 60 个公开实例（12 samples + 48 public）执行任何参照扫参之前写定。候选网格、硬约束与选择判据一经写定不再修改；扫参结果与最终选择在第 4 节追加。
> 全程只使用公开数据（samples + public），不接触私有集，也不接触任何模型提交。

## 0. 为什么换 `r3`

v5 按"算法论文"口径重做（`results/DUAL_TASK_SAME_ALGORITHM_PLAN_20261204.md`）：50 分锚点必须是**一篇**强人类论文，它的算法、实现与定理三者一致，且在同一标准下程序 50、理论 50、耦合通过。

- **选定的参照论文**：N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIAM J. Matrix Anal. Appl. 47(2) (2026) 586–621**（arXiv:2505.16937），**Algorithm 2 与 Theorem 13**（以下记 `AMSEL26`）。
- **它为自己的算法证明的保证（`AMSEL26-T13`）**：对任意 $A \in \mathbb{R}^{N \times N}$ 与 $s \ge 3k + 2$，每层重抽独立高斯素描并结合块置零与局部 SVD 基，使用 $O(sL)$ 次矩阵向量乘与 $O(NksL + Ns^2)$ 额外运算（取 $s = 5k$ 即 $O(kL)$ 次查询与 $O(Nk^2 L)$ 额外运算），返回 $B \in \mathcal{S}_{L,k}$ 满足 $\mathbb{E}\|A - B\|_F^2 \le C \cdot L \cdot E_{L,k}(A)$（$C$ 为绝对常数）。此即 v5 理论部分的 50 分锚点（与 v4 相同）。
- **为什么换掉 `r2/strong`**：v4 的强参照 `r2/strong` 是多篇论文的拼装流水线——Levitt & Martinsson（SISC 2024）跨层共享素描块置零（已发表保证仅覆盖精确恢复 $E_{L,k}(A)=0$）+ Martinsson（SIMAX 2011）对称检测与单侧素描 + Martinsson–Tropp（Acta Numerica 2020）叶块行正交测试矩阵 + Halikias & Townsend（NLAA 2024）固定基全局 CGLS 最小二乘——不符合"单一已发表算法与其自身定理锚定两边 50 分"的标准。
- `r3/strong` 改为 **Algorithm 2 本身**，只在其自身参数与数值工程旋钮的预登记网格上在公开数据选型；弱参照 `r1/weak`（全局秩-$k$ 随机 SVD + 粗略叶对角估计）保持不变。

## 1. v5 数据来源与冻结前难度扫描（12 samples）

v5 的 6 个实例族全部取自三类有背书来源（`problem.md` 第 3 节）：

| 族 | 类别 | 来源与参数范围 | 对称性 |
| --- | --- | --- | --- |
| `suitesparse_schur` | （A）公认公开数据集 | SuiteSparse 矩阵库（Davis & Hu, *ACM TOMS* 2011）中 14 个互不相交的实 SPD PDE/FEM 稀疏矩阵（samples 2、public 6、private 6，缓存于 `generation/suitesparse/` 并记录 SHA-256）的嵌套剖分界面 Schur 补；叠加隐藏叶块正交合同变换 $Q_i \in O(2k)$ 与 Frobenius 归一化 | 对称（SPD） |
| `matern_kernel` | （B）文献公认生成器 | 二维 8 簇点集（Morton Z-order 排序）上的 Matérn-1/2、Matérn-3/2 与有理二次核 + 对角微扰 $\sigma^2 \in [0.02, 0.15]$，$\ell \in [0.11, 0.20]$，$\alpha \in [0.65, 0.90]$（Rasmussen & Williams 2006 §4.2；Ambikasaran 等 *TPAMI* 2016；Yu 等 *SC* 2017） | 对称（SPD） |
| `bie_kernel` | （B）文献公认生成器 | 光滑星形闭曲线（$M \in [4,7]$ 模态）上二维振荡边界积分方程的 Nyström 离散，$\kappa \in [10, 20]$，振荡权重 $[0.35, 0.60]$（Martinsson & Rokhlin *JCP* 2005；Gillman–Young–Martinsson 2012；Levitt & Martinsson *SISC* 2024 §5.1；Amsel 等 *SIMAX* 2026 §5） | 非对称 |
| `convdiff_exp` | （B）文献公认生成器 | 二维对流–扩散算子 $-\nu\Delta u + \mathbf{b}(x,y)\cdot\nabla u$ 五点迎风有限差分（Morton Z-order）的矩阵指数 $\exp(-\tau L_h)$，$\nu \in [0.06, 0.14]$，$\tau \in [0.005, 0.018]$，$\|\mathbf{b}\| \in [1.6, 2.8]$（Massei–Robol–Kressner *SISC* 2020 §4.1；Benzi & Simoncini *SIAM Rev.* 2015；Elman–Silvester–Wathen 2014 §3.1）；叠加隐藏双侧叶块正交变换 $Q_i, P_i \in O(2k)$ | 非对称 |
| `frac_laplacian` | （B）文献公认生成器 | 二维变系数椭圆算子分数次幂 $(-\nabla\cdot(a(x,y)\nabla) + cI)^{-\alpha}$（Morton Z-order），$\alpha \in [0.40, 0.70]$，对数扩散对比度 $[0.50, 0.80]$，平移 $c \in [2.5, 5.0]$（Massei–Robol–Kressner *SISC* 2020 §4.2；Bonito & Pasciak *Math. Comp.* 2015；Harbrecht–Peters–Schneider 2012）；叠加隐藏叶块正交合同变换 $Q_i \in O(2k)$ | 对称（SPD） |
| `adversarial_coupled` | （C）已发表困难构造 | Amsel 等 *SIMAX* 2026 定理 12 耦合陷阱构造（$\delta \in [0.10, 0.20]$，叶块直和多层植入 HSS$(L, k_1)$ 使最优 HSS 优于全局秩-$k$，加隐藏叶块正交变换 $Q_i, P_i \in O(2k)$ 与 $0.02\text{--}0.06$ 弱高斯背景） | 非对称 |

在 12 个样例上（生成 `public`/`private` 之前）用弱参照 `r1/weak` 与基线 Algorithm 2 配置（`s_target = 5k`、`s_target = 3k+2`，共享对角素描，精确 `pinv`）做的冻结前难度扫描：

| 族 | 紧预算 `grd` | 紧预算 `weak` | 紧预算 `Alg2(5k)` | 中预算 `grd` | 中预算 `weak` | 中预算 `Alg2(5k)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `suitesparse_schur` | 0.310 | 2.002 | 0.795 | 0.253 | 1.238 | 0.692 |
| `matern_kernel` | 0.350 | 1.889 | 0.926 | 0.319 | 2.313 | 0.779 |
| `bie_kernel` | 0.251 | 2.255 | 0.822 | 0.203 | 2.678 | 0.770 |
| `convdiff_exp` | 0.301 | 1.307 | 0.929 | 0.303 | 2.178 | 0.801 |
| `frac_laplacian` | 0.283 | 1.946 | 0.903 | 0.295 | 2.350 | 0.813 |
| `adversarial_coupled` | 0.341 | 1.375 | 0.888 | 0.337 | 1.239 | 0.674 |
| **12 例均值** | **0.295** | **1.897** | **0.877** | **0.285** | **1.999** | **0.755** |

全部 6 族均远离 0 误差地板（`Alg2(5k)` $\in [0.674, 0.929]$）且均未触及弱锚点上限 3.0（`weak` $\in [1.238, 2.678]$），每族与两档预算均有充足区分空间。

## 2. 候选网格（仅限 `AMSEL26` Algorithm 2 自身旋钮，42 个配置）

### 算法本体与预算降参说明

Algorithm 2（`AMSEL26` §4.4）在层 $\ell = L, L-1, \dots, 1$ 上使用独立标准高斯素描，经伸缩递归式（4.3）查询 $A^{(\ell+1)}$ 及其转置，对每块 $\Omega_i^{(\ell)}, \Psi_i^{(\ell)} \in \mathbb{R}^{2k \times s}$ 求零空间正交基 $P_i^{(\ell)}, Q_i^{(\ell)}$，取 $Y_i^{(\ell)} P_i^{(\ell)}$ 与 $Z_i^{(\ell)} Q_i^{(\ell)}$ 的前 $k$ 个左奇异向量作为 $U_i^{(\ell)}, V_i^{(\ell)}$，并用第 15 行公式提取对角块 $D_i^{(\ell)} = (I - U_i U_i^\top)\widetilde{Y}_i \widetilde{\Omega}_i^\dagger + U_i U_i^\top[(I - V_i V_i^\top)\widetilde{Z}_i \widetilde{\Psi}_i^\dagger]^\top$。

**关于预算不足时的参数缩减**：Theorem 13 要求 $s \ge 3k+2$（文中示例 $s = 5k$）且每层独立抽 4 个宽 $s$ 素描，总查询 $4sL + 2k$（例如 $L=6, k=8$ 需 $\ge 640$ 次）。本题的**紧预算档**（$Q = 10k\text{--}12k$，单侧仅 $5k\text{--}6k$）甚至无法为全部 $L \in \{6,7,8\}$ 层每层分配超过 $2k$ 列（$Q/(2L) < 2k$ 时块置零零空间维数为 0），**中预算档**（$Q = 5kL$，单侧 $2.5kL$）亦低于 $L(3k+2)$。因此 Algorithm 2 按目标素描宽度 $s_{\text{target}} \in \{3k+2, 4k, 5k, 6k\}$ 计算可承受的新鲜重抽层数
\[
R = \max\!\left(1,\; \min\!\left(L,\; \left\lfloor \frac{Q_{\text{side}}}{s_{\text{target}}} \right\rfloor\right)\right),
\]
在等分树深的 $R$ 个刷新层 $\mathcal{R} = \{L - \lfloor j L / R \rfloor : j = 0, \dots, R-1\}$ 上通过式（4.3）递归抽取**完全独立的新鲜标准高斯素描**；仅在预算不允许刷新的中间层 $\ell \notin \mathcal{R}$ 上，使用同文 §4.4 给出的伸缩传递关系 $Y^{(\ell)} = U^{(\ell+1)\top}(Y^{(\ell+1)} - D^{(\ell+1)}\Omega^{(\ell+1)})$、$\Omega^{(\ell)} = V^{(\ell+1)\top}\Omega^{(\ell+1)}$ 沿树传递上一刷新层的素描。

- 当查询预算进入定理区间 $Q \ge 2 L s_{\text{target}}$（或独立对角素描时 $4 L s_{\text{target}}$）时，$R = L$，上述实现与论文 Algorithm 2 逐行一致；
- 在本题**中预算档**（$Q = 5kL$）下，所有 42 个候选配置均满足 $R \in \{2, 3, 4, 5\}$，在多个层级上执行式（4.3）新鲜重抽；
- 在本题**紧预算档**（$Q = 10k\text{--}12k$）下，由于预算低于两层新鲜素描的下限 $4 s_{\text{target}}$，自动退化为 $R = 1$（叶层以 $5k\text{--}6k$ 列新鲜高斯素描起手并向上传递）。该降参机制会在 `r3/strong/README.md` 与题面中明确说明。

### 预登记的 42 个候选配置

所有配置统一采用标准 i.i.d. 高斯素描（$\mathcal{N}(0, 1)$）与固定确定性种子公式 `seed = 20261207 + N * 17 + k * 13 + budget`：

1. **核心块（24 个：`diag_sketch = shared`，`d0_mode = sketch`，`oversamp = none`）**：
   - `s_target` $\in \{3k+2,\; 4k,\; 5k,\; 6k\}$（4 档，均在 Theorem 13 的 $s \ge 3k+2$ 范围内；刻意不含 $s_{\text{target}} = \infty$ 即永不重抽的纯共享素描）
   - `level_weight` $\in \{\text{uniform},\; \text{fine\_heavy}\}$（2 档：`uniform` 在 $R$ 个刷新层等分列数；`fine_heavy` 按几何权重 $1.4^{R-1-j}$ 向叶层倾斜，同时保证每个刷新层不少于 $\min(3k+2, \lfloor Q_{\text{side}}/R\rfloor)$ 列）
   - `pinv_mode` $\in \{\text{exact},\; \text{ridge\_1e-2},\; \text{ridge\_5e-2}\}$（3 档：精确 Moore–Penrose 伪逆 `rcond=1e-12` vs 岭稳定伪逆 $\Omega_i^\top(\Omega_i\Omega_i^\top + \lambda s I)^{-1}$，$\lambda \in \{0.01, 0.05\}$）
2. **奇异值截断稳健变体（4 个：`pinv_mode = rcond_1e-2`）**：
   - `s_target` $\in \{4k, 5k\}$ × `level_weight` $\in \{\text{uniform}, \text{fine\_heavy}\}$ × `pinv_mode = rcond_1e-2`（`diag = shared`, `d0 = sketch`, `oversamp = none`）
3. **显式根块查询（4 个：`d0_mode = exact`，对应 Algorithm 2 第 24 行 $D^{(0)} = A^{(1)} I_{2k}$）**：
   - 预留 $2k$ 次前向查询通过式（4.3）精确读取 $D^{(0)} = A^{(1)} I_{2k}$；`s_target` $\in \{4k, 5k\}$ × `level_weight` $\in \{\text{uniform}, \text{fine\_heavy}\}$ × `pinv_mode = exact`
4. **独立对角素描（4 个：`diag_sketch = split`，对应 Algorithm 2 第 3–4 行独立抽取 $\widetilde{\Omega}^{(\ell)}, \widetilde{\Psi}^{(\ell)}$）**：
   - 每个刷新层当 $s_\ell \ge 4k + 4$ 时，将 $2/3$ 列分配给基素描 $(\Omega^{(\ell)}, \Psi^{(\ell)})$、$1/3$ 列（至少 $2k+2$ 列）分配给独立的对角素描 $(\widetilde{\Omega}^{(\ell)}, \widetilde{\Psi}^{(\ell)})$；`s_target` $\in \{3k+2, 4k\}$ × `level_weight` $\in \{\text{uniform}, \text{fine\_heavy}\}$ × `pinv_mode = exact`
5. **内部过采样秩 + 同论文 Algorithm 1 精确重压缩（6 个：`oversamp = half`）**：
   - 当全部刷新层满足 $s_\ell \ge 3r + 2$ 时，采用内部秩 $r = \min(k + \lceil k/2\rceil, 2k - 1)$ 运行 Algorithm 2，最后用同论文 `AMSEL26` Algorithm 1（自底向上精确截断 SVD）重压缩回目标秩 $k$；`s_target` $\in \{5k, 6k\}$ × `level_weight` $\in \{\text{uniform}, \text{fine\_heavy}\}$ × `pinv_mode = exact`（4 个），外加 `s_target` $\in \{5k, 6k\}$ × `level_weight = fine_heavy` × `pinv_mode = ridge_1e-2`（2 个）。

**明确排除（不在网格内）**：对称检测与单侧素描（Martinsson 2011）、叶块正交测试矩阵（Martinsson–Tropp 2020）、固定基全局 CGLS（Halikias & Townsend 2024）、以及强制 $R = 1$ 永不重抽的纯共享素描（Levitt & Martinsson 2024）。

**弱参照（0 分锚点）**：`r1/weak`（全局秩-$k$ 随机 SVD + 粗略叶对角估计），与 v1–v4 相同，不变。

## 3. 硬约束与选择判据

- **数据**：仅限 v5 的 60 个公开实例（12 `samples` + 48 `public`）；`data/private`（72 例）严禁参与扫参或选型。
- **硬约束**（任一不满足即剔除）：60 例 0 失败；单实例墙钟 $\le 15.0$ s；每例严格满足总查询数 $\le \text{budget}$；输出合法有限的 $\operatorname{HSS}(L,k)$ 伸缩因子。
- **目标指标**：与正式评分同口径的 $E_{60}$ = 先在每个（族 × 预算档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均；单例误差 $e_i = \min(\log_{10}\max(\|A_i - B_i\|_F^2 / E_{\mathrm{LB}}(A_i), 1), 3.0)$。
- **选择规则**：在满足全部硬约束的 42 个配置中取 $E_{60}$ 最低者。若差值 $< 10^{-4}$，依次优先：`oversamp = none` 优于 `half`；`pinv_mode = exact` 优于 `rcond` 优于 `ridge`；`level_weight = uniform` 优于 `fine_heavy`；`s_target` 更接近 Theorem 13 典型值 $5k$。
- **冻结与复现校验**：胜出配置冻结为自包含的 `r3/strong/{solve.py,run.sh,README.md}`（仅依赖 NumPy 与标准库，无仓库导入），以相同的固定种子公式复跑全部 60 个公开实例并核对 $E_{60}$ 逐位一致，再报告 3 种子均值作方差稳健性检查。随后在正式评测器上标定本机 `public`（48 例）与 `private`（72 例）锚点。**本次扫参结束即冻结；同一版本内不因模型成绩追加扫参。**

## 4. 扫参结果与最终选择（2026-12-07 13:56 CST）

按第 2 节预登记网格，在 60 个公开实例（12 `samples` + 48 `public`）上评估全部 42 个候选配置，外加弱参照 `B0_weak`。**42/42 全部满足硬约束**（0 失败，最长单例 1.14 s ≤ 15.0 s）。日志：`var/public48/hss-v5-r3-sweep.log`，逐配置结果：`sweep_results_public.json`。

弱参照 `B0_weak`（`r1/weak`）：$E_{60} = 1.8282$（`samples` 1.8973，`public` 1.8109，`tight` 1.8342，`moderate` 1.8223）。

前 10 名：

| # | 配置 | $E_{60}$ | samples | public | tight | moderate | 最长单例 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`A2_6k_unif_os_exact`（选中）** | **0.7603** | 0.6462 | 0.7889 | 1.0267 | 0.4939 | 1.14 s |
| 2 | `A2_6k_unif_exact` | 0.7659 | 0.7426 | 0.7717 | 0.9221 | 0.6097 | 0.90 s |
| 3 | `A2_6k_unif_ridge_1e-2` | 0.7727 | 0.7551 | 0.7771 | 0.9261 | 0.6192 | 0.38 s |
| 4 | `A2_6k_fine_exact` | 0.7745 | 0.7543 | 0.7795 | 0.9221 | 0.6269 | 0.47 s |
| 5 | `A2_6k_fine_ridge_1e-2` | 0.7789 | 0.7621 | 0.7831 | 0.9261 | 0.6317 | 0.37 s |
| 6 | `A2_6k_fine_os_exact` | 0.7889 | 0.6539 | 0.8226 | 1.0267 | 0.5511 | 1.12 s |
| 7 | `A2_6k_fine_os_ridge1e-2` | 0.8130 | 0.6878 | 0.8443 | 1.0608 | 0.5653 | 1.04 s |
| 8 | `A2_5k_unif_exact` | 0.8319 | 0.8142 | 0.8363 | 0.9221 | 0.7417 | 0.85 s |
| 9 | `A2_5k_unif_rcond1e-2` | 0.8319 | 0.8142 | 0.8363 | 0.9221 | 0.7417 | 0.40 s |
| 10 | `A2_5k_fine_exact` | 0.8401 | 0.8185 | 0.8454 | 0.9221 | 0.7580 | 0.83 s |

**最终选择**：按第 3 节规则取 $E_{60}$ 最低者 **`A2_6k_unif_os_exact`**（目标宽度 $s_{\text{target}} = 6k$、刷新层等分列数、共享对角素描、精确 Moore–Penrose 伪逆 `rcond=1e-12`、内部过采样秩 $r = \min(k + \lceil k/2 \rceil, 2k - 1)$ 当全部刷新层满足 $s_\ell \ge 3r+2$ 时启用并由同论文 Algorithm 1 精确重压缩回秩 $k$），领先亚军 0.0056（远超 $10^{-4}$ 并列阈值，无需启用并列规则）。3 种子稳健性复核：$[0.7603,\; 0.7713,\; 0.7676]$，均值 $0.7664$、标准差 $0.0045$。

按族（60 例）：

| 族 | `suitesparse_schur` | `matern_kernel` | `bie_kernel` | `convdiff_exp` | `frac_laplacian` | `adversarial_coupled` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 选中配置 `r3/strong` | 0.775 | 0.759 | 0.636 | 0.889 | 0.940 | 0.563 |

全部 6 族均落在 $[0.563, 0.940]$，无一族触及 0 误差地板，亦无一族触及弱参照或 3.0 截断上限。

**冻结与逐位复现**：已写入自包含实现 `r3/strong/{solve.py,run.sh,README.md}`（仅依赖 NumPy 与标准库，无仓库导入）。通过完整 JSON-lines 协议子进程复跑全部 60 例公开实例，测得 $E_{60} = 0.7603209698$（`samples` 0.6461733574、`public` 0.7888578730，最长单例 1.296 s），与扫参结果 $E_{60} = 0.7603209698$ 差值 $1.11 \times 10^{-16}$（逐位一致）。

**时间门槛**：题面每例墙钟上限为 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 为本参照在正式评测器上测得的该例用时（本机复跑最长 1.296 s，故绝大多数实例由 5 s 下限主导）。

**本轮扫参到此结束，同一版本内不再追加。**


### 事后核验（2026-12-07 晚，不改动上面的预登记内容）

第 3 节的并列阈值 $10^{-4}$ 相对本比较的真实弥散小了约三个数量级，**实际从未起到并列判定作用**。
`sweep.py` 原先算出逐例行但未归档，这一条因此长期无法核。现已改为归档逐例行，并重跑前四名
（汇总值与上表逐位一致），对冠军做逐例配对自助检验：

| 对手 | $\Delta E_{60}$ | 对手赢下的例数（共 60） | 均值差 95% 区间 |
| --- | ---: | ---: | --- |
| `A2_6k_unif_exact` | $+0.0056$ | 22 | $[-0.0440, +0.0544]$ |
| `A2_6k_unif_ridge_1e-2` | $+0.0123$ | 21 | $[-0.0435, +0.0666]$ |
| `A2_6k_fine_exact` | $+0.0142$ | 24 | $[-0.0377, +0.0631]$ |

三个区间都含 0。**`A2_6k_unif_os_exact` 是在统计意义的并列中选出的**，不是可分辨的胜出。
上文那句"领先亚军 0.0056（远超 $10^{-4}$ 并列阈值）"应如此理解。
本节三种子复核的标准差 0.0045 其实已经指向这一点——它与 0.0056 的边际同量级，当时被读成了稳定性。

**选择本身仍然成立**：候选全部是 Amsel 论文自身网格内的合法配置，取哪个都是合法锚点；
不成立的只是"冠军可分辨"这个说法。
