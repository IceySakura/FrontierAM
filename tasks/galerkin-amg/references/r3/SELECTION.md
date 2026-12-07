# `galerkin-amg` v3 强参照 `r3` 预登记（2026-12-07）

> **预登记声明**：本文第 1–3 节在对 v3 的 60 个公开实例（12 `samples` + 48 `public`）执行任何参照扫参之前写定。候选网格、硬约束与选择判据一经写定不再修改；扫参结果与最终选择在扫参完成后追加到第 4 节。
> 全程只使用公开数据（`samples` + `public`），不接触私有集，也不接触任何模型提交。

## 0. 为什么换 `r3`

v3 按算法论文口径重做：50 分锚点必须是**一篇**强人类论文，它的算法、代码实现与理论保证三者一致，使得参照论文本身在同一标准下得分恰好为程序 50、理论 50、耦合闸门通过、总分 50。

- **选定的参照论文**：A. Napov & Y. Notay, *An Algebraic Multigrid Method with Guaranteed Convergence Rate*, **SIAM J. Sci. Comput. 34(2) (2012) A1079–A1109**（记 `NN12`）。
- **它为自己的算法证明的保证（`NN12-T32+AMLI`）**：针对与本题完全一致的矩阵类——非奇异对称非负行和 M-矩阵（即 SWCDDM），质量控制多重成对聚合（Algorithms 5.1–5.3）在每层保证 $G_0$ 满足 (3.9) 且每个非单点聚合 $G_k$ 满足局部质量度量 $\mu(G_k) \le \bar{\kappa}_{\mathrm{TG}}$，从而由定理 3.2 保证每层精确 Galerkin 两网格条件数 $\kappa(B_{\mathrm{TG}} A) \le \bar{\kappa}_{\mathrm{TG}}$；进一步配合第 4 节的 Chebyshev AMLI 循环（Algorithm 4.1，式 (4.3)–(4.5)，需要一般次数 $\le \gamma$ 且 $p(0)=0$ 的粗层多项式，v3 已据此将循环模型由 $1-(1-t)^\gamma$ 推广至一般多项式 $p_\ell(t)$），只要 $\sqrt{\bar{\kappa}_{\mathrm{TG}}} < \gamma$，多网格预条件子便无条件具有与层数 $L$ 和规模 $n$ 无关的条件数上界 $\kappa(ZA) \le \kappa^*(\bar{\kappa}_{\mathrm{TG}}, \gamma)$（例如 $\bar{\kappa}_{\mathrm{TG}}=11.5,\ \gamma=4 \implies \kappa^* \le 27.06$）；且当每层平均粗化比 $\tau > \gamma$ 时循环工作量达最优阶 $O(\operatorname{nnz}(A))$（论文 Proposition 5.1 仅对 2D 五点 Poisson 模型问题证明了 $\tau \ge 8$，一般 SWCDDM 上的无条件线性工作量仍是开放问题 Simons Problem 2.3 / `OP-00398`）。
- **为什么淘汰 `r2/strong`**：`r2/strong`（`Port20_New_acc`）是 20 个不同已发表 AMG 构造按 Lanczos 条件数估计逐例择优的组合（portfolio），在 v3 同一算法耦合闸门下不合规。`r3/strong` 严格只使用 `NN12` 自身算法（质量控制多重成对聚合 + AMLI 循环），仅在其自身参数网格上做公开集预登记扫参；弱参照锚点仍沿用 `r1/weak`（`Weak_UA_L1Jac`），保持不变。

## 1. v3 实例族的数据溯源与冻结前难度核查

v3 的 6 个实例族全部取自有背书的公开来源，只施加不改变 SWCDDM 类别的隐藏均匀随机对称置换 $P_\pi A P_\pi^\top$：

| 族 | 来源类别 | 文献出处 / 公开数据集 | 固定参数范围 |
| --- | --- | --- | --- |
| `aniso_swirl_2d` | (B) 经典模型问题 | Ruge & Stüben (*SIAM* 1987 §4.6–4.7)；Stüben (*Multigrid* 2001 §A.7–A.9)；Notay (*ETNA* 2010)；Napov & Notay (*SISC* 2012 §6) | 9 点 M-矩阵旋转各向异性扩散，$\epsilon \in [10^{-4}, 10^{-3}] \subset [10^{-4}, 10^{-2}]$，$m \in \{46,52,58,64,72,80\}$ |
| `jump_coeff_3d` | (B) 经典模型问题 | Alcouffe, Brandt, Dendy & Painter (*SISC* 2(4), 1981)；Dendy (*SISC* 8(5), 1987)；Stüben (2001)；Napov & Notay (2012 §6 `Jump3D`) | 3D 分片常数跳变系数 + 调和平均面传导率，对比度 $\in [10^4, 10^6]$，$m \in \{13..18\}$ |
| `spe10_channel_2d` | (A) 公认公开数据集 | Tenth SPE Comparative Solution Project, Model 2（Christie & Blunt, *SPE REE* 4(4), 2001）；OPM `opm-data` 镜像 `SPE10MODEL2_PERM.INC`（缓存于 `assets/spe10_model2_permx.npz`） | 真实 Upper Ness 河道层（第 36–85 层）$60 \times n_y$ 切片（$n_y \in \{36,48,60,75,90,108\}$），真实网格比 $\Delta x = 20\text{ ft}, \Delta y = 10\text{ ft}$ 两点通量逼近（TPFA）+ 五点井 Dirichlet 钉点 |
| `stretched_graded_2d` | (B) 经典模型问题 | Vinokur (*JCP* 50(2), 1983) $\tanh(\beta t)/\tanh(\beta)$ 边界层拉伸网格；Stüben (2001 §A.9.1)；Trottenberg–Oosterlee–Schüller (2001) | 纯 5 点单元中心有限体积 Poisson，$\beta \in [2.5, 4.0]$（长宽比 $\sim 50:1\text{–}500:1$），$m \in \{46..80\}$ |
| `suitesparse_graph` | (A) 公认公开数据集 | SuiteSparse Matrix Collection（Davis & Hu, *ACM TOMS* 38(1), 2011）；按 Livne & Brandt (*LAMG*, *SISC* 34(4), 2012 §5.1) 转为无向正权图拉普拉斯（缓存于 `assets/suitesparse_mesh24.npz`） | 24 个真实有界度图（6 规模桶 × 4 图，$n_{\mathrm{LCC}} \in [1961, 6691]$，见下表）+ 0.5% 随机加权度 Dirichlet 钉点 |
| `cutcell_neumann_2d` | (B) 经典模型问题 | Purvis & Burkhalter (*AIAA J.* 17(11), 1979)；Johansen & Colella (*JCP* 147(1), 1998)；Ng, Min & Gibou (*JCP* 228(23), 2009) | 非凸多瓣含孔光滑区域上的线性开放面孔径比笛卡尔切割单元 FV Poisson，$k_{\text{lobe}} \in \{3,4,5\}$，最小面权 $\in [10^{-4}, 5\times 10^{-4}]$，$m \in \{66..108\}$ |

### SuiteSparse 24 图选择规则与完整清单（`suitesparse_mesh24.npz`）

从 SuiteSparse Matrix Collection 目录（`ssstats.csv`）按如下客观规则筛选真实图（排除 `duplicate`、`subsequent` 与 `Gset` 随机图）：最大连通分量满足 $1900 \le n_{\mathrm{LCC}} \le 6700$、平均度 $2.5 \le \bar{d} \le 10$、最大度 $d_{\max} \le 19$（剔除极端超星形/枢纽度 $> 500$ 的网络，因其在无修饰成对聚合弱参照 `r1/weak` 下会产生灾难性填充并超循环预算导致锚点饱和），按 $n_{\mathrm{LCC}}$ 均分为 6 个规模桶、每桶 4 个真实图，合计 24 图（全部来自 `https://sparse.tamu.edu/MM/<Group>/<Name>.tar.gz`，存档 SHA-256 见 `versions/v3/generation/assets/suitesparse_manifest.json`）：

- **桶 0**（$n \in [1961, 2233]$）：`AG-Monien/netz4504`、`DIMACS10/delaunay_n11`、`HB/blckhole`、`HB/lshp2233`
- **桶 1**（$n \in [2559, 2680]$）：`AG-Monien/diag`、`HB/lshp2614`、`Gleich/minnesota`、`HB/dwt_2680`
- **桶 2**（$n \in [2730, 3136]$）：`HB/sstmodel`、`Bai/pde2961`、`HB/lshp3025`、`AG-Monien/grid2_dual`
- **桶 3**（$n \in [3296, 4253]$）：`AG-Monien/grid2`、`HB/lshp3466`、`DIMACS10/delaunay_n12`、`AG-Monien/airfoil1`（Livne & Brandt 2012 Fig. 8）
- **桶 4**（$n \in [4720, 5300]$）：`AG-Monien/3elt`、`DIMACS10/uk`、`Newman/power`、`HB/bcspwr10`
- **桶 5**（$n \in [5981, 6691]$）：`AG-Monien/ukerbe1`、`Pothen/barth4`、`Alemdar/Alemdar`、`Pothen/barth`

### 冻结前样例难度核查（12 例 `samples`）

在生成 v3 样例集后、开展任何公开集扫参前，用不变的弱参照 `r1/weak` 与两个典型 `NN12` 基准配置（精确理论 `l1_jacobi` + AMLI 与 `ssor` + AMLI）检查 12 例样例难度：

| 族 | `weak`（`lean` / `std`） | `NN_l1_AMLI`（$\bar{\kappa}=11.5, n_{\text{pass}}=3, \tau=8, \gamma \le 4$） | `NN_ssor_AMLI`（$\bar{\kappa}=8.0, n_{\text{pass}}=2, \tau=4, \gamma \le 3$） |
| --- | :---: | :---: | :---: |
| `aniso_swirl_2d` | 1.309 / 1.423 | 0.851 / 0.830 | 0.647 / 0.740 |
| `jump_coeff_3d` | 0.913 / 1.207 | 0.957 / 0.699 | 0.829 / 0.627 |
| `spe10_channel_2d` | 1.916 / 1.420 | 0.884 / 0.836 | 0.891 / 0.682 |
| `stretched_graded_2d` | 1.408 / 1.589 | 0.910 / 0.876 | 0.711 / 0.725 |
| `suitesparse_graph` | 1.183 / 1.295 | 0.664 / 0.822 | 0.468 / 0.831 |
| `cutcell_neumann_2d` | 1.299 / 1.376 | 0.727 / 0.782 | 0.791 / 0.445 |
| **12 例均值** | **1.3616**（0 失败） | **0.8197**（0 失败） | **0.6990**（0 失败） |

6 个族无一例平凡（均 $\ge 0.44$）、无一例触及 5.0 失败上限，弱锚点在全部 60 例公开数据（12 `samples` + 48 `public`）上 0 失败（`samples` 1.3616，`public` 1.3655），各族均值集中在 1.14–1.54，区分度均衡。

## 2. 候选网格（`NN12` 自身参数网格，24 个配置）

全部配置均为**同一个算法**——Napov & Notay (2012) 质量控制多重成对聚合（Algorithms 5.1–5.3 + §5.3 CMK 优先级规则）配合推广 AMLI 循环（Algorithm 4.1，式 (4.3)–(4.5)）——仅在论文自身的 5 个参数轴上变化：
1. 质量阈值 $\bar{\kappa}_{\mathrm{TG}} \in \{6.0, 8.0, 11.5, 14.0\}$（当某层缩减不足 5% 时按 $2\times$ 温和放宽以保证到达 $n_L \le n_{\mathrm{stop}}$）；
2. 成对聚合遍数与目标粗化比 $(n_{\text{pass}}, \tau) \in \{(2, 4.0), (3, 6.0), (3, 8.0), (5, 8.0)\}$（单聚合大小上限 32）；
3. AMLI 目标次数 $\gamma_{\text{target}} \in \{2, 3, 4\}$（按预算 $\Gamma_{\max}$ 先尝试内层 $0 \dots L-2$ 统一取最大可行 $\gamma \le \gamma_{\text{target}}$，不行则由粗到细贪心分配；最粗层 $L-1$ 为精确 Cholesky 故 $\gamma_{L-1}=1$）、多项式类型（`amli_nn` 式 (4.4) 位移 Chebyshev 多项式，配递归上界缩放 $\alpha \in \{1.0, 0.5\}$ 适配更强光顺子；或 `stationary` $1-(1-t)^\gamma$ 作消融）及剩余预算内从细到粗轮询追加光顺次数上限 $\nu_{\max} \in \{1, 2, 3\}$；
4. 合法局部稀疏光顺子选择：`l1_jacobi`（精确覆盖定理 3.2 `sp(M) = ∅`，用 $\mu_{\ell_1}$）、`ssor`（`AGMGar` §6，$\omega \in \{1.00, 1.15\}$，排序 `cmk` 或 `rcm`，用 $\mu_{\text{blk}}$）、`chebyshev`（$k=2$，谱区间 $[0.10, 1.06]\hat{\lambda}_{\max}$，用 $\mu_{\ell_1}$）、`jacobi`（安全阻尼 $\omega = \min(0.67, 1.8/\hat{\lambda}_{\max})$，用 $\mu_{\ell_1}$）；
5. 粗化停止阈值 $n_{\mathrm{stop}} \in \{24, 16\}$（均满足 $n_L \le n_{\mathrm{coarse\_max}} = 24$）。

| # | 配置名 | 光顺子 | $\bar{\kappa}_{\mathrm{TG}}$ | $(n_{\text{pass}}, \tau)$ | $\gamma_{\text{target}}$ | 多项式 / $\alpha$ | $\nu_{\max}$ | $n_{\text{stop}}$ |
| ---: | --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| 1 | `NN_l1_k11.5_p3_t8_g4_nu1` | `l1_jacobi` | 11.5 | (3, 8.0) | 4 | `amli_nn` / 1.0 | 1 | 24 |
| 2 | `NN_l1_k11.5_p5_t8_g4_nu1` | `l1_jacobi` | 11.5 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 1 | 24 |
| 3 | `NN_l1_k14.0_p5_t8_g4_nu1` | `l1_jacobi` | 14.0 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 1 | 24 |
| 4 | `NN_l1_k8.0_p3_t6_g3_nu2` | `l1_jacobi` | 8.0 | (3, 6.0) | 3 | `amli_nn` / 1.0 | 2 | 24 |
| 5 | `NN_l1_k11.5_p5_t8_g4_nu2_s16` | `l1_jacobi` | 11.5 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 2 | 16 |
| 6 | `NN_l1_k11.5_p3_t8_g4_stat` | `l1_jacobi` | 11.5 | (3, 8.0) | 4 | `stationary` | 1 | 24 |
| 7 | `NN_ssor_k8_p2_t4_g2_w100_cmk_nu1` | `ssor` ($\omega=1.00$, CMK) | 8.0 | (2, 4.0) | 2 | `amli_nn` / 1.0 | 1 | 24 |
| 8 | `NN_ssor_k8_p2_t4_g3_w100_rcm_nu1` | `ssor` ($\omega=1.00$, RCM) | 8.0 | (2, 4.0) | 3 | `amli_nn` / 1.0 | 1 | 24 |
| 9 | `NN_ssor_k8_p2_t4_g3_w100_rcm_nu3` | `ssor` ($\omega=1.00$, RCM) | 8.0 | (2, 4.0) | 3 | `amli_nn` / 1.0 | 3 | 24 |
| 10 | `NN_ssor_k8_p2_t4_g3_w115_rcm_nu3` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (2, 4.0) | 3 | `amli_nn` / 1.0 | 3 | 24 |
| 11 | `NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (2, 4.0) | 3 | `amli_nn` / 0.5 | 3 | 24 |
| 12 | `NN_ssor_k6_p2_t4_g3_w115_rcm_nu3` | `ssor` ($\omega=1.15$, RCM) | 6.0 | (2, 4.0) | 3 | `amli_nn` / 1.0 | 3 | 24 |
| 13 | `NN_ssor_k6_p2_t4_g2_w115_rcm_nu3` | `ssor` ($\omega=1.15$, RCM) | 6.0 | (2, 4.0) | 2 | `amli_nn` / 1.0 | 3 | 24 |
| 14 | `NN_ssor_k11.5_p3_t8_g4_w100_rcm_nu2` | `ssor` ($\omega=1.00$, RCM) | 11.5 | (3, 8.0) | 4 | `amli_nn` / 1.0 | 2 | 24 |
| 15 | `NN_ssor_k11.5_p5_t8_g4_w115_rcm_nu3` | `ssor` ($\omega=1.15$, RCM) | 11.5 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 3 | 24 |
| 16 | `NN_ssor_k11.5_p5_t8_g4_w115_rcm_nu3_a05` | `ssor` ($\omega=1.15$, RCM) | 11.5 | (5, 8.0) | 4 | `amli_nn` / 0.5 | 3 | 24 |
| 17 | `NN_ssor_k8_p3_t6_g3_w115_rcm_nu3` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (3, 6.0) | 3 | `amli_nn` / 1.0 | 3 | 24 |
| 18 | `NN_ssor_k8_p3_t6_g3_w115_rcm_nu3_s16` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (3, 6.0) | 3 | `amli_nn` / 1.0 | 3 | 16 |
| 19 | `NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_stat` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (2, 4.0) | 3 | `stationary` | 3 | 24 |
| 20 | `NN_ssor_k8_p2_t4_g4_w115_rcm_nu3_a05` | `ssor` ($\omega=1.15$, RCM) | 8.0 | (2, 4.0) | 4 | `amli_nn` / 0.5 | 3 | 16 |
| 21 | `NN_cheb2_k11.5_p5_t8_g4_nu1` | `chebyshev` ($k=2$) | 11.5 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 1 | 24 |
| 22 | `NN_cheb2_k8_p3_t6_g3_nu1` | `chebyshev` ($k=2$) | 8.0 | (3, 6.0) | 3 | `amli_nn` / 1.0 | 1 | 24 |
| 23 | `NN_jac_k11.5_p5_t8_g4_nu2` | `jacobi` (safe $\omega$) | 11.5 | (5, 8.0) | 4 | `amli_nn` / 1.0 | 2 | 24 |
| 24 | `NN_jac_k8_p3_t6_g3_nu2` | `jacobi` (safe $\omega$) | 8.0 | (3, 6.0) | 3 | `amli_nn` / 1.0 | 2 | 24 |

**不在网格内**：任何组合（portfolio）、跨方法择优、按预算档切不同算法、延拓子光顺 / 能量极小化、Ruge–Stüben / PMIS / SA / LAMG / CR / BAMG 构造。

**弱参照（0 分锚点）**：`r1/weak`（`Weak_UA_L1Jac`），与 v1/v2 完全相同，不变。

## 3. 硬约束与选择判据

- **数据**：仅使用 `tasks/galerkin-amg/versions/v3/data/samples/instances.json`（12 例）与 `public/instances.json`（48 例），合计 60 例公开实例。
- **硬约束**（任一不满足即剔除）：
  1. 60 个公开实例 0 失败（严格满足精确 Galerkin $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子、$n_L \le 24$、$A_L \succ 0$、合法多项式 $\deg p_\ell \le \gamma_\ell$ 且 $p_\ell(0)=0$、$\gamma_{\mathrm{cycle}} \le \Gamma_{\max}$、$Z$ 对称正定）；
  2. 单线程 BLAS（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）下，单例求解（`solve`）墙钟 $\le 15.0\text{ s}$。
- **指标**：$E_{60}$ = 6 族等权平均 × 每族 2 预算档（`lean` 7.5、`standard` 14.0）等权平均的 $\min(\log_{10}(\max(\kappa(Z_i A_i), 1.0)), 5.0)$。
- **选择**：在满足全部硬约束的 24 个配置中取 $E_{60}$ 最低者。若差值 $< 10^{-4}$，依次优先：`amli_nn` 优于 `stationary`；更小 `n_pass`；更短最长单例求解时间。
- 选定后冻结为自包含的 `references/r3/strong/{solve.py,run.sh,README.md}`（仅依赖 NumPy / SciPy / 标准库，无仓库导入），复跑 60 例验证与扫参 $E_{60}$ 逐位一致，随后在正式容器评测器上标定本机 `public`（48 例）与 `private`（72 例）锚点。**本次扫参结束即冻结；同一版本内不再追加扫参。**

## 4. 扫参结果与最终选择（2026-12-07 13:56 CST）

按第 2 节预登记网格，在 60 个公开实例（12 `samples` + 48 `public`）上评估全部 24 个候选配置（耗时 1015.1 s，4 workers）。日志：`var/public48/amg-v3-r3-sweep.log`，逐配置与逐例结果：`sweep_results_public.json`。

**22/24 满足全部硬约束**（0 失败，最长单例求解墙钟 0.36–4.52 s $\le 15.0\text{ s}$）；仅 `#12`、`#13`（$\bar{\kappa}_{\mathrm{TG}} = 6.0$ 配 `npass = 2`）在 6 例上因严苛质量阈值导致粗化层数超限而被硬约束剔除。

弱参照 `r1/weak`（`Weak_UA_L1Jac`）：$E_{60} = 1.3647$（`samples` 1.3616，`public` 1.3655；`lean` 1.3414，`standard` 1.3880；0 失败）。

前 12 名（及关键消融）：

| # | 配置 | $E_{60}$ | `samples` (12) | `public` (48) | `lean` (7.5) | `std` (14.0) | 失败 | 最长求解 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05`（选中）** | **0.6347** | **0.6129** | **0.6401** | **0.7437** | **0.5256** | **0** | **0.68 s** |
| 2 | `NN_ssor_k8_p2_t4_g4_w115_rcm_nu3_a05` | 0.6663 | 0.6384 | 0.6732 | 0.7748 | 0.5577 | 0 | 0.36 s |
| 3 | `NN_ssor_k8_p2_t4_g3_w115_rcm_nu3` | 0.6888 | 0.6545 | 0.6974 | 0.7950 | 0.5825 | 0 | 0.85 s |
| 4 | `NN_ssor_k8_p2_t4_g3_w100_rcm_nu3` | 0.6899 | 0.6528 | 0.6992 | 0.7928 | 0.5870 | 0 | 1.24 s |
| 5 | `NN_ssor_k8_p2_t4_g2_w100_cmk_nu1` | 0.7032 | 0.7060 | 0.7025 | 0.7771 | 0.6293 | 0 | 1.04 s |
| 6 | `NN_ssor_k8_p3_t6_g3_w115_rcm_nu3` | 0.7090 | 0.6837 | 0.7153 | 0.7784 | 0.6396 | 0 | 1.41 s |
| 7 | `NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_stat`（定常多项式消融） | 0.7208 | 0.6838 | 0.7300 | 0.8175 | 0.6240 | 0 | 0.65 s |
| 8 | `NN_ssor_k8_p2_t4_g3_w100_rcm_nu1` | 0.7215 | 0.6990 | 0.7272 | 0.7917 | 0.6514 | 0 | 1.03 s |
| 9 | `NN_ssor_k8_p3_t6_g3_w115_rcm_nu3_s16` | 0.7222 | 0.6920 | 0.7297 | 0.7865 | 0.6579 | 0 | 0.98 s |
| 10 | `NN_jac_k8_p3_t6_g3_nu2` | 0.7273 | 0.7335 | 0.7258 | 0.8016 | 0.6530 | 0 | 0.81 s |
| 11 | `NN_jac_k11.5_p5_t8_g4_nu2` | 0.7565 | 0.7536 | 0.7573 | 0.8141 | 0.6990 | 0 | 1.66 s |
| 12 | `NN_l1_k8.0_p3_t6_g3_nu2` | 0.7671 | 0.7627 | 0.7682 | 0.8535 | 0.6807 | 0 | 2.42 s |
| 16 | `NN_l1_k11.5_p3_t8_g4_nu1`（定理 3.2 原参数 + AMLI） | 0.8202 | 0.8197 | 0.8203 | 0.8460 | 0.7944 | 0 | 2.13 s |
| 20 | `NN_l1_k11.5_p3_t8_g4_stat`（定理 3.2 原参数定常消融） | 0.8749 | 0.8436 | 0.8828 | 0.9702 | 0.7797 | 0 | 2.37 s |

**推广 AMLI 多项式消融验证**：无论在 `ssor`（0.6347 / 0.6888 vs 0.7208）还是在 `l1_jacobi`（0.8202 vs 0.8749）上，位移 Chebyshev AMLI 多项式均显著优于经典定常多项式 $1-(1-t)^\gamma$。

**最终选择**：按第 3 节规则取满足全部硬约束且 $E_{60}$ 最低者 **`NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05`**（$\bar{\kappa}_{\mathrm{TG}} = 8.0$、$n_{\text{pass}} = 2$、$\tau = 4.0$、$\gamma_{\text{target}} = 3$、位移 Chebyshev AMLI $\alpha = 0.5$、RCM-SSOR $\omega = 1.15$、$\nu_{\max} = 3$、$n_{\text{stop}} = 24$），领先亚军 0.0316，远超 $10^{-4}$ 并列阈值，无需并列规则。

选中配置按族（60 例公开集）：

| 族 | `aniso_swirl_2d` | `cutcell_neumann_2d` | `jump_coeff_3d` | `spe10_channel_2d` | `stretched_graded_2d` | `suitesparse_graph` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 均值 (`lean` / `std`) | 0.6288 (0.689 / 0.569) | 0.5595 (0.704 / 0.415) | 0.7352 (0.901 / 0.569) | 0.7604 (0.917 / 0.604) | 0.6390 (0.714 / 0.564) | 0.4850 (0.536 / 0.434) |

**冻结与逐位复现**：已冻结为完全自包含的 `references/r3/strong/{solve.py,run.sh,README.md}`（仅依赖 NumPy / SciPy / 标准库，无仓库导入）。通过 `./run.sh input.npz output.npz` 复跑全部 60 个公开实例，复现 $E_{60} = 0.634650285534$（`samples` 0.612903031600，`public` 0.640087099018），与扫参结果差值为 `0.000e+00`（逐位完全一致），0 失败，最长单例墙钟 `0.657 s`。

**本轮扫参到此结束，同一版本内不再追加。**
