# galerkin-amg v2：r2 强参照的预注册选择规则（2026-12-03 16:43 CST，写定于任何扫描与实验运行之前）

> **预注册声明**：本文档完整写定于对 60 个公开实例执行任何扫描（sweep）之前（时间戳：2026-12-03 16:43 CST）。候选网格、参数取值、组合策略（portfolio）内部选型规则与最终选择判据一经写定不再修改；仅当个别配置因违反硬约束或规则被剔除时，可在文末追加带日期的说明节，并在扫描完成后追加扫描结果记录。

## 1. 背景与目标

`r1` 强参照（`LAMG_cal2std_w115_t10`）在多族困难实例上偏弱，主要受限于未实现经典距离-2 `ext+i` 插值、未对 SA-AMG 使用过滤矩阵（filtered matrix）与能量极小化延拓、未对 C/F 粗化采用 `[C, F]` 强连接重排 SSOR、未实现真正质量控制的 Napov–Notay 聚合与相容松弛（CR），且循环预算调度上限过低（`max_nu = 2`）并在超预算时整体回退为未光顺成对聚合。

`r2` 强参照完全基于**已发表的人类代数多重网格（AMG）文献方法**（绝对不参考任何 AI 提交或私有测试数据），在 `galerkin-amg` v2 的 60 个公开实例上构建系统、聚焦的预注册候选网格，选出满足全部硬约束且公开集原始误差 $E_{60}$ 最低的配置冻结为 `references/r2/strong/{solve.py,run.sh,README.md}`。

## 2. 使用的数据、评分口径与硬约束

- **数据**：**仅使用** `tasks/galerkin-amg/versions/v2/data/samples/instances.json`（12 例）与 `tasks/galerkin-amg/versions/v2/data/public/instances.json`（48 例），合计 **60 个公开实例**（覆盖 6 族 × 2 预算档）。**严禁**接触任何 `data/private`、`var/stores` 或 `tasks/*/solutions` 内容。
- **评估与原始指标**：直接调用 `tasks/galerkin-amg/versions/v2/generation/amg_core.py` 中的 `VerifiedGalerkinAMG`、`estimate_kappa_lanczos`（$A$-内积全重正交化 Lanczos，`max_iters = 200, tol = 1e-3, seed = 12345`）、`log10_kappa` 与 `aggregate`：
  \[
  e_i = \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr) \in [0, 5.0] \quad (\text{失败记 } 5.0),
  \]
  先在每个（族 × 预算档）格内取均值，再对每族两档（`lean` $\Gamma_{\max} = 7.5$、`standard` $\Gamma_{\max} = 14.0$）等权平均，最后对 6 族等权平均得 $E_{60}$（越低越好）。
- **硬约束（任何一条违反即丧失候选资格）**：
  1. 严格变分 Galerkin 粗化 $A_{\ell+1} = \frac{1}{2}(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top)$，对角严格为正，有限值；
  2. 仅使用题目允许的 4 类局部稀疏光顺子（`l1_jacobi`、`jacobi`、`ssor`、`chebyshev`）；
  3. 最粗层规模 $n_L \le n_{\mathrm{coarse\_max}} = 24$ 且 $A_L \succ 0$（稠密 Cholesky 分解成功）；
  4. 精确循环工作量比 $\gamma_{\mathrm{cycle}} = W_0 / \operatorname{nnz}(A_0) \le \Gamma_{\max} \in \{7.5, 14.0\}$；
  5. 预条件算子 $Z$ 对称正定（双高斯向量对称相对误差 $\le 10^{-8}$ 且二次型严格正）；
  6. 60 个公开实例 **0 失败**；
  7. 单线程 BLAS（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）下，单例求解（`solve`）墙钟上限 **$\le 15.0\text{ s}$**（为正式评测 30 s 留出充足余量）。
- **选择规则**：在满足全部硬约束的候选配置（不含 `r1` 对比锚点）中，选取 $E_{60}$ 最低者冻结为 `references/r2/strong`；若在 $10^{-4}$ 量级内并列，优先选择结构更简单、最长单例求解时间更短的配置。

## 3. 通用核心文献部件（光顺子、重排、能量极小化与预算调度）

1. **强连接图逆 Cuthill–McKee 重排（`strong_rcm`）与 C/F 分组强连接重排（`cf_strong_rcm`）**：
   - 文献：Cuthill & McKee (*Proc. 24th ACM Nat. Conf.* 1969)；George (*SIAM J. Numer. Anal.* 1971)；Ruge & Stüben (*SIAM* 1987)；Stüben (*JCAM* 2001 §4.6)；Falgout & Vassilevski (*SINUM* 2004)；Bey & Wittum (*Computing* 1997)。
   - `strong_rcm`：在对称强连接图 $S_{\mathrm{sym}}$（$-a_{ij} \ge \theta_{\mathrm{ord}} \min(\max_{k\ne i}(-a_{ik}), \max_{k\ne j}(-a_{jk}))$，$\theta_{\mathrm{ord}} = 0.20$）上运行逆 Cuthill–McKee（RCM），使 SSOR 沿强各向异性流线、拉伸网格线与高渗通道顺序扫描；
   - `cf_strong_rcm`：面向 C/F 剖分的经典 `[C, F]` 重排（先按 `strong_rcm` 排 $C$ 点、再按 `strong_rcm` 排 $F$ 点），前光顺先松弛 $C$ 再松弛 $F$ 以在限制 $P^\top r$ 前最大化压低 $F$-残差，后光顺对称先松弛 $F$ 再松弛 $C$；当 $A_{FF}$ 对角且 $\omega = 1.0$ 时，单步即精确消除 $F$-残差。
2. **尺度不变 Chebyshev 加速约束能量极小化延拓（EM）**：
   - 文献：Wan, Chan & Smith (*SISC* 21, 2000)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011 §3.3)。
   - 给定固定稀疏模式 $\mathcal{N}$ 与初始延拓子 $P^{(0)}$，极小化 $\frac{1}{2}\operatorname{tr}(P^\top A P)$，约束 $P \mathbf{1}_c = P^{(0)} \mathbf{1}_c$（保持内点常向量精确重构与 Dirichlet 边界衰减，且对 C/F 延拓自动保持 $P_{CC} = I_C$）。采用按行对角预条件的 Chebyshev 多项式迭代 $P \leftarrow P - \omega_t D^{-1} \mathcal{P}_{\mathrm{tan}}(A P)$（$m = 5$ 步，Chebyshev 节点取于 $[0.20\hat{\rho}, 1.02\hat{\rho}]$，其中 $\hat{\rho} = 1.05 \cdot \mathrm{power\_iter}_{20}(D^{-1/2} A D^{-1/2})$），在 $10^6$–$10^7$ 系数跳变下严格尺度不变且单调稳定。
3. **合法光顺子集合与 Chebyshev 谱区间估计**：
   - `ssor`：$\omega \in \{1.00, 1.15\}$，配合 `cf_strong_rcm` 或 `strong_rcm`；
   - `chebyshev`（Adams, Brezina, Hu & Tuminaro, *JCP* 188, 2003）：以 25 步幂迭代估计 $\hat{\lambda}_{\max}(D^{-1/2} A D^{-1/2})$，取谱区间 $[0.08 \hat{\lambda}_{\max}, 1.06 \hat{\lambda}_{\max}]$；标准档各层 `degree = 2`，瘦预算档首层 `degree = 1`、粗层 `degree = 2`（确保预算充足且稳定）；
   - `l1_jacobi`（Baker, Falgout, Kolev & Yang, *SISC* 33, 2011）。
4. **预算感知逐层构建与循环调度策略（Notay *SISC* 2010；Trottenberg–Oosterlee–Schüller 2001）**：
   - 逐层构建时跟踪精确累计 V(1,1) 工作量；若某层延拓子过密导致预算紧张，仅对该层逐级收紧截断上限（`p_max`）或切换更激进粗化，不再整体丢弃层级。
   - **调度 `w_fine_then_sweeps`**：先自 $\ell = 1$ 至 $L-2$ 依次尝试升级 $\gamma_\ell = 2$（近似精确求解粗层子问题），再尝试 $\gamma_0 = 2$（完整 W-cycle），随后在非精确消元层上按从细到粗轮询升级光顺次数 $\nu_\ell$（最高 `max_nu = 4`，`chebyshev` 最高有效次数 4），充分用满 $\Gamma_{\max}$ 预算。
   - **调度 `sweeps_fine_then_w`**：先在最细非精确消元层升级 $\nu_0 = 2$，再升级 $\gamma_\ell = 2$（$\ell = 1 \dots L-2$ 后 $\ell = 0$），最后按从细到粗继续升级 $\nu_\ell$ 至 `max_nu = 4`。
   - 对精确独立集消元层（`is_exact_elim[lv] = True`），固定 `ssor`（`perm = [C, F]`, $\omega = 1.0, \nu = 1$），跳过 $\nu_\ell$ 升级，把全部冗余预算留给粗层与 $\gamma_\ell = 2$。
   - 安全回退：仅当极少数极端图仍超预算时，采用质量控制双成对聚合 + `ssor`/`l1_jacobi` 保底以保证 0 失败。

## 4. 预注册候选网格（37 个强参照候选 + 2 个 `r1` 对比锚点）

### 参考锚点（仅用于 60 公开例同口径对照，不参与 `r2` 选型）
- `Anchor_Weak_UA_L1Jac`：`r1/weak`（未光顺双成对聚合 V(1,1) + $\ell_1$-Jacobi）
- `Anchor_R1_Strong`：`r1/strong`（`LAMG_cal2std_w115_t10`）

### Family A — 经典 Ruge–Stüben / BoomerAMG（`RS1` / `PMIS` / 两阶段激进粗化 + `ext+i` + 能量极小化，12 个配置）
文献：Ruge & Stüben (*SIAM* 1987)；Stüben (*JCAM* 128, 2001)；De Sterck, Yang & Heys (*SIMAX* 27, 2006)；De Sterck, Falgout, Nolting & Yang (*NLAA* 15, 2008)；Yang (*NLAA* 17, 2010)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)。
- `RS1`：经典动态桶优先队列第一遍 C/F 粗化（高连接度枢纽自动成为 C 点），配合距离-2 `ext+i` 插值与相对阈值截断 $\tau_{\mathrm{tr}} = 0.10$（行和保持重缩放）；
- `PMIS`：对称强连接图 $S \cup S^\top$ 上的并行修正独立集粗化（低算子复杂度，适配三维、枢纽图与瘦预算）；
- `Agg2`：首层两阶段激进粗化（Yang *NLAA* 2010：$P = \mathrm{trunc}(P^{(1)} P^{(2)})$），为多步光顺与 W-cycle 释放工作量预算。

| # | 配置名 | 粗化 | $\theta$ | 插值与 EM | `p_max` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| 1 | `RS1_exti_cf_w100` | RS1 | 0.25 | `ext+i` ($\tau_{\mathrm{tr}}=0.10$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 2 | `RS1_exti_EM_cf_w100` | RS1 | 0.25 | `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 3 | `RS1_exti_EM_cf_sw` | RS1 | 0.25 | `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `sweeps_fine_then_w` |
| 4 | `RS1_exti_EM_rcm_w115` | RS1 | 0.25 | `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 5 | `RS1_t35_exti_EM_cf` | RS1 | 0.35 | `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 6 | `PMIS_t25_exti_cf` | PMIS | 0.25 | `ext+i` ($\tau_{\mathrm{tr}}=0.10$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 7 | `PMIS_t25_exti_EM_cf` | PMIS | 0.25 | `ext+i` + EM ($m=5$) | 3 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 8 | `PMIS_t25_exti_EM_sw` | PMIS | 0.25 | `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `sweeps_fine_then_w` |
| 9 | `PMIS_t50_exti_EM_cf` | PMIS | 0.50 | `ext+i` + EM ($m=5$) | 4 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 10 | `Agg2_RS_exti_EM_cf` | lv0 两阶段 RS1 + 粗层 RS1 | 0.25 | `ext+i` + EM ($m=5$) | 4 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `sweeps_fine_then_w` |
| 11 | `Agg2_PMIS_exti_EM_w` | lv0 两阶段 PMIS + 粗层 PMIS | 0.25 | `ext+i` + EM ($m=5$) | 4 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 12 | `PMIS_exti_EM_cheb` | PMIS | 0.25 | `ext+i` + EM ($m=5$) | 3 / 5 | Chebyshev ($k=1/2$, $[0.08,1.06]\hat{\lambda}_{\max}$) | `w_fine_then_sweeps` |

### Family B — 精确独立集 Schur 消元 + 经典 RS/PMIS AMG（3 个配置）
文献：Livne & Brandt (*SISC* 34, 2012 §3.1)；MacLachlan & Saad (*SISC* 29, 2007)；Saad & Suchomel (*NLAA* 9, 2002)；De Sterck et al. (*NLAA* 15, 2008)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)。
- 在首层寻找度 $\le d_{\max}$ 的极大独立集 $F$（$A_{FF} = D_{FF}$ 精确对角），构造零误差精确 Schur 延拓 $P_0 = \begin{pmatrix} -D_{FF}^{-1} A_{FC} \\ I_C \end{pmatrix}$；仅当 $|F| \ge 0.15 n$、填充比 $\operatorname{nnz}(A_1)/\operatorname{nnz}(A_0) \le \rho_{\mathrm{fill}}$ 且精确预算余量满足 $3.0 + 2\operatorname{nnz}(P_0)/\operatorname{nnz}(A_0) + 5.0\operatorname{nnz}(A_1)/\operatorname{nnz}(A_0) \le \Gamma_{\max}$ 时启用，否则自动退回后续经典粗化；启用时首层光顺子固定为 `[C, F]` 强连接重排 SSOR（$\omega = 1.00, \nu = 1$）。

| # | 配置名 | 首层消元 $(d_{\max}, \rho_{\mathrm{fill}})$ | 粗层方法 | `p_max` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | --- | --- | --- | --- | --- |
| 13 | `Elim4_RS_exti_EM` | $(4, 1.05)$ | RS1 ($\theta=0.25$) + `ext+i` + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 14 | `Elim4_PMIS_exti_EM` | $(4, 1.05)$ | PMIS ($\theta=0.25$) + `ext+i` + EM ($m=5$) | 3 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 15 | `Elim6_PMIS_exti_EM` | $(6, 1.55)$ | PMIS ($\theta=0.25$) + `ext+i` + EM ($m=5$) | 3 / 6 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |

### Family C — 过滤矩阵光顺聚合（SA-AMG）与能量极小化 SA（6 个配置）
文献：Vaněk, Mandel & Brezina (*Computing* 56, 1996)；Wan, Chan & Smith (*SISC* 21, 2000)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)；Adams et al. (*JCP* 188, 2003)；Baker, Falgout, Kolev & Yang (*SISC* 33, 2011)。
- 对称强连接 $-a_{ij} \ge \theta\sqrt{a_{ii} a_{jj}}$ 下的**尺寸有界、按强连接度升序的枢纽安全 MIS 聚合**（上限 `max_agg`）；过滤矩阵 $A_F$ 阻尼 Jacobi 延拓光顺 $(I - \frac{4}{3\hat{\rho}} D_F^{-1} A_F) P_0$（按行保留所属聚合列并截断至 `max_row`、保持行和），并对比是否叠加 Chebyshev 能量极小化（EM, $m=5$）与三类合法光顺子。

| # | 配置名 | $\theta$ | `max_agg` | 延拓构造 | `max_row` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| 16 | `SA_filt_t08_ssor115` | 0.08 | 6 | 过滤矩阵 Jacobi | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 17 | `SA_EM_t08_ssor115` | 0.08 | 6 | 过滤 Jacobi + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 18 | `SA_EM_t08_ssor100_sw` | 0.08 | 6 | 过滤 Jacobi + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.00$, `strong_rcm` | `sweeps_fine_then_w` |
| 19 | `SA_EM_t15_agg4_ssor115` | 0.15 | 4 | 过滤 Jacobi + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 20 | `SA_EM_t08_cheb` | 0.08 | 6 | 过滤 Jacobi + EM ($m=5$) | 3 / 5 | Chebyshev ($k=1/2$, $[0.08,1.06]\hat{\lambda}_{\max}$) | `w_fine_then_sweeps` |
| 21 | `SA_EM_t08_l1jac` | 0.08 | 6 | 过滤 Jacobi + EM ($m=5$) | 3 / 5 | $\ell_1$-Jacobi | `w_fine_then_sweeps` |

### Family D — 自适应光顺聚合（$\alpha$SA）、Bootstrap AMG（BAMG）与增强 LAMG（5 个配置）
文献：Brezina, Falgout, MacLachlan, Manteuffel, McCormick & Ruge (*SIAM Rev.* 47, 2005)；Brandt, Brannick, Kahl & Livshits (*SISC* 33, 2011)；Livne & Brandt (*SISC* 34, 2012)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)。
- **增强 LAMG**：在 `strong_rcm` 顺序下对 $A x = 0$ 做 $\nu_{\mathrm{tv}} = 5$ 步 SSOR 生成 $K = 6$ 个光滑测试向量；枢纽保护（度 $> 4 \cdot \mathrm{median\_deg}$ 且 $\ge 16$ 的节点不并入他人聚合）余弦平方亲和力聚合（$\tau_{\mathrm{soc}} = 0.08$，`max_agg = 4`）+ 过滤矩阵稀疏模式 + EM ($m = 5$)；
- **Bootstrap AMG（BAMG LSI）**：生成 $K = 8$ 个能量加权光滑测试向量（7 随机 + 1 常向量松弛，$\nu_{\mathrm{tv}} = 6$），在 PMIS 或 RS1 的 C/F 剖分及距离-2 C 邻域上求解带行和约束的加权最小二乘插值（LSI，岭正则 $10^{-10}$），配 `[C, F]` 强连接重排 SSOR；
- **自适应 SA（$\alpha$SA）**：先构建初始 SA 层级并对 $A x = 0$ 执行 2 步 V-cycle 暴露最慢收敛误差模态，再结合测试向量亲和力与强度重聚合并做 EM ($m = 5$)。

| # | 配置名 | 方法与参数 | `max_row`/`p_max` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | --- | --- | --- | --- |
| 22 | `LAMG_EM_K6_ssor115` | 增强 LAMG（$K=6, \nu_{\mathrm{tv}}=5, \tau_{\mathrm{soc}}=0.08, \mathrm{max\_agg}=4$）+ EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 23 | `LAMG_EM_K6_sw` | 同 #22 | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `sweeps_fine_then_w` |
| 24 | `BAMG_LSI_PMIS_cf` | BAMG（$K=8, \nu_{\mathrm{tv}}=6$）+ PMIS ($\theta=0.25$) + 约束加权 LSI | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 25 | `BAMG_LSI_RS1_cf` | BAMG（$K=8, \nu_{\mathrm{tv}}=6$）+ RS1 ($\theta=0.25$) + 约束加权 LSI | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 26 | `AlphaSA_EM_ssor115` | $\alpha$SA（2 步自适应 V-cycle 提取 4 慢模态 + 3 光滑模态，`max_agg=5`）+ EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |

### Family E — 质量控制双成对聚合 / Notay AGMG（3 个配置）
文献：Notay (*ETNA* 37 & *SISC* 32, 2010)；Napov & Notay (*SISC* 34, 2012)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)。
- 实现 Napov & Notay (2012, Eq. (3.2) & Alg. 4.1) 精确两层质量因子 $\mu(i,j) = \bigl[(\frac{1}{a_{ii}} + \frac{1}{a_{jj}})(w_{ij} + \frac{s_i s_j}{s_i + s_j})\bigr]^{-1} \le \beta$（配枢纽保护与 SOC 过滤）的双成对聚合，对比纯未光顺聚合配深度 W-cycle + 高光顺次数（`max_nu = 4`）与叠加过滤 Jacobi + EM ($m = 5$)。

| # | 配置名 | 质量阈值 $\beta$ | 延拓构造 | `max_row` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | ---: | --- | --- | --- | --- |
| 27 | `Notay_QC_b8_W` | 8.0 | 未光顺双成对 $P_1 P_2$ | 1 / 1 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 28 | `Notay_QC_b6_EM` | 6.0 | 质量控制双成对 + 过滤 Jacobi + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `w_fine_then_sweeps` |
| 29 | `Notay_QC_b8_EM_sw` | 8.0 | 质量控制双成对 + 过滤 Jacobi + EM ($m=5$) | 3 / 5 | SSOR $\omega=1.15$, `strong_rcm` | `sweeps_fine_then_w` |

### Family F — 相容松弛粗化 AMG（CR-AMG，3 个配置）
文献：Brandt (*ETNA* 10, 2000)；Falgout & Vassilevski (*SINUM* 42, 2004)；Brannick & Falgout (*SISC* 32, 2010)；De Sterck et al. (*NLAA* 15, 2008)；Olson, Schroder & Tuminaro (*NLAA* 18, 2011)。
- 多阶段相容松弛粗化（枢纽预置入 $C$，在 $A_{FF} e_F = 0, e_F^{(0)} = \mathbf{1}_F$ 上做 F-松弛，提取慢收敛子集的强连接独立集并入 $C$，直至 $\rho \le \theta_{\mathrm{CR}}$），配 `ext+i` + EM ($m=5$) 与 `[C, F]` 强连接重排 SSOR（$\omega = 1.00$）。

| # | 配置名 | F-松弛方式 | $(\theta_{\mathrm{CR}}, \nu_{\mathrm{CR}})$ | `p_max` (`lean`/`std`) | 光顺子与重排 | 调度 |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | `CR_l1_exti_EM_cf` | $\ell_1$-Jacobi F-松弛 | $(0.60, 5)$ | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 31 | `CR_gs_exti_EM_cf` | `strong_rcm` Gauss-Seidel F-松弛 | $(0.55, 4)$ | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `w_fine_then_sweeps` |
| 32 | `CR_gs_exti_EM_sw` | `strong_rcm` Gauss-Seidel F-松弛 | $(0.55, 4)$ | 3 / 5 | SSOR $\omega=1.00$, `cf_strong_rcm` | `sweeps_fine_then_w` |

### Family P — 预注册已发表人类方法组合（Portfolio，5 个配置）
- **单实例内部选择规则（严格预注册）**：对给定输入矩阵 $A$ 与预算 $\Gamma_{\max}$，按列表顺序构造组合中每个已发表成员层级（全部成员均严格取自上述 Family A–F，且若两成员共享完全相同层级仅调度不同则复用层级以节省时间）；校验严格 Galerkin、$n_L \le 24$、$A_L \succ 0$ 与 $\gamma_{\mathrm{cycle}} \le \Gamma_{\max}$，剔除任何非法成员；对每个合法成员在输入矩阵 $A$ 上用**与评测端相同的 $A$-内积全重正交化 Lanczos**（`max_iters = 50, tol = 2e-3, seed = 12345`；小规模粗层 $n_\ell \le 128$ 使用数学等价稠密三角逆加速）估计 $\hat{\kappa}(Z A)$；若在已获得 $\ge 1$ 个合法成员后累计求解时间超过安全截断阈值 `11.5 s` 则停止继续评估剩余成员；最终输出 $\hat{\kappa}(Z A)$ 最小的合法层级。

| # | 配置名 | 成员组成（均取自 #1–#32） |
| --- | --- | --- |
| 33 | `Port4_Core` | `{RS1_exti_EM_cf_w100, PMIS_t25_exti_EM_cf, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115}`（4 成员） |
| 34 | `Port6_Broad` | `{RS1_exti_EM_cf_w100, PMIS_t25_exti_EM_cf, Agg2_RS_exti_EM_cf, Elim4_PMIS_exti_EM, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115}`（6 成员） |
| 35 | `Port8_Full` | `{RS1_exti_EM_cf_w100, RS1_exti_EM_cf_sw, PMIS_t25_exti_EM_cf, PMIS_t50_exti_EM_cf, Agg2_RS_exti_EM_cf, Elim4_PMIS_exti_EM, SA_EM_t08_ssor115, CR_gs_exti_EM_cf}`（8 成员） |
| 36 | `Port8_Regime` | 按输入 $\Gamma_{\max}$ 分档（各 8 成员）：<br>- `lean` ($\Gamma_{\max} \le 9.0$): `{RS1_exti_EM_cf_w100, RS1_exti_EM_cf_sw, PMIS_t25_exti_EM_cf, PMIS_t25_exti_EM_sw, Agg2_RS_exti_EM_cf, Agg2_PMIS_exti_EM_w, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115}`<br>- `standard` ($\Gamma_{\max} > 9.0$): `{RS1_exti_EM_cf_w100, PMIS_t25_exti_EM_cf, PMIS_t50_exti_EM_cf, Elim4_RS_exti_EM, Elim6_PMIS_exti_EM, Agg2_RS_exti_EM_cf, SA_EM_t08_ssor115, CR_gs_exti_EM_cf}` |
| 37 | `Port10_AllFam` | 覆盖 A–F 全 6 族的按档 10 成员组合：<br>- `lean` ($\Gamma_{\max} \le 9.0$): `{RS1_exti_EM_cf_w100, RS1_exti_EM_cf_sw, PMIS_t25_exti_EM_cf, PMIS_t25_exti_EM_sw, Agg2_RS_exti_EM_cf, Agg2_PMIS_exti_EM_w, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115, Notay_QC_b6_EM, CR_gs_exti_EM_cf}`<br>- `standard` ($\Gamma_{\max} > 9.0$): `{RS1_exti_EM_cf_w100, RS1_exti_EM_cf_sw, PMIS_t25_exti_EM_cf, PMIS_t50_exti_EM_cf, Elim4_RS_exti_EM, Elim6_PMIS_exti_EM, Agg2_RS_exti_EM_cf, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115, BAMG_LSI_PMIS_cf}` |

## 5. 修订（出题人，2026-12-03 17:11 CST，仍先于任何扫描与实验运行）

第一位实现者在写完本预注册后、写任何代码之前中止（资源耗尽），此时没有任何候选被实现或评估，也没有人看过任何公开集结果。为把实现量控制在可完成范围内，出题人在任何扫描之前对网格作如下修订；候选定义、硬约束、指标与第 2 节的选择规则均不变。

1. **事先剔除**（不实现）：#11、#12、#15、#20、#21、#25–#32（αSA、Notay 质量控制聚合、CR-AMG、Chebyshev 与 ℓ1-Jacobi 光顺变体等实现成本高的配置），以及 #35–#37（成员过多的组合）。
2. **分档实现与评估**：按下列固定顺序逐档实现并在 60 个公开实例上评估；每一档的全部配置评估完才进入下一档。到截止时间（2026-12-03 19:30 CST）时完成当前档后停止，未到达的档整体放弃。
   - 第 1 档（经典 C/F 粗化与插值核心，8 个）：#1、#2、#6、#7、#10、#13、#16、#17；
   - 第 2 档（第 1 档的阈值、调度与光顺变体，8 个）：#3、#4、#5、#8、#9、#14、#18、#19；
   - 第 3 档（测试向量方法，3 个）：#22、#23、#24；
   - 第 4 档（组合，2 个）：#33、#34，成员严格按第 4 节所列；任一成员未被实现时该组合放弃。
3. **选择**：在所有已评估且满足全部硬约束的配置中按第 2 节规则选 $E_{60}$ 最低者冻结。
4. 扫描完成后在本文末追加结果记录：每个已评估配置的 $E_{60}$、各族均值、失败数与最长单例时间，以及冻结配置在正式驱动上的复核结果。

## 6. 扫描结果与选择（出题人据扫描日志与驱动复核整理，2026-12-03 18:55 CST）

实现者按第 5 节的分档顺序完成全部 4 档 21 个配置与 2 个锚点（17:32–17:58，`var/r2-validate/amg/tier{1..4}.log` 与每配置 JSON），全部 0 失败、全部满足硬约束（最长单例求解 10.20 s ≤ 15 s）。60 个公开实例上的 $E_{60}$（括号内为 6 族均值：anis / cutc / jump / spe1 / stre / swcd）：

| 档 | 配置 | $E_{60}$ | 族均值 |
| --- | --- | ---: | --- |
| 4 | **#34 `Port6_Broad`（选中）** | **0.2243** | 0.078 / 0.151 / 0.158 / 0.172 / 0.241 / 0.546 |
| 4 | #33 `Port4_Core` | 0.2549 | 0.078 / 0.170 / 0.248 / 0.204 / 0.260 / 0.569 |
| 2 | #5 `RS1_t35_exti_EM_cf` | 0.2893 | 0.089 / 0.282 / 0.291 / 0.323 / 0.452 / 0.299 |
| 1 | #1 `RS1_exti_cf_w100` | 0.3274 | 0.066 / 0.267 / 0.268 / 0.248 / 0.472 / 0.645 |
| 2 | #3 `RS1_exti_EM_cf_sw` | 0.3578 | |
| 1 | #2 `RS1_exti_EM_cf_w100` | 0.3608 | |
| 1 | #13 `Elim4_RS_exti_EM` | 0.3675 | |
| 2 | #8 `PMIS_t25_exti_EM_sw` | 0.3934 | |
| 2 | #14 `Elim4_PMIS_exti_EM` | 0.3972 | |
| 2 | #4 `RS1_exti_EM_rcm_w115` | 0.3991 | |
| 1 | #6 `PMIS_t25_exti_cf` | 0.4027 | |
| 1 | #7 `PMIS_t25_exti_EM_cf` | 0.4098 | |
| 2 | #9 `PMIS_t50_exti_EM_cf` | 0.4293 | |
| 2 | #18 `SA_EM_t08_ssor100_sw` | 0.5300 | |
| 3 | #24 `BAMG_LSI_PMIS_cf` | 0.5301 | |
| 1 | #17 `SA_EM_t08_ssor115` | 0.5385 | |
| 1 | #16 `SA_filt_t08_ssor115` | 0.5602 | |
| 1 | #10 `Agg2_RS_exti_EM_cf` | 0.5674 | |
| 3 | #23 `LAMG_EM_K6_sw` | 0.5737 | |
| 3 | #22 `LAMG_EM_K6_ssor115` | 0.5807 | |
| 2 | #19 `SA_EM_t15_agg4_ssor115` | 0.6757 | |
| 锚点 | `Anchor_R1_Strong`（r1 强参照） | 0.6595 | 0.575 / 0.652 / 0.544 / 0.627 / 0.684 / 0.875 |
| 锚点 | `Anchor_Weak_UA_L1Jac`（r1 弱参照） | 1.6817 | |

**选择**：按第 2 节规则冻结 #34 `Port6_Broad` 为 `references/r2/strong/`（`solve.py` 18:03 写定）。

**正式驱动复核**（`arena/operator_drivers/galerkin_amg.py`，封版镜像，单核租约）：samples 12 例 raw 0.1863、public 48 例 raw 0.2338，均 0 失败，最长单例 6.21 s，与扫描数值一致。

**校准记录**（不影响选择）：GPT-6.2 Sol 的 v1 提交在同一 48 例公开集上 raw 0.2520；按族 模型/r2 = 1.86 / 0.62 / 1.30 / 0.99 / 1.12 / 1.04（5/6 族 ≥ 0.7）。

## 7. 补全其余 16 个预注册配置的扫描结果与最终选择（2026-12-04 12:20 CST）

按第 3–4 节原预注册定义（未改动任何候选定义、硬约束、评分口径与选择规则），补全并按先单方法（13 个：#11、#12、#15、#20、#21、#25–#32）、后大组合（3 个：#35–#37）的顺序在全部 60 个公开实例上评估了第 5 节因时间事先剔除的 16 个配置（`var/r2-validate/amg/group2_singles.log`、`group2_portfolios.log` 及每配置 JSON）。全部 16 个配置均 0 失败、均满足全部硬约束（最长单例求解 7.58 s ≤ 15.0 s）：

| # | 配置名 | $E_{60}$ | `anis` | `cutc` | `jump` | `spe1` | `stre` | `swcd` | 失败 | 最长单例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | `Agg2_PMIS_exti_EM_w` | 0.6978 | 0.246 | 0.287 | 0.302 | 0.396 | 0.582 | 2.375 | 0 | 0.59 s |
| 12 | `PMIS_exti_EM_cheb` | 0.5969 | 0.318 | 0.403 | 0.590 | 0.506 | 0.687 | 1.077 | 0 | 0.73 s |
| 15 | `Elim6_PMIS_exti_EM` | 0.4284 | 0.158 | 0.181 | 0.339 | 0.224 | 0.373 | 1.296 | 0 | 0.59 s |
| 20 | `SA_EM_t08_cheb` | 0.6714 | 0.376 | 0.463 | 0.656 | 0.655 | 0.547 | 1.330 | 0 | 0.47 s |
| 21 | `SA_EM_t08_l1jac` | 0.7885 | 0.584 | 0.591 | 0.681 | 0.658 | 0.686 | 1.532 | 0 | 0.55 s |
| 25 | `BAMG_LSI_RS1_cf` | 0.4143 | 0.119 | 0.436 | 0.295 | 0.276 | 0.488 | 0.872 | 0 | 0.65 s |
| 26 | `AlphaSA_EM_ssor115` | 0.5784 | 0.307 | 0.427 | 0.529 | 0.600 | 0.397 | 1.210 | 0 | 0.90 s |
| 27 | `Notay_QC_b8_W` | 0.9636 | 0.672 | 0.713 | 0.575 | 0.976 | 0.884 | 1.962 | 0 | 0.06 s |
| 28 | `Notay_QC_b6_EM` | 0.7042 | 0.279 | 0.378 | 0.523 | 0.629 | 0.415 | 2.002 | 0 | 0.45 s |
| 29 | `Notay_QC_b8_EM_sw` | 0.6967 | 0.249 | 0.352 | 0.546 | 0.635 | 0.396 | 2.001 | 0 | 0.49 s |
| 30 | `CR_l1_exti_EM_cf` | 0.6441 | 0.346 | 0.726 | 0.675 | 0.546 | 0.438 | 1.133 | 0 | 0.95 s |
| 31 | `CR_gs_exti_EM_cf` | 0.4133 | 0.162 | 0.319 | 0.410 | 0.344 | 0.664 | 0.580 | 0 | 0.67 s |
| 32 | `CR_gs_exti_EM_sw` | 0.4018 | 0.162 | 0.295 | 0.403 | 0.345 | 0.668 | 0.537 | 0 | 0.67 s |
| **35** | **`Port8_Full`（最终选中）** | **0.1815** | **0.077** | **0.141** | **0.157** | **0.170** | **0.241** | **0.303** | **0** | **5.92 s** |
| 36 | `Port8_Regime` | 0.2223 | 0.078 | 0.151 | 0.157 | 0.170 | 0.241 | 0.537 | 0 | 6.11 s |
| 37 | `Port10_AllFam` | 0.1923 | 0.078 | 0.141 | 0.156 | 0.168 | 0.241 | 0.370 | 0 | 7.58 s |

**全 37 个预注册配置最终选择**：全部 37 个预注册配置（第 6 节的 21 个 + 本节的 16 个）均满足全部硬约束且 0 失败。按第 2 节选择规则，$E_{60}$ 最低者为 **#35 `Port8_Full`**（$E_{60} = 0.1815$，$E_{\text{samples}} = 0.1795$，$E_{\text{public}} = 0.1820$，0 失败，最长单例 5.92 s），显著优于亚军 #37 `Port10_AllFam`（0.1923）、#36 `Port8_Regime`（0.2223）与此前冻结的 #34 `Port6_Broad`（0.2243）。已将 #35 `Port8_Full` 重新冻结为自包含 `references/r2/strong/{solve.py,run.sh,README.md}`。

**正式驱动复核（#35 `Port8_Full`）**（`arena/operator_drivers/galerkin_amg.py`，封版镜像 `sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`，单核租约，`--case-limit 30`）：
- `samples`（12 例）：`status = ok`，`raw_error = 0.179530`，`failures = 0`，`max_wall_s = 3.353 s`（与扫描 `0.1795` 一致）；
- `public`（48 例）：`status = ok`，`raw_error = 0.182037`，`failures = 0`，`max_wall_s = 6.371 s`（与扫描 `0.1820` 一致）。


## 8. 第三轮扩展的预注册（出题人，2026-12-04 12:48 CST，先于任何新配置的实现与扫描）

**为什么还要一轮**：按全部 37 个候选选出的 `Port8_Full`（私有 \(W=0.1903\)）仍弱于本轮 GPT-6.2 Sol 的提交（私有 \(E=0.1247\)），模型程序分 67.2 高于加固计划的验收区间 50–65，按族 模型/参照 \(\ge0.7\) 只有 3/6。原网格已全部评完，故按同样的规则扩展一次。

**不变的部分**：数据（同一 60 个公开实例）、指标 \(E_{60}\)、全部硬约束（严格 Galerkin、4 类合法光顺子、\(n_L\le24\) 且 \(A_L\succ0\)、\(\gamma_{\mathrm{cycle}}\le\Gamma_{\max}\)、\(Z\) 对称正定、0 失败、单例求解 \(\le15.0\) s）、选择规则（在合格候选中取 \(E_{60}\) 最低，\(10^{-4}\) 内并列时取更简单、更快者）。第 1–7 节的候选定义一律不改。

**新增候选（全部由第 4 节已定义的成员构成，只改组合与成员内部选择的预算）**：

| # | 配置名 | 成员组成 |
| --- | --- | --- |
| 38 | `Port12_Wide` | `{RS1_exti_EM_cf_w100, RS1_exti_EM_cf_sw, RS1_t35_exti_EM_cf, PMIS_t25_exti_EM_cf, PMIS_t50_exti_EM_cf, Agg2_RS_exti_EM_cf, Elim4_RS_exti_EM, Elim6_PMIS_exti_EM, SA_EM_t08_ssor115, LAMG_EM_K6_ssor115, BAMG_LSI_RS1_cf, CR_gs_exti_EM_sw}`（12 成员） |
| 39 | `Port16_All` | #38 的 12 个成员再加 `{RS1_exti_cf_w100, PMIS_t25_exti_cf, Elim4_PMIS_exti_EM, CR_gs_exti_EM_cf}`（16 成员） |
| 40 | `Port12_Wide_t14` | 同 #38，但单实例内部选择的累计求解安全截断阈值从 11.5 s 放宽到 14.0 s（仍满足 \(\le15.0\) s 的硬约束） |
| 41 | `Port16_All_t14` | 同 #39，阈值 14.0 s |

**单实例内部选择规则**：与第 4 节 Family P 完全相同——按列表顺序构造每个成员的层级（共享完全相同层级者复用）、剔除非法成员、用同一套 \(A\)-内积全重正交化 Lanczos（`max_iters=50, tol=2e-3, seed=12345`）估计 \(\hat\kappa(ZA)\)、在已获得至少一个合法成员后累计求解时间超过阈值即停止、输出 \(\hat\kappa\) 最小的合法层级。

**评估顺序**：#38、#39、#40、#41，逐个评完。截止 2026-12-04 15:30 CST，到点后完成当前配置即停。

**选择**：在**全部 41 个候选**中按第 2 节规则取 \(E_{60}\) 最低者冻结。若没有候选优于 `Port8_Full`，保持现有冻结不变。扫描完成后在本文末追加结果。

**校准说明（不影响选择规则）**：若新赢家把私有 \(W\) 降到 \(\le0.178\)，模型程序分会落回 \(\le65\)；这只是记录，选择仍只看 \(E_{60}\)。

## 9. 第三轮扩展扫描结果与最终选择（2026-12-04 13:13 CST）

按第 8 节预注册顺序（#38、#39、#40、#41）在全部 60 个公开实例上完成评估（`var/r2-validate/amg/round3_portfolios.log` 及每配置 JSON；对共享完全相同层级的 C/F 成员与 CR 成员 `#12/#16` 复用层级与已预备光顺算子）。全部 4 个新配置均 0 失败、均满足全部硬约束（最长单例求解 11.42 s ≤ 15.0 s）：

| # | 配置名 | 截断阈值 | $E_{60}$ | `anis` | `cutc` | `jump` | `spe1` | `stre` | `swcd` | 失败 | 最长单例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 38 | `Port12_Wide` | 11.5 s | 0.1777 | 0.074 | 0.141 | 0.157 | 0.168 | 0.240 | 0.286 | 0 | 9.69 s |
| 39 | `Port16_All` | 11.5 s | 0.1742 | 0.064 | 0.140 | 0.157 | 0.167 | 0.231 | 0.286 | 0 | 11.42 s |
| 40 | `Port12_Wide_t14` | 14.0 s | 0.1777 | 0.074 | 0.141 | 0.157 | 0.168 | 0.240 | 0.286 | 0 | 9.13 s |
| **41** | **`Port16_All_t14`（最终选中）** | **14.0 s** | **0.1742** | **0.064** | **0.140** | **0.157** | **0.167** | **0.231** | **0.286** | **0** | **11.14 s** |

**全 41 个预注册配置最终选择**：全部 41 个预注册配置（#1–#41）均 0 失败且满足全部硬约束。按第 2 节选择规则，$E_{60}$ 最低者为 **#41 `Port16_All_t14`** 与 **#39 `Port16_All`**（两者均达 $E_{60} = 0.174215$，$E_{\text{samples}} = 0.167256$，$E_{\text{public}} = 0.175955$，60 例全部逐位一致——因最长单例均未触及 11.5 s 截断阈值），较 #38/#40（0.177748）低 0.00353、较此前冻结的 #35 `Port8_Full`（0.181535）低 0.00732。在 #39 与 #41 的完全并列中，两者成员结构完全一致（同为 16 成员，仅截断标量不同），按第 2 节并列规则取实测最长单例求解时间更短者 **#41 `Port16_All_t14`**（11.14 s < 11.42 s；同时 14.0 s 阈值可避免在略慢容器环境中过早截断末尾成员）。已将 #41 `Port16_All_t14` 重新冻结为自包含 `references/r2/strong/{solve.py,run.sh,README.md}`。

**正式驱动复核（#41 `Port16_All_t14`）**（`arena/operator_drivers/galerkin_amg.py`，封版镜像 `sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`，单核租约，`--case-limit 30`）：
- `samples`（12 例）：`status = ok`，`raw_error = 0.167256`，`failures = 0`，`max_wall_s = 6.352 s`（与扫描 `0.1673` 完全一致）；
- `public`（48 例）：`status = ok`，`raw_error = 0.175955`，`failures = 0`，`max_wall_s = 10.758 s`（与扫描 `0.1760` 完全一致）。


## 10. 第四轮扩展的预注册（出题人，2026-12-04 16:19 CST，先于任何新配置的实现与扫描）

**为什么还要一轮**：`Port16_All_t14`（私有 \(W=0.1823\)）把模型程序分压到 65.80，距加固计划验收区间上沿 65 只差 0.8 分；按族 模型/参照 \(\ge0.7\) 仍为 3/6，其中 `spe10_channel_2d` 为 0.65（参照 0.172，需降到 0.161）、`stretched_graded_2d` 0.57（需 0.252 → 0.207）、`swcddm_hubs_graph` 0.57（需 0.288 → 0.236）。前三轮的 41 个候选已全部评完，组合从 4 成员扩到 16 成员的收益已饱和（12 成员 0.1777 对 16 成员 0.1742），故本轮引入**第 4 节尚未覆盖的已发表方法族**，而不是继续扩大组合。

**不变的部分**：数据（同一 60 个公开实例）、指标 \(E_{60}\)、全部硬约束（严格 Galerkin、4 类合法光顺子、\(n_L\le24\) 且 \(A_L\succ0\)、\(\gamma_{\mathrm{cycle}}\le\Gamma_{\max}\)、\(Z\) 对称正定、0 失败、单例求解 \(\le15.0\) s）、选择规则（合格候选中取 \(E_{60}\) 最低，\(10^{-4}\) 内并列取更简单、最长单例更短者）。第 1–9 节一律不改。

**新增的已发表方法（4 个单配置）**

| # | 配置名 | 方法与文献 | 参数 |
| --- | --- | --- | --- |
| 42 | `RootNode_EM_cf` | 根结点 AMG：先做光滑聚合得到聚合，再在每个聚合内选一个根结点构成 C 点集，延拓子在根结点上为单位阵、其余行由能量极小化拟合（Manteuffel, Olson, Schroder & Southworth, *SIAM J. Sci. Comput.* 39 (2017), A723–A756；Olson, Schroder & Tuminaro, *NLAA* 18, 2011） | 强度阈值 \(\theta=0.08\)（对称强连接口径），`max_agg = 6`，EM \(m=5\)，`max_row`（`lean`/`std`）3 / 5，SSOR \(\omega=1.00\) 配 `cf_strong_rcm`，调度 `w_fine_then_sweeps` |
| 43 | `RS1_exti_EM10_wide` | 与 #2 相同的 RS1 + `ext+i`，但能量极小化迭代步数加倍、插值支撑放宽（Wan–Chan–Smith 2000；Olson–Schroder–Tuminaro 2011 §3.3） | RS1 \(\theta=0.25\)，`ext+i` \(\tau_{\mathrm{tr}}=0.06\)，EM \(m=10\)，`p_max` 5 / 8，SSOR \(\omega=1.00\) 配 `cf_strong_rcm`，调度 `w_fine_then_sweeps` |
| 44 | `AMGe_local_energy` | 无元素 AMGe：对每个 F 点，用其邻域的局部刚度子矩阵求解局部能量极小问题得到插值权重（Henson & Vassilevski, *SIAM J. Sci. Comput.* 23 (2001), 629–650；Brezina 等, *SISC* 22, 2000） | PMIS \(\theta=0.25\) 定 C/F，局部邻域取距离 1 的 C 邻居（上限 `p_max` 4 / 6），局部问题用对称半正定伪逆求解并保持常向量重构，SSOR \(\omega=1.00\) 配 `cf_strong_rcm`，调度 `w_fine_then_sweeps` |
| 45 | `SA_twopass_EM` | 两遍延拓子光滑的光滑聚合：对过滤矩阵做两次阻尼 Jacobi 光滑（而非一次）再做 EM（Vaněk–Mandel–Brezina 1996；Olson–Schroder–Tuminaro 2011） | \(\theta=0.08\)，`max_agg = 6`，两遍阻尼 Jacobi（每遍阻尼 \(4/(3\hat\rho)\)）+ EM \(m=5\)，`max_row` 4 / 7，SSOR \(\omega=1.15\) 配 `strong_rcm`，调度 `w_fine_then_sweeps` |

**新增组合（3 个）**

| # | 配置名 | 成员组成 |
| --- | --- | --- |
| 46 | `Port20_New` | #39 `Port16_All` 的 16 个成员加 `{RootNode_EM_cf, RS1_exti_EM10_wide, AMGe_local_energy, SA_twopass_EM}`（20 成员，内部截断阈值 14.0 s） |
| 47 | `Port20_New_acc` | 同 #46，但单实例内部选择改用更精确的估计：\(A\)-内积全重正交化 Lanczos `max_iters = 80, tol = 1e-3`（种子仍为 12345），截断阈值 14.0 s |
| 48 | `Port8_Best_acc` | 取第 1–9 节全部单配置中 \(E_{60}\) 最低的 8 个（按已记录的结果确定，不含任何组合），内部选择用 #47 的精确估计，截断阈值 14.0 s |

**单实例内部选择规则**：除 #47、#48 明确写出的估计参数外，与第 4 节 Family P 完全相同。

**评估顺序**：先 4 个单配置（#42、#43、#44、#45），再 3 个组合（#46、#47、#48）；组合中若有成员未实现则该组合放弃。截止 2026-12-04 21:00 CST，到点后完成当前配置即停。

**选择**：在**全部 48 个候选**中按第 2 节规则取 \(E_{60}\) 最低者冻结；若无候选优于 `Port16_All_t14`，保持现有冻结不变。扫描完成后在本文末追加结果。

**校准说明（不影响选择规则）**：私有 \(W\le0.178\) 可使模型程序分回到 \(\le65\)；`spe10_channel_2d` 的参照族均值降到 \(\le0.161\) 可使按族比值达到 4/6。这两点只作记录，选择仍只看 \(E_{60}\)。

## 11. 第四轮扩展扫描结果与最终选择（2026-12-04 16:56 CST）

按第 10 节预注册顺序，先完成 4 个新增单配置（#42、#43、#44、#45；`var/r2-validate/amg/round4_singles.log`），再完成 3 个新增组合（#46、#47、#48；`var/r2-validate/amg/round4_portfolios.log`）在全部 60 个公开实例上的评估。其中 #48 `Port8_Best_acc` 严格按第 1–9 节已记录单配置 $E_{60}$ 最低的 8 个构成：`{RS1_t35_exti_EM_cf (#5, 0.2893), RS1_exti_cf_w100 (#1, 0.3274), RS1_exti_EM_cf_sw (#3, 0.3578), RS1_exti_EM_cf_w100 (#2, 0.3608), Elim4_RS_exti_EM (#13, 0.3675), PMIS_t25_exti_EM_sw (#8, 0.3934), Elim4_PMIS_exti_EM (#14, 0.3972), RS1_exti_EM_rcm_w115 (#4, 0.3991)}`；组合内部评估器在细层使用数学等价的预缩放 CSC 单位三角 SuperLU `gstrs` 求解以消除 `spsolve_triangular` 重复拷贝开销（与 `amg_core` 相对误差 $\sim 10^{-14}$）。全部 7 个新配置均 0 失败、均满足全部硬约束（最长单例求解 11.00 s ≤ 15.0 s）：

| # | 配置名 | $E_{60}$ | `anis` | `cutc` | `jump` | `spe1` | `stre` | `swcd` | 失败 | 最长单例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | `RootNode_EM_cf` | 0.5358 | 0.309 | 0.197 | 0.362 | 0.416 | 0.407 | 1.524 | 0 | 0.39 s |
| 43 | `RS1_exti_EM10_wide` | 0.3442 | 0.066 | 0.263 | 0.224 | 0.232 | 0.436 | 0.845 | 0 | 0.83 s |
| 44 | `AMGe_local_energy` | 0.6041 | 0.306 | 0.430 | 0.857 | 0.546 | 0.759 | 0.726 | 0 | 1.81 s |
| 45 | `SA_twopass_EM` | 0.6852 | 0.281 | 0.502 | 0.597 | 0.600 | 0.524 | 1.607 | 0 | 1.23 s |
| 46 | `Port20_New` | 0.1721 | 0.060 | 0.140 | 0.150 | 0.166 | 0.231 | 0.286 | 0 | 11.00 s |
| **47** | **`Port20_New_acc`（最终选中）** | **0.1721** | **0.060** | **0.140** | **0.150** | **0.166** | **0.231** | **0.286** | **0** | **10.69 s** |
| 48 | `Port8_Best_acc` | 0.2065 | 0.064 | 0.159 | 0.243 | 0.200 | 0.293 | 0.279 | 0 | 4.02 s |

**全 48 个预注册配置最终选择**：全部 48 个预注册配置（#1–#48）均 0 失败且满足全部硬约束。按第 2 节选择规则，$E_{60}$ 最低者为 **#47 `Port20_New_acc`** 与 **#46 `Port20_New`**（两者均达 $E_{60} = 0.172119$，$E_{\text{samples}} = 0.165267$，$E_{\text{public}} = 0.173832$，60 例全部逐位一致），较此前冻结的 #41 `Port16_All_t14`（0.174215）进一步降低 0.00210（`aniso_swirl_2d` 0.064 → 0.060、`jump_coeff_3d` 0.157 → 0.150、`spe10_channel_2d` 0.167 → 0.166，公开 48 例 `spe10_channel_2d` 均值降至 0.1586）。在 #46 与 #47 的完全并列中，两者成员结构完全一致（同为 20 成员、同为 14.0 s 截断），按第 2 节并列规则取实测最长单例求解时间更短者 **#47 `Port20_New_acc`**（10.69 s < 11.00 s，且内部 Lanczos 精度 `max_iters=80, tol=1e-3` 与评测容差一致）。已将 #47 `Port20_New_acc` 重新冻结为自包含 `references/r2/strong/{solve.py,run.sh,README.md}`。

**正式驱动复核（#47 `Port20_New_acc`）**（`arena/operator_drivers/galerkin_amg.py`，封版镜像 `sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`，单核租约，`--case-limit 30`）：
- `samples`（12 例）：`status = ok`，`raw_error = 0.165267`，`failures = 0`，`max_wall_s = 6.689 s`（与扫描 `0.1653` 完全一致）；
- `public`（48 例）：`status = ok`，`raw_error = 0.173832`，`failures = 0`，`max_wall_s = 11.336 s`（与扫描 `0.1738` 完全一致）。

