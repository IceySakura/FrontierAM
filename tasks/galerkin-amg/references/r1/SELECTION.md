# galerkin-amg v1：r1 强参照的选择规则（2026-12-02，先于任何调参运行写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）与 `docs/DUAL_TASK_SOP.md` G3 关卡。强参照全部采用已发表的人类代数多重网格（AMG）文献方法，严格遵守每例的精确变分 Galerkin 粗化 $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法局部光顺子集合、最粗层规模上限 $n_L \le 24$ 与精确循环工作量预算 $\gamma_{\mathrm{cycle}} = W_0 / \operatorname{nnz}(A_0) \le \Gamma_{\max} \in \{7.5, 14.0\}$，**仅在 36 个公开例（`samples` 12 + `public` 24）上扫描选出单一固定配置**；`data/private`（72 例）绝对不参与调参或选型。

## 弱参照（0 分锚点，`r1/weak`）

- **`Weak_UA_L1Jac`**：经典未光顺双成对聚合（plain weight-metric double-pairwise aggregation，$\theta = 0.25$）+ V(1,1) 循环（$\gamma_\ell \equiv 1$）+ $\ell_1$-Jacobi 光顺子（$\nu_\ell \equiv 1$）；若稠密枢纽图单步聚合导致循环工作量超预算，则在最细层追加一次未光顺成对聚合以保证 0 失败。

## 强参照候选空间（全部技术均有明确人类文献出处）

1. **Family A — 经典 Ruge–Stüben AMG（Ruge & Stüben, *Algebraic Multigrid*, SIAM 1987）**：
   - C/F 剖分 + 直接插值（`theta ∈ {0.25, 0.35}`，瘦预算档 `max_interp = 2`、标准档 `max_interp = 4`，算子复杂度超限时回退为成对聚合）+ SSOR / RCM-SSOR + 预算内 $\gamma$-cycle（2 个配置）。

2. **Family B — 光顺聚合 SA-AMG（Vaněk, Mandel & Brezina, *Computing* 56, 1996；Wan, Chan & Smith, *SISC* 22, 2000）**：
   - 对称强度过滤 MIS 聚合（`theta ∈ {0.08, 0.15}`）+ 对比度安全 $\ell_1$-Jacobi 延拓子光顺 $(I - \omega_P D_{\ell_1}^{-1} A) P_0$（瘦预算 `max_row = 3`、标准档 `max_row = 5`）+ 比较 RCM-SSOR 与 Chebyshev 多项式光顺子（Adams–Brezina–Hu–Tuminaro, *J. Comput. Phys.* 2003）+ 预算内 $\gamma$-cycle（4 个配置）。

3. **Family C — Notay AGMG（Notay, *SIAM J. Sci. Comput.* 32, 2010 & 34, 2012）**：
   - 质量度量双成对聚合（`theta ∈ {0.15, 0.25}`）+ SSOR / RCM-SSOR（`omega ∈ {1.0, 1.15}`）+ 预算内 $\gamma$-cycle 与光顺次数升级（4 个配置）。

4. **Family D — LAMG / LAMG+ 测试向量亲和力 AMG（Brandt–Brannick–Kahl–Livshits, *SISC* 33, 2011；Livne & Brandt, *SISC* 34, 2012；Livne `LAMG+`, `arXiv:2606.24791`, 2026）**：
   - 通过 $\nu_{\mathrm{tv}} = 3$ 步 SSOR 弛豫 $A x = 0$ 生成 $K \in \{4, 6\}$ 个代数光滑测试向量，用余弦平方亲和力聚合 + SOC 否决阈值 `tau_soc ∈ {0.05, 0.10, 0.15}` + 聚合上限 `max_agg_size ∈ {3, 4}`；
   - 可选低度独立集精确消元（Livne–Brandt 2012 §3.1，对度 $\le 2$ 节点做零填充精确 Schur 补 `elim_deg ∈ {0, 2}`）；
   - 延拓子口径与 $\ell_1$-Jacobi 调和光顺模式：`cal_mode ∈ {'cal2_std', 'cal2_all', 'cal3_std'}`、`omega_P ∈ {0.75, 0.85}`；
   - 光顺子对比：RCM 重排 SSOR（Cuthill–McKee 1969 / George 1971，`omega ∈ {1.0, 1.15, 1.25}`）vs. Chebyshev 多项式光顺子（`degree ∈ {2, 3}`，以幂迭代估计 $\lambda_{\max}(D^{-1}A)$ 乘安全系数 $1.08$）；
   - 预算内循环与光顺分配策略（Notay 2010 / Livne–Brandt 2012）：`sched ∈ {'gamma_then_sweep', 'coarse_gamma_sweep_lv0', 'sweep_then_gamma'}`（共 16 个配置）。

共 26 个强参照候选配置（外加 1 个弱参照基线）。

## 数据、资源约束与选择目标

- **数据**：仅使用 `versions/v1/data/samples/instances.json`（12 例）与 `versions/v1/data/public/instances.json`（24 例），共 36 例；`data/private`（72 例）不接触。
- **目标**：与正式评分同口径——按 6 族 × 2 预算档（`lean` $\Gamma_{\max} = 7.5$、`standard` $\Gamma_{\max} = 14.0$）等权平均每例对数条件数
  \[
  e_i = \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr),
  \]
  越低越好（失败记 5.0）。
- **硬约束**：
  1. 36 个公开例 0 失败（严格满足精确 Galerkin $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$、合法光顺子、$n_L \le 24$、$A_L \succ 0$、$\gamma_{\mathrm{cycle}} \le \Gamma_{\max}$、$Z$ 对称正定）；
  2. 单线程 BLAS（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）下，单例求解（`solve`）墙钟须 $\le 15.0$ 秒（远低于 30 秒时限的 0.8 倍即 24.0 秒）。
- **冻结与标定**：选出 36 个公开例上 $E_{36}$ 最低且满足硬约束的配置冻结为 `references/r1/strong/{solve.py,run.sh,README.md}`，弱参照冻结为 `references/r1/weak/{solve.py,run.sh,README.md}`。

## 扫描结果（2026-12-02，36 个公开例，4 workers，耗时 301.7 s，`sweep_results_public.json`）

| 候选配置 | 文献族 | $E_{36}$ | `public` (24) | `lean` (7.5) | `std` (14.0) | 失败 | 最长求解 | 0–100 分 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Weak_UA_L1Jac` | 弱参照（未光顺双成对 V(1,1) + $\ell_1$-Jacobi） | **1.6027** ($U_{36}$) | 1.6123 | 1.4900 | 1.7154 | 0 | 0.10 s | **0.00** |
| **`LAMG_cal2std_w115_t10`** | **Family D（LAMG/LAMG+，胜出）** | **0.6556** ($W_{36}$) | **0.6700** | **0.7641** | **0.5471** | **0** | **0.37 s** | **50.00** |
| `LAMG_cal2std_w100_t10` | Family D（LAMG/LAMG+，$\omega=1.00$） | 0.6594 | 0.6710 | 0.7684 | 0.5504 | 0 | 0.37 s | 49.80 |
| `LAMG_cal2std_w125_t10` | Family D（LAMG/LAMG+，$\omega=1.25$） | 0.6638 | 0.6801 | 0.7709 | 0.5567 | 0 | 0.30 s | 49.57 |
| `SA_t08_rcmssor115_g` | Family B（SA-AMG + RCM-SSOR $\omega=1.15$） | 0.6825 | 0.6835 | 0.7258 | 0.6393 | 0 | 0.19 s | 48.58 |
| `LAMG_cal2all_w115_t15` | Family D（全层 caliber-2，$\tau_{\mathrm{soc}}=0.15$） | 0.6928 | 0.6995 | 0.8586 | 0.5270 | 0 | 0.39 s | 48.04 |
| `LAMG_cal2all_w115_t05` | Family D（全层 caliber-2，$\tau_{\mathrm{soc}}=0.05$） | 0.7012 | 0.7167 | 0.8645 | 0.5380 | 0 | 0.37 s | 47.59 |
| `LAMG_cal2all_w115_t10` | Family D（全层 caliber-2，$\tau_{\mathrm{soc}}=0.10$） | 0.7113 | 0.7247 | 0.8755 | 0.5471 | 0 | 0.35 s | 47.06 |
| `LAMG_cal3all_agg3_w115` | Family D（caliber-3，`max_agg=3`） | 0.7142 | 0.7549 | 0.8813 | 0.5472 | 0 | 0.55 s | 46.91 |
| `SA_t08_rcmssor_g` | Family B（SA-AMG + RCM-SSOR $\omega=1.00$） | 0.7249 | 0.7200 | 0.7535 | 0.6963 | 0 | 0.18 s | 46.34 |
| `SA_t15_rcmssor115_g` | Family B（SA-AMG $\theta=0.15$） | 0.7448 | 0.7085 | 0.7704 | 0.7193 | 0 | 0.47 s | 45.29 |
| `LAMG_cal3std_w115_t10` | Family D（标准档 caliber-3） | 0.7625 | 0.7715 | 0.7582 | 0.7669 | 0 | 0.56 s | 44.35 |
| `LAMG_cal3all_cgs_w115` | Family D（`coarse_gamma_sweep_lv0`） | 0.7780 | 0.7909 | 0.8218 | 0.7343 | 0 | 0.60 s | 43.54 |
| `LAMG_cal3all_elim2_w115` | Family D（度 $\le 2$ 独立集消元） | 0.7796 | 0.7932 | 0.8218 | 0.7374 | 0 | 0.56 s | 43.45 |
| `LAMG_cal3all_cgs_w125` | Family D（`coarse_gamma_sweep_lv0`，$\omega=1.25$） | 0.7846 | 0.7966 | 0.8233 | 0.7460 | 0 | 0.64 s | 43.19 |
| `LAMG_cal3all_stg_w115` | Family D（`sweep_then_gamma`） | 0.7926 | 0.8092 | 0.8428 | 0.7423 | 0 | 0.65 s | 42.77 |
| `LAMG_cal3all_w115_t10` | Family D（caliber-3，$\omega=1.15$） | 0.8011 | 0.8098 | 0.8580 | 0.7443 | 0 | 0.57 s | 42.32 |
| `LAMG_cal3all_w125_t05` | Family D（caliber-3，$\omega=1.25$） | 0.8028 | 0.8029 | 0.8452 | 0.7604 | 0 | 0.61 s | 42.23 |
| `Notay_t15_rcm115` | Family C（Notay AGMG，$\theta=0.15$） | 0.9618 | 0.9599 | 0.9428 | 0.9808 | 0 | 0.13 s | 33.83 |
| `LAMG_cal3all_cheb2` | Family D（Chebyshev $k=2$） | 0.9891 | 1.0182 | 1.0039 | 0.9744 | 0 | 0.56 s | 32.39 |
| `Notay_t25_rcm115` | Family C（Notay AGMG，$\theta=0.25$，$\omega=1.15$） | 1.0035 | 1.0315 | 1.0035 | 1.0036 | 0 | 0.13 s | 31.63 |
| `Notay_t25_rcm100` | Family C（Notay AGMG，RCM $\omega=1.00$） | 1.0065 | 1.0353 | 1.0039 | 1.0092 | 0 | 0.13 s | 31.47 |
| `LAMG_cal3all_cheb3` | Family D（Chebyshev $k=3$） | 1.0065 | 1.0353 | 1.0039 | 1.0092 | 0 | 0.64 s | 31.47 |
| `Notay_t25_ssor100` | Family C（Notay AGMG，原序 SSOR） | 1.0103 | 1.0401 | 1.0082 | 1.0123 | 0 | 0.13 s | 31.28 |
| `SA_t08_cheb2_g` | Family B（SA-AMG + Chebyshev $k=2$） | 1.1413 | 1.1340 | 1.0039 | 1.2788 | 2 | 0.41 s | 24.36 |
| `RS_t25_rcmssor_g` | Family A（Ruge–Stüben + RCM-SSOR + $\gamma$） | 1.1460 | 1.1266 | 0.9172 | 1.3748 | 0 | 0.24 s | 24.11 |
| `RS_t25_ssor_v` | Family A（Ruge–Stüben + SSOR V-cycle） | 1.2715 | 1.2504 | 1.0597 | 1.4832 | 0 | 0.26 s | 17.49 |

- **胜出配置（冻结为 `r1/strong`）**：`LAMG_cal2std_w115_t10`（$K=4$ 弛豫测试向量 + 余弦平方亲和力聚合 + SOC 否决 $\tau_{\mathrm{soc}}=0.10$ + `max_agg=4` + 瘦预算首层 caliber-1 / 其余层及标准档 caliber-2 $\ell_1$-Jacobi 调和光顺 $\omega_P=0.75$ + RCM 重排 SSOR $\omega=1.15$ + 预算内 $\gamma$-cycle 与光顺次数升级）。
  - 36 公开例均值：$W_{36} = \mathbf{0.6556}$（`samples` 12 例 `0.6267`，`public` 24 例 `0.6700`；`lean` `0.7641`，`standard` `0.5471`；0 失败，最长求解墙钟 `0.37 s` $\ll 15.0\text{ s}$），较弱参照 $U_{36} = \mathbf{1.6027}$ 降低 0.947 个数量级（平均条件数降低 8.85 倍）。
  - 分族均值（`lean` / `standard`）：`aniso_swirl_2d` 0.675 / 0.472、`jump_coeff_3d` 0.612 / 0.432、`spe10_channel_2d` 0.904 / 0.530、`stretched_graded_2d` 0.820 / 0.551、`swcddm_hubs_graph` 0.845 / 0.765、`cutcell_neumann_2d` 0.727 / 0.532。
