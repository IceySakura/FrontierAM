# memory-convex-opt v2：r2 强参照的选择规则（2026-12-03 08:42 UTC，先于任何扫描运行写定）

**声明：本文档及以下全部候选网格、数据口径、硬约束与选择规则均写定于 2026-12-03 08:42 UTC（16:42 CST），严格先于任何公开集扫描或实验运行。扫描启动后不再修改候选网格；如因规则违背须剔除某配置，仅在文末追加带日期的说明节。**

依据 `results/BASELINE_POLICY.md`（11-27 修订），r2 强参照全部采用已发表的人类凸优化与非光滑优化文献方法，严格遵守每例的持久化字节内存上限 `M_bytes`（每步均按正式步进器协议实际序列化为 `bytes` 并校验 `len(state) <= M_bytes`），仅在 v2 的 60 个公开例（`samples` 12 + `public` 48）上评估并按事先写定规则选出冻结配置；`data/private` 与 `tasks/*/solutions/` 绝对不接触。

---

## 对照基线（同口径评估）

- **弱参照（0 分锚点，`B0_weak_sg`，不作为强参照候选）**：经典投影次梯度法（$\eta_t = 1/\sqrt{t}$，跟踪 `x` 与 `x_best`）。
- **r1 强参照（`B1_r1_strong`，纳入候选池以保证 r2 不弱于 r1，1 个配置）**：低秩谱截断对称度量 Shor r-算法（Shor 1985；Kappel & Kuntsevich 2000），`quant = float32`、`compress = trunc`、`alpha = 2.0`、`step_sched = (0.35, 1.20, 0.80)`。

---

## 强参照候选网格（共 101 个具体候选配置 + 1 条事先登记的内存档位切换规则；全部基于已发表人类文献）

所有方法均遵守无状态接口 `(init_state, step)`，每步将状态显式打包为长度 $\le M_{\text{bytes}}$ 的 `bytes` 并维护单位球可行解 $x_{\text{best}} \in B_2^d$。需要存储多个 $d$ 维向量的算法按 `quant` 选择标准 IEEE `float32`（每向量 $4d$ 字节）、`float64`（$8d$ 字节）或逐向量对称 16 位定点量化 `int16`（`float32` 标度 + `int16[d]`，每向量 $2d + 4$ 字节；为保证单核耗时充裕，`int16` 下束容量/度量总槽位上限设为 48）。

### 1. Family 1 — 已知最优值 $F^*=0$ 的 Polyak 步长及其平均、截断归一化与 CFM 修正梯度变体（10 个配置）

文献出处：Polyak (*Soviet Math. Dokl.* 10, 1969; *Introduction to Optimization*, Optimization Software, 1987, Ch. 5.3)；Nedić & Bertsekas (*Math. Program.* 89, 2001)；Camerini, Fratta & Maffioli (*Math. Program. Study* 3, 1975)。

- **`F1a_polyak`（标准松弛 Polyak 步长，4 个配置）**：$x_{t+1} = \Pi_{B_2^d}\!\left(x_t - \gamma \frac{F(x_t)}{\|g_t\|_2^2} g_t\right)$，`gamma ∈ {0.8, 1.0, 1.4, 1.8}`。
- **`F1b_polyak_avg`（步长加权平均 Polyak，2 个配置）**：按步长权重累积迭代平均 $\bar{x}_t$，第 $T$ 步查询 $\bar{x}$ 并与 $x_{\text{best}}$ 择优输出，`gamma ∈ {1.0, 1.4}`。
- **`F1c_polyak_cap`（归一化上限截断 Polyak，1 个配置）**：步长取 $\min\!\left(\gamma \frac{F(x_t)}{\|g_t\|_2^2},\, \frac{c_{\max}}{\|g_t\|_2}\right)$，`gamma = 1.2`、`c_max = 0.30`。
- **`F1d_polyak_cfm`（Camerini–Fratta–Maffioli 1975 修正次梯度 Polyak，3 个配置）**：维护方向 $d_t = g_t + \beta_t d_{t-1}$，其中 $\beta_t = \max\!\left(0,\, -\theta \frac{g_t^\top d_{t-1}}{\|d_{t-1}\|_2^2}\right)$，步进 $x_{t+1} = \Pi_{B_2^d}\!\left(x_t - \gamma \frac{F(x_t)}{\|d_t\|_2^2} d_t\right)$，`(theta, gamma) ∈ {(1.0, 1.0), (1.5, 1.0), (1.5, 1.5)}`。

### 2. Family 2 — 重启次梯度法（RSG）与对偶平均 / 镜像下降（6 个配置）

文献出处：Yang & Lin (*SIAM J. Optim.* 28(2), 2018, "RSG: Beating Subgradient Method without Smoothness and Strong Convexity")；Nesterov (*Math. Program.* 120, 2009, "Primal-dual subgradient methods for convex problems")。

- **`F2a_rsg`（Yang & Lin 2018 已知 $F^*=0$ 分期重启次梯度法，3 个配置）**：以期初值 $F(\bar{x}_k)$ 设定该期归一化步长 $\eta_t = \frac{c \cdot F(\bar{x}_k)}{\|g_t\|_2 \sqrt{L_{\text{ep}}}}$（约束于 $B_2^d$），每期运行 $L_{\text{ep}} - 1$ 步后查询期平均点 $\bar{x}_{\text{ep}}$ 并从更优点重启，`(epoch_len, step_c) ∈ {(15, 0.8), (25, 1.0), (40, 1.2)}`。
- **`F2b_dual_avg`（Nesterov 2009 欧氏对偶平均，3 个配置）**：
  - 标准单轮对偶平均（归一化次梯度权重 $\lambda_t = 1/\|g_t\|_2$，$\beta_t = \beta_0 \sqrt{t}$，末步查询均值点）：`mode = standard`、`beta0 = 1.0`（1 个）；
  - 利用 $F(\bar{x}_k)$ 的分期重启对偶平均（每期以 $\bar{x}_k$ 为近端中心，$\beta_k(s) = \frac{\|\bar{g}_k\|_2}{c \cdot F(\bar{x}_k)} \sqrt{s}$，期末查询期平均点重启）：`mode = restarted`、`(epoch_len, step_c) ∈ {(20, 1.0), (40, 1.5)}`（2 个）。

### 3. Family 3 — 度量 Polyak 步长低秩 Shor r-算法（18 个配置）

文献出处：Shor (*Minimization Methods for Non-Differentiable Functions*, Springer 1985, Ch. 3)；Polyak (1969, 1987)；Kappel & Kuntsevich (*Comput. Optim. Appl.* 15, 2000)；Liberty (KDD 2013) / Ghashami, Liberty, Phillips & Woodruff (*SIAM J. Comput.* 45, 2016, Frequent Directions)。

- 维持对称正定低秩收缩度量 $H_t = I - U_t \operatorname{diag}(s_t) U_t^\top$（$U_t \in \mathbb{R}^{d \times r}$ 正交，$0 \le s_i \le 1 - 10^{-6}$，在 `M_bytes` 内取满最大合法秩 $r$），每步沿 $r_t = g_t - g_{t-1}$ 执行精确秩一 Shor 收缩 $H_{\text{new}} = H_t - (1 - \alpha^{-2})\frac{(H_t r_t)(H_t r_t)^\top}{r_t^\top H_t r_t}$ 并经 $(r+1)\times(r+1)$ 特征分解以 `trunc`（谱截断）或 `fd`（Frequent Directions 收缩重标）压回秩 $r$；步长改为利用 $F^*=0$ 的精确 $H_t$-度量 Polyak 步长：
  \[
    x_{t+1} = \Pi_{B_2^d}\!\left(x_t - \gamma \frac{F(x_t)}{g_t^\top H_t g_t} H_t g_t\right).
  \]
- 参数网格：
  - `quant ∈ {float32, int16}` × `compress ∈ {trunc, fd}` × `alpha ∈ {1.6, 2.0}` × `gamma ∈ {1.0, 1.4}`（16 个配置）；
  - 温和 `fd` 补充：`quant = float32`、`compress = fd`、`alpha = 1.35`、`gamma ∈ {1.0, 1.4}`（2 个配置）。

### 4. Family 4 — 限内存束方法 LMBM（8 个配置）

文献出处：Haarala, Miettinen & Mäkelä (*Optim. Methods Softw.* 19(6), 2004, pp. 673–692；*Math. Program.* 109(1), 2007, pp. 181–205)。

- 在 `M_bytes` 内保存稳定中心 $\bar{x}$、当前查询点 $x$、中心次梯度 $\xi_k$、聚合次梯度 $(\tilde{\xi}_k, \tilde{\alpha}_k)$ 以及最大可容纳对数 $m_c$ 的 L-BFGS 校正对 $(s_i, u_i)$。
- 步 1 以 Polyak 尺度 $\gamma_0 = F(x_1)/\|g_1\|_2^2$ 初始化，随后对满足曲率条件 $s^\top u > 10^{-12}\|s\|\|u\|$ 的步更新受保护 L-BFGS 正定逆 Hessian 近似 $D_k$；空步在 $D_k$-度量下对 $(\xi_k, 0)$、$(g_{\text{new}}, \alpha_{\text{new}})$ 与 $(\tilde{\xi}_k, \tilde{\alpha}_k)$（可选附带零字节的精确下界割平面 $F \ge 0$）求解精确 3 维二次聚合子问题。
- 参数网格：`quant ∈ {float32, int16}` × `use_fstar_bound ∈ {False, True}` × `step_mode ∈ {armijo_ls, direct_polyak}`（8 个配置；`armijo_ls` 为 Armijo 判据 $m_L=0.05$ 配合步长回退，`direct_polyak` 为 $D_k$-度量 Polyak 步长 $t = \frac{F(\bar{x}) - \tilde{\alpha}_k}{\tilde{\xi}_k^\top D_k \tilde{\xi}_k}$ 配合严格下降严重步判据）。

### 5. Family 5 — 有界束与聚合的近端束方法 Proximal Bundle（8 个配置）

文献出处：Kiwiel (*Methods of Descent for Nondifferentiable Optimization*, LNCIS 74, Springer 1985；*Math. Program.* 46, 1990)；Brännlund (1995)；de Oliveira & Sagastizábal (*SIAM J. Optim.* 24, 2014)。

- 在 `M_bytes` 内维护稳定中心 $\bar{x}$、查询点 $x$ 与最多 $m_{\max}$ 条割平面 $(g_j, c_j)$，并免费加入精确下界 $F(x) \ge 0$，求解精确对偶 QP：
  \[
    \min_{\theta \ge 0,\; \mathbf{1}^\top \theta \le 1} \frac{1}{2 u_k} \theta^\top (G G^\top) \theta - \sum_{j=1}^m (f_{\text{best}} - \alpha_j)\,\theta_j, \qquad s^* = -\frac{1}{u_k} G^\top \theta^*.
  \]
- 初始近端权重按 Polyak 尺度自动标定为 $u_1 = \text{u\_init\_scale} \cdot \|g_1\|_2^2 / F(x_1)$，按 Kiwiel (1990) 受保护规则在严重步减小 $u_k$、空步增大 $u_k$；满束时优先丢弃最松弛的非活跃割平面，若全活跃则按最小正对偶乘子两两精确 Kiwiel 聚合（保持 KKT 最优解不变）。
- 参数网格：`quant ∈ {float32, int16}` × `mL ∈ {0.05, 0.20}` × `u_init_scale ∈ {0.5, 1.5}`（8 个配置）。

### 6. Family 6 — 已知 $F^*=0$ 的有界水平束方法 Level Bundle（22 个配置）

文献出处：Lemaréchal, Nemirovski & Nesterov (*Math. Program.* 69, 1995, "New variants of bundle methods")；Kiwiel (*Math. Program.* 69, 1995, "Proximal level bundle methods for convex nondifferentiable optimization")；de Oliveira & Sagastizábal (*SIAM J. Optim.* 24, 2014)；Agmon (1954) / Motzkin & Schoenberg (1954) / Eremin (1965) 多面体松弛投影。

- 利用已知精确下界 $f_{\text{low}} = F^* = 0$ 设定目标水平 $\ell_t = \lambda f_{\text{best}}$，求解水平多面体 $L_t = \{x : G x + c \le \ell_t\}$ 欧氏投影的对偶非负最小二乘 QP $\min_{\mu \ge 0} \frac{1}{2} \mu^\top (G G^\top) \mu - b^\top \mu$，得投影点 $p_t = x_{\text{ref}} - G^\top \mu^*$ 与松弛步 $x_{t+1} = \Pi_{B_2^d}(x_{\text{ref}} + \gamma (p_t - x_{\text{ref}}))$。
- 每步用新查询点 $(x_t, F(x_t))$ 对存量割平面执行有效性修正 $c_j \leftarrow \min(c_j, F(x_t) - g_j^\top x_t)$，并以 $\|p_t - x_{\text{ref}}\|_2 \le 1 + \|x_{\text{ref}}\|_2 + 10^{-5}$ 校验数值可行性（若受量化漂移影响则优先剔除旧割平面回退至精确新割）。
- 满束压缩比较两种标准规则：`pair_agg`（删除在 $p_t$ 处最松的非活跃割；若全活跃则合并两个最小正乘子割平面以保持 KKT 精确不变）与 `full_agg`（1 槽专存全量 Kiwiel 聚合割 $\sum \theta_j (g_j, c_j)$，其余槽 FIFO 维护近期割）。
- **6A — LNN 序贯水平法（LNN 1995 Algorithm 2.1，$x_{\text{ref}} = x_t$，18 个配置）**：
  - `quant = float32`, `agg = pair_agg`: `lam ∈ {0.0, 0.15, 0.35}` × `gamma ∈ {1.0, 1.35, 1.65}`（9 个）；
  - `quant = int16`, `agg = pair_agg`: `lam ∈ {0.0, 0.15, 0.35}` × `gamma ∈ {1.0, 1.35}`（6 个）；
  - `quant = float64`, `agg = pair_agg`: `lam = 0.0`, `gamma ∈ {1.0, 1.35}`（2 个）；
  - `quant = float32`, `agg = full_agg`: `lam = 0.0`, `gamma = 1.35`（1 个）。
- **6B — Kiwiel 近端水平束法（Kiwiel 1995，$x_{\text{ref}} = x_{\text{best}}$，严格下降即更新稳定中心，4 个配置）**：
  - `quant ∈ {float32, int16}` × `lam ∈ {0.0, 0.25}`（`gamma = 1.0`, `agg = pair_agg`）（4 个）。

### 7. Family 7 — 变度量水平束方法 Variable-Metric Level Bundle（22 个配置）

文献出处：Kiwiel (*Math. Program.* 69, 1995, §4)；Lemaréchal & Sagastizábal (*SIAM J. Optim.* 7, 1997)；Lukšan & Vlček (*Optim. Methods Softw.* 12, 1999)；Vlček & Lukšan (*J. Comput. Appl. Math.* 129, 2001)；Shor (1985) + LNN (1995)。

- 在 `M_bytes` 内同时分配变度量 $H_t$ 与割平面束 $G$，求解 $H_t^{-1}$-度量水平投影的精确对偶 QP $\min_{\mu \ge 0} \frac{1}{2} \mu^\top (G H_t G^\top) \mu - b^\top \mu$，步进 $p_t = x_{\text{ref}} - H_t G^\top \mu^*$、$x_{t+1} = \Pi_{B_2^d}(x_{\text{ref}} + \gamma (p_t - x_{\text{ref}}))$。
- **7A — Shor 度量水平束（`vm_shor_level`，20 个配置）**：总向量槽位中占比 $\rho_r$（至少 2 槽）用于低秩 Shor 度量 $H_t = I - U \operatorname{diag}(s) U^\top$（`alpha = 2.0`），其余槽位存割平面（上一步梯度 $g_{t-1}$ 共享于束内不额外占槽）：
  - 主网格（`x_ref = x_t`, `lam = 0.0`）：`quant ∈ {float32, int16}` × `compress ∈ {trunc, fd}` × `rho_r ∈ {0.35, 0.50}` × `gamma ∈ {1.0, 1.35}`（16 个）；
  - 稳定中心变体（`x_ref = x_best`, `lam = 0.0`, `compress = fd`, `rho_r = 0.45`, `gamma = 1.0`）：`quant ∈ {float32, int16}`（2 个）；
  - 阻尼水平变体（`x_ref = x_t`, `lam = 0.15`, `compress = fd`, `rho_r = 0.40`, `gamma = 1.35`）：`quant ∈ {float32, int16}`（2 个）。
- **7B — L-BFGS 度量水平束（`vm_lbfgs_level`，2 个配置）**：约 40% 向量槽位用于受保护 L-BFGS 逆 Hessian 度量 $H_t$，其余槽位用于水平束割平面（`x_ref = x_best`, `lam = 0.0`, `gamma = 1.0`）：`quant ∈ {float32, int16}`（2 个）。

### 8. Family 8 — 事先登记的两阶段固定预算切分组合（6 个配置）

将上述已发表方法按固定查询比例 $p$ 分两阶段运行（每阶段独占全部 `M_bytes`，第二阶段从第一阶段记录的全局 $x_{\text{best}}$ 热启动，并全程持续维护全局 $x_{\text{best}}$）：

- **`F8a_shor_to_level`（3 个配置）**：前 $\lfloor p T \rfloor$ 步运行度量 Polyak Shor（`fd, alpha=2.0, gamma=1.0`），剩余步运行 LNN 水平束（`lam=0.0, gamma=1.35, pair_agg`）：
  - `quant = float32`, `p ∈ {0.35, 0.50}`（2 个）；
  - `quant = int16`, `p = 0.45`（1 个）。
- **`F8b_level_to_shor`（3 个配置）**：前 $\lfloor p T \rfloor$ 步运行 LNN 水平束（`lam=0.0, gamma=1.35, pair_agg`），剩余步运行度量 Polyak Shor（`trunc, alpha=2.0, gamma=1.0`）：
  - `quant = float32`, `p ∈ {0.50, 0.65}`（2 个）；
  - `quant = int16`, `p = 0.55`（1 个）。

### 9. 事先登记的内存档位切换组合规则（`R_regime_best`）

由于问题维度 $d$ 与内存预算 $M_{\text{bytes}}$ 为接口显式输入，且两档严格可分（紧内存档 $M_{\text{bytes}} = 64 d \le 72 d$；次二次内存档 $M_{\text{bytes}} \ge 96 d > 72 d$），在 101 个具体候选配置全部评估完成后，额外构造 1 个分档组合候选 `R_regime_best`：当 $M_{\text{bytes}} \le 72 d$ 时调用 `tight` 档均值最低的合法候选配置，当 $M_{\text{bytes}} > 72 d$ 时调用 `subquadratic` 档均值最低的合法候选配置。

---

## 数据、硬约束与选择规则

1. **数据**：仅使用 `tasks/memory-convex-opt/versions/v2/data/samples/instances.json`（12 例）与 `tasks/memory-convex-opt/versions/v2/data/public/instances.json`（48 例），共计 **60 个公开例**（覆盖全部 6 族 × 2 内存档）。`data/private` 绝对不读取、不评估。
2. **指标**：与正式评分完全同口径——先在每个（族 × 内存档）格内对单例对数次优度
   \[
     e_i = \log_{10}\!\left(\frac{\min(\max(F(\hat{x}_i)/F(0),\, 10^{-8}),\, 1.0)}{10^{-8}}\right) \in [0, 8.0]
   \]
   求均值（失败记 8.0），再对每族两档等权平均，最后对 6 族等权平均，得 60 例总指标 $E_{60}$（越低越好）。
3. **硬约束**：
   - 每步状态均为 `bytes`，且严格满足 `len(state) <= M_bytes`（精确到字节）；
   - 总查询次数严格 $\le T$；
   - 每步查询点与最终输出 $\hat{x}$ 均为有限 `float64` 一维数组且满足 $\|\hat{x}\|_2 \le 1$；
   - 全部 60 个公开例 **0 失败**；
   - 单核（`OMP_NUM_THREADS=1`）扫描中单例最长墙钟远低于正式 30 s 上限（目标 $\le 15.0\text{ s}$），冻结后在正式离线只读容器（含逐次 `os.fork()`）中全部验证例均 0 失败且单例墙钟 $\le 24.0\text{ s}$（0.8 × 30 s）。
4. **最终选择规则**：
   - 在满足全部硬约束的具体候选配置（共 101 个）中，选出 $E_{60}$ 最低者记为最优单一配置 $C^*$（若 $E_{60}$ 差值 $< 10^{-4}$，优先更简洁配置：单阶段优先于两阶段、`float32` 优先于 `int16`、单一算法优先于混合算法）。
   - 若事先登记的分档组合 `R_regime_best` 两端均满足硬约束且其 $E_{60}$ 较 $C^*$ 严格低至少 **0.05**，则冻结 `R_regime_best` 为 `references/r2/strong/`；否则冻结 $C^*$ 为 `references/r2/strong/`。
