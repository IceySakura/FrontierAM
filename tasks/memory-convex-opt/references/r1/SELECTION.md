# memory-convex-opt v1：r1 强参照的选择规则（2026-12-02，先于任何调参运行写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）与 `docs/DUAL_TASK_SOP.md` G3 关卡。强参照全部采用已发表的人类非光滑凸优化与矩阵草图文献方法，严格遵守每例的持久化字节内存上限 `M_bytes`（每步 `len(state) <= M_bytes`），仅在 36 个公开例（`samples` 12 + `public` 24）上穷举选出单一固定配置；`data/private`（72 例）绝对不参与调参或选型。

## 弱参照（0 分锚点，`r1/weak`）

- 经典投影次梯度法（Projected Subgradient Method，$\eta_t = 1/\sqrt{t}$，跟踪 `x` 与 `x_best`，占 \(16d + 16\) 字节 \(\ll M\)）。

## 强参照候选空间（全部技术均有明确人类文献出处）

1. **Family A — 限内存 Shor r-算法（Shor, *Minimization Methods for Non-Differentiable Functions*, Springer 1985；Kappel & Kuntsevich, *Comput. Optim. Appl.* 2000）**：
   - 将空间扩张矩阵因子化为至多 \(r\) 个单位扩张向量之积 \(B = \prod_{j=1}^r (I + (\beta - 1) v_j v_j^\top)\)（\(\beta = 1/\alpha\)），严格装入 `M_bytes`（减去 `x`、`x_best`、`g_prev` 与标量头后的全部字节）。
   - 参数网格：`dtype ∈ {float64, float32}`（标准存储精度，单精度可多存约 2 倍扩张向量）× `alpha ∈ {1.6, 2.0, 2.5, 3.0}` × 步长日程 `(h0, up, dn) ∈ {(0.25, 1.15, 0.85), (0.35, 1.20, 0.80), (0.50, 1.10, 0.90)}`（24 个配置）。

2. **Family B — 低秩谱截断 / Frequent-Directions 压缩度量 Shor（Shor 1985 + Liberty, KDD 2013 / Ghashami–Liberty–Phillips–Woodruff, SICOMP 2016 Frequent Directions）**：
   - 利用 Shor 对称正定度量 \(H_k = B_k B_k^\top = \gamma_k I - U_k \operatorname{diag}(\lambda_k) U_k^\top\) 的精确秩一收缩更新 \(H_{k+1} = H_k - (1-\beta^2)\frac{(H_k r)(H_k r)^\top}{r^\top H_k r}\)，仅在 `M_bytes` 内存储 \(r\) 个正交特征向量 \(U_k \in \mathbb R^{d\times r}\) 与特征值；每步通过 \((r+1)\times(r+1)\) 精确特征分解压缩回秩 \(r\)，比较两种标准压缩规则：`trunc`（直接谱截断）与 `fd`（Frequent-Directions 收缩，减去最小特征值并吸收进各向同性项）。
   - 参数网格：`dtype ∈ {float64, float32}` × `compress ∈ {trunc, fd}` × `alpha ∈ {1.6, 2.0, 2.5, 3.0}` × `(h0, up, dn) ∈ {(0.25, 1.15, 0.85), (0.35, 1.20, 0.80), (0.50, 1.10, 0.90)}`（48 个配置）。

3. **Family C — 非光滑 L-BFGS（Lewis & Overton, *Math. Program.* 141, 2013）**：
   - 严格在 `M_bytes` 内存储 \(m_L\) 对割线向量 \((s_i, y_i)\)，`dtype ∈ {float64, float32}` × `h0 ∈ {0.2, 0.5}`（4 个配置）。

共 76 个强参照候选配置（外加 1 个弱参照基线）。

## 数据、资源约束与选择目标

- **数据**：仅使用 `versions/v1/data/samples/instances.json`（12 例）与 `versions/v1/data/public/instances.json`（24 例），共 36 例；`data/private`（72 例）不接触。
- **目标**：与正式评分同口径——按 6 族 × 2 内存档等权平均每例对数次优度 \(e_i = \log_{10}(\min(\max(F(\hat x_i)/F(0), 10^{-8}), 1.0)/10^{-8}) \in [0, 8.0]\)，越低越好。
- **硬约束**：
  1. 每步序列化后的 `state` 长度严格 \(\le M_{\text{bytes}}\)；
  2. 冻结为正式提交并在评测镜像（含逐次 `os.fork()` 无状态子进程）下运行时，单例墙钟须 \(\le 24.0\) 秒（30 秒上限的 0.8 倍），0 失败。
- **冻结与标定**：选出 36 个公开例上 \(E_{36}\) 最低且满足约束的配置冻结为 `references/r1/strong/solver.py`，用正式评测器标定 `samples`、`public` 与 `private` 基准。

## 扫描结果（2026-12-02，36 个公开例，耗时 138 s，`sweep_results_public.json`）

全部 77 个配置有效完成，0 失败、0 超内存。

- **弱参照（0 分，`r1/weak`）**：投影次梯度法 \(E_{36} = \mathbf{6.3336}\)（`public` 24 例 6.3185）。
- **胜出配置（第 1 名，冻结为 `r1/strong`）**：`Family B`（低秩谱截断对称度量 Shor），`dtype = float32`，`compress = trunc`，`alpha = 2.0`，`step_sched = (0.35, 1.2, 0.8)`。
  - 36 公开例均值：\(E_{36} = \mathbf{4.3725}\)（`public` 24 例 4.3217；紧内存档 4.5986，次二次内存档 4.1465；最长单例 0.614 s \(\ll 24.0\) s），较弱参照下降 1.96 个数量级，较 `Family A`（FIFO 限内存 Shor，最好 5.5218）下降 1.15 个数量级，较 `Family C`（非光滑 L-BFGS，最好 6.2336）下降 1.86 个数量级。

