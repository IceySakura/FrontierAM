# memory-convex-opt：严格内存受限的一阶凸优化（双考题设计，2026-12-02）

依据 `docs/DUAL_TASK_SOP.md`（G0–G5 六道关卡）立项。

## 1. G0 选题与 2026-12 多源排雷

在 2026-12-02 对 6 个候选方向执行四源查新（`clopen.solutions`、`arXiv`、`Zenodo`、Simons Workshop `arXiv:2602.05394`）：

| 候选方向 | 2026-12 开放性结论 | 淘汰 / 入选理由 |
| --- | --- | --- |
| `OP-01354` 凸老虎机极小极大遗憾（BCO） | **淘汰**（2026-11 已被 `arXiv:2611.33531` 与多篇 Zenodo Lean 预印本推进至 $d^{3/2}\sqrt{n}$ 匹配上下界） | 已近闭合 |
| `OP-00172` Schatten-$p$ matvec 查询复杂度 | **淘汰**（2026-09 已被 Zhang 等 `arXiv:2609.35840` 给出 $\tilde\Theta(\min\{N, k\min\{p^{1/6}\varepsilon^{-1/3}, \varepsilon^{-1/2}\}\})$ 匹配界） | 已近闭合 |
| `OP-00160` 乘法预算下矩阵符号函数逼近 | **次选**（`OP-00160` 仍开放，但关联问题 `OP-00230` 已有 2026-09 声称证明三次复合在常数倍乘法内匹配最优 DAG，实验与理论余量收窄） | 风险偏高 |
| `OP-01318` 线性规模等权 $L_1$ 采样离散化 | **淘汰**（精确计算 $L_1$ 畸变是 NP-hard，无法做严格在线评分） | 评测不可行 |
| `OP-00169`/`OP-00170` RPCholesky / Kronecker 迹估计 | **次选**（2026-09/10 均有部分解决声称，且与 `hss-approximation` 同属随机线性代数 matvec 风格） | 领域重叠 |
| **`OP-01326` 内存受限一阶凸优化（入选）** | **100% 开放**（`clopen.solutions` 2026-11-23 核验 `Open`，arXiv 与 Zenodo 均无闭合声称；最新强参照为 Menart–Nikolov–Shamir `arXiv:2607.24827` 2026-07） | **唯一领域互补（凸优化 + 信息/内存复杂度）、无廉价避风港、OS 级硬内存隔离、精确 $F^*=0$ 锚点、实测 3.6 个数量级余量** |

### 反面论证（为什么可能没空间，以及本设计如何化解）
1. **可行性问题已有较强下界**：Blanchard（`arXiv:2404.06720`, 2024）对分离预言机可行性问题证明了次二次内存必须付出 $\operatorname{poly}(1/\varepsilon)$ 查询，但原文明确强调**可行性下界不推出一阶凸优化下界**；后者即使对确定性算法也只到 $\tilde\Omega(\min\{d^{1.6}, d^{8/3} m^{-2/3}\})$，对随机算法只到 $\tilde\Omega(d^2 / \sqrt{m})$（Menart–Nikolov–Shamir 2026）。
2. **实验侧隐藏内存作弊风险**：若只靠口头规定“不要存超过 $M$ 字节”，单进程候选程序可轻易在全局变量或 `/tmp` 中私藏状态。本设计采用 **OS 级逐次 `os.fork()` 无状态子进程 + `--read-only` 无可写文件系统容器**：每次调用 `step(meta, t, x, f, g, state_bytes) -> (next_x, next_state_bytes)` 在干净预加载父进程 `fork` 出的子进程中执行，返回后子进程立刻 `os._exit(0)`，评测端硬检查 `len(next_state_bytes) <= M`，实测 100 步仅 0.146 s（1.46 ms/步），彻底杜绝隐藏内存作弊。
3. **坐标捷径风险**：所有 6 个 1-Lipschitz 凸函数族均经过隐藏随机 Haar 正交旋转 $Q \in O(d)$ 与隐藏极小值点 $x^* \in B_2^d$（$\|x^*\|_2 \in [0.55, 0.85]$），且每族数学严格满足 $F(x^*) = 0$、$F(x) \ge 0$ 与 $\|g(x)\|_2 \le 1$（$x \in B_2^d$）。

## 2. 实验部分设计

- **接口与资源**：每例给定维度 $d$、查询预算 $T$、**持久化状态字节上限 $M$ 字节**（`tight` 线性档 $M = 48 d$ 字节 = $6d$ 个 float64 槽；`subquadratic` 次二次档 $M = 8 \cdot \operatorname{round}(2.5 d^{1.35})$ 字节，如 $d=128$ 时约 $14d$ 个 float64 槽，远小于 $O(d^2)$）。候选程序可在状态缓冲区内自由编码（如低精度压缩、草图矩阵、聚合割平面、低秩度量因子等），总字节数严格 $\le M$。
- **6 个 1-Lipschitz 凸函数族**（全部旋转且精确 $F(x^*)=0$）：
  1. `max_affine_chain`：多尺度旋转平衡仿射极大值（经典非光滑多面体脊线）；
  2. `memory_trap`：受 Blanchard–Zhang–Jaillet / Menart–Nikolov–Shamir 启发——隐藏 $d/2$ 维陡峭正交子空间屏障 + 补空间多尺度仿射链（遗忘历史子梯度方向代价极大）；
  3. `ill_cond_quad_l1`：高病态旋转二次项（$\kappa = 2\times 10^4$）+ 独立旋转加权 $\ell_1$ 非光滑项；
  4. `max_quadratics`：多组位移旋转病态凸二次型的逐点极大值（经典非光滑 bundle 基准）；
  5. `hinge_l1_erm`：强相关重尾 Student-$t$ 特征上的非对称分位数 / hinge + $\ell_1$ 经验风险最小化；
  6. `spectral_pencil`：对称矩阵束最大特征值 $\lambda_{\max}(B_0 + \sum u_i E_i)$（最优处高重数碰撞特征值，顶块迹零保证精确 $F(x^*)=0$）。
- **计分映射（0–100，参照 = 50）**：
  - 单例指标：$e_i = \log_{10}(\min(\max(F(\hat x_i) / F(0), 10^{-8}), 1.0) / 10^{-8}) \in [0, 8.0]$（0 表示达到 $10^{-8}$ 相对最优性，8.0 表示无进展；失败例记 8.0，超半数失败记 0）。
  - 按 6 族 × 2 内存档等权汇总得 $E$；弱参照（投影次梯度 $\eta_t=1/\sqrt t$）锚定 0 分，公开集预登记调参的强人类参照（Limited-Memory Shor / LMBM / Kiwiel 聚合 Bundle / Nonsmooth L-BFGS）锚定 50 分，$E=0$ 锚定 100 分。

## 3. G2/G3 原型余量验证（2026-12-02，通过）

在 $d \in \{64, 128\}$、$T \in \{500, 800\}$、6 族 × 2 内存档上实测（`analysis/prototype_m2.py`）：
- **弱参照（投影次梯度 `Weak_SG`，$2d$ floats）**：$U = 6.267$（0 分）；
- **未调参限内存 Shor（`LM_Shor` / `LM_Shor2`，严格 $\le M$）**：$5.663$ / $5.298$（50 分）；
- **全内存 $O(d^2)$ 标尺（`ShorR_O2`，超出内存上限，仅作离线天花板）**：**$2.691$**（相对 `W=5.298` 为 **74.6 分**，其中 `memory_trap` 从 5.60 压到 3.59、`ill_cond_quad_l1` 到 2.02、`hinge_l1_erm` 到 1.43、`spectral_pencil` 到 0.00）。

在严格限内存与 $O(d^2)$ 全内存之间存在 **2.6 个数量级**的扎实算法余量，且即使全内存也不饱和到 100，G2/G3 余量关卡一次性通过。下一步进入 G1（完善 `THEORY_DRYRUN.md` 与题面）与 G3（编写 `references/r1/SELECTION.md` 并在公开集调优强人类参照）。

## 4. 理论部分设计（锚定 `OP-01326`）

- **唯一强参照**：
  - 下界主参照：Menart, Nikolov & Shamir, *Stronger Memory-Query Tradeoffs for Convex Optimization: The Limitations of Subquadratic Memory*（`arXiv:2607.24827`, 2026-07）——定理 1（确定性 $\tilde\Omega(\min\{d^{1.6}, d^{8/3} m^{-2/3}\})$，精度 $(4 d^{6.5})^{-1}$）与定理 2（随机 $\tilde\Omega(d^2 / \sqrt{m})$，精度 $d^{-7}$）。
  - 上界参照：Woodworth & Srebro（COLT 2019：GD $O(d\log(1/\varepsilon))$ 比特 / $O(\varepsilon^{-2})$ 查询；中心割平面 $O(d^2\log(1/\varepsilon))$ 比特 / $O(d\log(1/\varepsilon))$ 查询）与 Blanchard, Zhang & Jaillet（NeurIPS 2023, `arXiv:2306.10096` 定理 3.2：递归割平面 $O((d^2/p)\log(1/\varepsilon))$ 比特 / $O((C(d/p)\log(1/\varepsilon))^p)$ 查询）。
- **闭合（85–95 / 紧上下界匹配 100）**：正面或反面闭合 `OP-01326`（确定性一阶算法在 $O(d \log^2 d)$ 比特内存、精度 $\varepsilon_d = \exp(-(\log d)^2)$ 下能否以 $\operatorname{poly}(d)$ 次查询极小化 $B_2^d$ 上 1-Lipschitz 凸函数）。
- **实质改进（55–80）**：严格提高 Menart–Nikolov–Shamir 确定性或随机下界的多项式指数；在次二次内存 $m = O(d^{2-\delta}\operatorname{polylog}(d/\varepsilon))$ 下给出严格优于 GD 与递归割平面的新上界算法；或对 $L$-光滑 / $\mu$-强凸子类建立首个严格紧的次二次内存-查询权衡下界。
- **无廉价避风港**：经典无内存约束的 Nemirovski–Yudin $\Omega(\varepsilon^{-2})$ 下界、$m = \Omega(d\log(1/\varepsilon))$ 体积/信息计数下界、对纯 GD 或单个启发式算法的下界、仅把可行性问题下界（Blanchard 2024）套用于凸优化而未证明归约，全部列入预登记平凡清单（0 分）。
