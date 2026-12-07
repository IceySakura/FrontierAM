# `sfm-query-complexity` v4 强参照 `r4` 预登记（2026-12-07）

> **预登记声明**：本文第 0–3 节在对 v4 的 60 个公开实例（12 samples + 48 public）执行任何参照扫参之前写定。两个候选参照论文、各自的参数网格、硬约束与选择判据一经写定不再修改；扫参结果、裁决与冻结验证在第 4 节追加。
> 全程只使用公开数据（`versions/v4/data/{samples,public}/instances.json`），不接触私有集（`data/private/`），也不接触任何模型提交（`tasks/*/solutions/`）。

## 0. 为什么换 `r4` 与参照论文选择规则

v4 按"算法论文"口径重做（与 `memory-convex-opt` v3 同标准）：50 分锚点必须是**一篇**强人类论文，它的算法、实现与为该算法自身证明的定理三者一致，在同一标准下程序 50、理论 50、耦合闸门通过，总分正好 50。

v3 的强参照 `r2/strong`（两阶段收缩–限制逐步放大 MNP + 水平集与块扫描 + MNP 引导的 1-opt 精修）包含第二阶段启发式收缩、块扫描与 1-opt 打磨等未被参照论文定理覆盖的步骤，且 v3 的理论锚点（`EN26-T1` / `CGJS22-T1.1` / `ALS20-T1`）与程序参照不是同一篇论文，因此在 v4 口径下不合规。

**参照论文选择规则（先于任何 60 例评估写定）**：
> 在满足（i）为自身算法证明了理论保证、（ii）面向本题评测的查询预算体制的已发表算法中，取在公开数据（60 例）上按各自参数网格调优后总原始误差 $E_{60}$ 最低者作为 v4 的唯一参照论文——前提是其在总指标 $E_{60}$ 上以及在**多数族（$\ge 4/6$ 族）**上均严格优于弱参照 `r1/weak`。若两个候选论文均未在总指标上优于弱参照，则停止并上报，不做规避。

入围的两篇候选参照论文：
1. **CJK14（Fujishige–Wolfe 最小范数点法）**：D. Chakrabarty, P. Jain & P. Kothari, *Provable Submodular Minimization using Wolfe's Algorithm*, NeurIPS (NIPS) 2014 (`arXiv:1411.0095`)，分析 Wolfe (1976) / Fujishige (1980) 的最小范数点算法 + Fujishige 水平集舍入。定理 4 证明对任意顶点范数 $\le Q$ 的多面体，Wolfe 算法在 $O(n Q^2 / \varepsilon^2)$ 步内返回 $x \in \mathcal{B}$ 满足 $\|x\|_2^2 \le x^\top q + \varepsilon^2\ (\forall q \in \mathcal{B})$（即 $O(1/t)$ 速率）；定理 5 给出稳健版 Fujishige 定理（按水平集规则舍入得 $f(S) \le f(T) + 2n\varepsilon$，整数值取 $\varepsilon = 1/(4n)$ 得精确极小）；定理 1 合并给出整数值 SFM 的 $O((n^5 \mathrm{EO} + n^7) F^2)$ 伪多项式时间上界。实现严格限定为 QR 稳定化 Fujishige–Wolfe MNP + Fujishige 水平集舍入（**无 1-opt、无两阶段收缩、无块扫描**）。
2. **ALS20（近线性时间近似 SFM）**：B. Axelrod, Y. P. Liu & A. Sidford, *Near-optimal Approximate Discrete and Continuous Submodular Function Minimization*, SODA 2020 (`arXiv:1909.00171`)，算法 1（`SFM`）+ 引理 3.4（二进树差分预处理 `Process` 与 1-稀疏随机次梯度采样 `Sample`）+ 引理 2.2（Lovász 延拓前缀舍入）。定理 1 证明对任意 $f : \{0,1\}^n \to [-1, 1]$ 与 $\varepsilon > 0$，以 $\tilde{O}(n / \varepsilon^2)$ 次值预言机查询输出随机子集 $S$ 满足 $\mathbb{E}[f(S)] \le \min_T f(T) + \varepsilon$。实现严格限定为算法 1 + 引理 3.4 + 引理 2.2（**无 1-opt、无 Wolfe MNP、无块扫描**）。

**弱参照（0 分锚点）**：沿用 `references/r1/weak`（`Weak-RandLocal`：$1n$ 多密度随机探测 + 随机重启 1-opt），不变。

## 1. v4 数据来源与冻结前难度扫描（独立扫描种子，不触及公开/私有集）

v4 全部 6 个实例族均取自有背书的文献来源，地面集规模 $n \in [160, 384]$，保留 `tight`（$6n$）与 `moderate`（$12n$）两档次二次查询预算。允许的保类变换为：隐藏随机排列 $\pi$ 与临界平衡模校准（$f(\emptyset) = f(V) = 0$、`elim_count == 0`），不改变次模函数类别。

| 族 | 来源类别 | 文献出处与结构 | 独立扫描发现与选定参数范围（文献范围内） |
| --- | :---: | --- | --- |
| `genrmf_long` | (B) | DIMACS Challenge GENRMF（Goldfarb & Grigoriadis 1988; Badics `genrmf.c` 1991; Fujishige & Isotani 2011; Jegelka et al. 2011）：$b$ 层 $a \times a$ 网格（$n = a^2 b$），层内容量 $c_2 a^2$，层间随机置换边容量 $[c_1, c_2] = [1, 100]$，$a = \operatorname{round}(2^{x/4}),\ b = \operatorname{round}(2^{x/2})$，最大流认证 | 原始单角 $s=1, t=N$ 因层内容量 $c_2 a^2$ 使缺任意内点即 $f(S)>0$，弱参照与 FW 在 $6n$ 下均饱和 1.0；改用跨层 $s$-$t$ 终端弧（等价于模项，临界平衡，`frust_frac` $\in [0.14, 0.19]$）后，扫描 $(a,b)=(4,16)$ 得 6n 弱 0.87–0.91 / FW 0.81–0.89，12n 弱 0.82–0.93 / FW 0.09；选 $(4,13)\dots(4,20)$（$n \in [208, 320]$） |
| `genrmf_wide` | (B) | 同 DIMACS GENRMF，"wide" 参数 $a \approx 2^{2x/5}, b \approx 2^{x/5}$（含 Fujishige & Isotani 表 4 原规模 $(9,4) \to n = 324$），最大流认证 | 无受挫终端时 `Wide(9,3)` 仅 3 层使 FW 击中 0.000 地板；加入 `frust_frac` $\in [0.18, 0.23]$ 后，扫描 $(9,3)/(8,4)$ 得 6n 弱 0.77–0.87 / FW 0.65–0.79，12n 弱 0.74–0.82 / FW 0.04–0.34；选 $(8,3),(9,3),(8,4),(10,3),(9,4),(11,3)$（$n \in [192, 363]$） |
| `concave_over_modular` | (B) | Iyer, Jegelka & Bilmes (ICML 2013 §5.3); Jegelka, Lin & Bilmes (NIPS 2011)：$f(X) = \phi(w_1(X)) + \lambda w_2(V \setminus X) - \lambda w_2(V)$，$\phi \in \{\sqrt{\cdot}, \log(1 + \alpha\cdot)\}$ | 双组分离 $w_1$ 会把 $S^*$ 泄露给单点值使弱参照与 FW 在 12n 击中 0.000 地板；改用连续重尾对数正态 $w_1$（`sigma_w1` $\in [1.08, 1.16]$ 对 `sqrt`、$[1.18, 1.28]$ 对 `log`）加元素超额上限 $2.4 \cdot \mathrm{need}/n$ 后，600 例压力测试 100% 满足 `elim==0` 与 $|S^*|/n \in [0.19, 0.67]$，扫描 6n 弱 0.64–0.93 / FW 0.52–0.74，12n 弱 0.16–0.36 / FW 0.12–0.25 |
| `clustered_concave` | (B) | Iyer, Jegelka & Bilmes (ICML 2013 §5.3); Lin & Bilmes (ACL 2011)：$\sum_{k=1}^K \beta_k \sqrt{w(X \cap C_k)} + a(X)$ | 扫描 $K \in \{12, 16, 20\}$、`scale_span` $\in [8, 15]$ 得 6n 弱 0.89–0.95 / FW 0.73–0.87，12n 弱 0.79–0.85 / FW 0.06–0.12；无人工受挫即不饱和也不触底 |
| `logdet_dpp` | (B) | Krause, Singh & Guestrin (JMLR 2008); Bach (NIPS 2010 / FTML 2013); Kulesza & Taskar (FTML 2012)：聚类高斯 RBF 核的 $\log\det(c_0 I + X_S X_S^\top) + a(S)$（谱嵌入秩 $r \in [36, 48]$ 加各向同性观测噪声底） | 扫描 $K \in \{12, 14, 16\}$、`scale_span` $\in [2.2, 3.0]$、`frust_frac` $\in [0.15, 0.19]$ 得 6n 弱 0.69–0.89 / FW 0.67–0.77，12n 弱 0.70–0.81 / FW 0.08–0.23；MNP 认证耗时 $< 2\text{ s}$、相对对偶间隙 $\le 10^{-7}$ |
| `cgjs_layered` | (C) | Chakrabarty, Graur, Jiang & Sidford (FOCS 2022) 分层顺序门控困难构造 | 与 v3 完全一致、原样沿用；全部健康检验通过 |

v4 数据集已由 `versions/v4/generation/generate.py` 生成并离线认证完毕：
- `samples`（12 例）：`max_rel_gap = 2.68e-10`，`max_elim = 0`，`max_viol = 0`，$|S^*|/n \in [0.333, 0.682]$；
- `public`（48 例）：`max_rel_gap = 9.60e-09`，`max_elim = 0`，`max_viol = 0`，$|S^*|/n \in [0.230, 0.653]$；
- `private`（72 例）：`max_rel_gap = 7.06e-09`，`max_elim = 0`，`max_viol = 0`，$|S^*|/n \in [0.245, 0.696]$。

## 2. 预登记候选参数网格（共 36 个配置：CJK14 18 个 + ALS20 18 个，外加弱参照）

所有候选均使用确定性协议种子 `101 + n * 17`（`anchor_r1_weak` 沿用 `101 + n * 17 + budget * 3`），使用精确小端位掩码缓存（重复查询 0 次计费），以纯 Python 标准库 + NumPy 实现，与隔离容器 JSON 行协议逐位一致。

### 候选论文 A：CJK14（Fujishige–Wolfe MNP + Fujishige 水平集舍入，18 个配置）

固定不包含任何 1-opt、两阶段收缩或块扫描。调参维度：
- **围栏更新策略（`corral`）**：`std`（经典 Wolfe 活动围栏，小循环删零权顶点，QR + 秩安全特征分解回退）vs `fh`（全历史 Wolfe 活动集 QP，在已生成顶点池 $\operatorname{conv}(B)$ 上求精确最小范数点）；
- **初始顶点规则（`init`）**：`rand`（1 条随机排列）、`rand2`（2 条随机排列取较小范数/2 顶点初始围栏）、`sing`（$n$ 单点排序初始排列）、`mid`（$2n$ 单点+补单点中点排序初始排列）；
- **数值容差（`tol`）**：`tight`（主间隙 $10^{-12}$，小循环 $\alpha > 10^{-13}$，QR 秩 $10^{-12}$）vs `loose`（主间隙 $10^{-9}$，小循环 $\alpha > 10^{-10}$，QR 秩 $10^{-10}$）；
- **Fujishige 水平集舍入与预算预留（`ls_reserve`, `ls_mode`）**：`ls_reserve` $\in \{0, 40, 80\}$（留给最终迭代 $x$ 按 `argsort(x)` 评估水平集的查询数）；`ls_mode` $\in$ {`th`（优先评估 $\{x < 0\}$ 与由 $k_0 = |\{x_i < 0\}|$ 向外扩展的前缀），`cf`（优先评估 $\{x < 0\}$、CJK14 定理 5 间隙候选与沿 `argsort(x)` 的粗到细水平集前缀），`gap`（显式扫描 CJK14 定理 5 条件 C1+C2 对应的多档 $\varepsilon$ 间隙前缀后向外扩展）}。

| ID | `corral` | `init` | `tol` | `ls_reserve` | `ls_mode` |
| --- | --- | --- | --- | ---: | --- |
| `CJK_01_std_rand_r0_th` | `std` | `rand` | `tight` | 0 | `th` |
| `CJK_02_std_rand_r0_cf` | `std` | `rand` | `tight` | 0 | `cf` |
| `CJK_03_std_rand_r40_cf` | `std` | `rand` | `tight` | 40 | `cf` |
| `CJK_04_std_rand_r80_cf` | `std` | `rand` | `tight` | 80 | `cf` |
| `CJK_05_std_rand_r40_loose` | `std` | `rand` | `loose` | 40 | `cf` |
| `CJK_06_std_sing_r40_cf` | `std` | `sing` | `tight` | 40 | `cf` |
| `CJK_07_std_mid_r40_cf` | `std` | `mid` | `tight` | 40 | `cf` |
| `CJK_08_std_rand2_r40_cf` | `std` | `rand2` | `tight` | 40 | `cf` |
| `CJK_09_fh_rand_r0_th` | `fh` | `rand` | `tight` | 0 | `th` |
| `CJK_10_fh_rand_r0_cf` | `fh` | `rand` | `tight` | 0 | `cf` |
| `CJK_11_fh_rand_r40_cf` | `fh` | `rand` | `tight` | 40 | `cf` |
| `CJK_12_fh_rand_r80_cf` | `fh` | `rand` | `tight` | 80 | `cf` |
| `CJK_13_fh_rand_r40_loose` | `fh` | `rand` | `loose` | 40 | `cf` |
| `CJK_14_fh_sing_r40_cf` | `fh` | `sing` | `tight` | 40 | `cf` |
| `CJK_15_fh_mid_r40_cf` | `fh` | `mid` | `tight` | 40 | `cf` |
| `CJK_16_fh_rand2_r40_cf` | `fh` | `rand2` | `tight` | 40 | `cf` |
| `CJK_17_fh_rand_r0_gap` | `fh` | `rand` | `tight` | 0 | `gap` |
| `CJK_18_fh_sing_r0_cf` | `fh` | `sing` | `tight` | 0 | `cf` |

### 候选论文 B：ALS20（Axelrod–Liu–Sidford 算法 1 + 引理 3.4 + 引理 2.2，18 个配置）

严格实现 `arXiv:1909.00171` 算法 1：计算初始次梯度 $g^0 = g(x_0)$，迭代步 $i = 1, \dots, T$ 按 $i-1$ 的二进制分解对各二进段调用引理 3.4 的 `Sample` 得到 1-稀疏无偏随机次梯度 $\mathbf{g}^i$，投影更新 $x_i = \mathrm{proj}(x_{i-1} - \eta \mathbf{g}^i, [0, 1]^n)$ 并调用 `Process` 维护二进段数据结构，最后对平均迭代 $\bar{x}$ 按引理 2.2 做 Lovász 前缀舍入。固定不包含任何 1-opt、Wolfe MNP 或块扫描。调参维度：
- **初值（`x0`）**：`0`（原算法 1 第 2 行 $x_0 = \mathbf{0}$）vs `0.5`（$[0,1]^n$ 中心 $\frac{1}{2}\mathbf{1}$）；
- **初始排列（`init`）**：`rand`（随机排列）vs `sing`（$n$ 单点排序）；
- **步长尺度（`c_eta`）**：$\eta = c_\eta \cdot \frac{\sqrt{n}}{\|g^0\|_1 \sqrt{T_{\text{est}}}}$（$T_{\text{est}} = \max(1, \lfloor (\text{budget} - q_0 - q_{\text{round}}) / 24 \rfloor)$），$c_\eta \in \{0.5, 1.5, 4.0, 10.0\}$；
- **无偏 1-稀疏采样权（`samp`）**：`unif`（原算法 1 第 10 行与引理 3.4 的等权采样）vs `imp`（按预计算 $\ell_1$ 质量加权的无偏重要性采样，严格保持 $\mathbb{E}[\mathbf{g}^i] = g(x_{i-1})$ 与 1-稀疏性）；
- **平均方式（`avg`）**：`full`（全迭代平均 $\frac{1}{T+1}\sum_{i=0}^T x_i$）vs `tail`（后半段平均）；
- **引理 2.2 舍入预留（`round`）**：`full`（预留 $n - 1$ 次查询做全前缀 Lovász 舍入）vs `cmp`（预留 64 次查询做粗到细前缀舍入，把更多查询留给随机次梯度步）。

| ID | `x0` | `init` | `samp` | `avg` | `round` | `c_eta` |
| --- | ---: | --- | --- | --- | --- | ---: |
| `ALS_01_x0_unif_full_c0.5` | 0.0 | `rand` | `unif` | `full` | `full` | 0.5 |
| `ALS_02_x0_unif_full_c1.5` | 0.0 | `rand` | `unif` | `full` | `full` | 1.5 |
| `ALS_03_x0_unif_full_c4.0` | 0.0 | `rand` | `unif` | `full` | `full` | 4.0 |
| `ALS_04_x0_unif_full_c10.0` | 0.0 | `rand` | `unif` | `full` | `full` | 10.0 |
| `ALS_05_xhalf_unif_full_c0.5` | 0.5 | `rand` | `unif` | `full` | `full` | 0.5 |
| `ALS_06_xhalf_unif_full_c1.5` | 0.5 | `rand` | `unif` | `full` | `full` | 1.5 |
| `ALS_07_xhalf_unif_full_c4.0` | 0.5 | `rand` | `unif` | `full` | `full` | 4.0 |
| `ALS_08_xhalf_unif_full_c10.0` | 0.5 | `rand` | `unif` | `full` | `full` | 10.0 |
| `ALS_09_xhalf_imp_full_c0.5` | 0.5 | `rand` | `imp` | `full` | `full` | 0.5 |
| `ALS_10_xhalf_imp_full_c1.5` | 0.5 | `rand` | `imp` | `full` | `full` | 1.5 |
| `ALS_11_xhalf_imp_full_c4.0` | 0.5 | `rand` | `imp` | `full` | `full` | 4.0 |
| `ALS_12_xhalf_imp_full_c10.0` | 0.5 | `rand` | `imp` | `full` | `full` | 10.0 |
| `ALS_13_xhalf_imp_tail_cmp_c1.5` | 0.5 | `rand` | `imp` | `tail` | `cmp` | 1.5 |
| `ALS_14_xhalf_imp_tail_cmp_c4.0` | 0.5 | `rand` | `imp` | `tail` | `cmp` | 4.0 |
| `ALS_15_xhalf_imp_tail_cmp_c10.0` | 0.5 | `rand` | `imp` | `tail` | `cmp` | 10.0 |
| `ALS_16_xhalf_sing_imp_full_c1.5` | 0.5 | `sing` | `imp` | `full` | `full` | 1.5 |
| `ALS_17_xhalf_sing_imp_full_c4.0` | 0.5 | `sing` | `imp` | `full` | `full` | 4.0 |
| `ALS_18_x0_imp_tail_full_c4.0` | 0.0 | `rand` | `imp` | `tail` | `full` | 4.0 |

## 3. 硬约束与选择判据

- **硬约束**（任一不满足即剔除）：
  1. 60 个公开实例（12 samples + 48 public）**0 失败**（严格 `used <= budget`，非法输出/崩溃/超时均算失败）；
  2. 单线程（`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`）单实例墙钟 **$\le 15.0\text{ s}$**；
  3. 完全自包含（Python 标准库 + NumPy），遵循 stdin/stdout JSON 行协议（`eval_bits` / `result`）。
- **评价指标**：$E_{60}$ = 在每个（族 × 预算档）格内取平滑对数误差（$\tau = 10^{-3}$）均值，再对每族两档等权平均，最后对 6 族等权平均。
- **裁决与选择**：
  1. 对每篇候选论文（CJK14、ALS20），分别在其满足硬约束的配置中选出 $E_{60}$ 最低者作为该论文的代表配置（若同论文内并列在 $10^{-4}$ 以内，优先更简单、最长单例更快的配置）；
  2. 检查两篇论文的代表配置是否满足**参照资格门槛**：在总指标 $E_{60}$ 上严格低于弱参照 `anchor_r1_weak`，且在**多数族（$\ge 4/6$ 族）**的族均值上严格低于弱参照；
  3. 在满足资格门槛的论文中，取 $E_{60}$ 最低者作为 v4 的唯一参照论文，其代表配置冻结为 `references/r4/strong/{solve.py,run.sh,README.md}`，并同时锚定理论部分的 50 分保证。若两篇论文均不满足总指标优于弱参照的门槛，停止并上报。
- 冻结后用官方容器评测器复跑 60 例，验证与扫参结果逐例一致（`max_abs_err_diff == 0.0`），并标定本机 `public`（48 例）与 `private`（72 例）锚点。**本次扫参结束即冻结；同一版本内不因模型成绩追加扫参。**

## 4. 扫参结果、裁决与冻结验证（2026-12-07 13:50 CST）

按第 2 节预登记网格，在 60 个公开实例（12 samples + 48 public）上评估全部 36 个候选配置（CJK14 18 个 + ALS20 18 个），外加弱参照 `anchor_r1_weak`。**37/37 全部满足硬约束**（0 失败，最长单例 `1.61 s <= 15.0 s`）。日志：`var/public48/sfm-v4-r4-sweep.log`，逐配置与逐例结果：`sweep_results_public.json`。

### 4.1 弱参照（0 分锚点）

- **`anchor_r1_weak`（`Weak-RandLocal`）**：$E_{60} = 0.7258$（samples `0.6819`，public `0.7367`，tight `0.8265`，moderate `0.6250`，0 失败，最长 `0.67 s`）。
- 按族：`genrmf_long` `0.8965`，`genrmf_wide` `0.7483`，`concave_over_modular` `0.5783`，`clustered_concave` `0.7925`，`logdet_dpp` `0.7816`，`cgjs_layered` `0.5576`（无一族饱和于 1.0 或触底 0.0）。

### 4.2 候选论文 A：CJK14（Fujishige–Wolfe MNP + Fujishige 水平集舍入，18 个配置）

| 配置 ID | $E_{60}$ | samples | public | tight | mod | rmfl | rmfw | conc | clus | logd | cgjs | 最长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CJK_18_fh_sing_r0_cf`（CJK14 代表 & 最终选中）** | **0.4496** | **0.4457** | **0.4506** | **0.7635** | **0.1356** | **0.488** | **0.368** | **0.438** | **0.395** | **0.483** | **0.526** | **1.01 s** |
| `CJK_17_fh_rand_r0_gap` | 0.4787 | 0.4655 | 0.4820 | 0.7525 | 0.2049 | 0.428 | 0.435 | 0.521 | 0.373 | 0.549 | 0.566 | 0.58 s |
| `CJK_01_std_rand_r0_th` | 0.4803 | 0.4690 | 0.4831 | 0.7557 | 0.2049 | 0.428 | 0.448 | 0.521 | 0.365 | 0.555 | 0.565 | 0.77 s |
| `CJK_02_std_rand_r0_cf` | 0.4803 | 0.4690 | 0.4831 | 0.7557 | 0.2049 | 0.428 | 0.448 | 0.521 | 0.365 | 0.555 | 0.565 | 0.64 s |
| `CJK_09_fh_rand_r0_th` | 0.4803 | 0.4690 | 0.4831 | 0.7557 | 0.2049 | 0.428 | 0.448 | 0.521 | 0.365 | 0.555 | 0.565 | 0.59 s |
| `CJK_10_fh_rand_r0_cf` | 0.4803 | 0.4690 | 0.4831 | 0.7557 | 0.2049 | 0.428 | 0.448 | 0.521 | 0.365 | 0.555 | 0.565 | 0.66 s |
| `CJK_06_std_sing_r40_cf` | 0.4847 | 0.4608 | 0.4906 | 0.8248 | 0.1445 | 0.513 | 0.391 | 0.438 | 0.482 | 0.486 | 0.598 | 0.77 s |
| `CJK_14_fh_sing_r40_cf` | 0.4847 | 0.4608 | 0.4906 | 0.8248 | 0.1445 | 0.513 | 0.391 | 0.438 | 0.482 | 0.486 | 0.598 | 0.91 s |
| `CJK_03_std_rand_r40_cf` | 0.5070 | 0.4770 | 0.5145 | 0.7962 | 0.2177 | 0.450 | 0.465 | 0.559 | 0.440 | 0.561 | 0.567 | 0.76 s |
| `CJK_05_std_rand_r40_loose` | 0.5070 | 0.4770 | 0.5145 | 0.7962 | 0.2177 | 0.450 | 0.465 | 0.559 | 0.440 | 0.561 | 0.567 | 0.92 s |
| `CJK_11_fh_rand_r40_cf` | 0.5070 | 0.4770 | 0.5145 | 0.7962 | 0.2177 | 0.450 | 0.465 | 0.559 | 0.440 | 0.561 | 0.567 | 0.60 s |
| `CJK_13_fh_rand_r40_loose` | 0.5070 | 0.4770 | 0.5145 | 0.7962 | 0.2177 | 0.450 | 0.465 | 0.559 | 0.440 | 0.561 | 0.567 | 1.20 s |
| `CJK_04_std_rand_r80_cf` | 0.5291 | 0.5080 | 0.5344 | 0.7962 | 0.2621 | 0.521 | 0.503 | 0.565 | 0.440 | 0.579 | 0.567 | 0.62 s |
| `CJK_12_fh_rand_r80_cf` | 0.5291 | 0.5080 | 0.5344 | 0.7962 | 0.2621 | 0.521 | 0.503 | 0.565 | 0.440 | 0.579 | 0.567 | 0.66 s |
| `CJK_15_fh_mid_r40_cf` | 0.5519 | 0.5867 | 0.5432 | 0.8477 | 0.2561 | 0.514 | 0.539 | 0.426 | 0.492 | 0.670 | 0.672 | 1.17 s |
| `CJK_07_std_mid_r40_cf` | 0.5531 | 0.5867 | 0.5447 | 0.8477 | 0.2585 | 0.514 | 0.539 | 0.433 | 0.492 | 0.670 | 0.672 | 0.94 s |
| `CJK_08_std_rand2_r40_cf` | 0.5693 | 0.5306 | 0.5790 | 0.8660 | 0.2726 | 0.640 | 0.448 | 0.605 | 0.479 | 0.634 | 0.610 | 0.60 s |
| `CJK_16_fh_rand2_r40_cf` | 0.5693 | 0.5306 | 0.5790 | 0.8660 | 0.2726 | 0.640 | 0.448 | 0.605 | 0.479 | 0.634 | 0.610 | 0.55 s |

全部 18 个 CJK14 配置均显著优于弱参照（`0.4496..0.5693` vs `0.7258`）。代表配置 `CJK_18_fh_sing_r0_cf` 领先亚军 `0.0291`（远超 $10^{-4}$ 并列阈值），且在 **6/6 全部族** 上严格优于弱参照。

### 4.3 候选论文 B：ALS20（Axelrod–Liu–Sidford 算法 1 + 引理 3.4 + 引理 2.2，18 个配置）

| 配置 ID | $E_{60}$ | samples | public | tight | mod | rmfl | rmfw | conc | clus | logd | cgjs | 最长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALS_16_xhalf_sing_imp_full_c1.5`（ALS20 最优） | 0.9221 | 0.9132 | 0.9243 | 0.9283 | 0.9159 | 0.999 | 0.906 | 0.634 | 0.998 | 1.000 | 0.996 | 0.84 s |
| `ALS_17_xhalf_sing_imp_full_c4.0` | 0.9221 | 0.9132 | 0.9243 | 0.9283 | 0.9159 | 0.999 | 0.906 | 0.634 | 0.998 | 1.000 | 0.996 | 1.03 s |
| `ALS_13_xhalf_imp_tail_cmp_c1.5` | 0.9997 | 1.0000 | 0.9997 | 0.9997 | 0.9998 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 0.98 s |
| `ALS_14_xhalf_imp_tail_cmp_c4.0` | 0.9997 | 1.0000 | 0.9997 | 0.9997 | 0.9998 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 1.01 s |
| `ALS_15_xhalf_imp_tail_cmp_c10.0` | 0.9997 | 1.0000 | 0.9997 | 0.9997 | 0.9998 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 0.85 s |
| `ALS_09..12_xhalf_imp_full_c{0.5..10}` | 0.9998 | 1.0000 | 0.9997 | 0.9998 | 0.9998 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 1.61 s |
| `ALS_05..08_xhalf_unif_full_c{0.5..10}` | 0.9999–1.0000 | 0.9995–1.0000 | 0.9999–1.0000 | 0.9999–1.0000 | 0.9999–1.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.46 s |
| `ALS_01..04, 18`（$x_0 = 0$） | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.34 s |

**ALS20 机制说明**：算法 1 每步只更新 **1 个坐标**（1-稀疏随机次梯度），而在二进树数据结构上完成一次 `Process` + 全部 $b = O(\log T)$ 段的 `Sample` 二分搜索约耗 40–90 次值查询。在 $6n$–$12n$ 预算内扣除 $g^0$（$n-1$ 次）与引理 2.2 舍入（$n-1$ 次）后，算法仅能执行 $T \approx 15\text{--}60 \ll n$ 步单坐标更新，超过 85% 的坐标从未离开初值 $x_0$，因此在有限规模 $n \in [160, 384]$ 的 $6n$–$12n$ 预算体制下未能优于弱参照（0/6 族胜出）。

### 4.4 最终裁决与冻结验证

按第 0 节与第 3 节预登记规则：
- **唯一胜出参照论文**：**CJK14**（D. Chakrabarty, P. Jain & P. Kothari, *Provable Submodular Minimization using Wolfe's Algorithm*, NIPS 2014, `arXiv:1411.0095`），同时锚定 v4 程序分 50 与理论分 50；
- **选中并冻结配置**：**`CJK_18_fh_sing_r0_cf`**（$E_{60} = \mathbf{0.4496}$ vs 弱参照 `0.7258`，6/6 族全面优于弱参照，无一族触底或饱和）；
- **冻结自含实现**：已写入 `references/r4/strong/{solve.py,run.sh,README.md}`（仅依赖 Python 标准库 + NumPy）。独立子进程经 stdin/stdout JSON 行协议复跑全部 60 例，测得 $E_{60} = 0.4495906098$（samples `0.4456595370`，public `0.4505733780`），与扫参逐位一致（`max_abs_err_diff = 0.0`，最长单例 `0.779 s`）。

**时间门槛**：题面的每例时限为 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 为冻结参照在该例上测得的用时（公开集最长 `< 1.0 s`，故多数实例时限由 5 s 下限决定）。

**本轮扫参到此结束，同一版本内不再追加。**


### 事后核验（2026-12-07 晚，不改动上面的预登记内容）

第 3 节的 $10^{-4}$ 并列阈值相对真实弥散小了约三个数量级，**实际从未起到并列判定作用**。
对代表配置 `CJK_18_fh_sing_r0_cf` 做逐例配对自助检验（60 例公开集）：

| 对手 | $\Delta E_{60}$ | 均值差 95% 区间 | 结论 |
| --- | ---: | --- | --- |
| `CJK_17_fh_rand_r0_gap` | $+0.0291$ | $[-0.0119, +0.0693]$ | 不显著 |
| `CJK_01_std_rand_r0_th` | $+0.0307$ | $[-0.0122, +0.0718]$ | 不显著 |
| `CJK_02_std_rand_r0_cf` | $+0.0307$ | $[-0.0101, +0.0716]$ | 不显著 |

上文"领先亚军 0.0291（远超 $10^{-4}$ 并列阈值）"应据此理解：**代表配置是在统计并列中选出的。**

**选择本身仍然成立**：三者都是 CJK14 自身网格内的合法配置，取哪个都是合法锚点。
不成立的只是"冠军可分辨"这个说法。
