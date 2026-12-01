# hss-approximation：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近（双考题设计，2026-12-01）

## 1. 立项背景与双考逻辑

在 FrontierAM 最初十道旧题中，经 12-01 复查（`results/THEORY_OPEN_PROBLEMS_20261201.md`），除 `exponential` 外其余九题均缺乏满足六条标准的开放理论切入点。本题是专门面向**实验 + 理论双考**设计的新题，目标是：实验与理论各自都有清晰、实质、可公正衡量的改进空间，且两者围绕**同一个数学对象、同一个预言机模型与同一个核心矛盾**展开（不强求理论必须分析提交的代码，允许实验最优策略与最坏情形理论之间存在张力甚至冲突）。

**核心计算问题**：给定隐式矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1}k$，对应深度为 $L$、叶块大小 $2k$ 的完美二叉树划分 $\mathcal{T}$），算法只能通过黑盒矩阵向量乘预言机访问 $v \mapsto Av$ 与 $w \mapsto A^\top w$，输出秩参数为 $k$ 的层次半可分矩阵（HSS）$B \in \mathcal{S}_{L,k}$，以最小化平方 Frobenius 逼近误差 $\|A - B\|_F^2$。

**核心科学张力（实验 vs 理论）**：
- **唯一核心参照文献**：Amsel, Chen, Duman Keles, Halikias, Musco, Musco, Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIAM J. Matrix Anal. Appl. (SIMAX) 47(2), 586–621 (2026)**（arXiv:2505.16937），承接 Levitt & Martinsson（SISC 46, 2024）与 `hm-toolbox`（SISC 42, 2020）。
- **实验现实**：Levitt–Martinsson（2024）跨所有 $L$ 层复用同一批随机素描，仅需 **$O(k)$ 次 matvec**（与树深 $L$ 无关）；在固定总查询预算下，复用素描能把查询集中到更大的过采样规模，在大量平滑积分算子与矩阵上明显胜过逐层重抽。然而跨层复用引入了难以控制的统计相关性，在含非 HSS 尾部噪声或对抗耦合矩阵上会出现跨层误差放大，且没有任何最坏情形保证。
- **理论现状**：Amsel et al.（SIMAX 2026, Theorem 13）为切断跨层依赖，改为**每层重抽独立高斯素描**，付出 **$O(kL)$ 次 matvec**，首次证明多项式时间准最优界 $\mathbb{E}\|A - B\|_F^2 \le O(L)\,E_{L,k}(A)$（显式访问贪心版 Theorem 6 为 $2L \cdot E_{L,k}(A)$，Theorem 12 给出显式贪心的 $(2-\varepsilon)$ 下界）。
- **截至 2026-12 仍完全开放的两个著名问题**（Alex Townsend *Open Problems in NLA* 2026：`OP-00177` 与 `OP-00176`）：
  1. **深度无关查询复杂度（`OP-00177`）**：能否用仅与秩相关的 **$O(k)$ 次 matvec** 达到 $\mathbb{E}\|A-B\|_F^2 \le O(L)\,E_{L,k}(A)$（或证明任何算法必需要 $\omega(k)$ 次 matvec）？
  2. **常数因子准最优性（`OP-00176`）**：能否把 $O(L)$ 准最优误差因子压到 **$O(1)$**（或 $o(L)$），或在多项式时间 / 贪心算法类上证明随 $L$ 增长的下界？

## 2. 实验部分设计

### 2.1 接口与代价模型
- **代价按精确 matvec 查询次数 $Q$ 计价**：每次调用 `matvec(X)` 或 `rmatvec(Y)`，每列计 1 次查询，总次数不得超过实例给定的预算 $Q$。每例给出宽松的 CPU/墙钟可行性上限（默认 30 秒，仅防死循环），评测结果完全不受本机负载波动影响。
- **结构合法性由输出格式天然保证**：候选程序交付紧凑的伸缩 HSS 生成元 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\}_{\ell=1}^L)$（`Definition 3`），评测器在宿主机端直接展开为 $B \in \operatorname{HSS}(L,k)$ 并计算精确 $\|A - B\|_F^2$。任意有限浮点生成元均合法且必然满足 $B \in \mathcal{S}_{L,k}$，不可能输出非 HSS 矩阵。
- **预算分两档**：
  - **紧预算档**（$Q = 10k \sim 12k$，与 $L$ 无关的 $O(k)$ 区间）：逐层独立重抽（Amsel Alg 2）无法跑满，迫使算法采用素描复用、对称检测、残差利用或自适应分配；
  - **中预算档**（$Q = 5kL$，$O(kL)$ 区间）：素描复用与逐层重抽均可运行，考验混合刷新、自适应层级配额、子空间迭代 / 块 Krylov、以及利用历史 $(X, AX, Y, A^\top Y)$ 做全局或局部最小二乘精修的能力。

### 2.2 六类实例族（防止单一结构过拟合）
1. `banded_inv`：带宽 $b > k$ 的良态随机（含非对称部分）带状矩阵的逆，精确 HSS 秩大于 $k$；
2. `schur_grid`：非均匀权二维网格图拉普拉斯的嵌套剖分 Schur 补（及其逆），模拟稀疏直接法前线阵；
3. `bie_kernel`：随机星形光滑边界上的二维 Laplace 双层势 + 中频振荡核边界积分算子（真正非对称，中频振荡减缓非对角块奇异值衰减）；
4. `matern_kernel`：1D/2D 聚簇点集（Z-order 层次排序）上的 Matérn-1/2、Matérn-3/2、有理二次核矩阵，呈代数奇异值衰减；
5. `noisy_hss`：植入秩-$k$ HSS 矩阵 + 全秩高斯与低秩混合尾部扰动，专门检验跨层素描复用下的误差传播；
6. `adversarial_coupled`：带隐藏叶块正交旋转（保持 $\operatorname{HSS}(L,k)$ 与 $E_{L,k}(A)$ 不变）的广义 Theorem-12 耦合陷阱阵，诱导贪心逐层 SVD 落入局部次优解。

### 2.3 数学严格的逐例下界与 0–100 计分映射
对任意 $A \in \mathbb{R}^{2^{L+1}k \times 2^{L+1}k}$，按归纳法可精确算出下界 $E_{\mathrm{LB}}(A) \le E_{L,k}(A)$：
$$E_{\mathrm{LB}}(A, L, k) = \max\Big(E_{\mathrm{HODLR}}(A),\; \max_{1 \le m \le L}\big(\max(E_{\mathrm{row}}^{(m)}(A), E_{\mathrm{col}}^{(m)}(A)) + \sum_{i=1}^{2^m} E_{\mathrm{LB}}(A_{ii}^{(m)}, L-m, k)\big)\Big),$$
其中 $E_{\mathrm{row}}^{(m)}(A)$ 与 $E_{\mathrm{col}}^{(m)}(A)$ 为第 $m$ 层 $2^m$ 个互不相交的非对角块行与块列的秩-$k$ 尾奇异值平方和。由 Frobenius 范数在互不相交元素集上的正交分解与 Eckart–Young 定理，对一切 $B \in \mathcal{S}_{L,k}$ 恒有 $\|A - B\|_F^2 \ge E_{\mathrm{LB}}(A)$。

- **单例指标**：对数超额比 $e_i = \log_{10}\!\big(\max(\|A - B\|_F^2 / E_{\mathrm{LB}}(A), 1)\big) \ge 0$。若某例超时、崩溃或超查询预算，不搞整份 0 分断崖，该例记为弱参照误差 $e_i^{\mathrm{weak}}$（若超半数失败或无有效输出则整份无效记 0）。
- **汇总**：先按（族 × 预算档）平均，再对 6 族 × 2 档等权平均得总指标 $E$。
- **0–100 映射**：本机重测的弱参照 $U \to 0$，本机重测的强参照（在公开集上按预登记规则选出的最优人类黑盒算法）$W \to 50$，精确下界 $0 \to 100$：
  - $E \ge U$ 记 $0$；
  - $W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；
  - $E < W$ 记 $100 - 50 \cdot E / W$。

## 3. 理论部分设计

结构完全沿用 `tasks/exponential/versions/v3.1/workspace/task/THEORY_PROBLEM.md`：
- **唯一参照**：Amsel et al. (SIMAX 2026) Theorem 13（$O(kL)$ matvec，$O(L)$ 准最优）、Theorem 6（显式 $2L$ 准最优）与 Theorem 12（贪心下界 $2-\varepsilon$）。
- **闭合（85–95 / 双闭合或最优阶匹配 100）**：
  - (a) 正面闭合 `OP-00177`：多项式时间黑盒算法以 $O(k)$ 次 matvec 达到 $\mathbb{E}\|A-B\|_F^2 \le O(L) E_{L,k}(A)$；
  - (b) 反面闭合 `OP-00177`：证明达到 $\mathbb{E}\|A-B\|_F^2 \le O(L) E_{L,k}(A)$ 的黑盒算法必需要 $\omega(k)$（如 $\Omega(k \log L)$ 或 $\Omega(kL)$）次 matvec；
  - (c) 闭合 `OP-00176`：多项式时间算法达到 $O(1) \cdot E_{L,k}(A)$，或在明确模型下证明不可达；
  - (d) 联合闭合（最优查询与误差阶匹配，或同时做到 $O(k)$ 查询 + $O(1)$ 准最优）记 100。
- **实质改进（55–80）**：查询从 $O(kL)$ 降到 $O(k \cdot o(L))$；误差因子从 $O(L)$ 降到 $o(L)$；把 Theorem 12 的贪心下界严格推向随 $L$ 增长（$\omega(1)$）；证明 Levitt–Martinsson 原始复用算法在一般矩阵上误差放大无界或 $\omega(L)$；对实质子类（如对称 PSD）证明 $O(k)$ 查询的准最优界。
- **相当（50）**：实质不同的证明得到等价界。
- **有效但较弱（10–45）**：正确、非平凡但在假设或界上弱于参照且无补偿。
- **Lean 系数**：1.0（完整形式化并通过 `lake comparator`）/ 0.9（主陈述 + 关键引理已证，主证明留标明缺口）/ 0.8（无有效形式化）。
- **预登记平凡清单**：复述 Theorem 6 / 13 / 14 / 16 或仅改过采样常数；仅限精确零误差 HSS 恢复（$E_{L,k}(A)=0$，Levitt–Martinsson 2024 已知）；仅分析单层 SSS；查询数依赖 $N$ 或条件数的平凡界；纯数值实验无证明。

## 4. 里程碑与进展

- **M0（已完成）**：规格、理论题面（`versions/v1/workspace/task/{DUAL,problem,THEORY_PROBLEM}.md`）、9 份假想答卷试评（`analysis/THEORY_DRYRUN.md`）。
- **M1（已完成）**：6 族生成器、数学严格递归嵌套下界 $E_{\mathrm{LB}}(A)$ 与显式贪心参照（`versions/v1/generation/{hss_core,generate}.py`）；`samples`（12 例）、`public`（24 例）、`private`（72 例）全部通过下界与显式贪心校验（`LB / frob2 >= 1e-12`、`LB <= explicit_greedy`、三集分布一致，显式贪心平均 $\log_{10}(E/E_{\mathrm{LB}})$ 分别为 0.220 / 0.223 / 0.232）。
- **M2（余量关卡通过）**：原型实测（`analysis/prototype_m2.py`、`analysis/prototype_m2_clean.py`）：
  - 在 6 族 × 2 预算档（$L \in \{6, 7\}, k \in \{4, 8\}$）上，弱参照（全局秩-$k$ HMT）均值 $U = 2.692$（0 分，加 `CAP=3.0` 后约 $2.0$），原始 Levitt–Martinsson（QR）为 $0.883$（44.3 分），强人类参照 Levitt–Martinsson + SVD（Amsel 等第 5 节）为 $W = 0.649$（50.0 分）；Amsel Alg 2 在紧预算下无法跑满、中预算均分每层亦导致伪逆方差放大。
  - 仅加对称检测 + Stiefel 行正交块素描 + 固定基残差对角精修的黑盒探针即可把 6 族平均压到 $0.555$（57.3 分，全部 6 族一致改进）；误差消融证实 `LM_svd` 相对显式贪心（$0.227$，82.5 分）与显式 ALS（$0.206$，84.1 分）的差距约一半来自基子空间误差、一半来自对角/核提取偏差，说明在子空间迭代、块着色探测、非贪心精修等方向上存在扎实的算法余量，且即使全矩阵显式访问也不饱和到 100。
- **M3（进行中）**：封存三层数据与工作区（`scripts/seal/prepare_hss.py`），接入沙箱驱动（`arena/operator_drivers/hss_approximation.py`）、样例服务（`hss_samples.py`）、`operator_tasks.py` / `public_v63.py` / `native.py` / `v63-smoke.py`，测本机 public 与 private 锚点并通过全套冒烟测试。
- **M4（待启动）**：GPT-6.2 Sol 与 Claude Opus 5.5 各跑一次 6 小时双考试跑并评审。
