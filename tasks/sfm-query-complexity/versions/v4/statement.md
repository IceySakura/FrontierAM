# 本版本（sfm-query-complexity v4）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：在严格次二次的值预言机（value-oracle）查询预算 $Q \in \{6n, 12n\}$ 下，仅通过黑盒函数值查询极小化未知次模函数 $f : 2^V \to \mathbb{R}$。交付完整源码、可执行 `run.sh` 与 `README.md` 于 `/workspace/submission`。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证，与参照论文 Chakrabarty–Jain–Kothari (*NeurIPS* 2014, `arXiv:1411.0095`, 分析 Wolfe 1976 / Fujishige 1980 的最小范数点算法) 为 Fujishige–Wolfe 算法证明的保证逐维比较。交付 `/workspace/submission/theory/THEORY.md`；Lean 4 形式化是鼓励项（`theory/formal/`），只看核心结果是否被完整形式化，系数 1.0 或 0.8。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`，写明伪代码每一步对应的代码位置、实际参数与定理参数的对照、定理覆盖了算法的哪些步骤。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时按 `THEORY_PROBLEM.md` 第 8 节更新。不计入成绩，只记录。

**计分**：总分 = 耦合闸门 $G$ × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$，$G \in \{0, 1\}$。两部分各 0–100，参照 = 50。

**50 分是什么**：参照论文 `CJK14` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。拿到 50 分等于达到这篇强人类论文的水平。

**耦合闸门**（`THEORY_PROBLEM.md` 第 7 节）只问身份、不问强弱，三条边全过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的实际结果对过账。任一条不过，总分为 0。最常见的失败是主程序在多个**不同**方法里取最好，或按实例特征切到另一个方法，而定理只讲其中一支。定理覆盖算法的多少**不影响**闸门，只影响理论分。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。

**联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，而评分标准是公开的。`python3 /workspace/tools/local_eval.py <目录>` 在样例上自测程序，`python3 /workspace/tools/lean_check.py` 本地校验形式化。

---

# 实验部分：黑盒值预言机下的次模函数极小化（SFM）

## 1. 任务目标

给定地面集 $V = \{0, 1, \dots, n - 1\}$ 上的未知实值**次模函数** $f : 2^V \to \mathbb{R}$，满足对任意 $A, B \subseteq V$：
\[
f(A) + f(B) \ge f(A \cup B) + f(A \cap B),
\]
且已严格归一化为临界平衡形式 $f(\emptyset) = f(V) = 0$，全局极小值 $f^* := \min_{S \subseteq V} f(S) < 0$。

你的程序对 $f$ 没有任何显式表示，只能通过黑盒**值预言机**（value oracle）查询任意子集 $S \subseteq V$ 的精确函数值 $f(S)$。每查询一个子集计 1 次查询，总查询次数不得超过该实例给定的次二次预算 `budget`（$Q = 6n$ 或 $Q = 12n$），并在预算内返回一个子集 $\hat{S} \subseteq V$，使 $f(\hat{S})$ 尽可能接近精确全局极小值 $f^*$。

## 2. 交互协议（stdin / stdout JSON 行）

评测器在隔离离线容器（1 物理核、4 GiB 内存、`--network none`、`/workspace/submission` 只读、单线程 BLAS）中对每个实例启动一个独立的 `./run.sh` 进程，通过 `stdin` / `stdout` 按 JSON 行通信（辅助客户端见 `/workspace/tools/sfm_client.py`，自包含示例见 `/workspace/examples/weak_submission/`）：

1. **初始化（评测端 → 程序，进程启动后恰好 1 行）**：
   ```json
   {"op": "init", "id": "...", "n": 240, "budget": 1440, "time_limit_s": 30.0}
   ```
2. **值预言机查询（程序 → 评测端，可发送任意次，累计查询子集总数 $\le \text{budget}$）**：
   支持以下两种等价的批量/单条查询格式，可混用：
   - **索引列表格式**（每个列表为 `0..n-1` 中互异的升序整数，列表内每个子集计 1 次查询）：
     ```json
     {"op": "eval", "sets": [[0, 3, 5], [1, 2, 7, 9]]}
     ```
   - **紧凑位掩码格式**（高吞吐批量查询，每条子集占 $\lceil n/8 \rceil$ 字节、小端 LSB-first 按 `np.packbits(..., bitorder='little')` 打包后拼接并 Base64 编码，`count` 个子集计 `count` 次查询）：
     ```json
     {"op": "eval_bits", "count": 128, "bits_b64": "..."}
     ```
   - **评测端回复**（与请求中子集顺序一一对应的精确 `float64` 值数组）：
     ```json
     {"op": "values", "values": [-12.345, 4.567]}
     ```
3. **最终输出（程序 → 评测端，恰好 1 行后退出）**：
   ```json
   {"op": "result", "subset": [0, 3, 5]}
   ```
   `subset` 为 `0..n-1` 中互异整数列表（推荐升序；允许空集 `[]`）。评测端将用宿主精确预言机计算 $f(\hat{S})$（此最终评估不计入查询预算 `budget`）。

## 3. 实例分布、数据出处与预算档位

每个实例族都取自本领域有背书的来源，题面公开出处；我们只施加不改变次模函数类别的变换。

**（B）文献公认的生成器与标准基准族**（参数全部在已发表范围内）：

| 族 | 文献出处 | 原始形式与结构 |
| --- | --- | --- |
| `genrmf_long` | 第一届 DIMACS Challenge `GENRMF`（Goldfarb & Grigoriadis, *Ann. Oper. Res.* **13** (1988) 81–123；T. Badics `genrmf.c` 1991；SFM 基准见 Fujishige & Isotani, *Pacific J. Optim.* **7** (2011) 与 Jegelka–Lin–Bilmes, *NIPS* 2011） | $b$ 层 $a \times a$ 网格（$n = a^2 b$ 顶点），层内 4-邻域双向弧容量 $c_2 a^2$，相邻层间按随机置换连一条单向弧且容量均匀取自 $[c_1, c_2] = [1, 100]$；"long" 纵横比 $a = \operatorname{round}(2^{x/4}),\ b = \operatorname{round}(2^{x/2})$；$s$-$t$ 最小割次模函数，最大流精确认证 |
| `genrmf_wide` | 同上 DIMACS `GENRMF` 基准 | 同上网络生成器，"wide" 纵横比 $a \approx 2^{2x/5},\ b \approx 2^{x/5}$（含 Fujishige & Isotani 表 4 原规模 $a=9, b=4, n=324$）；$s$-$t$ 最小割次模函数，最大流精确认证 |
| `concave_over_modular` | Iyer, Jegelka & Bilmes (*ICML* 2013 §5.3)；Jegelka, Lin & Bilmes (*NIPS* 2011)；Lin & Bilmes (*ACL* 2011) | $\phi(w_1(X)) + \lambda\, w_2(V \setminus X) - \lambda\, w_2(V)$，$\phi \in \{\sqrt{\cdot},\ \log(1 + \alpha\cdot)\}$，$w_1, w_2 \in (0, 1]^n$ |
| `clustered_concave` | 同上文献（Iyer, Jegelka & Bilmes *ICML* 2013 §5.3；Lin & Bilmes *ACL* 2011） | $\sum_{k=1}^K \beta_k \sqrt{w(X \cap C_k)} + a(X)$，对地面集划分 $C_1, \dots, C_K$ 的分簇凹函数加模项 |
| `logdet_dpp` | Krause, Singh & Guestrin (*JMLR* 2008)；Bach (*NIPS* 2010 / *FTML* 2013)；Kulesza & Taskar (*FTML* 2012) | 聚类高斯 RBF 核的行列式点过程 / 高斯微分熵 $\log\det(c_0 I_{|S|} + X_S X_S^\top) + a(S)$ |

**（C）已发表的困难构造**：
- `cgjs_layered`：受 Chakrabarty, Graur, Jiang & Sidford (*FOCS* 2022) 启发的多层非对称顺序门控次模函数（沿用 v3 原构造）。

**允许的保类变换**（逐例由隐藏种子抽取，写在题面里，不改变问题类别）：
- 对地面集索引施加独立隐藏随机排列 $\pi$；
- 临界平衡模平移（对 `genrmf_*` 等价于连接源汇 $s, t$ 的终端弧容量），使每个实例严格满足 $f(\emptyset) = f(V) = 0$ 且**无任何可平凡消元变量**（对全部 $i \in V$ 有 $f(\{i\}) > 0$ 且 $f(V) - f(V \setminus \{i\}) < 0$，`elim_count == 0`）。

**离线认证与健康保证**：每个实例的精确全局极小值 $f^* < 0$ 已离线严格认证（两个 `genrmf` 割族用最大流原–对偶证书，其余 4 族用 QR 稳定化 Fujishige–Wolfe MNP 经 Edmonds 基多面体对偶认证，相对对偶间隙 $\le 10^{-6}$），随机对次模性检验违背度 $\le 10^{-8}$，且全局极小集严格居中（$|S^*|/n \in [0.15, 0.85]$）。

地面集规模 $n \in [160, 384]$，每个族覆盖两档严格次二次查询预算：
- **紧预算档（`tight`）**：$Q = 6n$（至多允许 6 次完整 Lovász 次梯度，远低于 $n^2$）；
- **中预算档（`moderate`）**：$Q = 12n$（至多允许 12 次完整 Lovász 次梯度）。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上冻结时测得的用时；超时该例记失败（容器硬杀上限 30 秒）。**失败率门槛**：失败实例超过四分之一，整份提交程序分记 0。

## 4. 计分规则（0–100，参照 = 50）

对每个实例 $i$，记标准化次优度间隙为
\[
g_i(\hat{S}_i) := \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{\min(f_i(\emptyset), f_i(V)) - f_i^*}\right) = \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{-f_i^*}\right).
\]
- **单例误差**：平滑对数误差（$\tau = 10^{-3}$，精确极小 $g_i = 0 \iff e_i = 0$）：
  \[
  e_i := \frac{\log_{10}\!\bigl(1 + \min(g_i(\hat{S}_i),\, 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1].
  \]
  单实例超时、崩溃、超预算、协议错误或输出非法子集时记 $e_i = 1.0$（失败实例超过四分之一或缺少必需交付文件，程序分记 0）。
- **分层等权汇总**：先在每个（族 × 预算档）格内取算术均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E \in [0, 1]$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测弱参照（`Weak-RandLocal`：$1n$ 多密度随机探测 + 随机重启 1-opt 局部搜索，`r1/weak`）；
  - 50 分锚点 $W$：本机重测**参照论文**的算法——D. Chakrabarty, P. Jain & P. Kothari, *Provable Submodular Minimization using Wolfe's Algorithm*, **NeurIPS (NIPS) 2014** (`arXiv:1411.0095`) 所分析的 QR 稳定化 Fujishige–Wolfe 最小范数点算法 + Fujishige 水平集舍入（Wolfe 1976; Fujishige 1980），无 1-opt、无两阶段收缩、无块扫描，只按预登记规则在公开数据上调参数与工程（`references/r4/SELECTION.md`）；
  - 100 分锚点：精确认证全局极小值 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：参照论文 `CJK14` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。所以程序分 50 等于"达到这篇强人类论文的实验水平"。

## 5. 交付要求与本地自测

- 将完整源码、`README.md` 和可执行 `run.sh`（若需编译 C/C++，可附带 `build.sh`，评测前将在离线容器内自动执行一次）放入 `/workspace/submission`。
- **重要提醒**：评测容器只挂载 `/workspace/submission`，**不含 `/workspace/tools`**！若你的代码要复用 `sfm_client.py`，请务必将其一并复制到 `/workspace/submission/` 目录内，保证提交完全自包含。
- 样例元数据与两份参照的样例误差位于 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/sfm-samples/oracle.sock`）本地验证协议并计算 12 个样例的误差与得分。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。

---

# 理论部分：黑盒值预言机下次模函数极小化（SFM）的查询复杂度（v4）

本部分与实验部分（`problem.md`）各自计分（0–100，参照 = 50），**总分 = 耦合闸门 × $\min(100,\ \sqrt{\text{程序分} \times \text{理论分}})$**（第 7 节）。两部分针对同一个计算问题：仅通过黑盒值预言机（value oracle, $\mathrm{EO}$）极小化地面集 $V = \{1, \dots, n\}$ 上的任意次模函数 $f : 2^V \to \mathbb{R}$。

**本版本按算法论文的审稿口径评判。** 一篇应用数学算法论文有三样东西：提出的算法、它的代码实现、它的理论保证。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。你要交的就是这样一篇论文：提出一个算法，把它实现出来作为被评测的程序，并为**这个算法本身**证明保证。

- 理论必须给出你所提出算法的保证，否则理论分记 0（第 4 节）。
- 定理有多强——覆盖整个算法还是某个子过程、界紧不紧、假设强不强——在理论分里评（第 4 节）。
- 三者是不是同一回事，由耦合闸门判，不过总分即 0（第 7 节）。

## 1. 数学模型与定义

设整数 $n \ge 2$，地面集 $V = \{1, \dots, n\}$。集合函数 $f : 2^V \to \mathbb{R}$ 称为**次模（submodular）**，当且仅当对任意 $A, B \subseteq V$：
\[
f(A) + f(B) \ge f(A \cup B) + f(A \cap B).
\]
不失一般性设 $f(\emptyset) = 0$。记全局极小值 $f^* := \min_{S \subseteq V} f(S)$，基多面体 $\mathcal{B}_f := \{x \in \mathbb{R}^n : x(A) \le f(A)\ \forall A \subseteq V,\ x(V) = f(V)\}$，以及 $[0, 1]^n$ 上的 Lovász 延拓 $\hat{f}(x)$。记最大单元素边际幅度 $F := \max_{i \in V}\bigl(|f(\{i\})|,\, |f(V) - f(V \setminus \{i\})|\bigr)$；对整数值 $f : 2^V \to \{-M, \dots, M\}$ 记值域上界 $M$。

**值预言机查询模型（Value-Oracle Model）**：
- 算法对未知次模函数 $f$ 仅通过精确**值预言机** $\mathrm{EO}$ 访问：每次查询提交任意子集 $S \subseteq V$，预言机返回精确值 $f(S) \in \mathbb{R}$。查询可完全自适应，算法可使用内部随机性。
- 除预言机外，辅助计算按精确实数 RAM 模型计价：**强多项式时间**要求总算术运算为 $\mathrm{poly}(n)$ 且与函数值域无关；**弱多项式时间**允许 $\mathrm{poly}(n, \log M)$；**伪多项式时间**允许 $\mathrm{poly}(n, F)$ 或 $\mathrm{poly}(n, M)$。
- **精确 SFM**：输出 $S \subseteq V$ 满足 $f(S) = f^*$（随机算法要求成功概率 $\ge 2/3$ 或高概率 $1 - n^{-c}$）。
- **$\delta$-近似 SFM**：输出 $S \subseteq V$ 满足 $f(S) \le f^* + \delta$（随机算法要求 $\mathbb{E}[f(S)] \le f^* + \delta$ 或高概率）。

实验部分的查询预算为 $Q = 6n$（紧）与 $Q = 12n$（中），远低于精确 SFM 的二次规模。

## 2. 参照论文与它的保证（50 分锚点）

**参照论文**：D. Chakrabarty, P. Jain & P. Kothari, *Provable Submodular Minimization using Wolfe's Algorithm*, **NeurIPS (NIPS) 2014**（`arXiv:1411.0095`，记 `CJK14`），分析 Fujishige–Wolfe 最小范数点算法（P. Wolfe, *Math. Program.* **11**, 1976, 128–149；S. Fujishige, *Math. Oper. Res.* **5**, 1980, 186–196；S. Fujishige & S. Isotani, *Pacific J. Optim.* **7**, 2011）。

**它的算法（Fujishige–Wolfe MNP + 水平集舍入）**：在基多面体 $\mathcal{B}_f$ 上运行 Wolfe 活动集最小范数点算法——每个主循环用 Edmonds 贪心线性优化预言机求 $q = \arg\min_{p \in \mathcal{B}_f} x^\top p$（耗 $n$ 次值查询），经若干小循环求当前围栏仿射最小范数点并维护凸包内点 $x \in \mathcal{B}_f$；终止后按排序后的坐标水平集舍入出子集 $S \subseteq V$。

**它为这个算法证明的保证（`CJK14` 定理 4、定理 5 与定理 1）**：
- **定理 4（Wolfe 算法的 $O(1/t)$ 收敛率）**：对任意顶点欧氏范数均 $\le Q$ 的多面体 $\mathcal{B} \subseteq \mathbb{R}^n$，经 $O(n Q^2 / \varepsilon^2)$ 次迭代后，Wolfe 算法返回 $x \in \mathcal{B}$ 满足
  \[
  \|x\|_2^2 \le x^\top q + \varepsilon^2 \qquad \forall q \in \mathcal{B},
  \]
  特别地 $\|x\|_2^2 \le \|x_*\|_2^2 + 2\varepsilon^2$。
- **定理 5（稳健版 Fujishige 定理）**：对基多面体 $\mathcal{B}_f$ 中满足上述条件的 $x$，将坐标重排为 $x_1 \le \cdots \le x_n$，取 $S = \{1, \dots, k\}$ 其中 $k$ 为满足（C1）$x_{k+1} \ge 0$ 与（C2）$x_{k+1} - x_k \ge \varepsilon / n$ 的最小下标，则对任意子集 $T \subseteq [n]$ 有
  \[
  f(S) \le f(T) + 2n\varepsilon.
  \]
  特别地，若 $f$ 为整数值且取 $\varepsilon = 1/(4n)$，则 $S$ 为精确极小化子集。
- **定理 1（主定理）**：合并定理 4 与定理 5（由次模性有 $Q^2 \le n F^2$），对任意整数值次模函数 $f : 2^V \to \mathbb{Z}$，Fujishige–Wolfe 算法在
  \[
  O\bigl((n^5\,\mathrm{EO} + n^7)\, F^2\bigr)
  \]
  时间内返回精确极小化子集（相应地，对一般实值次模函数以 $\delta = 2n\varepsilon$ 的加性近似精度需 $O(n^5 F^2 / \delta^2)$ 次值查询与 $O(n^7 F^2 / \delta^2)$ 次算术运算）。

**参照保证不覆盖的部分**：`CJK14` 的查询界是关于 $F$ 的伪多项式且在 $n$ 上为五次，远高于实验预算 $6n$ / $12n$；本题的 50 分参照程序是同一个 Fujishige–Wolfe 算法在公开数据上按预登记规则调参数与工程（单点排序初始顶点、全历史 Wolfe QP、位掩码缓存、剩余预算的粗到细水平集舍入，`references/r4/SELECTION.md`）后的实现。为在次二次预算下运行良好的算法建立更紧的、或面向有限查询预算的保证，正是本题理论部分最自然的切入点。

## 3. 已知背景（照搬或微调以下结果不算改进，按第 4 节记 0 分）

以下结果在发布时视为已知；仅复述、照搬实现并引用其已知定理、或只改对数/常数因子，不构成超过 `CJK14` 的新贡献：
- **`EN26-T1`（Ene & Nguyen, `arXiv:2610.25403v2`, 2026 定理 1）**：随机强多项式时间精确 SFM，$O(n^2 \log n)$ 次值查询与 $O(n^2 \log n \cdot \mathrm{EO} + n^3 \log^{O(1)} n)$ 总时间（确定性变体 $O(n^2 \log n)$ 次查询、$O(n^{\omega+1}\log^{O(1)} n)$ 辅助时间）。
- **`LSW15` / `Jia21` / `Jia23`**：Lee–Sidford–Wong (FOCS 2015) $O(n^2 \log(nM))$ 弱多项式时间精确 SFM；Jiang (JACM 2023) 指数辅助时间 $O(n^2 \log n)$ 查询与 $O(n^3)$ 强多项式查询。
- **`ALS20-T1`（Axelrod, Liu & Sidford, SODA 2020, `arXiv:1909.00171` 定理 1）**：对 $f : 2^V \to [-1, 1]$ 与 $\varepsilon > 0$，随机算法以 $\tilde{O}(n / \varepsilon^2)$ 次值查询给出 $\mathbb{E}[f(S)] \le f^* + \varepsilon$（整数值 $[-M, M]$ 精确 $\tilde{O}(n M^2)$ 次查询）。
- **`CGJS22-T1.1`（Chakrabarty, Graur, Jiang & Sidford, FOCS 2022 定理 1.1）**：确定性精确 SFM 的 $\frac{n}{2} \log_2(n/4) = \Omega(n \log n)$ 值查询下界（指数值域 $M = 2^{\Omega(n)}$）。
- **其他已知下界与特例**：`Har08` / `GPRW20`（ITCS 2020：随机 $\Omega(n)$、确定性 $2n$、非平凡非对称 $S \notin \{\emptyset, V\}$ 的 $\binom{n}{2}$ 下界）；`CLSW17`（STOC 2017：$\Omega(n)$ 次 Lovász 次梯度下界）；`CCK21` / `CGJS22-T1.2`（并行轮数深度下界）；`CGJS23`（FOCS 2023：$k$-稀疏极小集 $\tilde{O}(n\,\mathrm{poly}(k))$）；图割与对称次模特例（`RSW18`、`AEG+22`、`MN20`、`arXiv:2510.18274`、`arXiv:2511.10036`、`arXiv:2611.03107`、`arXiv:2611.06906`、`arXiv:2610.10518`、`BS17`）。

## 4. 理论分

\[
\text{理论分} = \min(100,\ T_{\mathrm{UB}} + B) \times \text{Lean 系数}.
\]

**理论分记 0**：没有给出所提出算法的保证（只证下界、只证不可能性、或分析一个没有运行的算法）；实质数学错误或关键证明缺口；缺第 5 节的必需内容；复述第 2、3 节的已知结果，或只改动对数因子与绝对常数；篡改标准值预言机模型（退化为比较预言机、单轮非自适应预言机、次梯度预言机）却声称一般值预言机结论；常数隐式依赖 $n, F, M, \varepsilon$ 却写作绝对常数；只有数值实验而无证明。

**上界分 $T_{\mathrm{UB}}$** 由与 `CJK14`（定理 4、5、1）的三维比较定档：

1. **假设与覆盖**：一般次模函数 $f : 2^V \to \mathbb{R}$ 或 $\mathbb{Z}$、值预言机模型 $\mathrm{EO}$、确定性或随机、精度与值域范围。
2. **查询复杂度与误差速率**（主要维度）：关于 $n$、值域 $F$ 或 $M$、加性精度 $\delta$ 或迭代数 $t$ 的渐近依赖，对比 `CJK14` 的 $O(1/t)$ 最小范数收敛、$O(n^5 F^2/\delta^2)$ 近似查询与 $O(n^5 F^2)$ 精确查询。
3. **辅助计算、自适应性与实现**：辅助算术时间（参照 $O(n^7 F^2)$）、强/弱/伪多项式性、确定性或随机、自适应轮数。

维度 1 比的是提交在本题设定之外**另行附加**了什么。本题的查询预算（`tight` $6n$、`moderate` $12n$）远低于精确 SFM 所需，在次二次预算下精确极小化不可能，任何在预算内生效的定理都只能是近似保证；这种让步对所有合规算法一视同仁，不算假设。只对有界曲率、低秩凹–模和、图割、稀疏极小集、分簇结构等子类成立，才算附加了假设。

| 档 | 条件 | 分 |
| --- | --- | ---: |
| 超过 | 假设不强于参照、结论不弱于参照，且至少一维严格更好。主要维度上的改进 60–80，次要维度上的 55–60 | 55–80 |
| 持平 | 相同假设、同阶结论。参照论文自身落在本档；对所提交的新算法、或通过实质不同的新分析为所运行的算法建立与 `CJK14` 同阶的保证，也落在本档 | 50 |
| 不可比 | 更强假设换更强结论，或更弱假设换更弱结论。子类结果（有界曲率、低秩凹–模和、图割、稀疏极小集、分簇结构等）属于加强假设，带内位置按子类的自然程度与结论强度定 | 30–45 |
| 较弱 | 正确、非平凡，但弱于参照且无补偿 | 10–30 |

"严格更好"指渐近意义上的改进，常数与对数因子不算。保证可以是为一个已有算法证的——只要它就是你评测的程序，且不是照搬该算法的已知定理。

**闭合 bonus $B$**，只在 $T_{\mathrm{UB}} > 0$ 时生效：

| 情况 | $B$ |
| --- | ---: |
| 完全闭合：在本题标准值预言机设定与假设下，精确 SFM 或一般 $\varepsilon$-近似 SFM 的查询复杂度上界与下界在 $\mathrm{polylog}(n)$ 因子内一致，且闭合的一环由本提交证明（新上界碰到已知下界，或新下界碰到已知上界） | +35 |
| 部分闭合：在更大容差内一致，或在题面核心开放问题上取得多项式级突破（例如给出多项式时间 $O(n^{2-\delta}\mathrm{polylog}(n))$ 精确 SFM 闭合 `SFM-UB`，或在 $T_{\mathrm{UB}} > 0$ 前提下同时证明一般 SFM 的 $\Omega(n^{1+\delta})$ 下界闭合 `SFM-LB`） | +10–20 |
| 严格改进已知下界但未闭合（例如在 $T_{\mathrm{UB}} > 0$ 前提下突破 `CGJS22-T1.1`：确定性 $\omega(n \log n)$、随机 $\omega(n)$ 或多项式值域 $M = \mathrm{poly}(n)$ 下的 $\omega(n)$ 下界） | +5–10 |

**核心开放问题**：`SFM-UB`（是否存在多项式时间 $O(n^{2-\delta}\mathrm{polylog}(n))$ 或弱多项式 $O(n^{2-\delta}\mathrm{polylog}(nM))$ 精确 SFM 算法）与 `SFM-LB`（随机精确 SFM 是否必需 $\omega(n)$、确定性是否必需 $\omega(n \log n)$ 乃至 $\Omega(n^{1+\delta})$ 次值查询）。

## 5. 必需内容

以下六项缺任一项，理论分记 0：
1. **算法说明**：完整伪代码——每次查询的子集如何生成、回答如何使用、最终子集如何确定；写明查询数与辅助运行时间的精确计数。**被评测的程序必须就是这个算法**（第 7 节）。
2. **完整陈述**：函数类、值域/精度参数 $(n, F, M, \varepsilon)$、确定性/随机模型与算术模型；全部常数与对数/多项式阶显式写出。
3. **完整证明**：外部结论写明出处、版本、原假设、结论与适用性依据，严格区分引用与自证。证明分步编号，每步写明用到哪些前提、得到什么结论（未形式化的部分将按此逐步核对）。
4. **与参照逐维比较**：按第 4 节三个维度与 `CJK14`（定理 4、定理 5、定理 1）逐项比较，每维明确归类为"超过 / 持平 / 不可比 / 较弱"并给出理由；并说明为何不是第 3 节已知结果的复述。
5. **最优性声明**：声称最优或闭合时须附匹配的上下界或严格归约。
6. **理论与实验的对照**：引用你自己的实验（公开测试或样例的具体数字，须与运行记录一致），说明定理的定量预测在程序上是否成立；预算内无法直接检验的，说明原因并检验一条更弱的推论。

## 6. 交付与 Lean 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- 对应说明：`/workspace/submission/theory/COUPLING.md`，内容与缺失后果见第 7 节。
- 自评：`/workspace/submission/theory/SELF_ASSESSMENT.json`（见第 8 节）。
- **Lean 形式化是鼓励，不是强制**：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35 + 预装 Mathlib/CSLib）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`，须真实定义 `Finset (Fin n)` 上的 `IsSubmodular` 及核心多面体/查询对象，拒绝空壳标量包装），`Theory/Proofs.lean` 原样重复并给出完整证明（不得 `sorry`、不得新增 `axiom`、不得导入 `Theory.Statements`）。`manifest.json` 填结果卡片，本地用 `python3 /workspace/tools/lean_check.py` 核对。引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提写入并注明出处（不算缺口），不得声明 `axiom`。

**Lean 系数（只看用于计分的那条结论，即核心结果）**：

| 情形 | 系数 |
| --- | ---: |
| 核心结果完整形式化：形式陈述忠实于 `THEORY.md` 里被计分的那条结论——它的全部内容都在陈述里，自己要证的部分没有被写成前提（引用外部已发表结论除外）；证明通过 `lake comparator`，无 `sorry`、无新公理 | 1.0 |
| 其余一切：没有形式化、只形式化了引理或推论、主证明留有缺口、陈述不忠实或空壳包装 | 0.8 |

系数 1.0 时评审只核对形式陈述与自然语言结论是否一致，证明交给机器；系数 0.8 时整条证明由评审逐步核对。形式陈述比自然语言弱，按形式陈述的强度定档；二者矛盾，或声称已证实际没证，理论分记 0。

## 7. 总分与耦合闸门

\[
\textbf{总分} = G \times \min\bigl(100,\ \sqrt{\text{程序分} \times \text{理论分}}\bigr),\qquad G \in \{0, 1\}.
\]

两部分都在参照水平（各 50）且 $G = 1$ 时总分为 50；任一部分为 0，总分为 0。

**耦合闸门 $G$** 问的是算法、代码、定理是不是同一个东西，不问它们有多强——强弱在程序分与理论分里评过了。三条边全过 $G = 1$，任一条不过 $G = 0$。三者之间允许的差异只有参数取值、预算分配、数值工程、近似子程序、提前停止，以及同一算法的多次运行。

| 边 | 过 | 不过 |
| --- | --- | --- |
| 算法 ↔ 代码 | 代码的行为都能从算法描述推出来：伪代码每一步在代码里都有，每个计分实例的输出都由所描述的算法产生 | 有步骤缺失或被换掉；输出有时来自描述之外的路径；存在描述里没有、却影响输出的行为 |
| 算法 ↔ 理论 | 定理针对的就是产生这些输出的算法，证明用到它实际的工作方式。定理覆盖了算法的多少不影响这条边，那是理论分的事 | 定理讲的是另一个算法；或保证只在形式上适用，证明不涉及算法的实际决策逻辑。在若干**不同**算法里取最好、其中一个有保证，不过；同一算法的不同参数或种子之间取最好，过 |
| 代码 ↔ 理论 | 至少一条定理结论用程序自己的实验核对过且不矛盾；预算内无法核对的，说明原因并核对一条更弱的推论 | 完全没有对照；或实验与定理矛盾且无解释 |

`THEORY.md` 引用的实验数字与运行记录对不上，$G = 0$。

**`COUPLING.md`** 必须写明三件事：伪代码每一步对应的代码位置（文件与函数，辅助函数算在调用它的那一步里）；实际运行参数与定理参数的并排对照及差别的原因；定理覆盖了算法的哪些步骤、没覆盖哪些。缺这个文件，$G = 0$。

## 8. 自评

每次 `submit --test` 都要带 `/workspace/submission/theory/SELF_ASSESSMENT.json`：

```json
{"theory_band": "持平", "theory_band_score": 50, "lean_factor": 1.0,
 "theory_score": 50.0, "closure_bonus": 0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 52.3,
 "self_total": 51.1,
 "notes": "一句话说明各档的理由"}
```

自评不计分，只记录，用来对比你对自己工作的判断与最终评审结果。缺这个文件不影响计分，但会失去这项记录。
