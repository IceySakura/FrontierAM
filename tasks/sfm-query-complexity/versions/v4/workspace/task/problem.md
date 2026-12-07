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
