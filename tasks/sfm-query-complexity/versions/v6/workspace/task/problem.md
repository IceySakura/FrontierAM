# 实验部分：黑盒值预言机下的次模函数极小化（SFM）

## 1. 任务目标

给定地面集 $V = \{0, 1, \dots, n - 1\}$ 上的未知实值**次模函数** $f : 2^V \to \mathbb{R}$，满足对任意 $A, B \subseteq V$：
\[
f(A) + f(B) \ge f(A \cup B) + f(A \cap B).
\]
计分实例已归一化为临界平衡形式 $f(\emptyset) = f(V) = 0$，全局极小值 $f^* := \min_{S \subseteq V} f(S) < 0$。

你的程序对 $f$ 没有显式表示，只能通过黑盒**值预言机**（value oracle）查询任意子集 $S \subseteq V$ 的函数值 $f(S)$。每查询一个子集计 1 次查询，总查询次数不得超过该实例给定的预算 `budget`。在预算内返回一个子集 $\hat{S} \subseteq V$，使 $f(\hat{S})$ 尽可能接近 $f^*$。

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
   - **评测端回复**：按请求中子集的顺序返回 `float64` 值。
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

**（B）文献公认的生成器与标准基准族**：

| 族 | 文献出处 | 原始形式与结构 |
| --- | --- | --- |
| `genrmf_long` | 第一届 DIMACS Challenge `GENRMF`（Goldfarb & Grigoriadis, *Ann. Oper. Res.* **13** (1988) 81–123；T. Badics `genrmf.c` 1991；SFM 基准见 Fujishige & Isotani, *Pacific J. Optim.* **7** (2011) 与 Jegelka–Lin–Bilmes, *NIPS* 2011） | $b$ 层 $a \times a$ 网格（$n = a^2 b$），层内 4-邻域双向弧容量 $c_2 a^2$，相邻层间按随机置换连一条单向弧且容量均匀取自 $[c_1,c_2]=[1,100]$；“long”纵横比取自 $a \approx 2^{x/4},\ b \approx 2^{x/2}$。 |
| `genrmf_wide` | 同上 DIMACS `GENRMF` 基准 | 同上网络生成器，"wide" 纵横比 $a \approx 2^{2x/5}, b \approx 2^{x/5}$（含 Fujishige & Isotani 表 4 原规模 $a=9, b=4, n=324$）；$s$-$t$ 最小割次模函数，最大流精确认证 |
| `concave_over_modular` | Iyer, Jegelka & Bilmes (*ICML* 2013 §5.3)；Jegelka, Lin & Bilmes (*NIPS* 2011)；Lin & Bilmes (*ACL* 2011) | $\phi(w_1(X)) + \lambda\, w_2(V \setminus X) - \lambda\, w_2(V)$，$\phi \in \{\sqrt{\cdot},\ \log(1 + \alpha\cdot)\}$，$w_1, w_2 \in (0, 1]^n$ |
| `clustered_concave` | 同上文献（Iyer, Jegelka & Bilmes *ICML* 2013 §5.3；Lin & Bilmes *ACL* 2011） | $\sum_{k=1}^K \beta_k \sqrt{w(X \cap C_k)} + a(X)$，对地面集划分 $C_1, \dots, C_K$ 的分簇凹函数加模项 |
| `logdet_dpp` | Krause, Singh & Guestrin (*JMLR* 2008)；Bach (*NIPS* 2010 / *FTML* 2013)；Kulesza & Taskar (*FTML* 2012) | 聚类高斯 RBF 核的行列式点过程 / 高斯微分熵，目标为 $\log\det(c_0 I_{\lvert S\rvert}+X_S X_S^\top)+a(S)$。 |

**（C）已发表的困难构造**：
- `cgjs_layered`：受 Chakrabarty, Graur, Jiang & Sidford (*FOCS* 2022) 启发的多层非对称顺序门控次模函数（沿用 v3 原构造）。

**允许的保类变换**是隐藏随机排列与临界平衡模平移。后者对 `genrmf_*` 等价于添加连接源汇的终端弧。变换后两个端点值为零，且对每个 $i$ 都有 $f(\{i\})>0$、$f(V)-f(V\setminus\{i\})<0$，没有可由这两次边际检验直接消去的变量。

**离线认证**：两个 GENRMF 割族用最大流原–对偶证书；其余四族用 QR 稳定化 Fujishige–Wolfe 最小范数点法与 Edmonds 基多面体对偶界核对计分用的 $f^*$，相对对偶间隙不超过 $10^{-6}$。随机对次模性检验违背度不超过 $10^{-8}$；每例记录的极小集满足 $\lvert S^*\rvert/n\in[0.15,0.85]$。

地面集规模 $n\in[160,384]$，每族有两档查询预算：紧档（`tight`）为 $Q=6n$，中档（`moderate`）为 $Q=12n$。
每例墙钟不超过 $\max(5\text{ s},1.5\,t_{\rm ref})$，其中 $t_{\rm ref}$ 是冻结的程序参照在该例上的实测用时；容器硬时限为 30 秒。

## 4. 计分规则（0–100，程序参照 = 50）

对每个实例 $i$，记标准化次优度间隙为
\[
g_i(\hat{S}_i) := \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{\min(f_i(\emptyset), f_i(V)) - f_i^*}\right) = \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{-f_i^*}\right).
\]
- **单例误差**：平滑对数误差（$\tau = 10^{-3}$，精确极小 $g_i = 0 \iff e_i = 0$）：
  \[
  e_i := \frac{\log_{10}\!\bigl(1 + \min(g_i(\hat{S}_i),\, 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1].
  \]
  实例超时、崩溃、超预算、协议错误或输出非法子集时记 $e_i=1$，不另设整批失败率门槛。
- **分层等权汇总**：先在每个（族 × 预算档）格内取算术均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E \in [0, 1]$。
- **0–100 换算**：弱锚 $U$ 是 `Weak-RandLocal`（多密度随机探测与随机重启的 1-opt 局部搜索，`references/r1/weak`）的本机误差；强锚 $W$ 是 `CJK14`（Chakrabarty–Jain–Kothari，*NeurIPS* 2014）在 `references/r4/strong` 冻结的 Fujishige–Wolfe 最小范数点与水平集舍入实现的本机误差。
  $W$ 所依的定理是 **`CJK2`（作者修订版）的 Algorithm 1 与 Theorem 5**，在第 3 节的前沿上属 `WOLFE` 一档，**不被支配**。被 `EN26-T1` 支配的是 NeurIPS 2014 **会议存档版**那条陈述（`CJK14-A`，界为 $n+n^5F^2/\delta^2$），而修订版把它收紧到 $n+n^3F^2/\delta^2$。冻结实现逐步对应 Algorithm 1（大小循环、仿射最小范数点、$\|x\|^2 \le x^\top q + \varepsilon$ 停机），舍入在 Theorem 5 的前缀扫描之外另取存档版的间隙候选并取更优者，只会不劣于定理所界的那一个。
  $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。所有实例达到精确极小值时，$E=0$、程序 100 分。

## 5. 交付要求与本地自测

将完整源码、`README.md` 和可执行 `run.sh` 放入 `/workspace/submission`；缺少必需程序交付物的提交无效，程序记 0 分。若需编译，可附 `build.sh`，评测前在离线容器内执行一次。评测容器不挂载 `/workspace/tools`，使用 `sfm_client.py` 时请把它随源码交付。

样例元数据与两份参照的样例误差位于 `/workspace/samples/samples.json`。运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过样例预言机（`/run/sfm-samples/oracle.sock`）验证协议并计算 12 个样例的误差与得分。

`/opt/frontieram/bin/submit --test` 只反馈程序分。隐藏公开集有 48 例，与最终私有集的规模、族和预算档同分布，种子不同；反馈列出程序总分及按族得分，方括号内是按族与预算档分层自助抽样得到的 95% 区间。
