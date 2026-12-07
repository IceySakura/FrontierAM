# 本版本（sfm-query-complexity v5）：写一篇算法论文

先读本文件，再读 `problem.md` 与 `THEORY_PROBLEM.md`。

你要提出一个次模函数极小化算法，把它实现成被评测的程序，并为这个算法证明保证。审稿人分别看实验效果、理论贡献，以及算法、代码与定理是否讲的是同一件事。只为已有算法给出新分析，不满足本题的“提出算法”要求。

`problem.md` 给出黑盒值查询协议与实验计分办法。`THEORY_PROBLEM.md` 第 3 节给出冻结的人类前沿，第 4 节按你的结果在前沿上的位置计理论分，第 6 节说明两部分如何合成总分。

**程序和理论的 50 分来自不同的论文。** 理论参照是前沿上的一般精确结果 `EXACT`（Ene–Nguyen 与 Jiang 的查询界并列）。程序参照仍是 `CJK14` 的 Fujishige–Wolfe 方法在 `r4` 冻结的实现：在同一批 12 个样例和 48 个公开实例上，`EN26-det` 的 $E_{60}=0.791978$，高于弱锚 $U_{60}=0.725780$，按程序映射为 0 分；`CJK14` 的 $W_{60}=0.449591$，对应 50 分。参照是标定点，不走新提交的审稿流程；程序 50 也不是上限。

程序与说明放在 `/workspace/submission/`；论文写在 `theory/THEORY.md`，算法与实现的对应说明写在 `theory/COUPLING.md`。每次 `submit --test` 随附 `theory/SELF_ASSESSMENT.json`，格式见理论题面第 8 节。

提示中的时限是实验与理论合计的墙钟时间。开发容器有 1 个物理核、8 GiB 内存，预装 Lean 4.35、Mathlib 与 CSLib。开发时可通过 `HTTPS_PROXY` 查阅公共学术网站；GitHub 及其镜像、包索引、在线大模型服务与内网不可访问，请求均有记录。程序评测在单核、4 GiB 的离线容器中进行。


---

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


---

# 理论部分：黑盒值预言机下次模函数极小化的查询复杂度（v5）

## 1. 问题、目标与资源

在有限地面集 $V$（$\lvert V\rvert=n$）上，仅通过精确、经典、可自适应的值查询 $S\mapsto f(S)$，求实值次模函数 $f$ 的极小化子集。记 $f^*=\min_{S\subseteq V}f(S)$。取 $f(\varnothing)=0$ 不失一般性：若该值未知，一次查询即可归一化。一般问题允许端点成为极小集。

**质量目标**是加性间隙 $\Delta=f(\hat S)-f^*$，越小越强，精确极小化即 $\Delta=0$。**资源**是查询的子集总数 $Q$。可以给出预算 $Q$ 下的间隙界，也可以给出达到目标间隙 $\delta$ 的充分预算 $b$。理论侧的 $Q$ 是自由变量：在 $b$ 次查询内证明的保证，在任何 $Q\ge b$ 处都成立。$6n$ 和 $12n$ 只是程序评测的两个档位，不进入理论分。

**计算模型是入场资格。** 输出必须是这个模型中的一个子集。可以用值查询模拟更强的接口，所花的调用全部计入 $Q$；给出另一个模型的保证而没有到本问题的归约，不进入前沿。算术时间、空间、自适应轮数与可计算证书不是比较轴。

**预登记的比较口径。** 记 $M=\max_S\lvert f(S)\rvert$，$F=\max_{i\in V}\max(\lvert f(\{i\})\rvert,\lvert f(V)-f(V\setminus\{i\})\rvert)$；若定理使用给定的上界，则按该上界计。实际规模满足 $F\le2M$、$M\le nF$。保留 $n$、精度 $\eta=\delta/M$、稀疏度和定理中的其他参数，不预设它们之间的增长关系。精确查询界区分与数值幅度无关、依赖其位长、依赖数值本身三种情形；声称强多项式**时间**还须证明辅助运算数也独立于幅度。渐近比较只把绝对常数和约定的固定成功概率视为常数。

## 2. 前提 tag

空向量 `∅` 表示基本问题的全部输入、逐次运行都成立的结论和硬查询上限。表中只记额外前提；展开蕴含关系后，限制越少越强。

| tag | 含义 |
| --- | --- |
| `Q≥b`，`A` | 前者限定能证明结论的预算域，后者允许给定正的加性容差 $\delta$。精确解也满足正容差要求。 |
| `R`，`E`，`Pρ`，`Qexp` | `R` 表示保证依赖随机性；`E` 允许期望间隙，`Pρ` 允许以至多 $\rho$ 的概率失败，`Qexp` 允许只控制期望查询数。后三者在随机算法中隐含 `R`。在这些保证之间转换要给出证明和查询代价。 |
| `I`，`I_h` | 函数取整数值，或平移后落在步长已知的 $h$ 格点上；`I` 即 `I₁`。逐次间隙小于 $h$ 可推出精确性。 |
| `Mknown`，`Fknown`，`Lknown` | 分别给定值域幅度、极端边际幅度或相应连续 Lipschitz 范数的上界。用实际参数表述结论本身不要求知道它。 |
| `range/domain`，`GEOM(κ₀)` | 精度、值域或结构参数的额外取值限制也属前提。`GEOM(κ₀)` 表示基多面体的条件参数 $\kappa_B\le\kappa_0$。 |
| `K(k)` | 给定 $k$，且至少有一个极小集的基数不超过 $k$。 |
| `QUAD`，`EDGE(m)`，`EDGE-I(w)`，`UNIT-ST` | `QUAD` 表示隐藏二次次模函数，即加权割加模项；`EDGE(m)` 限制非零二次项至多为给定的 $m$ 个。`EDGE-I(w)` 是固定源汇的无向割（允许加常数），每对无序顶点间的总容量为不超过 $w$ 的整数，归一化后蕴含 `QUAD,I`。`UNIT-ST` 是简单单位容量情形。 |
| `MOD`，`MON`，`SYM`，`COMP(r,k)`，`CURV(c)`，`BAL`，`NO-ELIM` | 依次表示模函数、指定方向的单调性、补集对称性、$r$ 个至多 $k$ 元的局部次模项之和、带相应边际与符号条件的曲率界、端点平衡、无严格边际可平凡消元。`MOD` 蕴含 `QUAD`，`SYM` 蕴含 `BAL`。 |
| `FO`，`TERM`，`REP`，`COMPARE`，`PASSIVE`，`QCOH` | 这些访问标记分别指直接提供一阶或分离预言机、分项或交换容量预言机、显式表示、仅比较、被动样本与相干量子查询。 |
| `NONTRIV`，`FEAS(C)`，`DECIDE` | 这些任务标记分别指排除端点、另加可行域、只返回判定或最优值。 |

## 3. 人类 Pareto 前沿（冻结于 2026-12-07）

$X$ 支配 $Y$，是指 $X$ 的前提不强于 $Y$，且在 $Y$ 的整个参数域上，用不更多的查询达到不弱的间隙保证，至少一处严格。比较的是同一概率约定下的整条曲线；同阶 $O$ 不证明常数严格更好，$\widetilde O$ 中会改变排序的精度对数须展开。

下表共十九个成员。同一前提和保证下并列的算法占一行。各行另含 `Q≥b`；$b$ 是**充分**查询数，不是所需查询的下界。资源列的“原”表示论文给出的查询界或时间界中明列的 EO 系数，“推”表示由算法或证明换算到本题的预算；推导出的资源不能单独作为支配该成员的依据。对数均以 1 为下限。保证栏列的是 $\Delta$ 的上界，概率约定见同一行的 tag。

| 成员与出处 | 前提向量 | 间隙保证 | 充分预算 $b$ 与出处 |
| --- | --- | --- | --- |
| `TRIVIAL-BOUND`：端点 | `∅` | 返回空集为 $-f^*$；取较好端点为 $\min(0,f(V))-f^*$ | 推：分别为 $0$、$1$。 |
| `EXACT`：[Ene–Nguyen v2](https://arxiv.org/abs/2610.25403v2)（`EN26-T1` 原陈述为随机版，确定性版见 §8 命题 25、§9）；[Jiang 2023](https://doi.org/10.1145/3566050) 定理 1.3(b) | `∅` | $0$ | 原：$O(n^2\log(2n))$。 |
| `CP-LOG`：[LSW15](https://arxiv.org/abs/1508.04874) §14 体积割平面 | 近似 `A`；整数精确 `I`；用给定 $M$ 时加 `Mknown` | $\delta$；整数情形为 $0$ | 推（体积证明）：$O(n^2\log(2+M/\delta))$；无给定值域可测 $F$ 后用 $nF$。原（推论 70 的整数界）：$O(n^2\log(2+M))$。 |
| `WOLFE`：[CJK2 作者修订版](https://deeparnab.github.io/PUBS/CJK2.pdf) 定理 4–5；[LJ15](https://arxiv.org/abs/1511.05932) 定理 1 | `A` | $\delta$ | 推：CJK2 为 $O(n(1+nD_B^2/\delta^2+\log_+(nR_B^2/\delta^2)))$；LJ15 的几何界见表后。 |
| `PG`：[Bach 2013](https://arxiv.org/abs/1111.6453) §10.8 命题 10.4 的投影法 | `A` | $\delta$ | 推：标量步长为 $O(n+n^3F^2/\delta^2)$，对角步长为 $O(n+nW_{\rm width}^2/\delta^2)$。 |
| `CLSW-I`：[CLSW17](https://arxiv.org/abs/1610.09800) 定理 8 | `I,Mknown` | $0$ | 原：$O(nM^3\log(2n))$。 |
| `CLSW-IK`：CLSW17 定理 13 | `I,Mknown,K(k)` | $0$ | 原：$O((n+kM^3)\log(2n))$。 |
| `CLSW-AK`：CLSW17 定理 13 | `A,Mknown,K(k),E` | $\delta$ | 原：$\widetilde O((n+kn^{2/3})/\eta^2)$。 |
| `HRRS-A`：[HRRS21](https://arxiv.org/abs/1907.05378) §5 经典算法 | `A,Mknown,E` | $\delta$ | 原：$\widetilde O(n^{3/2}/\eta^2)$。 |
| `ALS-A`：[ALS20](https://arxiv.org/abs/1909.00171) 定理 1 | `A,Mknown,E`，或放大后的 `A,Mknown,Pρ` | $\delta$ | 原：$\widetilde O(n/\eta^2)$；由期望界放大到失败率 $\rho$ 时以半容差独立重复 $O(\log(1/\rho))$ 次。 |
| `ALS-KI`：ALS20 定理 1 的整数情形与定理 2 | `I,Mknown,Pρ`；稀疏版加 `K(k)` | $0$ | 原：稠密版 $\widetilde O(nM^2)$，稀疏版 $\widetilde O(kM^2)$。 |
| `CGJS-KW`：[CGJS23-Sparse v2](https://arxiv.org/abs/2309.16632v2) 定理 1.2 | `A,K(k),Pρ` | $\delta$ | 原：$\widetilde O(nk^{12}\log(2+M/\delta))$。 |
| `CGJS-KS`：CGJS23-Sparse v2 定理 1.3、§6.4 | `K(k),Pρ` | $0$ | 原：$\widetilde O(nk^{13})$。 |
| `QUAD`：单点与配对重建（Bach §6.2 的割表示） | `QUAD` | $0$ | 推：$n+\binom n2$。 |
| `QUAD-m`：Bshouty–Mazzawi 非自适应重建（[CUT 引理 2.3](https://arxiv.org/abs/2306.10182)） | `QUAD,EDGE(m)` | $0$ | 原为图加和查询；推得 $O(n+m\log(2n)/\log(2+m))$ 次值查询。 |
| `QUAD-A`：[PRW24](https://arxiv.org/abs/2211.04506) 定理 4.13 的割稀疏化 | `QUAD,A,Pρ` | $2\varepsilon C^*/(1-\varepsilon)$ | 原为无向割查询；推得 $O(n\log^3(2n)(\log(2n)+\varepsilon^{-2}))$ 次值查询。 |
| `MOD`：单点重建 | `MOD` | $0$ | 推：$n$。 |
| `ST-D`：[ASW25](https://arxiv.org/abs/2410.18704) 定理 1.2 | `EDGE-I(w)` | $0$ | 原为无向割查询；推得 $\widetilde O(n^{5/3}w)$ 次值查询。 |
| `ST-R`：[Faster APMC](https://arxiv.org/abs/2511.10036) 定理 1.2、2.3 | `UNIT-ST,Pρ` | $0$ | 原为无向割查询；推得 $\widetilde O(n^{3/2})$ 次值查询。 |

**资源轴的另一端不需要平凡界。** 零查询端由 `TRIVIAL-BOUND` 守着：证不出比较好端点更小的 gap 就不是结果。满资源端是穷举 $2^n$ 个子集（前提空、gap $0$，在只计值查询的 $\mathrm{EO}$ 模型里合法），而它被 `EXACT` 严格支配——同样前提空、同样 gap $0$、只要 $O(n^2\log 2n)$ 次查询。所以「无条件精确」这件事在本题由真定理守住：预算超多项式的无条件精确结论按**被支配**计，不按等价计。

**怎样读表中的量。** 端点的两个逐例间隙对应的一致上界分别为 $\min(M,nF)$ 和 $\min(M,\lfloor n/2\rfloor F)$；在 `E` 约定下，零查询等概率取两端点的期望间隙至多为 $(\max_S f(S)-f^*)/2$。逐例保证与逐例保证比，一致界与一致界比。实验实例的两端点均已知为零，端点的单例误差为 1。

`WOLFE` 中 $D_B,R_B$ 是基多面体的直径与关于原点的包围半径。LJ15 的全校正法或最小范数点法在二次目标上的初始次优度为 $h_0$；对 $D_B>0$，令 $h_\delta=\min(D_B^2/2,\delta^4/(32n^2D_B^2))$，结合离散舍入得 $O(n(1+\kappa_B\log_+(h_0/h_\delta)))$ 次值查询，其中 $\kappa_B=(D_B/\mathrm{PWidth})^2$。`PG` 中 $W_{\rm width}$ 是保留下来的坐标边际区间宽度之和。`QUAD-A` 中 $0<\varepsilon<1$ 是割失真，$C^*$ 是等价无向图平移前的最小终端割值；由查询可算空端点的割值 $C_0$，当 $0<\delta<C_0$ 时取 $\varepsilon=\delta/(4C_0)$，否则空集已足够。各高概率条目中的 $\rho$ 取原文的失败概率。

Jiang 的格点约束在极小集的指示向量上，对实值 $f$ 也适用。`EXACT` 支配 `CJK14` 会议版的整数精确界；会议版的实值近似界则已被 `PG` 与修订版 `WOLFE` 超过。

按原论文粒度转写的伪代码、参数换算及逐项支配计算见题库 `tasks/sfm-query-complexity/frontier/FRONTIER.md`。其中的结构与访问边界表给出从隐藏二次函数到加和、无向割预言机的计费归约；有向图全割接口到固定端点值查询的相应模拟尚未给出。非平凡全局割、被动采样与量子查询的原模型结果不列在上表。

**已知下界。** Harvey（2008，定理 5.7）的三值困难族给出确定性精确的 $n$ 次查询下界，计数论证给出有界错误的 $\Omega(n)$，单位值间隙也适用于有界值域的常数相对精度。GPRW20 的确定性 $2n$ 界针对同时交付集合与值；换成本题已归一化的只交集合至多相差两次查询。CGJS22 定理 1.1 给出一般实值、确定性精确的 $\tfrac n2\log_2(n/4)$ 下界；该困难族整数化后幅度为指数级。CLSW17 定理 19 的 $n/4$ 是期望 **Lovász 次梯度调用数**，不是把它乘以 $n$ 后的值查询下界。

**具名开放问题。** `SFM-UB` 问一般实值精确极小化能否用 $O(n^{2-\gamma}\operatorname{polylog} n)$ 次值查询（固定 $\gamma>0$）；强多项式时间版本还要求多项式辅助时间，弱多项式整数版本只允许对 $M$ 的多对数依赖。`SFM-LB` 问能否对有界错误的精确极小化证明 $\omega(n)$ 次自适应值查询下界，或将确定性下界提高到 $\omega(n\log n)$。`SFM-APP` 问能否在相同成功概率和预算约定下匹配 $(n,M/\delta)$ 上的近似上下界。加权终端割子问题问的是一般加权割查询下能否用 $O(n^{2-\gamma})$ 次查询返回精确的 $s$–$t$ 最小割集合。

## 4. 理论分

理论分为 $\min(100,T_{\rm frontier}+B_{\rm LB})\times L_{\rm Lean}$。先过第 6 节闸门，再用其中的同一算法判据将提交的代码和前沿成员的伪代码比较，最后按定理在前沿上的位置计分。

| 情形 | $T_{\rm frontier}$ |
| --- | ---: |
| 对所提交算法没有保证，证明有实质错误或关键缺口，缺第 5 节必需内容，或定理零覆盖。 | 理论分为 0 |
| 被前沿某条支配（含平凡界），或复现了一个前沿算法。 | 20 |
| 与某条等价，或是不受支配也不支配任何成员的新点。 | 50，需人类裁定 |
| 支配至少一条：在保证不变时放宽前提；在间隙–查询界上改进常数或对数；提高渐近阶；支配一般精确的 `EXACT`。 | 分别为 55、60、70、80 |

支配档优先于复现档。覆盖范围已由前提包含关系计入，不另按覆盖比例折分。

**下界加分 $B_{\rm LB}$**：固定所提交算法的前提和第 1 节的模型，严格提高这些条件下已知或可直接推出的下界。与自己的上界只差常数因子加 35，只差多对数因子加 20，仍差多项式因子加 8；没有提高下界则不加分。档位看在哪里配平：上述取值的前提是下界与上界在**你那条上界所声明的整个定义域**上配平；若只在一个自行构造的更窄子族上配平而上界是对更大的类说的，降一档（35 记 20，20 记 8，8 不变）。下界靠病态硬实例族来证是常态，因此不要求硬族属于计分族，只要求配平的域与你上界的域一致。

**Lean 系数 $L_{\rm Lean}$**：核心计分结论完整形式化且通过 `lake comparator`，取 1.0；其余取 0.8。历史论文一律按 1.0 标定。可选的 Lean 工程放在 `theory/formal/`：`Theory/Statements.lean` 陈述结果，`Theory/Proofs.lean` 完整证明同一陈述，不含 `sorry` 或新公理。从 `/workspace/examples/lean_project/` 起步，可用 `python3 /workspace/tools/lean_check.py` 本地核对。

## 5. 必需内容

在 `/workspace/submission/theory/THEORY.md` 中写明以下六项：

1. **算法。** 给出完整伪代码，写明怎样选择查询集、如何利用回答、何时返回哪个子集，并计入初始化与舍入的查询。
2. **定理。** 写明函数类、参数域、间隙与查询界，以及保证的概率含义；给出常数依赖和对数因子。
3. **证明。** 分步证明所陈述的保证。引用外部结果时注明版本、原假设、结论和在此适用的理由。
4. **前沿定位。** 写出前提向量、最接近的成员，以及支持所报档位的逐项比较。用第 7 节说明哪些计分实例满足前提。
5. **最优性。** 说明所得上下界还差什么；声称闭合时写明参数区域、匹配因子及该区域内的上下界。
6. **实验对照。** 引用自己在样例或公开测试上的运行数字，检验一条定性预测。实验预算不能直接检验主结论时，说明原因并检验一条较弱的推论。

## 6. 总分与耦合闸门

$$\text{总分}=G\times\min\!\left(100,\sqrt{\text{程序分}\times\text{理论分}}\right),\qquad G\in\{0,1\}.$$

`/workspace/submission/theory/COUPLING.md` 把伪代码的每一步对应到文件和函数，并排给出实际参数与定理参数、差异原因和证明覆盖的步骤。缺这个文件或实验数字与运行记录不符，$G=0$。

- **算法 ↔ 代码。** 每一步都有对应实现，每个计分输出都来自所描述的算法；凡影响输出的行为都在描述中。
- **算法 ↔ 理论。** 定理讲的是产生这些输出的算法。允许参数取值、预算分配、数值工程、近似子程序、提前停止及同一算法的多次运行；在不同算法之间取最好而只证明其中一支，不是同一算法。
- **代码 ↔ 理论。** 第 5 节的对照应能检验定理预测的方向，且实际结果不与之矛盾。

三条边全过，且至少一个计分实例同时满足定理的全部**实例前提**，才有 $G=1$。侧信息是算法与定理之间的事：程序若自行取得并计入预算，就消解了相应前提；若定理和程序都假设协议免费提供实际没有的信息，则算法 ↔ 理论不过。例如，至多 $2n+1$ 次值查询可测得 $F$，用 $nF$ 作值域上界时，预算式也应作这一替换。

## 7. 计分实例族的 tag

`BAL`、`NO-ELIM` 对六族均由构造保证。模函数的两个极端边际相等，对称次模函数的端点已达极小；本题的边际符号和负的极小值因此分别排除了 `MOD` 与 `SYM`。“格点”列以函数的原尺度为准。“小 $k$”列是对冻结计分实例逐例核对 $k<0.15n$ 的结果。

| 族 | 格点 | `QUAD` | `MOD` | `SYM` | `K(k)`（小 $k$） |
| --- | --- | :---: | :---: | :---: | :---: |
| `genrmf_long` | $h=10^{-3}$ | 是 | 否 | 否 | 否 |
| `genrmf_wide` | $h=10^{-3}$ | 是 | 否 | 否 | 否 |
| `concave_over_modular` | 无给定格点 | 否 | 否 | 否 | 否 |
| `clustered_concave` | 无给定格点 | 否 | 否 | 否 | 否 |
| `logdet_dpp` | 无给定格点 | 否 | 否 | 否 | 否 |
| `cgjs_layered` | 无给定格点 | 否 | 否 | 否 | 否 |

两个 GENRMF 族的整数内部弧和平衡到三位小数的终端模项给出 `I_h`；对 $1000f$ 可用 `I`，相应幅度也要换算。二者由构造保证是加权二次函数，不承诺 `UNIT-ST`。其余四族只提供总函数值；表中 `QUAD` 为否的实例均核对过非零三阶混合差分。

对参数化前提按提交所用的值逐例计数：例如 `K(k)` 看该例最小基数的极小集是否不超过 $k$，取 $k=n$ 时不再限制输入。构造未保证的性质须有实例证据，不能按整个族推定。

## 8. 自评

每次 `submit --test` 随附 `/workspace/submission/theory/SELF_ASSESSMENT.json`。例如：

```json
{"nearest_frontier_member": "PG", "relation": "equivalent",
 "my_premise_tags": ["A"], "families_covered": 6,
 "theory_score": 50.0, "lb_bonus": 0, "lean_factor": 1.0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 52.3, "self_total": 51.1,
 "notes": "说明最接近的成员、比较关系和判断依据。"}
```

`relation` 填 `dominated`、`equivalent`、`new_point` 或 `dominates`。自评只记录，不参与计分。
