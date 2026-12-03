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
   - **索引列表格式**（直观方便，每个列表为 `0..n-1` 中互异的升序整数，列表内每个子集计 1 次查询）：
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

## 3. 实例分布、防捷径性质与预算档位

测试集覆盖 6 个互补的困难次模族（同时包含组合割/覆盖与非图割连续/非线性次模函数），地面集维度 $n \in [160, 384]$：
- `graph_cut`：多尺度受挫加权图 $s$-$t$ 割 + 模项（大小不一的块、块内稀疏重尾边、块间长程桥接 + 稠密背景耦合）；
- `hypergraph_cut`：多尺度高阶全有或全无超图割（超边大小 $4\text{--}10$）+ 受挫模项；
- `coverage_fl`：多尺度共享客户加权覆盖减去受挫模奖励（含高个体回报诱饵块）；
- `logdet_dpp`：随机 Haar 正交旋转的多尺度对数行列式 / 高斯熵 $\log\det(c_0 I_{|S|} + X_S X_S^\top) + a(S)$（严格非图割）；
- `smooth_concave`：多尺度重叠非线性凹函数之和 $\sum_r \beta_r ((1 + w^{(r)}(S))^{\gamma_r} - 1) + a(S)$（锐饱和 vs 弱饱和诱饵）；
- `cgjs_layered`：受 `CGJS22` 启发的多层非对称顺序门控次模函数（层级几何衰减 + 层间稀疏有向门控 + 与层目标无关的内聚组 + 局部凹饱和）。

**每个实例均满足严格的防捷径与健康保证**：
- 全部变量均不可平凡消元：$f(\{i\}) > 0$ 且 $f(V) - f(V \setminus \{i\}) < 0$ 对**全部** $i \in V$ 成立（`elim_count == 0`），按单点/补单点边际排序完全失效；
- 地面集索引经独立隐藏随机排列 $\pi$ 打乱，且多尺度结构横跨 $10\times\text{--}30\times$ 权重跨度并含 $22\%\text{--}35\%$ 受挫模偏置；
- 精确全局极小值 $f^*$ 已由离线最大流或 QR 稳定化 Fujishige–Wolfe MNP 通过 Edmonds 极小–极大对偶严格认证（相对对偶间隙 $\le 10^{-6}$），且最优集严格居中（$|S^*|/n \in [0.15, 0.85]$）。

每个族均在两档严格次二次预算下评测：
- **紧预算档（`tight`）**：$Q = 6n$（至多允许 6 次完整 Lovász 次梯度，远低于 $n^2$）；
- **中预算档（`moderate`）**：$Q = 12n$（至多允许 12 次完整 Lovász 次梯度，位于 $\Theta(n \log n)$ 前沿）。

单实例墙钟可行性上限为 30 秒，实例间彻底清空进程与 `/tmp`。

## 4. 计分规则（0–100，参照 = 50）

对每个实例 $i$，记标准化次优度间隙为
\[
g_i(\hat{S}_i) := \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{\min(f_i(\emptyset), f_i(V)) - f_i^*}\right) = \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{-f_i^*}\right).
\]
- **单例误差**：平滑对数误差（$\tau = 10^{-3}$，跨三个数量级保持高分辨率，且精确极小 $g_i = 0 \iff e_i = 0$）：
  \[
  e_i := \frac{\log_{10}\!\bigl(1 + \min(g_i(\hat{S}_i),\, 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1].
  \]
  单实例超时、崩溃、超预算、协议错误或输出非法子集时记 $e_i = 1.0$（若超过半数实例失败或缺少必需交付文件，则整份提交无效记 0 分）。
- **分层等权汇总**：先在每个（族 × 预算档）格内取算术均值，再对每族的两个预算档等权平均，最后对 6 族等权平均，得原始指标 $E \in [0, 1]$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`Weak-RandLocal`：$1n$ 多密度随机探测 + 随机重启 1-opt 局部搜索）；
  - 50 分锚点 $W$：本机重测的强人类参照（两阶段收缩–限制（逐步放大）的全历史 QR-稳定 Fujishige–Wolfe 最小范数点法 + 水平集与块扫描取整 + 最小范数点引导的缓存 1-opt 精修，Wolfe 1976 / Fujishige 1980 / Fujishige–Isotani 2011 / Bach 2013 / Chakrabarty–Jain–Kothari 2014；由只用公开数据的预登记扫参从 30 个已发表方法配置中选出）；
  - 100 分锚点：精确认证全局极小值 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

## 5. 交付要求与本地自测

- 将完整源码、`README.md` 和可执行 `run.sh`（若需编译 C/C++，可附带 `build.sh`，评测前将在离线容器内自动执行一次）放入 `/workspace/submission`。
- **重要提醒**：评测容器只挂载 `/workspace/submission`，**不含 `/workspace/tools`**！若你的代码要复用 `sfm_client.py`，请务必将其一并复制到 `/workspace/submission/` 目录内，保证提交完全自包含。
- 样例元数据与两份参照的样例误差位于 `/workspace/samples/samples.json`；运行
  ```bash
  python3 /workspace/tools/local_eval.py /workspace/submission
  ```
  可通过宿主样例预言机（`/run/sfm-samples/oracle.sock`）本地验证协议并计算 12 个样例的误差与得分。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。
