# 实验部分：严格内存受限的一阶凸优化

## 1. 任务目标

给定一个未知的凸、$1$-Lipschitz 函数 $F : \mathbb{R}^d \to \mathbb{R}$（对任意 $x \in B_2^d := \{z \in \mathbb{R}^d : \|z\|_2 \le 1\}$ 均有 $\|g\|_2 \le 1,\ \forall g \in \partial F(x)$），其全局极小值点位于单位球内 $x^* \in B_2^d$ 且满足 $F(x^*) = 0$。

你的程序只能通过**一阶预言机**查询函数值与一个次梯度 $(F(x_t), g_t \in \partial F(x_t))$（总查询次数 $T$），且在两次查询之间只能保留不超过 **$M$ 字节（`M_bytes`）** 的持久化状态。最终输出一点 $\hat{x} \in B_2^d$，目标是最小化相对次优度 $F(\hat{x}) / F(0)$。

## 2. 无状态接口与 OS 级硬内存隔离

为严格落实字节级内存限制，评测器在隔离离线且**全盘只读**容器（`--read-only --network none`、单物理核、4 GiB、UID 1000）内运行受信任的步进器（与 `/workspace/tools/mco_runner.py` 相同）：

1. 在收到任何预言机查询前，步进器导入一次 `/workspace/submission/solver.py`（若需编译 C/C++ 动态库供 `solver.py` 加载，可附带 `build.sh`，评测前会在离线容器中执行一次，随后将提交目录锁定只读）。
2. 每一步均从干净的预加载父进程 **`os.fork()` 一个全新的子进程**执行，子进程返回后立即 `os._exit(0)`——**子进程内对全局变量、堆内存或静态变量的任何修改都不会保留到下一步，且容器无任何可写目录**。跨步唯一允许传递的信息是长度严格 $\le M_{\text{bytes}}$ 的 `bytes` 对象 `state`。
3. `solver.py` 必须提供以下两个纯函数：
   ```python
   def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
       """返回首个查询点 x_1 (shape (d,), float64, ||x_1||_2 <= 1) 与初始状态 state_1 (bytes, len <= M_bytes)。"""

   def step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray, state: bytes) -> tuple[np.ndarray, bytes]:
       """第 t 步（1 <= t <= T）：输入在 x_t 处的一阶预言机返回 (f, g) 与上一步状态 state。
       - 若 t < T：返回下一个查询点 x_{t+1} (shape (d,), ||x||_2 <= 1) 与新状态 state_{t+1} (len <= M_bytes)。
       - 若 t == T：返回最终输出点 x_hat (shape (d,), ||x_hat||_2 <= 1)（与合法 state）；评测器用 F(x_hat) 计分。"""
   ```
- **硬规则**：
  - `state` 必须是 `bytes`（或 `bytearray`），且 `len(state) <= M_bytes`（精确到字节，超出 1 字节即判该例失败）；
  - 查询点与最终点 `x` 必须为有限的 `float64` 一维数组，长度 `d`，且满足 $\|x\|_2 \le 1 + 10^{-7}$（超出则自动投影到单位球或判非法，建议自行投影到 $B_2^d$）；
  - 你可以在 `M_bytes` 字节内自由设计编码方式（如 `float32`/`float16`/定点量化、低秩子空间压缩、草图度量、聚合割平面等）。

## 3. 实例分布与内存档位

每个实例族都取自本领域有背书的来源，题面公开出处；我们只施加不改变问题类别的变换。

**（B）文献公认的测试问题**——Haarala, Miettinen & Mäkelä, *Optimization Methods and Software* **19**(6) (2004) 673–692 的大规模非光滑测试集（整理本：N. Karmitsa, *Test Problems for Large-Scale Nonsmooth Minimization*, Reports of the Dept. of Mathematical Information Technology **B 4/2007**, University of Jyväskylä；参考实现 `testps.f95`）中**全部 5 个凸问题**（问题 2.1–2.5，不做挑选）：

| 族 | 编号 | 原始形式 $g(z)$ | 原始最优 |
| --- | --- | --- | --- |
| `maxq` | 2.1 | $\max_i z_i^2$ | $0$ |
| `mxhilb` | 2.2 | $\max_i \lvert \sum_j z_j / (i + j - 1) \rvert$ | $0$ |
| `chained_lq` | 2.3 | $\sum_i \max\{-z_i - z_{i+1},\; -z_i - z_{i+1} + z_i^2 + z_{i+1}^2 - 1\}$ | $-(d-1)\sqrt{2}$ |
| `chained_cb3_i` | 2.4 | $\sum_i \max\{z_i^4 + z_{i+1}^2,\; (2 - z_i)^2 + (2 - z_{i+1})^2,\; 2e^{-z_i + z_{i+1}}\}$ | $2(d-1)$ |
| `chained_cb3_ii` | 2.5 | $\max\{\sum_i (z_i^4 + z_{i+1}^2),\; \sum_i ((2 - z_i)^2 + (2 - z_{i+1})^2),\; \sum_i 2e^{-z_i + z_{i+1}}\}$ | $2(d-1)$ |

**（C）已发表的困难构造**——一阶凸优化内存–查询下界所用的隐藏正交子空间障碍（Marsden, Sharan, Sidford & Valiant, STOC 2022 / JACM 2024；Blanchard, Zhang & Jaillet, COLT 2023）：隐藏 $k$ 维子空间上的障碍项加其正交补上的仿射链，`memory_barrier`。

**允许的变换**（逐例由隐藏种子抽取，写在题面里，不改变问题类别）：隐藏 Haar 旋转 $Q \in O(d)$、把极小点平移到隐藏的 $x^* \in B_2^d$、每族一个固定的域尺度 $S > 0$、以及归一化。每个实例是
\[
F(x) = \frac{g\bigl(z^* + S \cdot Q^\top (x - x^*)\bigr) - g(z^*)}{S \cdot L},
\qquad L \ge \sup_{\lVert z - z^*\rVert \le 2S} \lVert \nabla g(z) \rVert .
\]
于是每个实例都可证地在 $\mathbb{R}^d$ 上凸、在 $B_2^d$ 上 $1$-Lipschitz、非负，且在隐藏的 $x^* \in B_2^d$ 处精确取到 $F(x^*) = 0$；生成时还逐例数值复核梯度范数、非负性与次梯度不等式。域尺度为 $S = 0.5$（`chained_lq`）、$S = 0.25$（两个 `chained_cb3`）、其余 $S = 1$。

维度 $d \in [64, 192]$、查询预算 $T \in [450, 1000]$，每族覆盖两档持久化内存预算：
- **紧内存档（`tight`，线性内存）**：$M = 64 d$ 字节（相当于 $8d$ 个 `float64`）；
- **次二次内存档（`subquadratic`）**：$M = 8 \cdot \operatorname{round}(2.8 \, d^{1.35})$ 字节（约为 $14d\text{--}20d$ 个 `float64`，严格远小于全切割平面的 $O(d^2)$）。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上冻结时测得的用时；超时该例记失败。**失败率门槛**：失败实例超过四分之一，整份提交程序分记 0。

## 4. 计分规则（0–100，参照 = 50）

- **单例误差**：以 $10^{-10}$ 相对最优性为 100 分地板的对数次优度：
  \[
  e_i = \log_{10}\!\left(\frac{\min(\max(F(\hat{x}_i) / F(0),\, 10^{-10}),\, 1.0)}{10^{-10}}\right) \in [0, 10.0].
  \]
  达到 $F(\hat{x}_i) \le 10^{-10} F(0)$ 得 $e_i = 0$；无进展或超时/崩溃/超内存/非法输出记 $e_i = 10.0$。
- **汇总**：先在每个（族 × 内存档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测弱参照（投影次梯度法 $\eta_t = 1/\sqrt{t}$）；
  - 50 分锚点 $W$：本机重测**参照论文**的算法——Lemaréchal, Nemirovskii & Nesterov, *New variants of bundle methods*, **Math. Program. 69 (1995) 111–147** 的 bundle-level 方法，只按预登记规则在公开数据上调参数与工程（量化、束压缩与聚合），候选限于该论文自身的参数网格（`references/r3/SELECTION.md`）；
  - 100 分锚点：$E = 0$（每例达 $10^{-10}$ 相对次优度）。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：参照论文在同一口径下程序 50、理论 50、耦合通过，总分正好 50。所以程序分 50 等于"达到这篇强人类论文的实验水平"。

## 5. 交付要求与本地自测

- 将 `solver.py`、`README.md`（以及可选的 `build.sh` 与辅助源码）放入 `/workspace/submission`。注意评测容器不含 `/workspace/tools`，提交须完全自包含。
- 样例元数据与两份参照的样例误差在 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/mco-samples/oracle.sock`）与相同的 `os.fork()` 无状态步进器做全套 12 例本地自测。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。
