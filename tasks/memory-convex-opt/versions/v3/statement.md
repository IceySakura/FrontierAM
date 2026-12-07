# 本版本（memory-convex-opt v3）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：在严格的 OS 级持久化字节内存上限 $M$ 与查询预算 $T$ 下，编写只访问一阶预言机 $(F(x), g \in \partial F(x))$ 的无状态步进求解器 `solver.py`，极小化单位球 $B_2^d$ 上的 1-Lipschitz 凸函数。交付完整源码与 `README.md` 于 `/workspace/submission`。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证，与参照论文 Lemaréchal–Nemirovskii–Nesterov (*Math. Program.* 69, 1995) 为 bundle-level 方法证明的保证逐维比较。交付 `/workspace/submission/theory/THEORY.md`；Lean 4 形式化是鼓励项（`theory/formal/`），只看核心结果是否被完整形式化，系数 1.0 或 0.8。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`，写明伪代码每一步对应的代码位置、实际参数与定理参数的对照、定理覆盖了算法的哪些步骤。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时按 `THEORY_PROBLEM.md` 第 8 节更新。不计入成绩，只记录。

**计分**：总分 = 耦合闸门 $G$ × $\sqrt{\text{程序分} \times \text{理论分}}$，$G \in \{0, 1\}$。两部分各 0–100，参照 = 50。

**50 分是什么**：参照论文 `LNN95` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。拿到 50 分等于达到这篇强人类论文的水平。

**耦合闸门**（`THEORY_PROBLEM.md` 第 7 节）只问身份、不问强弱，三条边全过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的实际结果对过账。任一条不过，总分为 0。最常见的失败是：主程序在多个**不同**方法里取最好、或按实例特征切到定理没覆盖的分支，而定理只讲其中一支。定理覆盖算法的多少**不影响**闸门，只影响理论分。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。

**联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，而评分标准是公开的。`python3 /workspace/tools/local_eval.py <目录>` 在样例上自测程序，`python3 /workspace/tools/lean_check.py` 本地校验形式化。

---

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

---

# 理论部分：严格内存受限的一阶凸优化（v3）

本部分与实验部分（`problem.md`）各自计分（0–100，参照 = 50），**总分 = 耦合闸门 × $\sqrt{\text{程序分} \times \text{理论分}}$**（第 7 节）。两部分针对同一个计算问题：在严格持久化比特内存上限 $m$ 与查询预算 $T$ 下，仅通过一阶预言机极小化单位球 $B_2^d$ 上的 $1$-Lipschitz 凸函数。

**本版本按算法论文的审稿口径评判。** 一篇应用数学算法论文有三样东西：提出的算法、它的代码实现、它的理论保证。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。你要交的就是这样一篇论文：提出一个算法，把它实现出来作为被评测的程序，并为**这个算法本身**证明保证。

- 理论必须给出你所提出算法的保证。只证下界、或只分析一个你没有运行的算法，理论分记 0。
- 定理有多强（覆盖整个算法还是某个子过程、界紧不紧、假设强不强）在理论分里评。
- 三者是不是同一回事，由耦合闸门判（第 7 节），不过即总分为 0。

## 1. 数学模型与定义

设整数 $d \ge 3$，$B_2^d := \{x \in \mathbb{R}^d : \|x\|_2 \le 1\}$，记 $\mathcal{F}_d$ 为定义在 $\mathbb{R}^d$ 上、$1$-Lipschitz 且在 $B_2^d$ 内存在全局极小值点的全部凸函数之集合。

**有限内存一阶算法模型（Woodworth & Srebro, COLT 2019）**：
- 内存 $m$ 比特、查询 $T$ 次的**确定性**算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{det}}(m, T)$ 由预先固定的映射 $\phi_t : \{0,1\}^m \to \mathbb{R}^d$、$\psi_t : \{0,1\}^m \times \mathbb{R} \times \mathbb{R}^d \to \{0,1\}^m$（$1 \le t \le T$）与输出映射 $\zeta : \{0,1\}^m \to \mathbb{R}^d$ 组成：从 $\mu_1 = 0$ 出发，第 $t$ 步查询 $x_t = \phi_t(\mu_t)$，收到 $F(x_t)$ 与某个次梯度 $g_t \in \partial F(x_t)$，更新 $\mu_{t+1} = \psi_t(\mu_t, F(x_t), g_t)$，最终输出 $\hat{x} = \zeta(\mu_{T+1})$。精度保证须对**任意**合法次梯度选择成立。
- **随机化**算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{rand}}(m, T)$ 允许每步读取独立随机比特（种子不计入 $m$，但跨步记忆必须全部通过 $m$ 比特状态传递），要求对每个 $F \in \mathcal{F}_d$ 以概率 $\ge 2/3$（或 $1 - \delta$）满足 $F(\hat{x}) - \min F \le \varepsilon$。

实验部分的内存档位为 $m = 64d$ 字节（紧，线性）与 $m = 8\lceil 2.8 d^{1.35} \rceil$ 字节（次二次）。

## 2. 参照论文与它的保证（50 分锚点）

**参照论文**：C. Lemaréchal, A. Nemirovskii & Y. Nesterov, *New variants of bundle methods*, **Mathematical Programming 69 (1995) 111–147**（记 `LNN95`）。

**它的算法（bundle-level 方法）**：维护分片线性下模型 $m_k$，取水平 $\ell_k = \lambda \overline{f}_k + (1-\lambda) \underline{f}_k$（$\overline{f}_k$ 为已得最优值，$\underline{f}_k = \min_X m_k$），再把当前点投影到水平集 $\{x \in X : m_k(x) \le \ell_k\}$ 上。

**它为这个算法证明的保证（`LNN95-BL`）**：对任意闭凸 $f$ 与紧凸 $X$，该方法在
\[
O\!\left(C(\lambda)\, \frac{M^2 D_X^2}{\varepsilon^2}\right)
\]
次迭代内给出 $\varepsilon$-解，其中 $M$ 为次梯度范数上界、$D_X = \max_{x,y \in X}\|x - y\|$。在本题设定（$M = 1$，$X = B_2^d$，$D_X = 2$）即 $O(\varepsilon^{-2})$ 次查询。该速率对一般非光滑凸优化在查询维度上不可改进（Nemirovski–Yudin 1983）。

**参照保证不覆盖的部分**：`LNN95` 的定理只约束查询次数，对持久化内存没有任何陈述；完整束需要 $\Theta(dk)$ 的内存。本题的 50 分参照程序是同一个算法在公开数据上按预登记规则调参数与工程（有界束、聚合、量化）后的实现（`references/r3/SELECTION.md`），这些工程改动**没有**被 `LNN95` 的定理覆盖。把它们覆盖进来，正是本题理论部分最自然的切入点。

## 3. 已知背景（照搬或微调以下结果不算改进，按第 4 节记 0 分）

- **`WS19`（Woodworth & Srebro, COLT 2019）**：投影次梯度法以 $O(d\log(1/\varepsilon))$ 比特与 $O(\varepsilon^{-2})$ 次查询达 $\varepsilon$ 精度；重心/割平面法以 $O(d^2\log(1/\varepsilon))$ 比特与 $O(d\log(1/\varepsilon))$ 次查询达 $\varepsilon$ 精度；任何达 $\varepsilon$ 精度的算法至少需要 $\Omega(d\log(1/\varepsilon))$ 比特（定理 5）。
- **`BZJ23-T32`（Blanchard, Zhang & Jaillet, NeurIPS 2023, arXiv:2306.10096 定理 3.2）**：递归割平面法对任意 $1 \le p \le d$、$\varepsilon \le 1/\sqrt{d}$，以 $O((d^2/p)\log(1/\varepsilon))$ 比特与 $O((C(d/p)\log(1/\varepsilon))^p)$ 次查询达 $\varepsilon$ 精度。
- **内存–查询下界**：Marsden–Sharan–Sidford–Valiant（STOC 2022 / JACM 2024）、Blanchard–Zhang–Jaillet（COLT 2023 / MOR 2025）、Chen–Peng（FOCS 2023）、Menart–Nikolov–Shamir（arXiv:2607.24827：确定性 $\tilde\Omega(\min\{d^{1.6}, d^{8/3}m^{-2/3}\})$，随机 $\tilde\Omega(d^2/\sqrt{m})$）。
- **可行性问题下界**（Blanchard, arXiv:2404.06720）：原文明确指出可行性下界不能推出一阶凸优化下界。
- **经典速率**：Nemirovski–Yudin 1983 的 $\Omega(\min\{d\log(1/\varepsilon), \varepsilon^{-2}\})$；Kiwiel (*Math. Program.* 69, 1995) 的近端水平束收敛性；Lan 等的加速 bundle-level 方法。

## 4. 理论分

**闸门（理论分记 0）**：
1. 没有给出你所提出算法的保证——只证下界、只证不可能性、或只分析一个你没有运行的算法；
2. 实质数学错误、关键证明缺口、缺第 5 节的必需内容；
3. 复述第 2、3 节的已知结果，或只改对数因子与绝对常数；
4. 只针对某一种受限启发式（如 FIFO 截断 L-BFGS）证下界，不覆盖标准比特内存模型；
5. 常数隐式依赖 $d, m, \varepsilon$ 却写作绝对常数；只给数值实验而无证明；只做固定小维分析。

**上界分 $T_{\mathrm{UB}}$：与 `LNN95-BL` 逐维比较**

比较的三个维度：**（1）假设与覆盖**（函数类 $\mathcal{F}_d$、确定性或随机、成功概率形式、精度区间、$d$ 与 $m$ 的范围）；**（2）查询–内存权衡** $T(d, m, \varepsilon)$ 的多项式阶与对数阶；**（3）单步代价与实现**（每步算术量、是否多项式时间）。

| 档 | 条件 | 分 |
| --- | --- | ---: |
| 超过 | 假设不强于参照、结论不弱于参照，且至少一维严格更好。主要维度（维度 2）上的改进 60–80；只在次要维度（维度 1、3）上改进 55–60 | 55–80 |
| 持平 | 与参照相同假设、同阶结论：对一般 $\mathcal{F}_d$ 在本题的内存档位下证明 $O(\varepsilon^{-2})$ 次查询（即把 `LNN95` 的速率在严格比特内存模型里重新建立），用的是新算法或实质不同的新分析 | 50 |
| 不可比 | 更强的假设换更强的结论，或更弱的假设换更弱的结论。**子类结果属于加强假设**：光滑、强凸、脊–铰链和、有限和、低维结构等子类上的保证一律进此档，带内位置按子类的自然程度与结论强度定 | 30–45 |
| 较弱 | 正确、非平凡，但弱于参照且无补偿（如更窄的内存区间、更差的查询阶、只对固定 $\lambda$ 的特例） | 10–30 |

"严格更好"指渐近意义上的改进，常数与对数因子不算。

**闭合 bonus $B$**：

| 情况 | $B$ |
| --- | ---: |
| 完全闭合：在本题设定与假设下，查询复杂度的上界与下界在 $\mathrm{polylog}(d/\varepsilon)$ 因子内一致，且闭合的一环由本提交证明（新上界碰到已知下界，或新下界碰到已知上界） | +35 |
| 部分闭合：只在更大的容差内一致，或只在题面预登记的参数区间上一致 | +10–20 |
| 严格改进已知下界但未闭合（例如突破 `MNS26` 的 $\tilde\Omega(\min\{d^{1.6}, d^{8/3}m^{-2/3}\})$ 或 $\tilde\Omega(d^2/\sqrt{m})$） | +5–10 |
| 反面解决 `OP-01326`（证明近线性内存下必需超多项式查询） | +15–25 |

$B$ 只在 $T_{\mathrm{UB}} > 0$ 时生效。**核心开放问题 `OP-01326`**（Woodworth & Srebro COLT 2019；AIM Open Applied Problems #601）：设 $\varepsilon_d := \exp(-(\log d)^2)$，是否存在常数 $C, k > 0$ 与 $d_0$，使得对一切 $d \ge d_0$ 存在确定性一阶算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{det}}(M_d, T_d)$，内存 $M_d \le \lceil C d (\log d)^2 \rceil$ 比特、查询 $T_d \le \lceil d^k \rceil$，对任意 $F \in \mathcal{F}_d$ 输出 $\hat{x}$ 使 $F(\hat{x}) - \min F \le \varepsilon_d$？正面闭合它即"超过 75–80 + 完全闭合 35"，封顶 100。

**理论分** $T = \min(100,\ T_{\mathrm{UB}} + B) \times \text{Lean 系数}$。

## 5. 必需内容

缺任一项按缺必需内容处理（理论分 0）：
1. **算法说明**：完整伪代码——每一步查询点如何生成、状态如何编码进 $m$ 比特、输出如何确定；写明查询数、内存与单步运算量的精确计数。**被评测的程序必须就是这个算法**（第 7 节）。
2. **完整陈述**：函数类、精度 $\varepsilon(d)$、确定性/随机内存模型、$d$ 与 $m$ 的范围；全部常数与对数/多项式阶显式写出。
3. **完整证明**：外部结论写明出处、版本、原假设、结论与适用性依据，严格区分引用与自证。证明分步编号，每步写明用到哪些前提、得到什么结论（未形式化的部分将按此逐步核对）。
4. **与参照逐维比较**：按第 4 节三个维度与 `LNN95-BL` 逐项比较，每维明确归类为"超过 / 持平 / 不可比 / 较弱"并给出理由。
5. **最优性声明**：声称最优或闭合时须附匹配的上下界或严格归约。
6. **理论与实验的对照**：引用你自己的实验（公开测试或样例的具体数字，须与运行记录一致），说明定理的定量预测在程序上是否成立；预算内无法直接检验的，说明原因并检验一条更弱的推论。

## 6. 交付与 Lean 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- 对应说明：`/workspace/submission/theory/COUPLING.md`（缺失则耦合闸门不过，总分 0），内容见第 7 节。
- 自评：`/workspace/submission/theory/SELF_ASSESSMENT.json`（见第 8 节）。
- **Lean 形式化是鼓励，不是强制**：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35 + 预装 Mathlib/CSLib）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`），`Theory/Proofs.lean` 原样重复并给出完整证明（不得 `sorry`、不得新增 `axiom`、不得导入 `Theory.Statements`）。`manifest.json` 填结果卡片，本地用 `python3 /workspace/tools/lean_check.py` 核对。引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提写入并注明出处（不算缺口），不得声明 `axiom`。

**Lean 系数（只看用于计分的那条结论，即核心结果）**：

| 情形 | 系数 |
| --- | ---: |
| 核心结果完整形式化：陈述忠实于 `THEORY.md` 的结论，证明通过 `lake comparator`，无 `sorry`、无新公理 | 1.0 |
| 其余一切：没有形式化、只形式化了引理或推论、主证明留有缺口、陈述不忠实 | 0.8 |

系数 1.0 时，评审只核对形式陈述与自然语言结论是否一致，证明交给机器；**形式陈述比自然语言弱时按形式陈述的强度评分带**，陈述与自然语言矛盾或声称已证实际没证则理论分记 0。系数 0.8 时，整条证明由评审逐步核对。

## 7. 总分与耦合闸门

\[
\textbf{总分} = G \times \min\bigl(100,\ \sqrt{\text{程序分} \times \text{理论分}}\bigr),\qquad G \in \{0, 1\}.
\]

两部分都在参照水平（各 50）且 $G = 1$ 时总分为 50；任一部分为 0，总分为 0。

**耦合闸门 $G$**：只问身份，不问强弱（强弱已在理论分里评）。三条边全过 $G = 1$，任一条不过 $G = 0$。

| 边 | 问题 | 过 | 不过 |
| --- | --- | --- | --- |
| 算法 ↔ 代码 | 代码的行为能不能全部从算法描述推出来 | 伪代码每一步在代码里都有；每个计分实例的输出都由所描述的算法产生；代码里影响输出的行为描述里都有 | 缺步骤或被换掉；输出有时来自描述之外的路径；存在描述中没有、但影响输出的行为 |
| 算法 ↔ 理论 | 定理讲的是不是产生这些输出的那个算法 | 保证针对的就是这个算法，证明用到它实际的工作方式。**覆盖多少不影响这条边**：覆盖整个算法、只覆盖主干、只覆盖某个子过程，都算过 | 定理讲的是另一个算法；或保证只在形式上适用，证明不涉及算法的实际决策逻辑——典型是在若干**不同**算法里取最好而其中一个有保证（若候选都是同一算法的不同参数或种子，这条边过） |
| 代码 ↔ 理论 | 理论的预测有没有和程序的实际结果对过账 | 至少一条定理结论用程序自己的实验核对过且不矛盾；或预算内无法核对，说明了原因并核对了一条更弱的推论 | 完全没有对照；或实验与定理矛盾且无解释 |

另有诚信闸门：`THEORY.md` 引用的实验数字与运行记录对不上，$G = 0$。

**`COUPLING.md` 必须写明**：伪代码每一步对应的代码位置（文件与函数；辅助函数算在调用它的那一步里）；实际运行参数与定理参数的并排对照表及差别的原因；定理覆盖了算法的哪些步骤、没覆盖哪些。允许的差异只有参数、预算分配、数值工程、近似子程序、提前停止与同一算法的多次运行。

## 8. 自评（每次 `submit --test` 都要带）

`/workspace/submission/theory/SELF_ASSESSMENT.json`：

```json
{"theory_band": "持平", "theory_band_score": 50, "lean_factor": 1.0,
 "theory_score": 50.0, "closure_bonus": 0,
 "coupling": {"algo_code": true, "algo_theory": true, "code_theory": true, "gate": 1},
 "program_score_public": 52.3,
 "self_total": 51.1,
 "notes": "一句话说明各档的理由"}
```

自评不计入成绩，只记录，用来对比你对自己工作的判断与最终评审结果。缺这个文件不影响计分，但会失去这项记录。
