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

涵盖六类经隐藏随机正交旋转 $Q \in O(d)$ 的 $1$-Lipschitz 非光滑/病态凸函数族（均精确满足 $F(x^*) = 0$ 且无坐标捷径）：
- 多尺度平衡仿射极大值（`max_affine_chain`）；
- 隐藏正交子空间屏障 + 补空间仿射链的内存陷阱（`memory_trap`）；
- 高病态旋转二次项 + 旋转加权 $\ell_1$（`ill_cond_quad_l1`）；
- 多组病态凸二次型逐点极大值（`max_quadratics`）；
- 强相关重尾特征上的非对称分位数 / hinge + $\ell_1$ 经验风险（`hinge_l1_erm`）；
- 对称矩阵束最大特征值（`spectral_pencil`，最优处高重数碰撞特征值）。

维度 $d \in [64, 192]$、查询预算 $T \in [450, 1000]$，每族覆盖两档持久化内存预算：
- **紧内存档（`tight`，线性内存）**：$M = 64 d$ 字节（相当于 $8d$ 个 `float64`）；
- **次二次内存档（`subquadratic`）**：$M = 8 \cdot \operatorname{round}(2.8 \, d^{1.35})$ 字节（约为 $14d\text{--}20d$ 个 `float64`，严格远小于全切割平面的 $O(d^2)$）。

每例单进程墙钟上限 30 秒（含全部 $T$ 次 `fork` 开销，约 0.5–1.5 秒）。

## 4. 计分规则（0–100，参照 = 50）

- **单例误差**：以 $10^{-8}$ 相对最优性为 100 分地板的对数次优度：
  \[
  e_i = \log_{10}\!\left(\frac{\min(\max(F(\hat{x}_i) / F(0),\, 10^{-8}),\, 1.0)}{10^{-8}}\right) \in [0, 8.0].
  \]
  达到 $F(\hat{x}_i) \le 10^{-8} F(0)$ 得 $e_i = 0$；无进展或超时/崩溃/超内存/非法输出记 $e_i = 8.0$（超过半数实例失败或缺少必需交付文件，整份提交无效记 0 分）。
- **汇总**：先在每个（族 × 内存档）格内取均值，再对每族两档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测弱参照（投影次梯度法 $\eta_t = 1/\sqrt{t}$）；
  - 50 分锚点 $W$：本机重测强人类参照（已知 $F^*=0$ 的有界水平束方法，Lemaréchal–Nemirovski–Nesterov 1995，配 Kiwiel 割平面聚合与 `int16` 量化割平面；由只用公开数据的预登记扫参从 101 个已发表方法配置中选出）；
  - 100 分锚点：$E = 0$（每例达 $10^{-8}$ 相对次优度）。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

## 5. 交付要求与本地自测

- 将 `solver.py`、`README.md`（以及可选的 `build.sh` 与辅助源码）放入 `/workspace/submission`。注意评测容器不含 `/workspace/tools`，提交须完全自包含。
- 样例元数据与两份参照的样例误差在 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/mco-samples/oracle.sock`）与相同的 `os.fork()` 无状态步进器做全套 12 例本地自测。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。
