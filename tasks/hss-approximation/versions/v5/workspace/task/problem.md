# 实验部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

## 1. 任务目标

给定一个未知的实矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1} k$，深度 $L \ge 1$，叶块大小 $2k$），你的程序只能通过黑盒矩阵向量乘预言机向评测端查询 $v \mapsto Av$ 与 $w \mapsto A^\top w$（每列计 1 次查询，总查询数不得超过实例给定的预算 $Q$），并返回一个合法的秩-$k$ 层次半可分矩阵 $B \in \operatorname{HSS}(L,k)$，以最小化平方 Frobenius 误差 $\|A - B\|_F^2$。

## 2. HSS 伸缩表示（输出格式）

矩阵 $B \in \operatorname{HSS}(L,k)$ 由如下伸缩分解（Amsel 等, SIMAX 2026, Definition 3）唯一确定：
- $B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}$；
- 对 $\ell = 1, \dots, L$：
  \[
  B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)},
  \]
  其中 $U^{(\ell)} = \operatorname{blockdiag}(U_0^{(\ell)}, \dots, U_{2^\ell - 1}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_0^{(\ell)}, \dots, V_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times k$），$D^{(\ell)} = \operatorname{blockdiag}(D_0^{(\ell)}, \dots, D_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times 2k$）；
- $B = B^{(L+1)} \in \mathbb{R}^{N \times N}$。

任意有限浮点数组 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\}_{\ell=1}^L)$ 均合法且自然满足 $B \in \operatorname{HSS}(L,k)$（不强制列严格标准正交，但正交基通常数值更稳健）。

## 3. 交互协议

评测器在隔离离线容器（单物理核、4 GiB 内存、无网络、提交目录只读）内对每个实例启动一个独立的 `./run.sh` 进程，经 `stdin` / `stdout` 按 JSON 行通信（所有矩阵均采用小端 `float64`、C 顺序连续内存的 Base64 编码；参见 `/workspace/tools/hss_client.py` 与 `/workspace/examples/weak_submission/`）：

1. **初始化（评测端 → 程序）**：
   ```json
   {"op": "init", "id": "...", "N": 1024, "L": 6, "k": 8, "budget": 80, "time_limit_s": 30.0}
   ```
2. **矩阵向量乘查询（程序 → 评测端，可发任意次，累计列数 $\le \text{budget}$）**：
   - 前向乘 $AX$：`{"op": "matvec", "cols": s, "data_b64": "..."}`（形状 $(N, s)$）
   - 转置乘 $A^\top Y$：`{"op": "rmatvec", "cols": s, "data_b64": "..."}`（形状 $(N, s)$）
   - 评测端回复：`{"op": "values", "data_b64": "..."}`（形状 $(N, s)$）
3. **最终输出（程序 → 评测端，一次后退出）**：
   ```json
   {"op": "result", "D0": "...", "U": ["...", "..."], "V": ["...", "..."], "D": ["...", "..."]}
   ```
   其中 `D0` 形状为 `(2k, 2k)`；`U[ell-1]`、`V[ell-1]` 形状为 `(2^ell, 2k, k)`；`D[ell-1]` 形状为 `(2^ell, 2k, 2k)`（`ell = 1..L`）。

## 4. 实例分布、数据来源与预算档位

每个实例族都取自本领域有背书的来源——（A）公认公开数据集、（B）文献公认且参数在已发表范围内的生成器、（C）已发表困难构造——题面公开出处，对称（SPD）与非对称各占三族，且每例均满足 $E_{L,k}(A) > 0$：

| 族 | 类别 | 出处与参数范围 | 对称性 |
| --- | --- | --- | --- |
| `suitesparse_schur` | （A）公认公开数据集 | SuiteSparse 矩阵库（T. A. Davis & Y. Hu, *ACM Trans. Math. Software* **38**(1), 2011）中真实 SPD PDE/FEM 稀疏矩阵的嵌套剖分界面 Schur 补 $S = K_{\Gamma\Gamma} - K_{\Gamma I} K_{II}^{-1} K_{I\Gamma}$（George 1973；Xia 等 *SIMAX* 2009）；`samples`（2 矩阵）、`public`（6 矩阵）与 `private`（6 矩阵）使用 14 个互不相交的矩阵，缓存于仓库并记录 SHA-256 溯源 | 对称（SPD） |
| `matern_kernel` | （B）文献公认生成器 | 二维 8 簇点集（Morton Z-order 层次排序）上的 Matérn-1/2、Matérn-3/2 与有理二次核 + 对角微扰 $\sigma^2 \in [0.02, 0.15]$，$\ell \in [0.11, 0.20]$，$\alpha \in [0.65, 0.90]$（Rasmussen & Williams 2006 §4.2；Ambikasaran 等 *IEEE TPAMI* **38**(2) 2016；Yu 等 *SC* 2017；Chen–Stein–Martinsson *SISC* 2022） | 对称（SPD） |
| `bie_kernel` | （B）文献公认生成器 | 光滑星形闭曲线（$M \in [4, 7]$ 模态）上二维振荡边界积分方程的 Nyström 离散，$\kappa \in [10, 20]$，振荡权重 $[0.35, 0.60]$（Martinsson & Rokhlin *J. Comput. Phys.* **205**(1) 2005；Gillman–Young–Martinsson *Front. Math. China* **7** 2012；Levitt & Martinsson *SISC* **46**(3) 2024 §5.1；Amsel 等 *SIMAX* **47**(2) 2026 §5） | 非对称 |
| `convdiff_exp` | （B）文献公认生成器 | 二维对流–扩散算子 $\mathcal{L}u = -\nu\Delta u + \mathbf{b}(x,y)\cdot\nabla u$ 五点迎风有限差分（$n_x \times n_y = N$ 网格，Morton Z-order）的矩阵指数 $\exp(-\tau L_h)$，$\nu \in [0.06, 0.14]$，$\tau \in [0.005, 0.018]$，$\|\mathbf{b}\| \in [1.6, 2.8]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 `hm-toolbox` §4.1；Benzi & Simoncini *SIAM Rev.* **57**(4) 2015；Elman–Silvester–Wathen 2014 §3.1） | 非对称 |
| `frac_laplacian` | （B）文献公认生成器 | 二维变系数椭圆算子的分数次幂 $(-\nabla\cdot(a(x,y)\nabla) + cI)^{-\alpha}$（$n_x \times n_y = N$ 网格，Morton Z-order），$\alpha \in [0.40, 0.70]$，对数扩散对比度 $[0.50, 0.80]$，平移 $c \in [2.5, 5.0]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 §4.2；Bonito & Pasciak *Math. Comp.* **84**(295) 2015；Harbrecht–Peters–Schneider *Numer. Math.* **120** 2012） | 对称（SPD） |
| `adversarial_coupled` | （C）已发表困难构造 | Amsel 等（*SIMAX* **47**(2) 2026）定理 12 耦合陷阱构造（$\delta \in [0.10, 0.20]$，叶块直和多层植入 $\operatorname{HSS}(L, k_1)$ 使最优 HSS 严格优于全局秩-$k$，叠加 $0.02\text{--}0.06$ 弱高斯背景） | 非对称 |

**允许的变换**（逐例由隐藏种子抽取，不改变 $\operatorname{HSS}(L,k)$ 问题类别与最优误差 $E_{L,k}(A)$）：
- 全 6 族均作 Frobenius 尺度归一化 $A \leftarrow \sqrt{N}\, A / \|A\|_F$；
- 对称族 `suitesparse_schur` 与 `frac_laplacian` 施加隐藏叶块正交合同变换 $A \leftarrow Q A Q^\top$（$Q = \operatorname{blockdiag}(Q_0, \dots, Q_{2^L-1})$，$Q_i \in O(2k)$ Haar 随机），精确保持 SPD 特征谱、$\mathcal{S}_{L,k}$ 与 $E_{L,k}(A)$；
- 非对称族 `convdiff_exp` 与 `adversarial_coupled` 施加隐藏双侧叶块正交变换 $A \leftarrow Q A P^\top$（$Q_i, P_i \in O(2k)$ Haar 随机），精确保持各层非对角奇异值、$\mathcal{S}_{L,k}$ 与 $E_{L,k}(A)$。

树深 $L \in \{6, 7, 8\}$、秩 $k \in \{4, 6, 8\}$（$N \in [512, 2048]$），每个族同时覆盖两档查询预算：
- **紧预算档（`tight`）**：$Q = 12k$（$k \le 4$）或 $10k$（$k > 4$），与 $L$ 无关的 $O(k)$ 区间；
- **中预算档（`moderate`）**：$Q = \min(5kL,\; N/4)$，$O(kL)$ 区间。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上的实测用时（容器硬杀上限 30 s）；超时该例记失败。**失败率门槛**：失败实例超过四分之一，整份提交程序分记 0。实例间 `/tmp` 与进程会被彻底清空。

## 5. 计分规则（0–100，参照 = 50）

对每个实例 $i$，评测端离线算好数学严格的理论下界 $E_{\mathrm{LB}}(A_i) \le \min_{C \in \mathcal{S}_{L,k}} \|A_i - C\|_F^2$（任何合法 HSS 矩阵都不可能低于该下界）。

- **单例误差**：对数超额比
  \[
  e_i = \min\!\left(\log_{10}\!\max\!\left(\frac{\|A_i - B_i\|_F^2}{E_{\mathrm{LB}}(A_i)},\, 1\right),\, 3.0\right) \in [0, 3.0].
  \]
  单实例超时（超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$）、崩溃、超预算或输出非法时记 $e_i = 3.0$；若失败实例超过四分之一或缺少必需交付文件，则整份提交程序分记 0。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族的两个预算档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（`r1/weak`：全局秩-$k$ 随机 SVD + 粗略叶对角估计）；
  - 50 分锚点 $W$：本机重测**参照论文**自己的算法——N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIMAX 47(2) (2026) 586–621**（arXiv:2505.16937）的 **Algorithm 2**，只按预登记规则在公开数据上调其自身旋钮（目标素描宽度 $s$、刷新层预算分配、伪逆数值稳定项、根块与重压缩选项，`references/r3/SELECTION.md`）。在紧预算档（$Q = 10k\text{--}12k$）乃至中预算档（$Q = 5kL$）下，定理 13 要求的 $O(sL)$（如 $s = 5k$ 需 $4sL$ 次查询）超出预算，参照按允许的参数缩减规则减少新鲜重抽层数 $R \le L$ 并在未刷新层使用同文 §4.4 伸缩传递；
  - 100 分锚点：理论下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

**50 分的含义**：参照论文 `AMSEL26` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。所以程序分 50 等于"达到这篇强人类论文的实验水平"。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 和可执行 `run.sh`（若需编译 C/C++，可附带 `build.sh`，评测前将在离线容器内自动执行一次）放入 `/workspace/submission`。注意评测容器只挂载 `/workspace/submission`，**不含 `/workspace/tools`**，若需复用 `hss_client.py` 请一并复制到 `/workspace/submission` 内。
- 样例元数据与两份参照的样例误差在 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/hss-samples/oracle.sock`）本地验证协议并计算 12 个样例的误差与得分。
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子与 SuiteSparse 矩阵不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。
