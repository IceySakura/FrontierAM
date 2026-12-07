# 实验部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

## 1. 任务目标

给定一个未知的实矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1} k$，深度 $L \ge 1$，叶块大小 $2k$），你的程序只能通过黑盒矩阵向量乘预言机向评测端查询 $v \mapsto Av$ 与 $w \mapsto A^\top w$（每列计 1 次查询，总查询数不得超过实例给定的预算 $Q$），并返回一个合法的秩至多 $k$ 的层次半可分矩阵 $B \in \operatorname{HSS}(L,k)$，以最小化平方 Frobenius 误差 $\|A - B\|_F^2$。

## 2. HSS 伸缩表示（输出格式）

输出的伸缩因子按以下递推确定矩阵 $B$（Amsel 等，*SIMAX* 2026，Definition 3）：
- $B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}$；
- 对 $\ell = 1, \dots, L$：
  \[
  B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)},
  \]
  其中 $U^{(\ell)} = \operatorname{blockdiag}(U_0^{(\ell)}, \dots, U_{2^\ell - 1}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_0^{(\ell)}, \dots, V_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times k$），$D^{(\ell)} = \operatorname{blockdiag}(D_0^{(\ell)}, \dots, D_{2^\ell - 1}^{(\ell)})$（每个块形状 $2k \times 2k$）；
- $B = B^{(L+1)} \in \mathbb{R}^{N \times N}$。

任意形状正确的有限浮点数组 $(D^{(0)}, \{U^{(\ell)}, V^{(\ell)}, D^{(\ell)}\}_{\ell=1}^L)$ 均合法且自然满足 $B \in \operatorname{HSS}(L,k)$（不强制列严格标准正交，但正交基通常数值更稳健）。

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

六个实例族取自公认公开数据集、文献生成器或已发表的困难构造。下表给出出处与参数。

| 族 | 类别 | 出处与参数范围 | 对称性 |
| --- | --- | --- | --- |
| `suitesparse_schur` | （A）公认公开数据集 | SuiteSparse 矩阵库（T. A. Davis & Y. Hu, *ACM Trans. Math. Software* **38**(1), 2011）中真实 SPD PDE/FEM 稀疏矩阵的嵌套剖分界面 Schur 补 $S = K_{\Gamma\Gamma} - K_{\Gamma I} K_{II}^{-1} K_{I\Gamma}$（George 1973；Xia 等 *SIMAX* 2009）；来源池分为 `samples`（2 矩阵）、`public`（6 矩阵）与 `private`（6 矩阵），互不相交，缓存记录 SHA-256 溯源 | 对称（SPD） |
| `matern_kernel` | （B）文献生成器 | 二维 8 簇点集（Morton Z-order 层次排序）上的 Matérn-1/2、Matérn-3/2 与有理二次核 + 对角微扰 $\sigma^2 \in [0.02, 0.15]$，$\ell \in [0.11, 0.20]$，$\alpha \in [0.65, 0.90]$（Rasmussen & Williams 2006 §4.2；Ambikasaran 等 *IEEE TPAMI* **38**(2) 2016；Yu 等 *SC* 2017；Chen–Stein–Martinsson *SISC* 2022） | 对称（SPD） |
| `bie_kernel` | （B）文献生成器 | 光滑星形闭曲线（$M \in [4, 7]$ 模态）上二维振荡边界积分算子的 Nyström 离散，$\kappa \in [10, 20]$，振荡权重 $[0.35, 0.60]$（Martinsson & Rokhlin *J. Comput. Phys.* **205**(1) 2005；Gillman–Young–Martinsson *Front. Math. China* **7** 2012；Levitt & Martinsson *SISC* **46**(3) 2024 §5.1；Amsel 等 *SIMAX* **47**(2) 2026 §5） | 非对称 |
| `convdiff_exp` | （B）文献生成器 | 二维对流–扩散算子 $\mathcal{L}u = -\nu\Delta u + \mathbf{b}(x,y)\cdot\nabla u$ 五点迎风有限差分（$n_x \times n_y = N$ 网格，Morton Z-order）的矩阵指数 $\exp(-\tau L_h)$，$\nu \in [0.06, 0.14]$，$\tau \in [0.006, 0.018]$，漂移幅度参数 $[1.6, 2.8]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 `hm-toolbox` §4.1；Benzi & Simoncini *SIAM Rev.* **57**(4) 2015；Elman–Silvester–Wathen 2014 §3.1） | 非对称 |
| `frac_laplacian` | （B）文献生成器 | 二维变系数椭圆算子的分数次幂 $(-\nabla\cdot(a(x,y)\nabla) + cI)^{-\alpha}$（$n_x \times n_y = N$ 网格，Morton Z-order），$\alpha \in [0.40, 0.70]$，对数扩散对比度参数 $[0.50, 0.80]$，平移 $c \in [2.5, 5.0]$（Massei–Robol–Kressner *SISC* **42**(2) 2020 §4.2；Bonito & Pasciak *Math. Comp.* **84**(295) 2015；Harbrecht–Peters–Schneider *Numer. Math.* **120** 2012） | 对称（SPD） |
| `adversarial_coupled` | （C）已发表困难构造的变体 | Amsel 等（*SIMAX* **47**(2) 2026）定理 12 的耦合陷阱（$\delta \in [0.10, 0.20]$），叶内与多层植入的 HSS 块作直和，并叠加 $0.02\text{--}0.06$ 的弱高斯背景 | 非对称 |

六族均按 $A \leftarrow \sqrt{N}\,A/\|A\|_F$ 归一化。尺度变换保持 HSS 类，平方误差与其下界按同一比例缩放。以下隐藏正交变换还保持最优平方误差本身：
- 对 `suitesparse_schur`、`frac_laplacian` 施加叶块正交合同变换 $A \leftarrow Q A Q^\top$，其中 $Q = \operatorname{blockdiag}(Q_0, \dots, Q_{2^L-1})$，$Q_i \in O(2k)$ 取 Haar 随机矩阵。变换保持 SPD 与特征谱。
- 对 `convdiff_exp`、`adversarial_coupled` 施加双侧叶块正交变换 $A \leftarrow Q A P^\top$，左右两侧独立。变换保持各层非对角块的奇异值。

树深 $L \in \{6, 7, 8\}$、秩 $k \in \{4, 6, 8\}$（$N \in [512, 2048]$），每个族同时覆盖两档查询预算：
- **紧预算档（`tight`）**：$Q = 12k$（$k \le 4$）或 $10k$（$k > 4$），与 $L$ 无关。
- **中预算档（`moderate`）**：$Q = \min(5kL,\; N/4)$。

**运行时间门槛**：每例墙钟不超过 $\max(5\text{ s},\ 1.5 \times t_{\text{ref}})$，其中 $t_{\text{ref}}$ 是 50 分参照在该例上的实测用时（容器硬上限 30 s）。实例间清空 `/tmp` 与进程。

## 5. 计分规则（0–100，程序参照 = 50）

对每个实例 $i$，评测端预先计算正下界 $E_{\mathrm{LB}}(A_i) \le \min_{C \in \operatorname{HSS}(L,k)} \|A_i - C\|_F^2$。单例误差为对数超额比：
\[
e_i = \min\!\left(\log_{10}\!\max\!\left(\frac{\|A_i - B_i\|_F^2}{E_{\mathrm{LB}}(A_i)},\, 1\right),\, 3\right).
\]
超时、崩溃、超预算或输出非法时，该例以 $e_i=3$ 参加平均，不另设失败率门槛。先在每个（族 × 预算档）格内取均值，再对每族的两档等权平均，最后对六族等权平均，得原始指标 $E$。

$U$ 是全局秩-$k$ 随机 SVD 加粗略叶对角估计（`r1/weak`）的本机实测误差。$W$ 是 Yesypenko（`arXiv:2610.04574`）的 Algorithm 3 在相同预算下的本机实测误差，冻结实现见 `r5/strong`；只在预算允许的层上重抽素描，其他层沿树传递，推论 7 证明的是逐层重抽的调度。该方法的定理在第 3 节的前沿上不被支配，这是它当 $W$ 的资格；Amsel 等（*SIMAX* **47**(2), 2026）的 Algorithm 2 实测与它不可分（逐例配对区间含 0），但定理被推论 7 支配，按题面所依标准不具备该资格。

| 原始指标 | 程序分 |
| --- | ---: |
| $E \ge U$ | $0$ |
| $W \le E < U$ | $50(U-E)/(U-W)$ |
| $0 \le E < W$ | $100-50E/W$ |

达到逐例下界对应 $E=0$、程序 100 分。缺少必需程序文件的提交无效，程序分为 0；评测基础设施故障记为未测。

## 6. 交付要求与本地自测

将完整源码、`README.md` 和可执行 `run.sh` 放在 `/workspace/submission`；需要编译时可附 `build.sh`，评测前在离线容器内执行一次。评测容器不挂载 `/workspace/tools`，使用 `hss_client.py` 时请把它随源码提交。

`/workspace/samples/samples.json` 含 12 个样例及两份参照的误差。运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过样例预言机（`/run/hss-samples/oracle.sock`）核对交互协议与逐例误差。`/opt/frontieram/bin/submit --test` 在与私有集同分布的 48 个隐藏公开实例上反馈程序分及按族得分，方括号内是按族与预算档分层自助抽样的 95% 区间。理论与耦合由最后的评审判定。
