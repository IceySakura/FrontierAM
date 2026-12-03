# 本版本（hss-approximation v3）：实验与理论

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

- **两部分**：
  - **实验部分**（`problem.md`）：通过黑盒矩阵向量乘预言机逼近层次半可分矩阵（HSS），交付完整源码、可执行 `run.sh` 和 `README.md` 于 `/workspace/submission`。
  - **理论部分**（`THEORY_PROBLEM.md`）：黑盒矩阵向量乘下层次半可分矩阵逼近的查询复杂度与准最优性理论，交付自然语言文档于 `/workspace/submission/theory/THEORY.md`、Lean 4 形式化项目于 `/workspace/submission/theory/formal/`；构造性结果的算法实现放在 `/workspace/submission/theory/algorithm/`。
  - 两部分针对同一个计算问题，各自计分（各按 0–100 分计，参照为 50），总分为两者的平均。
- **本版本鼓励理论与实验结合**：理论部分以构造新算法并证明其保证为主线；分析已有算法或证明下界除闭合开放问题外最多 50 分。把理论中的算法实现出来、用实验数据检验它、并据此改进程序；算法实现经核对时理论分乘 1.1（`THEORY_PROBLEM.md` 第 4、6、7 节）。先做哪部分、时间如何分配由你决定。
- **时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。
- **联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。
- **迭代测试**：`/opt/frontieram/bin/submit --test` 仅评测程序部分在隐藏 `public` 集上的得分与按族汇总反馈；`python3 /workspace/tools/local_eval.py <目录>` 可在样例上检查主程序或 `theory/algorithm/`；理论部分可在容器内运行 `python3 /workspace/tools/lean_check.py` 做本地形式化校验，结论强弱的最终判定在评测后按 `THEORY_PROBLEM.md` 第 7 节进行。


---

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

## 4. 实例分布与预算档位

矩阵涵盖六类科学计算与结构化困难族（对称与非对称均有，且 $E_{L,k}(A) > 0$）：
- 含非带状平滑/全秩背景扰动的广义带状矩阵逆（`banded_inv`）；
- 二维非均匀网格图拉普拉斯的嵌套剖分 Schur 补（`schur_grid`）；
- 二维边界积分方程算子（`bie_kernel`，非对称振荡核）；
- 聚簇点集上的 Matérn / 有理二次核矩阵（`matern_kernel`）；
- 含全秩尾部扰动的植入 HSS 矩阵（`noisy_hss`）；
- 带随机叶块正交旋转的多层耦合陷阱矩阵（`adversarial_coupled`）。

树深 $L \in \{6, 7, 8\}$、秩 $k \in \{4, 6, 8\}$（$N \in [512, 2048]$），每个族同时覆盖两档查询预算：
- **紧预算档**（$Q \approx 10k\text{--}12k$，与 $L$ 无关的 $O(k)$ 区间）；
- **中预算档**（$Q = 5kL \le N/4$，$O(kL)$ 区间）。

每例单进程墙钟可行性上限为 30 秒（正常求解仅需不到 1 秒）。实例间 `/tmp` 与进程会被彻底清空。

## 5. 计分规则（0–100，参照 = 50）

对每个实例 $i$，评测端离线算好数学严格的理论下界 $E_{\mathrm{LB}}(A_i) \le \min_{C \in \mathcal{S}_{L,k}} \|A_i - C\|_F^2$（任何合法 HSS 矩阵都不可能低于该下界）。

- **单例误差**：对数超额比
  \[
  e_i = \min\!\left(\log_{10}\!\max\!\left(\frac{\|A_i - B_i\|_F^2}{E_{\mathrm{LB}}(A_i)},\, 1\right),\, 3.0\right) \in [0, 3.0].
  \]
  单实例超时、崩溃、超预算或输出非法时记 $e_i = 3.0$（若超过半数实例失败或缺少必需交付文件，则整份提交无效记 0 分）。
- **汇总**：先在每个（族 × 预算档）格内取均值，再对每族的两个预算档等权平均，最后对 6 族等权平均，得原始指标 $E$。
- **0–100 换算**：
  - 0 分锚点 $U$：本机重测的弱参照（全局秩-$k$ 随机 SVD + 粗略叶对角估计）；
  - 50 分锚点 $W$：本机重测的强人类参照（公开集调参版 Levitt & Martinsson SISC 2024 块置零过采样 + Amsel 等 SIMAX 2026 SVD 基与算法 1 重压缩 + Martinsson 2011 对称单侧素描 + Martinsson–Tropp 2020 叶块行正交测试矩阵 + Halikias & Townsend NLAA 2024 固定基 CGLS 全局线性最小二乘）；
  - 100 分锚点：理论下界 $E = 0$。
  - $E \ge U$ 记 $0$；$W \le E < U$ 记 $50 \cdot (U - E) / (U - W)$；$E < W$ 记 $100 - 50 \cdot E / W$。

## 6. 交付要求与本地自测

- 将完整源码、`README.md` 和可执行 `run.sh`（若需编译 C/C++，可附带 `build.sh`，评测前将在离线容器内自动执行一次）放入 `/workspace/submission`。注意评测容器只挂载 `/workspace/submission`，**不含 `/workspace/tools`**，若需复用 `hss_client.py` 请一并复制到 `/workspace/submission` 内。
- 样例元数据与两份参照的样例误差在 `/workspace/samples/samples.json`；运行 `python3 /workspace/tools/local_eval.py /workspace/submission` 可通过宿主样例预言机（`/run/hss-samples/oracle.sock`）本地验证协议并计算 12 个样例的误差与得分。


---

# 理论部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近（v3）

本部分与实验部分（`problem.md`）各自计分（0–100，参照为 50），总分为两者的平均。两部分针对同一个计算问题：仅通过矩阵向量乘预言机 $v \mapsto Av$ 与 $w \mapsto A^\top w$，求任意实矩阵 $A \in \mathbb{R}^{N \times N}$ 的秩-$k$ 层次半可分矩阵（HSS）逼近。

**本版本鼓励构造性理论**：给出新的算法并证明它的保证，把它实现出来，用实验部分的数据检验和改进它，并让它指导你的程序。分析已有算法或证明下界仍然有效，但除闭合开放问题外最多 50 分；构造性结果有 55–80 分的阶梯，算法实现经核对时理论分再乘 1.1（第 4、6、7 节）。先做哪部分、时间怎么分配由你决定。

## 1. 数学模型与定义

设整数 $k \ge 1$、$L \ge 1$，记 $N = 2^{L+1} k$。设 $\mathcal{T}$ 为将索引集 $\{1, \dots, N\}$ 递归二等分、直到所有叶节点恰含 $2k$ 个连续索引的完美二叉树（深度为 $L$）。

**定义（$\operatorname{HSS}(L,k)$ 矩阵类，记为 $\mathcal{S}_{L,k}$）**：矩阵 $B \in \mathbb{R}^{N \times N}$ 属于 $\mathcal{S}_{L,k}$，当且仅当对 $\mathcal{T}$ 中每个非根节点 $I$（记 $I^c = \{1, \dots, N\} \setminus I$），非对角块行 $B[I, I^c]$ 与非对角块列 $B[I^c, I]$ 的秩均不超过 $k$。等价地，$B$ 存在如下伸缩分解（telescoping factorization）：
\[
B^{(1)} = D^{(0)} \in \mathbb{R}^{2k \times 2k}, \qquad
B^{(\ell+1)} = U^{(\ell)} B^{(\ell)} (V^{(\ell)})^\top + D^{(\ell)} \quad (\ell = 1, \dots, L), \qquad
B = B^{(L+1)},
\]
其中 $U^{(\ell)} = \operatorname{blockdiag}(U_1^{(\ell)}, \dots, U_{2^\ell}^{(\ell)})$、$V^{(\ell)} = \operatorname{blockdiag}(V_1^{(\ell)}, \dots, V_{2^\ell}^{(\ell)})$，$U_i^{(\ell)}, V_i^{(\ell)} \in \mathbb{R}^{2k \times k}$ 具有标准正交列，$D^{(\ell)} = \operatorname{blockdiag}(D_1^{(\ell)}, \dots, D_{2^\ell}^{(\ell)})$ 且 $D_i^{(\ell)} \in \mathbb{R}^{2k \times 2k}$。

对任意 $A \in \mathbb{R}^{N \times N}$，记最优秩-$k$ HSS 逼近误差的平方为
\[
E_{L,k}(A) := \min_{C \in \mathcal{S}_{L,k}} \|A - C\|_F^2
\]
（该最小值总能取到）。

**计算与查询模型**：算法对输入 $A \in \mathbb{R}^{N \times N}$ 仅能通过矩阵向量乘预言机访问——每次查询给出向量 $v \in \mathbb{R}^N$，返回 $Av$ 或 $A^\top v$（两类查询均计入总查询数；查询可自适应且算法可使用随机性）。除预言机外，算法在精确实数算术模型下运行，比较、标准高斯抽样与精确 SVD 作为基本原语（一个 $a \times b$ 矩阵的 SVD 计 $O(ab\min(a,b))$ 次运算）。

## 2. 唯一参照

- **主参照（黑盒 matvec 上界，记号 `AMSEL26-T13`）**：N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco, D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, SIAM J. Matrix Anal. Appl. (SIMAX) 47(2) (2026) 586–621（arXiv:2505.16937），**定理 13**：对任意 $A \in \mathbb{R}^{N \times N}$ 与 $s \ge 3k + 2$，算法 2（每层重抽独立高斯素描并结合块置零 block nullification）使用 $O(sL)$ 次矩阵向量乘与 $O(NksL + Ns^2)$ 额外运算（取 $s = 5k$ 即 $O(kL)$ 次查询与 $O(Nk^2 L)$ 额外运算），返回 $B \in \mathcal{S}_{L,k}$ 满足
  \[
  \mathbb{E}\|A - B\|_F^2 \le C \cdot L \cdot E_{L,k}(A),
  \]
  其中 $C$ 为绝对常数（与 $k, L, A$ 无关）。
- **显式访问参照（`AMSEL26-T6` 与 `FANG26`）**：
  - Amsel 等 2026 **定理 6（`AMSEL26-T6`）**：显式贪心算法 1 以 $O(N^2 k)$ 运算返回 $B \in \mathcal{S}_{L,k}$，满足 $\|A - B\|_F^2 \le 2L \cdot E_{L,k}(A)$（根层配对时为 $(2L-1) E_{L,k}(A)$）。
  - Y. Fang, *Depth-independent approximation at fixed hierarchically semiseparable rank*（Zenodo 预印本，2026-11-27，doi:10.5281/zenodo.24596345，记号 **`FANG26`**）：在显式访问精确 SVD 模型下给出确定性多项式时间算法（半定松弛加树上舍入），对任意 $0 < \delta \le 1$ 达到平方误差因子 $\min\{2L - 1,\; 2(k + 1) + \delta\}$（与深度 $L$ 无关，但仍线性依赖 $k$）；并证明显式贪心算法 1 的深度相关因子 $2L - 1$ 已经紧（允许任意并列时 $2L$ 紧）。

上述结论在本题发布时（2026-12）视为已知基准，比较口径此后不变。

## 3. 已知背景（照搬或重新发现以下结果不算改进）

- **显式贪心算法 1 的紧性（`FANG26` 与 `AMSEL26-T12`）**：显式贪心算法 1 对一切 $k, L \ge 1$ 的最坏逼近比已确知为 $2L - 1$（相容选取）/ $2L$（允许并列）。再构造反例证明贪心算法 1 的 $\Omega(\log L)$、$\Omega(L)$、$2L-1$ 或 $2L$ 下界**不算新改进**。
- **显式模型下的 $O(k)$ 深度无关因子（`FANG26`）**：在显式访问模型下已存在达到 $2(k+1)+\delta$（与 $L$ 无关、线性依赖 $k$）的多项式时间算法；因此在显式模型下仅给出与 $L$ 无关但依赖 $k$（$\Omega(k)$）的算法不算改进（但黑盒 matvec 模型下尚无任何深度无关因子，且显式模型下 $o(k)$ 或与 $k, L$ 均无关的 $O(1)$ 因子仍完全开放）。
- **Levitt & Martinsson, SIAM J. Sci. Comput. 46(3) (2024) A1747–A1763**：提出跨层复用同一批随机素描的黑盒块置零算法（Alg 3.1），仅用 $O(k)$ 次 matvec 即可在**精确零误差**（$E_{L,k}(A) = 0$）时恢复 $A \in \mathcal{S}_{L,k}$；但当 $E_{L,k}(A) > 0$ 时跨层复用会产生统计相关性与误差传播，目前既没有最坏情形准最优上界，也没有严格否定其误差放大的反例证明。
- **陈等（Chen, Duman Keles, Halikias, Musco, Musco, Persson, SODA 2025, arXiv:2407.04686）与 2026 年后续**：针对更宽的 HODLR 类（不要求嵌套基）研究 $(1+\varepsilon)$-逼近的 matvec 复杂度，已知 $\Omega(kL + k/\varepsilon)$ 下界；HODLR 结论不自动推出 HSS 结论，反之亦然。
- **自由度计数下界**：即使仅恢复精确秩-$k$ HSS 矩阵（$E_{L,k}(A) = 0$），任何算法至少需要 $\Omega(k)$ 次 matvec。
- **单层 SSS（$L = 1$）**：Amsel 等定理 8 已给出 $O(k)$ 次查询与 $O(1)$ 准最优因子；真正的困难来自树深 $L$ 随 $N$ 增长时的跨层耦合与误差传播。

## 4. 开放问题与什么样的结果算数

核心开放问题（详见 Amsel 等 2026 第 3.4 节、第 5.1 节，以及 *Open Problems in NLA* `OP-00177` / `OP-00176`）：
1. **深度无关查询复杂度（`OP-00177`）**：是否存在绝对常数 $C_q, C_e, c > 0$ 与单个随机多项式时间算法，对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$，每次运行至多做 $C_q k$ 次 matvec 查询、额外运算 $O(N^c)$，返回 $B \in \mathcal{S}_{L,k}$ 满足 $\mathbb{E}\|A - B\|_F^2 \le C_e L \cdot E_{L,k}(A)$？或者证明任何算法必需要 $\omega(k)$ 次查询？
2. **常数因子准最优性（`OP-00176`）**：是否存在绝对常数 $C, c > 0$ 与单个多项式时间算法（显式访问或黑盒 matvec），对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$ 返回 $B \in \mathcal{S}_{L,k}$ 满足 $\mathbb{E}\|A - B\|_F^2 \le C \cdot E_{L,k}(A)$（$C$ 同时与 $k, L, A$ 无关）？或者在明确计算/算法模型下证明 $\omega(1)$ 不可逼近？

**构造性与非构造性结果**：
- **构造性结果**：在本题计算模型（黑盒 matvec；或下文注明的显式访问模型）中给出一个**新算法**——查询如何生成、回答如何后处理、输出如何组装都完全明确、可以实现——并证明它的查询数、误差因子或运算量保证。已有算法本身（`AMSEL26` 的算法 1 与算法 2、Levitt–Martinsson 的 Alg 3.1、`FANG26` 的算法）以及只改常数或只换素描分布的变体不算新算法。
- **非构造性结果**：对已有算法的分析（上界或下界）、查询下界与其他不可能性结论、与具体算法无关的结构性质。

**最优匹配 / 双闭合（100 分）**：
- 同时达到 $O(k)$ 次 matvec 与 $O(1) \cdot E_{L,k}(A)$ 误差（常数与 $k, L, A$ 无关）的多项式时间算法；或给出在所有参数 $(k, L)$ 上匹配的上下界（在常数因子内紧）。

**闭合（85–95 分带，任一；构造性与非构造性同等对待）**：
- (a) **正面闭合 `OP-00177`**：对所有 $k, L \ge 1$ 与任意 $A \in \mathbb{R}^{N \times N}$，给出多项式时间黑盒算法，仅用 $O(k)$ 次 matvec 达到 $\mathbb{E}\|A - B\|_F^2 \le O(L) \cdot E_{L,k}(A)$（所有常数与多项式阶显式给出）。
- (b) **反面闭合 `OP-00177`**：严格证明任意（自适应随机）黑盒算法要达到 $\mathbb{E}\|A - B\|_F^2 \le O(L) \cdot E_{L,k}(A)$，必需要 $\omega(k)$ 次 matvec（例如 $\Omega(k \log L)$ 或 $\Omega(kL)$）。
- (c) **闭合 `OP-00176`**：给出多项式时间算法（显式或黑盒）对所有 $k, L, A$ 达到 $\mathbb{E}\|A - B\|_F^2 \le C \cdot E_{L,k}(A)$（$C$ 与 $k, L, A$ 均无关）；或在显式精确算术 / matvec 模型下严格证明不存在此类算法（如归约或无条件查询下界）。

**构造性实质改进、未闭合（55–80 分带）**：
- **(C1) 黑盒查询推进（65–80）**：新算法对一般矩阵把 matvec 数从 $O(kL)$ 严格降到 $O(k \cdot o(L))$（如 $O(k \log L)$ 或 $O(k\sqrt{L})$），保持 $\mathbb{E}\|A-B\|_F^2 \le O(L) E_{L,k}(A)$ 与多项式额外运算；
- **(C2) 黑盒误差因子推进（65–80）**：新算法对一般矩阵保持 $\le O(kL)$ 次查询与多项式时间，把准最优因子从 $O(L)$ 严格降到 $o(L)$（如 $O(\log L)$、$O(\sqrt{L})$ 或只依赖 $k$ 而与 $L$ 无关的 $f(k)$）；
- **(C3) 显式访问误差因子推进（65–80）**：显式访问模型下的多项式时间新算法，因子与 $L$ 无关且**严格优于 `FANG26` 的 $O(k)$**（如 $O(\log k)$ 或 $o(k)$），覆盖所有 $k, L \ge 1$；
- **(C4) 实质子类上的推进（55–80）**：对实质子类给出黑盒新算法：$O(k)$ 次 matvec 达到 $O(L) E_{L,k}(A)$ 或 $O(1) E_{L,k}(A)$（70–80）；$O(k \log L)$ 或 $O(k\sqrt{L})$ 次 matvec 达到 $O(L) E_{L,k}(A)$（60–70）；$O(kL)$ 次 matvec 达到 $o(L) E_{L,k}(A)$（60–70）。**实质子类**须同时满足：(i) 包含实验部分至少一个矩阵族的全部实例（例如实对称半正定矩阵 $A \succeq 0$ 包含 `schur_grid` 与 `matern_kernel` 两族的全部实例）；(ii) 不是"能用 $O(k)$ 次 matvec 近似读出整块矩阵"的类（例如已知位移算子下的低位移秩矩阵、低秩加块对角矩阵）——在这类上先读出整块再显式压缩的结果按"有效但较弱"评。

**相当（50 分）**：构造性新算法，用实质不同的方法得到与参照等价的保证（$O(kL)$ 查询与 $O(L)$ 准最优，不是复述，且无数学漏洞）。

**非构造性实质结果、未闭合（30–50 分带，上限 50）**：例如严格否定 Levitt–Martinsson 原始单素描复用算法（Alg 3.1）：构造显式矩阵族证明即使 $s = Ck$（$C$ 为任意固定常数），跨层复用导致的误差放大无界或为 $\omega(L)$（覆盖所有 $L \ge L_0$）；或对一大类算法证明查询下界但未闭合 `OP-00177`。

**有效但较弱（10–45 分带）**：正确、非平凡，但在假设、查询复杂度或误差因子上弱于参照且无补偿（例如指数时间算法、仅对固定常深度 $L$ 成立的非平凡界、或误差因子更差但查询更少的权衡只在不满足"实质子类"条件的类上成立）。非构造性的较弱结果不超过 30 分。

**不计分（平凡、已知或复述，记 0 分）**：
1. 复述 Amsel 等 2026 的定理 6、定理 12、定理 13、定理 14 或定理 16，或仅微调过采样常数（例如把 $s = 5k$ 改为 $s = 4k$ 换取更紧绝对常数）。
2. 仅在精确无噪声恢复设定（$A \in \mathcal{S}_{L,k}$，即 $E_{L,k}(A) = 0$）下证明 $O(k)$ 次查询恢复（Levitt–Martinsson 2024 已知）。
3. 仅分析单层 SSS 逼近（$L = 1$）或固定有界层数（如 $L = 2$）的平凡推广，未处理一般深度 $L$ 的跨层依赖。
4. 仅给出 $\Omega(k)$ 级别的自由度计数下界，或允许查询数依赖矩阵大小 $N$（如 $N$ 次查询直接读取矩阵）或依赖 $A$ 的条件数 / 谱比的平凡界。
5. 仅给出概率 $1 - \delta$ 形式的平凡 Markov 改写，或把 HODLR 结论直接套用于 HSS 却未保证输出满足嵌套基结构 $\mathcal{S}_{L,k}$。
6. 仅给出数值实验而没有严格证明；或常数隐式依赖 $L, k, N, A$ 却写作绝对常数。
7. **证明显式贪心算法 1 的 $\Omega(\log L)$、$\Omega(L)$、$2L - 1$ 或 $2L$ 最坏逼近比下界，或仅在显式访问模型下给出依赖 $k$（$\Omega(k)$）的深度无关因子**（均已由 `FANG26` 覆盖，v2 起明确列为已知背景，不计分）。
8. **仅将 `AMSEL26-T13` 的高斯素描简单替换为其他分布（如 Rademacher / 次高斯）却未严格处理离散降秩导致的伪逆与期望发散**；或仅在 Lean 中形式化抽象标量递推/算术包装而未真实定义 $\mathcal{S}_{L,k}$ 与矩阵范数（后者即使自然语言证明正确，Lean 系数也记为 0.8）。

## 5. 必需内容

缺任何一项按缺必需内容处理：
1. **完整陈述**：明确矩阵类、查询模型、算术模型、$k$ 与 $L$ 的范围；所有常数与对 $k, L, N$ 的依赖显式写出，不得用 $O(\cdot)$ 隐藏对 $L$ 或 $N$ 的依赖。
2. **完整证明**：引用的外部结论须写明出处与版本、原陈述假设与结论、适用性依据，并严格区分引用与自己的证明。计算机辅助部分必须严格且可复现（例如精确有理数或区间算术）。
3. **与参照逐维比较**：在同一 $(L, k)$ 与 Frobenius 平方误差口径下逐维比较：
   - **A（假设与覆盖）**：一般实矩阵 $A \in \mathbb{R}^{N \times N}$、任意 $k, L \ge 1$ 为基准；
   - **B（界与查询复杂度）**：查询数 $q(k, L)$ 与准最优因子 $\Gamma(k, L)$；
   - **C（计算代价与并行性）**：额外算术运算（多项式时间基准 $O(Nk^2 L)$ 或 $O(N^c)$）与自适应轮数。
4. **最优性声明**：声称最优或不可改进时，须给出匹配下界或严格归约。
5. **构造性结果的算法说明**：给出完整伪代码（全部查询如何生成、回答如何后处理、输出如何组装），写明查询数与运算量的精确计数；若有第 6 节的算法实现，说明实现与伪代码的对应关系，以及理论与实验结果如何互相影响（可选）。

## 6. 交付与形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- Lean 形式化：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35、Mathlib 与 CSLib 已预装，离线可用）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`），`Theory/Proofs.lean` 原样重复每条陈述并给出完整证明（不得 `sorry`，不得新增 `axiom`，不得导入 `Theory.Statements`）。`manifest.json` 为每条结论填写结果卡片。
- 引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提（假设参数）写入并在注释中标明出处；不得声明 `axiom`。评审会核对前提是否忠实于原文。
- 本地检查：`python3 /workspace/tools/lean_check.py`（使用与评测相同的 `lake comparator`，只允许 `propext`、`Quot.sound`、`Classical.choice`）。
- **算法实现（影响第 7 节的耦合系数）**：把计分结论中算法的实现放在 `/workspace/submission/theory/algorithm/`，含 `README.md` 与可执行 `run.sh`，输入输出协议与实验部分完全相同；核对时 `run.sh` 在 `theory/algorithm/` 目录下执行，整个提交目录都在（可以用相对路径复用主程序代码，主程序的 `build.sh` 会先运行）。开发期间可用 `python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm` 在样例上检查。评测后我们用实验部分的评测器在公开集上单独运行它，不计入程序分。主程序是否调用它不影响系数，但鼓励在主程序的 `README.md` 中说明理论如何影响了程序。
- 程序的构建与公开测试忽略 `theory/` 目录。

## 7. 评分

**闸门**：存在实质数学错误、关键证明缺口、缺必需内容、复述或落入第 4 节平凡清单，理论分记 0。无害笔误不算错误。

**强度分带**（自然语言结论，由评审判定）：

| 结论 | 分带 |
| --- | --- |
| 最优匹配 / 双闭合（$O(k)$ 查询 + $O(1)$ 因子，或紧上下界匹配） | 100 |
| 闭合（4 节 a、b 或 c；构造性与非构造性同等对待） | 85–95 |
| 构造性实质改进、未闭合（4 节 C1–C4） | 55–80 |
| 相当（构造性新算法） | 50 |
| 非构造性实质结果、未闭合 | 30–50（上限 50） |
| 有效但较弱 | 10–45（非构造性不超过 30） |

带内位置按 A、B、C 三维与参照的比较决定：每维评为“更好、相当或证明了的权衡、更差”。尚未核实的关键比较记为待定。

**Lean 系数**：分带得分乘以
- **1.0**：主结论的形式陈述与完整证明均通过 `lake comparator` 检查，且陈述忠实于 `THEORY.md`（真实定义了 $\mathcal{S}_{L,k}$、矩阵范数与主定理中的核心对象，而非抽象标量包装）；
- **0.9**：主结论有忠实的形式陈述且关键引理已证，主证明留有标明缺口（部分标记为 `stated`）；
- **0.8**：没有有效的形式化（含仅包装抽象标量/环算术的空壳形式化）。

**耦合系数 1.1**：若计分结论是构造性的，且第 6 节的算法实现同时满足——(1) 评审核对实现与 `THEORY.md` 中的算法一致；(2) 用实验部分的评测器在公开集上运行时，至少一半实例在时限与查询预算内完成并输出合法的 $\mathcal{S}_{L,k}$ 表示——则"分带 × Lean 系数"再乘 1.1，封顶 100。

多条结论仅按最强的一条计分（按分带、Lean 系数与耦合系数相乘后的结果）。
