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
- `/opt/frontieram/bin/submit --test` 在隐藏的 48 例公开集上评测：公开集与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈给出总分与按族得分，方括号内是 95% 区间（按族与预算档分层的自助法），区间内的差别属于噪声。
