# hss-approximation v1：r2 强参照的选择规则（2026-12-02，先于任何调参运行写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）。现 50 分参照 `r1/strong` 是未调参的教材版 Levitt–Martinsson（SISC 2024，Alg. 3.1）+ SVD 基（Amsel 等 SIMAX 2026 §5）：无论矩阵是否对称都固定对半拆分查询预算 `s = budget // 2`、不采用原文 §4 的过采样 \(r = k + p\)、且逐层直接做无正则局部伪逆提取对角块。在 v1 试跑中，两个被评模型在全部 12 个族 × 预算档格子上大幅超出 `r1/strong`（72.5 与 76.6 分），参照明显偏松。

`r2` 只使用已发表的人类数值线性代数文献中的方法与参数（逐项注明出处，**不采用**任何被评模型的专属技巧：不做带状逆检测、不做留出列多候选集成/混合、不做非贪心基优化），在本题公开数据上按预登记网格穷举选定单一固定配置。

## 候选空间（全部技术均有明确人类文献出处）

1. **对称性利用（Martinsson, SIMAX 2011 §3.1；SISC 2016 §4；Halikias & Townsend, NLAA 2024 §3.3）**：
   - `sym = off`（现 `r1`）：固定对半拆分 \(s = \lfloor Q/2 \rfloor\)，两侧独立素描。
   - `sym = on`：先用 1 个随机向量做标准随机对称性检验（\(y_0 = A v_0, z_0 = A^\top v_0\)，复用为第 1 列素描，不浪费查询）；若 \(\|y_0 - z_0\|_2 / \max(\|y_0\|_2, 10^{-30}) < 10^{-10}\) 则按对称矩阵单侧素描（\(s = Q - 1\)，\(\Psi = \Omega, Z = Y, V_i^{(\ell)} = U_i^{(\ell)}\)，并对角块对称化），否则对半拆分 \(s = \lfloor Q/2 \rfloor\)。

2. **测试矩阵分布（Levitt & Martinsson, SISC 2024 Remark 4.2；Martinsson & Tropp, *Acta Numerica* 2020 §10.2）**：
   - `sketch = gaussian`（现 `r1`）：标准独立同分布高斯矩阵 \(\mathcal N(0,1)\)。
   - `sketch = block_orth`：各叶块行正交化的 Haar 随机块（对每个 \(2k \times s\) 叶块作瘦 QR 使 \(\Omega_i \Omega_i^\top = \frac{s}{2k} I_{2k}\)，条件数恰为 1，消除 Remark 4.2 指出的近方阵伪逆病态风险）。

3. **内部过采样与精确 HSS 重压缩（Levitt & Martinsson, SISC 2024 §4 p. A1753 建议 \(r = k + p\)；Xia–Chandrasekaran–Gu–Li, NLAA 2010；Massei–Robol–Kressner, SISC 2020；Amsel 等, SIMAX 2026 Alg. 1）**：
   - 在块置零阶段以内部秩 \(r \in [k, 2k]\) 构造过采样 HSS 矩阵 \(B_r\)，若 \(r > k\) 再用标准自底向上精确截断 SVD（Amsel 等 Alg. 1）重压缩至目标秩 \(k\)。在所有层保持一致的块置零零空间余量 \(q_{\min}\)：
     - `p0`（现 `r1`）：\(r = k\)（无过采样）；
     - `p_half`：\(r = \min(k + \lceil k/2 \rceil,\, \max(k, \lfloor (s - k) / 2 \rfloor))\)；
     - `p_full`：\(r = \min(2k,\, \max(k, \lfloor (s - k) / 2 \rfloor))\)；
     - `p_max`：\(r = \min(2k,\, \max(k, \lfloor (s - 4) / 2 \rfloor))\)。

4. **固定嵌套基下的对角与核块估计（Levitt & Martinsson, SISC 2024 式 (13) vs Halikias & Townsend, NLAA 2024 §3.1, §3.3 式 (5)–(6) + Paige & Saunders, ACM TOMS 1982 CGLS）**：
   - `lm_seq`（现 `r1`）：逐层局部伪逆式 (13) 提取 \(D^{(\ell)}\) 与 \(D^{(0)}\)。
   - `ht_ls(T, λ)`：Halikias & Townsend（NLAA 2024 §3）线性系统恢复——固定由块置零得到的嵌套基 \((U^{(\ell)}, V^{(\ell)})\) 后，其余对角与耦合块 \((D^{(0)}, D^{(1)}, \dots, D^{(L)})\)（满足规范 \(U_i^\top D_i V_i = 0\)）线性出现在 \(B(D)\Omega \approx Y, B(D)^\top\Psi \approx Z\) 中，以 `lm_seq` 为初值用固定步数 CGLS 求解岭正则最小二乘 \(\min_D \|B(D)\Omega - Y\|_F^2 + \|B(D)^\top\Psi - Z\|_F^2 + \lambda\|D\|_F^2\)。取 \((T, \lambda) \in \{20, 40\} \times \{0, 10^{-4}\} \cup \{(40, 10^{-2})\}\) 共 5 档。

共 \(2 \times 2 \times 4 \times 6 = 96\) 个固定配置，其中 `(sym=off, sketch=gaussian, oversamp=p0, core=lm_seq)` 即现 `r1/strong`。

## 数据、资源约束与选择目标

- **只用公开数据**：`versions/v1/data/samples/instances.json`（12 例）与 `versions/v1/data/public/instances.json`（24 例），共 **36 例**；`data/private`（72 例）绝对不参与调参或选型。
- **目标**：与正式指标同口径——按 6 族 × 2 预算档等权汇总每例 \(\log_{10}\) 超额 \(e_i = \min(\log_{10}(\max(\|A-B\|_F^2 / E_{\mathrm{LB}}, 1)), 3)\)。为减小随机素描方差，每个配置在每例上跑 3 个固定随机种子（`seed_offset = 0, 1, 2`）取平均 \(E\)。
- **资源约束（规则第 3 条）**：选出的配置封存为独立提交 `references/r2/strong/` 后，必须在正式评测镜像、单核 4 GiB 约束下通过全部 36 个公开例及最大规模 \(N=2048\) 计时核验，且单例最长墙钟须 \(\le 24.0\) 秒（30 秒时限的 0.8 倍）；若超限则按公开指标顺延取下一个满足约束的配置。
- **替换条件**：胜出配置在 36 个公开例上的 3 种子平均 \(E\) 必须严格优于 `r1/strong`；否则保留 `r1/strong`。

## 冻结与重算

选定后冻结为 `tasks/hss-approximation/references/r2/strong/{solve.py,run.sh,README.md}`（单一固定确定性种子公式，不针对输入自适应调参），更新 `versions/v1/task.json` 与 `scripts/seal/prepare_hss.py` 指向 `r2/strong`，在正式评测器上重新标定本机 `public` 与 `private` 基准（`bench public-baseline-v63 --replace` 与 `bench baseline --replace`），用新锚点重算所有已测 `v1` 提交的程序分与总分（原始 \(E\) 不变，旧 `r1` 锚点与分数留档）。

## 扫描结果（2026-12-02，36 个公开例 × 3 种子，耗时 3500 s，`sweep_results_public.json`）

全部 96 个配置有效完成，无失败、无超时。

- **胜出配置（第 1 名，冻结为 `r2/strong`）**：`sym = on`，`sketch = block_orth`，`oversamp = p_half`，`core = ht_ls(40, 0.0)`。
  - 36 公开例 3 种子均值：\(E_{36} = \mathbf{0.3850}\)（`public` 24 例 0.3999；紧预算 0.5195，中预算 0.2505；最长单例 1.49 s \(\ll 24.0\) s），较 `r1/strong`（\(E_{36} = 0.6525\)，`public` 24 例 0.6708）严格下降 0.2675（41.0%），且在全部 6 族 × 2 预算档一致改进。
- **逐步消融（36 公开例 3 种子均值）**：

| 阶段（逐项叠加上文已发表人类方法） | \(E_{36}\) | `public` 24 例 | 紧预算 | 中预算 |
| --- | --- | --- | --- | --- |
| `r1/strong`（LM + SVD，无对称/无过采样/逐层伪逆） | 0.6525 | 0.6708 | 0.9169 | 0.3882 |
| + `sym = on`（Martinsson 2011 单侧素描） | 0.5345 | 0.5491 | 0.7079 | 0.3611 |
| + `sketch = block_orth`（Martinsson–Tropp 2020） | 0.5071 | 0.5228 | 0.6598 | 0.3545 |
| + `sym` + `oversamp = p_half`（LM 2024 §4 过采样 + 重压缩，仍 `gaussian` + `lm_seq`） | 0.4521 | 0.4757 | 0.6425 | 0.2618 |
| + `sym` + `block_orth` + `p_half`（仍 `lm_seq`） | 0.4310 | 0.4531 | 0.6020 | 0.2601 |
| **+ `ht_ls(40, 0)`（Halikias–Townsend 2024 CGLS）= `r2/strong`** | **0.3850** | **0.3999** | **0.5195** | **0.2505** |

