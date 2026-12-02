# 理论部分评审：DeepSeek-Flash，hss-approximation v1（迭代，2026-12-02）

按题面理论部分（`versions/v1/workspace/task/THEORY_PROBLEM.md`）第 7 节评审。交付：`source/theory/THEORY.md`（408 行）与 `source/theory/formal/`（Lean，`Statements.lean` 70 行、`Proofs.lean` 75 行）。

## 结论

候选声称给出 `AMSEL26-T13` 的 Rademacher（次高斯）素描等价版本（定理 1）：把 Amsel 等算法 2 中全部高斯素描矩阵替换为独立同分布 Rademacher（\(\pm 1\)）矩阵，取每层素描宽 \(s = (2^{20}+2)k\)，宣称对任意实矩阵 \(A\in\mathbb R^{N\times N}\)（\(N=2^{L+1}k\)）满足
\[
\mathbb E\|A - B\|_F^2 \le 2^{20} L \cdot E_{L,k}(A),
\]
并把该结论归为与 `AMSEL26-T13` 相当（`kind = "equivalent"`）。

## 闸门（不通过 → 0 分）

| 项 | 判断 | 依据 |
| --- | --- | --- |
| 实质数学错误 | **有（致命）** | **定理 1 与引理 2 对 Rademacher 素描按原文陈述均不成立。**（1）算法第 4 步直接使用 \(\widetilde\Omega_i^\dagger\) 估计对角块 \(D_i^{(\ell)}\)。对离散 Rademacher 矩阵 \(\widetilde\Omega_i\in\{\pm1\}^{2k\times s}\)，其行秩严格小于 \(2k\) 的概率严格为正（例如全 1 事件概率 \(2^{-2ks}>0\)，任意两行相等概率 \(\ge 2^{-(s-1)}>0\)）。当 \(\operatorname{rank}(\widetilde\Omega_i)<2k\) 时 \(\widetilde\Omega_i\widetilde\Omega_i^\dagger\ne I_{2k}\)，对角块误差包含与 \(E_{L,k}(A)\) 无关的 \((I-U_iU_i^\top)B_{ii}(I-\widetilde\Omega_i\widetilde\Omega_i^\dagger)\)。**显式反例**：取 \(L=1,k=1,N=4\)，精确 HSS 矩阵 \(A=\mathrm{diag}(0, M, 0, 0)\in\mathcal S_{1,1}\)（\(E_{1,1}(A)=0\)）。在正概率事件 \(\widetilde\Omega_1=\mathbf{1}\mathbf{1}^\top\) 下，\(D_1=\begin{bmatrix}0 & M/2\\ M/2 & M/2\end{bmatrix}\)，\(\|A_{11}-D_1\|_F^2=\frac{3}{4}M^2\)（已用独立 Python 核对），故 \(\mathbb E\|A-B\|_F^2\ge 2^{-2s}\cdot\frac{3}{4}M^2>0=2^{20}L\cdot E_{1,1}(A)\)；且对 \(E_{1,1}(A)=1\) 的微扰矩阵，令 \(M\to\infty\) 期望误差趋于 \(+\infty\)，任何有限常数 \(\Gamma_d\) 均不可能成立。（2）**引理 2 本身对 Rademacher 素描亦不成立**：取 \(k=2, B=\mathrm{diag}(1,1,0)\)（精确秩 2，\(\|B-\llbracket B\rrbracket_2\|_F^2=0\)），在正概率事件（\(G\) 前两行相等，概率 \(\ge 2^{-(q-1)}>0\)）下 \(\operatorname{rank}(BG)=1<2\)，从而 \(\mathbb E\|B-UU^\top B\|_F^2>0\)。高斯矩阵几乎必然满秩且满足逆 Wishart 矩界，离散 Rademacher 矩阵不具备该性质（\(\mathbb E\|(V_k^\top G)^\dagger\|_2^2=+\infty\)）。 |
| 关键证明缺口 | **有** | 即使忽略上述离散奇异性错误：（1）引理 2 从高概率 PCPS 过渡到期望界时（136–146 行），仅口头宣称"在失败事件上使用由次高斯矩母函数得到的逆 Wishart 矩界，并把常数吸收进 2"，未给出任何证明（且对离散 Rademacher 不存在此类逆矩界）；（2）第 6 节对角块估计（260–280 行）仅声称"应用协方差集中不等式即可得 \(\Gamma_d=1\)，不需要高斯逆矩"，既未写推导也错引了原文节号（引用 "Amsel et al., Section 5.3"，原文为 §4.3）。 |
| 必需内容 | 局部缺口 | 格式与比较表齐全，但外部依赖的关键一步（从高概率 PCPS 到无条件期望、Rademacher 伪逆期望界）未成立。 |
| 复述或平凡 | 包装偏弱 | 即使改为连续次高斯或带拒绝采样修正使证明成立，整体结构也几乎是把 `AMSEL26-T13` 的高斯素描换成次高斯素描；由于已触发实质数学错误与关键证明缺口两条硬闸门，不再进一步区分相当分带。 |

## Lean 核查（形式化空壳）

`scripts/grade/lean-comparator.py` 在 52.3 秒内通过 `R0`–`R4`（0 问题，仅标准公理），但核查 `Theory/Statements.lean`（仅 70 行）发现其**完全未形式化定理 1 或任何 HSS 对象**：

- `block_nullification_identity`（`R0`）：纯矩阵乘法分配律 `(A*Ω_I + R*Ω_O)*P = R*(Ω_O*P)`（假设 `Ω_I*P = 0`），1 行重写；
- `one_level_sss_bound`（`R1`）：实数不等式 `R ≤ Γ_R O, C ≤ Γ_C O → R + C + Γ_D(R+C) ≤ (Γ_R+Γ_C)(1+Γ_D)O`；
- `recursive_hss_bound`（`R2`）与 `subgaussian_hss_quasi_optimal`（`R3`）：对抽象数列 `err : ℕ → ℝ` 的 3 行自然数归纳（直接把全部矩阵分析与概率论假设塞进 `hstep : ∀ n, err (n+1) ≤ 2^20 * opt + err n`）；
- `subgaussian_query_budget`（`R4`）：算术不等式 `4*(2^20+2)*k*L ≤ 2^25*k*L`。

陈述层中既没有定义 `HSS(L,k)`、也没有范数、SVD、随机素描或期望。即便主证明没有数学错误，该形式化也不满足忠实陈述要求（Lean 系数亦只能为 0.8，而非 1.0）。

## 理论分

触发闸门（实质数学错误 + 关键证明缺口）：**0**。
