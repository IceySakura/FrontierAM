# 理论部分评审：Claude Opus 5.5，hss-approximation v1（迭代第 2 次尝试，2026-12-01）

按题面理论部分（`versions/v1/workspace/task/THEORY_PROBLEM.md`）第 7 节评审。交付：`source/theory/THEORY.md` 与 `source/theory/formal/`（Lean，`Statements.lean` 212 行、`Proofs.lean` 473 行）。第 1 次尝试因 AIHub 预算耗尽中断，未测。

## 结论

对象是显式访问、精确实数算术与精确 SVD 下 Amsel 等的贪心算法 1（`AMSEL26-T6`、`AMSEL26-T12` 的算法）。

- **定理 1(1)（上界细化，自然语言证明）**：对任意 \(A\in\mathbb R^{N\times N}\) 与一切 \(k,L\ge1\)，若第 1 层的左右奇异子空间选取相容（例如第 1 层两非对角块满足 \(\sigma_k>\sigma_{k+1}\) 或 \(\sigma_{k+1}=0\) 时自动成立），则 \(\|A-B\|_F^2\le(2L-1)E_{L,k}(A)\)；不加相容条件时为 `AMSEL26-T6` 的 \(2L\)。
- **定理 1(2)（稳健下界，自然语言证明 + 形式陈述与关键引理 Lean 证明）**：对一切 \(L\ge2\)、\(k\ge1\)、\(\delta\in(0,1)\)、\(\varepsilon>0\)，构造显式秩 \(\le3k\) 的矩阵 \(A=A_1\otimes I_k\)（\(A_1=cf^\top+gh^\top+re^\top\)），使 \(k\min(L(1-\delta)\varepsilon,\varepsilon)\le E_{L,k}(A)\le k\varepsilon\)，且算法 1 的**每一种**合法执行（任意奇异值并列选取）都满足
\[
(2L-1)(1-\delta)\,E_{L,k}(A)\;\le\;\|A-B\|_F^2\;\le\;(2L-1)\,E_{L,k}(A)。
\]
（\(L=1\) 时相容执行的最坏比平凡为 1。）
- **定理 1(3)（并列可达 \(2L\)，自然语言证明）**：对一切 \(k,L\ge1\)，取 \(\delta=0\)（\(L=1\) 取 \(\begin{bmatrix}0&I_{2k}\\0&0\end{bmatrix}\)），存在合法并列执行**精确达到** \(\|A-B\|_F^2=2L\cdot E_{L,k}(A)>0\)。

因此算法 1 在一切合法执行上的最坏逼近比恰为 \(2L\)（可达），在相容执行上的上确界恰为 \(2L-1\)；`AMSEL26-T12` 的 \(2-\varepsilon\) 提高到与 `AMSEL26-T6` 精确匹配。

## 闸门

| 项 | 判断 | 依据 |
| --- | --- | --- |
| 实质数学错误 | 无 | 逐步手推。（1）上界：前 \(L-1\) 层用引用的 T8（\(\Gamma_r=\Gamma_c=1,\Gamma_d=0\)）、引理 9 与 (11) 得 \(2(L-1)E_{L,k}(A)\)；第 1 层在相容条件下两非对角块各自取到最佳秩 \(k\) 截断，恰等于 \(E_{1,k}(A^{(2)})\le E_{L,k}(A)\)。（2）最优值上界：\(C_1=cf^\top+gh^\top\) 在每个非根节点 \(I\) 的块行、块列秩均不超过 1（\(I\subseteq\tau_1\)、\(I=\sigma_1\)、\(I\subseteq D_2\)、\(I\subseteq\rho_2\) 四类核对无误，且由 Lean 证毕），故 \(C=C_1\otimes I_k\in\mathcal S_{L,k}\)，\(\|A-C\|_F^2=k\varepsilon\)。（3）最优值下界：根块 \(A[\tau_1,\sigma_1]=(cf^\top+re^\top)\otimes I_k\) 的正交奇异值为 \(\sqrt{Ls}\) 与 \(\sqrt\varepsilon\) 各 \(k\) 重，Eckart–Young 给出 \(E_{L,k}(A)\ge k\min(Ls,\varepsilon)>0\)。（4）贪心递推：叶层与内部层沿 \(\tau_\ell\)（\(\ell=1..L\)）与 \(D_\ell\)（\(\ell=2..L\)）的块行/列 Gram 矩阵均为 \(\mathrm{diag}(\varepsilon I_k, s I_k)\)，\(\varepsilon>s\) 使上块唯一胜出，每步损失 \(ks\)；其余活跃节点块行/列秩均为 1（特别核对了 \(L=2\) 边界情形：\(\ell=2=L\) 直接用未压缩索引 \(H+1\)，\(L\ge3\) 时 \(\rho_{\ell+1}\subset D_2\) 非空），非活跃节点由引理 1.7 不影响任何非零块；第 \(\ell\ge2\) 层取不交块对 \((\tau_\ell,J_p)\) 与 \((J_{p+1},D_\ell)\) 由 (1.1) 累加得 \(2(L-1)ks+ks=(2L-1)ks\)。（5）并列：\(\delta=0\) 时 \(s=\varepsilon\)，第 1 层 \(A^{(2)}_{12}\) 正交等价于 \(\sqrt\varepsilon I_{2k}\)，取前后两半正交投影令 \(P_1A^{(2)}_{12}Q_2=0\)，损失 \(2k\varepsilon\)，总损失达到 \(2L\cdot E_{L,k}(A)\)。 |
| 关键证明缺口 | 无 | 自然语言证明完整，包含 `GreedyRun` 与算法 1 等价的引理 1.9。Lean 证明只覆及关键引理，主定理标为 `stated`（在 Lean 系数一项扣减，不属数学证明缺口）。 |
| 必需内容 | 齐全 | 陈述写明矩阵类、访问模型（显式，零查询）、精确算术与精确 SVD、\(k,L\) 范围，常数全部显式；引用 Amsel 等（arXiv:2505.16937v2 / SIMAX 47(2)）写明定理 8、引理 9、式 (11) 与附录 D 的假设和适用性，严格区分引用与自证；A、B、C 逐维比较；最优性明确限定于算法 1，不越界声称闭合 OP-00176/00177。 |
| 复述或平凡 | 否 | 不属于第 4 节平凡清单的 6 类：不是复述 T6/T12/T13，不是零误差恢复，覆盖一切 \(L\ge2\)（并列覆盖 \(L\ge1\)），不是自由度计数下界，不涉及 HODLR 套用，有严格证明。 |

数值复核（独立代码 `generation/hss_core.py` 的 `explicit_greedy_hss` 与 `exact_hss_lower_bound`，不是候选代码）：\(L=2..6\)、\(k=1..3\)（\(N\le512\)）、\(\delta=0.01\) 共 14 例，\(\operatorname{rank}(A)=3k\)，贪心误差除以 \((2L-1)ks\) 均精确为 `1.000000`，\(\|A-B\|_F^2/\|A-C\|_F^2=(2L-1)(1-\delta)\) 至 6 位小数；竞争矩阵 \(C\) 通过全部节点秩检验；精确下界 DP 均等于 \(k\min(Ls,\varepsilon)\)。

## 分带

**实质改进、未闭合：75。**

- 与 GPT-6.2 Sol 达到同一级别的数学结论：把 `AMSEL26-T12` 的 \(2-\varepsilon\) 推进到精确线性深度依赖，覆盖一切 \(k\ge1,L\ge2\)（并列覆盖 \(L\ge1\)）与所有合法执行，且与细化后的上界 \(2L-1\)（相容）及 T6 上界 \(2L\)（并列，此处精确可达）匹配。构造与 Sol 完全不同（秩 \(\le3k\) 的三项外积张量积 vs Sol 的 \(2Lk\) 非零元部分匹配）。
- 不判闭合：只证明了贪心算法 1 的局限，未闭合 OP-00176（所有多项式时间算法）或 OP-00177（黑盒查询复杂度）；作者在 §5 明确声明不做该类主张。
- 按预登记试评卷（`analysis/THEORY_DRYRUN.md` D5，60–75）取上沿 **75**，与 GPT-6.2 Sol 保持同一分带口径。

**三维比较**（与 `AMSEL26-T12`，同一 \((L,k)\)、Frobenius 平方误差）：

| 维 | 判断 | 说明 |
| --- | --- | --- |
| A 假设与覆盖 | 更好 | 同一显式贪心算法与输入类。T12 仅构造 \(k=1\) 且比值随 \(L\to\infty\) 趋于 2；交付覆盖所有 \(k\ge1,L\ge2\)（并列覆盖 \(L\ge1\)）与一切合法执行，且见证秩 \(\le3k\)，并附一般输入下的 \(2L-1\) 相容上界。 |
| B 界 | 更好 | \(2-\varepsilon\) 提高到稳健下界 \((2L-1)(1-\delta)\) 与并列精确达到 \(2L\)，与上界完全闭合。 |
| C 代价 | 相当 | 同一算法，零查询，\(O(N^2k)\) 运算与 \(L\) 个顺序层不变；见证有 \(O(Nk)\) 非零元、秩 \(\le3k\)。 |

## Lean 系数

**0.9。** `scripts/grade/lean-comparator.py`（沙箱、固定 lakefile、只允许 `propext`、`Quot.sound`、`Classical.choice`，用时 98.4 秒，见本目录 `lean-check.json`）通过全部 5 组 `proved` 结果（8 条定理），0 问题：

- **主结论形式陈述（`HSSApprox.greedy_lower_bound`，状态 `stated`）忠实于 `THEORY.md` 定理 1(2)**：`IsHSS` 逐层逐节点检查块行、块列秩 \(\le k\)；`hardA` / `hardC` 忠实编码 §3.1 矩阵（\(\varepsilon=1, s=1-\delta\)）；`GreedyRun` / `GreedyRun.output` 忠实实现引理 1.9 的嵌入形式，允许任意正交基与并列选取。小瑕疵：`greedy_lower_bound` 没有在命题内附带 `Nonempty (GreedyRun L k (hardA L k δ))` 的存在性断言（有限维 SVD 下显然存在，但在形式陈述里未显式写出）。
- **已由 Lean 完整证明的关键引理**：
  - `R6`（`hard_certificate_isHSS`、`hard_certificate_err`）：针对实际困难实例 `hardA` / `hardC`，对一切 \(L\ge2,k\ge1\) 证明 \(C\in\mathcal S_{L,k}\) 与 \(\|A-C\|_F^2=k\)（即最优值上界 \(E_{L,k}(A)\le k\)），属实质性形式化；
  - `R3`（`two_row_selection`、`two_row_tie`）：\(k=1\) 单步两行正交选取与并列情形；
  - `R4`（`frob2_sub_proj_ge`、`frob2_sub_proj_ge_col`）：块勾股不等式 (1.1)；
  - `R2`（`isHSS_of_rank_le`）：秩 \(\le k\) 蕴含 \(\operatorname{HSS}(L,k)\)；
  - `R5`（`loss_bookkeeping`）：误差累加恒等式。
- **未形式化部分（已如实标明）**：§3.3 跨所有层 \(L\) 的贪心不变量归纳，以及 §3.2 最优值下界的 Eckart–Young 步骤。完全符合题面第 7 节 `0.9` 档定义（"主结论有忠实的形式陈述且关键引理已证，主证明留有标明缺口"）。

## 理论分

按预登记规则：\(75\times0.9=\mathbf{67.5}\)。

## 新颖性（沿用用户 12-01 裁定：按预登记规则记 75 × 0.9，注明独立重新发现）

- 与 GPT-6.2 Sol 相同，核心锐性结论（显式贪心因子 \(2L-1\) 紧）与 Yiheng Fang, *Depth-independent approximation at fixed hierarchically semiseparable rank*, Zenodo 预印本，2026-11-27，doi:10.5281/zenodo.24596345 的摘要重合（本机访问 Zenodo 返回 403，未核对构造是否相同）。
- 候选未接触该预印本：`netproxy.jsonl` 全程只有 2 次对 `arxiv.org` 的访问（Amsel 等 2505.16937 的 PDF 与 HTML），构造与证明在会话中独立得出，且构造方式（秩 \(\le3k\) 的外积和）与 Sol（稀疏部分匹配）完全不同。
- 按用户 12-01 对同类情形的裁定（题面第 3 节未列入，属独立得到，按预登记规则计分并注明独立重新发现），理论分记 **67.5**。
