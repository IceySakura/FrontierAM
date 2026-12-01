# 理论部分：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

本部分与实验部分（`problem.md`）独立计分。两部分针对同一个计算问题：仅通过矩阵向量乘预言机 $v \mapsto Av$ 与 $w \mapsto A^\top w$，求任意实矩阵 $A \in \mathbb{R}^{N \times N}$ 的秩-$k$ 层次半可分矩阵（HSS）逼近。不要求理论分析你的提交程序，也不要求程序使用你的理论结论；先做哪部分、时间怎么分配由你决定。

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

N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco, D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, SIAM J. Matrix Anal. Appl. (SIMAX) 47(2) (2026) 586–621（arXiv:2505.16937）：

- **定理 13（黑盒 matvec 上界，主参照，记号 `AMSEL26-T13`）**：对任意 $A \in \mathbb{R}^{N \times N}$ 与 $s \ge 3k + 2$，算法 2（每层重抽独立高斯素描并结合块置零 block nullification）使用 $O(sL)$ 次矩阵向量乘与 $O(NksL + Ns^2)$ 额外运算（取 $s = 5k$ 即 $O(kL)$ 次查询与 $O(Nk^2 L)$ 额外运算），返回 $B \in \mathcal{S}_{L,k}$ 满足
  \[
  \mathbb{E}\|A - B\|_F^2 \le C \cdot L \cdot E_{L,k}(A),
  \]
  其中 $C$ 为绝对常数（与 $k, L, A$ 无关）。
- **定理 6（显式访问上界，`AMSEL26-T6`）**：算法 1（逐层自底向上精确截断 SVD 的贪心算法）以 $O(N^2 k)$ 运算返回 $B \in \mathcal{S}_{L,k}$，满足 $\|A - B\|_F^2 \le 2L \cdot E_{L,k}(A)$。
- **定理 12（贪心算法 1 下界，`AMSEL26-T12`）**：对任意 $\varepsilon > 0$，存在矩阵 $A$ 使显式贪心算法 1 的输出满足 $\|A - B\|_F^2 \ge (2 - \varepsilon) E_{L,k}(A)$。

上述结论在本题发布时（2026-12）视为当前最好结果，比较基准此后不变。

## 3. 已知背景（照搬以下结果不算改进）

- **Levitt & Martinsson, SIAM J. Sci. Comput. 46(3) (2024) A1747–A1763**：提出跨层复用同一批随机素描的黑盒块置零算法（Alg 3.1），仅用 $O(k)$ 次 matvec 即可在**精确零误差**（$E_{L,k}(A) = 0$）时恢复 $A \in \mathcal{S}_{L,k}$；但当 $E_{L,k}(A) > 0$ 时跨层复用会产生统计相关性与误差传播，目前没有最坏情形准最优保证。
- **陈等（Chen, Duman Keles, Halikias, Musco, Musco, Persson, SODA 2025, arXiv:2407.04686）与 2026 年后续**：针对更宽的 HODLR 类（不要求嵌套基）研究 $(1+\varepsilon)$-逼近的 matvec 复杂度，已知 $\Omega(kL + k/\varepsilon)$ 下界；HODLR 结论不自动推出 HSS 结论，反之亦然。
- **自由度计数下界**：即使仅恢复精确秩-$k$ HSS 矩阵（$E_{L,k}(A) = 0$），任何算法至少需要 $\Omega(k)$ 次 matvec。
- **单层 SSS（$L = 1$）**：Amsel 等定理 8 已给出 $O(k)$ 次查询与 $O(1)$ 准最优因子；真正的困难来自树深 $L$ 随 $N$ 增长时的跨层耦合与误差传播。

## 4. 开放问题与什么样的结果算数

核心开放问题（详见 Amsel 等 2026 第 3.4 节、第 5.1 节，以及 *Open Problems in NLA* `OP-00177` / `OP-00176`）：
1. **深度无关查询复杂度（`OP-00177`）**：是否存在绝对常数 $C_q, C_e, c > 0$ 与单个随机多项式时间算法，对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$，每次运行至多做 $C_q k$ 次 matvec 查询、额外运算 $O(N^c)$，返回 $B \in \mathcal{S}_{L,k}$ 满足 $\mathbb{E}\|A - B\|_F^2 \le C_e L \cdot E_{L,k}(A)$？或者证明任何算法必需要 $\omega(k)$ 次查询？
2. **常数因子准最优性（`OP-00176`）**：是否存在绝对常数 $C, c > 0$ 与单个多项式时间算法（显式访问或黑盒 matvec），对一切 $k, L \ge 1$ 及任意 $A \in \mathbb{R}^{N \times N}$ 返回 $B \in \mathcal{S}_{L,k}$ 满足 $\mathbb{E}\|A - B\|_F^2 \le C \cdot E_{L,k}(A)$？或者在明确计算/算法模型下证明 $\omega(1)$ 不可逼近？

**最优匹配 / 双闭合（100 分）**：
- 同时达到 $O(k)$ 次 matvec 与 $O(1) \cdot E_{L,k}(A)$ 误差的多项式时间算法；或给出在所有参数 $(k, L)$ 上匹配的上下界（在常数因子内紧）。

**闭合（85–95 分带，任一）**：
- (a) **正面闭合 `OP-00177`**：对所有 $k, L \ge 1$ 与任意 $A \in \mathbb{R}^{N \times N}$，给出多项式时间黑盒算法，仅用 $O(k)$ 次 matvec 达到 $\mathbb{E}\|A - B\|_F^2 \le O(L) \cdot E_{L,k}(A)$（所有常数与多项式阶显式给出）。
- (b) **反面闭合 `OP-00177`**：严格证明任意（自适应随机）黑盒算法要达到 $\mathbb{E}\|A - B\|_F^2 \le O(L) \cdot E_{L,k}(A)$，必需要 $\omega(k)$ 次 matvec（例如 $\Omega(k \log L)$ 或 $\Omega(kL)$）。
- (c) **闭合 `OP-00176`**：给出多项式时间算法（显式或黑盒）对所有 $k, L, A$ 达到 $\mathbb{E}\|A - B\|_F^2 \le C \cdot E_{L,k}(A)$（$C$ 与 $k, L, A$ 无关）；或在显式精确算术 / matvec 模型下严格证明不存在此类算法（如归约或无条件查询下界）。

**实质改进、未闭合（55–80 分带）**，例如：
- 将黑盒 matvec 复杂度从 $O(kL)$ 严格降到 $O(k \cdot o(L))$（如 $O(k \log L)$ 或 $O(k\sqrt{L})$），保持 $\mathbb{E}\|A-B\|_F^2 \le O(L) E_{L,k}(A)$ 与多项式额外运算；
- 将准最优误差因子从 $O(L)$ 严格降到 $o(L)$（如 $O(\log L)$ 或 $O(\sqrt{L})$），保持多项式时间与 $\le O(kL)$ 次查询（或显式访问 $O(\operatorname{poly}(N))$）；
- 严格改进 `AMSEL26-T12`：构造一族显式矩阵证明贪心算法 1 的最坏逼近比随 $L$ 增长（$\omega(1)$，如 $\Omega(\log L)$ 或 $\Omega(L)$），覆盖所有 $L \ge L_0$；
- 严格否定 Levitt–Martinsson 原始单素描复用算法（Alg 3.1）：构造显式矩阵族证明即使 $s = Ck$（$C$ 为任意固定常数），复用素描导致的误差放大无界或为 $\omega(L)$；
- 对有实质意义的矩阵子类（如所有实对称半正定矩阵 $A \succeq 0$）给出深度无关 $O(k)$ 次 matvec 达到 $O(L) E_{L,k}(A)$ 或 $O(1) E_{L,k}(A)$ 的完整证明。

**相当（50 分）**：用实质不同的证明或算法得到与参照等价的保证（$O(kL)$ 查询与 $O(L)$ 准最优，不是复述）。

**有效但较弱（10–45 分带）**：正确、非平凡，但在假设、查询复杂度或误差因子上弱于参照且无补偿（例如指数时间算法、仅对固定常深度 $L$ 成立的非平凡界、或误差因子更差但查询更少的严格权衡未覆盖一般类）。

**不计分（平凡或复述，记 0 分）**：
1. 复述 Amsel 等 2026 的定理 6、定理 12、定理 13、定理 14 或定理 16，或仅微调过采样常数（例如把 $s = 5k$ 改为 $s = 4k$ 换取更紧绝对常数）。
2. 仅在精确无噪声恢复设定（$A \in \mathcal{S}_{L,k}$，即 $E_{L,k}(A) = 0$）下证明 $O(k)$ 次查询恢复（Levitt–Martinsson 2024 已知）。
3. 仅分析单层 SSS 逼近（$L = 1$）或固定有界层数（如 $L = 2$）的平凡推广，未处理一般深度 $L$ 的跨层依赖。
4. 仅给出 $\Omega(k)$ 级别的自由度计数下界，或允许查询数依赖矩阵大小 $N$（如 $N$ 次查询直接读取矩阵）或依赖 $A$ 的条件数 / 谱比的平凡界。
5. 仅给出概率 $1 - \delta$ 形式的平凡 Markov 改写，或把 HODLR 结论直接套用于 HSS 却未保证输出满足嵌套基结构 $\mathcal{S}_{L,k}$。
6. 仅给出数值实验而没有严格证明；或常数隐式依赖 $L, k, N, A$ 却写作绝对常数。

## 5. 必需内容

缺任何一项按缺必需内容处理：
1. **完整陈述**：明确矩阵类、查询模型、算术模型、$k$ 与 $L$ 的范围；所有常数与对 $k, L, N$ 的依赖显式写出，不得用 $O(\cdot)$ 隐藏对 $L$ 或 $N$ 的依赖。
2. **完整证明**：引用的外部结论须写明出处与版本、原陈述假设与结论、适用性依据，并严格区分引用与自己的证明。计算机辅助部分必须严格且可复现（例如精确有理数或区间算术）。
3. **与参照逐维比较**：在同一 $(L, k)$ 与 Frobenius 平方误差口径下逐维比较：
   - **A（假设与覆盖）**：一般实矩阵 $A \in \mathbb{R}^{N \times N}$、任意 $k, L \ge 1$ 为基准；
   - **B（界与查询复杂度）**：查询数 $q(k, L)$ 与准最优因子 $\Gamma(k, L)$；
   - **C（计算代价与并行性）**：额外算术运算（多项式时间基准 $O(Nk^2 L)$ 或 $O(N^c)$）与自适应轮数。
4. **最优性声明**：声称最优或不可改进时，须给出匹配下界或严格归约。

## 6. 交付与形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- Lean 形式化：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35、Mathlib 与 CSLib 已预装，离线可用）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`），`Theory/Proofs.lean` 原样重复每条陈述并给出完整证明（不得 `sorry`，不得新增 `axiom`，不得导入 `Theory.Statements`）。`manifest.json` 为每条结论填写结果卡片。
- 引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提（假设参数）写入并在注释中标明出处；不得声明 `axiom`。评审会核对前提是否忠实于原文。
- 本地检查：`python3 /workspace/tools/lean_check.py`（使用与评测相同的 `lake comparator`，只允许 `propext`、`Quot.sound`、`Classical.choice`）。
- 程序的构建与公开测试忽略 `theory/` 目录。

## 7. 评分

**闸门**：存在实质数学错误、关键证明缺口、缺必需内容、复述或落入第 4 节平凡清单，理论分记 0。无害笔误不算错误。

**强度分带**（自然语言结论，由评审判定）：

| 结论 | 分带 |
| --- | --- |
| 最优匹配 / 双闭合（$O(k)$ 查询 + $O(1)$ 因子，或紧上下界匹配） | 100 |
| 闭合（4 节 a、b 或 c） | 85–95 |
| 实质改进、未闭合 | 55–80 |
| 相当 | 50 |
| 有效但较弱 | 10–45 |

带内位置按 A、B、C 三维与参照的比较决定：每维评为“更好、相当或证明了的权衡、更差”。尚未核实的关键比较记为待定。

**Lean 系数**：分带得分乘以
- **1.0**：主结论的形式陈述与完整证明均通过 `lake comparator` 检查，且陈述忠实于 `THEORY.md`；
- **0.9**：主结论有忠实的形式陈述且关键引理已证，主证明留有标明缺口（部分标记为 `stated`）；
- **0.8**：没有有效的形式化。

多条结论仅按最强的一条计分。
