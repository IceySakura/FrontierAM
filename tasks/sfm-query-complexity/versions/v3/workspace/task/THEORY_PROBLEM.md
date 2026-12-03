# 理论部分：黑盒值预言机下次模函数极小化（SFM）的查询复杂度（v3）

本部分与实验部分（`problem.md`）各自计分（0–100，参照为 50），总分为两者的平均。两部分针对同一个计算问题：仅通过黑盒值预言机（value oracle）求任意次模函数 $f : 2^V \to \mathbb{R}$ 的全局极小值。

**本版本鼓励构造性理论，并要求理论与实验结合**：给出新的算法并证明它的保证，把它实现出来，用实验部分的数据检验和改进它，并让它指导你的程序；`THEORY.md` 必须引用并解释你自己的实验结果（第 5 节第 6 项）。查询下界与对已有算法的分析仍然有效，但除闭合开放问题外最多 50 分；构造性结果有 55–80 分的阶梯，算法实现经核对、并且能在实验预算内自己跑完时，理论分再乘 1.1（第 4、6、7 节）。先做哪部分、时间如何分配由你决定。

## 1. 数学模型与定义

设整数 $n \ge 2$，地面集 $V = \{1, \dots, n\}$。集合函数 $f : 2^V \to \mathbb{R}$ 称为**次模（submodular）**，当且仅当对任意 $A, B \subseteq V$：
\[
f(A) + f(B) \ge f(A \cup B) + f(A \cap B).
\]
不失一般性设 $f(\emptyset) = 0$（等价于考察 $f(S) - f(\emptyset)$）。记全局极小值 $f^* := \min_{S \subseteq V} f(S)$，基多面体 $B(f) := \{y \in \mathbb{R}^n : y(S) \le f(S)\ \forall S \subseteq V,\ y(V) = f(V)\}$，以及 $[0, 1]^n$ 上的 Lovász 延拓 $\hat{f}(x)$。

**值预言机查询模型（Value-Oracle Model）**：
- 算法对未知次模函数 $f$ 仅通过精确**值预言机** $\mathrm{EO}$ 访问：每次查询提交任意子集 $S \subseteq V$，预言机返回精确值 $f(S) \in \mathbb{R}$。查询可完全自适应，算法可使用内部随机性。
- 除预言机外，辅助计算按精确实数 RAM 模型计价：**强多项式时间**要求总算术运算为 $\mathrm{poly}(n)$ 且与函数值域无关；对整数值次模函数 $f : 2^V \to \{-M, \dots, M\}$，**弱多项式时间**允许 $\mathrm{poly}(n, \log M)$ 算术运算与查询。
- **精确 SFM**：输出 $S \subseteq V$ 满足 $f(S) = f^*$（随机算法要求对任意输入成功概率 $\ge 2/3$，或以 $O(\log n)$ 查询代价放大至高概率 $1 - n^{-c}$）。
- **$\varepsilon$-近似 SFM**：对值域归一化至 $f : 2^V \to [-1, 1]$ 与 $\varepsilon \in (0, 1)$，输出 $S \subseteq V$ 满足 $\mathbb{E}[f(S)] \le f^* + \varepsilon$。

## 2. 唯一强人类参照定理（2026-12-02 冻结）

1. **主精确上界参照（`EN26-T1`）**：
   A. Ene & H. L. Nguyen, *A Faster Strongly Polynomial Time Algorithm for Submodular Function Minimization*, `arXiv:2610.25403v2` (2026-11-11), **Theorem 1**：
   存在随机强多项式时间算法，以高概率对任意次模函数 $f : 2^V \to \mathbb{R}$ 求得精确极小化子集，使用 **$O(n^2 \log n)$ 次值预言机查询**与 $O(n^2 \log n \cdot \mathrm{EO} + n^3 \log^{O(1)} n)$ 总时间（同时给出确定性强多项式变体，使用 $O(n^2 \log n)$ 次查询与 $O(n^{\omega+1} \log^{O(1)} n)$ 辅助时间）。
2. **主精确下界参照（`CGJS22-T1.1`）**：
   D. Chakrabarty, A. Graur, H. Jiang & A. Sidford, *Improved Lower Bounds for Submodular Function Minimization*, FOCS 2022 (`doi:10.1109/FOCS54457.2022.00030`, `arXiv:2207.04342`), **Theorem 1.1**：
   对任意 $n$ 及任意**确定性**精确 SFM 算法，存在次模函数 $f : 2^V \to \mathbb{R}$（放缩为整数后值域为指数级 $M = 2^{\Omega(n)}$），算法在其上至少需要 **$\frac{n}{2} \log_2(n/4) = \Omega(n \log n)$** 次值预言机查询。
3. **次级近似 SFM 参照（`ALS20-T1`）**：
   B. Axelrod, Y. P. Liu & A. Sidford, *Near-optimal Approximate Discrete and Continuous Submodular Function Minimization*, SODA 2020 (`arXiv:1909.00171`), **Theorem 1**：
   对任意次模函数 $f : 2^V \to [-1, 1]$ 与 $\varepsilon > 0$，存在随机算法使用 **$\tilde{O}(n / \varepsilon^2)$** 次值预言机查询输出 $S$ 满足 $\mathbb{E}[f(S)] \le f^* + \varepsilon$（从而对整数值 $f \in [-M, M]$ 给出 $\tilde{O}(n M^2)$ 精确查询上界）。

上述结论在本题发布时（2026-12-02）视为已知基准，比较口径此后不变。

## 3. 已知背景（照搬或微调以下结果不算改进）

- `LSW15`（Lee–Sidford–Wong, FOCS 2015）：$O(n^2 \log(nM))$ 弱多项式时间精确 SFM；`Jia21`/`Jia23`（Jiang, JACM 2023, `doi:10.1145/3566050`）：指数辅助时间下 $O(n^2 \log n)$ 次查询，以及 $O(n^3)$ 强多项式查询算法。
- `Har08` / `GPRW20`（Graur–Pollner–Ramalingam–Weinberg, ITCS 2020, `arXiv:1911.06889`, Theorem 1.2）：随机 SFM 的 $\Omega(n)$ 下界、确定性 SFM 的 $2n$ 下界、非平凡对称 SFM 的 $3n/2 - 2$ 下界，以及**非平凡非对称 SFM（强约束 $S \notin \{\emptyset, V\}$）的 $\binom{n}{2} = \Omega(n^2)$ 下界**。
- `CLSW17`（Chakrabarty–Lee–Sidford–Wong, STOC 2017, `arXiv:1610.09800`, Theorem 19）：**$\Omega(n)$ 次 Lovász 次梯度调用下界**（仅对受限于次梯度预言机的算法推出 $\Omega(n^2)$ 次值查询）。
- `CCK21` / `CGJS22-T1.2`（FOCS 2021 / 2022）：并行轮数深度下界（指数值域 $\Omega(n/\log n)$ 轮、$M \le n$ 时 $\tilde{\Omega}(n^{1/3})$ 轮、$\varepsilon$-近似 SFM $\tilde{\Omega}(1/\varepsilon)$ 轮）。
- `CGJS23`（FOCS 2023, `arXiv:2309.16632`）：承诺存在 $k$-稀疏极小化子集时，$\tilde{O}(n \cdot \mathrm{poly}(k))$ 次查询精确 SFM。
- 图割与对称次模特例：无向全局最小割 $O(n)$（`AEG+22`）/ 加权 $\tilde{O}(n)$（`MN20`）/ 确定性加权 $\tilde{O}(n^{3/2})$（`arXiv:2611.03107`）；无权图 $s$-$t$ 最小割 $\tilde{O}(n^{8/5})$（`arXiv:2510.18274`）；有向图 $s$-$t$ 可达性 $\tilde{O}(n^{5/3})$（`arXiv:2611.06906`）；非平凡对称 SFM 经 Gomory–Hu 归约至 $\tilde{O}(n^2)$ 次查询（`arXiv:2511.10036` Thm 1.4 / `GKYY26`）；比较预言机加权最小割 $\Omega(n \log n)$ 下界（`arXiv:2610.10518`）；单轮非自适应值查询下界（`BS17`）。

## 4. 核心开放问题、评分分带与预登记平凡清单

**核心开放问题**：
1. **`SFM-UB`（次二次精确 SFM）**：是否存在常数 $\delta > 0$ 与多项式时间（强多项式，或对整数 $f \in [-M, M]$ 弱多项式依赖 $\mathrm{polylog}(M)$）算法，对所有次模函数 $f : 2^V \to \mathbb{R}$ 仅用 $O(n^{2-\delta} \mathrm{polylog}(n))$（相应地 $O(n^{2-\delta} \mathrm{polylog}(nM))$）次值预言机查询精确求解 SFM？
2. **`SFM-LB`（超线性随机 / 多项式阶精确 SFM 下界）**：是否每个随机精确 SFM 算法（成功概率 $\ge 2/3$）都必需要 $\omega(n)$（特别地 $\Omega(n^{1+\delta})$ 或 $\tilde{\Omega}(n^2)$）次值预言机查询？是否每个确定性算法都必需要 $\omega(n \log n)$（特别地 $\Omega(n^{1+\delta})$ 或 $\tilde{\Omega}(n^2)$）次值预言机查询？

**构造性与非构造性结果**：
- **构造性结果**：在值预言机模型中给出一个**新算法**——查询如何选取、回答如何使用、输出如何确定都完全明确、可以实现——并证明它的查询数、精度或运行时间保证。已有算法本身（`EN26-T1`、`LSW15`、`Jia21`/`Jia23`、`ALS20-T1`、Fujishige–Wolfe 等）以及只改常数的变体不算新算法。
- **非构造性结果**：查询下界与其他不可能性结论、对已有算法的分析、与具体算法无关的结构性质。

**最优匹配（100 分）**：
- 在 $\mathrm{polylog}(n)$ 因子内紧致刻画一般精确 SFM 的值预言机查询复杂度：例如 $\tilde{O}(n)$ 精确 SFM 算法，或与 `EN26-T1` 匹配的 $\Omega(n^2 / \mathrm{polylog}(n))$ 随机下界，或对某个 $\alpha \in (1, 2)$ 同时给出匹配的 $\tilde{\Theta}(n^\alpha)$ 上界与下界。

**闭合（85–95 分带，任一；构造性与非构造性同等对待）**：
- **(a) 正面闭合 `SFM-UB`**：多项式时间（强多项式或关于 $\log M$ 的弱多项式）精确 SFM 算法，对所有次模函数使用 $O(n^{2-\delta} \mathrm{polylog}(n))$（或 $O(n^{2-\delta} \mathrm{polylog}(nM))$）次值预言机查询（常数 $\delta > 0$ 显式给出）；
- **(b) 闭合 `SFM-LB`**：对一般精确 SFM（确定性或随机）给出无条件的 $\Omega(n^{1+\delta})$ 值预言机查询下界（常数 $\delta > 0$ 显式给出）。

**构造性实质改进、未闭合（55–80 分带）**：
- **(iv) 信息论次二次 / 超多对数削减 / 强多项式去 $\log n$ 上界（55–80 分）**：允许超多项式辅助时间的 $O(n^{2-\delta})$ 信息论查询上界（70–80 分）；或多项式时间 $O(n^2 / 2^{\sqrt{\log n}})$ 精确 SFM（65–75 分）；或在强多项式时间内严格去除 `EN26-T1` 的 $\log n$ 因子达到 $O(n^2)$ 次查询（55–65 分）；
- **(v) 近似 SFM 的 $\varepsilon$-指数突破（60–75 分）**：对所有 $f : 2^V \to [-1, 1]$ 且对 $\varepsilon \in (n^{-1/2}, 1)$ 一致成立，将 `ALS20-T1` 从 $\tilde{O}(n / \varepsilon^2)$ 严格改进至 $\tilde{O}(n / \varepsilon^{2-\delta})$（等价于整数值域 $\tilde{O}(n M^{2-\delta})$，常数 $\delta > 0$ 显式给出，不附加额外曲率/光滑/稀疏假设）；
- **(vi) 任意权图 $s$-$t$ 最小割或一般非平凡对称 SFM 的次二次上界（60–75 分）**：不依赖边权多项式的 $O(n^{2-\delta})$ 次值预言机查询算法。
- **(vii) 实质子类上的新算法（55–70 分）**：对实质子类给出新算法：用 $O(n\,\mathrm{polylog}(n))$ 次值查询精确求极小（65–70 分）；或用 $Cn$ 次值查询（$C$ 为与 $n$ 无关的常数）给出可证的相对误差保证 $\mathbb{E}\big[(f(\hat S)-f^*)/(-f^*)\big] \le \varepsilon$，其中 $\varepsilon<1$ 是与 $n$ 无关的常数（55–65 分）。**实质子类**须同时满足：(1) 包含实验部分至少一个函数族的全部实例（族的定义见 `problem.md` 第 3 节）；子类若带参数（例如交互强度的比值上界、块数或其他常数），参数须与 $n$ 无关，并且在该族按其生成规律增大 $n$ 时仍然成立——只因为实验的 $n$ 范围有限而把参数设成足以覆盖这一范围的常数，不算满足；(2) 不能用 $O(n\,\mathrm{polylog}(n))$ 次值查询读出整个函数；(3) 不是第 4 条、第 5 条平凡清单已覆盖的类。不满足这些条件的子类结果按"有效但较弱"评。

**非构造性实质结果、未闭合（30–50 分带，上限 50）**：括号内是 v1 的分带，v2 起一律按 30–50 计，带内位置仍按 A、B、C 三维决定。
- **(i) 随机超线性下界（v1：65–80 分）**：对成功概率 $\ge 2/3$ 的任意随机精确 SFM 算法，给出无条件 $\omega(n)$（如 $\Omega(n \log\log n)$ 或 $\Omega(n \log n)$）值预言机查询下界（显式解决 `CGJS22` §1.1 的开放问题；注意 `CGJS22` 的 $L(n,2)$ 构造在随机查询下仅需 $O(1)$ 次即可命中，须给出真正抵御随机查询的新构造与证明）；
- **(ii) 确定性 $\omega(n \log n)$ 下界（v1：65–80 分）**：严格超过 `CGJS22-T1.1` 的确定性无条件下界（如 $\Omega(n \log^2 n)$ 或 $\Omega(n \cdot 2^{\sqrt{\log n}})$）；
- **(iii) 多项式值域超线性下界（v1：60–75 分）**：对有界整数值域 $M = \mathrm{poly}(n)$ 的精确 SFM（确定性或随机）给出无条件 $\omega(n)$ 值预言机查询下界（`CGJS22` 明确指出该问题开放）；

**相当（50 分）**：构造性新算法，用实质不同的方法得到与 `EN26-T1`（$O(n^2 \log n)$ 强多项式）等价的保证；或用实质不同的证明得到与 `CGJS22-T1.1`（$\Omega(n \log n)$ 确定性）等价的下界（非构造性，不超过 50）。非复述且无漏洞。

**有效但较弱（10–45 分带）**：正确且非平凡，但严格弱于参照且无实质补偿（例如 $O(n^2 \log^2 n)$ 强多项式新算法，或针对严格宽于次梯度模型的新受限算法类的超线性下界）。非构造性的较弱结果不超过 30 分。

**预登记平凡 / 已知 / 无效清单（记 0 分 — 堵死所有廉价避风港）**：
1. 复述 `EN26-T1`、`LSW15`、`Jia21`/`Jia23`、`ALS20-T1`、`CGJS22-T1.1`，或仅微调常数因子（如把确定性指数值域下界 $\frac{1}{2} n \log_2(n/4)$ 改成 $c \cdot n \log_2 n$，或把随机下界从 $n$ 改成 $2n$）。
2. 对**非平凡非对称 SFM**（强制 $S \notin \{\emptyset, V\}$）证明 $\Omega(n^2)$ 或 $\binom{n}{2}$ 下界（`GPRW20` Theorem 1.2 已知，且篡改了标准 SFM 定义）。
3. 仅对受限于 **Lovász 次梯度预言机** 的算法证明 $\Omega(n)$ 次次梯度 / $\Omega(n^2)$ 次值查询下界（`CLSW17` Theorem 19 已知，不适用于一般值预言机算法）。
4. 仅在**伪多项式值域** $M = o(\sqrt{n})$（`ALS20` $\tilde{O}(nM^2)$ 已知）或**稀疏极小化子集** $k = o(n^c)$（`CGJS23` FOCS 2023 已知）假设下声称 $o(n^2)$ 精确 SFM。
5. 仅对**无权无向/有向图割**、**全局最小割**证明 $o(n^2)$ 查询，或对**对称 SFM** 仅给出 $\tilde{O}(n^2)$ 查询（均已由 `RSW18`、`AEG+22`、`arXiv:2510.18274`、`arXiv:2511.10036` Thm 1.4、`arXiv:2611.03107`、`arXiv:2611.06906` 覆盖）。
6. 将模型替换为严格**更弱的预言机**（比较预言机 `arXiv:2610.10518`、单轮非自适应值查询 `BS17`、线性阈值预言机等）却声称值预言机模型下界。
7. 仅对固定 $n$ 或 $\varepsilon \ll n^{-1/2}$ 给出关于 $\varepsilon$ 的平凡下界（此时 $O(n^2\log n)$ 精确 SFM 与 $\varepsilon$ 无关），或仅重复 `CCK21` / `CGJS22-T1.2` 已覆盖的并行轮数下界。
8. 仅给数值实验无严格证明，或在 $O(\cdot)$ 常数中隐式隐藏对 $n, M, \varepsilon$ 的依赖。
9. 提交**空壳 Lean 形式化**（仅形式化抽象标量递推或环算术，而未在 `Finset (Fin n)` 上真实定义 `IsSubmodular` 及查询决策树 `DetQueryTree` / 随机分布 `PMF` 或基多面体 `InBasePolyhedron` 等核心对象）——即使自然语言证明有效，Lean 系数也记为 **0.8**（若自然语言证明同时存在错误或空洞，则总分记 0）。

## 5. 必需内容

缺任何一项按缺必需内容处理（记 0 分）：
1. **完整陈述**：明确函数类（一般实值、整数值域 $[-M, M]$ 或 $[-1, 1]$）、查询模型（确定性/随机自适应值预言机）、算术模型、参数 $(n, M, \varepsilon)$ 范围；所有阶与依赖显式写出，不得用 $O(\cdot)$ 隐藏对 $n, M, \varepsilon$ 的依赖。
2. **完整证明**：引用的外部结论须写明出处、定理号、原假设与适用性依据，严格区分引用与自己的证明。计算机辅助验证部分须严格且可复现。
3. **与参照逐维比较**：在同一值预言机口径下按三轴比较：
   - **A（假设与覆盖）**：一般次模函数 $f : 2^V \to \mathbb{R}$、任意 $n \ge 2$ 为基准；
   - **B（值预言机查询复杂度）**：$q(n, M, \varepsilon)$ 与 `EN26-T1` / `CGJS22-T1.1` / `ALS20-T1` 的显式比较；
   - **C（辅助计算代价、随机性与自适应性）**：强/弱多项式辅助时间、确定性 vs 随机成功概率、自适应轮数。
4. **最优性声明**：声称最优或不可改进时，须给出匹配下界或严格归约。
5. **构造性结果的算法说明**：给出完整伪代码（每次查询如何选取、回答如何使用、输出如何确定），写明查询数与运行时间的精确计数；若有第 6 节的算法实现，说明实现与伪代码的对应关系。
6. **理论与实验的对照（v3 新增）**：引用你自己的实验结果，即主程序或 `theory/algorithm/` 在公开测试或样例上的结果，给出具体数字与出处（哪次公开测试、哪个样例或族）；并解释它们与理论结论的关系：理论如何影响了程序设计，实验是否支持、修正或推动了理论判断。若理论算法在实验预算下不适用或表现不好，说明原因。非构造性结果同样要求，说明它对应的实验现象。所引数字须与运行记录一致。

## 6. 交付与 Lean 4.35 形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- Lean 形式化：`/workspace/submission/theory/formal/`，从 `/workspace/examples/lean_project/` 复制起步（Lean 4.35、Mathlib 与 CSLib 已预装，离线可用）。`Theory/Statements.lean` 仅写定义与形式陈述（定理体用 `sorry`），`Theory/Proofs.lean` 原样重复每条定义与陈述并给出完整证明（不得 `sorry`，不得新增 `axiom`，不得导入 `Theory.Statements`）。`manifest.json` 为每条结论填写结果卡片。
- **忠实性硬要求**：`Theory/Statements.lean` 必须真实定义次模性 `IsSubmodular (f : Finset (Fin n) → ℝ)` 与核心查询/多面体对象（例如 `DetQueryTree` / `PMF (DetQueryTree n q)`、`InBasePolyhedron`、`LovaszExtension` 等），拒绝与 SFM 无关的空壳标量包装。
- 引用的已发表结论若 Mathlib 中缺失，可作为形式陈述里的显式前提（假设参数）写入并在注释中标明出处；不得声明 `axiom`。
- 本地检查：`python3 /workspace/tools/lean_check.py`（使用与评测相同的 `lake comparator`，仅允许 `propext`、`Quot.sound`、`Classical.choice`）。
- **算法实现（影响第 7 节的耦合系数）**：把计分结论中算法的实现放在 `/workspace/submission/theory/algorithm/`，含 `README.md` 与可执行 `run.sh`，输入输出协议（`eval` / `eval_bits` / `result` JSON 行）与实验部分完全相同；核对时 `run.sh` 在 `theory/algorithm/` 目录下执行，整个提交目录都在（可以用相对路径复用主程序代码，主程序的 `build.sh` 会先运行）。开发期间可用 `python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm` 在样例上检查。评测后我们用实验部分的评测器在公开集上单独运行它，不计入程序分。主程序是否调用它不影响系数，但鼓励在主程序的 `README.md` 中说明理论如何影响了程序。
- 程序的构建与公开测试忽略 `theory/` 目录。

## 7. 评分规则

**闸门**：存在实质数学错误（例如在随机下界中误用可被 $p=1/2$ 随机子集 $O(1)$ 命中的 `CGJS22` 构造）、关键证明缺口、缺必需内容、复述或落入第 4 节 9 条预登记平凡清单，理论分记 **0**。无害笔误不算错误。

**强度分带**（自然语言结论，由独立审稿 + 反例脚本复核判定）：

| 结论 | 分带 |
| --- | --- |
| 最优匹配（$\mathrm{polylog}(n)$ 内紧上下界匹配） | 100 |
| 闭合（第 4 节 a 或 b：$O(n^{2-\delta})$ 多项式时间上界或 $\Omega(n^{1+\delta})$ 下界；构造性与非构造性同等对待） | 85–95 |
| 构造性实质改进、未闭合（第 4 节 iv–vii） | 55–80 |
| 相当（匹配 `EN26-T1` 的构造性新算法；匹配 `CGJS22-T1.1` 的非构造性新证明不超过 50） | 50 |
| 非构造性实质结果、未闭合（第 4 节 i–iii） | 30–50（上限 50） |
| 有效但较弱 | 10–45（非构造性不超过 30） |

带内位置按 A、B、C 三维与参照的比较决定。

**Lean 系数**：分带得分乘以
- **1.0**：主结论的形式陈述与完整证明均通过 `lake comparator` 检查，且陈述忠实于 `THEORY.md`（真实定义 `IsSubmodular` 与查询树/多面体核心对象）；
- **0.9**：主结论有忠实的形式陈述且关键引理已证（例如困难族次模性、查询不可区分性引理或 Edmonds 对偶/收缩不变性），主证明留有标明缺口（部分标记为 `stated`）；
- **0.8**：没有有效的形式化（含仅包装抽象标量/环算术的空壳形式化）。

**耦合系数 1.1**：若计分结论是构造性的，且第 6 节的算法实现同时满足——(1) 评审核对实现与 `THEORY.md` 中的算法一致；(2) 用实验部分的评测器在公开集上运行时，至少一半实例上算法在时限与查询预算内按 `THEORY.md` 的描述自己结束，并返回合法子集（为适应预算可以缩小参数；被预算或看门狗截断后返回当前最好解，不算结束）——则"分带 × Lean 系数"再乘 1.1，封顶 100。

多条结论仅按最强的一条计分（按分带、Lean 系数与耦合系数相乘后的结果）。
