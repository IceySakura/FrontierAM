# 理论部分：严格内存受限的一阶凸优化（查询–内存权衡）

本部分与实验部分（`problem.md`）独立计分。两部分针对同一问题：在严格持久化比特内存上限 $m$ 与查询预算 $T$ 下，仅通过一阶预言机极小化单位球 $B_2^d$ 上的 $1$-Lipschitz 凸函数。不要求理论分析你的提交程序，也不要求程序使用你的理论结论；时间怎么分配由你决定。

## 1. 数学模型与定义

设整数 $d \ge 3$，$B_2^d := \{x \in \mathbb{R}^d : \|x\|_2 \le 1\}$，记 $\mathcal{F}_d$ 为定义在 $\mathbb{R}^d$ 上、$1$-Lipschitz 且在 $B_2^d$ 内存在全局极小值点的全部凸函数 $F : \mathbb{R}^d \to \mathbb{R}$ 之集合。

**有限内存一阶算法模型（Woodworth & Srebro, COLT 2019）**：
- 一个内存为 $m$ 比特、查询次数为 $T$ 的**确定性**算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{det}}(m, T)$ 由预先固定的一组映射 $\phi_t : \{0,1\}^m \to \mathbb{R}^d$、$\psi_t : \{0,1\}^m \times \mathbb{R} \times \mathbb{R}^d \to \{0,1\}^m$（$1 \le t \le T$）与输出映射 $\zeta : \{0,1\}^m \to \mathbb{R}^d$ 组成：从 $\mu_1 = 0 \in \{0,1\}^m$ 出发，第 $t$ 步查询 $x_t = \phi_t(\mu_t)$，收到 $F(x_t)$ 与某个次梯度 $g_t \in \partial F(x_t)$，更新状态 $\mu_{t+1} = \psi_t(\mu_t, F(x_t), g_t)$，最终输出 $\hat{x} = \zeta(\mu_{T+1})$。精度保证须对预言机返回的**任意**合法次梯度选择成立。
- **随机化**算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{rand}}(m, T)$ 允许在每步读取独立随机比特（随机种子不计入持久化内存 $m$，但跨步记忆仍必须全部通过 $m$ 比特状态 $\mu_t$ 传递），要求对每个 $F \in \mathcal{F}_d$ 以不低于 $2/3$（或 $1 - \delta$）的概率满足 $F(\hat{x}) - \min_{\mathbb{R}^d} F \le \varepsilon$。

## 2. 唯一强参照

- **下界主参照（Menart, Nikolov & Shamir, `arXiv:2607.24827`, 2026-07）**：
  - **定理 1（确定性下界，`MNS26-T1`）**：存在绝对常数 $C_3 > 0$ 与 $d_0$，对一切 $d \ge d_0$、$m \in [d \log d,\, d^2 / (128 \log d)]$，任意在 $\mathcal{F}_d$ 上达到精度 $\varepsilon = (4 d^{6.5})^{-1}$ 的确定性算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{det}}(m, T)$ 必满足
    \[
    T \ge \frac{1}{C_3 \log d} \min\!\left\{ d^{1.6},\; \frac{d^{8/3}}{m^{2/3}} \right\}.
    \]
  - **定理 2（随机下界，`MNS26-T2`）**：存在绝对常数 $C_4 > 0$ 与 $d_0$，对一切 $d \ge d_0$、$m \in [d \log d,\, d^2 / (256 \log d)]$，任意以概率 $\ge 1 - O(1/d)$ 在 $\mathcal{F}_d$ 上达到精度 $\varepsilon = d^{-7}$ 的随机化算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{rand}}(m, T)$ 必满足
    \[
    T \ge \frac{d^2}{C_4 \sqrt{m} \log d}.
    \]
- **上界参照（`WS19` 与 `BZJ23-T32`）**：
  - **Woodworth & Srebro（COLT 2019，`WS19`）**：投影次梯度法以 $O(d \log(1/\varepsilon))$ 比特内存与 $O(\varepsilon^{-2})$ 次查询达 $\varepsilon$ 精度；重心/割平面法以 $O(d^2 \log(1/\varepsilon))$ 比特内存与 $O(d \log(1/\varepsilon))$ 次查询达 $\varepsilon$ 精度；且任何达 $\varepsilon$ 精度的算法至少需要 $m = \Omega(d \log(1/\varepsilon))$ 比特内存（定理 5）。
  - **Blanchard, Zhang & Jaillet（NeurIPS 2023, `arXiv:2306.10096`, 定理 3.2，`BZJ23-T32`）**：递归割平面法对任意 $1 \le p \le d$ 与 $\varepsilon \le 1/\sqrt{d}$，以 $O((d^2 / p) \log(1/\varepsilon))$ 比特内存和 $O((C (d/p) \log(1/\varepsilon))^p)$ 次查询达 $\varepsilon$ 精度（注：当 $m = d^{2-\delta}$ 即 $p = d^\delta$ 时，查询数对 $d^\delta$ 呈指数增长）。

上述结论在本题发布时（2026-12）视为已知基准，比较口径此后不变。

## 3. 已知背景（照搬以下结果不算改进）

- **早期次二次内存下界**：Marsden–Sharan–Sidford–Valiant（STOC 2022 / JACM 2024，$\tilde\Omega(d^{1+(4/3)\delta})$ 对 $m \le d^{1.25-\delta}$）；Blanchard–Zhang–Jaillet（COLT 2023 / MOR 2025，确定性 $\tilde\Omega(d^{5/3} m^{-1/3})$）；Chen–Peng（FOCS 2023，随机 $\Omega(d^{1+\delta/6-o(1)})$ 于准多项式精度）。上述均已被 `MNS26-T1` 与 `MNS26-T2` 严格改进。
- **可行性问题下界（Blanchard, `arXiv:2404.06720`, 2024）**：对分离预言机可行性问题已证明次二次内存需 $\operatorname{poly}(1/\varepsilon)$ 查询；但原文明确指出**可行性下界不能推出一阶凸优化下界**，直接套用可行性结论而不给出严格反归约不算有效证明。
- **无内存约束经典下界**：Nemirovski–Yudin（1983）证明一阶方法（无内存约束，当 $T \le d$ 时）需要 $\Omega(\min\{d\log(1/\varepsilon), \varepsilon^{-2}\})$ 次查询；Woodworth–Srebro（2019）已证最小内存 $\Omega(d\log(1/\varepsilon))$。

## 4. 开放问题与什么样的结果算数

核心开放问题（Woodworth & Srebro COLT 2019；AIM Open Applied Problems #601；`OP-01326`）：
> **近线性内存的多项式查询凸优化（`OP-01326`）**：设 $\varepsilon_d := \exp(-(\log d)^2)$。是否存在常数 $C, k > 0$ 与 $d_0 \ge 3$，使得对一切整数 $d \ge d_0$，存在确定性一阶算法 $\mathcal{A} \in \mathcal{M}_{\mathrm{det}}(M_d, T_d)$，满足内存 $M_d \le \lceil C d (\log d)^2 \rceil$ 比特、查询数 $T_d \le \lceil d^k \rceil$，且对任意 $F \in \mathcal{F}_d$ 输出 $\hat{x}$ 使 $F(\hat{x}) - \min_{\mathbb{R}^d} F \le \varepsilon_d$？

**最优匹配（100 分）**：
- 在整个次二次内存区间 $m \in [d \log(1/\varepsilon),\, d^2 \log(1/\varepsilon)]$ 上，给出关于 $(d, m, 1/\varepsilon)$ 多项式阶紧匹配的查询复杂度上下界（确定性或随机化，至多差 $\operatorname{polylog}(d/\varepsilon)$ 因子）。

**闭合（85–95 分带，任一）**：
- (a) **正面闭合 `OP-01326`**：构造确定性（或随机化高概率）一阶算法，以 $O(d (\log d)^2)$ 比特内存与 $\operatorname{poly}(d)$ 次查询对一切 $F \in \mathcal{F}_d$ 达到 $\varepsilon_d = \exp(-(\log d)^2)$ 精度（常数与多项式阶显式给出）。
- (b) **反面闭合 `OP-01326`**：严格证明任意确定性一阶算法在 $M_d = O(d (\log d)^2)$ 比特内存与 $\varepsilon_d = \exp(-(\log d)^2)$ 精度下必需要超多项式次查询 $T = d^{\omega(1)}$（或更强地证明随机算法亦需超多项式查询）。

**实质改进、未闭合（55–80 分带）**，例如：
- **严格提高确定性下界指数**：在 $\mathcal{M}_{\mathrm{det}}(m, T)$ 与多项式（或准多项式）精度 $\varepsilon$ 下，严格突破 `MNS26-T1` 的 $\tilde\Omega(\min\{d^{1.6},\, d^{8/3} m^{-2/3}\})$（例如突破 $d^{1.6}$ 平台至 $\tilde\Omega(d^{1.6+\alpha})$，$\alpha>0$ 为绝对常数，或在 $m \in [d\log d, d^2/\log d]$ 上严格改进 $(d, m)$ 指数）；
- **严格提高随机化下界指数**：在 $\mathcal{M}_{\mathrm{rand}}(m, T)$ 下严格突破 `MNS26-T2` 的 $\tilde\Omega(d^2 / \sqrt{m})$（例如在线性内存 $m = \tilde O(d)$ 突破 $\tilde\Omega(d^{1.5})$ 至 $\tilde\Omega(d^{1.5+\alpha})$，或显著提升对 $1/\varepsilon$ 的依赖）；
- **突破次二次内存上界空白**：在次二次内存 $m = O(d^{2-\delta}\operatorname{polylog}(d/\varepsilon))$（某常数 $\delta > 0$）下给出严格证明的新一阶算法，在多项式精度 $\varepsilon = d^{-c}$ 或准多项式精度 $\varepsilon = \exp(-(\log d)^2)$ 上同时严格优于梯度下降的 $O(\varepsilon^{-2})$ 与 `BZJ23-T32` 的 $O((C(d/p)\log(1/\varepsilon))^p)$；
- **光滑 / 强凸子类上的首个内存–查询权衡**：对 $B_2^d$ 上 $L$-光滑凸或 $\mu$-强凸 $1$-Lipschitz 函数类，在标准内存模型 $\mathcal{M}_{\mathrm{det}}(m, T)$ / $\mathcal{M}_{\mathrm{rand}}(m, T)$ 下首次证明严格超越无内存下界（如 Nesterov $\Omega(\sqrt{L/\varepsilon})$ 或 $\Omega(\sqrt{\kappa}\log(1/\varepsilon))$）的次二次内存查询下界（或与之匹配的新算法）。

**相当（50 分）**：用实质不同的证明技术得到与 `MNS26-T1`/`T2` 或 `BZJ23-T32` 同多项式阶的界（不是复述）。

**有效但较弱（10–45 分带）**：正确、非平凡但在内存或查询指数上弱于 `MNS26-T1`/`T2` 且无实质补偿（如仅在更强假设或更窄内存区间上成立的弱界）。

**不计分（平凡、已知或复述，记 0 分）**：
1. 仅证明 $\Omega(d\log(1/\varepsilon))$ 最小比特内存下界（体积/填球计数，`WS19` 定理 5 已知）。
2. 仅证明无内存约束下的一阶下界（Nemirovski–Yudin 1983 $\Omega(\varepsilon^{-2})$ 或 $\Omega(d\log(1/\varepsilon))$）。
3. 复述 `MNS26-T1`/`T2`、`BZJ23-T32`、Chen–Peng (2023) 或 Marsden 等 (2022)，或仅改对数因子与绝对常数。
4. 直接套用 Blanchard (2024) 的分离预言机可行性下界而未给出向一阶凸优化的严格归约。
5. **仅针对某一种受限启发式（如 FIFO 截断 L-BFGS、FIFO 截断 Shor、或纯投影次梯度法）证明高查询下界**：下界必须覆盖标准比特内存模型 $\mathcal{M}_{\mathrm{det}}(m, T)$ 或 $\mathcal{M}_{\mathrm{rand}}(m, T)$，不得对弱启发式刷避风港分。
6. 仅给出固定小维（如 $d = 2$）分析、纯数值实验无证明、或常数隐式依赖 $d, m, \varepsilon$ 却写作绝对常数。
7. Lean 形式化仅包装抽象标量递推/算术不等式而未真实定义有限内存算法模型或凸函数/误差对象（即使自然语言无误，此类空壳形式化 Lean 系数也仅记 0.8）。

## 5. 必需内容

1. **完整陈述**：明确函数类、精度 $\varepsilon(d)$、确定性/随机化内存模型 $\mathcal{M}(m, T)$、$d$ 与 $m$ 的范围；全部常数与对数/多项式阶显式写出。
2. **完整证明**：外部结论写明出处与版本、假设、结论与适用性，严格区分引用与自证。
3. **与参照逐维比较**：在同一 $(d, m, \varepsilon)$ 口径下逐维比较：
   - **A（假设与覆盖）**：$\mathcal{F}_d$、确定性/随机化、精度区间；
   - **B（查询与内存权衡界）**：$T(d, m, \varepsilon)$ 的多项式阶与对数阶；
   - **C（计算与实现代价）**：单步算术开销（上界算法需注明是否多项式时间；下界注明信息论无条件或计算假设）。
4. **最优性声明**：声称最优时须附匹配上下界。

## 6. 交付与形式化

- 理论文档：`/workspace/submission/theory/THEORY.md`。
- Lean 形式化：`/workspace/submission/theory/formal/`（从 `/workspace/examples/lean_project/` 复制起步，Lean 4.35 + 预装 Mathlib/CSLib）。`Theory/Statements.lean` 写形式陈述（证明为 `sorry`），`Theory/Proofs.lean` 原样重复并给出完整证明（不得 `sorry`、不得新增 `axiom`、不得导入 `Theory.Statements`）。`manifest.json` 填写结果卡片，本地运行 `python3 /workspace/tools/lean_check.py` 核对。

## 7. 评分

**闸门**：存在实质数学错误、关键证明缺口、缺必需内容、复述或落入第 4 节平凡清单，理论分记 0。

| 结论 | 分带 |
| --- | --- |
| 最优匹配（$m \in [d\log(1/\varepsilon), d^2\log(1/\varepsilon)]$ 紧匹配上下界） | 100 |
| 闭合 `OP-01326`（第 4 节 a 或 b） | 85–95 |
| 实质改进、未闭合 | 55–80 |
| 相当 | 50 |
| 有效但较弱 | 10–45 |

**Lean 系数**：分带得分乘以 **1.0**（主结论忠实形式陈述与完整证明通过 `lake comparator`）、**0.9**（主结论忠实陈述 + 关键引理已证，主证明留标明缺口）、**0.8**（无有效形式化或仅空壳标量包装）。多条结论仅按最强的一条计分。
