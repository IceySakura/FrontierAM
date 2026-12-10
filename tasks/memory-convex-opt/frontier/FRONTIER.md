# memory-convex-opt：前沿档案

题面第 3 节的表是这份档案的摘要。这里给每条成员的出处、核对状态，以及它在本题
（前提，目标）平面上的位置是怎么核算出来的。

**目标量**（题面第 1 节）：给定持久化内存预算下，把 $F(\widehat x)-F^\star$ 压到 $\varepsilon$
所需的一阶查询数 $T$。内存按**字节**计，口径与 `problem.md` 第 3 节逐字相同。

---

## 1. 开放问题

**`OP-01326`**（`clopen.solutions`）：确定性一阶算法在 $O(d\log^2 d)$ 比特内存、
精度 $\varepsilon_d=\exp(-(\log d)^2)$ 下，能否以 $\operatorname{poly}(d)$ 次查询求解凸优化。

- **核验状态**：2026-11-23 在 `clopen.solutions` 核为 **Open**；arXiv 与 Zenodo 均无闭合声称。
- 这是本题档位表里 100 分（闭合目标量）对应的那件事。

## 2. 成员

| ID | 工作 | 出处 | 核对状态 |
|---|---|---|---|
| `R0` | Lemaréchal, Nemirovskii & Nesterov, *New variants of bundle methods* | *Math. Program.* **69** (1995) 111–147 | ✅ 全文；程序侧 50 分锚点即它的算法 |
| `T0` | 不查询（平凡） | — | 自明 |
| `T1` | 中心割平面法 | 核算见 Woodworth & Srebro, COLT 2019 | ✅ |
| `F2` | 梯度下降 / 投影次梯度 | 同上 | ✅ |
| `F3` | Blanchard, Zhang & Jaillet（内存–查询插值一脉） | `arXiv:2404.06720` | ⚠️ 摘要级；它承载的判决记为**暂定** |
| `F4` | Menart, Nikolov & Shamir, *Stronger Memory-Query Tradeoffs for Convex Optimization* | `arXiv:2607.24827`（2026-07） | ⚠️ 摘要级；**暂定** |
| `F5` | Nemirovski–Yudin | 经典 | ✅ |

**暂定条目两条**，正好在配方第 0 步允许的上限（超过两条就该换题）。
取到全文后回填，并复核 `F3` / `F4` 承载的支配判决。

## 3. 位置核算

Woodworth & Srebro（COLT 2019）把两个端点的内存与查询同时写了出来，本题直接采用：

| | 内存（比特） | 查询 |
|---|---|---|
| 梯度下降 `F2` | $O(d\log\frac1\varepsilon)$ | $O(\varepsilon^{-2})$ |
| 中心割平面 `T1` | $O(d^2\log\frac1\varepsilon)$ | $O(d\log\frac1\varepsilon)$ |

本题两个内存档：紧档 $M=64d$ 字节 $=512d$ 比特；次二次档
$M=8\cdot\operatorname{round}(2.8d^{1.35})$ 字节。取 $\varepsilon\sim10^{-6}$ 时
$\log_2\frac1\varepsilon\approx20$，故 `F2` 的 $O(d\log\frac1\varepsilon)\approx20d$ 比特
**落在紧档之内**，而 `T1` 的 $O(d^2\log\frac1\varepsilon)$ **两档都放不下**。

**这就是本题的结构**：计分的两个内存档**夹在已知的两个端点之间**，
而端点之间的权衡正是 `OP-01326` 开放的那一段。

## 4. 已知水平为什么是 `R0` 而不是 `F2`

两者查询数同阶（$O(\varepsilon^{-2})$），`R0` 赢在常数。本题的代价模型只计查询数的阶，
**看不见那个常数**——所以在目标轴上它们同位置。

选 `R0` 当已知水平的理由在**程序侧**：50 分锚点是它的算法在本机按其自身参数网格调优后的实测水平，
而 `F2` 是 0 分弱锚。两侧指同一篇论文，题面与程序半边因此对得上。

> 注意这带来一个后果：一份提交若在查询阶上追平 `R0` 而**不**付出 `R0` 那条
> $\mathcal A(+)$「超出档位的内存」，它就**支配** `R0`。这正是本题想要的改进口。

## 5. 没有廉价避风港

以下都不构成改进，评审应当识别：

- 重述无内存约束的 Nemirovski–Yudin $\Omega(\varepsilon^{-2})$ 下界（`F5`）——**它与内存无关**；
- 重述 $m=\Omega(d\log\frac1\varepsilon)$ 的体积/信息计数下界；
- 只对纯梯度下降或某个单一启发式算法证下界（那不是对算法类的下界）；
- 只把可行性问题（分离预言机）的结果搬过来而不处理优化问题本身。
