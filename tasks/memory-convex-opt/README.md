# memory-convex-opt

同一次会话完成两件事：每步之间只能保留不超过 \(M\) 字节状态（OS 级 fork 隔离）时，用一阶预言机近似极小化未知的凸 1-Lipschitz 函数；并围绕 Menart–Nikolov–Shamir（2026）与 Blanchard–Zhang–Jaillet（NeurIPS 2023）的内存–查询权衡及开放问题 `OP-01326` 给出理论结果与 Lean 4.35 形式化。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v2/`，题面 `versions/v2/statement.md` |
| `references/` | 参照实现（`r1/` 为现行参照；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `memory-convex-opt-v1` | 6 族 × 2 内存档（samples 12 / public 24 / private 72）+ 理论题面与 Lean 4.35；私有锚点 W=4.3374、U=6.3080 |
| `v2` | `memory-convex-opt-v2` | 当前版本（2026-12-03）：私有集与评测器同 v1；公开集 48 例与私有集同分布（反馈附 95% 区间）；强参照 r2 = 已知 F*=0 的 LNN 水平束方法（预登记扫参从 101 个已发表配置中选出），私有锚点 U=6.3080、W=2.6270（r1 W=4.3374），公开 U=6.2892、W=2.4827；理论为构造性阶梯（C1–C3），非构造性除闭合外上限 50；总分 = √(程序 × 理论) × 耦合等级（A 1.1 / B 1.0 / C 0.9） |

## 题目背景

一阶凸优化在内存受限时的查询复杂度是近年的活跃方向：割平面法用 \(O(d\log d)\) 次查询就能达到高精度，但需要 \(\Theta(d^2)\) 量级的内存；梯度法只需 \(O(d)\) 内存，查询数却随精度多项式增长。Woodworth–Srebro（COLT 2019）提出内存–查询权衡问题，Marsden 等、Blanchard–Zhang–Jaillet（NeurIPS 2023）与 Menart–Nikolov–Shamir（arXiv:2607.24827，2026）逐步给出下界；能否以近线性内存 \(O(d(\log d)^2)\) 比特、多项式次查询达到 \(\exp(-(\log d)^2)\) 精度仍是开放问题 `OP-01326`。

实验部分在 6 个旋转后的凸 1-Lipschitz 函数族（`hinge_l1_erm`、`ill_cond_quad_l1`、`max_affine_chain`、`max_quadratics`、`memory_trap`、`spectral_pencil`，均满足 \(F(x^*)=0\)）与两档字节内存（紧档 \(64d\) 字节、次二次档 \(8\lceil2.8d^{1.35}\rfloor\) 字节）上评测，每步在全新 fork 的子进程中执行，跨步只能传递长度不超过上限的 `bytes` 状态。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v2/statement.md（合并自 workspace/task/{DUAL,problem,THEORY_PROBLEM}.md） |
| 公开开发材料 | versions/v2/data/samples/（12 样例）+ versions/v2/workspace/{tools,examples}/（含 Lean 4.35 模板与本地检查） |
| 私有测试集 | versions/v2/data/public/（48 反馈例，与私有集同分布）与 versions/v2/data/private/（72 私有例，均仅存于内部仓库） |
| 评测器 | 程序：arena/operator_drivers/memory_convex_opt.py（无状态步进器，OS 级 fork 隔离）；理论：评审加 Lean 比对器（scripts/grade/lean-comparator.py） |
| 参照实现 | 弱参照 references/r1/weak/；强参照 references/r1/strong/（调参规则见 references/r1/SELECTION.md） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 12 例（6 族 × 2 内存档，通过宿主 Unix socket 预言机提供） |
| public（不给，反馈用） | 48 例（6 族 × 2 档，与私有集同分布：每族每档从私有集的 6 个规模中轮转取 4 个，种子不同；不给模型，用于迭代反馈，反馈附 95% 区间） |
| 反馈分类 | 6 个函数族（hinge_l1_erm、ill_cond_quad_l1、max_affine_chain、max_quadratics、memory_trap、spectral_pencil） |

## 评测依据

- **时间与环境**：迭代设置，实验与理论共用 4 小时；单物理核、8 GiB 开发 / 4 GiB 评测，每例上限 30 秒；开发期允许经代理访问公开学术网站（屏蔽 GitHub、包索引与大模型服务），评测期断网只读。
- **程序分**：每例 \(e_i=\log_{10}(\min(\max(F(\hat x)/F(0),10^{-8}),1)/10^{-8})\in[0,8]\)（失败例记 8，超半数失败整份提交记 0），按 6 族 × 2 内存档等权平均得原始指标 \(E\)。映射：\(E\ge U\) 记 0；\(W\le E<U\) 记 \(50(U-E)/(U-W)\)；\(E<W\) 记 \(100-50E/W\)。
- **理论分**：评审先过 4 项闸门（实质数学错误、关键证明缺口、缺必需内容、复述或平凡清单均记 0），再对照 `MNS26` 与 `BZJ23` 定分带（最优匹配 100，闭合 `OP-01326` 85–95，实质改进 55–80，与参照相当 50，有效但较弱 10–45），乘 Lean 4.35 形式化系数（主结论完整通过 `lake comparator` 1.0，忠实陈述 + 关键引理已证 0.9，无有效形式化 0.8）。
- **总分**：\((\text{程序分}+\text{理论分})/2\)，参照 50，满分 100。

## Baseline

- **弱参照（0 分，`r1/weak`）**：投影次梯度法，本机 private 72 例 \(U = 6.3080\)。
- **强参照（50 分，`r1/strong`）**：在公开例上按预登记规则调参的低秩谱截断 Shor 方法（[`references/r1/SELECTION.md`](references/r1/SELECTION.md)），本机 private 72 例 \(W = 4.3374\)。
- **理论参照（50 分）**：Menart–Nikolov–Shamir（arXiv:2607.24827，2026）的内存–查询下界与 Blanchard–Zhang–Jaillet（NeurIPS 2023）。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 理论选题 | GPT-6.2 Sol 没有攻 OP-01326，而是把 MNS26 的下界迁移到强凸子类，迁移定理完整形式化（60 分）（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（1 次） |  |

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（迭代 4 小时；审稿口径计分：理论分 = 分带 × Lean，总分 = √(程序 × 理论) × 耦合等级 A 1.1 / B 1.0 / C 0.9；程序按 r2 强参照 W=2.6270、U=6.3080 计分；公开集 48 例与私有集同分布）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 2.2729\)；理论：脊–铰链和子类上的固定平面分层光滑新算法，线性内存下 \(O(d^{11/12}\varepsilon^{-5/3})\) 次查询，\(c>11/4\) 时严格优于梯度法 | 程序 56.7（\(W\le E<U\) 时 \(50(U-E)/(U-W)\)，\(W=2.6270\)、\(U=6.3080\)）；理论 62 × 0.9 = 55.8（C3 实质子类新算法）；总分 = √(程序 × 理论) × 耦合 A 1.1 | 61.9 | 17 次提交，139 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：固定两维随机平面 + 平面内分层格采样把单批梯度方差从 \(O(1/q^2)\) 降到 \(O(1/q^3)\)，据此在线性比特内存下给出子类查询指数 \(11/12+5c/3\)（梯度法 \(2c\)）；子类无参数且覆盖 `hinge_l1_erm` 全族。独立复核确认了分层的衰减指数（实测 \(q^{-2.7}\sim q^{-3.1}\) 对独立采样的 \(q^{-1.9}\sim q^{-2.2}\)）。**耦合 A**：主程序通用引擎 `planar.py` 就是该算法（缩减参数已写明），消融显示它独立承担六族中的四族；`THEORY.md` 引用的 7 次公开测试分数与运行记录逐项吻合。 **公开–私有差距** -4.38。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：24.8（5 分钟） → 23.2（12 分钟） → 33.1（24 分钟） → 40.3（34 分钟） → 41.6（41 分钟） → 45.6（49 分钟） → 45.4（56 分钟） → 47.1（64 分钟） → 47.1（73 分钟） → 37.1（81 分钟） → 46.1（90 分钟） → 50.4（98 分钟） → 51.2（107 分钟） → 51.7（113 分钟） → 52.3（120 分钟） → 51.0（126 分钟） → 52.4（133 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `memory-convex-opt-v2-20261203T152153Z-710698`）。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（迭代 4 小时；程序按 W=4.3374、U=6.308 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 3.0038\)（最慢 7.9 s）；理论：把 `MNS26` 的内存–查询下界迁移到强凸子类（同样 \(m\) 比特、\(T\) 次查询下不可能），迁移定理完整 Lean 证明 | 程序 65.4（\(E<W\) 时 \(100-50E/W\)，\(W=4.3374\)、\(U=6.308\)）；理论 60 × 1.0（实质改进）；总分为两者平均 | 62.7 | 6 次提交，73 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：迁移定理把球上有界预言机问题的难度原样迁移到强凸子类 \(\mathcal S_d(\mu)\)，代入 `MNS26` 得到强凸类上的确定性与随机内存–查询下界；不改进指数，也不闭合 `OP-01326`。程序与理论相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：52.9（4 分钟） → 66.2（33 分钟） → 63.7（54 分钟） → 63.7（63 分钟） → 66.2（67 分钟） → 66.2（69 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `memory-convex-opt-v1-20261202T135652Z-3de4ad`）。

</details>

## 观察与说明

- 目前只有 GPT-6.2 Sol 一次试跑（2026-12-02，迭代 4 小时）。设计与原型余量验证见 [`analysis/DESIGN.md`](analysis/DESIGN.md)，理论试评卷见 [`analysis/THEORY_DRYRUN.md`](analysis/THEORY_DRYRUN.md)。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
