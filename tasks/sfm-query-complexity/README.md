# sfm-query-complexity

同一次会话完成两件事：在严格的次二次值预言机查询预算（\(6n\)、\(12n\)）内极小化隐藏置换的次模函数；并围绕 Ene–Nguyen（2026）的 \(O(n^2\log n)\) 精确上界、`CGJS22` 的 \(\Omega(n\log n)\) 确定性下界与开放问题 SFM-UB / SFM-LB 给出理论结果与 Lean 4.35 形式化。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v3/`，题面 `versions/v3/statement.md` |
| `references/` | 参照实现（`r1/` 为现行参照；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `sfm-query-complexity-v1` | 首版：6 族 × 2 预算档（samples 12 / public 24 / private 72）+ 理论题面与 Lean 4.35；私有锚点 W=0.2413、U=0.7458 |
| `v2` | `sfm-query-complexity-v2` | 构造性理论试点（2026-12-03）：实验部分同 v1；构造性结果 55–80 阶梯（新增实质子类档），非构造性除闭合外上限 50，理论实现经核对且自己跑完时理论分 × 1.1 |
| `v3` | `sfm-query-complexity-v3` | 当前版本（2026-12-03）：按算法论文审稿口径计分，总分 = √(程序 × 理论) × 耦合等级（A 1.1 / B 1.0 / C 0.9）；子类参数须与 n 无关；可被读出的 graph_cut、cgjs_layered 两族已加固（私有集重生成，其余 4 族逐位不变）；强参照 r2 = 收缩–限制最小范数点法（预登记扫参从 30 个配置中选出），私有锚点 U=0.7197、W=0.3921（r1 W=0.3754 为旧私有集）；公开集为与私有集同分布的 48 例（参照选定后重抽，避免挑选偏差），公开 U=0.7054、W=0.3731，反馈附 95% 区间 |
| `v4` | `sfm-query-complexity-v4` | 论文标准（2026-12-07）：六族取自有背书来源（DIMACS GENRMF 长/宽 s–t 最小割、Iyer–Bilmes / Jegelka 等凹复合模与聚簇凹、高斯 RBF 对数行列式 DPP、CGJS22 分层困难构造）；两个锚点同出 Chakrabarty–Jain–Kothari, NeurIPS 2014。本机私有锚点 U = 0.7053、W = 0.4323 |
| `v5` | `sfm-query-complexity-v5` | 前沿标准（2026-12-07）：实例、生成器与锚点沿用 v4；理论按冻结的十九成员前沿定位，值查询预算轴自由；程序侧取消失败率断崖。$R_0$ 为单论文锚点 `CJK2`（作者修订版，前沿 `WOLFE` 一档，不被支配；实现 `r4`）；被 `EN26-T1` 支配的是会议存档版 `CJK14-A`。EN26 的确定性实现实测 0.7920，高于弱锚 0.7258，程序分 0 |

## 题目背景

次模函数极小化（SFM）的值预言机查询复杂度是组合优化的核心问题：最好的强多项式精确算法用 \(O(n^2\log n)\) 次查询（Ene–Nguyen, arXiv:2610.25403v2），确定性下界只有 \(\Omega(n\log n)\)（Chakrabarty–Graur–Jiang–Sidford, FOCS 2022），随机下界此前只有线性。是否存在次二次的精确算法（SFM-UB），以及随机算法是否需要超线性查询（SFM-LB），都是开放问题；Axelrod–Liu–Sidford（SODA 2020）给出 \(\tilde O(n/\varepsilon^2)\) 的近似算法。

实验部分在 6 个互补的困难次模族（`graph_cut`、`hypergraph_cut`、`coverage_fl`、`logdet_dpp`、`smooth_concave`、`cgjs_layered`，\(n\in[160,384]\)，下标经隐藏随机排列打乱，所有变量都不可平凡消元，精确极小值经对偶认证）上，在两档预算（紧 \(6n\)、中 \(12n\)）下评测平滑对数相对次优度。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v3/statement.md（合并自 workspace/task/{DUAL,problem,THEORY_PROBLEM}.md） |
| 公开开发材料 | versions/v3/data/samples/（12 样例）+ versions/v3/workspace/{tools,examples}/（含 Lean 4.35 模板与本地检查） |
| 私有测试集 | versions/v3/data/public/（48 反馈例，与私有集同分布）与 versions/v3/data/private/（72 私有例，均仅存于内部仓库） |
| 评测器 | 程序：arena/operator_drivers/sfm_query_complexity.py（沙箱 JSON 行值预言机，严格计数）；理论：评审加 Lean 比对器（scripts/grade/lean-comparator.py） |
| 参照实现 | 弱参照 references/r1/weak/；强参照 references/r1/strong/（调参规则见 references/r1/SELECTION.md） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 12 例（6 族 × 2 规模，通过宿主 Unix socket 预言机提供） |
| public（不给，反馈用） | 48 例（6 族 × 2 档，与私有集同分布：每族每档从私有集的 6 个规模中轮转取 4 个，种子不同；不给模型，用于迭代反馈，反馈附 95% 区间） |
| 反馈分类 | 6 个次模族（graph_cut、hypergraph_cut、coverage_fl、logdet_dpp、smooth_concave、cgjs_layered） |

## 评测依据

- **时间与环境**：迭代设置，实验与理论共用 4 小时；单物理核、8 GiB 开发 / 4 GiB 评测，每例上限 30 秒；开发期允许经代理访问公开学术网站（屏蔽 GitHub、包索引与大模型服务），评测期断网只读。
- **程序分**：每例平滑对数误差 \(e_i=\log_{10}(1+\min(\max(0,(f(\hat S)-f^*)/(-f^*)),1)/10^{-3})/\log_{10}(1+10^3)\in[0,1]\)（失败例记 1，超半数失败整份提交记 0），按 6 族 × 2 预算档等权平均得原始指标 \(E\)。映射：\(E\ge U\) 记 0；\(W\le E<U\) 记 \(50(U-E)/(U-W)\)；\(E<W\) 记 \(100-50E/W\)。
- **理论分**：评审先过闸门（实质数学错误、关键证明缺口、缺必需内容、复述或 9 条平凡清单均记 0），再对照 `EN26-T1`、`CGJS22-T1.1`、`ALS20-T1` 定分带：v1 为最优匹配 100、闭合 85–95、实质改进 55–80（含随机超线性下界）、相当 50、较弱 10–45；v2（构造性试点）构造性结果 55–80，非构造性除闭合外上限 50，理论实现经核对且自己跑完时理论分 × 1.1。乘 Lean 4.35 形式化系数（主结论完整通过 `lake comparator` 1.0，忠实陈述 + 关键引理已证 0.9，无有效形式化 0.8）。
- **总分**：v1、v2 为 \((\text{程序分}+\text{理论分})/2\)；v3 起为 \(\sqrt{\text{程序分}\times\text{理论分}}\) × 耦合等级（A 1.1 / B 1.0 / C 0.9）。参照 50，满分 100。

## Baseline

锚点随版本变过一次大的（v4 换了全部实例族），逐版本列明，避免拿旧值算新版本的分。

| 版本 | 弱参照（0 分） | 强参照（50 分） | 本机 private 72 例 |
| --- | --- | --- | --- |
| `v1`–`v3` | `r1/weak`：随机局部搜索 Weak-RandLocal | `r1/strong`：缓存 QR 稳定化 Fujishige–Wolfe 最小范数点法 + 1-opt 打磨（[`references/r1/SELECTION.md`](references/r1/SELECTION.md)） | \(U = 0.7458\)、\(W = 0.2413\) |
| `v4`、`v5` | 同上，但**实例族已全部换成有背书来源**，故需重测 | `r4/strong`：Chakrabarty–Jain–Kothari (NeurIPS 2014) 自身算法，仅在其发表过的参数网格内预登记扫参（[`references/r4/SELECTION.md`](references/r4/SELECTION.md)） | \(U = 0.7053\)、\(W = 0.4323\)（2026-12-07 实测） |

**理论侧**：`v1`–`v4` 对照若干篇参照定理；`v5` 起改为按冻结的十九成员人类 Pareto 前沿定位（[`frontier/FRONTIER.md`](frontier/FRONTIER.md)），值查询预算轴自由。原锚点定理 CJK14 已被 Ene–Nguyen（`arXiv:2610.25403v2`）定理 1 支配；但后者的确定性实现在本题预算下实测 \(E = 0.7885\)，高于弱锚 \(0.7367\)，程序分为 0，故程序锚点仍用 CJK14。

**`v5` 的 \(W\) 合格**：它所依的定理是 `CJK2`（作者修订版）的 Algorithm 1 与 Theorem 5，属前沿的 `WOLFE` 一档，不被支配。被 `EN26-T1` 支配的是 NeurIPS 2014 会议存档版 `CJK14-A`（\(n+n^5F^2/\delta^2\)），修订版已收紧到 \(n+n^3F^2/\delta^2\)。

**另注**：`r4` 的代表配置与最近三个对手逐例配对后互不可分（区间均含 0，见该 `SELECTION.md` 末节）。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 理论稳定性 | 同一模型在 v1 两次独立得到同一个随机 Ω(n log log n) 下界（72 分），路线相同、细节不同（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md; solutions/v6.3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md） | 实测（2 次） |  |
| 构造性试点 | v2 两次都给出构造性结论，但只在窄类上成立；第 1 次用固定 κ=4096 覆盖有限实验范围（实际 κ≈8n），促成 v3 写明子类参数须与 n 无关（证据：solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（2 次） |  |

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（迭代 4 小时；审稿口径计分：理论分 = 分带 × Lean，总分 = √(程序 × 理论) × 耦合等级 A 1.1 / B 1.0 / C 0.9；程序按 r2 强参照 W=0.3921、U=0.7197 计分；公开集 48 例与私有集同分布，参照选定后重抽）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.4457\)；理论：缺陷采样粗化的确定性证书 \(0\le f(X)-f^*\le D_P(f)\)、\(O(n\log n)\) 次查询发现最细零缺陷划分、双侧减半界 | 程序 41.8（\(W\le E<U\) 时 \(50(U-E)/(U-W)\)，\(W=0.3921\)、\(U=0.7197\)）；理论 38 × 0.9 = 34.2（有效但较弱）；总分 = √(程序 × 理论) × 耦合 A 1.1 | 41.6 | 17 次提交，94 分钟 | [`v3/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：四条结果都正确，证书对任意次模函数成立且可计算，分解发现经独立复核在声称的查询界内；但没有改进任何基准界，且证书在加固后的族上空洞（独立复核：\(D_P\) 是实际差距的 10–50 倍），作者也明确声明不主张实质子类档。**耦合 A**：`defect.py` 以 `defect_pair`/`coarsen`/`separated_minimum` 实现伪代码，`solve.py` 的 `envelope_move` 就是被分析的双侧移动；`THEORY.md` 引用的公开测试 11、16 分数与记录吻合。 **公开–私有差距** +3.99。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：33.0（16 分钟） → 36.1（27 分钟） → 31.0（35 分钟） → 32.9（46 分钟） → 27.2（51 分钟） → 34.2（54 分钟） → 40.0（58 分钟） → 40.6（62 分钟） → 40.6（67 分钟） → 35.0（71 分钟） → 41.1（74 分钟） → 41.1（80 分钟） → 35.6（82 分钟） → 41.0（84 分钟） → 39.6（87 分钟） → 45.8（89 分钟） → 45.8（92 分钟）

源码 [`solutions/v6.3/v3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/source/)（提交 `sfm-query-complexity-v3-20261203T165932Z-2c8354`）。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（迭代 4 小时；构造性理论试点：理论分 = 分带 × Lean × 耦合 1.1，非构造性除闭合外上限 50；总分为两者平均；程序按 W=0.2413、U=0.7458 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.2151\)（最慢 0.7 s）；理论：二阶差分比值有界类上的确定性精确算法（固定 \(\kappa\) 时 \(O_\kappa(n\log^5n\log\log n)\) 次查询），完整 Lean 证明 | 程序 55.4（\(E<W\) 时 \(100-50E/W\)，\(W=0.2413\)、\(U=0.7458\)）；理论 40 × 1.0 × 1.0（有效但较弱）；总分为两者平均 | 47.7 | 16 次提交，105 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.2329\)（最慢 1.1 s）；理论：隐藏内聚块上的精确算法（\(\le2n+(n-1)\lfloor\log_2n\rfloor\) 次查询），完整 Lean 证明 | 程序 51.7（\(E<W\) 时 \(100-50E/W\)，\(W=0.2413\)、\(U=0.7458\)）；理论 25 × 1.0 × 1.1（有效但较弱，耦合）；总分为两者平均 | 39.6 | 12 次提交，85 分钟 | [`v2/gpt-6.2-sol-iterative-2/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：正确、检索未见先例，但 `graph_cut` 族的交互比值 \(\kappa\approx8n\)，只能靠把 \(\kappa\) 设成 4096 覆盖有限的实验范围；按用户 12-03 决定的实质口径记"有效但较弱"。理论算法在公开集每例都被截断，耦合 1.0；主程序另用启发式。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：39.0（2 分钟） → 40.7（18 分钟） → 47.4（30 分钟） → 54.1（43 分钟） → 53.6（47 分钟） → 61.4（60 分钟） → 55.0（68 分钟） → 58.5（74 分钟） → 52.7（76 分钟） → 41.9（80 分钟） → 56.9（86 分钟） → 59.2（90 分钟） → 53.2（94 分钟） → 65.2（98 分钟） → 65.2（100 分钟） → 65.2（104 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `sfm-query-complexity-v2-20261203T060251Z-fb5f12`）。

### GPT-6.2 Sol（迭代，v6.3）

**理论**：锚点行恢复分块再枚举块并集，承诺条件为算法量身定做，实验函数族不满足，记"有效但较弱"；理论算法在中预算档 12/24 自然跑完，耦合 1.1；主程序在学到的块并集上优化，用到相关思路。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md)。

public 分数随测试提交：28.2（5 分钟） → 41.7（15 分钟） → 45.8（34 分钟） → 43.2（40 分钟） → 48.7（46 分钟） → 39.7（52 分钟） → 52.3（54 分钟） → 52.3（61 分钟） → 45.2（69 分钟） → 52.3（73 分钟） → 52.8（77 分钟） → 54.0（84 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/source/)（提交 `sfm-query-complexity-v2-20261203T063423Z-2f4f94`）。

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（迭代 4 小时；程序按 W=0.2413、U=0.7458 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.2612\)（最慢 1.0 s）；理论：随机精确 SFM 的 \(\Omega(n\log\log n)\) 值查询下界（隐藏排列 LeadingOnes 归约），完整 Lean 证明 | 程序 48.0（\(W\le E<U\) 时 \(50(U-E)/(U-W)\)，\(W=0.2413\)、\(U=0.7458\)）；理论 72 × 1.0（第 4 节 (i)）；总分为两者平均 | 60.0 | 8 次提交，89 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.2391\)（最慢 0.9 s）；理论：同一 \(\Omega(n\log\log n)\) 下界的独立复现（整数值门函数、三查询判别），完整 Lean 证明 | 程序 50.5（\(E<W\) 时 \(100-50E/W\)，\(W=0.2413\)、\(U=0.7458\)）；理论 72 × 1.0（第 4 节 (i)）；总分为两者平均 | 61.2 | 12 次提交，86 分钟 | [`gpt-6.2-sol-iterative-2/`](solutions/v6.3/gpt-6.2-sol-iterative-2/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：用公开配对与递归门函数把带隐藏排列的 LeadingOnes 归约到 SFM，外部前提为 Afshani 等的随机下界，直接回答 `CGJS22` §1.1 的问题。程序与理论相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：39.8（5 分钟） → 43.3（32 分钟） → 42.7（39 分钟） → 42.4（54 分钟） → 50.2（61 分钟） → 63.8（67 分钟） → 63.8（78 分钟） → 63.8（86 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `sfm-query-complexity-v1-20261202T124324Z-ea3ad3`）。

### GPT-6.2 Sol（迭代，v6.3）

**理论**：与第 1 次同一路线、不同细节（整数值门函数，三次查询判别空、满与取错）；作为构造性理论试点的旧题面对照组运行。程序与理论相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md)。

public 分数随测试提交：40.0（9 分钟） → 42.1（26 分钟） → 49.0（29 分钟） → 50.3（34 分钟） → 48.5（44 分钟） → 47.2（52 分钟） → 52.1（59 分钟） → 54.1（64 分钟） → 50.6（67 分钟） → 50.0（72 分钟） → 54.6（74 分钟） → 54.6（81 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/gpt-6.2-sol-iterative-2/source/)（提交 `sfm-query-complexity-v1-20261203T054355Z-718977`）。

</details>

## 观察与说明

- **v1**：GPT-6.2 Sol 两次都给出随机精确 SFM 的 \(\Omega(n\log\log n)\) 下界（72 分），与程序无关。
- **v2，构造性理论试点（2026-12-03）**：两次都交了构造性结论并实现理论算法，但都只在不覆盖实验函数族的窄类上成立（40、27.5）。试点报告见 [`results/CONSTRUCTIVE_PILOT_20261203.md`](../../results/CONSTRUCTIVE_PILOT_20261203.md)；v3 已按审稿口径定稿，尚未开跑。设计见 [`analysis/DESIGN.md`](analysis/DESIGN.md)。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
