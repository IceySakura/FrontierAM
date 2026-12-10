# weakly-convex-oracle

每个实例是 m 个光滑 G-Lipschitz 函数的逐点最大值，从原点出发、在不超过 T 次一阶预言机调用内 输出一点，最小化 Moreau 包络的梯度范数。本题不限内存，唯一被计量的资源是查询次数。理论半边按二元标准：目标量是在类 F_m(L,G,Delta) 上把 Moreau 梯度压到 eps 所需的查询数，按 (eps, m) 的联合阶比较。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v2/`，题面 `versions/v2/statement.md` |
| `references/` | 参照实现（现行路径见下文；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `weakly-convex-oracle-v1` | 当前版本（2026-12-10）：十道双考题的第 6 道。程序半边为固定预言机预算下的 Moreau 驻点，取消失败悬崖；理论半边为二元标准，目标量 T_eps 按 (eps, m) 联合阶比较。 |
| `v2` | `weakly-convex-oracle-v2` | 当前版本（2026-12-10）：类与计分规则同 v1，实例加难。维度 24/48，前四族加竞争片，chain 改为旋转耦合方向，flat_plateau（强参照可直接解出）换成 tilted_ridges；预算 80/112。样例实测 W=0.9193（r3 近端束）、U=2.6929（次梯度），双方零失败。v1 保留不动，它的首轮是在它自己的实例上判的。 |

## 题目背景

题目来自 arXiv:2608.03246（Li & Pan）。**第一版目标量被自检拦下**：那篇的 v3 (2026-11-13) 已经把一般弱凸类上的 Theta(rho G^2 Delta / eps^4) 对包括随机算法在内的 一切一阶算法封闭，前沿表会坍缩成一个点。现行目标量把类收紧到「m 个光滑片的最大值」，m=1 的 Theta(eps^-2) 与 m→∞ 的 Theta(eps^-4) 两端都已匹配，中间的有限 m 最优阶开着：上界只有 Prox-FDIAG 的 O(m log^{3/2} m L Delta G / eps^3)（arXiv:1907.01543 §4.1），无匹配下界。完整论证与核验状态见 frontier/FRONTIER.md。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v1/workspace/task/{DUAL,problem,THEORY_PROBLEM}.md |
| 公开开发材料 | versions/v1/data/public/（不给模型的反馈集，只在内部仓库） |
| 私有测试集 | versions/v1/data/private/（只在内部仓库） |
| 评测器 | arena/operator_drivers/weakly_convex_oracle.py |
| 参照实现 | references/r1/{subgradient,prox_bundle}/ |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 24 例（6 族 × 2 维 × 2 预算档，参数公开） |
| public（不给，反馈用） | 96 例（与私有集同分布，不给模型，用于迭代反馈） |
| 反馈分类 | 6 个族：random_max、narrow_valley、nested_kinks、shallow_basin、chain、flat_plateau；各族的难点机制不同，见 problem.md |

## 评测依据

理论半边按 results/DUAL_TASK_THEORY_STANDARD_20261209.md 的二元标准盲审：先判正确性（Lean 1.0 / 评审读证明 0.8 / 错误 0），再按支配关系定档（支配 55–100 / 新点 50 / 同位不同算法 40 / 被支配或同一算法 20 / 非有效论文 0）。耦合闸门两条边。前沿档案 frontier/FRONTIER.md 供评审对照。

## Baseline

弱锚点 = 次梯度法，强锚点 = r3 近端束（Kiwiel 一脉，精确对偶 + 聚合 + 下降/空步）。样例实测 U=2.6929、W=0.9193，六族分别为 random_max 1.49/2.61、narrow_valley 0.38/2.88、nested_kinks 1.13/2.41、shallow_basin 0.44/2.81、chain 1.28/2.95、tilted_ridges 0.79/2.50（强/弱）。

## 观察与说明

建设记录见 results/TEN_TASK_PROGRAM_20261210.md。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
