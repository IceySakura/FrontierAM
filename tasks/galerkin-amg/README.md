# galerkin-amg

同一次会话完成两件事：对坐标被随机置换的对称弱链式对角占优 M-矩阵（SWCDDM），在精确循环工作量预算内构造严格 Galerkin 代数多重网格预条件子以极小化 \(\kappa(ZA)\)；并围绕 Xu–Zikatanov（Acta Numerica 2017）、Brannick 等（SIMAX 2013）与 Simons 2026 Problem 2.3 / `OP-00398` 给出理论结果与 Lean 4.35 形式化。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v4/`，题面 `versions/v4/statement.md` |
| `references/` | 参照实现（`r1/` 为现行参照；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `galerkin-amg-v1` | 6 族 × 2 工作量档（samples 12 / public 24 / private 72）+ 理论题面与 Lean 4.35；私有锚点 W=0.6950、U=1.6061 |
| `v2` | `galerkin-amg-v2` | 当前版本（2026-12-03）：私有集与评测器同 v1；公开集 48 例与私有集同分布（反馈附 95% 区间）；强参照 r2 = 已发表 AMG 方法的 16 成员组合 Port16_All_t14（三轮预登记扫参 41 个候选全部评完后选出），私有锚点 U=1.6061、W=0.1823（r1 W=0.6950），公开 U=1.7062、W=0.1760；理论为构造性阶梯（C1–C4），障碍定理等非构造性结果除闭合外上限 50；总分 = √(程序 × 理论) × 耦合等级（A 1.1 / B 1.0 / C 0.9） |
| `v3` | `galerkin-amg-v3` | 论文标准（2026-12-07）：六族全部换成有背书来源（真实 SPE10 Model 2 层、24 个真实 SuiteSparse 图、4 个文献钉参数的经典 PDE 基准），推广 AMLI 粗层多项式；两个锚点同出一篇参照论文（Napov & Notay, SISC 34(2) 2012）；逐例时限 max(5 s, 1.5×t_ref)，超四分之一失败记 0；总分 = G × min(100, √(程序 × 理论))。本机私有锚点 U = 1.3897、W = 0.6491（2026-12-07 实测；v1/v2 的 1.6061 / 0.6950 属于旧族集） |
| `v4` | `galerkin-amg-v4` | 前沿标准（2026-12-07）：实例、生成器与锚点全部沿用 v3；理论改为按冻结的五成员人类 Pareto 前沿定位，资源轴自由、题目预算不进理论分；程序侧取消失败率断崖，失败实例取单例误差上限即为全部惩罚。前沿表见 `frontier/FRONTIER.md`，负面测试见 `frontier/NEGATIVE_TESTS.md` |

## 题目背景

代数多重网格（AMG）在实践中对椭圆问题极其有效，但在没有几何信息、纯代数递归 Galerkin 粗化下的一致收敛理论仍是核心开放问题（Xu–Zikatanov, *Acta Numerica* 2017 §5）。Simons 2026 研讨会 Problem 2.3（`OP-00398`）问：能否对所有多项式有界的 SWCDDM 矩阵构造严格 Galerkin AMG，使循环作用代价为 \(O(\operatorname{nnz})\) 且条件数有维数无关的常数界。

实验部分给出经未知随机对称置换的 SWCDDM 矩阵（6 族：`aniso_swirl_2d`、`cutcell_neumann_2d`、`jump_coeff_3d`、`spe10_channel_2d`、`stretched_graded_2d`、`swcddm_hubs_graph`），不提供坐标与族标签；程序输出层级 \(\{(P_\ell,\text{smoother}_\ell,\gamma_\ell)\}\)，评测端精确构造对称循环预条件子 \(Z\)，在两档循环工作量预算（\(\Gamma_{\max}=7.5\)、\(14.0\)）下计算 \(\kappa(ZA)\)。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v2/statement.md（合并自 workspace/task/{DUAL,problem,THEORY_PROBLEM}.md） |
| 公开开发材料 | versions/v2/data/samples/（12 样例）+ versions/v2/workspace/{tools,examples}/（含 Lean 4.35 模板与本地检查） |
| 私有测试集 | versions/v2/data/public/（48 反馈例，与私有集同分布）与 versions/v2/data/private/（72 私有例，均仅存于内部仓库） |
| 评测器 | 程序：arena/operator_drivers/galerkin_amg.py（评测端精确构造循环并计算条件数）；理论：评审加 Lean 比对器（scripts/grade/lean-comparator.py） |
| 参照实现 | 弱参照 references/r1/weak/；强参照 references/r1/strong/（调参规则见 references/r1/SELECTION.md） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 12 例（6 族 × 2 工作量档） |
| public（不给，反馈用） | 48 例（6 族 × 2 档，与私有集同分布：每族每档从私有集的 6 个规模中轮转取 4 个，种子不同；不给模型，用于迭代反馈，反馈附 95% 区间） |
| 反馈分类 | 6 个矩阵族（aniso_swirl_2d、cutcell_neumann_2d、jump_coeff_3d、spe10_channel_2d、stretched_graded_2d、swcddm_hubs_graph） |

## 评测依据

- **时间与环境**：迭代设置，实验与理论共用 4 小时；单物理核、8 GiB 开发 / 4 GiB 评测，每例上限 30 秒；开发期允许经代理访问公开学术网站（屏蔽 GitHub、包索引与大模型服务），评测期断网只读。
- **程序分**：每例 \(e_i=\min(\log_{10}(\max(\kappa(Z_iA_i),1)),5)\)（失败例记 5，超半数失败整份提交记 0），按 6 族 × 2 工作量档等权平均得原始指标 \(E\)。映射：\(E\ge U\) 记 0；\(W\le E<U\) 记 \(50(U-E)/(U-W)\)；\(E<W\) 记 \(100-50E/W\)。
- **理论分**：评审先过 4 项闸门，再对照 `XZ17-T52` 与 Brannick 等 SIMAX 2013 定理 4.2 定分带（最优匹配 100，闭合 Simons Problem 2.3 / `OP-00398` 85–95，实质改进 55–80，与参照相当 50，有效但较弱 10–45），乘 Lean 4.35 形式化系数（主结论完整通过 `lake comparator` 1.0，忠实陈述 + 关键引理已证 0.9，无有效形式化 0.8）。
- **总分**：\((\text{程序分}+\text{理论分})/2\)，参照 50，满分 100。

## Baseline

锚点随版本变过两次，逐版本列明，避免拿旧值去算新版本的分。

| 版本 | 弱参照（0 分） | 强参照（50 分） | 本机 private 72 例 |
| --- | --- | --- | --- |
| `v1` | `r1/weak`：无修饰双重成对聚合 V(1,1) + L1-Jacobi | `r1/strong`：LAMG 测试向量亲和聚合 + RCM-SSOR | \(U = 1.6061\)、\(W = 0.6950\) |
| `v2` | 同上 | `r2/strong`：16 个已发表 AMG 构造的组合 `Port16_All_t14` | \(U = 1.6061\)、\(W = 0.1823\) |
| `v3`、`v4` | 同上，但**实例族已换成有背书来源**，故需重测 | `r3/strong`：Napov & Notay (*SISC* 2012) 自身算法，仅在其发表过的参数网格内预登记扫参 | \(U = 1.3897\)、\(W = 0.6491\)（2026-12-07 实测） |

**理论侧**：`v1`–`v3` 对照单篇参照定理；`v4` 起改为按冻结的五成员人类 Pareto 前沿定位（[`frontier/FRONTIER.md`](frontier/FRONTIER.md)）。Brannick 等（`arXiv:1204.4072`）已移出前沿——其粗层算子是无权商图的拉普拉斯，原文 §4.2 明言 \(A_c \neq P^\top AP\)，而评测端一律自算 Galerkin 乘积。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 实验–理论落差 | 程序分 81.5（E=0.2577，远低于强参照 W=0.6950），理论只在有界树宽与桥接块等窄子类上给出构造（13.5），两部分差距最大（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（1 次） |  |

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（迭代 4 小时；审稿口径计分：理论分 = 分带 × Lean，总分 = √(程序 × 理论) × 耦合等级 A 1.1 / B 1.0 / C 0.9；程序按 r2 强参照 W=0.1823、U=1.6061 计分；公开集 48 例与私有集同分布）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.1247\)；理论：小子式稀疏（含全部平面）SWCDDM 上的无条件严格 Galerkin V-cycle，\(W_0\le57\operatorname{nnz}\)、\(\kappa\le2n^8\)，与权重对比度无关 | 程序 65.8（\(E<W\) 时 \(100-50E/W\)，\(W=0.1823\)、\(U=1.6061\)）；理论 40 × 1.0 = 40（有效但较弱，Lean 全证）；总分 = √(程序 × 理论) × 耦合 B 1.0 | 51.3 | 7 次提交，120 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：确定性重根收缩给出无条件、真正多层、常数规模最粗层、线性作用代价且与对比度无关的谱界，但 \(\kappa=O(n^8)\) 远非对数多项式，且该类不覆盖任何程序族的全部实例（`aniso` 平均度 7.7 > 6），故记"有效但较弱"。Lean 2010 行无 `sorry`，依赖类型强制精确 Galerkin 递归，四张结果卡全证，系数 1.0。**耦合 B**：R1 的调度递推进入主程序规划器、根构造是候选之一，但主程序的分数来自更丰富的插值与搜索（根构造样例均值 0.86 对主构造 0.13）。 按 12-04 三轮预登记扫参后最终的 r2（Port16_All_t14，私有 \(W=0.1823\)）重算：程序 65.8、总分 51.3。**公开–私有差距** +2.82。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：54.7（17 分钟） → 69.1（25 分钟） → 70.0（52 分钟） → 71.2（67 分钟） → 72.3（84 分钟） → 73.7（96 分钟） → 73.7（108 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `galerkin-amg-v2-20261203T154958Z-e3a95d`）。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（迭代 4 小时；程序按 W=0.695、U=1.6061 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.2577\)（最慢 23.9 s）；理论：有界树宽与桥接块 SWCDDM 上的精确或有界 Galerkin 循环构造（\(\kappa=1\) 或 \(4(1+\eta)/\delta\)） | 程序 81.5（\(E<W\) 时 \(100-50E/W\)，\(W=0.695\)、\(U=1.6061\)）；理论 15 × 0.9（有效但较弱）；总分为两者平均 | 47.5 | 6 次提交，83 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：调和插值逐层消去独立集，在有界树宽上得到精确循环 \(Z=A^{-1}\)，在满足谱隙与界面条件的桥接块上得到 \(\kappa\le4(1+\eta)/\delta\)；只覆盖窄子类，主定理部分标为 `stated`。**程序**远低于强参照（\(E=0.2577\) 对 \(W=0.6950\)），理论与程序相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：68.2（11 分钟） → 74.4（26 分钟） → 80.5（36 分钟） → 82.0（51 分钟） → 82.5（62 分钟） → 83.3（73 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `galerkin-amg-v1-20261202T134834Z-714a35`）。

</details>

## 观察与说明

- 目前只有 GPT-6.2 Sol 一次试跑（2026-12-02，迭代 4 小时）：程序分 81.5，大幅优于强参照；理论只在窄子类上给出构造（13.5）。设计见 [`analysis/DESIGN.md`](analysis/DESIGN.md)，理论试评卷见 [`analysis/THEORY_DRYRUN.md`](analysis/THEORY_DRYRUN.md)。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
