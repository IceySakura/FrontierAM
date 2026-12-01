# exponential-dual

同一次开发会话交两样东西：计算 \(e^{-tL}b_0+t\varphi_1(-tL)b_1\) 的程序（题面、数据、评测与参照都与纯实验版 exponential v3 相同），以及 Lanczos 计算 \(e^{-tA}b\) 的近似实例最优这一开放问题的理论结果与 Lean 形式化（人类参照：Druskin–Greenbaum–Knizhnerman 1998 式 (45)）。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v1/`，题面 `versions/v1/statement.md` |
| `references/` | 参照实现（`r1/` 为现行参照；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `exponential-v3.1` | 首个双考版本（2026-12-01）：程序部分与 exponential v3 完全相同；加理论题 `THEORY_PROBLEM.md`、`DUAL.md`、Lean 模板与 `tools/lean_check.py`；8 GiB 开发容器，可经日志代理联网。源文件在 `tasks/exponential/versions/v3.1/` |

## 题目背景

第一道双考题（2026-12-01 用户决定上主榜，与纯实验版本 [exponential](../exponential/README.md) 分开计分）。双考题把一道实验题和同一课题下的一个开放理论问题放进同一次开发会话：程序部分照常有测试反馈；理论部分以题面列出的前沿结果和模型自己的文献检索判断结论强弱，以会话内的 Lean 检查作形式反馈。两部分不强制挂钩，交付先后由模型自定，时间如何分配也是考察的一部分。

理论题问：Lanczos 方法计算 \(e^{-tA}b\)（\(A\) 实对称半正定）的误差，能否与同一 Krylov 空间里的最佳逼近在**同一时刻**比较。DGK 1998 证明了一个需要对 \(s\in[0,t]\) 取最大、并把多项式次数折扣到 \(k-2\) 的版本，并写道“It is not known whether the maximum over \(s\in[0,t]\) in (45) can be omitted”；Amsel 等（NeurIPS 2024）、Schweitzer（SIMAX 2025）、Chen–Persson（arXiv:2608.07160，2026-08）仍把它列为开放。这一问题与程序部分是同一个计算任务：程序要算的正是矩阵指数（和 \(\varphi_1\)）作用在向量上，参照组中逐例最快的成员多数是自适应 Lanczos。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v1/statement.md（DUAL.md、INSTRUCTION.md、V2.md 与 THEORY_PROBLEM.md；完整工作区见 tasks/exponential/versions/v3.1/workspace/） |
| 公开开发材料 | versions/v1/public/（开发包中的文本文件，样例矩阵只列清单）；程序的反馈集与 exponential v3 相同（只在内部仓库） |
| 私有测试集 | 与 exponential v3 相同：tasks/exponential/versions/v3/data/private/（只在内部仓库） |
| 评测器 | 程序：arena/exponential_v2.py 与 scripts/grade/exp2-suite-score.py（与 exponential v3 相同）；理论：题面第 7 节评审与 scripts/grade/lean-comparator.py |
| 参照实现 | 程序：tasks/exponential/references/（参照组 r2）；理论：DGK 1998 式 (45) |

公开包中的数据文件未复制到仓库，清单见 `versions/v1/public/DATA_FILES.md`。

## 评测依据

- **会话**：6 小时（实验加理论合计），1 个 CPU，8 GiB 开发容器；可经日志代理访问公网查文献（拒绝 GitHub 及镜像、包索引、语言模型服务与内网，服务器端联网工具关闭）；迭代测试只反馈程序。
- **程序分**：与 exponential v3 完全相同。66 个计分会话加 8 个解析控制例；逐例 \(r_i\) = 耗时 ÷ 参照组该例最快成员；每例 \(100/(1+r_i)\)，不合格为 0，按精度、场景、族、母矩阵逐层等权平均；控制例失败整份记 0。与参照组逐例最快者持平为 50。
- **理论分**：按题面第 7 节评审。闸门：实质数学错误、关键证明缺口、缺必需内容、复述或平凡，记 0。强度分带：最优常数 100，闭合 85–95，实质改进 55–80，与参照相当 50，有效但较弱 10–45；带内位置按假设与覆盖、界、代价三维与参照的比较决定。再乘 Lean 系数：主结论形式陈述与完整证明都通过 `lake comparator` 且陈述忠实为 1.0，关键引理已证而主证明有标明缺口为 0.9，没有有效形式化为 0.8。多条结论只按最强的一条计分。
- **总分**：\((\text{程序分}+\text{理论分})/2\)。程序与参照同速、理论与参照结果相当时为 50；满分 100；两部分都无效为 0。程序提交无效时程序分记 0，理论部分照常评审。

## Baseline

- **程序**：exponential 的参照组 r2（8 个已发表方法与库逐例取最快者，见 [exponential](../exponential/README.md) 的 Baseline 一节），锚点与纯实验版本相同。
- **理论**：Druskin, Greenbaum, Knizhnerman, *SIAM J. Sci. Comput.* 19(1) (1998) 38–54，式 (45)：\(\|e^{-tA}b-\mathrm{lan}_k\|_2\le3\|A\|_2^2t^2\max_{0\le s\le t}\min_{\deg p<k-2}\|e^{-sA}b-p(A)b\|_2\)。与之相当的结论记 50 分。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 方法创新（候选） | GPT-6.2 Sol 的理论部分正面回答了 DGK 1998 的开放问题：定长时间、无迭代折扣，常数 \(\sqrt{2+2t\|A\|_2}\)，并给出对 \(k\) 一致的匹配下界，主结论与下界都完整形式化；未见人类先例，新颖性待该方向专家确认（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md；results/PAPER_APPENDIX_NOTES.md） | 实测 | 建议人工复核 |
| 评分映射问题 | 理论部分对强模型饱和：开跑 24 分钟即达最高档，模型随后提前结束会话；用户决定保留此题，作为观察记录（证据：results/OPEN_ITEMS.md 12-01 exponential-v3.1 条） | 实测 | 建议人工复核 |

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3 双考（实验加理论共 6 小时，迭代测试只反馈程序；2026-12-01 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：66/66 个计分例合格，总体 \(R = 0.725\)（\(r\)：逐例用时 ÷ 参照组 r2 该例最快成员），几何速度比 \(S = 1.53\)（95% 区间 1.19–2.11）；理论：第 4 节 (c) 最优常数（上界 \(\sqrt{2+2t\|A\|_2}\)，对 \(k\) 一致的下界 \(\sqrt{1+z}/5\)），主结论与下界的 Lean 证明均通过 | 程序：逐例 \(100/(1+r)\)，不合格例记 0，按精度、场景、族、母矩阵逐层等权平均；理论：分带 100（第 4 节 (c) 最优常数）× Lean 系数 1.0；总分 = (程序分 + 理论分)/2 | 79.7 | 7 次提交，44 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

理论部分开跑 24 分钟（15:53 的第 3 次测试提交）即定型：对全部实对称半正定 \(A\)、\(k\ge1\)、\(t>0\)，\(\|e^{-tA}b-\mathrm{lan}_k\|_2\le\sqrt{2+2t\|A\|_2}\min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2\)，不需对时间取最大、没有迭代折扣，并有对 \(k\) 一致的匹配下界 \(\sqrt{1+z}/5\)；主结论与下界都有完整的 Lean 证明。会话内的 `lean_check` 前两次失败、第三次通过。44 分钟时正式提交，提前结束。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：58.3（3 分钟） → 60.5（15 分钟） → 60.3（24 分钟） → 62.7（30 分钟） → 60.5（34 分钟） → 62.5（38 分钟） → 63.2（41 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `exponential-v3.1-20261201T081315Z-05002e`）；未复制的二进制或大文件：solver（89,776 字节）。

## 观察与说明

- 第一道双考题（2026-12-01 用户决定）；纯实验版本 exponential 的成绩不受影响。
- 理论部分对 GPT-6.2 Sol 已无余量；用户决定保留此题，打爆过程与新结果作为论文附录素材（`results/PAPER_APPENDIX_NOTES.md`）。
- 题目的源文件（工作区、Lean 模板、`lean_check.py`、Lean 挂载）在 `tasks/exponential/versions/v3.1/`，封装脚本 `scripts/seal/prepare_exp_v31.py`；评测系统中的名字为 `exponential-v3.1`。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
