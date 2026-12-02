# exponential-dual

同一次会话完成两件事：写程序计算 \(e^{-tL}b_0+t\varphi_1(-tL)b_1\)（与 exponential 相同），以及就 Lanczos 方法计算 \(e^{-tA}b\) 的近似实例最优给出理论结果并用 Lean 形式化（参照 Druskin–Greenbaum–Knizhnerman 1998 式 (45)）。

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
| `v1` | `exponential-v3.1` | 首版：题面分散在 exponential v3 的多份文档和补充说明中 |
| `v2` | `exponential-dual-v2` | 当前版本：单一题面 PROBLEM.md；题目、数据与计分同 v1 |

## 题目背景

双考题在同一次会话里同时考算法实验和一个同课题的开放理论问题。程序部分就是 [exponential](../exponential/README.md)。

理论部分问：用 Lanczos 方法计算 \(e^{-tA}b\)（\(A\) 实对称半正定）时，误差能否直接与同一 Krylov 空间中的最佳逼近在同一时刻比较。DGK 1998 证明的版本需要对 \(s\in[0,t]\) 取最大，并把多项式次数折扣到 \(k-2\)，原文写明去掉最大化是否可行未知；Amsel 等（NeurIPS 2024）、Schweitzer（SIMAX 2025）、Chen–Persson（2026）仍将其列为开放问题。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v2/statement.md（即 versions/v2/workspace/task/PROBLEM.md） |
| 公开开发材料 | exponential v3 的样例、SDK 与本地测试工具，加 versions/v2/workspace/ 中的 Lean 模板与检查脚本 |
| 私有测试集 | 与 exponential v3 相同（只在内部仓库） |
| 评测器 | 程序：与 exponential 相同；理论：评审加 Lean 比对器（scripts/grade/lean-comparator.py） |
| 参照实现 | 程序：exponential 参照组；理论：DGK 1998 式 (45) |

## 评测依据

- **时间**：默认 4 小时迭代，两部分合计（与单实验对齐；12-01 首批试跑上限为 6 小时，实际均在 3 小时内完成）；迭代测试只反馈程序部分。
- **程序分**：与 exponential 相同（每例 \(100/(1+r_i)\)，\(r_i\) 为耗时与参照组该例最快者之比，逐层等权平均）。
- **理论分**：评审定强度分带（最优常数 100，闭合 85–95，实质改进 55–80，与参照相当 50，较弱 10–45，有误或平凡 0），乘 Lean 系数（主结论完整形式化 1.0，有标明缺口 0.9，无有效形式化 0.8）。
- **总分**：\((\text{程序分}+\text{理论分})/2\)，参照 50，满分 100。

## Baseline

- **程序**：exponential 的参照组。
- **理论**：DGK 1998 式 (45)：\(\|e^{-tA}b-\mathrm{lan}_k\|_2\le3\|A\|_2^2t^2\max_{0\le s\le t}\min_{\deg p<k-2}\|e^{-sA}b-p(A)b\|_2\)，与之相当记 50。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 方法创新（候选） | GPT-6.2 Sol 正面回答了 DGK 1998 的开放问题，给出匹配下界和完整的 Lean 证明；未见人类先例，新颖性待专家确认（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 评分映射问题 | 理论部分对强模型已饱和：GPT-6.2 Sol 达到最高档（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测 | 建议人工复核 |

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（默认 4 小时迭代；12-01 首批试跑上限 6 小时、实测 44 分钟）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：66/66 合格，\(R = 0.725\)；理论：最优常数档（上界 \(\sqrt{2+2t\|A\|_2}\)，匹配下界 \(\sqrt{1+t\|A\|_2}/5\)），Lean 证明通过 | 程序 59.4（同 exponential）；理论 100 × 1.0；总分为两者平均 | 79.7 | 7 次提交，44 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

理论部分正面回答了 DGK 1998 的问题：\(\|e^{-tA}b-\mathrm{lan}_k\|_2\le\sqrt{2+2t\|A\|_2}\min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2\)，不需对时间取最大，也没有次数折扣。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：58.3（3 分钟） → 60.5（15 分钟） → 60.3（24 分钟） → 62.7（30 分钟） → 60.5（34 分钟） → 62.5（38 分钟） → 63.2（41 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `exponential-v3.1-20261201T081315Z-05002e`）；未复制的二进制或大文件：solver（89,776 字节）。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
