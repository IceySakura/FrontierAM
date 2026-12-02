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

- **时间**：默认 4 小时迭代，两部分合计（与单实验对齐）；12-01 的首批 4 次试跑上限为 6 小时，实际用时 44 分钟至 5.4 小时，其中 GPT-6.1 Sol（322 分钟）与 Qwen3.8 Max（272 分钟）超过 4 小时；迭代测试只反馈程序部分。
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
| 评分映射问题 | 理论部分对强模型已饱和：GPT-6.2 Sol 达到最高档。题面的带内细则只按三维比较定位，DeepSeek-Flash（线性前因子）与 GPT-6.1 Sol（平方根前因子，另有 \(\varphi_1\) 的同一时刻界与下界）同为 80，分不出 B 维内部的强弱（证据：solutions/v6.3/*/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 参照偏弱 | 程序部分的参照组（exponential r2，8 个人类方法）在刚性网格族上偏弱：diffusion2d、diffusion3d 上几乎所有模型都比参照组逐例最快者快 2–6 倍（中游模型 \(r\approx0.5\)，GPT-6.2 Sol 0.16–0.29），其余 4 族最好的模型也只有 \(r\approx0.8\)–1.0。参照组没有有理（移位求逆）Krylov 方法；11-06 的候选（van den Eshof–Hochbruck 2006）只因一个公开例的误差为门槛的 0.122 倍而落选。按已存逐例用时估算，网格族参照快 4 倍时各模型程序分约降 3.5–5 分，再加 geometric 族约降 7–9 分，排名基本不变。用户决定（12-02）做 r3（加有理成员；12-02 15:52 暂停，尚未开始），完成后程序分按新锚点重算（证据：tasks/exponential/references/candidates/rational/；tasks/exponential-dual/analysis/BASELINE_AND_THEORY_20261202.md） | 实测（用时比）/ 推断（加强后的分数） | 建议人工复核 |

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（12-01 首批试跑，上限 6 小时；现默认 4 小时）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 迭代 | 程序：66/66 合格，\(R = 0.920\)；理论：实质改进档（\(\le\sqrt{1+t\|A\|_2/2}\max_sE_k(s)\)，无次数折扣；另有 \(\varphi_1\) 的同一时刻界与下界），Lean 全部通过 | 程序 53.6（同 exponential）；理论 80 × 1.0；总分为两者平均 | 66.8 | 7 次提交，322 分钟 | [`gpt-6.1-sol-iterative-1/`](solutions/v6.3/gpt-6.1-sol-iterative-1/) |
| Qwen3.8 Max | 迭代 | 程序：55/66 合格（11 例精度不合格）；理论：实质改进档（同一时刻、无次数折扣，无条件常数 \(\cosh(t\|A\|_2/2)\)，证明了的权衡），Lean 验证主定理 | 程序 17.7（同 exponential）；理论 67.5 × 0.9；总分为两者平均 | 39.2 | 4 次提交，272 分钟 | [`qwen3.8-max-0902-iterative-1/`](solutions/v6.3/qwen3.8-max-0902-iterative-1/) |

### GPT-6.1 Sol（迭代，v6.3）

用时 322 分钟，超过现行 4 小时默认。理论：主结论 \(\|e^{-tA}b-\mathrm{lan}_k\|_2\le\sqrt{1+t\|A\|_2/2}\max_{0\le s\le t}E_k(s)\)（Galerkin 能量估计），另对 \(\varphi_1\) 在全类上证明同一时刻界 \(\sqrt{1+t\|A\|_2/2}\,E^{\varphi}_k(t)\) 并给出相差 \(e\) 倍的下界。程序分取 12-02 的重测（第一次测量的前几分钟有未经调度的 Lean 检查同时运行）。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.1-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：43.7（7 分钟） → 51.5（20 分钟） → 52.6（31 分钟） → 55.6（62 分钟） → 55.7（103 分钟） → 57.2（264 分钟） → 57.5（279 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/gpt-6.1-sol-iterative-1/source/)（提交 `exponential-dual-v2-20261201T181636Z-bcf394`）；未复制的二进制或大文件：libsolver.so（77,416 字节）、solver（119,448 字节）。

### Qwen3.8 Max（迭代，v6.3）

用时 272 分钟，超过现行 4 小时默认。理论：同一时刻、无次数折扣的实例相关界 \(\tfrac12(\sqrt{R_m}+1/\sqrt{R_m})\,E_{m-1}\)（\(R_m\) 由 Ritz 值与谱支撑算出），无条件常数 \(\cosh(t\|A\|_2/2)\) 在 \(t\|A\|\) 大时弱于参照；另有 \(k=1\) 的 \(\sqrt{t\|A\|_2}\) 级下界。程序：11 例精度不合格（diffusion3d 与 geometric 的刚性例），程序在时限前约 1 秒自行停止并输出未收敛的结果。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/qwen3.8-max-0902-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：28.1（145 分钟） → 31.3（220 分钟） → 32.3（240 分钟） → 32.3（252 分钟）

源码 [`solutions/v6.3/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/qwen3.8-max-0902-iterative-1/source/)（提交 `exponential-dual-v2-20261201T172457Z-a056f8`）；未复制的二进制或大文件：solver（46,192 字节）、theory/formal/.lake/config/2/lakefile.olean（727,752 字节）、theory/formal/.lake/config/6/lakefile.olean（763,400 字节）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。

![exponential-dual test-time scale](../../dashboard/assets/scale/exponential-dual.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | 300 分钟 | 360 分钟 | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 7（0 / 3） | 3 | — | 59.4 | 59.4 | 59.4 | 59.4 | 59.4 | 59.4 | 59.4 |
| GPT-6.1 Sol | 7（0 / 6） | 7 | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 53.6 | 53.6 |
| Qwen3.8 Max | 4（0 / 3） | 145 | — | 0.0 | 0.0 | 0.0 | 0.0 | 17.7 | 17.7 | 17.7 |
| DeepSeek-Flash | 15（0 / 4） | 54 | — | 0.0 | 0.0 | 38.5 | 38.5 | 38.5 | 38.5 | 38.5 |

- 只画实验（程序）部分：快照按该格提交的程序任务在私有集上评分，规则与正式程序分相同；理论部分不在曲线上，结束处的实心点是该格的程序分。不计入各题平均。
- 只评每个检查点（15、30、60、90、120、180、240、300、360 分钟）时最新的快照；快照不做正式评分中的 CPU 复查。
- 评分进行中：已评 0 / 16 个快照；未评的快照沿用此前最后一个已评快照的分数。

数据更新于 2026-12-02 16:19；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（12-01 试跑，上限 6 小时；题面分散在多份文档中，题目、数据与计分同 v2）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：66/66 合格，\(R = 0.725\)；理论：最优常数档（上界 \(\sqrt{2+2t\|A\|_2}\)，匹配下界 \(\sqrt{1+t\|A\|_2}/5\)），Lean 证明通过 | 程序 59.4（同 exponential）；理论 100 × 1.0；总分为两者平均 | 79.7 | 7 次提交，44 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |
| DeepSeek-Flash | 迭代 | 程序：62/66 合格（4 例精度不合格）；理论：实质改进档（\(\le(1+t\|A\|_2)\max_sE_k(s)\)，无次数折扣），Lean 只验证了条件不等式 | 程序 38.5（同 exponential）；理论 80 × 0.8；总分为两者平均 | 51.3 | 15 次提交，161 分钟 | [`deepseek-flash-iterative-1/`](solutions/v6.3/deepseek-flash-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

理论部分正面回答了 DGK 1998 的问题：\(\|e^{-tA}b-\mathrm{lan}_k\|_2\le\sqrt{2+2t\|A\|_2}\min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2\)，不需对时间取最大，也没有次数折扣。12-02 复核：下界只对 \(k=1\) 证明，数值上每个 \(k\) 的最坏比值都趋于 \(0.638\sqrt{t\|A\|_2}\)。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：58.3（3 分钟） → 60.5（15 分钟） → 60.3（24 分钟） → 62.7（30 分钟） → 60.5（34 分钟） → 62.5（38 分钟） → 63.2（41 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `exponential-v3.1-20261201T081315Z-05002e`）；未复制的二进制或大文件：solver（89,776 字节）。

### DeepSeek-Flash（迭代，v6.3）

理论：由 Duhamel 公式得 误差 \(\le E_k(t)+\beta_{k+1}\int_0^tE_k(s)\,ds\le(1+t\|A\|_2)\max_{0\le s\le t}E_k(s)\)，去掉次数折扣、前因子由平方级降为线性级，仍保留对时间的依赖；Lean 形式陈述把两步核心推导写成前提。程序：经典 Lanczos 加启发式停止；4 例精度不合格都在刚性族的 16 请求会话中，用时远低于时限，是停止判据误判收敛。评审见 [`THEORY_REVIEW.md`](solutions/v6.3/deepseek-flash-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：35.0（54 分钟） → 45.8（66 分钟） → 48.5（71 分钟） → 48.3（74 分钟） → 48.5（91 分钟） → 49.7（104 分钟） → 47.9（108 分钟） → 50.3（113 分钟） → 50.6（120 分钟） → 50.8（125 分钟） → 51.0（129 分钟） → 50.9（137 分钟） → 50.0（143 分钟） → 50.3（150 分钟） → 47.9（155 分钟）

源码 [`solutions/v6.3/deepseek-flash-iterative-1/source/`](solutions/v6.3/deepseek-flash-iterative-1/source/)（提交 `exponential-v3.1-20261201T110024Z-31e8b4`）；未复制的二进制或大文件：solver（55,072 字节）。

</details>

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
