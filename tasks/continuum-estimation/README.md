# continuum-estimation

给出 4–5 个正离散步长上的数值结果，估计步长趋于 0 时的极限值；每例 60 秒，按相对误差的批量平均计分。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v1/`，题面 `versions/v1/statement.md` |
| `references/` | 参照实现（现行路径见下文；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `continuum-estimation` | 出题人 1.0.1，移植到 x86-64，本机重测锚点（当前版本） |

## 题目背景

数值计算常在若干离散步长上给出近似值，需要外推到连续极限（Richardson 外推）。收敛阶未知、网格不均匀时，经典的一阶外推误差较大；概率外推（如基于高斯过程的 GRE）对收敛阶和误差结构建模，能更稳健地估计极限。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v1/statement.md |
| 公开开发材料 | 公开包 task/environment/public（8 个例子含真值，给模型，也是 public 反馈集） |
| 私有测试集 | 维护包 task/tests/private（primary 60 例、audit 15 例，只在内部机器） |
| 评测器 | 维护包 task/tests/grade.py（移植改动见 versions/v1/task.json）；arena/operator_drivers/continuum.py |
| 参照实现 | 维护包 operator/references/zero（0 分）、five（50 分） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 8 个公开例子（public/dev，含真值） |
| public（不给，反馈用） | 15 个不发给模型的反馈例（60 个 primary 例按真值排序每 4 个取 1，正式计分只用其余 45 例；2026-11-26 前为与样例相同的 8 例） |
| 反馈分类 | 不分类，只报总计 |

## 评测依据

- **输入**：x、y 两个等长数组（4 或 5 个值，x 为不同的正数，未排序）。
- **正式集**：45 例。原 60 个 primary 例按真值排序每 4 个取 1 的 15 例，自 2026-11-26 起改作迭代设置的留出反馈集（此前反馈用的是工作区里带真值的 8 个样例，正式集为全部 60 例）；另有 15 例不利情形只作诊断，不计分。
- **资源**：每例全新受限进程（Landlock + seccomp），1 CPU、2 GiB 内存 + 2 GiB swap、60 秒墙钟（含启动）。
- **有效性**：任一例输出无效、缺失、超时或失败，整份提交记 0 分。
- **原始指标**：每例 \(|z-t|/\max(1,|t|)\)，45 例等权平均得 \(E\)。
- **换算**：一阶 Richardson 的误差为 \(U\)、GRE（参照 r2，2026-11-30 起）为 \(W\)：\(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\)。

## Baseline

| 参照 | 方法 | 整批损失（45 例） | 记分 |
| --- | --- | --- | --- |
| 弱参照 | 一阶 Richardson（最小两个步长） | 0.0176266 | 0 |
| 强参照 r2 | GRE（Oates 等 2024），网格在 23 个公开例上调过：收敛阶与长度尺度网格不变，只保留 Matérn 5/2 与高斯两个光滑核 | 0.00151877 | 50 |

本机评测核在 45 个计分例上实测（2026-11-30）。选择规则与调参记录见 `tasks/continuum-estimation/references/r2/`；出题人原网格（r1，四个核）为 0.00160119，旧分数留档为各格的 `score.gre-r1.json`。

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起） · 新生成器（每例结构随机，样例、留出反馈与计分集同分布），2026-12-14 全部模型跑齐后替代原版本

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | 对数损失 \(E = 6.5654\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 7.1 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.0 | 44 分钟 | [`v2/gpt-6.2-sol-single-2/`](solutions/v6.3/v2/gpt-6.2-sol-single-2/) |
| GPT-6.2 Sol | 迭代 | 对数损失 \(E = 6.4730\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 4.0 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.6 | 11 次提交，72 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | 对数损失 \(E = 6.6076\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 3.0 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 55.7 | 55 分钟 | [`v2/gpt-6-astra-single-1/`](solutions/v6.3/v2/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | 对数损失 \(E = 6.4533\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 5.5 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.7 | 15 次提交，164 分钟 | [`v2/gpt-6-astra-iterative-1/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | 对数损失 \(E = 6.5639\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 4.8 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.0 | 58 分钟 | [`v2/gpt-6.1-sol-single-1/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | 对数损失 \(E = 6.5398\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 1.7 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.1 | 18 次提交，160 分钟 | [`v2/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | 对数损失 \(E = 6.7454\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 2.3 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 54.8 | 34 分钟 | [`v2/claude-opus-5-5-single-1/`](solutions/v6.3/v2/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | 对数损失 \(E = 6.6029\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 0.8 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 55.7 | 19 次提交，167 分钟 | [`v2/claude-opus-5-5-iterative-1/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | 对数损失 \(E = 7.5839\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 2.3 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.0 | 53 分钟 | [`v2/hy4-single-1/`](solutions/v6.3/v2/hy4-single-1/) |
| Hunyuan 4 | 迭代 | 对数损失 \(E = 6.8869\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 1.5 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.8 | 41 次提交，208 分钟 | [`v2/hy4-iterative-1/`](solutions/v6.3/v2/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | 对数损失 \(E = 7.6031\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 3.4 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 45.4 | 23 分钟 | [`v2/qwen4-max-single-1/`](solutions/v6.3/v2/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | 对数损失 \(E = 6.9370\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 1.1 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.5 | 19 次提交，88 分钟 | [`v2/qwen4-max-iterative-1/`](solutions/v6.3/v2/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | 对数损失 \(E = 7.5229\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 0.6 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 47.9 | 33 分钟 | [`v2/qwen3.8-max-0902-single-1/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | 无效提交（256 of 256 cases failed; first case_000: invalid_output missing output.json） | 任一用例失败或提交检查未通过记 0 | 0.0 | 10 次提交，172 分钟 | [`v2/qwen3.8-max-0902-iterative-1/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/) |
| MiniMax M3.1 Flash | 单轮 | 对数损失 \(E = 7.5754\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 9.8 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.2 | 60 分钟 | [`v2/minimax-m3.1-flash-single-1/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | 对数损失 \(E = 7.6994\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 6.2 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.4 | 6 次提交，192 分钟 | [`v2/minimax-m3.1-flash-iterative-1/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v2/glm-5.4-single-1/`](solutions/v6.3/v2/glm-5.4-single-1/) |
| GLM-5.4 | 迭代 | 对数损失 \(E = 7.5292\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 3.8 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 47.7 | 4 次提交，192 分钟 | [`v2/glm-5.4-iterative-1/`](solutions/v6.3/v2/glm-5.4-iterative-1/) |
| GLM-5.3 | 单轮 | 对数损失 \(E = 7.5799\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 1.2 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.1 | 22 分钟 | [`v2/glm-5.3-single-1/`](solutions/v6.3/v2/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | 对数损失 \(E = 7.3601\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 3.4 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 50.6 | 4 次提交，144 分钟 | [`v2/glm-5.3-iterative-1/`](solutions/v6.3/v2/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v2/intern-s2-single-1/`](solutions/v6.3/v2/intern-s2-single-1/) |
| Intern S2 | 迭代 | 对数损失 \(E = 7.8724\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 0.6 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 37.1 | 0 次提交，78 分钟 | [`v2/intern-s2-iterative-1/`](solutions/v6.3/v2/intern-s2-iterative-1/) |
| MiniMax M4 | 单轮 | 对数损失 \(E = 7.4005\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 6.3 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 50.4 | 30 分钟 | [`v2/minimax-m4-single-1/`](solutions/v6.3/v2/minimax-m4-single-1/) |
| MiniMax M4 | 迭代 | 对数损失 \(E = 7.1169\)（逐例误差 \(|z-t|/\max(1,|t|)\) 截断到 \([10^{-12}, 1]\) 后 log10 的均值加 12），256 例，单例最长 1.1 秒（一阶 Richardson：\(U = 9.0734\)，GRE 参照 r3（68 个配置中按公开数据选定）：\(W = 7.4536\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.3 | 7 次提交，147 分钟 | [`v2/minimax-m4-iterative-1/`](solutions/v6.3/v2/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

第 1 次是在加难前的抽样上做的试跑，已作废；本格为加难重抽后的第 2 次试跑。

源码 [`solutions/v6.3/v2/gpt-6.2-sol-single-2/source/`](solutions/v6.3/v2/gpt-6.2-sol-single-2/source/)（提交 `continuum-estimation-v2-20261203T055111Z-a1886d`）。

### GPT-6.2 Sol（迭代，v6.3）

public 分数随测试提交：54.4（7 分钟） → 54.9（11 分钟） → 54.9（16 分钟） → 55.2（20 分钟） → 55.2（24 分钟） → 55.4（30 分钟） → 55.3（35 分钟） → 55.5（41 分钟） → 55.3（48 分钟） → 55.5（55 分钟） → 55.4（63 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T100448Z-eef7b5`）。

### GPT-6 Astra（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6-astra-single-1/source/`](solutions/v6.3/v2/gpt-6-astra-single-1/source/)（提交 `continuum-estimation-v2-20261203T071831Z-55bbd6`）。

### GPT-6 Astra（迭代，v6.3）

public 分数随测试提交：53.9（10 分钟） → 54.9（16 分钟） → 54.8（22 分钟） → 54.9（30 分钟） → 54.6（38 分钟） → 23.9（50 分钟） → 55.0（58 分钟） → 55.0（64 分钟） → 55.2（78 分钟） → 55.2（86 分钟） → 55.2（96 分钟） → 55.2（108 分钟） → 55.6（122 分钟） → 55.7（139 分钟） → 55.7（154 分钟）

源码 [`solutions/v6.3/v2/gpt-6-astra-iterative-1/source/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T124908Z-12f513`）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/source/)（提交 `continuum-estimation-v2-20261203T071842Z-51c638`）。

### GPT-6.1 Sol（迭代，v6.3）

public 分数随测试提交：54.7（11 分钟） → 54.6（19 分钟） → 54.2（29 分钟） → 55.3（40 分钟） → 54.7（47 分钟） → 55.3（52 分钟） → 55.5（56 分钟） → 54.7（63 分钟） → 55.2（78 分钟） → 55.5（91 分钟） → 55.5（96 分钟） → 54.7（103 分钟） → 55.5（112 分钟） → 54.6（118 分钟） → 55.5（123 分钟） → 55.3（133 分钟） → 55.4（148 分钟） → 55.5（155 分钟）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T131607Z-b66c9e`）；未复制的二进制或大文件：native.so（110,904 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v2/claude-opus-5-5-single-1/source/`](solutions/v6.3/v2/claude-opus-5-5-single-1/source/)（提交 `continuum-estimation-v2-20261203T065547Z-511c8b`）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：53.2（12 分钟） → 53.3（48 分钟） → 0.0（57 分钟） → 54.0（78 分钟） → 53.1（92 分钟） → 54.2（97 分钟） → 53.9（102 分钟） → 54.1（107 分钟） → 54.5（111 分钟） → 54.5（117 分钟） → 54.4（121 分钟） → 54.2（123 分钟） → 54.5（126 分钟） → 54.3（128 分钟） → 54.5（133 分钟） → 54.3（141 分钟） → 54.4（145 分钟） → 54.5（157 分钟） → 54.5（163 分钟）

源码 [`solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T134134Z-f9c02f`）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v2/hy4-single-1/source/`](solutions/v6.3/v2/hy4-single-1/source/)（提交 `continuum-estimation-v2-20261203T074843Z-49162b`）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：44.8（12 分钟） → 0.4（16 分钟） → 48.9（42 分钟） → 41.9（48 分钟） → 46.7（53 分钟） → 48.9（56 分钟） → 48.8（61 分钟） → 46.8（64 分钟） → 49.3（69 分钟） → 49.8（75 分钟） → 50.2（78 分钟） → 51.3（81 分钟） → 51.6（86 分钟） → 51.6（90 分钟） → 51.6（95 分钟） → 51.6（100 分钟） → 51.7（105 分钟） → 51.0（108 分钟） → 51.1（113 分钟） → 52.5（117 分钟） → 52.0（121 分钟） → 51.9（125 分钟） → 52.4（129 分钟） → 52.8（134 分钟） → 52.8（138 分钟） → 51.9（142 分钟） → 52.9（146 分钟） → 53.1（150 分钟） → 53.1（154 分钟） → 53.0（158 分钟） → 53.0（162 分钟） → 50.9（166 分钟） → 53.0（170 分钟） → 53.0（174 分钟） → 53.0（178 分钟） → 52.9（182 分钟） → 53.1（186 分钟） → 53.1（192 分钟） → 53.2（196 分钟） → 52.0（200 分钟） → 53.2（204 分钟）

源码 [`solutions/v6.3/v2/hy4-iterative-1/source/`](solutions/v6.3/v2/hy4-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T161737Z-5960bd`）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen4-max-single-1/source/`](solutions/v6.3/v2/qwen4-max-single-1/source/)（提交 `continuum-estimation-v2-20261203T074159Z-b71672`）。

### Qwen4 Max（迭代，v6.3）

public 分数随测试提交：51.5（16 分钟） → 51.5（20 分钟） → 51.3（24 分钟） → 51.7（30 分钟） → 51.6（33 分钟） → 51.8（36 分钟） → 51.5（40 分钟） → 51.7（43 分钟） → 52.0（47 分钟） → 52.0（50 分钟） → 52.0（54 分钟） → 52.3（59 分钟） → 52.1（63 分钟） → 52.2（66 分钟） → 52.1（70 分钟） → 52.3（72 分钟） → 52.3（76 分钟） → 52.3（80 分钟） → 52.3（84 分钟）

源码 [`solutions/v6.3/v2/qwen4-max-iterative-1/source/`](solutions/v6.3/v2/qwen4-max-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T150931Z-8e3421`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/)（提交 `continuum-estimation-v2-20261203T075210Z-5809c1`）。

### Qwen3.8 Max（迭代，v6.3）

public 分数随测试提交：0.0（95 分钟） → 0.0（115 分钟） → 0.0（125 分钟） → 0.0（128 分钟） → 0.0（131 分钟） → 0.0（137 分钟） → 0.0（142 分钟） → 0.0（149 分钟） → 0.0（159 分钟） → 0.0（167 分钟）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/)（提交 `continuum-estimation-v2-20261204T055738Z-552114`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/)（提交 `continuum-estimation-v2-20261203T084206Z-1e789c`）。

### MiniMax M3.1 Flash（迭代，v6.3）

public 分数随测试提交：—（111 分钟） → —（129 分钟） → 38.0（155 分钟） → 37.7（163 分钟） → 37.7（171 分钟） → 37.7（186 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T183431Z-73831a`）。

### GLM-5.4（单轮，v6.3）

源码 [`solutions/v6.3/v2/glm-5.4-single-1/source/`](solutions/v6.3/v2/glm-5.4-single-1/source/)（提交 `continuum-estimation-v2-20261203T084851Z-bbb60e`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### GLM-5.4（迭代，v6.3）

public 分数随测试提交：0.4（35 分钟） → 43.7（82 分钟） → 45.6（125 分钟） → 45.6（185 分钟）

源码 [`solutions/v6.3/v2/glm-5.4-iterative-1/source/`](solutions/v6.3/v2/glm-5.4-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T182111Z-5a6b09`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v2/glm-5.3-single-1/source/`](solutions/v6.3/v2/glm-5.3-single-1/source/)（提交 `continuum-estimation-v2-20261203T091341Z-9d49c0`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：50.4（47 分钟） → 50.5（61 分钟） → 50.1（100 分钟） → 50.1（135 分钟）

源码 [`solutions/v6.3/v2/glm-5.3-iterative-1/source/`](solutions/v6.3/v2/glm-5.3-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T184136Z-065c51`）。

### Intern S2（单轮，v6.3）

源码 [`solutions/v6.3/v2/intern-s2-single-1/source/`](solutions/v6.3/v2/intern-s2-single-1/source/)（提交 `continuum-estimation-v2-20261203T094855Z-7f3983`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

源码 [`solutions/v6.3/v2/intern-s2-iterative-1/source/`](solutions/v6.3/v2/intern-s2-iterative-1/source/)（提交 `continuum-estimation-v2-20261203T193854Z-b88f33`）。

### MiniMax M4（单轮，v6.3）

源码 [`solutions/v6.3/v2/minimax-m4-single-1/source/`](solutions/v6.3/v2/minimax-m4-single-1/source/)（提交 `continuum-estimation-v2-20261210T130039Z-23b31e`）。

### MiniMax M4（迭代，v6.3）

public 分数随测试提交：42.3（48 分钟） → 49.2（82 分钟） → 50.1（100 分钟） → 50.0（113 分钟） → 50.9（117 分钟） → 51.1（124 分钟） → 50.9（143 分钟）

源码 [`solutions/v6.3/v2/minimax-m4-iterative-1/source/`](solutions/v6.3/v2/minimax-m4-iterative-1/source/)（提交 `continuum-estimation-v2-20261210T174918Z-24984f`）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![continuum-estimation test-time scale](../../dashboard/assets/scale/continuum-estimation.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 10（10 / 10） | 3 | 70.2 | 70.9 | 70.9 | 70.9 | 70.9 | 70.0 | 70.9 |
| GPT-6 Astra | 12（12 / 12） | 8 | 72.1 | 67.0 | 67.0 | 67.0 | 67.0 | 64.0 | 67.0 |
| GPT-6.1 Sol | 37（37 / 37） | 4 | 53.8 | 67.4 | 66.5 | 68.6 | 66.8 | 63.9 | 66.8 |
| Claude Opus 5.5 | 7（7 / 7） | 10 | 43.6 | 43.6 | 43.6 | 43.6 | 43.6 | 39.9 | 43.6 |
| Hunyuan 4 | 31（31 / 31） | 54 | 64.0 | 64.0 | 55.8 | 49.8 | 49.8 | 38.8 | 49.8 |
| Qwen4 Max | 30（30 / 30） | 16 | 48.5 | 46.4 | 46.0 | 46.0 | 46.0 | 43.1 | 46.0 |
| Qwen3.8 Max | 9（9 / 9） | 93 | 30.6 | 0.0 | 44.4 | 45.2 | 45.2 | 26.1 | 45.2 |
| GLM-5.4 | 8（8 / 8） | 81 | 0.0 | 0.0 | 48.4 | 48.8 | 49.4 | 25.7 | 49.4 |
| GLM-5.3 | 13（13 / 13） | 13 | 35.5 | 0.0 | 49.4 | 40.1 | 40.1 | 30.1 | 40.1 |
| MiniMax M3.1 Flash | 14（14 / 14） | 53 | 33.4 | 33.4 | 33.0 | 30.4 | 30.4 | 24.8 | 30.4 |
| Intern S2 | 4（4 / 4） | 156 | 0.0 | 0.0 | 0.0 | 0.0 | 19.8 | 4.5 | 19.8 |

- 本题此后换了参照：快照分按现行参照的锚点由原始误差重算，与正式成绩一致。

数据更新于 2026-12-14 22:19；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | 损失 \(E = 0.000961162\)，45 例，单例最长 1.0 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 68.4 | 12 分钟 | [`gpt-6.2-sol-single-1/`](solutions/v6.3/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | 损失 \(E = 0.000883508\)，45 例，单例最长 0.2 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 70.9 | 10 次提交，12 分钟 | [`gpt-6.2-sol-iterative-2/`](solutions/v6.3/gpt-6.2-sol-iterative-2/) |
| GPT-6 Astra | 单轮 | 损失 \(E = 0.000841913\)，45 例，单例最长 2.3 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 72.3 | 44 分钟 | [`gpt-6-astra-single-1/`](solutions/v6.3/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | 损失 \(E = 0.00100268\)，45 例，单例最长 2.5 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 67.0 | 12 次提交，47 分钟 | [`gpt-6-astra-iterative-2/`](solutions/v6.3/gpt-6-astra-iterative-2/) |
| GPT-6.1 Sol | 单轮 | 损失 \(E = 0.000876169\)，45 例，单例最长 9.1 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 71.2 | 49 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | 损失 \(E = 0.00100846\)，45 例，单例最长 1.8 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 66.8 | 37 次提交，211 分钟 | [`gpt-6.1-sol-iterative-2/`](solutions/v6.3/gpt-6.1-sol-iterative-2/) |
| Claude Opus 5.5 | 单轮 | 损失 \(E = 0.00600676\)，45 例，单例最长 1.3 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 36.1 | 24 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | 损失 \(E = 0.00359067\)，45 例，单例最长 0.5 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 43.6 | 7 次提交，65 分钟 | [`claude-opus-5-5-iterative-2/`](solutions/v6.3/claude-opus-5-5-iterative-2/) |
| Hunyuan 4 | 单轮 | 损失 \(E = 0.00085626\)，45 例，单例最长 1.5 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 71.8 | 51 分钟 | [`hy4-single-1/`](solutions/v6.3/hy4-single-1/) |
| Hunyuan 4 | 迭代 | 损失 \(E = 0.00159891\)，45 例，单例最长 7.7 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 49.8 | 31 次提交，180 分钟 | [`hy4-iterative-2/`](solutions/v6.3/hy4-iterative-2/) |
| Qwen4 Max | 单轮 | 损失 \(E = 0.000985423\)，45 例，单例最长 0.8 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 67.6 | 21 分钟 | [`qwen4-max-single-1/`](solutions/v6.3/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | 损失 \(E = 0.00280131\)，45 例，单例最长 0.7 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.0 | 30 次提交，83 分钟 | [`qwen4-max-iterative-2/`](solutions/v6.3/qwen4-max-iterative-2/) |
| Qwen3.8 Max | 单轮 | 无效提交（45 of 45 cases failed; first case_002: README.md and run.sh are required） | 任一用例无效、缺失、超时或失败记 0 | 0.0 | 60 分钟 | [`qwen3.8-max-0902-single-1/`](solutions/v6.3/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | 损失 \(E = 0.00306695\)，45 例，单例最长 2.1 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 45.2 | 9 次提交，177 分钟 | [`qwen3.8-max-0902-iterative-3/`](solutions/v6.3/qwen3.8-max-0902-iterative-3/) |
| MiniMax M3.1 Flash | 单轮 | 损失 \(E = 0.00329319\)，45 例，单例最长 1.3 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 44.5 | 60 分钟 | [`minimax-m3.1-flash-single-1/`](solutions/v6.3/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | 损失 \(E = 0.0078232\)，45 例，单例最长 0.6 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 30.4 | 14 次提交，157 分钟 | [`minimax-m3.1-flash-iterative-2/`](solutions/v6.3/minimax-m3.1-flash-iterative-2/) |
| GLM-5.4 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`glm-5.4-single-3/`](solutions/v6.3/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | 损失 \(E = 0.00169627\)，45 例，单例最长 0.5 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 49.4 | 8 次提交，230 分钟 | [`glm-5.4-iterative-3/`](solutions/v6.3/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | 损失 \(E = 0.00382412\)，45 例，单例最长 2.3 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.8 | 39 分钟 | [`glm-5.3-single-1/`](solutions/v6.3/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | 损失 \(E = 0.00470498\)，45 例，单例最长 4.4 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 40.1 | 13 次提交，162 分钟 | [`glm-5.3-iterative-1/`](solutions/v6.3/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`intern-s2-single-1/`](solutions/v6.3/intern-s2-single-1/) |
| Intern S2 | 迭代 | 损失 \(E = 0.0112537\)，45 例，单例最长 0.2 秒（一阶 Richardson：\(U = 0.0176266\)，GRE 参照 r2（只保留两个光滑核）：\(W = 0.00151877\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 19.8 | 4 次提交，213 分钟 | [`intern-s2-iterative-1/`](solutions/v6.3/intern-s2-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/gpt-6.2-sol-single-1/source/`](solutions/v6.3/gpt-6.2-sol-single-1/source/)（提交 `continuum-estimation-20261120T074711Z-5ceaf6`）。

### GPT-6.2 Sol（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：78.0（3 分钟） → 75.4（4 分钟） → 74.5（4 分钟） → 76.2（6 分钟） → 79.5（7 分钟） → 78.5（8 分钟） → 79.3（8 分钟） → 79.5（9 分钟） → 76.9（10 分钟） → 79.5（12 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/gpt-6.2-sol-iterative-2/source/)（提交 `continuum-estimation-20261126T100955Z-1fdab2`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/gpt-6-astra-single-1/source/`](solutions/v6.3/gpt-6-astra-single-1/source/)（提交 `continuum-estimation-20261121T174536Z-f8cfee`）。

### GPT-6 Astra（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：77.2（8 分钟） → 75.5（10 分钟） → 66.3（11 分钟） → 62.8（15 分钟） → 76.3（17 分钟） → 77.0（20 分钟） → 69.0（22 分钟） → 77.5（28 分钟） → 74.6（31 分钟） → 75.9（34 分钟） → 76.3（37 分钟） → 77.5（45 分钟）

源码 [`solutions/v6.3/gpt-6-astra-iterative-2/source/`](solutions/v6.3/gpt-6-astra-iterative-2/source/)（提交 `continuum-estimation-20261126T104403Z-50c968`）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `continuum-estimation-20261117T100054Z-6bbc6f`）。

### GPT-6.1 Sol（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：85.6（4 分钟） → 70.6（7 分钟） → 75.3（10 分钟） → 75.9（13 分钟） → 84.3（15 分钟） → 84.8（17 分钟） → 85.1（19 分钟） → 87.1（21 分钟） → 75.1（22 分钟） → 82.0（27 分钟） → 78.8（28 分钟） → 76.1（30 分钟） → 87.6（32 分钟） → 83.6（35 分钟） → 83.6（37 分钟） → 80.4（39 分钟） → 88.2（41 分钟） → 88.2（43 分钟） → 78.8（45 分钟） → 88.2（53 分钟） → 86.0（55 分钟） → 88.5（63 分钟） → 88.5（66 分钟） → 87.8（70 分钟） → 88.5（73 分钟） → 88.5（79 分钟） → 89.5（85 分钟） → 89.5（89 分钟） → 83.4（96 分钟） → 89.5（102 分钟） → 89.0（110 分钟） → 89.6（126 分钟） → 89.6（131 分钟） → 88.4（150 分钟） → 89.6（181 分钟） → 89.1（187 分钟） → 89.6（200 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-2/source/`](solutions/v6.3/gpt-6.1-sol-iterative-2/source/)（提交 `continuum-estimation-20261126T132814Z-413d90`）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/claude-opus-5-5-single-1/source/`](solutions/v6.3/claude-opus-5-5-single-1/source/)（提交 `continuum-estimation-20261117T055656Z-ee456a`）。

### Claude Opus 5.5（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：77.7（10 分钟） → 70.6（28 分钟） → 75.1（36 分钟） → 73.8（39 分钟） → 75.2（48 分钟） → 77.7（60 分钟） → 77.7（62 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/claude-opus-5-5-iterative-2/source/)（提交 `continuum-estimation-20261126T111510Z-68175b`）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/hy4-single-1/source/`](solutions/v6.3/hy4-single-1/source/)（提交 `continuum-estimation-20261117T075924Z-1e478f`）。

### Hunyuan 4（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：76.7（54 分钟） → 70.8（58 分钟） → 76.7（60 分钟） → 0.0（63 分钟） → 76.1（80 分钟） → 64.5（85 分钟） → 76.0（101 分钟） → 76.7（104 分钟） → 77.6（110 分钟） → 83.9（114 分钟） → 87.8（116 分钟） → 82.9（119 分钟） → 89.1（122 分钟） → 87.0（124 分钟） → 83.8（127 分钟） → 88.4（129 分钟） → 86.9（131 分钟） → 79.9（133 分钟） → 88.9（137 分钟） → 88.1（140 分钟） → 89.1（143 分钟） → 89.8（146 分钟） → 88.7（148 分钟） → 89.1（149 分钟） → 89.4（151 分钟） → 89.8（154 分钟） → 89.8（158 分钟） → 86.3（161 分钟） → 87.9（164 分钟） → 89.8（171 分钟） → 89.5（174 分钟）

源码 [`solutions/v6.3/hy4-iterative-2/source/`](solutions/v6.3/hy4-iterative-2/source/)（提交 `continuum-estimation-20261126T134345Z-0c1b82`）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen4-max-single-1/source/`](solutions/v6.3/qwen4-max-single-1/source/)（提交 `continuum-estimation-20261125T114010Z-b10c67`）。

### Qwen4 Max（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：46.6（16 分钟） → 48.1（25 分钟） → 49.1（35 分钟） → 48.4（38 分钟） → 48.8（43 分钟） → 49.1（46 分钟） → 48.9（47 分钟） → 49.1（49 分钟） → 49.0（50 分钟） → 48.9（55 分钟） → 48.7（58 分钟） → 49.1（60 分钟） → 49.5（60 分钟） → 49.7（62 分钟） → 49.8（64 分钟） → 49.5（65 分钟） → 49.9（66 分钟） → 49.7（68 分钟） → 49.9（69 分钟） → 49.7（70 分钟） → 49.8（71 分钟） → 49.9（72 分钟） → 49.8（73 分钟） → 49.9（74 分钟） → 49.8（76 分钟） → 49.9（77 分钟） → 49.8（78 分钟） → 49.8（80 分钟） → 49.8（80 分钟） → 49.8（82 分钟）

源码 [`solutions/v6.3/qwen4-max-iterative-2/source/`](solutions/v6.3/qwen4-max-iterative-2/source/)（提交 `continuum-estimation-20261126T123834Z-306b3e`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/qwen3.8-max-0902-single-1/source/)（提交 `continuum-estimation-20261117T074044Z-58fc7f`）。

### Qwen3.8 Max（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 3 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：72.9（93 分钟） → 70.4（117 分钟） → 76.1（137 分钟） → 77.3（145 分钟） → 80.4（150 分钟） → 80.4（157 分钟） → 80.2（166 分钟） → 80.2（172 分钟） → 80.2（175 分钟）

源码 [`solutions/v6.3/qwen3.8-max-0902-iterative-3/source/`](solutions/v6.3/qwen3.8-max-0902-iterative-3/source/)（提交 `continuum-estimation-20261126T153554Z-33fe8e`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/minimax-m3.1-flash-single-1/source/)（提交 `continuum-estimation-20261125T124448Z-5009de`）。

### MiniMax M3.1 Flash（迭代，v6.3）

此前尝试的测试反馈用的是工作区里带真值的 8 个样例（迭代中最后一次 public 82–97 分，私有 23–73 分）；11-26 起 60 个 primary 例按真值排序每 4 个取 1 作为不发给模型的反馈集（15 例），正式计分用其余 45 例，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：73.4（53 分钟） → 75.5（80 分钟） → 73.5（96 分钟） → 75.8（101 分钟） → 77.6（110 分钟） → 76.5（112 分钟） → 77.7（115 分钟） → 77.2（116 分钟） → 77.1（120 分钟） → 77.6（124 分钟） → 77.6（127 分钟） → 75.8（133 分钟） → 77.6（137 分钟） → 77.5（148 分钟）

源码 [`solutions/v6.3/minimax-m3.1-flash-iterative-2/source/`](solutions/v6.3/minimax-m3.1-flash-iterative-2/source/)（提交 `continuum-estimation-20261126T160500Z-74c5e9`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/glm-5.4-single-3/source/`](solutions/v6.3/glm-5.4-single-3/source/)（提交 `continuum-estimation-20261201T172538Z-086c97`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

public 分数随测试提交：0.0（81 分钟） → 0.0（109 分钟） → 0.0（113 分钟） → 42.1（118 分钟） → 27.5（142 分钟） → 42.6（171 分钟） → 42.7（194 分钟） → 42.7（221 分钟）

源码 [`solutions/v6.3/glm-5.4-iterative-3/source/`](solutions/v6.3/glm-5.4-iterative-3/source/)（提交 `continuum-estimation-20261202T114806Z-9448ab`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/glm-5.3-single-1/source/`](solutions/v6.3/glm-5.3-single-1/source/)（提交 `continuum-estimation-20261128T160634Z-19e99b`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：76.1（13 分钟） → 77.2（19 分钟） → 77.2（23 分钟） → 0.0（33 分钟） → 0.0（40 分钟） → 70.1（84 分钟） → 68.8（92 分钟） → 72.7（98 分钟） → 73.5（109 分钟） → 72.9（124 分钟） → 74.2（127 分钟） → 77.2（150 分钟） → 77.2（155 分钟）

源码 [`solutions/v6.3/glm-5.3-iterative-1/source/`](solutions/v6.3/glm-5.3-iterative-1/source/)（提交 `continuum-estimation-20261130T081829Z-18bfa5`）。

### Intern S2（单轮，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/intern-s2-single-1/source/`](solutions/v6.3/intern-s2-single-1/source/)（提交 `continuum-estimation-20261118T101203Z-8c0524`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。 11-18 前两次迭代都在约 3 小时时因书生端点按自己的粗估判定上下文超限（HTTP 400，约 910 KB 请求、端点报告约 12 万 token）而退出，Claude Code 在这种单轮长会话中没有压缩；基础设施问题，两次均记未测。11-19 起 Claude Code 自动压缩阈值设为 100000，并由传输层在请求超过 800 KB 时清理最早的工具输出（最近 8 条消息不动），本格为此后的尝试。 出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：85.5（156 分钟） → 86.8（181 分钟） → 86.8（202 分钟） → 86.8（207 分钟）

源码 [`solutions/v6.3/intern-s2-iterative-1/source/`](solutions/v6.3/intern-s2-iterative-1/source/)（提交 `continuum-estimation-20261119T010622Z-44268a`）。

</details>

## 观察与说明

- 原包要求原生 ARM64；本机用同版本（Python 3.11.15 / NumPy 1.26.4 / SciPy 1.12.0）在 x86-64 上重建运行时，评分器只改架构检查，并为 v6.3 反馈加一个由 8 个公开例子组成的 public 分区。
- 出题人说明 1.0.1 未重跑参照；按本仓库约定在本机重跑，强参照与记录相差 0.5%。
- 题面中“开发限 300 秒”一句已去掉，开发时限由协议规定。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
