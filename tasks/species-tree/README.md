# species-tree

50 棵互相矛盾的估计基因树、250 个物种、120 秒；数据由我们按标准模拟流程重建并校准到原题的统计量，200 个正式用例。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v3/`，题面 `versions/v3/statement.md` |
| `references/` | 参照实现（现行路径见下文；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `species-tree` | 出题方原版：101 物种、50 例；出题人告知数据有误，暂停 |
| `v2` | `species-tree-v2` | FrontierAM 重建：250 物种、200 例私有 + 50 例公开、每例 180 秒；模拟流程 versions/v2/generation/（当前版本） |
| `v3` | `species-tree-v3` | 协议 v6.3 版本：每例 135 秒；private 96 例、public 反馈 20 例（003–022，不含给模型的 2 个样例；2026-11-26 前为 001–005）；工作区只含 2 个样例（scripts/seal/prepare_v63.py） |

## 题目背景

不同基因的进化历史并不完全相同：祖先种群里的谱系分选不完全（ILS）会让基因树与物种树不一致，短序列又会带来基因树估计误差。系统基因组学的标准做法是“先估计每个基因的树，再汇总成物种树”，代表方法有基于四元组的 ASTRAL、TREE-QMC，以及基于距离的方法。题目考察在大量冲突和噪声下恢复物种树的能力。

**为什么重建**：原版（101 个物种、50 个正式用例）两条参照每例只用 5–7 秒、时限 120 秒，时间预算几乎不起约束；而 50 个用例上一个候选平均误差的标准误折合约 15 分。重建版把物种数扩到 250（强参照每例约 40–70 秒，时间开始真正约束算法），正式用例扩到 200（标准误约减半）。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v3/statement.md |
| 公开开发材料 | versions/v3/data/samples/（给模型的样例）；versions/v3/data/public/（不给模型的反馈集，只在内部仓库） |
| 私有测试集 | versions/v3/data/private/（只在内部仓库） |
| 评测器 | 原包 1.0.1 的批量评测器与沙箱（物种数改为 250，时限 180 秒） |
| 参照实现 | references/r1/（TREE-QMC 3.0.4 不加权 / 加权；锚点 anchors-private.json、anchors-public.json） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 001, 002 |
| public（不给，反馈用） | 20 个反馈用例（003–022；不含样例 001–002） |
| 反馈分类 | 不分类，只报总计 |

## 评测依据

- **输入**：50 行 Newick，每行一棵覆盖 250 个叶子的估计基因树（外群 `0`，内群 `1`–`249`），带枝长和 aBayes 支持度。
- **数据生成**：SimPhy 1.0.2 在多物种溯祖模型下生成物种树和基因树，AliSim 模拟每个基因 200 bp 的序列，IQ-TREE 2.3.6（快速搜索、GTR+G4、aBayes）估计基因树。参数在 101 个物种上校准到原题封签记录的统计量（真基因树不一致度 0.463、基因树估计误差 0.468），模拟数据上两条参照的误差（0.131 / 0.109）与原题锚点（0.128 / 0.108）几乎一致；250 个物种时调整树高使不一致度仍约 0.46。
- **正式集（v3）**：96 个用例；工作区样例 2 个（带真值）；迭代设置的反馈集 20 个（同一组模拟参数、不同种子，不发给模型；2026-11-26 前为 5 个，其中 2 个就是样例）。
- **资源**：每例单核、4 GiB、墙钟 135 秒（v3）。
- **原始指标**：漏掉的真实分裂总数 / (用例数 × 247)，即平均归一化 RF 误差。
- **换算**：与原题相同。设不加权 TREE-QMC 的误差为 \(U\)、加权版为 \(W\)：\(E \ge U\) 记 0 分；\(W \le E < U\) 记 \(50(U-E)/(U-W)\)；\(E < W\) 记 \(100-50E/W\)。
- **评分器**：原题包的批量评分器和沙箱，只把固定的 101 个物种 / 98 个分裂改为 250 / 247。

## Baseline

两条参照与原题相同（TREE-QMC 3.0.4 不加权 / 加权），在本机 4 个评测核上分片实测 200 个正式用例：

| 参照 | 方法 | 漏掉的分裂（/ 49,400） | 批误差 | 记分 | 每例耗时（中位 / 最多） |
| --- | --- | --- | --- | --- | --- |
| 弱参照 | 不加权 TREE-QMC（只用基因树拓扑） | 7,423 | 0.150263 | 0 | 32 / 62.5 秒 |
| 强参照 | 加权 TREE-QMC（按分支支持度和长度加权四元组） | 6,569 | 0.132976 | 50 | 48 / 105.5 秒 |

每例时限 120 秒，两条参照 200/200 例都在时限内；强参照最慢一例离时限只有 12%。

公开开发集（50 例，给模型的公开数据）上两条参照的批误差为 0.158462 / 0.141700，公开集略难于私有集，两条参照的差距相近。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或调参小幅超过参照 | 迭代 52.6（95% 区间 51.3–53.9），确实高于参照，但幅度小；单轮 49.3（39.8–51.2）；迭代比单轮高 1.9–11.9 分。做法与 Weighted ASTRAL 同类（支持度加权四元组、NJ 起点、NNI）。（证据：`scripts/analyze/v63-bootstrap.py`） | 实测 |  |
| 参照不弱 | 更强候选 Weighted ASTRAL（ASTER，文档默认设置）实测更差：E = 0.1896，6/96 例超时；参照 TREE-QMC 加权版保留。（证据：`results/BASELINE_REVIEW.md`） | 实测 |  |
| 题目或数据缺陷（已修复） | v1 原始数据有误（出题人告知），v6.1 成绩基于 v1；v2 起为重建数据。（证据：`tasks/species-tree/README.md`） | 实测 |  |

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | nRF \(E = 0.1259\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.3 | 46 分钟 | [`gpt-6.2-sol-single-1/`](solutions/v6.3/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | nRF \(E = 0.1210\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 54.2 | 10 次提交，50 分钟 | [`gpt-6.2-sol-iterative-2/`](solutions/v6.3/gpt-6.2-sol-iterative-2/) |
| GPT-6 Astra | 单轮 | nRF \(E = 0.1196\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 54.7 | 58 分钟 | [`gpt-6-astra-single-1/`](solutions/v6.3/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | nRF \(E = 0.1298\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 50.8 | 19 次提交，227 分钟 | [`gpt-6-astra-iterative-2/`](solutions/v6.3/gpt-6-astra-iterative-2/) |
| GPT-6.1 Sol | 单轮 | nRF \(E = 0.1323\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 49.3 | 58 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | nRF \(E = 0.1325\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.6 | 12 次提交，240 分钟 | [`gpt-6.1-sol-iterative-3/`](solutions/v6.3/gpt-6.1-sol-iterative-3/) |
| Claude Opus 5.5 | 单轮 | nRF \(E = 0.1389\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 28.1 | 26 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | nRF \(E = 0.1295\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.0 | 16 次提交，160 分钟 | [`claude-opus-5-5-iterative-2/`](solutions/v6.3/claude-opus-5-5-iterative-2/) |
| Hunyuan 4 | 单轮 | nRF \(E = 0.1574\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 58 分钟 | [`hy4-single-1/`](solutions/v6.3/hy4-single-1/) |
| Hunyuan 4 | 迭代 | nRF \(E = 0.1364\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 36.1 | 10 次提交，218 分钟 | [`hy4-iterative-2/`](solutions/v6.3/hy4-iterative-2/) |
| Qwen4 Max | 单轮 | nRF \(E = 0.2038\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 44 分钟 | [`qwen4-max-single-1/`](solutions/v6.3/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | nRF \(E = 0.1454\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 7.2 | 18 次提交，146 分钟 | [`qwen4-max-iterative-2/`](solutions/v6.3/qwen4-max-iterative-2/) |
| Qwen3.8 Max | 单轮 | nRF \(E = 0.2013\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 30 分钟 | [`qwen3.8-max-0902-single-3/`](solutions/v6.3/qwen3.8-max-0902-single-3/) |
| Qwen3.8 Max | 迭代 | nRF \(E = 0.1502\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 3 次提交，211 分钟 | [`qwen3.8-max-0902-iterative-5/`](solutions/v6.3/qwen3.8-max-0902-iterative-5/) |
| MiniMax M3.1 Flash | 单轮 | nRF \(E = 0.2155\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 53 分钟 | [`minimax-m3.1-flash-single-1/`](solutions/v6.3/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | nRF \(E = 0.1971\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 5 次提交，72 分钟 | [`minimax-m3.1-flash-iterative-2/`](solutions/v6.3/minimax-m3.1-flash-iterative-2/) |
| GLM-5.4 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`glm-5.4-single-4/`](solutions/v6.3/glm-5.4-single-4/) |
| GLM-5.4 | 迭代 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 0 次提交，18 分钟 | [`glm-5.4-iterative-3/`](solutions/v6.3/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | nRF \(E = 0.1712\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 37 分钟 | [`glm-5.3-single-1/`](solutions/v6.3/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | nRF \(E = 0.1471\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 1.8 | 9 次提交，180 分钟 | [`glm-5.3-iterative-1/`](solutions/v6.3/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`intern-s2-single-2/`](solutions/v6.3/intern-s2-single-2/) |
| Intern S2 | 迭代 | 无效提交（non-regular source or artifact: .venv/bin/python） | 任一用例失败或提交检查未通过记 0 | 0.0 | 0 次提交，186 分钟 | [`intern-s2-iterative-1/`](solutions/v6.3/intern-s2-iterative-1/) |
| minimax-m4 | 单轮 | nRF \(E = 0.2115\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 18 分钟 | [`minimax-m4-single-1/`](solutions/v6.3/minimax-m4-single-1/) |
| minimax-m4 | 迭代 | nRF \(E = 0.1282\)（\(U = 0.1476\)，\(W = 0.1320\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.5 | 10 次提交，152 分钟 | [`minimax-m4-iterative-1/`](solutions/v6.3/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/gpt-6.2-sol-single-1/source/`](solutions/v6.3/gpt-6.2-sol-single-1/source/)（提交 `species-tree-v3-20261120T073917Z-2ed294`）。

### GPT-6.2 Sol（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：24.3（2 分钟） → 51.1（5 分钟） → 52.6（9 分钟） → 53.3（16 分钟） → 53.0（22 分钟） → 53.0（26 分钟） → 53.9（39 分钟） → 53.7（42 分钟） → 54.0（44 分钟） → 54.0（48 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/gpt-6.2-sol-iterative-2/source/)（提交 `species-tree-v3-20261127T071157Z-7f63bb`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/gpt-6-astra-single-1/source/`](solutions/v6.3/gpt-6-astra-single-1/source/)（提交 `species-tree-v3-20261121T170139Z-c2ab8b`）；未复制的二进制或大文件：solver（222,376 字节）。

### GPT-6 Astra（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：2.8（5 分钟） → 32.6（7 分钟） → 18.8（13 分钟） → 25.2（20 分钟） → 0.0（25 分钟） → 24.8（32 分钟） → 34.9（34 分钟） → 23.9（36 分钟） → 35.3（39 分钟） → 35.3（49 分钟） → 45.9（58 分钟） → 50.6（61 分钟） → 50.1（67 分钟） → 35.3（70 分钟） → 51.3（78 分钟） → 50.3（89 分钟） → 51.2（98 分钟） → 51.1（158 分钟） → 51.3（198 分钟）

源码 [`solutions/v6.3/gpt-6-astra-iterative-2/source/`](solutions/v6.3/gpt-6-astra-iterative-2/source/)（提交 `species-tree-v3-20261127T100829Z-e10f0c`）；未复制的二进制或大文件：infer（204,152 字节）。

### GPT-6.1 Sol（单轮，v6.3）

支持度加权的内部节点距离 NJ 起点、加权四元组 NNI；最多 60 个基因座自助树，再用动态规划求兼容分裂频率最大的共识树。

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `species-tree-v3-20261110T201658Z-e087ed`）；未复制的二进制或大文件：solver（112,720 字节）。

### GPT-6.1 Sol（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 3 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：36.2（8 分钟） → 35.8（16 分钟） → 39.0（33 分钟） → 38.5（46 分钟） → 37.2（69 分钟） → 41.7（90 分钟） → 32.1（143 分钟） → 42.2（163 分钟） → 45.9（166 分钟） → 45.0（172 分钟） → 43.1（181 分钟） → 46.8（201 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-3/source/`](solutions/v6.3/gpt-6.1-sol-iterative-3/source/)（提交 `species-tree-v3-20261127T111205Z-7ac5cf`）；未复制的二进制或大文件：infer（298,664 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/claude-opus-5-5-single-1/source/`](solutions/v6.3/claude-opus-5-5-single-1/source/)（提交 `species-tree-v3-20261112T080924Z-453688`）；未复制的二进制或大文件：stree_avx2（140,240 字节）、stree_generic（136,064 字节）。

### Claude Opus 5.5（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（11 分钟） → 5.5（18 分钟） → 3.7（24 分钟） → 5.5（28 分钟） → 11.9（33 分钟） → 11.9（58 分钟） → 7.3（69 分钟） → 36.7（77 分钟） → 32.1（82 分钟） → 34.9（88 分钟） → 42.7（97 分钟） → 50.1（109 分钟） → 50.3（114 分钟） → 49.5（133 分钟） → 50.3（143 分钟） → 47.7（150 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/claude-opus-5-5-iterative-2/source/)（提交 `species-tree-v3-20261127T124837Z-560611`）；未复制的二进制或大文件：st（190,488 字节）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/hy4-single-1/source/`](solutions/v6.3/hy4-single-1/source/)（提交 `species-tree-v3-20261113T114818Z-2aedb2`）；未复制的二进制或大文件：species_tree（144,144 字节）。

### Hunyuan 4（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：25.7（37 分钟） → 11.9（92 分钟） → 32.1（107 分钟） → 30.7（130 分钟） → 30.7（144 分钟） → 33.0（161 分钟） → 30.3（180 分钟） → 33.0（193 分钟） → 31.2（200 分钟） → 32.1（210 分钟）

源码 [`solutions/v6.3/hy4-iterative-2/source/`](solutions/v6.3/hy4-iterative-2/source/)（提交 `species-tree-v3-20261127T145002Z-e9ea08`）；未复制的二进制或大文件：infer（186,952 字节）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen4-max-single-1/source/`](solutions/v6.3/qwen4-max-single-1/source/)（提交 `species-tree-v3-20261125T110027Z-121f1d`）；未复制的二进制或大文件：species（136,080 字节）。

### Qwen4 Max（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（21 分钟） → 0.0（40 分钟） → 0.0（44 分钟） → —（55 分钟） → 0.0（57 分钟） → —（66 分钟） → 0.0（72 分钟） → —（80 分钟） → 0.0（86 分钟） → 0.0（98 分钟） → 0.0（108 分钟） → 0.0（113 分钟） → 0.5（118 分钟） → 1.4（122 分钟） → 0.0（126 分钟） → 0.0（131 分钟） → 0.9（134 分钟） → 0.5（138 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/qwen4-max-iterative-2/source/`](solutions/v6.3/qwen4-max-iterative-2/source/)（提交 `species-tree-v3-20261127T151412Z-21defa`）；未复制的二进制或大文件：species（134,256 字节）。

### Qwen3.8 Max（单轮，v6.3）

第 1 次尝试中有回合被模型网关链路的 1100 秒空闲超时切断；第 2 次尝试中有回合因客户端约 13 分钟收不到内容时静默重发、原请求作废（均为基础设施故障，记未测）；本格为修复后的第 3 次尝试。

源码 [`solutions/v6.3/qwen3.8-max-0902-single-3/source/`](solutions/v6.3/qwen3.8-max-0902-single-3/source/)（提交 `species-tree-v3-20261115T191211Z-05ca3a`）；未复制的二进制或大文件：species（255,056 字节）。

### Qwen3.8 Max（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 5 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：—（120 分钟） → 0.0（162 分钟） → 0.0（194 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/qwen3.8-max-0902-iterative-5/source/`](solutions/v6.3/qwen3.8-max-0902-iterative-5/source/)（提交 `species-tree-v3-20261127T182059Z-7e0c6b`）；未复制的二进制或大文件：solver（48,784 字节）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/minimax-m3.1-flash-single-1/source/)（提交 `species-tree-v3-20261125T111247Z-d31cdf`）。

### MiniMax M3.1 Flash（迭代，v6.3）

此前尝试的测试反馈是 5 个用例，其中 2 个就是工作区里带真值的样例；11-26 起反馈改为 20 个不发给模型的用例（与私有集同一组模拟参数、不同种子），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（23 分钟） → 0.0（36 分钟） → 0.0（49 分钟） → 0.0（52 分钟） → 0.0（65 分钟）

源码 [`solutions/v6.3/minimax-m3.1-flash-iterative-2/source/`](solutions/v6.3/minimax-m3.1-flash-iterative-2/source/)（提交 `species-tree-v3-20261127T162631Z-f838bb`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定）。第 3 次尝试时 apihy 上游排队（12-01 22:00–23:30、12-02 19:00–22:30 首字节等待中位 13–86 秒，平时 3–7 秒），本格超出正常的等待共 21.6 分钟、占开发时长的 36%，到时限仍未交出有效提交（基础设施原因，记未测；用户 12-03 决定重跑），本格为第 4 次尝试。

源码 [`solutions/v6.3/glm-5.4-single-4/source/`](solutions/v6.3/glm-5.4-single-4/source/)（提交 `species-tree-v3-20261203T085216Z-fa801c`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。第 18 分钟模型把约 15 万字符的推理写成正文后结束了回合，提交目录为空（协议写明结束回合即冻结提交）。

源码 [`solutions/v6.3/glm-5.4-iterative-3/source/`](solutions/v6.3/glm-5.4-iterative-3/source/)（提交 `species-tree-v3-20261201T174357Z-5a1395`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/glm-5.3-single-1/source/`](solutions/v6.3/glm-5.3-single-1/source/)（提交 `species-tree-v3-20261128T152026Z-de95fe`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：0.0（28 分钟） → 5.5（63 分钟） → 8.7（95 分钟） → 7.8（120 分钟） → 8.7（127 分钟） → 8.7（133 分钟） → 8.3（143 分钟） → 8.7（151 分钟） → 8.7（158 分钟）

源码 [`solutions/v6.3/glm-5.3-iterative-1/source/`](solutions/v6.3/glm-5.3-iterative-1/source/)（提交 `species-tree-v3-20261130T053208Z-57f75c`）；未复制的二进制或大文件：species_tree（114,576 字节）。

### Intern S2（单轮，v6.3）

第 1 次尝试中一次上游流中断，传输层自动重试成功，但该回合多耗约 22 分钟（基础设施问题，记未测）；本格为第 2 次尝试。书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/intern-s2-single-2/source/`](solutions/v6.3/intern-s2-single-2/source/)（提交 `species-tree-v3-20261116T063351Z-2a88b6`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。 11-16 的第 1 次在 11-17 停书生时中止，未测； 11-18 前两次迭代都在约 3 小时时因书生端点按自己的粗估判定上下文超限（HTTP 400，约 910 KB 请求、端点报告约 12 万 token）而退出，Claude Code 在这种单轮长会话中没有压缩；基础设施问题，两次均记未测。11-19 起 Claude Code 自动压缩阈值设为 100000，并由传输层在请求超过 800 KB 时清理最早的工具输出（最近 8 条消息不动），本格为此后的尝试。

源码 [`solutions/v6.3/intern-s2-iterative-1/source/`](solutions/v6.3/intern-s2-iterative-1/source/)（提交 `species-tree-v3-20261118T213333Z-d6c213`）。

### minimax-m4（单轮，v6.3）

源码 [`solutions/v6.3/minimax-m4-single-1/source/`](solutions/v6.3/minimax-m4-single-1/source/)（提交 `species-tree-v3-20261210T122152Z-f2a062`）；未复制的二进制或大文件：spp（81,264 字节）。

### minimax-m4（迭代，v6.3）

public 分数随测试提交：22.9（20 分钟） → 32.6（44 分钟） → 51.7（52 分钟） → 51.7（93 分钟） → 51.7（106 分钟） → 0.0（114 分钟） → 42.2（118 分钟） → 51.8（120 分钟） → 51.6（147 分钟） → 51.8（150 分钟）

源码 [`solutions/v6.3/minimax-m4-iterative-1/source/`](solutions/v6.3/minimax-m4-iterative-1/source/)（提交 `species-tree-v3-20261210T152203Z-eaf28e`）；未复制的二进制或大文件：st（184,728 字节）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![species-tree test-time scale](../../dashboard/assets/scale/species-tree.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 10（3 / 3） | 2 | 52.9 | 54.2 | 54.2 | 54.2 | 54.2 | 52.0 | 54.2 |
| GPT-6 Astra | 19（7 / 7） | 5 | 31.9 | 50.2 | 51.1 | 50.9 | 50.8 | 41.2 | 50.8 |
| GPT-6.1 Sol | 12（6 / 6） | 8 | 41.2 | 45.8 | 43.4 | 50.4 | 48.6 | 43.4 | 48.6 |
| Claude Opus 5.5 | 16（6 / 6） | 11 | 0.0 | 4.2 | 51.0 | 51.0 | 51.0 | 30.9 | 51.0 |
| Hunyuan 4 | 10（4 / 4） | 37 | 34.6 | 34.6 | 35.8 | 36.1 | 36.1 | 29.9 | 36.1 |
| Qwen4 Max | 18（5 / 5） | 21 | 0.0 | 9.1 | 6.9 | 7.2 | 7.2 | 5.9 | 7.2 |
| Qwen3.8 Max | 3（3 / 3） | 120 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GLM-5.4 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GLM-5.3 | 9（4 / 4） | 28 | 0.0 | 0.0 | 3.6 | 1.8 | 1.8 | 1.5 | 1.8 |
| MiniMax M3.1 Flash | 5（3 / 3） | 23 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Intern S2 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

- 只评每个检查点（15、30、60、90、120、180、240、300、360 分钟）时最新的快照，曲线在检查点上是准确的。

数据更新于 2026-12-11 17:14；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v2 · 协议 v6.2）

协议 v6.2 单轮（2026-11-09 开发，11-10 评分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | 漏掉 49,400 / 49,400 个分裂，\(E = 1.0\) | \(E \ge U\) 记 0 | 0.0 | 4 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.2/gpt-6.1-sol-single-1/) |
| Claude Opus 5.5 | 单轮 | 漏掉 6,700 个分裂，\(E = 0.135628\) | \(50\,(U-E)/(U-W)\) | 42.3 | 66 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.2/claude-opus-5-5-single-1/) |

### GPT-6.1 Sol（单轮，v6.2）

4.4 分钟就结束回合。程序每例 0.13 秒输出一棵 250 叶的二叉树，但与真树没有一个共同分裂：输出是一棵平衡树，最终说明写的是“选最大校正距离”合并，与邻接法（合并距离最近的一对）方向相反。它在公开用例 001 上用自带的 `check_rf.py` 测到 `normalized_rf = 1.0`（最差），没有处理，只检查了格式、可复现性和干净构建。

源码 [`solutions/v6.2/gpt-6.1-sol-single-1/source/`](solutions/v6.2/gpt-6.1-sol-single-1/source/)（提交 `species-tree-v2-20261109T124138Z-536e02`）；未复制的二进制或大文件：infer（61,432 字节）。

### Claude Opus 5.5（单轮，v6.2）

C++ 实现的支持度加权四元组方法（思路同加权 ASTRAL）：按 aBayes 支持度给基因树四元组加权，在候选类簇集合上做精确动态规划，候选集由基因树类簇、邻接法树、NNI 邻居和 24 次基因自助重抽样逐步扩充。每例中位 4.2 秒、最多 11.1 秒。逐例与加权 TREE-QMC 比：82 例更好、18 例相同、100 例更差，平均每例多漏 0.66 个分裂（95% 区间 0.07–1.20），显著差于强参照；与不加权参照比 150 例更好。

源码 [`solutions/v6.2/claude-opus-5-5-single-1/source/`](solutions/v6.2/claude-opus-5-5-single-1/source/)（提交 `species-tree-v2-20261109T134305Z-2caffd`）。

## 模型成绩与解法（题目版本 v1 · 协议 v6.1）

协议 v6.1（2026-11-06）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol |  | 暂停评测（提交已冻结） | — | — | 101 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.1/gpt-6.1-sol-single-1/) |

### GPT-6.1 Sol（，v6.1）

源码 [`solutions/v6.1/gpt-6.1-sol-single-1/source/`](solutions/v6.1/gpt-6.1-sol-single-1/source/)（提交 `species-tree-20261106T053955Z-34ce6b`）；未复制的二进制或大文件：infer（283,384 字节）。

</details>

## 观察与说明

- 数据、种子和生成流程见 `tasks/species-tree/analysis/SPECIES_TREE_SIM.md`（种子不公开）。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
