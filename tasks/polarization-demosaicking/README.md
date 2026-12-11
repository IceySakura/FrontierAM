# polarization-demosaicking

从一张 1024×1024 的偏振马赛克中重建 0°/45°/90°/135° 四幅完整图像，每景 1 秒，132 个正式场景，RMSE 越小越好。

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
| `v1.2` | `polarization-demosaicking` | 出题方维护包 v1.2（32 景测试集） |
| `v2` | `polarization-demosaicking-v2` | 协议 v6.3 版本：工作区增加 2 景公开场景作样例，其余不变（scripts/seal/prepare_v63.py） |
| `v3` | `polarization-demosaicking-v3` | 出题人 vNext 1.3.0-dev：132 个正式场景（Qiu32 + Wen100），Wen5 为样例与 public 反馈（当前版本） |

## 题目背景

偏振相机在每个像素前放一个微型偏振片，相邻 2×2 像素分别测 4 个偏振方向，所以每个方向只直接测到 1/4 的像素，其余要插值重建（去马赛克）。偏振信息用于识别材质、去除反光、工业检测和三维形状恢复，重建误差会直接放大到偏振度和偏振角的计算里。经典做法是逐方向双线性插值；更先进的方法（如 LEIC、EARI）利用不同方向之间的相关性和边缘信息。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v3/statement.md |
| 公开开发材料 | versions/v3/data/samples/（Wen5，给模型的样例，也是 public 反馈集） |
| 私有测试集 | versions/v3/data/private/（qiu32、wen100，只在内部仓库） |
| 评测器 | 维护包 harbor/polarization-demosaicking/grade_vnext.py（只改 CPU 检查；评分前预热镜像文件缓存） |
| 参照实现 | references/r1/（逐方向双线性；镜像 LEIC） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | Wen5（出题人开发场景） |
| public（不给，反馈用） | 16 个不发给模型的留出场景（132 个正式场景中按强参照误差分层取出：Qiu 4、Wen 12），反馈按数据集分别报告；正式计分用其余 116 景。2026-11-26 前为与样例相同的 Wen5 |
| 反馈分类 | 数据集（qiu / wen） |

## 评测依据

- **输入**：1024×1024 的 `uint8` 马赛克，滤片相位固定。
- **正式集**：116 个场景。出题人 vNext 的 132 景（Qiu 32 + Wen 100）中，按强参照误差分层取出的 16 景（Qiu 4、Wen 12）自 2026-11-26 起作为迭代设置的留出反馈集，不计分（此前反馈用的是发给模型的 Wen5 样例，正式集为全部 132 景）。
- **资源**：每景独立进程，单核、8 GiB、墙钟 1.000 秒（含 Python 启动和导入）。
- **有效性**：任一计分景超时、超内存或输出非法，整份提交记 0 分；只有超时的景在开发全空时自动重跑一次，两次中任一次在时限内即通过。
- **原始指标**：每景对 4 个方向分别算全图 RMSE 再平均，116 景等权平均得 \(E\)。
- **换算**：双线性的误差为 \(B\)、强参照（r3，2026-11-30 起）为 \(H_5\)：\(E \ge B\) 记 0；\(H_5 \le E < B\) 为 \(50\,(B-E)/(B-H_5)\)；\(E < H_5\) 为 \(100 - 50\,E/H_5\)。

## Baseline

| 参照 | 方法 | 整批 RMSE（116 景） | 记分 | 每景最大墙钟 |
| --- | --- | --- | --- | --- |
| 弱参照 | 逐方向双线性插值 | 2.10061 | 0 | 0.153 秒 |
| 强参照 r3 | LEIC（Liu 等 2024）的 numpy 实现，镜像延拓；在 16 个反馈景上调参：分类器温度 0.5、权重比 1 | 1.49841 | 50 | 0.438 秒 |

本机评测核在 116 个计分景上实测（2026-11-30，评测与开发全部空闲）。旧参照（出题人移植、作者参数）\(H_5 = 1.50699\)，旧分数留档为各格的 `score.leic-author.json`；选择规则与记录见 `tasks/polarization-demosaicking/references/r3/`。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或组合小幅超过参照 | v6.3 单轮 53.5（95% 区间 51.8–54.9）、迭代 52.9（51.4–54.4），都确实高于参照 LEIC；v6.2 opus 55.9。sol 用约 7.7k 参数的小卷积网络，只用 2 张公开场景训练；opus 用频域解调加学习滤波。提升来自组合还是参照偏弱，需要组件消融。（证据：`scripts/analyze/v63-bootstrap.py`） | 实测（区间）/ 待查（归因） |  |
| 数据 | 私有集 32 景，分数区间约 ±1.5 分，能区分 2 分以上的差距。（证据：`results/INSIGHTS.md`） | 实测 |  |

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | RMSE \(E = 1.2932\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.8 | 41 分钟 | [`v3/gpt-6.2-sol-single-1/`](solutions/v6.3/v3/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | RMSE \(E = 1.3483\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 55.0 | 11 次提交，33 分钟 | [`v3/gpt-6.2-sol-iterative-2/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-2/) |
| GPT-6 Astra | 单轮 | RMSE \(E = 1.3867\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.7 | 58 分钟 | [`v3/gpt-6-astra-single-1/`](solutions/v6.3/v3/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | RMSE \(E = 1.3935\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.5 | 15 次提交，229 分钟 | [`v3/gpt-6-astra-iterative-2/`](solutions/v6.3/v3/gpt-6-astra-iterative-2/) |
| GPT-6.1 Sol | 单轮 | RMSE \(E = 1.4158\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.8 | 60 分钟 | [`v3/gpt-6.1-sol-single-1/`](solutions/v6.3/v3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | RMSE \(E = 1.3839\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.8 | 13 次提交，165 分钟 | [`v3/gpt-6.1-sol-iterative-2/`](solutions/v6.3/v3/gpt-6.1-sol-iterative-2/) |
| Claude Opus 5.5 | 单轮 | RMSE \(E = 1.5758\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 43.6 | 13 分钟 | [`v3/claude-opus-5-5-single-1/`](solutions/v6.3/v3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | RMSE \(E = 1.4792\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 50.6 | 26 次提交，128 分钟 | [`v3/claude-opus-5-5-iterative-2/`](solutions/v6.3/v3/claude-opus-5-5-iterative-2/) |
| Hunyuan 4 | 单轮 | RMSE \(E = 1.5431\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.3 | 57 分钟 | [`v3/hy4-single-1/`](solutions/v6.3/v3/hy4-single-1/) |
| Hunyuan 4 | 迭代 | RMSE \(E = 1.5696\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 44.1 | 18 次提交，173 分钟 | [`v3/hy4-iterative-2/`](solutions/v6.3/v3/hy4-iterative-2/) |
| Qwen4 Max | 单轮 | RMSE \(E = 1.5854\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.8 | 33 分钟 | [`v3/qwen4-max-single-1/`](solutions/v6.3/v3/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | RMSE \(E = 1.4555\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.4 | 20 次提交，75 分钟 | [`v3/qwen4-max-iterative-2/`](solutions/v6.3/v3/qwen4-max-iterative-2/) |
| Qwen3.8 Max | 单轮 | RMSE \(E = 1.6419\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 38.1 | 41 分钟 | [`v3/qwen3.8-max-0902-single-1/`](solutions/v6.3/v3/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | RMSE \(E = 1.6174\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 40.1 | 9 次提交，148 分钟 | [`v3/qwen3.8-max-0902-iterative-2/`](solutions/v6.3/v3/qwen3.8-max-0902-iterative-2/) |
| MiniMax M3.1 Flash | 单轮 | RMSE \(E = 1.7097\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 32.5 | 23 分钟 | [`v3/minimax-m3.1-flash-single-1/`](solutions/v6.3/v3/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | RMSE \(E = 1.6657\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 36.1 | 2 次提交，56 分钟 | [`v3/minimax-m3.1-flash-iterative-2/`](solutions/v6.3/v3/minimax-m3.1-flash-iterative-2/) |
| GLM-5.4 | 单轮 | 无效提交（build failure） | 任一用例失败或提交检查未通过记 0 | 0.0 | 60 分钟 | [`v3/glm-5.4-single-3/`](solutions/v6.3/v3/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | RMSE \(E = 1.5219\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.1 | 16 次提交，133 分钟 | [`v3/glm-5.4-iterative-3/`](solutions/v6.3/v3/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | RMSE \(E = 1.6636\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 36.3 | 29 分钟 | [`v3/glm-5.3-single-1/`](solutions/v6.3/v3/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | RMSE \(E = 1.5595\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 44.9 | 3 次提交，126 分钟 | [`v3/glm-5.3-iterative-1/`](solutions/v6.3/v3/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v3/intern-s2-single-1/`](solutions/v6.3/v3/intern-s2-single-1/) |
| Intern S2 | 迭代 | RMSE \(E = 2.0574\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 3.6 | 1 次提交，113 分钟 | [`v3/intern-s2-iterative-1/`](solutions/v6.3/v3/intern-s2-iterative-1/) |
| minimax-m4 | 单轮 | RMSE \(E = 1.6018\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 41.4 | 30 分钟 | [`v3/minimax-m4-single-1/`](solutions/v6.3/v3/minimax-m4-single-1/) |
| minimax-m4 | 迭代 | RMSE \(E = 1.4737\)，116 景（\(U = 2.1006\)，\(W = 1.4984\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 50.8 | 26 次提交，130 分钟 | [`v3/minimax-m4-iterative-1/`](solutions/v6.3/v3/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

第一次评分时机器上同时有 6 个开发会话和 conic、galaxy、species 等评分，3 景在 1.0 秒单景时限超时（通过的景中位约 0.7 秒）；polarization 的计时受开发负载影响（11-12 实测最坏 2.0–2.8 倍），按 11-14、11-17 的做法记未测，开发槽全空时对同一冻结提交重评，以重评为准。

源码 [`solutions/v6.3/v3/gpt-6.2-sol-single-1/source/`](solutions/v6.3/v3/gpt-6.2-sol-single-1/source/)（提交 `polarization-demosaicking-v3-20261120T073504Z-053290`）。

### GPT-6.2 Sol（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：21.0（1 分钟） → 52.3（4 分钟） → 0.0（11 分钟） → 53.1（14 分钟） → 52.1（16 分钟） → 53.3（21 分钟） → 54.1（22 分钟） → 0.0（24 分钟） → 54.6（26 分钟） → 55.1（28 分钟） → 55.1（31 分钟）

源码 [`solutions/v6.3/v3/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T163759Z-c7a526`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/v3/gpt-6-astra-single-1/source/`](solutions/v6.3/v3/gpt-6-astra-single-1/source/)（提交 `polarization-demosaicking-v3-20261121T170206Z-8f7931`）；未复制的二进制或大文件：weights.npz（103,224 字节）。

### GPT-6 Astra（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：45.5（10 分钟） → 50.6（22 分钟） → 50.3（36 分钟） → 48.8（42 分钟） → 51.3（45 分钟） → 53.5（65 分钟） → 54.0（85 分钟） → 53.5（94 分钟） → 54.1（105 分钟） → 54.1（129 分钟） → 54.2（143 分钟） → 0.0（198 分钟） → 52.6（209 分钟） → 0.0（221 分钟） → 54.1（225 分钟）

源码 [`solutions/v6.3/v3/gpt-6-astra-iterative-2/source/`](solutions/v6.3/v3/gpt-6-astra-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T195427Z-557fa1`）；未复制的二进制或大文件：weights.npz（121,454 字节）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v3/gpt-6.1-sol-single-1/source/)（提交 `polarization-demosaicking-v3-20261117T071526Z-fbb4de`）；未复制的二进制或大文件：auxiliary.npz（70,723 字节）、weights.npz（89,495 字节）。

### GPT-6.1 Sol（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（3 分钟） → 39.6（15 分钟） → 43.9（18 分钟） → 46.8（25 分钟） → 51.4（33 分钟） → 51.9（55 分钟） → 52.5（78 分钟） → 53.8（119 分钟） → 53.6（132 分钟） → 53.0（135 分钟） → 52.8（142 分钟） → 53.6（156 分钟） → 53.8（161 分钟）

源码 [`solutions/v6.3/v3/gpt-6.1-sol-iterative-2/source/`](solutions/v6.3/v3/gpt-6.1-sol-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T184954Z-85558f`）；未复制的二进制或大文件：kernels/kernel_1_24_9_1024_True.bin（10,293 字节）、kernels/kernel_24_24_3_1024_True.bin（26,898 字节）、kernels/kernel_24_8_1_1024_False.bin（1,681 字节）、weights.npz（52,526 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v3/claude-opus-5-5-single-1/source/`](solutions/v6.3/v3/claude-opus-5-5-single-1/source/)（提交 `polarization-demosaicking-v3-20261117T045252Z-3abed5`）；未复制的二进制或大文件：weights.npy（38,528 字节）。

### Claude Opus 5.5（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：33.7（21 分钟） → 0.0（26 分钟） → 34.0（37 分钟） → 27.9（43 分钟） → 35.6（54 分钟） → 21.5（58 分钟） → 24.4（60 分钟） → 25.9（61 分钟） → 33.3（64 分钟） → 0.0（68 分钟） → 44.2（72 分钟） → 47.3（74 分钟） → 47.4（78 分钟） → 46.9（79 分钟） → 39.0（83 分钟） → 42.7（86 分钟） → 48.2（91 分钟） → 48.5（93 分钟） → 48.5（94 分钟） → 48.5（101 分钟） → 48.5（104 分钟） → 48.5（107 分钟） → 48.2（109 分钟） → 48.5（116 分钟） → 48.6（123 分钟） → 48.6（126 分钟）

源码 [`solutions/v6.3/v3/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/v3/claude-opus-5-5-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T184609Z-2df6af`）；未复制的二进制或大文件：wtab.npz（1,537,724 字节）、wtab_bayer.npz（1,537,724 字节）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v3/hy4-single-1/source/`](solutions/v6.3/v3/hy4-single-1/source/)（提交 `polarization-demosaicking-v3-20261117T065348Z-ee3277`）。

### Hunyuan 4（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：40.5（46 分钟） → 39.9（80 分钟） → 35.9（89 分钟） → 32.0（93 分钟） → 30.7（96 分钟） → 41.4（104 分钟） → 40.0（110 分钟） → 40.8（122 分钟） → 41.4（124 分钟） → 41.2（136 分钟） → 41.4（141 分钟） → 40.3（148 分钟） → 40.3（150 分钟） → 40.9（155 分钟） → 41.4（160 分钟） → 41.4（164 分钟） → 40.4（167 分钟） → 41.4（170 分钟）

源码 [`solutions/v6.3/v3/hy4-iterative-2/source/`](solutions/v6.3/v3/hy4-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T213910Z-8fff02`）；未复制的二进制或大文件：weights.npz（271,308 字节）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v3/qwen4-max-single-1/source/`](solutions/v6.3/v3/qwen4-max-single-1/source/)（提交 `polarization-demosaicking-v3-20261125T102010Z-e0e282`）；未复制的二进制或大文件：weights.npy（6,592 字节）。

### Qwen4 Max（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：36.0（10 分钟） → 43.8（15 分钟） → 47.8（28 分钟） → 52.0（34 分钟） → 50.8（40 分钟） → 52.0（42 分钟） → 0.0（56 分钟） → 52.1（59 分钟） → 52.4（60 分钟） → 0.0（62 分钟） → 52.4（63 分钟） → 0.0（64 分钟） → 0.0（66 分钟） → 52.4（66 分钟） → 52.4（68 分钟） → 52.4（69 分钟） → 52.4（70 分钟） → 51.8（72 分钟） → 52.4（73 分钟） → 52.4（74 分钟）

源码 [`solutions/v6.3/v3/qwen4-max-iterative-2/source/`](solutions/v6.3/v3/qwen4-max-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T200449Z-ff67ee`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v3/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v3/qwen3.8-max-0902-single-1/source/)（提交 `polarization-demosaicking-v3-20261117T053246Z-a82a2c`）。

### Qwen3.8 Max（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：1.0（23 分钟） → 0.0（52 分钟） → 9.9（112 分钟） → 10.1（118 分钟） → 35.9（124 分钟） → 37.2（129 分钟） → 38.3（135 分钟） → 37.6（139 分钟） → 36.8（143 分钟）

源码 [`solutions/v6.3/v3/qwen3.8-max-0902-iterative-2/source/`](solutions/v6.3/v3/qwen3.8-max-0902-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T222204Z-d6232c`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v3/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v3/minimax-m3.1-flash-single-1/source/)（提交 `polarization-demosaicking-v3-20261125T101957Z-d72924`）。

### MiniMax M3.1 Flash（迭代，v6.3）

此前尝试的测试反馈用的是发给模型的 5 个 Wen5 样例，没有 Qiu 场景（qwen4 在样例上拟合的回归器反馈 43 分、私有 0 分）；11-26 起 132 个正式场景中按强参照误差分层取出 16 景（Qiu 4、Wen 12）作为不发给模型的反馈集，正式计分用其余 116 景，本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：34.6（32 分钟） → 34.6（50 分钟）

源码 [`solutions/v6.3/v3/minimax-m3.1-flash-iterative-2/source/`](solutions/v6.3/v3/minimax-m3.1-flash-iterative-2/source/)（提交 `polarization-demosaicking-v3-20261126T210023Z-a2f787`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/v3/glm-5.4-single-3/source/`](solutions/v6.3/v3/glm-5.4-single-3/source/)（提交 `polarization-demosaicking-v3-20261201T171721Z-bf933c`）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

public 分数随测试提交：34.3（57 分钟） → 39.0（72 分钟） → 43.9（79 分钟） → 41.6（87 分钟） → 45.1（89 分钟） → 42.2（90 分钟） → 43.5（103 分钟） → 45.1（110 分钟） → 45.7（114 分钟） → 46.2（116 分钟） → 46.6（118 分钟） → 46.7（120 分钟） → 46.7（122 分钟） → 46.7（125 分钟） → 46.7（127 分钟） → 46.7（131 分钟）

源码 [`solutions/v6.3/v3/glm-5.4-iterative-3/source/`](solutions/v6.3/v3/glm-5.4-iterative-3/source/)（提交 `polarization-demosaicking-v3-20261202T101021Z-ae2116`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v3/glm-5.3-single-1/source/`](solutions/v6.3/v3/glm-5.3-single-1/source/)（提交 `polarization-demosaicking-v3-20261128T154844Z-2e03b9`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：36.2（58 分钟） → 40.1（79 分钟） → 41.5（106 分钟）

源码 [`solutions/v6.3/v3/glm-5.3-iterative-1/source/`](solutions/v6.3/v3/glm-5.3-iterative-1/source/)（提交 `polarization-demosaicking-v3-20261130T074841Z-03a964`）。

### Intern S2（单轮，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v3/intern-s2-single-1/source/`](solutions/v6.3/v3/intern-s2-single-1/source/)（提交 `polarization-demosaicking-v3-20261118T091157Z-beb736`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。 11-18 前两次迭代都在约 3 小时时因书生端点按自己的粗估判定上下文超限（HTTP 400，约 910 KB 请求、端点报告约 12 万 token）而退出，Claude Code 在这种单轮长会话中没有压缩；基础设施问题，两次均记未测。11-19 起 Claude Code 自动压缩阈值设为 100000，并由传输层在请求超过 800 KB 时清理最早的工具输出（最近 8 条消息不动），本格为此后的尝试。

public 分数随测试提交：0.0（111 分钟）

源码 [`solutions/v6.3/v3/intern-s2-iterative-1/source/`](solutions/v6.3/v3/intern-s2-iterative-1/source/)（提交 `polarization-demosaicking-v3-20261118T202105Z-c28eac`）。

### minimax-m4（单轮，v6.3）

源码 [`solutions/v6.3/v3/minimax-m4-single-1/source/`](solutions/v6.3/v3/minimax-m4-single-1/source/)（提交 `polarization-demosaicking-v3-20261210T123423Z-62dbab`）；未复制的二进制或大文件：weights.npz（6,270 字节）。

### minimax-m4（迭代，v6.3）

public 分数随测试提交：39.4（31 分钟） → 46.1（36 分钟） → 47.2（46 分钟） → 47.2（49 分钟） → 39.8（52 分钟） → 48.1（54 分钟） → 47.7（59 分钟） → 48.0（62 分钟） → 47.6（66 分钟） → 48.3（74 分钟） → 48.4（78 分钟） → 48.4（80 分钟） → 48.9（86 分钟） → 49.0（89 分钟） → 49.0（93 分钟） → 49.3（96 分钟） → 49.4（98 分钟） → 48.8（100 分钟） → 49.5（107 分钟） → 49.5（111 分钟） → 50.1（114 分钟） → 50.1（116 分钟） → 50.0（118 分钟） → 50.2（121 分钟） → 50.2（125 分钟） → 50.2（128 分钟）

源码 [`solutions/v6.3/v3/minimax-m4-iterative-1/source/`](solutions/v6.3/v3/minimax-m4-iterative-1/source/)（提交 `polarization-demosaicking-v3-20261210T151054Z-21fbb8`）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![polarization-demosaicking test-time scale](../../dashboard/assets/scale/polarization-demosaicking.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 11（11 / 11） | 1 | 22.0 | 55.0 | 55.0 | 55.0 | 55.0 | 53.0 | 55.0 |
| GPT-6 Astra | 15（15 / 15） | 10 | 48.5 | 50.9 | 53.5 | 53.7 | 53.5 | 42.4 | 53.5 |
| GPT-6.1 Sol | 13（13 / 13） | 3 | 0.0 | 52.4 | 0.0 | 53.8 | 53.8 | 46.8 | 53.8 |
| Claude Opus 5.5 | 26（26 / 26） | 21 | 47.3 | 29.0 | 50.5 | 50.6 | 50.6 | 41.6 | 50.6 |
| Hunyuan 4 | 18（18 / 18） | 46 | 43.4 | 43.4 | 42.6 | 44.1 | 44.1 | 34.7 | 44.1 |
| Qwen4 Max | 20（20 / 20） | 10 | 37.3 | 51.1 | 51.4 | 51.4 | 51.4 | 47.8 | 51.4 |
| Qwen3.8 Max | 9（9 / 9） | 23 | 1.4 | 0.0 | 10.6 | 40.1 | 40.1 | 20.0 | 40.1 |
| GLM-5.4 | 16（16 / 16） | 57 | 36.1 | 36.1 | 48.0 | 48.1 | 48.1 | 30.6 | 48.1 |
| GLM-5.3 | 3（3 / 3） | 58 | 37.9 | 37.9 | 44.9 | 44.9 | 44.9 | 33.1 | 44.9 |
| MiniMax M3.1 Flash | 2（2 / 2） | 32 | 36.1 | 36.1 | 36.1 | 36.1 | 36.1 | 31.3 | 36.1 |
| Intern S2 | 1（1 / 1） | 111 | 3.6 | 0.0 | 3.6 | 3.6 | 3.6 | 1.9 | 3.6 |

- 本题此后换了参照：快照分按现行参照的锚点由原始误差重算，与正式成绩一致。

数据更新于 2026-12-11 23:51；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | RMSE \(E = 1.0320\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.5 | 52 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | RMSE \(E = 1.0456\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.9 | 23 次提交，211 分钟 | [`gpt-6.1-sol-iterative-1/`](solutions/v6.3/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | RMSE \(E = 1.4320\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 26.9 | 31 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | RMSE \(E = 1.2173\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.3 | 22 次提交，169 分钟 | [`claude-opus-5-5-iterative-1/`](solutions/v6.3/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | 无效提交（提交失败） | 任一用例失败或提交检查未通过记 0 | 0.0 | 43 分钟 | [`hy4-single-1/`](solutions/v6.3/hy4-single-1/) |
| Hunyuan 4 | 迭代 | RMSE \(E = 1.2144\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.5 | 31 次提交，196 分钟 | [`hy4-iterative-1/`](solutions/v6.3/hy4-iterative-1/) |
| Qwen3.8 Max | 单轮 | RMSE \(E = 1.1935\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 44.0 | 30 分钟 | [`qwen3.8-max-0902-single-1/`](solutions/v6.3/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | RMSE \(E = 1.1512\)，32 景（\(U = 1.8082\)，\(W = 1.1099\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 47.0 | 14 次提交，202 分钟 | [`qwen3.8-max-0902-iterative-1/`](solutions/v6.3/qwen3.8-max-0902-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`intern-s2-single-1/`](solutions/v6.3/intern-s2-single-1/) |
| Intern S2 | 迭代 | 无效提交（solution.py and README.md are required） | 任一用例失败或提交检查未通过记 0 | 0.0 | 0 次提交，240 分钟 | [`intern-s2-iterative-1/`](solutions/v6.3/intern-s2-iterative-1/) |

### GPT-6.1 Sol（单轮，v6.3）

低通估计通道差、把马赛克细节转移到四个通道，再用约 7.7k 参数的残差卷积网络修正（只用 2 张公开样例加增强训练），最后做以强度为引导的局部仿射回归。

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `polarization-demosaicking-v2-20261110T224315Z-da6c17`）；未复制的二进制或大文件：weights.npz（33,421 字节）。

### GPT-6.1 Sol（迭代，v6.3）

逐格双线性插值加通道差的偏振估计，用全部测量恢复共同细节引导，再用小型残差卷积网络修正，带结构门控与残差校准。

public 分数随测试提交：35.3（4 分钟） → 0.0（21 分钟） → 0.0（26 分钟） → 0.0（33 分钟） → 0.0（37 分钟） → 52.0（42 分钟） → 52.0（46 分钟） → 52.2（51 分钟） → 0.0（56 分钟） → 0.0（62 分钟） → 52.2（89 分钟） → 52.4（97 分钟） → 52.4（109 分钟） → 52.4（118 分钟） → 52.4（133 分钟） → 52.4（166 分钟） → 52.5（172 分钟） → 52.4（175 分钟） → 51.5（182 分钟） → 52.0（188 分钟） → 52.5（193 分钟） → 51.9（200 分钟） → 52.5（207 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/gpt-6.1-sol-iterative-1/source/)（提交 `polarization-demosaicking-v2-20261110T231338Z-f36b08`）；未复制的二进制或大文件：weights.npz（104,886 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/claude-opus-5-5-single-1/source/`](solutions/v6.3/claude-opus-5-5-single-1/source/)（提交 `polarization-demosaicking-v2-20261112T081428Z-924e95`）；未复制的二进制或大文件：gated_r4.npz（25,542 字节）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：47.3（20 分钟） → 51.0（31 分钟） → 0.0（35 分钟） → 0.0（38 分钟） → 0.0（59 分钟） → 0.0（66 分钟） → 0.0（72 分钟） → 52.1（78 分钟） → 0.0（86 分钟） → 0.0（93 分钟） → 52.0（98 分钟） → 0.0（101 分钟） → 0.0（105 分钟） → 0.0（112 分钟） → 47.0（117 分钟） → 50.0（127 分钟） → 0.0（131 分钟） → 51.6（138 分钟） → 51.3（141 分钟） → 51.9（145 分钟） → 52.2（157 分钟） → 52.2（166 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/claude-opus-5-5-iterative-1/source/)（提交 `polarization-demosaicking-v2-20261112T064029Z-017b5e`）；未复制的二进制或大文件：model.npz（19,330 字节）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/hy4-single-1/source/`](solutions/v6.3/hy4-single-1/source/)（提交 `polarization-demosaicking-v2-20261113T113200Z-32fbde`）；未复制的二进制或大文件：params.npz（25,312 字节）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：38.0（13 分钟） → 46.8（21 分钟） → 41.2（27 分钟） → 41.4（37 分钟） → 42.2（50 分钟） → 46.8（65 分钟） → 44.0（76 分钟） → 50.5（83 分钟） → 49.2（94 分钟） → 50.6（100 分钟） → 50.6（104 分钟） → 0.0（112 分钟） → 48.0（120 分钟） → 49.4（124 分钟） → 50.2（126 分钟） → 50.7（129 分钟） → 50.7（131 分钟） → 50.8（140 分钟） → 50.8（142 分钟） → 0.0（145 分钟） → 51.0（148 分钟） → 51.1（151 分钟） → 51.1（164 分钟） → 51.1（166 分钟） → 51.1（175 分钟） → 51.4（177 分钟） → 51.3（180 分钟） → 0.0（182 分钟） → 51.4（187 分钟） → 0.0（190 分钟） → 51.4（193 分钟）

源码 [`solutions/v6.3/hy4-iterative-1/source/`](solutions/v6.3/hy4-iterative-1/source/)（提交 `polarization-demosaicking-v2-20261113T142233Z-a57fcb`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/qwen3.8-max-0902-single-1/source/)（提交 `polarization-demosaicking-v2-20261113T120225Z-89850e`）。

### Qwen3.8 Max（迭代，v6.3）

public 分数随测试提交：34.7（78 分钟） → 26.0（100 分钟） → 37.0（128 分钟） → 39.8（133 分钟） → 37.8（139 分钟） → 39.7（144 分钟） → 35.8（148 分钟） → 34.6（160 分钟） → 36.9（165 分钟） → 40.1（179 分钟） → 39.5（183 分钟） → 39.7（190 分钟） → 39.4（195 分钟） → 40.1（200 分钟）

源码 [`solutions/v6.3/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/qwen3.8-max-0902-iterative-1/source/)（提交 `polarization-demosaicking-v2-20261113T101122Z-cd0499`）；未复制的二进制或大文件：filter_map_30_38.npy（153,728 字节）、filter_map_528_528.npy（35,819,648 字节）。

### Intern S2（单轮，v6.3）

书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/intern-s2-single-1/source/`](solutions/v6.3/intern-s2-single-1/source/)（提交 `polarization-demosaicking-v2-20261116T053043Z-b06743`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/intern-s2-iterative-1/source/`](solutions/v6.3/intern-s2-iterative-1/source/)（提交 `polarization-demosaicking-v2-20261116T093358Z-fd94ba`）。

## 模型成绩与解法（题目版本 v1.2 · 协议 v6.2）

协议 v6.2 单轮（2026-11-09 开发，11-10 评分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.5 | 单轮 | 平均 RMSE 0.97877，32/32 景通过（每景最多 0.710 秒） | \(100 - 50\,L/\text{强}\) | 55.9 | 46 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.2/claude-opus-5-5-single-1/) |

### Claude Opus 5.5（单轮，v6.2）

频率复用模型：把马赛克写成强度加两个偏振载波，载波用离线学到的 11×11 滤波器按局部结构方向加权解调，再在比值域做边缘感知平滑，只用 NumPy（FFT 卷积）。整批 RMSE 0.97877，比强参照（LEIC，1.10992）低 12%，也比 sol 的 v6.1 提交（1.09499）好。

第一次评分（11-10 03:53）31/32 景通过，第一个运行的景 1.003 秒超过 1 秒上限，其余 31 景 0.56–0.58 秒。它的耗时只取决于图像尺寸、与内容无关，判为评测环境的首景冷启动（与 sol 11-06 第一次评分相同），第一次记为未测；07:14 重评 32/32 通过，第一景 0.710 秒，仍是最慢的一景，说明首景偏慢是系统性的，已建议评分器加不计时的预热运行。

源码 [`solutions/v6.2/claude-opus-5-5-single-1/source/`](solutions/v6.2/claude-opus-5-5-single-1/source/)（提交 `polarization-demosaicking-20261109T124343Z-553533`）；未复制的二进制或大文件：kernels.npy（9,808 字节）。

## 模型成绩与解法（题目版本 v1.2 · 协议 v6.1）

协议 v6.1（2026-11-06）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol |  | 整批 RMSE 1.09499，32/32 景通过（每景最多 0.591 秒） | \(100-50E/H_5\) | 50.7 | 66 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.1/gpt-6.1-sol-single-1/) |

### GPT-6.1 Sol（，v6.1）

比强参照略好（19/32 景更好）。第一次评分时第一景因评测机调度核上的其他编译负载超过 1 秒被终止，按“平台故障不计”的约定记为未测，正式成绩取重评（默认决定，待讨论）。

源码 [`solutions/v6.1/gpt-6.1-sol-single-1/source/`](solutions/v6.1/gpt-6.1-sol-single-1/source/)（提交 `polarization-demosaicking-20261106T050331Z-a6d746`）。

</details>

## 观察与说明

- 题目原包的开发材料只有两组合成样例；反馈集用 Wen 等 2019 的公开数据集（105 景，裁成 1024×1024，LEIC 在 100/105 景上优于双线性），待出题人确认。
- 测试场景经过按参照表现的筛选（去掉了双线性比 LEIC 更准的场景），会放大两条参照之间的差距，已请出题人确认。
- 评分时第一景偶尔慢 0.14–0.5 秒，原因是镜像文件不在页缓存里；评分前先预热镜像文件，已消除。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
