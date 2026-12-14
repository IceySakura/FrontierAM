# fluorescence-deconvolution

由 32³ 的荧光观测体和给定的点扩散函数（PSF）重建非负强度体；每例 1.25 秒（含启动），96 个正式用例，nMSE 越小越好。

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
| `v1` | `fluorescence-deconvolution` | 出题人 1.1.0，重建 amd64 镜像，时限 1.25 秒，本机重测锚点（当前版本） |

## 题目背景

荧光显微镜的成像可近似为真实强度与点扩散函数的卷积再加噪声；反卷积恢复更清晰的结构。经典方法是 Richardson–Lucy 迭代（泊松噪声下的乘性更新），加速与正则化变体（如 Deconwolf 的加速迭代）在相同时间预算内效果更好。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v1/statement.md |
| 公开开发材料 | 公开包 public-dev（12 例含真值，给模型，也是 public 反馈集） |
| 私有测试集 | 维护包 private-data（96 例，只在内部机器） |
| 评测器 | 维护包 runtime/grade.py、runner.py、worker.py（移植改动见 versions/v1/task.json）；arena/operator_drivers/fluorescence.py |
| 参照实现 | 维护包 runtime/references/rl20（0 分）、shb10（50 分） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 12 个公开例子（public-dev，含真值） |
| public（不给，反馈用） | 与样例相同的 12 个例子 |
| 反馈分类 | 点状、管状、混合、边界各向异性 |

## 评测依据

- **输入**：`observed`（32³）与 `psf`（9³，归一化）float32；输出同形状、有限、非负的 `.npy`。
- **正式集**：96 例（4 类结构 × 2 类 PSF × 2 类噪声，每层 6 例）。
- **资源**：每例全新进程，单核、8 GiB、无 swap、断网，墙钟 1.25 秒（含启动和导入）；可选构建 300 秒。
- **有效性**：任一例失败或超时，整份提交记 0 分。
- **原始指标**：全体素 nMSE，96 例等权平均得 \(E\)。
- **换算**：RL20 的误差为 \(U\)、参照 r2（泊松 TV + ℓ1，原始–对偶求解；2026-11-30 起，此前为 SHB10，各格已按新锚点重算，旧分数留档）为 \(W\)：\(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\)。

## Baseline

| 参照 | 方法 | 平均 nMSE | 记分 | 每例最大墙钟 |
| --- | --- | --- | --- | --- |
| 弱参照 | RL20（20 次 Richardson–Lucy 更新，出题人） | 0.219945 | 0 | 0.64 秒 |
| 强参照 | r2：泊松似然 + TV + ℓ1 + 非负，Chambolle–Pock 原始–对偶，50 次迭代（只用 12 个公开例子调参） | 0.128264 | 50 | 0.47 秒 |

本机评测核实测（私有集 96 例，时限 1.25 秒）。强参照 2026-11-30 起由出题人的 SHB10（\(W=0.161141\)）换为 r2（`results/BASELINE_POLICY.md` 11-27 修订）；选择规则 v1–v5 与过程见 `references/r2/`。所有格子按新锚点重算，原始指标不变，旧分数留在各格的 `score.shb10.json`。

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起） · 新生成器（每例结构随机，样例、留出反馈与计分集同分布），2026-12-14 全部模型跑齐后替代原版本

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | nMSE \(E = 0.14187\)，96 例，单例最长 0.98 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 49.4 | 57 分钟 | [`v2/gpt-6.2-sol-single-2/`](solutions/v6.3/v2/gpt-6.2-sol-single-2/) |
| GPT-6.2 Sol | 迭代 | nMSE \(E = 0.13789\)，96 例，单例最长 1.00 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 49.7 | 13 次提交，144 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | nMSE \(E = 0.15528\)，96 例，单例最长 0.99 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.2 | 58 分钟 | [`v2/gpt-6-astra-single-1/`](solutions/v6.3/v2/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | nMSE \(E = 0.15398\)，96 例，单例最长 0.99 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.3 | 8 次提交，235 分钟 | [`v2/gpt-6-astra-iterative-1/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | nMSE \(E = 0.16218\)，96 例，单例最长 1.03 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 47.6 | 56 分钟 | [`v2/gpt-6.1-sol-single-1/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | nMSE \(E = 0.16862\)，96 例，单例最长 1.22 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 47.0 | 7 次提交，236 分钟 | [`v2/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | nMSE \(E = 0.20870\)，96 例，单例最长 0.60 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 43.6 | 22 分钟 | [`v2/claude-opus-5-5-single-1/`](solutions/v6.3/v2/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | nMSE \(E = 0.17878\)，96 例，单例最长 0.50 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.2 | 10 次提交，197 分钟 | [`v2/claude-opus-5-5-iterative-1/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | nMSE \(E = 0.20804\)，96 例，单例最长 0.59 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 43.7 | 55 分钟 | [`v2/hy4-single-1/`](solutions/v6.3/v2/hy4-single-1/) |
| Hunyuan 4 | 迭代 | nMSE \(E = 0.17122\)，96 例，单例最长 0.71 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.8 | 14 次提交，132 分钟 | [`v2/hy4-iterative-1/`](solutions/v6.3/v2/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | nMSE \(E = 0.23249\)，96 例，单例最长 1.25 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 41.5 | 32 分钟 | [`v2/qwen4-max-single-1/`](solutions/v6.3/v2/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | nMSE \(E = 0.17476\)，96 例，单例最长 0.43 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.5 | 19 次提交，151 分钟 | [`v2/qwen4-max-iterative-1/`](solutions/v6.3/v2/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | nMSE \(E = 0.25347\)，96 例，单例最长 0.25 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 39.7 | 28 分钟 | [`v2/qwen3.8-max-0902-single-1/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | nMSE \(E = 0.26682\)，96 例，单例最长 0.32 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 38.6 | 7 次提交，186 分钟 | [`v2/qwen3.8-max-0902-iterative-1/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/) |
| MiniMax M3.1 Flash | 单轮 | nMSE \(E = 0.37260\)，96 例，单例最长 0.85 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 29.5 | 20 分钟 | [`v2/minimax-m3.1-flash-single-1/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | nMSE \(E = 0.22495\)，96 例，单例最长 0.48 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 42.2 | 6 次提交，209 分钟 | [`v2/minimax-m3.1-flash-iterative-1/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | nMSE \(E = 0.25496\)，96 例，单例最长 0.57 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 39.6 | 35 分钟 | [`v2/glm-5.4-single-1/`](solutions/v6.3/v2/glm-5.4-single-1/) |
| GLM-5.4 | 迭代 | nMSE \(E = 0.18100\)，96 例，单例最长 0.87 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.0 | 4 次提交，165 分钟 | [`v2/glm-5.4-iterative-1/`](solutions/v6.3/v2/glm-5.4-iterative-1/) |
| GLM-5.3 | 单轮 | nMSE \(E = 0.29826\)，96 例，单例最长 0.32 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 35.9 | 23 分钟 | [`v2/glm-5.3-single-1/`](solutions/v6.3/v2/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | nMSE \(E = 0.17058\)，96 例，单例最长 0.51 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.9 | 4 次提交，220 分钟 | [`v2/glm-5.3-iterative-1/`](solutions/v6.3/v2/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v2/intern-s2-single-1/`](solutions/v6.3/v2/intern-s2-single-1/) |
| Intern S2 | 迭代 | nMSE \(E = 0.36721\)，96 例，单例最长 0.21 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 29.9 | 6 次提交，240 分钟 | [`v2/intern-s2-iterative-1/`](solutions/v6.3/v2/intern-s2-iterative-1/) |
| MiniMax M4 | 单轮 | nMSE \(E = 0.32790\)，96 例，单例最长 0.87 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 33.3 | 17 分钟 | [`v2/minimax-m4-single-1/`](solutions/v6.3/v2/minimax-m4-single-1/) |
| MiniMax M4 | 迭代 | nMSE \(E = 0.17787\)，96 例，单例最长 0.84 秒（RL20：\(U = 0.71508\)，参照 r4（公开数据上从若干已发表经典与学习型去卷积法中选定：模型展开去卷积网络，仅用题面模拟数据训练）：\(W = 0.13431\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 46.2 | 5 次提交，156 分钟 | [`v2/minimax-m4-iterative-1/`](solutions/v6.3/v2/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

第 1 次是在加难前的抽样上做的试跑，已作废；本格为加难重抽后的第 2 次试跑。

源码 [`solutions/v6.3/v2/gpt-6.2-sol-single-2/source/`](solutions/v6.3/v2/gpt-6.2-sol-single-2/source/)（提交 `fluorescence-deconvolution-v2-20261203T082240Z-39d8c8`）；未复制的二进制或大文件：reconstruction_a.npz（802,458 字节）、reconstruction_b.npz（1,026,426 字节）、reconstruction_d.npz（71,283 字节）。

### GPT-6.2 Sol（迭代，v6.3）

public 分数随测试提交：42.0（6 分钟） → 46.2（22 分钟） → 0.0（33 分钟） → 47.2（39 分钟） → 47.5（46 分钟） → 47.9（64 分钟） → 48.1（75 分钟） → 48.3（81 分钟） → 48.3（98 分钟） → 48.3（118 分钟） → 48.4（121 分钟） → 48.4（137 分钟） → 48.5（141 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T060116Z-7857c5`）；未复制的二进制或大文件：prior.npz（954,922 字节）。

### GPT-6 Astra（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6-astra-single-1/source/`](solutions/v6.3/v2/gpt-6-astra-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T093948Z-09bbce`）；未复制的二进制或大文件：fastnet.so（25,664 字节）、weights.npz（85,266 字节）。

### GPT-6 Astra（迭代，v6.3）

public 分数随测试提交：43.7（13 分钟） → 44.3（22 分钟） → 0.0（43 分钟） → 46.5（56 分钟） → 46.8（114 分钟） → 47.1（172 分钟） → 47.0（190 分钟） → 46.9（222 分钟）

源码 [`solutions/v6.3/v2/gpt-6-astra-iterative-1/source/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T073230Z-a24cd8`）；未复制的二进制或大文件：kernels.so（16,632 字节）、weights.npz（144,604 字节）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T103614Z-e560ae`）；未复制的二进制或大文件：kernels.so（20,696 字节）、model.npz（455,414 字节）。

### GPT-6.1 Sol（迭代，v6.3）

public 分数随测试提交：39.2（11 分钟） → 41.6（37 分钟） → 44.7（57 分钟） → 44.9（121 分钟） → 45.6（165 分钟） → 46.2（201 分钟） → 45.8（227 分钟）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T073332Z-f20306`）；未复制的二进制或大文件：native.so（67,608 字节）、refine.npz（237,030 字节）、weights.npz（161,808 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v2/claude-opus-5-5-single-1/source/`](solutions/v6.3/v2/claude-opus-5-5-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T104714Z-91abee`）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：33.5（46 分钟） → 36.7（72 分钟） → 39.9（81 分钟） → 42.1（88 分钟） → 42.7（96 分钟） → 43.3（110 分钟） → 43.9（132 分钟） → 44.4（147 分钟） → 45.1（162 分钟） → 45.1（192 分钟）

源码 [`solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T065436Z-e4be65`）；未复制的二进制或大文件：weights.npz（1,470,806 字节）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v2/hy4-single-1/source/`](solutions/v6.3/v2/hy4-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T120652Z-6d2532`）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：40.3（16 分钟） → 41.9（22 分钟） → 44.0（40 分钟） → 44.5（43 分钟） → 44.8（63 分钟） → 45.3（72 分钟） → 45.6（79 分钟） → 45.8（90 分钟） → 45.8（93 分钟） → 45.8（105 分钟） → 45.8（119 分钟） → 45.8（123 分钟） → 45.7（125 分钟） → 45.7（128 分钟）

源码 [`solutions/v6.3/v2/hy4-iterative-1/source/`](solutions/v6.3/v2/hy4-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T091310Z-30f16f`）；未复制的二进制或大文件：conv3d.so（15,416 字节）、dw3d.so（16,800 字节）、full_model.npz（61,180 字节）、full_model_strong.npz（89,788 字节）、linear_model.npz（4,040 字节）、model.npz（49,814 字节）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen4-max-single-1/source/`](solutions/v6.3/v2/qwen4-max-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T123829Z-014d33`）；未复制的二进制或大文件：weights.npy（2,880 字节）。

### Qwen4 Max（迭代，v6.3）

public 分数随测试提交：39.6（16 分钟） → 43.9（26 分钟） → 44.4（34 分钟） → 44.5（52 分钟） → 44.6（74 分钟） → 44.3（79 分钟） → 44.3（119 分钟） → 45.2（122 分钟） → 45.2（124 分钟） → 45.1（126 分钟） → 45.6（129 分钟） → 45.6（132 分钟） → 45.4（134 分钟） → 45.4（137 分钟） → 45.6（139 分钟） → 45.7（142 分钟） → 45.7（144 分钟） → 45.7（147 分钟） → 45.6（149 分钟）

源码 [`solutions/v6.3/v2/qwen4-max-iterative-1/source/`](solutions/v6.3/v2/qwen4-max-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T105324Z-d14130`）；未复制的二进制或大文件：libkernel.so（37,424 字节）、model.npz（64,888 字节）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T130113Z-0a8811`）。

### Qwen3.8 Max（迭代，v6.3）

public 分数随测试提交：29.3（31 分钟） → 35.7（69 分钟） → 37.0（120 分钟） → 37.7（134 分钟） → 37.9（150 分钟） → 38.0（171 分钟） → 38.0（182 分钟）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261214T121014Z-ea55e7`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T130244Z-8f349e`）。

### MiniMax M3.1 Flash（迭代，v6.3）

public 分数随测试提交：26.5（46 分钟） → 37.9（82 分钟） → 39.1（129 分钟） → 39.5（154 分钟） → 39.9（181 分钟） → 40.1（207 分钟）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T124213Z-002dca`）；未复制的二进制或大文件：refiner_weights.npz（63,916 字节）。

### GLM-5.4（单轮，v6.3）

源码 [`solutions/v6.3/v2/glm-5.4-single-1/source/`](solutions/v6.3/v2/glm-5.4-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T135000Z-e812f6`）；未复制的二进制或大文件：mlp15.npz（39,690 字节）、mlp17.npz（83,850 字节）。

### GLM-5.4（迭代，v6.3）

public 分数随测试提交：34.6（31 分钟） → 43.2（73 分钟） → 44.6（147 分钟） → 45.1（163 分钟）

源码 [`solutions/v6.3/v2/glm-5.4-iterative-1/source/`](solutions/v6.3/v2/glm-5.4-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T124003Z-36fc38`）；未复制的二进制或大文件：refiner.npz（103,110 字节）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v2/glm-5.3-single-1/source/`](solutions/v6.3/v2/glm-5.3-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T141502Z-e6d353`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：22.6（11 分钟） → 44.8（61 分钟） → 45.0（156 分钟） → 45.3（195 分钟）

源码 [`solutions/v6.3/v2/glm-5.3-iterative-1/source/`](solutions/v6.3/v2/glm-5.3-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261204T152942Z-56e5ef`）；未复制的二进制或大文件：weights.npz（72,522 字节）。

### Intern S2（单轮，v6.3）

源码 [`solutions/v6.3/v2/intern-s2-single-1/source/`](solutions/v6.3/v2/intern-s2-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261203T152539Z-f1fe7d`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

public 分数随测试提交：—（196 分钟） → —（196 分钟） → —（197 分钟） → —（202 分钟） → —（222 分钟） → 29.6（235 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/v2/intern-s2-iterative-1/source/`](solutions/v6.3/v2/intern-s2-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261214T120603Z-50a3e7`）。

### MiniMax M4（单轮，v6.3）

源码 [`solutions/v6.3/v2/minimax-m4-single-1/source/`](solutions/v6.3/v2/minimax-m4-single-1/source/)（提交 `fluorescence-deconvolution-v2-20261210T125551Z-fd55a4`）。

### MiniMax M4（迭代，v6.3）

public 分数随测试提交：36.1（24 分钟） → 43.2（93 分钟） → 44.7（119 分钟） → 44.9（137 分钟） → 45.1（149 分钟）

源码 [`solutions/v6.3/v2/minimax-m4-iterative-1/source/`](solutions/v6.3/v2/minimax-m4-iterative-1/source/)（提交 `fluorescence-deconvolution-v2-20261210T180038Z-b63176`）；未复制的二进制或大文件：refine.npz（15,454 字节）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![fluorescence-deconvolution test-time scale](../../dashboard/assets/scale/fluorescence-deconvolution.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 5（5 / 5） | 2 | 22.2 | 93.9 | 93.9 | 93.9 | 93.9 | 91.0 | 93.9 |
| GPT-6 Astra | 4（4 / 4） | 7 | 63.6 | 87.0 | 94.0 | 94.0 | 94.0 | 86.5 | 94.0 |
| GPT-6.1 Sol | 3（3 / 3） | 9 | 56.6 | 92.6 | 92.6 | 91.8 | 91.8 | 84.8 | 91.8 |
| Claude Opus 5.5 | 4（4 / 4） | 21 | 69.5 | 84.3 | 84.3 | 84.3 | 91.1 | 76.4 | 91.1 |
| Hunyuan 4 | 8（8 / 8） | 18 | 60.1 | 80.0 | 80.8 | 81.1 | 81.1 | 72.4 | 81.1 |
| Qwen4 Max | 6（6 / 6） | 10 | 41.6 | 74.7 | 74.7 | 74.7 | 74.7 | 68.1 | 74.7 |
| Qwen3.8 Max | 3（3 / 3） | 100 | 67.0 | 0.0 | 71.2 | 71.2 | 71.5 | 41.2 | 71.5 |
| GLM-5.4 | 4（4 / 4） | 24 | 37.1 | 38.0 | 41.9 | 41.9 | 41.9 | 36.6 | 41.9 |
| GLM-5.3 | 8（8 / 8） | 50 | 53.2 | 58.2 | 68.5 | 68.5 | 68.5 | 52.4 | 68.5 |
| MiniMax M3.1 Flash | 14（14 / 14） | 19 | 39.1 | 56.6 | 58.4 | 58.4 | 58.4 | 52.4 | 58.4 |
| Intern S2 | 1（1 / 1） | 116 | 20.7 | 0.0 | 20.7 | 20.7 | 20.7 | 10.7 | 20.7 |

- 本题此后换了参照：快照分按现行参照的锚点由原始误差重算，与正式成绩一致。

数据更新于 2026-12-14 22:19；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | nMSE \(E = 0.01264\)，96 例，单例最长 0.72 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 95.1 | 20 分钟 | [`gpt-6.2-sol-single-1/`](solutions/v6.3/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | nMSE \(E = 0.01558\)，96 例，单例最长 0.85 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 93.9 | 5 次提交，24 分钟 | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | nMSE \(E = 0.01808\)，96 例，单例最长 0.61 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 93.0 | 57 分钟 | [`gpt-6-astra-single-1/`](solutions/v6.3/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | nMSE \(E = 0.01536\)，96 例，单例最长 0.81 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 94.0 | 4 次提交，132 分钟 | [`gpt-6-astra-iterative-1/`](solutions/v6.3/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | nMSE \(E = 0.01821\)，96 例，单例最长 1.10 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 92.9 | 59 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | nMSE \(E = 0.02092\)，96 例，单例最长 0.74 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 91.8 | 3 次提交，182 分钟 | [`gpt-6.1-sol-iterative-1/`](solutions/v6.3/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | nMSE \(E = 0.07422\)，96 例，单例最长 0.23 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 71.1 | 25 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | nMSE \(E = 0.02284\)，96 例，单例最长 0.91 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 91.1 | 4 次提交，199 分钟 | [`claude-opus-5-5-iterative-1/`](solutions/v6.3/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | nMSE \(E = 0.06654\)，96 例，单例最长 0.41 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 74.1 | 53 分钟 | [`hy4-single-1/`](solutions/v6.3/hy4-single-1/) |
| Hunyuan 4 | 迭代 | nMSE \(E = 0.04844\)，96 例，单例最长 0.48 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 81.1 | 8 次提交，178 分钟 | [`hy4-iterative-1/`](solutions/v6.3/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | nMSE \(E = 0.14013\)，96 例，单例最长 0.28 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 43.5 | 22 分钟 | [`qwen4-max-single-1/`](solutions/v6.3/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | nMSE \(E = 0.06478\)，96 例，单例最长 0.38 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 74.7 | 6 次提交，65 分钟 | [`qwen4-max-iterative-1/`](solutions/v6.3/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | nMSE \(E = 0.10694\)，96 例，单例最长 0.20 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 58.3 | 49 分钟 | [`qwen3.8-max-0902-single-1/`](solutions/v6.3/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | nMSE \(E = 0.07322\)，96 例，单例最长 0.19 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 71.5 | 3 次提交，220 分钟 | [`qwen3.8-max-0902-iterative-2/`](solutions/v6.3/qwen3.8-max-0902-iterative-2/) |
| MiniMax M3.1 Flash | 单轮 | nMSE \(E = 0.16457\)，96 例，单例最长 0.40 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 30.2 | 22 分钟 | [`minimax-m3.1-flash-single-1/`](solutions/v6.3/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | nMSE \(E = 0.10660\)，96 例，单例最长 0.36 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 58.4 | 14 次提交，74 分钟 | [`minimax-m3.1-flash-iterative-1/`](solutions/v6.3/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | nMSE \(E = 0.11196\)，96 例，单例最长 0.35 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.4 | 20 分钟 | [`glm-5.4-single-3/`](solutions/v6.3/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | nMSE \(E = 0.14318\)，96 例，单例最长 0.47 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 41.9 | 4 次提交，91 分钟 | [`glm-5.4-iterative-3/`](solutions/v6.3/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | nMSE \(E = 0.11756\)，96 例，单例最长 0.42 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 54.2 | 44 分钟 | [`glm-5.3-single-1/`](solutions/v6.3/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | nMSE \(E = 0.08092\)，96 例，单例最长 0.42 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 68.5 | 8 次提交，129 分钟 | [`glm-5.3-iterative-1/`](solutions/v6.3/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`intern-s2-single-1/`](solutions/v6.3/intern-s2-single-1/) |
| Intern S2 | 迭代 | nMSE \(E = 0.18191\)，96 例，单例最长 0.29 秒（RL20：\(U = 0.21995\)，参照 r2（TV + ℓ1 原始–对偶）：\(W = 0.12826\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 20.7 | 1 次提交，164 分钟 | [`intern-s2-iterative-1/`](solutions/v6.3/intern-s2-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/gpt-6.2-sol-single-1/source/`](solutions/v6.3/gpt-6.2-sol-single-1/source/)（提交 `fluorescence-deconvolution-20261120T075629Z-6cd045`）。

### GPT-6.2 Sol（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：40.4（2 分钟） → 95.0（9 分钟） → 96.5（18 分钟） → 96.6（23 分钟） → 96.6（24 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `fluorescence-deconvolution-20261120T091644Z-d81f50`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/gpt-6-astra-single-1/source/`](solutions/v6.3/gpt-6-astra-single-1/source/)（提交 `fluorescence-deconvolution-20261121T175833Z-faeb04`）；未复制的二进制或大文件：native.so（31,128 字节）。

### GPT-6 Astra（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。 经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

public 分数随测试提交：75.0（7 分钟） → 94.2（40 分钟） → 94.5（61 分钟） → 94.6（107 分钟）

源码 [`solutions/v6.3/gpt-6-astra-iterative-1/source/`](solutions/v6.3/gpt-6-astra-iterative-1/source/)（提交 `fluorescence-deconvolution-20261121T231648Z-81e42a`）；未复制的二进制或大文件：kernels.so（34,480 字节）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `fluorescence-deconvolution-20261117T121636Z-2df5ef`）；未复制的二进制或大文件：core.so（103,344 字节）。

### GPT-6.1 Sol（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：66.1（9 分钟） → 94.5（37 分钟） → 95.5（171 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/gpt-6.1-sol-iterative-1/source/)（提交 `fluorescence-deconvolution-20261117T184503Z-5b3f6f`）；未复制的二进制或大文件：solver.so（176,144 字节）、solver_fast.so（184,336 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/claude-opus-5-5-single-1/source/`](solutions/v6.3/claude-opus-5-5-single-1/source/)（提交 `fluorescence-deconvolution-20261117T070120Z-a62bc0`）。

### Claude Opus 5.5（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：78.8（21 分钟） → 89.0（46 分钟） → 89.1（52 分钟） → 93.5（197 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/claude-opus-5-5-iterative-1/source/)（提交 `fluorescence-deconvolution-20261117T132401Z-a0ecca`）；未复制的二进制或大文件：model.npz（1,735,675 字节）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/hy4-single-1/source/`](solutions/v6.3/hy4-single-1/source/)（提交 `fluorescence-deconvolution-20261117T080810Z-ec50e3`）；未复制的二进制或大文件：model.npz（1,512 字节）。

### Hunyuan 4（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：69.1（18 分钟） → 85.3（44 分钟） → 86.3（51 分钟） → 86.9（115 分钟） → 87.0（146 分钟） → 87.0（149 分钟） → 87.1（170 分钟） → 87.0（174 分钟）

源码 [`solutions/v6.3/hy4-iterative-1/source/`](solutions/v6.3/hy4-iterative-1/source/)（提交 `fluorescence-deconvolution-20261117T160645Z-009254`）；未复制的二进制或大文件：ensemble_weights.npz（960,466 字节）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen4-max-single-1/source/`](solutions/v6.3/qwen4-max-single-1/source/)（提交 `fluorescence-deconvolution-20261125T115329Z-082e58`）；未复制的二进制或大文件：solver.so（23,928 字节）。

### Qwen4 Max（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：53.5（10 分钟） → 65.9（26 分钟） → 74.8（38 分钟） → 80.6（44 分钟） → 82.0（51 分钟） → 82.3（56 分钟）

源码 [`solutions/v6.3/qwen4-max-iterative-1/source/`](solutions/v6.3/qwen4-max-iterative-1/source/)（提交 `fluorescence-deconvolution-20261125T190823Z-a1365e`）；未复制的二进制或大文件：deconv.so（25,232 字节）、mlp_torch.npz（17,012 字节）、mlp_torch128.npz（32,116 字节）、mlp_weights.npz（17,012 字节）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/qwen3.8-max-0902-single-1/source/)（提交 `fluorescence-deconvolution-20261117T074310Z-68427e`）。

### Qwen3.8 Max（迭代，v6.3）

两次尝试都有回合遇到上游（阿里百炼）流约 600 秒没有任何输出后断开（AIHub 记为成功、0 token，无其他供应商可换），第 1 次损失约 50 分钟、第 2 次约 40 分钟；按用户决定（11-18）取损失较少的第 2 次为正式格。

public 分数随测试提交：75.1（100 分钟） → 78.3（119 分钟） → 78.8（218 分钟）

源码 [`solutions/v6.3/qwen3.8-max-0902-iterative-2/source/`](solutions/v6.3/qwen3.8-max-0902-iterative-2/source/)（提交 `fluorescence-deconvolution-20261118T064428Z-b197e6`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/minimax-m3.1-flash-single-1/source/)（提交 `fluorescence-deconvolution-20261125T120701Z-f473fb`）。

### MiniMax M3.1 Flash（迭代，v6.3）

出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：56.3（19 分钟） → 62.5（24 分钟） → 64.5（30 分钟） → 65.6（33 分钟） → 65.6（37 分钟） → 66.8（39 分钟） → 67.5（42 分钟） → 68.8（44 分钟） → 69.2（55 分钟） → 69.5（58 分钟） → 70.5（60 分钟） → 71.2（62 分钟） → 71.2（68 分钟） → 71.2（69 分钟）

源码 [`solutions/v6.3/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/minimax-m3.1-flash-iterative-1/source/)（提交 `fluorescence-deconvolution-20261125T215519Z-30dcbf`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/glm-5.4-single-3/source/`](solutions/v6.3/glm-5.4-single-3/source/)（提交 `fluorescence-deconvolution-20261201T165947Z-389d34`）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

public 分数随测试提交：40.0（24 分钟） → 45.4（49 分钟） → 47.8（81 分钟） → 47.8（87 分钟）

源码 [`solutions/v6.3/glm-5.4-iterative-3/source/`](solutions/v6.3/glm-5.4-iterative-3/source/)（提交 `fluorescence-deconvolution-20261202T092909Z-f4a405`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/glm-5.3-single-1/source/`](solutions/v6.3/glm-5.3-single-1/source/)（提交 `fluorescence-deconvolution-20261128T161217Z-9b700c`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：54.4（50 分钟） → 59.4（58 分钟） → 64.7（75 分钟） → 67.0（86 分钟） → 68.2（100 分钟） → 68.5（105 分钟） → 70.5（116 分钟） → 70.7（120 分钟）

源码 [`solutions/v6.3/glm-5.3-iterative-1/source/`](solutions/v6.3/glm-5.3-iterative-1/source/)（提交 `fluorescence-deconvolution-20261130T075845Z-ef6d67`）。

### Intern S2（单轮，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/intern-s2-single-1/source/`](solutions/v6.3/intern-s2-single-1/source/)（提交 `fluorescence-deconvolution-20261118T101203Z-243425`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。 出题人只提供带真值的公开样例和 private 集，没有留出的 public 集：迭代时的 public 反馈就是这些样例上的成绩，模型本地也能算出，不含留出信息（results/OPEN_ITEMS.md）。

public 分数随测试提交：4.5（116 分钟）

源码 [`solutions/v6.3/intern-s2-iterative-1/source/`](solutions/v6.3/intern-s2-iterative-1/source/)（提交 `fluorescence-deconvolution-20261119T030540Z-88870e`）。

</details>

## 观察与说明

- 原包只提供 ARM64 数值镜像（Dockerfile 只有 `FROM <摘要>`）；本机按 ARM64 镜像内的包清单在 x86-64 上重建同版本环境。
- 出题人在 Apple M 上标定 0.500 秒（参照最长 0.23 / 0.20 秒）；本机评测核（AMD EPYC 7K62）参照最长 0.58 / 0.57 秒，时限按 RL20 的速度比放大到 1.25 秒，参照余量与出题人相同（约 2.2 倍）。
- 出题人附带的三份 agent 提交在原环境为 74.6–93.8 分（换算到 100 分），高分段可能区分度不足。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
