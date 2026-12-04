# fluorescence-deconvolution v2：r4 强参照的私有标定（2026-12-04）

r4 由独立子 agent（Gemini 4 Neon，未接触任何模型提交）按 `SELECTION.md` 在公开数据上选定；这里记录它作为 50 分强参照在本机的私有标定，接入 v2（用户 12-03 决定给 fluorescence v2 补一个学习型人类参照，判定“参照偏弱”）。

## 方法

模型展开去卷积网络（MoDL-USRNet-3D，纯 NumPy 推理，float32 权重 3.81 MB）：精确零边界 3D 前向/伴随算子 + Tobit 去删失泊松–高斯噪声估计，交替数据一致步与一个小的 3D 卷积先验，2 折轴翻转自集成。文献见 `README.md`（USRNet Zhang 2020、MoDL Aggarwal 2019、CARE Weigert 2018、Deep Wiener Dong 2020 等）。仅用从题面模拟的 8000 个合成体训练，未用 96 个反馈例或 12 个 public-dev 例。

## 锚点（本机重测，store-v63）

| 集合 | 弱参照 RL20（U） | 强参照 r4（W） | 基线 ID |
| --- | --- | --- | --- |
| 私有计分集（96 例） | 0.715077 | 0.134315 | fluorescence-deconvolution-v2-20261204T032709Z-c6c5f4 |
| 反馈集（96 例） | 0.705420 | 0.130710 | fluorescence-deconvolution-v2-20261204T033046Z-d73019 |

- 弱参照仍为 RL20，不变；强参照由 r3（原始–对偶 KL + TV，W_私有 = 0.271553）换为 r4（W_私有 = 0.134315），误差减半多。
- 公开集复现（`var/raw/fluorescence-v2-r4/kit/eval.sh`）：E = 0.1295（样例 0.1194，反馈 0.1307），与子 agent 报告一致。
- 计时（`timing.sh`，36 次新进程）：均值 0.655 秒、最大 0.750 秒，满载下 0/36 超过 0.8×1.25 = 1.0 秒；安静窗口会更快。
- 运行时只 import numpy（无 torch/scipy），确定性，配置固定、不随机器速度自适应。

## 换参照的影响

v2 全部格子按新私有锚点重算（`scripts/grade/rescore-new-anchors.py`，原分留作 `score.<基线>.json`）：最强的 GPT-6.2 Sol 从 73.9 降到 49.3，GPT-6 Astra 71.4→48.2，整体回落到 50 分参照附近，无模型超过参照——符合“参照偏弱”的判定。题面第 69–71 行对 W 的描述、`task.json` 的 `references.strong`、工作区封存（public.tar）同步更新。
