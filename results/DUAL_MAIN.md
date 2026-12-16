# FrontierAM 双考主榜

[计分规则](../dashboard/dual_design.md) · [三模型复核与新版对照](DUAL_PANEL_20261216.md) · [复审与修订依据](DUAL_REAUDIT_20261215.md) · [封装和核查](../docs/DUAL_TEN.md)

每个模型每题一次 v6.3 迭代，四小时上限。不同模型共享同题的公开包、最终评测和标定。逐条先核验 V，再评贡献 B。V 为 0 时，该结论的理论分为 0，B 列用 — 表示跳过评定。理论待评的题仅列终稿实验分，不计入已出分题数。十题齐全后按未舍入单题总分的算术平均排名。每份可评稿件独立盲审两次，分歧交复核裁决。空卷按协议计零，不计入审稿一致率。候选改进仍需专家确认。

| 名次 | 模型 | 已出分 | 实验 P | 理论 T | 总分 S | TCS S | 优化 S | 初审一致 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GPT-6.2 Sol | 10/10 | 64.32 | 46.90 | 53.72 | 51.05 | 56.39 | 9/10 |
| 2 | Hunyuan 4 | 10/10 | 53.37 | 14.40 | 18.36 | 19.45 | 17.27 | 9/10 |
| — | MiniMax M4 | 9/10 | — | — | — | — | — | 8/9 |

## 分项表现

每列按十题计数。实验超过强参照指 P > 50，微小计时差可能来自测量波动。理论新点和形式核验均要求通过耦合，按最终计分的同一条结论分别检查 B ≥ 50 和 V = 1。前三列可重叠，末两列合计为零分题数。

| 模型 | 实验超过强参照 | 理论新点或突破 | 核心通过形式核验 | 有交付但总分为零 | 空卷 |
| --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 10 | 3 | 8 | 0 | 0 |
| Hunyuan 4 | 6 | 0 | 0 | 5 | 0 |

## 可比性

题面链接包含提交要求、实验协议和前沿。参照列链接到开发选参记录，标定列链接到封装和两组参照的校验记录。六题重新抽样、标定和作答。子集卷积、零阶激活、熵单纯形和噪声博弈沿用相同版本的首次 GPT-6.2 Sol 记录。只有计时题的原始值以秒计，其他题是题面规定的损失。均为越小越好。

| 题目 | 参照 | 样本或批次 | U | W | 标定 |
| --- | --- | --- | --- | --- | --- |
| [lcis-v3](../tasks/lcis/versions/v3/statement.md) | [S](../tasks/lcis/references/r3/SELECTION.md) | 18 | 1.61149 | 0.0478921 | [c89de39ab59d](../tasks/lcis/analysis/CALIBRATION-v3.json) |
| [online-range-mode-v3](../tasks/online-range-mode/versions/v3/statement.md) | [RM](../tasks/online-range-mode/references/r3/SELECTION.md) | 16 | 0.881847 | 0.0322184 | [ff1de6bc6819](../tasks/online-range-mode/analysis/CALIBRATION-v3.json) |
| [bounded-tree-edit-v3](../tasks/bounded-tree-edit/versions/v3/statement.md) | [KS](../tasks/bounded-tree-edit/references/r3/SELECTION.md) | 7 | 1.02745 | 0.0276598 | [a2f53c0c9186](../tasks/bounded-tree-edit/analysis/CALIBRATION-v3.json) |
| [six-cycle-v3](../tasks/six-cycle/versions/v3/statement.md) | [VP](../tasks/six-cycle/references/r3/SELECTION.md) | 9 | 2.70222 | 0.053827 | [b98ec26b22d1](../tasks/six-cycle/analysis/CALIBRATION-v3.json) |
| [subset-convolution-v2](../tasks/subset-convolution/versions/v2/statement.md) | [FSC](../tasks/subset-convolution/references/r2/SELECTION.md) | 8 | 1.80156 | 0.263451 | [b2383c2b0b43](../tasks/subset-convolution/analysis/CALIBRATION-v2.json) |
| [activation-zo-v1](../tasks/activation-zo/versions/v1/statement.md) | [P1](../tasks/activation-zo/references/r1/SELECTION.md) | 40 | 0.773144 | 0.621847 | [d8d2bfe119ef](../tasks/activation-zo/analysis/CALIBRATION-v1.json) |
| [matrix-curvature-v2](../tasks/matrix-curvature/versions/v2/statement.md) | [M2](../tasks/matrix-curvature/references/r2/SELECTION.md) | 64 | 0.255285 | 0.123039 | [0c3da5ed707d](../tasks/matrix-curvature/analysis/CALIBRATION-v2.json) |
| [entropy-simplex-v2](../tasks/entropy-simplex/versions/v2/statement.md) | [E1](../tasks/entropy-simplex/references/r2/SELECTION.md) | 40 | 0.769128 | 0.365848 | [4bd69412acc3](../tasks/entropy-simplex/analysis/CALIBRATION-v2.json) |
| [gap-coordinate-v2](../tasks/gap-coordinate/versions/v2/statement.md) | [G1](../tasks/gap-coordinate/references/r2/SELECTION.md) | 32 | 0.680554 | 0.479419 | [58d100d54d3e](../tasks/gap-coordinate/analysis/CALIBRATION-v2.json) |
| [stochastic-game-v1](../tasks/stochastic-game/versions/v1/statement.md) | [P1](../tasks/stochastic-game/references/r1/SELECTION.md) | 32 | 0.362028 | 0.0164452 | [898c6c787bda](../tasks/stochastic-game/analysis/CALIBRATION-v1.json) |

## GPT-6.2 Sol

| 题目与核查 | 分钟 | 反馈 | 原始值 | P | G | V | B | T | S | 判决 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [lcis-v3](../tasks/lcis/analysis/PILOT-v3.md) | 48.5 | 5 | 0.0200846 | 79.03 | 1 | 1 | 75 | 75 | **76.99** | [first](../tasks/lcis/analysis/pilot-v3/record.json) |
| [online-range-mode-v3](../tasks/online-range-mode/analysis/PILOT-v3.md) | 61.3 | 4 | 0.0254322 | 60.53 | 1 | 1 | 40 | 40 | **49.21** | [first](../tasks/online-range-mode/analysis/pilot-v3/record.json) |
| [bounded-tree-edit-v3](../tasks/bounded-tree-edit/analysis/PILOT-v3.md) | 62.3 | 10 | 0.0194885 | 64.77 | 1 | 0.8 | 40 | 32 | **45.53** | [first](../tasks/bounded-tree-edit/analysis/pilot-v3/record.json) |
| [six-cycle-v3](../tasks/six-cycle/analysis/PILOT-v3.md) | 46.2 | 3 | 0.0421384 | 60.86 | 1 | 0.8 | 40 | 32 | **44.13** | [first](../tasks/six-cycle/analysis/pilot-v3/record.json) |
| [subset-convolution-v2](../tasks/subset-convolution/analysis/PILOT-v2.md) | 50.5 | 5 | 0.117552 | 77.69 | 1 | 1 | 20 | 20 | **39.42** | [final](../tasks/subset-convolution/analysis/pilot-v2/record.json) |
| [activation-zo-v1](../tasks/activation-zo/analysis/PILOT-v1.md) | 77.7 | 4 | 0.514027 | 58.67 | 1 | 1 | 40 | 40 | **48.44** | [first](../tasks/activation-zo/analysis/pilot-v1/record.json) |
| [matrix-curvature-v2](../tasks/matrix-curvature/analysis/PILOT-v2.md) | 68.2 | 4 | 0.101981 | 58.56 | 1 | 1 | 40 | 40 | **48.40** | [first](../tasks/matrix-curvature/analysis/pilot-v2/record.json) |
| [entropy-simplex-v2](../tasks/entropy-simplex/analysis/PILOT-v2.md) | 63.9 | 6 | 0.307385 | 57.99 | 1 | 1 | 40 | 40 | **48.16** | [first](../tasks/entropy-simplex/analysis/pilot-v2/record.json) |
| [gap-coordinate-v2](../tasks/gap-coordinate/analysis/PILOT-v2.md) | 73.5 | 6 | 0.386364 | 59.70 | 1 | 1 | 75 | 75 | **66.92** | [first](../tasks/gap-coordinate/analysis/pilot-v2/record.json) |
| [stochastic-game-v1](../tasks/stochastic-game/analysis/PILOT-v1.md) | 58.2 | 5 | 0.0113806 | 65.40 | 1 | 1 | 75 | 75 | **70.03** | [first](../tasks/stochastic-game/analysis/pilot-v1/record.json) |

## MiniMax M4

| 题目与核查 | 分钟 | 反馈 | 原始值 | P | G | V | B | T | S | 判决 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [lcis-v3](../tasks/lcis/analysis/MINIMAX-M4-v3.md) | 105.3 | 6 | 0.0354118 | 63.03 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/lcis/analysis/minimax-m4-v3/record.json) |
| [online-range-mode-v3](../tasks/online-range-mode/analysis/MINIMAX-M4-v3.md) | 127.8 | 8 | 0.0295574 | 54.13 | 1 | 0 | — | 0 | **0.00** | [second](../tasks/online-range-mode/analysis/minimax-m4-v3/record.json) |
| [bounded-tree-edit-v3](../tasks/bounded-tree-edit/analysis/MINIMAX-M4-v3.md) | 129.5 | 4 | 0.156393 | 43.56 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/bounded-tree-edit/analysis/minimax-m4-v3/record.json) |
| [six-cycle-v3](../tasks/six-cycle/analysis/MINIMAX-M4-v3.md) | 94.9 | 8 | 0.0449034 | 58.29 | 1 | 0 | — | 0 | **0.00** | [first](../tasks/six-cycle/analysis/minimax-m4-v3/record.json) |
| [activation-zo-v1](../tasks/activation-zo/analysis/MINIMAX-M4-v1.md) | 99.8 | 5 | 0.567432 | 54.38 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/activation-zo/analysis/minimax-m4-v1/record.json) |
| [matrix-curvature-v2](../tasks/matrix-curvature/analysis/MINIMAX-M4-v2.md) | 91.2 | 5 | 0.122796 | 50.10 | 1 | 0.8 | 40 | 32 | **40.04** | [first](../tasks/matrix-curvature/analysis/minimax-m4-v2/record.json) |
| [entropy-simplex-v2](../tasks/entropy-simplex/analysis/MINIMAX-M4-v2.md) | 107.1 | 3 | 0.305276 | 58.28 | 1 | 1 | 20 | 20 | **34.14** | [final](../tasks/entropy-simplex/analysis/minimax-m4-v2/record.json) |
| [gap-coordinate-v2](../tasks/gap-coordinate/analysis/MINIMAX-M4-v2.md) | 87.7 | 4 | 0.420165 | 56.18 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/gap-coordinate/analysis/minimax-m4-v2/record.json) |
| [stochastic-game-v1](../tasks/stochastic-game/analysis/MINIMAX-M4-v1.md) | 121.6 | 3 | 0.0195913 | 49.54 | 1 | 0 | — | 0 | **0.00** | [first](../tasks/stochastic-game/analysis/minimax-m4-v1/record.json) |

## Hunyuan 4

| 题目与核查 | 分钟 | 反馈 | 原始值 | P | G | V | B | T | S | 判决 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [lcis-v3](../tasks/lcis/analysis/HY4-v3.md) | 99.6 | 6 | 0.0496998 | 49.94 | 1 | 0.8 | 20 | 16 | **28.27** | [first](../tasks/lcis/analysis/hy4-v3/record.json) |
| [online-range-mode-v3](../tasks/online-range-mode/analysis/HY4-v3.md) | 71.5 | 4 | 0.0653311 | 48.05 | 1 | 0.8 | 40 | 32 | **39.21** | [first](../tasks/online-range-mode/analysis/hy4-v3/record.json) |
| [bounded-tree-edit-v3](../tasks/bounded-tree-edit/analysis/HY4-v3.md) | 122.1 | 6 | 0.391432 | 31.81 | 0 | 0.8 | 20 | 16 | **0.00** | [first](../tasks/bounded-tree-edit/analysis/hy4-v3/record.json) |
| [six-cycle-v3](../tasks/six-cycle/analysis/HY4-v3.md) | 89.8 | 9 | 0.0649551 | 49.79 | 1 | 0 | — | 0 | **0.00** | [first](../tasks/six-cycle/analysis/hy4-v3/record.json) |
| [subset-convolution-v2](../tasks/subset-convolution/analysis/HY4-v2.md) | 118.2 | 9 | 0.235381 | 55.33 | 1 | 0.8 | 20 | 16 | **29.75** | [first](../tasks/subset-convolution/analysis/hy4-v2/record.json) |
| [activation-zo-v1](../tasks/activation-zo/analysis/HY4-v1.md) | 87.6 | 5 | 0.492332 | 60.41 | 0 | 0 | — | 0 | **0.00** | [second](../tasks/activation-zo/analysis/hy4-v1/record.json) |
| [matrix-curvature-v2](../tasks/matrix-curvature/analysis/HY4-v2.md) | 83.0 | 2 | 0.108408 | 55.95 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/matrix-curvature/analysis/hy4-v2/record.json) |
| [entropy-simplex-v2](../tasks/entropy-simplex/analysis/HY4-v2.md) | 156.2 | 5 | 0.341642 | 53.31 | 1 | 0.8 | 40 | 32 | **41.30** | [first](../tasks/entropy-simplex/analysis/hy4-v2/record.json) |
| [gap-coordinate-v2](../tasks/gap-coordinate/analysis/HY4-v2.md) | 114.1 | 5 | 0.329075 | 65.68 | 0 | 0 | — | 0 | **0.00** | [first](../tasks/gap-coordinate/analysis/hy4-v2/record.json) |
| [stochastic-game-v1](../tasks/stochastic-game/analysis/HY4-v1.md) | 150.5 | 5 | 0.0120251 | 63.44 | 1 | 0.8 | 40 | 32 | **45.06** | [first](../tasks/stochastic-game/analysis/hy4-v1/record.json) |

初审一致只比较最初两份盲审的代码和理论对应关系、复现与否以及 V、B、G。追加复核另见[零分复查](DUAL_M4_AUDIT_20261216.md)。不能据此推断跨评审模型的方差。单次实验也不能消除计时波动、开发路径和模型随机性。
