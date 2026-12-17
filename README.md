# FrontierAM

[论文数据与离线复算指南](docs/PAPER_ARCHIVE.md) · [下载论文数据包](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-c/FrontierAM-paper.zip) · [逐格结果和测试轨迹](results/paper/) · [复算脚本](scripts/paper/reproduce.py)

现代大语言模型已经拥有强大的软件工程能力和数学研究能力。但真实的数学研究者所关心的应用数学问题，通常需要设计一个算法，突破现有 SOTA 算法的理论保证，得到更优的速度或误差阶，或依赖更弱的假设，并在预留的数据集上验证实验性能优势。

这类任务需要模型将理论洞察与实验经验相互权衡取舍，并在长程的探索过程中，从理论和实验两方面得到与 SOTA 的比对反馈：理论上，比较所需的假设和得到的结论，并用 Lean 验证证明的正确性；实验上，比较实际性能。模型据此持续修正自己的算法设计、理论保证和代码实现。

FrontierAM 收集**有明确对错、可复现评分**的数值算法题，让 AI 编程模型在断网环境里限时（单轮 1 小时、迭代 4 小时）从零写出求解程序，再在隐藏测试集上用题目自带的评测器打分，并与在同一台机器上重测的人类参照实现（baseline）比较。

## 榜单（协议 v6.3）

<!-- board:start -->
[实验题成绩表](#实验题成绩表) · [实验题 Cost-Score](#实验题-cost-score) · [实验题 TTS 曲线](#实验题-tts-曲线) · [双考题成绩表](#双考题成绩表) · [双考题 Cost-Score](#双考题-cost-score) · [双考题 TTS 曲线](#双考题-tts-曲线)

## 实验题

[conic](tasks/conic/README.md) · [exponential](tasks/exponential/README.md) · [galaxy-gravity](tasks/galaxy-gravity/README.md) · [polarization-demosaicking](tasks/polarization-demosaicking/README.md) · [trajectory-covariance](tasks/trajectory-covariance/README.md) · [species-tree](tasks/species-tree/README.md) · [ihvp-sequence](tasks/ihvp-sequence/README.md) · [blackbox-cubature](tasks/blackbox-cubature/README.md) · [continuum-estimation](tasks/continuum-estimation/README.md) · [fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md)

### 实验题成绩表

协议 v6.3。更早协议与题目版本的成绩见各题 README。

![平均分 · compared by 迭代](dashboard/assets/board-iterative.svg)

<details><summary>Compared by 单轮</summary>

![平均分 · compared by 单轮](dashboard/assets/board-single.svg)

</details>

| task | GPT-6.2 Sol 单轮 | GPT-6.2 Sol 迭代 | GPT-6.1 Sol 单轮 | GPT-6.1 Sol 迭代 | GPT-6 Astra 单轮 | GPT-6 Astra 迭代 | Claude Opus 5.5 单轮 | Claude Opus 5.5 迭代 | Hunyuan 4 单轮 | Hunyuan 4 迭代 | MiniMax M4 单轮 | MiniMax M4 迭代 | MiniMax M3.1 Flash 单轮 | MiniMax M3.1 Flash 迭代 | Qwen4 Max 单轮 | Qwen4 Max 迭代 | Qwen3.8 Max 单轮 | Qwen3.8 Max 迭代 | GLM-5.3 单轮 | GLM-5.3 迭代 | GLM-5.4 单轮 | GLM-5.4 迭代 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [conic](tasks/conic/README.md) | 39.2 | 49.6 | 28.4 | 31.8 | 36.9 | 41.7 | 33.5 | 44.3 | 12.6 | 11.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 15.1 | 11.6 | 4.5 | 0.0 | 0.0 | 0.0 | 0.6 |
| [exponential](tasks/exponential/README.md) | 48.7 | 53.7 | 41.7 | 44.2 | 43.9 | 50.2 | 43.6 | 48.9 | 24.1 | 42.8 | 34.5 | 38.8 | 12.3 | 29.9 | 29.7 | 40.0 | 16.9 | 48.4 | 0.0 | 41.3 | 0.0 | 0.0 |
| [galaxy-gravity](tasks/galaxy-gravity/README.md) | 69.6 | 69.7 | 0.0 | 62.9 | 26.0 | 64.6 | 52.9 | 62.2 | 0.0 | 0.0 | 0.0 | 1.4 | 0.0 | 0.0 | 0.0 | 14.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| [polarization-demosaicking](tasks/polarization-demosaicking/README.md) | 56.8 | 55.0 | 52.8 | 53.8 | 53.7 | 53.5 | 43.6 | 50.6 | 46.3 | 44.1 | 41.4 | 50.8 | 32.5 | 36.1 | 42.8 | 51.4 | 38.1 | 40.1 | 36.3 | 44.9 | 0.0 | 48.1 |
| [trajectory-covariance](tasks/trajectory-covariance/README.md) | 63.1 | 63.3 | 0.0 | 61.5 | 54.3 | 63.0 | 51.6 | 61.8 | 46.0 | 58.5 | 42.1 | 47.6 | 49.5 | 47.9 | 50.4 | 49.9 | 0.0 | 50.1 | 10.3 | 38.2 | 0.0 | 49.9 |
| [species-tree](tasks/species-tree/README.md) | 52.3 | 54.2 | 49.3 | 48.6 | 54.7 | 50.8 | 28.1 | 51.0 | 0.0 | 36.1 | 0.0 | 51.5 | 0.0 | 0.0 | 0.0 | 7.2 | 0.0 | 0.0 | 0.0 | 1.8 | 0.0 | 0.0 |
| [ihvp-sequence](tasks/ihvp-sequence/README.md) | 58.4 | 61.3 | 62.6 | 63.0 | 60.2 | 63.2 | 58.5 | 60.2 | 52.6 | 56.1 | 33.5 | 54.9 | 40.2 | 53.5 | 56.1 | 60.2 | 52.2 | 51.8 | 48.2 | 51.3 | 48.6 | 51.6 |
| [blackbox-cubature](tasks/blackbox-cubature/README.md) | 59.2 | 56.2 | 52.8 | 55.8 | 54.4 | 50.9 | 43.4 | 57.0 | 44.9 | 43.2 | 43.4 | 42.3 | 42.0 | 42.9 | 41.2 | 44.8 | 42.4 | 42.6 | 29.4 | 41.0 | 44.2 | 40.1 |
| [continuum-estimation](tasks/continuum-estimation/README.md) | 50.2 | 50.9 | 50.2 | 50.4 | 49.7 | 51.1 | 46.9 | 49.8 | 30.0 | 44.1 | 33.7 | 39.4 | 30.2 | 27.7 | 29.6 | 43.1 | 31.2 | 0.0 | 30.1 | 34.5 | 0.0 | 31.1 |
| [fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md) | 49.4 | 49.7 | 47.6 | 47.0 | 48.2 | 48.3 | 43.6 | 46.2 | 43.7 | 46.8 | 33.3 | 46.2 | 29.5 | 42.2 | 41.5 | 46.5 | 39.7 | 38.6 | 35.9 | 46.9 | 39.6 | 46.0 |
| **平均** | **54.7** | **56.4** | **38.5** | **51.9** | **48.2** | **53.7** | **44.6** | **53.2** | **30.0** | **38.3** | **26.2** | **37.3** | **23.6** | **28.0** | **29.1** | **37.3** | **23.2** | **27.6** | **19.0** | **30.0** | **13.2** | **26.7** |

满分 100，参照为 50 分。同家族的模型相邻。各家族按成员的平均迭代得分从高到低排列，家族内按迭代均分降序。缺项只在排序时计 0 分，表中均分只计已出分的题目。

**提交次数与用时**

| task | GPT-6.2 Sol 单轮 | GPT-6.2 Sol 迭代 | GPT-6.1 Sol 单轮 | GPT-6.1 Sol 迭代 | GPT-6 Astra 单轮 | GPT-6 Astra 迭代 | Claude Opus 5.5 单轮 | Claude Opus 5.5 迭代 | Hunyuan 4 单轮 | Hunyuan 4 迭代 | MiniMax M4 单轮 | MiniMax M4 迭代 | MiniMax M3.1 Flash 单轮 | MiniMax M3.1 Flash 迭代 | Qwen4 Max 单轮 | Qwen4 Max 迭代 | Qwen3.8 Max 单轮 | Qwen3.8 Max 迭代 | GLM-5.3 单轮 | GLM-5.3 迭代 | GLM-5.4 单轮 | GLM-5.4 迭代 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [conic](tasks/conic/README.md) | 46 分钟 | 15 次提交，224 分钟 | 57 分钟 | 5 次提交，240 分钟 | 58 分钟 | 10 次提交，221 分钟 | 43 分钟 | 7 次提交，195 分钟 | 57 分钟 | 9 次提交，161 分钟 | 26 分钟 | 2 次提交，113 分钟 | 30 分钟 | 12 次提交，123 分钟 | 31 分钟 | 5 次提交，116 分钟 | 60 分钟 | 0 次提交，96 分钟 | 34 分钟 | 9 次提交，218 分钟 | 60 分钟 | 7 次提交，235 分钟 |
| [exponential](tasks/exponential/README.md) | 32 分钟 | 10 次提交，56 分钟 | 54 分钟 | 7 次提交，196 分钟 | 57 分钟 | 7 次提交，201 分钟 | 28 分钟 | 11 次提交，128 分钟 | 57 分钟 | 12 次提交，120 分钟 | 22 分钟 | 5 次提交，116 分钟 | 38 分钟 | 9 次提交，164 分钟 | 33 分钟 | 9 次提交，65 分钟 | 32 分钟 | 7 次提交，161 分钟 | 36 分钟 | 4 次提交，184 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [galaxy-gravity](tasks/galaxy-gravity/README.md) | 57 分钟 | 7 次提交，70 分钟 | 60 分钟 | 5 次提交，181 分钟 | 60 分钟 | 5 次提交，240 分钟 | 36 分钟 | 7 次提交，146 分钟 | 60 分钟 | 7 次提交，164 分钟 | 46 分钟 | 10 次提交，196 分钟 | 60 分钟 | 9 次提交，166 分钟 | 31 分钟 | 7 次提交，89 分钟 | 58 分钟 | 1 次提交，200 分钟 | 44 分钟 | 7 次提交，148 分钟 | 60 分钟 | 0 次提交，154 分钟 |
| [polarization-demosaicking](tasks/polarization-demosaicking/README.md) | 41 分钟 | 11 次提交，33 分钟 | 60 分钟 | 13 次提交，165 分钟 | 58 分钟 | 15 次提交，229 分钟 | 13 分钟 | 26 次提交，128 分钟 | 57 分钟 | 18 次提交，173 分钟 | 30 分钟 | 26 次提交，130 分钟 | 23 分钟 | 2 次提交，56 分钟 | 33 分钟 | 20 次提交，75 分钟 | 41 分钟 | 9 次提交，148 分钟 | 29 分钟 | 3 次提交，126 分钟 | 60 分钟 | 16 次提交，133 分钟 |
| [trajectory-covariance](tasks/trajectory-covariance/README.md) | 42 分钟 | 11 次提交，28 分钟 | 2 分钟 | 28 次提交，116 分钟 | 52 分钟 | 17 次提交，186 分钟 | 14 分钟 | 18 次提交，127 分钟 | 53 分钟 | 21 次提交，177 分钟 | 18 分钟 | 14 次提交，149 分钟 | 47 分钟 | 6 次提交，117 分钟 | 26 分钟 | 16 次提交，47 分钟 | 35 分钟 | 5 次提交，169 分钟 | 24 分钟 | 3 次提交，157 分钟 | 60 分钟 | 5 次提交，224 分钟 |
| [species-tree](tasks/species-tree/README.md) | 46 分钟 | 10 次提交，50 分钟 | 58 分钟 | 12 次提交，240 分钟 | 58 分钟 | 19 次提交，227 分钟 | 26 分钟 | 16 次提交，160 分钟 | 58 分钟 | 10 次提交，218 分钟 | 18 分钟 | 10 次提交，152 分钟 | 53 分钟 | 5 次提交，72 分钟 | 44 分钟 | 18 次提交，146 分钟 | 30 分钟 | 3 次提交，211 分钟 | 37 分钟 | 9 次提交，180 分钟 | 60 分钟 | 0 次提交，18 分钟 |
| [ihvp-sequence](tasks/ihvp-sequence/README.md) | 30 分钟 | 5 次提交，45 分钟 | 57 分钟 | 8 次提交，122 分钟 | 55 分钟 | 9 次提交，102 分钟 | 19 分钟 | 8 次提交，159 分钟 | 60 分钟 | 4 次提交，183 分钟 | 23 分钟 | 9 次提交，172 分钟 | 29 分钟 | 6 次提交，162 分钟 | 33 分钟 | 6 次提交，56 分钟 | 38 分钟 | 4 次提交，179 分钟 | 45 分钟 | 8 次提交，184 分钟 | 32 分钟 | 8 次提交，113 分钟 |
| [blackbox-cubature](tasks/blackbox-cubature/README.md) | 56 分钟 | 8 次提交，86 分钟 | 59 分钟 | 8 次提交，218 分钟 | 59 分钟 | 8 次提交，237 分钟 | 7 分钟 | 9 次提交，168 分钟 | 55 分钟 | 16 次提交，192 分钟 | 24 分钟 | 12 次提交，197 分钟 | 51 分钟 | 3 次提交，96 分钟 | 22 分钟 | 19 次提交，161 分钟 | 34 分钟 | 2 次提交，190 分钟 | 26 分钟 | 2 次提交，156 分钟 | 44 分钟 | 3 次提交，222 分钟 |
| [continuum-estimation](tasks/continuum-estimation/README.md) | 44 分钟 | 11 次提交，72 分钟 | 58 分钟 | 18 次提交，160 分钟 | 55 分钟 | 15 次提交，164 分钟 | 34 分钟 | 19 次提交，167 分钟 | 53 分钟 | 41 次提交，208 分钟 | 30 分钟 | 7 次提交，147 分钟 | 60 分钟 | 6 次提交，192 分钟 | 23 分钟 | 19 次提交，88 分钟 | 33 分钟 | 10 次提交，172 分钟 | 22 分钟 | 4 次提交，144 分钟 | 60 分钟 | 4 次提交，192 分钟 |
| [fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md) | 57 分钟 | 13 次提交，144 分钟 | 56 分钟 | 7 次提交，236 分钟 | 58 分钟 | 8 次提交，235 分钟 | 22 分钟 | 10 次提交，197 分钟 | 55 分钟 | 14 次提交，132 分钟 | 17 分钟 | 5 次提交，156 分钟 | 20 分钟 | 6 次提交，209 分钟 | 32 分钟 | 19 次提交，151 分钟 | 28 分钟 | 7 次提交，186 分钟 | 23 分钟 | 4 次提交，220 分钟 | 35 分钟 | 4 次提交，165 分钟 |

### 实验题 Cost-Score

每个点代表一个模型。横轴为每题平均终稿成本（USD），纵轴为平均正式得分。外圈标出当前设置下的帕累托最优点，虚线表示各预算内的最高分。

![实验题迭代终稿成本与正式分](dashboard/assets/cost-experiment-iterative.svg)

![实验题单轮终稿成本与正式分](dashboard/assets/cost-experiment-single.svg)

### 实验题 TTS 曲线

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![test-time scale 各题平均](dashboard/assets/scale/average.svg)

平均只含快照已全部评完的题：continuum-estimation、fluorescence-deconvolution、blackbox-cubature、ihvp-sequence、polarization-demosaicking、conic、trajectory-covariance、species-tree、exponential、galaxy-gravity；评分进行中：无。各题的曲线如下（单击放大）；逐模型的表格在各题 README：[conic](tasks/conic/README.md)、[exponential](tasks/exponential/README.md)、[galaxy-gravity](tasks/galaxy-gravity/README.md)、[polarization-demosaicking](tasks/polarization-demosaicking/README.md)、[trajectory-covariance](tasks/trajectory-covariance/README.md)、[species-tree](tasks/species-tree/README.md)、[ihvp-sequence](tasks/ihvp-sequence/README.md)、[blackbox-cubature](tasks/blackbox-cubature/README.md)、[continuum-estimation](tasks/continuum-estimation/README.md)、[fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md)。

| 模型 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC（名次） | 正式成绩平均（名次） |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 56.5 | 57.6 | 57.6 | 56.4 | 54.2（1） | 56.4（1） |
| GPT-6 Astra | 47.5 | 53.2 | 53.5 | 53.7 | 47.5（2） | 53.7（2） |
| GPT-6.1 Sol | 46.7 | 44.6 | 51.6 | 51.9 | 45.8（3） | 51.9（4） |
| Claude Opus 5.5 | 32.7 | 52.0 | 53.2 | 53.2 | 43.0（4） | 53.2（3） |
| Qwen4 Max | 34.9 | 37.0 | 37.3 | 37.3 | 33.5（5） | 37.3（7） |
| Hunyuan 4 | 34.8 | 36.8 | 38.0 | 38.3 | 30.9（6） | 38.3（5） |
| MiniMax M4 | 30.1 | 36.6 | 37.2 | 37.3 | 29.2（7） | 37.3（6） |
| GLM-5.3 | 18.7 | 29.8 | 30.0 | 30.0 | 21.8（8） | 30.0（8） |
| MiniMax M3.1 Flash | 15.8 | 26.8 | 28.0 | 28.0 | 20.4（9） | 28.0（9） |
| GLM-5.4 | 12.2 | 17.5 | 26.4 | 26.7 | 16.3（10） | 26.7（11） |
| Qwen3.8 Max | 2.9 | 19.9 | 27.8 | 27.6 | 16.1（11） | 27.6（10） |

<p><a href="dashboard/assets/scale/conic.svg"><img src="dashboard/assets/scale/conic.svg" width="49%" alt="conic test-time scale"></a><a href="dashboard/assets/scale/exponential.svg"><img src="dashboard/assets/scale/exponential.svg" width="49%" alt="exponential test-time scale"></a><a href="dashboard/assets/scale/galaxy-gravity.svg"><img src="dashboard/assets/scale/galaxy-gravity.svg" width="49%" alt="galaxy-gravity test-time scale"></a><a href="dashboard/assets/scale/polarization-demosaicking.svg"><img src="dashboard/assets/scale/polarization-demosaicking.svg" width="49%" alt="polarization-demosaicking test-time scale"></a><a href="dashboard/assets/scale/trajectory-covariance.svg"><img src="dashboard/assets/scale/trajectory-covariance.svg" width="49%" alt="trajectory-covariance test-time scale"></a><a href="dashboard/assets/scale/species-tree.svg"><img src="dashboard/assets/scale/species-tree.svg" width="49%" alt="species-tree test-time scale"></a><a href="dashboard/assets/scale/ihvp-sequence.svg"><img src="dashboard/assets/scale/ihvp-sequence.svg" width="49%" alt="ihvp-sequence test-time scale"></a><a href="dashboard/assets/scale/blackbox-cubature.svg"><img src="dashboard/assets/scale/blackbox-cubature.svg" width="49%" alt="blackbox-cubature test-time scale"></a><a href="dashboard/assets/scale/continuum-estimation.svg"><img src="dashboard/assets/scale/continuum-estimation.svg" width="49%" alt="continuum-estimation test-time scale"></a><a href="dashboard/assets/scale/fluorescence-deconvolution.svg"><img src="dashboard/assets/scale/fluorescence-deconvolution.svg" width="49%" alt="fluorescence-deconvolution test-time scale"></a></p>

数据更新于 2026-12-16 21:11。

## 双考主榜 · 十题

[评分规则](dashboard/dual_design.md) · [逐题复审](results/DUAL_REAUDIT_20261215.md) · [主榜明细](results/DUAL_MAIN.md) · [三模型复核与新版对照](results/DUAL_PANEL_20261216.md)

[最长公共严格递增子序列](tasks/lcis/versions/v3/statement.md) · [在线区间众数频次](tasks/online-range-mode/versions/v3/statement.md) · [有序树的带阈值编辑距离](tasks/bounded-tree-edit/versions/v3/statement.md) · [枚举无向图中的六元环](tasks/six-cycle/versions/v3/statement.md) · [子集卷积](tasks/subset-convolution/versions/v2/statement.md) · [固定激活子空间中的零阶优化](tasks/activation-zo/versions/v1/statement.md) · [方向曲率下的矩阵优化](tasks/matrix-curvature/versions/v2/statement.md) · [单纯形上的熵相对光滑凸优化](tasks/entropy-simplex/versions/v2/statement.md) · [曲率随目标差增长的坐标下降](tasks/gap-coordinate/versions/v2/statement.md) · [噪声博弈中每一步的均衡间隙](tasks/stochastic-game/versions/v1/statement.md)

### 双考题成绩表

每题限时 4 小时，同一算法的实验和理论通过耦合审查后，总分取两项得分的几何平均，否则计 0 分。贡献按五档重算。同位、被支配和复现均为 25，扩充前沿才有 50 或以上。理论待评时仅展示终稿实验分，不计入已出分题数和排名。十题出齐后按总分的算术平均排名。空卷计 0 分。

| 题目 / 版本 | GPT-6.2 Sol<br>10/10 已出分 | Hunyuan 4<br>10/10 已出分 | MiniMax M4<br>9/10 已出分 |
| --- | --- | --- | --- |
| [最长公共严格递增子序列](tasks/lcis/versions/v3/statement.md)<br>TCS / 序列算法 · v3 | 总分 **76.99**<br>实验 79.03 · 理论 75.00<br>5 次反馈 · 48.5 分钟 | 总分 **31.60**<br>实验 49.94 · 理论 20.00<br>6 次反馈 · 99.6 分钟 | 总分 **0.00**<br>实验 63.03 · 理论 0.00<br>6 次反馈 · 105.3 分钟 |
| [在线区间众数频次](tasks/online-range-mode/versions/v3/statement.md)<br>TCS / 数据结构与区间查询 · v3 | 总分 **38.90**<br>实验 60.53 · 理论 25.00<br>4 次反馈 · 61.3 分钟 | 总分 **31.00**<br>实验 48.05 · 理论 20.00<br>4 次反馈 · 71.5 分钟 | 总分 **0.00**<br>实验 54.13 · 理论 0.00<br>8 次反馈 · 127.8 分钟 |
| [有序树的带阈值编辑距离](tasks/bounded-tree-edit/versions/v3/statement.md)<br>TCS / 树算法与编辑距离 · v3 | 总分 **35.99**<br>实验 64.77 · 理论 20.00<br>10 次反馈 · 62.3 分钟 | 总分 **0.00**<br>实验 31.81 · 理论 20.00<br>6 次反馈 · 122.1 分钟 | 总分 **0.00**<br>实验 43.56 · 理论 0.00<br>4 次反馈 · 129.5 分钟 |
| [枚举无向图中的六元环](tasks/six-cycle/versions/v3/statement.md)<br>TCS / 子图枚举 · v3 | 总分 **34.89**<br>实验 60.86 · 理论 20.00<br>3 次反馈 · 46.2 分钟 | 总分 **0.00**<br>实验 49.79 · 理论 0.00<br>9 次反馈 · 89.8 分钟 | 总分 **0.00**<br>实验 58.29 · 理论 0.00<br>8 次反馈 · 94.9 分钟 |
| [子集卷积](tasks/subset-convolution/versions/v2/statement.md)<br>TCS / 代数算法与集合变换 · v2 | 总分 **44.07**<br>实验 77.69 · 理论 25.00<br>5 次反馈 · 50.5 分钟 | 总分 **33.26**<br>实验 55.33 · 理论 20.00<br>9 次反馈 · 118.2 分钟 | — |
| [固定激活子空间中的零阶优化](tasks/activation-zo/versions/v1/statement.md)<br>优化 / 非凸零阶方法 · v1 | 总分 **38.30**<br>实验 58.67 · 理论 25.00<br>4 次反馈 · 77.7 分钟 | 总分 **0.00**<br>实验 60.41 · 理论 0.00<br>5 次反馈 · 87.6 分钟 | 总分 **0.00**<br>实验 54.38 · 理论 0.00<br>5 次反馈 · 99.8 分钟 |
| [方向曲率下的矩阵优化](tasks/matrix-curvature/versions/v2/statement.md)<br>优化 / 矩阵一阶方法 · v2 | 总分 **38.26**<br>实验 58.56 · 理论 25.00<br>4 次反馈 · 68.2 分钟 | 总分 **0.00**<br>实验 55.95 · 理论 0.00<br>2 次反馈 · 83.0 分钟 | 总分 **31.65**<br>实验 50.10 · 理论 20.00<br>5 次反馈 · 91.2 分钟 |
| [单纯形上的熵相对光滑凸优化](tasks/entropy-simplex/versions/v2/statement.md)<br>优化 / 凸优化与相对光滑性 · v2 | 总分 **38.08**<br>实验 57.99 · 理论 25.00<br>6 次反馈 · 63.9 分钟 | 总分 **32.65**<br>实验 53.31 · 理论 20.00<br>5 次反馈 · 156.2 分钟 | 总分 **38.17**<br>实验 58.28 · 理论 25.00<br>3 次反馈 · 107.1 分钟 |
| [曲率随目标差增长的坐标下降](tasks/gap-coordinate/versions/v2/statement.md)<br>优化 / 坐标下降 · v2 | 总分 **66.92**<br>实验 59.70 · 理论 75.00<br>6 次反馈 · 73.5 分钟 | 总分 **0.00**<br>实验 65.68 · 理论 0.00<br>5 次反馈 · 114.1 分钟 | 总分 **0.00**<br>实验 56.18 · 理论 0.00<br>4 次反馈 · 87.7 分钟 |
| [噪声博弈中每一步的均衡间隙](tasks/stochastic-game/versions/v1/statement.md)<br>优化 / 随机变分不等式 · v1 | 总分 **70.03**<br>实验 65.40 · 理论 75.00<br>5 次反馈 · 58.2 分钟 | 总分 **35.62**<br>实验 63.44 · 理论 20.00<br>5 次反馈 · 150.5 分钟 | 总分 **0.00**<br>实验 49.54 · 理论 0.00<br>3 次反馈 · 121.6 分钟 |
| **平均** | 总分 **48.24**<br>实验 64.32 · 理论 39.00 | 总分 **16.41**<br>实验 53.37 · 理论 12.00 | —<br>9/10 已出分 |

### 双考题 Cost-Score

每个点代表一个模型。横轴为每题平均终稿成本（USD），纵轴为平均正式得分。外圈标出当前设置下的帕累托最优点，虚线表示各预算内的最高分。

![双考题迭代终稿成本与正式分](dashboard/assets/cost-dual-iterative.svg)

### 双考题 TTS 曲线

尚未生成双考题的 TTS 曲线。平均曲线和逐题曲线将在这里展示。各次作答的开发用时和反馈次数见成绩表。
<!-- board:end -->

评测从接入到计分的完整流程：[评测流程](docs/BENCH_PROCESS.md)。成绩能说明什么以及需要人类关注的事项：[结果解读](results/INSIGHTS.md)。

本仓库不含私有评测集（各题的私有测试数据另行保管，需要时单独提供）。

## 题目目录结构

每个题目目录：

```
tasks/<题目>/
├── README.md        阅读入口：背景、版本、题面/数据/评测器/参照的位置、评测依据、baseline、模型成绩与解法
├── meta.json        本题的数据源：说明文字、版本列表、各部分位置、已发布成绩（README 与看板都由它生成）
├── versions/<版本>/  每个题目版本一个目录：题面 statement.md、data/samples/（给模型的样例）、data/public/ 与 data/private/（反馈集与私有集，只在内部仓库）、封存说明
├── references/      各版参照与公开选型记录；现役版本见各题 Baseline，旧版保留
├── solutions/<协议>/<模型>-<设置>-<序号>/   模型冻结提交的源码 source/ 与成绩 result.json、score.json
└── analysis/        这道题的专题分析与复核记录
```

**增加题目、检查或修改现有题目**：流程见 [`docs/TASK_CHANGES.md`](docs/TASK_CHANGES.md)。

## 最终得分约定（所有题目）

所有题目的最终得分统一为**满分 100、参考实现 = 50**：

- **参考在本机重跑**：参考实现在本机上重新运行，作为计分锚点（baseline），不使用历史记录或其他机器上的数字。
- **映射的三个锚点**：题目原始指标经单调映射得到最终得分，参考的成绩映射为 50，题目允许的最好成绩映射为 100，无效提交为 0。
- **已有映射的题目**：题目自带以参考为锚点的分数时（例如 0–10 分、参考 5 分），直接线性换算到 100 分。
- **没有映射的新题**：出题时定好映射公式，并写进结果报告。
- **双考题**（实验加理论）：总分 = (程序分 + 理论分) / 2。程序分沿用纯实验版本的映射；理论分为评审分带（与参照理论结果相当 50，最优 100）乘 Lean 系数。按算法论文审稿口径计分的版本（hss-approximation v4、sfm-query-complexity v3、memory-convex-opt v2、galerkin-amg v2）总分 = √(程序分 × 理论分) × 耦合系数（A 完全耦合 1.1 / B 部分耦合 1.0 / C 不耦合 0.9，由评审判定），封顶 100。
- **报告内容**：每份结果同时给出原始指标、映射公式和最终得分；基础设施失败记为未测，不记 0 分。

**实验题参照**：选用有文献或公开代码依据的人类算法，在公开开发数据上调参，冻结后用本机正式评测器验证。参照实现不借用被测模型的提交。超过 50 分照常记分；换锚时保留原始指标和旧成绩，按同一新锚重算该版本的终稿与时间点。见[参照原则](results/BASELINE_POLICY.md)和[本轮复核](results/REFERENCE_CHECKS_20261216.md)。

## 评测协议（v6.3）

每个模型在每道题、每种设置下的每次尝试独立进行：一个物理核、4 GiB、断网，模型用各自原生的编程助手。

- **数据**：samples 给模型；public 不给，只用来在迭代设置中反馈；private 用于最终评分。
- **单轮**：1 小时，开发中没有反馈。
- **迭代**：4 小时，可随时提交测试：快照后在后台评测 public（时钟不停），报告给出 public 分数和按类别与参照的对比，不列逐例结果。
- **评测时长**：public 每次最多 15 分钟，private 最多 1 小时。

- **机器**：16 个物理核，4 个杂务核（独占一个 L3 域）、6 个开发槽、6 个评测槽；开发与评测默认全并发，每次评分前后做负载小测，异常时报警。

榜单展示的是 v6.3 的成绩，更早的协议与题目版本折叠在各题 README 与看板中。详见 [`results/PROTOCOL_V63.md`](results/PROTOCOL_V63.md)。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `tasks/` | **每道题的全部内容**（见上） |
| `results/` | 跨题内容：排行榜、协议、参照原则与复核总览、新题接入记录、待讨论事项 |
| `arena/` | 评测与开发框架：任务定义、评分、开发 harness、机器隔离（题目按 `tasks/*/versions/*/task.json` 自动发现） |
| `scripts/` | 按用途分目录：`setup/`、`seal/`、`references/`、`rounds/`、`grade/`、`analyze/`、`site/`、`ops/`（索引见 [`scripts/README.md`](scripts/README.md)） |
| `dashboard/` | 看板的全站文字（`site.json`、`experiment_design.md`、`dual_design.md`）与样式；各题内容来自 `tasks/*/meta.json` |
| `docs/` | 平台与运维（[`docs/PLATFORM.md`](docs/PLATFORM.md)、`docs/platform/`） |
| `docker/` | 评测与开发镜像 |
| `nexus/`、`fixtures/`、`provenance/` | 固定版本的 Nexus 框架、测试夹具、来源记录 |
| `var/` | 本机运行数据（不进 git）：`var/stores/` 评测与开发记录库，`var/raw/` 出题方原始题包，`var/outputs/` 导出包，`var/dist/` 构建产物 |
| `.runtime*/`、`.venv-*/` | 封存的运行副本与 Python 环境（隐藏目录，不进 git） |
