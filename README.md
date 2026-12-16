# FrontierAM

[论文数据与离线复算指南](docs/PAPER_ARCHIVE.md) · [逐格结果和测试轨迹](results/paper/) · [复算脚本](scripts/paper/reproduce.py)

现代大语言模型已经拥有强大的软件工程能力和数学研究能力。但真实的数学研究者所关心的应用数学问题，通常需要设计一个算法，突破现有 SOTA 算法的理论保证，得到更优的速度或误差阶，或依赖更弱的假设，并在预留的数据集上验证实验性能优势。

这类任务需要模型将理论洞察与实验经验相互权衡取舍，并在长程的探索过程中，从理论和实验两方面得到与 SOTA 的比对反馈：理论上，比较所需的假设和得到的结论，并用 Lean 验证证明的正确性；实验上，比较实际性能。模型据此持续修正自己的算法设计、理论保证和代码实现。

FrontierAM 收集**有明确对错、可复现评分**的数值算法题，让 AI 编程模型在断网环境里限时（单轮 1 小时、迭代 4 小时）从零写出求解程序，再在隐藏测试集上用题目自带的评测器打分，并与在同一台机器上重测的人类参照实现（baseline）比较。

## 榜单（协议 v6.3）

<!-- board:start -->
协议 v6.3；更早协议与题目版本的成绩见各题 README。

![平均分 · compared by 迭代](dashboard/assets/board-iterative.svg)

<details><summary>Compared by 单轮</summary>

![平均分 · compared by 单轮](dashboard/assets/board-single.svg)

</details>

| task | GPT-6.2 Sol 单轮 | GPT-6.2 Sol 迭代 | GPT-6 Astra 单轮 | GPT-6 Astra 迭代 | Claude Opus 5.5 单轮 | Claude Opus 5.5 迭代 | GPT-6.1 Sol 单轮 | GPT-6.1 Sol 迭代 | MiniMax M4 单轮 | MiniMax M4 迭代 | Hunyuan 4 单轮 | Hunyuan 4 迭代 | Qwen4 Max 单轮 | Qwen4 Max 迭代 | GLM-5.4 单轮 | GLM-5.4 迭代 | GLM-5.3 单轮 | GLM-5.3 迭代 | MiniMax M3.1 Flash 单轮 | MiniMax M3.1 Flash 迭代 | Qwen3.8 Max 单轮 | Qwen3.8 Max 迭代 | Intern S2 单轮 | Intern S2 迭代 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [conic](tasks/conic/README.md) | 39.2 | 49.6 | 36.9 | 41.7 | 33.5 | 44.3 | 28.4 | 31.8 | 0.0 | 0.0 | 12.6 | 11.1 | 0.1 | 15.1 | 0.0 | 0.6 | 0.0 | 0.0 | 0.0 | 0.0 | 11.6 | 4.5 | 0.0 | 0.0 |
| [galaxy-gravity](tasks/galaxy-gravity/README.md) | 69.6 | 69.7 | 26.0 | 64.6 | 52.9 | 62.2 | 0.0 | 62.9 | 0.0 | 1.4 | 0.0 | 0.0 | 0.0 | 14.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| [polarization-demosaicking](tasks/polarization-demosaicking/README.md) | 56.8 | 55.0 | 53.7 | 53.5 | 43.6 | 50.6 | 52.8 | 53.8 | 41.4 | 50.8 | 46.3 | 44.1 | 42.8 | 51.4 | 0.0 | 48.1 | 36.3 | 44.9 | 32.5 | 36.1 | 38.1 | 40.1 | 0.0 | 3.6 |
| [trajectory-covariance](tasks/trajectory-covariance/README.md) | 63.9 | 64.0 | 55.2 | 63.7 | 52.6 | 62.6 | 0.0 | 62.3 | 43.8 | 49.5 | 47.9 | 59.3 | 51.4 | 51.0 | 0.0 | 51.0 | 10.7 | 39.8 | 50.8 | 49.8 | 0.0 | 51.1 | 0.0 | 0.0 |
| [species-tree](tasks/species-tree/README.md) | 52.3 | 54.2 | 54.7 | 50.8 | 28.1 | 51.0 | 49.3 | 48.6 | 0.0 | 51.5 | 0.0 | 36.1 | 0.0 | 7.2 | 0.0 | 0.0 | 0.0 | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| [ihvp-sequence](tasks/ihvp-sequence/README.md) | 58.4 | 61.3 | 60.2 | 63.2 | 58.5 | 60.2 | 62.6 | 63.0 | 33.5 | 54.9 | 52.6 | 56.1 | 56.1 | 60.2 | 48.6 | 51.6 | 48.2 | 51.3 | 40.2 | 53.5 | 52.2 | 51.8 | 11.3 | 0.0 |
| [blackbox-cubature](tasks/blackbox-cubature/README.md) | 59.2 | 56.2 | 54.4 | 50.9 | 43.4 | 57.0 | 52.8 | 55.8 | 43.4 | 47.2 | 44.9 | 43.2 | 41.2 | 44.8 | 44.2 | 43.2 | 29.4 | 41.0 | 42.0 | 42.9 | 42.4 | 42.6 | 23.8 | 49.0 |
| [continuum-estimation](tasks/continuum-estimation/README.md) | 56.0 | 56.6 | 55.7 | 56.7 | 54.8 | 55.7 | 56.0 | 56.1 | 50.4 | 52.3 | 46.0 | 53.8 | 45.4 | 53.5 | 0.0 | 47.7 | 46.1 | 50.6 | 46.2 | 42.4 | 47.9 | 0.0 | 0.0 | 37.1 |
| [fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md) | 49.4 | 49.7 | 48.2 | 48.3 | 43.6 | 46.2 | 47.6 | 47.0 | 33.3 | 46.2 | 43.7 | 46.8 | 41.5 | 46.5 | 39.6 | 46.0 | 35.9 | 46.9 | 29.5 | 42.2 | 39.7 | 38.6 | 0.0 | 29.9 |
| **平均** | **56.1** | **57.4** | **49.4** | **54.8** | **45.7** | **54.4** | **38.8** | **53.5** | **27.3** | **39.3** | **32.7** | **39.0** | **30.9** | **38.2** | **14.7** | **32.0** | **22.9** | **30.7** | **26.8** | **29.7** | **25.8** | **25.4** | **3.9** | **13.3** |

满分 100，参照 = 50；列按迭代平均分排序（还缺格的行按缺格记 0 估算位置）；平均为各题分数的简单平均，没有成绩的题不计。

**提交次数与用时**

| task | GPT-6.2 Sol 单轮 | GPT-6.2 Sol 迭代 | GPT-6 Astra 单轮 | GPT-6 Astra 迭代 | Claude Opus 5.5 单轮 | Claude Opus 5.5 迭代 | GPT-6.1 Sol 单轮 | GPT-6.1 Sol 迭代 | MiniMax M4 单轮 | MiniMax M4 迭代 | Hunyuan 4 单轮 | Hunyuan 4 迭代 | Qwen4 Max 单轮 | Qwen4 Max 迭代 | GLM-5.4 单轮 | GLM-5.4 迭代 | GLM-5.3 单轮 | GLM-5.3 迭代 | MiniMax M3.1 Flash 单轮 | MiniMax M3.1 Flash 迭代 | Qwen3.8 Max 单轮 | Qwen3.8 Max 迭代 | Intern S2 单轮 | Intern S2 迭代 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [conic](tasks/conic/README.md) | 46 分钟 | 15 次提交，224 分钟 | 58 分钟 | 10 次提交，221 分钟 | 43 分钟 | 7 次提交，195 分钟 | 57 分钟 | 5 次提交，240 分钟 | 26 分钟 | 2 次提交，113 分钟 | 57 分钟 | 9 次提交，161 分钟 | 31 分钟 | 5 次提交，116 分钟 | 60 分钟 | 7 次提交，235 分钟 | 34 分钟 | 9 次提交，218 分钟 | 30 分钟 | 12 次提交，123 分钟 | 60 分钟 | 0 次提交，96 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [galaxy-gravity](tasks/galaxy-gravity/README.md) | 57 分钟 | 7 次提交，70 分钟 | 60 分钟 | 5 次提交，240 分钟 | 36 分钟 | 7 次提交，146 分钟 | 60 分钟 | 5 次提交，181 分钟 | 46 分钟 | 10 次提交，196 分钟 | 60 分钟 | 7 次提交，164 分钟 | 31 分钟 | 7 次提交，89 分钟 | 60 分钟 | 0 次提交，154 分钟 | 44 分钟 | 7 次提交，148 分钟 | 60 分钟 | 9 次提交，166 分钟 | 58 分钟 | 1 次提交，200 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [polarization-demosaicking](tasks/polarization-demosaicking/README.md) | 41 分钟 | 11 次提交，33 分钟 | 58 分钟 | 15 次提交，229 分钟 | 13 分钟 | 26 次提交，128 分钟 | 60 分钟 | 13 次提交，165 分钟 | 30 分钟 | 26 次提交，130 分钟 | 57 分钟 | 18 次提交，173 分钟 | 33 分钟 | 20 次提交，75 分钟 | 60 分钟 | 16 次提交，133 分钟 | 29 分钟 | 3 次提交，126 分钟 | 23 分钟 | 2 次提交，56 分钟 | 41 分钟 | 9 次提交，148 分钟 | 60 分钟 | 1 次提交，113 分钟 |
| [trajectory-covariance](tasks/trajectory-covariance/README.md) | 42 分钟 | 11 次提交，28 分钟 | 52 分钟 | 17 次提交，186 分钟 | 14 分钟 | 18 次提交，127 分钟 | 2 分钟 | 28 次提交，116 分钟 | 18 分钟 | 14 次提交，149 分钟 | 53 分钟 | 21 次提交，177 分钟 | 26 分钟 | 16 次提交，47 分钟 | 60 分钟 | 5 次提交，224 分钟 | 24 分钟 | 3 次提交，157 分钟 | 47 分钟 | 6 次提交，117 分钟 | 35 分钟 | 5 次提交，169 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [species-tree](tasks/species-tree/README.md) | 46 分钟 | 10 次提交，50 分钟 | 58 分钟 | 19 次提交，227 分钟 | 26 分钟 | 16 次提交，160 分钟 | 58 分钟 | 12 次提交，240 分钟 | 18 分钟 | 10 次提交，152 分钟 | 58 分钟 | 10 次提交，218 分钟 | 44 分钟 | 18 次提交，146 分钟 | 60 分钟 | 0 次提交，18 分钟 | 37 分钟 | 9 次提交，180 分钟 | 53 分钟 | 5 次提交，72 分钟 | 30 分钟 | 3 次提交，211 分钟 | 60 分钟 | 0 次提交，186 分钟 |
| [ihvp-sequence](tasks/ihvp-sequence/README.md) | 30 分钟 | 5 次提交，45 分钟 | 55 分钟 | 9 次提交，102 分钟 | 19 分钟 | 8 次提交，159 分钟 | 57 分钟 | 8 次提交，122 分钟 | 23 分钟 | 9 次提交，172 分钟 | 60 分钟 | 4 次提交，183 分钟 | 33 分钟 | 6 次提交，56 分钟 | 32 分钟 | 8 次提交，113 分钟 | 45 分钟 | 8 次提交，184 分钟 | 29 分钟 | 6 次提交，162 分钟 | 38 分钟 | 4 次提交，179 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [blackbox-cubature](tasks/blackbox-cubature/README.md) | 56 分钟 | 8 次提交，86 分钟 | 59 分钟 | 8 次提交，237 分钟 | 7 分钟 | 9 次提交，168 分钟 | 59 分钟 | 8 次提交，218 分钟 | 24 分钟 | 3 次提交，133 分钟 | 55 分钟 | 16 次提交，192 分钟 | 22 分钟 | 19 次提交，161 分钟 | 44 分钟 | 4 次提交，238 分钟 | 26 分钟 | 2 次提交，156 分钟 | 51 分钟 | 3 次提交，96 分钟 | 34 分钟 | 2 次提交，190 分钟 | 60 分钟 | 0 次提交，240 分钟 |
| [continuum-estimation](tasks/continuum-estimation/README.md) | 44 分钟 | 11 次提交，72 分钟 | 55 分钟 | 15 次提交，164 分钟 | 34 分钟 | 19 次提交，167 分钟 | 58 分钟 | 18 次提交，160 分钟 | 30 分钟 | 7 次提交，147 分钟 | 53 分钟 | 41 次提交，208 分钟 | 23 分钟 | 19 次提交，88 分钟 | 60 分钟 | 4 次提交，192 分钟 | 22 分钟 | 4 次提交，144 分钟 | 60 分钟 | 6 次提交，192 分钟 | 33 分钟 | 10 次提交，172 分钟 | 60 分钟 | 0 次提交，78 分钟 |
| [fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md) | 57 分钟 | 13 次提交，144 分钟 | 58 分钟 | 8 次提交，235 分钟 | 22 分钟 | 10 次提交，197 分钟 | 56 分钟 | 7 次提交，236 分钟 | 17 分钟 | 5 次提交，156 分钟 | 55 分钟 | 14 次提交，132 分钟 | 32 分钟 | 19 次提交，151 分钟 | 35 分钟 | 4 次提交，165 分钟 | 23 分钟 | 4 次提交，220 分钟 | 20 分钟 | 6 次提交，209 分钟 | 28 分钟 | 7 次提交，186 分钟 | 60 分钟 | 6 次提交，240 分钟 |

## 双考题（实验 + 理论）

程序与理论在同一次会话中完成，迭代设置，时限 4 小时；用时注明“时限 6 小时”的格是此前按 6 小时时限做的试跑。总分：exponential-dual 为 (程序分 + 理论分) / 2；按算法论文审稿口径计分的版本（hss-approximation v4、memory-convex-opt v2、galerkin-amg v2、sfm-query-complexity v3）为 √(程序分 × 理论分) × 耦合系数（A 完全耦合 1.1 / B 部分耦合 1.0 / C 不耦合 0.9，由评审判定）。参照 50，不计入上表平均。

| task | GPT-6.2 Sol 程序 | GPT-6.2 Sol 理论 | GPT-6.2 Sol 总分 | GPT-6.1 Sol 程序 | GPT-6.1 Sol 理论 | GPT-6.1 Sol 总分 | Qwen3.8 Max 程序 | Qwen3.8 Max 理论 | Qwen3.8 Max 总分 | DeepSeek-Flash 程序 | DeepSeek-Flash 理论 | DeepSeek-Flash 总分 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [exponential-dual](tasks/exponential-dual/README.md) | 61.3 | 100.0 | **80.6** | 53.6 | 80.0 | **66.8** | 17.7 | 60.8 | **39.2** | 33.1 | 0.0 | **16.5** |
| [hss-approximation](tasks/hss-approximation/README.md) | 53.6 | 45.0 | **49.1** |  |  |  |  |  |  |  |  |  |
| [memory-convex-opt](tasks/memory-convex-opt/README.md) | 56.7 | 55.8 | **61.9** |  |  |  |  |  |  |  |  |  |
| [galerkin-amg](tasks/galerkin-amg/README.md) | 65.8 | 40.0 | **51.3** |  |  |  |  |  |  |  |  |  |
| [sfm-query-complexity](tasks/sfm-query-complexity/README.md) | 41.8 | 34.2 | **41.6** |  |  |  |  |  |  |  |  |  |
| **平均** | **55.8** | **55.0** | **56.9** | **53.6** (1/5) | **80.0** (1/5) | **66.8** (1/5) | **17.7** (1/5) | **60.8** (1/5) | **39.2** (1/5) | **33.1** (1/5) | **0.0** (1/5) | **16.5** (1/5) |

满分 100，参照 = 50；列按总分平均排序（还缺格的行按缺格记 0 估算位置）；平均为各题分数的简单平均，没有成绩的题不计。

**提交次数与用时**

| task | GPT-6.2 Sol | GPT-6.1 Sol | Qwen3.8 Max | DeepSeek-Flash |
| --- | --- | --- | --- | --- |
| [exponential-dual](tasks/exponential-dual/README.md) | 9 次提交，122 分钟 | 7 次提交，322 分钟（时限 6 小时） | 4 次提交，272 分钟（时限 6 小时） | 13 次提交，135 分钟 |
| [hss-approximation](tasks/hss-approximation/README.md) | 5 次提交，109 分钟 |  |  |  |
| [memory-convex-opt](tasks/memory-convex-opt/README.md) | 17 次提交，139 分钟 |  |  |  |
| [galerkin-amg](tasks/galerkin-amg/README.md) | 7 次提交，120 分钟 |  |  |  |
| [sfm-query-complexity](tasks/sfm-query-complexity/README.md) | 17 次提交，94 分钟 |  |  |  |

实验部分的 test-time scale（只含程序分，不计入上方平均；单击放大，逐模型表格在各题 README）：

<p><a href="dashboard/assets/scale/exponential-dual.svg"><img src="dashboard/assets/scale/exponential-dual.svg" width="49%" alt="exponential-dual test-time scale"></a><a href="dashboard/assets/scale/hss-approximation.svg"><img src="dashboard/assets/scale/hss-approximation.svg" width="49%" alt="hss-approximation test-time scale"></a></p>

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![test-time scale 各题平均](dashboard/assets/scale/average.svg)

平均只含快照已全部评完的题：continuum-estimation、fluorescence-deconvolution、blackbox-cubature、ihvp-sequence、polarization-demosaicking、conic、trajectory-covariance、species-tree、galaxy-gravity；评分进行中：无。各题的曲线如下（单击放大）；逐模型的表格在各题 README：[conic](tasks/conic/README.md)、[galaxy-gravity](tasks/galaxy-gravity/README.md)、[polarization-demosaicking](tasks/polarization-demosaicking/README.md)、[trajectory-covariance](tasks/trajectory-covariance/README.md)、[species-tree](tasks/species-tree/README.md)、[ihvp-sequence](tasks/ihvp-sequence/README.md)、[blackbox-cubature](tasks/blackbox-cubature/README.md)、[continuum-estimation](tasks/continuum-estimation/README.md)、[fluorescence-deconvolution](tasks/fluorescence-deconvolution/README.md)。

| 模型 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC（名次） | 正式成绩平均（名次） |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 68.4 | 69.4 | 69.4 | 68.0 | 65.8（1） | 68.0（1） |
| GPT-6 Astra | 56.3 | 63.0 | 64.6 | 64.7 | 56.9（2） | 64.7（2） |
| GPT-6.1 Sol | 56.2 | 54.0 | 61.5 | 63.1 | 54.6（3） | 63.2（3） |
| Claude Opus 5.5 | 43.6 | 59.7 | 60.3 | 61.1 | 50.2（4） | 61.1（4） |
| Qwen4 Max | 36.9 | 42.1 | 42.1 | 42.1 | 37.9（5） | 42.1（6） |
| Hunyuan 4 | 42.7 | 44.2 | 44.6 | 44.8 | 36.5（6） | 44.8（5） |
| MiniMax M3.1 Flash | 25.7 | 31.4 | 31.3 | 31.3 | 26.1（7） | 31.3（10） |
| GLM-5.3 | 21.4 | 34.3 | 33.2 | 33.2 | 24.3（8） | 33.2（9） |
| GLM-5.4 | 18.0 | 27.7 | 33.4 | 33.4 | 22.6（9） | 33.4（8） |
| Qwen3.8 Max | 0.0 | 31.1 | 34.9 | 35.0 | 19.6（10） | 35.5（7） |
| Intern S2 | 0.0 | 2.7 | 2.7 | 4.9 | 1.9（11） | 8.6（11） |

<p><a href="dashboard/assets/scale/conic.svg"><img src="dashboard/assets/scale/conic.svg" width="49%" alt="conic test-time scale"></a><a href="dashboard/assets/scale/galaxy-gravity.svg"><img src="dashboard/assets/scale/galaxy-gravity.svg" width="49%" alt="galaxy-gravity test-time scale"></a><a href="dashboard/assets/scale/polarization-demosaicking.svg"><img src="dashboard/assets/scale/polarization-demosaicking.svg" width="49%" alt="polarization-demosaicking test-time scale"></a><a href="dashboard/assets/scale/trajectory-covariance.svg"><img src="dashboard/assets/scale/trajectory-covariance.svg" width="49%" alt="trajectory-covariance test-time scale"></a><a href="dashboard/assets/scale/species-tree.svg"><img src="dashboard/assets/scale/species-tree.svg" width="49%" alt="species-tree test-time scale"></a><a href="dashboard/assets/scale/ihvp-sequence.svg"><img src="dashboard/assets/scale/ihvp-sequence.svg" width="49%" alt="ihvp-sequence test-time scale"></a><a href="dashboard/assets/scale/blackbox-cubature.svg"><img src="dashboard/assets/scale/blackbox-cubature.svg" width="49%" alt="blackbox-cubature test-time scale"></a><a href="dashboard/assets/scale/continuum-estimation.svg"><img src="dashboard/assets/scale/continuum-estimation.svg" width="49%" alt="continuum-estimation test-time scale"></a><a href="dashboard/assets/scale/fluorescence-deconvolution.svg"><img src="dashboard/assets/scale/fluorescence-deconvolution.svg" width="49%" alt="fluorescence-deconvolution test-time scale"></a></p>

数据更新于 2026-12-14 22:19。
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
├── references/      参照实现：r1/ 为现行参照，candidates/ 为候选（更换参照时新增 r<k>/，旧成绩仍对应原参照）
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

**参照是固定锚点**：参照由出题人提供或深度参与，不声称是 SOTA，不因被模型超过而升级；超过 50 分照常记分，只记做法。任一格子 ≥ 80 分或高分段分不开时请出题人修改，见 [`results/BASELINE_POLICY.md`](results/BASELINE_POLICY.md) 与各题的“结果解读”。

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
