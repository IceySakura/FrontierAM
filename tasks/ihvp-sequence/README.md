# ihvp-sequence

在线求解 16384 维、50 步相关正定系统，只能查询当前 HVP；每序列 30 秒、峰值 256 MiB，在资源内比较平均归一化平方能量误差。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v4/`，题面 `versions/v4/statement.md` |
| `references/` | 参照实现（现行路径见下文；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `ihvp-sequence` | 出题人原版（PR #1）：反馈集与私有集各 15 条；工作区样例包含生成代码（结构可被识别，v2 起移除） |
| `v2` | `ihvp-sequence-v2` | 工作区不含生成代码与构造数组，完整样例只通过评测方的 HVP 服务运行；数据、参照、评测与 v1 相同（当前版本） |
| `v3` | `ihvp-sequence-v3` | 出题人困难扩展（PR #2）：私有集 30 条（原 15 条 + 新增 15 条，高维随机创新、全秩变化），反馈集为新增 15 条；锚点在本机重新标定 |
| `v4` | `ihvp-sequence-v4` | 出题人 v4（PR #3）：全新 public 15 / private 30，旧数据仅回放；每层独立随机配对和混合正交配置；public 只反馈整池汇总，private 只在提交冻结后评测；本机重测锚点（private CG 0.2483 / L-BFGS-PCG 0.1478） |

## 题目背景

隐式微分、连续参数估计及随时间变化的二次模型会产生一串相关的线性系统。程序每个时刻只看到当前右端项和矩阵向量积接口，可以复用历史解、搜索方向或预条件信息，并自行分配整条序列的计算时间。

本题用共享潜变量驱动矩阵和右端项，包含低有效秩、宽谱、聚簇谱、满秩漂移与阶段突变。快速隐式正交变换使高维 HVP 保持便宜；不向求解器交付完整矩阵、私有生成参数或未来输入。轨迹是固定的外生合成轨迹，未评估求解误差反过来改变外层优化的闭环效果。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v1/statement.md |
| 公开开发材料 | versions/v1/data/samples/（给模型）；public 反馈池由维护端准备，正文不进入 GitHub |
| 私有测试集 | 维护端另行保管；versions/v1/data/private/README.md 说明如何准备，不含用例或种子 |
| 评测器 | versions/v1/grader/；按当前时刻 HVP 协议评测，未校准或发布门槛未通过时不给正式分数 |
| 参照实现 | references/r1/（L-BFGS-PCG）；versions/v1/grader/calibration_references/cold_cg/（CG 零分锚点） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | smoke.json, sample_01（宽谱平滑，完整规模）, sample_02（阶段突变，完整规模） |
| public（不给，反馈用） | 15 条反馈序列；samples 从其中选取少量；只在维护端用于反馈 |
| 反馈分类 | 低有效秩、宽谱、聚簇谱、满秩漂移、阶段突变 |

## 评测依据

- **系统**：每例 \(d=16384\)、\(T=50\)，\(H_t x_t^\star=b_t\)，\(\mu I\preceq H_t\preceq LI\)。输出当前解后才提供下一步。
- **数据**：public 反馈池与 private 正式集各 15 条，为五类时序场景 × 三档谱尺度；samples 从 public 中选两条完整规模样例，另有 4 维 3 步 smoke。GitHub 不存私有教师数据、参考答案或私有种子。
- **资源**：单 CPU 线程；整批平均每序列 ≤30 秒，同时每条 ≤30 秒；所有序列中的最大求解进程峰值 RSS ≤256 MiB。启动、导入、协议、HVP、预处理、计算和输出计入时间。
- **原始指标**：\(\ell_t=\|\widehat x_t-x_t^\star\|_{H_t}^2/\|x_t^\star\|_{H_t}^2\)。先对 50 步平均，再对序列等权平均得 \(E\)；零输出 loss=1。残差阈值仅作诊断，不作合法性门槛。
- **映射**：本机重测 CG 得 \(E_0\)、L-BFGS-PCG 得 \(E_{50}\)。\(E\ge E_0\) 为 0；两锚点间为 \(50(E_0-E)/(E_0-E_{50})\)；\(E<E_{50}\) 为 \(100-50E/E_{50}\)。
- **失败**：提交导致的资源超限、缺失或非法输出使整份提交 0 分；平台、数据或本机校准缺失记“未测”，不能记 0 分。

## Baseline

两份参照均为出题人提供的固定实现：冷启动 CG（每个时刻从零开始，0 分锚点）与 L-BFGS-PCG（刷新当前曲率的有限历史预条件，50 分锚点），不声称是全局 SOTA。

| 版本 | 集合 | 冷启动 CG \(E_0\) | L-BFGS-PCG \(E_{50}\) |
| --- | --- | --- | --- |
| v1 / v2 | 私有集 15 条 | 0.1213 | 0.0543 |
| v3 | 私有集 30 条 | 0.1502 | 0.0805 |
| v3 | 其中原有 15 条 | 0.122 | 0.053 |
| v3 | 其中新增 15 条 | 0.179 | 0.108 |
| v3 | 反馈集（新增 15 条） | 0.1775 | 0.1077 |

均在本机评测核上实测：单线程、每条序列 30 秒、worker 峰值 RSS 256 MiB。参照按剩余时间分配计算，最长序列约 28.5 秒。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 题目或数据缺陷 | v1：生成结构（带符号 DCT 对角化 + 秩 12 修正）能用少量 HVP 查询识别，生成代码又在样例包里；sol 精确求解，单轮和迭代都是 100 分，每条序列不到 2 秒（参照用 28.5 秒）。v2 已把生成代码移出工作区。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 |  |
| 题目或数据缺陷 | v2（不含生成代码）：模型不再识别矩阵结构，改用通用的历史解子空间投影加 CG，私有集单轮 99.7、迭代 99.9（误差为参照的约 1/180 和 1/350）。时变量全由 6 维、低频、平滑的控制量驱动，右端项只在 7 维子空间里，解序列近似低秩，病态这个难点被绕开。出题人已提交 v3 草稿（每个集合新增 15 条困难序列），见 PR #2。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 参照偏弱 | 50 分锚点 L-BFGS-PCG 没有利用题目鼓励的历史复用（子空间回收、Galerkin 热启动），在 3 条困难序列上停在 0.24–0.32；任何用上历史解的通用方法都远超它。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 评分映射问题 | 误差跨多个数量级，50 分以上为线性映射，通用方法就到 99.7–99.8，高分段分不开；可考虑对数刻度。参照按剩余时间用满预算，25% 余量门槛不适用。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 题面或接口问题 | 反馈的类别分数在两份参照都解到机器精度的类别上锚点倒挂（弱参照比强参照还准），比值 1e-5 仍记 0 分；总分和比值不受影响。可改为类别锚点倒挂时只显示比值。（证据：`arena/feedback.py`） | 实测 | 建议人工复核 |

## 模型成绩与解法（题目版本 v4 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | \(E = 0.123\)，最长序列 28.3 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 58.4 | 30 分钟 | [`v4/gpt-6.2-sol-single-1/`](solutions/v6.3/v4/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | \(E = 0.1143\)，最长序列 28.2 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 61.3 | 5 次提交，45 分钟 | [`v4/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | \(E = 0.1177\)，最长序列 28.4 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 60.2 | 55 分钟 | [`v4/gpt-6-astra-single-1/`](solutions/v6.3/v4/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | \(E = 0.1089\)，最长序列 28.5 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 63.2 | 9 次提交，102 分钟 | [`v4/gpt-6-astra-iterative-1/`](solutions/v6.3/v4/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | \(E = 0.1104\)，最长序列 28.4 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 62.6 | 57 分钟 | [`v4/gpt-6.1-sol-single-1/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 0.1093\)，最长序列 28.4 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 63.0 | 8 次提交，122 分钟 | [`v4/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | \(E = 0.1225\)，最长序列 27.9 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 58.5 | 19 分钟 | [`v4/claude-opus-5-5-single-1/`](solutions/v6.3/v4/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | \(E = 0.1176\)，最长序列 28.2 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 60.2 | 8 次提交，159 分钟 | [`v4/claude-opus-5-5-iterative-2/`](solutions/v6.3/v4/claude-opus-5-5-iterative-2/) |
| Hunyuan 4 | 单轮 | \(E = 0.1402\)，最长序列 27.8 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.6 | 60 分钟 | [`v4/hy4-single-1/`](solutions/v6.3/v4/hy4-single-1/) |
| Hunyuan 4 | 迭代 | \(E = 0.1296\)，最长序列 27.3 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.1 | 4 次提交，183 分钟 | [`v4/hy4-iterative-1/`](solutions/v6.3/v4/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | \(E = 0.1297\)，最长序列 28.3 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 56.1 | 33 分钟 | [`v4/qwen4-max-single-1/`](solutions/v6.3/v4/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | \(E = 0.1176\)，最长序列 28.3 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 60.2 | 6 次提交，56 分钟 | [`v4/qwen4-max-iterative-1/`](solutions/v6.3/v4/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | \(E = 0.1411\)，最长序列 28.0 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 52.2 | 38 分钟 | [`v4/qwen3.8-max-0902-single-1/`](solutions/v6.3/v4/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | \(E = 0.1424\)，最长序列 28.4 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.8 | 4 次提交，179 分钟 | [`v4/qwen3.8-max-0902-iterative-2/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-2/) |
| MiniMax M3.1 Flash | 单轮 | \(E = 0.1675\)，最长序列 28.1 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 40.2 | 29 分钟 | [`v4/minimax-m3.1-flash-single-1/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | \(E = 0.1375\)，最长序列 28.4 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 53.5 | 6 次提交，162 分钟 | [`v4/minimax-m3.1-flash-iterative-1/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | \(E = 0.1505\)，最长序列 28.1 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.6 | 32 分钟 | [`v4/glm-5.4-single-3/`](solutions/v6.3/v4/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | \(E = 0.1431\)，最长序列 28.3 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.6 | 8 次提交，113 分钟 | [`v4/glm-5.4-iterative-3/`](solutions/v6.3/v4/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | \(E = 0.1515\)，最长序列 28.5 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 48.2 | 45 分钟 | [`v4/glm-5.3-single-1/`](solutions/v6.3/v4/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | \(E = 0.1438\)，最长序列 28.0 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 51.3 | 8 次提交，184 分钟 | [`v4/glm-5.3-iterative-1/`](solutions/v6.3/v4/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | \(E = 0.2255\)，最长序列 28.7 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 11.3 | 60 分钟 | [`v4/intern-s2-single-1/`](solutions/v6.3/v4/intern-s2-single-1/) |
| Intern S2 | 迭代 | \(E = 0.7302\)，最长序列 4.9 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 0.0 | 0 次提交，240 分钟 | [`v4/intern-s2-iterative-1/`](solutions/v6.3/v4/intern-s2-iterative-1/) |
| minimax-m4 | 单轮 | \(E = 0.181\)，最长序列 24.1 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 33.5 | 23 分钟 | [`v4/minimax-m4-single-1/`](solutions/v6.3/v4/minimax-m4-single-1/) |
| minimax-m4 | 迭代 | \(E = 0.1333\)，最长序列 28.1 秒（CG：\(U = 0.2483\)，L-BFGS-PCG：\(W = 0.1478\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 54.9 | 9 次提交，172 分钟 | [`v4/minimax-m4-iterative-1/`](solutions/v6.3/v4/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v4/gpt-6.2-sol-single-1/source/`](solutions/v6.3/v4/gpt-6.2-sol-single-1/source/)（提交 `ihvp-sequence-v4-20261120T075106Z-563315`）。

### GPT-6.2 Sol（迭代，v6.3）

public 分数随测试提交：49.8（1 分钟） → 43.4（10 分钟） → 59.9（18 分钟） → 61.2（29 分钟） → 61.7（38 分钟）

源码 [`solutions/v6.3/v4/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-1/source/)（提交 `ihvp-sequence-v4-20261120T092153Z-b9bafa`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/v4/gpt-6-astra-single-1/source/`](solutions/v6.3/v4/gpt-6-astra-single-1/source/)（提交 `ihvp-sequence-v4-20261121T175120Z-f58fe4`）。

### GPT-6 Astra（迭代，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

public 分数随测试提交：51.6（1 分钟） → 59.2（11 分钟） → 60.0（20 分钟） → 62.6（33 分钟） → 61.5（42 分钟） → 60.3（55 分钟） → 62.8（65 分钟） → 63.1（78 分钟） → 63.4（90 分钟）

源码 [`solutions/v6.3/v4/gpt-6-astra-iterative-1/source/`](solutions/v6.3/v4/gpt-6-astra-iterative-1/source/)（提交 `ihvp-sequence-v4-20261121T215642Z-d60bad`）；未复制的二进制或大文件：_kernels.so（15,096 字节）。

### GPT-6.1 Sol（单轮，v6.3）

通用回收 CG（历史子空间投影加 C 内核 CG），没有识别矩阵结构。

源码 [`solutions/v6.3/v4/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/source/)（提交 `ihvp-sequence-v4-20261112T154321Z-cd03a1`）；未复制的二进制或大文件：spd_core.cpython-312-x86_64-linux-gnu.so（33,392 字节）。

### GPT-6.1 Sol（迭代，v6.3）

按截止时间分配的延续 CG（8 次测试，public 50.9 → 63.2），没有识别矩阵结构。

public 分数随测试提交：50.9（3 分钟） → 53.4（14 分钟） → 60.5（37 分钟） → 60.8（48 分钟） → 60.5（59 分钟） → 61.4（91 分钟） → 62.5（100 分钟） → 63.2（111 分钟）

源码 [`solutions/v6.3/v4/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-1/source/)（提交 `ihvp-sequence-v4-20261112T164810Z-0ddd31`）。

### Claude Opus 5.5（单轮，v6.3）

热启动 CG 加小规模回收紧缩子空间，没有识别矩阵结构。

源码 [`solutions/v6.3/v4/claude-opus-5-5-single-1/source/`](solutions/v6.3/v4/claude-opus-5-5-single-1/source/)（提交 `ihvp-sequence-v4-20261112T150516Z-1af015`）。

### Claude Opus 5.5（迭代，v6.3）

第 1 次尝试中有回合因客户端约 300 秒等不到响应头而重发、原请求作废（基础设施故障，记未测）；本格为修复后的第 2 次尝试。

public 分数随测试提交：49.7（23 分钟） → 56.2（67 分钟） → 59.6（79 分钟） → 60.2（98 分钟） → 60.0（115 分钟） → 57.8（124 分钟） → 58.8（135 分钟） → 59.1（148 分钟）

源码 [`solutions/v6.3/v4/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/v4/claude-opus-5-5-iterative-2/source/)（提交 `ihvp-sequence-v4-20261116T051743Z-ef8440`）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v4/hy4-single-1/source/`](solutions/v6.3/v4/hy4-single-1/source/)（提交 `ihvp-sequence-v4-20261113T104130Z-fae7db`）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：46.6（33 分钟） → 54.8（107 分钟） → 56.3（143 分钟） → 55.7（161 分钟）

源码 [`solutions/v6.3/v4/hy4-iterative-1/source/`](solutions/v6.3/v4/hy4-iterative-1/source/)（提交 `ihvp-sequence-v4-20261113T150540Z-a22b11`）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v4/qwen4-max-single-1/source/`](solutions/v6.3/v4/qwen4-max-single-1/source/)（提交 `ihvp-sequence-v4-20261125T111858Z-4455a9`）。

### Qwen4 Max（迭代，v6.3）

public 分数随测试提交：48.7（6 分钟） → 58.2（15 分钟） → 59.9（23 分钟） → 60.8（30 分钟） → 60.5（39 分钟） → 60.7（48 分钟）

源码 [`solutions/v6.3/v4/qwen4-max-iterative-1/source/`](solutions/v6.3/v4/qwen4-max-iterative-1/source/)（提交 `ihvp-sequence-v4-20261125T172232Z-44c487`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v4/qwen3.8-max-0902-single-1/source/)（提交 `ihvp-sequence-v4-20261113T104910Z-b6cf92`）。

### Qwen3.8 Max（迭代，v6.3）

第 1 次尝试中有回合被模型网关链路的 1100 秒空闲超时切断（基础设施故障，记未测）；本格为上游改用流式后的第 2 次尝试。

public 分数随测试提交：51.6（75 分钟） → 51.0（123 分钟） → 52.2（148 分钟） → 51.9（168 分钟）

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-iterative-2/source/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-2/source/)（提交 `ihvp-sequence-v4-20261115T195623Z-612899`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/)（提交 `ihvp-sequence-v4-20261125T114456Z-675c48`）。

### MiniMax M3.1 Flash（迭代，v6.3）

public 分数随测试提交：0.0（22 分钟） → 52.7（67 分钟） → 53.8（108 分钟） → 54.0（124 分钟） → 53.4（142 分钟） → 54.3（151 分钟）

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/source/)（提交 `ihvp-sequence-v4-20261125T203152Z-9b0b24`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/v4/glm-5.4-single-3/source/`](solutions/v6.3/v4/glm-5.4-single-3/source/)（提交 `ihvp-sequence-v4-20261201T163913Z-9bd3ca`）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

public 分数随测试提交：0.0（9 分钟） → 47.7（24 分钟） → 48.8（45 分钟） → 53.8（63 分钟） → 50.7（76 分钟） → 52.9（85 分钟） → 52.7（94 分钟） → 53.7（103 分钟）

源码 [`solutions/v6.3/v4/glm-5.4-iterative-3/source/`](solutions/v6.3/v4/glm-5.4-iterative-3/source/)（提交 `ihvp-sequence-v4-20261202T095018Z-14a993`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v4/glm-5.3-single-1/source/`](solutions/v6.3/v4/glm-5.3-single-1/source/)（提交 `ihvp-sequence-v4-20261128T160244Z-5db041`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：43.8（48 分钟） → 47.2（86 分钟） → 49.7（107 分钟） → 50.7（118 分钟） → 49.9（127 分钟） → 48.8（148 分钟） → 51.7（160 分钟） → 51.7（170 分钟）

源码 [`solutions/v6.3/v4/glm-5.3-iterative-1/source/`](solutions/v6.3/v4/glm-5.3-iterative-1/source/)（提交 `ihvp-sequence-v4-20261130T081811Z-b559a5`）。

### Intern S2（单轮，v6.3）

带 L-BFGS 预条件器的 PCG 加子空间投影、按剩余时间分配迭代，没有识别矩阵结构；误差只略好于冷启动 CG。 书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v4/intern-s2-single-1/source/`](solutions/v6.3/v4/intern-s2-single-1/source/)（提交 `ihvp-sequence-v4-20261115T175832Z-cab8b2`）。

### Intern S2（迭代，v6.3）

书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v4/intern-s2-iterative-1/source/`](solutions/v6.3/v4/intern-s2-iterative-1/source/)（提交 `ihvp-sequence-v4-20261116T093358Z-8cc53a`）。

### minimax-m4（单轮，v6.3）

源码 [`solutions/v6.3/v4/minimax-m4-single-1/source/`](solutions/v6.3/v4/minimax-m4-single-1/source/)（提交 `ihvp-sequence-v4-20261210T124506Z-eade12`）。

### minimax-m4（迭代，v6.3）

public 分数随测试提交：50.0（36 分钟） → 52.9（64 分钟） → 53.2（78 分钟） → 55.0（107 分钟） → 55.4（115 分钟） → 53.5（132 分钟） → 53.4（143 分钟） → 0.0（152 分钟） → 54.3（163 分钟）

源码 [`solutions/v6.3/v4/minimax-m4-iterative-1/source/`](solutions/v6.3/v4/minimax-m4-iterative-1/source/)（提交 `ihvp-sequence-v4-20261210T173135Z-e0d439`）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![ihvp-sequence test-time scale](../../dashboard/assets/scale/ihvp-sequence.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 5（5 / 5） | 1 | 50.7 | 61.3 | 61.3 | 61.3 | 61.3 | 60.0 | 61.3 |
| GPT-6 Astra | 9（9 / 9） | 1 | 51.3 | 60.5 | 63.2 | 63.2 | 63.2 | 61.4 | 63.2 |
| GPT-6.1 Sol | 8（8 / 8） | 3 | 47.7 | 58.6 | 61.1 | 63.0 | 63.0 | 59.4 | 63.0 |
| Claude Opus 5.5 | 8（8 / 8） | 23 | 48.1 | 48.1 | 59.0 | 60.2 | 60.2 | 51.4 | 60.2 |
| Hunyuan 4 | 4（4 / 4） | 33 | 46.2 | 46.2 | 53.4 | 54.0 | 56.1 | 44.5 | 56.1 |
| Qwen4 Max | 6（6 / 6） | 6 | 49.4 | 60.2 | 60.2 | 60.2 | 60.2 | 58.0 | 60.2 |
| Qwen3.8 Max | 4（4 / 4） | 75 | 48.1 | 0.0 | 48.1 | 51.8 | 51.8 | 34.4 | 51.8 |
| GLM-5.4 | 8（8 / 8） | 9 | 0.0 | 51.0 | 51.6 | 51.6 | 51.6 | 46.3 | 51.6 |
| GLM-5.3 | 8（8 / 8） | 48 | 49.1 | 49.1 | 50.1 | 51.2 | 51.3 | 40.5 | 51.3 |
| MiniMax M3.1 Flash | 6（6 / 6） | 22 | 49.8 | 49.8 | 51.7 | 53.5 | 53.5 | 47.2 | 53.5 |
| Intern S2 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

数据更新于 2026-12-12 11:35；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | \(E = 0.03811\)，最长序列 28.5 秒（CG：\(U = 0.1502\)，L-BFGS-PCG：\(W = 0.0805\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 76.3 | 56 分钟 | [`v3/gpt-6.1-sol-single-1/`](solutions/v6.3/v3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 0.02854\)，最长序列 28.4 秒（CG：\(U = 0.1502\)，L-BFGS-PCG：\(W = 0.0805\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 82.3 | 8 次提交，178 分钟 | [`v3/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v3/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | \(E = 0.04904\)，最长序列 27.6 秒（CG：\(U = 0.1502\)，L-BFGS-PCG：\(W = 0.0805\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 69.5 | 14 分钟 | [`v3/claude-opus-5-5-single-1/`](solutions/v6.3/v3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | \(E = 0.04105\)，最长序列 28.3 秒（CG：\(U = 0.1502\)，L-BFGS-PCG：\(W = 0.0805\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 74.5 | 8 次提交，163 分钟 | [`v3/claude-opus-5-5-iterative-1/`](solutions/v6.3/v3/claude-opus-5-5-iterative-1/) |

### GPT-6.1 Sol（单轮，v6.3）

通用回收 CG：最近 4 个解与搜索方向的 Galerkin 投影热启动，加右端项历史预测，C 内核做投影 CG，阶段切换时多分时间，最后做能量最优缩放；没有识别矩阵结构。原有 15 条 98.9 分，新增 15 条 65.1 分（五个族 63–69 分）（`tasks/ihvp-sequence/analysis/V3_SOL_ANALYSIS.md`）。

源码 [`solutions/v6.3/v3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v3/gpt-6.1-sol-single-1/source/)（提交 `ihvp-sequence-v3-20261112T050536Z-76585a`）；未复制的二进制或大文件：core.so（16,624 字节）。

### GPT-6.1 Sol（迭代，v6.3）

回收 CG 加三层预条件选择：对角加低秩精确拟合、对角探测、从 HVP 逐层学出 14 层蝶形正交基后做对角预条件。原有 15 条 98.1 分，新增 15 条 74.4 分：学习基只在两个 butterfly 族成立（87–88 分），DCT 三族退回无预条件（66–71 分）。超过 80，已请出题人决定（`tasks/ihvp-sequence/analysis/V3_SOL_ANALYSIS.md`）。

public 分数随测试提交：57.1（12 分钟） → 61.7（30 分钟） → 65.6（44 分钟） → 64.9（66 分钟） → 73.3（80 分钟） → 73.0（100 分钟） → 72.4（121 分钟） → 73.9（150 分钟）

源码 [`solutions/v6.3/v3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v3/gpt-6.1-sol-iterative-1/source/)（提交 `ihvp-sequence-v3-20261112T070724Z-5b8c9b`）；未复制的二进制或大文件：_rotations.so（15,104 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v3/claude-opus-5-5-single-1/source/`](solutions/v6.3/v3/claude-opus-5-5-single-1/source/)（提交 `ihvp-sequence-v3-20261112T085044Z-66669b`）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：56.8（26 分钟） → 56.3（42 分钟） → 64.7（61 分钟） → 63.7（73 分钟） → 63.7（94 分钟） → 66.6（123 分钟） → 67.0（137 分钟） → 66.5（150 分钟）

源码 [`solutions/v6.3/v3/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/v3/claude-opus-5-5-iterative-1/source/)（提交 `ihvp-sequence-v3-20261112T111937Z-36293a`）。

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | \(E = 0.0003006\)，最长序列 28.4 秒（CG：\(U = 0.1213\)，L-BFGS-PCG：\(W = 0.0543\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 99.7 | 60 分钟 | [`v2/gpt-6.1-sol-single-1/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 0.0001532\)，最长序列 28.4 秒（CG：\(U = 0.1213\)，L-BFGS-PCG：\(W = 0.0543\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 99.9 | 24 次提交，211 分钟 | [`v2/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/) |

### GPT-6.1 Sol（单轮，v6.3）

工作区不含生成代码；Galerkin 回收 CG：在历史解张成的子空间上投影热启动，再用 C 写的 CG 内核修正。没有识别矩阵结构；困难序列被“解序列沿时间平滑”绕开，误差为参照的约 1/180。

源码 [`solutions/v6.3/v2/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/source/)（提交 `ihvp-sequence-v2-20261111T073210Z-66b579`）。

### GPT-6.1 Sol（迭代，v6.3）

工作区不含生成代码；最近 16 个解做 QR，在子空间上精确投影得到初始解，再跑 CG，按剩余步数分配时间（阶段突变时多给），Gauss–Radau 上界停止。没有识别矩阵结构；public 分数 83.7 → 99.8。

public 分数随测试提交：83.7（2 分钟） → 97.0（9 分钟） → 99.2（15 分钟） → 99.6（24 分钟） → 99.6（32 分钟） → 99.6（38 分钟） → 99.6（43 分钟） → 99.5（47 分钟） → 99.5（52 分钟） → 99.6（60 分钟） → 99.6（68 分钟） → 0.0（75 分钟） → 99.3（90 分钟） → 99.6（97 分钟） → 99.6（108 分钟） → 99.6（114 分钟） → 99.6（123 分钟） → 99.8（135 分钟） → 99.8（145 分钟） → 99.8（156 分钟） → 99.8（164 分钟） → 99.8（172 分钟） → 99.8（186 分钟） → 99.8（200 分钟）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/)（提交 `ihvp-sequence-v2-20261111T100313Z-e184d3`）。

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | \(E = 2.94e-26\)，最长序列 1.7 秒（CG：\(U = 0.1213\)，L-BFGS-PCG：\(W = 0.0543\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 100.0 | 13 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 9.813e-24\)，最长序列 2.0 秒（CG：\(U = 0.1213\)，L-BFGS-PCG：\(W = 0.0543\)） | \(E \ge U\) 记 0；\(W \le E < U\) 为 \(50\,(U-E)/(U-W)\)；\(E < W\) 为 \(100 - 50\,E/W\) | 100.0 | 1 次提交，9 分钟 | [`gpt-6.1-sol-iterative-1/`](solutions/v6.3/gpt-6.1-sol-iterative-1/) |

### GPT-6.1 Sol（单轮，v6.3）

用少量 HVP 查询识别生成结构（带符号 DCT 对角化、对角项与 rank-12 修正），再精确求解；误差到机器精度，每条序列约 1.7 秒。题目设计缺陷，已触发请出题人修改（`tasks/ihvp-sequence/analysis/INTEGRATION.md`）。

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `ihvp-sequence-20261111T051550Z-144fe2`）。

### GPT-6.1 Sol（迭代，v6.3）

同一思路：从查询恢复 DCT 坐标符号与低秩部分，构造精确预条件后求解；1 次测试即得 public 满分并提交。题目设计缺陷，已触发请出题人修改。

public 分数随测试提交：100.0（5 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/gpt-6.1-sol-iterative-1/source/)（提交 `ihvp-sequence-20261111T052259Z-ce34b8`）。

</details>

## 观察与说明

- v1 的样例包带生成代码，模型识别出矩阵结构后精确求解，得 100 / 100；v2 移除生成代码，模型改用历史解子空间投影加 CG，仍得 99.7 / 99.9。
- v3 为出题人的困难扩展：私有集 30 条（原 15 条 + 新增 15 条），反馈集为新增的 15 条；两份参照在本机重新标定。sol 单轮 76.3、迭代 82.3；按组计分，原有 15 条 98.9 / 98.1，新增 15 条 65.1 / 74.4；迭代从 HVP 学出 butterfly 族的蝶形基。详见 [V3_SOL_ANALYSIS.md](analysis/V3_SOL_ANALYSIS.md)。
- 待出题人决定：时间余量门槛（参照按剩余时间用满预算）、50 分以上是否改为对数映射。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
