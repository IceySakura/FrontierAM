# galaxy-gravity

粒子数加倍到 131,072、每次调用仍是 5 CPU 秒，使精确的直接求和无法在预算内完成，比较近似算法的精度。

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
| `v1` | `galaxy-gravity` | 出题方原版：65,536 粒子、5 CPU 秒；直接求和可在预算内求精确解 |
| `v2` | `galaxy-gravity-v2` | FrontierAM 重建：131,072 粒子、5 CPU 秒，快照用原包生成器以私有种子生成（当前版本） |
| `v3` | `galaxy-gravity-v3` | 协议 v6.3 版本：出题方的两条 Treecode2 参照（r1），对数刻度；工作区只含样例（scripts/seal/prepare_v63.py） |
| `v4` | `galaxy-gravity-v4` | 出题人 B.4 预标定公开包（0.4.0-precalibration，草稿）：四档规模 65,536–4,194,304 粒子、逐例 CPU 时限、theta=0.8/0.7 两条树作锚点；只含题面与开发数据，私有数据、时限、锚点程序和汇总规则待交付（analysis/B4_PRECALIBRATION.md） |

## 题目背景

N 体引力计算是天体物理模拟的核心：每一步都要算出每个粒子受到其余所有粒子的引力。直接两两求和是 \(O(N^2)\)，规模一大就算不动，因此有树算法（Barnes–Hut，按张角把远处的粒子团当作一个质点）和快速多极子方法（FMM），以精度换速度。题目的本意是比较在固定 CPU 预算下，谁的近似算法精度更高。

**为什么改规模**：原版 65,536 个粒子时，高度优化的直接两两求和能在 5 CPU 秒内算出精确解，近似算法的优劣无法区分。粒子数翻倍后直接求和的耗时乘 4（本机约 15 CPU 秒），树算法参照只乘约 2（约 3–4 CPU 秒）。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v3/statement.md |
| 公开开发材料 | versions/v3/data/samples/（给模型的样例）；versions/v3/data/public/（不给模型的反馈集，只在内部仓库） |
| 私有测试集 | versions/v3/data/private/（只在内部仓库） |
| 评测器 | 原包评测器 tasks/galaxy-gravity/harbor/tests/grade.py（只改输入大小检查与架构检查） |
| 参照实现 | references/r1/（出题方的两条 Treecode2 参照，各版本使用）；参考材料：references/r3/（agent 按 Dehnen 论文写的高阶 FMM）、references/r2/（opus 解法），均不作锚点（results/BASELINE_POLICY.md） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | dev-hernquist, dev-jaffe, dev-einasto, dev-disc, dev-group |
| public（不给，反馈用） | 16 张不发给模型的反馈快照：65,536 / 262,144 / 1,048,576 粒子 × 5 类场景各 1 张，外加 1 张 4,194,304 粒子 disc 快照；反馈每张调用 1 次（正式评测 3 次）。2026-11-27 前为前 15 张，不含 4,194,304 粒子快照 |
| 反馈分类 | 场景类别（manifest 的 family 字段）：smooth-hernquist / jaffe / einasto / disc / group |

## 评测依据

- **输入**：二进制快照，每个粒子一行（质量和三维位置）；粒子数 65,536、262,144、1,048,576 或 4,194,304，同一快照内等质量。
- **正式集（v4）**：4 档规模 × 5 类场景（Hernquist 球、Jaffe 球、Einasto 球、扁平盘、四星团群）× 4 张，共 80 张，每张用新进程运行 3 次，共 240 次调用；参考加速度由出题方直接求和给出。
- **资源**：逐例 CPU 上限按本机参照实测标定，0.9–204.9 秒（含启动和读写）；2 GiB 内存、单线程；提交目录最多 256 MiB。
- **原始指标**：每张快照取三次运行相对 RMS 误差的平均，每个“规模 × 场景”组取四张平均，20 组等权平均得 \(E\)（越小越好）。
- **有效性**：构建失败或全部组失败记 0 分；某次调用超限、异常或输出不合法时，该调用所在的组按经典树参照在该组的误差计入（2026-11-26 起；此前任一次失败整份记 0）。
- **换算**（对数刻度）：0 分锚点 \(E_0\) 为经典树（theta 0.8）的误差，50 分锚点 \(E_{50}\) 为调过参的高阶笛卡尔 FMM 参照 r5 的误差（2026-11-29 起；此前为改进树 theta 0.7，各格已按新锚点重算，旧分数留档）。\(E \ge E_0\) 记 0；\(E_{50} \le E < E_0\) 记 \(50\log(E_0/E)/\log(E_0/E_{50})\)；\(E < E_{50}\) 记 \(50 + 50\log(E_{50}/E)/\log(E_{50}/10^{-15})\)。

## Baseline

两条参照都在本机评测核上按正式规则实测（私有集 80 张、每张 3 次；逐例时限不变，按 theta=0.7 改进树标定）：

| 参照 | 方法 | 原始误差 \(E\) | 记分 | CPU / 逐例时限（最多） | 内存（最多） |
| --- | --- | --- | --- | --- | --- |
| 弱参照 | Treecode2 经典树，theta 0.8（出题人，r4） | 0.0017538 | 0 | 0.65 | 866 MiB |
| 强参照 | 调过参的高阶笛卡尔 FMM（Dehnen 2002/2014 的方法，r5） | 0.00003861 | 50 | 0.73 | 795 MiB |

强参照 2026-11-29 起由 Treecode2 修改树（theta 0.7，\(E_{50}=0.00066542\)）换为 r5（`results/BASELINE_POLICY.md` 11-27 修订：参照取本题数据上调过参的最强人类实现）。r5 只用 16 张反馈快照与 5 张样例调参，规则事先写定（`references/r5/SELECTION.md`），过程见 `references/r5/CALIBRATION.md`；不含来自模型提交的核拆分。所有 v4 格按新锚点重算，原始误差不变，旧分数留在各格的 `score.r4.json`。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 参照偏弱 | 参照是 1986/1990 年的树算法（出题方 Treecode2，W = 5.9e-4）；模型用快速多极方法把误差降低 3–5 个数量级（sol 迭代 6.9e-10）。按论文独立实现的高阶 FMM 也有 5.7e-5。v6.2 在线性映射下两个模型都挤在 99.99 分，v3 已改为对数刻度。（证据：`results/BASELINE_REVIEW.md`） | 实测 | **需出题人处理** |
| 方法创新（候选） | sol 的核拆分（牛顿部分用调和展开，软化差项用笛卡尔展开）未找到完全相同的文献先例；在人类实现上做消融，这一步贡献最大（1.9× → 9.7×）。需要领域专家确认先例。（证据：`results/BASELINE_REVIEW.md`） | 推断 | 建议人工复核 |
| 题目设置 | 弱参照在私有集上单次最多 4.05 CPU 秒（上限 5 秒），余量 19%，低于 25%。（证据：`results/BASELINE_REVIEW.md`） | 实测 | **需出题人处理** |
| 题面或接口问题 | 本轮题面写“50 分锚点为高阶快速多极方法参照”，与现行参照（Treecode2）不符；下一轮前重新封签。不影响本轮最终评分。（证据：`results/OPEN_ITEMS.md`） | 实测 |  |

## 模型成绩与解法（题目版本 v4 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | \(E = 2.75e-09\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 98%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 69.6 | 57 分钟 | [`v4/gpt-6.2-sol-single-1/`](solutions/v6.3/v4/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | \(E = 2.56e-09\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 95%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 69.7 | 7 次提交，70 分钟 | [`v4/gpt-6.2-sol-iterative-3/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-3/) |
| GPT-6 Astra | 单轮 | \(E = 0.000242\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 98%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 26.0 | 60 分钟 | [`v4/gpt-6-astra-single-1/`](solutions/v6.3/v4/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | \(E = 3.07e-08\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 96%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 64.6 | 5 次提交，240 分钟 | [`v4/gpt-6-astra-iterative-2/`](solutions/v6.3/v4/gpt-6-astra-iterative-2/) |
| GPT-6.1 Sol | 单轮 | \(E = 0.0265\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 99%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 60 分钟 | [`v4/gpt-6.1-sol-single-1/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 7.29e-08\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 93%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 62.9 | 5 次提交，181 分钟 | [`v4/gpt-6.1-sol-iterative-2/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-2/) |
| Claude Opus 5.5 | 单轮 | \(E = 9.3e-06\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 63%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 52.9 | 36 分钟 | [`v4/claude-opus-5-5-single-2/`](solutions/v6.3/v4/claude-opus-5-5-single-2/) |
| Claude Opus 5.5 | 迭代 | \(E = 1.01e-07\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 88%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 62.2 | 7 次提交，146 分钟 | [`v4/claude-opus-5-5-iterative-2/`](solutions/v6.3/v4/claude-opus-5-5-iterative-2/) |
| Hunyuan 4 | 单轮 | 无效提交（20 组全部失败） | 构建失败或全部组失败记 0 | 0.0 | 60 分钟 | [`v4/hy4-single-2/`](solutions/v6.3/v4/hy4-single-2/) |
| Hunyuan 4 | 迭代 | \(E = 0.00222\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 98%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 7 次提交，164 分钟 | [`v4/hy4-iterative-3/`](solutions/v6.3/v4/hy4-iterative-3/) |
| Qwen4 Max | 单轮 | \(E = 0.0462\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 82%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 31 分钟 | [`v4/qwen4-max-single-1/`](solutions/v6.3/v4/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | \(E = 0.000582\)，20 组（4 档规模 × 5 类）等权；2 组失败（65536/einasto、65536/group），按经典树该组误差计入；CPU 用量最多到逐例时限的 100%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 14.4 | 7 次提交，89 分钟 | [`v4/qwen4-max-iterative-2/`](solutions/v6.3/v4/qwen4-max-iterative-2/) |
| Qwen3.8 Max | 单轮 | \(E = 0.00269\)，20 组（4 档规模 × 5 类）等权；19 组失败，按经典树该组误差计入；CPU 用量最多到逐例时限的 101%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 58 分钟 | [`v4/qwen3.8-max-0902-single-2/`](solutions/v6.3/v4/qwen3.8-max-0902-single-2/) |
| Qwen3.8 Max | 迭代 | \(E = 0.00265\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 86%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 1 次提交，200 分钟 | [`v4/qwen3.8-max-0902-iterative-5/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-5/) |
| MiniMax M3.1 Flash | 单轮 | \(E = 87.8\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 82%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 60 分钟 | [`v4/minimax-m3.1-flash-single-1/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | \(E = 0.341\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 63%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 9 次提交，166 分钟 | [`v4/minimax-m3.1-flash-iterative-2/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-2/) |
| GLM-5.4 | 单轮 | 无效提交（build invalid_source） | 构建失败或全部组失败记 0 | 0.0 | 60 分钟 | [`v4/glm-5.4-single-3/`](solutions/v6.3/v4/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 0 次提交，154 分钟 | [`v4/glm-5.4-iterative-4/`](solutions/v6.3/v4/glm-5.4-iterative-4/) |
| GLM-5.3 | 单轮 | \(E = 0.27\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 19%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 44 分钟 | [`v4/glm-5.3-single-1/`](solutions/v6.3/v4/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | \(E = 0.0041\)，20 组（4 档规模 × 5 类）等权；CPU 用量最多到逐例时限的 89%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 7 次提交，148 分钟 | [`v4/glm-5.3-iterative-1/`](solutions/v6.3/v4/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v4/intern-s2-single-1/`](solutions/v6.3/v4/intern-s2-single-1/) |
| Intern S2 | 迭代 | 无效提交（20 组全部失败） | 构建失败或全部组失败记 0 | 0.0 | 0 次提交，240 分钟 | [`v4/intern-s2-iterative-1/`](solutions/v6.3/v4/intern-s2-iterative-1/) |
| minimax-m4 | 单轮 | \(E = 0.377\)，20 组（4 档规模 × 5 类）等权；12 组失败，按经典树该组误差计入；CPU 用量最多到逐例时限的 100%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 0.0 | 46 分钟 | [`v4/minimax-m4-single-1/`](solutions/v6.3/v4/minimax-m4-single-1/) |
| minimax-m4 | 迭代 | \(E = 0.00157\)，20 组（4 档规模 × 5 类）等权；9 组失败，按经典树该组误差计入；CPU 用量最多到逐例时限的 100%（经典树 theta 0.8：\(E_0 = 0.00175\)，FMM 参照 r5：\(E_{50} = 3.86e-05\)） | 对数刻度：\(E < E_{50}\) 为 \(50 + 50\,\log(E_{50}/E)/\log(E_{50}/10^{-15})\)；\(E_{50} \le E < E_0\) 为 \(50\,\log(E_0/E)/\log(E_0/E_{50})\)；失败或超限的组按经典树参照该组的误差计 | 1.4 | 10 次提交，196 分钟 | [`v4/minimax-m4-iterative-1/`](solutions/v6.3/v4/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v4/gpt-6.2-sol-single-1/source/`](solutions/v6.3/v4/gpt-6.2-sol-single-1/source/)（提交 `galaxy-gravity-v4-20261120T074536Z-7aa5cc`）；未复制的二进制或大文件：solve（171,584 字节）。

### GPT-6.2 Sol（迭代，v6.3）

第 1 次尝试中模型用 Codex 自带的 web_search 做过一次联网搜索（在厂商侧执行，不经过断网的容器；查询内容未保留）；自 11-26 起离线运行不再提供厂商侧联网工具（用户决定）；第 2 次尝试关闭了联网工具；此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 3 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：61.0（10 分钟） → 63.0（22 分钟） → 68.1（33 分钟） → 68.4（43 分钟） → 69.6（50 分钟） → 70.0（58 分钟） → 69.9（64 分钟）

源码 [`solutions/v6.3/v4/gpt-6.2-sol-iterative-3/source/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-3/source/)（提交 `galaxy-gravity-v4-20261129T124011Z-9ac63b`）；未复制的二进制或大文件：solve（206,448 字节）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/v4/gpt-6-astra-single-1/source/`](solutions/v6.3/v4/gpt-6-astra-single-1/source/)（提交 `galaxy-gravity-v4-20261121T170323Z-bc936e`）；未复制的二进制或大文件：solve（195,272 字节）。

### GPT-6 Astra（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：19.9（10 分钟） → 59.1（69 分钟） → 62.9（119 分钟） → 64.5（167 分钟） → 64.4（206 分钟）

源码 [`solutions/v6.3/v4/gpt-6-astra-iterative-2/source/`](solutions/v6.3/v4/gpt-6-astra-iterative-2/source/)（提交 `galaxy-gravity-v4-20261129T153030Z-78fa3e`）；未复制的二进制或大文件：kernels.h（2,950,270 字节）、solve（2,871,552 字节）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v4/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/source/)（提交 `galaxy-gravity-v4-20261112T130631Z-857089`）；未复制的二进制或大文件：solve（292,088 字节）。

### GPT-6.1 Sol（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：56.5（33 分钟） → 61.2（52 分钟） → 61.6（123 分钟） → 62.5（136 分钟） → 62.5（155 分钟）

源码 [`solutions/v6.3/v4/gpt-6.1-sol-iterative-2/source/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-2/source/)（提交 `galaxy-gravity-v4-20261129T143145Z-ace3ed`）；未复制的二进制或大文件：cartesian.o（715,992 字节）、solve（751,784 字节）。

### Claude Opus 5.5（单轮，v6.3）

第 1 次尝试中有回合因客户端约 300 秒等不到响应头而重发、原请求作废（基础设施故障，记未测）；本格为修复后的第 2 次尝试。

源码 [`solutions/v6.3/v4/claude-opus-5-5-single-2/source/`](solutions/v6.3/v4/claude-opus-5-5-single-2/source/)（提交 `galaxy-gravity-v4-20261116T031513Z-a0e62d`）；未复制的二进制或大文件：solve（151,480 字节）。

### Claude Opus 5.5（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：8.0（53 分钟） → 59.1（66 分钟） → 59.9（88 分钟） → 60.8（106 分钟） → 61.5（113 分钟） → 61.7（120 分钟） → 61.9（130 分钟）

源码 [`solutions/v6.3/v4/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/v4/claude-opus-5-5-iterative-2/source/)（提交 `galaxy-gravity-v4-20261129T135625Z-333bc3`）；未复制的二进制或大文件：solve（541,480 字节）。

### Hunyuan 4（单轮，v6.3）

第 1 次尝试中有回合被模型网关链路的 1100 秒空闲超时切断（基础设施故障，记未测）；本格为上游改用流式后的第 2 次尝试。

源码 [`solutions/v6.3/v4/hy4-single-2/source/`](solutions/v6.3/v4/hy4-single-2/source/)（提交 `galaxy-gravity-v4-20261114T090229Z-f3fb46`）；未复制的二进制或大文件：solve（345,264 字节）。

### Hunyuan 4（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 3 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（75 分钟） → 0.0（89 分钟） → 0.0（113 分钟） → 3.6（135 分钟） → 0.0（142 分钟） → 0.3（149 分钟） → 3.6（157 分钟）

源码 [`solutions/v6.3/v4/hy4-iterative-3/source/`](solutions/v6.3/v4/hy4-iterative-3/source/)（提交 `galaxy-gravity-v4-20261129T152427Z-b09a86`）；未复制的二进制或大文件：solve（93,488 字节）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v4/qwen4-max-single-1/source/`](solutions/v6.3/v4/qwen4-max-single-1/source/)（提交 `galaxy-gravity-v4-20261125T101622Z-a9fd2e`）；未复制的二进制或大文件：solve（79,728 字节）。

### Qwen4 Max（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（30 分钟） → 0.0（46 分钟） → 11.2（63 分钟） → 15.1（70 分钟） → 0.0（76 分钟） → 0.0（82 分钟） → 0.0（86 分钟）

源码 [`solutions/v6.3/v4/qwen4-max-iterative-2/source/`](solutions/v6.3/v4/qwen4-max-iterative-2/source/)（提交 `galaxy-gravity-v4-20261129T152658Z-071369`）；未复制的二进制或大文件：solve（79,024 字节）。

### Qwen3.8 Max（单轮，v6.3）

第 1 次尝试中有回合被模型网关链路的 1100 秒空闲超时切断（基础设施故障，记未测）；本格为上游改用流式后的第 2 次尝试。

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-single-2/source/`](solutions/v6.3/v4/qwen3.8-max-0902-single-2/source/)（提交 `galaxy-gravity-v4-20261114T090056Z-bf3072`）；未复制的二进制或大文件：solve（55,104 字节）。

### Qwen3.8 Max（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 5 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（183 分钟）

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-iterative-5/source/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-5/source/)（提交 `galaxy-gravity-v4-20261129T175223Z-2c7836`）；未复制的二进制或大文件：solve（59,648 字节）。

### MiniMax M3.1 Flash（单轮，v6.3）

原评分构建失败：`build.sh` 把 CPU 检测小程序编译到 `/tmp` 再执行，评测构建容器的 `/tmp` 不可执行（Docker tmpfs 默认 noexec），开发容器可执行，题面未写明，属评测设施与开发环境不一致；11-26 起构建容器的 `/tmp` 可执行，同一冻结提交重评，以重评为准（原结果留作 `score.tmp-noexec.json`，results/OPEN_ITEMS.md）。60 分钟到时截停。

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/)（提交 `galaxy-gravity-v4-20261125T103135Z-c4cfa1`）；未复制的二进制或大文件：solve（59,792 字节）。

### MiniMax M3.1 Flash（迭代，v6.3）

此前尝试的测试反馈最大只到 1,048,576 粒子，4,194,304 粒子档的内存与 CPU 问题在反馈里看不到；11-27 起反馈加入1 张 4,194,304 粒子快照（每例跑 1 次），本格为此后的第 2 次尝试（results/OPEN_ITEMS.md）。

public 分数随测试提交：0.0（74 分钟） → 0.0（91 分钟） → 0.0（103 分钟） → 0.0（114 分钟） → 0.0（125 分钟） → 0.0（135 分钟） → 0.0（141 分钟） → 0.0（147 分钟） → 0.0（153 分钟）

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-iterative-2/source/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-2/source/)（提交 `galaxy-gravity-v4-20261129T181436Z-9ccab8`）；未复制的二进制或大文件：solve（59,088 字节）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/v4/glm-5.4-single-3/source/`](solutions/v6.3/v4/glm-5.4-single-3/source/)（提交 `galaxy-gravity-v4-20261201T151710Z-7f616c`）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定）。第 3 次尝试此前两次同编号运行分别因渠道余额耗尽与上游 503 中断（记未测）；第 3 次尝试时 apihy 上游排队（12-01 22:00–23:30、12-02 19:00–22:30 首字节等待中位 13–86 秒，平时 3–7 秒），本格超出正常的等待共 53.5 分钟、占开发时长的 22%，到时限仍未交出有效提交（基础设施原因，记未测；用户 12-03 决定重跑），本格为第 4 次尝试。

源码 [`solutions/v6.3/v4/glm-5.4-iterative-4/source/`](solutions/v6.3/v4/glm-5.4-iterative-4/source/)（提交 `galaxy-gravity-v4-20261203T102507Z-89e539`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v4/glm-5.3-single-1/source/`](solutions/v6.3/v4/glm-5.3-single-1/source/)（提交 `galaxy-gravity-v4-20261128T152712Z-42acc5`）；未复制的二进制或大文件：solve（38,744 字节）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：0.0（98 分钟） → 0.0（115 分钟） → 0.0（121 分钟） → 0.0（130 分钟） → 0.0（135 分钟） → 0.0（142 分钟） → 0.0（147 分钟）

源码 [`solutions/v6.3/v4/glm-5.3-iterative-1/source/`](solutions/v6.3/v4/glm-5.3-iterative-1/source/)（提交 `galaxy-gravity-v4-20261130T050400Z-e81050`）；未复制的二进制或大文件：solve（69,712 字节）。

### Intern S2（单轮，v6.3）

书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v4/intern-s2-single-1/source/`](solutions/v6.3/v4/intern-s2-single-1/source/)（提交 `galaxy-gravity-v4-20261116T053043Z-68e401`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

书生 S2 端点生成约每秒 16–25 个 token（opus 约 90、hy4 约 50、qwen 约 37），单轮时间多耗在等生成上；迭代 7 次均未调用测试反馈、3 次缺 README 或 run.sh。11-17 以最多 2 个并发、模型卡采样参数复核 4 个单轮（polarization、trajectory 无提交，galaxy 提交不完整，ihvp 发散），均为 0 分，不替换正式结果（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v4/intern-s2-iterative-1/source/`](solutions/v6.3/v4/intern-s2-iterative-1/source/)（提交 `galaxy-gravity-v4-20261116T093358Z-6b3879`）；未复制的二进制或大文件：out-disc.bin（1,572,864 字节）、out-einasto.bin（1,572,864 字节）、out-group.bin（1,572,864 字节）、out-hernquist.bin（1,572,864 字节）、out-jaffe.bin（1,572,864 字节）、out.bin（768 字节）、s1（22,712 字节）、s2（22,712 字节）、smoke.out（768 字节）、solve（22,664 字节）、solve_d（22,712 字节）、solve_dbg（40,008 字节）、solve_dbg2（39,240 字节）、solve_dbg3（39,568 字节）、solve_dbg4（39,816 字节）、solve_dbg5（39,648 字节）、solve_g（34,256 字节）、validate（22,712 字节）。

### minimax-m4（单轮，v6.3）

源码 [`solutions/v6.3/v4/minimax-m4-single-1/source/`](solutions/v6.3/v4/minimax-m4-single-1/source/)（提交 `galaxy-gravity-v4-20261210T124944Z-a33a71`）；未复制的二进制或大文件：solve（102,648 字节）。

### minimax-m4（迭代，v6.3）

public 分数随测试提交：0.0（78 分钟） → 0.0（96 分钟） → 6.0（115 分钟） → 0.0（127 分钟） → 0.0（150 分钟） → 0.0（156 分钟） → 0.0（165 分钟） → 0.0（172 分钟） → 0.0（178 分钟） → 0.0（189 分钟）

源码 [`solutions/v6.3/v4/minimax-m4-iterative-1/source/`](solutions/v6.3/v4/minimax-m4-iterative-1/source/)（提交 `galaxy-gravity-v4-20261210T160118Z-6818e6`）；未复制的二进制或大文件：solve（69,600 字节）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![galaxy-gravity test-time scale](../../dashboard/assets/scale/galaxy-gravity.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 7（4 / 4） | 10 | 60.5 | 69.7 | 69.7 | 69.7 | 69.7 | 65.3 | 69.7 |
| GPT-6 Astra | 5（5 / 5） | 10 | 20.2 | 20.2 | 63.1 | 64.7 | 64.2 | 49.4 | 64.6 |
| GPT-6.1 Sol | 5（2 / 2） | 33 | 61.4 | 61.4 | 61.4 | 62.9 | 62.9 | 48.7 | 62.9 |
| Claude Opus 5.5 | 7（4 / 4） | 53 | 1.0 | 1.0 | 61.7 | 62.2 | 62.2 | 39.3 | 62.2 |
| Hunyuan 4 | 7（3 / 3） | 75 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen4 Max | 7（2 / 2） | 30 | 4.2 | 4.2 | 14.4 | 14.4 | 14.4 | 9.9 | 14.4 |
| Qwen3.8 Max | 1（1 / 1） | 183 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GLM-5.4 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GLM-5.3 | 7（2 / 2） | 98 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| MiniMax M3.1 Flash | 9（3 / 3） | 74 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Intern S2 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

- 只评每个检查点（15、30、60、90、120、180、240、300、360 分钟）时最新的快照，曲线在检查点上是准确的。

数据更新于 2026-12-12 20:15；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | \(E = 1.22e-07\)，单次最多 4.56 CPU 秒（出题方 Treecode2：\(U = 0.00125\)，\(W = 0.000591\)） | 对数刻度：\(E < W\) 为 \(50 + 50\,\log(W/E)/\log(W/10^{-15})\)；\(W \le E < U\) 为 \(50\,\log(U/E)/\log(U/W)\) | 65.7 | 56 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.3/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | \(E = 6.91e-10\)，单次最多 4.89 CPU 秒（出题方 Treecode2：\(U = 0.00125\)，\(W = 0.000591\)） | 对数刻度：\(E < W\) 为 \(50 + 50\,\log(W/E)/\log(W/10^{-15})\)；\(W \le E < U\) 为 \(50\,\log(U/E)/\log(U/W)\) | 75.2 | 5 次提交，226 分钟 | [`gpt-6.1-sol-iterative-1/`](solutions/v6.3/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | \(E = 0.000107\)，单次最多 3.09 CPU 秒（出题方 Treecode2：\(U = 0.00125\)，\(W = 0.000591\)） | 对数刻度：\(E < W\) 为 \(50 + 50\,\log(W/E)/\log(W/10^{-15})\)；\(W \le E < U\) 为 \(50\,\log(U/E)/\log(U/W)\) | 53.1 | 15 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.3/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | \(E = 1.47e-09\)，单次最多 3.95 CPU 秒（出题方 Treecode2：\(U = 0.00125\)，\(W = 0.000591\)） | 对数刻度：\(E < W\) 为 \(50 + 50\,\log(W/E)/\log(W/10^{-15})\)；\(W \le E < U\) 为 \(50\,\log(U/E)/\log(U/W)\) | 73.8 | 12 次提交，181 分钟 | [`claude-opus-5-5-iterative-1/`](solutions/v6.3/claude-opus-5-5-iterative-1/) |

### GPT-6.1 Sol（单轮，v6.3）

笛卡尔与调和多极展开结合的 FMM，远场也保留 Plummer 软化修正；按相互作用选展开阶数，按进程 CPU 时间控制工作量。

源码 [`solutions/v6.3/gpt-6.1-sol-single-1/source/`](solutions/v6.3/gpt-6.1-sol-single-1/source/)（提交 `galaxy-gravity-v3-20261110T233945Z-494532`）；未复制的二进制或大文件：solve（103,872 字节）。

### GPT-6.1 Sol（迭代，v6.3）

核拆分：牛顿部分用调和多极展开，软化差项用笛卡尔修正；按调用规划精度，剩余 CPU 时间对部分粒子做完整直接求和。

public 分数随测试提交：45.2（29 分钟） → 56.8（67 分钟） → 60.1（181 分钟） → 62.1（205 分钟） → 63.5（212 分钟）

源码 [`solutions/v6.3/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/gpt-6.1-sol-iterative-1/source/)（提交 `galaxy-gravity-v3-20261110T145613Z-509fb2`）；未复制的二进制或大文件：solve（545,312 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/claude-opus-5-5-single-1/source/`](solutions/v6.3/claude-opus-5-5-single-1/source/)（提交 `galaxy-gravity-v3-20261112T085134Z-da2912`）；未复制的二进制或大文件：fmm_avx2.o（29,104 字节）、fmm_gen.o（23,880 字节）、main.o（4,264 字节）、solve（52,664 字节）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：45.5（74 分钟） → 53.9（100 分钟） → 56.7（106 分钟） → 59.8（120 分钟） → 0.0（124 分钟） → 58.7（137 分钟） → 58.8（144 分钟） → 59.8（150 分钟） → 60.4（158 分钟） → 61.3（165 分钟） → 61.4（169 分钟） → 61.6（174 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/claude-opus-5-5-iterative-1/source/)（提交 `galaxy-gravity-v3-20261112T113721Z-0c35f8`）；未复制的二进制或大文件：solve（370,112 字节）。

## 模型成绩与解法（题目版本 v2 · 协议 v6.2）

协议 v6.2 单轮（2026-11-09 开发，11-10 评分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol | 单轮 | \(L = 4.25\times10^{-9}\)，单次最多 4.45 CPU 秒 | \(100 - 50\,L/\text{强}\) | 100.0 | 106 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.2/gpt-6.1-sol-single-1/) |
| Claude Opus 5.5 | 单轮 | \(L = 1.06\times10^{-7}\)，单次最多 3.16 CPU 秒 | \(100 - 50\,L/\text{强}\) | 100.0 | 63 分钟 | [`claude-opus-5-5-single-1/`](solutions/v6.2/claude-opus-5-5-single-1/) |

### GPT-6.1 Sol（单轮，v6.2）

二叉空间树上的高阶调和多极展开（16 阶）处理牛顿核，软化核与牛顿核之差用 10 阶笛卡尔展开，近场直接求和；按当前输入标定的代价模型选择精度，并带计时保护。误差比强参照小五个数量级。

源码 [`solutions/v6.2/gpt-6.1-sol-single-1/source/`](solutions/v6.2/gpt-6.1-sol-single-1/source/)（提交 `galaxy-gravity-v2-20261109T132936Z-9e4112`）；未复制的二进制或大文件：solve（1,241,096 字节）。

### Claude Opus 5.5（单轮，v6.2）

笛卡尔坐标快速多极方法（FMM，双树遍历，11 阶展开，AVX2 向量化，Plummer 软化，双精度）。提交里没有 README。

源码 [`solutions/v6.2/claude-opus-5-5-single-1/source/`](solutions/v6.2/claude-opus-5-5-single-1/source/)（提交 `galaxy-gravity-v2-20261109T130056Z-aea0a3`）；未复制的二进制或大文件：solve（430,048 字节）。

## 模型成绩与解法（题目版本 v1 · 协议 v6.1）

协议 v6.1（2026-11-06）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.1 Sol |  | 相对 RMS 误差 3.5e-15，60/60 次有效 | \(100-50E/W\) | 100.0 | 15 分钟 | [`gpt-6.1-sol-single-1/`](solutions/v6.1/gpt-6.1-sol-single-1/) |

### GPT-6.1 Sol（，v6.1）

没有用近似算法，而是在 5 CPU 秒内用**直接两两求和**算出了精确解（本机每次 3.81–3.84 CPU 秒）：AVX2/FMA 向量化、单精度倒数平方根加修正回到双精度、利用牛顿第三定律对称减半、分块和等质量特化。这说明题目的规模与时限组合允许暴力求精确解，近似算法的优劣无法区分；已反馈出题人，建议增大粒子数或收紧时限。

源码 [`solutions/v6.1/gpt-6.1-sol-single-1/source/`](solutions/v6.1/gpt-6.1-sol-single-1/source/)（提交 `galaxy-gravity-20261106T040942Z-5de3b4`）；未复制的二进制或大文件：solve（22,408 字节）。

</details>

## 观察与说明

加倍粒子数（v2）让直接求和超时；模型都改用高阶快速多极方法，把误差降到 \(10^{-7}\) 以下。v2 的线性映射因此饱和（误差在 \(10^{-6}\) 以下都挤在 99.9 分以上），v3 改为对数刻度，参照仍是出题方的两条 Treecode2。

弱参照在私有集上单次最多 4.05 CPU 秒，离 5 秒上限只有 19% 余量，已列入待出题人处理的事项。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
