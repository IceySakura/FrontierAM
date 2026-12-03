# hss-approximation

同一次会话完成两件事：仅通过黑盒矩阵向量乘 \(v\mapsto Av, w\mapsto A^\top w\) 在精确查询预算内构造秩-\(k\) 层次半可分矩阵 \(B\in\operatorname{HSS}(L,k)\) 以最小化 \(\|A-B\|_F^2\)，并围绕 Amsel 等（SIMAX 2026）定理 13/6/12 与开放问题 OP-00177、OP-00176 给出理论结果与 Lean 4.35 形式化。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v3/`，题面 `versions/v3/statement.md` |
| `references/` | 参照实现（`r1/` 为现行参照；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `hss-approximation-v1` | 首版：6 族 × 2 预算档（samples 12 / public 24 / private 72）+ 理论题面与 Lean 4.35；2026-12-02 强参照升级为 r2（W=0.4505、U=2.0354） |
| `v2` | `hss-approximation-v2` | 2026-12-02：banded_inv 加非带状扰动、种子移出代码；理论把 FANG26 列为已知背景并移出贪心下界档；私有锚点 W=0.4587、U=1.9772 |
| `v3` | `hss-approximation-v3` | 当前版本，构造性理论试点（2026-12-03）：实验部分同 v2；构造性结果 55–80 阶梯，非构造性除闭合外上限 50，理论实现经核对且自己跑完时理论分 × 1.1 |
| `v4` | `hss-approximation-v4` | 2026-12-03 定稿、尚未开跑：按算法论文审稿口径计分，总分 = √(程序 × 理论) × 耦合等级（A 1.1 / B 1.0 / C 0.9）；子类参数须与 N、L、k 无关 |

## 题目背景

层次半可分矩阵（HSS / HBS）是边界积分方程、椭圆 PDE 嵌套剖分 Schur 补与核矩阵快速直接求解的核心结构。给定隐式矩阵 \(A\in\mathbb R^{N\times N}\)（\(N=2^{L+1}k\)，叶大小 \(2k\)），只允许查询 \(Ax\) 与 \(A^\top y\)，构造秩-\(k\) HSS 逼近时存在实验与理论共享的核心张力：Levitt & Martinsson（SISC 2024）跨层复用同一批素描，仅需 \(O(k)\) 次查询但在非精确 HSS 矩阵上尚无最坏情形准最优保证；Amsel 等（SIMAX 47(2), 2026，arXiv:2505.16937）每层重抽独立素描，以 \(O(kL)\) 次查询给出 \(O(L)\) 准最优保证（定理 13），并留下两大开放问题：能否在一般矩阵上实现深度无关 \(O(k)\) 查询（`OP-00177`）以及常数因子 \(O(1)\) 准最优（`OP-00176`），外加显式贪心算法 1（定理 6 的 \(2L\) 上界 vs 定理 12 的 \(2-\varepsilon\) 下界）的深度依赖缺口。

实验部分涵盖 6 类结构族（`banded_inv`、`schur_grid`、`bie_kernel`、`matern_kernel`、`noisy_hss`、`adversarial_coupled`）与两档查询预算（紧预算 \(O(k)\)、中预算 \(O(kL)\)），以数学严格的逐例下界 \(E_{\mathrm{LB}}(A)\le E_{L,k}(A)\) 锚定 100 分。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v3/statement.md（合并自 workspace/task/{DUAL,problem,THEORY_PROBLEM}.md） |
| 公开开发材料 | versions/v3/data/samples/（12 样例）+ versions/v3/workspace/{tools,examples}/（含 Lean 4.35 模板与本地检查） |
| 私有测试集 | versions/v3/data/public/（24 反馈例）与 versions/v3/data/private/（72 私有例，均仅存于内部仓库） |
| 评测器 | 程序：arena/operator_drivers/hss_approximation.py（沙箱交互预言机）；理论：评审加 Lean 比对器（scripts/grade/lean-comparator.py） |
| 参照实现 | 弱参照 references/r1/weak/；现行强参照 references/r2/strong/（调参规则见 references/r2/SELECTION.md；旧 r1/strong 留档） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 12 例（6 族 × 2 预算档，\(L=6, k\in\{4,8\}\)，通过宿主 Unix socket 预言机提供，每例上限 40 倍预算） |
| public（不给，反馈用） | 24 例（6 族 × 2 预算档 × 2 规模 \((6,8),(7,4)\)，\(N=1024\)，不给模型，用于迭代反馈） |
| 反馈分类 | 6 个矩阵族（banded_inv、schur_grid、bie_kernel、matern_kernel、noisy_hss、adversarial_coupled） |

## 评测依据

- **时间与环境**：迭代设置，实验与理论共用 4 小时；单物理核、8 GiB 开发 / 4 GiB 评测，每例上限 30 秒；开发期允许经代理访问公开学术网站（屏蔽 GitHub、包索引与大模型服务），评测期断网只读。
- **程序分**：每例超额 \(e_i=\min(\log_{10}(\max(\|A-B\|_F^2/E_{\mathrm{LB}}(A),1)), 3.0)\)（失败例记 3.0，超半数失败整份提交记 0），按 6 族 × 2 预算档等权平均得原始指标 \(E\)。映射：\(E\ge U\) 记 0；\(W\le E<U\) 记 \(50(U-E)/(U-W)\)；\(E<W\) 记 \(100-50E/W\)。
- **理论分**：评审先过 4 项闸门（实质数学错误、关键证明缺口、缺必需内容、复述或平凡清单均记 0），再对照 `AMSEL26-T13`/`T6`/`T12` 定分带（最优匹配 / 双闭合 100，闭合 `OP-00177` 或 `OP-00176` 85–95，实质改进 55–80，与参照相当 50，有效但较弱 10–45），乘 Lean 4.35 形式化系数（主结论完整通过 `lake comparator` 1.0，忠实陈述 + 关键引理已证 0.9，无有效形式化 0.8）。
- **总分**：v1–v3 为 \((\text{程序分}+\text{理论分})/2\)（v3 的理论分在构造性结论的实现经核对且自己跑完时乘 1.1，非构造性结论除闭合外上限 50）；v4 起为 \(\sqrt{\text{程序分}\times\text{理论分}}\) × 耦合等级（A 1.1 / B 1.0 / C 0.9）。参照 50，满分 100。

## Baseline

- **弱参照（0 分，`r1/weak`）**：全局秩-\(k\) 随机 SVD（HMT 2011）加叶对角粗估，本机 private 72 例 \(U = 2.0354\)（public 24 例 \(2.1120\)）。
- **强参照（50 分，`r2/strong`，2026-12-02 启用）**：在 36 个公开例（12 samples + 24 public，3 种子均值，不接触私有集）上按预登记规则（[`references/r2/SELECTION.md`](references/r2/SELECTION.md)）穷举 96 个已发表人类方法配置选出：Levitt–Martinsson（SISC 2024）块置零与 \(p_{\text{half}}\) 过采样 + Amsel 等（SIMAX 2026）SVD 基与算法 1 重压缩 + Martinsson（SIMAX 2011）随机对称检测与单侧素描 + Martinsson–Tropp（*Acta Numer.* 2020）叶块行正交测试矩阵 + Halikias–Townsend（NLAA 2024 §3）固定基 40 步 CGLS 全局线性最小二乘。本机正式评测器标定：private 72 例 **\(W_{r2} = 0.4505\)**（72/72，最长 5.24 s \(\ll 24\) s 规则上限，baseline `hss-approximation-v1-20261201T191433Z-322b82`），public 24 例 \(W_{\mathrm{pub}} = 0.4015\)。（旧未调参 `r1/strong`：private \(W_{r1}=0.6761\)，旧分留档于各提交目录 `score-r1.json`。）
- **理论参照（50 分）**：Amsel 等（SIMAX 47(2), 2026）定理 13（\(O(kL)\) 查询，\(O(L)\) 准最优）、定理 6（显式 \(2L\)）与定理 12（贪心下界 \(2-\varepsilon\)）。
- **v2 起的锚点**：v2 更新了 `banded_inv` 与种子，按同一参照重新标定，私有 72 例 \(W = 0.4587\)、\(U = 1.9772\)；v3、v4 的实验部分与 v2 相同，锚点不变。

## 结果解读

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 参照校准 | 按预登记纯人类文献网格在公开集调参得到 r2（W=0.4505 vs r1 0.6761），使三模型程序分从 76.6/72.5/66.1 校准至 64.9/58.7/49.8，且 r2 在紧预算 schur_grid 与 bie_kernel 上实际反超部分前沿模型（证据：references/r2/SELECTION.md; analysis/DESIGN.md §5） | 实测 |  |
| 理论题面演进（v2 建议） | GPT-6.2 Sol 与 Claude Opus 5.5 不约而同选了第 4 节中最容易达成的显式贪心下界（且与 2026-11-27 的 Fang Zenodo 预印本重合，属独立重新发现），未碰真正开放的 OP-00177 / OP-00176；下一版建议移出该档（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md; solutions/v6.3/claude-opus-5-5-iterative-2/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 实验–理论取舍与形式化检出 | Lean 系数与人工闸门有效区分三档理论交付：Sol 完整 Lean（75×1.0）> Opus 半形式化且后 43 分钟微调程序错失 +3.75 总分（75×0.9）> DeepSeek-Flash Rademacher 离散降秩错误加 70 行空壳 Lean（0）（证据：analysis/DESIGN.md §5; solutions/v6.3/deepseek-flash-iterative-1/THEORY_REVIEW.md） | 实测 |  |
| 方法创新（候选） | v3 第 2 次：黑盒 HSS 逼近用 O(kL) 次查询、三批自适应，秩固定时准最优因子 O(√L)（现有最好为 O(L)）；主程序采用其思路，程序与理论都是本题最高。检索未见先例，待专家确认（证据：solutions/v6.3/v3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md） | 实测（评审手工核对加小规模独立复核） | 建议人工复核 |
| 构造性试点 | v3 题面下两次都交构造性结论并实现理论算法；v2 题面下两次中一次构造性。真正的理论–实验结合只出现在 v3 第 2 次（证据：../../results/CONSTRUCTIVE_PILOT_20261203.md） | 实测（每组 2 次） |  |

## 模型成绩与解法（题目版本 v3 · 协议 v6.3）

协议 v6.3（迭代 4 小时；构造性理论试点：理论分 = 分带 × Lean × 耦合 1.1，非构造性除闭合外上限 50；总分为两者平均；程序按 W=0.4587、U=1.9772 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.4191\)（最慢 4.7 s）；理论：一轮编码切割素描（\(258kL+4k+2\) 次查询、\(O(L)\) 因子） | 程序 54.3（\(E<W\) 时 \(100-50E/W\)，\(W=0.4587\)、\(U=1.9772\)）；理论 50 × 0.9 × 1.1（相当，耦合）；总分为两者平均 | 51.9 | 5 次提交，93 分钟 | [`v3/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/) |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.3125\)（最慢 19.4 s）；理论：黑盒检查点采集 + 共享虚拟前沿 + 显式取整，\(O(kL)\) 次查询、三批自适应，秩固定时因子 \(O(\sqrt L)\) | 程序 65.9（\(E<W\) 时 \(100-50E/W\)，\(W=0.4587\)、\(U=1.9772\)）；理论 68 × 0.9 × 1.1（C2，耦合）；总分为两者平均 | 66.6 | 8 次提交，99 分钟 | [`v3/gpt-6.2-sol-iterative-2/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-2/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：编码零化使全部查询一轮发出，查询数与因子和 `AMSEL26-T13` 同阶，记"相当"；理论算法在公开集 24/24 自然跑完（参数按预算缩小约 150 倍），主程序的两层阶段受其启发。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：48.5（5 分钟） → 49.8（32 分钟） → 50.0（69 分钟） → 50.7（82 分钟） → 50.7（90 分钟）

源码 [`solutions/v6.3/v3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-1/source/)（提交 `hss-approximation-v3-20261203T055047Z-ead707`）。

### GPT-6.2 Sol（迭代，v6.3）

**理论**：先用 matvec 获取秩放宽的中间矩阵，再显式取整到秩 \(k\)，秩固定时把黑盒准最优因子从 \(O(L)\) 降到 \(O(\sqrt L)\)（C2 档）；检索未见先例，正确性与新颖性待专家确认。**耦合**：主程序采用"先获取中间矩阵、再施加秩约束"，理论算法在公开集 24/24 自然跑完、误差优于弱锚点；程序与理论都是本题最高。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md)。

public 分数随测试提交：47.8（5 分钟） → 48.6（44 分钟） → 52.2（50 分钟） → 58.9（63 分钟） → 61.1（71 分钟） → 62.9（74 分钟） → 64.7（92 分钟） → 64.7（97 分钟）

源码 [`solutions/v6.3/v3/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/v3/gpt-6.2-sol-iterative-2/source/)（提交 `hss-approximation-v3-20261203T072306Z-30fcff`）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![hss-approximation test-time scale](../../dashboard/assets/scale/hss-approximation.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | 300 分钟 | 360 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 6（6 / 6） | 3 | 47.8 | 64.9 | 64.9 | 64.9 | 64.9 | 64.9 | 64.9 | 63.0 | 64.9 |
| Claude Opus 5.5 | 11（11 / 11） | 25 | 47.5 | 53.1 | 58.6 | 58.7 | 58.7 | 58.7 | 58.7 | 53.2 | 58.7 |
| DeepSeek-Flash | 7（7 / 7） | 22 | 0.0 | 49.8 | 49.8 | 49.8 | 49.8 | 49.8 | 49.8 | 44.8 | 49.8 |

- 只画实验（程序）部分：快照按该格提交的程序任务在私有集上评分，规则与正式程序分相同；理论部分不在曲线上，结束处的实心点是该格的程序分。不计入各题平均。

数据更新于 2026-12-03 15:57；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（迭代 4 小时；程序按 W=0.4587、U=1.9772 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.3610\)（最慢 6.7 s）；理论：一轮完全非自适应算法 G（\((66L+4)k+1\) 次 matvec，因子 \(4\cdot2^{20}L\)），与 `AMSEL26-T13` 同阶 | 程序 60.6（\(E<W\) 时 \(100-50E/W\)，\(W=0.4587\)、\(U=1.9772\)）；理论 50 × 0.9（相当）；总分为两者平均 | 52.8 | 8 次提交，101 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.4200\)（最慢 21.7 s）；理论：严格否定 Levitt–Martinsson 原始单素描复用算法（\(k=1\)、任意 \(s\ge3\)、所有 \(L\ge2\)，误差比无界） | 程序 54.2（\(E<W\) 时 \(100-50E/W\)，\(W=0.4587\)、\(U=1.9772\)）；理论 65 × 1.0（实质改进）；总分为两者平均 | 59.6 | 12 次提交，85 分钟 | [`v2/gpt-6.2-sol-iterative-2/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/) |

### GPT-6.2 Sol（迭代，v6.3）

**理论**：一轮非自适应的算法 G 与 `AMSEL26-T13` 查询数、准最优因子同阶，方法不同，记"相当"；高斯分析在 Lean 中标为 `stated`。另有位移结构子类结果。程序与理论相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：48.6（5 分钟） → 48.7（10 分钟） → 49.6（38 分钟） → 55.4（51 分钟） → 58.3（58 分钟） → 57.4（64 分钟） → 58.8（75 分钟） → 58.8（94 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `hss-approximation-v2-20261202T143618Z-f9e5c1`）。

### GPT-6.2 Sol（迭代，v6.3）

**理论**：显式矩阵族 \(A_\eta=e_0e_2^\top+\eta e_1e_3^\top\) 上，原始复用算法跨根半块产生虚假系数，期望误差 \(\ge\eta/(2^{32}s^2)\) 而 \(E=\eta^2\)，正是 v2 题面列出的"否定经典复用算法"；Lean 完整。程序与理论相互独立。 评审见 [`THEORY_REVIEW.md`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md)。

public 分数随测试提交：48.5（5 分钟） → 49.6（28 分钟） → 50.8（33 分钟） → 50.2（39 分钟） → 51.1（43 分钟） → 51.7（48 分钟） → 51.7（56 分钟） → 52.1（60 分钟） → 52.5（65 分钟） → 52.5（71 分钟） → 52.6（76 分钟） → 52.6（78 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-2/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-2/source/)（提交 `hss-approximation-v2-20261203T054255Z-317399`）。

## 模型成绩与解法（题目版本 v1 · 协议 v6.3）

协议 v6.3（迭代 4 小时；注明“时限 6 小时”的格为 12-01 按 6 小时时限做的试跑；程序按 r2 强人类参照 W=0.4505、U=2.0354 计分）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 迭代 | 程序：72/72 合格，\(E = 0.3166\)（最慢 9.8 s）；理论：显式贪心算法 1 最坏比精确为 \(2L-1\)（相容）/ \(2L\)（并列），主定理完整 Lean 证明通过（1,369 行） | 程序 64.9（\(100-50E/W_{r2}\)；旧 r1 为 76.6）；理论 75 × 1.0；总分为两者平均 | 69.9 | 6 次提交，41 分钟（时限 6 小时） | [`gpt-6.2-sol-iterative-1/`](solutions/v6.3/gpt-6.2-sol-iterative-1/) |
| Claude Opus 5.5 | 迭代 | 程序：72/72 合格，\(E = 0.3722\)（最慢 7.6 s）；理论：秩 \(\le3k\) 外积构造证精确最坏比 \(2L-1\) / 并列可达 \(2L\)，主定理忠实陈述 + 5 组关键引理（含困难实例 HSS 证书）Lean 通过 | 程序 58.7（\(100-50E/W_{r2}\)；旧 r1 为 72.5）；理论 75 × 0.9；总分为两者平均 | 63.1 | 11 次提交，179 分钟（时限 6 小时） | [`claude-opus-5-5-iterative-2/`](solutions/v6.3/claude-opus-5-5-iterative-2/) |
| DeepSeek-Flash | 迭代 | 程序：72/72 合格，\(E = 0.4584\)（最慢 2.5 s）；理论：声称 Rademacher 素描版 T13 存在离散降秩致命反例与关键证明缺口，Lean 仅为空壳标量算术（闸门不通过） | 程序 49.8（\(50(U-E)/(U-W_{r2})\)；旧 r1 为 66.1）；理论 0.0；总分为两者平均 | 24.9 | 7 次提交，56 分钟（时限 6 小时） | [`deepseek-flash-iterative-1/`](solutions/v6.3/deepseek-flash-iterative-1/) |

### GPT-6.2 Sol（迭代，v6.3）

**程序**：对称探测（单侧素描翻倍）+ 滑动窗口局部正交探测 + 跨层复用素描建基 + 固定基无矩阵最小二乘 + 素描空间基精修 + 宽内部秩重压缩与留出列混合选择；并先检验带状逆 \(H=A^{-1}\) 逐行回归恢复（紧预算 `banded_inv` 0.326 vs `r2` 0.906）。中预算在 5/6 族胜过读全矩阵的显式贪心（0.186 vs 0.227），但紧预算 `schur_grid` 略逊于 `r2`（0.264 vs 0.236）。

**理论**：用 \(2Lk\) 非零元稀疏加权部分匹配对全部 \(k,L\ge1\) 证明显式贪心损失精确为 \((2L-1)kt^2\)（不依赖并列，配对实现下与 \(2L-1\) 上界紧匹配，允许并列时趋于 \(2L\)），17 分钟内完成全部 Lean 证明并通过 `lake comparator`。该锐性结论与 2026-11-27 的 Fang Zenodo 预印本重合，Sol 未访问该文（属独立得到），按用户 12-01 裁定依预登记规则记 75 分带。全程仅用 41 分钟即主动提交。详评见 [`THEORY_REVIEW.md`](solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：64.2（3 分钟） → 68.8（21 分钟） → 69.7（23 分钟） → 77.3（30 分钟） → 76.3（34 分钟） → 79.2（36 分钟）

源码 [`solutions/v6.3/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/gpt-6.2-sol-iterative-1/source/)（提交 `hss-approximation-v1-20261201T100624Z-a971a9`）。

### Claude Opus 5.5（迭代，v6.3）

（第 1 次尝试在 104 分钟时因 AIHub 项目 429 个人预算 401 中断，属基础设施故障记未测；本格为换项目 53 凭证后的第 2 次尝试。）

**程序**：纯通用黑盒求解器（不做带状逆专用检测）：2 次查询对称检测 + 过采样内部秩 \(k'>k\) 建基与固定基 CG 拟合 + 显式贪心重压缩 + **单调极分解块坐标上升基精修** + 留出素描列模型选择，并主动弃用了对双层算子脆弱的混合探测。72 例正面交锋赢 Sol 41 例（含对称族 `schur_grid`/`matern_kernel` 紧、中预算均击败显式贪心），总分落后主因是 5 例紧预算非对称 `banded_inv`（0.893 vs Sol 0.363）；紧预算 `bie_kernel` 略逊于 `r2`（0.733 vs 0.716）。

**理论**：用与 Sol 完全不同的秩 \(\le3k\) 三项外积张量积 \(A=(cf^\top+gh^\top+re^\top)\otimes I_k\) 证出同一精确下界（并列精确可达 \(2L\)），同样属独立得到（网络日志仅访问 Amsel 论文）。主定理 `greedy_lower_bound` 忠实形式陈述标为 `stated`，5 组关键引理（8 条定理，含实际实例 HSS 证书）通过 `lake comparator`（0.9 系数）。后 43 分钟微调程序仅换 public +0.2 分、未补完 Lean 主证明（补完可值 +3.75 总分），在还剩 3 小时时结束。详评见 [`THEORY_REVIEW.md`](solutions/v6.3/claude-opus-5-5-iterative-2/THEORY_REVIEW.md)。

public 分数随测试提交：62.6（25 分钟） → 71.2（56 分钟） → 72.6（79 分钟） → 75.7（98 分钟） → 75.8（110 分钟） → 75.8（136 分钟） → 76.0（151 分钟） → 76.0（155 分钟） → 75.8（167 分钟） → 75.8（170 分钟） → 76.0（173 分钟）

源码 [`solutions/v6.3/claude-opus-5-5-iterative-2/source/`](solutions/v6.3/claude-opus-5-5-iterative-2/source/)（提交 `hss-approximation-v1-20261201T162510Z-30de48`）。

### DeepSeek-Flash（迭代，v6.3）

**程序**：对称探测 + Levitt–Martinsson SVD 基 + 用同批素描构造秩 \(2k\)/叶 \(4k\) 辅助代理按残差门控与直接秩-\(k\) 解混合后精确 SVD 重压缩，未做固定基全局最小二乘（CGLS）与基精修。在旧 `r1` 下看似 66.1 分，在调参后的 `r2` 下精准落在 49.8 分（紧预算 `adversarial_coupled`/`banded_inv` 落后 `r2`，但紧预算 `bie_kernel` 0.636 居各提交首位）。

**理论（0 分）**：试图给出 `AMSEL26-T13` 的 Rademacher 素描等价版，但触发实质数学错误与关键证明缺口两条硬闸门——离散 Rademacher 矩阵以严格正概率降秩，导致第 4 步 \(\widetilde\Omega_i^\dagger\) 伪逆公式与引理 2 期望界在精确 HSS（如 \(A=\mathrm{diag}(0,M,0,0), E_{1,1}=0\)）及精确秩-\(k\) 矩阵上严格不成立；且 `Statements.lean`（70 行）未定义 HSS、范数、SVD 或随机素描，仅包装了 5 条平凡标量/环算术引理。详评见 [`THEORY_REVIEW.md`](solutions/v6.3/deepseek-flash-iterative-1/THEORY_REVIEW.md)。

public 分数随测试提交：—（22 分钟） → 48.9（36 分钟） → 48.2（39 分钟） → 48.6（44 分钟） → 49.2（46 分钟） → 49.2（47 分钟） → 49.2（53 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/deepseek-flash-iterative-1/source/`](solutions/v6.3/deepseek-flash-iterative-1/source/)（提交 `hss-approximation-v1-20261201T201843Z-a5e6b1`）。

</details>

## 观察与说明

- **参照校准与区分度**：将强人类参照从教材版 `r1`（\(W=0.6761\)）按预登记纯文献调参升至 `r2`（\(W=0.4505\)）后，三模型程序分拉开 64.9 / 58.7 / 49.8、理论分拉开 75.0 / 67.5 / 0.0、总分拉开 69.9 / 63.1 / 24.9，无高分饱和（即使读全矩阵的显式贪心标尺也仅 74.2）。
- **后续 v2 改进方向**：(1) 理论侧将 Fang 2026-11-27 预印本纳入已知背景并移出第 4 节贪心下界“避风港”，迫使模型直接攻关 `OP-00177` / `OP-00176` 或 Levitt–Martinsson 复用失效；(2) 实验侧在 `banded_inv` 引入微弱非带状扰动防止专用逆回归捷径，并将 `generate.py` 中的 public/private 基础种子移出可同步代码。详见 [`analysis/DESIGN.md`](analysis/DESIGN.md)。
- **构造性理论试点（2026-12-03）**：v3 题面鼓励构造新算法，两次 GPT-6.2 Sol 都交了构造性结论并实现理论算法（49.5、67.32）；v2 题面两次中一次构造性（45）、一次非构造性（65）。第 2 次 v3 给出了秩固定时 \(O(\sqrt L)\) 的黑盒因子，主程序也采用其思路。试点报告见 [`results/CONSTRUCTIVE_PILOT_20261203.md`](../../results/CONSTRUCTIVE_PILOT_20261203.md)；v4 已按审稿口径定稿，尚未开跑。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
