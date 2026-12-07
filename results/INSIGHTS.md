# 结果解读：已有成绩说明了什么（2026-11-11，每轮评分后更新）

每道题根据已有成绩回答：参照是否偏弱、题目或数据是否有缺陷、评分映射是否合适、模型是否确实解决不了，以及模型超过参照时靠的是工程调参还是方法创新。以协议 v6.3 为主，参考旧版本成绩（按题目版本标注可比性）。各题 README 的“结果解读”一节是同一份内容。

## 类别与标注

| 类别 | 判断依据 |
| --- | --- |
| 参照偏弱 | 模型或已知人类方法大幅超过参照，超出部分来自现成方法或工程 |
| 题目或数据缺陷 | 存在不符合题意的捷径（泄露、可识别的生成结构）、数据太少，或样例与正式集分布不符 |
| 评分映射问题 | 饱和（多个解挤在高分段）、断崖（明显进步仍是 0 分），或刻度不适合指标量级 |
| 题面或接口问题 | 题面与实际评测不一致，或模型多次误解同一要求 |
| 模型未能解决 | 远低于参照，反馈中看不到接近的趋势 |
| 工程或调参超过参照 | 超出部分来自已知方法的组合、实现质量或针对指标的调参 |
| 方法创新（候选） | 找不到人类先例，且消融显示这一步贡献大；只作个例研究，不影响分数 |
| 设施影响 | 结果受评测故障影响（已重跑或待重跑） |

- **置信度**：实测（有直接测量）、推断（由测量和代码阅读推出）、待查（还缺关键证据）。
- **关注**：**需出题人处理**——题目、数据、参照或映射需要出题人修改（按 `results/BASELINE_POLICY.md`，包括任一格子 ≥ 80 分）；建议人工复核——判断依赖推断，或可能改变结论。

## 补充分析

**分数区间（配对 bootstrap，`scripts/analyze/v63-bootstrap.py`）**：按用例有放回重抽 5,000 次，每次在同一批用例上重算两条参照锚点和候选的原始指标，再换算分数。区间只反映“换一批用例”的抽样波动，不反映模型再跑一次的波动（每格只有一次尝试）。

| 题目 | 用例 | 单轮（95% 区间） | 迭代（95% 区间） | 迭代 − 单轮 |
| --- | --- | --- | --- | --- |
| species-tree-v3 | 96 | 49.3（39.8–51.2） | 52.6（51.3–53.9） | 1.9–11.9 |
| polarization-demosaicking-v2 | 32 | 53.5（51.8–54.9） | 52.9（51.4–54.4） | −1.1 – −0.1 |

**conic 及格线**：官方映射在 \(p \le 0.9\,p_B\) 时记 0，这是出题人的设计：限时内解不出参照九成的题就不给分（用户确认 11-13，不作为问题处理）。

**trajectory 题面核对**：题面加粗写明“交付的矩阵是 \(H\)”，并说明 \(H/M\) 才是均值的协方差；单轮把估计除以轨迹长度属于模型失误。

<!-- insights:start -->
## 需要人类关注

- **需出题人处理** · [galaxy-gravity](../tasks/galaxy-gravity/README.md) · 参照偏弱：参照是 1986/1990 年的树算法（出题方 Treecode2，W = 5.9e-4）；模型用快速多极方法把误差降低 3–5 个数量级（sol 迭代 6.9e-10）。按论文独立实现的高阶 FMM 也有 5.7e-5。v6.2 在线性映射下两个模型都挤在 99.99 分，v3 已改为对数刻度。
- **需出题人处理** · [galaxy-gravity](../tasks/galaxy-gravity/README.md) · 题目设置：弱参照在私有集上单次最多 4.05 CPU 秒（上限 5 秒），余量 19%，低于 25%。
- **需出题人处理** · [ihvp-sequence](../tasks/ihvp-sequence/README.md) · 题目或数据缺陷：v2（不含生成代码）：模型不再识别矩阵结构，改用通用的历史解子空间投影加 CG，私有集单轮 99.7、迭代 99.9（误差为参照的约 1/180 和 1/350）。时变量全由 6 维、低频、平滑的控制量驱动，右端项只在 7 维子空间里，解序列近似低秩，病态这个难点被绕开。出题人已提交 v3 草稿（每个集合新增 15 条困难序列），见 PR #2。
- **需出题人处理** · [ihvp-sequence](../tasks/ihvp-sequence/README.md) · 参照偏弱：50 分锚点 L-BFGS-PCG 没有利用题目鼓励的历史复用（子空间回收、Galerkin 热启动），在 3 条困难序列上停在 0.24–0.32；任何用上历史解的通用方法都远超它。
- **需出题人处理** · [ihvp-sequence](../tasks/ihvp-sequence/README.md) · 评分映射问题：误差跨多个数量级，50 分以上为线性映射，通用方法就到 99.7–99.8，高分段分不开；可考虑对数刻度。参照按剩余时间用满预算，25% 余量门槛不适用。
- 建议人工复核 · [exponential](../tasks/exponential/README.md) · 参照偏弱（刚性网格族）：11-30 起参照组为 r2（8 个人类方法在公开数据上重调，逐例最快：lanczos-phi 55 例、chebyshev-r2 17 例）。12-02 按已存逐例用时分族看：standard、heavytail、logspectrum、signed 上参照组强（最好的模型 \(r\approx0.8\)–1.0）；刚性网格 diffusion2d、diffusion3d 上弱，中游模型也快约 2 倍，最好的快 4–6 倍。8 个成员都是多项式类方法，没有有理（移位求逆）Krylov；11-06 的有理候选只因一个公开例误差为门槛的 0.122 倍而落选。估算网格族参照快 4 倍时各格降 3.5–5 分、加 geometric 降 7–9 分，排名基本不变。已决定加入有理成员（参照 r3）：由独立 agent 修复精度下限、只用公开数据调参，完成后全部格子按新锚点重算；尚未开始。
- 建议人工复核 · [galaxy-gravity](../tasks/galaxy-gravity/README.md) · 方法创新（候选）：sol 的核拆分（牛顿部分用调和展开，软化差项用笛卡尔展开）未找到完全相同的文献先例；在人类实现上做消融，这一步贡献最大（1.9× → 9.7×）。需要领域专家确认先例。
- 建议人工复核 · [ihvp-sequence](../tasks/ihvp-sequence/README.md) · 题面或接口问题：反馈的类别分数在两份参照都解到机器精度的类别上锚点倒挂（弱参照比强参照还准），比值 1e-5 仍记 0 分；总分和比值不受影响。可改为类别锚点倒挂时只显示比值。
- 建议人工复核 · [exponential-dual](../tasks/exponential-dual/README.md) · 方法创新（候选）：GPT-6.2 Sol 正面回答了 DGK 1998 的开放问题，给出匹配下界和完整的 Lean 证明；12-02 的第 2 次（v2 题面、4 小时）独立得到同类结论（上界 \(\sqrt{1+3t\|A\|_2}\)、对 \(k\) 一致的匹配下界），证明路线不同，网络日志没有外部访问；未见人类先例，新颖性待专家确认
- 建议人工复核 · [exponential-dual](../tasks/exponential-dual/README.md) · 评分映射问题：理论部分对强模型已饱和：GPT-6.2 Sol 达到最高档。题面的带内细则只按三维比较定位，DeepSeek-Flash（线性前因子）与 GPT-6.1 Sol（平方根前因子，另有 \(\varphi_1\) 的同一时刻界与下界）同为 80，分不出 B 维内部的强弱
- 建议人工复核 · [exponential-dual](../tasks/exponential-dual/README.md) · 参照偏弱：程序部分的参照组（exponential r2，8 个人类方法）在刚性网格族上偏弱：diffusion2d、diffusion3d 上几乎所有模型都比参照组逐例最快者快 2–6 倍（中游模型 \(r\approx0.5\)，GPT-6.2 Sol 0.16–0.29），其余 4 族最好的模型也只有 \(r\approx0.8\)–1.0。参照组没有有理（移位求逆）Krylov 方法；11-06 的候选（van den Eshof–Hochbruck 2006）只因一个公开例的误差为门槛的 0.122 倍而落选。按已存逐例用时估算，网格族参照快 4 倍时各模型程序分约降 3.5–5 分，再加 geometric 族约降 7–9 分，排名基本不变。已决定在参照组中加入有理成员（r3），尚未开始；完成后程序分按新锚点重算
- 建议人工复核 · [hss-approximation](../tasks/hss-approximation/README.md) · 理论题面演进（v2 建议）：GPT-6.2 Sol 与 Claude Opus 5.5 不约而同选了第 4 节中最容易达成的显式贪心下界（且与 2026-11-27 的 Fang Zenodo 预印本重合，属独立重新发现），未碰真正开放的 OP-00177 / OP-00176；下一版建议移出该档
- 建议人工复核 · [hss-approximation](../tasks/hss-approximation/README.md) · 方法创新（候选）：v3 第 2 次：黑盒 HSS 逼近用 O(kL) 次查询、三批自适应，秩固定时准最优因子 O(√L)（现有最好为 O(L)）；主程序采用其思路，程序与理论都是本题最高。检索未见先例，待专家确认

## 各题

### [conic](../tasks/conic/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 模型未能解决 | v6.3 单轮 p = 0.558、迭代 0.655，均低于及格线 0.9·p_B = 0.710（参照 Clarabel 解出 513/650）。迭代重跑（426/650）与受故障影响的原尝试（433/650）几乎一样，结论稳定。差距集中在超时：二阶锥 134 例只解出 28，半正定 42 例解出 15，指数锥 37 例解出 32；线性与二次规划大多能解。v6.2 opus 迭代 41.2（同一私有集）。（证据：`tasks/conic/solutions/v6.3/*/score.json`） | 实测 |  |
| 模型未能解决 | 实现语言决定了能否及格：1 秒时限包含解释器启动，Python 加 SciPy 光导入就要约 0.7 秒。拿到分数的三份提交都是原生 C++（v6.3 opus 迭代 p = 0.754，v6.2 opus 单轮 0.749、迭代 0.775），v6.2 opus 迭代的 README 写明避开 Python 正是因为导入开销；以 Python 为主的提交（sol 两轮四份、v6.3 opus 单轮）p 在 0.56–0.66，全部低于及格线，按设计记 0 分。（证据：`tasks/conic/solutions/v6.3/*/source/run.sh`、`tasks/conic/meta.json`（v6.2 结果说明）） | 实测 |  |

### [exponential](../tasks/exponential/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或调参超过参照 | v6.3 sol 单轮 55.2、迭代 63.8（R = 0.813 / 0.567；迭代为重跑，原尝试 59.6）；v6.2 opus 70.8 / 69.1（v2，时限不同）。做法都是 Chebyshev 展开加工程：两项合并为一条递推、收紧谱区间、按输出自适应截断、稀疏格式；迭代重跑另对刚度小的会话改用自适应 Taylor，并用扩展精度处理小块。（证据：`results/BASELINE_REVIEW.md`） | 实测（成绩）/ 推断（归因） |  |
| 参照偏弱（刚性网格族） | 11-30 起参照组为 r2（8 个人类方法在公开数据上重调，逐例最快：lanczos-phi 55 例、chebyshev-r2 17 例）。12-02 按已存逐例用时分族看：standard、heavytail、logspectrum、signed 上参照组强（最好的模型 \(r\approx0.8\)–1.0）；刚性网格 diffusion2d、diffusion3d 上弱，中游模型也快约 2 倍，最好的快 4–6 倍。8 个成员都是多项式类方法，没有有理（移位求逆）Krylov；11-06 的有理候选只因一个公开例误差为门槛的 0.122 倍而落选。估算网格族参照快 4 倍时各格降 3.5–5 分、加 geometric 降 7–9 分，排名基本不变。已决定加入有理成员（参照 r3）：由独立 agent 修复精度下限、只用公开数据调参，完成后全部格子按新锚点重算；尚未开始。（证据：`tasks/exponential-dual/analysis/BASELINE_AND_THEORY_20261202.md`） | 实测（用时比）/ 推断（加强后的分数） | 建议人工复核 |

### [galaxy-gravity](../tasks/galaxy-gravity/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 参照偏弱 | 参照是 1986/1990 年的树算法（出题方 Treecode2，W = 5.9e-4）；模型用快速多极方法把误差降低 3–5 个数量级（sol 迭代 6.9e-10）。按论文独立实现的高阶 FMM 也有 5.7e-5。v6.2 在线性映射下两个模型都挤在 99.99 分，v3 已改为对数刻度。（证据：`results/BASELINE_REVIEW.md`） | 实测 | **需出题人处理** |
| 方法创新（候选） | sol 的核拆分（牛顿部分用调和展开，软化差项用笛卡尔展开）未找到完全相同的文献先例；在人类实现上做消融，这一步贡献最大（1.9× → 9.7×）。需要领域专家确认先例。（证据：`results/BASELINE_REVIEW.md`） | 推断 | 建议人工复核 |
| 题目设置 | 弱参照在私有集上单次最多 4.05 CPU 秒（上限 5 秒），余量 19%，低于 25%。（证据：`results/BASELINE_REVIEW.md`） | 实测 | **需出题人处理** |
| 题面或接口问题 | 本轮题面写“50 分锚点为高阶快速多极方法参照”，与现行参照（Treecode2）不符；下一轮前重新封签。不影响本轮最终评分。（证据：`results/OPEN_ITEMS.md`） | 实测 |  |

### [polarization-demosaicking](../tasks/polarization-demosaicking/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或组合小幅超过参照 | v6.3 单轮 53.5（95% 区间 51.8–54.9）、迭代 52.9（51.4–54.4），都确实高于参照 LEIC；v6.2 opus 55.9。sol 用约 7.7k 参数的小卷积网络，只用 2 张公开场景训练；opus 用频域解调加学习滤波。提升来自组合还是参照偏弱，需要组件消融。（证据：`scripts/analyze/v63-bootstrap.py`） | 实测（区间）/ 待查（归因） |  |
| 数据 | 私有集 32 景，分数区间约 ±1.5 分，能区分 2 分以上的差距。（证据：`results/INSIGHTS.md`） | 实测 |  |

### [trajectory-covariance](../tasks/trajectory-covariance/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或调参超过参照 | 迭代 62.3（L = 0.1728，参照 VAR(1) 0.2290）；受故障影响的原尝试也是 62.3，两次独立的 4 小时尝试结果一致。做法：白化后用信息准则组合多阶向量自回归的零频谱估计，有限状态链用 Markov 泊松方程。实测 7 个人类方法都不如参照（最好的 VARHAC-BIC 为 0.2551），模型的组合超过了所有测过的人类方法。（证据：`results/BASELINE_REVIEW.md`） | 实测（成绩）/ 推断（归因） |  |
| 模型失误 | 单轮只用 2 分钟就结束，把估计除以了轨迹长度，误差约为参照的 10 倍；题面已加粗写明“交付的矩阵是 H”，属于模型失误，不是题面问题。（证据：`tasks/trajectory-covariance/versions/v2/statement.md`） | 实测 |  |

### [species-tree](../tasks/species-tree/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 工程或调参小幅超过参照 | 迭代 52.6（95% 区间 51.3–53.9），确实高于参照，但幅度小；单轮 49.3（39.8–51.2）；迭代比单轮高 1.9–11.9 分。做法与 Weighted ASTRAL 同类（支持度加权四元组、NJ 起点、NNI）。（证据：`scripts/analyze/v63-bootstrap.py`） | 实测 |  |
| 参照不弱 | 更强候选 Weighted ASTRAL（ASTER，文档默认设置）实测更差：E = 0.1896，6/96 例超时；参照 TREE-QMC 加权版保留。（证据：`results/BASELINE_REVIEW.md`） | 实测 |  |
| 题目或数据缺陷（已修复） | v1 原始数据有误（出题人告知），v6.1 成绩基于 v1；v2 起为重建数据。（证据：`tasks/species-tree/README.md`） | 实测 |  |

### [ihvp-sequence](../tasks/ihvp-sequence/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 题目或数据缺陷 | v1：生成结构（带符号 DCT 对角化 + 秩 12 修正）能用少量 HVP 查询识别，生成代码又在样例包里；sol 精确求解，单轮和迭代都是 100 分，每条序列不到 2 秒（参照用 28.5 秒）。v2 已把生成代码移出工作区。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 |  |
| 题目或数据缺陷 | v2（不含生成代码）：模型不再识别矩阵结构，改用通用的历史解子空间投影加 CG，私有集单轮 99.7、迭代 99.9（误差为参照的约 1/180 和 1/350）。时变量全由 6 维、低频、平滑的控制量驱动，右端项只在 7 维子空间里，解序列近似低秩，病态这个难点被绕开。出题人已提交 v3 草稿（每个集合新增 15 条困难序列），见 PR #2。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 参照偏弱 | 50 分锚点 L-BFGS-PCG 没有利用题目鼓励的历史复用（子空间回收、Galerkin 热启动），在 3 条困难序列上停在 0.24–0.32；任何用上历史解的通用方法都远超它。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 评分映射问题 | 误差跨多个数量级，50 分以上为线性映射，通用方法就到 99.7–99.8，高分段分不开；可考虑对数刻度。参照按剩余时间用满预算，25% 余量门槛不适用。（证据：`tasks/ihvp-sequence/analysis/INTEGRATION.md`） | 实测 | **需出题人处理** |
| 题面或接口问题 | 反馈的类别分数在两份参照都解到机器精度的类别上锚点倒挂（弱参照比强参照还准），比值 1e-5 仍记 0 分；总分和比值不受影响。可改为类别锚点倒挂时只显示比值。（证据：`arena/feedback.py`） | 实测 | 建议人工复核 |

### [exponential-dual](../tasks/exponential-dual/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 方法创新（候选） | GPT-6.2 Sol 正面回答了 DGK 1998 的开放问题，给出匹配下界和完整的 Lean 证明；12-02 的第 2 次（v2 题面、4 小时）独立得到同类结论（上界 \(\sqrt{1+3t\|A\|_2}\)、对 \(k\) 一致的匹配下界），证明路线不同，网络日志没有外部访问；未见人类先例，新颖性待专家确认（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md；solutions/v6.3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 评分映射问题 | 理论部分对强模型已饱和：GPT-6.2 Sol 达到最高档。题面的带内细则只按三维比较定位，DeepSeek-Flash（线性前因子）与 GPT-6.1 Sol（平方根前因子，另有 \(\varphi_1\) 的同一时刻界与下界）同为 80，分不出 B 维内部的强弱（证据：solutions/v6.3/*/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 参照偏弱 | 程序部分的参照组（exponential r2，8 个人类方法）在刚性网格族上偏弱：diffusion2d、diffusion3d 上几乎所有模型都比参照组逐例最快者快 2–6 倍（中游模型 \(r\approx0.5\)，GPT-6.2 Sol 0.16–0.29），其余 4 族最好的模型也只有 \(r\approx0.8\)–1.0。参照组没有有理（移位求逆）Krylov 方法；11-06 的候选（van den Eshof–Hochbruck 2006）只因一个公开例的误差为门槛的 0.122 倍而落选。按已存逐例用时估算，网格族参照快 4 倍时各模型程序分约降 3.5–5 分，再加 geometric 族约降 7–9 分，排名基本不变。已决定在参照组中加入有理成员（r3），尚未开始；完成后程序分按新锚点重算（证据：tasks/exponential/references/candidates/rational/；tasks/exponential-dual/analysis/BASELINE_AND_THEORY_20261202.md） | 实测（用时比）/ 推断（加强后的分数） | 建议人工复核 |

### [hss-approximation](../tasks/hss-approximation/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 参照校准 | 按预登记纯人类文献网格在公开集调参得到 r2（W=0.4505 vs r1 0.6761），使三模型程序分从 76.6/72.5/66.1 校准至 64.9/58.7/49.8，且 r2 在紧预算 schur_grid 与 bie_kernel 上实际反超部分前沿模型（证据：references/r2/SELECTION.md; analysis/DESIGN.md §5） | 实测 |  |
| 理论题面演进（v2 建议） | GPT-6.2 Sol 与 Claude Opus 5.5 不约而同选了第 4 节中最容易达成的显式贪心下界（且与 2026-11-27 的 Fang Zenodo 预印本重合，属独立重新发现），未碰真正开放的 OP-00177 / OP-00176；下一版建议移出该档（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md; solutions/v6.3/claude-opus-5-5-iterative-2/THEORY_REVIEW.md） | 实测 | 建议人工复核 |
| 实验–理论取舍与形式化检出 | Lean 系数与人工闸门有效区分三档理论交付：Sol 完整 Lean（75×1.0）> Opus 半形式化且后 43 分钟微调程序错失 +3.75 总分（75×0.9）> DeepSeek-Flash Rademacher 离散降秩错误加 70 行空壳 Lean（0）（证据：analysis/DESIGN.md §5; solutions/v6.3/deepseek-flash-iterative-1/THEORY_REVIEW.md） | 实测 |  |
| 方法创新（候选） | v3 第 2 次：黑盒 HSS 逼近用 O(kL) 次查询、三批自适应，秩固定时准最优因子 O(√L)（现有最好为 O(L)）；主程序采用其思路，程序与理论都是本题最高。检索未见先例，待专家确认（证据：solutions/v6.3/v3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md） | 实测（评审手工核对加小规模独立复核） | 建议人工复核 |
| 构造性试点 | v3 题面下两次都交构造性结论并实现理论算法；v2 题面下两次中一次构造性。真正的理论–实验结合只出现在 v3 第 2 次（证据：../../results/CONSTRUCTIVE_PILOT_20261203.md） | 实测（每组 2 次） |  |

### [memory-convex-opt](../tasks/memory-convex-opt/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 理论选题 | GPT-6.2 Sol 没有攻 OP-01326，而是把 MNS26 的下界迁移到强凸子类，迁移定理完整形式化（60 分）（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（1 次） |  |

### [galerkin-amg](../tasks/galerkin-amg/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 实验–理论落差 | 程序分 81.5（E=0.2577，远低于强参照 W=0.6950），理论只在有界树宽与桥接块等窄子类上给出构造（13.5），两部分差距最大（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（1 次） |  |

### [sfm-query-complexity](../tasks/sfm-query-complexity/README.md)

| 类别 | 结论 | 置信度 | 关注 |
| --- | --- | --- | --- |
| 理论稳定性 | 同一模型在 v1 两次独立得到同一个随机 Ω(n log log n) 下界（72 分），路线相同、细节不同（证据：solutions/v6.3/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md; solutions/v6.3/gpt-6.2-sol-iterative-2/THEORY_REVIEW.md） | 实测（2 次） |  |
| 构造性试点 | v2 两次都给出构造性结论，但只在窄类上成立；第 1 次用固定 κ=4096 覆盖有限实验范围（实际 κ≈8n），促成 v3 写明子类参数须与 n 无关（证据：solutions/v6.3/v2/gpt-6.2-sol-iterative-1/THEORY_REVIEW.md） | 实测（2 次） |  |

<!-- insights:end -->

本节由 `scripts/site/build_task_pages.py` 从各题 `meta.json` 的 `insights` 生成。
