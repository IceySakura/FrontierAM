# galaxy-gravity v4 参照 r5：调过参的高阶笛卡尔 FMM（50 分锚点，2026-11-29 起）

按 `results/BASELINE_POLICY.md`（11-27 修订）：参照取本题数据与资源约束下能做到的最强人类实现。v4 原来的 50 分点是出题人的 Treecode2 修改树（r4，θ=0.7）；在同样的 CPU 下调它的参数，误差最多降到 0.74 倍（`scripts/analyze/galaxy-treecode-tuning.py`）。人类在这个问题上的主流方法是快速多极方法，因此换成按论文实现、在本题公开数据上调过参的高阶笛卡尔 FMM。0 分点（Treecode2 经典树，θ=0.8）与逐例 CPU 时限都不变。

## 方法与出处

| 部分 | 人类出处 |
| --- | --- |
| 笛卡尔 FMM：质心展开、互惠的节点–节点作用、双树遍历、常张角接受判据 | Dehnen 2000（ApJ 536, L39）、2002（J. Comput. Phys. 179, 27） |
| 任意阶展开（本参照用 6–12 阶）与 Plummer 软化核 | Dehnen 2014（Comput. Astrophys. Cosmol. 1:1）附录 A.1、第 7.2 节 |
| 成本模型：按输入树统计 M2L 次数与直接求和对数，预测 CPU 时间，在预算内选误差代理 \((\theta/0.8)^p\) 最小的 \((p,\theta)\) | Dehnen 2014 第 5–6 节 |
| 代码生成的固定阶 AVX2 展开核 | 通用工程手段 |

源码来自 r3（`../r3/`）：agent 按上述论文独立实现，实现时未接触任何模型提交（见 `../candidates/fmm-dehnen/README.md`）。代码生成的展开核与成本模型是 v2 消融时加入的，当时已知道模型解法的做法，但两者都有上面的人类出处。r3 中来自模型提交的核拆分（变体 C）不属于人类方法，r5 已删去其全部代码。

## r5 相对 r3 的改动

- 删去核拆分（`SplitSolver`、`fmm_harmonic.hpp` 及相关分支）。
- 预算取接口给出的逐例时限：目标 CPU = 0.70 × `GALAXY_CPU_LIMIT_S`；不在运行时计时，配置是粒子数、时限与输入树计数的确定函数。
- 成本模型：计数锚点改为张角 0.30/0.40/0.50/0.60 四个，候选为 6–12 阶、张角 0.30–0.60；常数在 21 张公开快照上拟合（`r5_cost.hpp`、`CALIBRATION.md`）；预算内放不下任何候选时取预测最快者。

## 冻结配置

`source/build.sh`：`-O3 -march=x86-64-v3`，展开核与成本模型打开，预算系数 0.70，近场阈值 \((N_{crit}, N_{cc}, N_{cs}) = (128, 128, 320)\)。选择规则在扫描前写定（`SELECTION.md`），选择过程见 `CALIBRATION.md`，原始数据在 `data/`。

运行：`./build.sh && ./solve INPUT OUTPUT`（时限从 `GALAXY_CPU_LIMIT_S` 读取）。
