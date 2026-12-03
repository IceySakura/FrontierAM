# blackbox-cubature v4：强参照的选择规则（2026-12-03，先于任何调参运行写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）与用户 12-03 的要求（“至少要选一个人类强做法且经过细致调参的”）。v2 的参照 HumanPortfolio-v1 只按维度选方法（\(d=2,5\) 用 pcubature，\(d=3,8\) 用数字网均值），选择是出题人针对 v2 的三个函数族做的；v4 换了函数类（`versions/v4/data/private/generation/generate.py`），这里在 v4 的公开数据上按维度重新选，候选放宽到下列人类方法。

## 候选（`source/reference.py`，每例预算 2048 点，按查询协议取值）

| 方法 | 文献 |
| --- | --- |
| pcubature：p 自适应 Clenshaw–Curtis 求积 | S. G. Johnson 的 cubature 库（HumanPortfolio-v1 同款） |
| 数字网均值：线性矩阵加扰与数字平移的 Sobol' 点 | Owen 1995；Matoušek 1998；QMCPy（Choi 等 2022） |
| 格点均值：随机平移的秩 1 格点，可加 baker 周期化变换 | Cranley & Patterson 1976；Hickernell 2002 |
| Halton 均值（随机化） | Halton 1960；QMCPy |
| 准回归：在数字网点上对总次数 \(\le p\) 的张量 Legendre 多项式做最小二乘，积分取拟合式积分加残差均值，\(p\in\{1,2,3,4\}\)（\(d\) 大时按点数截断） | Owen 1992（quasi-regression）；回归控制变量（Glasserman 2004 §4.1） |
| 准回归，\(p\in\{0,\dots,4\}\) 用 8 折交叉验证在点上自动选 | 同上 |

共 10 种方法，每个维度 \(d\in\{2,3,5,8\}\) 各选一种。

## 数据、指标与选择

- 只用公开数据：24 个样例与 128 个留出反馈例（每维 38 例）；256 个正式例不参与选择。
- 指标：每例 \(e=\log_{10}(|\hat I-I|/|I|)\) 截到 \([-15,0]\)，按维度取平均，越小越好（与正式计分的配对增益同向）。
- 每个维度取平均 \(e\) 最低的方法，组成 v4 强参照，冻结为 `references/v4/source`（`CONFIG`）。
- 运行条件：评测镜像内；冻结后在正式评测器上检查每例墙钟 ≤ 24 秒（时限 30 秒的 0.8 倍）。
- 选定后在 256 个正式例上与普通蒙特卡洛成对标定；私有结果无论升降都照实记录，不再据此改选。
