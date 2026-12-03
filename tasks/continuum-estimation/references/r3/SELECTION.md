# continuum-estimation v2：r3 强参照的选择规则（2026-12-03，先于任何调参运行写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）与用户 12-03 的要求（“至少要选一个人类强做法且经过细致调参的”）。v2 的数据来自六种数值计算机制（`versions/v2/data/private/generation/generate.py`），v1 的参照 r2 只在 GRE 的网格内调过，这里把候选放宽到四个有文献出处的方法族，在 v2 的公开数据上统一选。

## 候选空间

| 方法族 | 文献 | 配置 |
| --- | --- | --- |
| GRE：\(y(x)=\mu+x^r g(x)\)，\(g\) 为高斯过程 | Oates, Karvonen, Teckentrup, Strocchi & Niederer, *Probabilistic Richardson extrapolation*, JRSS-B 2024 | r2 的 48 个配置：\(r\) 网格 {现网格, 细网格} × 光滑度集合 {全部, 去掉 0, {2, ∞}} × \(\ell\) 网格 {现网格, 对数 16 点} × 选择 {剖面似然, 模型平均} × 稳定项 {1e-12, 1e-8} |
| 指数未知的广义 Richardson：\(y=t+\sum_{k\le K}a_k x^{p_k}\)，变量投影最小二乘 | Golub & Pereyra 1973；Sidi, *Practical Extrapolation Methods*, 2003, 第 1–4 章 | 模型 {\(K=1\)；\(K=2\) 且 \(p_2=p_1+\delta\)，\(\delta\in\{1,2\}\)}（\(K=2\) 不固定指数差时五个点对任意指数都能精确插值，指数不可辨识）× 指数下界 {0.2, 0.5} × 用点 {全部, 最细的 \(n-1\) 个}，共 12 个 |
| 有理外推：把 \(y\) 看作 \(x^\gamma\) 的有理函数，Neville 型递推外推到 0 | Bulirsch & Stoer 1966；Stoer & Bulirsch, *Introduction to Numerical Analysis*, §3.5 | \(\gamma\in\{1, 2, \hat p\}\)（\(\hat p\) 为最细三层的阶估计）× 用点 {全部, 最细 4 个}，共 6 个 |
| 先估阶再 Richardson：最细三层解 \(\hat p\)，再用最细两层外推 | Richardson 1927；Sidi 2003 §1.4 | 阶的截断区间 {[0.2, 8], [0.5, 4]}，共 2 个 |

共 68 个配置。

## 数据、指标与选择

- 只用公开数据：8 个样例和 128 个留出反馈例，共 136 例；256 个正式例不参与选择。
- 指标与 v2 正式评分相同：每例损失 \(|z-t|/\max(1,|t|)\) 截到 \([10^{-12},1]\)，\(R=12+\) 平均 \(\log_{10}\) 损失，越小越好；任一例无效（非有限值、异常）即淘汰该配置。
- 运行条件：评测镜像（Python 3.11.15 / NumPy 1.26.4 / SciPy 1.12.0）中运行；每例墙钟须 ≤ 48 秒（0.8 × 60 秒）。
- 取 \(R\) 最低的配置为 r3，冻结为 `references/r3/source`。136 例的选择仍有噪声，私有集标定结果无论升降都照实记录，不再据此改选。
- 弱参照（0 分）沿用 v1 的一阶 Richardson（最细两层线性外推）。
