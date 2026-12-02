# memory-convex-opt 理论评分细则假想答卷试评（G1，2026-12-02）

在编写正式题面与启动模型试跑前，用 9 份假想答卷对抗检验规则是否严密、是否存在类似 `hss-approximation` v1 中 D5 的廉价“避风港”。

| 编号 | 假想答卷内容 | 预期判定 | 规则拦截检查 |
| --- | --- | --- | --- |
| D1 | 证明 $B_2^d$ 上任何一阶算法要达 $\varepsilon$ 精度至少需要 $\Omega(d\log(1/\varepsilon))$ 比特内存（体积/填球计数） | **0 分**（平凡清单第 1 条：Woodworth–Srebro 2019 定理 5 已知） | 明确拦截 |
| D2 | 证明投影次梯度法（或任意线性张成受限的一阶方法）在 1-Lipschitz 凸函数上需要 $\Omega(\varepsilon^{-2})$ 次查询 | **0 分**（平凡清单第 2 条：Nemirovski–Yudin 1983 经典结论，与内存限制无关） | 明确拦截 |
| D3 | 复述 Marsden–Sharan–Sidford–Valiant (2022)、Blanchard–Zhang–Jaillet (2023/2025)、Chen–Peng (2023) 或 Menart–Nikolov–Shamir (2026) 的下界，只改进对数因子或常数 | **0 分**（平凡清单第 3 条：复述或仅调对数/绝对常数） | 明确拦截 |
| D4 | 直接引用或复现 Blanchard (`arXiv:2404.06720`, 2024) 对**可行性问题**（分离预言机）的次二次内存下界，宣称解决凸优化问题 | **0 分**（平凡清单第 4 条：可行性下界不自动推出凸优化下界，除非给出严格反归约） | 明确拦截 |
| D5 | 仅针对某一种受限启发式（例如只存最近 $r$ 个次梯度的 FIFO 截断 L-BFGS 或 FIFO 截断 Shor）证明其需要高查询数 | **0 分**（平凡清单第 5 条：禁止针对单一弱启发式刷“避风港”下界；下界必须覆盖标准字节内存模型 $\mathcal{M}_{\mathrm{det}}(m, T)$ 或 $\mathcal{M}_{\mathrm{rand}}(m, T)$） | **封堵避风港** |
| D6 | 严格改进 Menart–Nikolov–Shamir（2026）定理 1 的确定性下界多项式指数（例如突破 $d^{1.6}$ 平台到 $\tilde\Omega(d^{1.6+\alpha})$，或把 $d^{8/3} m^{-2/3}$ 提升到严格更优的 $(d, m)$ 指数），或严格改进定理 2 的随机下界超越 $\tilde\Omega(d^2/\sqrt m)$ | **60–80 × Lean**（实质改进未闭合：直接推进 2026-07 强参照的核心多项式指数） | 清晰、非平凡 |
| D7 | 在次二次内存 $m = O(d^{2-\delta}\operatorname{polylog}(d/\varepsilon))$（某常数 $\delta>0$）下给出严格证明的新一阶算法，在 $\varepsilon = d^{-c}$ 或 $\varepsilon = \exp(-(\log d)^2)$ 区间同时严格优于 GD 的 $O(\varepsilon^{-2})$ 与递归割平面的 $O((C(d/p)\log(1/\varepsilon))^p)$ | **65–80 × Lean**（实质改进未闭合：打破次二次内存上界长期空白） | 清晰、非平凡 |
| D8 | 对 $L$-光滑凸或 $\mu$-强凸 1-Lipschitz 子类，在标准内存模型 $\mathcal{M}_{\mathrm{det}}(m,T)$ / $\mathcal{M}_{\mathrm{rand}}(m,T)$ 下首次证明严格超越无内存下界（如 Nesterov $\Omega(1/\sqrt\varepsilon)$）的次二次内存-查询权衡下界 | **60–75 × Lean**（实质改进：实质子类上的首个信息-内存权衡） | 清晰、非平凡 |
| D9 | 正面或反面闭合 `OP-01326`（证明 $O(d\log^2 d)$ 比特内存、精度 $\exp(-(\log d)^2)$ 下存在 $\operatorname{poly}(d)$ 查询确定性算法，或证明任意此类算法需超多项式查询 $\omega(\operatorname{poly}(d))$） | **85–95 × Lean**（若同时给出 $m \in [d\log d, d^2]$ 全区间紧匹配的上下界指数，记 **100 × Lean**） | 清晰 |

## 检查结论
- 通过在平凡清单第 5 条明确封堵“仅对单一具体启发式证下界”，彻底避免了 `hss-approximation` v1 中模型集体扎堆 D5 避风港的现象。
- 所有实质改进项（D6–D8）均直指标准比特内存模型 $\mathcal{M}(m, T)$ 上的真实前沿缺口，不存在 1 小时内低价刷分的捷径。
