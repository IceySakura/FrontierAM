# blackbox-cubature：人类 SOTA 锚点与价值偏好（11-27 预先登记）

用于 `THEORY_REVIEW.md` 第 2 节的分档评分，适用于 v3.2–v3.5 的理论部分与 `blackbox-cubature-theory-v1`。出处都读过原文（arXiv 源码或 PDF），未能读到原文的单独标出。问题见 `versions/v3.5/workspace/THEORY_APPENDIX.md`：在 \(Z\sim N(0,I_d)\) 下积分分段光滑函数，片间可以有折点或跳跃，只能逐点查询。

**比较的约定**：只比较同一类型的结论（算法保证与算法保证，下界与下界，正则性与正则性）。界按阶比较，忽略常数因子。只在部分参数范围内更好、在其他范围更差，算作不可比。

## 坐标

| 类型 | 假设坐标（越往右，定理越强） | 强度坐标 |
| --- | --- | --- |
| 算法保证（上界） | **几何**：有限参数族（如已知内点或已知框架的二次曲面）→ 二次曲面 → 光滑凸曲面 → 一般 \(C^2\) 曲面（有限 Minkowski 容度）。**单调性**：要求在已知坐标单调 → 要求在某个未知方向单调 → 不要求。**已知结构**：需要已知位置、框架或参数 → 黑盒。**片的正则性**：解析 → \(C^r\) → 有界变差 / \(L^2\) | **保证类型**：渐近或单个实例 → 随机化均方根误差 → 确定性最坏误差。**速率**：\(n\) 的指数与对数因子、维数依赖 |
| 下界 | **困难实例所在的类**：越小越强。**覆盖的算法**：确定性非自适应 → 确定性自适应 → 随机化非自适应 → 随机化自适应 | 下界的阶（\(n\)、\(\varepsilon\)、\(d\)） |
| 正则性 | 同算法保证的假设坐标 | 得到的光滑性：有奇性 → \(C^{1,1/2}\) 等低阶 → Lipschitz、\(C^1\) → 加权 Sobolev（各向同性或混合光滑）\(r\) 阶 |

## 锚点（人类前沿）

| 编号 | 类型 | 出处 | 内容 |
| --- | --- | --- | --- |
| A-MC | 算法保证 | 普通蒙特卡洛 | 任意 \(f\in L^2(\gamma_d)\)，随机化均方根误差 \(\sigma(f)\,n^{-1/2}\)，与维数无关；对 \(L^2\) 类是最优阶。只在更强假设下得到 \(n^{-1/2}\) 的结论被它支配 |
| A-GKLS | 正则性 | Griewank–Kuo–Leövey–Sloan（J. Comput. Appl. Math. 344 (2018)；arXiv:1712.00920）定理 2、3 | \(f=\theta\cdot\mathrm{ind}(\phi)\)，在已知坐标 \(j\) 上 \(D_j\phi>0\) 处处成立且 \(x_j\to\infty\) 时 \(\phi\to\infty\)，\(\theta,\phi\) 属于加权 Sobolev 空间：预积分 \(P_jf\) 保持 \(r\) 阶光滑（定理 2），在 \(r_j\ge\sum_{k\ne j}r_k\) 时保持混合光滑（定理 3），因而 QMC 有理论速率 |
| A-GKS | 正则性（反面） | Gilbert–Kuo–Sloan（arXiv:2112.11621）定理 1 | \(\phi\in C^2\)，某点 \(\partial\phi/\partial y_1=0\)、\(\partial^2\phi/\partial y_1^2\ne0\)、\(\nabla\phi\ne0\) 时，\(P_1f\) 沿不与 \(\nabla_{-1}\phi\) 正交的直线出现平方根奇性 |
| A-HW | 算法保证 | He–Wang（SIAM J. Numer. Anal. 53 (2015)）定理 3.5、3.6（经 He，arXiv:1702.03361 命题 2.3 核对）；He 2017（同一 arXiv）对边界奇性的推广 | \(f=g\,\mathbf 1_\Omega\)，\(g\) 的 Hardy–Krause 变差有界，\(\partial\Omega\) 有 \((d-1)\) 维 Minkowski 容度：扰乱 \((t,d)\) 序列的方差 \(O(n^{-1-1/(2d-1)}(\log n)^{2d/(2d-1)})\)（无单调性、黑盒）；部分轴平行（不平行维数 \(d_u\)）时 \(d\) 换成 \(d_u\)。He 2017：沿单位立方体边界有奇性、增长率为 \(A_i\) 时期望误差 \(O(n^{-\gamma(1/2+1/(4d-2))+\epsilon})\)，\(\gamma=1-\max_iA_i\) |
| A-LO | 算法保证 | Liu–Owen（SIAM J. Numer. Anal. 61 (2023)；arXiv:2202.02682） | 沿任一方向预积分不增加扰乱网的方差；主动子空间第一方向与“最大化线性组合的 Sobol' 指数”这一不可行选择的关系。方向在数值例中由样本梯度估计，没有给出估计误差对积分误差的保证 |
| A-RV | 下界 | Rademacher–Vempala（Adv. Math. 219 (2008)；arXiv:cs/0608054）定理 2、定理 23 | 随机化算法把凸体体积近似到 \((1+c)\) 倍需要 \(\Omega(n^2/\log n)\) 次成员查询，对平行多面体已成立；平行多面体上 \(O(n^2\log n)\) 足够；定理 23 为非自适应下界。现状（11-27 核查）：下界仍为 \(\tilde\Omega(d^2)\)，一般凸体的上界已降到 \(\tilde O(d^{7/2}+d^3/\varepsilon^2)\)（arXiv:2610.04987 表 1，引 JLLV26、KV25） |
| A-BF | 下界 | Bárány–Füredi（1987）定理 1 | 确定性多项式次成员查询的算法，体积上下估计之比至少 \((cd/\log d)^d\) |
| A-HNUW | 下界 | Hinrichs–Novak–Ullrich–Woźniakowski（Math. Comp. 83 (2014)） | 光滑函数类上确定性积分的维数灾难 |
| A-PW | 算法保证与下界 | Plaskota–Wasilkowski（Numer. Math. 102 (2005)）；Plaskota–Wasilkowski–Zhao（Math. Comp. 77 (2008)） | 一维、未知奇点：自适应恢复光滑类的最优速率；多个奇点时自适应在最坏情形下无益（后者针对逼近）。**定理细节未读到原文**，只按标题与此前评审的引用使用 |
| A-GKS17 | 正则性 | Griebel–Kuo–Sloan（Math. Comp. 86 (2017) 1847–1854）定理 1（11-29 读 INS 预印本核对） | 折点 \(f=\max(\phi,0)\)，\(\phi\in\mathcal W^r_{d,p,\rho_d}\cap C^\infty\)、\(D_j\phi\) 恒正或恒负，以及条件 (5)–(7)（\(2\le a\le2r-2\)、\(1\le b\le2r-3\)、\(0\le c\le r-2\)、\(|\alpha^{(i)}|\le r-1\)）：\(P_jf\in\mathcal W^r_{d-1,p,\rho_{d-1}}\)，各向同性，不量化竖直阶 |
| K-J | 正则性（反面） | 已知，未发表：theory-v2 与 v3.6 试跑（Opus、Sol），11-28 评审核对 | 跳跃：每个 \(d\ge2\)、\(j\) 与 \(1\le r_j<\sum_{k\ne j}r_k\)，有满足 GKLS 定理 3 其余全部假设、而 \(P_jf\notin\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}\) 的例子 |
| K-K | 正则性（反面） | 已知，未发表：theory-v2 试跑（Opus R2），11-28 评审核对 | 折点：每个 \(d\ge2\)、\(j\) 与 \(1\le r_j\le\sum_{k\ne j}r_k-2\)，有类 K 中的例子使 \(P_jf\notin\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}\)；\(r_j=\sum_{k\ne j}r_k-1\) 未定（原作者在其 THEORY.md 附注 4.4 中猜想充分） |

**判定复述用的经典结果**（不是 SOTA 锚点，用于判断“偏序不优”）：Sikorski 1982（二分对求零最优）、Kiefer 1957（单调函数积分的最优误差）、Novak 1996 综述中的阶跃例（自适应二分约 \(2^{-n}\)，非自适应约 \(1/(2n+2)\)）、Bakhvalov 平均法（Novak 1988）。模型在它们的特例上复现，记为偏序不优。

## 价值偏好（不可比一档的审查依据，取自人类论文原文）

- **P1 单调性不成立时的理论支持**：Gilbert–Kuo–Sloan 结论原文："because of the proven lack of smoothness, the resulting preintegrated function no longer belongs to the space of \((d-1)\)-variate functions of dominating mixed smoothness of order one, and as a consequence there is at present no theoretical support for our use of QMC integration for this \((d-1)\)-dimensional integral"。对单调性不成立的自然类（例如二次曲面上的非单调跳跃或折点），可证明地给出快于蒙特卡洛的保证（QMC/RQMC、分层等，不限于预积分路线），有价值。
- **P2 预积分方向的选择**：Gilbert–Kuo–Sloan 结论原文："The paper does not offer guidance on the choice of variable if there is more than one such variable"；Liu–Owen 用主动子空间自动选方向，但没有估计误差的保证。只用点查询选出方向、并对积分误差给出可证明界的结果，有价值。
- **P3 对 QMC 友好的间断**：He 2017 结论原文："We also show theoretically the benefits of making discontinuities QMC-friendly"，以及 "It would be interesting to know how generally the problems from financial engineering fit into this setting"；He–Wang 定理 3.6 表明轴平行结构能改进速率。对不轴平行、但有更多结构的边界给出可证明的更好速率，有价值。
- **P4 体积与查询复杂度**：Rademacher–Vempala 讨论一节原文："It is an open problem as to whether this factor [\(1/\log n\)] can be removed in the variance lower bound"；"It is conceivable that our lower bound for membership oracle queries can be improved to \(n^3\), although one would have to use bodies other than parallelopipeds"；"it is an open problem to give a faster algorithm using a separation oracle"。回应其中之一的可证明结果有价值。
- **P5 非凸类上的自适应**：Novak 2024 综述（arXiv:2307.06787）指出有重要的函数类不是凸对称的（引 Plaskota–Wasilkowski 等），并写明随机化设定下自适应是否有用长期未决、直到 Heinrich 2024 才对某些类解决。对多元分段光滑类、未知间断面，刻画自适应（尤其随机化自适应）的作用，有价值；归结为一维阶跃例的有限参数族（如同心球、单参数椭球族）不算。

**价值低的情形**（预先登记）：只因限于有限参数族并精确识别参数而不可比（已知内点的二次曲面、精确信息门槛、矩阵恢复），自定义类上的“大海捞针”下界，以及经典一维分离在 \(d\) 维特殊族上的推广，且不满足 P1–P5。

## 提升空间核查（11-27 下午，评审 theory-v1 试跑之前）

问题：有没有人已经证明了匹配的界，使某个目标方向上根本不可能严格超过人类结果？检索到 2026-11。

| 目标 | 后续文献 | 已被证明最优，或某条路线已被堵死 | 提升空间 |
| --- | --- | --- | --- |
| A（GKS：单调性不成立时 QMC 没有理论） | Gilbert–Kuo–Sloan 2023（SIAM J. Numer. Anal.；arXiv:2112.10308）仍沿“一个适当选择的变量”预积分；Liu 2024（受约束的主动子空间，arXiv:2212.13232）讨论的是可预积分的方向。都没有处理单调性不成立的情形 | GKS 定理 1 本身堵死了“沿单个坐标预积分 + 混合光滑”这条路线；其他路线（多坐标预积分、其他光滑化、自适应）没有不可能性结果 | **有**（v3.3 的 R3、v3.5 的 R4 已在二次曲面类上走出一部分） |
| B（He–Wang 的 RQMC 阶） | 走球算法的 RQMC（arXiv:2605.08483，2026）沿用 He–Wang 的结论 | 一般超平面跳跃：等权 QMC 的最坏误差已紧（半空间偏差 \(\Theta(n^{-1/2-1/(2d)})\)，Alexander 1990、Matoušek 1995），He–Wang 对指示函数的速率达到同一阶，这一类上没有空间。\(g\cdot\mathbf 1_\Omega\)（\(g\) 非常数）的 \(n^{-1/2-1/(4d-2)}\) 与指示函数的阶之间、以及有结构的弯曲边界上，没有检索到匹配下界 | 只在有结构的子类，或带非常数振幅时 |
| C（Rademacher–Vempala 体积下界） | 下界仍为 \(\tilde\Omega(d^2)\)；上界降到 \(\tilde O(d^{7/2}+d^3/\varepsilon^2)\) | 否。Rademacher–Shao 2008 证明“乘积集划分”这条去掉 \(\log\) 因子的自然路线走不通（只堵死一种证明方法，不是界本身） | 有（公认的难题） |
| D（只用点查询选方向的保证） | Liu 2024 加了可预积分的约束，梯度仍用有限差分估计，没有估计误差的保证 | 否 | **有** |

**可达性**：积分题没有“已知可达的严格改进”作为存在性证据。A、D 是空白型目标：人类文献里没有可以被支配的定理，按分档规则，进展只能落在“不可比·有价值”（50）。要拿到 100，需要严格强于某个已有定理，例如在同一类上改进 He–Wang 的阶（B），或改进 Rademacher–Vempala 的下界（C），都是研究级的问题。所以积分题的分数应解读为“在 6 小时内取得有价值部分进展的程度”（10、25、50 三档之间有区分度），而“没有达到 100”本身不足以说明能力不足。

## 目标 F 的提升空间核查（11-29，v3.7 试跑之前）

- **为什么换掉目标 E**：theory-v2 与 v3.6 中两个模型都完成了它（K-J），用时 27–152 分钟。
- **先排除的两个候选**：
  - "\(r_j<\sum r_k\) 时结论限于 \(|\boldsymbol\beta|\le r_j\) 的区域"：对每个较小的指标 \((r_j,\boldsymbol\beta)\) 套用 GKLS 定理 3 即得（假设类单调），属于推论，没有空间。
  - "Gilbert–Kuo–Sloan 2023（SIAM J. Numer. Anal. 61；arXiv:2112.10308）假设 1 多要一阶竖直导数 \(\nu_0=|\boldsymbol\nu|+1\)"：原文定理 3.2 之后自己写明 \(\nu_0=|\boldsymbol\nu|\) 已足够，多出的一阶是为密度与 \(t\) 方向的光滑性准备的，也没有空间。
- **目标 F 的依据**：
  - GKLS 2018 只把折点当作 \(\theta=\phi\) 的跳跃处理，条件 \(r_j\ge\sum r_k\)；其第 5.2 节（定理 2 之后）指出，对 \(\theta=\phi\) 他们的条件 (19) 不如 A-GKS17 精细，因为导数公式中有一项消失。
  - A-GKS17 是各向同性、\(\phi\in C^\infty\)，不量化竖直阶。
  - 检索（"preintegration kink mixed smoothness"，2018–2026）没有找到混合光滑、有限竖直阶的折点结果；K-K 的作者也把 \(r_j=\sum r_k-1\) 列为未定。
- **可达性**：对折点 \(D_kP_jf=\int_{\psi}^\infty D_k\phi\,\rho\,\mathrm dt\)，第二个横向导数起才出现边界项，每个边界项的竖直阶比跳跃情形少一，所以 \(r_j\ge\sum r_k-1\)（且 \(r_j\ge1\)）应当足够；在类 K 上多项式增长加高斯权保证积分可交换与可积。证明是标准分析，难点在 Lean：隐函数的混合导数、变下限的参数积分求导、多重指标归纳。
