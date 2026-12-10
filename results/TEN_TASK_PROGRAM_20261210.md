# 十道双考题的建设台账（2026-12-10 起）

目标：10 道双考题，5 道从已有题目改造、5 道从 `var/` 三个理论题包里挖新题。
统一标准：`results/DUAL_TASK_THEORY_STANDARD_20261209.md`（二元：前提 + 目标）。
建设流程：`results/DUAL_TASK_BUILD_RECIPE.md`。
每道题至少跑一遍 gpt-6.2-sol。

## 一、已有题目改造（5 道）

| # | 题 | 版本 | 状态 | 首轮 62sol |
| --- | --- | --- | --- | --- |
| 1 | galerkin-amg | v4 | 已上二元标准 | round 7 运行中 |
| 2 | hss-approximation | v6 | 已上二元标准 | round 7 运行中 |
| 3 | sfm-query-complexity | v5 | 已上二元标准 | round 7 运行中 |
| 4 | memory-convex-opt | v4 | 已上二元标准 | 首轮运行中 |
| 5 | blackbox-cubature | **v5** | **已上二元标准**，preflight **19/19 PASS、0 FAIL**，公开基线合格（$G_0=-1.1856$，与 v4 的 $-1.2344$ 一致） | 首轮在 dev-24 跑（`dev-blackbox-cubature-v5-20261210T035546Z-5cd477`） |

### 第 5 道的建设结果（2026-12-10，提交 `ccc7328b`）

v5 = v4 的程序半边（同实例、同预言机、同配对增益映射）+ 二元理论半边。

- **目标量**：$n(\varepsilon;d)$ = 在分片光滑类 $\mathcal F_d(K,r,M)$ 上把误差压到 $\varepsilon$
  所需的函数求值次数。计数口径与 `problem.md` 逐字相同（「每个点算一次预算，即使重复」）。
  目标轴按 $(\varepsilon,d)$ **联合阶**比较——这一条是为了让「固定 $d$ 下漂亮、对 $d$ 指数依赖」的结论显形。
- **取消失败悬崖**（二元标准要求）：失败例按本题误差口径的最差值计入（相对误差 $\ge1$，$e=0$），
  不再作废整份提交。grader 加 `--failures-capped`，**v4 行为不变**。
  实测：打平参照 50、蒙特卡洛 0、**打平参照但 4 例失败 1 例得 37.5 而非 0**，
  失败例正好只花掉每例上限 $\text{CLIP}/n$；开关只出现在 v5 的命令行上。
- **前沿表**（10 条，无暂定条目）来自 v3.9 的 `THEORY_APPENDIX.md`，按二元标准重新摆位；
  档案在 `tasks/blackbox-cubature/frontier/FRONTIER.md`。
- **空隙是真的**：已知构造性保证都要的两条几何前提——面平行坐标轴（`F4`）、
  存在已知严格单调方向（`R0` 预积分）——**在计分实例上都不成立**，
  因为折点面是随机方向的超平面，而一例里 2–7 个 ridge 分量一般没有共同单调方向（正是 `F8` 的情形）。
  不加几何前提时只剩 `F5`（高维退回蒙特卡洛）与 `T1` 本身。
- **两个半边的故事自然对齐**：`T1` 朴素蒙特卡洛既是理论前沿表的满资源端，
  又是程序侧的 0 分锚点 $G_0$，所以「理论上被 `T1` 支配」与「程序上打不过蒙特卡洛」是同一件事。

### 第 5 道的勘察结论（2026-12-10，建设前）

程序半边是现成的，理论材料也是现成的，但两者**不在同一个版本里**，而且 `meta.json`
服务的是更早的版本。开工前必须先把这件事解决：

- `meta.json` 的 `current_version` 是 **v2**，`statement` 指向
  `.runtime-ops/blackbox-cubature-v2/public.tar`，`board` 为 `None`——这道题目前
  不在榜上，模型看到的题面是 v2 的。
- 目录里有 v1–v4 以及 v3.1–v3.9、theory-v1、theory-v2。**理论附录只存在于 v3.x**
  （`THEORY_APPENDIX.md`，内容扎实），**v4 把它丢掉了**，只剩 `problem.md`、
  `examples`、`samples`、`tools`。
- `meta.json` 的 statement 配置形状与其他题不同：是 `statement.path`（单个 tar），
  不是 `statement.paths`。改造时按这个形状写，不要照抄其他题。
- 程序半边的映射是另一套参数化：`G >= 0: 50 + 50 G / 2; G < 0: max(0, 50 (G - G0) / -G0)`，
  `G0` 是朴素 Monte Carlo 的增益。形状与 U/W 一致（强参照 = 50，MC = 0），
  但写锚点时要换算，不能直接填 `anchors_private`。

### 第 5 道的理论半边材料（来自 v3.9 的 `THEORY_APPENDIX.md`）

目标量的自然取法：**在声明的子类上把误差压到 ε 所需的函数求值次数 n(ε)**
（题面的代价模型本来就按查询计数，每例上限 N = 2^14，试探、有限差分、交叉验证都计次）。

前沿表的候选成员，附录第 5 节已经列全并给了出处：

- 两端平凡方法：零查询（误差 O(1)）；朴素 Monte Carlo（RMSE ε^-2，无前提）。
- Bakhvalov 1959 / Hinrichs–Novak–Ullrich–Woźniakowski 2014：C^r 类 n^{-r/d}，
  随机化 n^{-r/d-1/2}，以及维数灾难。
- Owen 1997 扰乱网：光滑函数方差 O(n^-3 (log n)^{d-1})。
- Alexander 1990 / Matoušek 半空间偏差：等权规则对跨超平面跳跃不快于 n^{-1/2-1/(2d)}（下界）。
- He–Wang 2015 / He 2017 / He 2019：RQMC 对不连续被积函数的率，以及坐标轴平行面这个前提下的 O(n^{-1+ε})。
- Plaskota–Wasilkowski 2005：一维单奇点，自适应 n^{-r}、非自适应不快于 n^{-1}（自适应性这一维的前提）。
- 预积分一系（Griebel–Kuo–Sloan 2013、Griewank 等 2018、Gilbert–Kuo–Sloan 2022、Liu–Owen 2023）：
  **单调方向存在**是前提，Gilbert–Kuo–Sloan 2022 正好说明前提失效时会怎样——方向表的现成一行。

方向表的现成行（都是领域真关心的方向，不是自娱自乐）：
光滑阶 r、非光滑面数 K、面的形状（坐标轴平行 / 超平面 / 一般正则曲面）、
是否存在严格单调方向、维数 d、自适应是否允许、确定性 / 随机化、
以及配方要求的那一行「限定到算法成功返回的那些输入」。

开放问题（附录第 6 节，可作为 closure 加分的靶子）：不单调与多折点面的正则性、
方向选择的可证保证、黑盒定位折点的查询复杂度、自适应与非自适应的最优阶与匹配下界、
误差估计的覆盖率保证。

### 第 5 道要做的决定

v4 的程序半边是否就位、是否要把 v3.9 的理论附录接到 v4 上形成 v5，还是直接
在 v4 上补二元理论半边并把 `meta.json` 推到那一版。按配方 §0 先做选题自检：
目标量单一（是，n(ε)）、方向有限（是，上面七八行）、前沿可列举（是，附录第 5 节）、
确有改进空间（是，附录第 6 节五个开放问题）。四条都过。

## 二、从题包挖的新题（5 道，编号 6–10）

### 题库勘察结果（2026-12-10）

解包到 `var/banks/`（三个 zip 里已解两个；`opt_bench.zip` 314 MB 未解）：

- `var/banks/frontieropt/`：2 题（Q08 零阶激活子空间、Q20 带方向曲率的非凸矩阵优化），各有 `rubric.md`。
- `var/banks/opt_bench_new/opt_bench_new/`：L1 7 题、L2 30 题、L3 13 题，全是**纯理论题**
  （每题一个定理 + `profile.md` 问题设定 + `obligations.json` 证明义务 + 参考答案）。
  **它们给的是 topic 和前沿出处，不给程序半边**——程序半边要自己配。

**关键发现一：有几组题出自同一篇论文，且上界与下界配套。**这正是二元前沿表要的东西，
不用自己拼凑出处。

**关键发现二（否决了第一版选题）：`L3_distributed_opt` 整组的来源都不公开**——
`metadata.md` 的 `arxiv_url` 要么是 `none`，要么是出题人本地路径
（`local:/Users/xinyu/...`）。**L1 与 L2 的绝大多数是公开 arXiv 论文。**

这条是硬约束，理由不是版权而是**可核验性**：前沿表是这道题宣称的「已知水平」，
它的每一条都要能指到一个评审和模型都查得到的出处。源不公开，档案就没法核，
模型也没法判断自己是不是在复现它。所以**五道新题全部只从公开来源里挑**。

> 被否掉的原本首选：L3 q010–q013（Sharp Composite Localization and Geometry-Driven
> Accelerated Proximal Optimization under Gradient-Dependent Smoothness，`arxiv_url: none`）。
> 它的结构其实最漂亮——一篇论文同时给出凸/强凸的加速上界与配套的 prox-oracle 下界，
> 主项 $\Theta(R\sqrt{\ell(\tau)/\varepsilon})$ 吻合，改进空间落在与 $\varepsilon$ 无关的加项、
> 下界只覆盖确定性线性张成法、以及 $d<2N+1$ 的低维区。
> **若日后这篇公开，它是第一顺位的备选。**

| # | 题 | 目标量 | 来源（全部公开） | 为什么选它 |
| --- | --- | --- | --- | --- |
| 6 | **弱凸优化的确定性 oracle 复杂度** | 达到 $\varepsilon$-驻点所需的 oracle 调用数 | L2 q021/q022/q023，**同一篇**：*Optimal Deterministic Oracle Complexity for Weakly Convex Optimization*，`arXiv:2608.03246v1` | **最强候选**。标题里的 "Optimal" 意味着这篇把目标量**刻画到了最优**，三个定理是三档下界（informal / zero-respecting / deterministic），正好把前沿钉死；上界从 Davis–Drusvyatskiy 一脉补，也全公开。目标量单一且就是 oracle 调用数，与程序半边逐字对得上 |
| 7 | **加速坐标下降的复杂度** | 坐标梯度调用数 | L2 q010/q011/q012，同一篇：*A Few Accelerated Algorithms for Convex Optimization*，`arXiv:2608.04884v1` | 三个定理（全梯度加速、坐标加速、非均匀坐标加速）构成现成阶梯，前提方向清楚（均匀 vs 非均匀采样、坐标 Lipschitz 常数已知与否、强凸与否） |
| 8 | **压缩通信下的分布式优化** | 通信比特数 | L1 q006 *EF21*，`arXiv:2106.05203v1`；可配 L1 q001 ADMM `arXiv:1307.5561v4`、q002 EXTRA `arXiv:1404.6264v4`、q003 *Harnessing Smoothness* `arXiv:1605.07112v2` | 资源轴与 6、7、9、10 都不同（比特而非 oracle 调用），题型不重复；EF21 是公认的已知水平，经典三篇把两端与中间都填满 |
| 9 | **变分不等式的随机 extragradient** | 随机 oracle 调用数（按 gap） | L2 q014–q020，同一篇：*On Same-Sample and Independent-Sample Stochastic Extragradient*，`arXiv:2608.06182v1` | 七个定理，既有上界也有发散型反例，前沿能摆满。**风险**：发散结论多，出题时要先确认目标量能定成单一标量 |
| 10 | **Bregman 投影梯度的迭代收敛** | 达到 $\varepsilon$ 所需的 Bregman 投影次数 | L2 q007/q008/q009，同一篇：*On the Iterate Convergence of Bregman Projected Gradient*，`arXiv:2608.05035v1` | 三个定理（收敛、线性收敛、SKL 指数与严格互补）层次清楚。**备选**：L2 q004–q006 近端次梯度 `arXiv:2608.05460v1` |

**程序半边怎么配**：6、7、9、10 都是「在固定 oracle 预算下最小化某个量」，
与 `memory-convex-opt` 的程序半边同构（只是把字节预算换成调用计数），可以照它的驱动模式建：
生成器 + `data/{samples,public,private}` + 一个数调用次数的驱动 + 弱/强两个参照。
MCO v4 的整份程序半边只有 100K 数据、28K 生成器、316 行驱动，规模可控。
8 的资源是通信比特，要另做一个计量器。

**出题时必须自己核的事**：题库给的是「照这篇论文的设定证这条定理」，
它**不保证**那条定理在我们的前沿表上处在什么位置，也不列同一问题上的其他工作。
前沿表的其余成员（两端平凡方法、经典上下界）要自己从公开文献补齐并核验状态，
按配方 §3 给稳定 ID、按 §0 做四条自检。

挖题时按配方 §0 逐条自检，不满足四条的直接换题。

### 第 6 道的进度（2026-12-10，提交 `4f19f149`）

`tasks/weakly-convex-oracle/versions/v1/`，来源 `arXiv:2608.03246v1`
（*Optimal Deterministic Oracle Complexity for Weakly Convex Optimization*）。

**目标量就用论文自己的** $\mathcal T_\epsilon$：在类
$\mathcal F(G,\rho,\Delta)$（$\rho$-弱凸、$G$-Lipschitz、$f(0)-\inf f\le\Delta$）上，
找到 $\epsilon$-驻点所需的 oracle 调用数；$\epsilon$-驻点按 Moreau 包络定义
$\|\nabla f_{1/(2\rho)}(x)\|\le\epsilon$，oracle 一次返回 $(f(x),\partial f(x))$。
**资源是调用数，精度要求是成功判据（前提）**——与二元标准的目标量形状完全对上。
论文给的下界是 $\mathcal T_\epsilon\ge c_1G^2\min\{\rho\Delta,G^2\}/\epsilon^4$（确定性自适应算法）。

**已完成并验证**：实例类与计分量。`generation/wco_core.py` + `generation/check_core.py`，
四条检查全 PASS（见提交信息）：

1. 实例确实 $\rho$-弱凸（随机线段中点检验，无违反）；
2. 实例确实 $G$-Lipschitz（实测 1.43–1.56 $\le$ 声明的 1.53–1.72）；
3. **计分量算得准**：$\|\nabla f_{1/(2\rho)}(x)\|=2\rho\|x-\mathrm{prox}(x)\|$
   与独立的 SLSQP 外点求解器吻合到 $10^{-10}$，每次 0.2–0.35 秒。
   这一步能成立是因为 $f$ 是 $\rho$-弱凸的，近端子问题 $\min_z f(z)+\rho\|x-z\|^2$
   就是 $\rho$-强凸的，有唯一解——**测量本身是良定的，不是在打分噪声**；
4. **题目可解**：Moreau 梯度在 2000 步次梯度下从 $\sim0.5$ 降到 $\sim0.006$。

> 第 4 条检查立刻抓到了第一版函数类的错误：没有凸的强制底时，
> 凹的 pseudo-Huber 项在远处压过仿射项，$f$ 下无界，**类的第三条根本不成立**，
> 于是次梯度法正确地往 $-\infty$ 跑，Moreau 梯度钉在 $G$ 附近不动。
> 加上底 $\gamma>\max_i(\|a_i\|+s_i)$ 后 $f\ge0$，$\Delta:=f(0)$ 是合法的初始间隙。

**实例与驱动已完成（提交 `9c940897`）**：六个族 × 两个维度（10、25）× 两个 oracle 预算档
（紧 64、中 256），私有 192 / 公开 96 / 样例 24 例。**每个实例在生成时逐例复检类成员**，
全部通过。驱动 `arena/operator_drivers/weakly_convex_oracle.py` 复用 MCO 的沙箱与协议，
但**不需要 MCO 那个按步 fork 的受信 runner**——那东西的全部意义是强制内存上限，
本题的资源是调用数，驱动自己数就够了，提交用 `run.sh` 说 JSON lines 即可。

> 逐例复检当场抓到一个生成器 bug：$v_i\sim N(0,I_d)$ 的范数随 $\sqrt d$ 增长，
> $d\ge10$ 时凹项把每个非凸片压到凸底以下，**原点直接成了全局最小**，无可测量。
> 中心改成「随机方向 × $O(1)$ 半径」后与维数无关。

**标定结果**（`generation/calibrate.py`，样例集，尺度上 3 = 不比起点更好）：

| 方法 | E | chain | flat_plateau | narrow_valley | nested_kinks | random_max | shallow_basin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 次梯度（**弱锚点 U**） | 2.4388 | 2.11 | 3.00 | 2.45 | 2.77 | 1.88 | 2.41 |
| Polyak 步长 | 2.6476 | 2.62 | 3.00 | 2.65 | 2.91 | 2.35 | 2.37 |
| Davis–Drusvyatskiy 近端引导 | 2.3785 | 1.65 | 3.00 | 2.26 | 2.54 | 1.84 | 2.98 |
| **近端束（强锚点 W）** | **1.1107** | 0.66 | 0.72 | 1.81 | 1.19 | 1.05 | 1.23 |

弱/强间距 1.33，占 3 分尺度的 44%，与其他题的锚点间距相当（AMG 0.74/1.39，HSS 1.06/1.87）。
预算档也咬得住：束方法紧档 1.50、中档 0.72。

**两处判断修正，都值得记下来**：

1. **近端引导次梯度不该当强锚点。** 它相对朴素次梯度的优势在理论
   （它有速率而朴素次梯度在非凸非光滑上没有），在这些实例上只值 0.06。
   该当强锚点的是**近端束**，因为它复用已经付过钱的 oracle 信息，
   而这正是一个 oracle 复杂度指标应当奖励的事。
2. **`flat_plateau` 不是废族。** 我一开始看到所有次梯度变体都顶在上限 3.0，判它没有区分力；
   换上束方法后它是 0.72，**是区分度最大的那个族**。有问题的从来不是族，是强参照。

**下一步**：前沿档案（Davis–Drusvyatskiy 一脉的上界 + 论文三档下界 + 两端平凡方法）、
二元题面、四处接入、封版、基线、开跑。
