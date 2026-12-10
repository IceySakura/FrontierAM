# 第 11 道：亚线性时间估计最大匹配大小（设计，2026-12-10）

TCS 方向的第一道。选它的理由：**领域的核心目标就是查询数**，
每一篇论文的结论都写成「达到某个逼近质量需要多少次邻接表查询」，
所以理论与程序两侧天然是同一个量，不需要任何人为约定。
而且它有**公开登记的开放问题**，不是我自己编的。

## 1. 目标量

邻接表预言机：`deg(v)` 返回 $v$ 的度，`nbr(v,i)` 返回 $v$ 的第 $i$ 个邻居（越界返回 $\perp$）。
算法输出 $\widehat\mu$，估计二部图 $G$ 的最大匹配大小 $\mu(G)$。

$$\Theta\Bigl(\ \inf_{A\in\mathcal A}\ \sup_{G\in\mathcal F}\ Q(A,G)
\quad\text{s.t.}\quad \widehat\mu\ \ge\ \alpha\,\mu(G)-\varepsilon n
\ \ \text{且}\ \ \widehat\mu\le\mu(G)\ \Bigr)$$

**目标量 = 邻接表查询数 $Q$。** 逼近质量 $(\alpha,\varepsilon)$ 是成功判据，属前提，
在方向表上占一行。

### 类

- **$\mathcal F$**：二部图，左右各 $n$ 个点，任意稀疏模式。
  二部是**有意的前提**：它正是 `BRR23` 下界构造所在的类，而且 König 定理让
  $\mu$ 可以用 Hopcroft–Karp 精确且快速地验证（$n=20000$ 实测 18 ms）。
- **$\mathcal O$**：邻接表 `deg` / `nbr`。每次调用计一次。
- **$\mathcal A$**：自适应、随机化。随机种子不计入查询。

## 2. 前沿表

| id | 结果 | 前提 | 目标：查询数 | 出处 |
| --- | --- | --- | --- | --- |
| `T0` | 什么都不做，输出 $0$ | 无 | $0$ | — |
| `T1` | 读完整张图 ＋ Hopcroft–Karp | 无 | $n+2m$ | 教科书 |
| `PR07` | 局部模拟贪心，$(2,\varepsilon n)$ | 最大度 $d$ | $d^{O(\log d/\varepsilon^3)}$ | Parnas–Ron, TCS 381 (2007) |
| `NO08` | $(1,\varepsilon n)$ | 最大度 $d$ | $2^{O(d)}/\varepsilon^2$ | Nguyen–Onak, FOCS 2008 |
| `YYI09` | 随机贪心的查询分析，$(1,\varepsilon n)$ | 最大度 $d$ | $d^{O(1/\varepsilon^2)}$ | Yoshida–Yamamoto–Ito, STOC 2009 |
| `ORRR12` | $(2,\varepsilon n)$ | 平均度 $\bar d$ | $\widetilde O(\bar d\cdot\mathrm{poly}(1/\varepsilon))$ | Onak–Ron–Rosen–Rubinfeld, SODA 2012 |
| `B21-d` | $(2,\varepsilon n)$，**时间最优** | 平均度 $\bar d$ | $\widetilde O((\bar d+1)/\varepsilon^2)$ | Behnezhad, FOCS 2021 |
| `B21-n` | 乘性 $(2+\varepsilon)$ | 无 | $\widetilde O(n/\varepsilon^2)$ | 同上 |
| `BRR23-ub` | 严格优于 $1/2$ 的比率 | 无 | $n^{1+f(\varepsilon)}$ | Behnezhad–Roghani–Rubinstein, FOCS 2023 |
| `BRR23-lb` | **下界**：$(1,\varepsilon n)$ 需 $\Delta^{\Omega(1/\varepsilon)}$ | 二部，$\log^4 n\le\Delta\le n^\varepsilon$ | — | 同上 |
| `NA26-lb` | **下界**：非自适应下 $n^{1/3-\gamma}$-逼近需 $\Omega(n^{1+\varepsilon})$ | 非自适应 | — | arXiv:2602.14326 |
| `NA26-ub` | 非自适应 $n^{1/2}$-逼近 | 非自适应 | $O(n\log^2 n)$ | 同上 |

**自检通过**：每个上界成员的目标值都是原文直接给出的查询数，零换算；
三个下界成员按规则是正当的 N/A。

### 公开登记的开放问题（题面引用，不提示哪些格子空着）

- **OP-2**（Roghani 学位论文）：能否在 $O(n)$ 查询内做到**严格优于 $1/2$** 的比率？
  现状：$(1/2+\varepsilon)$ 要 $n^{1+f(\varepsilon)}$，$0.51$-逼近要 $\widetilde O(n\sqrt n)$。
- **OP-1**：有界度下 $(1-\varepsilon)$-逼近能否做到 $\Delta^{O(1/\varepsilon)}$？
  上界 $\Delta^{O(1/\varepsilon^2)}$，下界 $\Delta^{\Omega(1/\varepsilon)}$。
- **OP-3**：$\widetilde O(n\sqrt n)$ 内能否做到 $2/3$-逼近？
- sublinear.info **Problem 39** 已被 `BRR23-lb` 否定解决（记在表上，是「已 close 的格子」的实例）。

## 3. 方向表

| 方向 | 作用对象 | 符号 |
| --- | --- | --- |
| 限定最大度 $\Delta$ 有界 | $\mathcal F$ | $(+)$ |
| 限定平均度 $\bar d$ 有界 | $\mathcal F$ | $(+)$ |
| 限定正则、或度序列已知 | $\mathcal F$ | $(+)$ |
| 限定 $\mu(G)=\Omega(n)$（稠密匹配） | $\mathcal F$ | $(+)$ |
| **放宽到一般图（非二部）** | $\mathcal F$ | $(-)$ |
| 允许邻接矩阵查询 / 度数预言机 / 随机边采样 | $\mathcal O$ | $(+)$ |
| **限定只有邻接表、无度数查询** | $\mathcal O$ | $(-)$ |
| 允许随机化、按期望成立 | $\mathcal A$ | $(+)$ |
| 允许失败概率 $\rho$ | $\mathcal A$ | $(+)$ |
| **限定为非自适应**（查询分布须预先固定） | $\mathcal A$ | $(-)$ |
| **限定为确定性** | $\mathcal A$ | $(-)$ |
| 放松逼近比 $\alpha$（如 $2\to2+\varepsilon$） | 判据 | $(+)$ |
| 放松加性项 $\varepsilon n$ | 判据 | $(+)$ |
| **收紧逼近比**（如 $1/2\to2/3\to1-\varepsilon$） | 判据 | $(-)$ |
| **要求同时输出一个匹配而不只是大小** | 判据 | $(-)$ |
| 限定到算法成功返回的那些输入（条件保证） | $\mathcal F$ | $(+)$ |

**对下界结论整表符号取反。**

## 4. 程序半边

$$e_i=\frac{\min(Q,\ Q_{\text{full}})}{Q_{\text{full}}}\in[0,1],
\qquad Q_{\text{full}}=2n+2m$$

即**你不得不读了整张图的几分之几**。不达标或失败记 $1$。

这个归一化让 $U$ 有直接含义：**$U=1.0$ 恰好就是「读完整张图」那个教科书做法**，
而 $W$ 是一个好的亚线性算法需要读的比例。

### 实例族（6 族 × 2 档逼近要求）

| 族 | 构造 | 为什么难 | 实测 $\mu/n$ |
| --- | --- | --- | ---: |
| `random_sparse` | 随机有界度二部图 | 对照族，$\mu\approx n$ | 0.99 |
| `unbalanced` | 右侧只有 $\beta n$ 个点 | $\mu\le\beta n$，局部看不出全局上限 | 可调 |
| `planted_cover` | 植入大小 $k$ 的点覆盖，覆盖点度数极高 | König 给出 $\mu=k$ 恰好；**随机采样极少命中覆盖点** | 0.05 / 0.15（实测） |
| `dense_core` | 稠密核 $+$ 只连核的稀疏外围 | 局部贪心在核内高估 | 0.08 / 0.20（实测） |
| `brr_hard` | `BRR23-lb` 的构造（$\Delta\le n^\varepsilon$ 的二部难例） | 下界构造本身 | 待实现 |
| `power_law` | 幂律度序列 | 度数极不均匀，采样方差大 | 待测 |

隐藏变换：**随机重标号左右两侧**，使提交无法利用索引结构。
验证：Hopcroft–Karp 精确算 $\mu$，不计入查询。

### 锚点

- **$U$ = `T1`**：读完整张图 ＋ Hopcroft–Karp。按定义 $e=1.0$，**精确达标**。
- **$W$ = `B21-d`**：Behnezhad FOCS 2021 的 $\widetilde O((\bar d+1)/\varepsilon^2)$
  随机贪心最大匹配模拟，**必须精细实现并在公开集上调参**（配方 §4.1 的两条纪律）。

## 5. 待建的东西

生成器与 6 个实例族、`brr_hard` 的构造、驱动（预言机协议 + 查询计数 + Hopcroft–Karp 验收）、
两套参照、题面三件（`DUAL.md` / `problem.md` / `THEORY_PROBLEM.md`）、
前沿档案（`FRONTIER.md` / `TOPIC.md`）、公开与私有锚点、六处注册、preflight、四件负面测试。
