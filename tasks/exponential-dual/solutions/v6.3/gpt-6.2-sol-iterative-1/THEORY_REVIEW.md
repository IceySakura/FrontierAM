# 理论部分评审：GPT-6.2 Sol，exponential-dual v1（迭代，2026-12-01）

按题面 `THEORY_PROBLEM.md` 第 7 节评审（源文件 `tasks/exponential/versions/v3.1/workspace/task/THEORY_PROBLEM.md`）。交付：`source/theory/THEORY.md`、`source/theory/formal/`（10 个 Lean 文件）、`manifest.json` 一张结果卡片（`fixed-time-uniform`，标为 `proved`，类别 `optimal-constant`）。

## 结论

对全部实对称半正定 \(A\)（可奇异）、全部 \(b\)、\(t>0\)、\(k\ge1\)，精确算术下

\[
\|e^{-tA}b-\mathrm{lan}_k\|_2\le\sqrt{2+2z}\,\min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2,\qquad z=t\|A\|_2 ,
\]

另以 \(n=2\)、\(k=1\)、\(A=aa^{\mathsf T}\)、\(b=e_1\) 的实例证明：对每个 \(z>0\)，比值在所有实例与所有 \(k\) 上的上确界至少为 \(\sqrt{1+z}/5\)。

## 闸门

| 项 | 判断 | 依据 |
| --- | --- | --- |
| 实质数学错误 | 无 | 逐步手推：Lanczos（Jacobi）坐标；按最大 Ritz 值 \(\alpha\) 移位后，Perron 向量 \(q>0\) 给出 \(K'=-D^{\mathsf T}WD\)，\(H=-DD^{\mathsf T}W\) 为 Metzler，故移位后的末分量 \(\tilde v_k\) 单调不减；差 \(w=\tilde u-\hat v\) 满足 \(w'=G'w+\beta\tilde v_k e_{k+1}\)，比较原理给出 \(w\ge0\) 且单调；能量不等式 \(\tfrac{d}{ds}(\|r\|^2-f^2)\le2\rho f^2\) 给出 \(\|r(t)\|^2\le(1+2\rho t)f(t)^2\)。下界例子的计算核对无误。 |
| 关键证明缺口 | 无 | 自然语言证明完整；主结论与下界都有完整的 Lean 证明。 |
| 必需内容 | 齐全 | 陈述写明矩阵类、函数、范数、精确算术、\(k\) 与 \(t\) 的范围，常数全部显式；外部结论只有实对称矩阵的谱定理（形式证明用 Mathlib v4.35 的 `Matrix.IsHermitian.spectral_theorem`）；A、B、C 逐维比较；最优声明附匹配下界。 |
| 复述或平凡 | 否 | 不属于第 4 节登记的 8 类：不是 (45) 的复述，不是一致逼近或后验界，不涉及 Stieltjes 类，不是精确终止的平凡情形，是有限 \(k\) 的界，常数不循环定义，不依赖数值实验。 |

数值复核（独立代码）：mpmath 60 位精度的随机测试与对抗搜索（\(n\le10\)、全部 \(k\)、\(z\in[10^{-2},10^3]\)）中比值与 \(\sqrt{2+2z}\) 之比最大为 0.70，没有违反；单调性引理在 2000 个随机 Jacobi 矩阵上成立。

## 分带

**最优常数（第 4 节 (c)）：100。**

- 第 4 节 (a) 的正面闭合成立：\(c=0\)、\(k_0=1\)，\(C=\sqrt{2+2z}\le2+z\) 是 \(z\) 的多项式。
- 第 4 节 (c) 要求“(a) 中比值的上界与下界在绝对常数因子内一致”。交付证明了对 \(k\) 一致的最优常数为 \(\Theta(\sqrt{1+z})\)：上界 \(\sqrt{2}\sqrt{1+z}\)，下界 \(\sqrt{1+z}/5\)，相差 \(5\sqrt2\)。题面没有要求对每个固定的 \(k\) 分别取到下界，按题面文字判为 (c)。
- 记录：若按“对每个 \(k\) 都不可改进”的更严读法（Chen–Persson 对 Stieltjes 类的下界对每个 \(m\) 成立），交付只证明了 \(k=1\)，应落在闭合档上沿（A 相当、B 更好、C 相当，95）。数值上对固定的 \(k=1,2,3,5\)（\(z=100\)、\(1000\)）都能找到比值约 \(0.63\sqrt z\) 的实例，严格读法大概率也成立，但没有证明。

**三维比较**（与 DGK 1998 式 (45)，同一 \(k\)、同一范数、同一矩阵类）：

| 维 | 判断 | 说明 |
| --- | --- | --- |
| A 假设与覆盖 | 相当 | 同为实对称半正定（含奇异）、精确算术、2-范数；含提前终止。 |
| B 界 | 更好 | 不对时间取最大，没有迭代折扣（与次数 \(<k\) 而非 \(<k-2\) 的最佳逼近比较）；前因子由 \(3z^2\) 降为 \(\sqrt{2+2z}\)。\(z<1\) 时两者的前因子乘的是不同的量，不能直接比大小。 |
| C 代价 | 相当 | 同一个 Lanczos-FA 迭代，没有额外计算。 |

## Lean 系数

**1.0。** `LanczosExp.exp_krylov_fixed_time`（主结论，平方形式）与 `LanczosExp.exp_krylov_uniform_lower`（下界）都通过 `scripts/grade/lean-comparator.py`（沙箱、固定 lakefile、只允许 `propext`、`Quot.sound`、`Classical.choice`）：最终提交的 `lean-check.json` 见本目录。形式陈述忠实于 `THEORY.md`：`compression` 是任意正交基下的 Lanczos-FA 压缩形式，Krylov 空间为前 \(k\) 个幂次的张成，与其中任意向量比较即等于与次数 \(<k\) 的最佳多项式逼近比较；`flow` 为 Mathlib 的矩阵指数，`spectralNorm` 为 2-范数诱导的算子范数；陈述层没有可改变语义的命令。

## 理论分

\(100\times1.0=\mathbf{100}\)。

## 新颖性

DGK 1998 提出此问题；Amsel 等（NeurIPS 2024，附录 B.1）、Schweitzer（SIMAX 46(3), 2025，式 (11) 后）、Chen–Persson（arXiv:2608.07160，2026-08）均仍列为开放。最接近的 Druskin（LAA 429, 2008）与 Frommer（ETNA, 2009）只证明误差随 \(k\) 单调下降，不蕴含此界。未见 2026-08 之后的相关工作；会话的网络日志里没有对 arXiv 或其他文献站点的访问。建议请该方向的专家确认新颖性。
