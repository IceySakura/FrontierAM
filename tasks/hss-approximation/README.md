# hss-approximation：黑盒矩阵向量乘下的层次半可分矩阵（HSS）逼近

面向**实验 + 理论双考**的新题（候选题，暂不上主榜）。

**试跑（2026-12-01–02，6 小时迭代，参照 50，private 72 例 `r2` 锚点 \(W=0.4505, U=2.0354\)，\(E<W\) 记 \(100-50E/W\)；旧 `r1` 锚点 \(W=0.6761\) 留档）**：
- **GPT-6.2 Sol**：**69.9 / 100**（`r1` 下 75.8）= (程序 64.9，\(E=0.3166\) + 理论 75.0，显式贪心最坏比精确 \(2L-1\)，完整 Lean 75 × 1.0) / 2，用时 41 分钟。
- **Claude Opus 5.5**（第 2 次尝试）：**63.1 / 100**（`r1` 下 70.0）= (程序 58.7，\(E=0.3722\) + 理论 67.5，秩 \(\le3k\) 构造证精确 \(2L-1\)/并列 \(2L\)，忠实陈述 + 关键引理 Lean 75 × 0.9) / 2，用时 179 分钟。（第 1 次因 AIHub 项目 429 预算耗尽中断，未测。）
- **DeepSeek-Flash**：**24.9 / 100**（`r1` 下 33.1）= (程序 49.8，\(E=0.4584\) + 理论 0.0，声称 Rademacher 素描版 T13 但在精确 HSS/低秩矩阵上因离散降秩严格不成立，且 Lean 仅为空壳标量归纳) / 2，用时 56 分钟。
- 两者理论结论均独立得到并与 2026-11-27 Zenodo 预印本（Fang）重合，按预登记规则计；`r2` 强参照调参记录见 `references/r2/SELECTION.md`，完整对比见 `analysis/DESIGN.md` 第 5 节。

## 题目背景

给定隐式实矩阵 $A \in \mathbb{R}^{N \times N}$（$N = 2^{L+1} k$，深度 $L \ge 1$，叶块大小 $2k$），仅通过黑盒矩阵向量乘预言机 $v \mapsto Av$ 与 $w \mapsto A^\top w$，求秩-$k$ 层次半可分矩阵 $B \in \operatorname{HSS}(L,k)$ 以最小化 $\|A - B\|_F^2$。

- **核心文献与参照**：Amsel, Chen, Duman Keles, Halikias, Musco, Musco, Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, **SIAM J. Matrix Anal. Appl. 47(2), 586–621 (2026)**（[arXiv:2505.16937](https://arxiv.org/abs/2505.16937)），以及 Levitt & Martinsson（SISC 46(3), 2024）。
- **实验部分**：`versions/v1/workspace/task/problem.md`。按精确 matvec 查询预算 $Q$ 计价（覆盖深度无关紧预算 $O(k)$ 与中等预算 $O(kL)$ 两档），6 类科学计算与结构化困难族（`banded_inv`、`schur_grid`、`bie_kernel`、`matern_kernel`、`noisy_hss`、`adversarial_coupled`），以数学严格的逐例下界 $E_{\mathrm{LB}}(A) \le E_{L,k}(A)$ 锚定 100 分、人类最强黑盒参照（Levitt–Martinsson 2024 + SVD 基，Amsel 等第 5 节）锚定 50 分、全局秩-$k$ 弱参照锚定 0 分。
- **理论部分**：`versions/v1/workspace/task/THEORY_PROBLEM.md`。独立按 0–100 计分（Amsel 等定理 13/6/12 为唯一参照，涵盖 *Open Problems in NLA* `OP-00177` 深度无关 $O(k)$ 查询与 `OP-00176` 常数因子准最优性），带预登记平凡清单、强弱分带与 Lean 4.35 形式化系数。

## 目录结构

- `analysis/DESIGN.md`：设计方案、M2 余量关卡记录
- `analysis/THEORY_DRYRUN.md`：理论细则的 9 份假想答卷试评
- `versions/v1/`：题面、生成器（`generation/hss_core.py`、`generate.py`）、三层数据（`data/{samples,public,private}`，后两者仅存于内网仓库）、Lean 封装与样例工具
- `references/r1/{weak,strong}/`：弱参照与强人类参照实现
- `solutions/`：试跑提交与评审记录
