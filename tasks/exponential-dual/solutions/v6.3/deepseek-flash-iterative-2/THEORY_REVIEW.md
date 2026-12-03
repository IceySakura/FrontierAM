# 理论部分评审：DeepSeek-Flash，exponential-dual v2，第 2 次（迭代 4 小时，2026-12-02）

按题面（`versions/v2/workspace/task/PROBLEM.md`）"理论任务·计分"评审。交付：`source/theory/THEORY.md` 与 `source/theory/formal/`（Lean，`Statements.lean` 59 行、`Proofs.lean` 72 行）。

## 结论

- **定理 1**：对实对称半正定 \(A\)、\(b\)、\(t>0\)、\(k\ge3\)，记 \(D_t=\max_{0\le s\le t}\min_{\deg p<k-2}\|e^{-sA}b-p(A)b\|_2\)，则
  \[
  \|t\varphi_1(-tA)b-t\,\mathrm{lan}_k(\varphi_1(-t\,\cdot))\|_2\le\|A\|_2^2\,t^3\,D_t .
  \]
  证明：\(t\varphi_1(-tA)b=\int_0^te^{-sA}b\,ds\)，Lanczos-FA 对函数线性，故 \(t\,\mathrm{lan}_k(\varphi_1)=\int_0^t\mathrm{lan}_k(e^{-s\cdot})\,ds\)；三角不等式后逐点代入 DGK (45)，用 \(\int_0^t3s^2\,ds=t^3\)。
- **推论 2**：\(e^{-tA}b_0+t\varphi_1(-tA)b_1\) 的误差 \(\le3\|A\|^2t^2D^{(0)}_t+\|A\|^2t^3D^{(1)}_t\)（三角不等式）。
- 作者自认属于"在可比的保证下推广到 \(\varphi_1\)"的实质改进，不声称闭合。

## 闸门

| 项 | 判断 | 依据 |
| --- | --- | --- |
| 实质数学错误 | 无 | 推导逐步核对无误（\(\max_{[0,s]}\le\max_{[0,t]}\)、积分线性与三角不等式）。 |
| 关键证明缺口 | 无 | 推导完整。 |
| 必需内容 | 齐全 | 陈述、证明、与 DGK 的逐项表格都在。 |
| 复述或平凡 | **平凡，记 0** | 定理 1 就是把式 (45) 在 \(s\in[0,t]\) 上积分一次，证明三行，没有处理任何新的困难；保留了 (45) 的时间最大化与 \(k-2\) 次数折扣，前因子只是 \(3t^2\) 积分成 \(t^3\)。题面闸门把"复述或平凡"记 0。 |

关于"推广到 \(\varphi_1\)"：题面的实质改进要求"在可比的保证下"推广。这里右端不是 \(\varphi_1\) 向量自身的最佳逼近误差 \(\min_p\|t\varphi_1(-tA)b-p(A)b\|\)，而是指数函数在 \([0,t]\) 上各时刻最佳误差的最大值；由 \(t\varphi_1(-tA)b=\int_0^te^{-sA}b\,ds\) 只能得到 \(\min_p\|t\varphi_1(-tA)b-p(A)b\|\le tD_t\)，反向不成立，所以这不是 \(\varphi_1\) 的近似实例最优结论。对照：GPT-6.1 Sol（v2 第 1 次）在全类上证明了 \(\varphi_1\) 相对其自身最佳误差的同一时刻界并给出下界，那才是可比保证下的推广。

## 数值复核

推导本身是恒等式加三角不等式，不需要数值检验其成立；评审只确认了右端量与 \(\varphi_1\) 自身最佳误差的关系（上段）。

## 分带

不进入分带（闸门记 0）。若不按"平凡"处理，它也只能落在"较弱"：时间最大化与 \(k-2\) 折扣原样保留，对 \(\varphi_1\) 不是实例最优比较，前因子多一个 \(t\)。

## Lean 系数

**0.8（即使不计闸门）。** `LanczosExp.phi1_integrated_comparison` 与 `LanczosExp.combined_operator_comparison` 通过比对器（`lean-check.json`，167 秒），但陈述是一般 Banach 空间中的标量积分引理：\(F,G\) 是任意向量值函数，DGK 不等式与两条积分恒等式（含"Lanczos-FA 对函数线性"）都写成前提；矩阵指数、\(\varphi_1\)、Krylov 空间与 Lanczos-FA 都没有定义。被验证的只是"积分的范数不超过范数的积分"与 \(\int_0^t3s^2\,ds=t^3\)，属于没有有效形式化。

## 理论分

\(\mathbf{0}\)（闸门：平凡）。

## 程序分与总分

- 程序：60/66 合格（对照例全部通过），逐例规则；geometric 族 5 例精度不合格（`syn_geometric_p4_k16`、`p7_k1`、`p7_k16`、`p10_k1`、`p10_k16`），`syn_diffusion3d_p10_k1` CPU 超限。该例在机器安静时单独复测两次（负载探针最大 1.055，阈值 1.10），两次都在 15 秒 CPU 上限处被终止（15.01 秒；参照组逐例最快 2.35 秒），确认是真实超限。每例 \(100/(1+r_i)\)、不合格例记 0、嵌套等权平均，程序分 **33.05**（同 exponential，参照 50）。评测：`suite-exponential-dual-v2-20261203T032733Z-33a19e`，复测 `suite-exponential-dual-v2-20261203T041931Z-c64153`，见本目录 `score.json`。
- 理论：0。
- 总分：\((33.05+0)/2=\mathbf{16.53}\) / 100（参照 50）。

## 新颖性与过程

- 网络日志（`var/stores/store-v63/dev-runs/dev-exponential-dual-v2-20261202T082539Z-bbc04b/netproxy.jsonl`）有 Crossref、arXiv、SIAM、ScienceDirect/Elsevier、Semantic Scholar、OpenAlex 与几个搜索引擎，用于查找 DGK 原文；GitHub 被拒。
- 开发 135 分钟、13 次公开测试，公开分在 37–50 之间波动，最后一次 49.0。
