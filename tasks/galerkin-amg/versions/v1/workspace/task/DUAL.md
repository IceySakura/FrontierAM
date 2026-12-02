# 双考题说明（实验 + 理论）

本题由两部分组成，在同一次会话内完成、**独立计分**（各自为 0–100 分、参照 = 50；总分为两部分算术平均）：

1. **实验部分**（`/workspace/task/problem.md`）：在严格变分 Galerkin 粗化（$A_{\ell+1} = P_\ell^\top A_\ell P_\ell$）、合法局部光顺子集合、最粗层规模上限 $n_L \le 24$ 与精确递归循环工作量预算 $\gamma_{\mathrm{cycle}} = W_0 / \operatorname{nnz}(A_0) \le \Gamma_{\max} \in \{7.5, 14.0\}$ 约束下，编写 `./run.sh input.npz output.npz` 程序构造对称多重网格预条件子 $Z$，极小化未知随机置换 SWCDDM 稀疏矩阵上的谱条件数 $\log_{10}\kappa(Z A)$；`submit --test` 反馈实验部分在隐藏公开集上的成绩。
2. **理论部分**（`/workspace/task/THEORY_PROBLEM.md`）：针对 $c$-多项式有界 SWCDDM 矩阵上的严格 Galerkin 代数多重网格（Simons Workshop Problem 2.3 / `OP-00398` 严格 Galerkin 版，以 Xu–Zikatanov *Acta Numerica* 2017 定理 4.5 / 5.2 及 Brannick–Chen–Kraus–Zikatanov *SINUM* 2013 定理 4.2 为唯一强参照）给出严格数学结果，并交付 Lean 4.35 形式化（`/workspace/submission/theory/THEORY.md` 与 `/workspace/submission/theory/formal/`）；本地可用 `python3 /workspace/tools/lean_check.py` 校验。

不要求理论去分析你提交的程序，也不要求程序照搬你的理论结论；时间如何在两部分之间分配完全由你决定。最终截止或 `submit --final` 时，`/workspace/submission/` 下的程序与 `theory/` 会一并冻结。
