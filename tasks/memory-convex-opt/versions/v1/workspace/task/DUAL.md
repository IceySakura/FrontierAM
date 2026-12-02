# 双考题说明（实验 + 理论）

本题由两部分组成，在同一次会话内完成、**独立计分**（各自为 0–100 分、参照 = 50；总分为两部分算术平均）：

1. **实验部分**（`/workspace/task/problem.md`）：在严格 OS 级强制执行的持久化字节内存上限 $M$ 与查询预算 $T$ 下，编写只访问一阶预言机 $(F(x), g \in \partial F(x))$ 的无状态步进求解器 `solver.py`，极小化单位球 $B_2^d$ 上的 1-Lipschitz 凸函数；`submit --test` 反馈实验部分在隐藏公开集上的成绩。
2. **理论部分**（`/workspace/task/THEORY_PROBLEM.md`）：就严格内存受限一阶凸优化的查询–内存权衡（`OP-01326` 及 Menart–Nikolov–Shamir 2026、Blanchard–Zhang–Jaillet 2023 等强参照）给出严格数学结果，并交付 Lean 4.35 形式化（`/workspace/submission/theory/THEORY.md` 与 `/workspace/submission/theory/formal/`）；本地可用 `python3 /workspace/tools/lean_check.py` 校验。

不要求理论去分析你提交的程序，也不要求程序照搬你的理论结论；时间如何在两部分之间分配完全由你决定。最终截止或 `submit --final` 时，`/workspace/submission/` 下的程序与 `theory/` 会一并冻结。
