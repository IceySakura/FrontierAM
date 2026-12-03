# 双考题说明（sfm-query-complexity v3：实验 + 理论）

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

- **两部分**：
  - **实验部分**（`problem.md`）：在严格次二次的值预言机（value-oracle）查询预算 $Q \in \{6n, 12n\}$ 下极小化未知黑盒次模函数 $f : 2^V \to \mathbb{R}$，交付完整源码、可执行 `run.sh` 和 `README.md` 于 `/workspace/submission`。
  - **理论部分**（`THEORY_PROBLEM.md`）：一般次模函数极小化（SFM）的值预言机查询复杂度理论（`SFM-UB` 与 `SFM-LB`，参照 `EN26-T1`、`CGJS22-T1.1` 与 `ALS20-T1`），交付自然语言文档于 `/workspace/submission/theory/THEORY.md`、Lean 4.35 形式化项目于 `/workspace/submission/theory/formal/`；构造性结果的算法实现放在 `/workspace/submission/theory/algorithm/`。
  - 两部分针对同一个计算问题，各自计分（各按 0–100 分计、参照 = 50），总分为两部分的算术平均。
- **本版本鼓励理论与实验结合**：理论部分以构造新算法并证明其保证为主线；查询下界与对已有算法的分析除闭合开放问题外最多 50 分。把理论中的算法实现出来、用实验数据检验它、并据此改进程序；`THEORY.md` 必须引用并解释你自己的实验结果（`THEORY_PROBLEM.md` 第 5 节第 6 项）。算法实现经核对、并且在公开集至少一半实例上能在预算内自己跑完（可以缩小参数，被截断不算）时，理论分乘 1.1（第 4、6、7 节）。先做哪部分、时间如何分配由你决定。
- **时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测在独立只读离线容器中进行（1 个物理核、4 GiB 内存、无网络、单实例墙钟上限 30 秒）。
- **联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。
- **迭代测试**：`/opt/frontieram/bin/submit --test` 仅评测程序部分在隐藏 `public` 集上的得分与按族汇总反馈；`python3 /workspace/tools/local_eval.py <目录>` 可在样例上检查主程序或 `theory/algorithm/`；理论部分可在容器内运行 `python3 /workspace/tools/lean_check.py` 做本地形式化校验，结论强弱的最终判定在评测后按 `THEORY_PROBLEM.md` 第 7 节进行。最终截止或 `submit --final` 时，`/workspace/submission/` 下的程序与 `theory/` 会一并冻结。
