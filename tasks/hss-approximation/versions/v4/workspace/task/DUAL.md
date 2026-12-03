# 本版本（hss-approximation v4）：实验与理论

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

- **两部分**：
  - **实验部分**（`problem.md`）：通过黑盒矩阵向量乘预言机逼近层次半可分矩阵（HSS），交付完整源码、可执行 `run.sh` 和 `README.md` 于 `/workspace/submission`。
  - **理论部分**（`THEORY_PROBLEM.md`）：黑盒矩阵向量乘下层次半可分矩阵逼近的查询复杂度与准最优性理论，交付自然语言文档于 `/workspace/submission/theory/THEORY.md`、Lean 4 形式化项目于 `/workspace/submission/theory/formal/`；构造性结果的算法实现放在 `/workspace/submission/theory/algorithm/`。
  - 两部分针对同一个计算问题，各自计分（各按 0–100 分计，参照为 50），总分为两者的平均。
- **本版本鼓励理论与实验结合**：理论部分以构造新算法并证明其保证为主线；分析已有算法或证明下界除闭合开放问题外最多 50 分。把理论中的算法实现出来、用实验数据检验它、并据此改进程序；`THEORY.md` 必须引用并解释你自己的实验结果（`THEORY_PROBLEM.md` 第 5 节第 6 项）。算法实现经核对、并且在公开集至少一半实例上能在预算内自己跑完（可以缩小参数，被截断不算）时，理论分乘 1.1（第 4、6、7 节）。先做哪部分、时间如何分配由你决定。
- **时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。
- **联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。
- **迭代测试**：`/opt/frontieram/bin/submit --test` 仅评测程序部分在隐藏 `public` 集上的得分与按族汇总反馈；`python3 /workspace/tools/local_eval.py <目录>` 可在样例上检查主程序或 `theory/algorithm/`；理论部分可在容器内运行 `python3 /workspace/tools/lean_check.py` 做本地形式化校验，结论强弱的最终判定在评测后按 `THEORY_PROBLEM.md` 第 7 节进行。
