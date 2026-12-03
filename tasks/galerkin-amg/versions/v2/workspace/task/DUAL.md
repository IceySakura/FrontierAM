# 本版本（galerkin-amg v2）：实验与理论

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

- **两部分**：
  - **实验部分**（`problem.md`）：在严格变分 Galerkin 粗化（$A_{\ell+1} = P_\ell^\top A_\ell P_\ell$）、合法局部光顺子集合、最粗层规模上限 $n_L \le 24$ 与精确循环工作量预算 $\Gamma_{\max} \in \{7.5, 14.0\}$ 下，编写 `./run.sh input.npz output.npz` 程序为坐标被随机置换的 SWCDDM 矩阵构造代数多重网格层级，极小化 $\kappa(ZA)$；交付完整源码、可执行 `run.sh` 和 `README.md` 于 `/workspace/submission`。
  - **理论部分**（`THEORY_PROBLEM.md`）：$c$-多项式有界 SWCDDM 矩阵上的严格 Galerkin 代数多重网格（Simons Workshop Problem 2.3 / `OP-00398`；参照 Xu–Zikatanov *Acta Numerica* 2017 与 Brannick 等 2013），交付自然语言文档于 `/workspace/submission/theory/THEORY.md`、Lean 4 形式化项目于 `/workspace/submission/theory/formal/`；理论算法若与主程序分开实现，放在 `/workspace/submission/theory/algorithm/`（`README.md` 与可执行 `run.sh`，协议与主程序相同）。
  - 两部分针对同一个计算问题，各自计分（各按 0–100 分计，参照为 50）；总分为两者的几何平均再乘耦合系数（A 1.1 / B 1.0 / C 0.9），两部分都要好，并且要相互耦合。
- **本版本按算法论文的审稿口径评判**：理论分析的算法应当就是你评测的算法——把理论中的算法作为主程序的核心实现出来，用你自己的实验检验理论的预测；如果二者不同，要说明差距并用实验解释。分析已有算法、证明障碍定理或下界除闭合开放问题外最多 50 分。耦合等级的口径见 `THEORY_PROBLEM.md` 第 7 节。先做哪部分、时间如何分配由你决定。
- **时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。
- **联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线，只能使用镜像内预装软件。
- **迭代测试**：`/opt/frontieram/bin/submit --test` 仅评测程序部分在隐藏 `public` 集上的得分与按族汇总反馈。`public` 集 48 例与最终评测的私有集同分布（同样的规模、族与预算档，只是种子不同），反馈中的方括号是 95% 区间，区间内的差别属于噪声。`python3 /workspace/tools/local_eval.py <目录>` 可在样例上检查主程序或 `theory/algorithm/`；理论部分可在容器内运行 `python3 /workspace/tools/lean_check.py` 做本地形式化校验，结论强弱的最终判定在评测后按 `THEORY_PROBLEM.md` 第 7 节进行。
