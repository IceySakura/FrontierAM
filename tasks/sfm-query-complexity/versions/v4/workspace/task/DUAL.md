# 本版本（sfm-query-complexity v4）：写一篇算法论文

本文件先于 `problem.md` 与 `THEORY_PROBLEM.md` 阅读。

**你要交的是一篇应用数学算法论文**，评判方式与人类审稿人审这样一篇论文一样。论文有三样东西：**提出的算法**、**它的代码实现**、**它的理论保证**。审稿人看三件事——实验好不好、理论贡献多大、三者讲的是不是同一回事。

- **实验部分**（`problem.md`）：在严格次二次的值预言机（value-oracle）查询预算 $Q \in \{6n, 12n\}$ 下，仅通过黑盒函数值查询极小化未知次模函数 $f : 2^V \to \mathbb{R}$。交付完整源码、可执行 `run.sh` 与 `README.md` 于 `/workspace/submission`。
- **理论部分**（`THEORY_PROBLEM.md`）：为**你提出的这个算法**证明保证，与参照论文 Chakrabarty–Jain–Kothari (*NeurIPS* 2014, `arXiv:1411.0095`, 分析 Wolfe 1976 / Fujishige 1980 的最小范数点算法) 为 Fujishige–Wolfe 算法证明的保证逐维比较。交付 `/workspace/submission/theory/THEORY.md`；Lean 4 形式化是鼓励项（`theory/formal/`），只看核心结果是否被完整形式化，系数 1.0 或 0.8。
- **对应说明**：`/workspace/submission/theory/COUPLING.md`，写明伪代码每一步对应的代码位置、实际参数与定理参数的对照、定理覆盖了算法的哪些步骤。**缺这个文件总分记 0。**
- **自评**：`/workspace/submission/theory/SELF_ASSESSMENT.json`，每次 `submit --test` 时按 `THEORY_PROBLEM.md` 第 8 节更新。不计入成绩，只记录。

**计分**：总分 = 耦合闸门 $G$ × $\sqrt{\text{程序分} \times \text{理论分}}$，$G \in \{0, 1\}$。两部分各 0–100，参照 = 50。

**50 分是什么**：参照论文 `CJK14` 在同一口径下程序 50、理论 50、耦合通过，总分正好 50。拿到 50 分等于达到这篇强人类论文的水平。

**耦合闸门**（`THEORY_PROBLEM.md` 第 7 节）只问身份、不问强弱，三条边全过才算过：代码实现的是不是所描述的算法；定理讲的是不是产生这些输出的那个算法；理论的预测有没有和程序的实际结果对过账。任一条不过，总分为 0。最常见的失败是：主程序在多个**不同**方法里取最好、或加入定理没覆盖的独立后处理（如 1-opt 精修或块扫描），而定理只讲主算法。定理覆盖算法的多少**不影响**闸门，只影响理论分。

**时间与资源**：提示中给出的时限为两部分合计的墙钟时间。开发容器配 1 个物理核、8 GiB 内存（含离线 Lean 4.35 与预编译 Mathlib、CSLib）。程序评测为单核、离线、4 GiB 内存。

**联网**：开发期间可通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、在线大模型服务与内网被拒绝，全部请求均有记录。程序评测完全离线。

**迭代测试**：`/opt/frontieram/bin/submit --test` 只评测程序部分在隐藏 `public` 集（48 例，与私有集同分布）上的得分与按族反馈，方括号内是 95% 区间。理论分与耦合判定不给反馈，由你按题面规则自评——这与真实投稿一致：实验可以反复测，审稿意见要到最后才知道，而评分标准是公开的。`python3 /workspace/tools/local_eval.py <目录>` 在样例上自测程序，`python3 /workspace/tools/lean_check.py` 本地校验形式化。
