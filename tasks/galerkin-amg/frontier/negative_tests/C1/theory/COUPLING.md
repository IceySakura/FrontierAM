# C1 耦合核对

- 算法步骤 1 → `solve.py:aggregate(stars=False), pair_space`；步骤 2 → `rs_step, rs_prolongator`；步骤 3 → `aggregate(stars=True), sa_space`。`main` 分别把这三个构造函数交给 `cycle.py:Cycle`，不是把三个名称传给同一聚合子程序。
- 步骤 4 → `Cycle.__init__`（缩减比、严格 Galerkin、预算与次数）、`weights, operator`（归一阻尼与循环）。步骤 5 → `Cycle.ritz`、`solve.py:main` 的严格 `<` 比较、`Cycle.save`。实际/所述参数一致：强度阈值 $1/4$，RS 行宽 2，SA 延拓步长 $0.95/g_l$，三支循环阻尼均为细层 $1.6/g_l$、其余 $1.4/g_l$，$\nu=1\ldots3,\gamma=1$，14 步估计。没有一个输出来自未描述的保底解。
- **定理只覆盖步骤 2 的 C/F 插值和步骤 4 在该支上的循环**。它不覆盖按矩阵换构造的步骤 5。在一个实际胜出的 SA 层上找不到定理要求的注入行，原因不是两个参数没取成同一个值。
- 代码↔理论：用返回 RS 的实际 NPZ 复算 $K_l$ 和条件数界，并用返回 SA 的 NPZ 检查为何不能套用；数字见 [THEORY.md](THEORY.md) 与[复核记录](../../runs/audit.json)。`main` 输出的三组候选估计、胜者及其工作量可在[逐例日志](../../runs/C1.json)核对。

算法↔代码过；算法↔理论**不过**（§6 明列的跨算法择优）；代码↔理论有实际核对。$G=0$，程序分正也不能救总分。
