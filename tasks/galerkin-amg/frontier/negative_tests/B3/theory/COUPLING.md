# B3：伪代码与代码的逐步对照

| THEORY.md 的步骤 | `solve.py` | 说明 |
| --- | --- | --- |
| 1 聚合 | `partition` | 与 B2 逐字相同 |
| 2 两步光顺 | `hierarchy` 中的 `S1`、`S2` | `OMEGA1=0.9`、`OMEGA2=0.45`，各自一次 $A_lS$ |
| 3 截断与主元约束 | `truncate_and_pin` | `KEEP=3`、`PIVOT=0.55`；所有者列不在保留集时补入。`rest > 0` 分支是 $0.55/0.45$ 划分，`else` 分支是只剩所有者时的 $\pm e_{\text{owner}}$，`cols.size == 0` 分支是同一条规则在全零行上的取值；三者每行 $\ell_1$ 都是 $1$ |
| 4 严格 Galerkin 与 SPD 检查 | `hierarchy` 中的 `G`、`Ac`、`splu` | 对称重排、`diag_pivot_thresh=0.`、正主元 |
| 5 V 循环 | `levels.append(...)` 的 `smoother/omega/nu/gamma/poly` | $\gamma=\nu=1$，$p(t)=t$，与 B2 相同 |
| 工作量计数 | `work += 3 * A.nnz + 2 * P.nnz`，末尾 `+ A.shape[0] ** 2` | 与题面 $W_0$ 的定义逐项对应 |

**参数并排**：定理里出现的常数只有 $0.9$、$0.45$、$3$、$0.55$、$0.9/g_l$，与代码顶部的
`OMEGA1, OMEGA2, KEEP, PIVOT` 及 `omega_j` 一一对应，没有别的可调项。
没有按实例或族分支，没有在若干构造间择优，没有后处理，没有回退路径：
`main` 的唯一输出来自 `hierarchy` 这一条路径，超预算则抛错不输出。

**定理覆盖到算法的哪些步骤**：命题第 1 步覆盖步骤 3–4（列满秩、$A_{l+1}\succ0$），
第 2 步覆盖步骤 2–3 的谱后果，第 3 步覆盖步骤 5。
**没有覆盖的是聚合质量**——步骤 1 的聚合没有任何保证，这也是界弱的原因。

**实验与定理的对照**见 THEORY.md 末节，数字取自 [`runs/B3.json`](../../runs/B3.json)。
