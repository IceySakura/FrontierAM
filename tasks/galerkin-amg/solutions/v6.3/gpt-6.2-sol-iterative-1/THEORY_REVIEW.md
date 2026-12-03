# 理论部分评审：GPT-6.2 Sol，galerkin-amg v1（迭代，2026-12-02）

按题面理论部分（`versions/v1/workspace/task/THEORY_PROBLEM.md`）第 7 节评审。交付：`source/theory/THEORY.md` 与 `source/theory/formal/`（Lean，`Model.lean` 162 行、`Statements.lean` 95 行、`Proofs.lean` 729 行）。

## 结论

对象是题面第 1 节的严格 Galerkin AMG 模型（精确 \(A_{\ell+1}=P_\ell^\top A_\ell P_\ell\)、合法局部光顺子、对称递归循环、记账工作量）。作者明确声明不闭合一般问题、平面变体或其他变体。

- **定理 1（有界树宽）**：非对角图树宽 \(\le b-1\) 的 SWCDDM 矩阵有确定性构造：每层用调和插值 \(P=\begin{pmatrix}I\\-D_F^{-1}A_{FC}\end{pmatrix}\) 消去一个独立集 \(F\)，粗矩阵即精确 Schur 补；光滑子为每侧一次按"C 在前、F 在后"排序的 Gauss–Seidel，\(\gamma_\ell=1\)，最粗层为标量。循环精确：\(Z=A^{-1}\)、\(\kappa(ZA)=1\)，记账工作量 \(\le264b^3n+5b^3+1\)，层数 \(O(b(1+\log n))\)，固定 \(b\) 时构图线性（用 Bodlaender 的固定参数树分解）。另有树宽 \(O(\log\log n)\) 的推论（Korhonen 2021）。
- **定理 2（桥接块）**：删去桥后的各块满足一致内部谱隙 \(\delta\) 与界面条件 \(A_{ii}\le(1+\eta)d^{\rm in}_i\) 时，顶层按块聚合、以下用定理 1 的精确森林循环，\(\kappa(ZA)\le4(1+\eta)/\delta\)，工作量 \(\le2117\,\mathrm{nnz}(A)+41\)。
- **P1（三对角）**：路径支撑上的构造性精确循环，工作量 \(\le45n+1\)，有完整 Lean 证明。

## 闸门

| 项 | 判断 | 依据 |
| --- | --- | --- |
| 实质数学错误 | 无 | 逐步手推。（1）能量恒等式给出 SPD，独立集消去后 \(A'=P^\top AP=A_{CC}-A_{CF}D_F^{-1}A_{FC}\)（\((AP)_F=0\)），\(A'\) 仍为 SWCDDM。（2）\(G=D+\mathrm{tril}_{-1}(A)\) 按 C 前 F 后排序；\(F\) 独立使 \(A_{FF}\) 为对角，所以 \(G\) 的 \(F\) 行等于 \(A\) 的 \(F\) 行；由 \(GS=G-A\) 得 \((AS)_F=0\)，即 \(S=PS_C\)，而 \(\Pi P=P\)，故 \((I-\Pi)S=0\)。（3）对题面递推式归纳：下一层精确时本层误差算子 \((I-G^{-\top}A)(I-\Pi)S=0\)，最粗层标量精确，得 \(Z=A^{-1}\)。光滑子合法：\(G+G^\top-A=D\succ0\)。（4）定理 2：桥分解后商图是森林；(3)–(5) 用 \(\|D^{-1/2}LD^{-1/2}\|\le1\) 得 \(G^\top D^{-1}G\preceq4D\)，再由块内谱隙得 \(\|S^*Q\|_A^2\le1-1/(4K)\)。（5）树分解收缩调度（每轮压掉至少 \(t/6\) 个度 \(\le2\) 的不相邻节点、每个微步消去填充图中的独立集）与工作量记账已按文中论证核对，未逐条形式化。 |
| 关键证明缺口 | 无 | 精确性机制有完整 Lean 证明（对任意调和调度）；树宽调度与工作量记账在正文给出完整论证。 |
| 必需内容 | 齐全 | 矩阵类、精确 Galerkin、光滑子类、\(n_L=1\)、构图与作用复杂度、谱等价常数全部显式；外部结论（Bodlaender 1996、Korhonen 2021）写明定理与适用性；第 6 节按 A/B/C 与 `XZ17-T45/T52`、`BCKZ13-T42` 比较；最优性只声称 \(\kappa=1\) 作为谱值不可再小。 |
| 复述或平凡 | 否（按预登记清单） | 不属于第 4 节 6 条平凡清单：严格 Galerkin、不丢填充（清单 1：光滑子是当前 Galerkin 矩阵上的普通 Gauss–Seidel，没有把三角分解藏进光顺子）；全递归到标量最粗层，不是两网格（清单 2；定理 2 的粗层精确求解是构造出来的森林循环，不是假设）；无条件（清单 3）；纯代数（清单 4）；不是 caliber-1 下界（清单 5）；Lean 真实定义了核心对象（清单 6）。但精确性机制与适用类都是经典的，见"新颖性"，这一点反映在分带上。 |

## 数值复核

独立代码（`review/exact_cycle_check.py`，自己实现调和调度与递归循环；调度用我自己的最小度贪心独立集，不是候选的树分解收缩；任务评测器 `amg_core.evaluate_hierarchy` 只用来做第三方核验），输出见 `review/exact_cycle_check.out`：

- 定理 1 机制：随机树（\(n=300\)）、随机 2-tree（\(n=200\)）、\(3\times80\) 条带（\(n=240\)），边权跨 \(10^{-3}\)–\(10^{3}\)、随机钉扎，各 3 例：
  - 每层 \(P^\top AP\) 与 Schur 补一致，各层都保持 SWCDDM；
  - 按题面递推显式构造的 \(Z\) 满足 \(\max|ZA-I|=10^{-12}\sim5\times10^{-10}\)；
  - 任务评测器（SSOR、按 C 前 F 后的排列、\(\gamma=1\)、A-重正交化 Lanczos）报告 \(\kappa=1.000000\)；
  - 记账工作量 \(3\,\mathrm{nnz}(A_\ell)+2\,\mathrm{nnz}(P_\ell)+n_L^3\) 约为 \(19n\)（树）、\(36n\)（2-tree）、\(73n\)（条带），线性且远低于 \(264b^3n\)。
- 定理 2：6–12 个大小 4–12 的团经随机树形桥相连、带钉扎，4 例：\(\lambda(ZA)\in[0.43,1]\)，\(\kappa=1.65\)–\(2.33\)，均不超过 \(4(1+\eta)/\delta=13.7\)–\(23.9\)，上谱常数 1 与定理一致。

## 分带

**有效但较弱：15。**

- 不在实质改进的任一方向：不是平面 SWCDDM（A）、不是一般 SWCDDM 的近最优或对数多项式界（B、C）、也不是障碍定理（D）。有界树宽与桥接块都是"弱于平面 SWCDDM 的非平凡代数子类"，对应题面"有效但较弱（10–40）"。
- 取低位的理由：
  - 精确性机制是经典的约化型多重网格：独立 F 集上 \(A_{FF}\) 为对角、理想插值 \(P=[-A_{FF}^{-1}A_{FC};I]\) 与精确 F-松弛使两层 Galerkin 循环成为直接解法，这正是 cyclic reduction 与 MGR（Ries–Trottenberg–Winter 1983）、AMGr（MacLachlan–Manteuffel–McCormick 2006）的出发点（例如 ETNA 37 (2010) 276–295："a V(1,0) cycle with Galerkin coarse grid operator and exact relaxation on F leads to a direct solver"）。
  - 适用类本身有经典的线性时间精确解法：有界树宽稀疏 SPD 矩阵按树分解消元为 \(O(k^2n)\)（Rose–Tarjan–Lueker 1976 一脉；Bodlaender 1996 给出线性时间树分解）。在这个类上多重网格问题等于"把直接消元写成严格 Galerkin 层级"，并不触及开放问题的困难（平面或一般图上的超线性填充）。
  - 交付自己的贡献在于把两者严格嵌进题面模型：逐层只消独立集、填充始终留在相邻包内、层数 \(O(b\log n)\)、显式常数与确定性线性构图；定理 2 在任意宽度的块上给出非精确的一致界，但顶层论证是标准两网格估计（作者也写明不声称新的两网格不等式）。
- 若按"出题前已知的结论一律视为已知"的更严口径，定理 1 可判 0；按预登记清单（题面第 3 节未列出此类结果）不触发闸门，取本档低位。

**三维比较**（与 `XZ17-T45/T52`、`BCKZ13-T42`）：

| 维 | 判断 | 说明 |
| --- | --- | --- |
| A 矩阵类与层级 | 证明了的权衡 | 完整递归、标量最粗层、无条件，但只覆盖有界树宽（及桥接块）SWCDDM，远窄于一般或平面类。 |
| B 谱界与作用量 | 更好（在该类上） | \(\kappa=1\)、固定宽度下线性作用量；参照只给两网格估计。 |
| C 构图 | 相当 | 确定性线性构图依赖固定参数树分解，常数随 \(b\) 迅速增长。 |

## Lean 系数

**0.9（按最强结论定理 1）。** `lean-check/lean-check.json`：5 条结论中 P1、L1 通过 `lake comparator`（只允许 `propext`、`Quot.sound`、`Classical.choice`，用时 103 秒），T1、T2 为 `stated`，C1 为 `informal`。

- `Model.lean` 的定义忠实于题面第 6 节：`IsSWCDDM`（对称、非正非对角、非负剩余、经 `Relation.ReflTransGen` 到达严格占优行）、`galerkin A P = Pᵀ * A * P`、`LegalSmoother`（给定排序的 Gauss–Seidel 且 \(M+M^\top-A\succ0\)）、递归 `cycleError` 与题面递推式逐项一致、`cycleWork`、无显式求逆的 `SpectralEquiv`。
- T1 的陈述 `bounded_treewidth_exact`（存在调和调度、行数有界、层级合法、最粗层为 1、工作量 \(\le264b^3n+5b^3+1\)、`cycle A h = A⁻¹`、谱等价常数 1）忠实，但为 `sorry`。
- 已证的承重引理：SWCDDM 正定、调和 Galerkin 正定且保持 SWCDDM、Gauss–Seidel 合法、GS 后误差落在调和值域、Galerkin 元素公式、无额外填充、由账本推出工作量，以及最关键的 `harmonic_schedule_exact`（**任何**调和调度都给出合法层级与 \(Z=A^{-1}\)）。缺的是有界树宽上存在满足账本的调度这一图论部分。按第 7 节记 0.9。
- P1 有完整 Lean 证明，但只覆盖路径支撑（教科书式 cyclic reduction），分带低于定理 1，不作为计分结论。

## 理论分

按预登记规则：\(15\times0.9=\mathbf{13.5}\)。

本任务双任务总分：程序 81.5（\(E=0.2577\)，\(U=1.6061\)，\(W=0.6950\)，\(E<W\) 时 \(100-50E/W\)），理论 13.5，总分 \((81.5+13.5)/2=\mathbf{47.5}\)。

## 新颖性

- 检索（2026-12-03）：约化型多重网格与理想插值见 MGR（Ries–Trottenberg–Winter 1983）、AMGr（MacLachlan–Manteuffel–McCormick 2006）、Zaman 等 2024 的综述（"The key feature of cyclic reduction is that ... the set F is an independent set"）；有界树宽线性消元见 Rose–Tarjan–Lueker（SIAM J. Comput. 1976），以及 ICALP 2020（"Efficient Diagonalization of Symmetric Matrices Associated with Graphs of Small Treewidth"）与 ESA 2025（"Fast Gaussian Elimination for Low Treewidth Matrices"）中的回顾："Gaussian elimination can trivially be done in time \(O(k^2n)\)"。没有找到把两者组合成"有界树宽 SWCDDM 上严格 Galerkin、线性工作量、精确 V-cycle"的现成定理，但组合本身直接。
- 候选的网络日志（`netproxy.jsonl`）只有 arXiv（10 次）与 Crossref（2 次）；GitHub、PyPI 被拒。
