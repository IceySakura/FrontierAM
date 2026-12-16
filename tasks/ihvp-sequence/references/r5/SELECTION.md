# ihvp-sequence v4 · r5 公开遴选（运行前登记）

目标是一个可独立拷贝的 CPU 强候选，**不注册、不替换正式锚点**。以下是
实测前的设计和淘汰规则。仅用 v4 的 smoke、两个公开样例服务和
`TASKS['ihvp-sequence-v4'].run_grader(..., split='public')` 的汇总返回。
整池的逐例文件只由平台落盘，不读取。无生成器、模型材料、榜单或私测。

## 路线和依据

1. R. C. Brower, T. Ivanenko, A. R. Levi, K. Orginos, *Chronological
   inversion method for the Dirac matrix in hybrid Monte Carlo*,
   Nucl. Phys. B 484 (1997), 353–374, [hep-lat/9509012](https://arxiv.org/abs/hep-lat/9509012)：
   用最近若干解张成的空间做最小化外推，或先外推再 CG。
2. P. F. Fischer, *Projection techniques for iterative solution of Ax=b
   with successive right-hand sides*, Comput. Methods Appl. Mech. Engrg.
   163 (1998), 193–204：利用连续右端的解空间投影；这里矩阵也会变化，
   因此只复用原向量，凡用当前算子的像都重新查询。
3. M. R. Hestenes & E. Stiefel, *Methods of conjugate gradients for
   solving linear systems*, J. Res. Natl. Bur. Stand. 49 (1952), 409–436；
   Y. Saad, M. Yeung, J. Erhel, F. Guyomarc'h, *A deflated version of
   the conjugate gradient algorithm*, SIAM J. Sci. Comput. 21 (2000),
   1909–1926：SPD 能量最小化与增广空间对照。

以下组合与参数是本次工程设计，并非上述论文报告的实现或成绩。主路线是
**先按时间顺序预测、后做联合投影**。预测使用最近的解、右端相关系数、
近几个右端的截断最小二乘或一阶外推；先在预测的残差上走普通 CG，
最后对新算子下的历史空间及本轮 Krylov 增量一次性做小型 Galerkin 修正。
若增量为 `s=x_j−x_i`，其像为 `r_i−r_j`，无须额外查询。用近期解窗口、
差分或末段修正作种子；不做 POD，也不对上一轮 Krylov 空间抽谐 Ritz 向量。
用对角归一化和小矩阵对称特征分解丢掉近相关方向。对照是直接按历史空间
做当前能量最小化、再在其 H 正交补上 CG，以及只用单个预测向量的热启动。
换阶段清空历史。公开样例可记录可见谱界、相邻 b 相关性、残差、曲率、
分步误差和开销，以检查投影、截断、时刻间分配和数值行为。

## 预设搜索与淘汰

- 序列预算为 `T*N` 个 HVP 向量；`N` 是随提交冻结的整数，不看时钟、
  吞吐量、机器、实例编号或截止时间。所有刷新、预处理、验算和迭代都计，
  一次 `d×k` 查询扣 k，`k≤64`。每步按剩余个数/剩余时刻向下取整，
  初始或换阶段允许乘 `c∈{1, 1.75, 2, 3, 4, 6, 8}`，为后续每步至少
  预留 `floor(N/2)`；可按可见谱界/预测残差限制冷启动额外份额。相对
  残差到 `1e−11`、曲率非正或数值退化可早停，未花的份额留在总预算内。
  不因速度动态改档。单进程、单线程、float64，优先仅用 NumPy。
- smoke 必须有效且 `E≤1e−18`。小样第一轮固定 `N=36`，两个样例都跑，
  至少包含单预测、联合投影、多向量正交补对照。窗口 `1/2/4/8`，
  预测为末解、右端相关、差分外推、右端最小二乘、当前 Galerkin；
  联合投影可保留全部或压缩为 `4/8/16` 个时间段，保留最近 `0/1/2` 段
  作下一步附加种子；相对截断 `1e−12` 至 `1e−6`。不用笛卡尔积：
  先按两例等权 E 淘汰，再只细化前两类的窗口、阶段倍率或投影时机，
  最多 16 个小样点（不含 smoke）。可在 `N=60/68` 复筛。
  同 E 优先较少查询、较小空间、配置名顺序。若数值异常则记录并淘汰。
- 整池选小样领先方案 A 及至多一个备选 B。先 A(`N=68`)，同轮实测
  未改动的原 r1 L-BFGS-PCG 和平台冷启动 CG（两者保留原有时间策略）。
  `N` 的离散预算表预先冻结：`68,60,52,44,36,28`，按顺序淘汰不满足
  资源门槛的点，不按用时比例插值；A 达标时可测 B 同预算，及更高
  固定挑战点 `N=76`。余量允许才做额外点或复测；复测要求两次都过且
  E 相同。单槽累计约 45 核分钟，先保证两锚点和至少一个主方案，按
  已用核时和每轮最坏约 8 分钟截断可选实验；不并发、不申请独占或优先。
- 入选必须 `status=ok`、15/15、E 有限、最大单序列墙钟 `≤24.000 s`、
  峰值 RSS `≤256 MiB`；按 E、N、窗口、配置名排序。30 s 是题面有效线，
  24 s 是本次额外余量线。原锚点按题面有效性做参照，另报其余量是否
  达标。未过 24 s 的有效候选仅可作准确度上限，绝不作为入选点。
  资源失败及未入选原始结果保留；基础设施失败按“未测”，不当作零分。
- 原始量为先在 50 步上平均归一化平方能量误差、再对 15 条序列等权
  平均的 E。只在同机本轮公开池的 `U=E(CG)>W=E(r1)>0` 且两者有效时
  报公开诊断分（非正式标定）：`E≥U → 0`，`W≤E<U → 50(U−E)/(U−W)`，
  `E<W → 100−50E/W`；参照 50，满分 100。

## 运行边界

工作目录为仓库根，运行文件留在 `var/raw/ihvp-v4-r5/`。设置
`PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1`
以及 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`。
样例用 `nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind grade
--pin --memory-gib 2 --timeout 7200 --label 'ihvp r5 selection' -- .venv-ops/bin/python`
启动试验脚本；整池用 nice 19 单独启动脚本，只在
`broker.acquire('grade', task.grade_memory, ..., isolation='shared', timeout=7200)`
所得单槽上串行评分，不嵌套租约。测量使用题面口径，包含启动、通信、
算子和全部求解过程；外部记录整轮用时用于控制试验开销。
