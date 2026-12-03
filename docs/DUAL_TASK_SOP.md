# FrontierAM 双考题（实验 + 理论）出题 SOP

本文总结 `blackbox-cubature`（v3.0–v3.9）、`exponential-dual`、`polarization-demosaicking`（v4–v6）、`ihvp-sequence`（v1–v5）与 `hss-approximation`（v1 + r2）的实战经验，将双考题从立项到上主榜收拢为 **6 道硬关卡（G0–G5）**。任一关卡不通过即止损或返工，不把隐患带入试跑。

---

## 一、核心原则（历次踩坑提炼）

1. **多源实时文献排雷**：arXiv 不够。`conic`（2026-08）、`trajectory-covariance`（2026-11）、`hss-approximation`（Fang 2026-11-27 发在 Zenodo，早于试跑 4 天）、`OP-01354`（BCO，2026-11 多篇 Zenodo + arXiv）都说明必须在立项当日同步核查 **arXiv + Zenodo + `clopen.solutions` / OpenProblemsInNLA + 顶会最新录用**。
2. **禁止廉价理论“避风港”**：`hss-approximation` v1 在第 4 节留了显式贪心下界（D5），导致 Sol 和 Opus 均选择 D5 而绕开 `OP-00177`/`OP-00176`；`exponential-dual` 只有单一闭合目标，Sol 44 分钟打到 100 饱和。理论分带应有**阶梯化的非平凡中间进展**，且不留“1 小时稳拿 75 分”的偏题或副目标。
3. **实验侧严格 100 分锚点与防结构捷径**：
   - 尽量用**数学严格的下界或构造已知精确最优值**作 100 分锚点（如 `polarization` 后验均值下界、`hss-approximation` 递归嵌套下界 \(E_{\mathrm{LB}}\)、凸优化已知隐藏极小值 \(F(x^*)=0\)），对跨数量级误差用对数映射。
   - 所有合成/结构化族须加**隐藏随机正交旋转或微扰**，防止坐标捷径与参数识别做穿（`ihvp` v1、`blackbox-cubature` v2、`hss-approximation` `banded_inv` 的教训）。
4. **强人类参照必须在开跑任何模型之前调到位**：不要用未调参的教材版当 `r1` 跑完模型再返工。严格按 `results/BASELINE_POLICY.md`：只用人类文献方法、先写定并提交 `SELECTION.md`、只在公开集（`samples` + `public`）上扫网格调参、耗时 ≤ 0.8×时限、冻结后在私有集标定。
5. **形式化与审稿闸门不可省**：`lake comparator` 只保证无 `sorry`/无自定义公理，不保证陈述忠实或数学正确（DeepSeek-Flash 70 行 Lean 52 秒全绿，却未定义 HSS/范数，且主定理对 Rademacher 矩阵存在致命反例）。每份理论交付必须做：**独立手推 + 独立脚本数值反例核验 + `Statements.lean` 忠实性逐行审计**。
6. **开发设置统一**：自 2026-12-02 起双考题默认使用 **v6.3 4 小时迭代设置**（与单实验对齐，不再传 `--development-seconds 21600`），公网经 `netproxy` 开放公开学术站点（屏蔽 GitHub、包索引、大模型服务与内网），开发容器 8 GiB + 离线 Lean 4.35（Mathlib/CSLib）。

---

## 二、六道关卡（G0–G5）

### G0：选题与多源排雷（Go / No-Go）

**动作**：
1. 一次筛选 4–6 个候选方向（优先来源：`clopen.solutions` 的 `Open` 项、*Open Problems in NLA*、Simons Workshop、COLT / FOCS / SODA / SIMAX / SISC 近年明确开放问题）。
2. 对每个候选执行**四源查新**：`clopen.solutions` 状态、`arXiv`、`Zenodo`、`DOI / 顶会`。
3. 为入选候选写出“为什么可能没空间”的最强反面论证（是否已闭合、是否存在廉价等价变形、实验是否可作弊或过拟合）。

**通过条件**：
- 存在唯一、可精确写出的强人类参照定理（带论文/定理号/假设）；
- 核心问题截至当日确实开放，且无廉价避风港；
- 实验侧按 oracle 代价（查询次数 / matvec / 梯度 / 持久化内存字节）严格计价，与理论对象在逻辑上一致（允许存在实践 vs 理论张力，不强制提示“互相启发”）；
- 具备可计算或可严格构造的 100 分下界锚点，且 Lean 4.35 有实质可形式化的核心引理或陈述面。

### G1：理论题面与对抗试评

**动作**：
1. 写出 `versions/v1/workspace/task/{DUAL,problem,THEORY_PROBLEM}.md`（明确数学模型、唯一参照、已知背景、闭合/实质改进/相当/较弱分带、预登记平凡清单、必需内容、Lean 系数 1.0/0.9/0.8）。
2. 写出 `analysis/THEORY_DRYRUN.md`：构造 8–10 份假想答卷（含钻空子、平凡包装、特例/小维退化、空壳 Lean、次级改进、部分推进、完整闭合），逐一按题面规则打分并修订规则漏洞。

**通过条件**：
- 平凡/复述/空壳类答卷全部被规则无歧义拦成 0 分（或 0.8 系数）；
- 强模型无法通过绕开主问题的低成本副目标拿到高分；
- 不含“明确鼓励实验与理论互相启发”的引导语（交互与取舍作为观察分析项）。

### G2：实验建模、防捷径与种子隔离

**动作**：
1. 实现核心生成器与严格下界/参考解校验（`versions/v1/generation/`），覆盖 5–6 个互补实例族 × 2 个预算/资源档。
2. **工程硬清单**（避开过往全部工程坑）：
   - **种子隔离**：`public` 与 `private` 的随机种子从第一天起存放在 `data/{public,private}/seeds.json`（被 `scripts/ops/sync_github.sh` 自动过滤，不写死在 `generate.py` 中）。
   - **环境解耦**：被主框架 `nexus/.venv` 导入的评分函数不得在模块顶层依赖仅存于 `.venv-ops` 的重包（如 SciPy，若生成器需要须延迟导入到生成分支内）。
   - **逐位可复现**：数据生成、驱动、样例服务与封存脚本全部强制 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，并记录逐例输入/矩阵 SHA-256 供评测器启动时核验。
   - **OS 级隔离与防作弊**：评测容器 `--network none`、单核、4 GiB、UID 1000、提交目录只读；若涉及内存/状态约束，必须用 OS 机制（如逐次 `os.fork()` 无状态子进程）而非口头约定硬性执行。
   - **自包含示例**：`workspace/examples/` 中的示例提交不得依赖评估容器里不存在的 `/workspace/tools/`。

**通过条件**：
- 三层数据（`samples` / `public` / `private`）分布一致、下界非退化（无零下界或数值退化族）、逐例校验通过；
- 同一输入在 `nexus/.venv` 与 `.venv-ops` 下导入/哈希复核全部一致。

### G3：强人类参照预登记调参（M2 余量关）

**动作**（严格遵循 `results/BASELINE_POLICY.md`）：
1. 在运行任何调参脚本之前，写定并 **git commit** `references/r1/SELECTION.md`（列出全部已发表人类方法与参数网格、精确文献出处、仅用 `samples + public` 的目标、耗时 ≤ 0.8×时限约束）。
2. 在公开集（`samples + public`，多随机种子均值，**绝对不碰 `data/private`**）上执行网格扫描，选出胜出配置并冻结为 `references/r1/strong/`（另冻结弱参照 `references/r1/weak/`）。
3. 用一个理想标尺（如全信息/无约束内存/显式访问参照）检验高分段余量。

**通过条件**：
- 强参照在公开与私有集上 0 失败且最长单例耗时 ≤ 0.8×时限；
- 弱参照 \(U\)、强参照 \(W\)、理想标尺与 100 分之间梯度健康（0 < W < U 且强参照不贴近 0 分线、理想标尺不饱和到 100）。

### G4：封存、冒烟与负面安全测试

**动作**：
1. 接入评测驱动（`arena/operator_drivers/`）、宿主样例服务（`*_samples.py`）、任务类（`arena/operator_tasks.py`，继承 `PublicInternetDev` + `lean_mounts`）、`arena/public_v63.py`、`arena/native.py`、`scripts/seal/prepare_*.py`、`scripts/rounds/v63-smoke.py`、`scripts/rounds/v3-dual-trial.sh` 与自动评分脚本。
2. 封存 `.runtime-ops/<task>/`，运行 5 项负面安全测试（缺 README、超预算/超内存、NaN/Inf、非法输出格式、尝试写只读目录）。
3. 标定本机 `public-baseline-v63` 与私有 `baseline`，跑通完整迭代冒烟（`v63-smoke.py`，覆盖样例服务、公网代理、Lean comparator、public 异步反馈与 `--final` 冻结）。

**通过条件**：
- 负面安全测试全拦截、冒烟全绿、同一提交评两次得分逐位一致。

### G5：三档标定试跑、独立审稿与上主榜

**动作**：
1. 用 4 小时迭代双考设置试跑三档模型（强/中/对照，如 GPT-6.2 Sol、Claude Opus 5.5、DeepSeek-Flash）；自动跑私有集评分与 `lean-comparator.py`。
2. 对每份理论提交执行**三步审稿**并写入 `THEORY_REVIEW.md`：
   - 逐步手推核查数学正确性与缺口；
   - 写独立脚本做数值/反例复核（重点测边界情形与退化输入）；
   - 逐行审查 `Statements.lean` 忠实性（是否真实定义了题目核心对象与定理，拒绝空壳算术包装）。
3. 检查结果区分度、饱和度与新颖性：若暴露题目缺陷，出 `v2` 修正后再上榜；若区分度与校准健康，补齐 `meta.json`（`kind: "dual"`）、`solutions/v6.3/`、`task.json` 置 `formal`，跑 `build_task_pages.py` 与 `build_dashboard.py` 上双考矩阵主榜。
4. **及时更新主榜（用户 2026-12-03）**：每出一个新结果、新版本或新题，当天就更新主榜。
   - 在 `meta.json` 对应版本的结果组里加条目，最新版本的组放在最前（双考矩阵只显示第一组）；同一协议下较新的版本用 `folder: "vN/<模型>-iterative-<n>"`，避免与旧版本目录撞名。
   - 把评审、`score.json`、`lean-check.json`、`coupling.json` 与 `review/` 复制进 `solutions/v6.3/<folder>/`；源码与过程曲线由构建脚本从评测库提取。
   - 先提交 `meta.json`，再运行 `scripts/rounds/publish-now.sh`。新题首次上榜后，补交新生成的 `tasks/<task>/README.md` 与当前版本的 `statement.md`，因为发布脚本的通配在构建前展开，不会包含新文件。
   - 尚未开跑的新版本写进 `versions` 列表并注明状态；`current_version` 指向已有结果、显示在主榜上的版本。

---

## 三、快速检查清单（发榜前逐条核对）

- [ ] G0：arXiv + Zenodo + `clopen.solutions` 均已核查且记录日期
- [ ] G1：`THEORY_DRYRUN.md` 覆盖 ≥ 8 类假想答卷，无廉价避风港
- [ ] G2：`public`/`private` 种子位于 `data/{public,private}/`（不写死在 `generate.py`）
- [ ] G2：单线程 BLAS + 逐例 SHA-256 核验 + `nexus/.venv` 无缺失包导入错误
- [ ] G3：`SELECTION.md` 先于扫描提交；仅公开集调参；强参照最长耗时 ≤ 0.8×时限
- [ ] G4：5 项负面安全测试 + `v63-smoke.py` 全绿 + 本机 public/private 锚点标定完成
- [ ] G5：三档模型试跑区分度健康 + 理论逐份手推/反例/Lean 忠实性审计 + 上主榜与看板刷新
