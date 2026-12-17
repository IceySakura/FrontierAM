# FrontierAM：离开评测机后如何复算与写论文

**先取公开仓库，不需要原服务器、API Key、Docker 或 GPU 就能复算已发布的分数和 TTS。** 有授权的维护者需要逐例记录、作答过程或原始数据时，再从私有仓库取对应目录。请勿把私有仓库或其中的材料提供给参评模型。

## 实验主榜暂停截面（2026-12-17）

本次取[主仓成绩表 7ec5367e](https://github.com/IceySakura/FrontierAM/tree/7ec5367e158c809c5474e84c3d13e40eec095eac/results/paper)和[配套私库 2e3c1e14](https://github.com/IceySakura/FrontierAM_databack/tree/2e3c1e1475ae49b1b8f1555605b57c0375df3354/paper/statistics/rounds/pause-20261217)。按题采用最后完整核准的版本：11 个模型 × 10 题 × 2 种设置，220 格，110 条迭代时间线，1,058 次测试中应评的 770 个时间点全部有结果。相对下方 C，积分 v4 的两次修复迭代与轨迹协方差 v2 的 r3 参照已生效。复算使用第 1 节的公开 CSV；不要拼入 C 的 762 点配对表。暂停时未重新生成 `paper/statistics/paired/`。

私库 `paper/statistics/rounds/pause-20261217/` 是补测的独立存档，**不是主榜的额外样本**。`handoff.json` 记录 16 个挂起的私评作业、3 个中途停止的开发和已完成分片；`candidates/` 保留未上榜的三题分组，`completed/` 保留 9 个完整分片与 4 个新版时间点。`traces/` 为本次停止的三份脱敏轨迹，`submissions/` 为其中可恢复的三份积分测试程序；可用 `scripts/paper/submissions.py restore --bundle <暂停目录>/submissions --run RUN --test test-03 --out ./test-03` 取出。它们不是终稿。`cancelled` 不记零分。

没有自动续跑。只有明确恢复后才按 `handoff.json` 中逐个作业的原 `store` 和 `job` 解挂，不批量释放其他历史 `held` 作业。开发中断的记录保留 `CANCELLED.json` 与原始日志，须另行确认重新开发；已冻结的作答只续评。第 5、6 节仅为操作说明。

## 上一版便携论文包：[paper-20261216-c](https://github.com/IceySakura/FrontierAM/releases/tag/paper-20261216-c)

下载[论文数据和复算脚本](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-c/FrontierAM-paper.zip)、[离线看板](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-c/FrontierAM-dashboard.zip)或[工作代码补充包](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-c/FrontierAM-code-supplement.zip)。使用完整工作代码时，在该标签的新检出目录覆盖解压补充包，保留文件执行权限。私有测量配套版本：[databack bbef3a2c](https://github.com/IceySakura/FrontierAM_databack/commit/bbef3a2c19a6e9aca2af3222c45d9b2cc6690552)。后续批次会继续追加，请固定版本后再分析。

- 实验榜 11 个模型 × 10 题 × 2 个设置。207 格有可按单位复算的测量，13 格按提交规则无效（包括 5 个未冻结出合规提交）；单轮和迭代共 110 对。相对 B，开发尝试、时长及标价均未改变，19 个指数终稿因参照改为 r3 而变分，此外两次 IHVP 中途测量已修正。
- 1,050 次实验测试中，按既定抽点评测 762 次（735 个可复算、27 个无效提交），其他 288 次不填数。私库 `paper/statistics/paired/` 的两张表可直接分析，共 83,564 个终稿计分单位、199,991 个快照单位、790 个双考程序单位。284,345 是计分行数，不是独立样本数。
- 29 个双考判决按 `five-level-equal25-20261216` 显示，历史签署结论仍保留。14 份显示总分与原签署版本不同；计价与表格按现行判决换算，不改变程序分。只有源码与终稿相同的快照沿用该判决；`archived_actual_score` 保存当时原值。249 格均有标价估算，155 格用量记录完整，94 格有不同程度的缺失，不能当作 249 张已核销的账单。
- 这不是新版 66 格的完整结果。两次原版积分迭代因旧反馈问题标记了 `feedback_caveat`；三道新版另列，见[标定说明与初步回放结果](../results/EXPERIMENT_CALIBRATION_20261216.md)。

## 历史截面

首个固定分析版本：[paper-20261216-a](https://github.com/IceySakura/FrontierAM/releases/tag/paper-20261216-a)，在连续极限换 r4 之前。可直接下载[离线看板](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-a/FrontierAM-dashboard.zip)并打开 `index.html`，或将[代码补充包](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-a/FrontierAM-code-supplement.zip)解压到该标签的全新检出目录。补充包保留了当时工作目录中的双考十题、打分与网页依赖，包括在研代码；论文的测量分母以对应标签下的 CSV 为准。若要在旧版复算，先执行 `git switch --detach paper-20261216-a`，不要把不同标签的表混在一起。

**换锚后截面**：[paper-20261216-b](https://github.com/IceySakura/FrontierAM/releases/tag/paper-20261216-b) 使用连续极限 r4，新增 220 行行为统计。可下载对应的[离线看板](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-b/FrontierAM-dashboard.zip)和[代码补充包](https://github.com/IceySakura/FrontierAM/releases/download/paper-20261216-b/FrontierAM-code-supplement.zip)。A、B 都早于新数据版整轮出分，不能用二者之差衡量模型学习。需要复原 B 当时的完整工作代码时，在**新的检出目录**选择同名标签后，再覆盖解压 B 的代码补充包。

**A、B 的 IHVP 时间曲线勘误**：两张中间快照被旧合分程序错误地按已跑完的条目求了平均。GPT-6 Astra 的 test-08 只评完 16/30 条序列，GPT-6.1 Sol 的 test-01 只评完 12/30 条，两份原始评测均返回设施故障。原点应视为未测。影响约在 78.3–89.9 和 2.6–14.1 分钟，涉及两条曲线、面积及对应成本时间点，不影响四个整点读数和任一正式终分。历史快照能重算出旧数字，并不表示这两次测量有效。不要把当时标为已评的 762 个点全部当作有效测量。

**补测结果。** 两份都使用当时冻结的程序，在同一台机器上重跑完整 30 条序列，不重新向模型提问。\(U=0.248309546\)，\(W=0.147756852\)。GPT-6 Astra 的 test-08 测得 \(E=0.123182245\)，按 \(100-50E/W\) 得 **58.315894/100**；GPT-6.1 Sol 的 test-01 测得 \(E=0.152389857\)，按 \(50(U-E)/(U-W)\) 得 **47.696230/100**。强参照 50。旧测量仍按设施中断保留；归档中的 `superseded_direct` 用于追溯。

## 1. 从公开表复算

```bash
GIT_LFS_SKIP_SMUDGE=1 gh repo clone IceySakura/FrontierAM
cd FrontierAM
python3 -I scripts/paper/reproduce.py --summary
python3 -I scripts/paper/reproduce.py
```

只用 Python 3.10+ 标准库，不依赖 Nexus 文档中的外部 LFS 图片和录像。第一个命令核对逐格换算、双考合分、逐题和跨题的 60、120、180、240 分钟与 AUARC；第二个命令还会输出模型均值。没有重新运行模型或计时。可复制 `results/paper/` 和复算脚本到其他目录，使用 `python3 reproduce.py /path/to/paper`。若使用包含 `FrontierAM-paper.zip` 的 Release，可直接解压此小包，从解压目录执行两条 Python 命令，无须克隆仓库。

公开分析数据的粒度：

- [`experiment.csv`](../results/paper/experiment.csv)：一个正式作答一行，含版本、设置、尝试号、`run`、`submission`、原始指标、换算、终分、实际秒数、测试数、标价成本、token 和覆盖状态。基础设施未测不会充当模型零分；`invalid_submission` 与 `submission_failure` 是提交原因。`feedback_caveat` 标记历史反馈受影响但私测有效的作答。
- [`conditions.csv`](../results/paper/conditions.csv)：以 `run` 关联实际冻结的客户端、协议方言、推理档、上下文与输出限制、时间、内存、测试上限及流式设置。空白仅表示当时未保存该项或不适用，不表示零或无限制。`reference_version` 见终稿表，双考的贡献档位版本见 `scoring`，不要仅按相同协议号合并。
- [`behaviour.csv`](../results/paper/behaviour.csv)：按 `run` 对齐的命令、失败、编辑、编译、计时、测试与提交语言统计（首版标签后补）。命令类别基于规则识别、可以重叠，不能直接相加。`model_share` 是响应耗时之和除以开发用时，不是精确的空闲占比。
- [`dual.csv`](../results/paper/dual.csv)：已经判决的双考终稿，含程序原始指标、双锚、耦合 G、核验 V、贡献 B 和判决。`P` 按该题同机原始指标换算，`T=V×B`，`S=G×√(P×T)`，空卷按规则记 0。没有判决不写成 0。评审档位须回到相应题面和独立评审材料看，不能从程序分推断。
- [`snapshots.csv`](../results/paper/snapshots.csv)：一次测试请求一行，按 `run` 与终稿表关联。`submission` 指该次作答的**终稿**，测试快照的键是 `(run, test)`。`requested_at_seconds` 是提交时刻，`finished_at_seconds` 是反馈完成时刻。`public_score` 是当时的回执，`feedback_score` 是截至交卷可获得的反馈，不能推断模型一定读过。`private_score` 是独立评测的程序分，`actual_score` 是用于分析的实评分；双考没有快照评审时二者不能混用。空值不是 0。
- [`exponential.csv`](../results/paper/exponential.csv)：匿名计分会话的时间比、有效性和分层权重。`test` 为空时为终稿，否则对应测试序号。令 \(r_i\) 为本解用时除以同机参照组该例最快合格成员的用时，合格例 \(100/(1+r_i)\)，失败例 0，按权重求和；控制例未通过整格 0。`experiment.csv` 里的总体比值 R 不可直接代入该公式。
- [`tts.csv`](../results/paper/tts.csv)、[`averages.csv`](../results/paper/averages.csv)：正式迭代的逐题和跨题时间点、时间加权均值与终分。每个已测快照从请求时刻起生效，未评的沿用上个已评分，第一次之前为 0；交卷后保持终分。AUARC 按 `[0,240分钟)` 每 15 秒等距采样。昂贵题只测指定检查点所需快照，详见 [`dashboard/scale.json`](../dashboard/scale.json)。各题均值与排行榜采用已公布的三位小数格子分，不做 best-of。
- [`models.csv`](../results/paper/models.csv)、[`tasks.csv`](../results/paper/tasks.csv)：按模型或题目分设置汇总。`mean_score` 为所有格子的算术平均；`valid_iqr` 只计有效提交，保留不及弱参照的合法零分。模型的 `best_rank_without_one_task` 与 `worst_rank_without_one_task` 是分别去掉一道题后重排的名次范围，同分同名次。这是对题目选择的敏感性，不是置信区间。
- [`paired_settings.csv`](../results/paper/paired_settings.csv)：同模型、同版本的两次独立作答，`delta` 是迭代减单轮，`both_valid` 可用于区分未提交效应。两种设置同时改变时长和反馈，差值不能单独归因于反馈。`downward_steps` 只比较相邻**实测**快照，`best_measured_test` 不用于选终稿；各题采样密度不同。三张汇总表可用 `python3 -I scripts/paper/summary_stats.py --out ./derived` 重算。
- [`coverage.json`](../results/paper/coverage.json)：本次导出真实分母。成本按可核实用量和当时标价估算，不等于账单。成本缺失不改变得分，不应被当成免费；双考、单轮和迭代分别比较。

分数均为 0–100，正式强参照 50。同一题不同版本、题型或锚点不要混算。优先以表中的 `task/version`、`raw`、`mapping` 和 `score` 解释格子。两段线性误差映射为 \(E\ge U\) 得 0，\(W\le E<U\) 得 \(50(U-E)/(U-W)\)，\(E<W\) 得 \(100-50E/W\)。锥规划的原始量是解出率，方向相反。积分用配对增益，星系用对数比；见各行公式。表内数据足够重算分数，不等于可以在其他机器上重现原 CPU 用时。

含 `snapshot_U`、`snapshot_W` 的截面能先从 `snapshot_metric` 或匿名时间比重算每个已测实验点，再重建整条曲线。锥规划的时间点只测固定分层子集，**不能**拿终稿的全池解出率做锚。A、B 未提供全部快照原始量，使用其当时记录的已合分值。

## 2. 私有数据与具体轨迹

仅限有权访问 [FrontierAM_databack](https://github.com/IceySakura/FrontierAM_databack) 的维护者。以下命令只提取工作所需的目录，避免先下载所有大包：

```bash
GIT_LFS_SKIP_SMUDGE=1 gh repo clone IceySakura/FrontierAM_databack ../FrontierAM_databack -- --filter=blob:none --sparse
GIT_LFS_SKIP_SMUDGE=1 git -C ../FrontierAM_databack switch --detach bbef3a2c19a6e9aca2af3222c45d9b2cc6690552
GIT_LFS_SKIP_SMUDGE=1 git -C ../FrontierAM_databack sparse-checkout set --no-cone \
  '/paper/evaluations/' '/paper/traces/index.csv' '/paper/submissions/index.json' '/paper/statistics/paired/' \
  '/paper/statistics/rounds/' '/tasks/exponential/versions/v3/data/private/manifest.json'
```

上面只取配对表和关联器所需的数据。若要直接恢复源码或读取事件，执行 `git -C ../FrontierAM_databack sparse-checkout add '/paper/submissions/' '/paper/traces/'`。恢复原题时按需增加 `/tasks/`、`/raw/`、`/dual-ten/` 路径，使用 `git lfs pull --include=...` 取大文件。`tasks/` 按相同路径对应主仓库，`raw/` 对应原 `var/raw/`，`dual-ten/` 对应原 `var/dual-ten/`。`MANIFEST.sha256` 为实际已入库文件清单。不同批次的统计和大包分开上传，以 GitHub 远端提交和实际文件为准。

- `paper/statistics/tts/`：两类按 run 的时间线、成本 CSV、价格表、覆盖与置信度分析。`paper/statistics/scale-curves/`：快照清单、登记表、评分与合并后的曲线。`paper/statistics/analysis/`：历史行为统计等中间结果，须先确认题目版本。
- `paper/statistics/rounds/`：单列新版本 66 格、原版反馈复测 2 格、Flash 单轮 10 格，`attempts.csv` 按 `kind` 区分。`planned`、`requested`、`started` 只是截面状态，`frozen` 已交卷但尚无终评，`graded` 有成绩，`invalid_submission` 无有效提交，`unmeasured` 为未测。不要按行数当作已评分数，也不要直接并入原榜；`snapshots.csv` 只在有结束的迭代后产生。
- `paper/traces/`：[脱敏的作答过程](../scripts/paper/TRACES.md)，含按请求、CLI 和开发控制器三种时钟记录的事件，不可按行号推断跨时钟顺序。可见输出会有脱敏省略，不能当作完整思维过程。
- `paper/submissions/`：[可还原的终稿、迭代快照及缺失记录](../scripts/paper/SUBMISSIONS.md)。`complete` 是完整，`cache_only` 只缺缓存，`partial` 另有文件缺失；请不要执行未经审查的提交。
- `paper/evaluations/`：[分片、逐例测量、基线和汇总](../scripts/paper/EVALUATIONS.md)。主卷快照和 `delta-*` 增量按日期读取，按键覆盖，不能当作独立重复相加。`measurement=unmeasured` 的 `recorded_score` 仅供追溯。
- `paper/reproducibility/`：封存工作区，`decisions-and-calibrations.zip` 中有 `machine.json`、算法选型、既往题库、评分记录、评审批次与旧锚分数。`machine.json` 是归档机的 CPU 拓扑和已装镜像标识，不是可执行镜像。归档不含 API 密钥、会话认证、原始网关报文和私密推理内容。禁止将旧配置里的部署地址或存储路径理解为新机器上仍可用的服务。

在主库根目录运行 `python3 -I scripts/paper/link_archive.py ../FrontierAM_databack/paper` 查询这一版榜单的档案覆盖。追加 `--run RUN` 只查指定作答，输出轨迹相对路径、提交 ID、可恢复性及缺口；不会执行提交。`RUN` 与 `SUBMISSION` 分别来自 CSV 的 `run` 和 `submission`。从私库提取单个快照示例：

```bash
python3 -I ../FrontierAM_databack/paper/submissions/restore.py restore --run "$RUN" --test test-01 --out ./recovered-test
```

以 [私库 c9a1d896](https://github.com/IceySakura/FrontierAM_databack/commit/c9a1d896461b6c7c605d45c8642c35b673dfc9a4) 对齐 B 的 220 个实验格和 29 份双考判决：249 份作答均有可见事件。215 份有冻结包的实验终稿中，186 份完整、28 份只省略缓存、1 份只省略日志；另 5 格在开发结束时没有合规冻结包。双考终稿 28 份完整、1 份只省略缓存。实验的 1,050 个测试点与双考的 154 个测试点都可还原提交文件，其中 33 个实验快照在缓存外还省略了日志或临时预测树。计分用的评测结果保存在 `evaluations/`；这些数字是可恢复性，不是有效得分的分母。私库还保留了不在当前榜单的历史版本和重跑。

已用两库的远端文件在新目录做过一次抽查：`experiment.csv` 中 `blackbox-cubature-v4` 的 GPT-6.2 Sol 迭代，取回 723 条事件、17 个终稿文件和 3 个 `test-01` 文件，规范化 tar 均与对应冻结记录一致。此检查没有执行提交。只取某一次作答时，先取 `paper/submissions/{index.json,restore.py}`，再按该条记录 `files` 中每个文件对应的 `blobs` 编号取分卷，见[存储格式](../scripts/paper/SUBMISSIONS.md)。用 `gh api` 读压缩卷时可用 Git blob 接口并解码 Base64；不要把二进制当成文本读写。

### 从原始测量生成配对分析表

仅在有权使用私库的本地目录运行。使用与公开截面相配的私库提交，保留 `paper/evaluations` 的主卷及增量和指数的私有清单：

```bash
python3 -I scripts/paper/case_table.py ../FrontierAM_databack/paper --out ../private-units
```

`measurements.csv` 一行是一份终稿或实验测试，`test` 空白为终稿；`submission` 为相应终稿 ID。`basis` 指向所用评测作业、套件或直接测量，`fill_suite` 是补片。`units.csv.gz` 的键是 `(run, test, case)`，包含原始测量转换后的 `value`、权重 `weight` 和分层键 `group`。该表含隐藏实例标识，不可发布。脚本按同一对象的最新记录覆盖旧记录，显式排除废弃作业与未测点；失败整格为 0 时不把部分测量混进有效样本。

通常 `Σ weight × value` 是原始指标。指数的 `value` 是逐例换算分，`observed` 是时间比，`reference` 是获选参考秒数；星系直接列出 20 个计分组及其失败替代值；偏振只用实际计分的 116 景，排除底层 CSV 中 16 个反馈景；积分 `observed`、`reference` 是双方截断对数误差，`value` 是配对增益。轨迹须按同一模型下的母链 `parent` 聚类，不能把各长度前缀当作独立抽样。双考只复原程序分，计时题按 `exp(Σ weight × log(value))` 聚合。脚本逐项比对合分，遇到缺片或版本错配会停止。

## 3. 超大原包

完整作者维护包放在私有仓库的 Releases：[IHVP v5](https://github.com/IceySakura/FrontierAM_databack/releases/tag/archive-20261216-ihvp-v5) 共 78 卷、15,701,241,437 字节；[轨迹协方差](https://github.com/IceySakura/FrontierAM_databack/releases/tag/archive-20261216-trajectory) 共 98 卷、19,569,558,426 字节。每包均有 `manifest.json`，不需要 Git LFS。下列命令在主库根目录按需运行，恢复到新目录，不覆盖已有文件。

```bash
python3 scripts/ops/package_release.py restore ihvp-v5 --out recovered/raw
python3 scripts/ops/package_release.py restore trajectory --out recovered/raw
```

前者是 IHVP 真实轨迹维护包（不是当前 v4 正式池），后者是长期协方差的完整维护包。脚本按序下载、核对每段并写回原始 ZIP 或 tar.gz。恢复原计算环境另需对应的系统依赖、工具链和镜像；本地模型路由与账号不归档。

## 4. 推荐的论文分析顺序

1. 固定主库与私库的提交版本，记录 `coverage.json`，先复算均值，再按题目和设置分解。
2. 分开报告提交失败、合规但不及弱参照、测试未测和评审未完成。保留失败作答和重跑原因，切勿挑最好的一次。
3. 使用同一批实例做配对比较；相关前缀按母链成组重抽样。实例抽样误差不等于模型重新作答的波动。
4. 解释测试次数、首次出分、时间与成本时，以末次已测快照而非历史最高分画轨迹。区分模型看见的反馈与研究者事后得到的私测。
5. 比较改题前后时，把旧程序在验证集上的回放、参照换锚重算、新题完整开发三件事分别报告。当前方案见 [数据改版](../results/EXPERIMENT_VARIANTS_20261216.md) 和 [逐题诊断](../results/TASK_HEALTH_20261215.md)。

## 5. 仍在原机时追加新结果

在有完整工作代码的原机执行 `python3 scripts/paper/checkpoint.py`，它自行领取单核租约，更新补测索引、脱敏轨迹、提交、评测增量、工作区及标定材料。开发槽满载时可加 `--kind grade` 使用非优先的共享评分槽。加 `--sync` 通过已登录的 GitHub CLI 写入私库；也可通过 `--token-file` 指定已有凭证文件路径。加 `--after PID ...` 则在指定的本轮控制进程退出时依次收存；它不发起评测、不重试模型、不改公开榜单，也无常驻服务。旧评测增量保留，回算同一篇论文时固定使用同一对仓库截面。

长轮次同时用 `nexus/.venv/bin/python scripts/paper/checkpoint.py --milestones 11 --after PID ... --kind grade --sync` 监听这三条新版评测队列的进度。开发结束数或有最终判决的格数每跨过 11 的倍数时做一次增量备份；首次启动与已归档的 `attempts.csv` 比对，按题、模型和设置去重。无效提交是终局，设施故障不是。`--milestones` 是中途备份，保留不加该选项的 `--after` 收尾进程；两者共用同一把备份锁。本轮结束后自动退出。

本轮在评测机上用 `nexus/.venv/bin/python scripts/rounds/experiment_services.py` 查看独立于 IDE 的临时服务。加 `--resume` 恢复评分和私库备份；仅在确认还有已授权的开发格时加 `--resume --develop`，只调度没有尝试日志的格。开发、终稿评分、迭代快照评分各自排队，仍走同一资源调度器。重启评分时复用原冻结提交、套件和作业号。未完成的开发日志须先查明原因并单列，不能靠删除日志重试或挑分。增量保存在私库，服务不会自动向公开仓库推送工作区。

开发并发起始为积分两路、去卷积和锥规划各一路。积分的全部开发结束后，`experiment_tail.py` 把这两个位置分别给另两题，只在该题单轮均已结束时从队尾领取尚无日志的迭代格，队首两格留给原队列。有未测开发的队列不做分流。开发总上限仍为四路，等待阶段不持有评测槽。

私库 `paper/statistics/rounds/` 中，`attempts.csv` 是开发台账，`snapshots.csv` 是测试清单。`verified.csv` 由 `scripts/analyze/experiment_cohort.py --export` 从实测结果重算，`test` 为空的是终稿，`series=round` 为本轮固定参照，其他 `series` 为已通过两池验收的候选参照，不是额外开发。`tts.csv` 只写终稿和应评点均齐全的迭代。`coverage.json` 的 `complete` 同时要求 66 格定案、33 条独立迭代时间线完整，未完成时不报三题总平均；`--require-complete` 可在交付前核验。锥规划时间点用固定 260 例子集及其自身的两锚，不能套用终稿的 770 例比例。

当 `complete` 为真时，`comparison.json` 给出两个版本各自独立开发的对照，和 `raw/experiment-variants/*/comparison*.json` 的同程序回放分开。无效提交与有效零分分别计数，分差只比较两次都有效的模型。积分和去卷积分层同例重抽 4,096 次，既报原样本量，也报两边等样本量；区间不包含重新开发的随机性，不作因果解释。

候选的公开选型和正式复核见[人类参照复核](../results/REFERENCE_CHECKS_20261216.md)。`raw/fluorescence-v3-fast/source` 与 `raw/fluor-v3-r5/source` 是可直接评测的参照目录，备份及恢复时必须使用独立文件副本。原评测器要求每个源码文件只有一个硬链接，不能用 `cp -al` 从私库挂回这些目录。

## 6. 实验主榜修订

`nexus/.venv/bin/python scripts/rounds/board_revision.py cubature` 检查修复后的两个开发尝试、真实反馈和 15 份私测快照。`trajectory` 检查新参照的公开和私有复核结果，并校验全部终稿与快照能否从原始误差重算。只在评分进程结束后执行可加 `--after PID ...`，等待时不占评分槽。

`polarization` 等待 116 景正式标定和最后一份单轮试跑，核对全部已测的逐景误差后才换锚。`exponential` 检查 r4 的 43 例反馈与 74 例三次正式计时，保留原九成员，只在新组满足用时余量且至少一个计分会话提速时重算。所有合格与失败判定、逐例用时和已批准的 CPU 复测必须保持一致。按指定旧组复核时用 `scripts/grade/exp2-suite-score.py --panel-r3`；历史双考仍用 r2。

只有显式加 `--apply` 才切换主榜。重建时持有发布锁，一起更新成绩、时间曲线、成本点图和论文表，复算 11 个模型 × 10 道实验题 × 两种设置后才刷新服务。换锚保留旧成绩和开发回执；积分修复固定采用第二次尝试，不比较两次分数。发布成功后再执行上一节的 `checkpoint.py --sync`，不覆盖已发布的历史 Release。
