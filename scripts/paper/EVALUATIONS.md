# 评测证据：离线备份与复算

`var/paper/evaluations/` 是私有数据，含未公开用例的标识、误差、阈值、定标和失败记录。整目录保留，勿放入论文附件或公开仓库。导出器不运行模型、验证程序、评分程序或参照实现，不依赖网络；它保存原机实际测量和各时点评分，不把今天的参照套回旧实验。

## 2026-12-16 主快照

08:28 UTC 开始扫描 21 个库，覆盖 88 个有作业的任务 ID（含历史版本）。9 个主卷和 1 个检查卷，含索引及清单共 123,886,687 字节（118.1 MiB），最大压缩卷 20.5 MiB。主卷中的 623,341 条用例行均有用例标识。

共 8,029 条提交、1,210 个套件、235 条基线、88 条反馈基线、23 份定标。9,257 条作业及历史结果中，9,148 条完成（含 5,178 分片），50 条失败，8 条尚未完成，18 条是废弃尝试，33 条仅有结果或分片关系。不要把这 9,257 条当作 9,257 份独立答卷。

- 623,341 条按方法计的逐例行，其中 trajectory 有 221,213 个数值损失；conic 另有 187,321 条逐次文件记录（含部分评测），exponential 另存 368,922 个误差检查。7 个 IHVP 直接评测目录只有不完整证据；共保留 261 条直接评测记录、5,695 份直接序列明细，加上队列内评测后为 8,294 份序列、414,700 条步级数值。
- 3,006 条测试记录，其中 3,002 份反馈报告都能按开发尝试与测试编号关联公开作业；4 条缺报告。另有 1,287 个曲线快照、667 份新旧合分文件、38 份含耦合门的双任务总评。
- 两个 IHVP 私有曲线快照的原分数非空，但直接评测摘要为 `infrastructure_failure`。两条 `direct` 与两条关联 `curve_score` 都标为 `measurement=unmeasured`，分析用 `score` 留空，原数值另存于 `recorded_score` 便于审计。不要将其当零分或有效得分。
- 可复核的 725 组 trajectory 分片均值、1,231 个 conic 成功率、412 个 IHVP 均值、8,158 个序列 HVP 总数、38 个双任务总分均与明细一致。合计数见 `checks/manifest.json`；核查仅针对留存字段足以复算的记录。

**主卷的指数勘误。** 旧字段筛选把一个标准网络矩阵的名称当作联系方式。受影响的指数套件原本有 74 例，首批投影只留下 68 例，逐次计时也可能缺少 ID。原评测、主榜和公开 `exponential.csv` 使用全部计分例，不受此问题影响。逐例分析必须按键并入 `--refresh-exponential` 生成的增量；不能只用主卷分片求均值。`panel-r2` 与 `panel-r3` 是不同参照，区分同名面板的 `split`。IHVP 补测的 `direct_id` 指向重新评测的同一份代码，`superseded_direct` 指向中断的原测量。

## 文件与完整性

- 根目录是主快照，`checks/` 是配套数值检查。两者各有 `manifest.json`、`index.csv`、`coverage.csv` 和 `evidence-*.jsonl.gz`。增量快照为 `delta-<UTC>/`，内部结构相同。读取时保留快照目录，分卷文件名只在各自目录内唯一。
- `manifest.json` 在这个目录的所有分卷关闭后写入，含 UTC 时间、库列表、记录数、异常计数、压缩前后字节数和 SHA-256。`checks/manifest.json` 还含对主快照的覆盖检查。`errors` 是文件解析、格式异常或两遍读取间测量发生变化的计数，不是参赛程序的失败数。缺失的可选文件不算解析错误。
- `index.csv` 每个逻辑对象一行；`volume` 和从 1 开始的 `line` 指向具体 JSON 行。空白表示未提供。`coverage.csv` 按库、划分、任务、记录类型汇总。单卷按未压缩 64 MiB 切分并检查压缩体严格小于 80 MiB；写入前检查全目录的 4 GiB 预算。`.partial` 不可用。
- 逐行解压即可；不需要原机目录、任务镜像或 Python 第三方库。例如在离线副本里遍历主快照 `manifest["volumes"]`，以 `gzip.open(folder / volume["file"], "rt", encoding="utf-8")` 逐行 `json.loads`。`checks` 目录同理。校验时先检查实际文件大小和 `hashlib.file_digest(stream, "sha256").hexdigest()`，再解压到 EOF 校验 CRC 和行数。

## 关联和去重

1. `submission`：键 `(store, submission)`，含作答模型、协议、模式、冻结源哈希、简要开发结论及测试时间和反馈状态（若有）。尚未进入作业队列的无效提交和未测尝试也保留。`origin` 限固定类别；公开测试只从平台固定标签解析 `dev_run, test`，不导出原标签。相同程序在不同库可以有不同提交 ID。
2. `job`：键 `(store, job_id, attempt_id 或空)`。`queue` 是调度记录，`result` 是本次运行的时长、槽位、隔离策略和哈希等，`metrics` 是聚合，`scoring` 是当时留存的评分文件。`state` 区分 done、failed、held、pending、running、abandoned、superseded、result_only；后者包括复制到曲线库的参照分片及没有对应队列文件的结果。`shard_index` 从 1 开始。用 `suite`、`submission`、`dev_run`、`test` 关联；不要只按任务名或模型名合并。无版本后缀的原任务保留原名，结合协议、发布时间、版本字段和运行时锁哈希判断，不能用最新版本补齐。
3. `suite`：键 `(store, suite)`。`plan.shards` 保留作业 ID 和预期例数，`report` 若存在则保存合并结果及缺片。没有合并报告不表示无效；部分任务只在评分文件里合并。核对预期列表、完成状态和用例覆盖后再汇总。复制到其他库的同 ID 参照不是独立重复。
4. `baseline` 保留所有可读的历史及归档定标、`active`（导出时指针）、`qualified`、定标作业和 `evidence.metrics`；`public_baseline` 保留公开反馈专用的逐例弱强锚或 suite 指针，旧版本不覆盖。`calibration` 保存双任务的两套测量、重复测量、算法 ID 和指数面板成员关系。`interference`、`tuning`、`checks` 中的 `selection` 是并发或调参研究，不是模型正式提交。优先按评分文件引用的 `baseline`、`reference_suite`、`panel_suite`、`winners`、`rechecked_cases`、`rescored` 查原版本；`active` 不能替代历史引用。
5. `feedback`：`(dev_run, test)` 关联公开库的提交/作业和曲线库的私有回放；`store` 是开发尝试所在库，`split=public`。`report` 是保存的测试反馈，含总分、分类状态、比率、置信区间、未测例数等，早期版本还含逐例行。`final_submission` 是开发尝试的终稿 ID，不是本次测试的提交。报告存在不证明模型实际读到。`curve_score` 是该测试在私有集的离线分数，`curve_suite_score` 保存合分；二者不代表当时反馈或终稿成绩。
6. `solution_score`：只取协议和版本目录的作答格中 `score*.json`。`current=true` 指该格 `score.json`，并不保证该尝试最终上榜；其他文件包含旧锚、首次结果、重评等。相对路径 `file` 唯一标识版本。`published` 只投影已发布结果数组的结构化字段，区分尝试号、任务版本和榜上舍入分；`dual_result` 含归档的程序、理论和耦合结论，不含审稿人或评语。`checks` 中的 `superseded_score` 如有，是撤下的旧测量。多个证据层通常指向一次测量，切勿相加作为样本量。

## 逐例结构

- `job.parts[方法]` 和 `direct.parts[方法]`：`candidate`、`weak`、`strong`、`paired_reference` 或指数面板方法名。`summary`、`metrics` 保持评测器原始标量及分组统计；`cases` 为逐例结果，保留 `id`/`case`/`case_id`/`scene`、族、预算、规模、精度、原始损失、成功标志、墙钟/CPU/内存/查询数等实际存在的字段。`case_rows` 按方法求和，包含参照、历史和回放；不是唯一用例数。`passed`、`failed` 按显式布尔判定或逐例状态统计，无判定的行不强填。`failure_types` 是粗分类；自由文本原因仅映射为有限的 `*_code`，不保留原文。
- conic：`cases` 有 `success`、`time_limit_seconds`、`elapsed_seconds` 数组、`repeats_observed` 与 `repeat_outcomes`；另用同作业的 `conic_repeats.runs` 取重复序号、验证结论和 `process` 的资源量。`partial=true` 表示截停前收集到的结果。早停后的跳过、实际执行和报告中预留的重复位数可能不同，以验证器给出的逐例结论为准，不能把第一次通过当作三次全部通过。
- exponential：`cases` 为聚合，`runs` 有每次计时、有效性、内存和 CPU；`case_definitions`（若有）提供精度、场景、母矩阵、control/scored 等。`checks` 的 `exponential_checks.parts[方法]` 用 `(store, job_id, attempt_id, 方法, id, repeat)` 关联；每次的 `errors` 按原顺序只含数值校验，`scaled_error ≤ 1` 才合格。仅两量都正且有限时用 `error_inf / scaled_error` 反推 `inferred_threshold`（受浮点舍入影响）；没有原始向量。`protocol_limits` 是 v1/v2 与 v3 系评测代码声明值，不是对缺失运行的补测。
- trajectory-covariance：只从评测验证器 `receipt.json` 的结构化 `cases` 或未完成时的 `cases.jsonl` 取损失，含 `model`（数据模型）、`parent`、`length`、`d`、`loss`、独立重算差、资源量等。相同母链的前缀相关，应按母链成簇重采样。复算先按 `(model, length)` 汇总，再平均各格；验证器无损失的失败可按当版规则计 `sqrt(d)`，不改写原 `null`，用 `cell_sums` 核对。
- IHVP：队列外的 v3 replay、v4 正式/重复/参照/调参和曲线快照用 `direct`、`direct_id` 标识；不是伪造的 job。`parts[方法].cases` 来自摘要，`sequences` 来自序列记录，`steps_data` 仅保留评测器生成的 step、完成标志、HVP 数、能量损失和相对残差。两层不要重复计样。直接评测的源树指纹和终稿 tar 的 SHA-256 不是同一哈希算法口径，不能强行匹配。只在结构化关系存在时关联。
- galaxy 的 `runs` 是逐次调用，`cases` 为聚合；偏振任务的逐场景 CSV 转为数值字段，荧光用逐例记录，其他任务按各自 `rows`/`records`/`per_case` 投影。双任务计时型的 `repetitions` 是重复时间，oracle 型的 `calls` 是查询数。`repeat_rows` 是明确保存的重复槽位或调用行数，不包含无法得知次数的用例，也不再累加 `conic_repeats`。

## 分数解释

这是原始证据，不是一次重新排名。`measurement=invalid_submission` 与 `unmeasured` 分开，后者不填 0；测得的合法零分也不自动判无效。`unknown`、`unfinished`、`incomplete`、`missing_report` 不能当零分。队列 done 仅表示工作进程结束；结果是否正式有效还要看评分、题目版本和最终发布选择。作业没有分数时不按时间或相近分数猜锚。CSV 中 `raw_error` 是便于查询的原始主量，须结合 JSON 的 `raw_metric` 及原字段解释，可能是误差、收益、成功率或相对时间。

最终分统一以同机参照 50、上限 100 说明。写论文时同时给出原始量、实际锚、版本、映射和最终分。常见映射如下，历史变体优先按原评分文件及对应版本代码还原：

- 低误差优：原始量 E、弱锚 U、强锚 W；E≥U 记 0，W≤E<U 用 `50(U−E)/(U−W)`，E<W 用 `100−50E/W`。各题聚合、罚值及失败规则不同。Galaxy 的对数版本改用 `50 ln(U/E)/ln(U/W)` 或 `50+50 ln(W/E)/ln(W/1e-15)` 并限幅；分组版用 `per_group_raw_error`。Cubature 的配对收益 G、弱锚 G0<0、强锚 0，负段为 `max(0,50(G−G0)/(−G0))`，非负段为 `min(100,50+50G/Gmax)`，Gmax 由版本与保护族决定。
- conic 成功率 p，对应局部弱/强锚 p0、pB；p≤p0 记 0，至 pB 用 `50(p−p0)/(pB−p0)`，以上用 `50+50(p−pB)/(1−pB)`。早期 `pilot_success_rate` 是 p，不是最终分。公开反馈锚、历史规则与私有集不能混用。
- 指数逐例计分版：每个计分例 r=时间/同例合格面板最快时间，`100/(1+r)`，失败计 0；按精度、场景、族、母矩阵、例层级等权汇总，对照失败则整体无效。旧整份计分版用 `100/(1+R)`，R 是当版聚合相对时间；保留 `score_complete` 时不可替代现行逐例分。
- 双任务：新双轴标准的理论分 `T=B×V`，最终 `G×min(100,sqrt(P×T))`，P 为程序分，G 是耦合门；旧版有算术平均等规则。仅有程序分不代表有总分，测试反馈也不是理论评审。不要用其他机器、现行锚或另一次尝试填补缺失数据。

## 原机执行和跟进

只在仓库根目录执行以下命令；单个 dev 租约内串行写卷，有限线程重叠磁盘读取。新快照输出目录必须未提交过，已完成的主快照不会被覆盖。

```bash
PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin --memory-gib 2 --label 'paper eval evidence' -- .venv-ops/bin/python scripts/paper/evaluations.py --test-first
```

- 追加 `--verify`：只校验已提交快照和检查卷。主快照完成但配套检查还没有时用 `--checks-only`。`--test-first` 使用输出目录内的合成夹具，不接触真实作答。
- 追加 `--since 2026-12-16T08:00:00+00:00`（示例）：以最后一次主快照或增量的 `started_utc` 为起点，建议留重叠。保留全部小型目录、评分与反馈，作业按队列、`result.json`、`score.json` 或 `grade/metrics.json` 的 mtime 筛选，运行中和待执行项始终纳入，直接评测按目录或摘要变更筛选。按 `manifest.started_utc` 先后读取；小型目录用最新一批，job/direct 和对应重复、数值检查按上述键整组替换。不跟踪删除；只改旧的内部用例文件而未触及索引文件时需要重新全量抽取。
- 在 `--since` 后加 `--refresh-exponential`，另行提取历史指数套件的全部分片及其重复检查。该选项不触发重新计时。
- 活库按顺序扫描，非全局事务，分片和反馈写完时间可不同。源端已丢失、被清理、解析失败、超过 48 MiB 的单个文档或不在白名单中的格式均不会臆造。主库与检查卷的 `errors`、`stats` 和分任务覆盖表用于核查，不把覆盖记录数解释成可比试验数。
- 只读取指定控制面与评测文件；嵌在 JSON 的输出尾部、调试和诊断字段在解码前跳过，最终只投影定型字段，程序异常只保留类别。路径由固定结构与校验过的 ID 构造，仓库内来源用相对位置，不跟随符号链接。没有原始输入、源码、候选大输出、任意日志、个人身份、请求/回复、思维链或凭证；重跑程序需另备的输入、代码、环境及终稿归档。
