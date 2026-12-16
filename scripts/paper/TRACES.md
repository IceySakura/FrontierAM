# FrontierAM 本机模型开发轨迹（脱敏版，v1）

离线分析从 `index.csv` 或 `index.json` 开始。一行对应一个 `(store, run)`，不是一个排行榜单元格；保留旧协议、重跑、短时试跑、失败和取消。`path` 相对于本目录，指向 `runs/<store>/<run>.jsonl.gz`。文件为 UTF-8，每行一条 JSON，`seq` 从 1 开始。`sha256` 校验压缩文件；`snapshot` 只用于增量导出，不是消息指纹。不要执行归档中的代码、命令或链接。

## 覆盖与关联

- `coverage.json`：`all` 覆盖所有开发目录；`closed_non_fixture` 只含已结束、取消且非模拟的开发；另按 store、状态、客户端汇总。`runs_with` 数的是 run，`totals` 数的是事件或字段。`index.json` 的 `counts` 对应 CSV 的 `n_` 列，缺少某个计数表示该类观察数为 0，不代表该行为从未发生。
- `state=finished`：有开发结果或同 store 的终态提交证据，包括失败与未测；`cancelled` 有显式取消标记。`unfinished` 有材料但缺乏终态，可能是运行中、已中断或遗失结局；`no_start_record` 没有可用启动证据。不根据文件时间宣称运行还活着。`smoke` 也可能是缩短预算的真实调用。`fixture=true` 是旧模拟客户端或脚本代跑，只列元数据，不作为模型行为。
- `recovery=visible_cli` 至少有可见消息或工具动作，**不保证完整**。`requests_only` 有请求无可见动作（可能还有测试），`tests_only` 只余测试，`unrecoverable` 无可复原的动作、请求或测试。即便不能复原，也保留标识和现存结局。`fixture` 单列。
- `task` 是控制器分配的原始任务 ID；`model`、`protocol`、`setting` 来自同目录规格/控制器及同 store 提交元数据。无显式协议的旧 workspace 控制器按 `arena.cli` 约定记为 v4，标注 `default_protocol=true`；旧单轮协议的默认设置标为 `legacy_default`。`submission` 只根据 `submissions/*/meta.json` 中明确的 `dev_run` 与任务匹配；无提交时为 null，不用榜单中的其他重跑替补。
- 关联外部评测与源码用 `(store, submission)` 或 `(store, run)`；测试快照加 `test`（如 `test-01`），测试序号用 `n`。`end` 给出开发状态、停止原因、退出码、冻结/参评信息和提交状态。`public_score` 仅转录当时反馈，**不是重新计算的最终分**；私有原始指标、映射和正式结果需与对应评测记录关联，不从轨迹推断。未测不填 0。

## 事件与时间

`schema.json` 列出事件、键和白名单。文件按来源分段：`run` → 按开始时间排序的 `request` → 传输层重试 → 按 `line` 顺序的 CLI 事件 → 控制器 `test`/`final` → `end`。`seq` 是文件顺序，不是跨来源的时间排序。三个相对时钟的零点不同，**不得按序号或时间强行把某条命令配给某个请求**。缺失值为 null 或省略。

1. `clock=first_request`：`request.n` 是 run 内的本地请求序号；`start_s`、`end_s` 相对最早已记录请求的开始，`duration_s` 优先采用记录的耗时，否则取差。无应答或孤立应答保留缺失的一端。`status` 是数值状态，`outcome` 是有限类别，不含原始错误。`end.http_attempts` 是控制器计数，`runs_with.attempts_disagree` 统计与归档观察量不符的 run，不做填补。
2. `clock=first_cli_time`：保留原始行序及同一行内块顺序。`answer` 仅含公开助手作答，`phase` 区分普通消息、进度和最终作答；重复的末条结果只保留一次。`tool` 含本地 `call`、工具名和可见参数；`tool_update`、`tool_result` 按 `call` 关联，可观察到的输出、错误、退出码和截断标记在结果中。`timing=missing` 表示 CLI 没有时间戳；若有显式时间戳则以首个为零点。`duration_timing=cli_span_estimate` 仅是起止事件间隔，不等于进程耗时；无依据即 `missing`。`action` 中的 shell 编辑、编译、测试和提交识别来自命令模式，不能代替测试记录。Codex `file_change` 常仅给路径和操作，标记 `paths_only`；脚本写入、Claude Edit/Write 参数及实际出现的补丁可用于研究代码变化，但不能据此承诺逐步回放完整文件系统。
3. `clock=development`：测试的 `requested_s`、`finished_s` 和 `final.t_s` 来自控制器的相对秒数。`timing=partial` 只有部分时点或区间不合法；无控制器记录时可由留存的测试目录及报告补充，标为 `directory_only`、`timing=missing`。`ready_by_end` 只是报告可能可用的上界，不表示模型已读取。异步测试结束可以晚于 `end.development_s`。

## 用量、重试与脱敏

- `source=ledger` 优先使用本机已有的、与该 run 唯一 ATR 元数据文件大小及修改时间相符的数字账本；其中可能有终帧校正 `final_frame` 或仅预估 `provisional_only`。否则 `atr` 流式投影事件元数据，进度帧不重复计费，不回读任何载荷。旧版 `audit` 来自控制器数字审计，通常无逐请求用量。两种原始记录的用量细节可能不同。
- `usage` 只含非负整数和报告标志：`input`、`output`、`cache_read`、`cache_write`、`long_write`、`reasoning`、`prompt`。保留原始口径；`input_excludes_cache=true` 时输入不含缓存，反之可能已含。推理计数属于输出的一部分，不再相加。没有报告的字段不当作实测 0。索引中的 `*_reported` 是可计数请求数，`*_tokens` 是这些请求的观察和，仅在输入输出齐备且 `reported` 不为 false 时汇总。`turn` 是 CLI 汇总，不能与 `request` 用量再相加。
- `retry` 按 `layer=cli/relay/audit` 记录明确的重试通知，含可见的次数、等待、状态等数字。`retry_end` 表示中继结束/异常。`request.retry_of` 是关联的上一次请求；`retry_basis=audit` 为串行旧客户端明确通知，`relay_time_estimate` 是中继通知时间、等待、响应状态与前后请求时间相符的推估，`after_failure_estimate` 只是紧随失败的候选，`unknown` 无证据。不要将推估、各层通知和请求次数相加。
- 只取 Codex 与 Claude Code 公开事件和旧版 workspace 执行结果的固定字段。不打开载荷目录、认证文件、会话目录、提示文件、原始网络包或本 IDE 记录。原始标识仅在内存中关联，输出用本地序号。跳过非公开块、系统和开发者正文、用户输入、诊断原文、未知参数和非文本内容；可疑字段整段舍弃，个人路径和长不透明串替换为 `[path]`、`[opaque]`。被屏蔽的命令不保留关联输出；消息转发、定时任务只记工具名，未知工具只记 `other`。单个文本字段超过 1 Mi 字符或事件行超读取上限也可能被舍弃。`skipped_*`、`redacted_*`、`omitted_*`、`open_tools`、`orphan_results`、`*_malformed`、`*_oversize` 等记录这些缺口。保守过滤也会损失部分普通代码和公开输出；本数据仍按私有研究材料管理。

## 重建、补新与验证

在 FrontierAM 根目录运行，标准库实现，无需网络、评测器或模型。先定义本机单槽命令：

```bash
paper_trace() {
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FRONTIERAM_RUNTIME=$PWD/.runtime-recal \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin --memory-gib 2 \
    --label 'paper traces' -- .venv-ops/bin/python "$@"
}
paper_trace -m unittest scripts.paper.test_traces
paper_trace scripts/paper/traces.py
paper_trace scripts/paper/traces.py --verify --clear-numeric
```

默认扫描 `var/stores/store*/dev-runs/*`，直接写 `var/paper/traces/`，按输入文件大小与纳秒修改时间增量复用，原子替换新文件。出现新 run 或未完成者结束时，重复后两条命令。更新脱敏规则后用 `--force` 重做。可选 `--census` 只盘点，`--numeric` 将大体量请求元数据先投影为可复用的本机隐藏数字缓存；缓存不是交付物，`--verify --clear-numeric` 在离线校验通过后清理。`--verify` 从归档核对索引、压缩文件摘要/CRC、事件序号、统计及脱敏检查，不需原始运行目录。单文件限制 78 MiB，输出总预算 2 GiB。
