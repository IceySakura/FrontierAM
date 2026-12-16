# FrontierAM 模型交付物离线备份

`var/paper/submissions/` 是一个独立的私有备份目录。一起保留 `restore.py`、`index.json`、
所有 `blobs-*.gz` 和 `summary.json`。不需要原仓库、store、评测环境或第三方 Python 包。
这些文件没有加密；不要公开发布。程序不上传、不调用模型，也不执行交付物。

## 离线还原

在备份目录中使用 Python 3.10+。先验证，再从 `index.json` 的 `sources` 选择记录。
以下 `$SUBMISSION`、`$RUN`、`$TEST` 表示索引中的值（`test` 形如 `test-01`）。目标必须不存在且父目录已存在。

```bash
python3 -I -B restore.py verify
python3 -I -B restore.py restore --submission "$SUBMISSION" --out ./final
python3 -I -B restore.py restore --run "$RUN" --test "$TEST" --out ./snapshot
python3 -I -B restore.py restore --run "$RUN" --out ./source.tar --tar
```

- 不指定 `--test` 时恢复终稿。一个编号对应多个 store 时加 `--store store-v63` 等限制。未关联正式提交的快照按 `run` 查；缺少标准 `run` 的旧终稿按 `submission` 查。
- 恢复到目录时只写普通文件和原权限位；`--tar` 生成规范化 `source.tar`，可与 `--test` 合用。
  每个文件都校验内容摘要；完整记录有原始清单的 `archive_sha256` 时，重建的 tar 也必须一致。
  有缺口时只能重建保留部分，不代表原始 tar。`omitted` 是这条记录的缺口数。
- 先查看 `gaps`；缺文件不等于评测失败，能还原文件也不保证可编译或可运行。恢复过程不加载二进制、权重或提交代码。请继续把还原结果当作不受信任的代码。

## 来源和边界

按终稿、测试快照两阶段处理，每阶段先 `store-v63`、`store-dual-ten`，再 `store`、`store-v62`
及其他带模型提交的 store。不按榜单、模型版本、状态或成绩筛选。终稿取 `origin=agent` 的
`submissions/<submission>/source.tar`，缺失时查相应 `dev-runs/<run>/task/source.tar`。
另收没有正式提交编号的已冻结开发终稿和 `dev-runs/<run>/evaluations/test-*/source.tar`，
包括中断、失败或已被替换的尝试。已有开发条件或测试目录但尚无终稿的尝试也记录缺口。
双任务 TTS 的独立冻结副本只用于补缺；不再复制 curves/public 的评测副本。

只读取冻结归档、对应 `source_manifest.json` 和识别尝试所需的有限元数据，不导出原始元数据。
不读会话、调用日志、提示、评测输入、反馈或评分报告。跳过手工、参考和已识别的脚本/模拟提交。
按相对路径、文件类型和内容检查源码、说明、Lean、必要配置、数值权重、ELF 和可检查的源码包。
NPZ 只允许基础数值数组和随附的短标识符，校验类型与尺寸、检查解码后的标签，不反序列化对象。
保留格式合规的 FFTW 计划、构建标记、预计算脚本和包含计量常量的编译源码；不读取程序中所指的主机文件。
路径越界、链接、缓存、数据、日志、凭证或会话特征、无法检查的格式等按类别计数，不存被拒文件的名称、内容或摘要。
这是保守的规则筛查，不能证明任意模型生成的二进制、混淆内容或嵌入源码的数据都无风险。

## 格式与计数

- `sources[]` 包含 `store, run, submission, task, model, protocol, setting`，快照另有 `test`。无法从可信元数据获取的字段为 `null`。
  `files[]` 每项是 `[相对路径, mode（十进制）, 内容 SHA-256]`。`gaps` 只给原因和数量。
- `blobs[摘要]` 为 `[原始字节数, [[分卷编号, 字节偏移, 压缩字节数], ...]]`。
  同一文件跨所有终稿和快照只存一次。每个 8 MiB 原文块（末块可更短）是独立 gzip 成员，
  每卷最多 64 MiB。不要将整卷解压为 tar；用索引定位块。
- `summary.json` 的 `attempts` 为索引记录数，`present` 为找到归档的记录数，`available` 为至少可恢复一个文件的记录数，
  `complete` 为没有任何省略的记录数，`cache_only` 只缺编译缓存。`no_tar` 是缺整个冻结归档的记录数，其他文件级缺口按出现次数计。
  `logical_bytes` 是全部可还原文件的合计大小，`unique_bytes` 是按文件去重后的大小，`packed_bytes` 只统计 gzip 分卷。
  清单只用于去重和完整性；相同名字和内容的重复成员复用检查结果，依赖冻结清单可信。跨路径仍按内容去重存储。

## 本机增量导出

在仓库根目录依次运行，任何时候只占一个 dev 槽。本机若需单独验证或测试恢复，同样使用该前缀。

```bash
paper_sources() {
  PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py \
    --kind dev --pin --memory-gib 2 --label 'paper sources' -- .venv-ops/bin/python "$@"
}
paper_sources scripts/paper/test_submissions.py
paper_sources scripts/paper/submissions.py export
paper_sources var/paper/submissions/restore.py verify
paper_sources scripts/paper/test_submissions.py --saved
```

`--saved` 使用临时目录抽取实际归档，核对规范 tar 和文件权限，然后清理，不运行交付物。
重复执行 `export` 可追加新尝试、补原先没有 tar 的记录。扩展支持的格式后可执行 `export --retry-gaps`，
只在已保存成员与清单相符时重试缺口。按已冻结的同一尝试内容不再变化处理；
不会因 live store 清理而删去已保存记录。导出阶段定期提交索引，结束后逐一验证所有 blob 并写汇总。
发生中断时保留目录，重跑后再打包；不要在输出目录混入其他文件，也不要将恢复目标放入备份目录。
