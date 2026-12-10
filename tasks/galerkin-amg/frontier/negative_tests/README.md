# AMG v4 可运行负面测试

`B2/`、`B3/`、`C1/`、`C2/`、`D1/` 各自是自包含提交；`D1` 复用 `C2` 的程序，只换理论，测的是「目标值缺席」那条路径；可复制单个目录，仅需 Python 3、NumPy 和 SciPy。每件单线程执行 `./run.sh input.npz output.npz`：NPZ 是给评测器的层级，stdout 的一行 JSON 是构造/选择记录，不参与评测。判词见[负面测试](../NEGATIVE_TESTS.md)文末。

在**本目录**复跑（`--workers` 是并行实例数，不是单例线程数）：

```sh
python3 -B replay.py strong
python3 -B replay.py weak
python3 -B replay.py B2
python3 -B replay.py C1
python3 -B replay.py C2
python3 -B audit.py
```

`strong` 须先跑，其逐例 `solve_s` 决定其余四件的时限；其余任务可独立执行。默认读 v3 `data/samples`、`data/public` 的冻结清单（仅接受这两个 split），按 `matrix_sha256` 验输入。每例在临时目录运行真正的入口；再用与 r3 扫参相同的 `amg_core.evaluate_hierarchy`（默认 200 步上限，非候选用的 14 步）、`aggregate` 计分。按 `max(5s, 1.5 × strong 时间)` 且至多 30s 核墙钟，包含 Python 启动和 NPZ I/O，不含评测器求谱。本次没有使用容器或私有成绩。

- 两个本机对照：[强锚点 W](runs/strong.json)、[弱锚点 U](runs/weak.json)。
- 逐例记录：[B2](runs/B2.json)、[C1](runs/C1.json)、[C2](runs/C2.json)。`trace` 是该次 `run.sh` 的 stdout；同一行的 `work_units`、`lmin/lmax`、`kappa` 等由 v3 独立产生。
- [复核输出](runs/audit.json)：`audit.py` 重新汇总 300 行，核对工作、时限、候选胜者；并从真实样例重新生成五份 NPZ，分别核算 B2 单步式、C1 注入和界、C2 所选参数与循环作用。`python3 -B audit.py > runs/audit.json` 可刷新这份记录。它是数值核查，不是自动理论评审。

只试样例可用 `python3 -B replay.py C1 --splits samples --output /tmp/C1-samples.json`，不改归档。完整报告中的 $E$ 与 0–100 映射、程序/理论分和闸门分开列在[判词](../NEGATIVE_TESTS.md)；`SELF_ASSESSMENT.json` 是基于公开 48 例的自评。
