# 指数传播：人类参照组 r2（2026-11-30）

依据 `results/BASELINE_POLICY.md`（11-27 修订：参照取本题公开数据上调好的最强人类实现；agent 按人类文献独立编写的实现可以入组，编写者不接触模型提交）。用户决定（11-30）：在公开数据上调出强人类参照，由 Gemini 4 Neon 作独立 agent（不在榜上的模型家族）。

## 组成（8 个成员）

| 成员 | 相对 r1 | 方法与出处 |
| --- | --- | --- |
| `chebyshev-r2` | 重调 | Tal-Ezer & Kosloff 1984；Bergamaschi & Vianello 2000；Higham 2008。两项级数分别定阶数、安全系数 8 → 12（r1 在 `control_diagonal` 上误差为容差的 0.1021 倍，超出 0.1 余量）、去掉每个请求开头一次多余的 SpMV |
| `expokit-r2` | 重调 | Sidje 1998。上游 `expokit.f` 不变；改链接系统 OpenBLAS/LAPACK（作者 README 记载的构建方式），Krylov 维数 m 按刚性 \(t\|L\|_\infty\) 与精度档取值，容差倍数按精度档放宽 |
| `slepc-r2` | 重调 | Hernandez, Roman & Vidal 2005；SLEPc 3.26 MFN。只把容差倍数 0.001 → 10 |
| `exputils-r2` | 重调（未入组） | Niesen & Wright 2012；ExponentialUtilities.jl 1.37.1。Krylov 维数按规模、刚性与精度档取值；容差倍数不变。私有实测因基础设施故障作废，参照组沿用 r1 的 ExponentialUtilities.jl 测量 |
| `lanczos-phi` | **新成员** | 自适应对称 Lanczos（Saad 1992；Druskin & Knizhnerman 1995；Hochbruck & Lubich 1997），Wang & Ye 2017 积分型后验误差控制，Higham 2008 的 \(\varphi_1\) 无相消计算；维数到内存上限时按半群性质分段推进。C99 从零编写 |
| `kiops`、`expmv`、`scipy` | 不变（r1） | 见 `NOT_RETUNED.md` |

各成员目录有 `README.md`（方法、出处、许可证、改动的参数）、`SELECTION.md`（选择规则，写于该成员任何调参运行之前）、`CALIBRATION.md`（每次运行的记录）。`exputils-r2` 与 r1 一样不入库 Julia 运行时、依赖与系统镜像（`.gitignore`），这些与 r1 逐字节相同；`slepc-r2/lib` 与 r1 的库文件相同。

## 规则与数据

- 只用公开数据：v2 公开开发集的 72 例（含 v3 反馈集的 43 例与 8 个对照例），带审计过的参考解；私有 74 例不参与任何选择。
- 合格：72 例中没有任何请求精度不合格，完成的请求最大误差 ≤ 0.1 ×（atol + rtol·\|y_ref\|∞）（与 r1 标定规则相同的 10 倍余量）；超时只算该成员在该例失败。
- 选择：合格配置中取最快者。计时在评测镜像内、评测槽代理分配的单核上，与同一时段测的 r1 成员交替进行；差距小于约 20% 时重复测量。
- 参数只依赖接口输入（规模、非零元、\(t\)、精度档、请求数），不随机器速度变化，不按用例特判。

## 隔离核查（2026-11-30，由维护者完成）

agent 只在隔离目录 `/data/workspace/exp-r2-agent/` 工作：其中只有公开题面与工具、r1 参照组 7 个成员的人类源码、72 个公开例与 r1 标定规则（事先扫描，无模型解法内容）。核查其完整工具调用记录：读文件 59 次全部在该目录内；没有联网检索；对仓库只运行了评测槽代理与公开评测两个脚本；没有读取任何模型提交、分析报告、`chebyshev2`（11-11 因技术清单取自模型解法而弃用）或对话记录。

## 公开结果（43 个反馈例，`tuning/evals/`，详见 `SUMMARY.md`）

每例 \(r_i\) = 耗时 ÷ 参考时间，每例得分 \(100/(1+r_i)\)，参考记 50 分。

| 参照组 | 每例取最快者的平均得分（相对 11-09 存档的 r1 最快者） | 相对今天同期测的 r1 |
| --- | --- | --- |
| 只用重调的 4 个成员 | 56.10 | 58.01 |
| r2 全部（加 `lanczos-phi`） | 60.00 | 61.73 |

也就是说，r1 的最快者在 r2 参照下约得 38 分。逐例最快：`lanczos-phi` 29 例、`chebyshev-r2` 12 例、`expokit-r2` 2 例；刚性 geometric 图上快 3–4 倍。

## 私有集标定

重调与新增的成员在私有 74 例上按正式候选评分各测 3 次（`private-measurement.json`；`scripts/grade/exp-panel-r2-private.py`）。`exputils-r2` 的测量因基础设施故障作废（74 例中 38 例容器清理超时、一个分片评测器异常退出），ExponentialUtilities.jl 与 KIOPS、expmv、SciPy 一样沿用 r1 的 11-09 实测。每例参考时间取 8 个成员中 3 次都合格的最快者；逐例最快：{'kiops': 0, 'expmv': 0, 'scipy': 0, 'exputils': 0, 'lanczos-phi': 55, 'chebyshev-r2': 17, 'expokit-r2': 2, 'slepc-r2': 0}。30 个 v6.3 格按已存的逐例用时重算（`scripts/rounds/exp-panel-r2-rescore.py`，记录 `var/stores/store/reruns/exp-panel-r2-rescore.jsonl`），旧分数留档 `score.panel-r1.json`。此后 `exp2-suite-score.py` 对 exponential-v3 默认使用 r2；迭代测试的公开反馈仍按 r1 参照组（与此前所有尝试一致）。
