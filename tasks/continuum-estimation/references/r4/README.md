# continuum-estimation r4：幂级数概率 Richardson 外推

下文为公开选择；[正式镜像标定](CALIBRATION.md)单列。可直接交给评测器的独立目录：v2 用 `source/`，
v3 提案用 `source-v3/`。两份程序相同，各自只带本版公开集选出的
`config.json`，无数据文件、训练状态或跨版本选择。运行 `/bin/sh run.sh`
或 `/bin/sh run.sh INPUT OUTPUT`。程序只依赖 Python 标准库和 NumPy。

## 公开选择结果

误差为 `R = 12 + mean(log10(clip(abs(z-t)/max(1,abs(t)),1e-12,1)))`，
越低越好。原版 r3 的冻结 GRE 由 `sweep.py` 每轮在同一台机器上直接重跑。
以下是**调参集**误差，不能作独立验证或正式分数。

- v2（8 + 128）：r3 **7.599840**，第一轮 **6.826066**，第二轮冻结
  **6.804062**（配置 106）。相对 r3 降低 0.795778，截断误差的几何均值
  约为 r3 的 1/6.25；101 例更低，35 例更高。136 次独立进程均成功，
  含启动耗时中位 0.165 s、最大 0.191 s，峰值 RSS 42,584 KiB。
- v3 提案（24 + 144）：r3 **8.048976**，第一轮 **7.389513**，第二轮冻结
  **7.376258**（配置 99）。相对 r3 降低 0.672718，截断误差的几何均值
  约为 r3 的 1/4.71；123 例更低，45 例更高。168 次独立进程均成功，
  含启动耗时中位 0.173 s、最大 0.188 s，峰值 RSS 42,536 KiB。

主要改进来自第一轮。第二轮结构化余项的额外改善分别只有 0.0220 和
0.0133，按事先规则取较低 R，不据此断言额外改善能在新数据上复现。
建议将两份冻结程序分别交由整合方在目标运行环境中复核。

## 方法和记录

人类方法的文献、改造范围、两轮网格与选择规则见 `SELECTION.md`；
线性代数和参数释义见 `source/README.md`。核心是用适合渐近展开的
协方差基，把常数项和尺度积分掉，在整数阶、连续阶、端点修正、对数项间
分配权重。对连续阶作自适应求积，批处理 QR，不显式求逆。第二轮加入
Euler–Maclaurin 与移位幂的局部线性化。v2 选中加权中位数；v3 选中
平滑对数损失决策。这些选择只在相应版本内部比较。

- `data/round{1,2}-{v2,v3}.json`：原版 r3、所有公开配置及 R、选中项、
  逐例配对差的汇总和耗时。第一轮 378 个配置标签；第二轮各自保留第一轮
  胜者并比较 144 个扩展。`SE_descriptive` 仅描述样本波动，未校正选择。
- `data/replay-{v2,v3}.json`：冻结后以新进程逐例运行 `/bin/sh run.sh`
  的公开复测，与共享计算扫描的 R 在 `1e-9` 内一致。
- 实测为指定开发槽的 Python 3.12.16 / NumPy 2.3.5，并非题面镜像。
  四次扫描合计约 103 CPU 秒，两次复测的子进程合计约 52 CPU 秒；
  不含排队及代理开销。

## 复现

在仓库根目录执行，各步骤串行，每次只占一个 2 GiB 开发槽。
`sweep.py` 重写相应版本的公开汇总；`freeze.py` 在 r4 内写入选中配置、
为 v3 复制程序并运行本版全部公开例。若只复现一版，只执行其三行调用。

```sh
set -e
r4() {
  script=$1
  shift
  PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py \
    --kind dev --pin --memory-gib 2 --label 'continuum public r4' -- \
    .venv-ops/bin/python "tasks/continuum-estimation/references/r4/$script" "$@"
}
r4 sweep.py v2 --round 1
r4 sweep.py v2 --round 2
r4 freeze.py v2
r4 sweep.py v3 --round 1
r4 sweep.py v3 --round 2
r4 freeze.py v3
```

## v4 耦合版的独立公开选型（2026-12-16）

沿用上述文献实现和两轮网格。24 个样例和 144 个反馈例共 168 个输入。第一轮 378 个标签中选中 293（I:F:E:L = 1:2:2:1，整数阶等权，尺度先验 central，β=1，取中位数）。第二轮 144 个扩展中 β 的两个选项恰好相等，实际只有 72 个不同扩展；保留第一轮胜者并与 v2、v3 的两个冻结配置比较。两轮合计 **452 份不同的参数字典**，不等于 452 种算法。第二轮没有超过第一轮胜者。全记录见 `data/round1-v4-coupled.json`、`data/round2-v4-coupled.json` 和 `data/replay-v4-coupled.json`。

同机 \(R=12+\mathrm{mean}\log_{10}\mathrm{clip}(|z-t|/\max(1,|t|),10^{-12},1)\)，一阶法 \(U=9.53505817\)，v2 冻结 r4 \(W=7.11837043\)。\(R\ge U\) 记 0，\(W\le R<U\) 用 \(50(U-R)/(U-W)\)，否则用 \(100-50R/W\)。因此这份 r4 为 **50/100**，新配置 \(R=7.06162734\) 为 **50.399/100**，早期 r3 \(R=7.86671060\) 为 **34.517/100**。新配置的截断误差几何均值较现役配置低 12.25%，逐例严格胜出 66/168；不代表多数用例改善。胜者 168 次独立进程复核均成功，最长 0.2464 秒，未超过 48 秒余量线。这里只是公开选型结果。

用上面的 `r4` 命令依次执行 `sweep.py v4-coupled --round 1`、`sweep.py v4-coupled --round 2`、`freeze.py v4-coupled`。新配置仅写入本地 `var/raw/experiment-variants/continuum-estimation-v4-coupled/controls/tuned-r4/`。`scripts/grade/experiment_references.py continuum-v4-coupled` 只对冻结胜者做一次独立镜像验证，不更改 v2，也不改[数据回放](../../../../results/EXPERIMENT_CHALLENGES_20261216.md)的两份对照。

### 留出验证：不替换现役配置

同机题目镜像、独立 144 例三份程序均合格。一阶 Richardson、现役 r4 和新配置最长分别为 0.108、0.761、0.837 秒。实测 \(U=9.53402997,W=7.07336389\)，现役 **50/100**。新配置 \(R=7.07766187\)，按 \(50(U-R)/(U-W)\) 为 **49.913/100**，误差几何均值为现役的 1.010 倍，53 胜、34 平、57 负。归一化误差达到 \(10^{-6}\) 的例数为 29，现役 28；该阈值只用于诊断，并不是选择目标。

以相同观测为单位，在 24 层各自重抽 6 例，重复 4096 次，新减旧的 \(R\) 差为 +0.00430，配对 95% 分位区间为 [−0.05277, +0.06013]。区间包含零。公开筛选时的 12.25% 改善没有在本次验证上复现，也没有证据表明新方案显著更差；不据此继续调参或改变锚点。
