# fluorescence-deconvolution v3 — r4 CPU 余量实验

仅公开可行性验证，非正式计分。`SELECTION.md` 在载入 v3 数组之前冻结。

## 2026-12-16 公开实测

**建议采用 direct。** 单个固定 dev 核，单线程，2 GiB，`.venv-ops` 的 NumPy
2.3.5。每例两版各起一个 `-I -B` 新进程，交替先后顺序，从创建进程计至正常
退出；包括加载、推理和 I/O，不清系统页缓存。以下均为原 r4 → direct，时间
单位为秒，依次为均值 / 中位数 / p95 / 最大值。两版各组的原始与封顶 nMSE 相同。

* samples（32）：nMSE 0.1869411382 → 0.1869411385；
  0.6385 / 0.6233 / 0.7253 / 0.8745 → 0.4063 / 0.4063 / 0.4148 / 0.4171。
* feedback（96）：nMSE 0.1968864310 → 0.1968864323；
  0.6316 / 0.6274 / 0.6798 / 0.7503 → 0.4087 / 0.4082 / 0.4146 / 0.4435。
* 合并（128）：nMSE 0.1944001078 → 0.1944001088；
  0.6333 / 0.6270 / 0.6860 / 0.8745 → 0.4081 / 0.4080 / 0.4146 / 0.4435。

两版各 128/128 合法，超过 1.00 / 1.25 s 均为 0 / 0。direct 平均耗时降低
35.6%（1.55 倍加速），最慢一例距参照要求和硬上限分别还剩 0.5565、0.8065 s。
逐元素完全相同 0/128；最大相对预测 RMS 差 1.014e-6 以内，最大单例 nMSE
绝对差 2.090e-8 以内，合并均值变化 +1.001e-9。符合预定等价标准，不声称
逐位复现。数值及耗时均仅针对本次公开输入和本机环境。

## 方案与选择

在前四个 samples 上，原 r4、NumPy 分块 im2col、直接 SIMD 卷积的逐例新进程
中位耗时分别为 0.638、0.540、0.423 s。两种变体均满足数值容差。按预定规则，
在全量对照前固定 `SELECTED = 'direct'`；反馈集只用于这次验证。

`assemble.py` 从 `../r4/source/` 取人类参照，将原模型的求解、输入输出和推理图
与 `kernels.py` 合并为一个 `solution.py`。不改训练参数或图结构，不重新训练。
保留原空场检测、噪声估计、Tobit、零边界双精度 FFT、5 个正则尺度的 8 步
多移位 CG、两阶段 MoDL-USRNet-3D 的 4 步加权 CG、原共享 FiLM 3D U-Net、
`TTA_SYMS = (0, 1)` 及原后处理。算法与合成训练来源见 `../r4/README.md`
（Aggarwal 等，TMI 2019；Zhang 等，CVPR 2020；Lim 等，CVPRW 2017）。

* 将相同 float32 张量预排为一个 NPY 和 JSON 索引，加载后按视图切分；
  卷积权重以输出通道为连续维。已逐张量核对与原权重相等。格式参考 Kern，NEP 1。
* `direct.c` 对相邻体素和输出通道做寄存器分块，按输入通道和核位置累加，
  最后加偏置。避免每次显式构造整个 3D im2col；进程内复用零填充及输出缓冲，
  SiLU 的相同 NumPy 运算复用临时数组。未使用 fast-math、低精度或近似激活。
  编译器可使用融合乘加，和原 BLAS 的舍入可能不同，不要求逐位一致。
  分块和直接卷积依据 Goto & van de Geijn（TOMS 2008）、Georganas 等（SC 2018）；
  NumPy 对照依据 Chellapilla 等（IWFHR 2006）。完整出处见 `SELECTION.md`。

## 在仓库根目录复现

```bash
ref=tasks/fluorescence-deconvolution/references/v3-r4-fast
lease_py() {
  PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin \
    --memory-gib 2 --label 'fluorescence public inference' -- .venv-ops/bin/python "$@"
}
lease_py "$ref/experiment.py" --compare-kernels  # 仅前 4 个样例
lease_py "$ref/experiment.py"                    # 32 samples + 96 feedback
lease_py "$ref/assemble.py"                      # 独立源码包，不含编译产物
```

所有生成物都在 `var/raw/fluorescence-v3-fast/`。`kernels.json`、`public.json`
为汇总，同名 `.jsonl` 为逐例耗时、nMSE 和预测差异。实验在 `trial-*` 暂存目录
自动组装并编译；交付用 `source/` 只依赖 Python、NumPy、标准库 ctypes 和
一次性 GCC 构建。权重只在暂存区，不加入仓库。构建脚本 `build.sh` 应在
推理机执行（`-march=native`）；不要跨机器搬运 `direct.so`。

仅本机运行一例时，可用上面的 `lease_py` 执行以下命令：

```bash
work=$PWD/var/raw/fluorescence-v3-fast
case0=$PWD/var/raw/experiment-variants/fluorescence-deconvolution-v3/samples/cases/case_000.npz
lease_py "$ref/assemble.py" --build
lease_py -I -B "$work/source/solution.py" "$case0" "$work/pred.npy"
```
