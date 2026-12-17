# exponential-v3 公开人类候选：融合双向量 Clenshaw

2026-12-16。可独立接入的目录为 `fused-cheb/`：`build.sh`、`run.sh` 和
`fused_cheb.cpp`，依赖 Linux、G++ 和 C++17 标准库。只看 FAMEXP2 字段和
实际数值，单线程，无运行时库查找、落盘缓存、实例识别或预取后续请求。
不改动现有参考。预登记、文献和试验上限见 [SELECTION.md](SELECTION.md)。

## 算法及可复查的改动

设 `U` 为谱上界，`M=I−2L/U`，`a=tU/2`。在 `[-1,1]` 上按不把常数项
减半的约定展开 `F(x)=exp(a(x−1))` 和 `Q(x)=(1−F(x))/(a(1−x))`。
NIST DLMF 10.35.2 给出 `f₀=exp(−a)I₀(a)`、`fₖ=2exp(−a)Iₖ(a)`（k>0）；
用 Miller 反推相邻比值，以 `F(1)=1` 归一化。由 `a(1−x)Q=1−F`
及 `2xTₖ=Tₖ₋₁+Tₖ₊₁` 得
`qₖ₋₁−qₖ=(qₖ−qₖ₊₁)+2fₖ/a`（k≥2），
`q₀=f₁/a+q₁−q₂/2`。长双精度计算系数及两条尾和。

与 r2 分别对两个向量做 Clenshaw 不同，同一阶的系数向量为
`zₖ=fₖ b₀ + t qₖ b₁`。直接在稀疏乘法输出处加它：
`wₖ=2M wₖ₊₁−wₖ₊₂+zₖ`，最终 `y=M w₁−w₂+z₀`。因此 D 次多项式只需
D 次 SpMV 和一个递推，不需要构造 `b₁−Lb₀` 或两组 Krylov 基。这是
Clenshaw (1955) 的线性应用，贡献是联合实现和数据布局，不主张新逼近定理。

* 初始 `U` 用最大绝对行和。当 `tU≥128` 或复用且 `tU≥4` 时，做四次
  正向量缩放，取初始上界与各 `max_i (|L|v)_i/v_i` 的最小值。每轮将
  权重归一化并设正下限；对上界留浮点裕量。不是把幂法估计当成上界。
* 因 `||Tₖ(M)||₂≤1`，两条系数尾和分别乘 `||b₀||₂`、`t||b₁||₂`
  再相加给出截断误差估计 `E`。选公共次数，检查
  `32E ≤ atol+rtol·max(0,||y||∞−E)`，否则用纯绝对预算重算。初始
  量级估计按 `tU≤1`、`≤16`、更大区间取最大输入量级的 1、1/4、
  1/64；长区间且初值项占优时直接用绝对预算。此检查不包括所有舍入
  误差，也不把有限 Miller 起点当作精确无穷尾和。零时间、零矩阵和
  对角矩阵按连续极限单独处理。
* 预计至少 16 次乘法、至多 9 种实际列偏移且占用率至少一半时，
  按 DIA 跨行 SIMD；逐项确认相反对角线完全相同后，才让二者共用存储。
  否则保留完整值。非 DIA、`tU≥4`、平均行宽不超过 16、预计至少
  64 次乘法时，尝试 Cuthill–McKee 后的 SELL-8-256，填充超过 1.5 倍
  退回 CSR。行列和右端同置换，结果反置换。其余用直接 CSR。
  预计乘法数用请求数乘单位输入范数下的级数次数估计。缓存只在会话内
  复用。`-fopenmp-simd` 只启用向量化，不创建 OpenMP 工作线程。

## 分阶段筛选和 72 例精度

每轮在一个非优先 dev 租约内串行执行，READY 后计时，含矩阵传输、
转换、全部往返和进程退出。开发验证使用公开 loader、wire 和逐向量
`_check_output`，`wait4` 观测子进程资源，15/150 s、3 GiB。与正式
容器计时分开。每份 JSON 都保留了独立进程样本；早期筛选日志中的
省略参数采用当时的默认值，以下说明关键变动。

* [首轮](results/screen.json)：安全因子 32、初始量级除 16、无谱缩放、
  `tU≥4096` 用 Reinsch、DIA 上限 16/占用 0.7。二维扩散 p7 复用：
  r2 Chebyshev 1.2524 s，融合 CSR 0.5455 s，融合 DIA 0.2207 s。
* [区间](results/intervals.json)：四次缩放把一个几何图的 `tU`
  从 30000 降到 18630.65。相同系数下三维扩散 p10 单次由端点
  递推的 0.1927 s 降到普通递推的 0.0723 s，误差仍小；普通递推
  入选，端点形式只留作对照。
* [布局](results/layouts.json)：压缩后二维扩散 p7 复用 0.1436–0.1451 s，
  未压缩 0.1732 s；不规则图的重排收益随输入而变。[策略复核](results/policy.json)
  包含自适应初始次数和更保守的纯绝对预算。对平均行宽 >16 的 CSR，
  [三重复](results/longrows.json) 中 p10 复用的普通内积 0.1109 s，
  强制 SIMD 归约 0.1559 s；最终选普通内积，保持 DIA/SELL 向量化。
* [最终 72 例](results/strict72.json)：72/72，其中 8 个控制例，40 个
  单次、32 个复用会话，共 552 个输出。最大混合无穷范数误差比
  `0.0211436147`（`control_reuse` 第 15 请求），低于预登记上限 0.1。
  最慢单次 1.509 s，最慢复用 33.624 s，均为长区间几何图。

## 同槽复测

[五个公开反馈扩散会话](results/paired.json) 每例、每个程序均跑三个
全新进程，交替正逆序。取 r2 Chebyshev 和 r2 Lanczos-phi 两个三次合格
中位数的较小值作局部对照；这两者包含五例上所有 r3 公开最快成员，
但此处不是重测全组。Lanczos 的 C 源码未改；宿主无系统 LAPACK 链接名，
开发复测把四个 Fortran 符号映射到已安装 SciPy 的 LP64 OpenBLAS。

* p4 单次 22.52 / 32.71 ms，复用 110.94 / 434.39 ms。
* p7 单次 25.63 / 40.64 ms，复用 148.35 / 515.27 ms。
* p10 单次 30.05 / 130.10 ms。

斜线前为候选，后为上述局部最快对照。五例均缩时超过 10%，不据此报整卷分。

## 43 例公开反馈

[容器计时原始记录及源码哈希](results/feedback43.json)：公开驱动在独立
临时存储中完成一整个分片，43/43 例合格（41 计分、2 控制），共 343 个
输出，最大误差比 0.00676341。容器组内存峰值 38,191,104 字节；最慢单次
0.8414 s、最慢复用 15.9450 s。公开驱动实际每例只跑一次，不是正式三次
中位数。排队和容器启动不属于会话计时。临时 suite 号只用于日志溯源，
未在共享存储中登记该候选。

[与同机 r3 比较](results/feedback43-vs-r3.json)：令 \(r_i=t_i/t_i^{r3}\)，
计分例按 \(100/(1+r_i)\) 逐层等权平均，控制例失败则为 0。r3 对自身为
**50/100**。候选**单独**为 **44.24/100**，41 例中胜出 9 例，6 例节时
超过 10%，其中 4 例为网格扩散。只将其作为额外成员，原成员全部保留，
则新组对旧组的时间比是 \(\min(1,r_i)\)，几何均值 0.92810；
逐例按同一公式换算并逐层平均为 **51.77/100**。不是以几何均值代入打分。

## 正式复核方案（2026-12-17，测量前确定）

使用上述唯一配置。公开临时存储已经释放；在正式反馈库另登记一份 43 例
测量，作为后续反馈的唯一新增记录，不在两个计时中择优。完整合格后，
按正式候选的相同规则，独立评 74 个会话，每例三次；七个分片用一个共享
槽依次处理。沿用 r3 的逐例最优规则，原九成员与历史用时全部保留，新增
成员只有三次都合格才有资格竞争。要求全组在所有 74 个会话均有合格计时，
最快者有 20% 时限余量，且至少改善一个计分会话。满足后才能重算历史终稿
和实验 TTS，不改模型计时、原反馈回执和历史双考。正式集不用于选参。

## 复现

从仓库根目录顺序执行。校验与计时的结果标签不能覆盖已存在的原始样本。
公开计时使用项目自带的 Python 环境；其原驱动会自行申请单个 shared、
非优先租约，不嵌套 dev 租约。只将公共驱动的临时候选存储改到二进制
暂存区，并用本地回调保留自己的逐例原始数据；不创建共享提交或修改面板。

```sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FRONTIERAM_RUNTIME="$PWD/.runtime-recal"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
r4=tasks/exponential/references/r4
dev() {
    nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin \
        --memory-gib 3 --timeout 7200 --label 'exp3 r4 public' -- .venv-ops/bin/python "$@"
}
dev "$r4/bench.py" build fused-cheb chebyshev-r2 lanczos-phi
dev "$r4/bench.py" run strict72-check all --cmd 'fused=fused-cheb'
dev "$r4/bench.py" run paired-check grids --repeats 3 \
    --cmd 'fused=fused-cheb' --cmd 'cheb=chebyshev-r2' --cmd 'lanczos=lanczos-phi'
nice -n 19 nexus/.venv/bin/python "$r4/feedback.py" feedback43-check --strict strict72-check
dev "$r4/compare_public.py" --run feedback43-check
```

仅候选需要接入时，交付 `fused-cheb/` 的三份文件，构建、运行均无额外参数。
局部测试构建指定临时输出到 `var/raw/exp3-r4/`，原驱动对隔离的提交副本
调用默认 `./build.sh` 和 `./run.sh`。
