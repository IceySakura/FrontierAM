# fluorescence-deconvolution-v3：r5 公开候选

**达到预设的公开推荐条件。** 冻结的四视图 r5 在两组上均降低了原 r4-fast 的
平均误差，独立反馈 77/96 例改善，代价是均时由 0.455 s 增至 0.714 s。
128/128 例合法，最慢 0.8453 s，低于 1.00 s 目标和 1.25 s 硬限。
保留原参照不动；没有更改锚点。

本目录是人类 r4-fast 的独立调参和验证脚本，不是评分器或正式校准。筛选协议先写在
`SELECTION.md`。只用 `fluorescence-deconvolution-v3-final` 的 32 个 samples
选参数；冻结后只检查一次独立的 96 个 feedback。真值只进入外部 nMSE 计算，
推理只读取本例的 `observed`、`psf` 和包内固定权重。不重训，不按标签、编号、
PSF 类别或参数区间选择算法。

## 算法和筛选

起点是 Aggarwal 等（TMI 2019）的 MoDL、Zhang 等（CVPR 2020）的 USRNet 和
人类 r4 的两阶段共享 FiLM 3D U-Net 实现，沿用精确零延拓前向、伴随、Tobit
删失处理、五移位 CG 反卷积特征和第二阶段 4 步加权 CG。联合翻转或交换横向
坐标时同时变换 PSF、特征、观测和条件向量，逆变换后平均（Lim 等，CVPRW
2017）。`adapt.py` 实现新增数值步骤，`assemble.py` 接入原推理图。详见
`SELECTION.md` 的公式和出处。

* `screen.py core`：18 组单视图设置，包括原始估计、物理投影和新噪声矩估计。
  后者用单位能量 `(1,-2,1)⊗3/√216` 残差、与滤波支撑不相交的 `5³−3³`
  壳层分组，按零比例反解 Poisson-Gaussian 负尾矩，再做加权方差拟合。
  该估计和保留旧 FiLM 条件的变体均未优于原估计。单视图原始 E 0.1701332，
  仅把散粒噪声工作权重乘 0.75 时为 0.1686537，32 例中 26 例改善。
* `screen.py cross`：14 组进一步比较。散粒项乘 0.5 时 E 0.1676507；
  再将多移位 CG 从 8 步延长至 10 步，E 0.1671427。乘数是送入展开网络的
  **有效正则化权重**，不声称检测器的物理光子数翻倍。
* `ensemble.py`：原算法和两组晋级方案各运行 6 个联合变换，复用两个阶段的
  输出比较 2/3/4 视图及阶段松弛。合计每例 50 次昂贵单视图推理。较优组合
  为工作权重 0.5、归一化分母 `1.06 RMS(y)`、10 步多移位 CG、松弛系数 1；
  2/3/4 视图未校正 E 分别为 0.1654059 / 0.1650381 / 0.1648705。以上均是
  进程内样例筛选量，不是冷启动成绩。
* `correction.py`：在相同样例上试附加回投和正则化 CG，比较原始残差、
  Gaussian Tobit、Poisson-Gaussian 负尾条件均值、逆方差加权、强度预条件、
  分离的轴向和横向细节、边界灵敏度、增益和幂次。对每组比较逐例配对差，
  去掉任意一例均应改善；额外后处理总体收益小于 0.0001 不采用。
* `verify.py`：32 个样例的最大伴随内积差 7.11e-15，联合变换后前向最大
  逐元素差 1.67e-16；另检查了壳层、噪声的物理投影及校正方向下降性。

## 选中的校正

4 个视图为恒等、三轴翻转、翻转 Y 后交换 Y/X、翻转 Z 和 X 后交换 Y/X。
记平均重建为 `x`，正向卷积为 `A`，`μ=max(Ax,0)`。这里恢复原始估计，
仅按题面投影为 `a=clip(a₀,1/200,1/12)`、`s=max(s₀,0.003,0.6a)`，
而不再乘先验中的 0.5。令 `v=aμ+s²`、`W=mean(v)/v`、`S=max(Aᵀ1,0.05)`；
正观测的残差取 `r=y−μ`，被截到零的观测取 Gaussian Tobit 条件残差
`r=−√v φ(μ/√v)/Φ(−μ/√v)`。末尾只做一次带强度权重的非负投影回投：

`D=clip((x/max(mean(x),1e−10))^1.5,0.05,50)`，
`x_out=max(0,x+0.05 D Aᵀ(W r)/S)`。

在 32 例四视图结果上，未校正 E 0.1648705，线性强度权重和 0.1 阻尼回投
为 0.1644958，局部细化权重指数、上限和阻尼后为 0.1643764（较未校正改善
27 例）。额外 CG、幂律标定、边界增益和锐化未通过晋级标准。相同流程的
三视图 E 0.1645241，二视图 E 0.1648442。四视图比三视图改善 21 例，
去掉任一例后平均差至多 −0.0001160。

## 测量口径

`measure.py` 在同一个非优先、单核 dev 槽内串行轮转三个程序。每例新进程
`python -I -B solution.py INPUT OUTPUT`，从创建至正常退出计时，硬限 1.25 s。
检查形状、类型、有限非负值和无多余字节。编译和外部评分不计时。原始指标
`E = mean min(1, mean((x̂−x)²)/max(mean(x²),1e−12))`，float64、含边界。
每个 split 单独重测 `U=RL20` 和 `W=r4-fast`：
`E≥U → 0`，`W≤E<U → 50(U−E)/(U−W)`，`E<W → 100−50E/W`。
任一提交侧失败全项 0；基础设施失败不计量。强参照 50/100。

`rl20.py` 是按题面独立实现的 20 次 Richardson–Lucy 对照：以
`max(mean(y),1e−12)` 初始化，同一零边界卷积，按 `Aᵀ1` 归一，分母保护 `1e−12`。
未读其他评测包，不声称与官方弱解逐位相同。强解从人类源码重新组装，逐文件摘要和原
`var/raw/fluorescence-v3-fast/source` 一致。公开实测不换算私有分数。

## 2026-12-16 本机公开冷启动

按指定 `.venv-ops` 主机环境（Python 3.12.16，NumPy 2.3.5，两次均为逻辑核 16）
实测，非题面容器。
不主动清系统页缓存。时间均为均值 / p95（向上取整秩） / 最大值，单位秒。

* samples 32：同机 `U=0.52776631`（0/100），`W=0.16919401`（50/100），
  r5 `E=0.16437642`，`100−50E/W = 51.42/100`。逐例胜 24/32，
  平均差 −0.00481759，去掉任意一例后平均差至多 −0.00438506。
  RL20 0.1769 / 0.2096 / 0.2110；r4-fast 0.4248 / 0.4695 / 0.4849；
  r5 0.6894 / 0.7452 / 0.7457。均 32/32 合法且不超 1.00 秒。
* 独立 feedback 96：同机 `U=0.48470050`（0/100），`W=0.17275935`（50/100），
  r5 `E=0.16908963`，`100−50E/W = 51.06/100`。逐例胜 77/96，
  平均差 −0.00366972（相对降低 2.12%），去掉任意一例后平均差至多 −0.00346775。
  RL20 0.1949 / 0.2364 / 0.2544；r4-fast 0.4553 / 0.5087 / 0.5170；
  r5 0.7144 / 0.7942 / 0.8453。均 96/96 合法且不超 1.00 秒。

r4-fast 和 r5 的未封顶 nMSE 均值与各自的 E 相同；RL20 的未封顶均值分别为
0.72142494、0.64715717。独立检查和再次组装均通过 `frozen.json` 的源码摘要
核对。这个摘要覆盖每个文件的名称、执行标记和内容，不含本机构建的 `direct.so`。

## 从仓库根目录复现

```bash
r=tasks/fluorescence-deconvolution/references/v3-r5
lease_py() {
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FRONTIERAM_RUNTIME=$PWD/.runtime-recal \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  nice -n 19 .venv-ops/bin/python scripts/ops/with_lease.py --kind dev --pin \
    --memory-gib 2 --timeout 7200 --label 'deconv v3 public r5' -- .venv-ops/bin/python "$@"
}
lease_py "$r/assemble.py"
```

只组装候选用上面一条命令。`assemble.py` 先将 `../v3-r4-fast/assemble.py`
的工作目录重定向到 `var/raw/fluor-v3-r5/r4-fast/`，再从人类
`../r4/source/modl_usr_2s_m.npz` 原样重排权重，复制 SIMD 内核、构建脚本和
权重，生成独立的 `var/raw/fluor-v3-r5/source/`。无硬链接或软链接，不改
原推理目录。按 `frozen.json` 核对包摘要。若要本地运行，加 `--build`；
正式拷贝源码包时无需 `.so`，应在推理机上用 GCC `./build.sh` 构建。

仅在新的暂存区完整复现实验时，按顺序在上面的函数下运行：

```bash
lease_py "$r/screen.py" core
lease_py "$r/screen.py" cross
lease_py "$r/ensemble.py"
lease_py "$r/verify.py"
lease_py "$r/correction.py" 4 3 2
lease_py "$r/correction.py" --polish 4 3 2
lease_py "$r/measure.py" samples --views 4
lease_py "$r/measure.py" feedback
```

逐例日志和汇总只存 `var/raw/fluor-v3-r5/`。冷启动日志独占创建，已验证的
反馈集不能再用于选参。`measure.py feedback` 必须先验证样例冻结文件和
三个源码包的摘要；不会接受新的参数。
