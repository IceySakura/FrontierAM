# blackbox-cubature

在 [0,1]^d（d = 2、3、5、8）上估计未知函数的积分；程序只能按点向评测器查询函数值，每例最多 2048 个点、30 秒，按与参照同例配对的误差增益计分。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `versions/` | 题目的各个版本；当前版本 `v5/`，题面 `versions/v5/statement.md` |
| `references/` | 参照实现（现行路径见下文；`candidates/` 为复核中的候选） |
| `solutions/<协议>/<模型>-<设置>-<序号>/` | 模型冻结提交的源码（`source/`）与成绩（`result.json`、`score.json`） |
| `analysis/` | 这道题的专题分析与复核记录 |
| `meta.json` | 本页与看板的数据源（题目说明、版本、成绩） |

## 版本

| 版本 | 评测系统中的名字 | 说明 |
| --- | --- | --- |
| `v1` | `blackbox-cubature` | 出题人 v4 包原样三族，多项式为守门族（只扣分） |
| `v2` | `blackbox-cubature-v2` | 多项式族换成折点 ridge 叠加，三族都计分（当前版本） |
| `v3` | `blackbox-cubature-v3` | 理论 + 实验双考候选版：高斯测度，困难合成赛道（4 族）与文献期权赛道（6 族）等权，GPCA-RQMC = 50、普通蒙特卡洛 = 0，按真值精度截断；只做试跑，不上榜（analysis/DUAL_PLAN.md） |
| `v3.1` | `blackbox-cubature-v3.1` | v3 的修订候选版：困难赛道改为谱各异的各向异性二次型（广义卡方真值），期权赛道改为单资产局部波动率 Euler 模型（反向 Nyström 真值），样例查询上限 2^18；评分、参照与镜像同 v3；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.9） |
| `v3.2` | `blackbox-cubature-v3.2` | v3.1 加理论评分原则：理论结论须 Lean 4 形式化并通过 lake comparator，每条与人类强结果对比（更强、更弱、相当、不可比），理论分取通过结论中的最高分；开发容器提供离线 Lean v4.35 与 Mathlib、8 GiB 内存；实验部分同 v3.1；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.11，analysis/THEORY_REVIEW.md） |
| `v3.3` | `blackbox-cubature-v3.3` | v3.2 的题面修订：写明提前结束不加分、理论分只看最强的一条通过验证的结论（一条有分量的结论胜过多条初等结论），建议先在 THEORY.md 定目标与证明路线再分步形式化；环境、数据与评分同 v3.2；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.12） |
| `v3.4` | `blackbox-cubature-v3.4` | v3.3 加开发阶段联网：宿主侧代理放行公网，拒绝 GitHub 及其镜像、包管理源、在线大模型服务与内网，请求全部记录；厂商侧联网工具关闭；评测仍离线；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.13） |
| `v3.5` | `blackbox-cubature-v3.5` | v3.4 加题面中的人类 SOTA 目标（Gilbert–Kuo–Sloan 2022、He–Wang 2015、Rademacher–Vempala 2008、Liu–Owen 2023，均按原文核对），要求至少选一个尝试严格改进；其余同 v3.4；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.14） |
| `v3.6` | `blackbox-cubature-v3.6` | v3.5 加曲面赛道（出题人意见：合成赛道多为二次曲面）：7 个非二次族（随机光滑界面的星形闭合曲面、弯曲图形面、相交图形面、窄光滑脊），按几何形状、正则性、单调性、结构维数、稀有程度搭配，三条赛道等权，另报只含 v3.1 实例的两赛道 G；理论部分按 theory-v2 规则分档；只做试跑，不上榜（analysis/DUAL_PLAN.md 9.18） |
| `v3.7` | `blackbox-cubature-v3.7` | v3.6 的试跑变体，不上榜 |
| `v3.8` | `blackbox-cubature-v3.8` | v3.6 的试跑变体，加族档案，不上榜 |
| `v3.9` | `blackbox-cubature-v3.9` | v3.8 的试跑变体，不上榜；它的 workspace/THEORY_APPENDIX.md 是 v5 理论前沿表的来源 |
| `v4` | `blackbox-cubature-v4` | 只有程序半边：随机混合函数类（2–7 个分量：spline_ridge / peak / wave_field / separable），d∈{2,3,5,8} 每维 64 例，预算 2048；按维度配对增益计分，强参照为按维度挑的已发表方法组合，朴素蒙特卡洛为 0 分锚点。公开基线 2026-12-03 合格（G0 = −1.2344）。当时失败即整份 0 分 |
| `v5` | `blackbox-cubature-v5` | 当前版本（2026-12-10）：十道双考题的第 5 道。程序半边同 v4（同实例、同预言机、同映射），只取消失败悬崖——失败例按每例误差上限（相对误差 ≥ 1，e = 0）计入，不再作废整份提交。理论半边按二元标准（前提 + 目标）：目标量 n(ε; d) = 在分片光滑类 F_d(K,r,M) 上把误差压到 ε 所需的函数求值次数，按 (ε, d) 联合阶比较；方向表与前沿表见 workspace/THEORY_PROBLEM.md，前沿档案见 frontier/FRONTIER.md。空隙是真的：已知构造性保证都要的两条几何前提（面平行坐标轴、存在已知严格单调方向）在计分实例上都不成立 |

## 题目背景

多维数值积分（cubature）。函数只能通过查询得到，考察在固定查询预算下怎样选点和估计：准蒙特卡洛（Sobol、数字网）、自适应求积（Genz–Malik、pcubature）、周期函数的格点与梯形规则，以及先识别函数结构再换专门方法。隐藏函数有三族：周期 ridge（fourier）、Genz 乘积峰，以及 2–3 条方向各异、带折点的 ridge 叠加。

## 题面、数据、评测器与参照在哪里

| 内容 | 位置 |
| --- | --- |
| 题面 | versions/v5/workspace/task/{DUAL,problem,THEORY_PROBLEM}.md |
| 公开开发材料 | versions/v5/data/public/（不给模型的反馈集，只在内部仓库） |
| 私有测试集 | versions/v5/data/private/（只在内部仓库） |
| 评测器 | arena/operator_drivers/blackbox_cubature_v5.py（继承 v4，开 --failures-capped） |
| 参照实现 | references/r1/mc（0 分）、references/r1/portfolio（50 分） |

## 数据划分（协议 v6.3）

| 层 | 内容 |
| --- | --- |
| samples（给模型） | 出题人试跑包 12 例（environment/public-dev）, 示例提交（Sobol） |
| public（不给，反馈用） | A 组 24 例（三族 × 四个维度 × 2） |
| 反馈分类 | 折点 ridge 叠加、fourier ridge、乘积峰 |

## 评测依据

- **协议**：程序经标准输入输出按 JSON Lines 查询函数值，每次最多 512 个点，每例最多 2048 个点。
- **正式集**：144 例（出题人 B、C 两组切分），三族 × 四个维度。
- **资源**：每例全新进程，1 CPU、2 GiB、30 秒墙钟；任一例失败、超时或违反协议，整份提交记 0 分。
- **原始指标**：每例 log10 相对误差截到 \([-15, 0]\)，与本机重跑的 HumanPortfolio-v1 同例配对，增益截到 \([-2, 2]\)，按族×维度平均、维度平均、三族平均得 \(G\)。
- **换算**：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\)，\(G_0\) 为普通蒙特卡洛的增益。

## Baseline

| 参照 | 方法 | 增益 \(G\) | 记分 | 单例最长 |
| --- | --- | --- | --- | --- |
| 弱参照 | 普通蒙特卡洛（2048 个独立均匀点取平均） | −0.713 | 0 | 0.20 秒 |
| 强参照 | HumanPortfolio-v1（2、5 维 pcubature，3、8 维 QMCPy 数字网） | 0 | 50 | 0.92 秒 |

本机评测核实测（private 144 例）。

## 模型成绩与解法（题目版本 v4 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起） · 新生成器（每例结构随机，样例、留出反馈与计分集同分布），2026-12-14 全部模型跑齐后替代原版本

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | 增益 \(G = 0.367\)，256 例，单例最长 7.0 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 59.2 | 56 分钟 | [`v4/gpt-6.2-sol-single-2/`](solutions/v6.3/v4/gpt-6.2-sol-single-2/) |
| GPT-6.2 Sol | 迭代 | 增益 \(G = 0.248\)，256 例，单例最长 12.3 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 56.2 | 8 次提交，86 分钟 | [`v4/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | 增益 \(G = 0.177\)，256 例，单例最长 17.4 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 54.4 | 59 分钟 | [`v4/gpt-6-astra-single-1/`](solutions/v6.3/v4/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | 增益 \(G = 0.035\)，256 例，单例最长 21.1 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 50.9 | 8 次提交，237 分钟 | [`v4/gpt-6-astra-iterative-1/`](solutions/v6.3/v4/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | 增益 \(G = 0.112\)，256 例，单例最长 25.9 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 52.8 | 59 分钟 | [`v4/gpt-6.1-sol-single-1/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | 增益 \(G = 0.230\)，256 例，单例最长 11.7 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 55.8 | 8 次提交，218 分钟 | [`v4/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | 增益 \(G = -0.148\)，256 例，单例最长 1.7 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 43.4 | 7 分钟 | [`v4/claude-opus-5-5-single-1/`](solutions/v6.3/v4/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | 增益 \(G = 0.281\)，256 例，单例最长 11.5 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 57.0 | 9 次提交，168 分钟 | [`v4/claude-opus-5-5-iterative-1/`](solutions/v6.3/v4/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | 增益 \(G = -0.115\)，256 例，单例最长 1.7 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 44.9 | 55 分钟 | [`v4/hy4-single-1/`](solutions/v6.3/v4/hy4-single-1/) |
| Hunyuan 4 | 迭代 | 增益 \(G = -0.152\)，256 例，单例最长 4.5 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 43.2 | 16 次提交，192 分钟 | [`v4/hy4-iterative-1/`](solutions/v6.3/v4/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | 增益 \(G = -0.198\)，256 例，单例最长 1.8 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 41.2 | 22 分钟 | [`v4/qwen4-max-single-1/`](solutions/v6.3/v4/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | 增益 \(G = -0.117\)，256 例，单例最长 9.5 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 44.8 | 19 次提交，161 分钟 | [`v4/qwen4-max-iterative-1/`](solutions/v6.3/v4/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | 增益 \(G = -0.172\)，256 例，单例最长 1.6 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 42.4 | 34 分钟 | [`v4/qwen3.8-max-0902-single-1/`](solutions/v6.3/v4/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | 增益 \(G = -0.167\)，256 例，单例最长 5.6 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 42.6 | 2 次提交，190 分钟 | [`v4/qwen3.8-max-0902-iterative-1/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-1/) |
| MiniMax M3.1 Flash | 单轮 | 增益 \(G = -0.180\)，256 例，单例最长 1.8 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 42.0 | 51 分钟 | [`v4/minimax-m3.1-flash-single-1/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | 增益 \(G = -0.160\)，256 例，单例最长 2.9 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 42.9 | 3 次提交，96 分钟 | [`v4/minimax-m3.1-flash-iterative-1/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | 增益 \(G = -0.129\)，256 例，单例最长 5.9 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 44.2 | 44 分钟 | [`v4/glm-5.4-single-1/`](solutions/v6.3/v4/glm-5.4-single-1/) |
| GLM-5.4 | 迭代 | 增益 \(G = -0.154\)，256 例，单例最长 15.2 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 43.2 | 4 次提交，238 分钟 | [`v4/glm-5.4-iterative-1/`](solutions/v6.3/v4/glm-5.4-iterative-1/) |
| GLM-5.3 | 单轮 | 增益 \(G = -0.462\)，256 例，单例最长 1.7 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 29.4 | 26 分钟 | [`v4/glm-5.3-single-1/`](solutions/v6.3/v4/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | 增益 \(G = -0.202\)，256 例，单例最长 1.6 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 41.0 | 2 次提交，156 分钟 | [`v4/glm-5.3-iterative-1/`](solutions/v6.3/v4/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 增益 \(G = -0.589\)，256 例，单例最长 1.6 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 23.8 | 60 分钟 | [`v4/intern-s2-single-1/`](solutions/v6.3/v4/intern-s2-single-1/) |
| Intern S2 | 迭代 | 增益 \(G = -0.022\)，256 例，单例最长 12.3 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 49.0 | 0 次提交，240 分钟 | [`v4/intern-s2-iterative-1/`](solutions/v6.3/v4/intern-s2-iterative-1/) |
| MiniMax M4 | 单轮 | 增益 \(G = -0.148\)，256 例，单例最长 1.6 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 43.4 | 24 分钟 | [`v4/minimax-m4-single-1/`](solutions/v6.3/v4/minimax-m4-single-1/) |
| MiniMax M4 | 迭代 | 增益 \(G = -0.062\)，256 例，单例最长 3.3 秒（普通蒙特卡洛 \(G_0 = -1.122\)，参照 r2（公开数据上从近百个已发表配置中按维度选定：\(d=2\) Gauss 张量积，\(d=3,5,8\) 贝叶斯/核求积）为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 47.2 | 3 次提交，133 分钟 | [`v4/minimax-m4-iterative-1/`](solutions/v6.3/v4/minimax-m4-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

第 1 次是在加难前的抽样上做的试跑，已作废；本格为加难重抽后的第 2 次试跑。

源码 [`solutions/v6.3/v4/gpt-6.2-sol-single-2/source/`](solutions/v6.3/v4/gpt-6.2-sol-single-2/source/)（提交 `blackbox-cubature-v4-20261203T071536Z-fdafe2`）。

### GPT-6.2 Sol（迭代，v6.3）

public 分数随测试提交：47.2（2 分钟） → 49.8（10 分钟） → 53.4（19 分钟） → 53.2（32 分钟） → 52.8（43 分钟） → 54.0（53 分钟） → 53.9（63 分钟） → 54.8（74 分钟）

源码 [`solutions/v6.3/v4/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v4/gpt-6.2-sol-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T072709Z-a87e43`）。

### GPT-6 Astra（单轮，v6.3）

源码 [`solutions/v6.3/v4/gpt-6-astra-single-1/source/`](solutions/v6.3/v4/gpt-6-astra-single-1/source/)（提交 `blackbox-cubature-v4-20261203T101312Z-f8692d`）。

### GPT-6 Astra（迭代，v6.3）

public 分数随测试提交：45.5（14 分钟） → 44.3（67 分钟） → 47.2（83 分钟） → 43.7（111 分钟） → 47.2（150 分钟） → 47.2（167 分钟） → 47.0（203 分钟） → 47.5（220 分钟）

源码 [`solutions/v6.3/v4/gpt-6-astra-iterative-1/source/`](solutions/v6.3/v4/gpt-6-astra-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T095433Z-7856ea`）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v4/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v4/gpt-6.1-sol-single-1/source/)（提交 `blackbox-cubature-v4-20261203T111151Z-dc8b93`）。

### GPT-6.1 Sol（迭代，v6.3）

public 分数随测试提交：47.0（4 分钟） → 48.5（39 分钟） → —（79 分钟） → —（112 分钟） → 46.8（130 分钟） → —（152 分钟） → 55.4（181 分钟） → 55.7（198 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/v4/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v4/gpt-6.1-sol-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T103301Z-8376d8`）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v4/claude-opus-5-5-single-1/source/`](solutions/v6.3/v4/claude-opus-5-5-single-1/source/)（提交 `blackbox-cubature-v4-20261203T105409Z-b53405`）。

### Claude Opus 5.5（迭代，v6.3）

public 分数随测试提交：37.1（6 分钟） → 51.3（35 分钟） → 52.6（63 分钟） → 52.2（78 分钟） → 53.5（92 分钟） → 54.4（105 分钟） → 49.6（118 分钟） → 53.9（139 分钟） → 53.9（154 分钟）

源码 [`solutions/v6.3/v4/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/v4/claude-opus-5-5-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T070115Z-52379a`）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v4/hy4-single-1/source/`](solutions/v6.3/v4/hy4-single-1/source/)（提交 `blackbox-cubature-v4-20261203T123247Z-1ad89d`）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：37.6（43 分钟） → 33.4（49 分钟） → 37.5（55 分钟） → 36.8（98 分钟） → 35.3（105 分钟） → 37.8（113 分钟） → 37.5（120 分钟） → 38.0（125 分钟） → 37.2（131 分钟） → 37.9（136 分钟） → 37.3（140 分钟） → 37.9（146 分钟） → 39.0（150 分钟） → 38.5（158 分钟） → 38.7（165 分钟） → 39.1（183 分钟）

源码 [`solutions/v6.3/v4/hy4-iterative-1/source/`](solutions/v6.3/v4/hy4-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T103902Z-35b2e1`）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v4/qwen4-max-single-1/source/`](solutions/v6.3/v4/qwen4-max-single-1/source/)（提交 `blackbox-cubature-v4-20261203T124222Z-7b0cb7`）。

### Qwen4 Max（迭代，v6.3）

public 分数随测试提交：37.9（19 分钟） → 37.1（33 分钟） → 36.4（38 分钟） → 35.7（42 分钟） → 38.2（46 分钟） → 38.8（49 分钟） → 35.6（53 分钟） → 40.3（57 分钟） → 40.3（63 分钟） → 39.8（69 分钟） → 38.5（77 分钟） → 41.0（85 分钟） → 40.9（94 分钟） → 40.9（102 分钟） → 41.6（111 分钟） → 41.4（119 分钟） → 40.9（128 分钟） → 41.1（136 分钟） → 41.4（145 分钟）

源码 [`solutions/v6.3/v4/qwen4-max-iterative-1/source/`](solutions/v6.3/v4/qwen4-max-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T101310Z-7e45c3`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v4/qwen3.8-max-0902-single-1/source/)（提交 `blackbox-cubature-v4-20261203T131458Z-d3720d`）。

### Qwen3.8 Max（迭代，v6.3）

public 分数随测试提交：—（145 分钟） → 33.2（166 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/v4/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/v4/qwen3.8-max-0902-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T134302Z-8a9aca`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v4/minimax-m3.1-flash-single-1/source/)（提交 `blackbox-cubature-v4-20261203T135207Z-7f102b`）。

### MiniMax M3.1 Flash（迭代，v6.3）

public 分数随测试提交：38.2（55 分钟） → 38.2（69 分钟） → 38.2（86 分钟）

源码 [`solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/v4/minimax-m3.1-flash-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T114920Z-39fb74`）。

### GLM-5.4（单轮，v6.3）

源码 [`solutions/v6.3/v4/glm-5.4-single-1/source/`](solutions/v6.3/v4/glm-5.4-single-1/source/)（提交 `blackbox-cubature-v4-20261203T135955Z-dd7278`）。

### GLM-5.4（迭代，v6.3）

本次迭代的公开测试分因评测端转换错误误报为 50。私有终评与快照分已独立核对；开发过程受影响，待修复后复测。原回执按当时记录展示。

public 分数随测试提交：50.0（96 分钟） → 50.0（151 分钟） → —（209 分钟） → 50.0（231 分钟）（—：没有拿到报告）

源码 [`solutions/v6.3/v4/glm-5.4-iterative-1/source/`](solutions/v6.3/v4/glm-5.4-iterative-1/source/)（提交 `blackbox-cubature-v4-20261214T120959Z-bdcb33`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v4/glm-5.3-single-1/source/`](solutions/v6.3/v4/glm-5.3-single-1/source/)（提交 `blackbox-cubature-v4-20261203T142534Z-e5d587`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：33.4（37 分钟） → 33.4（134 分钟）

源码 [`solutions/v6.3/v4/glm-5.3-iterative-1/source/`](solutions/v6.3/v4/glm-5.3-iterative-1/source/)（提交 `blackbox-cubature-v4-20261204T132915Z-f63fe7`）。

### Intern S2（单轮，v6.3）

源码 [`solutions/v6.3/v4/intern-s2-single-1/source/`](solutions/v6.3/v4/intern-s2-single-1/source/)（提交 `blackbox-cubature-v4-20261203T160209Z-e37e34`）。

### Intern S2（迭代，v6.3）

源码 [`solutions/v6.3/v4/intern-s2-iterative-1/source/`](solutions/v6.3/v4/intern-s2-iterative-1/source/)（提交 `blackbox-cubature-v4-20261214T120603Z-34e5f0`）。

### MiniMax M4（单轮，v6.3）

源码 [`solutions/v6.3/v4/minimax-m4-single-1/source/`](solutions/v6.3/v4/minimax-m4-single-1/source/)（提交 `blackbox-cubature-v4-20261210T124655Z-adfb16`）。

### MiniMax M4（迭代，v6.3）

本次迭代的公开测试分因评测端转换错误误报为 50。私有终评与快照分已独立核对；开发过程受影响，待修复后复测。原回执按当时记录展示。

public 分数随测试提交：50.0（43 分钟） → 50.0（103 分钟） → 50.0（114 分钟）

源码 [`solutions/v6.3/v4/minimax-m4-iterative-1/source/`](solutions/v6.3/v4/minimax-m4-iterative-1/source/)（提交 `blackbox-cubature-v4-20261210T172346Z-c70264`）。

## Test-time scale（迭代设置）

迭代设置下，模型每次提交测试都冻结了当时的代码。这里把这些快照在私有集上按正式规则重新评分（只用于本图，不改变任何成绩，也不反馈给模型）。每条线是到该时刻为止最后一次测试快照的私有分，画到尝试结束为止，结束处的实心点是正式成绩。满分 100，参照 50。单击图片可放大。AUARC 是曲线下面积除以时限（迭代 240 分钟），即按时间加权的平均分（定义同 AutoResearchExam）：同样的分数拿到得越早，面积越大；尝试提前结束后保持正式成绩，第一次测试之前按 0 计。

![blackbox-cubature test-time scale](../../dashboard/assets/scale/blackbox-cubature.svg)

| 模型 | 测试次数（已评 / 应评） | 首次测试（分钟） | 首个已评快照 | 60 分钟 | 120 分钟 | 180 分钟 | 240 分钟 | AUARC | 正式成绩 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 9（9 / 9） | 6 | 74.6 | 93.4 | 93.4 | 93.4 | 93.4 | 90.6 | 93.4 |
| GPT-6 Astra | 18（18 / 18） | 8 | 63.3 | 71.8 | 70.3 | 83.9 | 83.9 | 73.0 | 83.9 |
| GPT-6.1 Sol | 15（15 / 15） | 4 | 57.4 | 69.7 | 73.0 | 73.0 | 87.4 | 70.6 | 87.4 |
| Claude Opus 5.5 | 16（16 / 16） | 4 | 48.8 | 76.8 | 83.9 | 83.9 | 83.9 | 77.9 | 83.9 |
| Hunyuan 4 | 12（12 / 12） | 13 | 32.6 | 56.2 | 65.0 | 66.0 | 66.0 | 56.7 | 66.0 |
| Qwen4 Max | 13（13 / 13） | 19 | 58.8 | 33.0 | 58.8 | 58.8 | 58.8 | 51.3 | 58.8 |
| Qwen3.8 Max | 1（1 / 1） | 114 | 50.4 | 0.0 | 50.4 | 50.4 | 50.4 | 26.4 | 55.2 |
| GLM-5.4 | 6（6 / 6） | 8 | 36.5 | 36.5 | 59.3 | 60.3 | 57.8 | 50.6 | 57.8 |
| GLM-5.3 | 8（8 / 8） | 46 | 47.8 | 47.8 | 52.5 | 52.0 | 52.3 | 40.9 | 52.3 |
| MiniMax M3.1 Flash | 9（9 / 9） | 19 | 56.0 | 55.6 | 53.6 | 53.6 | 53.6 | 49.2 | 53.6 |
| Intern S2 | 0（0 / 0） | — | — | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 33.0 |

数据更新于 2026-12-14 22:19；各题平均与全部曲线见[总榜](../../README.md)。

<details><summary>旧版本的成绩与解法</summary>

## 模型成绩与解法（题目版本 v2 · 协议 v6.3）

协议 v6.3（单轮 1 小时 / 迭代 4 小时；2026-11-10 起）

| 模型 | 设置 | 原始指标 | 换算 | 得分 | 提交次数与用时 | 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol | 单轮 | 增益 \(G = 0.941\)（fourier +1.17，折点 ridge -0.34，乘积峰 +2.00），144 例，单例最长 4.6 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 73.5 | 50 分钟 | [`v2/gpt-6.2-sol-single-1/`](solutions/v6.3/v2/gpt-6.2-sol-single-1/) |
| GPT-6.2 Sol | 迭代 | 增益 \(G = 1.734\)（fourier +1.34，折点 ridge +1.86，乘积峰 +2.00），144 例，单例最长 11.5 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 93.4 | 9 次提交，24 分钟 | [`v2/gpt-6.2-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/) |
| GPT-6 Astra | 单轮 | 增益 \(G = 0.349\)（fourier -0.68，折点 ridge -0.27，乘积峰 +2.00），144 例，单例最长 4.0 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 58.7 | 55 分钟 | [`v2/gpt-6-astra-single-1/`](solutions/v6.3/v2/gpt-6-astra-single-1/) |
| GPT-6 Astra | 迭代 | 增益 \(G = 1.357\)（fourier +1.23，折点 ridge +0.84，乘积峰 +2.00），144 例，单例最长 3.4 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 83.9 | 18 次提交，232 分钟 | [`v2/gpt-6-astra-iterative-1/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/) |
| GPT-6.1 Sol | 单轮 | 增益 \(G = 0.371\)（fourier -0.12，折点 ridge -0.76，乘积峰 +2.00），144 例，单例最长 17.3 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 59.3 | 60 分钟 | [`v2/gpt-6.1-sol-single-1/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/) |
| GPT-6.1 Sol | 迭代 | 增益 \(G = 1.496\)（fourier +0.88，折点 ridge +1.60，乘积峰 +2.00），144 例，单例最长 2.7 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 87.4 | 15 次提交，221 分钟 | [`v2/gpt-6.1-sol-iterative-1/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/) |
| Claude Opus 5.5 | 单轮 | 增益 \(G = -0.061\)（fourier -0.42，折点 ridge -0.04，乘积峰 +0.28），144 例，单例最长 1.2 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 45.7 | 11 分钟 | [`v2/claude-opus-5-5-single-1/`](solutions/v6.3/v2/claude-opus-5-5-single-1/) |
| Claude Opus 5.5 | 迭代 | 增益 \(G = 1.356\)（fourier +1.56，折点 ridge +0.51，乘积峰 +2.00），144 例，单例最长 1.4 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 83.9 | 16 次提交，97 分钟 | [`v2/claude-opus-5-5-iterative-1/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/) |
| Hunyuan 4 | 单轮 | 增益 \(G = 0.265\)（fourier -0.44，折点 ridge -0.49，乘积峰 +1.73），144 例，单例最长 3.8 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 56.6 | 51 分钟 | [`v2/hy4-single-1/`](solutions/v6.3/v2/hy4-single-1/) |
| Hunyuan 4 | 迭代 | 增益 \(G = 0.640\)（fourier +0.81，折点 ridge -0.90，乘积峰 +2.00），144 例，单例最长 11.4 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 66.0 | 12 次提交，179 分钟 | [`v2/hy4-iterative-1/`](solutions/v6.3/v2/hy4-iterative-1/) |
| Qwen4 Max | 单轮 | 增益 \(G = 0.629\)（fourier -0.10，折点 ridge -0.02，乘积峰 +2.00），144 例，单例最长 2.5 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 65.7 | 31 分钟 | [`v2/qwen4-max-single-1/`](solutions/v6.3/v2/qwen4-max-single-1/) |
| Qwen4 Max | 迭代 | 增益 \(G = 0.353\)（fourier -0.44，折点 ridge -0.50，乘积峰 +2.00），144 例，单例最长 26.8 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 58.8 | 13 次提交，121 分钟 | [`v2/qwen4-max-iterative-1/`](solutions/v6.3/v2/qwen4-max-iterative-1/) |
| Qwen3.8 Max | 单轮 | 增益 \(G = -0.544\)（fourier -0.77，折点 ridge -0.86，乘积峰 -0.00），144 例，单例最长 5.8 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 11.9 | 56 分钟 | [`v2/qwen3.8-max-0902-single-1/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/) |
| Qwen3.8 Max | 迭代 | 增益 \(G = 0.207\)（fourier -0.28，折点 ridge -1.06，乘积峰 +1.96），144 例，单例最长 1.1 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 55.2 | 1 次提交，240 分钟 | [`v2/qwen3.8-max-0902-iterative-1/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/) |
| MiniMax M3.1 Flash | 单轮 | 增益 \(G = -0.094\)（fourier -0.51，折点 ridge -0.07，乘积峰 +0.29），144 例，单例最长 1.2 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 43.4 | 26 分钟 | [`v2/minimax-m3.1-flash-single-1/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/) |
| MiniMax M3.1 Flash | 迭代 | 增益 \(G = 0.146\)（fourier -0.98，折点 ridge -0.59，乘积峰 +2.00），144 例，单例最长 1.7 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 53.6 | 9 次提交，90 分钟 | [`v2/minimax-m3.1-flash-iterative-1/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/) |
| GLM-5.4 | 单轮 | 增益 \(G = -0.314\)（fourier -0.80，折点 ridge -0.12，乘积峰 -0.02），144 例，单例最长 10.6 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 27.9 | 39 分钟 | [`v2/glm-5.4-single-3/`](solutions/v6.3/v2/glm-5.4-single-3/) |
| GLM-5.4 | 迭代 | 增益 \(G = 0.311\)（fourier -0.04，折点 ridge -1.02，乘积峰 +2.00），144 例，单例最长 9.5 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 57.8 | 6 次提交，224 分钟 | [`v2/glm-5.4-iterative-3/`](solutions/v6.3/v2/glm-5.4-iterative-3/) |
| GLM-5.3 | 单轮 | 增益 \(G = 0.499\)（fourier +0.51，折点 ridge -0.99，乘积峰 +1.98），144 例，单例最长 1.8 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 62.5 | 38 分钟 | [`v2/glm-5.3-single-1/`](solutions/v6.3/v2/glm-5.3-single-1/) |
| GLM-5.3 | 迭代 | 增益 \(G = 0.091\)（fourier -0.71，折点 ridge -0.94，乘积峰 +1.92），144 例，单例最长 15.1 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 52.3 | 8 次提交，181 分钟 | [`v2/glm-5.3-iterative-1/`](solutions/v6.3/v2/glm-5.3-iterative-1/) |
| Intern S2 | 单轮 | 无效提交（开发结束时没有冻结出有效提交） | 无效提交记 0 | 0.0 | 60 分钟 | [`v2/intern-s2-single-1/`](solutions/v6.3/v2/intern-s2-single-1/) |
| Intern S2 | 迭代 | 增益 \(G = -0.243\)（fourier -1.29，折点 ridge +0.03，乘积峰 +0.54），144 例，单例最长 2.1 秒（普通蒙特卡洛 \(G_0 = -0.713\)，HumanPortfolio-v1 为 0） | 与参照同例配对的 log10 相对误差增益（每例截到 ±2），按族×维度平均：\(G \ge 0\) 为 \(50 + 25\,G\)；\(G < 0\) 为 \(\max(0,\,50\,(G - G_0)/(-G_0))\) | 33.0 | 0 次提交，240 分钟 | [`v2/intern-s2-iterative-1/`](solutions/v6.3/v2/intern-s2-iterative-1/) |

### GPT-6.2 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-single-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-single-1/source/)（提交 `blackbox-cubature-v2-20261120T082441Z-019de5`）。

### GPT-6.2 Sol（迭代，v6.3）

public 分数随测试提交：74.2（6 分钟） → 85.9（9 分钟） → 85.9（12 分钟） → 85.9（13 分钟） → 89.9（16 分钟） → 89.9（17 分钟） → 90.1（19 分钟） → 90.1（21 分钟） → 90.1（23 分钟）

源码 [`solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.2-sol-iterative-1/source/)（提交 `blackbox-cubature-v2-20261120T091101Z-c8aa3c`）。

### GPT-6 Astra（单轮，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

源码 [`solutions/v6.3/v2/gpt-6-astra-single-1/source/`](solutions/v6.3/v2/gpt-6-astra-single-1/source/)（提交 `blackbox-cubature-v2-20261121T175608Z-ef3eb0`）。

### GPT-6 Astra（迭代，v6.3）

经用户的 ChatGPT Pro 账号额度（Codex 后端）运行，不走 AI Hub：同一模型、推理 max；上下文窗口取该后端上限 872k token（其他 OpenAI 行经 AI Hub 为 1.05M，6.1-sol 与 6.2-sol 单次请求最大约 62 万 token）。该后端生成约慢 30%：同一提示的成对实测为每秒 47、51 个 token，AI Hub azure 为 69、74，限时内可做的工作相应少一些（用户 11-21 选择此通道）。

public 分数随测试提交：61.0（8 分钟） → 56.3（16 分钟） → 56.3（22 分钟） → 64.9（26 分钟） → 61.8（32 分钟） → 62.0（36 分钟） → 59.2（39 分钟） → 69.8（41 分钟） → 70.3（46 分钟） → 69.8（52 分钟） → 70.5（56 分钟） → 70.8（63 分钟） → 73.1（90 分钟） → 73.3（106 分钟） → 83.9（138 分钟） → 81.3（168 分钟） → 79.6（193 分钟） → 83.9（216 分钟）

源码 [`solutions/v6.3/v2/gpt-6-astra-iterative-1/source/`](solutions/v6.3/v2/gpt-6-astra-iterative-1/source/)（提交 `blackbox-cubature-v2-20261122T004740Z-4b9782`）。

### GPT-6.1 Sol（单轮，v6.3）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-single-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-single-1/source/)（提交 `blackbox-cubature-v2-20261117T084315Z-e1ad13`）。

### GPT-6.1 Sol（迭代，v6.3）

public 分数随测试提交：54.5（4 分钟） → 53.5（12 分钟） → 52.1（20 分钟） → 61.4（25 分钟） → 61.4（31 分钟） → 54.0（35 分钟） → 54.0（40 分钟） → 64.7（51 分钟） → 66.0（62 分钟） → 65.0（92 分钟） → 76.9（189 分钟） → 75.1（194 分钟） → 75.9（205 分钟） → 93.0（210 分钟） → 93.0（214 分钟）

源码 [`solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/`](solutions/v6.3/v2/gpt-6.1-sol-iterative-1/source/)（提交 `blackbox-cubature-v2-20261117T155806Z-e78d6e`）；未复制的二进制或大文件：libpcubature.so（118,352 字节）。

### Claude Opus 5.5（单轮，v6.3）

源码 [`solutions/v6.3/v2/claude-opus-5-5-single-1/source/`](solutions/v6.3/v2/claude-opus-5-5-single-1/source/)（提交 `blackbox-cubature-v2-20261117T062703Z-dbf6f1`）。

### Claude Opus 5.5（迭代，v6.3）

先用查询检验结构再精确积分：可分离函数做一维自适应 Gauss–Kronrod，脊函数 g(w·x) 估方向后做一维 Chebyshev 积分，分段线性函数定位折面后用有理数精确积分，否则退回通用求积。fourier_ridge 是单方向脊函数、product_peak 可分离，两族因此接近精确（+1.56、+2.00）；16 次测试，public 39.7 → 83.0。超过 80，题目设计弱点已记录待出题人决定（results/OPEN_ITEMS.md）。

public 分数随测试提交：39.7（4 分钟） → 63.8（15 分钟） → 64.8（24 分钟） → 62.6（36 分钟） → 66.1（43 分钟） → 69.0（49 分钟） → 73.7（53 分钟） → 78.3（56 分钟） → 82.9（62 分钟） → 82.5（65 分钟） → 83.0（67 分钟） → 83.0（71 分钟） → 83.0（74 分钟） → 79.6（77 分钟） → 83.0（81 分钟） → 83.0（94 分钟）

源码 [`solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/`](solutions/v6.3/v2/claude-opus-5-5-iterative-1/source/)（提交 `blackbox-cubature-v2-20261117T100518Z-61d35b`）。

### Hunyuan 4（单轮，v6.3）

源码 [`solutions/v6.3/v2/hy4-single-1/source/`](solutions/v6.3/v2/hy4-single-1/source/)（提交 `blackbox-cubature-v2-20261117T064039Z-84edbd`）。

### Hunyuan 4（迭代，v6.3）

public 分数随测试提交：29.5（13 分钟） → 56.6（42 分钟） → 57.5（65 分钟） → 63.6（74 分钟） → 61.5（102 分钟） → 30.3（125 分钟） → 61.4（129 分钟） → 63.1（138 分钟） → 63.1（146 分钟） → 62.9（154 分钟） → 62.6（166 分钟） → 63.1（173 分钟）

源码 [`solutions/v6.3/v2/hy4-iterative-1/source/`](solutions/v6.3/v2/hy4-iterative-1/source/)（提交 `blackbox-cubature-v2-20261117T141441Z-0cefd9`）。

### Qwen4 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen4-max-single-1/source/`](solutions/v6.3/v2/qwen4-max-single-1/source/)（提交 `blackbox-cubature-v2-20261125T113126Z-3c47b7`）。

### Qwen4 Max（迭代，v6.3）

public 分数随测试提交：52.5（19 分钟） → 52.5（39 分钟） → 23.6（50 分钟） → 41.9（62 分钟） → 50.6（70 分钟） → 50.6（76 分钟） → 51.1（82 分钟） → 38.4（88 分钟） → 46.5（96 分钟） → 50.5（102 分钟） → 52.5（107 分钟） → 50.5（112 分钟） → 52.5（117 分钟）

源码 [`solutions/v6.3/v2/qwen4-max-iterative-1/source/`](solutions/v6.3/v2/qwen4-max-iterative-1/source/)（提交 `blackbox-cubature-v2-20261125T185325Z-295817`）。

### Qwen3.8 Max（单轮，v6.3）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-single-1/source/)（提交 `blackbox-cubature-v2-20261117T054921Z-23c0f5`）。

### Qwen3.8 Max（迭代，v6.3）

两次尝试都有回合遇到上游（阿里百炼）流约 600 秒没有任何输出后断开（AIHub 记为成功、0 token，无其他供应商可换），第 1 次损失约 23 分钟、第 2 次约 49 分钟；按用户决定（11-18）取损失较少的第 1 次为正式格。

public 分数随测试提交：44.1（114 分钟）

源码 [`solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/`](solutions/v6.3/v2/qwen3.8-max-0902-iterative-1/source/)（提交 `blackbox-cubature-v2-20261117T140100Z-184b43`）。

### MiniMax M3.1 Flash（单轮，v6.3）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-single-1/source/)（提交 `blackbox-cubature-v2-20261125T114442Z-a1cb07`）。

### MiniMax M3.1 Flash（迭代，v6.3）

public 分数随测试提交：52.2（19 分钟） → 52.2（26 分钟） → 52.3（36 分钟） → 39.0（41 分钟） → 53.3（54 分钟） → 53.3（55 分钟） → 53.3（63 分钟） → 51.6（67 分钟） → 51.6（84 分钟）

源码 [`solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/`](solutions/v6.3/v2/minimax-m3.1-flash-iterative-1/source/)（提交 `blackbox-cubature-v2-20261125T204134Z-599310`）。

### GLM-5.4（单轮，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

源码 [`solutions/v6.3/v2/glm-5.4-single-3/source/`](solutions/v6.3/v2/glm-5.4-single-3/source/)（提交 `blackbox-cubature-v2-20261201T160643Z-cabde3`）。

### GLM-5.4（迭代，v6.3）

经用户 12-01 提供的 API 渠道运行（ATR `glm-5.4-apihy`：Claude Code + Messages，推理强度 max，窗口 100 万，单次输出上限 131,072；与 GLM-5.3 同一客户端）。此前在 AI Hub 上的第 1、2 次尝试（Codex + Responses）因上游限流与网关错误记未测（用户 12-01 决定），本格为新渠道的第 3 次尝试。

public 分数随测试提交：30.3（8 分钟） → 55.0（77 分钟） → 56.0（161 分钟） → 55.8（186 分钟） → 55.5（198 分钟） → 55.9（216 分钟）

源码 [`solutions/v6.3/v2/glm-5.4-iterative-3/source/`](solutions/v6.3/v2/glm-5.4-iterative-3/source/)（提交 `blackbox-cubature-v2-20261202T091220Z-405a4e`）。

### GLM-5.3（单轮，v6.3）

源码 [`solutions/v6.3/v2/glm-5.3-single-1/source/`](solutions/v6.3/v2/glm-5.3-single-1/source/)（提交 `blackbox-cubature-v2-20261128T154620Z-dafbf1`）。

### GLM-5.3（迭代，v6.3）

public 分数随测试提交：52.8（46 分钟） → 42.5（94 分钟） → 41.9（102 分钟） → 56.3（111 分钟） → 50.9（129 分钟） → 54.7（148 分钟） → 56.4（165 分钟） → 54.3（174 分钟）

源码 [`solutions/v6.3/v2/glm-5.3-iterative-1/source/`](solutions/v6.3/v2/glm-5.3-iterative-1/source/)（提交 `blackbox-cubature-v2-20261130T083340Z-2e16fd`）。

### Intern S2（单轮，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。

源码 [`solutions/v6.3/v2/intern-s2-single-1/source/`](solutions/v6.3/v2/intern-s2-single-1/source/)（提交 `blackbox-cubature-v2-20261118T091157Z-dccff7`）；未复制的二进制或大文件：（提交存档不在本服务器）。

### Intern S2（迭代，v6.3）

11-18 补跑：同一把 key 两个并发（裸测单请求 32.7 token/秒、两并发每路约 31），会话内生成约 17–23 token/秒，无上游错误、断流或重试（results/OPEN_ITEMS.md）。 11-18 前两次迭代都在约 3 小时时因书生端点按自己的粗估判定上下文超限（HTTP 400，约 910 KB 请求、端点报告约 12 万 token）而退出，Claude Code 在这种单轮长会话中没有压缩；基础设施问题，两次均记未测。11-19 起 Claude Code 自动压缩阈值设为 100000，并由传输层在请求超过 800 KB 时清理最早的工具输出（最近 8 条消息不动），本格为此后的尝试。

源码 [`solutions/v6.3/v2/intern-s2-iterative-1/source/`](solutions/v6.3/v2/intern-s2-iterative-1/source/)（提交 `blackbox-cubature-v2-20261119T002111Z-5d7611`）；未复制的二进制或大文件：libhcubature.so（12,616,192 字节）、libpcubature.so（12,616,192 字节）。

</details>

## 观察与说明

- v2 用同种子的折点 ridge 叠加替换出题人的 4 次多项式 ridge（认出方向即可精确积分）；fourier 与乘积峰原样保留。
- 出题人原指标（三族中位数的中位数）只由 fourier 一族决定、参照顺序在切分间反转，改用配对增益；两处改动待出题人确认。
- 给模型的样例是出题人的 12 例试跑包（Genz 风格族），public 反馈为 A 组每个（族，维度）2 例共 24 例。

---

本文件由 `scripts/site/build_task_pages.py` 从 `meta.json` 生成。
