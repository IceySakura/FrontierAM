# sfm-query-complexity v1：r1 强人类参照选择规则（2026-12-02，先于任何调参扫描写定）

依据 `results/BASELINE_POLICY.md`（11-27 修订）与 `docs/DUAL_TASK_SOP.md` G3 关卡。强参照全部采用已发表的人类黑盒次模函数极小化（SFM）文献方法，严格遵守每例的值预言机查询预算 `budget`（$Q \in \{6n, 12n\}$），仅在 **36 个公开例**（`samples` 12 例 + `public` 24 例，每配置取 2 个独立随机种子均值）上执行预登记网格扫描选型；`data/private`（72 例）绝对不参与调参或选型。

## 弱参照（0 分锚点，`r1/weak`）

- **`Weak-RandLocal`**：先查询 $\emptyset$ 与 $V$，再做固定 $1n$ 次多密度随机子集探测（$p \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$），随后从最优探测出发做随机重启的贪心 1-opt 单元素翻转局部搜索直至耗尽预算 `budget`（随预算严格单调不降）。

## 强参照预登记候选空间（全部技术均有明确人类文献出处）

1. **Family A — Fujishige–Wolfe 最小范数点算法（MNP）及热启动 / 缓存 / 1-opt 精修变体（21 个配置）**
   - 文献出处：Wolfe (*Math. Program.* 1976)；Fujishige (*J. Oper. Res. Soc. Japan* 1980)；Fujishige & Isotani (*Math. Program.* 2011)；Jegelka, Lin & Bilmes (*NIPS* 2011)；Chakrabarty, Jain & Kothari (*NIPS* 2014)；Bach (*Found. Trends Mach. Learn.* 2013, Ch. 10)。
   - 全部配置均采用 QR 稳定化的 Wolfe 仿射最小范数求解、精确 Edmonds 前缀查询缓存（命中缓存不扣查询次数）、每次主循环检查负阈值集合 $\{i : x_i < 0\}$，并在剩余查询不足一次贪心扫描时执行缓存感知的 1-opt 局部精修。
   - 网格：
     - `init = 'rand'`（标准随机初始排列）× `polish_frac ∈ {0.0, 0.5, 1.0}`（3 个配置）；
     - `init = 'local1'`（多密度随机探测 + 1-opt 局部搜索热启动，将局部极小集合置于初始排列前段）× `warm_frac ∈ {0.6, 1.0, 1.5}` × `polish_frac ∈ {0.0, 0.5, 1.0}`（9 个配置）；
     - `init = 'als_warm'`（CLSW17 / ALS20 分块阈值随机坐标下降热启动，按时间平均迭代 $\bar{x}$ 排序）× `warm_frac ∈ {1.0, 1.5, 2.0}` × `polish_frac ∈ {0.0, 0.5, 1.0}`（9 个配置）。

2. **Family B — Lovász 延拓近端束方法（Proximal Bundle / Cutting-Plane，8 个配置）**
   - 文献出处：Lemaréchal (*Math. Program. Study* 1978)；Kiwiel (*Math. Program.* 1990)；Bach (*FTML* 2013, Ch. 10.4)。
   - 使用精确前缀缓存的 Edmonds 次梯度与纯 NumPy 对偶单纯形 FISTA 求解近端主问题。
   - 网格：`mu_scale ∈ {0.25, 0.5, 1.0, 2.0}` × `polish_frac ∈ {0.0, 1.0}`（8 个配置）。

3. **Family C — 基多面体 $B(f)$ 上的 Pairwise / Away-Step Frank–Wolfe（4 个配置）**
   - 文献出处：Lacoste-Julien & Jaggi (*ICML* 2015)；Bach (*FTML* 2013, Ch. 10.3)。
   - 网格：`variant ∈ {'pairwise', 'away'}` × `polish_frac ∈ {0.0, 1.0}`（4 个配置）。

4. **Family D — Lovász 延拓全次梯度自适应法与熵镜像下降（6 个配置）**
   - 文献出处：Lovász (1983)；Nemirovski & Yudin (1983)；Beck & Teboulle (*Oper. Res. Lett.* 2003)；Duchi, Hazan & Singer (*JMLR* 2011)。
   - 网格：
     - `Lovasz-AdaGrad`：`step ∈ {0.35, 0.55, 0.85}`（3 个配置）；
     - `Lovasz-MirrorDescent`（$[0,1]^n$ 熵镜像映射 / 指数梯度）：`step ∈ {0.5, 1.0, 2.0}`（3 个配置）。

5. **Family E — 随机块坐标次模极小化（CLSW17 / ALS20，9 个配置）**
   - 文献出处：Chakrabarty, Lee, Sidford & Wong (*STOC* 2017)；Axelrod, Liu & Sidford (*SODA* 2020)。
   - 网格：`block_k ∈ {4, 8, 12}` × `step ∈ {0.35, 0.50, 0.70}`（9 个配置）。

6. **Family F — 多起点局部搜索（FMV11，2 个配置）**
   - 文献出处：Feige, Mirrokni & Vondrák (*FOCS* 2007 / *SICOMP* 2011)。
   - 网格：`n_probes ∈ {20, 40}`（2 个配置）。

7. **按接口预算分档的已发表组合策略（依据 `BASELINE_POLICY.md` 第 2 条）**
   - 仅依赖接口提供的 `(n, budget)`，将上述 50 个候选在紧预算档（$Q \le 8n$）与中预算档（$Q > 8n$）上的公开集最优单一配置组合为固定规则：
     - 当 $Q \le 8n$ 时采用公开集紧预算档最优已发表配置；
     - 当 $Q > 8n$ 时采用公开集中预算档最优已发表配置。
   - 若该预算分档组合严格优于任一单一固定配置，则选为 `r1/strong`；否则选公开集最优单一配置。

共 50 个固定配置 + 1 个预算分档组合配置（外加 1 个弱参照基线 `Weak-RandLocal` 与 2 个仅用于检验高分段余量的超预算标尺 `Ceiling-2xBudget-MNP`、`Ceiling-3xBudget-MNP`）。

## 数据、资源约束与选择目标

- **数据**：仅使用 `versions/v1/data/samples/instances.json`（12 例）与 `versions/v1/data/public/instances.json`（24 例），共 36 例，每个配置在 2 个独立随机种子 `(101, 202)` 上求均值；`data/private`（72 例）完全不接触。
- **目标**：与正式评分完全同口径——每例计算平滑对数误差
  \[
  e_i = \frac{\log_{10}\!\bigl(1 + \min(\max(0, (f(\hat{S}_i) - f_i^*) / (-f_i^*)),\, 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1], \qquad \tau = 10^{-3},
  \]
  先在每个（族 × 预算档）格内取均值，再对每族的两个预算档等权平均，最后对 6 族等权平均，得 $E_{36}$，越低越好。
- **硬约束**：
  1. 严格遵守 `used_queries <= budget`，0 失败；
  2. 冻结为独立 `./run.sh` 提交后，在全部 36 个公开例上最长单例墙钟 $\le 15.0$ 秒（远低于 30 秒上限的 0.8 倍即 24.0 秒）。
- **冻结与标定**：选出满足全部约束且 $E_{36}$ 最低的配置，冻结为自包含的 `references/r1/strong/{solve.py,run.sh,README.md}`（并冻结 `references/r1/weak/{solve.py,run.sh,README.md}`）。

## 扫描结果（2026-12-02，36 个公开例 × 2 随机种子，耗时 76.5 s，`sweep_results_public.json`）

全部 51 个配置（1 弱参照 + 50 强参照候选）与 2 个超预算标尺有效完成，0 失败、0 超预算；反捷径探针 `Shortcut-ScoreSort` 在 36 个公开例上得 $E_{36} = 0.9756$（0.0 / 100）。

- **弱参照（0 分锚点，`r1/weak`）**：`Weak-RandLocal` $E_{36} = \mathbf{0.7057}$（`public` 24 例 `0.7144`，紧预算 `0.7638`，中预算 `0.6477`，最长单例 `0.34 s`）。
- **胜出配置（第 1 名，冻结为 `r1/strong`）**：`Family A` — **缓存化 QR-稳定 Fujishige–Wolfe MNP + 负阈值检查 + 1.0n 缓存 1-opt 局部精修**（`init = 'rand'`, `polish_frac = 1.0`；Wolfe 1976 / Fujishige 1980 / Fujishige–Isotani 2011 / Jegelka–Lin–Bilmes NIPS 2011 / Bach 2013）。
  - 在紧预算档（$Q = 6n$：`0.4348`）与中预算档（$Q = 12n$：`0.1192`）上**同时位列全网格第 1**，无需按预算切换即可与预算分档组合策略完全重合。
  - 36 公开例均值：$W_{36} = \mathbf{0.2770}$（`public` 24 例 `0.2667`，最长单例 `0.39 s` $\ll 15.0\text{ s}$）。
  - 分族均值（无任何族饱和）：`graph_cut = 0.1333`、`hypergraph_cut = 0.5113`、`coverage_fl = 0.1420`、`logdet_dpp = 0.2811`、`smooth_concave = 0.4954`、`cgjs_layered = 0.0989`。
- **各已发表人类算法族最优对比**：
  - `Family A`（Fujishige–Wolfe MNP + 1-opt 精修）：$E_{36} = \mathbf{0.2770}$（50.0 / 100）
  - `Family B`（Lovász 近端束方法，`mu_scale = 2.0, polish_frac = 1.0`）：$E_{36} = 0.3714$（39.0 / 100）
  - `Family C`（Away-Step Frank–Wolfe，`polish_frac = 1.0`）：$E_{36} = 0.3966$（36.0 / 100）
  - `Family D`（Lovász AdaGrad，`step = 0.35`）：$E_{36} = 0.5410$（19.2 / 100）
  - `Family E`（CLSW17 / ALS20 随机块坐标，`block_k = 12, step = 0.35`）：$E_{36} = 0.6315$（8.7 / 100）
  - `Family F`（FMV11 多起点局部搜索，`n_probes = 40`）：$E_{36} = 0.6335$（8.4 / 100）
- **高分段余量核验（G3 关卡）**：
  - `Ceiling-2xBudget-MNP`（$12n / 24n$）：$E_{36} = 0.0966 \to \mathbf{82.6 / 100}$；
  - `Ceiling-3xBudget-MNP`（$18n / 36n$）：$E_{36} = 0.0661 \to \mathbf{88.1 / 100}$；
  - 精确对偶认证最优值 $f^*$：$0.0000 \to \mathbf{100.0 / 100}$。

