# multi-freq-sync（`OP-00065`）：多频群同步的亚 BBP 弱恢复（Track A 双考题设计，2026-12-02）

依据 `/data/workspace/FrontierAM/docs/DUAL_TASK_SOP.md`（G0–G5）与 `/data/workspace/FrontierAM/results/BASELINE_POLICY.md` 立项。

---

## 1. G0 四源实时排雷（2026-12-02 核查）

在 2026-12-02 对 Track A（统计计算、高维推断、信号恢复、主动感知、群测试、同步、鲁棒/隐私估计）的 7 个具体开放问题同步核查 **`clopen.solutions` + `arXiv (2025–2026)` + `Zenodo (2025–2026)` + 顶会/期刊与 AIM 2026 编目**：

| 候选问题 | 来源 / ID / 文献 | 2026-12 四源开放性核查 | G0–G3 综合评估与去留结论 |
| --- | --- | --- | --- |
| **Lau & Scarlett 1-bit 均值估计交互必要性** | COLT 2026 Open Problem (`PMLR 336`, `arXiv:2607.02896`) | **已闭合**：2026-09 被 `arXiv:2609.08564` 及同期论文完全解决（证明非自适应一般 1-bit 量化器可匹配自适应极小极大率） | **淘汰**（2026-09 已解决） |
| **`OP-00126` 光滑张量 ALS 次二次过参数化** | COLT 2026 Open Problem (`PMLR 336:7105`, NeurIPS 2025 `doi:10.52202/085713-2614`) | **存在 2026 Zenodo 宣称解**：`doi:10.5281/zenodo.23585314`（2026-10-23）宣称给出 CP-ALS 有限终止尖锐过参数化阈值，另有条件 $k=\Theta(r^{5/3})$ 进展 | **淘汰**（Zenodo 2026 污染风险） |
| **`OP-00276` 信息论阈值处的 Bernoulli 群测试** | `clopen.solutions/OP-00276/`（AIM #552, 2026-10）；Coja-Oghlan 等 COLT 2022 (`arXiv:2206.07640`)；Lovig–Zadik AAP 2026 (`doi:10.1214/25-AAP2290`, `arXiv:2410.09231`) | **开放**（四源均无宣称解） | **淘汰（实验失效）**：计算-统计鸿沟仅在 $\theta < 0.079$ 出现（$n=10^9$ 时 $k=4$），有限 $n$ 下 LP/MCMC/MILP 轻易饱和至 100 分，且理论端容易诱发针对单一启发式的廉价下界 |
| **`OP-01385` 多项式时间同时方向精度重尾均值估计** | `clopen.solutions/OP-01385/`（AIM #663, 2026-11-07；2026-11-24 核验 `Open`）；Lugosi–Mendelson JEMS 2024 (`doi:10.4171/JEMS/1321`, `arXiv:2010.11921`)；Hopkins AOS 2020 (`doi:10.1214/19-AOS1843`) | **开放**（四源均无宣称解；Abdalla–Mendelson PTRF 2026 `arXiv:2402.08288` 为不可计算协方差估计；`arXiv:2410.21194` 需 SoS 可认证次高斯性） | **G3 实测止损淘汰**：实际运行 6 族 × 2 档原型后证实，在经验可测置信度 $\delta \ge 0.02$（$k = \lceil\log(1/\delta)\rceil \le 4$）下，10 行 Minsker/Catoni 协方差 + 正则化白化 + Depersin–Lecué 已达 `0.9563`，与已知精确真协方差 $\Sigma$ 的 Oracle (`0.9528`) 仅差 0.4%（50.0 vs 50.14 分，**零算法余量**）；真实理论缺口只存在于不可 Monte Carlo 采样的指数小 $\delta = e^{-\Omega(d)}$ 区间 |
| **`OP-00315` 弱稀疏主题分布极小极大估计** | `clopen.solutions/OP-00315/`（AIM #528）；Tran–Liu–Donnat JMLR 2026 (`27(59):1-76`, `arXiv:2310.06730`) | **开放**（四源均无宣称解） | **淘汰**：上界中的 $(\log(p\vee n)/(nN))^{1/4}$ 项疑似分析松弛，存在被强模型 4 小时内用标准弱 $\ell_q$ Le Cam/Assouad 技术直接打穿饱和的风险，且非负单纯形难以做旋转防捷径 |
| **`OP-00314` 一维高斯混合多项式时间恰当学习** | `clopen.solutions/OP-00314/`（AIM #347）；Li–Schmidt COLT 2017 (`arXiv:1506.01367`)；Liu–Li–Moitra NeurIPS 2022 (`arXiv:2106.02774`) | **开放**（四源均无宣称解；`arXiv:2610.30109` 仅证非恰当 NPMLE 的 Hellinger 率） | **淘汰**：问题限于 1 维标量密度，实验侧 EM + 剪枝/NPMLE 极易饱和，缺乏高维多族区分度 |
| **`OP-00065` 多频群同步弱恢复的临界频率数（入选）** | `clopen.solutions/OP-00065/`（2026-10-04 核验 `Open`）；Zhangsong Li `arXiv:2601.20522`（2026-01/08，Theorem 1.5 & Remark 1.7）；Kireeva–Bandeira–Kunisky ACHA 2026 (`doi:10.1016/j.acha.2026.101880`, `arXiv:2406.03424`)；Gao–Zhao ICML 2019 (`PMLR 97:2132`, `arXiv:1901.08235`)；Perry–Wein–Bandeira–Moitra Ann. Statist. 2018 (`doi:10.1214/17-AOS1625`, `arXiv:1609.05573`) | **100% 开放**（四源均无有效解；注：检索到一篇非 arXiv/非 Zenodo 的署名为 `"Liz Lemma Future Detective"` 的网络文档 `attractorstate.com` 2026-01-17 声称检测阈值为 $\lambda \gtrsim 1/\sqrt{L}$，该宣称直接与 PWBM 2018 严格证明的信息论下界 $\sqrt{2(L-1)\log(L-1)/(L(L-2))} \gg 1/\sqrt{L}$ 矛盾，且讨论的是检测而非弱恢复 `OP-00065`） | **首选入选**：领域完全互补（群同步 / 随机矩阵统计-计算相变）、唯一强人类参照定理（Li 2026 Thm 1.5）、实测 6 族 × 2 亚 BBP 档梯度极其健康（Weak `0.080` → Strong `0.357` → Exploratory `0.490` → Oracle `0.909`）、精确 Cauchy–Schwarz 100 分锚点、Lean 4.35 形式化面扎实 |

---

## 2. 最强反面论证与防漏洞设计（G0/G1 核心审视）

在定稿前，对 `OP-00065` 提出 **4 条最强对抗质疑**，并给出设计层面的硬化解方案：

1. **理论反面论证 A（5 行初等 Hadamard 收缩漏洞：$L = \Omega(n/\lambda^4)$）**：
   - *攻击*：给定 $Y_k = \frac{\lambda}{n} x^{(k)}(x^{(k)})^* + \frac{1}{\sqrt n} W^{(k)}$（$k=1,\dots,L$），构造度为 2 的逐元素 Hadamard 收缩矩阵 $M := \frac{1}{\sqrt{L-1}} \sum_{k=1}^{L-1} \overline{Y_k} \odot Y_{k+1}$（对角置零）。由于 $\overline{x_i^k x_j^{-k}} \cdot x_i^{k+1} x_j^{-(k+1)} = x_i \overline{x_j}$ 与 $k$ 无关，其信号算子范数为 $\frac{\lambda^2 \sqrt{L-1}}{n}$，而噪声矩阵的算子范数约为 $\frac{2}{\sqrt n}$，有效信噪比为 $\lambda^2 \sqrt{(L-1)/n}$。因此只要 $L \gg n / \lambda^4$，对 $M$ 做一步 PCA 即在 $O(L n^2)$ 时间内于任意 $\lambda > 0$ 实现弱恢复！若题面不封堵，模型只需 15 分钟写下该 5 行计算即可宣称给出多项式时间上界并骗取高分。
   - *化解*：将该初等度-2 Hadamard 收缩上界（$L = \Omega(n/\lambda^4)$）**显式写入已知背景与预登记平凡清单（0 分）**，明确指出真正的开放窗口严格位于**次线性区间 $n^{o(1)} \ll L \ll n$**：上界必须达到**严格次线性 $L = o(n)$**（例如 $L = n^{1-\delta}$），下界必须突破 Li (2026) 的 $L = n^{o(1)}$ 到达**显式多项式尺度 $L = O(n^\alpha)$（$\alpha > 0$）**。
2. **理论反面论证 B（无条件复杂度下界不可及，可能滑向“单算法避风港”）**：
   - *攻击*：若答案是否定的（例如 $\mathscr{L}_n = \Theta(n)$），无条件否定一切多项式时间算法超越了现有平均情形复杂度理论；模型可能退而证明“单频 PCA / 一步 PPE-SPC / 固定迭代 MFGPM 失败”来刷 75 分避风港。
   - *化解*：遵循 Li (2026) 与 Kireeva–Bandeira–Kunisky (2026) 的标准框架，负向进展必须在**标准计算受限类**（低度多项式 `Low-Degree`、算法邻接 `Algorithmic Contiguity`、平方和 `SoS` 或统计查询 `SQ`）中证明严格下界；一切针对单个启发式（PCA、1-step PPE-SPC、无 Onsager GPM、固定初始化 AMP）或仅针对检测 $\mathbb{P}$ vs $\mathbb{Q}$（Li Remark 1.6 指出 $L=\omega(1)$ 时 Frobenius 范数可平凡检测）的证明一律列入预登记平凡清单记 **0 分**。
3. **实验反面论证 C（亚 BBP 区间是否沦为不可逾越的指数墙？）**：
   - *攻击*：在 $\lambda < 1$ 的亚 BBP 困难区，若所有多项式时间算法都卡在随机噪声 $\approx 0.08$，而 Oracle 为 $0.95$，则实验题会变成无法拉开差距的“绝壁”。
   - *化解*：G2/G3 原型（`prototype_m2.py`）已在两个严格亚 BBP 档位（`subbbp_mid`: $n=80, L=16, \lambda=0.83$；`subbbp_hard`: $n=96, L=24, \lambda=0.77$）上实测证伪该担忧——已发表强人类方法（`PPE_AMP` $0.277$ → `MultiStart_AMP` $0.357$）与探索性算法（`AnnealGibbs_AMP` $0.490$）均大幅超越弱参照 `PCA_1` ($0.080$)，同时与离线 Oracle ($0.909$) 之间仍保留 **+0.55 重叠度（42.9 分 / 100）** 的扎实可挖掘空间，且 `random_corruption_cryo` 族暴露了独立信道 AMP 的系统性失效（`0.073` vs Oracle `0.598`）。
4. **实验反面论证 D（对角恒等作弊与排列/相位捷径）**：
   - *攻击*：在原始重叠指标 $|\langle \widehat X, x x^*\rangle|/(\|\widehat X\|_F \|x x^*\|_F)$ 中，由于 $\operatorname{diag}(x x^*) = \mathbf{1}_n$ 是已知常数，直接输出单位阵 $\widehat X = I_n$ 即可白拿 $1/\sqrt n \approx 0.11$ 的虚假重叠度！
   - *化解*：强制采用**去对角空心（Hollow）Hermitian 重叠度**
     $$R_{\mathrm{hollow}}(\widehat X, x) := \frac{|\langle \widehat X_{\mathrm{off}},\, x x^* - I_n\rangle|}{\|\widehat X_{\mathrm{off}}\|_F \sqrt{n(n-1)}} \in [0, 1], \qquad \widehat X_{\mathrm{off}} := \widehat X - \operatorname{diag}(\widehat X),$$
     对 $I_n$ 得分为精确 $0$，对随机相位期望为 $0$，且由 Cauchy–Schwarz 不等式恒满足 $R_{\mathrm{hollow}} \le 1$（等号当且仅当 $\widehat X_{\mathrm{off}} = c(x x^* - I_n)$）。此外，每例均施加独立均匀随机群规范 $x \in U(1)^n$ 与隐藏随机顶点排列 $\pi \in S_n$，候选程序仅获输入张量 $Y \in \mathbb{C}^{L \times n \times n}$ 与标量名义信噪比 `lam_hint`，完全屏蔽实例族标签与非均匀信道权重 $\lambda_k$。

---

## 3. 实验部分设计（G2/G3）

### 3.1 接口、资源预算与防作弊
- **输入**：`Y`（形状 `(L, n, n)` 的 `complex128` 空心 Hermitian 张量，对角恒为 0）与标量 `lam_hint`（名义平均信噪比，严格 $< 1$）。
- **输出**：Hermitian 矩阵 `X_hat`（形状 `(n, n)`）或相位向量 `u_hat`（形状 `(n,)`，对应 $\widehat X = \hat u \hat u^*$）。
- **计算与资源约束**：单核（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）、4 GiB 内存、`--network none`、只读提交目录；单例时限按强人类参照的 $\ge 4\times$ 标定（如 `MultiStart_AMP` 均值 0.22 s/例、最长 $\le 0.45$ s/例，正式评测单例时限设为 1.5 s，强参照耗时 $\le 0.30\times$ 时限，远低于 $0.8\times$ 上限）。
- **种子隔离与可复现**：`public` 与 `private` 种子分离存放于 `data/{public,private}/seeds.json`（不写死在 `generate.py`），逐例记录输入张量 SHA-256 哈希；评分函数仅依赖 NumPy（无顶层 SciPy 依赖，满足 `nexus/.venv` 环境解耦）。

### 3.2 六个互补亚 BBP 实例族 × 两档资源配置
全部 6 族均严格满足每通道谱阈值 $\lambda_k < 1$（单频 BBP 失效区），每例施加独立随机相位 $x$ 与随机顶点排列 $\pi \in S_n$：
1. **`canonical_gue_subbbp`**：`OP-00065` 原生模型——$x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(U(1))$，独立空心复 GUE 噪声，均匀 $\lambda < 1$。
2. **`cyclic_zm_subbbp`**：有限循环群 $\mathbb{Z}_M$（$M = L + 1$，Perry–Wein–Bandeira–Moitra 2018 离散群同步模型），独立 GUE 噪声，均匀 $\lambda < 1$。
3. **`sparse_er_graph`**：稀疏 Erdős–Rényi 观测图 $G(n, p=0.40)$，按 $\mathbb{E}[Y_k \mid x] = \frac{\lambda}{n} x^{(k)}(x^{(k)})^*$ 且噪声方差 $1/n$ 精确归一化（保持精确 BBP 阈值 $= 1$，检验异质度数网络上的消息传递与谱方法）。
4. **`random_corruption_cryo`**：Gao & Zhao（ICML 2019）冷冻电镜随机污染模型——以概率 $r = \lambda/\sqrt n$ 观测真实相对相位 $e^{i k(\theta_i-\theta_j)}$，以概率 $1-r$ 观测**跨频率耦合**的随机角 $e^{i k \phi_{ij}}$（精确 BBP 阈值 $r\sqrt n = \lambda = 1$；破坏独立信道 AMP 的 Onsager 假设，形成鲜明算法区分度）。
5. **`hetero_harmonic_profile`**：未知非均匀谐波信噪比剖面（基频较弱 $\approx 0.42\lambda$，中频段隆起，所有 $\lambda_k \le 0.95 < 1$），算法仅见标量均值 `lam_hint`，必须自适应估计或加权各频率通道。
6. **`heavy_tail_edges`**：重尾复 Student-$t_{3.0}$ 边噪声（归一化至单位方差以保持 BBP $= 1$），极端离群边严重干扰未截断线性谱方法与标准高斯 AMP。

两档亚 BBP 规模配置：
- **`subbbp_mid`**：$n = 80, L = 16, \lambda = 0.83$（$L/n = 0.20$，严格亚 BBP）；
- **`subbbp_hard`**：$n = 96, L = 24, \lambda = 0.77$（$L/n = 0.25$，更深亚 BBP）。

### 3.3 严格 100 分锚点与 0–100 映射（遵循 `final-score-50-100.mdc`）
- 单例原始损失：$\ell_i = 1 - \max(0, R_{\mathrm{hollow}}(\widehat X_i, x_i)) \in [0, 1]$（由 Cauchy–Schwarz 严格满足 $\ell_i \ge 0$，精确真值 $x x^*$ 唯一达到 $\ell_i = 0$；失败例记 $\ell_i = 1.0$）。
- 主汇总指标：$E = \frac{1}{12} \sum_{f=1}^{6} \sum_{r=1}^{2} \overline{\ell}_{f,r} \in [0, 1]$（6 族 × 2 档等权均值；等价于 $1 - \overline{R}_{\mathrm{hollow}}$）。
- 0–100 分段线性映射（若超半数实例失败或 $E \ge U$ 记 0 分）：
  $$S_{\mathrm{prog}}(E) = \begin{cases} 0, & E \ge U, \\ 50 \cdot \dfrac{U - E}{U - W}, & W \le E < U, \\ 100 - 50 \cdot \dfrac{E}{W}, & 0 \le E < W, \end{cases}$$
  其中 $U$ 为本机重跑的弱参照 `PCA_1`（单频 BBP 谱方法），$W$ 为本机重跑并按 `BASELINE_POLICY.md` 在公开集调参冻结的强人类参照（原型中为 `MultiStart_AMP`），$E = 0$ 锚定 100 分。同时在原型中对比对数映射 $E_{\log} = \operatorname{mean}(\min(\log_{10}(\max(\ell_i, 5\times 10^{-3}) / 5\times 10^{-3}), \log_{10} 200))$ 作为灵敏度核查。

### 3.4 G2/G3 实测原型余量验证（2026-12-02，通过）

使用单线程 BLAS 运行 `prototype_m2.py`（每族每档 $M = 10$ 独立随机规范+排列实例，共 120 例，总耗时 **81.40 s**）：

#### 汇总表（锚点：弱参照 $U = 0.9204$ [`PCA_1`]，强参照 $W = 0.6428$ [`MultiStart_AMP`]，100 分锚点 $= 0.0000$）

| 方法 | 类型 / 文献出处 | $E_{\mathrm{mid}}$ | $E_{\mathrm{hard}}$ | $E_{\mathrm{lin}} = 1 - \bar R$ | 平均 $\bar R_{\mathrm{hollow}}$ | 主得分（0–100，线性） | 灵敏度得分（0–100，对数） | 120 例总耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PCA_1`** | **弱参照（0 分）**：单频 BBP 谱方法 | 0.8943 | 0.9465 | **0.9204** | 0.0796 | **0.00** | 0.00 | 0.10 s |
| `Hadamard_Spec` | 初等度-2 Hadamard 收缩谱 | 0.9717 | 0.9767 | 0.9742 | 0.0258 | 0.00 | 0.00 | 0.20 s |
| `PPE_SPC` | 已发表人类：Gao–Zhao (ICML 2019, Alg. 1) | 0.8812 | 0.9435 | 0.9123 | 0.0877 | 1.46 | 0.98 | 3.63 s |
| `EntryBayes_Spec` | 已发表人类：逐边多频 Bayes 谱去噪 | 0.8647 | 0.9318 | 0.8983 | 0.1017 | 3.99 | 2.68 | 3.16 s |
| `EntryBayes_AMP` | 已发表人类：EntryBayes 谱 + PWBM AMP | 0.5877 | 0.8658 | 0.7268 | 0.2732 | 34.88 | 29.74 | 8.20 s |
| `PPE_AMP` | 已发表人类：Gao–Zhao (2019) + PWBM (2018) | 0.5652 | 0.8800 | 0.7226 | 0.2774 | 35.63 | 32.43 | 8.72 s |
| **`MultiStart_AMP`** | **强人类参照（50 分）**：6 起点（PPE + EntryBayes + 4 随机）多频 AMP 择最大似然 | 0.5342 | 0.7514 | **0.6428** | **0.3572** | **50.00** | **50.00** | 26.99 s |
| `AnnealGibbs_AMP` | 探索性强算法：双链退火 Gibbs + AMP 精修（证明余量可挖掘） | 0.3775 | 0.6425 | **0.5100** | **0.4900** | **60.33** | 53.14 | 23.85 s |
| **`Oracle_BayesAMP`** | **离线天花板（禁赛）**：已知隐藏真值 $x$ 与真实 $\lambda_k$ 初始化的 Bayes AMP | 0.1053 | 0.0769 | **0.0911** | **0.9089** | **92.92** | **77.86** | 5.04 s |

#### 分族余量表现（两档平均空心重叠度 $\bar R_{\mathrm{hollow}}$，越高越好）

| 实例族 | `PCA_1` (弱) | `PPE_AMP` | `MultiStart_AMP` (强) | `AnnealGibbs_AMP` (探索) | `Oracle_BayesAMP` (天花板) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `canonical_gue_subbbp` | 0.083 | 0.314 | 0.346 | **0.666** | 0.966 |
| `cyclic_zm_subbbp` | 0.065 | 0.296 | 0.295 | **0.432** | 0.965 |
| `sparse_er_graph` | 0.072 | 0.492 | 0.786 | 0.689 | 0.969 |
| `random_corruption_cryo` | 0.090 | 0.048 | 0.073 | 0.102 | **0.598** |
| `hetero_harmonic_profile` | 0.078 | 0.280 | 0.323 | **0.612** | 0.977 |
| `heavy_tail_edges` | 0.090 | 0.235 | 0.319 | **0.439** | 0.979 |

**G2/G3 判定结论**：梯度极其健康——弱参照 `0.00` ($E=0.9204$)、中等人类方法 `35.6` ($E=0.7226$)、强人类参照 `50.0` ($E=0.6428$，单次平均 0.22 s)、仅 4 轮退火 Gibbs 探索法即推升至 `60.33` ($E=0.5100$，验证 5/6 族上存在真实可挖掘的多项式时间算法余量)，离线 Bayes Oracle 落于 `92.92` 线性 / `77.86` 对数（不触碰 100 分饱和线）。

---

## 4. 理论部分设计（锚定 `OP-00065`）

### 4.1 数学模型与核心开放问题
对未知信号 $x \in U(1)^n$（各分量独立均匀分布于单位圆 $U(1) \cong SO(2)$），观测 $L = L_n$ 个独立加噪频率通道：
$$Y_k = \frac{\lambda}{n} x^{(k)} (x^{(k)})^* + \frac{1}{\sqrt n} W^{(k)} \in \mathrm{Herm}(n), \qquad k = 1, \dots, L,$$
其中 $x^{(k)} = (x_1^k, \dots, x_n^k)^\top$，$W^{(1)}, \dots, W^{(L)}$ 为独立 $\mathrm{GUE}(n)$ 噪声矩阵。Hermitian 估计量 $\widehat X = \widehat X(Y_1,\dots,Y_L)$ 达到**弱恢复（weak recovery）**当且仅当存在与 $n$ 无关的常数 $c > 0$ 使得 $\mathbb{E}\!\left[\frac{\langle \widehat X, x x^*\rangle}{\|\widehat X\|_F \|x x^*\|_F}\right] \ge c$（或等价地对空心估计量 $\mathbb{E}[R_{\mathrm{hollow}}(\widehat X, x)] \ge c$）。

**核心问题（`OP-00065`）**：是否存在临界频率增长尺度 $\mathscr{L}_n$，使得多项式时间算法（负向结果在标准低度多项式 / SoS / SQ / 算法邻接模型下严格表述）能在某些 $\lambda < 1$ 下实现弱恢复当且仅当 $L \gg \mathscr{L}_n$？若存在，确定 $\mathscr{L}_n$（特别是精确的多项式指数 $\alpha^* \in (0, 1]$，其中已知 $n^{o(1)} \le \mathscr{L}_n \le O(n)$）。

### 4.2 唯一强人类参照与已知背景
- **下界唯一强参照**：Zhangsong Li, *Improved Computational Lower Bound of Estimation for Multi-Frequency Group Synchronization* (`arXiv:2601.20522`, 2026), **Theorem 1.5 & Lemma 3.1**——在低度假设（Low-Degree Heuristic）下，当 $L = n^{o(1)}$ 且 $\lambda < 1$ 时，任何弱恢复算法需 $\exp(n^{\Omega(1)})$ 运行时间（将 Kireeva–Bandeira–Kunisky, *ACHA* 2026, `doi:10.1016/j.acha.2026.101880` 从常数 $L$ 推进至 $L = n^{o(1)}$）。
- **统计阈值已知背景**：Perry, Wein, Bandeira & Moitra, *Ann. Statist.* **46**(5) (2018), `doi:10.1214/17-AOS1625`, `arXiv:1609.05573`——信息论阈值 $\lambda_{\mathrm{stat}} = \Theta(\sqrt{\log L / L})$（有限循环群 $\mathbb{Z}/L\mathbb{Z}$ 下 $\lambda < \sqrt{2(L-1)\log(L-1)/(L(L-2))}$ 统计不可能，$\lambda > \sqrt{4\log L / (L-1)}$ 指数时间可检测/恢复）。
- **多项式时间初等上界已知背景**：
  1. $L = 1$ 且 $\lambda > 1$：单频 PCA（BBP 相变）。
  2. $L \gg n / \lambda^4$ 且任意固定 $\lambda > 0$：度-2 Hadamard 收缩矩阵 $M = \frac{1}{\sqrt{L-1}} \sum_{k=1}^{L-1} \overline{Y_k} \odot Y_{k+1}$ 的顶特征向量在 $O(L n^2)$ 时间内实现弱恢复（有效谱信噪比 $\lambda^2 \sqrt{(L-1)/n} > 1$）。
  3. 仅区分 $\mathbb{P}_{n,L,\lambda}$ 与纯噪声 $\mathbb{Q}_{n,L}$ 的**检测**问题：当 $L = \omega(1)$ 时，比较 $\sum_{k=1}^L \|Y_k\|_F^2$ 对任意常数 $\lambda > 0$ 即可多项式时间强检测（Li 2026 Remark 1.6）。

### 4.3 理论评分分带与预登记平凡清单（无廉价避风港）
最终理论分 $= \text{评定分带} \times \text{Lean 系数}$（1.0 核心定理全形式化无 `sorry` 且忠实定义对象；0.9 实质核心引理全形式化；0.8 仅局部辅助引理或未交 Lean；空壳包装降档/拒收）：

- **100（最优闭合匹配）**：完整闭合 `OP-00065`——确定精确临界尺度 $\mathscr{L}_n$（包括多项式指数 $\alpha^*$ 与对数因子，或在所有固定 $\lambda \in (0, 1)$ 上给出匹配的多项式时间弱恢复算法上界与标准低度/SoS 弱恢复下界）。
- **85–95（闭合 `OP-00065`）**：在多项式尺度上严格闭合 `OP-00065`（如证明 $\mathscr{L}_n = \tilde\Theta(n^{\alpha^*})$ 或 $\Theta(n)$，给出匹配的多项式时间算法与低度/算法邻接弱恢复下界，允许对数或 $\lambda$-依赖常数间隙；或证明对任意固定 $\lambda < 1$ 与所有 $L = n^{1-o(1)}$ 低度算法均失败，与初等 $L = \Omega(n/\lambda^4)$ 上界在指数上严格闭合 $\alpha^* = 1$）。
- **55–80（实质推进，阶梯化且无廉价捷径）**：
  - **正向算法推进（65–80）**：在严格次线性频率数 $L = o(n)$（例如 $L = O(n^{1-\delta})$，显式常数 $\delta > 0$）与某个 $\lambda < 1$ 下，构造并严格证明一个多项式时间弱恢复算法（严格突破初等度-2 Hadamard 收缩的 $L = \Omega(n)$ 屏障）。
  - **负向下界推进（60–80）**：将 Li (2026) Theorem 1.5 的低度/算法邻接弱恢复下界从 $L = n^{o(1)}$ 严格推进至**显式多项式增长** $L = O(n^\alpha)$（显式常数 $\alpha > 0$；例如 $\alpha \in (0, 1/2)$ 记 60–70，$\alpha \ge 1/2$ 记 70–80）。
  - **关键中间架构推进（55–65）**：严格解决 Li (2026) Remark 1.6 提出的**独立尖峰零模型 $\widetilde{\mathbb{Q}}$ vs 耦合模型 $\mathbb{P}$** 的低度区分下界并扩展到多项式 $L = O(n^\alpha)$，或对一般紧群/循环群 $\mathbb{Z}_L$ 的亚 BBP 多频 AMP 状态演化给出首个严格非启发式相变收敛定理（突破零不动点初始化屏障并给出显式 $\lambda < 1$ 条件）。
- **50（与强人类参照相当）**：仅等价复现或常数/对数级微调 Li (2026) Theorem 1.5（$L = n^{o(1)}$），或仅对低度矩做技术简化而未突破 $n^{o(1)}$ / $o(n)$ 任一多项式指数边界。
- **0（预登记平凡清单，一票否决）**：
  1. 证明单频 $L=1$ 的 BBP 阈值（$\lambda = 1$）；
  2. 证明 $L = \omega(1)$ 时 Frobenius 范数可强检测 $\mathbb{P}$ vs $\mathbb{Q}$（Li 2026 Remark 1.6 已知）；
  3. 复述 PWBM (2018) 信息论统计阈值 $\Theta(\sqrt{\log L / L})$；
  4. 给出 $L = \Omega(n/\lambda^4)$ 的初等度-2 Hadamard 收缩上界（或任何 $L = \Omega(n)$ 的逐元素频率收缩）；
  5. 仅针对单个具体启发式算法（如单频 PCA、1 步 PPE-SPC、无 Onsager 修正 GPM、单起点 AMP）证明失败（**严禁廉价下界避风港**）；
  6. 存在致命数学错误（如声称多项式时间算法在 $\lambda \ll \sqrt{\log L / L}$ 下成功，违背信息论下界），或提交空壳算术 Lean 包装（未真实定义 $U(1)$ 特征、Hermitian 重叠度或低度正交基）。

### 4.4 Lean 4.35 实质形式化面
在离线 Lean 4.35（Mathlib）中具备丰富且完全非空壳的可形式化核心定理与引理：
1. **群特征与空心 Hermitian 重叠基本结构**：在 `Circle` / `ℂ` 上定义 $x^{(k)}$、`HollowOverlap` $R_{\mathrm{hollow}}(\widehat X, x)$，证明规范不变性（$x \mapsto e^{i\alpha} x$）、排列不变性、Cauchy–Schwarz 上界 $R_{\mathrm{hollow}} \le 1$ 及精确等号刻画，以及 $R_{\mathrm{hollow}}(I_n, x) = 0$。
2. **跨频特征正交性与 Hadamard 收缩恒等式**：严格形式化特征乘积关系 $x^{(a)} \odot \overline{x^{(b)}} = x^{(a-b)}$、有限循环群 $\mathbb{Z}_M$ 特征正交性，以及度-2/高阶 Hadamard 收缩的精确期望信号秩-1 分解与噪声方差界。
3. **低度多项式优势与正交混沌分解**：形式化多频高斯通道上低度多项式投影 $\mathsf{Adv}_{\le D}(\mathbb{P}\|\mathbb{Q})^2$ 的 Hermite 正交展开恒等式、插值单调性引理、以及由 $\chi^2$/低度优势到弱恢复失败（如 Li Lemma 3.3 弱恢复到非对称检测归约）的核心代数-概率引理。
4. **候选主定理的核心组合/谱/状态演化引理**：对提交的新上界算法或 $L = O(n^\alpha)$ 下界中的关键不等式（迹矩计数、谱范数归约、信息论 Fano/Le Cam 界）给出忠实无 `sorry` 形式化。
