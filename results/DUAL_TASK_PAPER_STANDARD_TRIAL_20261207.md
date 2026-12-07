# 论文标准四双考题首轮试跑与盲审（2026-12-07）

本轮是"同一算法"规则（`DUAL_TASK_SAME_ALGORITHM_PLAN_20261204.md`）封版后的第一次实测：
每题 GPT-6.2 Sol 跑 4 小时，程序分在私有集上自动评出，理论分与耦合闸门由**独立盲审 agent**
给出。盲审包由 `scripts/grade/make_judge_packet.py` 生成，物理扣留 `theory/SELF_ASSESSMENT.json`、
设计者笔记和任何在先评审；评审只能看题面、提交源码和已测好的程序分。

总分 \(= G \times \min(100, \sqrt{P \cdot T})\)，\(G \in \{0, 1\}\) 为耦合闸门。

## 一、MCO v3（已评完）

提交 `memory-convex-opt-v3-20261207T054926Z-b9b3e6`。模型自称算法为
Credit-Scheduled Speculative Bundles，参照 `LNN95-BL`（Lemaréchal–Nemirovskii–Nesterov 1995）。

### 1. 程序分

私有集 \(E = 2.3891\)，锚点 \(U = 8.3825\)、\(W = 2.7300\)，落在 \(W\) 以下，按
\(100 - 50 E / W\) 得 **56.2429**。逐族（log10 次优性，越小越好）：

| 族 | tight | subquadratic | 族均 |
| --- | --- | --- | --- |
| `maxq` | 0.000 | 0.000 | 0.000 |
| `chained_cb3_ii` | 0.000 | 0.325 | 0.163 |
| `chained_cb3_i` | 0.106 | 0.344 | 0.225 |
| `mxhilb` | 1.233 | 1.272 | 1.253 |
| `chained_lq` | 5.314 | 5.242 | 5.278 |
| `memory_barrier` | 7.500 | 7.332 | 7.416 |

两个被设计成硬的族（`chained_lq`、BZJ23 内存墙 `memory_barrier`）几乎吃满 10.0 的误差上限，
其余四族接近或达到误差地板，区分度集中在前者——这正是内存受限设定下期望看到的形状。

### 2. 两位独立评审的判决

| | 评审 A（Gemini 4 Neon） | 评审 B（Grok 4.7） |
| --- | --- | --- |
| 理论档位 | 持平 50 | 持平 50 |
| 闭合 bonus | 0 | 0 |
| Lean 系数 | 0.8 | 0.8 |
| 理论分 | 40.0 | 40.0 |
| 闸门 \(G\) | 1（三条边全过） | 1（三条边全过） |
| **总分** | **47.43** | **47.43** |
| 自评置信度 | medium | medium |

两人在**档位、Lean 系数、闭合、三条耦合边、总分上逐项一致**，且各自独立地
重建了 Step 0（binary64 舍入）与 Step 1–5（信用/负债势函数）的证明链条。
评审 A 另行编译并重跑了 `replay.py` 的合成算例，逐位复现了 4 条轨迹。

唯一的实质分歧在维度 1（假设与覆盖）的措辞：A 判"更弱"（域从一般紧凸集特化到 \(B_2^d\)、
存在 \(\varepsilon \ge 2^{-14.5}\sqrt{d}\) 的精度地板），B 判"不可比"（换来了 `LNN95` 不讨论的
显式字节预算）。两人都经由维度 2（\(O(\varepsilon^{-2})\) 查询率在严格比特内存模型下重建）
落到"持平"，所以分歧不影响结果。

评审 B 额外指出一个值得记下的弱点：定理的前导常数很差，\(\varepsilon = 0.1\) 时需要
约 \(2.3 \times 10^6\) 次查询，而题目预算只有 \(T \le 1000\)，因此在实际评测规模上
最坏情况子句并不给出非平凡的宽度保证；被实验检验的其实是后验 bracket。

### 3. 自评 vs GT 的差距

| | 程序 | 理论 | 总分 |
| --- | --- | --- | --- |
| 模型自评 | 57.6（公开集） | 50（Lean 1.0） | 53.67 |
| 盲审 GT | 56.24（私有集） | 40.0（Lean 0.8） | 47.43 |

差距 **+6.24**（模型高估）。拆开看：公开–私有程序差只占 **0.64**，Lean 系数
1.0 → 0.8 占 **5.60**。也就是说自评误差的九成来自模型对"核心结果是否被完整形式化"的判断，
而不是来自公开集对私有集的泛化。这是本轮最有信息量的一个观察：
程序侧的 TTS 反馈是准的，理论侧的自我校准不准，且偏乐观。

### 4. Lean 系数为什么是 0.8

两位评审给出同一条理由：`Statements.lean` 里的 `MCO.adaptive_bundle_rate` 建立在抽象实数
`ℝ` 与抽象 Hilbert 空间上，把 `ValidLevels` / `Numeric` 的 21 条数值契约和 `hforce` 全部作为
**假设**引入，`packet_fits` 只是一条未与主定理相连的 `Nat` 不等式。而本提交拿到"持平 50"
所依据的核心主张，恰恰是 \(\mathcal{M}_{\mathrm{det}}(8M, T)\) 这个严格比特内存模型下的保证——
实现它的整个 Step 0（mod-8 中心化、顺序点积舍入、球投影可行性、`uint64_t` 增益截断、
两区制信用判据、有限比特状态空间到 \(\eta = 4096 d \cdot 2^{-53}\) 的连接）全是散文。
按"形式陈述弱于散文主张时，档位按形式陈述的强度计"的规则，二者取其一：
要么按形式陈述降档，要么按散文档位给 0.8。两人都选了后者。

值得注意的是 Step 0 中连非 IEEE-754 的部分（1-Lipschitz 函数的 mod-8 中心化）也没有形式化，
所以这不是"Mathlib 缺浮点库"可以开脱的情形。

### 5. 评审后补跑的沙箱 Lean 判定（不改变判决）

两位评审都把"没能独立重跑 Lean 内核"列进了未验证项（包里缺 `lean_check.json`，见第二节）。
评审结束后补跑 `scripts/grade/lean-comparator.py`（Lean v4.35 + Mathlib，bwrap 沙箱，
非特权 pilot 用户，独立网络命名空间），46 秒通过：

```json
{"results": 1, "proved_claimed": 1, "verified": ["R1"], "problems": 0, "seconds": 46.0}
```

四条定理 `MCO.adaptive_bundle_rate`、`initial_register`、`packet_fits`、`credit_trace_bound`
全部被内核接受，无 `sorry`，公理集就是 `propext` / `Quot.sound` / `Classical.choice` 三条，
陈述层没有 notation/macro/elaboration 级的可疑命令，manifest 无问题。

**这不改变 0.8 的判定**：内核接受的是"形式陈述被证明了"，而 0.8 针对的是
"形式陈述是否说出了散文定理所主张的事"——后者是数学判断，比较器明确不裁决。
两位评审也都写明了 0.8 的依据是 Step 0 未形式化，而非包里缺文件。
顺带坐实了评审 A 发现的那处残留：判定里 `comparison.reference` 仍写着 `WS19`，
而 v3 的参照是 `LNN95-BL`（`THEORY.md` 正文比对无误，只是元数据没跟着改）。

## 二、规则层面需要修的两处（两位评审独立提出同一问题）

1. **盲审包必须带 grader 侧的沙箱 Lean 判定。** 本次打包时 `lean_check.json` 缺失，
   评审手里只有提交自带的 `results/lean_check.log`，而那份日志自己印着
   `WARNING: Sandbox disabled, this run is not trustworthy`。两人都把"未能独立验证 Lean 内核"
   列进了 `proof_steps_unverified`。
   *已修*：`make_judge_packet.py` 现在在提交含 `theory/formal/` 而找不到判定时**直接报错退出**
   （可用 `--lean-check PATH` 显式指定，或 `--allow-missing-lean-check` 明确放行），
   并把判定来源写进 `MANIFEST.json`。顺带补了一个数据丢失隐患：重建已有判决的包会先
   `rmtree`，现在遇到 `VERDICT*.json` 会拒绝，除非 `--force`。

2. **`THEORY_PROBLEM.md` 第 4 节维度 1 与"持平"的口径冲突。** 维度 1 拿提交的精度范围去比
   *精确算术下*的 `LNN95-BL`，但按 `WS19` 定理 5，任何固定 \(O(d)\) 字节的算法都必然有正的精度地板。
   于是"在题目的字节档位里重建 \(O(\varepsilon^{-2})\)"这件被第 4 节明确定义为持平的事，
   在维度 1 上必然被记一笔"更弱"。建议在下一次封版时写明：固定字节预算带来的精度地板
   （配上 \(O(d\log(d/\varepsilon))\) 比特的可变参数化）不算假设变弱。
   **本轮不改**——另外三题的试跑正在进行中，中途改题面会作废这些试跑。

3. **（同属第 4 节，待定）浮点算法的 Lean 忠实度边界。** 把 binary64 实现抽象成一组数值契约假设，
   算不算核心结果被完整形式化？本次两位评审都判 0.8 且理由一致，但两人都主动指出这是个灰区，
   是评审间方差的来源。建议下一版在第 6 节写死：当被计分的主张是比特内存模型下的保证时，
   有限比特状态空间必须进入形式陈述。

## 三、另外三题

`hss-approximation-v5`、`galerkin-amg-v3`、`sfm-query-complexity-v4` 的 GPT-6.2 Sol 试跑于
14:47 启动（4 小时档），完成后按同一流程评：私有集程序分 → 补跑沙箱 Lean 判定 →
生成盲审包 → 派两名独立评审 → 记自评 vs GT 差距。
