# 未重调的成员（沿用 r1）

据独立 agent 的最终报告（2026-11-30）整理；KIOPS 的原始扫描在 `tuning/work_tmp/sweep_kiops.py`、`sweep_kiops2.py` 与 `kiops_sweep1.json`、`kiops_sweep2.json`。

- **KIOPS**（Gaudreault, Rainwater & Tokman 2018，Octave）：曾写选择规则（17:26，`kiops-r2/SELECTION.md`，目录随后被 agent 删除，规则内容见上述扫描脚本）并扫描两个文档参数。容差倍数 0.001 → 0.01 在每会话 16 个右端项的用例上违反 10 倍余量（误差为容差的 0.172–0.267 倍）；最小 Krylov 维数 `mmin` 10 → 5 反而更慢（几何平均 1.109 倍，自适应维数调整次数增加）。没有合格且更快的配置，沿用 r1。
- **expmv**（Al-Mohy & Higham 2011，Octave）：r1 标定已表明 half 精度在 p4 不合格（1.48）、single 在 p7 不合格（1.19），`shift = true`、`bal = false`、`full_term = false` 已是最优，无需重调。
- **SciPy `expm_multiply`**：除已提供的 `traceA` 与默认 `balance = False` 外，没有影响速度的文档参数。
