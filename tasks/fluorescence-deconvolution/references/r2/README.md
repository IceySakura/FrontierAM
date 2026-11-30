# fluorescence-deconvolution 参照 r2：调过参的泊松 TV + ℓ1 反卷积（50 分锚点，2026-11-30 起）

按 `results/BASELINE_POLICY.md`（11-27 修订）：参照取本题数据与资源约束下能做到的最强人类实现。原 50 分参照 SHB10 是出题人维护的重球加速 RL（10 次迭代）；0 分参照 RL20 与每例 1.25 秒墙钟时限不变。

## 方法与出处

| 部分 | 人类出处 |
| --- | --- |
| 泊松似然 + 全变差正则 + 非负约束的反卷积模型 | Sawatzky 等的 EM-TV 一族；Figueiredo 与 Bioucas-Dias 2010（PIDAL） |
| ℓ1 稀疏正则（光子受限成像的稀疏重建） | Harmany、Marcia、Willett 2012（SPIRAL） |
| 原始–对偶求解（KL 共轭的近端算子闭式、TV 对偶投影） | Chambolle 与 Pock 2011 |
| 零边界线性卷积、灵敏度一致的前向与伴随算子 | 与出题人参照相同 |
| 正则强度按输入的噪声估计（拉普拉斯残差的中位绝对偏差）缩放 | 标准稳健估计 |

不用任何模型提交或其中的技术；编写者未接触模型提交。

## 文件

- `source/`：提交给评测器的 `solution.py`（只依赖 numpy，固定 50 次迭代，不读截止时刻）与简短 README；
- `SELECTION.md`：选择规则 v1–v5（各版在其方法运行前写定）；
- `CALIBRATION.md`：各版结果、选定配置、约束检查与私有集标定；
- `data/selection.jsonl`：全部公开例子上的运行记录。
