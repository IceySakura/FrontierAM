# B3：两步延拓子光顺 + 截断 + 主元约束

`./run.sh input.npz output.npz`，单线程，只需 Python 3、NumPy、SciPy。
NPZ 是给评测器的层级；stdout 的一行 JSON 是构造记录，不参与评测。

与 [B2](../B2/README.md) 的唯一差别在延拓子：B2 是 `BFV16` Algorithm 2 的一步式换参数，
B3 换的是算子本身。聚合、Galerkin、V 循环、工作量计数三者完全相同。

- [算法与证明](theory/THEORY.md)
- [代码对照](theory/COUPLING.md)
- [逐例日志](../runs/B3.json)
