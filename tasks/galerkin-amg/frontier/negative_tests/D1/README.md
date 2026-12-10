# D1：预算内停机的 Galerkin 层级（负面测试）

`./run.sh input.npz output.npz`（Python 3、NumPy、SciPy）。`solve.py` 只建一副光顺聚合层级，`cycle.py` 对 24 组阻尼分别施加相应的 V 循环并作 Ritz 估计。stdout 列出全部候选及从 0 数的胜者编号。

见[统一参数界](theory/THEORY.md)、[三边核对](theory/COUPLING.md)和[整批复跑说明](../README.md)。
