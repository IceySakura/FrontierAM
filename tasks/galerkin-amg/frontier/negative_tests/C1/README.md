# C1：三种构造择优，只证 RS

`./run.sh input.npz output.npz`（Python 3、NumPy、SciPy）。`solve.py` 建三支，`cycle.py` 执行短 Ritz 比较所用的 V 循环并写出赢家。stdout 保留全部三个估计及胜者；文件中只交付一个层级。

见[分支定理](theory/THEORY.md)、[三边核对](theory/COUPLING.md)和[整批复跑说明](../README.md)。
