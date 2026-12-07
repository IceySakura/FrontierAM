# B2：BFV16，延拓阻尼 1.2

`./run.sh input.npz output.npz`（Python 3、NumPy、SciPy）。`solve.py` 只读矩阵和公开资源约束，输出一次 Richardson 光顺的正交聚合延拓和 V 循环元数据。stdout 另记每层谱上界、尺寸与循环阻尼。

见[证明](theory/THEORY.md)、[三边核对](theory/COUPLING.md)和[整批复跑说明](../README.md)。
