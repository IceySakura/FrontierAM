# 黑盒积分 v6：固定参照，只更换数据

弱参照为 `repo:tasks/blackbox-cubature/references/r1/mc`。强参照使用
`repo:tasks/blackbox-cubature/references/v4-r2/source` 的默认 `CONFIG`，不设置 `R4_CONFIG`。
两者都是原有 `run.sh`，本版不复制实现、不重选超参数。

强参照的[选择规则和记录](../v4-r2/SELECTION.md)基于 v4 的 24 个公开样例与 128 个留出反馈实例。
共比较 110 个文献方法配置，108 个符合资格。各维按截断对数相对误差均值最小选取，
同分优先考虑最长运行时间较短、实现更简单者。固定选择为
`2: gauss-tensor`、`3: bq-m52-p2`、`5: bq-anova-m32-p2`、`8: bq-port-mle-v2`。
这些是求积方法，不是上一版的测量值。本版不拿试跑池、计分池或模型结果选参照。

## 离线重建

在内部主机的仓库根目录运行：

```sh
PYTHONPATH=. FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONDONTWRITEBYTECODE=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
nice -n 19 .venv-ops/bin/python scripts/seal/prepare_cubature_v6.py --rebuild-samples --force
```

脚本使用一个评级槽和 v4 封签指定的本机镜像。若由 `scripts/ops/with_lease.py --kind dev --pin`
启动，则只使用已有开发槽。`--force` 允许替换本版运行封签；省略 `--rebuild-samples` 则仅重新打包。
数据后端为 `var/raw/experiment-variants/blackbox-cubature-v6/` 中的 `samples`、`feedback`、`scored`
三池（32 / 128 / 256）及原始封签与对应标签。`FRONTIERAM_CUBATURE_DATA=public` 指向反馈池，默认计分池。

仅在样例池上，宿主机用 v6 oracle 算解析真值，两个参照分别在镜像内用标准 JSON Lines 协议查询。
样例 `init.seed` 取公开编号后缀加一，参照与 `tools/local_eval.py` 一致；数据池原始种子不下发。
`workspace/samples/samples.json` 只给编号、维度、精确积分与两项实测误差。反馈与计分需分别重跑两参照，
不得从样例表或旧版标定移用数值。

单例 \(e=\operatorname{clip}(\log_{10}(|\hat I-I|/|I|),-15,0)\)，
\(G\) 为 \(\operatorname{clip}(e_{\rm strong}-e,-2,2)\) 的逐维均值再等权平均，\(G_0\) 为 MC 的增益。
满分 100，\(G\ge0\) 时 \(50+25G\)，否则 \(\max(0,50(G-G_0)/(-G_0))\)。
任一实例失败、超时或违反协议则整份提交为 0；基础设施失败不计分。

2026-12-16 本机 **32 个样例** 实测：MC 的 \(G=G_0=-1.16887453\)，按上式为 0/100；
强参照的 \(G=0\)，为 50/100。两者均通过 32/32，最长单例分别为 0.83 秒和 12.86 秒。
这是样例验证，不是反馈或正式计分标定。
