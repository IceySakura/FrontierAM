# 本版本（exponential v3.1）：实验与理论

本文件先于 `V2.md` 阅读；关于开发预算，它优先于 `V2.md` 的资源表。

- **两部分**：实验部分与 v3 完全相同（`V2.md`、`PILOT.md`、`INSTRUCTION.md`、`API.md`），交付在 `/workspace/submission`，计分规则不变。理论部分见 `/workspace/task/THEORY_PROBLEM.md`，交付在 `/workspace/submission/theory/`。两部分各自按 0–100 计分（参照为 50），分别报告。
- **时间与资源**：提示中给出的时限是两部分合计的开发时间；先做哪部分、怎么分配由你决定。`V2.md` 资源表中“开发：一次 2 小时墙钟，1CPU、4GiB”一行，在本版本改为提示中的时限、1 个逻辑 CPU、8 GiB 内存（含 Lean）。程序的评测资源与 v3 相同。
- **联网**：开发期间可以通过代理访问公共互联网查阅文献（已设置 `HTTPS_PROXY`）；GitHub 及其镜像、包索引、大模型服务和内网被拒绝，全部请求都有记录。评测离线进行，只用已安装的软件。
- **迭代测试**：测试只评测程序部分；理论部分用 `python3 /workspace/tools/lean_check.py` 在本地检查形式化，结论强弱的最终判定在评测后由评审按 `THEORY_PROBLEM.md` 第 7 节进行。
