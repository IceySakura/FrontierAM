# FrontierAM

**One Algorithm, Two Objectives: The FrontierAM Benchmark for LLM Agents in Applied Mathematics**

FrontierAM evaluates algorithm design on 20 applied mathematics tasks. Ten measure empirical performance. Ten also ask whether the proof covers the algorithm that actually runs.

## [Try LCIS](examples/lcis/)

[Problem](examples/lcis/PROBLEM.md) · [Algorithms and proofs](examples/lcis/README.md) · [Results](examples/lcis/results.csv)

Two correct programs can agree on every answer while only one follows the submitted algorithm. Run the example with Python 3.10+ and g++ on Linux.

    python3 examples/lcis/check.py

[最长公共严格递增子序列](examples/lcis/)提供完整题面、两种实现及证明、公开测试和十二个模型的分项成绩。也可以用同一组测试检查自己的程序。

## Paper

[论文主页](https://iceysakura.github.io/FrontierAM/) · [中文论文](paper/FrontierAM-CN-v09-draft.pdf) · [English paper](paper/FrontierAM-ACL.pdf) · [论文图表](https://iceysakura.github.io/FrontierAM/figures.html)

本仓库发布论文及文中报告的结果。完整题库、逐题评分细则和实验记录由研究团队内部维护。
