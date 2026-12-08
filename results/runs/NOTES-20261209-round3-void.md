# 第三轮作废，以及它暴露的缺陷（2026-12-09）

## 结论

**第三轮的理论半边作废**：三题跑的都是**旧题面**。证据是三份自评用的全是旧 schema
（`nearest_frontier_member`、`lb_bonus`、`lean_factor`、`my_premise_tags`），
没有一份写了偏离账——新题面要求的两项必需内容（偏离声明、逐轴对照）无一出现。

**程序分仍然有效**（实例、锚点、评测器都没动）：

| 题 | 第二轮 | **第三轮** |
| --- | ---: | ---: |
| galerkin-amg v4 | 87.37 | 85.44 |
| hss-approximation v6 | 67.21 | **69.02** |
| sfm-query-complexity v5 | 75.69 | 75.42 |

## 缺陷：封装包与题面脱节

送给模型的是 `.runtime-ops/<task>/public.tar`，**不是工作树**。
我改了 `workspace/task/THEORY_PROBLEM.md`、用站点构建器重生成了 `statement.md`、
preflight 全绿——但**从来没有重新封装**。

时间戳一目了然：封装包 `12-08 01:54`，题面 `12-08 17:28`。整轮跑的是十五个半小时前的文本。

`preflight_version.py` 当时只检查「封装包存在」。这与今天早些时候
「statement.md 与源文件不一致」是同一类错，而我那次加的检查**只覆盖了源文件 → statement.md，
没覆盖 statement.md → 封装包**。链条上补了一环，漏了下一环。

## 已修

`preflight_version.py` 新增 **sealed package matches the statement sources**：
逐字节比对封装包里的 `DUAL.md`、`problem.md`、`THEORY_PROBLEM.md` 与工作树版本，
不一致就报 FAIL 并提示「模型拿到的是包，所以一轮会跑在旧文本上」。

加上之后它立刻在三题上报错 —— 这正是它该做的。重新封装后三题全绿，
新题面已确认进包（`偏离账` 在包内命中）。

## 这一类缺陷的共同形状

今天第四次了，全是同一个形状：**失败伪装成正常**。

| | 表现 | 真因 |
| --- | --- | --- |
| 首轮 AMG 判 0 分 | 判词说证据缺失 | 包里没装运行记录 |
| 三次起跑「两秒完成」 | status unmeasured | `.venv-harbor` 缺 5 个包 |
| 任务入队无人取 | 看起来像还在跑 | 没有 grade worker |
| **第三轮跑旧题面** | **一切正常，分数照出** | **封装包没重做** |

前三个都已加了会直接说话的检查，这是第四个。
**共同教训：凡是「中间产物」与「真正被消费的东西」分离的地方，都要有一条一致性检查。**
