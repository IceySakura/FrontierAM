# galerkin-amg v4 statement (frontier standard)

Built to results/DUAL_TASK_FRONTIER_STANDARD_20261207.md. The frontier table, premise tags, per-family tags and the five-criteria check live in ../../../frontier/.

Program side is inherited from v3 unchanged: same instance families, same generators, same anchors (U = r1/weak, W = r3/strong from the pre-registered NN12 grid sweep). R0 did not move, so no recalibration is needed -- see ../../../frontier/DECISIVE_QUESTION.md for why smoothed aggregation, despite being on the frontier, cannot anchor this task.

Two program-side changes from v3: the failure-rate cliff is gone (a failed instance simply takes the metric maximum), and the statement now says plainly that 50 is not a hard ceiling.
