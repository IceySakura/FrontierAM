# Weak Human Reference (v6 wire port of `r1/weak`)

**Method (`Weak-RandLocal`)**: Evaluates $\emptyset$ and $V$, performs $1n$ random multi-density subset probes ($p \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$), and then runs greedy 1-opt single-element flip coordinate descent with random restarts until reaching `t_max`.

The only solver changes from `r1/weak` are reading `t_max` and submitting once via `done`. It spends the full cap and thus has per-case error 1 even if it happens to find an exact minimizer.
