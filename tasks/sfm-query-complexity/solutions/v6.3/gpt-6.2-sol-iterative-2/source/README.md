# Budgeted black-box SFM

Run `./run.sh`. The solver needs Python 3 with NumPy. It requires no build,
network access, writable submission directory, or external oracle client.

The solver reads the JSON-lines initialization, issues `eval_bits` batches,
and returns one `result`. It uses only `n`, the budget, the time limit, and
the returned function values. The instance identifier is unused. Its cache
deduplicates subsets before charging them against a single query counter.
The known endpoint values are seeded without querying them. Every incumbent
is either a queried subset or the normalized empty set.

## Search

- Small probes test complement additivity and background independence of
  mixed differences. In the quadratic route, endpoint scales suggest a
  partition, contextual marginals split its groups, and measured costs of
  group unions define a small quadratic problem. The solver then searches at
  vertex level. In the complement-additive but nonquadratic route, it uses
  diverse contextual sweeps instead.
- For general responses it uses density probes and complementary interior
  marginals to propose thresholds and greedy chains. When the sampled
  endpoints suggest rapid saturation, it also uses residual marginal
  measurements to propose collective moves.
- Weighted minimum-norm projections over cached greedy bases, unions and
  intersections of good sets, and restricted neighborhood searches refine
  the best subset. Models are used only for proposals, not as replacements
  for oracle values. The solver is a heuristic under the given budgets.

Optional `SFM_DEBUG=1` logs progress to stderr only.

## Checks

From the development workspace:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/lean_check.py
python3 /workspace/submission/theory/verify_reduction.py
```

The theory result is independent of the solver. See [THEORY.md](theory/THEORY.md)
for the randomized exact-SFM lower bound and the Lean project in
[`theory/formal/`](theory/formal/).
