# Budgeted black-box submodular minimization

`./run.sh` starts the standalone solver. It requires Python 3 and NumPy,
and needs no build, network, writable working directory, or access to
`/workspace/tools`. The launcher limits numerical libraries to one thread.

## Oracle protocol

The solver reads a JSON-lines `init`, submits packed little-endian
`eval_bits` batches, and emits one `result` with a sorted index list.
`oracle.py` charges only actually submitted subsets, deduplicates queries,
and does not send a batch exceeding the remaining budget. It uses the
given normalization at the two endpoints and retains the best witnessed
value throughout. It checks the time before sending each batch.

## Search

`solver.py` uses complementary queries and a small number of second
differences to decide how to spend the budget. This decision uses function
values, not instance names or family metadata.

- For quadratic-like responses, the solver uses endpoint and contextual
  marginals to group variables. It reads the induced pairwise objective on
  those groups and solves the small cut model, then refines a smaller set of
  uncertain coordinates. Every proposed set is evaluated by the original
  oracle, even when the pairwise model is only an approximation.
- Otherwise it searches sparse thresholds of several normalized marginal
  profiles, tries bundles of variables, and refines the best sets found.
  For symmetric higher-order responses with the larger budget, it also
  runs greedy-chain minimum-norm searches on the two intervals of subsets
  and supersets of an incumbent. The two searches share a cache and compare
  their candidates in the original objective.

The interval search is motivated by submodularity: if `S` is better than
`P`, at least one of `P ∩ S` and `P ∪ S` is better than `P`. The program
uses this to look for moves involving a whole group, not as a claim that a
fixed-budget local search has found a global optimum.

## Verification

In the development container:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/lean_check.py
```

The independent constructive theorem, its Lean project, and the
corresponding budget-aware executable are under [`theory/`](theory/).
