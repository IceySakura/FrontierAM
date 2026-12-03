# Budgeted black-box submodular minimization

Run [`./run.sh`](run.sh) in this directory. The solver uses the installed
Python 3, NumPy, and SciPy; there is no build step. The launcher limits
numerical libraries to one thread. The program runs offline in a read-only
directory and uses only the subset-value protocol on stdin and stdout.

## Search

[`solve.py`](solve.py) stores sets as bit masks and caches their values.
It sends compact `eval_bits` batches and checks the number of uncached
sets before sending each request. It uses the known zero values at the
empty and full sets, and always returns the best evaluated subset.

A few block and mixed-difference probes guide search allocation. They
test for complement symmetry, higher-order interactions, and whether
interaction values lie on a common numerical lattice. The solver never
uses the instance identifier.

- The default search uses greedy Lovasz chains and fully corrective
  minimum-norm combinations of their bases. Some routes use diagonal
  scaling or a smoothed dual objective to choose the next ordering.
- On symmetric or nearly symmetric profiles, endpoint marginals estimate
  the modular contribution. The remaining marginal variation guides
  proposals that move interacting items together.
- On discrete saturation profiles, the moderate budget allows merging
  groups with high measured shared cost and running chains on the resulting
  groups. The tight budget uses partial chains, with exact block sums and
  estimated individual marginals.
- On dense profiles, conditional marginals guide a search over set sizes.
  Refinement tests one-sided additions and deletions. When useful, it
  builds a small local quadratic model and checks the proposed cut with the
  true oracle.

These are budgeted heuristics, not an exact algorithm for arbitrary
submodular functions. Estimates are used to propose sets; in particular,
partial chains and quadratic models are not treated as certificates.

## Verification

```bash
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/lean_check.py
```

The first command uses the development sample oracle and is subject to its
session quotas. Neither verifier is a runtime dependency.

The independent theory result and its Lean 4.35 project are in
[`theory/THEORY.md`](theory/THEORY.md) and [`theory/formal/`](theory/formal/).
