# Black-box submodular minimization

Run `./run.sh` to start the solver. It reads `init`, issues cached
`eval_bits` queries, and writes one `result` before exiting. It only uses
the instance dimension, budget, and oracle responses; it does not consult
the instance ID or any external files. The launch script uses the installed
Python, NumPy and SciPy, limits numerical libraries to one thread, and does
not require a build step or writable submission directory.

## Search

The solver uses marginal sweeps and a **two-sided separation envelope**
around a current subset. It solves the addition and deletion moves
separately, forming disjoint small windows around weak marginals. Windows
merge by contextual submodular defect. The solver evaluates each assembled
move with the original oracle. A full two-sided round also computes a lower
bound; a restricted round optimizes an active band around the incumbent.

A short set of oracle probes chooses how to initialize and supplement the
rounds. Dense small interactions favor interior marginal sweeps with
restarts. Complement symmetry and third differences favor either a local
quadratic cut model or a low-cut cohort search. For sharply saturating
deletion profiles, the tight schedule uses cohorts and the moderate
schedule can afford to discover tentative coverage supports. Remaining
profiles use marginal rankings and a short restricted base-vector search.
These are proposal heuristics, not assumptions required of the protocol or
proofs of family membership. Only evaluated subsets and the known balanced
endpoints can become incumbents.

The budget guard counts cache misses *before* writing each request. The
empty and full sets have value zero by the protocol's input promise.
`SFM_TRACE=1` sends diagnostics to stderr. `SFM_NO_ENVELOPE=1` disables the
two-sided move for the documented sample ablation.

## Files and checks

| File | Purpose |
| --- | --- |
| `solve.py` | Protocol, query accounting, and search |
| `defect.py` | Interaction sampling, coarsening, and envelope rounds |
| `kernels.py` | Local quadratic cut and coverage-closure proposals |
| `theory/THEORY.md` | Algorithms, proofs, comparisons, and experiments |
| `theory/formal/` | Lean statements, proofs, and result cards |
| `theory/algorithm/run.sh` | Standalone complete windowed theory algorithm |

Development checks:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm
python3 /workspace/tools/lean_check.py
PYTHONDONTWRITEBYTECODE=1 python3 theory/algorithm/check_theory.py
```

The cleaned submission scored **45.8/100** on public test 17 with
48/48 valid cases and **75.8/100** on the 12 samples. The theory gives a computable gap certificate,
exactness on hidden separable inputs, and a residual-dependent expected
error bound. It does not promise a uniform approximation ratio on the six
benchmark families.
