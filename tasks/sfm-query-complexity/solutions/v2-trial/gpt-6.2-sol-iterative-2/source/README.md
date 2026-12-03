# Black-box submodular minimization

`./run.sh` reads one JSON-lines instance and writes one result. Python 3,
NumPy and SciPy are the only runtime dependencies. It does not read instance
IDs or family labels, use the network, or write files.

## Search policy

* A small sample of conditional marginals tests complement symmetry and the
  additivity of quadratic marginals. For a symmetric interaction plus a
  modular term, opposite greedy chains recover the modular vector `a`.
  The reflection `2*a - g` of a measured greedy base `g` is then another
  base. This expands the candidate base set without another full chain.
* Other instances use either greedy-chain minimum-norm steps or conditional
  profiles. Profiles supply threshold scores for coordinated additions and
  removals. Their clusters supply a small set of block unions to optimize.
  On strongly saturating profiles a small linear program over the measured
  greedy bases provides additional threshold sets. For bases `g_j`, it
  minimizes `max_j g_j · x` on the unit box, sometimes with a small linear
  preference for the current incumbent. This is a proposal model, not the
  full Lovasz extension.
* The last stage reuses one-flip margins whose signs are still conclusive
  by diminishing returns. It tests uncertain flips, related unions and
  intersections, and small group changes as the budget permits.

The separate [theory algorithm](theory/THEORY.md) proves when optimizing
over learned block unions is exact. The experimental solver uses related
block proposals without assuming the theory's cohesion or separation promises.
All surrogate and dual calculations only propose subsets; an unverified
prediction is never returned as an incumbent.

## Query accounting

`oracle.py` caches values keyed by integer bitmask, includes the two known
zero endpoints, and checks the remaining budget before each batch of
`eval_bits` calls. It sends little-endian bytes with the declared packing
width. The result is the lowest-value queried set or a known zero endpoint.
The wall-clock guard stops opening batches near the deadline, and the entry
point sets BLAS to one thread.

Local protocol check:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
```
