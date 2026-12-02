# HSS approximation submission

## Run

The evaluator starts one process per matrix and sends the JSON-line `init`
message on stdin:

```bash
./run.sh
```

`run.sh` executes the self-contained Python entry point `solve.py`.  The only
numeric dependency is NumPy; SciPy is not required.

## Algorithm

The solver first probes whether `A` is symmetric or nearly symmetric.  It then
spends the available column budget on a reused forward sketch and, unless the
symmetry probe succeeds, a reused transpose sketch.

The main reconstruction is the Levitt--Martinsson bottom-up sketch-reuse
algorithm.  At every node, an orthonormal nullspace of the node's test block
performs block nullification, and the dominant left singular vectors of the
nullified row/column sample provide the rank-`k` nested bases.  The block
discrepancy uses complementary row and column projections of the reused
sketches, and the current matrix sketch is propagated to its parent.

The solver also constructs, from exactly the same oracle data, an auxiliary
HSS representation with rank `2k` and leaf size `4k`.  It applies that
surrogate and the direct recovery to the observed sketches in near-linear
time.  If the auxiliary forward/transpose residual is at most `0.15`, or is
between `0.15` and `0.30` while comparable to the direct recovery residual,
the two dense surrogates are blended with a weight selected from their
residual ratio and compressed back to the required rank-`k`, leaf-size-`2k`
tree using exact truncated SVDs.
The blend retains most of the auxiliary surrogate when it is much more
consistent with the oracle sketch, and keeps half of the direct recovery when
the two fits are comparable.  For symmetric or nearly symmetric matrices the
auxiliary surrogate is used directly when it passes the residual gate.
Otherwise the direct rank-`k` recovery is returned.

The complete query count is at most the supplied budget.  The blend path
holds at most three dense `N x N` arrays simultaneously (`96 MiB` total for
`N=2048` in float64), and the explicit compression is `O(N^2 k)`.  With the
specified matrix sizes this remains comfortably inside the 4 GiB and
30-second limits.

## Output

`solve.py` emits exactly one `result` message.  Its arrays use the required
shapes:

- `D0`: `(2k, 2k)`
- `U[ell-1]`, `V[ell-1]`: `(2^ell, 2k, k)`
- `D[ell-1]`: `(2^ell, 2k, 2k)`

All arrays are C-order little-endian float64, base64 encoded.

## Files

- `run.sh`: executable process entry point
- `solve.py`: oracle client and HSS algorithms
- `README.md`: this file
- `theory/`: separate theory deliverable; ignored by program evaluation

The implementation is deterministic for a fixed instance metadata tuple,
apart from the exact JSON value of `id`, which is not used as a random seed.
