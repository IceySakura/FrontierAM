# Offline conic solver

`./run.sh --input INPUT.npz --output OUTPUT.npz` solves

```
min  0.5 x'Px + q'x + c0      s.t.   A x + s = b,   s in K
```

where `K` is a product of zero, nonnegative, second-order, PSD and
exponential cones.  It returns `solved` (x, s, z), a `primal_infeasible`
Farkas certificate (z), a `dual_infeasible` recession certificate (x, s),
or `unresolved`.

## Dependencies

Only packages preinstalled in the evaluation image (no network, no build):

* Python 3.12.14
* NumPy 2.3.5
* SciPy 1.16.3 — `scipy.sparse`/`scipy.linalg`, and the bundled
  `_highspy._core` HiGHS 1.8.0 extension

`build.sh` is not needed: everything is pure Python shipped in this
directory.  `run.sh` uses `exec python3 -B solver.py "$@"`, sets the BLAS /
OpenMP thread counts to 1 and discards the (occasionally noisy) native
HiGHS log streams.  No state is kept between calls; all results are computed
from the input NPZ.

## Pipeline (`solver.py`)

Every candidate answer is checked with an independent reimplementation of
the published residuals, cone defects and objective gap at `tol=1e-8`
before being written; a verified result is emitted immediately.  Otherwise
`unresolved` is always written and the exit code is 0.

1. **`quickstart.py` — zero-scipy LP/QP fast path.**  Most instances have a
   1 s limit and importing `scipy` costs a large part of it.  For problems
   with only zero/nonnegative cones we read the raw CSC arrays from the NPZ
   and pass them directly to the HiGHS extension loaded from its shared
   object (registered under its canonical module name so later imports
   reuse it).  Sparse products and cone defects are computed with NumPy
   `add.at`/`reduceat`.  HiGHS 1.8's QP active-set duals are only ~1e-7
   accurate, so a dense active-set KKT refinement is applied.  On a verified
   solution the process exits in ~0.2-0.4 s including interpreter startup.
   The same low-startup path handles **SOC blocks of dimension 2** and **PSD
   blocks of order 1** exactly: a 2-dimensional second-order cone is the
   polyhedron `t-v >= 0, t+v >= 0`, and an order-1 PSD block is `s >= 0`.
   Two/one linear inequality rows replace each block and the dual is
   reconstructed as a conic combination of the corresponding dual
   generators, so stationarity, dual-cone membership and complementarity
   hold by LP duality.  Duplicate CSC positions are summed before the model
   is passed to HiGHS.

2. **`certs.py` — infeasibility certificates.**  For a primal certificate we
   write `z` as a conic combination of finitely many dual-cone generators
   (plus free multipliers on zero-cone rows) and solve a small LP
   `A'z = 0, b'z = -1, min ||z||_inf`.  Because each generator lies in
   `K*`, any LP solution satisfies `z in K*` exactly.  For a dual
   certificate we solve `P x = 0, q'x = -1, -A x in K, min ||x||_inf` with
   the same polyhedral cuts as step 4.  Both LPs return quickly (infeasible)
   on feasible instances.

3. **`fastlp.py` / `highs_solver.py` — exact LP/QP.**  Variables x are free;
   zero-cone rows are equalities, nonnegative rows are `A_i x <= b_i`; the
   QP Hessian is passed as lower-triangular CSC.  The dual is
   `z = -row_dual`.  `highs_solver.py` adds a sparse active-set KKT polish
   with iterative refinement (residuals ~1e-15), several HiGHS solver
   variants, and Farkas / recession certificate LPs.  All dense operations
   are size-guarded so large sparse LPs stay fast.

4. **Polyhedral outer approximation for nonlinear cones**
   (`highs_solver.py`, `cutplane.py`).  Every generator `g_k in K_k*` gives
   the valid inequality `g_k' (b - A x)_k >= 0`.  Solving a sequence of
   LP/QP relaxations with HiGHS and setting `z = G' lam` (lam >= 0 from LP
   duality) yields:

   * `z in K*` (conic combination of dual generators),
   * stationarity `Px + q + A'z = 0` by LP optimality,
   * complementarity `s'z = 0` because a generator with `lam > 0` is active,
   * `s = b - A x` exactly.

   Only the primal cone defect has to converge.  Separation oracles:
   SOC `(1, -v/||v||)`; PSD `svec(q q')` from negative eigenvectors;
   exponential `(-1, r-1, exp(-r))` (extreme rays of `K_exp*`), with bundles
   of nearby directions.  Initial generator sets (coordinate cuts, 2x2
   principal minors, an `r`-grid) keep the first relaxation bounded.
   `cutplane.py` uses a single warm-started `_Highs` object with
   incremental `addRows`; `highs_solver.py` uses a second, independently
   tuned variant.

5. **`cones.py`** implements log-homogeneous self-concordant barriers and
   their gradients/Hessians for all five cone families (nonnegative
   `-sum log s_i`, SOC `-log(t^2-||v||^2)`, PSD `-log det S`, exponential
   `-log(v log(w/v)-u)-log v-log w`), plus step-to-boundary, dual-view and
   checker-equivalent cone-defect oracles.  `ipm3.py` is an independent
   primal-dual interior-point fallback (exact Nesterov-Todd scaling for
   symmetric cones, Mehrotra affine predictor with a scalar second-order
   correction, equilibrated KKT solve with iterative refinement); it is
   given a short window before the polyhedral method and self-verifies every
   candidate.  `ipm.py`/`ipm2.py` are earlier experimental variants kept for
   reference.

References: S. Boyd & L. Vandenberghe, *Convex Optimization* (barrier and
cutting-plane methods, §6.5/§11); A. Domahidi et al., *ECOS*; P. Goulart et
al., *Clarabel*; Y. Nesterov & L. Tunçel (primal-dual scaling for general
cones); HiGHS (https://highs.dev).

## Timing and determinism

All solves are single-threaded.  The dispatcher caps total wall-clock time
(0.9 s for LP/QP, 1.8 s for nonlinear cones, more only for very large
instances) and checks it before any expensive operation.  Random generator
sets use fixed seeds; no result depends on instance names, call order or
cross-run state.

Local validation used `/workspace/samples/io/check_result.py` on the five
development inputs, the seven interface examples and 30 generated instances
covering all five cone families plus infeasible/unbounded cases.
