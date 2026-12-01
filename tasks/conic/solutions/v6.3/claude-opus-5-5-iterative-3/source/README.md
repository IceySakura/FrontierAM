# Conic QP interior-point solver (zero / nonnegative / SOC / PSD / exponential cones)

## Running

```sh
./build.sh                       # optional but recommended (compiles libldl.so, warms the bytecode cache)
./run.sh --input IN.npz --output OUT.npz
```

`run.sh` sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`), points `PYTHONPYCACHEPREFIX` at the
bytecode cache built by `build.sh`, and `exec`s `python3 main.py`. All temporary data stay in memory;
the result is written to `OUT.npz.tmp.npz` and atomically renamed.

## Dependencies (preinstalled in the image, pinned versions)

* Python 3.12.14, NumPy 2.3.5 (SciPy is deliberately **not** imported: its import alone costs ~0.5 s).
* gcc 12.2.0 for `ldl.c` → `libldl.so` (loaded with `ctypes`). A prebuilt `libldl.so` is shipped as a fallback;
  `build.sh` never fails.

Files: `solver.py` (algorithm), `ldl.c` (ordering + sparse LDLᵀ), `main.py` (entry), `warmup.py`
(build-time bytecode warm-up on tiny generated problems), `build.sh`, `run.sh`.

## Method

Homogeneous self-dual embedding (HSDE) primal-dual interior-point method for
`min ½xᵀPx + qᵀx  s.t. Ax + s = b, s ∈ K`, following **Clarabel**
(P. Goulart, Y. Chen, *Clarabel: An interior-point solver for conic programs with quadratic objectives*, 2024):

* Mehrotra predictor–corrector, σ = (1−α_aff)³, step fraction 0.99; Δτ recovered from two KKT solves
  (constant system `[−q; b]` + step system) using the stable denominator
  `−(κ/τ + Δz₂ᵀHΔz₂ + (Δx₂−ξ)ᵀP(Δx₂−ξ))`.
* Symmetric cones use Nesterov–Todd scaling: nonnegative (diagonal), second-order cone
  (vectorised over all cones), PSD (Cholesky + SVD construction of R with W = RRᵀ).
* Exponential cone: closed-form dual barrier, primal gradient via the Wright-omega function, and the
  Dahl–Andersen / Tunçel primal–dual scaling `H = ssᵀ/⟨s,z⟩ + δsδsᵀ/⟨δs,δz⟩ + t·aaᵀ` (rank-1 completion
  orthogonal to z and z̃), with fallback to dual scaling μ∇²f*(z) near the central path; third-order
  (Mehrotra-type) correction `−½∇³f*(z)[Δz_a, ∇²f*(z)⁻¹Δs_a]` (directional derivative by central differences);
  backtracking line search for cone membership
  (A. Dahl, E. Andersen, *A primal-dual interior-point algorithm for nonsymmetric exponential-cone optimization*,
  Math. Prog. 2022).
* Initialisation as in Clarabel (regularised least-squares KKT solve + shift into the cone interior for
  symmetric problems; central-ray "unit" initialisation when exponential cones are present).
* Ruiz equilibration (block-constant scaling on SOC/PSD/exp blocks) and cost scaling.

### Linear algebra

* Quasi-definite KKT matrix `[[P+εI, Aᵀ], [A, −(H+εI)]]`, static regularisation ε = 1e-8, sign-aware dynamic
  regularisation (Clarabel/QDLDL defaults 1e-13 / 2e-7), iterative refinement against the unregularised
  matrix with a μ-adaptive tolerance. If the factorisation still needs dynamic regularisation (wrong-sign
  pivots from cancellation, typical for free variables / degenerate LPs near the optimum), it is redone once
  with ε = 1e-6; refinement compensates the larger shift. This fixed stalls at gap ≈1e-7 on random sparse LPs
  (verified gaps ≈1e-10 afterwards); a further level (1e-4) hurt small-block SDPs, so it is capped at 1e-6.
* Up-looking sparse LDLᵀ (QDLDL algorithm) written in C; fill-reducing ordering by approximate minimum
  degree (port of the CSparse AMD algorithm, Amestoy–Davis–Duff) for large systems and an explicit-graph
  minimum degree for small/medium ones. (A supernodal variant is implemented but disabled: it was not faster
  in our measurements.)
* **Every** second-order cone uses the sparse rank-2 expansion `W² = η²(D + uuᵀ − vvᵀ)` with two auxiliary
  variables (ECOS-style). The parametrisation `d₁ = ½/(2w₀²−1)` keeps the expanded matrix quasi-definite
  (vᵀD⁻¹v < 1) so the static-pivot LDLᵀ cannot hit wrong-sign pivots. Dense 3×3/4×4 blocks
  η²(2wwᵀ−J) lose all accuracy near the cone boundary (cancellation) and caused stalls; the expansion
  fixed our SOC test failures (public-set SOC category went from 6 to 12 of 19 solved).
* For problems without exponential cones, Δs is taken from the linear equation
  AΔx + Δs − bΔτ = −ηr_z (exact primal-residual reduction); with exponential cones the cone relation
  Δs = −d_s − HΔz is used (measured to converge in fewer iterations there).
* PSD blocks touching fewer variables than their svec dimension are eliminated analytically
  (SDPT3-style Schur complement `GᵀH⁻¹G`, H⁻¹X = W⁻¹XW⁻¹), with the exact identity H⁻¹d_s = z + T⁻¹(λ⁻¹∘…)
  to avoid amplifying the scaling error, plus outer iterative refinement on the unreduced system.
  For sparse constraint matrices (e.g. Lovász-theta / max-cut structure) H⁻¹G is assembled from rank-2
  terms W⁻¹(eᵢeⱼᵀ+eⱼeᵢᵀ)W⁻¹ in O(nnz·nv) instead of O(n·d³) (theta, d=80: 5.7 s → 1.9 s). Eliminating even
  tiny blocks is kept because dense W⊗ₛW blocks in the KKT suffer the same cancellation as dense SOC blocks
  (found by random fuzzing).
* The Δτ denominator uses the stable form −(κ/τ + Δz₂ᵀHΔz₂ + (Δx₂−ξ)ᵀP(Δx₂−ξ)); the direct form
  −κ/τ + (q+2Pξ)ᵀΔx₂ + bᵀΔz₂ − ξᵀPξ is used deep in the infeasibility regime (κ > 100τ) and when it is
  ≫ the stable one (inconsistent equality systems, where the stable form misses the infeasibility
  direction and τ blows up). Both choices were tuned on fuzzed infeasible/feasible mixed-cone problems.
* Any numerical exception or non-finite step ends the iteration and the best iterate is reported.

### Termination

Exactly the task's checker formulas are evaluated on the unscaled data (∞-norm relative primal/dual
residuals, absolute-or-relative gap, normalised cone defects; certificate tests with the A/P scaling by
max |entry|). Cheap estimates from already-computed scaled products are used first; the exact
check (original data) confirms. Internal margin 0.5e-8. If the method stalls, the best iterate is returned.

## Experimental notes

* Python start-up: the stdlib in the image ships without `.pyc` files and the filesystem is read-only, so
  every run recompiled zipfile/json/ctypes/argparse. `build.sh` pre-compiles everything into
  `pycache/` (via `PYTHONPYCACHEPREFIX`): end-to-end time on tiny problems dropped from 0.37 s to 0.12 s.
* Local tests: 5 public samples, 6 interface examples, ~70 generated LP/QP/SOCP/SDP/exp/infeasible/unbounded
  problems up to ~1M variables (all verified by the public checker), plus random mixed-cone fuzzing.
* Public-set feedback (score, reference = 50): 51.5 (first version) → 49.2 with SOC 16/19 solved after the
  SOC expansion fix (2.3× the reference's SOC count), measured on a loaded host (time ratios ~2× the idle run).
