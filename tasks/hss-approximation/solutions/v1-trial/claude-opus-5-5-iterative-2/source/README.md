# HSS(L, k) approximation from matvec queries

Entry point: `run.sh` -> `solve.py` (JSON-lines protocol) -> `hss_solver.py` (algorithm). Pure Python 3 + NumPy,
no build step, single-threaded BLAS. All queries are issued up front in at most three messages.

## Algorithm

1. **Symmetry probe.** One Gaussian vector `x` goes through both `A` and `A^T` (2 queries). If `Ax == A^T x` to
   rounding, `A` is treated as symmetric and the rest of the budget is spent on forward products only, so one sketch
   of width `Q-1` serves both sides (`Z = Y`, `Psi = Omega`). Otherwise the budget is split evenly between
   `Y = A Omega` and `Z = A^T Psi`. (A "hybrid" design for nearly symmetric matrices — bases from the forward
   sketch only — is implemented but disabled: it helps near-symmetric kernels, but on double-layer-type operators
   with a symmetric-looking diagonal it can fail badly, and no cheap probe statistic separated the two reliably.)

2. **Candidate HSS estimates with an internal rank k' >= k.** For a schedule `(leaf rank, upper-level rank)`:
   * Levitt–Martinsson block nullification with sketch reuse across levels; every basis is the top singular
     subspace of a nullified sketch (SVD basis). For nearly symmetric `A` (asymmetry < 0.08) and narrow sketches,
     extra candidates pool the row and column sketches when computing bases.
   * Least-squares refit of every diagonal / coupling block of the telescoping factorization (bases fixed, gauge
     `U_i^T D_i V_i = 0`) against all sketch data `||Y - B Omega||^2 + ||Z - B^T Psi||^2`, by conjugate gradients.
   * If `k' > k`: the rank-`k'` estimate `B'` is formed explicitly and recompressed to `HSS(L, k)` by the greedy
     algorithm (Algorithm 1 of Amsel et al.), then the nested bases are **refined** by block-coordinate ascent of the
     captured energy `sum over sibling pairs ||U_I^T B'_IJ V_J||_F^2`: for each level, all transfer matrices are
     updated at once by generalized power steps `T <- polar(grad)`; the objective is jointly convex in one level's
     transfer matrices, so every step is monotone. Row and column sweeps alternate. Finally the optimal blocks of
     `B'` for the refined bases are taken. (On explicit matrices this refinement improves on the greedy algorithm
     itself, sometimes substantially, e.g. on coupled "trap" matrices.)

   Oversampling the internal rank makes the sketch-fit residual smaller, which reduces the noise in the fitted
   blocks and the contamination caused by sketch reuse; the final truncation to rank `k` is then done with
   (refined) explicit-access machinery on the estimate.

3. **Model selection by held-out columns.** `h` sketch columns per side (1 or 2; 3 for symmetric) are excluded
   from fitting; each candidate schedule is scored by `||Y_h - B Omega_h||^2 + ||Z_h - B^T Psi_h||^2`, an accurate
   estimate of `||A - B||_F^2` (the error matrix has high effective rank). The winning schedule is refit on all
   columns with more CG iterations and refinement sweeps. Wall-clock guards stop candidate evaluation at 12 s and
   refinement at 22 s.

Complexity: queries exactly `Q`; arithmetic `O(N^2 k)` per candidate (dense recompression), well within the
30 s limit for `N <= 2048` (typically 0.1–6 s).
