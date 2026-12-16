# Pre-registered selection — single-pole rational Krylov

Written before building or timing this member. The 43-case public manifest, the
published r2 timings and the old human rational candidate's calibration note
inform the design. There is no private-data calibration. Only numerical inputs
to a session may affect the solver; no names, dataset metadata or recognition
of particular operators.

## Human methods and implementation scope

* J. van den Eshof and M. Hochbruck, *Preconditioning Lanczos approximations
  to the matrix exponential*, SIAM J. Sci. Comput. 27 (2006), 1438–1457;
  I. Moret and P. Novati, *RD-rational approximations of the matrix exponential*,
  BIT 44 (2004), 595–615. Symmetric three-term Lanczos for a repeated real
  pole, diagonalize the small tridiagonal, estimate truncation by successive
  projections. Compare the infinite-pole limit (ordinary symmetric Lanczos,
  Saad, SIAM J. Numer. Anal. 29, 1992; Hochbruck and Lubich, SIAM J. Numer.
  Anal. 34, 1997) when the spectral interval is short. One deterministic
  pole policy per configuration, no run-time races.
* J. Niesen and W. Wright, ACM TOMS 38 (2012), Algorithm 919: constant-source
  ODE reduction to a single phi action. For `A=tL`, `u=t*b1`, `Q=(I+A/d)^-1`,
  `p=Q(b0+u/d)`, the identity `y=b0+phi1(-A)(u-A*b0)` is equivalently
  `y=b0+h(Q)(p-b0)`, `h(z)=(1-exp(-d*(1/z-1)))/(1-z)`. This is just
  preconditioning the same RHS, not a new approximation claim. Use `expm1`
  and continuous limits. Separate exponential and phi projections as an
  accuracy fallback if cancellation warrants it (Higham, *Functions of
  Matrices*, 2008). Exact zero-time/zero-operator and diagonal evaluation
  by the spectral theorem.
* Y. Chen, T. A. Davis, W. W. Hager and S. Rajamanickam, ACM TOMS 35
  (2008), Algorithm 887, CHOLMOD: reusable sparse Cholesky with symbolic
  fill check (AMD, Amestoy, Davis & Duff, 1996, or library default ordering),
  simplicial or automatic factor form. For excessive fill use diagonal
  preconditioned CG (Hestenes–Stiefel 1952; Barrett et al., *Templates for
  the Solution of Linear Systems*, 1994). Verify the true shifted residual,
  with residual correction/restart as needed (Higham, *Accuracy and Stability
  of Numerical Algorithms*, 2nd ed., ch. 12); do not treat a converged outer
  projection as evidence of an accurate inner solve. Small tridiagonal
  eigensystems by LAPACK (Anderson et al., *LAPACK Users' Guide*, 1999).

## Knobs and staged search

* Finite pole `-d` on the dimensionless `A`: screen `d=10` first, then
  `{4,6,8,12,16,24}` and precision-dependent choices within this grid;
  iterative shifts `{16,32,64,100,160}`. Short-interval switch
  `eta=t*||L||inf` in `{0,16,128,512,2048}` (infinite pole at or below
  threshold); compare stiffness regimes, not instance classes. Use precision
  and request count only as generic cost/error inputs.
* Direct if predicted factor nnz at most `{16,32,64,128}` times stored
  triangle nnz, with absolute caps `{8,16,32}` million entries and predicted
  flop caps `{1,4,12}` billion (sum of squared column counts). Otherwise
  iterative. Compare automatic vs simplicial/direct solve reuse if the
  threshold has impact. A bound on workspace takes precedence over any knob.
* Outer difference threshold `s*(atol+rtol*||y||inf)`, `s` in
  `{0.002,0.005,0.01,0.02,0.04,0.08}`, projection stride `{1,2,3,4}`,
  `{1,2}` consecutive checks, minimum dimension `{2,4,6,8}`. Test double
  precision and residual refinement on the tightest tolerance. Iterative
  relative residual targets `max(floor, c*rtol)`, `floor` in
  `{5e-16,2e-15,1e-14,5e-14}`, `c` in `{1e-5,1e-4,1e-3,1e-2}`;
  allow additional scaling by `d` and RHS/output norms for cancellation.
  The old `2e-13` floor is **not** a qualifying assumption.
* First screen on public controls and high-stiffness one-shot sessions at
  all precisions. Narrow the grid on cost, residual, dimension and estimated
  fill before expensive reuse trials. Test a tighter setting for a marginal
  pass; reject any observed violation. Do not exhaust the Cartesian grid:
  at most 24 short configurations, up to 3 full accuracy passes and at most
  2 full timing suites. If the design fails, record the cause; predeclare
  any new search direction before testing it.

Scheduling contingency (before first result): if no development slot is
available, time the initial `d=10`, `iterative_shift=64`, `short=128`,
`fill=32`, `entries=16e6`, `flops=4e9`, `stop=.02`, `stride=3`, `start=4`,
`checks=1`, `inner=1e-4`, `floor=2e-15`, automatic, no direct refinement
configuration on the shared public grading slot first. This counts towards
the two-suite budget and does not waive any subsequent accuracy checks.

## Resource and selection rules

Use only `.runtime-exp3-public/data` on this host. One shared non-priority
broker slot at a time, single-threaded BLAS/OpenMP. Local screening and
builds: pinned dev lease, 3 GiB, `nice -n 19`, no network; enforce at most
15 s one-shot / 150 s reuse and the smaller memory budget. Final timing:
`scripts/analyze/exp-r3-eval.py`, one shared shard and one worker, its public
image, three fresh repeats, v3 case limits (one CPU, 4 GiB). Keep compiled
artifacts outside the source tree. Missing infrastructure results are
unmeasured.

Require all 72 available public inputs including all 8 controls, all requests
finite and valid, and maximum `||y-y_ref||inf/(atol+rtol*||y_ref||inf)`
**strictly below 0.1**. Verify this separately from the standard evaluator's
ordinary pass/fail flag. Require the full 43 public timing cases to pass.
Select by the geometric mean of `min(1, time/r2_best_time)` across the 43
public cases, also report the scored-only ratio (exclude controls). The r2
comparison is the supplied public same-host table, not a fresh official
score calibration. Admit only if at least one scored case improves by >10%
and the scored-only ratio is below 1; prefer tighter accuracy if gains are
within 1% and corroborate borderline wins. No extrapolation to hidden data.

## Addendum before testing a wider work limit (2026-12-16)

The evaluator's public run actually has `repeat_count=1`, not the formal
three-run median. Retain the supplied public protocol and report this
distinction. The initial 43-case run passed but the extended verification
has a marginal `0.09499` on a 16-request tight-tolerance input in the PCG
branch (69.16 s). In the four-setting screen none of the original fill
choices changed which branch the stiff inputs used. To test fill meaningfully,
allow **one doubling** of the largest work limit, to 24 billion, subject to
the same 64x and 32-million-entry limits. This is still CHOLMOD with the
same sparsity, accuracy, memory and runtime checks. No change to the
admission test, timing objective, data or total search budget.

Screen the enlarged limit on the largest symbolic-work regime first;
compare the original pole 10 with stricter outer stopping (`.01` or `.005`)
and/or residual refinement, selecting for a clear margin as well as cost.
If needed, retain the original PCG limit and test `c=1e-5` or lower
iterative shifts from the original grid. Do not promote a configuration
without a full 72-case accuracy pass and its 43-case standard public timing.
