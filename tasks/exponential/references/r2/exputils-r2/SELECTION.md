# Parameter Selection Protocol — `exputils-r2`

Written prior to any tuning run of `exputils-r2`.

## Unchanged algorithm
Upstream `ExponentialUtilities.jl` 1.37.1 (`phiv_timestep!` adaptive Krylov/Lanczos time-stepping of Niesen & Wright 2009/2012 with `ishermitian = true`) and the vendored Julia 1.11.7 runtime + sysimage are completely unmodified.

## Documented knobs to tune
All knobs are documented keyword arguments of `ExponentialUtilities.phiv_timestep!`:
1. **Tolerance multiplier (`tol = multiplier * rtol`)**, per precision level (`p4`, `p7`, `p10`):
   - Candidate grid: `{1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}`.
2. **Krylov dimension `m`**, parameterized by stiffness $\eta = t \|L\|_\infty$ and precision level:
   - Low stiffness ($\eta \le 20$): $m \in \{10, 15, 20, 30, 60\}$
   - Mid stiffness ($20 < \eta \le 1500$): $m \in \{20, 30, 45, 60, 90\}$
   - High stiffness ($\eta > 1500$): $m \in \{60, 100, 150, 200, 256\}$
3. **Operator-norm scale (`opnorm`)**:
   - `opnorm = operator_norm` (`opnorm(A, Inf)`, baseline) vs `opnorm = nothing` (upstream default: matrix-free Hessenberg norm).
4. **Higham/Sidje correction term (`correct`)**:
   - `correct = false` (baseline) vs `correct = true` (documented keyword).

## Public data used
- Screening on representative public cases across all stiffness buckets and precisions, followed by full verification on all 72 truth-qualified public cases in `data/` (43 manifest cases + 29 additional public cases + all 8 control cases).

## Qualification and selection objective
- **Qualification (strict, 10x margin):** Zero accuracy failures on all 72 public cases, all 8 control cases pass, and maximum scaled error across all completed requests is $\le 0.1$.
- **Selection objective:** Among qualifying configurations, minimize runtime inside the pinned task Docker container, interleaved with the frozen `panel/exputils` control in the same period.
