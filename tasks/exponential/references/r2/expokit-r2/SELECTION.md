# Parameter Selection Protocol — `expokit-r2`

Written prior to any tuning run of `expokit-r2`.

## Unchanged algorithm
Upstream Expokit (`vendor_expokit/expokit.f`, R. B. Sidje, *ACM TOMS* 24(1):130–156, 1998, `DSPHIV` symmetric Lanczos + `DGPADM` degree-6 irreducible Padé) is completely unmodified.

## Documented knobs to tune
1. **Build/library option** (documented in `vendor_expokit/README`):
   - Reference bundled `blas.f`/`lapack.f` (baseline) vs system OpenBLAS (`-lopenblas`) + LAPACK (`-llapack`) with `-O3 -march=x86-64-v3 -ffp-contract=fast -funroll-loops` (generic fallback `-O2 -march=x86-64`).
2. **Krylov subspace dimension `m`** (documented `DSPHIV` argument `m`, Sidje 1998 Sec. 4), parameterized smoothly/piecewise by dimensionless stiffness $\eta = t \|L\|_\infty$ (already computed by the adapter as `t * anorm`) and precision level (`p4`, `p7`, `p10`):
   - Low stiffness ($\eta \le 1$): candidate $m \in \{6, 8, 10, 12, 16, 20, 30\}$
   - Moderate stiffness ($1 < \eta \le 20$): candidate $m \in \{12, 16, 20, 25, 30, 40\}$
   - Mid stiffness ($20 < \eta \le 1500$): candidate $m \in \{25, 35, 45, 60, 80\}$
   - High stiffness ($\eta > 1500$): candidate $m \in \{45, 60, 80, 100, 120, 150, 200\}$
3. **Tolerance multiplier** (`tol = multiplier * rtol`, documented `DSPHIV` argument `tol`), allowed to vary by precision level (`p4`, `p7`, `p10`):
   - Candidate grid: `{10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003}`.

## Public data used
- All 72 truth-qualified public cases in `data/` (43 cases in `data/manifest.json` plus the 29 additional public cases including `standard_DIMACS10_wing_nodal`, `syn_diffusion2d_b`, `syn_diffusion3d`, `syn_geometric_b`, and all 8 `control_*` cases).
- Screening subsets by stiffness bucket are used first to narrow `m`, followed by full 72-case accuracy verification and interleaved timing against the frozen `panel/expokit` control.

## Qualification and selection objective
- **Qualification (strict, 10x margin):** No accuracy failure on any request of any of the 72 public cases, all 8 control cases pass, and maximum scaled error `max_i |y_i - y_ref,i| / (atol + rtol * |y_ref|_inf)` across all completed requests is $\le 0.1$. For tolerance multipliers, the selected multiplier for each precision level must qualify together with all tighter grid values down to `0.0003` (monotone stability).
- **Selection objective:** Among qualifying configurations, minimize runtime (measured inside the pinned task Docker container, interleaved with the frozen `panel/expokit` control in the same period; repeated when candidates differ by < 20%), prioritizing cases where Expokit is competitive with or faster than the panel best as well as overall geometric mean speedup across stiffness buckets.
