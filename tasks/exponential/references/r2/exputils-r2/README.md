# `exputils-r2` — Retuned ExponentialUtilities.jl Panel Member

Retuned parameter configuration of `panel/exputils` using unmodified SciML `ExponentialUtilities.jl` 1.37.1 (`phiv_timestep!`, `ishermitian = true`, `adaptive = true`) and the unmodified vendored Julia 1.11.7 runtime and sysimage.

## Citations
- J. Niesen and W. M. Wright, "Algorithm 919: A Krylov subspace algorithm for evaluating the $\varphi$-functions appearing in exponential integrators," *ACM Trans. Math. Softw.* **38**(3), Article 22, 2012.
- SciML `ExponentialUtilities.jl` v1.37.1 documentation (`phiv_timestep!`).

## Licences
- Julia 1.11.7 and `ExponentialUtilities.jl` 1.37.1: MIT licence (unchanged from `panel/exputils`).

## Changed Parameters (vs `panel/exputils`)
- **Stiffness- and precision-adapted Krylov dimension `m`** (replacing fixed `60` / `256`, while keeping the exact precompiled sysimage keyword signature and `tol_multiplier = 1e-6`):
  - $\eta = t \|L\|_\infty \le 1$: `m = 15`
  - $1 < \eta \le 20$: `m = 24`
  - $20 < \eta \le 1500$: `m = 48`
  - $\eta > 1500$: `m = 180` (`p7`) and `m = 150` (`p4`, `p10`) when $n \ge 20000$, else `60`.
- Achieves `0.634x` geomean runtime vs `panel/exputils` on interleaved cases (up to 2.64× faster on low/moderate stiffness and 1.72× faster on `syn_geometric_p7_k16`) while fixing the `m = 256` Lanczos accuracy-margin violations (`0.339` and `0.437` → `<= 0.0261 <= 0.1`).

See `SELECTION.md` and `CALIBRATION.md` for full details.
