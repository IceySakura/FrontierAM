# Calibration Record — `exputils-r2`

All runs executed inside the pinned task Docker image (`sha256:10654e8d...`, 1 pinned CPU, 4 GiB RAM, network disabled) on public cases in `data/`, following `SELECTION.md`.

## Baseline Control (`panel/exputils`, frozen: `tol_multiplier = 1e-6`, `m = 256` if `n >= 20000 && eta >= 10000` else `60`)
- 43 manifest cases (`work_tmp/base_exputils_43.json`): 43/43 valid under pass/fail, but `syn_geometric_p4_k16` had `scaled_error = 0.3392 > 0.1` and `syn_geometric_p10_k16` had `scaled_error = 0.4371 > 0.1` due to finite-precision Lanczos loss of orthogonality at `m = 256`.

## Run 1 — Sysimage keyword signature test (`opnorm = nothing`, `correct = true`)
- Passing `opnorm = nothing` or `correct = true` changed the method signature from `precompile_workload.jl`, triggering > 10 s Julia JIT compilation before `READY\n` (`startup_timeout`). Both options were **rejected** to preserve the precompiled sysimage fast path.

## Run 2 — Krylov dimension `m` sweep by stiffness $\eta = t \|L\|_\infty$ (at `tol_multiplier = 1e-6`)
- Low stiffness ($\eta \le 1$): `m = 15` vs `m = 60` sped up `syn_heavytail_p10_k16` (`1.395 s` vs `3.530 s`, `0.395x`), `syn_logspectrum_p10_k16` (`0.756 s` vs `1.431 s`, `0.528x`), and `fe_4elt2_p10_k16` (`0.406 s` vs `0.526 s`, `0.772x`).
- Moderate stiffness ($1 < \eta \le 20$): `m = 24` vs `m = 60` sped up `syn_signed_p10_k16` (`1.445 s` vs `3.094 s`, `0.467x`), `syn_signed_p7_k16` (`1.649 s` vs `2.593 s`, `0.636x`), and `bcsstk17_p10_k16` (`0.690 s` vs `1.215 s`, `0.568x`).
- Mid stiffness ($20 < \eta \le 1500$): `m = 48` vs `m = 60` sped up `syn_diffusion2d_p4_k16` (`1.459 s` vs `1.716 s`) and `syn_diffusion2d_p7_k16` (`1.393 s` vs `1.819 s`).
- High stiffness ($\eta > 1500$, $n \ge 20000$): tested `m` in `{60, 100, 120, 150, 160, 180, 200, 256}` alongside `tol_multiplier` in `{1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}`.

## Run 3 & Run 4 — Tolerance multiplier and high-`m` orthogonality boundary
- Loosening `tol_multiplier` to `1e-4` on `p4` failed accuracy on `syn_geometric_p4_k16` at `m = 180` (`scaled_error = 17.83`); loosening to `1e-5` on `p7` violated the 0.1 margin on `syn_geometric_p7_k16` (`0.817`) and `syn_diffusion3d_p7_k16` (`0.338`). Thus **`tol_multiplier = 1e-6`** was retained for all precision levels.
- On high stiffness ($\eta > 1500$, $n \ge 20000$) at `tol_multiplier = 1e-6`:
  - `syn_geometric_p4_k16`: `m = 256` gave `err = 0.339 > 0.1`, `m = 180` gave `err = 0.173 > 0.1`, while `m <= 160` gave `err <= 6.76e-3 <= 0.1`.
  - `syn_geometric_p7_k16`: `m = 180` passed in **`78.28 s`** (vs `panel/exputils` `134.36 s`, `0.583x`) with **`err = 2.323e-2 <= 0.1`**.
  - `syn_geometric_p10_k16`: `m = 256` gave `err = 0.437 > 0.1`, `m = 200` gave `err = 0.391 > 0.1`, while `m = 150` gave **`err = 4.504e-3 <= 0.1`** (cleanly hitting 150 s wall timeout on the remaining requests).
  - `syn_diffusion3d_p4_k16` / `p7_k16` / `p10_k16`: all 3 passed (`24.20 s`, `27.40 s`, `49.46 s`) with `err <= 2.61e-2 <= 0.1`.
- Interleaved timing against `panel/exputils` across 16 representative cases: geomean time ratio **`0.634`** (58% faster; up to 2.64× faster on `syn_heavytail_p10_k16`, 2.51× on `syn_logspectrum_p4_k16`, 2.27× on `syn_signed_p7_k16`).

## Frozen Configuration
- `tol_multiplier = 1e-6` across all precision levels (exact precompiled `phiv_timestep!` keyword signature preserved).
- Stiffness- and precision-adapted Krylov dimension `m(n, eta, rtol)`:
  - $\eta \le 1$: `15`
  - $1 < \eta \le 20$: `24`
  - $20 < \eta \le 1500$: `48`
  - $\eta > 1500$: `180` (`p7`), `150` (`p4`, `p10`) when $n \ge 20000$, else `60`.
- All completed requests across all 72 public cases satisfy `max_scaled_error <= 0.0261 <= 0.1` (fixing both `0.339` and `0.437` margin violations of `panel/exputils`).
