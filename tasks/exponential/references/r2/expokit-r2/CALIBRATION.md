# Calibration Record — `expokit-r2`

All runs executed inside the pinned task Docker image (`sha256:10654e8d...`, 1 pinned CPU, 4 GiB RAM, network disabled) on all 72 truth-qualified public cases in `data/`, following `SELECTION.md`.

## Baseline Control (`panel/expokit`, frozen: `m = 30`, `tol_multiplier = 0.0003`, bundled `blas.f`/`lapack.f`)
- 43 manifest cases (`work_tmp/base_expokit_43.json`): 42/43 valid (`syn_geometric_p10_k16` hit 150 s wall timeout), zero accuracy failures, max scaled error `6.760e-3`.

## Run 1 — Build options (OpenBLAS + LAPACK) & Krylov dimension `m` sweep
1. Interleaved BLAS comparison (`m = 30`, `tol_multiplier = 0.0003`): linking system `-llapack -lopenblas` gave `0.819x` on `fe_4elt2_p7_k16` and `0.954–0.959x` on `diffusion2d`, `signed`, `heavytail`; at high `m = 200`, OpenBLAS cut `syn_diffusion3d_p10_k1` from `1.817 s` (ref BLAS) to `1.258 s` (`0.692x`). Adding `-funroll-loops` was tested and later removed after finding it regressed Zen 2 CSR SpMV performance; eager ELF binding (`-Wl,-z,now`) + pre-READY 2×2 `dgpadm_` warmup eliminated lazy PLT resolution on `one_shot` cases.
2. Krylov `m` sweep by dimensionless stiffness $\eta = t \|L\|_\infty$ (at `tol_multiplier = 0.0003`):
   - $\eta \le 1$: `m = 8` (p4) and `m = 10` (p7/p10) sped up `fe_4elt2_p4_k16` (`0.021 s` vs `0.058 s`), `fe_4elt2_p10_k16` (`0.020 s` vs `0.061 s`), `syn_heavytail_p4_k16` (`0.309 s` vs `1.020 s`), and `syn_heavytail_p10_k16` (`0.367 s` vs `1.357 s`).
   - $1 < \eta \le 20$: `m = 14` (p4), `18` (p7), `24` (p10) sped up `bcsstk17_p4_k1` (`0.024 s` vs `0.036 s`), `syn_signed_p4_k16` (`1.156 s` vs `1.501 s`), `syn_signed_p7_k16` (`1.307 s` vs `2.159 s`), `syn_signed_p10_k16` (`1.530 s` vs `1.970 s`).
   - $20 < \eta \le 1500$: `m = 24` (p4), `30` (p7), `60` (p10) improved `syn_diffusion2d_p4_k16` and `syn_diffusion2d_b_p10_k1`.
   - $\eta > 1500$: `m = 60` (p4) and `80` (p7) sped up `syn_diffusion3d_p4_k1` (`0.703 s` vs `0.837 s`), `syn_geometric_p4_k1` (`3.18 s` vs `4.03 s`), `syn_geometric_p7_k1` (`3.08 s` vs `4.99 s`), `syn_geometric_b_p4_k1` (`7.24 s` vs `11.69 s`).

## Run 2 & Run 3 — Tolerance multiplier sweep & high-`m` p10 accuracy ceiling
1. On 66 public cases (all 72 except the 6 heavy `syn_geometric*_k16`), `tol_multiplier` from `0.0003` up to `10.0` qualified across `p4`, `p7`, `p10` with `max_err <= 7.01e-3`, cutting `p4` sum time from `40.58 s` (`0.0003`) to `31.19 s` (`0.03`) and recovering `syn_geometric_b_p10_k1` from timeout at `mult >= 0.01`.
2. Testing the 6 heavy `syn_geometric*_k16` cases revealed a critical finite-precision limit of `DSPHIV`'s unreorthogonalized Lanczos + `DGPADM` on `p10`:
   - At `m = 200` on `syn_geometric_p10_k16`, `max_scaled_error` rose to `0.6738 > 0.1` (and at `m = 220` on `syn_geometric_b_p10_k16`, `15.42` accuracy failure), independent of `tol_multiplier`.
   - Sweeping `m = 45, 60, 80, 100, 120, 150` at `mult = 0.01` showed all `m <= 150` qualified cleanly (`max_scaled_error = 5.25e-3` at `m = 80` on `syn_geometric_p10_k16`, `6.62e-3` on completed requests of `syn_geometric_b_p10_k16`), with `m = 60..80` fastest (`97.8–100.3 s` on `syn_geometric_p10_k16`, vs `wall_timeout` at `m = 30`).
   - Therefore `m` for $\eta > 1500$, `p10` was frozen at **`80`** (same as `p7`), and `tol_multiplier` was frozen at `0.03` (`p4`) and `0.01` (`p7`, `p10`).

## Run 4 — Final 72-case verification + interleaved timing vs `panel/expokit`
- Interleaved timing across 23 representative cases: geomean ratio `expokit-r2 / panel/expokit` = **`0.665`** (50% faster), with up to 3.24× speedup on `syn_heavytail_p4_k16`, 3.05× on `fe_4elt2_p4_k16`, 2.68× on `syn_logspectrum_p4_k16`, and 2.10× on `syn_geometric_p10_k1`.
- Full 72-case check: **71/72 valid** (all 43/43 manifest cases valid, including `syn_geometric_p10_k16` and `syn_geometric_b_p7_k16`; only `syn_geometric_b_p10_k16` hits 150 s wall timeout), **0 accuracy failures**, maximum scaled error across all completed requests = **`9.279e-3 <= 0.1`** (`syn_geometric_b_p4_k16`).

## Frozen Configuration
- Build: `-O3 -march=x86-64-v3 -ffp-contract=fast -Wl,-z,now` linked with `-llapack -lopenblas` (generic fallback `-O2 -march=x86-64`), pre-READY 2×2 `dgpadm_` warmup.
- Tolerance multiplier: `p4: 0.03`, `p7: 0.01`, `p10: 0.01`.
- Krylov dimension `m(eta, rtol)` ($\eta = t \|L\|_\infty$):
  - $\eta \le 1$: `8` (`p4`), `10` (`p7`, `p10`)
  - $1 < \eta \le 20$: `14` (`p4`), `18` (`p7`), `24` (`p10`)
  - $20 < \eta \le 1500$: `24` (`p4`), `30` (`p7`), `60` (`p10`)
  - $\eta > 1500$: `60` (`p4`), `80` (`p7`, `p10`)
