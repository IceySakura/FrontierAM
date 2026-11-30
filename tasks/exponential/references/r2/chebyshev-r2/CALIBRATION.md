# Calibration Record — `chebyshev-r2`

All runs executed inside the pinned task Docker image (`sha256:10654e8d...`, 1 pinned CPU, 4 GiB RAM, network disabled) on the 72 truth-qualified public cases in `data/` (43 in `data/manifest.json` + 29 additional public cases including all 8 control cases), following `SELECTION.md`.

## Baseline Control (`panel/chebyshev`, frozen)
- 72-case check (`work_tmp/base_chebyshev_72.json`): 71/72 valid (`syn_geometric_b_p10_k16` hit 150 s wall timeout).
- Maximum scaled error: `0.102098` on `control_diagonal` (slightly above the 0.1 ten-fold qualification margin, because `SAFETY_FACTOR = 8` allows truncation up to 1/8 = 0.125 when `||b||_2 ≈ ||b||_inf`); largest error on $n \ge 1000$ was `0.061251` on `standard_HB_bcsstk17_p10_k16`.

## Run 1 — Safety factor sweep + build flags (`-funroll-loops` test)
Screen on 66 public cases (all 72 except the 6 heavy `syn_geometric*_k16` cases), with `separate_degree = 1`, `skip_probe = 1`, compiled with `-O3 -march=x86-64-v3 -ffp-contract=fast -funroll-loops -fno-math-errno -fno-trapping-math`:

| `SAFETY_FACTOR` | Qualifies ($\le 0.1$) | Max scaled error (case) | Max error ($n \ge 1000$) | Sum time (66 cases) |
|---:|:---:|---|---|---:|
| 4.0 | No | `1.6617e-1` (`standard_HB_bcsstk17_p7_k1`) | `1.6617e-1` | 79.36 s |
| 6.0 | No | `1.6617e-1` (`standard_HB_bcsstk17_p7_k1`) | `1.6617e-1` | 95.38 s |
| 8.0 | Yes | `7.0800e-2` (`control_reuse`) | `5.8068e-2` | 93.46 s |
| 10.0 | Yes | `5.8068e-2` (`standard_HB_bcsstk17_p10_k16`) | `5.8068e-2` | 94.99 s |
| 12.0 | Yes | `5.8068e-2` (`standard_HB_bcsstk17_p10_k16`) | `5.8068e-2` | 84.13 s |
| 16.0 | Yes | `3.7604e-2` (`standard_DIMACS10_fe_4elt2_p7_k1`) | `3.7604e-2` | 85.55 s |

Interleaved timing (23 representative cases) vs `panel/chebyshev` revealed that adding `-funroll-loops` to variable-trip-count CSR SpMV on AMD EPYC Zen 2 **slowed down** `r2_common` by 25–44% on `syn_signed_p4_k16` (1.438x) and `syn_geometric_p10_k1` (1.311x). Therefore `-funroll-loops` was **rejected**.

## Run 2 — Clean build (`-O3 -march=x86-64-v3 -ffp-contract=fast`), interleaved vs `panel/chebyshev` + heavy `k=16` cases
Removing `-funroll-loops` and comparing `SAFETY_FACTOR = 10` vs `12` (`separate_degree = 1`, `skip_probe = 1`), interleaved with `panel/chebyshev` in the same period across 23 cases:
- Geomean time ratio vs `panel/chebyshev`: **`0.680`** (`sf=10`), **`0.657`** (`sf=12`).
- Key interleaved speedups (`sf=12` vs `panel/chebyshev`):
  - `syn_heavytail_p4_k16`: `0.0996 s` vs `0.2402 s` (`0.415x`)
  - `standard_HB_bcsstk17_p10_k16`: `0.2264 s` vs `0.4645 s` (`0.487x`)
  - `syn_geometric_b_p4_k1`: `3.5370 s` vs `6.9818 s` (`0.507x`)
  - `syn_geometric_p7_k1`: `2.3161 s` vs `4.5190 s` (`0.513x`)
  - `syn_geometric_p4_k1`: `1.8309 s` vs `3.4559 s` (`0.530x`)
  - `syn_diffusion3d_p4_k1`: `0.4155 s` vs `0.7859 s` (`0.529x`)
  - `syn_diffusion2d_p4_k16`: `0.5615 s` vs `0.8496 s` (`0.661x`)
  - `syn_signed_p4_k16`: `0.5122 s` vs `0.8766 s` (`0.584x`)
- Heavy geometric `k=16` verification (`sf=12`): all 6/6 passed (`syn_geometric_p4_k16`: 36.15 s, `p7_k16`: 43.57 s, `p10_k16`: 53.59 s, `syn_geometric_b_p4_k16`: 87.00 s, `p7_k16`: 127.11 s, `p10_k16`: 134.66 s — previously timed out at 150 s!), max scaled error `8.920e-3`.

## Frozen Configuration
- `DEFAULT_SAFETY_FACTOR = 12.0L` (ensures $\le 1/12 = 0.0833 < 0.1$ truncation even on a single worst-case impulse vector, leaving headroom for floating-point rounding; 72/72 valid, max scaled error `5.807e-2 <= 0.1`).
- `separate_degree = 1` (independent `(d_f, d_q)` with 50/50 budget split, full budget when one vector is zero, 0 SpMVs for $d \le 0$, skipping the redundant first zero-vector Clenshaw SpMV, and selective recomputation on output damping).
- `skip_probe = 1` (removes the unconditional pre-check `L*b0` SpMV; all 8 control cases and 64 scored cases pass with max scaled error `5.807e-2`).
- Build flags: `-O3 -march=x86-64-v3 -ffp-contract=fast` (`chebyshev_avx2`) and `-O2 -march=x86-64` (`chebyshev_generic`).
