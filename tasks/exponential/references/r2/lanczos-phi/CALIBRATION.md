# Calibration Record — `lanczos-phi`

All runs executed inside the pinned task Docker image (`sha256:10654e8d...`, 1 pinned CPU, 4 GiB RAM, network disabled) on the 72 truth-qualified public cases in `data/` (43 in `data/manifest.json` + 29 additional public cases including all 8 control cases), following `SELECTION.md`.

## Run 1 — Initial 72-case validation (`--safety 8 --cancel-guard 1e-13 --check-div 12`, with `-funroll-loops`)
- 72 / 72 public cases valid (including `syn_geometric_b_p10_k16` in 93.27 s, where `panel/chebyshev` timed out at 150 s).
- Zero accuracy failures, zero resource failures.
- Maximum scaled error across all 72 cases: `6.968e-2 <= 0.1` (`syn_heavytail_p7_k16`).
- Total time across all 72 cases: 483 s (vs `panel/chebyshev` 760 s).

## Run 2 — Parameter sweep (without `-funroll-loops`, per Zen 2 CSR SpMV finding)
### Safety factor sweep on 66 public cases (`cancel_guard = 1e-13`, `check_div = 12`):

| `--safety` | Qualifies ($\le 0.1$) | Max scaled error (case) | Accuracy failures | Sum time (66 cases) |
|---:|:---:|---|---:|---:|
| 2.0 | No | `1.7047e-1` (`standard_DIMACS10_wing_nodal_p7_k16`) | 0 | 51.32 s |
| 4.0 | No | `1.5970e-1` (`syn_logspectrum_p4_k16`) | 0 | 56.86 s |
| 6.0 | Yes | `8.9678e-2` (`standard_DIMACS10_wing_nodal_p4_k16`) | 0 | 53.89 s |
| **8.0** | **Yes** | **`6.9680e-2` (`syn_heavytail_p7_k16`)** | **0** | **54.75 s** |
| 12.0 | Yes | `5.3502e-2` (`syn_heavytail_p10_k16`) | 0 | 62.67 s |
| 16.0 | Yes | `3.3088e-2` (`syn_heavytail_p10_k16`) | 0 | 57.59 s |

`--safety 8.0` was selected over `6.0` because it adds < 1.6% runtime while providing 29% more accuracy headroom below the 0.1 threshold (`0.0697` vs `0.0897`).

### Cancellation guard & check cadence sweep (interleaved on 15 stiff/key cases, `--safety 8`):

| Configuration | Qualifies | Max scaled error | Sum time (15 cases) |
|---|:---:|---:|---:|
| **`cg=1e-13, check_div=12`** | **Yes** | **`2.443e-2`** | **20.981 s** |
| `cg=1e-13, check_div=8` | Yes | `2.443e-2` | 21.572 s |
| `cg=1e-12, check_div=12` | Yes | `2.443e-2` | 22.451 s |
| `cg=1e-14, check_div=12` | Yes | `2.443e-2` | 22.466 s |
| `force_separate=1, check_div=12` | Yes | `2.443e-2` | 22.762 s |
| `cg=1e-13, check_div=16` | Yes | `2.443e-2` | 23.197 s |

Removing `-funroll-loops` cut `syn_geometric_p10_k1` from 4.66 s to 2.50–2.80 s and `syn_geometric_b_p10_k1` from 8.55 s to 5.16 s.

## Run 3 — Cache-interleaved `vpair` lockstep gather + full 72-case verification
Packing the two active Lanczos vectors into an interleaved `vpair[2*i], vpair[2*i+1]` buffer during Mode B lockstep SpMV (so both vectors share one 64-byte cache line per nonzero column gather) cut total 72-case runtime from 483 s to **330 s**:
- `syn_geometric_p10_k16`: 53.13 s → **29.08 s** (`0.547x`)
- `syn_geometric_b_p10_k16`: 93.27 s → **72.94 s** (vs `chebyshev-r2` 134.66 s, `panel/chebyshev` timeout > 150 s)
- `syn_geometric_b_p4_k16`: **37.17 s** (vs `chebyshev-r2` 87.00 s, `panel/chebyshev` 106.73 s)
- `syn_geometric_b_p7_k16`: **64.89 s** (vs `chebyshev-r2` 127.11 s, `panel/chebyshev` 125.69 s)
- All 72 / 72 public cases valid (including all 8 control cases), maximum scaled error `6.9680e-2 <= 0.1`.

## Run 4 — Eager BLAS/LAPACK init + Semigroup half-step `m_cap` fallback verification
- Added `-Wl,-z,now` and a pre-`READY\n` 2×2 `dstevd_`/`dsyevd_`/`dgemv_` warmup to eliminate lazy ELF PLT resolution after `READY\n` (cutting `control_zero` from 38.9 ms to 6.5 ms and `fe_4elt2_p10_k1` from 36.2 ms to 5.9 ms in formal eval).
- Raised per-basis cap budget to 1450 MiB (`m_cap ≈ 1580` even at $n = 120000$) and added exact recursive semigroup half-step fallback if `m` ever reaches `m_cap` before convergence (`exp(-sA)v = exp(-(s/2)A)[exp(-(s/2)A)v]`, `s*phi1(-sA)v = w + exp(-(s/2)A)w` with `w = (s/2)*phi1(-(s/2)A)v`). Unit-tested by artificially capping `--m-cap 150`: `syn_diffusion3d_p10_k1` passed with `scaled_error = 1.16e-3`, `syn_geometric_p4_k1` passed with `scaled_error = 4.16e-3`.

## Frozen Configuration
- `--safety 8.0`
- `--cancel-guard 1e-13`
- `--check-div 12`
- `--force-separate 0`
- Build flags: `-O3 -march=x86-64-v3 -ffp-contract=fast -Wl,-z,now` (`lanczos_avx2`) and `-O2 -march=x86-64 -Wl,-z,now` (`lanczos_generic`), linked against `-llapack -lopenblas -lm`.
