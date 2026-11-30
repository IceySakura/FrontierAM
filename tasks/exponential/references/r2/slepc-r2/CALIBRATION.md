# Calibration Record — `slepc-r2`

All runs executed inside the pinned task Docker image (`sha256:10654e8d...`, 1 pinned CPU, 4 GiB RAM, network disabled) on public cases in `data/`, following `SELECTION.md`.

## Baseline Control (`panel/slepc`, frozen at `multiplier = 0.001`)
- 43 manifest cases (`work_tmp/base_slepc_43.json`): 39/43 valid (4 wall timeouts on `syn_geometric_p10_k1`, `syn_geometric_p4_k16`, `syn_geometric_p7_k16`, `syn_geometric_p10_k16`), zero accuracy failures, max scaled error `6.760e-3`.

## Run 1 — Screening sweep across 25 representative public cases
Tested `multiplier` in `{10, 1, 0.1, 0.01, 0.001}`:

| Multiplier | Qualifies ($\le 0.1$) | Max scaled error (case) | Accuracy failures | Resource failures | Sum time (25 cases) |
|---:|:---:|---|---:|---:|---:|
| **10** | **Yes** | **`3.786e-2` (`syn_diffusion3d_p7_k1`)** | **0** | **0** | **55.47 s** |
| 1 | Yes | `3.220e-3` (`syn_geometric_p4_k1`) | 0 | 1 (`syn_geometric_p10_k1`) | 43.16 s (24 cases) |
| 0.1 | Yes | `3.220e-3` (`syn_geometric_p4_k1`) | 0 | 1 (`syn_geometric_p10_k1`) | 45.37 s (24 cases) |
| 0.01 | Yes | `3.220e-3` (`syn_geometric_p4_k1`) | 0 | 1 (`syn_geometric_p10_k1`) | 44.23 s (24 cases) |
| 0.001 | Yes | `3.220e-3` (`syn_geometric_p4_k1`) | 0 | 1 (`syn_geometric_p10_k1`) | 43.09 s (24 cases) |

## Run 2 — Full verification on 63 non-geometric-k16 public cases + `syn_diffusion3d_*_k16` (66 cases total)
- All 63 cases (including all 8 control cases, all `k=1` cases, and all non-geometric/non-diffusion3d `k=16` cases) at `multiplier = 10, 1, 0.1, 0.01`:
  - `mult = 10`: 0 accuracy failures, `max_scaled_error = 3.786e-2 <= 0.1`, 3 resource timeouts (`syn_geometric_b_*_k1` only; `syn_geometric_p10_k1` now passes!).
  - `mult = 1, 0.1, 0.01`: 0 accuracy failures, `max_scaled_error = 3.220e-3 <= 0.1`, 4 resource timeouts.
- `syn_diffusion3d_*_k16` (`p4`, `p7`, `p10`):
  - `mult = 10`: all 3/3 valid, `max_scaled_error = 2.480e-3 <= 0.1`, times `93.72 s / 107.46 s / 134.20 s` (vs `114.86 s / 129.27 s / 140.24 s` at `0.1`).

## Run 3 — Interleaved timing comparison (`panel/slepc 0.001` vs `slepc-r2 10` vs `slepc-r2 1`)
Across 12 representative stiff/medium cases, interleaved in the same period:
- Geomean time ratio vs `panel/slepc (0.001)`: **`0.896`** (`mult = 10`), `0.947` (`mult = 1`).
- Key speedups (`mult = 10` vs `0.001`):
  - `syn_diffusion3d_p10_k1`: `6.070 s` vs `8.561 s` (`0.709x`)
  - `syn_diffusion3d_p4_k1`: `4.226 s` vs `5.625 s` (`0.751x`)
  - `syn_geometric_p4_k1`: `8.431 s` vs `10.895 s` (`0.774x`)
  - `syn_geometric_p7_k1`: `9.561 s` vs `11.924 s` (`0.802x`)
  - `syn_diffusion2d_p10_k1`: `0.595 s` vs `0.760 s` (`0.783x`)
  - `syn_geometric_p10_k1`: `14.023 s` (PASS, previously wall timeout at `0.001`!).

## Frozen Configuration
- Default tolerance multiplier in `run.sh`: **`10`** (up from `0.001`).
- All PETSc/SLEPc libraries and `stream_slepc` binary unchanged.
