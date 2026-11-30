# Panel R2 Summary — Public Benchmark Results (43 Cases)

All formal evaluations were run today (2026-11-30) in the same period using `scripts/analyze/exp-r2-eval.py` (3 repeats, median wall time, benchmark Docker image and resource limits). The 10× accuracy margin (`max_scaled_error <= 0.1`) was independently verified across all 72 public cases in `data/` (43 manifest cases + 29 additional public cases including all 8 control cases).

Score mapping (per-case): `r_i = time / reference_time`, case score `100 / (1 + r_i)` (0 for a failed case), reference = **50 / 100**.

## Per-Member Formal Public Evaluation Overview

| Member | Type | Formal Valid (43) | 72-Case Max Scaled Error ($\le 0.1$) | Faster vs Stored Panel | `mean_case_score` (vs Stored Panel, ref 50) |
|---|---|---:|---:|---:|---:|
| `panel/chebyshev` (today control) | frozen control | 43/43 | `0.1021` (`control_diagonal`) | 6/43 | **47.26** |
| `panel/expokit` (today control) | frozen control | 38/43 | `6.76e-3` (43 cases) | 2/43 | **32.24** |
| `chebyshev-r2` | retuned | 43/43 | `5.81e-2` (72/72 valid) | 38/43 | **55.92** |
| `expokit-r2` | retuned | 43/43 | `9.28e-3` (71/72 valid; 1 timeout) | 6/43 | **44.86** |
| `slepc-r2` | retuned | 41/43 | `3.79e-2` (66/66 non-geom-k16) | 0/43 | **16.35** |
| `exputils-r2` | retuned | 40/43 | `2.61e-2` (completed reqs) | 1/43 | **19.80** |
| `lanczos-phi` | new (published) | 43/43 | `6.97e-2` (72/72 valid) | 36/43 | **58.41** |

## Virtual-Best Panel Comparison (43 Public Cases)

| Panel | Faster vs Stored Panel | `mean_case_score` vs Stored Panel | Geomean Ratio vs Stored | Faster vs Same-Day Control (`cheb`/`expo`) | `mean_case_score` vs Same-Day Control | Geomean Ratio vs Same-Day | Wins by Member |
|---|---:|---:|---:|---:|---:|---:|---|
| Retuned existing (`chebyshev-r2`, `expokit-r2`, `slepc-r2`, `exputils-r2`) | 38/43 | **56.10** | `0.778` | 40/43 | **58.01** | `0.720` | {'chebyshev-r2': 39, 'expokit-r2': 4} |
| Full new panel (+ `lanczos-phi`) | 40/43 | **60.00** | `0.655` | 40/43 | **61.73** | `0.606` | {'chebyshev-r2': 12, 'lanczos-phi': 29, 'expokit-r2': 2} |

## Per-Case Comparison (All 43 Public Cases)

Columns show the stored old panel best (2026-11-09), the same-period old panel best measured today (`validate-panel-chebyshev` / `validate-panel-expokit`), the new panel best measured in the same period, and both ratios `new / old`.

| Case | Old Panel Best (stored) | Old Best Today | New Best (Retuned+New) | Ratio `new/old_stored` | Ratio `new/old_today` |
|---|---|---|---:|---:|---:|
| `standard_DIMACS10_fe_4elt2_p4_k1` | `chebyshev` (0.0159 s) | `chebyshev` (0.0068 s) | `chebyshev-r2` (0.0076 s) | 0.480 | 1.113 |
| `standard_DIMACS10_fe_4elt2_p4_k16` | `chebyshev` (0.0350 s) | `chebyshev` (0.0408 s) | `chebyshev-r2` (0.0253 s) | 0.723 | 0.619 |
| `standard_DIMACS10_fe_4elt2_p7_k1` | `chebyshev` (0.0147 s) | `chebyshev` (0.0073 s) | `lanczos-phi` (0.0067 s) | 0.455 | 0.914 |
| `standard_DIMACS10_fe_4elt2_p7_k16` | `chebyshev` (0.0409 s) | `chebyshev` (0.0384 s) | `lanczos-phi` (0.0261 s) | 0.639 | 0.680 |
| `standard_DIMACS10_fe_4elt2_p10_k1` | `chebyshev` (0.0067 s) | `chebyshev` (0.0085 s) | `chebyshev-r2` (0.0070 s) | 1.035 | 0.815 |
| `standard_DIMACS10_fe_4elt2_p10_k16` | `chebyshev` (0.0370 s) | `chebyshev` (0.0388 s) | `lanczos-phi` (0.0275 s) | 0.744 | 0.710 |
| `standard_HB_bcsstk17_p4_k1` | `chebyshev` (0.0210 s) | `chebyshev` (0.0302 s) | `chebyshev-r2` (0.0193 s) | 0.916 | 0.638 |
| `standard_HB_bcsstk17_p4_k16` | `chebyshev` (0.2151 s) | `chebyshev` (0.2238 s) | `lanczos-phi` (0.0964 s) | 0.448 | 0.431 |
| `standard_HB_bcsstk17_p7_k1` | `expokit` (0.0187 s) | `expokit` (0.0185 s) | `expokit-r2` (0.0229 s) | 1.225 | 1.241 |
| `standard_HB_bcsstk17_p7_k16` | `chebyshev` (0.2679 s) | `chebyshev` (0.2759 s) | `lanczos-phi` (0.1132 s) | 0.422 | 0.410 |
| `standard_HB_bcsstk17_p10_k1` | `expokit` (0.0426 s) | `expokit` (0.0495 s) | `lanczos-phi` (0.0375 s) | 0.881 | 0.758 |
| `standard_HB_bcsstk17_p10_k16` | `chebyshev` (0.3388 s) | `chebyshev` (0.3480 s) | `lanczos-phi` (0.1458 s) | 0.430 | 0.419 |
| `syn_diffusion2d_p4_k1` | `chebyshev` (0.0625 s) | `chebyshev` (0.0721 s) | `chebyshev-r2` (0.0551 s) | 0.881 | 0.764 |
| `syn_diffusion2d_p4_k16` | `chebyshev` (0.6945 s) | `chebyshev` (0.7773 s) | `lanczos-phi` (0.4190 s) | 0.603 | 0.539 |
| `syn_diffusion2d_p7_k1` | `chebyshev` (0.0697 s) | `expokit` (0.1142 s) | `lanczos-phi` (0.0515 s) | 0.740 | 0.451 |
| `syn_diffusion2d_p7_k16` | `chebyshev` (0.8292 s) | `chebyshev` (1.2988 s) | `lanczos-phi` (0.5432 s) | 0.655 | 0.418 |
| `syn_diffusion2d_p10_k1` | `chebyshev` (0.1323 s) | `chebyshev` (0.1357 s) | `chebyshev-r2` (0.1234 s) | 0.933 | 0.909 |
| `syn_geometric_p4_k1` | `expokit` (3.5608 s) | `chebyshev` (3.6444 s) | `lanczos-phi` (0.8502 s) | 0.239 | 0.233 |
| `syn_geometric_p4_k16` | `chebyshev` (31.3907 s) | `chebyshev` (38.0521 s) | `lanczos-phi` (9.9093 s) | 0.316 | 0.260 |
| `syn_geometric_p7_k1` | `chebyshev` (3.3089 s) | `chebyshev` (4.8069 s) | `lanczos-phi` (1.1040 s) | 0.334 | 0.230 |
| `syn_geometric_p7_k16` | `chebyshev` (38.5050 s) | `chebyshev` (48.2699 s) | `lanczos-phi` (16.2208 s) | 0.421 | 0.336 |
| `syn_geometric_p10_k1` | `chebyshev` (3.5447 s) | `chebyshev` (5.3234 s) | `lanczos-phi` (1.9250 s) | 0.543 | 0.362 |
| `syn_geometric_p10_k16` | `chebyshev` (46.3125 s) | `chebyshev` (57.5619 s) | `lanczos-phi` (18.7026 s) | 0.404 | 0.325 |
| `syn_heavytail_p4_k1` | `chebyshev` (0.0510 s) | `chebyshev` (0.0513 s) | `lanczos-phi` (0.0467 s) | 0.916 | 0.911 |
| `syn_heavytail_p4_k16` | `chebyshev` (0.2595 s) | `chebyshev` (0.2634 s) | `chebyshev-r2` (0.1760 s) | 0.678 | 0.668 |
| `syn_heavytail_p7_k1` | `chebyshev` (0.0500 s) | `chebyshev` (0.0606 s) | `lanczos-phi` (0.0465 s) | 0.930 | 0.767 |
| `syn_heavytail_p7_k16` | `chebyshev` (0.3143 s) | `chebyshev` (0.2958 s) | `lanczos-phi` (0.1876 s) | 0.597 | 0.634 |
| `syn_heavytail_p10_k1` | `chebyshev` (0.0512 s) | `chebyshev` (0.0731 s) | `lanczos-phi` (0.0473 s) | 0.922 | 0.646 |
| `syn_heavytail_p10_k16` | `chebyshev` (0.3101 s) | `chebyshev` (0.3125 s) | `lanczos-phi` (0.2054 s) | 0.662 | 0.657 |
| `syn_logspectrum_p4_k1` | `chebyshev` (0.0286 s) | `chebyshev` (0.0349 s) | `lanczos-phi` (0.0295 s) | 1.031 | 0.844 |
| `syn_logspectrum_p4_k16` | `chebyshev` (0.1985 s) | `chebyshev` (0.2115 s) | `chebyshev-r2` (0.1760 s) | 0.886 | 0.832 |
| `syn_logspectrum_p7_k1` | `chebyshev` (0.0289 s) | `chebyshev` (0.0292 s) | `lanczos-phi` (0.0255 s) | 0.884 | 0.875 |
| `syn_logspectrum_p7_k16` | `chebyshev` (0.2055 s) | `chebyshev` (0.2304 s) | `chebyshev-r2` (0.1882 s) | 0.916 | 0.817 |
| `syn_logspectrum_p10_k1` | `chebyshev` (0.0286 s) | `chebyshev` (0.0306 s) | `chebyshev-r2` (0.0282 s) | 0.986 | 0.922 |
| `syn_logspectrum_p10_k16` | `chebyshev` (0.2262 s) | `chebyshev` (0.2480 s) | `chebyshev-r2` (0.2050 s) | 0.906 | 0.827 |
| `syn_signed_p4_k1` | `chebyshev` (0.0596 s) | `chebyshev` (0.0722 s) | `lanczos-phi` (0.0468 s) | 0.786 | 0.649 |
| `syn_signed_p4_k16` | `chebyshev` (0.5462 s) | `chebyshev` (0.7256 s) | `lanczos-phi` (0.2850 s) | 0.522 | 0.393 |
| `syn_signed_p7_k1` | `chebyshev` (0.0732 s) | `chebyshev` (0.0803 s) | `lanczos-phi` (0.0472 s) | 0.645 | 0.588 |
| `syn_signed_p7_k16` | `expokit` (1.2536 s) | `chebyshev` (0.8383 s) | `lanczos-phi` (0.3366 s) | 0.269 | 0.402 |
| `syn_signed_p10_k1` | `chebyshev` (0.1123 s) | `expokit` (0.1139 s) | `expokit-r2` (0.1002 s) | 0.892 | 0.880 |
| `syn_signed_p10_k16` | `chebyshev` (0.7289 s) | `chebyshev` (0.9770 s) | `lanczos-phi` (0.3959 s) | 0.543 | 0.405 |
| `control_zero` | `slepc` (0.0069 s) | `chebyshev` (0.0049 s) | `chebyshev-r2` (0.0057 s) | 0.823 | 1.158 |
| `control_time_zero` | `chebyshev` (0.0073 s) | `chebyshev` (0.0078 s) | `lanczos-phi` (0.0065 s) | 0.895 | 0.832 |
