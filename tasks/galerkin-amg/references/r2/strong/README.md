# `galerkin-amg` v2 Strong Human Reference (`r2/strong`: `#41 Port16_All_t14`)

## Overview

This directory contains the frozen strong human-literature AMG reference (`r2/strong`, configuration `#41 Port16_All_t14`) for `galerkin-amg` v2, selected strictly by the pre-registered public-only protocol across all 41 candidates in `../SELECTION.md` (sections 2–4 & 8–9). All algorithmic components come exclusively from published human algebraic multigrid (AMG) literature, implemented self-contained in pure Python + NumPy + SciPy (`solve.py`), with single-threaded BLAS (`run.sh`).

## Method & Published Literature

`#41 Port16_All_t14` evaluates a 16-member portfolio spanning classical C/F AMG (`RS1`, `PMIS`, two-stage aggressive coarsening, with and without constrained energy minimization), level-0 exact independent-set Schur elimination, filtered-matrix smoothed aggregation (`SA-AMG`), test-vector affinity aggregation (`LAMG`), Bootstrap AMG least-squares interpolation (`BAMG LSI`), and multi-stage Compatible Relaxation (`CR-AMG`). Identical schedule-independent C/F and CR hierarchies and prepared smoother factorizations are reused across members that differ only in cycle scheduling (or when level-0 elimination does not trigger). Each member is verified for strict Galerkin legality ($A_{\ell+1} = \frac{1}{2}(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top)$, $n_L \le 24$, $A_L \succ 0$, $\gamma_{\mathrm{cycle}} \le \Gamma_{\max}$), and the legal hierarchy minimizing $\hat{\kappa}(ZA)$ — estimated by full $A$-reorthogonalized Lanczos (`max_iters = 50`, `tol = 2e-3`, `seed = 12345`, mathematically equivalent dense triangular inverses on coarse levels $n_\ell \le 128$, cumulative safety cutoff `14.0 s` once at least one valid member is available) — is returned:

1. **`RS1_exti_EM_cf_w100`** — Ruge–Stüben `RS1` ($\theta = 0.25$; Ruge & Stüben, *SIAM* 1987; Stüben, *JCAM* 128, 2001) + distance-2 `ext+i` ($\tau_{\mathrm{tr}} = 0.10$, `p_max` = 3/5; De Sterck et al., *NLAA* 15, 2008) + Chebyshev constrained energy minimization (`EM`, $m = 5$; Wan, Chan & Smith, *SISC* 21, 2000; Olson, Schroder & Tuminaro, *NLAA* 18, 2011 §3.3) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$; Cuthill & McKee 1969; George 1971; Falgout & Vassilevski 2004), `w_fine_then_sweeps` (`max_nu = 4`; Notay, *SISC* 32, 2010).
2. **`RS1_exti_EM_cf_sw`** — Same hierarchy as #1 (reused), `sweeps_fine_then_w`.
3. **`RS1_t35_exti_EM_cf`** — `RS1` ($\theta = 0.35$) + `ext+i` + EM ($m = 5$, `p_max` = 3/5) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
4. **`PMIS_t25_exti_EM_cf`** — PMIS on $S \cup S^\top$ ($\theta = 0.25$; De Sterck, Yang & Heys, *SIMAX* 27, 2006) + `ext+i` + EM ($m = 5$, `p_max` = 3/6) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
5. **`PMIS_t50_exti_EM_cf`** — PMIS ($\theta = 0.50$) + `ext+i` + EM ($m = 5$, `p_max` = 4/6) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
6. **`Agg2_RS_exti_EM_cf`** — Level-0 two-stage aggressive RS1 ($P = \mathrm{trunc}(P^{(1)} P^{(2)})$; Yang, *NLAA* 17, 2010) + coarse RS1 + `ext+i` + EM ($m = 5$, `p_max` = 4/6) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `sweeps_fine_then_w`.
7. **`Elim4_RS_exti_EM`** — Level-0 exact independent-set Schur elimination ($d_{\max} = 4, \rho_{\mathrm{fill}} = 1.05$; Livne & Brandt, *SISC* 34, 2012 §3.1; MacLachlan & Saad, *SISC* 29, 2007; Saad & Suchomel, *NLAA* 9, 2002) + RS1 ($\theta = 0.25$) + `ext+i` + EM ($m = 5$, `p_max` = 3/5), `w_fine_then_sweeps` (reuses #1 if inactive).
8. **`Elim6_PMIS_exti_EM`** — Level-0 exact independent-set Schur elimination ($d_{\max} = 6, \rho_{\mathrm{fill}} = 1.55$) + PMIS ($\theta = 0.25$) + `ext+i` + EM ($m = 5$, `p_max` = 3/6), `w_fine_then_sweeps` (reuses #4 if inactive).
9. **`SA_EM_t08_ssor115`** — Symmetric SOC ($\theta = 0.08$) size-bounded hub-safe MIS aggregation (`max_agg = 6`), filtered-matrix damped Jacobi smoothing (Vaněk, Mandel & Brezina, *Computing* 56, 1996) + EM ($m = 5$, `max_row` = 3/5) + `strong_rcm` SSOR ($\omega = 1.15$), `w_fine_then_sweeps`.
10. **`LAMG_EM_K6_ssor115`** — $K = 6$ smooth test vectors via $\nu_{\mathrm{tv}} = 5$ `strong_rcm`-SSOR sweeps on $Ax=0$, hub-protected cosine-squared affinity aggregation ($\tau_{\mathrm{soc}} = 0.08$, `max_agg = 4`; Livne & Brandt, *SISC* 34, 2012) + filtered-matrix pattern + EM ($m = 5$, `max_row` = 3/5) + `strong_rcm` SSOR ($\omega = 1.15$), `w_fine_then_sweeps`.
11. **`BAMG_LSI_RS1_cf`** — Bootstrap AMG ($K = 8$ energy-weighted smooth test vectors, $\nu_{\mathrm{tv}} = 6$; Brandt, Brannick, Kahl & Livshits, *SISC* 33, 2011) + RS1 ($\theta = 0.25$) + constrained weighted least-squares interpolation (ridge $10^{-10}$, `p_max` = 3/5) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
12. **`CR_gs_exti_EM_sw`** — Multi-stage Compatible Relaxation with hub pre-seeding and `strong_rcm` Gauss–Seidel F-relaxation ($\theta_{\mathrm{CR}} = 0.55$, $\nu_{\mathrm{CR}} = 4$; Brandt, *ETNA* 10, 2000; Falgout & Vassilevski, *SINUM* 42, 2004; Brannick & Falgout, *SISC* 32, 2010) + `ext+i` ($\theta = 0.25$) + EM ($m = 5$, `p_max` = 3/5) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `sweeps_fine_then_w`.
13. **`RS1_exti_cf_w100`** — Classical RS1 ($\theta = 0.25$) + `ext+i` (no EM, `p_max` = 3/5) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
14. **`PMIS_t25_exti_cf`** — PMIS ($\theta = 0.25$) + `ext+i` (no EM, `p_max` = 3/5) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$), `w_fine_then_sweeps`.
15. **`Elim4_PMIS_exti_EM`** — Level-0 exact independent-set Schur elimination ($d_{\max} = 4, \rho_{\mathrm{fill}} = 1.05$) + PMIS ($\theta = 0.25$) + `ext+i` + EM ($m = 5$, `p_max` = 3/6), `w_fine_then_sweeps` (reuses #4 if inactive).
16. **`CR_gs_exti_EM_cf`** — Same hierarchy as #12 (reused), `w_fine_then_sweeps`.

Each level enforces budget-aware truncation tightening and includes a double/triple-pairwise aggregation fallback to guarantee 0 failures across arbitrary SWCDDM inputs.

## Selection Evidence (60 Public Instances: 12 `samples` + 48 `public`)

All 41 pre-registered candidates (`#1`–`#41`) and both `r1` anchors were evaluated on the 60 public instances (see `../SELECTION.md` Sections 6, 7, and 9 for complete tables). All 41 candidates satisfied every hard constraint (0 failures, `max_solve_s <= 15.0 s`). Top configurations by $E_{60}$:

| Reference / Candidate | $E_{60}$ | $E_{\text{samples}}$ | $E_{\text{public}}$ | Failures | Max Solve Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Anchor_Weak_UA_L1Jac` (`r1/weak`) | `1.6817` | `1.5836` | `1.7062` | 0 | 0.33 s |
| `Anchor_R1_Strong` (`r1/strong`) | `0.6595` | `0.6267` | `0.6677` | 0 | 0.72 s |
| Best single method (`#5 RS1_t35_exti_EM_cf`) | `0.2893` | `0.2803` | `0.2916` | 0 | 0.77 s |
| `#34 Port6_Broad` (Round 1 frozen) | `0.2243` | `0.1863` | `0.2338` | 0 | 10.20 s |
| `#35 Port8_Full` (Round 2 frozen) | `0.1815` | `0.1795` | `0.1820` | 0 | 5.92 s |
| `#40 Port12_Wide_t14` / `#38 Port12_Wide` | `0.1777` | `0.1710` | `0.1794` | 0 | 9.13 s / 9.69 s |
| `#39 Port16_All` (tied on $E_{60}$) | `0.1742` | `0.1673` | `0.1760` | 0 | 11.42 s |
| **Selected (`#41 Port16_All_t14`, frozen here)** | **`0.1742`** | **`0.1673`** | **`0.1760`** | **0** | **11.14 s** |

`#41 Port16_All_t14` and `#39 Port16_All` share identical 16-member structure and produced bit-for-bit identical hierarchies and $E_{60} = 0.174215$ across all 60 instances (neither hit its cumulative cutoff on any of the 60 instances); `#41 Port16_All_t14` won the Section 2 tie-break with the shorter recorded maximum solve time (`11.14 s` vs `11.42 s`) and retains extra safety margin against premature cutoff of later members on slower hardware.

Per-family means of `#41 Port16_All_t14` on the 60 public instances:
- `aniso_swirl_2d`: `0.064`
- `cutcell_neumann_2d`: `0.140`
- `jump_coeff_3d`: `0.157`
- `spe10_channel_2d`: `0.167`
- `stretched_graded_2d`: `0.231`
- `swcddm_hubs_graph`: `0.286`

## Official Driver Validation (`galerkin_amg.py`, sealed container, single-core lease)

- `samples` (12 instances): `status = ok`, `raw_error = 0.167256`, `failures = 0`, `max_wall_s = 6.352 s` (exact match to sweep `0.1673`).
- `public` (48 instances): `status = ok`, `raw_error = 0.175955`, `failures = 0`, `max_wall_s = 10.758 s` (exact match to sweep `0.1760`).
