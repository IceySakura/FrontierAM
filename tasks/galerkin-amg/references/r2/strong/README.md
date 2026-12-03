# `galerkin-amg` v2 Strong Human Reference (`r2/strong`: `#34 Port6_Broad`)

## Overview

This directory contains the frozen strong human-literature AMG reference (`r2/strong`, configuration `#34 Port6_Broad`) for `galerkin-amg` v2, selected strictly by the pre-registered public-only protocol in `../SELECTION.md` (sections 2–5). All algorithmic components come exclusively from published human algebraic multigrid (AMG) literature, implemented self-contained in pure Python + NumPy + SciPy (`solve.py`), with single-threaded BLAS (`run.sh`).

## Method & Published Literature

`Port6_Broad` constructs a 6-member portfolio spanning four complementary classical and aggregation-based AMG paradigms, verifies strict Galerkin legality ($A_{\ell+1} = \frac{1}{2}(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top)$, $n_L \le 24$, $A_L \succ 0$, $\gamma_{\mathrm{cycle}} \le \Gamma_{\max}$), and selects per instance the hierarchy minimizing $\hat{\kappa}(ZA)$ estimated by full $A$-reorthogonalized Lanczos (`max_iters = 50`, `tol = 2e-3`, `seed = 12345`, using mathematically equivalent dense triangular inverses on coarse levels $n_\ell \le 128$, with an `11.5 s` cumulative time cutoff once at least one valid hierarchy is available):

1. **`RS1_exti_EM_cf_w100`** (Classical Ruge–Stüben + `ext+i` + EM + `[C,F]` SSOR):
   - Ruge–Stüben first-pass coarsening (`RS1`, $\theta = 0.25$; Ruge & Stüben, *SIAM* 1987; Stüben, *JCAM* 128, 2001).
   - Distance-2 `ext+i` interpolation ($\tau_{\mathrm{tr}} = 0.10$, `p_max` = 3 lean / 5 standard; De Sterck, Falgout, Nolting & Yang, *NLAA* 15, 2008).
   - Scale-invariant Chebyshev-accelerated constrained energy minimization (`EM`, $m = 5$ steps on $[0.20\hat{\rho}, 1.02\hat{\rho}]$, preserving $P\mathbf{1}_c = P^{(0)}\mathbf{1}_c$ and $P_{CC}=I_C$; Wan, Chan & Smith, *SISC* 21, 2000; Olson, Schroder & Tuminaro, *NLAA* 18, 2011 §3.3).
   - `[C, F]` strong-connection RCM-ordered SSOR ($\omega = 1.00$; Cuthill & McKee 1969; George 1971; Falgout & Vassilevski 2004), scheduled with `w_fine_then_sweeps` (`max_nu = 4`; Notay *SISC* 2010).
2. **`PMIS_t25_exti_EM_cf`** (PMIS + `ext+i` + EM + `[C,F]` SSOR):
   - Parallel Modified Independent Set coarsening on $S \cup S^\top$ ($\theta = 0.25$; De Sterck, Yang & Heys, *SIMAX* 27, 2006) + `ext+i` + EM ($m = 5$, `p_max` = 3 / 6) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$) + `w_fine_then_sweeps`.
3. **`Agg2_RS_exti_EM_cf`** (Two-stage aggressive RS1 + `ext+i` + EM):
   - Level-0 two-stage aggressive RS1 coarsening ($P = \mathrm{trunc}(P^{(1)} P^{(2)})$; Yang, *NLAA* 17, 2010) + coarse RS1 + `ext+i` + EM ($m = 5$, `p_max` = 4 / 6) + `[C,F]` strong-RCM SSOR ($\omega = 1.00$) + `sweeps_fine_then_w`.
4. **`Elim4_PMIS_exti_EM`** (Level-0 exact independent-set Schur elimination + PMIS + `ext+i` + EM):
   - Level-0 maximal independent set elimination of degree $\le 4$ vertices with exact Schur prolongator $P_0 = [-D_{FF}^{-1} A_{FC}; I_C]$ when $|F| \ge 0.15n$, $\mathrm{nnz}(A_1)/\mathrm{nnz}(A_0) \le 1.05$, and exact budget margin holds (Livne & Brandt, *SISC* 34, 2012 §3.1; MacLachlan & Saad, *SISC* 29, 2007; Saad & Suchomel, *NLAA* 9, 2002), fixed `[C,F]` SSOR ($\omega = 1.00, \nu = 1$) on exact-elimination levels, followed by PMIS ($\theta = 0.25$) + `ext+i` + EM ($m = 5$, `p_max` = 3 / 6) + `w_fine_then_sweeps`.
5. **`SA_EM_t08_ssor115`** (Filtered-matrix SA-AMG + EM):
   - Symmetric SOC ($\theta = 0.08$) size-bounded hub-safe MIS aggregation (`max_agg = 6`), filtered-matrix damped Jacobi prolongator smoothing (Vaněk, Mandel & Brezina, *Computing* 56, 1996) + EM ($m = 5$, `max_row` = 3 / 5) + `strong_rcm` SSOR ($\omega = 1.15$) + `w_fine_then_sweeps`.
6. **`LAMG_EM_K6_ssor115`** (Enhanced LAMG + EM):
   - $K = 6$ smooth test vectors via $\nu_{\mathrm{tv}} = 5$ sweeps of `strong_rcm`-ordered SSOR on $Ax=0$, hub-protected cosine-squared affinity aggregation ($\tau_{\mathrm{soc}} = 0.08$, `max_agg = 4`; Livne & Brandt, *SISC* 34, 2012) + filtered-matrix pattern + EM ($m = 5$, `max_row` = 3 / 5) + `strong_rcm` SSOR ($\omega = 1.15$) + `w_fine_then_sweeps`.

Each level enforces budget-aware truncation tightening and includes a double/triple-pairwise aggregation fallback to guarantee 0 failures across arbitrary SWCDDM inputs.

## Selection Evidence (60 Public Instances: 12 `samples` + 48 `public`)

All 21 pre-registered candidates across Tiers 1–4 and both `r1` anchors were evaluated on the 60 public instances (see `../SELECTION.md` Section 6 for the complete table):

| Reference / Candidate | $E_{60}$ | $E_{\text{samples}}$ | $E_{\text{public}}$ | Failures | Max Solve Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Anchor_Weak_UA_L1Jac` (`r1/weak`) | `1.6817` | `1.5836` | `1.7062` | 0 | 0.33 s |
| `Anchor_R1_Strong` (`r1/strong`) | `0.6595` | `0.6267` | `0.6677` | 0 | 0.72 s |
| Best single method (`#5 RS1_t35_exti_EM_cf`) | `0.2893` | `0.2803` | `0.2916` | 0 | 0.77 s |
| Runner-up (`#33 Port4_Core`) | `0.2549` | `0.2052` | `0.2673` | 0 | 6.85 s |
| **Selected (`#34 Port6_Broad`, frozen here)** | **`0.2243`** | **`0.1863`** | **`0.2338`** | **0** | **10.20 s** |

Per-family means of `#34 Port6_Broad` on the 60 public instances:
- `aniso_swirl_2d`: `0.078`
- `cutcell_neumann_2d`: `0.151`
- `jump_coeff_3d`: `0.158`
- `spe10_channel_2d`: `0.172`
- `stretched_graded_2d`: `0.241`
- `swcddm_hubs_graph`: `0.546`
