# Selection Rules — blackbox-cubature v4-r2 Strong Reference

## Objective and Constraints

- **Evaluation dataset**: The 152 public `blackbox-cubature` v4 cases (24 samples + 128 held-out feedback cases; 38 public cases per dimension `d in {2, 3, 5, 8}`), evaluated exclusively through `var/raw/cubature-v4-r2/kit/eval.sh` inside the task image `frontieram-blackbox-cubature:amd64-v5-r1` on one CPU core.
- **Selection objective**: For each dimension `d in {2, 3, 5, 8}` independently, select the eligible configuration with the lowest mean clipped error `e` over that dimension's 38 public cases (6 samples + 32 feedback), where
  `e = clip(log10(|estimate - exact| / |exact|), -15, 0)`,
  and any failure, non-finite result, or budget violation counts as `e = 0`.
- **Tie-breaking**: If two eligible configurations are within `1e-6` in mean clipped `e`, prefer lower `max_s`, then simpler implementation.
- **Resource and eligibility constraints** (must hold for a configuration to be eligible):
  1. At most `2048` total oracle evaluations per case, with all points finite and inside `[0, 1]^d`; in `main()` JSON Lines protocol, query batches of at most `512` points.
  2. `failures == 0` and `budget_violations == 0` on all 152 public cases.
  3. Wall-clock time `max_s <= 24.0` seconds per case on 1 CPU core (0.8× the 30 s limit).
  4. Strictly deterministic given `(dimension, budget, seed)` from the `init` message; configuration fixed per dimension and independent of machine speed.
  5. Runtime limited to Python 3 standard library, NumPy, SciPy, and packages already used by the existing `v4` reference in the task image (QMCPy, `FRONTIS_PCUBATURE_LIB`).
  6. Only human-literature methods with documented citations; never delete earlier rules or evaluation records.

---

## Rule v1 (2026-12-03 08:55 UTC): Initial Candidate Space

All methods are deterministic given `(d, budget, seed)` and gracefully handle all four dimensions `d in {2, 3, 5, 8}` within `budget = 2048`.

### Family 0 — Existing `v4` Baselines (12 configurations)
Exact implementations from `tasks/blackbox-cubature/references/v4/source/reference.py`:
- `pcubature` — p-adaptive Clenshaw-Curtis cubature (S. G. Johnson's `cubature` library)
- `hcubature` — h-adaptive Genz-Malik (1980) degree-7/5 cubature
- `gauss-tensor` — tensor-product Gauss-Legendre rule with `floor(budget^(1/d))` nodes per axis
- `dnb2` — Owen-scrambled base-2 digital net (Sobol' with LMS + digital shift, QMCPy)
- `lattice` — randomly shifted rank-1 lattice (QMCPy)
- `lattice-baker` — randomly shifted rank-1 lattice with Baker's tent transform (Hickernell 2002)
- `halton` — randomized Halton sequence (QMCPy)
- `qreg-1`, `qreg-2`, `qreg-3`, `qreg-4`, `qreg-cv` — quasi-regression with total-degree tensor Legendre polynomials on `dnb2` (Owen 1992; Glasserman 2004 §4.1)

### Family 1 — Higher-Order, Periodized, and Median QMC (10 configurations)
- `ho-dnb2-a2`, `ho-dnb2-a3` — Dick (2008) higher-order interlaced scrambled Sobol' digital net with interlacing factor `alpha in {2, 3}`
- `lattice-sin1`, `lattice-sin2`, `lattice-poly3` — randomly shifted rank-1 lattice with smooth periodizing transforms: Sidi `sin^1` (`(1 - cos(pi u))/2`), Sidi `sin^2` (`u - sin(2 pi u)/(2 pi)`) (Sidi 1993), and Korobov cubic polynomial (`3u^2 - 2u^3`) (Korobov 1963; Laurie 1996)
- `med-lattice-baker-r15`, `med-lattice-sin1-r15`, `med-lattice-sin2-r15` — construction-free Median-of-Means randomized rank-1 lattice rules (Goda & L'Ecuyer 2022), `R = 15` independent random lattices of `n = 128` points (`1920 <= 2048`)
- `med-rnet-r15`, `med-rnet-r7` — Median-of-Means completely random digital nets over `F_2` (Pan & Owen 2023), `(R, n) in {(15, 128), (7, 256)}`

### Family 2 — h-Adaptive and hp-Adaptive Cubature (14 configurations)
- `gk-h-k{m}-{split}` — h-adaptive tensor-product Gauss-Kronrod `(G_k, K_{2k+1})` cubature (Laurie 1997; Shampine 2008), binary subdivision with parent-child error safeguard; if `m^d > budget`, falls back to largest odd Kronrod order `m'` with `(m')^d <= budget` (or `dnb2` if `3^d > budget`):
  - `m in {3, 5, 7, 9, 11, 15}` × `split in {dir, max}` (where `dir` = magnitude of integrated directional Kronrod difference `e_j`, `max` = L1 mean of slice-wise directional Kronrod differences) — 8 primary combinations: `gk-h-k3-dir`, `gk-h-k5-dir`, `gk-h-k7-dir`, `gk-h-k9-dir`, `gk-h-k11-dir`, `gk-h-k15-dir`, `gk-h-k7-max`, `gk-h-k11-max`
- `dcuhre-gm7` — enhanced Genz-Malik degree-7/5 h-adaptive cubature with Berntsen, Espelid & Genz (1991) multi-level embedded error estimator and parent-child error safeguard
- `stroud-h5` — h-adaptive Stroud (1971) `C_n: 5-2` degree-5/3 cubature (`2d^2 + 1` points per subregion)
- `hp-gp-t015`, `hp-gp-t030`, `hp-cc-t015`, `hp-cc-t030` — anisotropic hp-adaptive nested Gauss-Patterson (`gp`) and Clenshaw-Curtis (`cc`) cubature (Gui & Babuška 1986; Gonnet 2010), smoothness decay threshold `tau in {0.15, 0.30}`

### Family 3 — Dimension-Adaptive and Spatially Adaptive Sparse Grids (10 configurations)
- `sg-{rule}-{ind}-w{w}` — Gerstner & Griebel (2003) dimension-adaptive generalized sparse grid with admissible multi-index set:
  - `rule in {gp, cc, leja, trap}`: nested Gauss-Patterson (Patterson 1968), nested Clenshaw-Curtis (Novak & Ritter 1999), symmetric linear-growth R-Leja (Narayan & Jakeman 2014; Chkifa et al. 2013), nested piecewise-linear hat/trapezoidal rule (Bungartz & Griebel 2004)
  - `ind in {int, surp}`: scalar integral difference `|Delta_k I|` (Gerstner & Griebel 2003) vs L1 hierarchical interpolation surplus (Klimke & Wohlmuth 2005)
  - `w in {0.9, 1.0}` (1.0 = profit `error / cost`, 0.9 = hybrid work-error blend):
  - Grid: `sg-gp-int-w10`, `sg-gp-surp-w10`, `sg-gp-surp-w09`, `sg-cc-surp-w10`, `sg-cc-surp-w09`, `sg-leja-surp-w10`, `sg-leja-surp-w09`, `sg-trap-surp-w10`
- `sasg-lin`, `sasg-modlin` — spatially adaptive hierarchical piecewise-linear sparse grids (standard and boundary-modified hat basis; Bungartz & Griebel 2004; Pflüger 2010)

### Family 4 — Regularized and Sparse Quasi-Regression Control Variates (10 configurations)
- `qreg-press-iso` — adaptive total-degree Legendre quasi-regression on `dnb2`, selecting both degree `p <= p_max(d)` (up to ~600–800 basis terms) and ridge penalty `lambda` via exact PRESS (LOO-CV)
- `qreg-ridge-iso-dnb2`, `qreg-ridge-hc-dnb2`, `qreg-ridge-hccos-dnb2`, `qreg-ridge-hc-ho2` — Sobolev-weighted Ridge quasi-regression (South et al. 2023; Portier & Segers 2019), tuning smoothness exponent `s in {0, 0.5, 1, 2, 3}` and `lambda` by exact PRESS (LOO-CV), with isotropic (`iso`), hyperbolic-cross/ANOVA Legendre (`hc`), or Legendre+Cosine (`hccos`) dictionaries on `dnb2` or Dick `alpha=2` interlaced net (`ho2`)
- `qreg-omp-hc-dnb2`, `qreg-omp-hccos-dnb2`, `qreg-omp-hc-ho2`, `qreg-omp-iso-dnb2`, `qreg-omp-cf-hc` — sparse Orthogonal Matching Pursuit quasi-regression with exact incremental modified LOO-CV (PRESS / `q2`) stopping (Blatman & Sudret 2011; Doostan & Owhadi 2011; Leluc, Portier & Segers 2021), plus 4-fold cross-fitted variant (`cf`)

### Family 5 — Kernel Quadrature / Bayesian Cubature (14 configurations)
All deterministic on scrambled Sobol' (`dnb2`) or shifted lattice (`lattice`), with exact closed-form kernel mean embeddings on `[0, 1]^d`; for `O(N^3)` GP kernels, hyperparameters are optimized by Type-II Maximum Marginal Likelihood (`L-BFGS-B` with analytical gradients) on the `N_sub = 384` Sobol' prefix and solved via Cholesky on all `N = 2048` points:
- `bq-fast-lattice-baker`, `bq-fast-lattice-sin1` — `O(N log N)` FFT automatic Bayesian cubature with shift-invariant Korobov Bernoulli kernel (`r in {1, 2, 3}`) on Baker / Sidi-`sin^1` periodized rank-1 lattice (Jagadeeswaran & Hickernell 2019)
- `bq-se-p0`, `bq-se-p2`, `bq-m52-p2`, `bq-m32-p2`, `bq-m12-p2` — Universal Kriging Bayesian cubature (O'Hagan 1991; Rasmussen & Williams 2006; Briol et al. 2019) with ARD product Gaussian (`se`) or Matérn (`m52`, `m32`, `m12`) kernels and constant (`p0`) or quadratic Legendre (`p2`) mean trend
- `bq-sob-r1`, `bq-sob-r2`, `bq-sob-r3`, `bq-sob-auto` — Wahba (1990) / Hickernell (1998) weighted mixed Sobolev spline kernel `prod_j (1 + gamma_j k_r(x_j, x'_j))` with MLE-tuned coordinate weights `gamma_j` and nugget (`auto` selects `r in {1, 2, 3}` by MLE)
- `bq-anova-se-p2`, `bq-anova-m52-p2`, `bq-anova-m32-p2` — Durrande, Ginsbourger & Roustant (2013) / Ginsbourger et al. (2016) centered ANOVA (1D + 2D + 3D + full product) composite kernel Bayesian cubature with ARD lengthscales, order weights, and quadratic Legendre trend
- `bq-select-mle`, `bq-select-loo` — multi-kernel model selection on the same 2048 Sobol' points choosing among `{anova-se, anova-m52, anova-m32, sob-r2, ard-se-p2}` by Type-II Marginal Log-Likelihood (`mle`) or exact LOO-CV MSE (`loo`) (Rasmussen & Williams 2006 Ch. 5; Rippa 1999)

### Family 6 — Two-Stage Control Variate + Neyman-Stratified QMC (2 configurations)
- `cv-strat-omp`, `cv-strat-anova` — Stage 1 (`1024` Sobol' points) fits surrogate (`qreg-omp-hc` or `bq-anova-m32-p2`) and computes LOO residuals; if residual variance is spatially concentrated (estimated Neyman gain > 1.25×), partitions `[0, 1]^d` via variance-minimizing recursive bisection (`MISER`-style; Press & Farrar 1990) into `16` strata and allocates Stage 2 (`1024` Sobol' points) by Neyman (1934) allocation to integrate the residual (Glasserman 2004 §4.3); otherwise extends the Sobol' net to `2048` points and refits globally.

Total Rule v1 candidate space: `12 + 10 + 14 + 10 + 10 + 16 + 2 = 74` configurations. All 74 Rule v1 configurations were evaluated (see `data/selection.jsonl`).

---

## Rule v2 (2026-12-03 11:24 UTC): Targeted Literature Additions

Motivated by Rule v1 public results (where Bayesian cubature dominated `d = 3, 5, 8`, `bq-select-loo` and `dcuhre-gm7` beat `gauss-tensor` on `d = 2` feedback cases while losing on smooth cases, `p = 0` trend beat `p = 2` at `d = 5, 8`, rougher Matérn ANOVA kernels won at `d = 5`, and Cosine-augmented Ridge won second place at `d = 8`), we append 24 additional human-literature configurations under the same resource constraints and selection objective:

### Family 2-v2 — Root-Probe hp-Adaptive Cubature (6 configurations)
- `hp-probe-dcuhre-t1e3`, `hp-probe-dcuhre-t1e4`, `hp-probe-dcuhre-t1e5` — Gui & Babuška (1986) / Gonnet (2010 `cquad`) two-phase hp-adaptive cubature: Stage 1 evaluates nested Gauss-Patterson (`15x15` at `d = 2`, `7x7x7` at `d = 3`; for `d >= 5`, runs `bq-anova-m32-p0`); if embedded relative error `< tau` (`1e-3`, `1e-4`, `1e-5`), continues anisotropic nested Gauss-Patterson p-refinement reusing Stage 1 points up to `budget = 2048`; otherwise switches to `dcuhre-gm7` on the remaining budget.
- `hp-probe-bq-t1e3`, `hp-probe-bq-t1e4`, `hp-probe-bq-t1e5` — same Stage 1 nested Gauss-Patterson probe and smooth p-refinement branch; if non-smooth (`>= tau`), evaluates remaining budget as scrambled Sobol' points and fits `bq-m52-p2` Universal Kriging Bayesian cubature on all `2048` combined scattered points (zero wasted evaluations; O'Hagan 1991; Briol et al. 2019).

### Family 5-v2 — Expanded Bayesian Cubature Kernels, Trends, Multi-Scale, Portfolio & Stacking (15 configurations)
- `bq-m72-p2`, `bq-m72-p0` — ARD product Matérn-7/2 (`C^3`, exact closed-form 1D mean embedding; Rasmussen & Williams 2006 §4.2.1) with quadratic (`p = 2`) and constant (`p = 0`) mean trend.
- `bq-m52-p0`, `bq-m52-p1`, `bq-m52-p4` — ARD product Matérn-5/2 with constant (`p = 0`), linear (`p = 1`), and degree-4 (`p = 4`, capped to `p = 2` if `comb(d+p,p) > 80`) Legendre trend.
- `bq-m32-p0`, `bq-m32-p1` — ARD product Matérn-3/2 with constant (`p = 0`) and linear (`p = 1`) trend.
- `bq-m52-p2-n512` — ARD product Matérn-5/2 (`p = 2`) with larger `N_sub = 512` (`2^9` Sobol' net) REML hyperparameter estimation.
- `bq-anova-m32-p0`, `bq-anova-m32-p1`, `bq-anova-m12-p0` — Durrande, Ginsbourger & Roustant (2013) centered ANOVA (1D+2D+3D+full) composite kernel with Matérn-3/2 (`p = 0, 1`) and Matérn-1/2 (`p = 0`).
- `bq-twoscale-p2` — Two-scale additive ARD composite kernel `w_long * SE(ell_long) + w_short * M32(ell_short)` with exact closed-form mean embedding (Rasmussen & Williams 2006 §4.2.4).
- `bq-port-loo`, `bq-port-mle` — Multi-kernel model selection on the same `2048` Sobol' points over the 6 complementary kernels `{ard-m52-p2, ard-m32-p0, ard-se-p2, anova-m32-p0, anova-m52-p2, anova-se-p2}` by exact Dubrule (1983) LOO-CV MSE (`loo`) or common-trend REML (`mle`).
- `bq-stack-loo` — Exact LOO-CV convex stacking (Breiman 1996; Yao et al. 2018) over the same 6 kernels, minimizing `||sum_m w_m e_LOO^{(m)}||_2^2` over the simplex on `n_val = 512` and combining full-`2048` integral estimates for kernels with `w_m > 0.02`.

### Family 4-v2 — Enhanced Trigonometric + Legendre Regularized Quasi-Regression (3 configurations)
- `qreg-ridge-hcfour-dnb2` — Hyperbolic-cross Legendre + orthonormal 1D/2D Fourier (`cos(2k pi x)`, `sin(2k pi x)`) + DCT (`cos(k pi x)`) Sobolev-weighted Ridge selected by exact PRESS (South et al. 2023).
- `qreg-ridge-hccos-wide` — Expanded hyperbolic-cross Legendre + 1D/2D Cosine basis with finer Sobolev smoothness grid `s in {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}`.
- `qreg-ridge-cos-dnb2` — Pure orthonormal tensor Cosine (DCT-II) hyperbolic-cross Sobolev-weighted Ridge selected by exact PRESS.

Total candidate space after Rule v2: `74 + 24 = 98` configurations. All 98 configurations were evaluated (see `data/selection.jsonl`).

---

## Rule v3 (2026-12-03 12:42 UTC): Final Targeted Refinements

Motivated by Rule v2 public results (where `hp-probe-bq-t1e3` reached `-5.2239` at `d = 2` because a `15x15` probe missed moderately oscillatory smooth cases like `feedback-d2-00` and `feedback-d2-25` where `31x31` Gauss-Patterson converges to machine precision; `bq-m72-p2` led single kernels at `d = 2`; `bq-m52-p2` led `d = 3`; `bq-anova-m32-p2` led `d = 5`; and `bq-port-mle` led `d = 8` at `-3.6480`), we append 12 final human-literature refinements under the same resource constraints and selection objective:

### Family 2-v3 — Two-Level Smoothness-Adaptive hp-Probe Cubature (6 configurations)
- `hp-gp31-dcuhre-t1e3`, `hp-gp31-dcuhre-t1e4`, `hp-gp31-dcuhre-t1e5` — Gui & Babuška (1986) / Gonnet (2010 `cquad`): at `d = 2`, evaluates nested `15x15` -> `31x31` Gauss-Patterson (`961` pts, degree 47); if `|I_31 - I_15| / max(|I_31|, 1e-12) < tau`, upgrades the axis with larger directional error to `63` (`1953` pts, degree 95×47); otherwise runs `dcuhre-gm7` on the remaining `1087` points (`63` boxes). At `d = 3`, runs `7x7x7` Gauss-Patterson probe (`tau_3 = 10 * tau`) with nested Gauss-Patterson refinement or `bq-m52-p2` on all `2048` combined points; at `d >= 5`, runs `bq-anova-m32-p2`.
- `hp-gp31-bq-t1e3`, `hp-gp31-bq-t1e4` — same `31x31` vs `15x15` Gauss-Patterson smoothness probe at `d = 2`, switching on rough cases to `bq-m72-p2` Universal Kriging Bayesian cubature on all `961 + 1087 = 2048` combined scattered points.
- `hp-probe-dcuhre-t1e2` — `15x15` vs `7x7` Gauss-Patterson probe with threshold `tau = 1e-2` and `dcuhre-gm7` rough branch.

### Family 5-v3 — Cubic Trend, Larger-Subsample ANOVA & Upgraded 6-Kernel Portfolio (6 configurations)
- `bq-m52-p3`, `bq-m72-p3`, `bq-anova-m32-p3` — ARD Matérn-5/2, ARD Matérn-7/2, and centered ANOVA Matérn-3/2 with cubic (`p = 3`) Legendre mean trend (capped to `p = 2` when `comb(d+p, p) > 80`).
- `bq-anova-m32-p2-n384` — centered ANOVA Matérn-3/2 (`p = 2`) with larger `N_sub = 384` REML hyperparameter estimation.
- `bq-port-mle-v2`, `bq-port-loo-v2` — 6-kernel portfolio `{ard-m52-p2, ard-m72-p2, ard-m32-p0, anova-m32-p2, anova-m52-p2, anova-se-p2}` selected on `n_val = 512` by common-trend REML (`mle`) or exact Dubrule LOO-CV MSE (`loo`).

Total candidate space after Rule v3: `98 + 12 = 110` configurations. All 110 configurations were evaluated (see `data/selection.jsonl`; `108` eligible, `2` disqualified with failures: `cv-strat-omp` and `cv-strat-anova`).

---

## Selection Result Summary (2026-12-04)

Applying the pre-registered per-dimension minimum mean clipped `e` objective over all 108 eligible configurations (`failures == 0`, `budget_violations == 0`, `max_s <= 24.0`):

| Dimension | Selected Method | Public Mean `e` (all) | Samples Mean `e` | Feedback Mean `e` | `max_s` (s) | `v4` Ref (`method`: mean `e`) | Gain vs `v4` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d = 2` | `gauss-tensor` | `-5.2816` | `-6.3674` | `-5.0781` | `0.009` | `gauss-tensor`: `-5.2816` | `+0.0000` |
| `d = 3` | `bq-m52-p2` | `-4.7304` | `-4.1065` | `-4.8474` | `2.270` | `gauss-tensor`: `-4.2023` | `+0.5281` |
| `d = 5` | `bq-anova-m32-p2` | `-3.4225` | `-4.0341` | `-3.3079` | `6.518` | `qreg-2`: `-3.2741` | `+0.1484` |
| `d = 8` | `bq-port-mle-v2` | `-3.6668` | `-4.1470` | `-3.5768` | `8.538` | `qreg-3`: `-3.4951` | `+0.1717` |

Tie-breaking note for `d = 5`: `bq-anova-m32-p2` and the five Rule v3 `hp-gp31-*` configurations execute identical code on `d >= 5` and achieved identical `mean_e['5'] = -3.422543`; by the simplicity tie-breaker, the canonical method `bq-anova-m32-p2` is selected.

Final `CONFIG` frozen in `source/reference.py`:
`{'2': 'gauss-tensor', '3': 'bq-m52-p2', '5': 'bq-anova-m32-p2', '8': 'bq-port-mle-v2'}`.



