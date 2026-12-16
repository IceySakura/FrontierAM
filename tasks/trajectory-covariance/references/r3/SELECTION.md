# r3 — pre-specified public selection protocol

This is the plan **before fitting or scoring anything**. Use only v2's public
150 cases. No private run, previous scores, submissions or review notes.
`poisson/` must stand alone. Its estimator takes just a numeric trajectory;
paths are I/O only. No model names, dimension/length classes, seeds, reference
matrices, case-specific parameters, or data retained between calls. The public
manifest's `parent`, `model` and `length` are for grouping and scoring only.

## Statistical basis

* Huang & Mao, [Variational formulas of asymptotic variance for general
  discrete-time Markov chains](https://doi.org/10.3150/21-BEJ1458), (1.1–1.2):
  solve `(I-P)u=f` on centered functions; the variance is
  `2<f,u> - <f,f>`. Polarize for a vector. Use a Galerkin approximation;
  not a claim that the observation alone is always a Markov chain.
* Wu et al., [Variational Koopman models](https://doi.org/10.1063/1.4979344),
  (12–15): lagged feature cross-products, including estimates averaging
  forward and reversed pairs. For the reversible projection, pair covariance
  `C` and half mean increment outer product `D` give `2 C D^-1 C - C` on
  the linear dictionary. For a detectable circulation retain the skew part
  `A` of the lag-one moment, taking `C(D-A)^-1 C + transpose - C`.
* [Ledoit & Wolf (2004)](https://doi.org/10.1016/S0047-259X(03)00096-4)
  motivates shrinking estimated spectral dispersion by comparing it with
  estimated noise. Their i.i.d. covariance formula is **not** applied as if
  the trajectory were independent. We estimate noise from consecutive blocks
  of the *paired moments*, then propagate it through the resolvent.
* [Andrews & Monahan (1992)](https://doi.org/10.2307/2951574):
  VAR-filtered residual kernel HAC with recoloring. Compare a quadratic
  spectral (QS) residual correction with an enlarged Poisson dictionary.
  The speed-scaled bandwidth, positive-part shrinkage, block-based risk
  adjustment, feature choices and combinations below are r3 heuristics,
  not formulas or guarantees attributed to those papers.

## Fixed budget

Whiten the centered observations by `C` using the two endpoints of each
transition, then diagonalize `D` to speeds `q`. Use 16–96 consecutive blocks,
target size `8 + 8/min(q)` pairs. Downweight the skew term if its squared
norm is explained by block noise. Fade reversible corrections out when
circulation dominates the noise. Symmetrize and PSD-project outputs.

1. When distinct rows `K <= 768` and there are at least `2 K` runs of
   successive identical observations (i.e., revisits beyond mere holding),
   use indicator features. Solve the reversible empirical graph Poisson
   problem with an independent stationary restart of probability `b/(M-1+b)`,
   `b` in **0, 4, 16, 64**. Mix the result with the linear projection at
   graph weights **1, .75, .5**, also try the linear projection alone.
   Cross with relative-risk strengths **0, .5, 1**: 39 configurations.
2. Otherwise use continuous features. Cross:
   * speed pooling: **none, global, local, hybrid**. Work on
     `s=log(q/(2-q))`. Global uses a noise-to-spread ratio in the traceless
     part; local uses regularized pairwise inverse spectral gaps; hybrid
     interpolates between common-speed and local correction using observed
     dispersion. Scale by the block regression of relative matrix error on
     speed error, not a fixed variance target.
   * relative-risk strength **0, .5, 1, 2**. In the speed basis estimate
     row energies `v_i` of the block fluctuations of the relative linear
     resolvent. Apply diagonal congruence by `1/sqrt(1+strength*v_i)`.
     Rationale: for unbiased scalar relative error with variance `v`,
     squared risk is minimized by multiplying the estimate by `1/(1+v)`.
   * tail correction: **linear only, noise-adjusted Galerkin, half Galerkin,
     full Galerkin, QS spectrum, QS trace**. Galerkin adds residualized
     quadratics and radial cubics through the Schur complement. QS uses
     `1.3221 M^(1/5) max(1, median((2-q)/q))^(4/5)`, capped at `M/10`,
     to grow the bandwidth in units of a typical correlation time.
     Shrink positive excess over the white residual null either spectrally
     or as a common relative trace. Total 96 configurations.

The two disjoint feature regimes have additive contributions to the loss.
Score up to 39 + 96 estimates, not thousands of duplicate fits, sharing only
within-case sufficient statistics. At inference compute the chosen estimate
only. No adaptive search beyond this grid.

## Selection, validation and comparisons

* Check that the 30 parents each have the five distinct prefixes and each
  of six strata has five parents. Sort parent keys within stratum; fold `j`
  holds out the `j`th parent **with all its prefixes**, in every stratum.
  Never use a key for prediction. Average the five errors per parent, then
  parents within stratum, then the six strata. This is exactly the equal
  mean over the 30 model-length cells on this balanced set.
* In each 24-parent training set, minimize the mean contribution of each
  feature regime (zero contribution on other inputs). Exclude invalid
  candidates. Prefer the first configuration in the order above if within
  **0.25 paired parent standard errors** of the minimum, using the SE of
  the mean differences over parents. Continuous tie order: tail, pooling,
  risk. Recurrent tie order: decreasing graph weight, restart, risk.
  Score the resulting pair on the six untouched parents. Pool held-out
  predictions, and repeat training once on all 30 parents to freeze the
  standalone program. Report grouped out-of-fold (OOF) and refit separately.
  Also report parent-paired differences vs r2; do not treat prefixes as
  independent replicates or use OOF to modify the grid.
* Run the original r1 OBM (`mcmcse` 1.5-0) and r2 VAR-AIC-PSD in fresh
  processes on this host. Include r1 VAR(1) as a diagnostic. If R or the
  exact package is unavailable, label this explicitly, provide a separate
  reproduction of the public package's OBM equations where possible,
  and do not claim a measured original OBM score. No imported anchor numbers.
* Use one non-priority pinned grade lease, nice 19, 2 GiB, single-thread BLAS,
  no parallel jobs. Limit the whole comparison to approximately 1,200 core
  seconds. Check the frozen candidate on **three fresh-process passes of all
  150 inputs**, including startup, I/O, 5 s hard and 4 s target per case.
  Verify determinism and output contract. Report failures, peaks and measured
  wall times. Recommend only if valid throughout, within target, and both
  refit and grouped OOF improve over r2.
* Raw error is the Frobenius norm of the reference-whitened difference,
  invalid case `sqrt(d)`, aggregated once as above. With measured `U=OBM`,
  `W=r2`, report `L` and score out of 100:
  `0` if `L>=U`; `50(U-L)/(U-W)` if `W<=L<U`; `100-50L/W` if `L<W`.
  The strong reference is 50. Infrastructure failures are unmeasured.
  This is a public comparison only, not a change of anchors.
