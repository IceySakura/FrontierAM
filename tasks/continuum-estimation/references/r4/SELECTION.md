# Continuum estimation r4 — public selection protocol

Round 1, fixed before any sweep (2026-12-16). Candidate only; no change to
either task. The two experiments are separate. The code and grid are the
same, not the fitted choice or the observations used to make it.

## Human methods and adaptation

* A. Sidi, *Practical Extrapolation Methods* (Cambridge, 2003): generalized
  Richardson extrapolation using asymptotic sequences of powers and powers
  times logarithms. Ordinary Taylor, even Euler–Maclaurin, and a singular
  leading power with an even background are useful distinct hypotheses.
* C. J. Oates, T. Karvonen, A. L. Teckentrup, M. Strocchi and S. A. Niederer,
  *Probabilistic Richardson Extrapolation*, JRSS B (2024): infer the constant
  limit under a vanishing nonstationary Gaussian process discrepancy. Here use
  a finite power-series feature covariance instead of the stationary residual
  kernels in r3. J. O. Berger, V. De Oliveira and B. Sansó, *Objective Bayesian
  Analysis of Spatially Correlated Data*, JASA (2001): integrating a linear
  trend and scale in Gaussian prediction. Here the prior is flat on the
  intercept and log scale, with **proper discrete** shape priors, not a
  reference-prior claim for correlation parameters.
* J. A. Hoeting et al., *Bayesian Model Averaging: A Tutorial*, Statistical
  Science (1999). Average across basis, exponent and coefficient-scale
  hypotheses. The finite dictionaries, prior sensitivity grid, adaptive
  numerical integration and approximate log-loss decision are engineering
  choices for this task, not claimed to be recipes from the papers.
* Control: invoke `references/r3/source/reference.py` unchanged with its
  frozen GRE grid (fine/smooth/log16/ML, 1e-8 nugget). No historical numbers.

## Round 1: shared, pre-specified candidate grid

Sort, put `u=x/max(x)` and center/scale y using only the observations.
Hypothesis `y=t + sigma F a`, with independent standard normal coefficients.
For `k=1,...,8`, use scale `h^k` for correction k. Always start with `u^p`.

* I: integer p=1,...,6, corrections `u^(p+kq)`, q=1,2.
* F: continuous p, same q and corrections.
* E: continuous p with `u^(2k)` background, alone or interlaced with
  `u^(p+k)` (first four pairs). Equal prior on the two.
* L: add `0.5 u^p log(u)` to a regular q=1 ladder; p integer or
  continuous with equal prior. Use independent noise features with standard
  deviation `max(1e-14, 2e-15 max(1,max|y|)/range(y))` in normalized units
  to protect nearly dependent rows. Very small variation falls back to the
  finest observation.

Continuous p is uniform on [1/8,41/8]; start with 80 midpoint cells,
subdivide the eight highest likelihood cells per basis/scale into eight
children, six rounds deep, using actual leaf widths, not extra votes for
refined nodes. Use `h=2^k`, k=-10,...,0, plus 1.4. Compute the flat-intercept,
log-scale integrated likelihood from QR on adjacent differences and the
finest value, and the conditional location and Student scale at zero.

Sweep all combinations of:

1. I:F:E:L masses `1:0:0:0`, `1:1:0:0`, `2:1:1:0`, `2:1:1:1`,
   `6:1:1:1`, `1:2:2:1`, `0:1:1:1`.
2. Integer ladder weights flat, or classical (`4,1,1,3,1/4,1/4` for q=1;
   `1,4,1/2,2,1/4,1` for q=2); L integer uses the q=1 weights. F q uniform.
3. Scale mass uniform on grid, proportional to `sqrt(h)`, or proportional to
   `exp(-0.5*(log2(h/0.125)/2)^2)`.
4. Integrated likelihood raised to power 0.8, 1, 1.3 before normalizing.
5. Report mixture mean, weighted median of locations, or minimize approximate
   expected log absolute error. For the latter use Cauchy smoothing by half
   the Student scale with a small numerical floor, 513 stratified posterior
   quantiles in location order and multistart reweighted least squares.

378 grid labels (some coincide when a group has zero weight) plus the control.
All settings are global. There is no fitting to case identities, grid
identifiers, generators, archived predictions, or nonpublic data.

## Data, selection and budget

* v2: `versions/v2/data/{samples,public}` 8+128; v3 proposal:
  `var/raw/experiment-variants/continuum-estimation-v3/{samples,feedback}`
  24+144. Only each split's `*/input.json` and `*/truth.json`. No pooling,
  transfer of chosen settings or choice using the other experiment.
* Per experiment, use `R=12+mean(log10(clip(abs(z-t)/max(1,abs(t)),
  1e-12,1)))`, smaller is better, equal weight per observation. Reject a
  candidate with any invalid output or exceeding the 48 s per-invocation
  development limit. Minimize R, break exact ties by grid order, keeping r3
  unless strictly improved. Record all aggregate results and the paired
  differences to the freshly rerun control. These are **selection** errors,
  not independent validation or official scores. Any subsequent round needs
  an addendum here **before** running it and must compare with the incumbent.
* One pinned, single-thread dev lease at a time, 2 GiB. Share QR and
  posterior calculations across candidate labels. Target <15 CPU minutes
  total, stop before 25 CPU minutes. Check the selected stand-alone program
  including process startup on public inputs, via the same lease. Freeze v2
  in `source/`, v3 in `source-v3/` if improved. No activation, regrading or
  changes outside r4.

## Round 2 addendum — before the round 2 sweep

Round 1 improved on r3 on each public experiment. One limitation of the
independent-coefficient dictionary is that many asymptotic expansions have
strong **correlations** between successive terms. In particular a generic
power tail in a convergent sum has a Bernoulli correction, and a shift in
the effective inverse resolution makes all powers covary. Add these two
structured local bases, retaining the same scoring, per-version separation
and total compute budget:

* **EM**: the Euler–Maclaurin expansion for a power tail, e.g. NIST DLMF
  [§2.10(i)](https://dlmf.nist.gov/2.10.i) and
  [Eq. 25.11.43](https://dlmf.nist.gov/25.11.E43). Use
  `g = u^p [1 - p z/2 + sum B_k (p)_k z^k/k!]`, `z=s u`,
  `k=2,4,6,8`, where `(p)_k` is a rising factorial. Include the size of
  the next (k=10) term as an independent remainder feature. This is a
  truncated smooth expansion, not exact summation.
* **Shift**: a Richardson expansion in the shifted reciprocal coordinate,
  `g = (u/(1 + s u/2))^p`. Compare the use of shifted inverse powers
  `1/(n+beta)` in E. J. Weniger, *Nonlinear sequence transformations for
  the acceleration of convergence and the summation of divergent series*
  (1989). No integer grid assumption, rounding of levels or scale
  identification: p in [1/8,41/8] and s in [-1/2,1/2] are continuous
  shape parameters for **all** inputs.
* Estimate p and s by variable projection (G. H. Golub and V. Pereyra,
  *The differentiation of pseudo-inverses and nonlinear least squares
  problems whose variables separate*, SIAM J. Numer. Anal., 1973).
  Project out the amplitude from adjacent differences, weighting by
  `1/max(|normalized difference|,1e-6)`. Initialize by a rectangular
  41 × 17 grid and use bounded Gauss–Newton refinement. Form the local
  features `g, 5 g_p/sqrt(2 pi), g_s/sqrt(2 pi)` plus smooth discrepancy
  `eta u^(p+3)` and the same numerical noise. Derivative scales match the
  density at the center of a Gaussian to the uniform shape density.
  This local linearization and data-dependent basis produce an empirical
  model weight, not an exact marginal likelihood for the nonlinear model.

For **each** version, take only that version's round 1 selected configuration
as the incumbent. Keep its prior over I,F,E,L, integer weights and scale
prior. Add `EM`, `Shift`, or their equal mixture at odds
`{1/32, 1/8, 1/2, 2}` relative to the whole normalized old dictionary,
`eta` in `{1e-11, 1e-6, 1e-3}`; use beta in `{incumbent beta, 1}` and
action in `{median, log}`. 144 configurations plus the unaltered round 1
incumbent and freshly rerun r3. Keep the incumbent on ties. This is the
last planned round; results are still public selection errors.

## Independent v4-coupled distribution (2026-12-16, before its first sweep)

This is an operator rerun of the original human-method grids and unchanged
solver, not an extension of the candidate algorithms. The fixed v2 configuration
was already evaluated for accuracy on the new feedback set; no pilot was
consulted to choose the grid. Use **only** `continuum-estimation-v4-coupled`
samples (24) and feedback (144). Evaluate all 378 round-1 settings and the
same 144 round-2 additions around the round-1 winner. Retain the round-1
winner and both pre-existing frozen public configurations (v2 and v3) as
additional round-2 options. Keep the existing v2 setting for a tie within
1e-10 of the best, otherwise use the first minimum. The former r3 control
must be beaten. Count grid labels separately from unique configurations.

Use the same error, resource bounds and source as above. Check every
selected prediction in a new process and measure the unchanged first-order
Richardson reference alongside it. Compare aggregate public error to the
rerun v2 r4 setting on the same 168 examples, not to a historical anchor.
Keep the selected configuration outside `source/` and `source-v3/`.
The data-only frozen-panel replay always uses the incumbent v2 r4, never
the retuned configuration. Independent validation of the latter is separate.
