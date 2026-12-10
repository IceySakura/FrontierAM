# r3 strong reference: redistributed proximal bundle

This is the known-curvature specialization of Hare and Sagastizábal's
[Redistributed Proximal Bundle Method](https://doi.org/10.1137/090754595)
(SIAM J. Optim. 20(4), 2442–2473, 2010, Algorithm 1), with safeguarded
serious/null-step proximity control in the lineage of
[Kiwiel (Math. Program. 46, 105–122, 1990)](https://doi.org/10.1007/BF01585731).
The oracle already supplies a valid $\rho$, so there is no need to estimate the
convexification parameter online.

At center $c$, a reply $(p_i,f_i,g_i)$ defines a tangent to
$y\mapsto f(y)+\rho\|y-c\|^2/2$. In displacement coordinates $s=y-c$,
the bundle model, relative to $f(c)$, is $M_c(s)=\max_i(b_i+a_i^\top s)$ with
$d_i=p_i-c$, $a_i=g_i+\rho d_i$, and
$b_i=f_i-f(c)-g_i^\top d_i-\rho\|d_i\|^2/2$. The trial minimizes
$M_c(s)+u\|s\|^2/2$. The predicted reduction in $f$ is
$\rho\|s\|^2/2-M_c(s)$, evaluated in its equivalent dual-aggregate form.

The simplex dual is solved by a warm-started working-set method, with SVD
restricted solves, boundary pivots, and a primal–dual gap test. Near
degeneracy the numerical fallback uses exact pairwise line searches. Every
cut is retained (at most $T$), and the previous aggregate multipliers provide
the next QP's feasible starting point. The aggregate also bounds the gap of
the scored Moreau subproblem, allowing a numerical stationarity stop without
another query. At budget exhaustion the solver returns the lowest-value
point it has queried.

## Public tuning on the original v1 samples

One parameter set is used on every instance. The chosen values are:

- Fixed convexification $\rho$; initial model weight $1.2\rho$, bounded in
  $[0.001\rho,20\rho]$. The total proximal weight on the original objective
  is $\rho+u$.
- Accept a serious step at an actual-to-predicted reduction ratio of at
  least `0.15`; multiply $u$ by `0.8` on agreement of `0.75` or better.
- Keep $u$ unchanged on ordinary null steps. Double it only when the
  objective increase exceeds `0.5 * max(Delta, predicted reduction)`.
- Retain the full bundle. The normalized QP gap target and Moreau-gap stop
  tolerance are `2e-14` (with the value-relative scaling in the code).

Public sweeps compared empirical versus fixed convexification, initial
weights from `0.03` to `3.0` times $\rho$, serious thresholds from `0.01` to
`0.20`, good-agreement thresholds from `0.05` to `0.75`, shrink factors from
`0.20` to `0.85`, and rise thresholds from `0.10` to `2.0` plus no null-step
growth. We also tested keeping the last 12 or 24 cuts plus the active face
and center. Several fixed-$\rho$ settings reached the floor at the official
budgets; the tie-breaker was the 48-call replay of the 12 tight samples.
The selected setting reached the floor on all 12 even at that shorter budget.

The main fix was to rebuild each cut's slope **and** intercept when the
center moves. r2 downshifted the new intercept but transported old cuts as
plain affine cuts, so its predicted decrease could be invalid. r2 also hit
its $200\rho$ proximity cap on both tight `shallow_basin` cases (54 and 51
null steps), whereas ordinary nulls now refine the model without shortening
the step. In the first controlled replay, using the supplied $\rho$ in the
new bundle instead of estimating curvature dropped $E$ from `0.2234` to
`0.0000` with the rest of the controls held fixed.

## Result before instance hardening

`python3 workspace/tools/local_eval.py <absolute-path-to-r3/prox_bundle>` from
`versions/v1` measured **public raw $E=0.0000$** on the original 24 cases.
All six families hit the error floor, which made those samples unsuitable
for calibrating this reference. The solver and tuning parameters were
frozen before hardening; see the [task README](../../../README.md) for the
new sample measurements.

The solver reads only `d`, `T`, `rho`, `G`, `Delta`, and the oracle's value
and gradient replies. `Delta` scales the exceptional-rise test; it is not
used to infer a target value. The solver does not use identifiers, family
labels, components, optimum values, or any data files. An independent
protocol replay stripped all unused init fields and denied filesystem,
network, and subprocess operations during solver execution. It also checked
that each of the 24 per-case errors was exactly zero. Across 1,200 randomized
QP tests including rank-deficient cases, the largest relative primal–dual
gap was $2.3\times10^{-13}$.

The benchmark calibrates program scores on locally measured anchors $U$
(weak) and $W$ (strong): $0$ for $E\ge U$, $50(U-E)/(U-W)$ for
$W\le E<U$, and $100-50E/W$ for $E<W$. The public error floor is a raw
measurement; the calibrated strong reference is the 50/100 anchor.
