# Continuum estimation from positive discretization levels

A deterministic numerical calculation gives approximations `y` at positive
discretization levels `x`; the task is to estimate the limit `t` as `x -> 0`.

## Usage

```
/bin/sh /workspace/submission/run.sh
```

The script reads `/workspace/inputs/input.json` and writes
`/workspace/result/output.json` containing `{"estimate": <number>}`.
For local development it also accepts `INPUT` and `OUTPUT` environment
variables; with no arguments it uses the paths above.

No build step and no network access are needed.  The only dependency is NumPy;
the numerical runtime supplied with the task provides it.  A typical case runs
in about one second, well inside the 60-second limit.

## Model

The public development set pins down the generating model exactly.  Fitting

```
y_i = t + a*x_i^p + b*x_i^q + c*x_i^(q+1.5) + eps_i
```

reproduces seven of the eight public examples to machine precision (residuals
of order 1e-16) and the eighth (`oscillatory-audit`) to its noise level.  The
third exponent is exactly `q + 1.5`; that relation is what makes extrapolation
feasible from only four or five observations.

## Method

**Stage 1 — noise detection.**  A deliberately under-parameterised model
`y = t + a x^p + b x^q` is fit over a grid of exponent pairs and its minimum
residual sum of squares is recorded.  Because that model omits the third term,
its residual measures the size of the neglected term plus the noise.  On the
public development set this separates the exact ("smooth") cases from the noisy
("audit") cases by seven orders of magnitude, so it is a reliable noise
estimate.

**Stage 2 — Bayesian model average.**  For the 4-term model, every exponent pair
`(p,q)` on a grid gives four linear coefficients from the 4x4 normal equations.
Each pair is weighted by

```
prior(p,q) * prior(term magnitudes) * prior(t) * exp(-RSS / (2 s^2))
```

with `s^2` taken from stage 1 (floored at round-off), and the estimate is a
weighted trimmed mean of the posterior over `t`.

Five details matter:

* **Column equilibration.**  With four or five observations the basis
  `{1, x^p, x^q, x^(q+1.5)}` becomes nearly collinear whenever the levels
  cluster, so the normal equations are solved in column-scaled form and only
  pairs whose *scaled* system is well conditioned are kept.  Without this most
  of the grid is silently discarded and the estimate collapses onto whatever
  survives.

* **Priors on term magnitudes, not raw coefficients.**  The priors are
  expressed as `max_i |a| x_i^p / rms(y)` and likewise for the `b` and `c`
  terms.  When `q` is large the coefficient `c` must be very large for its term
  to contribute at all, so a prior on raw coefficients would wrongly reject the
  truth; a prior on the term's actual size on the data range is correct.

* **A hard plausible window on `t`, not just a soft prior.**  With five
  observations and six parameters the model can fit noisy data exactly with
  wildly cancelling coefficients, and those fits put the intercept arbitrarily
  far from the data.  A soft penalty alone is not enough: it can leave *no*
  plausible grid point valid, in which case the penalised point silently
  becomes the only survivor.  Restricting to `t` within the observed `y` range
  plus a margin removes those fits outright.

* **A weighted trimmed mean rather than a median.**  The posterior over `t` is
  often strongly multimodal, and a weighted median can land on an isolated
  spike.  Averaging the central half of the posterior weight is far more stable.

* **Noise-adaptive likelihood scale.**  Using the stage-1 noise estimate for
  `s^2` keeps the weights sharp on exact cases and suitably broad on noisy
  ones.

## Files

* `estimate.py` — the estimator and the entry point.
* `run.sh` — launcher; selects the bundled numerical runtime if `python3` on
  `PATH` does not already provide NumPy.
* `README.md` — this file.
