# Probabilistic power-series Richardson extrapolation

Run `/bin/sh run.sh` under the task's Python 3 / NumPy environment, or
`/bin/sh run.sh INPUT OUTPUT` for a single local input. The default paths
are `/workspace/inputs/input.json` and `/workspace/result/output.json`.
The only other input is the global choice of hyperparameters in `config.json`.
No fitting data, case identifiers or saved state are used at inference.

Sort the levels, write `u=x/max(x)`, and work with differences in units of
the observed y range. In each hypothesis the error is a random linear
combination of functions that vanish as u tends to zero. The dictionary
includes ordinary and even powers with integer or continuously integrated
leading order, an even background with a singular term, and logarithmic
terms. Coefficient standard deviations decay or grow geometrically.
The independently weighted diagonal features are a numerical noise floor.

For design F, put its adjacent row differences above its finest row and
factor the transpose by QR. With `L=R.T`, `d=diff(y)/range(y)`, `nu=n-1`,
`z=solve(L[:nu,:nu],d)`, integrating a flat intercept and log scale gives

    log weight = -sum(log(abs(diag(L)[:nu]))) - (nu/2) log(z.T z)
    location   = -L[nu,:nu] z
    scale      = abs(L[nu,nu]) sqrt((z.T z)/nu).

The location is measured from the finest y in normalized units. QR avoids
subtracting two nearly equal quadratic forms or inverting a covariance.
Continuous exponent quadrature refines near evidence peaks and retains
the correct mass of unrefined cells. Near-constant readings or levels
indistinguishable after normalization fall back to the finest observation.

`mix` weights integer, continuous, singular-plus-even and logarithmic
expansions in that order. `integer` and `scale` choose prior weights; `beta`
powers the evidence. If `tail` is present, `odds` adds the specified
Euler–Maclaurin and/or shifted-power bases with residual magnitude `eta`.
Their shape and derivative columns are local linearizations around a
variable-projection fit; their weights are empirical approximations.
The `median` action takes the weighted median of conditional locations;
`log` approximately minimizes expected log absolute error using Cauchy
smoothing and deterministic stratification. `mean` is a comparison action.

Methods: A. Sidi, *Practical Extrapolation Methods* (2003); C. J. Oates
et al., *Probabilistic Richardson Extrapolation* (2024); J. A. Hoeting et
al., *Bayesian Model Averaging: A Tutorial* (1999); Euler–Maclaurin,
NIST DLMF §2.10(i); G. H. Golub and V. Pereyra, SIAM J. Numer. Anal. (1973),
variable projection. The dictionary, priors, local approximations and
numerical decision rules are adaptations, not published parameter choices.
