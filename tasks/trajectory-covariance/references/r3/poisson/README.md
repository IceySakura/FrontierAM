# Pair-moment Poisson estimator

Copy this directory as a unit. Python 3.9+ and NumPy are sufficient; there
is no build, network access, random sampling or cross-call state. Run
`./run.sh /absolute/input/input.npy /absolute/output/pred.npy`. The result
is the long-run covariance (not divided by the trajectory length) in the
input coordinates, symmetric PSD, C-order little-endian float64.

`parameters.json` contains the two frozen tuples selected on the development
set. Only numerical properties of the supplied trajectory select a feature
dictionary:

* Center with half-weight on the endpoints. Whiten the paired marginal,
  then diagonalize the mean half outer product of the increments. In this
  basis its eigenvalues `q` are in `[0,2]`. The linear Poisson approximation
  is `G + G.T - I`, `G=(diag(q)-A)^-1`, with `A` the lag-one skew moment
  shrunk by an estimate of its noise. Estimate that noise from consecutive
  blocks of transitions. Strong circulation suppresses reversible extensions.
* If the observations have a small, repeatedly revisited support, count
  transitions in that *one input*. Solve the Poisson equation on its
  symmetrized empirical graph with a mean constraint. The `recurrent` tuple
  specifies graph weight, independent-restart pseudocount and risk strength.
  Consecutive holds alone do not qualify as revisits.
* Otherwise the `smooth` tuple specifies the tail approximation, speed
  shrinkage and relative-risk strength. Tail options are linear, a Schur
  correction using quadratic and radial cubic features, or prewhitened
  quadratic spectral residuals. Speed shrinkage uses the observed spread
  of log speed ratios and their block noise. Risk shrinkage discounts
  unstable directions using the estimated first variation of the matrix.
* Transform back, symmetrize and floor negative eigenvalues at zero. The
  numerical rank and eigenspace tolerances guard nearly singular inputs.

Sources: Huang & Mao, [Poisson and asymptotic variance identities](https://doi.org/10.3150/21-BEJ1458);
Wu et al., [variational Koopman estimation](https://doi.org/10.1063/1.4979344);
Ledoit & Wolf, [covariance shrinkage](https://doi.org/10.1016/S0047-259X(03)00096-4);
Andrews & Monahan, [prewhitened HAC](https://doi.org/10.2307/2951574).
The combinations, regularizers and block noise estimates are heuristics;
there is no assertion that this dictionary spans the true Poisson solution.
