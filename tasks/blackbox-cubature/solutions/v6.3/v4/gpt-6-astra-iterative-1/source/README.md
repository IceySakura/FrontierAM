# Cubature Submission

Run `./run.sh`. The program uses the installed Python 3, NumPy, and SciPy and
communicates exclusively through the specified JSON Lines protocol.

The two-dimensional rule is tensor Gauss-Legendre quadrature. Higher dimensions
use scrambled Sobol observations and empirical-Bayes kernel quadrature. The
program fits coordinate scales, interaction weights, and regularization from
the returned function values. It can select a learned full input metric, blend
smooth covariance models using held-out prediction errors, and apply a
cross-fitted residual correction.

Kernel integrals are computed analytically or by quadrature over the fitted
surrogate. Surrogate evaluations do not request additional black-box values.
All actual queries are counted and emitted in batches of at most 512 points.

The launcher restricts numerical libraries to one thread. Optimization has a
time allowance, and a separate 26-second watchdog returns a finite observed
mean if necessary. The runtime does not use sample IDs, reference integrals,
the development oracle, network access, or precomputed function values.
