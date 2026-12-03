# Cubature Solver

Run `./run.sh`. Input and output use the JSON Lines query protocol.

The implementation uses NumPy and SciPy already installed in the image.
It does not read sample data, contact an oracle directly, or access the network.

The numerical methods are tensor Gauss-Legendre quadrature, scrambled Sobol
sampling, Legendre control variates, centered covariance-kernel cubature with
learned additive interactions, and validated nonlinear control variates.
A pilot in three dimensions detects low-complexity smooth functions before
choosing tensor quadrature. Nonlinear basis integrals use analytic formulas
and additional internal Sobol points, without further function queries.

All oracle requests contain at most 512 points. An internal deadline retains
the latest completed estimate if an optional fit cannot finish.
