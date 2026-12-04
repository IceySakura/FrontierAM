Black-box cubature under a fixed evaluation budget.

The program speaks the JSON Lines protocol from `problem.md`.  It uses:

- 2D: tensor Gauss-Legendre quadrature with the largest square rule fitting the budget.
- 3D: Matern-5/2 Bayesian quadrature with an explicit linear mean and ARD length scales.
- 5D: an equal blend of Matern-5/2 Bayesian quadrature and a regularized polynomial/hinge surrogate.
- 8D: a regularized additive/pair polynomial surrogate with hinge terms and a sampled residual correction.

All randomized point sets are scrambled Sobol sequences seeded from the instance seed.
Kernel hyperparameters are estimated by marginal likelihood on a subset, then the full
kernel system is solved.  Fallbacks return the surrogate estimate if a kernel solve fails.
