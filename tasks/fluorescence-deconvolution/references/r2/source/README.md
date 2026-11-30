# fluorescence-deconvolution reference r2 (50-point anchor since 2026-11-30)

Poisson maximum-likelihood deconvolution with total-variation and l1 regularisation and nonnegativity, solved by the
Chambolle-Pock (2011) primal-dual algorithm (the KL-TV model of Sawatzky et al. and of Figueiredo and Bioucas-Dias's
PIDAL, 2010; l1 sparsity as in Harmany, Marcia and Willett's SPIRAL, 2012), zero-boundary linear convolution, numpy only.
Frozen configuration: 50 iterations, TV weight 0.02 and l1 weight 0.3 times a noise estimate computed from the input.
Selected on the 12 public examples only (../SELECTION.md, ../CALIBRATION.md). Usage: python3 solution.py INPUT OUTPUT
