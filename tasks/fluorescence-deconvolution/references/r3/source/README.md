# fluorescence-deconvolution v2 reference r3 (50-point anchor)

Poisson deconvolution with total-variation regularisation and nonnegativity, solved by the Chambolle–Pock (2011)
primal-dual algorithm (the EM-TV model of Sawatzky et al.; Figueiredo & Bioucas-Dias 2010): Poisson KL data term,
zero-boundary linear convolution, 120 iterations, TV weight 0.1 x the noise level estimated from the observation (median
absolute deviation of a discrete Laplacian). numpy only. `solution.py` is r2's implementation (all the families of the
r2 sweep, chosen with the FD_* environment variables) with the defaults set to the configuration selected among 358 on
the 108 public v2 cases (../SELECTION.md, ../CALIBRATION.md); up to 0.82 s per case including start-up on one core.
