# blackbox-cubature v4 strong reference (50-point anchor)

A per-dimension choice among published cubature methods, selected on the 152 public v4 cases only (../SELECTION.md,
rule v2; ../CALIBRATION.md): for d = 2 and 3 the product Gauss-Legendre rule with floor(2048^(1/d)) nodes per axis
(45^2 and 12^3 points); for d = 5 and 8 quasi-regression (Owen 1992; regression control variates, Glasserman 2004
§4.1): least squares on 2048 scrambled Sobol' points (QMCPy) with the tensor Legendre polynomials of total degree at
most 2 (d = 5) or 3 (d = 8), the integral of the fit plus the mean residual. Every value comes from a query (batches of
at most 512 points); the randomization is seeded by the case. `reference.py` holds all twelve candidate methods;
`R4_CONFIG` (JSON) overrides the frozen choice for the selection sweep only.
