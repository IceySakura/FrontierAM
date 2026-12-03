# blackbox-cubature v4 strong reference (50-point anchor)

A per-dimension choice among published cubature methods, selected on the 152 public v4 cases only (../SELECTION.md,
../CALIBRATION.md): for d = 2 a randomly shifted rank-1 lattice rule (Cranley & Patterson 1976) with the baker's
(tent) periodizing transform (Hickernell 2002); for d = 3, 5 and 8 quasi-regression (Owen 1992; regression control
variates, Glasserman 2004 §4.1): least squares on 2048 scrambled Sobol' points (QMCPy) with the tensor Legendre
polynomials of total degree at most 3 (d = 3, 8) or 2 (d = 5), the integral of the fit plus the mean residual. Every
value comes from a query (batches of at most 512 points); the randomization is seeded by the case. `reference.py`
holds all ten candidate methods; `R4_CONFIG` (JSON) overrides the frozen choice for the selection sweep only.
