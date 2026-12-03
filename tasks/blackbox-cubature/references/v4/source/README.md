# blackbox-cubature v4 strong reference (50-point anchor)

A per-dimension choice among published cubature methods, selected on the 152 public v4 cases only (../SELECTION.md,
../CALIBRATION.md): p-adaptive Clenshaw–Curtis cubature (S. G. Johnson's cubature library, as in HumanPortfolio-v1)
for d = 2; a randomly shifted rank-1 lattice rule (Cranley & Patterson 1976) with the baker's (tent) periodizing
transform (Hickernell 2002), points from QMCPy, for d = 3, 5 and 8. Every value comes from a query (batches of at most
512 points, 2048 in all); the shift is seeded by the case. `reference.py` holds all ten candidate methods; `R4_CONFIG`
(JSON) overrides the frozen choice for the selection sweep only.
