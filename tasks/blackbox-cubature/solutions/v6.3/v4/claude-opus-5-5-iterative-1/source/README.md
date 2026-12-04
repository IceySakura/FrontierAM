# Black-box cubature on [0,1]^d (JSON Lines protocol)

`run.sh` starts `main.py`, which speaks the protocol (batches of at most 512 points, never more than `budget`
points, always a finite result: a watchdog emits the best available estimate before the wall limit).

The function class mixes smooth parts with kinks and steps that lie on hyperplanes: oblique ridge
singularities with constant amplitude (often parallel families) and axis-aligned singularities whose amplitude is
modulated by the other coordinates.

## d = 2
1. Two horizontal and two vertical probe lines (80 points each, the second pair only if the first finds
   something). Breaks are found from 4th differences, classified by local least squares (cubic + step vs.
   cubic + ramp, also two-break models) and localised by bisection (jumps) or break fitting (kinks).
2. Crossings are paired into lines: same position on parallel probes -> axis-aligned break; equal along-axis
   amplitude or consistent amplitude ratio -> oblique line, verified by jump / slope-change tests at random
   points on the line. Every verified direction is probed along its corner-to-corner diagonal to find the rest of
   its parallel family.
3. Composite tensor Gauss-Legendre, split at the axis-aligned breaks (exact even with modulated amplitudes),
   plus an exact correction `Q[f] - sum_k a_k (Q[phi_k] - int phi_k)` for the oblique ridge features
   (step / ramp, cube integrals in exact rational arithmetic).

## d >= 3
1. The first half of a 2048-point scrambled Sobol' net is evaluated; a Bayesian-quadrature model (product-ANOVA
   Matern kernel with per-axis lengthscales/weights, ML hyperparameters) gives a relative LOO error.
2. Smooth (LOO small): complete the full net and integrate with BQ (Matern 5/2).
3. Rough: two cheap probe lines along the most influential axes. Without a significant jump, the net is
   (nearly) completed and integrated with Matern 3/2 BQ. With a jump, full detection: probes on every axis,
   axis-aligned breaks (verified at a second base point) become kernel features, oblique step hyperplanes are
   assembled from crossings (invariants: jump size, slope change x distance), refined by searching on-plane
   points, completed to parallel families, and enter the BQ as GLS mean features with exact integrals.
