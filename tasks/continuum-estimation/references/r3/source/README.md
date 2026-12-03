# continuum-estimation v2 reference r3 (50-point anchor)

GRE (Oates, Karvonen, Teckentrup, Strocchi & Niederer, *Probabilistic Richardson extrapolation*, JRSS-B 2024):
y(x) = mu + x^r g(x) with g a Gaussian process (Matérn 5/2 or Gaussian kernel), mu the generalised least-squares
estimate under the hyperparameters of largest profile likelihood on a grid: r every 0.25 from 0.25 to 4, length scale on
16 log-spaced points from 0.05 to 200, nugget 1e-8. Selected among 68 configurations of four human extrapolation
families (GRE, generalized Richardson by variable projection, Bulirsch-Stoer rational extrapolation, order-estimated
Richardson) on the 136 public v2 cases only (../SELECTION.md, ../CALIBRATION.md). `reference.py` holds every family;
`R3_CONFIG` (JSON) overrides the frozen configuration for the selection sweep only. Each case takes about 25 ms.
