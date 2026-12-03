# continuum-estimation v2 reference r3 (50-point anchor)

Generalized Richardson extrapolation with unknown exponents (Sidi, *Practical Extrapolation Methods*, Cambridge 2003):
the levels are fitted with y = t + a1 x^p + a2 x^(p+1) by variable projection (Golub & Pereyra, SIAM J. Numer. Anal.
1973): for each p the linear coefficients (t, a1, a2) by least squares, p by a grid over [0.2, 8] refined with
Brent's method; the estimate is t. Selected among 68 configurations of four human extrapolation families (GRE,
generalized Richardson, Bulirsch-Stoer rational extrapolation, order-estimated Richardson) on the 136 public v2 cases
only (../SELECTION.md, ../CALIBRATION.md). `reference.py` holds every family; `R3_CONFIG` (JSON) overrides the frozen
configuration for the selection sweep only. Each case takes about 10 ms; Python 3.11 with NumPy and SciPy.
