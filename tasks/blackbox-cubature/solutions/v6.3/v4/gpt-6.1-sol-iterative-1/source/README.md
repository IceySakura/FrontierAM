# Cubature Submission

Run `./run.sh`. The program reads the initialization JSON line, requests at most
2048 function evaluations in batches of at most 512, and writes one result line.
It uses only Python, NumPy, SciPy, and the standard library.

The two-dimensional integrator starts with tensor Gauss-Legendre quadrature.
Spectral residuals locate candidate directional irregularities. Additional
profiles validate their geometry and regularity before analytically integrated
piecewise-polynomial controls are subtracted.

In higher dimensions, scrambled Sobol points support Bayesian kernel cubature.
Marginal-likelihood fits, held-out predictions, and constrained model averaging
select among covariance models and regression controls. Strong directional
discontinuities may receive adaptive probes; unvalidated hypotheses retain the
uniform-point fallback. All choices depend on the queried function values.

`entry.py` maintains finite checkpoints and a wall-clock alarm. Query validation
and budget accounting occur before points are written to the external protocol.
`main.py` and its local modules contain the complete numerical source.
