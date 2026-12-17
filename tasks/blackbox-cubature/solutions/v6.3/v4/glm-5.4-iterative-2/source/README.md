# Hybrid black-box cubature

`run.sh` starts `cubature.py`, which speaks the JSON-lines query protocol.

## Method

**d = 2** — composite Gauss–Legendre with 2×2 panels of 22 nodes (1936 points).
Composite panels beat a single 45×45 tensor rule when the integrand has creases,
and stay essentially as accurate on analytic integrands.

**d ≥ 3** — Bayesian cubature / kernel quadrature with a product Matérn-5/2 kernel
(ARD lengthscales 1/ρ_j) on one scrambled Sobol set of 2048 points:

    Î = mean(y) + (z − K̄)ᵀ (K + λI)⁻¹ (y − mean(y))

where `z` is the kernel mean under the uniform measure (Gauss–Legendre in each
coordinate) and `K̄` the kernel-matrix row means. Writing it this way makes it
exactly the control-variate form `∫ŝ + mean(y − ŝ)`, so the residual is corrected
by a genuine quasi-Monte Carlo average.

Hyperparameters (ρ, λ) are chosen per instance by **agreement**: the same candidate
grid is scored on two disjoint balanced Sobol prefixes, and the three candidates
whose two estimates disagree least are refit on the full 2048 points. The final
answer is a trimmed mean of those three estimates plus the plain Sobol mean, which
keeps a safe fallback whenever the kernel model is a poor match.

## Runtime

About 1 s for d = 2 and 2–4 s for d ≥ 3 (well inside the 30 s limit), using only
NumPy/SciPy.
