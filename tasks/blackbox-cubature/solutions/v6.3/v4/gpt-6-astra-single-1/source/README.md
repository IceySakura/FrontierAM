# Cubature Submission

Run `./run.sh`. The program reads and writes the JSON Lines protocol on standard
input and output. NumPy and SciPy are the only nonstandard dependencies.

In two dimensions, a subset of a tensor Gauss-Legendre grid measures spectral
decay. The program completes that grid for smooth or highly oscillatory data.
For localized nonsmooth variation it instead uses a globally adaptive embedded
Gauss-Kronrod rule, choosing the box and coordinate to bisect from directional
error estimates.

In higher dimensions, the program samples a scrambled Sobol net. A separate
validation block selects or combines polynomial regression, anisotropic
Gaussian and Matern kernel quadrature, adaptive Fourier regression, and
polynomial projection-pursuit regression. The regression basis functions have
known integrals. Kernel integrals use analytic one-dimensional factors.
Projection degree and regularization are adjusted only for a substantial
validation improvement.

The implementation maintains a finite fallback estimate, enforces the query
budget and 512-point batch size, limits BLAS to one thread, and stops numerical
optimization before the process wall-clock limit. It needs no network access,
sample files, development tools, saved models, or external executables.
