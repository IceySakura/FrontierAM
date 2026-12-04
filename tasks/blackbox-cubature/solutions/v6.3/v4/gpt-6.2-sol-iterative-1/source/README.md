# Budgeted black-box cubature

Run `./run.sh` from this directory. It uses the installed Python 3.11,
NumPy, and SciPy. The program is single-threaded and requires no files
outside this directory other than the installed interpreter and libraries.

Standard input and output use the JSON Lines protocol in `problem.md`.
The driver tracks the remaining point budget and sends at most 512
points in each query. The instance seed is used for reproducible
randomized probes and scrambled Sobol points.

- In two dimensions, verified discontinuities and slope changes are
  handled by analytic corrections or by quadrature on fitted regions.
  The ordinary rule is tensor Gauss-Legendre.
- In higher dimensions, exploratory lines can reveal boundaries and
  important directions. Constant jumps and validated slope corrections
  have analytic cube integrals. The remaining bulk of the budget goes
  to scrambled Sobol points and fitted kernel quadrature. Held-out
  predictions can select alternative kernels or control variates.

All instance-dependent information comes from the current query replies.
