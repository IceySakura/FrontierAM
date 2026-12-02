# cubix — structure-adaptive cubature under a hard evaluation budget

`run.sh` starts `solver.py`, which speaks the JSON-Lines oracle protocol of the
task (init → query/values → result) and estimates the integral of an unknown
scalar function on `[0,1]^d` using at most `budget` function evaluations
(2048 in the frozen configuration, batches of at most 512 points).

## Method

1. **Design.** The budget is split into `R = 2` independent scrambled-Sobol
   replicates (plus a small number of finite-difference probes).  Independent
   replicates make it possible to *measure* the error of both the plain QMC
   estimate and any model-based estimate instead of guessing it.

2. **Structure discovery.** Central finite differences at random interior
   points give gradient rows.  For a sum of ridge terms the gradient at a
   point is a combination of the individual ridge directions, so the rows are
   clustered (greedy, sign-invariant, near-orthogonal selection) and each
   candidate direction is polished by maximising the explained variance of a
   one-dimensional P-spline fit along it.  A projection-pursuit pass then
   alternates direction polishing with periodogram frequency estimation and
   subtracts each explained term before searching for the next.

3. **Candidate models.** Every model has a computable integral over the cube,
   so it can be used as a control variate:
   * constant, quadratic polynomial;
   * tensor-product integer-frequency Fourier regression (exact for periodic
     integrands, `d <= 3`);
   * additive cubic P-splines per coordinate, and log-additive P-splines
     (multiplicative structure, integrated per knot span by Gauss-Legendre);
   * parametric separable peaks — products of Lorentzians or Gaussians —
     fitted by nonlinear least squares in log space with an analytic Jacobian
     and bounded optimisation (exact closed-form integral);
   * ridge models along the discovered directions: free P-splines, periodic
     Fourier series with a fitted base frequency, joint sums of such terms,
     and tensor-product splines on the discovered subspace;
   * multi-term Fourier ridges `a·cos(2π ω v·x) + b·sin(...)` with directions
     and frequencies fitted by backfitting (integral exact via `sinc`).

   Smoothing parameters are chosen by K-fold cross-validation, and models are
   ranked by held-out residual error measured in *value* space so that
   log-domain and linear-domain models are comparable.

4. **Estimation and model choice.** For each of the best candidates the
   estimator is the cross-fitted control variate
   `I[m] + mean(y − m)`, evaluated leave-one-replicate-out.  The spread of
   those replicate estimates (divided by `R`, because QMC error scales like
   `1/n`) plus the spread of the model integrals gives an honest error
   estimate, which is compared with the error estimate of the plain QMC mean.
   A model is used only if it is clearly more accurate than plain QMC;
   otherwise the submission falls back to the plain QMC mean.  Models whose
   integral is computed numerically additionally pass a self-check comparing
   the analytic/numerical model integral with a large independent QMC mean of
   the model itself (no oracle cost).

5. **Safety.** All modelling is wrapped in exception handlers with a global
   time guard; any failure falls back to the plain QMC mean over the values
   already obtained (and finally to zero).  Points are validated to be finite
   and inside the requested bounds, batches never exceed 512 points, and the
   budget is enforced before every oracle call.

## Files

* `run.sh` — entry point (`exec python3 solver.py`).
* `solver.py` — the complete method; only `numpy`/`scipy` from the pinned
  environment are used.

Diagnostics are written to stderr; stdout carries only protocol messages.
