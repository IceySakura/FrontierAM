# Exponential propagation for sparse symmetric PSD operators

Computes, for a session with a fixed real symmetric positive semidefinite sparse matrix `L`
(full CSR), a time `t` and a tolerance level, the requests

    y_j = exp(-t L) b0_j + t * phi1(-t L) b1_j ,    phi1(z) = sum_k z^k / (k+1)!

over the FAMEXP2 stdin/stdout protocol (`sdk/wire.py` is a copy of the task SDK and is used
only by the Python fallback).

## Files

| file | role |
|---|---|
| `run.sh` | entry point: runs `./solver`, building it first if the binary is missing |
| `build.sh` | offline build (`g++ -O3`, no network, no downloads) |
| `src/solver.cpp` | the solver (single translation unit, C++17, no external libraries) |
| `fallback.py` | NumPy/SciPy implementation of the same method, used only if the build fails |
| `sdk/wire.py` | protocol helpers for the fallback |

## Method

`L` is symmetric PSD, so both matrix functions are functions of a real spectrum in
`[lambda_min, lambda_max]`. The solver uses an **adaptive Chebyshev expansion** on a spectral
interval `[lo, hi]`:

    y = sum_k [ c0_k T_k(X) b0 + t c1_k T_k(X) b1 ] ,   X = (2L - (lo+hi) I) / (hi-lo)

with the three-term recurrence `T_{k+1} = 2 X T_k - T_{k-1}` (one matrix-vector product per
term and per right-hand side) and the coefficients of `exp(-x)` and `(1-exp(-x))/x` on
`[t lo, t hi]` obtained from a backward (Miller) recurrence for the scaled Bessel functions
`e^{-nu} I_k(nu)`, followed by a backward inhomogeneous recurrence for the `phi1` coefficients
(or the explicit `1/x` coefficients when `exp(-t lo)` is negligible). Both recurrences are
numerically stable and cost O(degree); the computed coefficients are verified against a second,
longer computation.

Design points that matter for speed and robustness:

* **The series is truncated where it has really converged**: the iteration stops when
  `max_j ||T_j(X) b||_inf * sum_{k>deg} |c_k| <= (atol + rtol ||y||_inf) / 6`, where the
  Chebyshev-vector norms are measured during the recurrence and `||y||_inf` is the norm of the
  partial sum. This adapts to the tolerance, to the right-hand side and to the spectral
  interval without any a-priori degree formula.
* **Laplacian (edge) form**: `L = diag(v) + sum_{edges} w_ij (e_i-e_j)(e_i-e_j)^T` with
  `w_ij = -L_ij` and `v_i = sum_j L_ij`. The product then reads each off-diagonal entry once
  (about 12 bytes per edge instead of 12 bytes per stored nonzero) and the Chebyshev update
  `T_{k+1} = A L T_k + B T_k - T_{k-1}`, the accumulation into `y` and the error norms are fused
  into the same pass. For combinatorial Laplacians (all off-diagonals equal to -1) the weight
  array is dropped.
* **Tight spectral interval**: the first matrix-vector product also collects the row sums, the
  Gershgorin bound `||L||_inf` and a lower Gershgorin bound. When the predicted work is large
  enough, a short Lanczos run (no reorthogonalisation) refines both ends: an extreme Ritz value
  is accepted once its drift over four steps is negligible, and the remaining distance to the
  limit is extrapolated. A positive lower bound makes the `phi1` series converge geometrically
  instead of super-exponentially (several times fewer products on positive definite operators).
* **Monitored interval**: the iteration checks `||T_k(X) b||_2 <= 1.5 ||b||_2`, which holds
  whenever the spectrum lies inside the interval. If it fails (a bound was too optimistic), the
  request is restarted on the certified Gershgorin interval and that interval is kept for the
  rest of the session.
* **Single recurrence when both right-hand sides are non-zero**:
  `y = b0 + t phi1(-tL)(b1 - L b0)` needs one Chebyshev recurrence instead of two. The
  intermediate vector has norm `~||L||`, so the form is used only when the resulting
  cancellation error (`~4e-14 t ||L||`) is far below `atol`; otherwise the two recurrences run
  separately.
* **Direct evaluation for diagonal / 2x2-block operators**: operators whose graph is a disjoint
  union of singletons and pairs (the log-spectrum family) are diagonalised block by block in
  closed form, which is exact to rounding and costs O(n).
* **Degenerate inputs**: `t = 0`, the zero matrix, zero right-hand sides, disconnected graphs
  and `n` up to 120000 with `nnz` up to 10^6 are handled explicitly; state is reused across the
  16 requests of a `reuse` session (interval, coefficients and the edge form are built once).

## Accuracy

The acceptance test is `||y - y_ref||_inf <= atol + rtol ||y_ref||_inf`. On the public samples
and on locally generated cases (mesh diffusion with n up to 90000, geometric graphs, heavy-tail
and combinatorial networks, signed incidence, log-spectrum blocks; `t ||L||_inf` from 1e-2 to
1e5; p4/p7/p10; one and sixteen requests; plus degenerate inputs such as t = 0, the zero matrix,
zero right-hand sides, disconnected graphs and n = 1) the delivered error stays below 0.26 of
the threshold. The references used for the local checks are dense eigendecompositions,
`scipy.sparse.linalg.expm_multiply` on the augmented operator, and a much tighter Chebyshev run.
The interval monitor was additionally stress-tested with deliberately wrong spectral bounds
(both ends perturbed by up to 10%), which triggers the fallback and leaves the results correct.

## Build and run

    ./build.sh          # produces ./solver
    ./run.sh            # reads the session on stdin, writes READY and the result vectors

The build needs only `g++`; the fallback needs Python 3 with NumPy and SciPy. Nothing is
downloaded and no network access is used. Diagnostics go to stderr only when the environment
variable `FAMEXP_DEBUG` is set.
