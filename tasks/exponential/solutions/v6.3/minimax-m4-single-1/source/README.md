# Exponential propagation for sparse symmetric PSD operators

`y = exp(-t L) b0 + t * phi1(-t L) b1`, `phi1(z) = sum_{k>=0} z^k/(k+1)!`,
over the FAMEXP2 streaming interface (see `/workspace/task/API.md`).

## Files

| file | purpose |
|---|---|
| `famexp.c` | complete solver (single C translation unit, only libm) |
| `famexp` | prebuilt binary (produced by `build.sh`, rebuilt by `run.sh` if unusable) |
| `run.sh` | entry point executed by the evaluator |
| `build.sh` | offline build (`gcc -O3 -funroll-loops -fno-math-errno`) |

No network, no packages: the only dependencies are a C compiler and libm.
`run.sh` verifies the binary with a built-in `--selftest` (before `READY`, so it
is outside the measured interval) and recompiles from source if needed.

## Algorithm

With `A = t*L`, `c0 = b0`, `c1 = t*b1` the task is `y = exp(-A) c0 + phi1(-A) c1`.

1. **Diagonal operator** (every row has exactly its diagonal entry, or `nnz = 0`):
   closed form, elementwise, `phi1(-a) = -expm1(-a)/a`.
2. **Small spectrum** (`R = t*||L||inf <= 14`): truncated Taylor series of the
   augmented system, `w_0 = c0`, `w_1 = c1 - A c0`, `w_{k+1} = -A w_k/(k+1)`,
   `y = sum w_k`. One matrix-vector product per term, one vector at a time.
   Above `R ~ 14` the intermediate terms (`~ e^R`) destroy the result by
   cancellation, so this path is capped there.
3. **Otherwise**: Chebyshev expansion on `[0, R]` with `R = t*lambda_max`,
   applied to both right-hand sides at once (`exp(-x)` and `phi1(-x)` have their
   own coefficient sets, so one pass over the matrix serves both vectors).
   * `lambda_max`: the rigorous Gershgorin bound `||L||inf` when `t*||L||inf` is
     moderate; otherwise the largest Ritz value of a 24-step Lanczos run with
     full reorthogonalisation, inflated by 5% and capped by `||L||inf`.
   * Coefficients `a_k = 2(-1)^k e^{-z} I_k(z)`, `z = R/2`, by Miller's backward
     recurrence (normalised with `b_0 + 2 sum b_k = 1`), and `g_k` for `phi1`
     from `x*phi1(-x) = 1 - exp(-x)` by a stable downward Chebyshev recurrence.
     Cost `O(K)`, no FFT or quadrature.
   * The three-term recurrence `T_{k+1} = (4t/R) L T_k - 2 T_k - T_{k-1}` is
     fused with the accumulation, the term max-norm and the `||T_k c||_2`
     monitor (which detects a too-small spectral interval and falls back to the
     rigorous bound).

Both iterative kernels stop when the max-norm of the last term, times a tail
factor from the coefficient decay, is below `0.25 * (atol + rtol*||y||inf)` for
two consecutive terms. A wall-clock guard (11 s one-shot, 120 s reuse) returns
the best available iterate rather than exceeding the session limit.

I/O is done with raw `read`/`write` into a pre-faulted arena that is allocated
before `READY` (input independent, therefore untimed); the session reads the CSR
arrays directly into their final layout.

## Public checks

```sh
python tools/run_local.py --manifest samples/manifest.json --command "./run.sh" \
       --repeats 3 --output dev_report.json
```

All six public samples (five scored families plus the analytic control) pass with
errors 1e-3..1e-6 of the acceptance threshold. Additional local checks on a
2-D diffusion operator with `n = 99856`, `nnz = 498016` against
`scipy.sparse.linalg.expm_multiply` (augmented operator) pass for
`t*||L||inf` from 1e-2 to 1e4 and for the 16-request reuse scenario.
