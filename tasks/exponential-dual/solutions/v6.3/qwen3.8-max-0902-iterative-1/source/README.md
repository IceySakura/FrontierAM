# FAMEXP2 solver — `e^{-tL} b0 + t·phi1(-tL) b1` for large sparse symmetric PSD `L`

## Layout

| file | role |
| --- | --- |
| `solver.c` | the whole solver (single translation unit, C99) |
| `build.sh` | offline build; picks the fastest flag set that actually runs here |
| `run.sh`   | entry point used by the evaluator (`./run.sh` from this directory) |
| `sdk/wire.py`, `tools/*` | unchanged copies of the task harness are **not** needed at run time |

`run.sh` builds on demand if `solver` is missing, pins BLAS to one thread and
`exec`s the binary. A prebuilt `solver` (compiled `-O3 -march=x86-64-v3`, i.e.
plain AVX2 so it runs on any x86-64 host) is included so the submission works
even if `build.sh` is not invoked; measured identical to `-march=native` on the
development machine. When `build.sh` *does* run it prefers `-march=native` and
keeps those flags only if the resulting binary actually executes (exit status
< 128), falling back through `x86-64-v3`, `-O3` and `-O2` otherwise. The binary speaks the FAMEXP2 protocol directly on
stdin/stdout: it emits `READY\n`, reads the header + CSR arrays, then answers
each request with exactly `n` little-endian `float64` and exits 0.

## Dependencies

GCC and a LAPACK/BLAS shared library (`-llapack -lblas`, resolved to the
OpenBLAS that Debian provides). LAPACK is used only for `dstev`, the symmetric
tridiagonal eigensolver applied to the small (`k×k`, `k ≤ n`) Lanczos matrix.
No network access, no temporary files, single threaded, peak RSS ≈ `k·n·8` bytes
for the Krylov basis (capped at ~2 GB).

## Algorithm

The session fixes `L`, `t` and the tolerance, so all preparation is per-session
and every request is answered as

```
y = f(L) b0 + h(L) b1 ,   f(x) = exp(-t x) ,   h(x) = t·phi1(-t x) = (1-exp(-t x))/x ,  h(0) = t
```

Each term is computed by the **Lanczos method** (exact-arithmetic Krylov
approximation): after `k` steps with orthonormal basis `V_k` and symmetric
tridiagonal `T_k = V_k^T L V_k`,

```
g(L) b  ≈  ||b|| · V_k g(T_k) e_1 ,
```

which is the interpolant of `g` at the Ritz values of `T_k` applied to `b`.
`g(T_k)e_1` is evaluated from the spectral decomposition of `T_k` (`dstev`),
with `h` computed as `-expm1(-t x)/x` (Taylor branch for `t x < 1e-6`) so that
`h(0) = t` is reproduced exactly and singular `L` needs no special casing.

**Reorthogonalisation.** Every step applies the three-term recurrence followed
by a complete modified-Gram-Schmidt sweep against `v_0..v_j`. One sweep is
enough to keep `||V^T V - I||_max` at ~2e-15 in all tests, and MGS (rather than
classical GS) reads each basis row from DRAM only once because the `n*8`-byte
row still fits the 4 MB L2 while the update runs. This sweep is 75-85% of the
runtime of the hard cases (measured 11.2 s of 13.5 s at `n=120000`, `k~380`),
which is why the Krylov order, not the matvec count, is what the stopping
criterion has to economise on.

**Sparse matvec.** `spmv` accumulates four rows at a time: with ~8 nonzeros per
row the per-row accumulator dependency (4-cycle FMA latency), not bandwidth, is
the bottleneck, and four independent chains cut the matvec time by ~35%
(6.8 s -> 4.3 s end to end on one `nnz=1.6e6` case).

**Adaptive order.** `k` is not known in advance. At every checkpoint (spacing 8
steps while `k < 48`, then 16) the code forms `y_k`, estimates the error and
stops when both

1. `est <= 0.45·(atol + rtol·||y_k||_inf)`, where `est = d·min(q/(1-q), 2.33)`,
   `d = ||y_k - y_{k-m}||_inf` and `q = d/d_prev`. The `q/(1-q)` factor is the
   geometric-series (Richardson) extrapolation of the remaining error from the
   observed contraction per checkpoint; it is capped at 2.33 because `d` itself
   was measured to over-estimate the error by 10–500× once convergence sets in.
   This is an **infinity-norm** criterion, matching the graded
   `max_i|y_i - y_i^ref|` form rather than the 2-norm form that published
   implementations normally target — worth roughly a factor 1.5 in `k`, and
   hence ~2× in runtime, because the reorthogonalisation cost is quadratic
   in `k`; and
2. `||y_k||_2 - ||y_{k-m}||_2 <= 0.005·||y_k||_2`.

Condition 2 is not a heuristic: `g^2` is completely monotone for both `g = f`
and `g = h`, so the `k`-point Gauss rule *underestimates* `∫g² dμ_b`, i.e.
`||y_k||_2` increases monotonically to `||y||_2` and the growth over a
checkpoint interval is a rigorous lower bound for the remaining error. It is
what catches answers still creeping up from underflow (e.g. `exp(-tL)b0` whose
Ritz values are all large at small `k`) where the absolute increment alone is
deceptively tiny. Two consecutive passing checkpoints are required, and the
first checkpoint can never accept convergence. Both guards are load-bearing,
not decoration: measured over the 126-case suite, accepting the first passing
checkpoint alone produces one outright failure (error 3.5x the threshold), and
letting the first checkpoint decide at all makes `exp(-tL)b0` return 0 whenever
all Ritz values are still large enough for `exp(-t*theta)` to underflow. The
checkpoint spacing is deliberately *not* shrunk near convergence either: with a
fixed spacing `d` stays an over-estimate of the true error (7-27x on the
`logspectrum` family), while a spacing that shrinks as `d` falls turns `d` into
an under-estimate (0.5x) and stops 25% early.

**Both right-hand sides.** `b0 = 0` (the common case) skips the `f` term
entirely; likewise `t = 0` or `||b0||_2 <= 0.02·tol`. Otherwise the two terms
get independent Lanczos runs, each charged 45% of the tolerance, and the sum is
re-checked against `atol + rtol·||y||_inf`; if cancellation shrank `||y||_inf`
the run is repeated once with tighter targets. The first term may use at most
70% of the remaining budget so the second can never be starved into returning zeros.

**Budget.** Wall and CPU deadlines are derived from the scenario (15 s /
150 s), split evenly over the remaining requests in a reuse session, and
checked at every checkpoint, so the solver always emits a complete vector.

## Self-testing

```sh
python3 /workspace/task/tools/run_local.py --manifest /workspace/task/samples/manifest.json \
        --command "./run.sh" --repeats 3 --output /tmp/dev_report.json
```

All six public samples pass with `scaled_error <= 0.06` of the acceptance
threshold. In addition the solver was checked against dense `eigh` references
on 126 generated cases (7 structure families × 6 values of `t‖L‖_inf` from 1e-2
to 1e5 × 3 precision tiers, `n = 900`): all 126 passed, median `scaled_error`
8.6e-5, worst 0.23 (a 4.4× margin). Reuse sessions (16 requests) were checked
for self-consistency against a 1e4× tighter run of the same solver.

Two rejected alternatives, both measured: skipping reorthogonalisation on
`S-1` steps out of `S` (`FAMEXP2_REORTH_EVERY=S>1`, kept in the code only as a
switch) is 1.5× faster but fails 43/126 of the validation cases, and
Parlett–Paige selective reorthogonalisation without a rounding-error seed
never flags anything and stalls. Full per-step reorthogonalisation is the
cheapest variant that is accurate. `FAMEXP2_DEBUG=1` prints per-checkpoint diagnostics to stderr.
