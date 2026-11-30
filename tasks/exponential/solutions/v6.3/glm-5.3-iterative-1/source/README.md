# FAMEXP2 solver — sparse exponential propagation

Computes `y = exp(-tL) b0 + t*phi1(-tL) b1` for a real symmetric positive
semidefinite sparse matrix `L` under the FAMEXP2 byte protocol
(`task/API.md`): one `READY` line, then a JSON header, CSR arrays and
`requests` pairs of right-hand sides on stdin, one `8*n` byte answer per
request on stdout.

## Build and run

    sh build.sh        # needs only a C compiler and libm
    ./run.sh           # rebuilds first (pre-READY, untimed) if needed

The build is plain C99 (`gcc -O3 -march=native` with fallbacks to
`-march=x86-64-v2` and generic). No external dependency, no network.

## Algorithm

1. **Intake.** After `READY` the header and CSR arrays are read through a
   buffered reader (large blocks go straight to the target array, so no extra
   copy for big matrices); `indptr` is narrowed from uint64 to uint32 in one
   pass. The same sweep collects the Gershgorin
   statistics `D_i` (diagonal) and `R_i` (off-diagonal magnitude sum), which
   give a certified spectral bracket
   `[min_i(D_i-R_i), max_i(D_i+R_i)] = [glo, ||L||_inf]`, and detects purely
   diagonal operators.

2. **Spectral interval.** `B` starts at `||L||_inf` (a guaranteed bound on the
   spectral radius of a symmetric matrix). If the estimated polynomial degree
   exceeds ~24, 24 Lanczos steps (no reorthogonalisation; extreme Ritz values
   from Sturm-sequence bisection of the tridiagonal matrix) refine both ends:
   `B = 1.03*lambda_max`, and the lower end becomes
   `A = max(glo, 0.5*lambda_min_ritz)`. A Chebyshev recurrence diverges when
   the spectrum is not inside `[A,B]`, so the interval is *certified* before
   the expensive run by a short random-start Chebyshev probe (the recurrence
   norm must stay bounded), and additionally guarded by a growth monitor
   during the run which falls back to the certified Gershgorin bracket.

3. **Reverse Cuthill-McKee reordering.** When the estimated degree is large
   the matrix is permuted (BFS ordering from a pseudo-peripheral root,
   reversed) and rebuilt with sorted rows. This is a similarity transform, so
   the answer is unchanged, but the sparse gather becomes local: the measured
   per-step cost drops by 2-3x on meshes and graphs. Right-hand sides are
   permuted in and answers permuted out per request.

4. **Chebyshev expansions.** `exp(-t x)` and `t*phi1(-t x) = (1-exp(-t x))/x`
   are expanded as degree-`M` Chebyshev-Lobatto interpolants on `[A,B]` with
   coefficients from a run-time DCT-I. The *exact* truncation-error curve
   `err(m) = max_u |sum_{k<=m} c_k T_k(u) - f(u)|` is evaluated on a `2M`
   Chebyshev grid in the same setup, so the truncation degree is chosen from
   a measured error rather than an asymptotic formula (with a floor
   fallback when the curve bottoms out above the target). `M` is sized from
   `m ~ 0.95 sqrt(t B ln(1/delta))` with a 1.5x margin and regrown only while
   the curves are still dropping.

5. **Evaluation.** The two right-hand sides are advanced with the fused
   three-term recurrence `T_{k+1}(Lhat) = 2 Lhat T_k - T_{k-1}`,
   `Lhat = (2L-(A+B)I)/(B-A)`. When both right-hand sides are nonzero the two
   columns are stored interleaved, so one CSR sweep produces both updates, the
   recurrence step and the accumulation into `y` — the second column costs
   almost nothing. A single active column uses a plain loop.

6. **Error control.** The uniform target is
   `delta = (atol + rtol*max|b|)/16`. After reaching the degree chosen from
   the error curve, the recurrence is extended in blocks and the *observed*
   change of the answer is compared against the real acceptance threshold
   `atol + rtol*max|y|`: accept when the change falls below threshold/12, or
   when it stops decreasing (round-off floor). This measures the actual
   output error instead of relying on a worst-case amplification bound.

7. **Special cases.** `t = 0` returns `b0`; a zero matrix returns
   `b0 + t*b1`; a purely diagonal operator is evaluated in closed form with
   `expm1` (the analytic control cases are then exact to the last bit).

## Resources

Single-threaded C, one process, no temporary files. Peak memory for the
largest allowed input (n = 120000, nnz = 10^6) is ~40 MB including the
reordered copy of the matrix; the polynomial degree is bounded by
`0.95*sqrt(t*||L||_inf*ln(1/delta))` with `t*||L||_inf <= 1e5`, so the
recurrence length stays below a few thousand for every legal input.

## Implementation notes

* The coefficient DCT re-anchors its cosine recurrence every 16 steps from an
  exactly range-reduced argument (`j*k mod 2M`), because the drift of a long
  three-term recurrence otherwise leaks into the coefficients and caps the
  attainable accuracy at ~1e-10 — far above what `p10` needs.
* Reading is buffered (one `read()` per available chunk, large blocks go
  straight to the target array) to keep the fixed protocol overhead small on
  the low-`t*||L||` cases where the session is I/O bound.
* `run.sh` self-tests the shipped binary with `--check` and rebuilds when it
  is missing or not runnable on the host, so a stale `-march=native` build
  can never break a session. The rebuild happens before `READY` and is
  therefore outside the measured interval.

## Public checks

    python tools/run_local.py --manifest samples/manifest.json \
        --command "./run.sh" --repeats 3 --output dev_report.json

All six public sample cases pass. Additional development checks used here:

* a 148-case sweep over eight operator families x five `t*||L||_inf` layers
  (1e-2 ... 1e5) x three precision levels x six right-hand-side categories,
  including 16-request reuse sessions, all validated against dense
  eigendecomposition references — 148/148 within tolerance, worst observed
  error 0.64 of the acceptance threshold;
* 12 edge cases (`t = 0`, zero matrix, `n = 1`, zero diagonal, identity,
  1e-8 and 1e8 diagonals, zero right-hand sides, graph Laplacians with a null
  space) — 12/12;
* large-scale timing sweeps at `n` up to 120000 and `nnz` up to 1.23e6: the
  worst one-shot session stays near 3 s (limit 15 s) and the worst 16-request
  reuse session near 12 s (limit 150 s).
