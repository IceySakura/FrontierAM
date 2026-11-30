# FAMEXP2: exponential propagation for sparse SPD operators

Entry point: `./run.sh` (runs `solve.py` with the installed Python 3 /
NumPy / SciPy; no build step and no extra dependencies).

## Problem
For each request, with `L` real symmetric positive semidefinite (CSR, `n` up
to 120000, `nnz` up to 1e6) and fixed `t`, return

    y = exp(-t L) b0 + t * phi1(-t L) b1,     phi1(z) = sum_k z^k/(k+1)!

to the session tolerance (p4/p7/p10, `atol = rtol*1e-3`), judged in the
infinity norm against `max|y_ref|`.

## Method
Both terms come from one Chebyshev expansion.  For the augmented matrix

    A = [[-tL, t*b1], [0, 0]]

the identity `exp(A) [b0; 1] = [y; 1]` holds, because the (1,2) block of
`exp([[B,c],[0,0]])` is `phi1(B) c`.  A polynomial `p` of degree `m` that
approximates `exp` on the spectrum `[-a, 0]` (`a = t*Lambda`) therefore gives
`p(A)[b0;1] = [p(-tL)b0 + q(-tL) t b1; p(0)]` with
`q(z) = (p(z)-p(0))/z`, which is exactly the polynomial analogue of `phi1`.
Evaluating that polynomial with a Clenshaw recurrence costs **one sparse
matvec per degree step** for both terms.

The map `x = 2z/a + 1` sends `z in [-a, 0]` to `[-1, 1]`, so the Chebyshev
coefficients of `exp` are the exponentially scaled Bessel functions
`c_k = 2*ive(k, a/2)` (`c_0 = ive(0, a/2)`) from `scipy.special.ive`, which
is accurate and overflow-free for large `a`.  The degree is the smallest `m`
for which both the tail `sum_{k>m}|c_k|` and the derivative tail
`(2/a) sum_{k>m} k^2 |c_k|` are below `1e-2*min(rtol, atol)`; the derivative
criterion is needed because the endpoint error of `q` is the derivative of the
truncation error.  `Lambda = ||L||_inf` is an upper bound for `lambda_max`,
which keeps the expansion interval conservative.

Special cases: `t = 0` or `L = 0` returns `b0 + t*b1` exactly.  The
coefficients and the degree are computed once per session and reused for all
16 requests of a `reuse` session.

## Public checks
```
python3 tools/run_local.py --manifest samples/manifest.json \
    --command "python3 solve.py" --repeats 3 --output dev_report.json
```
All six public cases pass (largest observed error/threshold ratio about
3e-3, most below 1e-5).  Dense-eigendecomposition references on 2D Laplacians
and log-spectrum diagonal operators with `t*||L||` from 1e-2 to 1e5 at all
three precision levels give error/threshold ratios below 4e-3.

## Cost model
Per request: `m+1` sparse matvecs plus `O(m n)` vector work, with
`m ~ sqrt(a * log(1/eps))` (e.g. `m = 1911` for `a = 1e5`, p10; `m = 1498`
for `a = 1e5`, p4; `m = 5` for `a = 0.01`).  Memory is `O(n + nnz)`.
