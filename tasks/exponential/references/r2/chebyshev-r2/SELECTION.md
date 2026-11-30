# Parameter Selection Protocol — `chebyshev-r2`

Written prior to any tuning run of `chebyshev-r2`.

## Unchanged algorithm
The Chebyshev expansion algorithm of `panel/chebyshev` is unchanged: rounded-up PSD Gershgorin spectral bound $\lambda_{\text{upper}}$, Miller-style backward ratio recurrence for scaled modified Bessel coefficients $e^{-a} I_k(a)$ in `long double`, Chebyshev division recurrence for $g(x) = t\varphi_1(-tx)$, and separate matrix Clenshaw evaluations of $e^{-tL}b_0$ and $g(L)b_1$ with certified a-posteriori output-norm check.

## Documented knobs to tune
1. **Degree/stopping rule (common vs separate degrees `(d_f, d_q)`):**
   - `common`: single degree $d$ for both series (`panel/chebyshev` baseline).
   - `separate`: independent degrees $(d_f, d_q)$ splitting the truncation budget between the two series (giving the full budget to the nonzero term when the other vector is zero), skipping evaluation when $d < 0$ (entire term below budget), using 0 SpMVs when $d = 0$, and recomputing only the series whose degree increases in the output-relative check loop.
   - `skip_stationary_probe`: test whether removing the pre-check SpMV `c = b1 - L*b0` (which costs 1 extra SpMV on every request even when $d$ is small) affects accuracy on any public or control case.
2. **Coefficient-tail safety factor (`SAFETY_FACTOR`):**
   - Baseline is `8.0L` (which produced `max_scaled_error = 0.1021 > 0.1` on `control_diagonal`).
   - Candidate grid: `{4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0}` (both uniform and optionally $n$-aware if small-$n$ vs large-$n$ behaves differently, keeping the 10x margin $\le 0.1$ on all 72 cases).
3. **Compiler build options (`build.sh`):**
   - Baseline: `gcc -std=c99 -O3 -march=x86-64-v3 -ffp-contract=fast` (generic `-O2 -march=x86-64`).
   - Candidate documented GCC flags: adding `-funroll-loops -fno-math-errno -fno-trapping-math` (and comparing `-O3` vs `-Ofast` without unsafe associativity, i.e., preserving IEEE-754 order).

## Public data used
- All 72 truth-qualified public cases in `data/` (43 cases in `data/manifest.json` + 29 additional public cases including all 8 control cases).

## Qualification and selection objective
- **Qualification (strict, 10x margin):** Zero accuracy failures on all 72 public cases, all 8 control cases pass, and maximum scaled error across all completed requests is $\le 0.1$.
- **Selection objective:** Minimize wall time across the public cases (measured inside the pinned task Docker container, interleaved with the frozen `panel/chebyshev` control in the same period; repeated when candidates differ by < 20%).
