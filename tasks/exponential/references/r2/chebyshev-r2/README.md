# `chebyshev-r2` — Retuned Chebyshev Literature Implementation

Retuned parameter configuration of `panel/chebyshev` (same Chebyshev polynomial expansion algorithm: PSD Gershgorin spectral interval, Miller backward ratio recurrence for scaled modified Bessel coefficients $e^{-a} I_k(a)$ in `long double`, Chebyshev division recurrence for $g(x) = t\varphi_1(-tx)$, separate matrix Clenshaw evaluations with certified a-posteriori output-norm check).

## Citations
- H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent Schrödinger equation," *J. Chem. Phys.* **81** (1984), 3967–3971.
- L. Bergamaschi and M. Vianello, "Efficient computation of the exponential operator for large, sparse, symmetric matrices," *Numer. Linear Algebra Appl.* **7** (2000), 27–45.
- N. J. Higham, *Functions of Matrices: Theory and Computation*, SIAM, 2008.

## Licence
Independent C99 implementation (no external third-party libraries beyond standard C99 `libc`/`libm`).

## Changed Parameters (vs `panel/chebyshev`)
1. **Separate degree/stopping rule `(d_f, d_q)`** (`separate_degree = 1`): chooses independent truncation degrees for $e^{-tL}b_0$ and $t\varphi_1(-tL)b_1$ (50/50 budget split, or full budget when one vector is zero), skips evaluation when the entire term is below budget ($d < 0$), uses 0 SpMVs for $d = 0$, skips the zero-input first Clenshaw SpMV (`k = degree`), and only recomputes the series whose degree increases in the certified output-relative loop.
2. **Coefficient-tail safety factor**: raised from `8.0L` to **`12.0L`** so that all 72 public cases (including small-$n$ `control_diagonal` and impulse RHS vectors) strictly satisfy the 10x margin (`max_scaled_error = 0.0581 <= 0.1`, vs `0.1021` in `panel/chebyshev`).
3. **Removed unconditional pre-check SpMV** (`skip_probe = 1`): eliminates the extra `L*b0` SpMV on every request.
4. **Build flags**: kept `-O3 -march=x86-64-v3 -ffp-contract=fast` (`chebyshev_avx2`) and `-O2 -march=x86-64` (`chebyshev_generic`) after verifying `-funroll-loops` regressed CSR SpMV performance on Zen 2.

See `SELECTION.md` and `CALIBRATION.md` for full selection protocol and measurements.
