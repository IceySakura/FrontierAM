# Parameter Selection Protocol — `lanczos-phi`

Written prior to any tuning run of `lanczos-phi`.

## Method and citations
`lanczos-phi` is a new human-literature C99 implementation of Adaptive Symmetric Lanczos with Spectral Tridiagonal Projection and Integral A-Posteriori Error Control for $y = e^{-tL}b_0 + t\varphi_1(-tL)b_1$ on symmetric PSD sparse matrices $L \succeq 0$:
1. **Saad (1992)**, *SIAM J. Numer. Anal.* 29(1):209–228 (Sec. 2–5): symmetric Lanczos projection for $\exp(-tL)v$ and $\varphi_1(-tL)v$, ODE identity $y = b_0 + \varphi_1(-tL)(tb_1 - tLb_0)$, generalized residual.
2. **Druskin & Knizhnerman (1991, 1995)**, *USSR Comput. Math. Math. Phys.* 31(7); *NLAA* 2(3):205–217 (Sec. 3): finite-precision three-term Lanczos without reorthogonalization for analytic matrix functions, spectral evaluation via $T_m = Q\Lambda Q^T$.
3. **Hochbruck & Lubich (1997)**, *SIAM J. Numer. Anal.* 34(5):1911–1925 (Theorem 2): $O(e^{-m^2/(5 t\lambda_{\max})})$ convergence of symmetric Lanczos on PSD matrices.
4. **Wang & Ye (2017)**, *SIAM J. Matrix Anal. Appl.* 38(1):155–187 (Theorem 3.2 & Sec. 4): rigorous a-posteriori integral error bound via $\|e_m(t)\|_2 \le \beta_0 \beta_m \int_0^t |e_m^T f(-s T_m) e_1|\,ds$ (which holds via the Lanczos residual identity $AV_m = V_m T_m + \beta_m v_{m+1} e_m^T$ even without full orthogonality), evaluated by composite log-panel Gauss–Legendre quadrature.
5. **Higham (2008)**, *Functions of Matrices: Theory and Computation*, SIAM (Ch. 10 & Sec. 13.2): cancellation-free $\varphi_1$ evaluation via `expm1` and separate $e^{-tL}b_0 + t\varphi_1(-tL)b_1$ fallback when damped.
6. **Anderson et al. (1999)**, *LAPACK Users' Guide* (3rd ed., SIAM): `dstevd_` / `dsyevd_` (3-clause BSD, system LAPACK) and `dgemv_` (3-clause BSD, system OpenBLAS).

## Tunable parameters
1. **Error-bound safety factor (`--safety`)**: divides `(atol + rtol * scale)` in the Wang–Ye a-posteriori stopping test.
   - Candidate grid: `{2.0, 4.0, 8.0, 12.0, 16.0, 24.0}`.
2. **Cancellation guard threshold (`--cancel-guard`)**: multiplier $\kappa$ in the upfront and a-posteriori cancellation checks deciding between single-subspace ODE form $b_0 + \varphi_1(-A)(u - Ab_0)$ and fused 2-vector separate form $e^{-A}b_0 + \varphi_1(-A)u$.
   - Candidate grid: `{1e-13, 1e-12, 1e-11}` (and always-separate mode as reference control).
3. **Convergence check cadence (`--check-div`)**: after small initial steps, check the Wang–Ye bound every `max(step_min, m / check_div)` Lanczos iterations.
   - Candidate grid: `{8, 12, 16, 20}`.

## Public data used
- All 72 truth-qualified public cases in `data/` (43 cases in `data/manifest.json` + 29 additional public cases including all 8 control cases).

## Qualification and selection objective
- **Qualification (strict, 10x margin):** Zero accuracy failures on all 72 public cases, all 8 control cases pass, and maximum scaled error across all completed requests is $\le 0.1$.
- **Selection objective:** Among qualifying configurations, minimize runtime across the 43 public manifest cases (measured inside the pinned task Docker container, interleaved with `panel/chebyshev` and `chebyshev-r2` / `expokit-r2` in the same period).
