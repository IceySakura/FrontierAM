# `lanczos-phi` — Adaptive Symmetric Lanczos with Wang–Ye Integral A-Posteriori Error Control

A new human-literature C99 implementation for evaluating
\[
y = e^{-tL} b_0 + t \varphi_1(-tL) b_1, \qquad L = L^T \succeq 0,
\]
using unreorthogonalized three-term symmetric Lanczos projection onto the rescaled operator $A = tL$, spectral tridiagonal evaluation via LAPACK `dstevd`, rigorous integral a-posteriori error control (Wang & Ye 2017), and cancellation-guarded single-subspace / cache-interleaved lockstep two-vector evaluation. Written completely from scratch (no code copied from `panel/chebyshev`).

## Method and Citations
1. **Saad, Y. (1992)**, "Analysis of some Krylov subspace approximations to the matrix exponential operator," *SIAM J. Numer. Anal.* **29**(1):209–228 (Sections 2–5): symmetric Lanczos projection for $e^{-A}v$ and $\varphi_1(-A)v$, ODE identity $y = b_0 + \varphi_1(-A)(tb_1 - Ab_0)$, generalized residual.
2. **Druskin, V., & Knizhnerman, L. (1991, 1995)**, "Error bounds in the simple Lanczos procedure for computing functions of symmetric matrices and eigenvalues," *USSR Comput. Math. Math. Phys.* **31**(7):20–30 (1991); "Krylov subspace approximation of eigenpairs and matrix functions in exact and computer arithmetic," *Numer. Linear Algebra Appl.* **2**(3):205–217 (1995) (Section 3): convergence of finite-precision three-term Lanczos without reorthogonalization for analytic matrix functions, spectral projection via $T_m = Q\Lambda Q^T$.
3. **Hochbruck, M., & Lubich, C. (1997)**, "On Krylov subspace approximations to the matrix exponential operator," *SIAM J. Numer. Anal.* **34**(5):1911–1925 (Theorem 2): $O(e^{-m^2/(5t\lambda_{\max})})$ convergence of symmetric Lanczos on symmetric PSD operators.
4. **Wang, H., & Ye, Q. (2017)**, "Error bounds for the Krylov subspace methods for computations of matrix exponentials," *SIAM J. Matrix Anal. Appl.* **38**(1):155–187 (Theorem 3.2 & Section 4): rigorous a-posteriori integral error bound
   \[
   \|e^{-A} v - V_m e^{-T_m}(\beta_0 e_1)\|_2 \le \beta_0 \beta_m \int_0^1 \left|e_m^T e^{-s T_m} e_1\right| ds
   \]
   and its $\varphi_1$ analogue using $z'(s) + A z(s) = u$, which rely solely on the Lanczos residual relation $A V_m = V_m T_m + \beta_m v_{m+1} e_m^T$ (even without basis orthogonality) and $\|e^{-(1-s)A}\|_2 \le 1$ for $A \succeq 0$. Evaluated via a 6-panel log-spaced 8-point Gauss–Legendre quadrature (Abramowitz & Stegun Table 25.4) combined with the exact signed integral $\varphi_1/\varphi_2$.
5. **Higham, N. J. (2008)**, *Functions of Matrices: Theory and Computation*, SIAM (Chapter 10 & Section 13.2): cancellation-free $\varphi_1(-z) = -\mathrm{expm1}(-z)/z$ and separate $e^{-A}b_0 + \varphi_1(-A)(tb_1)$ evaluation when strongly damped.
6. **Anderson, E., et al. (1999)**, *LAPACK Users' Guide* (3rd ed., SIAM): `dstevd_` / `dsteqr_` / `dsyevd_` for symmetric tridiagonal / small dense eigendecomposition and `dgemv_` for basis reconstruction.

## External Libraries & Licences
- System **LAPACK** (`liblapack.so`): 3-clause BSD licence.
- System **OpenBLAS** (`libopenblas.so`): 3-clause BSD licence.
- Standard C99 runtime (`libc`, `libm`).

## Frozen Parameters
- `--safety 8.0` (Wang–Ye integral error bound safety divisor; yields 72/72 public cases valid with `max_scaled_error = 0.0697 <= 0.1`).
- `--cancel-guard 1e-13` (upfront and a-posteriori cancellation guard between single-subspace ODE mode and cancellation-free fused two-vector lockstep mode).
- `--check-div 12` (adaptive convergence check cadence `max(4, m / 12)` for $m \ge 24$).
- Compact `uint32` CSR row pointers, session-prescaled $A = tL$, exact `dsyevd_` for $n \le 32$, and cache-interleaved `vpair` gather for lockstep two-vector Lanczos.

## Build and Run
```sh
bash build.sh
./run.sh
```
See `SELECTION.md` and `CALIBRATION.md` for full parameter selection and verification records.
