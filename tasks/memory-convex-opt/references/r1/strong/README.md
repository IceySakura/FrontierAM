# Strong human reference r1 (50-point anchor): Low-Rank Spectral-Truncated Shor's r-Algorithm

Selected from the pre-registered 76-configuration public sweep in `../SELECTION.md` on the 36 public instances (`samples` 12 + `public` 24; `data/private` untouched), achieving `E_36 = 4.3725` (`public` 24: `4.3217`, max `0.614 s`) vs weak projected subgradient `6.3336`.

## Published literature basis
- **Shor (Springer, 1985)** & **Kappel–Kuntsevich (*Comput. Optim. Appl.*, 2000)**: r-algorithm space dilation metric $H_k = B_k B_k^\top$ with exact symmetric rank-1 contraction ($\alpha = 2.0$, $\beta^2 = 0.25$) and geometric step adaptation ($h_0 = 0.35$, up $1.2$, down $0.8$).
- **Low-rank spectral compression within `M_bytes`**: stores $H = I - U \operatorname{diag}(s) U^\top$ using `float32` orthonormal basis $U \in \mathbb{R}^{d \times r}$ ($r = \lfloor(M - 32 - 20d)/(4d+8)\rfloor$) with exact $(r+1)\times(r+1)$ eigendecomposition and spectral truncation per step.
