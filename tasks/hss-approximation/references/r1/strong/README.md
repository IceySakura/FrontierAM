# Strong reference (50-point anchor) for hss-approximation v1

Published black-box HSS approximation algorithm: Levitt & Martinsson (SIAM J. Sci. Comput. 46(3), 2024, Alg 3.1)
with the SVD basis compression improvement recommended by Amsel, Chen, Duman Keles, Halikias, Musco, Musco,
Persson (SIAM J. Matrix Anal. Appl. 47(2), 2026, Section 5). Reuses a single pair of Gaussian sketches
(Omega, Psi) of width s = floor(budget / 2) across all L levels via block nullification and telescoping propagation.
