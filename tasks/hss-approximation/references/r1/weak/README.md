# Weak reference (0-point anchor) for hss-approximation v1

Global rank-k randomized SVD (Halko-Martinsson-Tropp range finder) compressed exactly into the HSS(L, k)
telescoping format via bottom-up leaf QR, plus a residual leaf diagonal block estimate using leftover matvecs.
Ignores intermediate hierarchical structure across levels 1..L-1; always fits within any budget >= 4k.
