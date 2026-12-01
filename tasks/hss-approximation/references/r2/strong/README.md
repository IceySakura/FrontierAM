# Strong human reference r2 (50-point anchor)

Selected from the pre-registered 96-configuration published-literature grid in `../SELECTION.md` on the 36 public instances (`samples` 12 + `public` 24, 3-seed average; `data/private` untouched).

## Winning configuration (`E_36 = 0.3850` vs `r1 = 0.6525`)

- **Base framework**: Levitt & Martinsson (SISC 46(3), 2024, Alg. 3.1) block nullification with cross-level sketch reuse + Amsel et al. (SIMAX 47(2), 2026, §5) SVD local bases.
- **Symmetry (`sym = on`)**: 1-vector randomized symmetry check reused as sketch column 0; one-sided sketching (`s = Q - 1`, `V = U`) for symmetric inputs (Martinsson, SIMAX 2011 §3.1 / SISC 2016 §4; Halikias & Townsend, NLAA 2024 §3.3).
- **Test matrix (`sketch = block_orth`)**: leaf-block Haar row-orthonormalized Gaussian test blocks (Martinsson & Tropp, *Acta Numerica* 2020 §10.2; Levitt & Martinsson 2024 Remark 4.2).
- **Oversampling + recompression (`oversamp = p_half`)**: internal rank `r = min(k + ceil(k/2), 2k, floor((s - k)/2))` (Levitt & Martinsson 2024 §4), followed by exact bottom-up SVD HSS recompression to rank `k` (Xia et al., NLAA 2010; Massei et al., SISC 2020; Amsel et al. 2026 Alg. 1).
- **Fixed-basis linear core/diagonal recovery (`core = ht_ls(40, 0)`)**: 40 iterations of CGLS (Paige & Saunders, ACM TOMS 1982) solving the global linear least-squares problem for `(D^(0), D^(1..L))` given the fixed nested bases (Halikias & Townsend, NLAA 31, 2024, §3.1 & §3.3).
