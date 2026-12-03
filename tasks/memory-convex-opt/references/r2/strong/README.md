# Strong human reference r2 (50-point anchor): Bounded-Memory Level Bundle Method with Known Optimal Value $F^*=0$

Selected from the pre-registered 101-candidate public sweep in `../SELECTION.md` (written 2026-12-03 08:42 UTC before any sweep) on the 60 v2 public instances (`samples` 12 + `public` 48; `data/private` untouched), achieving `E_60 = 2.4975` (`public` 48: `2.4827`, `tight`: `2.9297`, `subquadratic`: `2.0652`, 0 failures, max single-instance sweep time `3.90 s`) vs `r1/strong` `4.5061` and weak projected subgradient `6.3041`.

## Published literature basis

- **Lemaréchal, Nemirovski & Nesterov (*Math. Program.* 69, 1995, Algorithm 2.1)**: Level Method projecting the current iterate $x_t$ onto the cutting-plane level polyhedron $L_t = \{z : g_j^\top z + c_j \le \ell_t,\ j=1,\dots,m\}$ with target level $\ell_t = \lambda f_{\text{best}} + (1 - \lambda) f_{\text{low}} = 0.35\, f_{\text{best}}$ exploiting the known exact optimal value $f_{\text{low}} = F^* = 0$ (exact dual NNLS QP solved via Lawson–Hanson active set, followed by Euclidean ball projection $\Pi_{B_2^d}$).
- **Kiwiel (*LNCIS* 74, Springer 1985; *Math. Program.* 46, 1990) & de Oliveira–Sagastizábal (*SIAM J. Optim.* 24, 2014)**: Bounded-memory cutting-plane bundle management and aggregation — drops the most-slack inactive cut at the projected point $p_t$, or performs exact KKT-preserving pairwise convex aggregation of the two smallest-multiplier active cuts when all cuts are active.
- **Exact `M_bytes` memory layout**: Stores a 16-byte header (`f_best`, `m_cur`), `x` (`float64`, $8d$ B), `x_best` (`float64`, $8d$ B), and up to $m_{\max} = \min(48, \lfloor (M_{\text{bytes}} - 16 - 16d) / (2d + 12) \rfloor)$ cutting planes using `float64` intercepts $c_j$ (8 B) and per-vector symmetric 16-bit quantized subgradients (`float32` scale + `int16[d]`, $2d + 4$ B per cut):
  - `tight` ($M = 64d$): $m_{\max} = 21\text{--}23$ cutting planes ($d \in [64, 192]$);
  - `subquadratic` ($M = 8 \cdot \operatorname{round}(2.8\, d^{1.35})$): $m_{\max} = 36\text{--}48$ cutting planes ($d \in [64, 192]$).
