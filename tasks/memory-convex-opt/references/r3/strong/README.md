# `memory-convex-opt` v3 Strong Human Reference (`r3/strong`)

## The reference paper

**C. Lemaréchal, A. Nemirovskii & Y. Nesterov, *New variants of bundle methods*, Mathematical Programming 69 (1995) 111–147** — the bundle-level (BL) method.

Under the v3 standard a single published paper anchors both halves of the task:

| | anchor | what it is |
| --- | --- | --- |
| Program 50 | this directory | the paper's own algorithm, tuned in parameters and engineering only |
| Theory 50 | `LNN95-BL` | the guarantee the paper proved for that same algorithm |
| Coupling | pass | the implementation is the analysed algorithm |

so the reference paper itself scores program 50, theory 50, coupling pass, total 50. A submission scoring 50 has matched this paper.

## The algorithm and its guarantee

Maintain a piecewise-linear lower model $m_k$ from the collected cuts; set $\overline{f}_k$ to the best value seen and $\underline{f}_k = \min_X m_k$; choose the level $\ell_k = \lambda \overline{f}_k + (1-\lambda)\underline{f}_k$; take the new iterate as the projection of the current point onto $\{x \in X : m_k(x) \le \ell_k\}$, relaxed by $\gamma$ and projected back onto the unit ball.

**Guarantee (`LNN95-BL`)**: for any closed convex $f$ and compact convex $X$, an $\varepsilon$-solution is reached in $O(C(\lambda) M^2 D_X^2 / \varepsilon^2)$ iterations, where $M$ bounds the subgradient norms and $D_X$ is the diameter of $X$. Here $M = 1$ and $D_X = 2$, i.e. $O(\varepsilon^{-2})$ queries — unimprovable for general nonsmooth convex optimisation (Nemirovski–Yudin 1983). The paper's theorem says nothing about persistent memory; the bounded bundle, aggregation and packing below are engineering added to fit $M_{\text{bytes}}$, and are **not** covered by it. Closing that gap is the natural target of the theory part.

## Frozen configuration

`F6a_lvl_f32_l0.0_g1.65`, selected strictly by the pre-registered public-only sweep over the paper's own 22-configuration grid (`../SELECTION.md`, sections 2–4):

- $\lambda = 0.0$ (level at the model minimum), $\gamma = 1.65$ (relaxation of the projection step);
- sequential reference point $x_{\text{ref}} = x_t$ (LNN 1995 Algorithm 2.1, as opposed to Kiwiel's proximal variant);
- bundle bounded by the byte budget, with exact KKT-preserving pairwise Kiwiel aggregation of the two smallest-multiplier active cuts when full;
- cuts packed as `float32`;
- the level projection is solved as the dual non-negative least-squares QP.

Only parameters and engineering differ from the paper; the algorithm's logic (lower model, level, projection) is unchanged.

## Provenance of the code

`solver.py` is not a re-implementation. Its algorithmic body was extracted verbatim, as the AST dependency closure of `f6_init` / `f6_step`, from `../r2/sweep.py` — the harness that produced the sweep table — so the frozen reference is line-for-line the measured implementation. It is self-contained (NumPy + stdlib only) and exposes the task's stepper API, `init_state(d, T, M_bytes)` and `step(d, T, M_bytes, t, f, g, state)`.

## Measured results (60 public instances: 12 samples + 48 public)

| | $E_{60}$ | samples | public | tight | subquadratic | failures | max case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak reference (projected subgradient) | 8.4575 | 8.4878 | 8.4499 | — | — | 0 | 0.13 s |
| **`r3/strong` (this directory)** | **2.7549** | 2.8031 | 2.7428 | 2.8811 | 2.6287 | 0 | 2.86 s |

Per family: `maxq` 0.109, `mxhilb` 1.939, `chained_lq` 5.788, `chained_cb3_i` 0.000, `chained_cb3_ii` 0.721, `memory_barrier` 7.972.

The frozen file was re-run on all 60 instances and reproduced $E_{60} = 2.7549$, matching the sweep digit for digit.
