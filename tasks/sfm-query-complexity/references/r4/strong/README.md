# `sfm-query-complexity` v4 Strong Human Reference (`r4/strong`)

## The reference paper

**D. Chakrabarty, P. Jain & P. Kothari, *Provable Submodular Minimization using Wolfe's Algorithm*, NeurIPS (NIPS) 2014 (`arXiv:1411.0095`)** — analysing the Fujishige–Wolfe minimum-norm-point algorithm (P. Wolfe, *Math. Program.* 11, 1976; S. Fujishige, *Math. Oper. Res.* 5, 1980; S. Fujishige & S. Isotani, *Pacific J. Optim.* 7, 2011).

Under the v4 paper standard a single published paper anchors both halves of the task:

| | anchor | what it is |
| --- | --- | --- |
| Program 50 | this directory | the paper's own algorithm (QR-stabilised Fujishige–Wolfe MNP + Fujishige level-set rounding), tuned in parameters and engineering only |
| Theory 50 | `CJK14` (Theorems 4, 5 & 1) | the guarantee that paper proved for that same algorithm |
| Coupling | pass | the implementation is the analysed algorithm |

so the reference paper itself scores program 50, theory 50, coupling pass, total 50. A submission scoring 50 has matched this paper.

## Selection of the reference paper

Before running any evaluation on the 60 public instances (`samples` 12 + `public` 48), two candidate reference papers were pre-registered in `../SELECTION.md` with 18 configurations each: **CJK14** (Fujishige–Wolfe MNP + Fujishige level-set rounding) and **ALS20** (Axelrod, Liu & Sidford, SODA 2020, `arXiv:1909.00171`, Algorithm 1 + Lemma 3.4 + Lemma 2.2). Under the pre-registered selection rule (lowest aggregate $E_{60}$ subject to beating `r1/weak` on the aggregate and on a majority of families):

- `r1/weak` (`Weak-RandLocal`): $E_{60} = 0.7258$;
- **CJK14** winner (`CJK_18_fh_sing_r0_cf`): **$E_{60} = 0.4496$**, beating `r1/weak` on all **6/6** families;
- **ALS20** best (`ALS_16_xhalf_sing_imp_full_c1.5`): $E_{60} = 0.9221$, failing eligibility (its $O(\log n \log T)$ overhead per 1-sparse step leaves only $T \approx 15\text{--}60 \ll n$ single-coordinate updates within $6n$–$12n$ queries).

## The algorithm and its guarantee

At each major cycle, call Edmonds' greedy linear optimisation oracle on the base polyhedron $\mathcal{B}_f$ at the current iterate $x \in \mathcal{B}_f$, append the extreme vertex $q$ to the vertex pool, and solve the Euclidean minimum-norm problem $\min_{y \in \operatorname{conv}(B)} \|y\|_2^2$ via Wolfe's active-set minor cycles (QR-stabilised affine minimiser with Gram eigendecomposition fallback). At termination (or when the query budget allows no further complete Edmonds chain), round $x$ by Fujishige's level-set rule along `argsort(x)`.

**Guarantee (`CJK14`, arXiv:1411.0095)**:
- **Theorem 4**: for any polytope $\mathcal{B}$ whose vertices have Euclidean norm at most $Q$, after $O(n Q^2 / \varepsilon^2)$ iterations Wolfe's algorithm returns $x \in \mathcal{B}$ with $\|x\|_2^2 \le x^\top q + \varepsilon^2$ for all $q \in \mathcal{B}$, hence $\|x\|_2^2 \le \|x_*\|_2^2 + 2\varepsilon^2$ (an $O(1/t)$ convergence rate).
- **Theorem 5** (robust Fujishige theorem): renumbering $x_1 \le \cdots \le x_n$ and taking $S = \{1, \dots, k\}$ where $k$ is the smallest index with $x_{k+1} \ge 0$ and $x_{k+1} - x_k \ge \varepsilon / n$ yields $f(S) \le f(T) + 2n\varepsilon$ for all $T \subseteq [n]$; for integer-valued $f$ and $\varepsilon = 1/(4n)$, $S$ is an exact minimiser.
- **Theorem 1**: combining Theorems 4 and 5, Fujishige–Wolfe returns an exact minimiser of any integer-valued submodular function $f : 2^V \to \mathbb{Z}$ in $O((n^5\,\mathrm{EO} + n^7) F^2)$ time, where $F := \max_i(|f(\{i\})|,\, |f(V) - f(V \setminus \{i\})|)$.

## Frozen configuration

`CJK_18_fh_sing_r0_cf`, selected strictly by the pre-registered public-only sweep (`../SELECTION.md`):
- Full-history Wolfe active-set QP over all collected extreme vertices of $\mathcal{B}_f$ (QR-stabilised with Gram eigendecomposition fallback; `major_tol = 1e-12`, `alpha_tol = 1e-13`, `rank_tol = 1e-12`);
- Singleton-sorted initial extreme vertex of $\mathcal{B}_f$ (all $n$ singletons cached);
- Exact LSB-first bitmask cache + batched `eval_bits` queries;
- Zero fixed rounding reserve (`ls_reserve = 0`); leftover queries after the last complete Edmonds chain evaluate coarse-to-fine Fujishige level sets along `argsort(x)` (including $\{x < 0\}$ and CJK14 Theorem 5 gap candidates).
- Strictly **no** 1-opt polish, **no** two-stage contraction/zoom, and **no** incumbent block sweep.

## Measured results (60 public instances: 12 samples + 48 public)

| | $E_{60}$ | samples (12) | public (48) | tight ($6n$) | moderate ($12n$) | failures | max case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak reference (`r1/weak`) | 0.7258 | 0.6819 | 0.7367 | 0.8265 | 0.6250 | 0 | 0.67 s |
| **`r4/strong` (this directory)** | **0.4496** | **0.4457** | **0.4506** | **0.7635** | **0.1356** | **0** | **1.01 s** |

Per family (60 public instances): `genrmf_long` 0.4884, `genrmf_wide` 0.3680, `concave_over_modular` 0.4378, `clustered_concave` 0.3946, `logdet_dpp` 0.4830, `cgjs_layered` 0.5257.

The frozen standalone `run.sh` / `solve.py` was re-run over the stdin/stdout JSON-lines protocol on all 60 public instances and reproduced $E_{60} = 0.4496$ with `max_abs_err_diff = 0.0` (exact bit-for-bit match to the sweep).
