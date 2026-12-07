# `galerkin-amg` v3 Strong Human Reference (`r3/strong`)

## The reference paper

**A. Napov & Y. Notay, *An Algebraic Multigrid Method with Guaranteed Convergence Rate*, SIAM J. Sci. Comput. 34(2) (2012) A1079–A1109** (`NN12`) — quality-controlled multiple pairwise aggregation with the Chebyshev AMLI cycle.

Under the v3 paper standard, a single published paper anchors both halves of the task:

| | anchor | what it is |
| --- | --- | --- |
| Program 50 | this directory | the paper's own algorithm, tuned over its own parameters only (no portfolio) |
| Theory 50 | `NN12-T32+AMLI` | the guarantee the paper proved for that same algorithm |
| Coupling | pass | the implementation is the analysed algorithm |

so the reference paper itself scores program 50, theory 50, coupling pass, total 50. A submission scoring 50 has matched this paper.

## The algorithm and its guarantee

At each level, screen strongly diagonally dominant nodes into $G_0$ (Eq. 3.9, zero rows of $P_\ell$), then perform up to $n_{\text{pass}}$ passes of pairwise aggregation (Algorithms 5.1–5.3, CMK priority ordering §5.3) while explicitly enforcing the local aggregate quality bound $\mu(G_k) \le \bar{\kappa}_{\mathrm{TG}}$ (Theorem 3.2 & §5.2) via Cholesky check on the $|G_k| \times |G_k|$ local block. Form the exact Galerkin coarse operator $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$ (which preserves the nonsingular symmetric M-matrix nonnegative-row-sum property, i.e., SWCDDM) and accelerate coarse-grid solves with the degree-$\gamma$ shifted Chebyshev AMLI polynomial $p_\ell(t)$ (Algorithm 4.1, Eqs. 4.3–4.5).

**Guarantee (`NN12-T32+AMLI`)**: for any nonsingular symmetric M-matrix with nonnegative row sum (exact SWCDDM), Theorem 3.2 bounds the two-grid condition number by $\bar{\kappa}_{\mathrm{TG}}$ (including with legal local smoother `l1_jacobi`, $\mathrm{sp}(M_\ell) = \emptyset$), and recursive AMLI yields level-independent $\kappa(Z A) \le \kappa^*(\bar{\kappa}_{\mathrm{TG}}, \gamma)$ provided $\sqrt{\bar{\kappa}_{\mathrm{TG}}} < \gamma$ (e.g., $\bar{\kappa}_{\mathrm{TG}} = 11.5, \gamma = 4 \implies \kappa \le 27.06$). Cycle complexity is $O(\operatorname{nnz}(A))$ conditional on the mean coarsening factor $\tau > \gamma$ (proved only for the 2D 5-point Poisson model problem in Proposition 5.1); removing that assumption on general SWCDDM is the open problem (Simons Problem 2.3 / `OP-00398`).

## Frozen configuration

`NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05`, selected strictly by the pre-registered public-only sweep over the paper's 24-configuration parameter grid (`../SELECTION.md`, sections 2–4):

- Quality-controlled double-pairwise aggregation: $\bar{\kappa}_{\mathrm{TG}} = 8.0$, $n_{\text{pass}} = 2$, target $\tau = 4.0$, `max_agg_size = 32`, `n_stop = 24`;
- Shifted Chebyshev AMLI cycle: $\gamma_{\text{target}} = 3$ allocated inside $\Gamma_{\max}$ on internal levels, interval scaling $\alpha = 0.5$ to match the sharper SSOR two-grid factor;
- RCM-ordered SSOR smoother: $\omega = 1.15$, with remaining cycle-work budget spent on fine-to-coarse extra sweeps up to $\nu_{\max} = 3$.

Completely self-contained (`solve.py` + `run.sh`, NumPy/SciPy/stdlib only, zero repository imports).

## Measured results (60 public instances: 12 samples + 48 public)

| | $E_{60}$ | samples (12) | public (48) | `lean` (7.5) | `standard` (14.0) | failures | max solve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak reference (`r1/weak`) | 1.3647 | 1.3616 | 1.3655 | 1.3414 | 1.3880 | 0 | 0.10 s |
| **`r3/strong` (this directory)** | **0.6347** | **0.6129** | **0.6401** | **0.7437** | **0.5256** | **0** | **0.68 s** |

Per family (60 public cases): `aniso_swirl_2d` 0.6288, `cutcell_neumann_2d` 0.5595, `jump_coeff_3d` 0.7352, `spe10_channel_2d` 0.7604, `stretched_graded_2d` 0.6390, `suitesparse_graph` 0.4850.

The frozen standalone `./run.sh` reproduces $E_{60} = 0.6346502855$ (`0.6347`), matching the sweep digit for digit.
