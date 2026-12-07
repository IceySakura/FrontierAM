# `hss-approximation` v5 Strong Human Reference (`r3/strong`)

## The reference paper

**N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson, *Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, SIAM J. Matrix Anal. Appl. (SIMAX) 47(2) (2026) 586–621 (arXiv:2505.16937)** — **Algorithm 2 and Theorem 13**.

Under the v5 paper standard a single published paper anchors both halves of the task:

| | anchor | what it is |
| --- | --- | --- |
| Program 50 | this directory | Algorithm 2 of Amsel et al. (2026), tuned over its own parameter & stability grid only |
| Theory 50 | `AMSEL26-T13` | Theorem 13 proved in the same paper for Algorithm 2 |
| Coupling | pass | the implementation is the analysed algorithm |

so the reference paper itself scores program 50, theory 50, coupling pass, total 50.

## The algorithm, its guarantee, and budget parameter reduction

At each level $\ell = L, \dots, 1$, Algorithm 2 sketches $A^{(\ell+1)}$ and $(A^{(\ell+1)})^\top$ with fresh i.i.d. Gaussian matrices via the telescoping recursion eq. (4.3), applies block nullification ($P_i^{(\ell)} = \operatorname{null}(\Omega_i^{(\ell)})$, $Q_i^{(\ell)} = \operatorname{null}(\Psi_i^{(\ell)})$), extracts local left/right bases $U_i^{(\ell)}, V_i^{(\ell)}$ as the top singular vectors of $Y_i^{(\ell)} P_i^{(\ell)}$ and $Z_i^{(\ell)} Q_i^{(\ell)}$, and forms $D_i^{(\ell)} = (I - U_i U_i^\top) \widetilde{Y}_i \widetilde{\Omega}_i^\dagger + U_i U_i^\top [(I - V_i V_i^\top) \widetilde{Z}_i \widetilde{\Psi}_i^\dagger]^\top$.

**Guarantee (`AMSEL26-T13`)**: for any $A \in \mathbb{R}^{N \times N}$ and $s \ge 3k + 2$, using $O(sL)$ matrix-vector products and $O(NksL + Ns^2)$ extra arithmetic (e.g. $s = 5k$: $O(kL)$ queries), Algorithm 2 returns $B \in \mathcal{S}_{L,k}$ with $\mathbb{E}\|A - B\|_F^2 \le C \cdot L \cdot E_{L,k}(A)$ for an absolute constant $C$.

**Parameter reduction under the benchmark query budgets**: in the tight budget regime ($Q = 10k\text{--}12k$, $Q_{\text{side}} = 5k\text{--}6k$) and partially in the moderate regime ($Q = 5kL$, $Q_{\text{side}} = 2.5kL$), Theorem 13's own requirement ($4sL + 2k$ queries with $s \ge 3k+2$, or $2sL$ with shared diagonal sketch) exceeds the query budget. Accordingly, the implementation selects the number of refreshed levels $R = \max(1, \min(L, \lfloor Q_{\text{side}} / s_{\text{target}} \rfloor))$ evenly partitioning $\{L, \dots, 1\}$, draws completely fresh independent Gaussian sketches via eq. (4.3) at those $R$ levels ($R \in \{2, 3\}$ on moderate budgets; $R = 1$ on tight budgets where $Q < 4 s_{\text{target}}$; $R = L$ literal Algorithm 2 whenever $Q \ge 2 L s_{\text{target}}$), and propagates the sketch across unrefreshed levels using the same paper's §4.4 telescoping identity. This reduced-budget regime is **not** covered by Theorem 13.

## Frozen configuration

`A2_6k_unif_os_exact`, selected strictly by the pre-registered 42-configuration public-only sweep (`../SELECTION.md`, sections 2–4):

- Pure i.i.d. standard Gaussian two-sided sketching (`seed = 20261207 + N*17 + k*13 + budget`); no symmetry test, no block-orthogonal test matrices, no Halikias–Townsend CGLS;
- Target per-level sketch width $s_{\text{target}} = 6k$, uniform column allocation across the $R$ refreshed levels, shared basis/diagonal sketch, sketched root block $D^{(0)}$, exact Moore–Penrose pseudoinverse (`rcond = 1e-12`);
- Internal oversampling rank $r = \min(k + \lceil k/2 \rceil, 2k - 1)$ whenever every refreshed level has $s_\ell \ge 3r + 2$, followed by exact bottom-up truncated-SVD HSS recompression back to rank $k$ using Algorithm 1 of the same paper (Amsel et al. SIMAX 2026 §3).

## Provenance and exact verification

`solve.py` is self-contained (NumPy + stdlib only, no repository imports) and speaks the task's stdin/stdout JSON-lines protocol via `run.sh`.

Measured on the 60 public v5 instances (12 samples + 48 public):

| | $E_{60}$ | samples (12) | public (48) | tight | moderate | failures | max case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak reference (`r1/weak`) | 1.8282 | 1.8973 | 1.8109 | 1.8342 | 1.8223 | 0 | 0.10 s |
| **`r3/strong` (this directory)** | **0.7603** | **0.6462** | **0.7889** | **1.0267** | **0.4939** | **0** | **1.14 s** |

Per family (60 public cases): `suitesparse_schur` 0.775, `matern_kernel` 0.759, `bie_kernel` 0.636, `convdiff_exp` 0.889, `frac_laplacian` 0.940, `adversarial_coupled` 0.563.

The frozen standalone `./run.sh` was re-run end-to-end over the JSON-lines protocol on all 60 public instances and reproduced $E_{60} = 0.7603$ digit for digit.
