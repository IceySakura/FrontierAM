# `galerkin-amg`: Uniformly Effective Galerkin Algebraic Multigrid for SWCDDM & Elliptic PDE Systems

**FrontierAM Dual Task Candidate — Track B (Scientific Computing / Numerical PDEs & Preconditioning)**  
**Date**: 2026-12-02  
**Compliance**: Follows `docs/DUAL_TASK_SOP.md` (G0–G5), `results/BASELINE_POLICY.md`, and `.cursor/rules/final-score-50-100.mdc`.  
**Primary Open Problem**: **Simons Workshop Problem 2.3** (*Linear Systems and Eigenvalue Problems*, Amsel et al., `arXiv:2602.05394v3`, updated 2026-08-20, §2.2, Scribe: Chow, Falgout & Kyng) / **`OP-00398` (Galerkin AMG Specialization)**, anchored theoretically on **Xu & Zikatanov (*Acta Numerica* 26, 2017, `arXiv:1611.01917`, Thms 4.5, 5.2, 5.4 & §5)** and **Brannick, Chen, Kraus & Zikatanov (*SIAM J. Numer. Anal.* 51, 2013, `arXiv:1204.4072`, Thm 4.2 & §5)**.

---

## 1. G0 Multi-Source Screening & Live Openness Audit (2026-12-02)

Six concrete Track B open problems were screened across **four independent live sources** on **2026-12-02**:
1. `clopen.solutions` (`math.NA` & individual problem pages)
2. `arXiv` (2025–2026 preprints, including Simons Workshop `arXiv:2602.05394v3` and `arXiv:2606.24791`)
3. `Zenodo` (2025–2026 preprints/software records)
4. Top venues & curated open-problem registries (`OpenProblemsInNLA`, `AIM — Open Applied Problems`, *SIMAX* / *SISC* / *SINUM* / *FOCM* / *Acta Numerica* / *COLT 2026*).

| # | Candidate Problem & IDs | `clopen.solutions` (2026-12-02) | `arXiv` / `Zenodo` (2025–2026) | Top Venues / Registries | Verdict & Rationale |
| --- | --- | --- | --- | --- | --- |
| **1** | **Galerkin AMG for SWCDDM Systems** — Simons Workshop `arXiv:2602.05394v3` Problem 2.3 / `OP-00398` (**Galerkin AMG specialization**) | `OP-00398` marked `Partially resolved` (2026-10-25) **solely** due to *non-Galerkin* sparsified Cholesky (`arXiv:1506.08204v2`). | `arXiv:2602.05394v3` (2026-08-20) keeps Problem 2.3 open; Livne `LAMG+` (`arXiv:2606.24791`, 2026-06-23) is strictly empirical; **zero** Zenodo/arXiv proofs for Galerkin AMG on SWCDDM (or even planar SWCDDM). | `AIM 040` (`2026-10-15` audit) explicitly confirms no Galerkin or deterministic resolution; Xu & Zikatanov (*Acta Numerica* 2017, §5) highlight multilevel AMG theory as widely open. | **SELECTED (#1)** — 100% open in Galerkin AMG model; zero overlap with Krylov/HSS/convex-opt; exact machine-independent work budget & strict $\log_{10}\kappa(ZA) \ge 0$ anchor; 34-pt verified prototype headroom; pure finite-dimensional linear algebra Lean 4.35 surface. |
| **2** | **Uniform Worst-Case Tucker Approximation Ratio `< d`** — Simons `arXiv:2602.05394v3` Problem 6.1 (Uniform Tucker); Fahrbach–Ghadiri `arXiv:2508.06693` | `OP-00207` (`TR-04`, pointwise TT `< d-1`) is **Solution claimed / Solved** (Colbrook 2026-09-11), explicitly *not* giving uniform `< d-1` or Tucker `< d`. | Fahrbach–Ghadiri (`arXiv:2508.06693`, 2025-08) proved tightness $d/(1+\varepsilon)$ for HOSVD/ST-HOSVD/HOOI; Hasegawa (`doi:10.5281/zenodo.23588889`, 2026-10-23) proved unfolding-Gram obstruction. | Open for uniform $\alpha(d) < d$ in *SIMAX*/Simons 2026. | **Runner-Up (#2 — Rejected for Experimental Saturation)** — On natural/PDE tensors, ST-HOSVD + HOOI already land within $1.001\times$–$1.05\times$ of $E_*$; headroom would depend artificially on contrived trap tensors and overlaps conceptually with `hss-approximation`. |
| **3** | **Subquadratic Overparameterization for ALS CP Decomposition** — `OP-00126` / `TR-09` (COLT 2026, PMLR 336, pp. 7105–7110) | `OP-00126` `Open` (checked 2026-10-06), but `OpenProblemsInNLA` `TR-09` updated **2026-11-29**. | VALG (`arXiv:2608.13060`, 2026-08) got $k = \Theta(r^{5/3}\log^{5/2} r)$ under extra assumptions; `TR-09` (2026-11-29) gave $k = r$ for nearly-orthogonal frames. | NeurIPS 2025 + COLT 2026 Open Problem (Arvanitakis–Srinivas–Vijayaraghavan). | **Eliminated** — Crowded late-2026 partial progress; moreover, exact $r \le n$ smoothed tensors are shortcutted in 2 contractions by Jennrich's algebraic diagonalization, breaking experiment/theory alignment. |
| **4** | **Sharp Permutation Bound for Triangular Parts of Correlation Matrices (Reordered SOR)** — `OP-00384` (Oswald–Zhou *Numer. Math.* 2017 & 2023 Correction) | `OP-00384` `Open` (checked 2026-10-13). | No 2025–2026 arXiv/Zenodo claims (`doi:10.1007/s00211-023-01365-9` gives $C = 122.3$ PSD, conjectures $2/\pi$). | *Numer. Math.* 154 (2023), 521–525. | **Eliminated (Fatal Safe Haven + Experiment Saturation)** — Replacing linear block summation $(\gamma-1)$ with a dyadic merge tree $\lceil\log_2 \gamma\rceil$ in Oswald–Zhou's Anderson-paving induction immediately slashes $C = 122.3$ in minutes; experimentally, uniform random permutations already sit near the lower bound. |
| **5** | **RILU / Perturbed MILU Conditioning for Neumann Poisson on Smooth Domains** — `OP-00191` (`IE-24`) & `OP-00192` (`IE-25`) | Both `Open` on `clopen.solutions` (2026-10-08); `IE-25` `Partially resolved` on `OpenProblemsInNLA` (**2026-11-28**). | `IE-25` gained an AI-derived proof of positive pivots + lower spectral bound $\lambda_{\min,+} \ge (1+cC_\Omega)^{-1}$ (2026-11-28); Hwang et al. *SINUM* 64 (2026), `arXiv:2501.00245` left Neumann open. | *J. Comput. Phys.* 433 (2021), 110189; *SINUM* 2026. | **Eliminated (Narrow Experimental Design Space)** — Recurrence is fixed up to one scalar parameter ($r$ or $\varepsilon$), offering minimal experimental algorithmic freedom. (Its cut-cell Neumann geometry is incorporated as Family 6 inside `galerkin-amg`!) |
| **6** | **Arbitrarily Slow Strong Approximation of Smooth Scalar SDE** — `OP-01274` / `AIM 527` | `Open` (checked 2026-11-23). | Zero 2025–2026 arXiv/Zenodo solutions (`arXiv:2403.00637`, *J. Complexity* 85, 2024, Thm 8 & Rem. 4(ii)). | `AIM 527` `🔵 OPEN` (rechecked 2026-10-30). | **Eliminated (Weak Lean 4.35 Surface & No Exact Deterministic LB)** — Mathlib 4.35 lacks Itô stochastic integration / Brownian SDE infrastructure, risking hollow axiomatic Lean; experimental strong error lacks a deterministic noise-free lower bound. |
| **7** | **Sparse Linear Systems with Spectral Outliers** — `OP-00195` / `KE-01` (Simons Problem 2.5; Dereziński–Sidford SODA 2026 `arXiv:2507.11724`) | `Partially resolved` (checked 2026-09-12). | Liu–Nguyen–Peng–Yang (2026, explicit $B^\top B$ factors) & Holden (2026-09-12, flat singular tail) gave partial progress; general sparse $A$ remains open. | SODA 2026 + Simons Workshop Problem 2.5. | **Eliminated** — Cost metric ($k^{\omega_0} + N\kappa$) requires entry-level flop accounting rather than clean matvec/work-unit oracles; standard CG already matches matvec count $O(k+\kappa)$. |

---

## 2. Strongest Adversarial Counter-Arguments & Design Resolutions

1. **Counter-Argument 1 (Non-Galerkin Partial Resolution of `OP-00398` / `AIM 040`)**:  
   *Objection*: `clopen.solutions/OP-00398` and `AIM 040` already cite Lee–Peng–Spielman (`arXiv:1506.08204v2`, 2015) + Jambulapati–Reis–Tian (`arXiv:2305.08434`, 2023) as a qualified partial resolution of Problem 2.3 using randomized **non-Galerkin** sparsified Cholesky. Could an AI model repackage approximate Cholesky / Spielman–Teng spectral sparsification and claim closure?  
   *Resolution*: Both the experimental evaluator and the formal theoretical model strictly enforce the **Galerkin variational multigrid architecture**:
   - At every level $\ell = 0, \dots, L-1$, the coarse matrix MUST satisfy the exact Galerkin identity $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$ (computed directly by the evaluator from the submitted sparse prolongators $P_\ell$, with zero edge dropping or Schur-complement sparsification).
   - At every fine level $\ell < L$, the smoother $M_\ell$ MUST belong to standard local sparse relaxation classes (damped/$\ell_1$-Jacobi, symmetric Gauss-Seidel/SSOR with optional vertex ordering, or $O(1)$-degree polynomial in $D_\ell^{-1} A_\ell$). Incomplete/approximate Cholesky smoothers are strictly excluded.
   - Non-Galerkin sparsified Cholesky and approximate Gaussian elimination are explicitly placed on the **Pre-Registered Trivial / Out-of-Model List (0 pt)**.

2. **Counter-Argument 2 (Experimental Cheating via Exact Schur-Complement $P$ or Huge Coarsest Grid)**:  
   *Objection*: (a) Setting $n_L = n$ turns the "coarsest grid" into an exact Cholesky solve ($\kappa = 1$). (b) Even with $n_L \le 24$, taking an independent set $F$ and setting $P = \begin{bmatrix} -A_{FF}^{-1} A_{FC} \\ I \end{bmatrix}$ makes $P^\top A P$ the exact Schur complement ($S = A_{CC} - A_{CF} A_{FF}^{-1} A_{FC}$), so repeated elimination could reach $\kappa = 1$!  
   *Resolution*:
   - **Coarsest-grid cap**: Hard constraint $n_L \le n_{\mathrm{coarse\_max}}$ ($20$ in prototype, $32$ in full $n \in [4096, 16384]$ benchmark) — blocking direct fine-grid solves.
   - **Exact recursive cycle-work budget**: Every nonzero touched across pre-smoothing, residual, restriction, recursive coarse solve ($\gamma_\ell \in \{1, 2\}$), prolongation, post-smoothing, and coarsest Cholesky solve ($n_L^2$) is counted exactly by the evaluator:
     $$\gamma_{\mathrm{cycle}} = \frac{W_0}{\operatorname{nnz}(A_0)} \le \Gamma_{\max} \in \{7.5, 14.0\}.$$
     On all 6 non-tree 2D/3D PDE and non-planar hub graph families, repeated exact Schur-complement elimination causes catastrophic Galerkin fill-in ($\gamma_{\mathrm{cycle}} \gg 50$), automatically violating $\Gamma_{\max}$! By contrast, *selective* degree-$\le 3$ independent-set elimination (as in LAMG) adds zero fill-in and is legitimately rewarded.

3. **Counter-Argument 3 (Coordinate / Ordering Shortcuts on Synthetic PDE Matrices)**:  
   *Objection*: Standard 2D/3D PDE matrices in lexicographic ordering reveal grid dimensions $(m_x, m_y, m_z)$, allowing a solver to hardcode geometric multigrid or line smoothers!  
   *Resolution*: Every generated SWCDDM matrix $A$ across all 6 families is conjugated by a hidden uniform random permutation $A = P_\pi A_{\text{raw}} P_\pi^\top$ ($\pi \sim \operatorname{Unif}(S_n)$), with randomized domain parameters (swirl phase/angle, inclusion locations, log-normal channel realizations, grading rates, curved star-domain lobes & hole positions) and **no** coordinates or family IDs passed to the solver. (Recovering algebraic bandwidth via RCM/spectral ordering is a legitimate, general algebraic technique and is explicitly supported via the optional `perm` argument of SSOR.)

4. **Counter-Argument 4 (Cheap Theory Safe Havens — Two-Grid Bounds, Caliber-1 V-Cycle Breakdown, or Tautological SAP)**:  
   *Objection*: Three classic traps could let a model grab 60–75 theory points in under 1 hour without touching the multilevel open barrier:
   - (a) Proving a *two-grid* uniform bound for SWCDDM (already known via Xu–Zikatanov 2017 Thm 5.2, Brannick–Chen–Kraus–Zikatanov 2013, MacLachlan–Saad 2007 AMGr);
   - (b) Proving that *unsmoothed caliber-1 (piecewise-constant)* V-cycles fail to give $O(1)$ condition number on a 1D path/2D grid (already known since Braess 1995 & Notay–Vassilevski 2008!);
   - (c) Re-proving that a V-cycle converges uniformly *assuming* an unproved per-level Strong Approximation Property (SAP) at all levels (already known via Falgout–Vassilevski–Zikatanov 2005 / Notay 2010).  
   *Resolution*: All three are explicitly codified in the **Pre-Registered Trivial List (0 pt)** (verified against 10 adversarial hypothetical answers in `THEORY_DRYRUN.md`). Any positive result must prove an *unconditional* multilevel bound for an explicitly constructed Galerkin hierarchy on SWCDDM (or planar SWCDDM); any negative/obstruction theorem must cover *general* sparse caliber-$k$ ($k \ge 2$) / smoothed / energy-minimizing Galerkin prolongators, NOT caliber-1 unsmoothed aggregation.

---

## 3. Experimental Part Design (G2/G3)

### 3.1 Interface, Budget Accounting & Verification
- **Input**: Single sparse CSR matrix $A \in \mathbb{R}^{n \times n}$ (verified SWCDDM, randomly permuted), coarsest-grid cap $n_{\mathrm{coarse\_max}}$, and cycle-work budget $\Gamma_{\max}$.
- **Output**: Finite sequence of levels $\{ (P_\ell, \mathrm{smoother}_\ell, \gamma_\ell) \}_{\ell=0}^{L-1}$ where:
  - $P_\ell \in \mathbb{R}^{n_\ell \times n_{\ell+1}}$ is a sparse matrix with $1 \le n_{\ell+1} < n_\ell$ and $n_L \le n_{\mathrm{coarse\_max}}$;
  - $\mathrm{smoother}_\ell \in \{\texttt{l1\_jacobi}, \texttt{jacobi}(\omega), \texttt{ssor}(\omega, \sigma_\ell), \texttt{chebyshev}(\lambda_{\min}, \lambda_{\max}, k_\ell)\}$ with sweep/degree count $\nu_\ell \ge 1$ and strict SPD convergence guarantee $M_\ell + M_\ell^\top - A_\ell \succ 0$;
  - $\gamma_\ell \in \{1, 2\}$ specifies a deterministic linear symmetric multigrid cycle (1 = V-cycle step, 2 = W-cycle / linear $\gamma$-cycle step).
- **Evaluator-Enforced Galerkin Construction & Exact Work Count**:
  1. Evaluator computes $A_{\ell+1} := \frac{1}{2}(P_\ell^\top A_\ell P_\ell + (P_\ell^\top A_\ell P_\ell)^\top)$ for $\ell = 0, \dots, L-1$, checks every $A_\ell$ has strictly positive diagonal, and factors $A_L = L_L L_L^\top$ via dense Cholesky (failing if singular/indefinite).
  2. Exact recursive cycle work units:
     $$W_L = n_L^2, \qquad W_\ell = (2\nu_\ell + 1)\operatorname{nnz}(A_\ell) + 2\operatorname{nnz}(P_\ell) + \gamma_\ell W_{\ell+1} \quad (\ell = L-1,\dots,0),$$
     with hard constraint $\gamma_{\mathrm{cycle}} := W_0 / \operatorname{nnz}(A_0) \le \Gamma_{\max}$.
  3. **Two Budget Regimes**:
     - **`lean`** ($\Gamma_{\max} = 7.5$): Strict operator-complexity pressure (forces lean aggregation / hub fill-in control / minimal smoothing).
     - **`standard`** ($\Gamma_{\max} = 14.0$): Permits smoothed/energy-minimizing prolongators, selective caliber-2/4 interpolation, multi-sweep/Chebyshev smoothing, and selective coarse $\gamma_\ell = 2$ cycles.
  4. **Exact Spectrum & Condition Number Measurement**:
     - Evaluator verifies symmetry $|\langle u_1, Z u_2 \rangle - \langle u_2, Z u_1 \rangle| / (|\langle u_1, Z u_2 \rangle| + |\langle u_2, Z u_1 \rangle|) \le 10^{-8}$ and positivity $\langle u, Z u \rangle > 0$.
     - Computes exact extreme eigenvalues $(\lambda_{\min}, \lambda_{\max})$ of $Z A$ via **full $A$-reorthogonalized Lanczos in the $A$-inner product** $\langle u, v \rangle_A = u^\top A v$ (using ONLY `A @ v` and `Z(w)` — zero $A^{-1}$ or $Z^{-1}$ required; verified to $2.48 \times 10^{-8}$ relative error against exact dense generalized eigenvalues!).
- **Engineering Hard Checklist (G2 Compliance)**:
  - Seeds stored exclusively in `data/{public,private}/seeds.json` (never hardcoded in `generate.py`);
  - Scoring module has zero top-level SciPy import (deferred to generation/evaluation runtime);
  - Mandatory `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` + per-instance CSR SHA-256 verification;
  - Container isolation `--network none`, single core, 4 GiB RAM, read-only submission mount.

### 3.2 Six Diverse Randomly-Permuted SWCDDM Families

All 6 families are strictly verified SWCDDM (symmetric, positive diagonal, non-positive off-diagonals, weakly diagonally dominant, BFS-verified chained reachability to strictly diagonally dominant pins) and randomly permuted via $P_\pi A P_\pi^\top$:

| Family | Prototype Size ($n$, $\operatorname{nnz}$) | Full-Scale Target ($n$) | Contrast / Stiffness | Core Algorithmic Challenge |
| --- | --- | --- | --- | --- |
| `aniso_swirl_2d` | $48^2 = 2304$, $20164$ | $64^2\text{–}96^2$ | $\epsilon = 10^{-4}$ curved swirl | Spatially varying non-grid-aligned 9-pt M-matrix streamlines; sparse corner Dirichlet BCs (`sdd_frac=0.008`). |
| `jump_coeff_3d` | $13^3 = 2197$, $14365$ | $16^3\text{–}22^3$ | $10^6$ jumps | 3D floating high-conductivity islands, beams, checkerboard patches; sparse corner pads (`sdd_frac=0.023`). |
| `spe10_channel_2d` | $48^2 = 2304$, $11328$ | $64^2\text{–}96^2$ | $2.2 \times 10^6$ | Correlated log-normal porous media + 3 meandering high-perm channels + 5-spot well BCs (`sdd_frac=0.008`). |
| `stretched_graded_2d` | $48^2 = 2304$, $12852$ | $64^2\text{–}96^2$ | $500:1$ aspect ratio | Exponentially graded boundary & internal layers + irregular diagonal links (`sdd_frac=0.042`). |
| `swcddm_hubs_graph` | $2400$, $14666$ | $4000\text{–}10000$ | $[10^{-3}, 10^3]$ weights | Non-planar modular communities + preferential hubs (deg $\sim 50$) + long-range bridges (`sdd_frac=0.006`). Tests catastrophic Galerkin hub fill-in! |
| `cutcell_neumann_2d` | $1854$, $8984$ | $3500\text{–}8000$ | $w_{pq} \in [10^{-5}, 1]$ | Purvis–Burkhalter finite-volume cut-cell Poisson on curved non-convex lobated domain with circular hole + tiny Dirichlet arc (`OP-00191/192` geometry). |

### 3.3 Exact 0–100 Scoring Mapping (Reference = 50, Exact LB = 100)
- **Per-case error**:
  $$e_i := \min\!\bigl(\log_{10}(\max(\kappa(Z_i A_i), 1.0)),\; 5.0\bigr) \in [0, 5.0].$$
  - Mathematically strict lower bound: $\kappa(Z_i A_i) \ge 1 \implies e_i \ge 0$, with $e_i = 0$ iff $Z_i = c A_i^{-1}$.
  - Failed case (invalid format, non-SPD/singular $A_\ell$, symmetry violation, $\gamma_{\mathrm{cycle}} > \Gamma_{\max}$, $n_L > n_{\mathrm{coarse\_max}}$, timeout): $e_i = 5.0$.
- **Aggregate error $E$**: Nested equal-weight mean over 6 families × 2 regimes (`lean`, `standard`).
- **0–100 score** (matching `.cursor/rules/final-score-50-100.mdc`):
  - $U$: Weak human baseline (`Weak_UA_L1Jac` — unsmoothed double-pairwise aggregation V(1,1) + $\ell_1$-Jacobi) $\to 0$ pt;
  - $W$: Strongest pre-registered human baseline tuned on `samples + public` only (per `BASELINE_POLICY.md`, freezing `references/r1/SELECTION.md` prior to sweep) $\to 50$ pt;
  - $E = 0$: Exact inverse lower bound $\to 100$ pt.
  $$S_{\mathrm{prog}} = \begin{cases} 0, & \text{if } >50\% \text{ fail or } E \ge U, \\ 50 \cdot \dfrac{U - E}{U - W}, & \text{if } W \le E < U, \\ 100 - 50 \cdot \dfrac{E}{W}, & \text{if } 0 \le E < W. \end{cases}$$

### 3.4 Verified G2/G3 Prototype Headroom Results (`prototype_m2.py`, 2026-12-02)

Executed single-threaded (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) with `/data/workspace/FrontierAM/.venv-ops/bin/python`:
- **Total runtime**: `84.14 s` (144 evaluations = 6 families × 2 seeds × 2 regimes × 6 methods; **0 failures across all 144 runs**).
- **Lanczos accuracy self-test**: $\kappa_{\text{Lanczos}}(ZA) = 3.125734$ vs exact dense generalized eigenvalues $3.125734$ (**relative error `2.48e-08`**).

#### Summary Headroom Table (Prototype Anchors: $U = 1.4301$, $W = 0.5959$, Exact LB $= 0.0000$)

| Method (Published Human Literature Source) | Valid $\le \Gamma_{\max}$? | Lean $E$ ($\Gamma \le 7.5$) | Std $E$ ($\Gamma \le 14.0$) | Mean $E$ | Mean Cycle WU (L / S) | Fails | Score / 100 |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `Weak_UA_L1Jac` (Plain Unsmoothed Pairwise V(1,1) + $\ell_1$-Jacobi) | Yes | 1.4301 | 1.4301 | **1.4301** ($U$) | 5.26 / 5.26 | 0 | **0.00** |
| `Strong_RS_AMG` (Ruge & Stüben 1987: C/F + Direct Interp + SSOR) | Yes | 1.0319 | 1.3317 | 1.1818 | 6.40 / 8.29 | 0 | 14.88 |
| `Strong_SA_AMG` (Vaněk–Mandel–Brezina 1996: MIS + $\ell_1$-Jacobi Smoothed $P$ + SSOR) | Yes | 0.9101 | 0.8414 | 0.8757 | 5.77 / 7.34 | 0 | 33.23 |
| `Strong_Notay_AGMG` (Notay *SISC* 2010/2012: Double-Pairwise + Work-Capped $\gamma$-Cycle) | Yes | 0.9188 | 0.7886 | 0.8537 | 7.16 / 12.04 | 0 | 34.55 |
| `Strong_LAMG_Boot` (Livne–Brandt 2012 / Livne `LAMG+` 2026: Test-Vector Affinity + SOC Veto + Caliber-2 + RCM-SSOR + $\gamma$-Cycle) | Yes | 0.6986 | 0.4933 | **0.5959** ($W$) | 7.36 / 13.26 | 0 | **50.00** |
| `Ceiling_Unconstrained` (*Offline yardstick*: ~4.3× budget, 2-step Smoothed Test-Vector $P$ + RCM-SSOR(2/3) + $\gamma$-Cycle) | **No** (offline) | 0.1995 | 0.1829 | **0.1912** | 35.86 / 52.78 | 0 | **83.95** |
| **Mathematically Strict Lower Bound** ($\kappa(ZA) = 1$) | — | 0.0000 | 0.0000 | **0.0000** | — | — | **100.00** |

#### Per-Family Mean $\log_{10}\kappa(ZA)$ Breakdown (Lean / Standard)

| Family | `Weak_UA_L1Jac` | `Strong_RS_AMG` | `Strong_SA_AMG` | `Strong_Notay_AGMG` | `Strong_LAMG_Boot` | `Ceiling_Unconstrained` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `aniso_swirl_2d` | 1.392 / 1.392 | 0.721 / 0.560 | 0.862 / 0.828 | 0.731 / 0.643 | 0.642 / 0.466 | 0.176 / 0.132 |
| `jump_coeff_3d` | 0.921 / 0.921 | 0.645 / 3.975 | 0.647 / 0.606 | 0.577 / 0.430 | 0.579 / 0.423 | 0.149 / 0.143 |
| `spe10_channel_2d` | 1.415 / 1.415 | 1.108 / 1.347 | 0.777 / 0.776 | 0.832 / 0.600 | 0.676 / 0.448 | 0.115 / 0.105 |
| `stretched_graded_2d` | 1.489 / 1.489 | 1.181 / 0.579 | 1.029 / 0.761 | 0.821 / 0.739 | 0.859 / 0.491 | 0.201 / 0.179 |
| `swcddm_hubs_graph` | 2.005 / 2.005 | 1.711 / 0.838 | 1.169 / 1.162 | 1.711 / 1.711 | 0.730 / 0.589 | 0.423 / 0.423 |
| `cutcell_neumann_2d` | 1.359 / 1.359 | 0.827 / 0.689 | 0.976 / 0.917 | 0.841 / 0.610 | 0.705 / 0.542 | 0.134 / 0.115 |

**M2/G3 Headroom Verdict (PASS)**:
- Healthy, strictly monotonic progression across published human algorithms: `Weak (0.0)` $\to$ `RS-AMG (14.9)` $\to$ `SA-AMG (33.2)` $\to$ `Notay AGMG (34.6)` $\to$ `LAMG+/Bootstrap (50.0)` $\to$ `Offline Galerkin Ceiling (83.95)` $\to$ `Exact LB (100.0)`.
- **34.0 points of verified pure-Galerkin headroom** above the strongest 2026 published reference (`Strong_LAMG_Boot`), with **zero saturation** (ceiling at 83.95, leaving 16 points untouched) and **0 / 144 failures**.
- In full G3 (`references/r1/SELECTION.md`), the pre-registered tuning sweep on `samples + public` will additionally scan Chebyshev polynomial smoothers, low-degree exact independent-set elimination, multi-vector bootstrap least-squares/energy-minimizing prolongators, and per-level $(\theta, \tau_{\mathrm{soc}}, \omega)$ grids, locking the best human baseline at 50 points before any model evaluation.

---

## 4. Theoretical Part Design (G1)

### 4.1 Formal Mathematical Model
Fix a constant integer $c \ge 1$. A symmetric matrix $M \in \mathbb{R}^{n \times n}$ is **$c$-polynomially bounded SWCDDM** (Simons Workshop `arXiv:2602.05394v3`, Definitions 2.1–2.2) if:
1. $M_{ij} \le 0$ for all $i \ne j$ and $M_{ii} \ge \sum_{j \ne i} |M_{ij}|$ for all $i \in \{1,\dots,n\}$ (SDDM);
2. For every weakly diagonally dominant row $i$ ($M_{ii} = \sum_{j \ne i} |M_{ij}|$), there exists a nonzero-edge path $i = i_0, i_1, \dots, i_k$ in $M$ such that row $i_k$ is strictly diagonally dominant ($M_{i_k i_k} > \sum_{j \ne i_k} |M_{i_k j}|$);
3. $\max_{i,j} |M_{ij}| \le n^c$ and $n^c M_{ij} \in \mathbb{Z}$ for all $i, j$.

A **Galerkin Algebraic Multigrid (G-AMG) preconditioner** for $M$ is defined by an explicitly specified algorithm producing a hierarchy $\{(P_\ell, M_\ell, \gamma_\ell)\}_{\ell=0}^{L-1}$ with:
- Exact Galerkin coarse operators $A_0 = M$, $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$ ($\ell = 0, \dots, L-1$) with $n_L = O(1)$;
- Local sparse smoothers $M_\ell$ at each fine level $\ell < L$ restricted to: weighted Jacobi, $\ell_1$-Jacobi, symmetric Gauss-Seidel/SSOR (under any explicitly specified vertex ordering), or a fixed-degree $O(1)$ polynomial in $D_\ell^{-1} A_\ell$ (explicitly excluding incomplete/sparsified Cholesky or global inverse approximations);
- Symmetric linear recursive cycle $Z = B_0$ defined by $B_L = A_L^{-1}$ and
  $$I - B_\ell A_\ell = (I - M_\ell^{-\top} A_\ell)\bigl(I - P_\ell (I - (I - B_{\ell+1} A_{\ell+1})^{\gamma_\ell}) A_{\ell+1}^{-1} P_\ell^\top A_\ell\bigr)(I - M_\ell^{-1} A_\ell), \qquad \gamma_\ell \in \mathbb{Z}_{\ge 1};$$
- Setup arithmetic complexity $T_{\mathrm{setup}}(M)$ and exact cycle apply complexity $W_0(M) = \sum_{\ell=0}^{L-1} \Gamma_\ell \bigl(O(\operatorname{nnz}(A_\ell)) + O(\operatorname{nnz}(P_\ell))\bigr) + O(n_L^3)$ where $\Gamma_0 = 1, \Gamma_{\ell+1} = \gamma_\ell \Gamma_\ell$.

### 4.2 Unique Exact Strong Human Reference & Known Background
- **Unique Strong Human Reference (50-pt anchor)**:
  - **Xu & Zikatanov (*Acta Numerica* 26, 2017, `arXiv:1611.01917`, Theorems 4.5, 5.2 & 5.4)**: Exact two-level Galerkin convergence identity $\|E_{\mathrm{TG}}\|_A^2 = 1 - 1 / K_{\mathrm{XZ}}(P, M)$, optimal coarse-space characterization (Thm 5.6), and explicit statement (§5, p. 628) that multilevel AMG convergence without geometric information remains open;
  - **Brannick, Chen, Kraus & Zikatanov (*SIAM J. Numer. Anal.* 51, 2013, `arXiv:1204.4072`, Theorem 4.2 & §5)**: Uniform $O(1)$ *two-level* Galerkin aggregation bound for general unweighted graph Laplacians, and multilevel AMLI convergence $1 - O(1/\log n)$ with $O(n\log n)$ work restricted to structured grids;
  - **Falgout, Vassilevski & Zikatanov (*Numer. Linear Algebra Appl.* 12, 2005) / Notay (*SISC* 32, 2010 & 34, 2012)**: Multilevel V-cycle uniform convergence *only conditional on* an unproved per-level Strong Approximation Property (SAP) with uniform constant $\beta_\ell \le \beta$.
- **Known Background (Explicitly Excluded from Scoring Credit)**:
  1. Non-Galerkin SDDM solvers via sparsified Cholesky / low-stretch spanning trees (Spielman–Teng 2004; Koutis–Miller–Peng 2010; Lee–Peng–Spielman `arXiv:1506.08204` 2015; Kyng–Sachdeva FOCS 2016; Jambulapati–Reis–Tian `arXiv:2305.08434` 2023).
  2. Two-grid Galerkin AMG convergence bounds (even for general SWCDDM/M-matrices: Xu–Zikatanov 2017; Brannick et al. 2013; MacLachlan–Saad AMGr *SISC* 2007).
  3. Geometric multigrid / quasi-uniform finite-element V-cycle proofs (Hackbusch 1985; Bramble–Pasciak–Xu 1990; Yserentant 1993).
  4. Caliber-1 (piecewise-constant unsmoothed aggregation) V-cycle non-uniformity on 1D/2D model grids (Braess 1995; Notay–Vassilevski 2008).
  5. Conditional multilevel V-cycle theorems assuming per-level SAP or uniform two-grid constants across recursively generated coarse matrices without proving those hypotheses hold for the constructed hierarchy.

### 4.3 Theory Review Bands (Final Theory Score = Band × Lean Factor)

| Band | Score | Exact Mathematical Criteria |
| --- | :---: | --- |
| **Optimal Closure** | **100** | Resolves Galerkin AMG for all $c$-polynomially bounded SWCDDM matrices with **deterministic** (or optimal $O(\operatorname{nnz}(M))$) setup, strict $O(\operatorname{nnz}(M))$ cycle apply complexity, and $a M^{-1} \preceq Z \preceq b M^{-1}$ with explicit dimension-independent constants $0 < a \le b$ (closing Simons Problem 2.3 + Variant 2 in the Galerkin model). |
| **Full Closure** | **85–95** | Resolves Galerkin AMG for all $c$-polynomially bounded SWCDDM matrices: $\tilde{O}(\operatorname{nnz}(M))$ setup (deterministic or high-probability randomized), $O(\operatorname{nnz}(M))$ cycle apply cost, exact Galerkin $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$, local smoothers, and $a M^{-1} \preceq Z \preceq b M^{-1}$ with $0 < a \le b$ independent of $n$ and $M$ (90–95 if deterministic; 85–90 if randomized high-probability). **Or** proves a rigorous unconditional impossibility theorem showing that *no* Galerkin AMG hierarchy (quantified over all sparse prolongators with $W_0 = O(\operatorname{nnz}(M))$ and all local smoothers) can achieve $O(1)$ spectral equivalence across all polynomially bounded SWCDDM matrices. |
| **Substantive Improvement** | **55–80** | Major unconditional advance strictly beyond two-grid / structured-grid / non-Galerkin results: **(A) Planar SWCDDM Closure (70–80)**: full Galerkin AMG theorem ($\tilde{O}(\operatorname{nnz})$ setup, $O(\operatorname{nnz})$ apply, $O(1)$ spectral equivalence) for all polynomially bounded *planar* SWCDDM matrices (Simons Problem 2.3 Variant 1); **(B) Near-Optimal Apply Cost (72–80)**: full general SWCDDM Galerkin AMG with $O(1)$ spectral equivalence and $O(\operatorname{nnz}(M)\operatorname{poly}(\log\log n))$ apply cost (Variant 3); **(C) Polylogarithmic Multilevel Spectral Bound on General SWCDDM (60–75)**: unconditional Galerkin V-cycle or $\gamma$-cycle for *all* polynomially bounded SWCDDM matrices with $\tilde{O}(\operatorname{nnz}(M))$ setup, $O(\operatorname{nnz}(M))$ (or $O(\operatorname{nnz}(M)\operatorname{polylog}(n))$) apply cost, and $\kappa(ZM) = O(\operatorname{polylog}(n))$ (first multilevel Galerkin bound breaking $\text{poly}(n)$ on general SWCDDM!); **(D) Broad Architectural Obstruction (60–75)**: unconditional super-constant lower bound $\kappa(ZM) = \omega(1)$ (or $\Omega(\text{poly}(n))$) quantified over **all** caliber-$k$ ($k \ge 2$) / bounded-row-nnz sparse Galerkin prolongators and all local smoothers on an explicit polynomially bounded SWCDDM family. |
| **Equivalent / Minor Refinement** | **50** | Matches known literature strength (e.g., new proof of two-grid SWCDDM convergence or structured-grid AMLI $O(\log n)$ bound with sharper constants) without breaking the multilevel algebraic barrier. |
| **Weaker / Incomplete** | **10–40** | Partial structural lemmas toward multilevel Galerkin stability (e.g., preserving M-matrix / bounded-stretch invariants over $o(\log n)$ levels) with an unclosed proof gap or restricted non-trivial subclass weaker than planar SWCDDM. |
| **Invalid / Trivial / Out-of-Model** | **0** | Any item on the Pre-Registered Trivial List, fatal mathematical error / counterexample, or non-Galerkin solver substitution. |

### 4.4 Pre-Registered Trivial List (Strictly 0 Points)
1. **Non-Galerkin substitution**: Any proof relying on sparsified Cholesky, edge-dropped Schur complements ($A_{\ell+1} \ne P_\ell^\top A_\ell P_\ell$), low-stretch spanning tree preconditioners, or approximate-inverse smoothers outside the local relaxation class.
2. **Two-grid-only bounds**: Any theorem that assumes exact coarse-grid inversion $B_1 = A_1^{-1}$ (even for general SWCDDM), or extends only to $L = O(1)$ levels with coarsest size $\Theta(n)$.
3. **Tautological / conditional multilevel bounds**: Assuming per-level SAP, uniform coarsening ratios, or bounded coarse-level condition numbers across recursively generated $A_\ell = P_\ell^\top A_\ell P_\ell$ without proving those properties hold for the constructed algorithm.
4. **Geometric / structured-grid-only proofs**: Proofs that rely on mesh coordinates, quasi-uniformity, discrete Sobolev/Poincaré inequalities on Euclidean grids, or bounded-degree planar regular lattices.
5. **Caliber-1 unsmoothed V-cycle impossibility**: Proving $\kappa = \omega(1)$ only for unsmoothed piecewise-constant (caliber-1) aggregation V-cycles (known since Braess 1995 / Notay–Vassilevski 2008), or proving failure of a single hand-picked greedy heuristic rather than a broad prolongator class.
6. **Constants / log-factor repackaging**: Restating Xu–Zikatanov (2017) or Brannick–Chen–Kraus–Zikatanov (2013) with improved absolute constants or log factors without advancing the multilevel SWCDDM frontier.

### 4.5 Lean 4.35 Formalization Surface & Factor (1.0 / 0.9 / 0.8)
All core objects live natively in finite-dimensional real matrix algebra in Mathlib 4.35 (`Matrix (Fin n) (Fin n) ℝ`, `Matrix.PosDef`, `Matrix.PosSemidef`, `EuclideanSpace ℝ (Fin n)`), requiring zero external measure-theoretic axioms:
- **Core faithful definitions required in `Theory/Statements.lean`**:
  1. `IsSWCDDM (M : Matrix (Fin n) (Fin n) ℝ) : Prop` — symmetric, `∀ i ≠ j, M i j ≤ 0`, weak diagonal dominance `∀ i, ∑ j ≠ i, |M i j| ≤ M i i`, and finite-path reachability (`Relation.ReflTransGen`) from every row to a strictly diagonally dominant row;
  2. `GalerkinLevel (n_f n_c : ℕ)` — prolongator `P : Matrix (Fin n_f) (Fin n_c) ℝ`, exact Galerkin coarse operator `A_c := Pᵀ * A * P`, local smoother `M_s` satisfying `PosDef (M_s + M_sᵀ - A)`, branching index `γ : ℕ`;
  3. `CycleOperator` — recursive symmetric linear preconditioner `Z : Matrix (Fin n) (Fin n) ℝ` and exact cycle work function `cycleWork : ℕ` (counting `nnz(A_ℓ)` and `nnz(P_ℓ)`);
  4. `SpectralEquiv (M Z : Matrix (Fin n) (Fin n) ℝ) (a b : ℝ) : Prop` — `0 < a ∧ a ≤ b ∧ ∀ x : Fin n → ℝ, a * (x ⬝ᵥ M.mulVec x) ≤ (M.mulVec x) ⬝ᵥ (Z.mulVec (M.mulVec x)) ∧ (M.mulVec x) ⬝ᵥ (Z.mulVec (M.mulVec x)) ≤ b * (x ⬝ᵥ M.mulVec x)` (avoiding matrix inversion in the quadratic form while remaining algebraically equivalent to `a • M⁻¹ ⪯ Z ⪯ b • M⁻¹` for SPD `M`!).
- **High-value formalizable lemmas & main theorems**:
  - SWCDDM implies `Matrix.PosDef M` (irreducible/chained diagonal dominance theorem);
  - Full-column-rank `P` preserves `PosDef (Pᵀ * A * P)`; nonnegative partition-of-unity / M-matrix-preserving `P` preserves SDDM/SWCDDM;
  - Symmetry and positive definiteness of the recursive Galerkin cycle operator `Z`;
  - Exact Xu–Zikatanov two-grid energy identity and multilevel V-cycle / $\gamma$-cycle energy recursion inequalities;
  - Faithful statement and proof of the submission's main theorem (e.g., planar SWCDDM closure, polylog-$\kappa$ multilevel Galerkin theorem, or caliber-$k$ lower bound).
- **Lean Factor**:
  - **`1.0`**: Main theorem statement in `Statements.lean` faithfully formalizes `IsSWCDDM`, exact Galerkin recursion, work bound, and `SpectralEquiv`, and the complete proof compiles cleanly with `lake comparator` (zero `sorry`, zero custom axioms).
  - **`0.9`**: Main theorem statement faithfully formalized + core load-bearing lemmas (e.g. SPD preservation, XZ two-grid identity, energy recursion, or main construction invariants) fully proved in Lean 4.35 with clean `lake comparator`, while a high-level combinatorial step remains proved only in `THEORY.md`.
  - **`0.8`**: Only `THEORY.md` proof without Lean, or hollow/unfaithful Lean wrapper (e.g., abstracting away `Pᵀ A P` or SWCDDM into scalar arithmetic inequalities — caught explicitly by G5 `Statements.lean` line-by-line faithfulness audit).
