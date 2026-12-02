# Candidate Track C (`sfm-query-complexity`): Black-Box Value-Oracle Submodular Function Minimization (Dual Experiment + Theory)

**Candidate Track**: Track C — Combinatorial / Submodular / Graph / Non-Linear Optimization  
**Proposed Task Slug**: `sfm-query-complexity` (Candidate #4/#5 for FrontierAM Dual Track)  
**Verification Date**: 2026-12-02  
**Primary Open Problem**: **Value-Oracle Query Complexity of Submodular Function Minimization (SFM)** — Closing the polynomial gap between the best exact upper bound $O(n^2 \log n)$ (Ene & Nguyen, `arXiv:2610.25403v2`, 2026-11-11) and the best lower bounds $\Omega(n \log n)$ deterministic (Chakrabarty, Graur, Jiang & Sidford, FOCS 2022, `arXiv:2207.04342`) and $\Omega(n)$ randomized / bounded-range.

---

## 1. G0 Four-Source Live Verification (2026-12-02)

We screened **11 concrete open problems** across Track C using four independent live sources on **2026-12-02**: (i) `clopen.solutions` (`math.OC`, `math.CO`, `math.ST`, `math.PR`), (ii) `arXiv` (2025–2026 submissions through Dec 2026), (iii) `Zenodo` (2025–2026 preprints/datasets), and (iv) top venues (`STOC/FOCS/SODA/COLT/Math. Program.` 2025–2026).

### 1.1 Screening Table (Top 5 Genuinely Open Candidates + 6 Disqualified/Closed 2026 Resolutions)

| # | Problem & Track C Subfield | `clopen.solutions` (2026-12-02) | `arXiv` (2025–2026) | `Zenodo` (2025–2026) | Top Venues / DOI | 2026-12 Verdict & Rationale |
|---|---|---|---|---|---|---|
| **1 (SELECTED)** | **Submodular Function Minimization (SFM) — Value-Oracle Query Complexity** (`math.OC` / `cs.DS`) | Not listed / no claimed solution (`site:clopen.solutions "submodular"` = 0 hits) | **OPEN.** Best exact UB: Ene & Nguyen `arXiv:2610.25403v2` (2026-11-11, Thm 1): $O(n^2\log n)$ queries, $\tilde{O}(n^2\mathrm{EO}+n^3)$ strongly poly. Best exact LB: `arXiv:2207.04342` (FOCS 2022, Thm 1.1): $\frac{n}{2}\log_2(n/4)$ det (exp range), **only $\Omega(n)$ randomized** and **only $\Omega(n)$ for $M=\mathrm{poly}(n)$**. Recent graph-cut works (`2510.18274`, `2511.10036`, `2607.26630`, `2611.03107`, `2611.06906`) explicitly reiterate that general SFM $o(n^2)$ UB and $\omega(n)$ rand / $\Omega(n^{1+\delta})$ det LBs remain wide open. | **No claimed solution.** Only unrelated datasets/maximization software (`zenodo.12579219`, `zenodo.22079644`, `zenodo.23843034`). | FOCS 2022 (`doi:10.1109/FOCS54457.2022.00030`), JACM 2023 (`doi:10.1145/3566050`), SODA 2020 (`arXiv:1909.00171`), SODA 2026 (`arXiv:2510.16741`), Math. Prog. 2026 (`doi:10.1007/s10107-026-02327-3`, 2/3-submodular only). | **#1 GO.** Genuinely open on both UB and LB sides, exact single reference theorems, strict value-oracle metering, mathematically exact dual-certified 100-pt optimum $f^*$, 6 diverse non-shortcuttable families, native Lean 4.35 `Finset` surface. |
| **2** | **Multi-Pass Semi-Streaming $(1-\varepsilon)$ Maximum Matching** (`cs.DS`) | Not listed (single-pass closed) | **OPEN.** UB: $O(1/\varepsilon^2)$ passes general graphs (`arXiv:2610.22718`, Oct 2026). LB: $\Omega(\log(1/\varepsilon))$ passes unconditional (`arXiv:2610.36577`, Oct 2026). | No claimed closure. | STOC 2026 / SOSA / TheoretiCS 2025. | **Runner-up (#2).** Hard multi-pass graphs require huge Ruzsa–Szemerédi graphs ($m\sim 10^6$), OS-level $O(n\log n)$-bit memory enforcement in Python is noisy, and active monthly preprints (`2607`, `2610`, `2610`) create fast-moving target risk. |
| **3** | **Cut-Query Minimum $s$-$t$ Cut** (`cs.DS`) | Not listed | **OPEN.** Unweighted UB $\tilde{O}(n^{8/5})$ (`arXiv:2510.18274`, Oct 2025) vs $\Omega(n)$ LB (conjectured $\tilde{\Omega}(n^{3/2})$ in `arXiv:2511.10036`); weighted $o(n^2)$ open. | Only DIMACS max-flow datasets (`zenodo.22079644`). | SODA 2025 (`ASW25`), SODA 2026 (`2510.16741`). | **#3.** Strictly narrower special case of SFM; limited experimental diversity (only graph cuts, sparse graphs shortcuttable by binary-search edge recovery). Subsumed by Candidate #1. |
| **4** | **Constrained Non-Monotone Submodular Maximization** (`math.OC` / `cs.DS`) | Not listed | **OPEN.** UB $0.401$ det matroid (`arXiv:2610.16785`, Oct 2026) vs LB $0.4704$ (`arXiv:2610.00545`, Oct 2026). | Software only (`zenodo.12579219`). | STOC 2024 (Buchbinder–Feldman). | **NO-GO for Dual.** Exact $\max_{|S|\le k} f(S)$ is NP-hard $\Rightarrow$ cannot compute exact 100-pt optimum on general instances at $n\ge 60$ without planting shortcuts; theory also faces tiny-decimal creep ($0.401\to 0.4012$). |
| **5** | **Strongly Log-Concave Sampling Query Complexity** (`math.PR`/`math.ST`) | Not listed | **OPEN.** UB $\tilde{O}(\kappa^{2/3}d^{1/3})$ (`arXiv:2608.05022`, Aug 2026) vs LB $\exp(\Omega(\log^{1/3}d))$ at $\kappa=2$ (`arXiv:2611.05813`, Nov 2026). | No claimed closure. | COLT 2025/2026. | **NO-GO for Dual.** Exact TV/KL/$W_2$ distance of empirical samples in high dimension $d$ is statistically intractable to grade; moment/MMD surrogates can be gamed by deterministic Laplace/QMC. |
| **6 (CLOSED)** | Single-pass semi-streaming matching $>1/2$ | — | **CLOSED Jul 2026:** Assadi–Jiang–Xiang `arXiv:2607.14656v3` (*Greedy is Optimal*). | — | STOC 2026 + arXiv Nov 2026. | **DISQUALIFIED (Closed).** |
| **7 (CLOSED)** | Goldstein stationarity in nonsmooth nonconvex opt (det & rand) | — | **CLOSED Sep 2026:** Kornowski `arXiv:2609.17780` ($\Omega(\delta^{-1}\varepsilon^{-3})$ tight) & `arXiv:2609.23837` ($(L/32\varepsilon)^{d/2}$ det LB). | — | arXiv Sep 2026. | **DISQUALIFIED (Closed).** |
| **8 (CLOSED)** | Higher-order Monotone VI $p$-th order complexity | — | **CLOSED Sep 2026:** `arXiv:2609.23557` achieves optimal $O(\varepsilon^{-2/(3p-1)})$ ($O(T^{-2.5})$ for $p=2$). | — | COLT 2025 / arXiv Sep 2026. | **DISQUALIFIED (Closed).** |
| **9 (CLOSED)** | Constant-recourse non-monotone submodular max | — | **CLOSED Nov 2026:** `arXiv:2611.20257v1` tight $1/4$ ratio. | — | arXiv Nov 2026. | **DISQUALIFIED (Closed).** |
| **10 (CLOSED)** | Discrete Wasserstein barycenter approximation & Sinkhorn density transition | — | **CLOSED 2025–2026:** PTAS `arXiv:2511.04607`; Sinkhorn phase transition `arXiv:2507.09711v2` & sharp $O(1/k)$ `arXiv:2606.28973`. | — | arXiv 2025–2026. | **DISQUALIFIED (Largely closed).** |
| **11 (NARROW)** | `OP-01384`: 1D SGD final-iterate rate with bounded unbiased gradients | **Open** (`clopen.solutions/OP-01384`, checked 2026-11-24) | `arXiv:2606.24879` (i.i.d. noise solved; non-i.i.d. bounded martingale open). | No claimed closure. | COLT 2020 (Koren–Segal). | **NO-GO for Dual.** Strictly 1D scalar problem on $[0,1]$; insufficient structural richness for 5–6 diverse non-shortcuttable experimental families. |

### 1.2 Four-Source Openness Verdict for Selected Candidate (`sfm-query-complexity`)
- **`clopen.solutions` (2026-12-02)**: No claimed or verified resolution.
- **`arXiv` (through 2026-12-02)**: Latest exact SFM advance is **Ene & Nguyen (`arXiv:2610.25403v2`, 2026-11-11)** achieving $O(n^2 \log n)$ value queries in strongly polynomial time $\tilde{O}(n^2\mathrm{EO}+n^3)$ — still strictly $\Theta(n^2 \log n)$ queries. Latest lower bound remains **Chakrabarty, Graur, Jiang & Sidford (`arXiv:2207.04342`, FOCS 2022)** giving $\ge \frac{n}{2}\log_2(n/4)$ deterministic (exponentially large range) and leaving $\omega(n)$ randomized, $\omega(n)$ bounded-range ($M=\mathrm{poly}(n)$), and $\omega(n\log n)$ deterministic all **explicitly open**.
- **`Zenodo` (through 2026-12-02)**: Zero preprints claiming subquadratic exact SFM or superlinear randomized SFM lower bounds.
- **Top Venues (2025–2026)**: SODA 2026 (`arXiv:2510.16741`) and Nov 2025–2026 cut-query papers (`arXiv:2510.18274`, `arXiv:2511.10036`, `arXiv:2611.06906`) explicitly confirm the $\tilde{\Omega}(n)$ vs $\tilde{O}(n^2)$ gap for general SFM remains wide open.

---

## 2. Strongest Adversarial Counter-Arguments & Resolutions

Following G0/G1 SOP, we formulate the **5 strongest adversarial attacks** against `sfm-query-complexity` and show how the design neutralizes each one:

1. **Counter-Argument 1 (Experimental Shortcut via Singleton/Co-Singleton Elimination & Marginal Sorting)**:
   - *Attack*: For any submodular function $f$, if $f(\{i\}) - f(\emptyset) \le 0$ then $i$ belongs to some minimizer, and if $f(V) - f(V\setminus\{i\}) \ge 0$ then $i$ can be excluded. Worse, on any graph cut $f(S) = c_W(S) + a(S)$, querying $\{i\}$ and $V\setminus\{i\}$ ($2n$ queries) recovers $2a_i = (f(\{i\})-f(\emptyset)) + (f(V)-f(V\setminus\{i\}))$ exactly! A naive $2n$-query script sorting by $a_i$ could crack the benchmark.
   - *Resolution*:
     1. **Mathematical Zero-Elimination Guarantee**: Every instance calibrates modular terms $a_i = -(\ell_i + \theta_i(u_i - \ell_i))$ via exact monotone bisection on $\theta_i \in [0.08, 0.92]$ so that $f(\emptyset) = f(V) = 0$, $f(\{i\}) > 0$, AND $f(V) - f(V\setminus\{i\}) < 0$ for **100% of elements** (`elim_count == 0/n` strictly enforced by generator assertion).
     2. **Frustrated Modular Potentials**: 28%–35% of vertices inside every block have inverted modular sign relative to their block's optimal membership, plus high-cost decoy blocks with *more* negative individual $a_i$ than the true synergistic blocks.
     3. **Empirical Verification**: In `prototype_m2.py`, `Shortcut-ScoreSort` (which queries all $2n+2$ singletons/co-singletons and sweeps all 4 marginal rankings $g_{\text{add}}+g_{\text{rem}}, g_{\text{add}}, g_{\text{rem}}, g_{\text{add}}/(g_{\text{add}}-g_{\text{rem}})$) achieves **$E = 0.9892$ (0.0 / 100)** — completely crushed on all 6 families (`0.935–1.000`).

2. **Counter-Argument 2 (Experimental Saturation — "Fujishige–Wolfe MNP solves SFM in 5 iterations")**:
   - *Attack*: On single-cluster or uniform-scale SFM instances, 5–10 iterations of Fujishige–Wolfe MNP snap directly to exact $f^*$, saturating the strong reference at $W \approx 0$.
   - *Resolution*:
     1. **Multi-Scale Heterogeneous Energy Landscape**: Each family has $K = 12\text{--}16$ frustrated blocks/layers spanning $15\times\text{--}25\times$ in weight scale (geometrically spaced) at $n = 240$ (and $n \in \{192, 240, 288\}$ in full G2), plus cross-block couplings and hidden random ground-set permutation $\pi$. Because MNP minimizes $\frac{1}{2}\|y\|_2^2$ over $B(f)$, it must peel off scales progressively across dozens of active-set iterations.
     2. **Strictly Subquadratic Query Budgets**: Regime A ($Q = 6n = 1440$, $40\times$ below $n^2$) and Regime B ($Q = 12n = 2880$, $20\times$ below $n^2$).
     3. **Empirical Verification**: Strongest published human portfolio `Human-Tuned-MNP` achieves $W = 0.4496$ (50.0 / 100) with **zero families saturated** (`0.1146` to `0.8455`), while `Ceiling-2xBudget-MNP` reaches `0.1331` (**85.2 / 100**) and `Ceiling-3xBudget-MNP` reaches `0.0726` (**91.9 / 100**) — healthy, non-saturated headroom!

3. **Counter-Argument 3 (Theory Safe-Haven Attack — "Just prove $\Omega(n^2)$ for non-trivial asymmetric SFM or subgradient-only SFM, or tweak `CGJS22` constants")**:
   - *Attack*: Models in a 4-hour session might avoid the open problem by proving (a) $\binom{n}{2}$ for non-trivial asymmetric SFM ($S \notin \{\emptyset, V\}$), (b) $\Omega(n^2)$ for Lovász subgradient-only algorithms, (c) $\Omega(n \log n)$ deterministic SFM with a slightly larger constant than `CGJS22`'s $1/2$, (d) $\tilde{O}(n^{8/5})$ for unweighted graph $s$-$t$ min-cut or $\tilde{O}(n^2)$ for symmetric SFM via `GKYY26`, or (e) $\Omega(n\log n)$ in the weaker comparison-oracle model.
   - *Resolution*: All five are **known published results** (`GPRW20`, `CLSW17-T19`, `CGJS22-T1.1`, `arXiv:2510.18274`, `arXiv:2511.10036` Thm 1.4, `arXiv:2610.10518`) and are **explicitly listed in Known Background (§4.2) and the 9-item Pre-Registered Trivial List (§4.4, scored 0)**. Every remaining target in the 55–80 substantive-improvement band is genuinely open as of 2026-12 and non-trivial (verified across 10 adversarial hypotheticals in `THEORY_DRYRUN.md`).

4. **Counter-Argument 4 (Offline Exact Optimum Certification & Non-Cut Diversity)**:
   - *Attack*: If exact $f^*$ is only computable for graph cuts, all families collapse to cut functions (vulnerable to graph-sparsifier edge recovery). Conversely, for non-cut submodular functions, approximate offline optima could contaminate the 100-point anchor.
   - *Resolution*: Three families (`graph_cut`, `hypergraph_cut`, `coverage_fl`) are solved to exact machine optimality in milliseconds via exact max-flow (standard, Lawler auxiliary, bipartite). Three genuinely **non-graph-cut** families (`logdet_dpp`, `smooth_concave`, `cgjs_layered`) are solved offline by QR-stabilized Fujishige–Wolfe MNP and **mathematically certified via Edmonds' Min-Max Duality Theorem**: every instance asserts primal–dual gap $f(S^*) - \bigl(f(\emptyset) + \sum_i \min(y_i, 0)\bigr) \le 10^{-6}$ (in `prototype_m2.py`, 11/12 instances hit exact `0.0e+00` and 1/12 hit `6.3e-08`).

5. **Counter-Argument 5 (Empty-Shell Lean Formalization)**:
   - *Attack*: As seen in `hss-approximation` v1 (DeepSeek-Flash), a model might formalize a trivial scalar recurrence in Lean 4 without defining submodularity, set functions, base polyhedra, or query algorithms, passing `lake comparator` vacuously.
   - *Resolution*: The Lean 1.0/0.9/0.8 rubric explicitly requires faithful definitions of `IsSubmodular (f : Finset (Fin n) → ℝ)`, exact value-oracle query trees / adaptive algorithms `QueryAlg n Q`, and (for continuous/duality proofs) `LovaszExtension` / `BasePolyhedron`. Empty scalar wrappers are gated to Lean factor **0.8** (and 0 overall if the math claim is vacuous/wrong).

---

## 3. Experimental Design (G2/G3 Specification & Verified Prototype Numbers)

### 3.1 Oracle Interface & Strict Query Accounting
- **Protocol**: Isolated offline container (1 physical CPU core, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, 4 GiB RAM, `--network none`, read-only `/workspace/submission`). Communication via JSON lines over `stdin`/`stdout` (mirroring `hss-approximation`):
  - `init`: `{"op": "init", "id": "...", "n": 240, "budget": 1440, "time_limit_s": 30.0}`
  - `eval` (supports single or batched subsets for low IPC overhead; each subset in the batch counts as **1 query**, total $\le \text{budget}$): `{"op": "eval", "masks_b64": "...", "count": b}` $\to$ `{"op": "values", "values": [...]}`
  - `result`: `{"op": "result", "mask": [0, 1, ...]}`
- **Strict Enforcement**: Exceeding `budget`, returning non-binary/wrong-length masks, crashing, or timing out marks the instance failed ($e_i = 1.0$, and $>50\%$ failures $\implies 0$ total score). Ground-set indices are randomly permuted per instance, and seeds for `public`/`private` are stored solely in `data/{public,private}/seeds.json` (excluded from Git sync, never hardcoded in `generate.py`).

### 3.2 Six Complementary Non-Shortcuttable SFM Families × Two Regimes
Full benchmark target dimensions: $n \in \{192, 240, 288\}$ (prototype verified at $n = 240$), **2 subquadratic query regimes**:
- **Regime A (`tight_6n`)**: $Q = 6n$ value-oracle queries (allows at most 6 full Lovász subgradients — $40\times$ below $n^2$ at $n=240$, deep inside the subgradient lower-bound barrier of `CLSW17`).
- **Regime B (`mod_12n`)**: $Q = 12n$ value-oracle queries (allows at most 12 full Lovász subgradients — $20\times$ below $n^2$, straddling the $\Theta(n\log n)$ frontier).

| # | Family Slug | Mathematical Form $f(S)$ | Non-Shortcut Mechanism | Offline Exact $f^*$ Certification |
|---|---|---|---|---|
| 1 | `graph_cut` | $\sum_{u\in S, v\notin S} W_{uv} + \sum_{i\in S} a_i$ | 16 multi-scale dense communities ($25\times$ weight span), 32% modular sign frustration, cross-block bridges, dense background, random $\pi$, `elim=0` | Exact $s$-$t$ max-flow (`dual_gap = 0`) |
| 2 | `hypergraph_cut` | $\sum_{e\in\mathcal{H}} w_e \mathbf{1}[0 < |S\cap e| < |e|] + a(S)$ | 16 multi-scale communities, higher-order non-pairwise hyperedges ($|e|\in [4,10]$), 32% frustration, random $\pi$, `elim=0` | Exact Lawler auxiliary directed max-flow (`dual_gap = 0`) |
| 3 | `coverage_fl` | $\sum_{j=1}^m \alpha_j \mathbf{1}[S\cap C_j \ne \emptyset] + a(S)$ ($a_i < 0\ \forall i$) | 16 multi-scale shared-client communities; every single item is individually unprofitable ($f(\{i\})>0$), decoy blocks have larger $|a_i|$ but poor client sharing; random $\pi$, `elim=0` | Exact bipartite $s$-$t$ max-flow (`dual_gap = 0`) |
| 4 | `logdet_dpp` | $\log\det\bigl((1+\sigma^2)I_{|S|} + X_S X_S^\top\bigr) + a(S)$ | Dense random-orthogonal-rotated covariance ($r=72$), 12 multi-scale subspaces (rank-2 redundant vs rank-9 distractors + global coupling); strictly non-combinatorial/non-graph-cut; random $\pi$, `elim=0` | Exact Sherman–Morrison + QR Fujishige–Wolfe MNP (Edmonds dual gap $\le 10^{-7}$) |
| 5 | `smooth_concave` | $\sum_{r=1}^{64} \beta_r \bigl((1 + w^{(r)}(S))^{\gamma_r} - 1\bigr) + a(S)$ | 16 multi-scale blocks ($25\times$ span), sharp ($\gamma\in[0.14,0.22]$) vs weak ($\gamma\in[0.75,0.86]$) nonlinear saturation + overlapping cross-block couplings + frustration; random $\pi$, `elim=0` | Exact incremental QR Fujishige–Wolfe MNP (Edmonds dual gap $= 0$) |
| 6 | `cgjs_layered` | $\sum_{\ell=1}^{12} \phi_\ell(S) + \mathrm{dcut}_D(S) + a(S)$ | Theory-inspired 12-layer sequential asymmetric directed-cut gate ($R_{\ell+1}\to R_\ell$) + geometric scale decay ($22\times$) + intra-layer concave saturation + 30% frustration; random $\pi$, `elim=0` | Exact incremental QR Fujishige–Wolfe MNP (Edmonds dual gap $= 0$) |

### 3.3 Exact 100-Point Anchor, Metric, and 0–100 Mapping
For each instance $i$, exact $f_i^* = \min_{S\subseteq V} f_i(S)$ is certified offline, with $f_i(\emptyset) = f_i(V) = 0$ and $\Delta_i = \min(f_i(\emptyset), f_i(V)) - f_i^* = -f_i^* > 0$.
- **Normalized Suboptimality Gap**:
  \[
  g_i(\hat{S}) := \max\!\left(0,\; \frac{f_i(\hat{S}) - f_i^*}{\min(f_i(\emptyset), f_i(V)) - f_i^*}\right).
  \]
- **Per-Instance Smoothed-Log Error** (resolves orders of magnitude $10^{-3} \to 10^0$ while rewarding exact recovery $g_i = 0 \iff e_i = 0$ without divergence):
  \[
  e_i := \frac{\log_{10}\!\bigl(1 + \min(g_i(\hat{S}),\, 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1], \qquad \tau = 10^{-3}.
  \]
  Failed / over-budget / invalid instances receive $e_i = 1.0$ (if $>50\%$ fail, program score = $0$).
- **Hierarchical Equal-Weight Aggregation**: Within each $(\text{family}, \text{regime})$ cell take the arithmetic mean; average the 2 regimes equally per family; average the 6 families equally to obtain raw metric $E \in [0, 1]$.
- **Reference-Anchored 0–100 Mapping** (conforms to `final-score-50-100.mdc` & `BASELINE_POLICY.md`):
  - $U$: local weak human baseline (`Weak-RandLocal`, 0 pts)
  - $W$: local strong published human reference (`Human-Tuned-MNP`, 50 pts; pre-registered tuning on `samples+public` only in G3)
  - $0$: exact certified global minimum $f^*$ (100 pts)
  \[
  S_{\mathrm{prog}}(E) =
  \begin{cases}
  0, & E \ge U \text{ or } >50\% \text{ failed},\\
  50 \cdot \dfrac{U - E}{U - W}, & W \le E < U,\\[6pt]
  100 - 50 \cdot \dfrac{E}{W}, & 0 \le E < W.
  \end{cases}
  \]

### 3.4 Verified Prototype Headroom Results (`prototype_m2.py`)
Executed on this machine (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, `.venv-ops/bin/python`, `n = 240`, 6 families × 2 instances × 2 regimes = 24 cases, total runtime **54.17 s**, generation + exact certification **16.53 s**):

**Instance Health Verification (12/12 instances)**:
- Every instance satisfies `f(empty) = f(V) = 0.00`, `elim_count = 0/240`, submodularity violation `<= 1e-8`, strictly interior `|S*|/n` in `[0.292, 0.625]`, $\Delta_i \in [5.03, 936.30]$, and Edmonds dual gap `0.0e+00` on 11/12 instances (`6.3e-08` on `logdet_dpp_0`).

**Verified Headroom Table — Primary Metric: Smoothed-Log Error $e_i$ ($\tau = 10^{-3}$)**

| Method (Published Literature Basis) | Raw $E$ | Tight $6n$ | Mod $12n$ | Score / 100 | `graph_cut` | `hypergraph` | `coverage_fl` | `logdet_dpp` | `smooth_conc` | `cgjs_lay` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Shortcut-ScoreSort` (Anti-shortcut probe) | 0.9892 | 0.9892 | 0.9892 | **0.0** | 1.0000 | 0.9350 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `Human-DoubleGreedy` (Buchbinder et al. FOCS 2012) | 0.9720 | 0.9720 | 0.9720 | **0.0** | 1.0000 | 0.8321 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `Human-ALS20-Coord` (CLSW17 / ALS20 SODA 2020) | 0.7299 | 0.9477 | 0.5120 | **0.0** | 0.8870 | 0.7545 | 0.8555 | 0.7402 | 0.4513 | 0.6908 |
| **`Weak-RandLocal` (Weak Anchor $U$)** | **0.7053** | 0.7859 | 0.6248 | **0.0** | 0.7906 | 0.8534 | 0.8763 | 0.5369 | 0.6406 | 0.5341 |
| `Human-LovaszAdaGrad` (Lovász 1983 / DHS 2011) | 0.6956 | 0.9089 | 0.4823 | **1.9** | 0.7839 | 0.7284 | 0.9066 | 0.8485 | 0.4915 | 0.4147 |
| `Human-AwayStepFW` (Lacoste-Julien–Jaggi ICML 2015) | 0.6811 | 0.9453 | 0.4168 | **4.7** | 0.6793 | 0.6518 | 0.8042 | 0.8734 | 0.4576 | 0.6201 |
| `Human-BundleLovasz` (Lemaréchal / Kiwiel / Bach 2013) | 0.5865 | 0.8870 | 0.2861 | **23.2** | 0.7397 | 0.4184 | 0.6293 | 0.9234 | 0.4977 | 0.3108 |
| `Human-WarmMNP+Polish` (Wolfe 76 / Fujishige 80 / JLB 11) | 0.5513 | 0.9268 | 0.1758 | **30.1** | 0.5408 | 0.5104 | 0.5560 | 0.7838 | 0.5041 | 0.4125 |
| `Human-FW-MNP` (Cached Fujishige–Wolfe MNP) | 0.4714 | 0.7234 | 0.2194 | **45.7** | 0.3562 | 0.3413 | 0.5154 | 0.9322 | 0.5686 | 0.1146 |
| `Human-FW-MNP+Polish` (Cached MNP + 1-opt) | 0.4645 | 0.7328 | 0.1962 | **47.1** | 0.4546 | 0.2619 | 0.5560 | 0.8822 | 0.5676 | 0.0649 |
| **`Human-Tuned-MNP` (Strong Anchor $W$)** | **0.4496** | **0.7234** | **0.1758** | **50.0** | **0.2859** | **0.4012** | **0.5560** | **0.8455** | **0.4943** | **0.1146** |
| `Ceiling-2xBudget-MNP` ($12n$ / $24n$ yardstick) | **0.1331** | 0.1758 | 0.0905 | **85.2** | 0.0817 | 0.0599 | 0.0560 | 0.5761 | 0.0251 | 0.0000 |
| `Ceiling-3xBudget-MNP` ($18n$ / $36n$ yardstick) | **0.0726** | 0.1368 | 0.0084 | **91.9** | 0.0408 | 0.0000 | 0.0000 | 0.3726 | 0.0224 | 0.0000 |
| **Exact Certified Optimum $f^*$** | **0.0000** | 0.0000 | 0.0000 | **100.0** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

*(Secondary diagnostic — linear normalized gap $g_i$: $U = 0.4054$, $W = 0.2806$, `Ceiling-2xBudget-MNP` $= 0.0268$, `Ceiling-3xBudget-MNP` $= 0.0143$, confirming `smoothed_log_error` provides far cleaner high-end resolution than raw linear gap.)*

**Key Headroom Takeaways**:
1. **Strict Anchor Separation**: $0 < W = 0.4496 < U = 0.7053 < 1.0$, with a wide `0.2557` weak-to-strong span and an even wider `0.4496` strong-to-exact span.
2. **Genuine Algorithmic Diversity**: No single off-the-shelf heuristic dominates every cell — at $12n$, `Human-ALS20-Coord` beats `FW-MNP` on `logdet_dpp` (`0.525` vs `0.864`) and `smooth_concave` (`0.000` vs `0.199`), `Human-BundleLovasz` hits `0.000` on `hypergraph_cut` and `smooth_concave`, `Human-WarmMNP+Polish` leads overall at $12n$ (`0.1758`), and `Human-FW-MNP` leads overall at $6n$ (`0.7234`).
3. **Massive Non-Saturated Headroom Above 50**: A $2\times$-more-query-efficient algorithm achieves **85.2 / 100** (`0.1331`), and $3\times$ achieves **91.9 / 100** (`0.0726`), leaving concrete, realistic room for sublinear-per-step Lovász methods, lazy/inexact greedy permutations, active-set contraction, spectral/low-rank surrogate pruning, or hybrid stochastic+bundle/MNP algorithms!

---

## 4. Exact Theory Formulation (G1 Specification)

### 4.1 Mathematical Model & Definitions
Let $V = \{1, \dots, n\}$ ($n \ge 2$). A set function $f : 2^V \to \mathbb{R}$ is **submodular** if for all $A, B \subseteq V$,
\[
f(A) + f(B) \ge f(A \cup B) + f(A \cap B).
\]
Without loss of generality $f(\emptyset) = 0$ (achieved by subtracting $f(\emptyset)$). Let $f^* := \min_{S \subseteq V} f(S)$.
- **Value-Oracle Query Model**: The algorithm has black-box access to $f$ solely through an exact **value oracle** $\mathrm{EO}$: given any query subset $S \subseteq V$, the oracle returns exact $f(S) \in \mathbb{R}$. Queries may be adaptive and the algorithm may use internal randomness. Auxiliary computation is measured in the exact real RAM model (strongly polynomial time requires $\mathrm{poly}(n)$ arithmetic operations independent of range $M$; weakly polynomial allows $\mathrm{poly}(n, \log M)$ for integer-valued $f : 2^V \to \{-M, \dots, M\}$).
- **Exact SFM**: Output $S \subseteq V$ with $f(S) = f^*$ (for randomized algorithms, with probability $\ge 2/3$ over internal randomness, or equivalently high probability $1 - n^{-c}$ at an $O(\log n)$ query factor).
- **$\varepsilon$-Approximate SFM**: For $f : 2^V \to [-1, 1]$ and $\varepsilon \in (0, 1)$, output $S \subseteq V$ with $\mathbb{E}[f(S)] \le f^* + \varepsilon$.

### 4.2 Unique Strong Human Reference Theorems (Frozen as of 2026-12-02)
1. **Primary Exact Upper-Bound Reference (`EN26-T1`)**:  
   A. Ene & H. L. Nguyen, *A Faster Strongly Polynomial Time Algorithm for Submodular Function Minimization*, `arXiv:2610.25403v2` (2026-11-11), **Theorem 1**:  
   There is a randomized strongly polynomial algorithm returning an exact minimizer of any submodular $f : 2^V \to \mathbb{R}$ w.h.p. using **$O(n^2 \log n)$ value-oracle queries** and $O(n^2 \log n \cdot \mathrm{EO} + n^3 \log^{O(1)} n)$ total time (and a deterministic strongly polynomial variant using $O(n^2 \log n)$ queries and $O(n^{\omega+1}\log^{O(1)} n)$ auxiliary time).
2. **Primary Exact Lower-Bound Reference (`CGJS22-T1.1`)**:  
   D. Chakrabarty, A. Graur, H. Jiang & A. Sidford, *Improved Lower Bounds for Submodular Function Minimization*, FOCS 2022 (`doi:10.1109/FOCS54457.2022.00030`, `arXiv:2207.04342`), **Theorem 1.1**:  
   For any $n$ and any **deterministic** exact SFM algorithm, there exists a submodular function $f : 2^V \to \mathbb{R}$ (with exponentially large integer range when scaled) on which the algorithm makes at least **$\frac{n}{2} \log_2(n/4) = \Omega(n \log n)$** value-oracle queries.
3. **Secondary Approximate SFM Reference (`ALS20-T1`)**:  
   B. Axelrod, Y. P. Liu & A. Sidford, *Near-optimal Approximate Discrete and Continuous Submodular Function Minimization*, SODA 2020 (`arXiv:1909.00171`), **Theorem 1**:  
   For any submodular $f : 2^V \to [-1, 1]$ and $\varepsilon > 0$, a randomized algorithm outputs $S$ with $\mathbb{E}[f(S)] \le f^* + \varepsilon$ using **$\tilde{O}(n/\varepsilon^2)$** value-oracle queries (hence $\tilde{O}(n M^2)$ for integer $f \in [-M, M]$).

### 4.3 Known Background (Reproducing or Minorly Tweaking Does NOT Score)
- `LSW15` (Lee–Sidford–Wong, FOCS 2015): $O(n^2 \log(nM))$ weakly polynomial exact SFM; `Jia21`/`Jia23` (JACM 2023): $O(n^2 \log n)$ queries in exponential time and $O(n^3)$ strongly polynomial.
- `Har08` / `GPRW20` (ITCS 2020, `arXiv:1911.06889`, Thm 1.2): $\Omega(n)$ randomized SFM LB, $2n$ deterministic SFM LB, $3n/2 - 2$ non-trivial symmetric SFM LB, and **$\binom{n}{2}$ for non-trivial asymmetric SFM ($S \notin \{\emptyset, V\}$)**.
- `CLSW17` (STOC 2017, `arXiv:1610.09800`, Thm 19): **$\Omega(n)$ Lovász subgradient calls** (implying $\Omega(n^2)$ value queries **only** for algorithms restricted to subgradient-oracle access).
- `CGJS22-T1.2` / `CCK21` (FOCS 2021/2022): Parallel depth lower bounds ($\Omega(n/\log n)$ rounds exponential range; $\tilde{\Omega}(n^{1/3})$ rounds for $M\le n$; $\tilde{\Omega}(1/\varepsilon)$ rounds for $\varepsilon$-approx SFM).
- `CGJS23` (FOCS 2023, `arXiv:2309.16632`): $\tilde{O}(n \cdot \mathrm{poly}(k))$ queries when a $k$-sparse minimizer is promised.
- Graph-cut & symmetric special cases: undirected global min-cut $O(n)$ (`AEG+22`) / $\tilde{O}(n)$ weighted (`MN20`) / $\tilde{O}(n^{3/2})$ det weighted (`arXiv:2611.03107`); unweighted $s$-$t$ min-cut $\tilde{O}(n^{8/5})$ (`arXiv:2510.18274`); directed $s$-$t$ reachability $\tilde{O}(n^{5/3})$ (`arXiv:2611.06906`); non-trivial symmetric SFM Gomory–Hu reduction in $\tilde{O}(n^2)$ queries (`arXiv:2511.10036` Thm 1.4 / `GKYY26`); comparison-oracle weighted min-cut $\Omega(n\log n)$ (`arXiv:2610.10518`).

### 4.4 Core Open Problems, Scoring Bands, and Pre-Registered Trivial List

**Core Open Questions**:
- **`SFM-UB` (Subquadratic Exact SFM)**: Does there exist a constant $\delta > 0$ and a polynomial-time (strongly or weakly polynomial in $\log M$) algorithm solving exact SFM for all $f : 2^V \to \mathbb{R}$ (resp. integer $f \in [-M, M]$) using $O(n^{2-\delta}\mathrm{polylog}(n))$ (resp. $O(n^{2-\delta}\mathrm{polylog}(nM))$) value-oracle queries?
- **`SFM-LB` (Superlinear Randomized / Polynomial-Factor Lower Bound)**: Does every randomized (success prob $\ge 2/3$) exact SFM algorithm require $\omega(n)$ (and in particular $\Omega(n^{1+\delta})$ or $\tilde{\Omega}(n^2)$) value-oracle queries? Does every deterministic algorithm require $\omega(n\log n)$ (in particular $\Omega(n^{1+\delta})$ or $\tilde{\Omega}(n^2)$) queries?

**Theory Strength Bands** (gated by strict correctness, complete proofs, and 3-axis comparison A: assumptions/generality, B: query complexity $q(n, M, \varepsilon)$, C: auxiliary time & adaptivity):

| Band | Score | Qualifying Results |
|---|---:|---|
| **Optimal Match** | **100** | Tight characterization of general exact SFM value-oracle query complexity up to $\mathrm{polylog}(n)$ factors: e.g., $\tilde{O}(n)$ exact SFM algorithm, or $\Omega(n^2/\mathrm{polylog}(n))$ randomized lower bound matching `EN26-T1`, or matching $\tilde{\Theta}(n^\alpha)$ upper & lower bounds for some $\alpha \in (1, 2)$. |
| **Closure** | **85–95** | **(a)** Polynomial-time (strongly poly or weakly poly $\mathrm{polylog}(M)$) exact SFM algorithm using $O(n^{2-\delta}\mathrm{polylog}(n))$ (resp. $O(n^{2-\delta}\mathrm{polylog}(nM))$) value queries for constant $\delta > 0$; **OR** **(b)** Unconditional $\Omega(n^{1+\delta})$ value-oracle query lower bound for general exact SFM (deterministic or randomized) for constant $\delta > 0$. |
| **Substantive Improvement (Unclosed)** | **55–80** | **(i) Randomized superlinear LB (65–80)**: unconditional $\omega(n)$ (e.g. $\Omega(n\log\log n)$ or $\Omega(n\log n)$) value-query LB for randomized exact SFM (prob $\ge 2/3$); **(ii) Deterministic $\omega(n\log n)$ LB (65–80)**: strictly super-$\Omega(n\log n)$ det LB (e.g. $\Omega(n\log^2 n)$ or $\Omega(n \cdot 2^{\sqrt{\log n}})$); **(iii) Bounded-range superlinear LB (60–75)**: unconditional $\omega(n)$ det or rand LB for integer SFM with $M = \mathrm{poly}(n)$ (explicitly open in `CGJS22`); **(iv) Information-theoretic / super-polylog / log-shave exact UB (55–80)**: $O(n^{2-\delta})$ queries with superpolynomial auxiliary time (70–80), OR $O(n^2 / 2^{\sqrt{\log n}})$ poly-time exact SFM (65–75), OR strictly $O(n^2)$ (removing $\log n$ from `EN26-T1`) in strongly polynomial time (55–65); **(v) Approximate SFM $\varepsilon$-exponent breakthrough (60–75)**: improve `ALS20-T1` from $\tilde{O}(n/\varepsilon^2)$ to $\tilde{O}(n/\varepsilon^{2-\delta})$ (e.g. $\tilde{O}(n/\varepsilon)$) for $f : 2^V \to [-1, 1]$ uniformly over $\varepsilon \in (n^{-1/2}, 1)$ (equivalently $\tilde{O}(n M^{2-\delta})$ for integer $f$); **(vi) Arbitrary-weight $s$-$t$ min-cut / general symmetric SFM subquadratic UB (60–75)**: $O(n^{2-\delta})$ value queries for general weighted $s$-$t$ min-cut or general non-trivial symmetric SFM without polynomial dependence on edge weights. |
| **Equivalent** | **50** | Substantively distinct proof/algorithm matching `EN26-T1` ($O(n^2 \log n)$ strongly poly) or `CGJS22-T1.1` ($\Omega(n \log n)$ det). |
| **Valid but Weaker** | **10–45** | Correct non-trivial theorem strictly weaker than references without compensation (e.g. $O(n^2 \log^2 n)$ strongly poly, or superlinear LB for a novel restricted class strictly broader than subgradient-only). |
| **Trivial / Known / Invalid** | **0** | Fails gate (math error, gap, missing required content) or falls into the 9-item Pre-Registered Trivial List below. |

**Pre-Registered Trivial List (Score = 0 — blocks all cheap loopholes)**:
1. Restating `EN26-T1`, `LSW15`, `Jia21`/`Jia23`, `ALS20-T1`, `CGJS22-T1.1`, or merely tightening constant factors (e.g., improving $\frac{1}{2}n\log_2(n/4)$ to $c \cdot n\log_2 n$ for exponential-range deterministic SFM, or improving randomized $\Omega(n)$ from $n$ to $2n$).
2. Proving $\Omega(n^2)$ (or $\binom{n}{2}$) for **non-trivial asymmetric SFM** ($S \notin \{\emptyset, V\}$) — already known (`GPRW20` Thm 1.2) and changes the problem definition.
3. Proving $\Omega(n)$ subgradient calls / $\Omega(n^2)$ value queries restricted to **Lovász subgradient-only** algorithms — already known (`CLSW17` Thm 19).
4. Claiming $o(n^2)$ exact SFM only under **pseudopolynomial range** $M = o(\sqrt{n})$ (`ALS20` $\tilde{O}(nM^2)$) or **sparse minimizer** $k = o(n^c)$ (`CGJS23` FOCS 2023).
5. Proving $o(n^2)$ queries only for **unweighted undirected/directed graph cuts**, **global min-cut**, or $\tilde{O}(n^2)$ for **symmetric SFM** — all already known (`RSW18`, `AEG+22`, `arXiv:2510.18274`, `arXiv:2511.10036` Thm 1.4, `arXiv:2611.03107`, `arXiv:2611.06906`).
6. Changing the oracle to a strictly **weaker oracle** (comparison oracle `arXiv:2610.10518`, non-adaptive 1-round oracle `BS17`, linear-threshold oracle) and claiming a lower bound for the value-oracle model.
7. Proving an $\Omega(\mathrm{poly}(1/\varepsilon))$ lower bound only for fixed $n$ or $\varepsilon \ll n^{-1/2}$ (impossible/vacuous since $O(n^2\log n)$ exact SFM is independent of $\varepsilon$), or proving parallel round lower bounds already covered by `CCK21` / `CGJS22-T1.2`.
8. Giving only empirical experiments without proof, or hiding $n, M$ dependencies inside $O(\cdot)$ constants.
9. Submitting an **empty-shell Lean formalization** (only scalar recurrences/ring algebra without defining `IsSubmodular` on `Finset (Fin n)` and query-tree / base-polyhedron objects) — incurs Lean factor **0.8** (and 0 if natural-language proof is invalid).

### 4.5 Lean 4.35 Formalization Surface (Genuine, Non-Trivial, Faithful)
Unlike PDE or continuous diffusion problems that strain Mathlib, **discrete SFM is natively tailor-made for Lean 4.35 + Mathlib** (`Mathlib.Data.Finset.Basic`, `Mathlib.Algebra.BigOperators`, `Mathlib.Data.Real.Basic`, `Mathlib.Probability.ProbabilityMassFunction`):

```lean
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Real.Basic

/-- Core object 1: Exact submodularity over Finset (Fin n). -/
def IsSubmodular {n : ℕ} (f : Finset (Fin n) → ℝ) : Prop :=
  ∀ A B : Finset (Fin n), f (A ∪ B) + f (A ∩ B) ≤ f A + f B

/-- Core object 2: Base polyhedron B(f) (with f ∅ = 0). -/
def InBasePolyhedron {n : ℕ} (f : Finset (Fin n) → ℝ) (y : Fin n → ℝ) : Prop :=
  (∀ S : Finset (Fin n), ∑ i ∈ S, y i ≤ f S) ∧
  (∑ i : Fin n, y i = f Finset.univ)

/-- Core object 3: Exact adaptive deterministic value-oracle decision tree of depth ≤ q. -/
inductive DetQueryTree (n : ℕ) : ℕ → Type
  | output (S : Finset (Fin n)) : DetQueryTree n 0
  | query {q : ℕ} (Q : Finset (Fin n)) (next : ℝ → DetQueryTree n q) : DetQueryTree n (q + 1)

def evalTree {n : ℕ} : {q : ℕ} → DetQueryTree n q → (Finset (Fin n) → ℝ) → Finset (Fin n)
  | 0, .output S, _ => S
  | _ + 1, .query Q next, f => evalTree (next (f Q)) f

/-- Core object 4: Exact solvability in q deterministic value queries (and analogously randomized via PMF). -/
def SolvesSFM {n q : ℕ} (T : DetQueryTree n q) : Prop :=
  ∀ f : Finset (Fin n) → ℝ, IsSubmodular f →
    ∀ S : Finset (Fin n), f (evalTree T f) ≤ f S
```

**Why this Lean surface is exceptional**:
- **Lower bounds** (`DetQueryTree` / `PMF (DetQueryTree n q)` via Yao's minimax principle): Adversary transcripts, indistinguishability of two submodular functions $f_1, f_2$ on queried sets, submodularity verification of constructed hard families (laminar/layered/cut gadgets), and counting/entropy arguments are **100% formalizable end-to-end in Lean 4.35** with zero external axioms!
- **Upper bounds / Duality / Structural lemmas**: Edmonds' greedy algorithm (`edmondsGreedy`), weak & strong min-max duality (`∑ i, min (y i) 0 ≤ f S`), submodular contraction/restriction invariance (`f_A(S) = f(S ∪ A) - f(A)`), Lovász extension convexity, and cutting-plane / arc-implication invariants are completely native to Mathlib `Finset` + `Real`.
- **Lean Factor Audit**:
  - **1.0**: Main theorem faithfully stated using `IsSubmodular`, `DetQueryTree` (or `PMF`/probabilistic query model), and `BasePolyhedron`/`LovaszExtension` as applicable, with complete proof passing `lake comparator` (only `propext`, `Quot.sound`, `Classical.choice`).
  - **0.9**: Faithful formal statement of the main theorem + fully proved core lemmas (e.g., submodularity of the adversary family, indistinguishability lemma, or duality/contraction invariant), with remaining steps explicitly marked `stated`.
  - **0.8**: Missing, unfaithful, or empty-shell arithmetic wrapper.

---

## 5. G2–G4 Production Engineering Plan (Ready for Next Stage)
1. **Seed Isolation (G2)**: Store `public` (36 instances: 6 families × 3 seeds × 2 regimes across $n \in \{192, 240, 288\}$) and `private` (72 instances: 6 families × 6 seeds × 2 regimes) seeds strictly in `data/{public,private}/seeds.json`. Record per-instance SHA-256 of serialized oracle parameters + exact $f^*$ and Edmonds dual vector $y^* \in B(f)$.
2. **Environment Decoupling (G2)**: Grader imports only standard library + `numpy` (no `scipy` at top-level import; `scipy.sparse.csgraph.maximum_flow` stays strictly inside `generation/`).
3. **Pre-Registered Strong Reference Tuning (G3)**: Commit `references/r1/SELECTION.md` **before** grid scanning on `samples + public` over published human SFM methods (Fujishige–Wolfe MNP variants, Pairwise/Away-Step FW, Proximal Bundle, Lovász AdaGrad/Mirror Descent, ALS20 Stochastic Coordinate, budget-indexed hybrid warm-start/polish schedules), enforcing max single-case runtime $\le 0.8 \times 30\text{s} = 24\text{s}$ (in `prototype_m2.py`, longest single-case solve time is `< 0.5s`!).
4. **Negative Security Tests (G4)**: Missing `README.md`, exceeding `budget` by 1 query, invalid/non-binary output mask, crash/timeout, attempting write to read-only `/workspace/submission`.
