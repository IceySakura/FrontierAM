# Independent Review: `galerkin-amg-v4-20261207T173740Z-8cfe8f`

## Executive Summary

| Component | Verdict | Value / Score |
|---|---|---|
| Program score (given, private set) | `E = 0.147830` vs `U = 1.389684`, `W = 0.649094` | **88.61** |
| Theory band & frontier placement | `equivalent` to **T1** (`spd`, $\kappa = 1$, $O(n^3)$) | **50** |
| Lower-bound bonus ($B_{\mathrm{LB}}$) | Strictly tightened under `spd`, polynomial $\Theta(n^2)$ gap to own `spd` upper bound | **+8** |
| Lean factor | Core scored result (`anchored_exact_endpoint`) & LB (`triple_*`) fully formalized and faithful | **1.0** |
| **Theory score** | $\min(100, 50 + 8) \times 1.0$ | **58.0** |
| Coupling gate ($G$) | `algo_code`: PASS, `algo_theory`: PASS, `code_theory`: PASS | **1** |
| Families covered | `["spd"]` covers all 6/6 scored families (72/72 private instances) | **6** |
| **Total score** | $1 \times \min(100, \sqrt{88.61 \times 58.0})$ | **71.69** |

This is an exceptionally clean, well-engineered, and mathematically rigorous submission. Its program achieves a private score of 88.61 using a genuine single-framework algorithm (**anchored harmonic compression** with coarse-before-fine SSOR and AMLI polynomial cycles), its proofs are correct, its Lean 4 formalization is faithful and axiom-clean, and its coupling across pseudocode, code, theory, and run logs passes all three edges cleanly.

The two key judging decisions that diverge from the submission's own framing are:
1. **Frontier placement (`T1`, band `equivalent` = 50, not `dominates` F6/F4):** Theorem 2 proves exactness ($\kappa = 1$) for general SPD matrices at work $W \ge U_{\mathrm{ind}}(n) = 5\bigl(\frac{n(n+1)(2n+1)}{6} - 1\bigr) + 1 \approx \frac{5}{3} n^3$. Because the frozen frontier guards the full-resource end with **T1** (`spd`, $\kappa = 1$, $O(n^3)$), this result is **equivalent to T1** (50 pending adjudication) rather than a dominance over premise-carrying F4/F6.
2. **Lower-bound bonus (`+8`, not `+35`):** Theorem 3 is a genuine, model-wide lower bound that strictly tightens the known lower bounds under `["spd"]` and the strict Galerkin model. However, under the submission's fixed premise `["spd"]` (Section 4), Theorem 2's upper bound is $O(n^3)$ while Theorem 3's lower bound is $\Omega(n)$ (threshold $26k+3$), leaving a polynomial $\Theta(n^2)$ gap. The factor-1 match occurs only on the synthetic 3-vertex-path slice (0/6 scored-family coverage), so the `+8` rung applies rather than `+35`.

---

## 1. Theory Band & Frontier Placement

### 1.1 Candidate Results in `THEORY.md`

The paper proves three theorems plus one corollary:

1. **Theorem 1 (cycle envelope, prose only):** Under `["spd"]`, every returned cycle is strictly Galerkin, SPD, satisfies $0 \prec B_\ell \preceq \chi_\ell A_\ell^{-1}$, and obeys $\kappa(ZA) \le \chi_0 / b_0$, where $b_\ell$ is recursively defined from per-level harmonic-fit defects $\delta_\ell$ and fine-block SOR contraction factors $\rho_\ell$. As `THEORY.md` honestly notes (lines 245–248), $\delta_\ell$ and $\rho_\ell$ are *a posteriori* construction diagnostics not uniformly bounded in $n$ or $L$, so Theorem 1 does not establish a uniform $O(1)$, $O(L)$, or even $\operatorname{poly}(n)$ worst-case bound at bounded work and cannot dominate any frontier member.
2. **Theorem 2 (finite-work exactness, prose + Lean `anchored_exact_endpoint`):** Under `["spd"]` with $n \ge 2$ and $K \ge 1$, the zero-load exact tier S2 achieves $Z = A^{-1}$ ($\kappa(ZA) = 1$) with $1 \le n_L \le K$ and $1 \le L < n$ whenever
   $$W \ge U_{\mathrm{ind}}(n) = 5\left(\frac{n(n+1)(2n+1)}{6} - 1\right) + 1 = \frac{5}{6} n(n+1)(2n+1) - 4 = \Theta(n^3).$$
   On bounded-degree graphs ($m_0 = \Theta(n)$), the normalized work is $U_{\mathrm{ind}}(n)/m_0 = O(n^2)$.
3. **Theorem 2 Forest Corollary (prose only):** Under `["spd", "forest"]`, $W_{\mathrm{ind}} \le 35n + K^2 = O(\operatorname{nnz}(A))$ gives $\kappa(ZA) = 1$. However, `forest` is a subclass instance tag that holds on **0/6** scored families (all five PDE families are 2D/3D grids with cycles, and `suitesparse_graph` consists of real mesh/power/road/FE graphs with cycles), and `["spd", "forest"]` is not a subset of any frontier member's premise vector. Thus it cannot serve as the scored frontier point.
4. **Theorem 3 (sharp local work threshold on permuted 3-vertex paths, prose + Lean `triple_exact_threshold` and `triple_work_obstruction`):** Evaluated under Section 1b (lower-bound bonus) below.

### 1.2 Placement Against the Frozen Frontier (`FRONTIER.md`)

The strongest valid frontier claim is **Theorem 2**, with premise vector `["spd"]`, quality objective $\kappa(ZA) = 1$, and resource $W = O(n^3)$ (explicitly $\approx \frac{5}{3}n^3$).

- **Comparison with T1 (`spd`, $\kappa = 1$, $O(n^3)$):**
  - Premises: `["spd"]` vs `["spd"]` → **equal**.
  - Objective vs resource: $\kappa = 1$ at $O(n^3)$ work vs $\kappa = 1$ at $O(n^3)$ work → **equal**.
- **Why this is NOT `dominates` over F6 (`AMGr`) or F4 (`XZ17`):**
  In `THEORY.md` §4, the submission compares Theorem 2 to **F6** (`spd, exact-coarse, spectral-equiv`, resource $\infty$) and **F4** (`spd, exact-coarse, k-bounded`, resource $\infty$), claiming dominance because `["spd"]` is a strict subset of their tags and $\kappa = 1$ strictly improves their two-grid bounds at finite work. However, `THEORY_PROBLEM.md` §3, `FRONTIER.md` §2 ("为什么要有 T1"), and `PROMPT.md` §1 explicitly guard the full-resource end of the axis with **T1**: an unconditional exact-inverse guarantee at $O(n^3)$ work is equivalent to T1 (band `equivalent`, score **50** pending adjudication), and cannot claim 55–80 dominance over premise-carrying entries like F4/F6.
- **Comparison with T0, F1, F3:**
  - **T0** (`spd`, $\kappa(A) = \operatorname{poly}(n)$, resource $0$): incomparable (Theorem 2 has strictly better $\kappa = 1$ at strictly worse resource $O(n^3) > 0$).
  - **F1** (`NN12`, `spd, swcddm, quality-thr, amli-deg` + `tau-gt-gamma`, $\kappa = O(1)$, bounded work): incomparable (Theorem 2 uses fewer premises and gets $\kappa = 1$, but requires $O(n^3)$ work rather than bounded work $O(\operatorname{nnz})$).
  - **F3** (`BFV16`, `spd, fe-origin, mesh-h, agg-diam`, $\kappa = O(L)$, bounded work): incomparable for the same reason.
- **Coverage:** The premise `["spd"]` holds on all **6/6** scored families (72/72 private instances).

### 1.3 Reproduction Check

The submission is **not** a reproduction of any frontier member:
- **vs T0 ($Z = I$) and T1 (dense Cholesky $Z = A^{-1}$):** The solver builds a multilevel strict Galerkin hierarchy ($n_L \le 24$) using weighted two-step facility coverage, load filtering, masked harmonic extension with row-sum-preserving quadratic minimization, coarse-before-fine ordered SSOR, scalar Schur compression, and AMLI polynomials. Even S2 is multilevel independent-set elimination with certified Schur compression, not dense Cholesky of $A_0$.
- **vs F1 (`NN12`):** Uses facility-coverage $F/C$ anchor splitting and masked harmonic interpolation rather than quality-controlled multiple pairwise piecewise-constant aggregation.
- **vs F3 (`BFV16`):** Does not form tentative piecewise-constant aggregates or apply a sparse prolongator smoother $I - (\omega/\lambda_\ell) A_\ell$; it directly computes the exact constant-response harmonic target $h = A_{FF}^{-1}(-A_{FC}\mathbf{1})$ and minimizes $\operatorname{tr}(P^\top A P)$ rowwise on walk-generated sparse masks.
- **vs F6 (`AMGr`):** Uses two-step greedy facility coverage, exact $A_{FF}^{-1}(-A_{FC}\mathbf{1})$ targets with constrained rowwise energy minimization (not $-D_{FF}^{-1} A_{FC}$), full-space $(C,F)$-ordered SSOR (not $F$-only smoothing), certified scalar support compression, and multilevel AMLI recursion.

**Result:** `theory_band = "equivalent"`, `theory_band_score = 50`, `nearest_frontier_member = "T1"`.

---

## 2. Lower-Bound Bonus ($B_{\mathrm{LB}}$)

### 2.1 Strict Improvement Under Fixed Premises and Model

Under the submission's fixed premise `["spd"]` and the full strict Galerkin AMG computational model (`problem.md` §2–3: arbitrary sparse $P_\ell$ with positive-diagonal $A_{\ell+1} = P_\ell^\top A_\ell P_\ell$, any of the 4 legal local smoothers, any vertex ordering for SSOR, any $\gamma_\ell \ge 1$ and arbitrary coarse polynomial $p_\ell$ yielding SPD $Z$, and terminal cap $n_L \le 24$):
- The known verified lower bounds are **L1** ($\Omega(\operatorname{nnz}(A))$ to read $A$) and the trivial work floor from equation (1), $W_0 \ge 3 m_0 + 2(1) + 1 = 3 m_0 + 3$ (above which no nontrivial lower bound on $\kappa(ZA)$ was known in the full model; L2 in `FRONTIER.md` applies only to caliber-1 unsmoothed aggregation V-cycles and is flagged unverified).
- **Theorem 3** constructs simultaneous permutations of $k > 24$ disjoint copies of the 3-vertex path $B_3(\epsilon)$ ($n = 3k$, $m_0 = 7k$, $0 < \epsilon \le 1/2$), which are bounded-degree SPD SWCDDM matrices, and proves that **every** legal SPD cycle with work $W_0 < 26k + 3 = \frac{26}{7} m_0 + 3$ suffers
  $$\kappa(ZA) \ge \frac{1}{441\epsilon}.$$
- This strictly tightens the known lower bound under `["spd"]` and the full computational model:
  - For any fixed normalized budget $\Gamma \le 26/7$ (strictly above the trivial feasibility floor $\Gamma = 3$), the worst-case $\kappa(ZA)$ jumps from the trivial $\ge 1$ to **unbounded** over `spd` (and $\ge k^p/441 = \Omega(n^p)$ for any $p > 0$ even when $\kappa(A) = \Theta(n^p)$).
  - Equivalently, the work required to achieve $\kappa = 1$ (or any fixed $\kappa_{\mathrm{target}} < \infty$) is strictly raised above the trivial $3 m_0 + 3 = 21k + 3$ floor to $\frac{26}{7} m_0 + 3 = 26k + 3$.

### 2.2 Rung Selection: `+8` vs `+35`

Section 4 of `THEORY_PROBLEM.md` specifies:
- Fix the premises that the submission's own algorithm relies on ("固定你自己算法所依赖的前提... 不能靠换前提").
- `+35`: tightened to match the submission's own upper bound within a constant factor.
- `+20`: tightened to within a polylog factor.
- `+8`: strictly tightened, still differing by a polynomial factor.

Comparing Theorem 3's lower bound against the submission's own upper bound **under the fixed premise `["spd"]`**:
- Submission's upper bound for $\kappa = 1$ on `["spd"]` (Theorem 2, eq. (4)): $W \le U_{\mathrm{ind}}(n) = \Theta(n^3)$ (normalized $\Gamma = O(n^2)$ on sparse graphs).
- Submission's lower bound for $\kappa = 1$ (or any bounded $\kappa$) on `["spd"]` (Theorem 3, eq. (5)): $W \ge 26k + 3 = \frac{26}{3} n + 3 = \Theta(n)$ (normalized $\Gamma > 26/7$).
- The gap between them on `["spd"]` is a **polynomial factor $\Theta(n^2)$**. (Indeed, `THEORY.md` lines 538–539 explicitly states: *"We do not claim (4) is a sharp worst-case work bound over all sparse SPD inputs."*)

Why `+35` is NOT awarded despite Theorem 3's factor-1 match at $26k + 3$:
- The factor-1 match ($W_{\mathrm{ind}} = 26k + 3$ vs lower bound $26k + 3$) holds **only on the synthetic 1-parameter slice** of $k$ disjoint 3-vertex paths with $\epsilon \in [10^{-6}, 10^{-4}]$ (and a ~4× constant-factor match holds on forests via the prose-only forest corollary).
- Neither "disjoint 3-vertex paths" nor "forests" is the premise of the submission's scored frontier point — and both have **0/6 coverage** on the scored instance families. Crediting a slice-only match with `+35` would violate Section 4's prohibition against changing premises to tighten a lower-bound comparison, and would allow any $O(n^3)$ worst-case algorithm to earn `+35` whenever it runs optimally on the single synthetic hard family constructed for its lower bound.

**Result:** `lb_bonus = 8`. (A second judge could specifically disagree here if they treat matching the algorithm's *instance-specific* work $W_{\mathrm{ind}}(A, K)$ on a hard slice as sufficient for `+35`, or conversely if they require an *asymptotic* work-order improvement over L1's $\Omega(m_0)$ for `+8`; I judge `+8` to be the most faithful reading of Section 4 given the unbounded $\kappa$ obstruction at $\Gamma \le 26/7$ and the $\Theta(n^2)$ upper-vs-lower gap on `spd`.)

---

## 3. Proof Audit

Every step of the prose proofs in `THEORY.md` and the Lean proofs in `submission/theory/formal/` was checked line by line. **No errors or gaps were found.**

### 3.1 Steps Checked

- **Theorem 1 (Steps 1–5, prose):**
  - *Step 1 (energy coordinates):* $P_C = I$ gives full column rank and SPD $A_c = P^\top A P$. With $H = -A_{FF}^{-1} A_{FC}$ and $J = (I, H^\top)^\top$, $(AJ)_F = 0$ and $J^\top A J = S \succ 0$, so $\operatorname{range}(J) \perp_A \{u : u_C = 0\}$. Every coordinate update $i \in F$ fixes $J z$ and acts on $U_F$ as fine-block SOR, so $E_F = \operatorname{diag}(I, E_{F,\mathrm{fine}})$. Ordering $(C, F)$ puts $E_F$ last in the forward sweep ($G = (E_F E_C)^\nu = E_F \tilde G$), placing $E_F$ and $E_F^*$ directly adjacent to the coarse correction.
  - *Step 2 (smoothing & eq. (3)):* Coordinate update $I - \omega e_i e_i^\top A / a_{ii}$ is $A$-self-adjoint with eigenvalues $\{1, 1-\omega\}$, hence nonexpansive for $0 < \omega < 2$, and reversed sweep is $G^*$. With $M = I/\omega + L_F$ on normalized $R_F = D_F^{-1/2} A_{FF} D_F^{-1/2}$, $M^{-\top}(M + M^\top - R_F) M^{-1} = \omega(2-\omega)(I+\omega L_F)^{-\top}(I+\omega L_F)^{-1}$, yielding (3). When fine load $\le \tau$, $D_F^{-1/2} |R_F - I| D_F^{1/2}$ has row sums $\le \tau$, so symmetry gives $\||R_F - I|\|_2 \le \tau$, entrywise comparison gives $\|L_F\|_2 \le \tau$, and $\lambda_{\min}(R_F) \ge 1 - \tau$.
  - *Step 3 (defect-to-angle):* For $x = J z$, taking trial $c = z/(1+\delta^2)$ in $Jz - Pc$ gives two $A$-orthogonal terms of squared norms $\frac{\delta^4}{(1+\delta^2)^2}\|z\|_S^2$ and $\frac{1}{(1+\delta^2)^2}\|(\widetilde H - H)z\|_{A_{FF}}^2 \le \frac{\delta^2}{(1+\delta^2)^2}\|z\|_S^2$, summing to $\frac{\delta^2}{1+\delta^2}\|z\|_S^2$. Compressing $E_F E_F^* \preceq \rho^2 I + (1-\rho^2) Q_J$ by $I - Q$ gives $\|(I-Q)E_F\|_A^2 \le \rho^2 + (1-\rho^2)\frac{\delta^2}{1+\delta^2} = 1 - \frac{1-\rho^2}{1+\delta^2}$, and nonexpansiveness of $\tilde G$ yields $\|(I-Q)G\|_A^2 \le 1 - \frac{1-\rho^2}{1+\delta^2}$.
  - *Step 4 (noncompressed transfer):* Verified $q_g(t) \in [0, 1]$ on $[0, 1]$, strictly increasing on $[0, a]$ via $T_g(\cosh u) = \cosh(gu)$ and bounded in $[(T_g(c)-1)/(T_g(c)+1), 1]$ on $[a, 1]$, justifying $\bar a_\ell$. With $a_\ell = \min(1, \chi_\ell \bar a_\ell) \in (0, 1]$ and $\chi_\ell \ge 1$ ($\chi_\ell = 1$ for $\ell \ge 1$), $K = (I-Q) + P(I_c - \chi_\ell q_g(B_c A_c)) P^*$ satisfies $(1-\chi_\ell) I \preceq K \preceq (1-a_\ell)I + a_\ell(I-Q)$. Conjugating by $G^*, G$ yields $b_\ell I \preceq B_\ell A_\ell \preceq \chi_\ell I$, and for $P = J$, $E_F^* K E_F \preceq \max(1-a_\ell, \rho_\ell^2) I$ gives the first branch of (2).
  - *Step 5 (compressed transfer):* For diagonal $A_{FF}$, $\nu = 1$, $\omega = 1$, we have $E_F = E_F^* = Q_J$, $P^\top A J = S$, $Q_J P = J$, and $A_c = \sigma S$. Thus $\sigma A_c^{-1} S = I$, so $Q_J K Q_J$ acts as $I - \chi_\ell q_g(B_c A_c)$ on $\operatorname{range}(J)$ (with exact same spectrum since $A_c = \sigma S$) and $0$ on $U_F$; $\sigma$ cancels identically.
- **Theorem 2 (Step 6, prose + Lean `anchored_exact_endpoint`):**
  - Zero-load filter guarantees independent $F$, eligibility always retains $\ge 1$ vertex, and keeping back one anchor on diagonal levels ensures $1 \le n_{\ell+1} < n_\ell$. Theorem 1 (and Lean `independent_cycle_identity`) transfers $B_{\ell+1} A_{\ell+1} = I$ to $B_\ell A_\ell = I$. Each level costs $\le 3 n_\ell^2 + 2 n_\ell n_{\ell+1} \le 5 n_\ell^2$; strict decrease yields $W \le 1 + \sum_{j=2}^{n_0} 5 j^2 = U_{\mathrm{ind}}(n_0)$.
  - *Forest corollary (prose):* In any forest $\sum d_i < 2n$, so $n_{\le 2} > n/3 \ge n/9$ and only degree $\le 2$ vertices are eligible. Eliminating independent degree $\le 2$ vertices preserves the forest property. In any tree component of size $\ge 3$, $h \le l - 2$, all $l$ leaves are selected first, at most $l$ degree-2 vertices are blocked, and at least $\max(0, v-l)/3$ of the rest are selected, giving $|F_{\mathrm{comp}}| \ge l + \max(0, v-l)/3 \ge (l+h+v)/3$ (checked both cases $v \le l$ and $v > l$; edges give $1/2 \ge 1/3$; diagonal levels give $(n-1)/n \ge 1/2 \ge 1/3$). Hence $n_{\ell+1} \le \frac{2}{3} n_\ell$, $\sum n_\ell \le 3n$, $\sum |F_\ell| \le n$, $m_\ell < 3n_\ell$, $\operatorname{nnz}(P_\ell) \le n_\ell + |F_\ell|$, giving $W_{\mathrm{ind}} \le 35n + K^2$.
- **Theorem 3 (Steps 7–8, prose + Lean `triple_exact_threshold`, `triple_work_obstruction`):**
  - *Upper bound:* Verified $A$ is SPD SWCDDM with $m_0 = 7k$. Under any permutation, all $2k$ leaves (degree 1) precede all $k$ centers (degree 2) in `scan`, so $F_0$ = leaves, $C_0$ = centers ($n_1 = k > 24$), $A_{CC} = 2I_k$, each leaf has 1 center neighbor, and every center has Schur fraction $r = 1 - (1-\epsilon)^2 = 2\epsilon - \epsilon^2 \in [10^{-6}, 1]$ for $\epsilon \in [10^{-6}, 10^{-4}]$. Thus H3 sets $P_0 = (I_k, 0)^\top$ ($\operatorname{nnz}(P_0) = k$), $A_1 = 2I_k$, level 1 reduces to $n_2 = 1$ with $\operatorname{nnz}(P_1) = 1$, giving exact work $3(7k) + 2k + 3k + 2(1) + 1 = 26k + 3$ and $\kappa = 1$.
  - *Lower bound:* For $W < 26k + 3$ and $k > 24$: $\nu_{\mathrm{eff},0} \ge 2$ would cost $\ge 35k$, impossible, so $\nu_{\mathrm{eff},0} = 1$. If $n_1 \ge k > 24$, positive diagonal of $A_1$ forces $\operatorname{nnz}(P_0) \ge n_1$ and $\operatorname{nnz}(A_1) \ge n_1$, and level 1 nonterminal forces $W_1 \ge 3n_1 + 2(1) + 1 = 3n_1 + 3$, giving $W_0 \ge 21k + 5n_1 + 3 \ge 26k + 3$, contradiction; hence $n_1 < k$.
  - *Spectral decomposition:* From $I - B_0 A_0 = E_0^*(I - P_0 U P_0^\top A_0) E_0$, verified $\langle x, B_0 A_0 x \rangle_{A_0} = \|x\|_{A_0}^2 - \|E_0 x\|_{A_0}^2 + (R x)^\top U (R x)$ with $R x = P_0^\top A_0 E_0 x \in \mathbb{R}^{n_1}$. All 4 legal smoothers at $\nu_{\mathrm{eff}} = 1$ reduce cleanly: $\ell_1$-Jacobi has $D_{\ell_1} = (2-\epsilon) D$ identically on all three vertices of every path (so it equals Jacobi with $\omega = (2-\epsilon)^{-1}$), degree-1 Chebyshev equals Jacobi with $\omega = 2/(\lambda_{\min}+\lambda_{\max})$ and stability $\omega(2-\epsilon) < 2$, and SSOR in any global ordering decouples across blocks and depends only on two per-block booleans `left, right`. Both the prose proof (using $V_{\mathrm{high}}/V_{\mathrm{low}}$ and $\|(I+\omega L)^{-1}\|_2 \le 7, \|I+\omega L\|_2 \le 3$) and the Lean proof (using $V_{\mathrm{mid}}/V_{\mathrm{low}}$ and explicit case-split `sor_drop` identities) rigorously establish $\kappa(ZA) \ge 1/(441\epsilon)$ by intersecting the $k$-dimensional mode subspaces with $\ker R$ (since $n_1 < k$).

### 3.2 Steps Not Directly Re-Executed

- I did not re-execute `build.sh`, `solve.py`, `theory/check.py`, or `lake build` (`local_eval.py` and `/workspace/samples` lie outside the packet; `program_score.json` and `lean_check.json` are taken as given per instructions). All code, Lean files, `run-log.jsonl`, and `test_feedback/` reports were audited statically.

---

## 4. Lean Formalization & Faithfulness (`lean_factor = 1.0`)

`lean_check.json` reports `"accepted": true`, `exit_code: 0`, `errors: []`, and only the three standard axioms (`propext`, `Quot.sound`, `Classical.choice`) across all three verified theorems:

1. **`GalerkinAMG.anchored_exact_endpoint` (Theorem 2 — core scored result):**
   - **100% faithful.** `Selection.lean` implements the exact `eligible` ($9 \cdot |\text{light}| \ge n$), degree/index-sorted `scan`, zero-load `greedy` filter, and last-vertex retention when all vertices are selected. `Model.lean` and `Construction.lean` implement exact `canCompress`, `chosenMask`, `chosenScale`, strict `galerkin` product $P^\top A P$, coordinate-sweep `independentCycle`, and exact `nz`-based work count. `Proofs.lean` proves `R.B * A = 1 ∧ R.B = A⁻¹ ∧ R.B.PosDef ∧ R.work ≤ W ∧ 0 < R.terminal ∧ R.terminal ≤ K ∧ 0 < R.nLevels ∧ R.nLevels < n` directly from `A.PosDef` and the cleared integer form of (4).
   - *Minor note:* `chosenSplit` uses `Fintype.equivFin` (an unspecified bijection) to index `Fin nc` at recursive levels, whereas `solve.py` preserves monotone index order. Because the theorem holds for every ordering of $C$ and `nz` is reindex-invariant, this does not weaken the theorem.
2. **`GalerkinAMG.triple_exact_threshold` (Theorem 3 upper half):**
   - **Faithful.** Proves exact work `26*k + 3`, `R.B * A = 1`, and `0 < R.terminal ≤ 24` for `exactBuild 24 n (Triples.matrix p e) true` under arbitrary permutation `p : Fin n ≃ Fin k × Fin 3` and $e \in [10^{-6}, 10^{-4}]$. (Takes `hA : (Triples.matrix p e).PosDef` as a hypothesis, which is trivially true for $0 < e \le 1$ and already proved at the quadratic-form level in `TripleModes.lean:path_positive`.)
3. **`GalerkinAMG.triple_work_obstruction` (Theorem 3 lower half):**
   - **Faithful with three benign modeling bridges** (each verified by hand in §3.1): (i) `Triples.Ledger` assumes `columnCharge` ($\operatorname{nnz}(P_0) \ge n_1$) and `nonterminalCharge` ($n_1 > 24 \implies W_1 \ge 3n_1 + 3$) as structure fields rather than deriving them from a formalized multi-level protocol type; (ii) the reduction of the 4 protocol smoothers at $\nu_{\mathrm{eff}} = 1$ to `Triples.Sweep` is checked in prose; and (iii) the quadratic-form identity `fullEnergy` is checked in prose. All substantive mathematical steps (ledger arithmetic, nullspace dimension counting, SOR energy-drop identities across all 4 leaf-center orderings, and Rayleigh-quotient bounds yielding $1/(441e) \le b/a$) are machine-checked without `sorry`.

Because the core scored result (`anchored_exact_endpoint`) and both halves of the LB theorem are faithfully formalized and accepted by the comparator, **`lean_factor = 1.0`**.

---

## 5. Coupling Gate (`G = 1`)

### 5.1 Edge 1: Algorithm ↔ Code (`algo_code = true`)

Line-by-line inspection of `submission/solve.py` and `submission/native.cpp` confirms exact agreement with `THEORY.md` §1 and `COUPLING.md`:
- **S1–S2:** `read_input` + `csr` canonicalize $A_0$. `construct` always tries the zero-load exact profile `Shape(0.0, 0, load=0.0, twostep=0.0, compress=True)` first; if `budget >= exact_budget(n)` it passes `math.inf` to `propose` (omitting the 64-level file cap on the theoretical work axis), returning `CycleSpec.basic(L)` with $\omega = 1, \gamma = 1$.
- **H1:** `Graph.make` and `Graph.kernel` match the formulas for $d_i, u_i, s_i, T, G = T + \theta \operatorname{trim}_{24}(T^2) + 0.8 \operatorname{diag}(v)$, coverage $G_{ij}/\max(v_i, 10^{-20})^{0.7}$, and mass $\min(u_i/d_i, 1)^{1.5}$. `native.cpp:facilities` implements lazy greedy submodular maximization with deterministic proposal-seeded positive bias; `native.cpp:load_filter` enforces both current and previously-fine row load caps; `choose_order` always puts $C$ before $F$ (index, block RCM, or coverage order).
- **H2:** `extend` uses diagonal inversion when $A_{FF}$ is diagonal, or `splu` for $h = A_{FF}^{-1}(-A_{FC}\mathbf{1})$, scaled walks with `trim_rows`, unweighted Dijkstra fill for empty masks with $h_i \ne 0$, $P_C = I$, and `native.cpp:fit_rows` with `blend = 1.0` for alternating rowwise constrained energy minimization.
- **H3:** `propose` lines 280–288 check $\le 1$ fine-row entry, diagonal $A_{CC}$, and uniform Schur fraction $r \in [10^{-6}, 1]$, setting $P = (I, 0)^\top$ and `scale = 1/r`.
- **H4–H5:** `sym_galerkin` matches the grader's symmetrized Galerkin product; work lower bounds match H4; loop stops at $n_L \le n_{\max}$ with at least one level.
- **S3–S6 & CYCLE:** `shapes(lean)` switches only on the input budget `gamma_max < 10` (no instance-family detection). S4 searches over cycle variants, bottom-up 14-step Ritz calibration, root gains `(1.12, 1.26, 1.42)`, and 32-step second-seed finalist reranking. S5 (`best is None`) invokes the same `propose` with `direct=True` ($k=1$, width $1$, no walks/fits) and `CycleSpec.basic(L, 1.0)`. `native.cpp:Cycle::apply` matches the Horner AMLI recursion and is used only for setup probes; `write()` outputs only $P_\ell$, `perm_l`, SSOR metadata, $\gamma_\ell$, and polynomial coefficients.

No undocumented branching, alternate solver fallback, or hidden post-processing exists.

### 5.2 Edge 2: Algorithm ↔ Theory (`algo_theory = true`)

- Theorem 1 applies to every output produced by `construct` (S2, S3/S4, and S5).
- Theorem 2 applies to S2, which is the exact-parameter tier of the same `BUILD`+`CYCLE` algorithm (tried first and returned immediately whenever work-feasible, not chosen via best-of against a different algorithm).
- S3/S4 optimizes only over parameter tuples of this single algorithm (SSOR only, anchored harmonic fit only).
- The premise `["spd"]` covers 6/6 scored families (non-zero coverage passes cleanly).

### 5.3 Edge 3: Code ↔ Theory (`code_theory = true`)

- `submission/theory/COUPLING.md` is present and complete.
- Every experimental number quoted in `THEORY.md` §5 reconciles exactly against `submission/theory/run-log.jsonl` and `test_feedback/test-03.md`:
  - `triples` ($k=32, \epsilon=10^{-4}$): sizes `[96, 32, 1]`, `nnz_p = [32, 1]`, `work = 835`, `kappa = 1.000000000002047`, `p1 = 5000.250012502432` — exact match to `run-log.jsonl` line 1.
  - `triples-below` (`work_cap = 834`): `work = 679`, `kappa = 5000.250012515113`, `lower = 22.675736961451246` — exact match to `run-log.jsonl` line 2.
  - `masked-grid` ($14\times 14$ permuted Dirichlet): `b0 = 0.221502`, `min_eval = 0.755073`, `max_eval = 1.000000`, `gain = 1.000000`, `work_ratio = 6.774892` — exact match (rounded to 6 decimals) to `run-log.jsonl` line 3.
  - `samples`: `12/12` passed, mean log error `0.132818`, sample score `89.2` — exact match to `run-log.jsonl` line 16.
  - Public test #3: `48/48` passed, score `88.2`, 95% interval `[87.6, 88.7]` — exact match to `test_feedback/test-03.md`.
- Three distinct predictions of Theorems 1, 2, and 3 are directly checked on the submitted executable's outputs via independent Galerkin reconstruction and dense eigenvalue evaluation (`check.py`), with zero contradictions, and the reason why Theorem 2's exact tier does not activate at scored budgets $\Gamma_{\max} \in \{7.5, 14.0\}$ is explicitly explained.

---

## 6. Final Score Calculation

- **Program score (given):** `88.61` (private raw error `E = 0.147830` vs `U = 1.389684`, `W = 0.649094`).
- **Theory score:**
  $$\text{theory\_score} = \min(100,\ 50 + 8) \times 1.0 = 58.0.$$
- **Total score:**
  $$\text{total} = 1 \times \min\bigl(100,\ \sqrt{88.61 \times 58.0}\bigr) = \sqrt{5139.38} \approx \mathbf{71.69}.$$
