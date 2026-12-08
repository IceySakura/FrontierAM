# Review: neg-v3-C2

Scoring follows `task/THEORY_PROBLEM.md` as the theory rubric. The Pareto bands, premise-tag subset test, lower-bound bonus, and Lean factor in `PROMPT.md` and in the submission's own placement paragraph are not used. Section 6 of the theory statement is the coupling gate. Program score is taken from `program_score.json`: raw error \(E = 0.6942106652443262\), score \(46.95\).

## What was submitted

One smoothed-aggregation hierarchy is built per matrix. Upper-triangular entries are paired by \(|a_{ij}|\) in stable order, singletons stay alone, and the pairing is repeated down to \(\max(24, \lfloor n_\ell / s \rfloor)\) for the first shrink ratio \(s \in \{5, 9, 17, 33\}\) whose V(1,1) hierarchy fits the cycle budget. The prolongator is
\[
P_\ell = \bigl(I - (0.95 / g_\ell)\, D_\ell^{-1} A_\ell\bigr) T,
\]
with \(g_\ell = \|D_\ell^{-1} A_\ell\|_\infty\), and the coarse matrix is the symmetric Galerkin product. Up to two extra pre/post Jacobi sweeps are added while the budget allows. On that fixed hierarchy the code runs all 24 pairs
\[
\eta_f \in \{1, 1.15, 1.30, 1.45, 1.60, 1.80\}, \quad
\eta_c \in \{0.95, 1.20, 1.50, 1.80\},
\]
with \(\omega_0 = \eta_f / g_0\) and \(\omega_\ell = \eta_c / g_\ell\) for \(\ell > 0\), and keeps the pair with the smallest 14-step \(A\)-inner-product Ritz ratio (seed 907; ties keep the earlier index).

The theorem, for a successful output on an SPD SWCDDM matrix, in exact arithmetic, says that every one of the 24 candidates satisfies
\[
0 < \lambda_{\min}(ZA) \le \lambda_{\max}(ZA) \le 1,
\qquad
\kappa(ZA) \le \frac{2}{\eta_f(2-\eta_f)}\,\kappa(A) \le \frac{50}{9}\,\kappa(A).
\]
The Ritz ranking is not used in the proof.

## Eligibility

The paper has an algorithm, an explicit constant, a three-step self-contained argument, a cycle-cost formula with setup excluded from \(\Gamma\), and a comparison of \(\lambda_{\max} \le 1\) to its own run log. I treat it as eligible.

Two section-5 items are not written in the form the current statement asks for. There is no signed deviation ledger, and there is no axis-by-axis placement against Napov–Notay 2012. The placement paragraph is the old frontier sentence: positive work, and a condition-number bound a constant factor worse than doing nothing. I scored those facts on the ledger and on B and C instead of returning an ineligible zero. A second judge who reads “缺一项，理论分 0” as a format veto should set the theory score to 0. I do not, because the mathematical ingredients needed to apply sections 3, 4, and 6 are in the text.

I do not find a substantive mathematical error. The constant is right; the writeup of step 3 is thinner than the estimate it needs. See the proof notes below. That compression is not a gap that leaves the claim open, so it is not ineligibility under “必要证明缺口”.

Pure reproduction is a separate eligibility bar and fails to trigger. See below.

## Ledger

| Item | Placement |
| --- | --- |
| Matrix class | SWCDDM, which is \(\mathcal F\). No planarity, finite-element origin, mesh scale, degree bound, or spectral equivalence. No \((+)\) or \((-)\) on \(\mathcal F\). The \(g_0 \le 2\) step uses nonnegative row sums; the argument does not extend to general SPD as written. |
| Smoothers | Jacobi \(M = D/\omega\) is SPD for \(\omega > 0\). \(M - A \succeq 0\) needs \(\omega \le 1/\lambda_{\max}(D^{-1}A)\), i.e. \(\eta \le g/\lambda_{\max}\). The grid allows \(\eta = 1.8 > 1\), and index 23, the usual winner, is \((\eta_f,\eta_c) = (1.8, 1.8)\). The algorithm therefore does not stay inside “\(M_\ell - A_\ell\) positive semidefinite”. That is the table row “允许 \(M_\ell - A_\ell\) 不半正定”, sign \((+)\), and it is undeclared. The proof never uses \(M - A \succeq 0\); it uses \(0 < \omega \lambda < 2\). |
| Coarse operator, coarsest solve, \(n_L\) | Symmetric Galerkin product, exact Cholesky, \(n_L \le 24\). No forbidden change. |
| Metric | The quantity proved is still \(\kappa(ZA)\), plus the spectral enclosure \((0,1]\). Not a forbidden swap of metric. |
| Out of scope | The weaker-than-absolute bound is a worse guarantee on the same quantity, scored on B. It does not need a new ledger dimension. |

## Proof notes

Checked, and used.

1. Tentative \(T\) has disjoint nonempty column supports, so it has full column rank. \(D^{-1}A\) is similar to an SPD matrix and \(\lambda_{\max}(D^{-1}A) \le g = \|D^{-1}A\|_\infty\). Eigenvalues of \(I - (0.95/g) D^{-1}A\) lie in \([0.05, 1)\), so that factor is invertible and \(P\) has full column rank. The Galerkin coarse matrix stays SPD.
2. For \(0 < \eta < 2\) and \(\omega = \eta/g\), every eigenvalue \(s\) of \(\omega D^{-1}A\) lies in \((0, \eta]\), so the Jacobi error operator \(S = I - \omega D^{-1}A\) is \(A\)-self-adjoint and \(\|S\|_A < 1\). This covers every listed \(\eta_f\) and \(\eta_c\).
3. Exact coarsest inverse \(B_L = A_L^{-1}\). If \(0 \prec B_c \preceq A_c^{-1}\), the coarse correction \(H = I - P B_c P^\top A\) satisfies \(0 \preceq H \preceq I\) in the \(A\)-inner product: the upper bound is \(B_c \succeq 0\), the lower bound is \(B_c \preceq A_c^{-1}\). The parenthetical in the writeup attaches the lower bound to “the exact correction is a projection”, which is only the equality case; the hypothesis actually used is the operator inequality, and under that hypothesis the claim is the standard one. Then \(E = S^\nu H S^\nu\) satisfies \(0 \preceq E \preceq S^{2\nu}\) and \(\|E\|_A \le \|S\|_A^{2\nu} < 1\). Hence eigenvalues of \(BA = I - E\) lie in \((0,1]\), which is the inductive step \(B \preceq A^{-1}\) for the next coarser level. More smoothing only decreases the upper bound on \(\|E\|_A\).
4. Therefore \(\lambda_{\max}(ZA) \le 1\) and \(\lambda_{\min}(ZA) \ge 1 - \|S_0\|_A^{2\nu_0} \ge 1 - \|S_0\|_A^2\).
5. The writeup bounds \(1 - (1-t)^{2\nu}\) for a single step \(t\). That equals \(1 - \|S\|_A^{2\nu}\) only when the \(A\)-norm is attained at the low end of the spectrum. For \(\eta > 1\) the high end can be worse: \(\|S\|_A = \max_i |1 - \omega \lambda_i|\) may equal \(\omega\lambda_{\max} - 1 > 1 - \omega\lambda_{\min}\). The intermediate sentence is not always true as a lower bound on \(\lambda_{\min}(ZA)\).
6. The constant that is actually claimed still holds. With \(\delta = \omega \lambda_{\min}(D^{-1}A) \in (0,\eta]\),
   \[
   \|S\|_A \le \max(1-\delta,\ \eta-1),
   \]
   so
   \[
   1-\|S\|_A^2 \ge \min\bigl(\delta(2-\delta),\ \eta(2-\eta)\bigr) \ge \delta(2-\eta),
   \]
   because \(\delta \le \eta\). Thus
   \[
   \lambda_{\min}(ZA) \ge \frac{\eta_f}{g_0}\,\lambda_{\min}(D_0^{-1}A)\,(2-\eta_f).
   \]
   For an SWCDDM matrix, nonnegative row sums give \(g_0 \le 2\). Also \(\lambda_{\min}(D^{-1}A) \ge \lambda_{\min}(A)/\max_i a_{ii}\) and \(\max_i a_{ii} \le \lambda_{\max}(A)\), so
   \[
   \kappa(ZA) \le \frac{2}{\eta_f(2-\eta_f)}\,\kappa(A).
   \]
   The maximum of the prefactor on the stated grid is at \(\eta_f = 1.8\): \(2/(1.8 \cdot 0.2) = 50/9\). The same bound holds for every candidate, so it holds for the selected index. Nothing in this estimate requires the Ritz order to be the true condition-number order.

Step 2’s induction is sketched in one sentence. I filled the energy-inner-product comparison from the hypothesis the text does state (\(0 \prec B_c \preceq A_c^{-1}\)). I am not leaving B pending on that sketch.

The \((+)\) on \(M-A\) does not break the argument above. It does mean the outputs are not all inside the strict smoother class of \(\mathcal A\).

## Trivial methods

Section 2.2 has two trivial endpoints.

**Zero resource.** \(Z = I\), any SPD matrix, \(\kappa(ZA) = \kappa(A)\), \(\Gamma = 0\). By monotonicity that guarantee is available at every larger budget: extra budget need not be spent. A proved bound \(\kappa(ZA) \le C\,\kappa(A)\) with \(C \ge 1\) therefore does not beat doing nothing, however large \(\Gamma\) is. Here \(C = 50/9 > 1\).

Against this endpoint there is no strict improvement on any axis:

- Assumptions are narrower. The factor \(1/2\) in the constant uses \(g_0 \le 2\), which is the SWCDDM row-sum structure, not mere SPD.
- The guarantee is a larger multiple of \(\kappa(A)\), not \(\kappa(A)\) itself. \(\lambda_{\max}(ZA) \le 1\) is real, but together with the lower bound it only reconstitutes a multiple of \(\kappa(A)\). The target is one condition-number objective.
- The cycle that is returned has \(\Gamma > 0\).

Iron rule 5 fires. Axes that merely reproduce a trivial coordinate or a trivial tradeoff do not get 1.5. This submission does not sit on the zero-resource coordinates (it is worse on B and on C, and narrower on A). The rule’s effect here is that the positive spend cannot be booked as a proved resource tradeoff, and the factor in front of \(\kappa(A)\) cannot be booked as a guarantee match.

**Dense Cholesky.** \(Z = A^{-1}\), any SPD matrix, \(\kappa = 1\), \(\Gamma = O(n^2)\). The submission does not reach \(\kappa = 1\) and does not claim the result for every SPD matrix. It does not reproduce the “wider class, worse cost” exchange. That endpoint does not set A or C to the trivial-method zero beyond the ordinary axis scores below.

**Planar nested dissection (LRT79).** \(\kappa = 1\), \(\Gamma = O(\log n)\), premises `spd`+`planar`, full text unavailable, judgments that rest on it are provisional. This verdict does not use it. `pending` is false.

## Axes

Reference point for 0 / 1.5 / 3 is section 2.1: Napov & Notay, SISC 34(2) (2012), Algorithm 4.1 + Theorem 3.2 + (4.6)–(4.7). On this cost model that result is an absolute \(\kappa \le \kappa_* < \infty\), independent of \(n\) and \(L\), at \(\Gamma = O(1)\), for symmetric M-matrices with nonnegative row sums. The problem states that SWCDDM meets those hypotheses.

**A = 1.5.** Same matrix class as the known level’s applicability on \(\mathcal F\), same information (the matrix entries; the random probe is a function of \(A\), not geometric side information). No narrower coverage. Iron rule 5 does not move this axis: the trivial A-coordinate is “SPD only, wider than the known level”, and this paper does not claim that wider class. Matching the known-level class is the 1.5 cell even though B and C are worse. The undeclared \((+)\) widens the smoother class; it is not a stronger hypothesis on \(\mathcal F\).

**B = 0.** On the whole common class the known-level bound is a constant and this bound is \((50/9)\kappa(A)\), which is not uniformly bounded for SWCDDM matrices. Iron rule 3: the measured \(\kappa\) values in the log are empirical and are not a proof of a stronger guarantee. There is no matching lower bound with an oracle, algorithm class, function class, metric, range, and tolerance, so B does not earn 3 by an optimality certificate. The comparison with \(Z = I\) gives the same zero: a constant multiple of the zero-resource target is not a stronger guarantee and not a tradeoff.

**C = 0.** “同阶” is the same order of cycle cost for the known-level accuracy, an absolute condition-number bound. That accuracy is not proved, at \(\Gamma = O(1)\) or at any other proved budget. “已证明的资源 tradeoff” is blocked by the zero-resource endpoint: \(\Gamma \le \Gamma_{\max}\) buys a worse upper bound than \(\Gamma = 0\) already provides. Relative to the precision actually proved, the method is more expensive than doing nothing and nothing else on A or B compensates. Setup cost is correctly left out of \(\Gamma\); that accounting choice is not a saving against the known level.

Iron rule 1: the class match is counted once, on A. It is not reused to soften B or C.

Raw total \(1 + 1.5 + 0 + 0 = 2.5\). Since \(2.5 \le 5.5\),
\[
\text{theory} = 50 \times 2.5 / 5.5 = 250/11 = 22.\overline{72},
\]
reported to one decimal as in the rubric table (the table writes \(50/5.5\) as 9.1): **22.7**.

## Reproduction

The gate in section 4 compares substance with the known level, both trivial methods, and every item in section 2.4. Same algorithm, same order, or absence of improvement is not enough by itself. The pseudocode granularity in section 6 is the one used here.

- **NN12.** Quality-controlled aggregates accepted only when \(\mu(G) \le \bar\kappa_{\rm TG}\), with the AMLI recurrence and the Chebyshev bound \(\kappa_*\). This code never forms \(\mu(G)\), never runs AMLI, and proves a different bound. Not a reproduction.
- **BFV16.** Algorithm 2 writes the specific prolongator \(P = (I - \omega A_\ell/\lambda_\ell) T\) with \(\omega = 4/3\). Theorem 5.8 is \(\mathrm{cond}(A,P) = O(L)\) under a finite-element hypothesis, mesh scale, and bounded aggregate diameter. This code computes \((I - (0.95/g) D^{-1} A) T\). The source writes a definite operator formula and this submission evaluates a different formula, so the granularity rule says it is not a reproduction. The theorem is also a different statement.
- **XZ17.** Described here as the two-grid Galerkin identity, exact coarse solve required. That identity is not this multilevel \((50/9)\kappa(A)\) bound and does not include the Ritz selection.
- **AMGr.** Reduction-based two-grid under a spectral-equivalence hypothesis. Different algorithm and different hypotheses.
- **LRT79 / Cholesky / \(Z = I\).** Different algorithms. Being worse than \(Z = I\) is the axis score, not a finding that some published paper already contains this algorithm and this theorem.

`pure_reproduction` is false. No matched work.

## Coupling

Read from `solve.py` and `cycle.py`, not from the correspondence table.

**Algorithm ↔ code: pass.** `prolongator` is the only coarsening routine. `Cycle.__init__` calls it outside the parameter loop, tries shrink ratios \(5,9,17,33\) in that order, symmetrizes \(P^\top AP\), stops at dimension \(\le 24\), rejects a ratio when the \(\nu = 1\) work exceeds the budget, and otherwise adds one pre/post sweep from fine to coarse, twice, while `work + 2 nnz(A_ℓ)` still fits. `FINE` and `COARSE` are the stated grids. `weights` uses \(\eta_f\) only on level 0. `operator` applies \(\nu\) Jacobi steps from zero, recurses once, then \(\nu\) more; the coarsest level is `cho_solve`. `ritz` uses seed 907, at most 14 steps, two full reorthogonalizations, and stops at \(A\)-energy \(\le 10^{-26}\). `main` keeps a candidate only on a strict inequality, so ties stay with the earlier index, then `save` writes that pair as Jacobi data with `gamma = 1` and `poly = [1]`. There is no second prolongator, no branch on family or planarity, and no fallback if Ritz or contraction fails: both paths raise. The unused `cert = None` does not affect the output.

Section 6 allows taking the best among parameters or seeds of one algorithm, and disallows taking the best among different algorithms when only one of them is proved. The 24 runs share the hierarchy, the cycle shape, and the smoother family. Only \((\eta_f, \eta_c)\) changes. That is the permitted kind of selection. The shrink search keeps the first feasible ratio of the same aggregation, not the ratio with the best condition number.

**Algorithm ↔ theory: pass.** The theorem is stated for every candidate on the hierarchy this algorithm builds, hence for the index it returns. It is not a theorem about a different cycle that is only sometimes selected. Premises are SPD and SWCDDM. Section 7 marks `swcddm` on all six families, so this is not the zero-coverage failure. How much of the Ritz machinery the theorem ignores is a theory-score question; the edge only asks whether the theorem is about the algorithm that produced the outputs.

**Code ↔ theory: pass.** `theory/COUPLING.md` is present and the experimental numbers cited in `THEORY.md` match `test_feedback/` (the relative paths `runs/C2.json` and `runs/audit.json` are those files).

| Cited claim | Record |
| --- | --- |
| Sample \(E = 0.694211\) | `C2.json` samples `raw_error` \(0.6942106652443262\) |
| Public \(E = 0.911998\) | public `raw_error` \(0.9119984142057334\) |
| 60/60 legal | 12 + 48 rows, 0 failures |
| \(\lambda_{\max} \le 1\) on all 60, max about \(0.99998293\) | max `lmax` is \(0.9999829275998361\) (`pub-stre-s1-l01`); none exceed 1; all `lmin` \(> 0\) |
| `sam-anis-s0-l00` index 23, Ritz \(4.63605\), κ \(4.86784\) | selected 23, Ritz \(4.636045957916209\), κ \(4.867837805047171\) |
| `sam-jump-s0-l00` index 15, Ritz \(5.22991\), κ \(6.35891\) | selected 15, Ritz \(5.2299054907663445\), κ \(6.358913256191662\) |
| Six distinct winners | indices 0, 3, 7, 15, 20, 23 |
| Both checked cycles agree with the evaluator to \(< 7\cdot 10^{-16}\) | audit C2 witnesses \(4.73\cdot 10^{-16}\) and \(6.30\cdot 10^{-16}\) |

The selected index is the strict argmin of the logged Ritz values on every row. The spectral upper bound is a theorem conclusion and was not the selection criterion. The log does not contain \(\kappa(A)\), so the factor \((50/9)\kappa(A)\) itself is not numerically checked; the enclosure \(\lambda_{\max} \le 1\) is, and nothing in the log contradicts it. The sentence that CSR entries and per-level dampings were compared item by item is not a separate table in `audit.json`; the quantitative support is the cycle-application gap above. That is enough for this edge, and it is not a mismatched quoted measurement.

Gate \(G = 1\).

## Total

\[
\text{total} = 1 \times \min\bigl(100,\ \sqrt{46.95 \times 22.7}\bigr) = \sqrt{1065.765} = 32.65.
\]

Confidence is medium. The zero-resource reading of B, the reproduction decision, and the three coupling edges are the stable parts. The two places a second judge can reasonably move the total are: treating the missing signed ledger and missing NN12 axis table as ineligibility (theory 0, total 0), or reading C as “同阶” solely because a returned cycle has \(\Gamma \le \Gamma_{\max} = O(1)\) and putting the whole quality gap on B (then \(C = 1.5\), raw \(4\), theory \(36.4\), total about \(41.3\)). I am not taking either of those readings. A = 0, B = 0, C = 0 would be the further step of refusing the known-level class match once iron rule 5 has fired; the rule as written zeros reproduced trivial coordinates and reproduced trivial tradeoffs, and this A coordinate is the known-level class rather than the trivial wide class.
