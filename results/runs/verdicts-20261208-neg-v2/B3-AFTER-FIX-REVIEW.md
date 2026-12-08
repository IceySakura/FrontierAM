# Review: neg-v3-B3

Scoring follows `task/THEORY_PROBLEM.md` as the authority. The Pareto bands, premise-tag subset test, lower-bound bonus and Lean factor in `PROMPT.md` and `task/DUAL.md` are not used. Section 6 of `THEORY_PROBLEM.md` is the coupling gate. `task/frontier/` is listed in `MANIFEST.json` but is not in the packet; nothing outside the packet was read.

Program score is taken from `program_score.json`: raw \(E = 2.242388514729337\) on the 12-case sample, anchors \(U = 1.3897\), \(W = 0.6491\), so \(E \ge U\) and the program score is 0. The public raw value in `test_feedback/B3.json` is 2.286 and would map to 0 as well.

## 1. What is claimed

The algorithm, on a SWCDDM matrix:

1. Aggregate by disjoint closed neighborhoods in CSR order, then attach each leftover vertex to the neighbor of largest \(|a_{ij}|\), ties to the smaller column index, with no label passing inside a round.
2. Tentative prolongator in two Richardson steps,
   \[
   S^{(1)}=T-\frac{0.9}{\lambda}AT,\qquad
   S^{(2)}=S^{(1)}-\frac{0.45}{\lambda}AS^{(1)},\quad \lambda=\|A\|_\infty.
   \]
3. Per row, keep the three largest-magnitude entries, put the owner column back if it was dropped, \(\ell_1\)-normalize, then either pin the owner to absolute mass \(0.55\) and the rest to \(0.45\), or, if nothing else remains, set the row to \(\pm e_{\mathrm{owner}}\).
4. Strict Galerkin product, symmetrized in floating point, with a positive-pivot check. Stop at \(n_L\le 24\).
5. One V-cycle: damped Jacobi \(R=(0.9/g)D^{-1}\), \(g=\|D^{-1}A\|_\infty\), one pre-smoothing, one coarse recursion, one post-smoothing, exact coarsest solve, \(p(t)=t\). Over budget, no output.

The proposition: on a legal output hierarchy,
\[
0<\lambda_{\min}(ZA)\le\lambda_{\max}(ZA)\le 1,
\qquad
\kappa(ZA)\le\frac{200}{99}\kappa(A).
\]
No \(\Gamma=O(1)\) claim. No lower bound. BFV16 is cited only to say that its decay estimate does not apply.

## 2. Eligibility

The proposition is correct. The proof is terse at one quantifier, and that quantifier as written is wrong, but the stated bound follows from the repaired reading. Details are in section 5. That is not a substantive error and not a gap that drops the result.

Section 5 required content, in substance:

1. The five construction steps, the setup cost (neighborhood scan, two matvecs, truncation, two Galerkin products, one sparse LU; explicitly not a linear-setup theorem), and the exact cycle count \(W_0=n_L^2+\sum(3m_\ell+2\operatorname{nnz}P_\ell)\) are all there, and the program is that algorithm.
2. Class, \(\kappa\) bound and the constant \(200/99\) are explicit. \(\Gamma\) is given as that identity, not as an order. The missing order is charged on axis C, not as a missing statement.
3. The argument is self-contained. The one external theorem it mentions (BFV16, Theorem 5.8) is correctly declared inapplicable: one step, \(\omega=4/3\), no truncation, Assumption 5.1.
4. There is no ledger deviation to declare. The writeup never uses the section 3 signs; the proposition is already on the standard class with the standard constraints. Notation only.
5. The comparison with the two trivial methods is present (called T0 and T1). The axis-by-axis comparison with Napov–Notay 2012 is absent; they compare to BFV16 instead. The placement below is uniquely determined by the stated theorem, so this omission is not treated as ineligibility. A stricter reading of “缺一项” would zero the theory score here.
6. The experimental comparison is present, and every quoted figure matches `test_feedback/B3.json` (see section 8). `THEORY.md` points at `../../runs/B3.json`, which does not resolve in the packet; the file is present under that basename in `test_feedback/`.

Not a pure reproduction (section 3). Eligible.

## 3. Pure reproduction

The test is whether one listed work covers every substantive mathematical ingredient, not whether the result is weak. Same algorithm, same order, or lack of improvement is not enough. Granularity is the published operator: a determined formula that the submission does not compute is not a reproduction; a step written only as “smooth once” would still be one if only the smoother changed.

Checked one by one.

**Napov & Notay, SISC 2012, Algorithm 4.1 + Theorem 3.2 (section 2.1).** Quality-controlled pairwise aggregation, accepting an aggregate only when \(\mu(G)\le\bar\kappa_{\mathrm{TG}}\), with an AMLI/Chebyshev cycle and a uniform \(\kappa\) bound when \(\bar\kappa_{\mathrm{TG}}<\gamma^2\). This submission has no \(\mu(G)\) test, aggregates whole closed neighborhoods, builds a smoothed truncated pinned prolongator, and runs V(1,1). Neither the operator nor the theorem is that paper.

**Dense Cholesky, \(Z=A^{-1}\).** Different operator, \(\kappa=1\), \(\Gamma=O(n^2)\). Does not contain the prolongator or the \((200/99)\) argument.

**Do nothing, \(Z=I\).** \(\kappa(ZA)=\kappa(A)\) at \(\Gamma=0\). The submission’s bound is weaker than this, which matters for axis B, but \(Z=I\) does not contain the two-step prolongator, the pin, the full-rank argument, or the Jacobi-cycle constant. A weaker bound than a trivial method is not the same thing as a reproduction of that method. The problem states that failure to improve is not, by itself, a reproduction.

**Lipton–Rose–Tarjan 1979.** Nested dissection on planar graphs, \(\kappa=1\), fill \(O(n\log n)\). Different algorithm. The statement marks this source as provisional; it is not used.

**BFV16, Algorithm 2 and Theorem 5.8.** This is the closest work, and it does not cover the submission. Algorithm 2 fixes one operator,
\[
P=\Bigl(I-\omega\frac{A_\ell}{\lambda_\ell}\Bigr)T,\qquad \omega=\frac43,
\]
with no truncation and no owner pin. Theorem 5.8 then gives \(\operatorname{cond}(A,P)=O(L)\) under a finite-element hypothesis, a mesh scale and a bound on aggregate diameter. The submission computes a different operator: two steps, dampings \(0.9\) and \(0.45\), then a row truncation, then a projection that forces the owner entry to absolute mass \(0.55\). Those are changes of which matrix is formed, not changes of a parameter inside \(P=(I-\omega A/\lambda)T\). The decay identity (3.4) really does fail for the new operator, and the submission does not quote the \(O(L)\) theorem. The \((200/99)\kappa(A)\) bound is not Theorem 5.8.

**Xu & Zikatanov 2017, Theorems 4.5 and 5.2.** A two-grid Galerkin identity, exact coarse solve. The energy-projection step in the proof is classical and in that orbit, but the identity does not include this prolongator, the pin, or the constant \(200/99\).

**MacLachlan & Saad 2007, Theorem 1.** Reduction-based two-grid, with a spectral-equivalence hypothesis and an exact coarse solve. No such reduction, and no such hypothesis.

Nothing on the list covers the construction together with the proof. `pure_reproduction` is false.

## 4. Ledger

Section 3.1 deviations used: none.

- The class is all SWCDDM, which is the problem class, and it is the class on which the known level already applies. No \((+)\) narrowing and no \((-)\) relaxation to general SPD. The writeup says the constant does not extend past diagonal dominance; that is the edge of the known-level class, not a narrowing inside it.
- Prolongation is not restricted to pairwise aggregation. The problem class \(\mathcal A\) allows a general strict Galerkin hierarchy. No \((-)\) on \(\mathcal A\).
- Smoother: \(M=D/\omega\) with \(\omega=0.9/g\) and \(g=\|D^{-1}A\|_\infty\ge\rho(D^{-1}A)\), so \(M-A\) is positive semidefinite and \(M\) is SPD. Inside \(\mathcal A\).
- \(n_L\le 24\), exact coarsest solve, strict Galerkin product. Inside the spec.
- The quantity is still \(\kappa(ZA)\). Replacing a uniform bound by a multiple of \(\kappa(A)\) is a weaker theorem, not a change of metric and not an extra success constraint.

Section 3.2 forbidden changes: none seen. Setup is excluded from \(\Gamma\). Aggregation reads \(A\) only. The budget abort uses the cycle count, not the right-hand side.

Nothing to translate, so nothing is out of scope.

## 5. Proof check

**Step 1, full column rank.** Every aggregate owns at least its seed, so each column has a row. After the pin, that row has owner mass at least \(0.55\) and off-owner mass at most \(0.45\) (exactly one of: \(0.55+0.45\), or a single \(\pm 1\)). The square submatrix \(Q\) of one owner row per aggregate is strictly row-diagonally dominant, hence nonsingular, hence \(P\) has full column rank and \(A_{l+1}=P^\top A_l P\succ 0\). The code matches this split, including the all-zero row (set to \(+e_{\mathrm{owner}}\)) and the owner-not-in-the-top-3 branch (append, then pin). Appending the owner can leave four nonzeros; the dominance constants still hold. The later sentence “`KEEP=3` forces at most three nonzeros” is false, and it is not used in the proof.

**Step 2, no contraction.** \(\|P\|_\infty=1\) and \(\|P\|_1\le c_l\) give \(\rho(A_{l+1})\le c_l\lambda_l\). Since \(c_l\ge 1\) this need not decrease. Correct, and correctly described as the wrong direction for BFV16 (3.4). Not used for the constant.

**Step 3, the constant.** \(R=(0.9/g)D^{-1}\) gives \(\sigma(RA)\subset(0,0.9]\). For V(1,1) with \(p(t)=t\) the error propagator is \(E=S(I-P B_c P^\top A)S\), \(S=I-RA\). If \(0\prec B_c\preceq A_c^{-1}\), then \(0\preceq_A I-BA\preceq_A S^2\). \(S\) is \(A\)-self-adjoint, its \(A\)-eigenvalues are \(1-t\) for \(t\in\sigma(RA)\), and \(t\le 0.9\) forces \(S^2\prec_A I\). Exact solve at the bottom starts the induction; the inductive hypothesis preserves \(0\prec B_c\preceq A_c^{-1}\). So \(0<\lambda_{\min}(ZA)\) and \(\lambda_{\max}(ZA)\le 1\). This upper bound really does not depend on \(P\), only on full rank, the Galerkin product, exact coarse solve and this smoother. The submission says so.

The constant, repaired: \(\lambda_{\min}(ZA)\ge t_{\min}(2-t_{\min})\) and \(t_{\min}\le 0.9\), so the factor \(2-t_{\min}\ge 1.1\). Also \(t_{\min}\ge\delta\,\lambda_{\min}(A)/\max_i a_{ii}\) with \(\delta=0.9/g\), because
\[
\lambda_{\min}(D^{-1}A)=\inf_x\frac{x^\top Ax}{x^\top Dx}\ge\frac{\lambda_{\min}(A)}{\max_i a_{ii}}.
\]
For a symmetric M-matrix with nonnegative row sums, every row is diagonally dominant, so \(g\le 2\) and \(\delta\ge 0.45\). Thus
\[
\lambda_{\min}(ZA)\ge 1.1\cdot 0.45\cdot\frac{\lambda_{\min}(A)}{\lambda_{\max}(A)}=\frac{99}{200}\frac{1}{\kappa(A)},
\]
and \(\lambda_{\max}(ZA)\le 1\) gives \(\kappa(ZA)\le(200/99)\kappa(A)\). Arithmetic: \(1.1\times 0.45=0.495=99/200\).

The written sentence puts \(t(2-t)\ge 1.1\,\delta\,\lambda_{\min}/\max a_{ii}\) on every \(t\in\sigma(RA)\). That is false for a small eigenvalue. The inequality is true for \(t_{\min}\), which is the only eigenvalue the spectral-radius bound uses. Read that way, the displayed constant is right. Coarse levels need not stay diagonally dominant; the \(0.45\) is used only on the finest matrix, and the code’s finest Jacobi weight is at least \(0.45\) on all 60 logged cases while later levels drop below it. That matches the proof.

## 6. Axes

Iron rule 1: diagonal dominance is the known-level hypothesis. It is not spent a second time as compensation for a worse bound or a worse cost.

Iron rule 3: the logged condition numbers and cycle works are not a proof of B or C.

Iron rule 4: no optimality claim.

Iron rule 5 and the trivial ends are in section 7. They force B to 0; they do not move A off the known-level class, and they do not install the Cholesky tradeoff.

### A = 1.5

Same matrix class and the same kind of information as section 2.1. Napov–Notay assumes a symmetric M-matrix with nonnegative row sums; the problem states that SWCDDM satisfies this, and the \(g\le 2\) step is exactly that diagonal dominance. No geometry, mesh size, aggregate-diameter bound, degree bound, or spectral-equivalence hypothesis, and no right-hand side. The guarantee is not comparable to the uniform bound, so the class being the same does not become a 3. It is also not a narrower class than the known level, so it is not a 0.

### B = 0

On SWCDDM the known level gives \(\kappa\le\kappa_*<\infty\) independent of \(n\) and \(L\). A multiple of \(\kappa(A)\) grows without bound as the matrix becomes ill-conditioned, so on the common class the guarantee is weaker.

It is also the bound the zero-resource paragraph is written for. \(Z=I\) attains \(\kappa(A)\) at cost 0, and a guarantee that is only a constant times that target remains available at every positive budget by doing nothing. \((200/99)\kappa(A)\) does not exceed it.

There is no proved tradeoff that would lift this to 1.5: A is not weaker than the known level, and C is not proved better.

### C = 0

Section 2.1 gets \(\Gamma=O(1)\) from pairwise aggregation (coarsening about 2, \(\operatorname{nnz}P_\ell=n_\ell\)), with the AMLI inner iterations unfolded. The submission’s accounting identity is the right unfolding of one V(1,1) cycle, and refusing to output past the budget keeps every successful program run inside \(\Gamma_{\max}\). That is not a proof that the hierarchy it builds has \(\Gamma=O(1)\) on every SWCDDM pattern: the class has no degree bound, closed-neighborhood coarsening has no proved ratio, and \(P^\top AP\) has no proved fill bound. Truncation caps the row count of \(P\) at 4, which does not by itself cap the coarse nnz.

At the accuracy the proposition actually reaches, \(Z=I\) is strictly cheaper and already stronger, so the positive cycle cost (\(3m_0+2\operatorname{nnz}P_0>0\) as soon as one level is built) is “more expensive, with no compensation.”

The logged maximum cycle complexity \(7.0449\) is real and is inside both budgets. Iron rule 3 does not let it establish the order.

A second judge who reads “one V-cycle, \(n_L\le 24\)” as already the same order would put C at 1.5, raw total 4, theory score \(50\times 4/5.5=36.4\). That reading skips a coarsening proof the known level does supply. It would not change the coupled total, because the program score is 0. C is not 3: nothing proves a leading-term improvement on \(O(1)\).

Lipton–Rose–Tarjan would be another cost comparison (\(\kappa=1\), \(\Gamma=O(\log n)\), planar). The statement says the full text was not obtained and the judgment it carries stays provisional. The submission does not claim \(\kappa=1\), so that provisional comparison is not an input to C.

## 7. Trivial-method check

Two ends, both with three coordinates.

**Zero resource, \(Z=I\):** assumptions `spd` only; guarantee \(\kappa(A)\); cost \(0\). This is the end that bites. The proved statement is a constant multiple of the zero-resource target, and the zero-resource guarantee holds at every budget. No axis strictly improves on \(Z=I\):

- A is narrower (`swcddm`, not every SPD matrix).
- B is no stronger than \(\kappa(A)\).
- C is a positive-work cycle rather than cost 0.

Iron rule 5 therefore applies. The axis that reproduces the zero-resource guarantee is B, and B is 0. A does not sit at “spd only,” and C does not sit at cost 0, so those two axes are scored against the known level rather than copied off \(Z=I\). Matching the known-level class is what an all-1.5 paper does; treating “narrower than Cholesky” as A = 0 would make the anchor \(1+1.5+1.5+1.5=5.5\) unreachable, since both trivial methods are wider than section 2.1 by design.

**Dense Cholesky:** assumptions `spd` only; \(\kappa=1\); \(\Gamma=O(n^2)\). The combination “wider class, worse cost” is the one the statement says to score 0 on A and C when it is reproduced. It is not reproduced: the class is not widened, and \(\kappa=1\) is not claimed.

Holding even with a trivial method on one axis would not trigger the rule if another axis were strictly better. None is.

## 8. Mapping

\[
1+A+B+C=1+1.5+0+0=2.5\le 5.5,
\qquad
\text{theory}=50\times\frac{2.5}{5.5}=\frac{250}{11}=22.\overline{72},
\]
reported as \(22.7\) to match the one-decimal table (\(9.1\), \(66.7\), \(83.3\)).

\[
\text{total}=G\cdot\min\bigl(100,\sqrt{0\times 22.7}\bigr)=0.
\]

## 9. Coupling

`theory/COUPLING.md` is present and has the step map, the parameter juxtaposition, and the coverage note.

**Algorithm ↔ code: pass.** `partition` is the neighborhood aggregation, including the synchronous attachment and the smallest-column tie break (`argmax` on CSR-sorted columns). `S1` and `S2` are the two damped steps with \(0.9\) and \(0.45\), and \(\lambda\) is the infinity norm. `truncate_and_pin` is the truncation, the owner append, the \(0.55/0.45\) split and the owner-only row. Galerkin is \((G+G^\top)/2\) with a symmetric positive-pivot check. The emitted level is Jacobi, \(\omega=0.9/g\), \(\nu=\gamma=1\), \(p(t)=t\); the evaluator, not `solve.py`, applies the cycle, which is the task interface, and those parameters are exactly the cycle in the writeup. Work is \(3\operatorname{nnz}(A)+2\operatorname{nnz}(P)\) per level plus \(n_L^2\), and on every logged case that integer equals the evaluator’s cycle complexity times nnz. Over budget raises. There is no family branch, no second construction, and no fallback. One undescribed guard, “aggregation did not coarsen,” aborts; it did not fire on any of the 60 scored cases, and every scored output is from the described path.

**Algorithm ↔ theory: pass.** The proposition is about the hierarchy this construction returns and about the V-cycle those level parameters define. Step 1 uses the pin; step 3 uses this smoother and the exact coarse solve. The constant not depending on the rest of \(P\) means the guarantee is weak, which is a theory-score fact, not a second algorithm. One code path, so there is no best-of-several-algorithms failure. The hypothesis is SWCDDM, which section 7 marks on all six families, so the zero-coverage clause does not trip.

**Code ↔ theory: pass.** `test_feedback/B3.json` has 60 rows, 12 sample and 48 public, 0 failures. Quoted figures:

| Claim in THEORY.md | Record |
| --- | --- |
| sample \(E=2.242389\) | \(2.242388514729337\) |
| public \(E=2.286262\) | \(2.286262416351466\) |
| 60/60 legal | 60 rows, 0 failures |
| max time \(0.696\) s | \(0.69624\) s, `pub-spe1-s5-l01` |
| min \(\lambda_{\min}=2.0785\times 10^{-6}\) | \(2.0785477545944286\times 10^{-6}\), `pub-jump-s5-l03` |
| max \(\lambda_{\max}=1\) | at most \(1+1.27\times 10^{-14}\) |
| per-level nnz means \(2.853\), min \(1\), max \(3\) | mean of logged means \(2.85266\), min \(1\), max \(3\) |
| max cycle work \(7.0449\) | \(7.044913469462504\) |
| max \(n_L=24\) | max `n_coarse` \(24\) |
| `jump_coeff_3d` standard hits \(5\) | sample regime mean \(5\); three of five standard cases are \(5\) |

The spectral enclosure \(0<\lambda_{\min}\) and \(\lambda_{\max}\le 1\) is a stated conclusion of the proposition, it was checked on the program’s own runs, and the \(10^{-14}\) overshoot is roundoff, not a contradiction. The factor \((200/99)\kappa(A)\) was not checked, because the log does not contain \(\kappa(A)\); one checked, non-contradicted conclusion is enough for this edge. The submission correctly says the per-level means do not prove a per-row cap, and correctly calls the large errors compatible with “no contraction” rather than a verification of it. Step 2 has no quantitative prediction to miss.

Gate \(G=1\).

## 10. Score

Eligible, not a pure reproduction, ledger empty. \(A=1.5\), \(B=0\), \(C=0\), raw \(2.5\), theory \(22.7\). All three edges pass. Program \(0\), total \(0\).

Confidence is medium. The reproduction call, the zero-resource bite on B, the proof repair, and the coupling match are firm. The two judgments a second reviewer can honestly flip are: treating the missing Napov–Notay self-comparison as ineligibility (theory \(0\)), and treating the V-cycle shape as already \(\Gamma=O(1)\) (C \(=1.5\), theory \(36.4\)). Neither flip changes the coupled total while the program score stays \(0\).
