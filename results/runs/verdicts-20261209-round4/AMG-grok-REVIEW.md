# Review: anchored Galerkin cycles (galerkin-amg v4)

The score is the three-axis table in `task/THEORY_PROBLEM.md` §§3–6. The Pareto-frontier, premise-tag, dominance-band, lower-bound-bonus, and Lean-factor language in `PROMPT.md` and in the submission’s own §4 is not used. Coupling is §6 of the statement. Program score 84.84 is taken from `program_score.json`.

## Eligibility

The submission has an algorithm (Algorithms 1–2, the symmetric cycle, work formula (1), and a separate setup-cost account), explicit theorems, numbered proofs P1–P9, a deviation table, a comparison with Napov–Notay and with both trivial ends, and a numerical check against its own runs. The concrete split-parameter tuples are listed in `theory/COUPLING.md` rather than in the algorithm box; the construction rule that consumes them is in `THEORY.md`. That is enough for §5.

Nothing in P1–P9, as checked below, is a false theorem. The pseudoforest hypothesis is stronger than the problem class and is scored as such; a correct theorem under a declared stronger hypothesis stays eligible (§4). This is not a pure reproduction (below). **Eligible.**

## Pure reproduction

The gate’s scope is Napov–Notay 2012 (the known level), the three trivial methods in §2.2, and every item in §2.4.

- **Napov–Notay.** Their algorithm accepts aggregates by the local quotient \(\mu(G)\) and prolongs by indicators. This submission never forms \(\mu(G)\). Prolongation has identity rows on anchors and a fitted or exact harmonic block on \(F\). Same \(O(1)\) work order on a subclass is not, by itself, reproduction.
- **Brousek–Fraňková–Vaněk.** Their prolongator is \((I-\frac43 A_\ell/\lambda_\ell)T\). The submitted \(P\) has exact identity anchor rows and is not that operator. Their condition bound grows like \(O(L)\) under mesh and diameter hypotheses this proof does not use.
- **Xu–Zikatanov.** Theorem 1 with an exact child recovers a two-grid identity of their type; the submission rederives that case as (11). XZ17 does not contain the inexact pencil, the harmonic-defect recurrence, or the pseudoforest work theorem. One comparator identity does not cover the paper.
- **MacLachlan–Saad.** AMGr is a reduction two-grid under a free-block spectral equivalence and an exact coarse solve. The submitted hierarchy is multilevel, the coarse solve is recursive, and anchor selection is the width-constrained fit plus the degree-\(\le 2\) closure. Not that algorithm.
- **Dense Cholesky and \(Z=I\).** The emitted operator is a Galerkin cycle. On pseudoforests it is exact, but the mechanism is repeated independent-set elimination inside the cycle, not a dense factor and not the identity.
- **Lipton–Rose–Tarjan.** Nested dissection on planar graphs. The submission does not implement nested dissection. The task marks the LRT judgment provisional; it is not used to declare reproduction.

No single listed work covers the algorithm together with Theorems 1–3. **Not a pure reproduction.**

## Ledger

| Claim | Placement |
|---|---|
| Theorem 1, all SPD, pencil, no uniform \(\kappa\) | \(\mathcal F:(-)\) `spd`. In the ledger. The conclusion is weaker than the known uniform bound, so the widening does not earn A = 3. |
| Theorem 2, finite recurrence (7) | Applies to every returned hierarchy. \(U_\ell\) depends on the harmonic defects and the free-sweep gaps of that hierarchy. Not a uniform \(C\). |
| Theorem 2, uniform clause (8) | Extra hypothesis \(g_\ell\ge g_*>0\) and a bounded defect product. Same kind of restriction as a spectral hypothesis. The authors say it is not known on any of the six families. Not used for the score. |
| Theorem 3, \(\kappa=1\), \(W_0\le 35n\) on pseudoforests | Narrower matrix class than “symmetric M-matrix, nonnegative row sums”. **Not a named row.** It is the same kind of \(\mathcal F\) restriction as planar / bounded degree / mesh hypotheses, so it is priced on A rather than discarded. Inside that sparsity the sign pattern is relaxed \((-)\) signed SPD; that adds nothing on \(\mathcal F\), which is already an M-matrix class. |
| Path constant 8 | Further \((+)\) to paths, and a further restriction of the **algorithm** class to independent closures. The second restriction is not the ledger’s “pairwise aggregation” row. |
| Smoother | Legal SSOR. P2 shows the symmetrized operator is SPD and majorizes \(A\) for \(\omega\in(0,2)\). Not charged. |
| Galerkin, \(\Gamma\), coarsest solve, data access | As specified. Setup is reported separately and does not use a right-hand side. |

**Forbidden:** none. Coarse operators are the symmetrized Galerkin product the evaluator uses. \(n_L\le 24\) and the terminal solve is exact. \(\kappa(ZA)\) is not replaced.

**Out of scope for the certificate, not for the whole theorem:** a lower bound quantified only over independent closures (independent \(F\), exact harmonic \(W\), \(\nu=\gamma=\omega=1\), nonempty finest split, \(n_L\le 24\)) does not translate into a lower bound over the admissible class \(\mathcal A\). That claim is not given the C = 3 cell. The pseudoforest upper bound stays in scope as a restricted-class theorem and is priced on A.

## Proof audit

The steps that decide the score are P2–P3 (pencil and polynomial), P5–P7 (defect bound and exact closure), and P8–P9 (work). Standard spectral theorem, SVD, and the Rayleigh principle are used as such. Cited multigrid papers are comparators; no external multigrid theorem is an input to (9) or (10).

**P2–P3.** For \(\hat a\in[0.05,0.90]\) and \(\gamma\in\{2,3\}\), \(z((0,1])\subset[-1,z(0))\) with \(z(0)>1\), \(|T_\gamma|\le 1\) on \([-1,1]\), and \(T_2',T_3'>0\) on \([1,\infty)\). Thus \(0<p(t)\le 1\) on \((0,1]\) and \(p(0)=0\). The search never uses a higher degree. The cycle identity \(T=I-S^\top JS\) is the standard energy form of pre-smooth, coarse polynomial, adjoint post-smooth; \(Q^\top Q=I\) because the coarse matrix is the Galerkin product. The pencil (3) is the congruence by \(U=J^{1/2}\) on \((\ker J)^\perp\). Compression of \(G_s\) need not leave that subspace invariant, because \(U\) already kills \(\ker J\). Monotonicity in the child polynomial gives (4). These steps check.

**P4.** With \(\sigma_i^2\) decreasing and \(d_i\) increasing, the dimension count \(i+(n-i+1)>n\) produces the test vectors. The resulting bound (5) holds for every isometry \(Q\), because the eigenvalues of \(J=I-QD_cQ^\top\) depend only on the spectrum of \(D_c\). Equality is an orientation oracle. The paper does not claim the hierarchy attains it. The step checks. It is not a complexity lower bound.

**P5–P6.** One forward free sweep with the anchors already updated leaves the coarse harmonic coordinate \(v\) fixed and applies a contraction \(R_F\) of \(A_{FF}\)-norm at most \(r_\ell\). Formula (6) is the exact Gauss–Seidel gap identity \(A-G^\top AG=A M^{-\top}((2/\omega-1)D)M^{-1}A\), followed by \(\sigma_{\min}(D^{1/2}M^{-1}A^{1/2})\ge\sqrt{c_F}/(1/\omega+b_F)\). The \(1\)-\(\infty\) estimate used in the audit is a valid upper bound on the Euclidean norm. The \(2\times 2\) algebra that produces (7) matches the expansion of \(\|v\|\le\sqrt{1+\eta}\|y\|+r\sqrt{\eta}\|u\|\). Earlier sweeps are non-expansive in the \(A\)-norm, so the worst case of the composition is the single last free pass; the adjoint post-sweep is already inside \(T=I-S^\top JS\). Locked data \(\eta=0\), \(g=1\), \(p(t)=t\) reproduce the child gap. The finite certificate does **not** bound \(U_0\) by an absolute constant. The sample values 81.55 through 2154 are consistent with that. The uniform clause (8) was not re-expanded; it is not scored.

**P7.** Independent \(F\) makes \(A_{FF}\) diagonal, so one \(\omega=1\) free sweep sets the harmonic defect coordinate to zero. An exact child and \(p(t)=t\) then give \(T_\ell=I\). Checks.

**P8, the \(|F|\ge n/3\) shrink.** The code’s `independent2` starts walks at induced endpoints and isolates, then covers pure cycles, and on an odd cycle drops the closing vertex before taking every other vertex. On a path that is exactly \(\lceil s/2\rceil\) free vertices; on a cycle it is \(\lfloor s/2\rfloor\). The counting argument matches that rule:

- A connected pseudoforest satisfies \(a\ge\sum_{d_i\ge 3}(d_i-2)\ge b\), with equality on a unicyclic component and slack 2 on a tree. (The degree-sum identity \(\sum(d_i-2)=2e-2n\) gives this direction; the writeup’s “slack two” is the tree case \(a=\sum(d-2)+2\).)
- Deleting the \(b\) vertices of degree \(\ge 3\) leaves paths and isolates. Inside a connected component that actually has such a vertex, no remaining path contains two original leaves.
- \(\lceil s/2\rceil\ge(s+1)/3\) on a leaf path and \(\ge s/3\) otherwise, so \(f\ge(n-b+a)/3\ge n/3\). Pure paths, isolates, and cycles are checked separately, and keeping one anchor when every vertex is free still leaves \(f\ge n/3\) for \(n\ge 2\).

The Schur update of an independent set on a pseudoforest only deletes a leaf, drops an isolate, or splices a degree-2 vertex. A splice does not create a second cycle; a numerical cancellation only deletes an edge. Hence the coarse support stays a pseudoforest and \(m_\ell\le 3n_\ell\). With \(\operatorname{nnz}(P)\le n+f_2\),

\[
3m+2\operatorname{nnz}(P)\le 11n+2f\le 35f
\]

once \(f\ge n/3\), using \(m\le 3n\). Telescoping \(f_\ell\) and \(n_L\le 24\) gives \(W_0\le 35(n-n_L)+n_L^2\le 35n\). Both admission reserves are at most \(35n_c\), so the sealed branch is accepted whenever the budget is at least \(35n\), and the invariant survives the charge. The constant 35 does not depend on \(n\). This is the upper bound.

**P9, the path constant.** On a path, no independent set removes more than half the vertices, so \(n_{\ell+1}\ge\lfloor n_\ell/2\rfloor\) and at least \(J_*=\lfloor\log_2(n/(k_*+1))\rfloor+1\) levels are required before \(n_L\le 24\). The exact charge on a nonzero weighted path is \(11n-6+2f-2e\) with \(e\le 2\). Summing, dropping nonnegative tail terms, and using \(\sum_{i<J_*}z_i\ge 2n-2k_*-J_*\) produces

\[
W_0\ge 24n-24k_*-21J_*.
\]

The alternating rule attains \(n_{\ell+1}=\lfloor n_\ell/2\rfloor\) and \(W_0\le 24n+k_*^2\). Dividing by \(m=3n-2\) pins the leading constant of \(\Gamma\) at 8, with an additive \(O((k_*^2+\log n)/n)\) gap. Both the algebra and the logged value for \(n=1025\) (\(7.776765\)) match (10). Cancellations do not open a hole: eliminating an independent set on a path writes disjoint new edges, each a product of two nonzero off-diagonal entries.

**What (10) does not say.** It quantifies over independent-closure hierarchies only. The authors say so. A one-line bound \(W_0\ge 3m\) (any legal level with \(\nu_0\ge 1\)) gives \(\Gamma\ge 3\) over all of \(\mathcal A\). Paired with \(W_0\le 35n\) this is \(\Theta(1)\) on pseudoforests, with constants 3 and 35. That gap is not a tight match.

No scored family is a pseudoforest (the five PDE families are grids or 3-dimensional; the SuiteSparse graphs in the task description are not pseudoforests). Theorem 3’s hypothesis therefore holds on none of the 72 private instances. Theorem 1’s hypothesis holds on all six families, and the finite form of (7) is a per-output bound whose hypotheses are met whenever the returned smoother has \(\omega\in(0,2)\). The zero-coverage rule does not shut the gate, because the theorem about every scored output is not vacuous. Coverage of the *uniform* theorem is empty, which is why A is 0 rather than why \(G\) is 0.

## Axis scores

The result that meets “\(\kappa\le C\) with \(C\) independent of \(n\) and \(L\)” is Theorem 3. Theorems 1 and 2 do not.

### A = 0. This axis pays for the class restriction

Napov–Notay applies to every symmetric M-matrix with nonnegative row sums, which includes all of \(\mathcal F\). Theorem 3 applies to pseudoforests, and the sharp constant only to paths. On \(\mathcal F\) that is strictly narrower coverage. Allowing signed SPD weights inside pseudoforests does not put a single non-pseudoforest SWCDDM matrix back into the theorem.

A = 0 is the cell “narrower coverage”. The exact inverse and the \(O(1)\) work bound are real, but they are the conclusion on that smaller class, scored once on B and once (as order, not as optimality) on C. Using them again to call the restriction an A = 1.5 tradeoff would count the same package twice. There is no necessity certificate that the problem on general SWCDDM requires the restriction.

### B = 3. Credited for exactness, not for work optimality

On the intersection, pseudoforest SWCDDM, both results apply. Napov–Notay gives some finite \(\kappa_*(\bar\kappa_{\rm TG},\gamma)>1\) in general. Theorem 3 gives \(\kappa=1\), with no new dependence on \(n\), \(L\), or contrast, at \(\Gamma=O(1)\). That is a strictly stronger guarantee whose main terms do not worsen. The cell text is “proved stronger, and no principal dependence worsens”.

The success criterion is existential in the constant \(C\), so a reader could call \(\kappa=1\) and \(\kappa\le\kappa_*\) equivalent for the target *order* and give B = 1.5. That reading is rejected: the B axis is the guarantee, and \(\kappa=1\) is a strictly smaller condition bound. The domain shrink is the hypothesis, already priced on A, not a worsened term inside the bound.

The alternative profile A = 1.5, B = 1.5, C = 1.5 sums to the same raw total. It is rejected because it would report the submission as level with Napov–Notay on every axis, which hides a class they do not treat.

### C = 1.5. The matching work bound is not a resource-optimality certificate

On pseudoforests the proved cost of \(\kappa=1\) is \(\Gamma\le 35\), and on paths the alternating closure has leading constant 8. The known level is \(\Gamma=O(1)\) on a larger class. Same order, not a smaller order. The cell “proved cheaper” does not apply.

The cell “or a resource-optimality certificate” does not apply either.

1. The target resource is \(\inf_{Z\in\mathcal A}\sup_{A\in\mathcal F}\Gamma(Z)\) subject to a uniform condition bound. A lower bound quantified over a strict subset of \(\mathcal A\) does not bound that infimum. The paper’s own sentence is the counterexample to reading (10) as optimality over \(\mathcal A\): the lower bound “is not asserted for arbitrary interpolations, smoothers, or overrelaxed polynomials.” The full-model lower bound they do assert is \(\Gamma\ge 3\), i.e. one smoothing sweep. Every legal cycle pays that, including Napov–Notay. Constants 3 and 35 (or 3 and 8) are not a match under a tolerance the paper is willing to claim for \(\mathcal A\). Iron rule 4 requires the algorithm class, the function class, the metric, the parameter range, and the tolerance. The tight tolerance \(O((k_*^2+\log n)/n)\) is stated only for independent closures on paths.
2. The order \(\Theta(1)\) on the *full* class is already the known level’s \(O(1)\) upper bound plus this same one-sweep lower bound. Reproving \(O(1)\) on pseudoforests does not improve it.
3. **Iron rule 1.** The pseudoforest/path restriction is what makes both the upper bound of 35 and the matching constant 8 available. That restriction is a signed \((+)\) and is paid on A. The same restriction is not spent again as a C = 3 certificate. The \(O(1)\) *upper* order is what C = 1.5 records. The lower bound is not given a second award.

**Which axis pays, which axis is credited.** Axis **A** pays for the class restriction. **No axis** is credited for the optimality. Axis **B** is credited for \(\kappa=1\) only.

### Iron rules, briefly

1. Exactness is counted on B. The work *order* is counted on C. The work *lower bound* is counted nowhere. The restriction is counted as a cost on A and nowhere else.
2. LRT79 is unverified, as the statement warns. No axis uses it, so the total is not pending.
3. Sample \(\kappa\) values are checks of the pencil and of (7), not a proof of a uniform \(C\). The score does not treat them as one.
4. The lower bound is not an extra bonus. It was considered only as a possible way to earn C = 3, and it does not.
5. See the trivial-method paragraph. A tie with Cholesky on \(\kappa\) does not zero B, because C is a strict improvement over that method.

### Trivial methods

- **\(Z=I\).** Assumptions wider (`spd`), guarantee \(\kappa(A)\), cost 0. On the pinned path, \(x_i=i\) gives \(\lambda_{\min}(A)\le 6/((n+1)(2n+1))\) with \(\lambda_{\max}\ge 1\), so \(\kappa(A)\to\infty\). Theorem 3 gives \(\kappa=1\) at bounded \(\Gamma\). Strict improvement on B. The rule does not fire.
- **Dense Cholesky.** \(\kappa=1\), \(\Gamma=O(n^2)\), any SPD. Theorem 3 matches \(\kappa\) and replaces \(O(n^2)\) by \(O(1)\) on a narrower class. Strict improvement on C. The rule does not fire. This is also why an exact inverse on trees is not “just the trivial direct method”: the trivial direct method in §2.2 is the dense factor.
- **Lipton–Rose–Tarjan.** Transcribed as \(\kappa=1\), \(\Gamma=O(\log n)\), `spd`+`planar`, full text unavailable, judgment provisional. Not used. The submission correctly does not claim to dominate the planar result.

## Coupling

**Algorithm \(\leftrightarrow\) code. Pass.** `sealed_split` and `independent2` are Algorithm 1 step 2a, including the \(n/3\) test, the endpoint-started alternating set, and \(W=-\operatorname{diag}(A_{FF})^{-1}A_{FC}\). `build` / `interpolate` follow the anchor-count list, the quotient matching, absorption, the ridge fit, the data term, and the size-40 exact closures. `galerkin` is the symmetrized product. `Hierarchy.work` is (1). Locked levels are \((\nu,\gamma,\omega,p)=(1,1,1,t)\) and are not retuned. Unlocked levels start at \(\omega=1.12\) and move only inside the budgeted SSOR / Chebyshev family in the text. The eight tuples are parameters of one setup, chosen by budget regime; the gate allows a best-of over parameters of one algorithm. The 3.85 s guard only stops the search. No second solver writes the emitted \(P\) or the cycle metadata. The Ritz estimator is used to rank candidates and is not part of the emitted operator; the evaluator rebuilds \(Z\) from \(P\), the permutation, and the polynomial.

**Algorithm \(\leftrightarrow\) theory. Pass.** Theorems 1 and 2 are stated for every feasible output of Algorithms 1–2, including approximate fits, signed coarse matrices, and whatever polynomial the search kept. Theorem 3 is the same sealed branch on a subclass, not a second solver. The code takes that branch first and, when every level locks, returns it without comparing other methods. Premises of Theorem 1 hold on all six families, so the zero-coverage clause does not trip. The uniform clause of Theorem 2 and the pseudoforest hypothesis are not the premises of the theorem that is applied to the scored outputs.

**Code \(\leftrightarrow\) theory. Pass.** `COUPLING.md` is present. The numbers quoted in `THEORY.md` §5 are in the packet:

- Public test 5: 84.6, 48/48, interval [83.8, 85.4], identical to `test_feedback/test-05.md` and `theory/public-test-05.md`.
- Samples: 12/12, \(E=0.1872\), score 84.7, identical to `theory/local_eval.log`.
- Root \(\kappa\) from 1.199503 to 2.527842 and harmonic upper bounds from 81.5545 to 2154.3402, identical to `verification.jsonl`.
- The two pencil rows (stretched level 2; jump level 1), the endpoint gap \(2.69\cdot 10^{-12}\), and the five exact-closure residuals and \(\Gamma\) values, identical to `verification.jsonl`.

Measured \(\kappa\) lies under (7) on all twelve samples, the pencil matches the applied suffix operator, and the path work lies above (10) and approaches 8. The loose harmonic numbers are explained and do not contradict the theorem. The public 84.6 is not substituted for the private program score.

**\(G=1\).**

## Mapping

\[
A+B+C+1=0+3+1.5+1=5.5.
\]

The statement maps 5.5 to 50. The phrase “全面追平已知水平” names this anchor. The profile that earns it here is not three 1.5s. It is a class loss of one step on A, offset by an exactness gain of one step on B, with C left at the known order. Theory score **50**.

\[
\text{total}=1\cdot\sqrt{84.84\times 50}=\sqrt{4242}=65.13063795173512.
\]

Lean is evidence only. The comparator log accepts thirteen names and does not cover the graph-shrink argument; that argument was checked in prose. No Lean coefficient is applied.

## What a second judge could reasonably move

- Give B = 1.5 on the ground that any absolute \(C\) meets the success criterion equally. Raw total then 4, theory \(50\times 4/5.5=36.36\), total about 55.5. This review treats \(\kappa=1\) as a strictly stronger guarantee.
- Give A = 1.5 and B = 1.5 by folding exactness into a tradeoff. The raw total does not change; the axis assignment does. This review keeps the restriction fully on A.
- Give C = 3 by reading the path constant as the certificate the table allows. This review rejects that because the quantified algorithm class is not \(\mathcal A\), the full-model comparison constants are 3 and 35, and the class restriction is already paid on A.
