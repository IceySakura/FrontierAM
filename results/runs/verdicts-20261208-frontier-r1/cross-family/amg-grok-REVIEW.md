# Review: anchored harmonic compression (galerkin-amg v4)

Program score is taken as given: **88.61 / 100** (raw error 0.14783, anchors U = 1.3897, W = 0.6491). Nothing was re-measured.

**Verdict.** The strongest valid theorem is equivalent to the trivial full-work endpoint T1, band **50**. Theorem 3 is a matching work threshold on one SPD family and earns the lower-bound bonus **+35**. Lean factor **1.0**. Theory score **85**. All three coupling edges pass, so

\[
\text{total} = \sqrt{88.61 \times 85} = \sqrt{7531.85} \approx 86.79.
\]

The submission asks to be scored as a dominance of F6. That dominance is real as a tag-and-objective comparison and is still only the T1 point.

## 1. What is actually proved

Three claims are on the table.

**Theorem 1** is a per-hierarchy envelope. For every returned cycle, \(B_L = A_L^{-1}\) and \(0 \prec B_\ell \preceq \chi_\ell A_\ell^{-1}\), with an explicit but instance-dependent floor \(b_\ell\) built from the harmonic defect \(\delta_\ell\) and one fine-block SOR contraction \(\rho_\ell\). The authors say, correctly, that they do not turn this into a bound independent of \(n\). At bounded work this does not beat T0's \(\operatorname{poly}(n)\), F1's \(O(1)\), or F3's \(O(L)\). It is not a frontier improvement. I did not certify the angle estimate that produces the factor \((1-\rho^2)/(1+\delta^2)\); see the unverified list. The exact tier does not need that estimate.

**Theorem 2** is unconditional exactness for the zero-load profile S2. If the cycle-work budget meets

\[
U_{\mathrm{ind}}(n) = 5\Bigl(\frac{n(n+1)(2n+1)}{6}-1\Bigr)+1,
\]

then \(Z = A^{-1}\) and \(\kappa(ZA) = 1\), with at most \(n-1\) nonterminal levels and terminal size at most \(K\). The premise is real SPD, \(n \ge 2\). No SWCDDM, geometry, quality threshold, or exact coarse solve of an unbounded coarse space is assumed. On bounded-degree matrices the normalized cost \(U_{\mathrm{ind}}/m_0\) is \(O(n^2)\), not \(O(1)\).

**Theorem 3** fixes \(K = 24\) and \(k > 24\) copies of the path with diagonal \((1,2,1)\) and off-diagonal \(-(1-\varepsilon)\), \(0 < \varepsilon \le 1/2\), after any simultaneous permutation. This matrix is SPD SWCDDM with \(m_0 = 7k\): off-diagonals are nonpositive, and the row sums are \(\varepsilon\) on leaves and \(2\varepsilon\) on centers, so it is strictly diagonally dominant. S2 returns \(\kappa = 1\) at work \(26k+3\) for \(\varepsilon \in [10^{-6},10^{-4}]\). Every legal SPD cycle in the model with smaller work has \(\kappa \ge 1/(441\varepsilon)\).

## 2. Placement against the frozen frontier

The objective is \(\kappa(ZA)\), smaller better. The resource is one cycle's work \(W_0/\operatorname{nnz}(A)\), read monotonically: a bound proved at a smaller budget remains available at every larger budget. The task budgets \(\Gamma_{\max} \in \{7.5, 14\}\) are not part of this comparison.

### Trivial endpoints

T0 is \(Z = I\), premise `{spd}`, \(\kappa(A) = \operatorname{poly}(n)\), resource 0. Theorem 2 does not touch that point. T0 does not dominate Theorem 2 either, because \(\kappa = 1\) is better than \(\operatorname{poly}(n)\) once the budget is large. Mutual non-dominance.

T1 is dense elimination, \(Z = A^{-1}\), premise `{spd}`, \(\kappa = 1\), resource \(O(n^3)\). Theorem 2 is the same statement with an explicit leading factor. Summing \(5j^2\) for every order from 2 through \(n\), and charging the terminal solve to the unused slot at size \(n_L\), is exactly \(U_{\mathrm{ind}}(n)\). That is \(\Theta(n^3)\) arithmetic in the model's own work units, the same order as forming and applying a dense factor. The frontier card says this envelope was added to T1 so that it would **not** be scored as a dominance: it is equivalent to T1, band 50, and it does not enter 55–80. The submission's own normalized \(O(n^2)\) remark is the same observation.

Equivalence, not domination, because the objective value is the same number \(\kappa = 1\) on the whole SPD class, at the same resource order. There is no resource at which Theorem 2's guaranteed \(\kappa\) is strictly smaller than T1's.

### F6 and F4, which the paper treats as the nearest points

F6 carries `{spd, exact-coarse, spectral-equiv}` and a conditional two-grid bound that is strictly above 1 when its equivalence gap is positive, at resource \(\infty\). F4 carries `{spd, exact-coarse, k-bounded}` and the identity \(\|E\|_A^2 = 1 - 1/K(V_c)\), not an algorithm and not \(\kappa = 1\).

`{spd}` is a subset of both tag sets. At every budget \(\ge U_{\mathrm{ind}}\), hence also at resource \(\infty\), Theorem 2 gives \(\kappa = 1\), which is pointwise at most F6's bound and at most the condition number read off F4, and strictly smaller whenever those bounds exceed 1. As a pure tag-and-objective comparison, Theorem 2 dominates F6 and dominates the \(O(1)\) reading of F4.

That comparison is not the score. Both ends of the axis are guarded. An exact-inverse theorem whose budget is the textbook cubic one is T1, however it is reached (here by a legal multilevel cycle rather than by a single dense factor) and however many tagged members it formally sits above. The band table then gives 50, not the 55–80 dominance band. Reproduction is not the right label either: S2 is not the pseudocode of F1, F3, or F6, and the reproduction penalty applies only when nothing is dominated. The card's instruction for this envelope is equivalence to T1.

### F1 and F3

F1 gives \(\kappa = O(1)\) at bounded work, with tags `{spd, swcddm, quality-thr, amli-deg}` and a further `tau-gt-gamma` tag on the work claim. Theorem 2 does not remove `tau-gt-gamma`, and at bounded work the submission proves no \(O(1)\) guarantee. Incomparable. F3's \(O(L)\) bound needs `{fe-origin, mesh-h, agg-diam}` and is a bounded-work statement. Same conclusion. The paper says this, and it is right.

The nearest frontier member is therefore **T1**, not F6. Premises equal. Objective-versus-resource equal on the whole SPD domain.

### Coverage

`{spd}` holds on every scored family, so the zero-coverage gate is not triggered. All six families, and all 72 private instances, are inside the premise. The pinned-path family used for Theorem 3 is a synthetic SPD SWCDDM example; it is not one of the six, and it does not have to be. The exactness theorem is what carries coverage.

No required item of section 5 is missing. The placement section argues the wrong neighbour (F6 rather than T1), but the argument, the tag vector, the family count, the optimality caveat, and the experiment section are all present. A wrong placement conclusion is a scoring disagreement, not a missing section.

## 3. Proof check

### Theorem 2

`exactBuild` is the right model of S2: independent fine set, diagonal fine block, optional scalar compression, one forward and one backward coordinate sweep, degree-one polynomial, exact terminal solve, work \((2\cdot 1+1)\operatorname{nnz}(A)+2\operatorname{nnz}(P)\) plus the child.

I checked the closed form against the recurrence `upperWork(0)=0`, `upperWork(1)=1`, `upperWork(n+2)=upperWork(n+1)+5(n+2)^2`. It equals (4). Each nonterminal level costs at most \(5n_\ell^2\) because \(\operatorname{nnz}\le n^2\) and \(\operatorname{nnz}(P)\le n^2\). Dimensions drop, so each order appears at most once. The terminal \(n_L^2\) fits in the unused \(5n_L^2\) slot, and \(n_L=1\) is the \(+1\).

Exactness, in the formal development, does not go through the \(\delta\)-estimate. With a diagonal fine block and \(\omega=1\), one fine solve is the \(A\)-orthogonal projection onto the harmonic complement. For the uncompressed mask, the Galerkin product is the Schur complement. For the compressed mask, `schur_of_cert` gives \(S = r C\) and the stored injection product is \(C\), so the polynomial scale \(1/r\) satisfies \(A_c = \sigma S\). Sandwiching the coarse correction by the two fine solves produces the zero error operator; the coarse-only sweeps sit outside that sandwich and multiply zero. So \(BA = I\) for any coarse order. That is the right reason the ordering inside the anchor block does not matter.

The code path that implements this is the one exercised by the \(k=32\) log: sizes \((96,32,1)\), injection nonzeros \((32,1)\), work 835.

### Theorem 3, upper bound

On this matrix every leaf has graph degree 1 and the center has degree 2, for any \(\varepsilon \ne 1\). The zero-load rule only considers degree \(\le \max(2,d_{\min})=2\), and those vertices are two thirds of the graph, hence more than one ninth, so every vertex is eligible. Scanning in increasing degree puts both leaves of a path before its center, under every permutation, because the degree order is independent of the global labelling. The fine set is an independent set, the center block is \(2I_k\), and each fine row meets one center. The certificate is

\[
r = 1-(1-\varepsilon)^2 = \varepsilon(2-\varepsilon).
\]

On \(\varepsilon \in [10^{-6},10^{-4}]\) one has \(r \in [10^{-6},1]\), so compression fires, \(\sigma = 1/r\), and the next matrix is \(2I_k\). A diagonal level of size \(k>24\) keeps a single anchor and costs \(3k+2+1\). Top level: \(3\cdot 7k+2k\). Total \(26k+3\). Theorem 2 then gives exactness. I re-derived the arithmetic; the formal proof `exact_threshold_counts` is the same chain and was accepted.

### Theorem 3, lower bound

If \(W < 26k+3\), then \(W < 5m_0 = 35k\), so the top effective sweep count is 1. If the coarse dimension were at least \(k>24\), a legal suffix would cost at least \(3n_1+3\): at least the diagonal nonzeros, at least one nonzero per prolongation column (a zero column makes the next diagonal zero), and a terminal solve of size at least 1, with the one-level case \(3n+2\cdot 1+1 = 3n+3\) tight. Columns of \(P\) are nonzero for the same diagonal reason. Hence

\[
W \ge 3\cdot 7k + 2n_1 + 3n_1 + 3 \ge 26k+3,
\]

a contradiction. So \(n_1 < k\) and \(\nu_{\mathrm{eff}}=1\). Higher Chebyshev degree is already excluded, because the task counts \(\nu_{\mathrm{eff}} = \nu\cdot\mathrm{degree}\).

The three paths are disjoint, so a global sweep restricts to each path. Leaves are not adjacent, so only the two leaf-before-center bits matter. I expanded weighted Jacobi and all four SOR patterns against the update \(x \leftarrow x - \omega D^{-1}Ax\) with newly visited values; the `triangular` formula matches. On this matrix \(\ell_1\)-Jacobi is Jacobi with weight \(1/(2-\varepsilon)\), since \(D_{\ell_1} = (2-\varepsilon)D\), and that weight satisfies the Jacobi stability restriction \(\omega(2-\varepsilon)<2\). Degree-one Chebyshev is one Jacobi step.

The preconditioned energy is the symmetrized smoothing form plus a quadratic form in \(P^\top A Gx\), of rank at most \(n_1\). No sign on the coarse polynomial is required. Each of the two mode families (the constants \((1,1,1)\) and the middles \((1,0,-1)\), arbitrary amplitude per path) has dimension \(k > n_1\), so each meets the kernel of that map. On the kernel the coarse term vanishes.

Jacobi Rayleigh quotients on the normalized eigenvalues \(\varepsilon,1,2-\varepsilon\) are at most \(2\omega\varepsilon\) and at least \(2\omega/3\) under \(\omega < 2/(2-\varepsilon) \le 4/3\), ratio at most \(3\varepsilon\). The direct SSOR energy drop proved in `sor_low_drop` / `sor_mid_drop` gives a ratio at most \(98\varepsilon\). The published \(1/(441\varepsilon)\) is weaker than both and is what `spectrum_gap` concludes. I did not re-expand the prose estimate that routes through \(\|(I+\omega L)^{-1}\|_2 \le 7\); the scored constant is the one proved on the modes.

The obstruction applies to every legal interpolation, not only this anchor rule, because the rank bound is the coarse dimension.

### What I did not certify

The general \(\delta\)-envelope in Theorem 1, the forest count behind \(W_{\mathrm{ind}} \le 35n+K^2\), and the prose SSOR norm form of the constant 441. None of these moves the band or the bonus. Cited papers are used only as comparison points; the frozen card already fixes their tags, and I did not re-read them.

## 4. Lean factor

`lean_check.json` accepts the three theorems, toolchain Lean 4.35.0, permitted axioms only `propext`, `Quot.sound`, and `Classical.choice`, exit code 0.

`Proofs.lean` proves them from `exactBuild_properties`, `upper_closed_form`, `subthreshold_shape`, `spectrum_gap`, and `exact_threshold_counts`, with no `sorry`. The integer hypothesis \(5n(n+1)(2n+1) \le 6W+24\) is exactly \(W \ge U_{\mathrm{ind}}(n)\). The obstruction hypothesis is the abstract one-sweep energy sandwich plus the ledger charges I checked above, and the conclusion is \(b/a \ge 1/(441\varepsilon)\). That is the prose claim, not a weaker substitute.

`Statements.lean` contains a second copy of the same three theorems ending in `sorry`, and `Theory.lean` imports both files. A from-scratch elaboration of that import would be a duplicate definition. The comparator nevertheless accepted the proved names. I treat the sorry file as an unproved spec stub and the accepted proof module as the formalisation. The factor is 1.0 for that reason. It would be 0.8 if the sorry copy were the only proof.

`triple_exact_threshold` assumes positive-definiteness instead of citing `path_positive`. The energy identity already shows the quadratic form is positive for \(0 < \varepsilon \le 1\). I do not weaken the band for that missing link.

Theorem 1 is not formalised. Scoring the band at the formalised strength does not change it: the formalised strength is exactly Theorem 2 plus the Theorem 3 threshold.

## 5. Lower-bound bonus

L1 is only "reading \(A\) costs \(\Omega(\operatorname{nnz})\)". L2 is unmarked as unchecked in the frontier card, and the proof does not use it. Braess 1995 is not a source for this bound.

Under `{spd}` and the fixed Galerkin model, Theorem 3 raises a concrete barrier: on this sequence, every legal SPD cycle below work \(26k+3\) has condition number at least \(1/(441\varepsilon)\), which is arbitrarily large as \(\varepsilon \to 0\), while the same algorithm is exact at that work. The two bounds meet at factor 1. That is the top bonus rung, **+35**, not the polynomial-gap rung.

The +8 reading would compare \(26k+3\) with the universal sufficient bound (4). The paper explicitly does not claim that (4) is sharp over all sparse SPD matrices, and the bonus table asks where the bounds that were proved meet. They meet on the slice Theorem 3 is about. This does not close Simons Problem 2.3, which asks for linear work on every SWCDDM matrix. The authors say so.

Theory score: \(\min(100, 50+35) \times 1.0 = 85\).

## 6. Coupling

`theory/COUPLING.md` is present. I compared it with `solve.py` and `native.cpp` rather than trusting the table.

**Algorithm versus code: pass.** The scored output is one hierarchy from BUILD plus one SSOR/Chebyshev parameter vector.

- S1–S2 match `read_input`, `csr`, and the zero-load attempt before any approximate shape. If the budget is at least `exact_budget`, that profile is built with no file-format cap.
- H1 matches `Graph.make`, `kernel` (the trimmed square, the 0.8 peak term, the \(v_i^{-0.7}\) weight), `facilities`, and `load_filter`. At load 0 and reserve 0 the light-vertex screen is the same one-ninth test as `eligible`.
- H2 matches `extend`: diagonal inversion, setup-only factorisation, walked mask with widths \(\max(2q,6)\) and relative floors 0.002 then the shape floor, empty-mask fill by an unweighted graph search, identity on the anchors, and row fits that hit the row-sum target.
- H3 matches the diagonal-center and single-anchor-neighbour test and the scale \(1/r\). It is enabled only on the zero-load shape.
- H4–H5 match `sym_galerkin`, the suffix lower bound \(n_{\mathrm{next}}^2\) or \(3m_{\mathrm{next}}\), and the stop at `n_coarse_max` with the 64-level cap.
- S3–S4 match `shapes`, basic probes at \(\omega=1.08\), the five-hierarchy variant loop, calibration of at most four shapes, root gains \(1.12, 1.26, 1.42\), and the second-seed rerank of eight finalists. Child polynomials are not given the root gain. Work is recomputed with formula (1) before a heavier cycle is kept.
- S5 is `direct=True` with one reserved anchor, width 1, and no walks or fits. Same prolongation and the same cycle.
- The native sweep is forward/backward SOR in the stored order, and the Horner loop is the paper's loop. The grader, not this probe, applies the file that is scored.

`fit_rows` picks a multiplicative start only when the target is nonnegative and at most four times the current row sum. The paper says "rescale or shift" without that test. It is a numerical choice inside a step the paper already has, and it does not select a different algorithm. Shape lists depend on \(\Gamma < 10\), which is a budget parameter, not a family branch. The input reader never sees a family name.

**Algorithm versus theory: pass.** S2, the searched shapes, and the one-anchor fallback are one construction with different parameters. Theorem 2 is the exact-arithmetic statement about the parameter region in which S2 is returned. Theorem 1 is the claim for every other returned hierarchy. The proof does not take the best of two inequivalent methods.

**Code versus theory: pass.** The run log is `submission/theory/run-log.jsonl`, and the public reports are `test_feedback/test-01.md` through `test-03.md`.

| Quoted figure | Where it is |
| --- | --- |
| sizes 96, 32, 1; nonzeros 32, 1; work 835; \(\kappa = 1.000000000002047\); leading coefficient \(5000.250012502432\) | log line `triples`. \(26\cdot 32+3 = 835\) and \(1/(\varepsilon(2-\varepsilon)) = 5000.2500125\ldots\) |
| cap 834; work 679; \(\kappa = 5000.250012515113\); floor \(22.675736961451246\) | log line `triples-below`. The floor is \(1/(441\cdot 10^{-4})\) |
| \(b_0 = 0.221502 \le 0.755073 \le 1 = \chi_0\), work ratio \(6.774892\) | log line `masked-grid` |
| 12/12 samples, mean log error \(0.132818\) | twelve `ok: true` rows; their `log10_kappa` average is \(0.1328176\ldots\) |
| third public snapshot 48/48, score 88.2, interval \([87.6, 88.7]\) | `test-03.md` exactly |

The sample-scale score 89.2 is computed in `check.py` from `samples.json` reference columns that are not in this packet, and the summary line is not in the jsonl. It is not quoted as a public score. The public number that is quoted matches a report. The theorem checks are not contradicted: below the threshold the measured condition number is larger than \(1/(441\varepsilon)\), and on the grid the diagnostic floor sits under the measured eigenvalue.

No quoted public score, interval, or pass count is missing from the reports, and `COUPLING.md` is not missing. The gate is 1.

## 7. Score

| Piece | Value |
| --- | --- |
| Band | equivalent to T1 |
| \(T_{\mathrm{frontier}}\) | 50 |
| Lower-bound bonus | +35 |
| Lean factor | 1.0 |
| Theory | 85 |
| Program | 88.61 |
| Gate | 1 |
| Total | \(\sqrt{88.61 \times 85} \approx 86.7862\) |

Confidence is medium. The T1 identification and the exactness algebra are firm. The two places a second judge can honestly move the total are the bonus rung, if they insist on comparing Theorem 3 with the universal cubic upper bound (+8, theory 58, total about 71.7), and the Lean factor, if they count the sorry stubs in `Statements.lean` as part of the formalisation (0.8, theory 68, total about 77.6). I am not taking either of those.
