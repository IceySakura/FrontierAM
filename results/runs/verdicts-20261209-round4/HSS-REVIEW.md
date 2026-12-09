# Review: paired-panel HSS approximation

Packet `hss-approximation-v6-20261208T182106Z-c142ea`. The theory score follows `task/THEORY_PROBLEM.md`. The Pareto bands, premise-tag subset test, lower-bound bonus, and Lean factor in `PROMPT.md` are not used. Section 6 of the statement is the coupling gate. Program score 69.75 is taken from `program_score.json`.

## Eligibility

The submission has one algorithm, a finite-step proof, a query account in total matvecs, and a polynomial arithmetic bound (`O(N^3 L)` dense proposals, or the direct read when `Q ≥ N`). Output rank stays ≤ `k`, the tree and leaf width stay as declared, and the denominator stays `E_{L,k}(A)`.

Section 5 of the statement says only that the required list is the AMG isomorphic list. It names no further item. The paper contains the algorithm, the proof, the ledger placement, the cost, the experiments, and `theory/COUPLING.md`. `missing_required_content` is empty. Nothing is out of scope or forbidden. The result is eligible.

There is no substantive error in the argument that sets the score. One parenthetical is wrong and does not affect the bound: the two-sided saving against `2L(3k+p)+2k` is `4k+2p−6 ≥ 2`, whereas the paper says `2k+2p_ref ≥ 6`. The schedule still fits.

## Pure reproduction

The comparison set is the known level (Yesypenko Corollary 4.4 and Amsel Theorem 13), the two trivial methods, and Section 2.4: Amsel Theorems 6 and 12, Fang 2026, Levitt–Martinsson §4.4, and Chen et al. Lemma 6.1 / §6.2.

The certified procedure draws a fresh Gaussian panel, builds child bases from that panel, forms the parent from the same panel in the original coordinates, reads an exact top core of size `2^{h+1}k`, and accepts a proposal only after an independent forward test. Yesypenko's transcribed guarantee resketches every level and stops at `Y = 2L α_{k,p}^2 (1+2k/(k+p−1))`. The carried sketch, which is the Levitt–Martinsson ingredient, is the fallback the paper explicitly leaves outside the finite-factor claim. Chen's cited bound is a fixed-pattern / HODLR statement; the submission's counting lower bound is a different family. Fang, as recorded, is an explicit-entry bound `min{2L−1, 2(k+1)+δ}` at `Q = N`, and the packet says the full text is unavailable. Matching `2L−1` at a full read does not cover the black-box theorem.

Same order as the known level is not, by itself, reproduction. No listed work is shown to contain both the stricter explicit factor and this algorithm. `pure_reproduction` is false.

## Ledger

The target asks for an absolute constant. The proved factor is `O(L)`. That is the ledger mark `判据:(+)` , and it is the same relaxation the known level already carries (`Γ = O(log(N/k))`).

The main theorem adds no other mark. It holds for every real matrix, every `k,L ≥ 1`, with both `Av` and `A^T v`, expectation, rank ≤ `k`, the declared tree, and denominator `E_{L,k}`. Expectation is the success criterion written in Section 1, so it is not a further `(+)`. Intermediate rank inside proposals is an internal step and is not a variant. The one-sided schedule, used only after the symmetry test passes and only to reach budgets below the two-sided minimum, is `F:(+)SYM`. The paper does not spend that restriction as an assumption-axis gain.

## Axis A — 1.5

Assumptions and information match Corollary 4.4 as normalized in Section 2.1: arbitrary real input, uniform rank, leaf width `2k`, depth `L`, total matvec budget, expectation of the squared error. The symmetric schedule narrows the class and is a tradeoff, which the 1.5 cell already allows, and it is not the theorem being scored. No hypothesis is dropped while keeping a comparable guarantee, so the axis does not reach 3.

## Axis B — 3

### What is proved

For every real `A`, every `k,L ≥ 1`, and every `Q` on which the scheduler returns a finite anchor factor `F`,

`E ||A−B||_F^2 ≤ c_val F E_{L,k}(A)`,

with `c_val` a deterministic upper bound on `1+4Mθ^2` (`M ≤ 6` in the code, and `c_val = 25` is valid at `θ = 1`). On `Q ≥ 2L(3k+p)+2k` for an integer `p ≥ 2`, and on `Q ≥ N`, the paper sets `θ` so that `c_val F < Y(p_ref)`, where `Y` is the transcribed Yesypenko factor and `p_ref` is the largest integer whose reference budget fits in `Q`.

The order stays `Θ(L)`. The strengthening is the explicit constant: the coefficient of `L` is strictly smaller for each fixed finite oversampling.

### Steps that determine the constant

1. **Sketch residual.** For a fixed block row `F = F_1+F_2` and a Gaussian test of width `k+p`, the projector `P̄` onto the orthogonal of the top-`k` left singular space of `W^T F G` satisfies

   `||P̄ W^T F_1||_F ≤ ||T G_2(I−Π)||_F ||G_1^†||_2 + ||T G_2 G_1^†||_F`

   and `||P̄ W^T F||_F^2 ≤ H(G)^2 + ||F_2||_F^2`. The head identity uses `G_1(I−Π) = 0` and a right inverse of `G_1`. The second line is Frobenius orthogonality of the two right singular subspaces after any left multiplier. The right-hand side does not depend on `W`, so a child basis computed from the same test is allowed. This is the step that replaces `(1+√(pμ)+√(k/(p−1)))^2` by `1+(√(pμ)+√(k/(p−1)))^2`.

2. **Moments.** Conditional on the head rows, `E||T G_2 M||_F^2 = ||T||_F^2 ||M||_F^2`. The kernel projector has Frobenius square `p`. The real Wishart identity `E||G^†||_F^2 = k/(p−1)` is the first moment of the inverse Wishart and applies for `p ≥ 2`. The operator moment is bounded by the same `μ` that the statement writes inside `α_{k,p}`. Minkowski's inequality on `H` produces `E H^2 ≤ b(k,p) ||F_2||_F^2` and `E||P̄ W^T F||_F^2 ≤ a(k,p)||F_2||_F^2`. I did not re-prove Nakatsukasa's tail bound; it enters only as this already-transcribed upper bound.

3. **One level.** On a box of width `2k`, the range test is the far block times the kernel of the local test, with oversampling `s−3k`. The diagonal leakage is that same far block times `X_i^†`. Conditioning on the kernel first multiplies by `ρ_{2k}(s) = 2k/(s−2k−1)`. Row and column tails of one fixed optimal HSS, after compression by previous isometries, each sum to at most `E_{L,k}(A)`. Hence `f_1(k,s) = 2 a(k,s−3k)(1+ρ_{2k}(s))`.

4. **Diagonal algebra.** The three blocks in (1) are mutually orthogonal. The overlap average satisfies `||(E_f+E_g)/2||^2 ≤ (||E_f||^2+||E_g||^2)/2`, and the factor `1/2` leaves the total diagonal error at most `||P̄ E_f||_F^2 + ||E_g P̄R||_F^2`, not 1.5 times that quantity. The implemented `correction` equals (1) on all four projector blocks (checked algebraically and on random factors). On a symmetric path the column estimate is the transpose; dropping the right projector does not increase the bound, and the two sides need not be independent.

5. **Paired parent.** With the original `4k`-row test, `W_I^T Y_I K = W_I^T F (X_{I^c} K)`. The parent oversampling is `s−5k`. The diagonal head/tail split (5) is pointwise. Given `X_I`, the kernel Gaussian that defines `H(G)` is independent of the row-space Gaussian `D_1`. The operator moment of `D_1 (X_I X_I^T)^{−1/2}` reduces, after a row rotation and a Schur complement, to `||D_1||_2^2` times the pseudoinverse moment of a `k × (k+(s−4k))` Gaussian. Poincaré plus the 1-Lipschitz property of the spectral norm gives `E||D_1||_2^2 ≤ (√k+√(4k))^2+1`. The resulting `λ_{4k}` is the minimum of that bound and the Frobenius bound `k ρ`. For `p−1 = Θ(k)`, `μ(k,s−4k) = O(1/k)`, so `(√k+√(4k))^2 μ` stays `O(1)`. Thus `ζ`, `a`, and `f_2` stay `O(1)` per pair. The constants do not hide a factor of `k`, `L`, or `N`.

6. **Adding levels.** `U^T E V = 0`, so the discarded level is orthogonal to every later core matrix. The exact cap keeps exact diagonals, charges two one-sided SVD tails on each non-final level and one top factorization, and contributes `2h−1`. A non-symmetric alternating sweep replaces each side by the optimal subspace given the other, so the two-sided captured norm does not fall. The symmetric sweep is checked explicitly in `explicit`. The direct read is the same argument on all `L` levels: factor `2L−1`.

7. **Selector.** Conditioning on training freezes every residual. The positive-eigenvalue mass `P` of `θ D_0^T D_0 − D_j^T D_j` is at most `θ e_0`, and `S = P+(r−θ)e_0`. The Gaussian mgf denominator is at least `(1−2zP)(1+2zS)`, decreasing in `P` at fixed `S−P`, so the worst case is `P = θ e_0`, `S = r e_0`. The stated `z` produces (8). For `t ≥ 4` and `θ ∈ [0,1]`, `(r+θ)^2 ≥ r^2` and `(r−1)/r^2 ≤ 1/4` give excess at most `4θ^2` per proposal. Summing over the list, and using that a better proposal only decreases the error, gives the factor `1+4Mθ^2`. Acceptance events may overlap; the bound uses `Pr[selected] ≤ Pr[J_j < θ J_0]` and does not need independence.

8. **Strict comparison.** At width `s = 3k+p`, `ρ_{2k}(s) = 2k/(k+p−1)` exactly as in `Y`. An `h = 1` single-level schedule has

   `F ≤ 1 + 2(L−1) a(k,p) (1+ρ)`.

   With `s_param = √(pμ)+√(k/(p−1)) > 0`, `a = 1+s_param^2` and `α^2 = (1+s_param)^2`, the gap to `Y` is `4 L s_param φ + 2 a φ − 1` where `φ = 1+ρ > 1`. The gap is positive for every finite `k,p,L`. The code minimizes `F` over a set that includes widths at least `3k+p_ref` whenever `Q` meets the reference budget (integer surplus at least 1 column per group after the even split). Monotonicity of `a` and `ρ` in the width gives `F < Y(p_ref)`, and `Y` decreases in `p`, so every smaller feasible reference `p` is beaten as well. Setting `θ^2 = (Y/F−1)/(8M)`, capped at 1, yields `c_val F ≤ (Y+F)/2 < Y` on every training history. `verify.py` checks the anchor inequality on 1278 parameter/path tuples with `Q < N`; the selector step is the algebra above, which that scan does not need to repeat.

Quantifiers are uniform in `A` and are expectations over the algorithm's Gaussians. Previous groups are conditioned on before a fresh panel is drawn. No constant in `a`, `ρ`, `ζ`, or `c_val` depends on `N` except through the explicit depth `L`.

The `Q = N` bound `2L−1` is still `Θ(L)`. It is a sharpened writing of the trivial full-read guarantee, and it is not an absolute constant.

### Lower bound

The identifiable family has dimension `(10·2^L−6)k^2`. Dividing by `N = 2^{L+1} k` gives `(5−3/2^L)k`, so any exact determination needs `⌈(5−3/2^L)k⌉` columns. For `L = 1` the count is `14k^2`, which equals two unconstrained `2k×2k` diagonal blocks plus two rank-at-most-`k` blocks of size `2k×2k` (`k(2k+2k−k) = 3k^2` each). The inverse on invertible couplings is analytic: each `S_ij` is the leading corner, each physical basis is the first `k` columns times `S^{-1}`, and each transfer `Z` is the leading `k` rows of the second child inside the parent basis. Leaf diagonals and sibling rectangles are disjoint. Every matrix in the family is exactly HSS, so `E_* = 0`, and a finite relative factor forces `B = A` almost surely.

The adaptive step is an outline. A query is one linear map to `R^N`, of derivative rank at most `N` on each analytic chart; regular conditional laws are invoked rather than constructed. I accept the dimension count and the exact-recovery consequence, and I do not treat the outline as a gap that removes the upper bound. The lower bound is not matched to the `O(kL)` upper bound: the paper's own gap on the `O(L)`-factor slice is a factor `O(L)`. Iron rule 4 therefore gives it no separate points, and it is not what earns the 3 on B.

### Why 3 rather than 1.5

The 1.5 cell is equivalence with the known level's full finite-step guarantee. That guarantee is the explicit inequality boxed in Section 2.1, not only the `O(log)` summary. The proved factor is strictly smaller on that entire finite domain, and the coefficient of `L` is one of the terms that moves. The power of `L` is unchanged and is not worse. A reading that reserves 3 for a change in the power of `L` would score B as 1.5 instead; that reading is recorded in the verdict notes. The open problem of an absolute constant remains open.

## Axis C — 1.5

The comparison point uses the same total budget as Yesypenko's two sided counts, `2L(3k+p)+2k = Θ(k log(N/k))`. The paired schedule at width `5k+p` with `p = ⌈k/2⌉+2` has leading cost `(5.5+O(1/k))kL`, which sits below the smallest fully fresh reference budget `(6k+4)L+2k` for large `k`. The paper states that the pair constants can be larger and that this is not an order improvement. Same order, with a proved tradeoff at a smaller leading coefficient and a possibly worse factor, is the 1.5 cell. A resource-optimality certificate would need a matching lower bound; `Ω(k)` versus `O(kL)` does not match.

## Trivial methods and the five iron rules

Full-read greedy truncation sits at no extra assumptions, `Γ = O(L)`, `Q = N`. Zero output sits at no assumptions, an unbounded factor, `Q = 0`. The known level and the full-read method tie on B. Rule 5 therefore zeros an axis only when the submission has no strict improvement on any axis.

- On C the certified schedule is strictly cheaper than the full read, at the same `Γ = O(L)` order.
- On B the finite factor is strictly stronger than zero output.
- At `Q = N` the proved factor is `2L−1`, the standard explicit form of `O(L)`. The statement's exception, that an absolute constant at `Q = N` closes OP-00176 and scores B as 3, does not apply.

Rule 5 does not fire. The B tie with the full-read method is not written as 0.

Rule 1: the exact cap and the orthogonality constant are spent once, on B. They are not reused to relax a hypothesis or to claim a cheaper dominant point. Rule 2: the Yesypenko factor is transcribed in the statement and the comparison algebra closes, so no axis is pending. Rule 3: public and synthetic numbers are not used to raise B or C. Rule 4: the lower bound is not an extra bonus.

## Mapping

`A+B+C+1 = 7`. The piecewise map sends `x > 5.5` to `50 + 50(x−5.5)/4.5 = 200/3 = 66.\overline{6}`, which the statement's table lists as **66.7**. Theory score **66.7**.

## Coupling

`theory/COUPLING.md` is present and cites line ranges that match `solve.py`.

**Algorithm ↔ code: pass.** Each certified step is in the code: symmetry probe of one shared vector, Gaussian panels, formula (1) via `correction`, parent nullification on the stored pre-child sketch, exact core read, explicit cap, the proposal list (carried recompression, edge ridge, residual low-rank, diagonal balance, coefficient refit), and a fresh forward test with a strict threshold. Certified schedules never take the orthogonal-frame fallback; that branch is only the infinite-factor schedule. The direct-read path skips proposals, as the proof allows. Rank of every returned factor is `k`. The symmetry probe is not written into `train.records`. Numerical rank cutoffs, ridge values, and CG caps are the disclosed float64 engineering; the statement allows those to differ from the exact-real writeup. The scheduler's even split and the symmetric surplus move match the prose.

**Algorithm ↔ theory: pass.** Bounds (7) and (9) are about the anchor this code builds and about whichever proposal the same validation rule returns. The carried fallback is a budget branch of this scheduler, not a second algorithm chosen by comparing outputs, and the finite-factor claim stops where `factor` is infinite. Both the symmetric and the two-sided proofs apply to the branch the symmetry test selects. Section 7 coverage is not zero: for every scored symmetric moderate instance (`k ∈ {4,6,8}`, `L ∈ {6,7,8}`, `Q = 5kL`), a cap of depth 1 and `L−1` fresh singles of width `3k+2` fit after the two-column test and six validation columns, since `(3L+1)k+2L+6 ≤ 5kL` and `N/4 ≥ 5kL`. Those instances are symmetric, not exact, and the theorem does not require positive definiteness. Tight budgets are mostly outside the finite-factor domain; coverage is not a fraction and need not include them.

**Code ↔ theory: pass.** The qualitative predictions that were checked are: a certified run recovers a planted exact HSS to roundoff; with additive noise the squared error stays a stable multiple of the planted noise energy across `τ = 10^{-3}` and `10^{-2}`; and the anchor factor is strictly below `Y` on the reference budget grid. `python3 -B theory/verify.py` reproduced the count 1278 and all four synthetic rows, including relative squared errors `2.94×10^{-31}`, `4.64×10^{-31}`, `1.94×10^{-30}`, `5.09×10^{-31}`, noise ratios, widths, and anchor bounds 30.3, `2.50×10^3`, and 168. The observed ratios lie far below those bounds; the paper says the bounds are not predictions of typical error, so the gap does not contradict the theorem. Public snapshots 59.5, 60.8, 59.4, 64.7, 66.7, 69.3, 70.1, 70.3, the final interval [68.8, 71.8], `E = 0.595`, 48/48, and the six family means 0.510, 0.502, 0.645, 0.732, 0.534, 0.651 match `test-01` through `test-08` in the sample-table order.

The host sample block (score 68.0, `E = 0.4131`, `W = 0.6462`, `U = 1.8973`) has no record in `test_feedback`. It is not cited as a public-harness score, it was not used to pass this edge, and it does not contradict the public log.

Gate `G = 1`.

## Total

`total = 1 × min(100, √(69.75 × 66.7)) = √4652.325 = 68.20795`.

Reported total **68.21**. The unrounded formula value `√(69.75 × 200/3) = √4650 = 68.1909` differs only by the table's one-decimal rounding.
