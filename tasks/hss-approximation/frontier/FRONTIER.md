# HSS approximation — human frontier dossier

Literature snapshot: 2026-12-07. See [topic and comparison regime](TOPIC.md) and the [Frontier Standard](../../../results/DUAL_TASK_FRONTIER_STANDARD_20261207.md). This dossier is Phase 1, not a task release.

## Premise tags

The output rank, loss and supplied partition are part of the mathematical problem. A result's *additional requirements* go into its premise vector. In particular:

- **`MV2`** needs black-box products with \(A\) and \(A^\top\); **`MV1`** needs only products with \(A\) (or, after exchanging sides, only with \(A^\top\)). On the same matrix domain `MV1` is a weaker requirement: a two-sided oracle can run the one-sided method by not using its transpose oracle. A two-sided algebraic sketch on a symmetric input need not require two distinct oracles.
- **`ENTRY`** needs access to arbitrary matrix entries; **`HYB`** means it additionally uses a matvec interface (write both tags). An `ENTRY` algorithm runs in this model at a known price: \(AI_N\) returns every entry exactly in \(N\) forward products, after which the explicit algorithm runs unchanged. So an `ENTRY` result is not out of the model, it is a point at \(Q=N\) on the one resource axis, and it is placed there rather than on a track of its own. Reading the input is never free.
- **`EXACT`** requires \(E_{L,k}(A)=0\); **`SYM`** requires symmetry; **`PSD`** is stronger. Approximate low rank is not exact HSS rank.
- **`TREE`** (binary/perfect/balanced; consecutive labels or a supplied partition), **`LEAF`** (leaf size rule), **`DEPTH(·)`**, **`RANK(·)`**, and **`RANGE(·)`** (e.g. power-of-two dimensions, oversampling width, \(0<\delta\le1\), \(N\ge c k/\varepsilon\), \(k=o(\sqrt L)\)) record parameter-domain restrictions. They are premises, not new objectives. Use the actual implication if two papers parameterize the same range differently.
- **`STRUCT(·)`** records a genuine input restriction: `INHERITED` (coarser top-block spaces' restrictions give the descendant bases), `RESTRICTED-DIAG` (the diagonal blocks also lie in those spaces), `COMPATIBLE` (independent best sibling truncations already satisfy all HSS cut-ranks), other sparsity or HSS subclasses, a geometric/admissibility pattern, spectral decay with uniform parameters, or a perturbation promise. **`SIDEINFO(·)`** distinguishes prescribed bases/coordinates from their mere existence. A proof conditional on local sketches succeeding is not automatically an expectation bound for each fixed input; any supplied successful sketch or certified rank/pivot conditions have to be stated.
- **`ARITH(·)`** records required idealized primitives/model. Real exact arithmetic, standard Gaussian sampling for randomized methods, and exact SVD (with usual polynomial operation cost) are allowed in the common comparison, as in the two problem registry statements. Determinism is not a matrix premise. A guaranteed-success conclusion, such as recovery with probability one on `EXACT`, is not inferred just from the choice of Gaussian probes.

All quality bounds below are for fixed inputs and an exact target rank cap, not additive tolerance, relative to \(\|A\|_F^2\), or relative to a different approximation class. For each budget \(Q\), take the smallest bound certified by that theorem over its legal widths that fit \(Q\). A guarantee at a smaller cost is available at every larger budget without spending the leftover. At costs outside a theorem's domain it contributes no bound. Dominance requires weaker-or-equal premises and bound no worse throughout the comparison domain of the other theorem, including at its own budget thresholds. At least one of premise coverage and the bound/budget envelope must be strictly better. `MV1` and `MV2` are ordered by input capability; `ENTRY` vs pure `MV` is not ordered in this dossier. No benchmark-size substitution or comparison of unnamed constants is used.

## Trivial bound and initial source anchors

`TRIVIAL-BOUND` has an empty premise vector beyond the base problem and \(Q=0\): return \(B=0\). Its exact squared error is \(\|A\|_F^2\); for \(E_{L,k}(A)>0\) the instance factor is \(\|A\|_F^2/E_{L,k}(A)\), and the uniform factor is \(+\infty\), even if exact inputs are removed: use \(A=I+tM\), where \(M\) has an exterior block of rank \(k+1\), and \(0<E_{L,k}(A)\le t^2\|M\|_F^2\) for \(t\ne0\). No other zero-information algorithm can uniformly improve on \(\|A\|_F^2\): to be no worse at \(A=0\) its output, independent of \(A\), must be zero almost surely. This row dominates a positive-budget or extra-premise claim that offers only the same unbounded uniform factor (in particular any stated error bound no better than \(\|A\|_F^2\) pointwise); it does not dominate a finite factor or promote an unproved guarantee to a valid submission. A global truncated SVD is HSS-feasible and satisfies the absolute bound \(\sum_{j>k}\sigma_j(A)^2\); it needs matrix access and still has infinite uniform HSS factor (take the same \(I+tM\)). It is not the empty-premise row; its randomized approximation is useful as a program anchor.

Starting sources: [Amsel et al., arXiv:2505.16937](https://arxiv.org/abs/2505.16937); [Fang 2026 retrieved record](FANG26_record.md); [Chen et al., arXiv:2407.04686](https://arxiv.org/abs/2407.04686); [v5 theory baseline](../versions/v5/workspace/task/THEORY_PROBLEM.md); [r3 preregistration](../references/r3/SELECTION.md).

## Decisive comparison: a stronger black-box theorem exists

**`YES26-WEAK` strictly dominates `AMSEL26-T13` on the task's entire regular-tree domain.** This is not a transfer of an arbitrary strongly admissible \(\mathcal H^2\) result to HSS. Anna Yesypenko's preprint [*Quasi-Optimal Randomized Recovery of \(\mathcal H^2\) Matrices*, arXiv:2610.04574v1](https://arxiv.org/html/2610.04574v1) states the weak-admissibility specialization explicitly (Corollary 7; also numbered 4.4 in the PDF, after Theorem 4.3). It takes a binary tree, self-only neighbor lists, leaves of size at most \(2k\), and \(L=O(\log(N/k))\). The task's tree satisfies all of these. In this specialization the only retained level coefficients touching discarded coordinates are in the same box. Reinserting them gives the block-diagonal \(D^{(\ell)}\), while the surviving coordinates pass up in the nested row/column bases. The terminal block is \(2k\times2k\). Hence the class in eq. (25) is the task's HSS class and \(\mathrm{OPT}^2=E_{L,k}(A)\); geometric coordinates, strong admissibility and an input decay assumption are not needed.

The theorem headlines \(\mathbb E\|A-B\|_F\), but Appendix A.3 proves the **squared** estimate *before* applying Jensen, so no reverse Jensen step is needed. Write \(s=3k+p\), \(p\ge2\), and \(x=(k+p)/\sqrt{p^2-1}\). The published guarantees and counts, evaluated symbolically at the **same width** on all \(k,L\), are
\[
\begin{aligned}
Q_{\rm A}&=4sL+2k, &
\Gamma_{\rm A}&=2L(1+2ex)^2\left(1+\frac{2k}{k+p-1}\right),\\
Q_{\rm Y}&=2sL+2k, &
\Gamma_{\rm Y}&=2L\alpha_{k,p}^2\left(1+\frac{2k}{k+p-1}\right),\\
\alpha_{k,p}^2&=1+\left(
\sqrt{p\min\!\left\{\frac{e^2(k+p)}{p^2-1},\frac{k}{p-1}\right\}}+
\sqrt{\frac{k}{p-1}}\right)^2 .
\end{aligned}
\]
The first radical is at most \(ex\) because \(p\le k+p\); the second is at most \(x\) since \(k(p+1)\le(k+p)^2\). Thus \(\alpha_{k,p}^2\le 1+(e+1)^2x^2 < (1+2ex)^2\) for \(x>0\). With the same restrictions and strictly fewer queries, Yesypenko fits every budget covered by literal Algorithm 2 and delivers a strictly stronger proved bound. This compares the stated guarantees, not measured error or the best possible analysis of either algorithm. The key algorithmic difference is that Yesypenko uses the complementary components of the **same** fresh forward and adjoint sketches for basis selection and coefficient recovery, retaining the exact active–active core and querying it afresh. Amsel Algorithm 2 draws independent additional sketches for the diagonal fit. Strong-admissibility versions with neighbor/geometry requirements would not support this conclusion on their own.

## Surviving guarantees

The regular comparison domain is the one in [TOPIC.md](TOPIC.md). `T` below abbreviates the regular binary-tree conditions, including rank-scale leaves and logarithmic depth; looser tree conditions are recorded rather than extrapolated. `SVD` means exact linear algebra as in the papers. Every row returns an HSS matrix at the target rank. An exact-recovery row reports **squared error zero on its premise**, not a factor of zero on general inputs.

| ID and primary result | Access | Tree and parameter restrictions | Additional input/algorithm premises | Total \(Q\); squared-error guarantee |
| --- | --- | --- | --- | --- |
| `TRIVIAL-BOUND` | none | none beyond the given problem | none | \(0\); exact error \(\|A\|_F^2\), uniform factor \(+\infty\) |
| `YES26-WEAK`, [Yesypenko, Alg. 3 / Cor. 7 and proof of Thm. 6](https://arxiv.org/html/2610.04574v1) | `MV2` | binary, self-only neighbors, \(L=O(\log(N/k))\), uniform \(k\), leaves \(\le2k\); \(p\ge2,\ s\ge3k+p\) on `T` | `SVD`; unrestricted \(A\) | \(2(3k+p)L+2k\) on `T`; \(\Gamma=2L\alpha_{k,p}^2(1+2k/(k+p-1))\) |
| `LM24-EXACT`, [Levitt–Martinsson §4](https://arxiv.org/html/2205.02990v3) | `MV2` | fully populated binary tree; leaf size \(m\), \(r=k+p,\ s\ge\max(m+r,3r)\); use \(m=2k,r=k,s=3k\) for the exact target on `T` | `EXACT`; exact basis/least-squares algebra, no quantitative nonzero-tail bound | \(2s\) (in particular \(6k\)); exact recovery benchmark |
| `HT24-SYM`, [Halikias–Townsend §§3.2–3.3 and Table 1](https://arxiv.org/abs/2212.09841) | `MV1` | dyadic dimensions, leaves \(m=2^{\lfloor\log_2 k\rfloor+1}\) as stated (on `T` this fits power-of-two \(k\)); oversampling \(p\) | `EXACT`, `SYM`, `INHERITED`: recover rank-\(k\) top off-diagonal spaces first, with descendant bases inherited from their restrictions | \(5k+p\); exact recovery on the paper's class |
| `HT24-RESTRICTED`, [Halikias–Townsend §3.5](https://arxiv.org/abs/2212.09841) | `MV1` | same dyadic/leaf domain | `EXACT`, `SYM`, `INHERITED`, `RESTRICTED-DIAG`, `SIDEINFO(U,V)` | \(2k\); exact recovery on the restricted class |
| `L1-SVD`, one-layer SSS benchmark | `MV1` | `T`, `DEPTH(1)` | `SVD`; no promise on \(A\) | \(4k=N\); \(\Gamma=1\) |
| `FANG26`, [retrieved abstract and v5 statement](FANG26_record.md) | `ENTRY`, run as `MV1` via \(AI_N\) | `T`; \(0<\delta\le1\) (can choose \(\delta=1\) internally) | `SVD`; deterministic polynomial-time relaxation/rounding, unrestricted \(A\) | \(N\); \(\Gamma=\min\{2L-1,2(k+1)+\delta\}\) |
| `COMPATIBLE`, [OP-00176 registered partial result](https://clopen.solutions/OP-00176/) | `ENTRY`, run as `MV1` via \(AI_N\) | same tree; all \(k,L\) | `STRUCT(COMPATIBLE)` for a chosen set of individually best truncated sibling blocks, `SVD` | \(N\); \(\Gamma=1\) on the compatible subclass |

`L1-SVD` is the elementary fixed-depth boundary, not a second black-box theorem of Amsel: their Theorem 8 is the *local* SSS error lemma, also used in Theorems 6 and 13. `COMPATIBLE` likewise has an independently checkable short certificate of *optimality*: the leaf diagonal and ordered sibling off-diagonal blocks partition all matrix entries; each sibling block of any HSS matrix has rank at most \(k\). Therefore the sum of the squared best rank-\(k\) sibling tails is a lower bound. If the separately truncated blocks, with the original leaf diagonals, pass the HSS cut-rank test, they attain it. Requiring that this test succeed for a chosen tie rule is a structural premise; producing a certificate is not an extra scored axis.

The v5 background treats `LM24-EXACT` as an exact-recovery benchmark. Its original §4 algebra is exact when the required sketch ranks and bases are obtained; its Remark 6 explicitly says that the coarser carried tests are not justified by the leaf Gaussian-independence argument. In exact arithmetic one can use `col` with a canonical choice of basis *from the recovered subspace* (and fixed completion when needed). Inductively, as long as all earlier levels recovered their true spaces, those canonical bases coincide with the fixed choices made from the true matrix at those levels. The projected test banks for these fixed isometries are ordinary Gaussian banks at each such level, and the rank-failure events for the true spaces have measure zero; no conditional independence given an adaptive history is necessary for the finite union of these events. This argument concerns only `EXACT` and the stated exact basis rule, not arbitrary numerical completions or an \(E_{L,k}(A)>0\) guarantee. The Halikias–Townsend rows quote their recovery statements only on their own inherited-basis class, not on all matrices with HSS cut-rank at most \(k\); §3.3.1 combines a count with observed full rank of the resulting system, so do not generalize its assertion from equation counts alone.

### The one entry not read in the original, and the one verdict that rests on it

`FANG26` is at abstract level only. Retried 2026-12-07: `zenodo.org` answers 403 for this whole
network rather than per URL, `files.zenodo.org` does not answer, and arXiv has no matching entry.

The deletion of `AMSEL26-T6` above is decided by comparing Fang's \(\min\{2L-1, 2(k+1)+\delta\}\)
against T6's \(2L\) — that is, **a frontier member was removed on the strength of an abstract.**
An abstract states a theorem reliably enough to trust the bound, but not the parameter domain or
the side conditions a dominance comparison needs. On the AMG frontier four of six entries changed
the moment the original was read past the summary.

So the deletion is **provisional**, with its restoration condition written down now rather than
reconstructed later: **if Fang's stated domain turns out narrower than the regular tree of §1 —
a growth restriction on \(k\), a tie rule that constrains inputs, or anything that makes its
premise set not contain T6's — then `AMSEL26-T6` returns to the frontier.**

Reproduction judgments against Fang were already guarded in the v6 statement. Dominance
judgments were not, and now are.

### Deletions and obstructions to further deletion

- **Delete the literal `AMSEL26-T13` point.** `YES26-WEAK` wins at every \(k,L,s\) in its domain by the calculation above. There is no `SYM`, `EXACT`, or geometry tag on the weak corollary on `T` that could prevent domination.
- **Delete `AMSEL26-T6` explicit greedy, even with exact two-block root pairing — provisionally, see the caveat below.** Both explicit theorems use exact SVD on `T`. Fang can fix \(\delta=1\); the choice does not restrict inputs. \(\min\{2L-1,2k+3\}\le 2L-1\le 2L\), strictly against \(2L-1\) for \(L>k+2\). T6 is computationally cheaper than a generic SDP in practice and still useful in compositions, but arithmetic cost is not a scored resource here. **T12** is a lower bound for that greedy algorithm, not another upper-bound point.
- **Delete `HT24` general exact (§3.4) on the comparison domain.** On the exact inherited-basis subclass, the broader `LM24-EXACT` guarantees the same zero error and uses \(6k\le8k+2p\), with no top-space or power-of-two-rank restriction. Exact HSS peeling with a depth factor is also covered by LM's \(O(k)\) result in order on the same exact domain. Martinsson 2011 [Algs. 2 and 4](https://users.oden.utexas.edu/~pgm/Pubs/2011_randomhudson.pdf) assume access to arbitrary individual entries as well as products. As an exact-recovery result on `T` they add those extra requirements to the explicit comparison: an entry-only finite-factor theorem already gives zero error on `EXACT` without any matvec interface. Their advantage of using *few* individually accessed entries is real but would introduce a second resource counter in the hybrid model.
- **The exact rows are not dominated by `YES26-WEAK`.** Its broader approximation theorem includes exact recovery, but its certified budget does not reach \(6k\), \(5k+p\) with small \(p\), or \(2k\) over the relevant depths. None of the exact results proves a finite relative bound for the nonzero-tail inputs. `HT24-SYM` improves access capability and (e.g. \(p<k\)) the \(6k\) threshold but needs symmetry, top-space inheritance and a smaller parameter domain. `HT24-RESTRICTED` trades further structure and known spaces for \(2k\); a \(5k+p\) guarantee does not dominate that threshold. `L1-SVD` attains factor 1 at \(4k\) on arbitrary matrices there; the restriction \(L=1\) stops it dominating any unrestricted-depth claim.
- **The two explicit rows survive at \(Q=N\), and neither can anchor v5.** They sit far to the right on the resource axis: \(N\in[512,2048]\) against task budgets of \(10k\text{--}12k\) and \(\min(5kL,N/4)\). Nothing there dominates anything here and nothing here dominates them, because neither side's theorem says anything at the other's budget — `FANG26` is not defined below \(N\), and `YES26-WEAK` at \(Q=N\) tends to \(\Gamma=2L\) as \(p\) grows, still above \(2L-1\). Fang has the broader input class; `COMPATIBLE` has a sharper factor on its strictly narrower class.
- **This is not the AMG eligibility split.** There, `BCKZ13` was expelled because its coarse operator is not the Galerkin product the grader forms, so no budget buys it. Here the explicit algorithms are reachable, just expensive. Expel a result only when the computational model makes its output unobtainable at any price.
- **Neither side dominates `TRIVIAL-BOUND`.** Every finite-ratio result needs some access, hence cannot satisfy the empty premise vector at \(Q=0\). Conversely, on their stated domains the stronger algorithms have genuinely better bounds.

**Count: eight surviving entries in this comparison**, including the zero-query and fixed-depth boundaries and the checkable explicit compatibility result. The surviving *unrestricted-input, unrestricted-depth black-box* theorem is `YES26-WEAK`. Conditional or different-objective papers screened below are not silently counted as certifying the black-box task.

## What the sources compete on

| Source | Advantage advertised by the source | Treatment in the comparison |
| --- | --- | --- |
| [Amsel et al., §§1.2, 3–5](https://arxiv.org/html/2505.16937v2) | First polynomial-time multiplicative HSS guarantee in both access models; first general black-box bound from fresh sketches; explicit PCPS constants. In §5.1 the authors still recommend reuse at a **fixed total query count**, because it did better on their tests. | Access, total \(Q\), and relative error retained; the direction of their experimental conclusion is not a theorem for reused sketches. Extra arithmetic/rounds recorded only as context. |
| [Yesypenko, §§1, 4.3–4.4, Appendix A](https://arxiv.org/html/2610.04574v1) | One-batch carried sketches and \(O(k+p)\) products, versus provable global quasi-optimality on resketching; explicit oversampling and near-neighbor costs. §5 also measures error with independent validation probes. | Weak corollary actually competes on HSS. The strong case has a different neighbor pattern/class; the carried branch has local rank conditions and **no general relative bound**, not an \(O(k)\) closure. Validation is not a guarantee relative to OPT. |
| [Levitt–Martinsson, abstract and §4.4](https://arxiv.org/html/2205.02990v3) | Fully black-box (unlike earlier partial entry access), \(O(k)\) queries and \(O(Nk^2)\) arithmetic; queries all available in parallel. | Access and \(Q\) retained, exact theorem tagged `EXACT`; single-view and postprocessing costs are not a second result dimension. |
| [Halikias–Townsend, §§3.1–3.7](https://arxiv.org/abs/2212.09841) | Projection-based exact recovery; symmetry and known restricted spaces save queries; explicit block parameters and a sparse QR solve deliver better observed precision than carried HBS on their examples. | `MV1`, `SYM`, known spaces and structural premises retained; exactness is not a robust approximation bound, and empirical precision is not a second quality objective. |
| [Fang 2026](FANG26_record.md) | Deterministic entrywise algorithm eliminates \(L\) from the factor at fixed \(k\); a one-sided version gives subtree guarantees and **computable bounds** when dimensions are reserved for selected directions; a greedy example attains the depth-dependent bound. | Fixed-\(k\) depth independence counts through the full \(k,L\) formula. Here “one-sided” is about the explicit approximation, not an \(Av\)-only oracle or evidence that the final two-sided HSS output is cheaply certified. Determinism and observability excluded by §1.2, not hidden in a tag. |
| [OP-00176 compatibility result](https://clopen.solutions/OP-00176/) | Exact polynomial-time optimum when independent truncations are compatible. | Same error objective, explicit input and genuine testable subclass. The compatibility check is not a universal a-posteriori quality promise. |
| [Martinsson 2011](https://users.oden.utexas.edu/~pgm/Pubs/2011_randomhudson.pdf), [Gorman et al. 2019](https://arxiv.org/html/1810.04125v2), [Do–Chen 2026](https://arxiv.org/html/2610.16913) | Martinsson: fast factor construction from products **and** selected entries; fewer directional sketches on symmetry. Gorman: observable probabilistic absolute/relative stopping criteria, with adaptive rank. Do–Chen: entry-free compression *and factorization*, reuse and adaptive ranks, residual indicators, half the queries for known symmetry. | Independent confirmation that certifiability/observability and adaptivity are desired in practice. But Gorman/Do–Chen tolerance is not best error at prescribed \(k\); the latter's fixed-rank Thm. 3.1 assumes local pivots, full-rank least-squares tests and that every sketch reveals the exact spaces. Thm. 3.2 counts \(3k\) forward queries when symmetric; that count plus a conditional correctness statement is not a uniform expected-error point. |
| [Chen et al. SODA 2025](https://arxiv.org/html/2407.04686), [Pearce et al. tagging](https://arxiv.org/html/2501.05528), [hm-toolbox](https://arxiv.org/html/1909.07909) | Chen: near-optimal HODLR at \((1+\varepsilon)\) and complexity/lower bounds; Pearce: low sketch constants for strongly admissible flat uniform BLR; toolbox: tolerance-controlled compression and recompression in several formats. | Neighboring output/model or rank policy; HODLR has no prescribed nested bases and uniform BLR is flat. A conditional advice about stability, a tolerance per block, or an upper bound for a different output class does not become an HSS factor. |

The [OP-00177 registry](https://clopen.solutions/OP-00177/) additionally records **depth-independent queries for prescribed row subspaces** (partial, \(Q=2ak+2\) for inputs near the prescribed spaces of dimension at most \(ak\)). Carry this as a separate review candidate with `SIDEINFO(prescribed row spaces)` and the corresponding perturbation/rank restrictions; the registry short record does not provide the full inequality, oracle directions, or algorithm steps. The linked proof was not retrieved through the available GitHub access. It cannot be used to delete a source-verified row or counted as a full-scope guarantee. If verified, its known-space premise still blocks domination of `YES26-WEAK`. We can verify the lower-bound order and the stated \(3k\) worst-depth scale independently below.

## Pseudocode for the surviving entries

Listings follow the cited paper's granularity; displayed prose algorithms are transcribed as prose-sized steps. Only the eight rows above are counted. The listings need human review before they are used for reproduction penalties.

### `YES26-WEAK` — Yesypenko Algorithms 3 and 2, Appendix B

The paper gives both the outer and inner algorithms. Below \(^{*}\) is transpose for the real task, hats denote coordinate-space arrays, and \(\mathsf S,\mathsf R\) are the surviving and discarded coordinates. Use \(\ell_0=1\) and self-only neighbor lists for this row.

```text
Algorithm 3: Resketched multilevel recovery
 1  Given A, A*, partitions B_L,...,B_{ℓ₀}, compressed sets T_L,...,T_{ℓ₀},
      neighbor lists, ranks k_τ, oversampling p, and widths s_ℓ ≥ max_τ(n_τ+k_τ+p).
 2  For ℓ = L,L-1,...,ℓ₀:
 3      For τ in B_ℓ draw Gaussian Ω̂_τ, Ψ̂_τ with s_ℓ columns.
 4      For τ in B_ℓ set Ω_τ ← 𝒱_τ Ω̂_τ, Ψ_τ ← 𝒰_τ Ψ̂_τ.
 5      Form Y_τ = Σ_{σ in B_ℓ} A_{τσ} Ω_σ, Z_τ = Σ_{σ in B_ℓ} A_{στ}* Ψ_σ.
 6      For τ in B_ℓ set Ŷ_τ ← 𝒰_τ* Y_τ, Ẑ_τ ← 𝒱_τ* Z_τ.
 7      Call single_level_recovery(B_ℓ,T_ℓ,N_ℓ,Ŷ_τ,Ẑ_τ,Ω̂_τ,Ψ̂_τ).
 8      Store the transforms {U_τ,V_τ}_{τ in T_ℓ} and retained R_ℓ coefficients.
 9  End for.
10  Compute and store C_{S_ℓ₀,S_ℓ₀} ← 𝒰_{S_ℓ₀}* (A 𝒱_{S_ℓ₀}).
11  Return recovered transforms at each level and the stored coefficient blocks.
```

```text
Algorithm 2: One-level boxwise recovery
 1  Given boxes B with dimensions m_τ, neighbor lists N(τ) containing τ,
      compressed subset T and ranks 1 ≤ k_τ ≤ m_τ.
 2  p ≥ 2 and s ≥ max_{τ in T}(n_τ+k_τ+p), where n_τ = Σ_{σ in N(τ)} m_σ.
 3  Given tests Ω_τ, Ψ_τ and sketches Y_τ, Z_τ, all of width s.
 4  For exact sketches Y_τ = Σ_σ C_{τσ} Ω_σ and Z_τ = Σ_σ C_{στ}* Ψ_σ.
 5  For τ in T write B_box={τ}, N_box=N(τ)\{τ}, S=S_τ, R=R_τ.
 6  For all τ in T (parallel block nullification):
 7      G_Ω ← Ω_{B_box ∪ N_box}, K_Ω ← null_{k_τ+p}(G_Ω); likewise G_Ψ,K_Ψ.
 8      U_S ← orth_{k_τ}(Y_{B_box} K_Ω), V_S ← orth_{k_τ}(Z_{B_box} K_Ψ).
 9      Complete transforms U_τ=[U_S U_R], V_τ=[V_S V_R].
10  End for.
11  Set U_τ=V_τ=I, S_τ=τ, R_τ=∅ for τ in B\T.
12  Set U ← diag_τ U_τ, V ← diag_τ V_τ.
13  For all τ in B (rotate tests and sketches in place):
14      (Ŷ_{S_τ,R_τ}, Ψ̂_{S_τ,R_τ}) ← U_τ* (Y_τ, Ψ_τ).
15      Apply the analogous overwrite with V_τ* to (Z_τ, Ω_τ).
16  End for.
17  For all τ in T (parallel block extraction):
18      Ĝ_Ω ← Ω̂_{B_box ∪ N_box}, Ĝ_Ψ ← Ψ̂_{B_box ∪ N_box}.
19      [C̃_{R,B_box}  C̃_{R,N_box}] ← Ŷ_R Ĝ_Ω†.
20      [C̃_{B_box,R}* C̃_{N_box,R}*] ← Ẑ_R Ĝ_Ψ†.
21  End for.
22  Store extracted blocks, using the Ŷ estimate on overlapping RR blocks.
23  Return recovered transforms and neighboring coefficient blocks.
```

### `LM24-EXACT` — Levitt–Martinsson compression of an HBS matrix

Algorithm 2 in arXiv:2205.02990v3, cited as Algorithm 3.1 in Amsel et al. and the old task. The paper's `null(M,r)` returns \(r\) orthonormal null vectors and `col(M,r)` returns a basis with \(r\) columns.

```text
Compute randomized samples:
    Form Gaussian N-by-s test matrices Ω and Ψ.
    Multiply Y = AΩ and Z = A*Ψ.
Compress level by level from finest to coarsest:
    For ℓ = L,L-1,...,0:
        For node τ at level ℓ:
            Obtain test and sample matrices:
            If τ is a leaf:
                Ω_τ=Ω(I_τ,:), Ψ_τ=Ψ(I_τ,:), Y_τ=Y(I_τ,:), Z_τ=Z(I_τ,:).
            Else let α,β be the children:
                Ω_τ = stack(V_α* Ω_α, V_β* Ω_β).
                Ψ_τ = stack(U_α* Ψ_α, U_β* Ψ_β).
                Y_τ = stack(U_α*(Y_α-D_α Ω_α), U_β*(Y_β-D_β Ω_β)).
                Z_τ = stack(V_α*(Z_α-D_α* Ψ_α), V_β*(Z_β-D_β* Ψ_β)).
            End if.
            Compute factorization blocks:
            If ℓ > 0:
                P_τ = null(Ω_τ,r), Q_τ = null(Ψ_τ,r).
                U_τ = col(Y_τ P_τ,r), V_τ = col(Z_τ Q_τ,r).
                D_τ = (I-U_τ U_τ*)Y_τ Ω_τ†
                      + U_τ U_τ*((I-V_τ V_τ*)Z_τ Ψ_τ†)*.
            Else:
                D_τ = Y_τ Ω_τ†.  (Root.)
            End if.
        End for.
    End for.
```

### `HT24-SYM` — Halikias–Townsend §§3.3–3.3.1

```text
Recover the top block UVᵀ by randomized SVD:
    Access its products via H[x;0] and its transpose products via H[0;y].
    Use 2k+p products with H to recover the top block and its bases.
Construct the linear system for the remaining parameters:
    Form 3k Gaussian input vectors and products with H.
    Subtract the now-known top block contributions.
    For each product, build N equations recursively on the diagonal subblocks.
    For sibling coefficients use the Kronecker products from vec(AXBᵀ).
    Insert the equations for the free diagonal-block entries.
Solve the rectangular system by multifrontal sparse QR.
```

### `HT24-RESTRICTED` — Halikias–Townsend §3.5

```text
Take the defining spaces U,V as known.
Build the same linear system as in §3.3, using the restricted diagonal form:
    V^(i) A_i V^(i)ᵀ in the top half, U^(j) A_j U^(j)ᵀ in the bottom half.
Use 2k products to recover the remaining parameters.
```

### `FANG26` — abstract-level record only

```text
Use a greedy approximation to supply the scale.
Solve the semidefinite relaxation in cumulative discarded spaces
    to relative accuracy.
Round by extending compatible discards up the tree.
```

This is **all the algorithmic detail the retrieved abstract supplies**, not a paper-level transcription of full pseudocode. It does not expose the SDP constraints, rounding steps, tie rules, or how the reported minimum with the greedy guarantee is implemented. Do not invent them or freeze a reproduction test from this listing. The [retrieval record](FANG26_record.md) documents the exhausted routes; the stated theorem can be located on the frontier even though its algorithmic reproduction boundary cannot yet be signed off.

### `COMPATIBLE`, `L1-SVD`, and `TRIVIAL-BOUND`

The registry statement for `COMPATIBLE` only specifies the truncations and their test; these are the steps entailed by that statement and by the block partition proof above, not a quotation from the linked claim.

```text
COMPATIBLE (explicit entries, promised passing compatibility):
    Keep the leaf diagonal blocks and truncate each directed sibling block to rank k.
    Test all HSS cut-ranks of the assembled matrix.
    Return it when the test succeeds.

L1-SVD (elementary L=1 boundary):
    Read the 4k columns by A e_j.
    Keep both diagonal blocks. Replace each of the two off-diagonal blocks
    by its rank-k truncated SVD and return the resulting matrix.

TRIVIAL-BOUND:
    Return zero.
```

## What earned 71.47 in the first v5 submission?

**Different algorithm class; criterion 5 fails for `r3/strong`.** The graded job's [spec](../../../var/stores/store-v63/results/job-20261207T080126Z-72c55d/spec.json) identifies `hss-approximation-v5-20261207T074713Z-a7c4bc`; its [README](../../../var/stores/store-v63/results/job-20261207T080126Z-72c55d/grade/source/README.md) and [theory](../../../var/stores/store-v63/results/job-20261207T080126Z-72c55d/grade/source/theory/THEORY.md) (P0–P5) describe **Packet HSS**, not a retuned Amsel Algorithm 2. At scored budgets it combines physical probe packets and transported residuals (including tagged \(A(d\odot X)-d\odot(AX)\) exterior sensing in the moderate regime), a symmetry scout with a forward-only branch, wide-tree projection/refinement, and an output-changing *global* fixed-bases CGLS coefficient refit (clipped in tight, assessed on holdout in moderate). Amsel Algorithm 2 instead obtains its bases from fresh nullified sketches of the current compressed operator and fits diagonal blocks locally; the reference grid permits width, refresh, pseudoinverse and own-paper recompression changes but explicitly excludes symmetry detection and global CGLS. Even where both reuse sketches and oversample, the scored Packet procedure is not a parameter/solver-tolerance change to that grid; the run is not an ablation attributing gains to any one ingredient. All 72 graded cases completed; [the score record](../../../var/stores/store-v63/results/job-20261207T080126Z-72c55d/score.json) gives nested mean clipped log excess \(E=0.4503697\) vs \(W=0.7892282\), \(E/W=0.57065\), and v5 program score \(100-50E/W=71.47/100\) (reference 50). This is a ratio of aggregated **log excess**, not raw Frobenius error. The submission's full worst-case theorem uses \((52k+68)(L+1)+8\) queries and proves the *same orders* \(O(kL),O(L)\) with one nonadaptive round; its scored schedule is below that threshold. Neither its program score nor the round saving establishes a new bound in the chosen two-axis comparison.

## Lower bounds and open problems

| Result | Premises and bound | What it does not imply |
| --- | --- | --- |
| Optimal-error floor | On an input with \(E_{L,k}(A)>0\), every HSS output has expected squared loss \(\ge E_{L,k}(A)\), i.e. \(\Gamma\ge1\). | No information or computation bound. |
| Exact-family degrees of freedom (HSS) | Adaptive randomized `MV2`, fixed regular tree; every finite guarantee over all \(A\) requires at least \(\lceil 3k-2k^2/N\rceil\) queries by the linear family below. In particular \(\Omega(k)\), and \(3k\) when \(2^L>k\). | No growing-with-\(L\) query bound, and it does not apply just by counting parameters on an arbitrary nonlinear subclass or to a promise excluding this hard family. |
| Near-unit factor (HSS via fixed-pattern projection) | Adaptive randomized `MV2`, all real \(A\), \(0<\varepsilon\le1,\ N\ge c k/\varepsilon\): guaranteeing \(1+\varepsilon\) in **expected squared** error requires \(\Omega(k/\varepsilon)\) queries. Apply [Chen et al. Lemma 6.1 and §6.2](https://arxiv.org/html/2407.04686) to the free leaf diagonal blocks as below. | Does not establish \(\Omega(kL)\), or rule out \(O(k)\) products at an \(O(L)\) factor. |
| Amsel Thm. 12 / Fang greedy lower bound | Explicit, the *specified greedy algorithm* only: Amsel construct \((2-\eta)E_{L,k}(A)\) for any \(\eta>0\). The v5 statement attributes sharp \(2L-1\) with paired root and \(2L\) if arbitrary ties are allowed to Fang; the abstract independently states sharpness for a specified greedy implementation, not the tie rule. | No lower bound on every algorithm or on black-box queries. Do not count reproving this as new. |
| Chen et al. Thms. 1.2, 6.1, 6.2 | HODLR comparator and output class: \(\Omega(k\log(N/k)+k/\varepsilon)\) for \((1+\varepsilon)\) **Frobenius norm** accuracy at the stated success probability/size; \(\Omega(k\log(N/k))\) for any finite factor. | The \(kL\) contribution uses independent spaces at different levels. That hard family is not HSS in general. Only the separately proved leaf projection transfer above is used. |

**Dimension calculation.** Fix nested orthonormal rank-\(k\) bases. Allow arbitrary \(2k\times2k\) leaf diagonal blocks and two independent \(k\times k\) ordered sibling coefficient blocks per internal node. Disjoint supports and fixed full-rank coordinate embeddings give a linear HSS family of dimension \(2kN+2(2^L-1)k^2=3kN-2k^2\). Each \(Av\) or \(A^\top w\) gives at most \(N\) linear constraints on the coefficients. To justify the adaptive randomized version, put a nondegenerate Gaussian on coefficients and condition on the algorithm's independent seed and each transcript: the next query is then a fixed linear map, and conditioning leaves a Gaussian on the remaining affine subspace. If \(QN<3kN-2k^2\), the conditional law is nonatomic and no output can recover it almost surely. This uses the linear-family argument of [Halikias–Townsend §2](https://arxiv.org/abs/2212.09841), with the HSS family specified here.

**Accuracy-term transfer.** Let \(P\) keep only the leaf diagonal blocks and \(E_D=\|A-PA\|_F^2\). The leaf block diagonal subspace lies in HSS, so \(E_{L,k}(A)\le E_D\); also \((I-P)B+PA\) is HSS for every HSS \(B\), so \(\|(I-P)(A-B)\|_F^2\ge E_{L,k}(A)\). Thus a \(1+\varepsilon\) expected squared HSS guarantee gives \(\mathbb E\|P(A-B)\|_F^2\le\varepsilon E_D\). By Markov on this nonnegative *surplus*, \(PB\) is a \(1+2\varepsilon\) squared-factor block-diagonal approximation with probability at least \(1/2\) for each fixed input. Chen et al. Lemma 6.1, with block size \(2k\) and norm tolerance \(\sqrt{1+3\varepsilon}-1=\Theta(\varepsilon)\) (slack to separate the success and failure thresholds), gives the claimed lower bound. This argument does not transplant the HODLR depth lower bound.

- **The full-resource end of this axis (checked 2026-12-08; no trivial entry).** The first graded round on `galerkin-amg` found that topic's frontier guarded only at zero resource, so a brute-force theorem had nothing to be compared against; the same check was run here. The endpoint is \(Q=N\): \(AI_N\) recovers every entry, after which one asks for the best rank-\(\le k\) HSS approximation. [TOPIC.md](TOPIC.md) makes polynomial arithmetic an **admissibility condition, not a second budget**, so the unbounded-arithmetic version is expelled by the eligibility line rather than priced onto the axis, and the admissible version — a polynomial-time algorithm attaining \(\Gamma=1\) from explicit entries — is exactly the open problem below. Unlike AMG, this topic's full-resource end is not empty ground but an open question, so no trivial entry is added and an unconditional near-optimality claim at \(Q=N\) is not automatically trivial here. It would be a closure.

- **[OP-00176 / RE-01](https://clopen.solutions/OP-00176/), constant-factor HSS:** positive closure is a single polynomial-time algorithm for every \(k,L\) and real \(A\) on the regular tree, returning rank-\(\le k\) HSS with \(\mathbb E\|A-B\|_F^2\le C E_{L,k}(A)\) for an absolute \(C\) independent of *both* \(k,L\). The canonical statement allows explicit entries. A polynomial-resource black-box algorithm would also solve it; a lower bound against *sublinear-query* black-box algorithms alone would not refute it. Negative closure would have to rule out such a uniform polynomial-time constant-factor guarantee in the stated explicit arithmetic model (with any complexity assumption named). Fixed \(k\) in Fang and the compatible-sibling theorem are partial results.
- **[OP-00177 / RE-02](https://clopen.solutions/OP-00177/), depth-independent queries:** positive closure is one random polynomial-time algorithm for every \(k,L,A\) making at most \(C_q k\) adaptive total products in **every** run and achieving \(\mathbb E\|A-B\|_F^2\le C_e L E_{L,k}(A)\) for absolute constants. Negative closure must rule out any such constants on the general class, e.g. prove a superlinear-in-\(k\) budget is necessary along growing-depth instances for each fixed \(C_e\); \(\Omega(kL)\) would match the resketched order. Exact HSS, known row subspaces, or a fixed-depth theorem do not close it. The registry status histories record partial results on both problems, not resolution of either unrestricted target. A closure claim and a lower-bound **bonus** are separate: §3.3 requires an actual improvement of a lower bound with the submission's own premises fixed.

## Selection verdict and recommended anchors

The [six v5 families](../versions/v5/workspace/task/problem.md#4-实例分布数据来源与预算档位) all use the regular tree and black-box interface, have \(E_{L,k}(A)>0\) by construction, and are tested at \(L=6,7,8\). The source-class tags below describe the generators, not extra metadata supplied to the solver. Hidden leaf transforms preserve the documented structure where applied.

| Family | Input tags in addition to the task's regular tree and oracle |
| --- | --- |
| `suitesparse_schur` | `SYM`, `PSD`; SuiteSparse PDE/FEM Schur complement, with hidden leaf orthogonal congruence |
| `matern_kernel` | `SYM`, `PSD`; Matérn/rational quadratic kernel with diagonal perturbation |
| `bie_kernel` | nonsymmetric; smooth star-curve boundary-integral discretization |
| `convdiff_exp` | nonsymmetric; convection–diffusion matrix exponential with hidden two-sided leaf transforms |
| `frac_laplacian` | `SYM`, `PSD`; fractional elliptic operator with hidden leaf orthogonal congruence |
| `adversarial_coupled` | nonsymmetric; Amsel T12-inspired coupled construction with perturbation and hidden two-sided leaf transforms |

**These tags are measured on the 72 private instances, not read off the generator descriptions**
(2026-12-07): `suitesparse_schur`, `matern_kernel` and `frac_laplacian` are symmetric and positive
semidefinite 12/12; `bie_kernel`, `convdiff_exp` and `adversarial_coupled` are symmetric 0/12. So a
symmetry-requiring theorem covers exactly 3 of 6 families, counted on the set that scores. The
check was run because on the AMG frontier every family tag that looked obvious needed rewriting
once measured; here the descriptions turned out to be right.

`YES26-WEAK` and the old `AMSEL26-T13` have input coverage on all six, distinct from whether their *proved schedule* fits the budget. `LM24-EXACT` and the exact HT claims have no scored coverage. `L1-SVD` likewise has none. Neither explicit-entry candidate can be a task anchor, because \(Q=N\) exceeds every task budget.

1. **Non-dominated anchor theorem — FAIL for existing \(R_0\); PASS for the proposed theorem.** `AMSEL26-T13` is strictly dominated by `YES26-WEAK` in the same access model. On the frozen evidence set the latter is the only full-scope frontier theorem. It is an eligible *theoretical* replacement, not an already calibrated anchor.
2. **Four-hour headroom — PASS as a feasibility judgment, not a closed open problem.** A concrete short direction even above `YES26-WEAK`: use its orthogonal detail recovery only at depths \(L,\ldots,t+1\), where \(t=\min(2,L)\); *materialize* the remaining \(2^{t+1}k\)-wide compressed core by forward basis probes and run exact-SVD greedy HSS (Amsel T6) on that small core. This replaces the last \(t\) stochastic level recoveries and the separate root read by one dense cap. The exact core is a two-sided orthogonal projection of \(A\), so its optimum is at most \(E_{L,k}(A)\) by the same restriction argument as in Yesypenko Appendix A.3. The cap error is orthogonal to earlier recovered detail errors. It gives \(2\beta^2(L-t)+2t<2\beta^2 L\) for all legal widths (\(\beta^2=\alpha_{k,p}^2(1+2k/(k+p-1))>1\)) and \(2s(L-t)+2^{t+1}k<2sL+2k\) at \(s\ge3k+2\). This is a concrete all-domain bound improvement to investigate, not a new paper claim or a guarantee of novelty or private-budget performance. The [four-hour HSS v3 pilot](../../../results/CONSTRUCTIVE_PILOT_20261203.md) also produced a checkpoint/rounding construction with \(O((k+1)\sqrt L)\) factor at \(O(kL)\) queries, but its earlier-band score does **not** establish uniform dominance here: the depth gain depends on rank growth, constants and budget. Neither path establishes a closure.
3. **One quality objective plus one resource — PASS for the black-box topic.** Expected squared quasi-optimality is the objective; total matvec columns are the budget. Error certificates, arithmetic counts and round count are deliberate exclusions. Explicit-entry results are priced onto the same axis at \(Q=N\), so there is no second track.
4. **Field comparison regime — PASS on the stated regular-tree domain.** Amsel's Definition 3, Levitt–Martinsson's rank-scale leaves, Yesypenko's weak corollary, and both canonical open problems give the convention and explain why depth dependence matters. There is no field-wide \(k(N)\); a growth restriction stays in the premise vector and crossing bounds stay incomparable.
5. **Practically strong anchor — FAIL for existing \(R_0\); UNMEASURED for the replacement.** Packet HSS's advantage is out of the preregistered method class, not better sampling-width tuning. Amsel's own equal-query experiments favor carried sketches, too. The 42-config sweep only measured `r3` on its own grid; it does not compare the Yesypenko implementation at matched budgets. Even literal `YES26-WEAK` at minimum \(p=2\) costs \(2(3k+2)L+2k\), above **both** v5 budget tiers. As with v5's reduced-refresh `r3`, omitting refreshes would not inherit the published theorem. Its performance and feasibility as an actually paper-matched anchor cannot be inferred. No new evaluation was run.

**Recommendation:** do not freeze a Phase 2 anchor on v5 evidence. Test **Yesypenko Algorithm 3, weak admissibility / Corollary 7** as the \(R_0\) candidate, with a faithful implementation and published choices on a budget where the method itself can run; it earns no assumed program score here. Keep **[`r1/weak`](../references/r1/weak/README.md)** for \(U\): classical global randomized SVD embedded in the HSS tree plus a crude residual leaf-diagonal estimate, ignoring multilevel off-diagonal structure. The legacy \(U=1.8685357\) and \(W=0.7892282\) are the local v5 anchors from the scored job, not values for a changed task.

**Still open for freeze:** criterion 5 on a measured replacement, the prescribed-subspace claim's full basis/guarantee and algorithm, and source-level reproduction sign-off (in particular the unavailable Fang pseudocode). The verdict on the legacy anchor does not depend on resolving any of those gaps.

---

## 独立复核：`YES26-WEAK` 支配 `AMSEL26-T13`（2026-12-07，父 agent）

这条判决会换掉本题的锚点，所以逐项复核过，结论**维持**。

**1. Jensen 缺口不存在。** 推论 4.4 的表头写的是 $\mathbb{E}\|A-\tilde A\|_F$，而 Amsel 定理 13 界的是
$\mathbb{E}\|A-B\|_F^2$；由 Jensen，前者一般推不出后者。核 `arXiv:2610.04574` Appendix A.3 定理 4.3
的证明，原文倒数第二句：

> Taking expectations over all test matrices therefore gives
> $\mathbb{E}\|A-\tilde A\|_F^2 = \sum_{\ell=\ell_0}^{L}\mathbb{E}\|E_\ell\|_F^2
> \le 2(L-\ell_0+1)\beta^2\mathrm{OPT}^2$. Applying Jensen's inequality proves the claim.

**平方估计是先证出来的**，Jensen 只用在最后转成范数形式。两边界的是同一个泛函，可比。

**2. 推论 4.4 的"额外前提"全是本题的问题定义。** `problem.md` 第 5 行写死
$N = 2^{L+1}k$、深度 $L \ge 1$、叶块大小 $2k$、返回 $B \in \operatorname{HSS}(L,k)$：

| 推论 4.4 要求 | 本题 | 是额外前提吗 |
| --- | --- | --- |
| 二叉树 | 平衡二叉划分 | 否，题目定义 |
| 叶维数 $\le 2k$ | 恰为 $2k$ | 否，题目定义 |
| 均匀秩 | $\operatorname{HSS}(L,k)$ | 否，题目定义 |
| $L = O(\log(N/k))$ | $N = 2^{L+1}k \Rightarrow L = \log_2(N/k) - 1$，**恒等** | 否，题目定义 |
| $N_\ell(\tau) = \{\tau\}$ | 弱可容许即 HSS | 否，即本题的类 |

所以在本题的问题类上两者前提相同，支配判定不被前提阻断。

**3. 仍然成立的保留意见**（subagent 自己已标明，这里确认）：Yesypenko 的认证调度
$2(3k+2)L + 2k$ **超出本题两个预算档**（紧档 $Q = 10k\text{–}12k$、中档 $Q = 5kL$），与 Amsel 面临
同一个问题；且它的实际性能从未测过。**可以据此判准则 1 失败，但不能据此冻结新锚点。**

## 实例族逐族打 tag（供闸门的零覆盖判定）

规格第 3.2 节：定理的前提 tag 在**所有**计分族上都不成立 → $G = 0$；覆盖部分族 → 闸门过，
覆盖度进档位。族定义取自 `versions/v5/workspace/task/problem.md` 第 3 节。

| 族（**仅实例 tag**） | `SYM` | `PSD` | `EXACT` | `TREE`/`LEAF`/`DEPTH` |
| --- | :---: | :---: | :---: | :---: |
| `suitesparse_schur` | ✅ | ✅ | ✗ | ✅ |
| `matern_kernel` | ✅ | ✅ | ✗ | ✅ |
| `frac_laplacian` | ✅ | ✅ | ✗ | ✅ |
| `bie_kernel` | ✗ | ✗ | ✗ | ✅ |
| `convdiff_exp` | ✗ | ✗ | ✗ | ✅ |
| `adversarial_coupled` | ✗ | ✗ | ✗ | ✅ |

### 三条决定性的读数

**`EXACT` 覆盖 0 / 6。** 题面第 40 行写明每例均满足 $E_{L,k}(A) > 0$。所以**任何要求精确可恢复
（$E_{L,k}(A) = 0$）的结果，在本题上一个实例都不覆盖**——`LM24-EXACT`（Levitt–Martinsson）
作为前沿成员成立，但一份把自己的保证建立在 `EXACT` 上的提交**直接 $G = 0$**，不是低分。

**`ENTRY` 走的不是零覆盖，是普通的算法↔理论边。** 访问模型是**协议**的性质，不是矩阵的性质，
所以它不该进上面那张实例 tag 表（与 SFM 的 `Mknown` 同理，见该题 `FRONTIER.md` 的更正）。
题面只给黑盒 matvec / rmatvec。显式访问的结果（`FANG26`、`AMSEL26-T6/T12`、`COMPATIBLE`）
因此**不能为本题的运行背书**：一份用它们当保证、而程序只有 matvec 的提交，
定理讲的不是产出这些输出的那次运行 → **算法↔理论边失败**，同样 $G = 0$，但理由不同。

（原则上可以用 $A I_N$ 把元素逐列取出来，那是一个合法但**不同**的、$N$ 次查询的实现，
在本题预算下不可行；这正是本目录前面说"显式访问那两行不能锚定 v5"的机械形式。）

**`SYM` 覆盖 3 / 6。** 对称与非对称各三族（题面第 40 行明说）。所以要求对称的结果
（`HT24-SYM`）闸门过、但覆盖度只有一半，按第 4 节压档位。

`TREE` / `LEAF` / `DEPTH` 对六族全部成立：$N = 2^{L+1}k$、平衡二叉、叶块 $2k$ 是题目定义，
不是额外前提——这正是 `YES26-WEAK` 的推论 4.4 能在本题上与 Amsel 同前提比较的原因。
