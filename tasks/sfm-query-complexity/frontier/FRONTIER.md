# SFM value-query frontier — Phase 1, 2026-12-07

The [topic and comparison regime](TOPIC.md) fix the objective and resource. This is a literature freeze for review; a practical anchor is not certified merely by listing it here.

## TRIVIAL-BOUND (mandatory, zero-resource end)

**Premise tags: \(\varnothing\)**, relative to the base problem. No integrality, known scale, graph representation, sparsity, success parameter, or prior query transcript. At \(Q=0\) return \(\varnothing\); the gap is exactly \(f(\varnothing)-f^*=-f^*\). At \(Q\ge1\) query \(f(V)\), compare to the known \(f(\varnothing)=0\), and return the better endpoint; the gap is exactly \(\min\{f(\varnothing),f(V)\}-f^*\). Use one extra query if the oracle is supplied unnormalized and neither endpoint value is known. In v4 both endpoints are known equal, so returning either costs zero queries and has gap \(-f^*\).

```text
if Q = 0: return ∅
if f(V) < 0: return V
return ∅
```

In terms of magnitude parameters (not assumed given to the algorithm), its uniform gap bound is \(\min(M,nF)\) at \(Q=0\), and \(\min(M,\lfloor n/2\rfloor F)\) at \(Q\ge1\): telescope the marginal bound along the paths between a minimizer and each endpoint. Also, by submodularity on \(S^*,V\setminus S^*\), the **average** endpoint gap is at most \((\max_S f(S)-f^*)/2\). Thus the best endpoint inherits this bound, and if expectation is permitted (`R,E`), the same no-query endpoint rule with a fair coin has exactly that **average** gap in expectation; this is the endpoint observation in [Balkanski–Singer 2017](https://proceedings.neurips.cc/paper/2017/hash/c75b6f114c23a4d7ea11331e7c00e73c-Abstract.html). The expected profile does not entail a deterministic guarantee of the same size without a query.

Without a scale there is no finite absolute uniform gap. In v4 the endpoint has normalized gap \(1\), hence per-case raw error \(1\), **not** the empirical 0-score anchor. Compare endpoint certificates at equal specificity (instance-relative or uniform); do not compare a uniform bound numerically to a particular instance's \(-f^*\). In comparisons use the `∅` entry at its zero-query point and as a legal fallback at larger budgets. All nontrivial literature guarantees below require some positive query budget, so none covers its zero-query domain. A purported theorem with extra promises, at the same or higher budget, that proves no better gap than the endpoint is dominated. No separate penalty is needed.

## The full-resource end (checked 2026-12-08; no trivial entry needed)

The first graded round on `galerkin-amg` exposed a gap there: `TRIVIAL-BOUND` guarded the zero-resource end, nothing guarded the other end, and a theorem of the form *"at a large enough budget this is exact, under no assumption"* — i.e. brute force — had nothing to be compared against and formally dominated every member carrying a premise tag. That topic needed a dense-Cholesky entry. **This topic does not**, and the reason is worth recording so the absence does not read as an oversight.

The full-resource endpoint here is exhaustive search: query all \(2^n\) subsets, return the best, premises \(\varnothing\), gap exactly \(0\). It is admissible — [TOPIC.md §one resource](TOPIC.md) does not charge arithmetic, so the pure \(\mathrm{EO}\) model permits it — but it is **strictly dominated by `EXACT`**, which reaches the same gap under the same empty premises at \(O(n^2\log 2n)\) queries. That is the entire content of polynomial-time SFM, and it means the full-resource end of this frontier is already held by a real theorem, strictly better than the trivial one. Listing the endpoint as a surviving profile would contradict the ledger below; it is recorded here as the definition of the axis end and nothing more.

Consequence for scoring, identical to AMG's: an unconditional-exactness claim whose budget is superpolynomial is **dominated** (band 20), here by `EXACT` rather than by a trivial entry.

## Premise tag dictionary

The base (`∅`) is arbitrary real-valued submodular \(f\), exact adaptive classical **value** access only; no extra information, no probability of failure granted, and the full parameter domain. Vectors below list only additions. Stronger assumptions are greater in the subset order, after the stated implications are expanded.

| Tag | Meaning and why it is an axis |
|---|---|
| `Q≥b` | The theorem is certified only once the available budget reaches a specified bound \(b\). This domain premise is not an extra measured resource. An exact endpoint is a zero-gap certificate only on its stated budget domain. |
| `A` | The caller supplies and permits a positive additive tolerance. An exact guarantee can serve an `A` request, not vice versa. A restricted tolerance interval is a **separate** domain tag (e.g. `0<δ≤M`, `δ≤M/√n`). Merely handling \(\delta\ge M\) by the endpoint is not a theorem restriction when that branch has been supplied and charged. |
| `R`, `E`, `Pρ`, `Qexp` | Randomness-dependent guarantee; the caller permits, respectively, expectation for the objective, failure probability \(\rho\) for the objective, or expected rather than hard-budget use. `E`, `Pρ` and `Qexp` carry implicit `R` where the published method is randomized; they are not interchangeable. Legal implications require an explicit conversion and its query cost; e.g., ALS20's Markov-plus-repetition. A deterministic algorithm carries none of these. Random bits with a guarantee uniform in every seed and a hard budget do not change the premises. |
| `I`, `I_h` | Integer-valued \(f\), or values on a supplied quantum-\(h\) lattice after shifting; `I` is `I₁`. Positive precision plus lattice is how LSW15 and ALS20 get exactness. Exactness for real functions is not an integrality premise. |
| `Mknown`, `Fknown`, `Lknown` | Respectively, an upper bound on the absolute value range, an upper bound on the extreme marginals, and an upper bound on the relevant continuous Lipschitz norm supplied as data. `[-1,1]` is `Mknown=1`, not `I`. Bounds expressed in terms of **actual** \(F,M\) or an algorithm-computed bound do not themselves require access to those numbers. Computing \(F\) from singletons, complements and \(V\) costs at most \(2n+1\) calls; \(nF\) then bounds \(M\), but substituting it can change an \(M\)-sensitive bound by a power of \(n\). |
| `range/domain`, `GEOM(κ₀)` | Any actual restriction beyond a scale definition: e.g. \(M=\mathrm{poly}(n)\), \(\delta/M\le n^{-\alpha}\), \(k=\widetilde O(1)\), \(M/\delta\) confined to a crossover interval, or an a priori bound \(\kappa_B\le\kappa_0\) on a polytope condition parameter. Constants in exponents, validity ranges and failure parameters must be stated when used. Neither a paper's example regime nor a benchmark-only size/window is inferred as a premise of its general theorem. |
| `K(k)` | It is promised that some minimizer has cardinality at most a supplied \(k\). Do not assume every minimizer is sparse, that the sparse set is known, or that \(k=O(1)\). ALS20 and CGJS23 explicitly advertise improvements in this parameter. |
| `QUAD`, `EDGE(m)`, `EDGE-I(w)`, `UNIT-ST` | A hidden submodular quadratic set function (equivalently, a weighted graph cut plus a modular term); at most a supplied \(m\) nonzero pair coefficients in the sparse variant; a pinned undirected cut up to an additive constant with integral total capacity at most \(w\) **per unordered pair**; or its simple unit-capacity slice \(w=1\). `EDGE-I(w)` implies `QUAD` and `I` in the normalized convention. No edges, graph, partition or decomposition are supplied by these tags. |
| `MOD`, `MON`, `SYM`, `COMP(r,k)`, `CURV(c)`, `BAL`, `NO-ELIM` | Modular, monotone (specified direction), symmetric, sum of \(r\) local submodular terms of arity at most \(k\), a specified curvature bound with its marginal/sign assumptions, balanced endpoints, and no variables with a strict trivial fixing marginal. `MOD` implies `QUAD`; `SYM` implies `BAL`, but `BAL` does not imply `SYM`. A boolean subclass promise is not a guarantee of how parameters scale. |
| `FO`, `TERM`, `REP`, `COMPARE`, `PASSIVE`, `QCOH` | Distinct access models: a supplied Lovász first-order/separation oracle; separate term/exchange-capacity oracles; an explicit graph/decomposition/weights/supports; a comparison-only oracle; passive labeled samples; coherent quantum value access. A full graph cut oracle for a pinned problem is also extra access unless simulated. Do **not** plot one call to a richer interface as one value call. A classical comparison can instead be charged as at most two values. A passive-sample lower bound need not hold for actively chosen sets. |
| `NONTRIV`, `FEAS(C)`, `DECIDE` | Forbid endpoints, impose a different feasible family, or return only a decision/value rather than a minimizing set. These are scope tags: such results are not Pareto points for the unrestricted output problem unless a reduction preserves the objective and charges its value queries. |

`Q≥b` is compared by inclusion of budget domains: a result with an equal/better sufficient budget has the weaker restriction. It is not compared by spelling one symbolic budget differently from another. Introduce tags for actual published restrictions, not for whether a method advertises parallelism, implementation speed, exact real arithmetic, or a computable dual certificate. None of those is scored here. Arithmetic matters later when deciding whether a paper is a viable practical anchor.

## Extracted literature ledger

In the ledger, \(b\) is a sufficient number of value calls for the displayed gap, not an asserted lower bound or an observed query count. Invert it to read the objective at a fixed budget. Big-O comparisons below refer to uniform growth envelopes on the entire domain, with dimension-independent constants; equal orders do not establish strict constant dominance. No finite-size inequality is inferred from a big-O. Logs are floored at 1 and an initialization/rounding pass is charged where required. `w.h.p.` uses the paper's stated polynomial failure convention.

| Source / claim | Extra premises, besides the displayed budget domain | Sufficient budget \(b\) and gap | What the source advertises |
|---|---|---|---|
| [EN26 v2](https://arxiv.org/abs/2610.25403v2), Thm. 1 / §§8–10 (separate implementations) | det `∅`; randomized `Pρ` | \(O(n^2\log(2n))\), gap \(0\) under respective contract | Same query order as Jiang, but polynomial arithmetic; its deterministic implementation has the same query order as its randomized one. |
| [Jia23](https://doi.org/10.1145/3566050), Thm. 1.3(a,b); [JLSZ24](https://arxiv.org/abs/2304.03426) | `∅` for the value-query reading of the integral-**minimizer** reduction; Jia23 §6 writes integer function values but the reduction extends to real values (below) | \(O(n^3\log\log n/\log n)\) (Jia23(a)), \(O(n^2\log(2n))\) (Jia23(b)), \(O(n^3\log(2n))\) (JLSZ24), exact | Separate query count from arithmetic cost: Jia23(b) uses exponential auxiliary time; do not throw it out of the theory comparison for that reason. |
| [LSW15](https://arxiv.org/abs/1508.04874), Thm. 42, §§14 Thm. 66 and Thm. 67–Cor. 70 (`CP-LOG`) | `A`, or `I` for exact; sharper \(M\) form uses `Mknown` | \(O(n^2\log(2+M/\delta))\), gap \(\delta\), by the volume argument with tolerance \(\delta\); use \(nF\) if no range is supplied. Exact integer: Theorem 66 \(O(n^2\log(2+nM))\); Cor. 70 \(O(n^2\log(2+M))\). | Lovász cutting planes give logarithmic accuracy dependence. The main and alternate cutting planes have different bounds. Integrality enters only in rounding to exactness, not in approximate convex optimization. |
| [CJK14 proceedings](https://proceedings.neurips.cc/paper_files/paper/2014/file/1dc9398707356a25bbcf61f7b3aa682e-Paper.pdf), Alg. 1, Thms. 1, 4–5 | approx `A`; exact `I` | \(O(n+n^5F^2/\delta^2)\), gap \(\delta\); \(O(n+n^5F^2)\), exact | First pseudopolynomial Wolfe bound, improving knowledge of a practical algorithm, not the general SFM query record. |
| [CJK2 author revision](https://deeparnab.github.io/PUBS/CJK2.pdf), Alg. 1, Thms. 1, 4–5 | approx `A`; exact `I` | Approximation uses \(O(n(1+nD_B^2/\delta^2+\log_+(nR_B^2/\delta^2)))\), where \(D_B\) and \(R_B\) are the base-polytope diameter and a bounding radius about the origin. Exact: \(O(n+n^3F^2)\). | Same Wolfe core, better iteration analysis and best-prefix rounding. Must not silently substitute it for the archival reference theorem. \(D_B\le 2\sqrt n F\) and \(D_B\le 6M\). |
| [Lacoste-Julien–Jaggi 2015](https://arxiv.org/abs/1511.05932), Thm. 1, Algs. 1–5 | `A` after discrete rounding; no condition-number promise unless claimed bounded | Linear rate for the quadratic base objective, with inverse rate proportional to \(\kappa_B=(D_B/\mathrm{PWidth})^2\); a discrete bound must include this factor and charge rounding. | Global geometric convergence for away-step, pairwise, fully corrective and Wolfe; it is **not** a range-independent logarithmic-accuracy bound. |
| [Bach 2013](https://arxiv.org/abs/1111.6453), §10.8, Props. 10.4–10.6 (`PG`) | `A`; no sign premise after charged reduction; the separate tighter global-range specialization uses `Mknown` | Full greedy projected subgradient / quadratic conditional gradient, \(O(n+n^3F^2/\delta^2)\), gap \(\delta\). Diagonal projected variant \(O(n+nW^2/\delta^2)\), \(W\) the sum of enclosing coordinate widths (below). With a supplied range, plain full-gradient projection gives \(O(n+n^2M^2/\delta^2)\), since any greedy subgradient has \(\ell_2\)-norm at most its \(\ell_1\)-norm \(3M\) (CLSW17, Thm. 3 and Lemma 5). | Deterministic first-order guarantee and explicit threshold rounding. A computable dual certificate is not a scoring axis. |
| [CLSW17](https://arxiv.org/abs/1610.09800), Thms. 8, 13 (`CLSW-I`, `CLSW-IK`) | `I,Mknown`; add `K(k)` for sparse version | \(O(nM^3\log(2n))\) and \(O((n+kM^3)\log(2n))\), respectively, exact | Deterministic pseudopolynomial; useful at small range and not superseded by a *randomized* pseudopolynomial rate. |
| CLSW17 general/sparse approximation; [HRRS21 classical](https://arxiv.org/abs/1907.05378); [ALS20](https://arxiv.org/abs/1909.00171), Thm. 1 (`ALS-A`) | `A,Mknown,E` or `Pρ` as proven; `K(k)` for sparse version | Relative accuracy \(\eta=\delta/M\): \(\widetilde O(n^{5/3}/\eta^2)\), \(\widetilde O((n+k n^{2/3})/\eta^2)\) (CLSW17); \(\widetilde O(n^{3/2}/\eta^2)\) (HRRS); \(\widetilde O(n/\eta^2)\) (ALS20); gap \(\delta\) under each contract | Avoid buying full greedy chains by sparsely updating estimated Lovász subgradients. ALS uses dyadic differences, not cutting planes. |
| ALS20 Thm. 1 integer specialization and Thm. 2 (`ALS-KI`) | `I,Mknown,Pρ`; add `K(k)` for Thm. 2 | \(\widetilde O(nM^2)\) and \(\widetilde O(kM^2)\), exact w.h.p. | Pseudopolynomial and, with sparse minimizers, even sublinear in \(n\) for stated small-\(M,k\) regimes. The real approximation theorem does not require integer values. |
| [CGJS23-Sparse](https://arxiv.org/abs/2309.16632v2), Thms. 1.1–1.3 (`CGJS-KW`, `CGJS-KS` for 1.2/1.3) | `K(k)`; `A` for 1.1/1.2, `Pρ` for 1.2/1.3 | \(\widetilde O(n^2 k^7\log(2+M/\delta))\), deterministic gap \(\delta\); \(\widetilde O(n k^{12}\log(2+M/\delta))\), gap \(\delta\) w.h.p.; \(\widetilde O(n k^{13})\), exact w.h.p. (v2 §6.4). | First-order sparse dual certificates; lower-degree polynomial in the weak than the strong theorem. This is not the NeurIPS 2023 parallel paper below. |
| [CGJS23-Parallel](https://arxiv.org/abs/2309.04643), Thms. 1.3–1.4, 2.5 | exact `I,Mknown` (1.4 deterministic; 1.3 randomized); approximate `A,Mknown,Pρ` | \(\widetilde O(n^2 M^2)\), \(O(n^{M+1})\), exact; \(\widetilde O(n^2/\eta^2)\), gap \(\delta\) | Low depth, not a second quality or resource axis. Its large-range 2-round bound is not polynomial in \(n,M\). |

### Structural and access boundary ledger

| Source / claim | Premises in its native model | Result and comparison disposition |
|---|---|---|
| Classical singleton / pair reconstruction (`MOD`, `QUAD`; [Bach 2013 §6.2](https://arxiv.org/abs/1111.6453), [ASW25 §1](https://arxiv.org/abs/2410.18704)) | `MOD` or `QUAD` | Exact deterministically in \(n\) or \(n+\binom n2\) value calls. Recover coefficients and solve the explicit cut; no graph is supplied. Covers weighted terminal-cut-plus-modular inputs, not arbitrary graph-representability with hidden auxiliary nodes. |
| [Bshouty–Mazzawi reconstruction](https://arxiv.org/abs/2306.10182), cited as Lemma 2.3 in the CUT survey/results therein (`QUAD-m`) | `QUAD,EDGE(m)` after simulation; native additive graph oracle | \(O(n+m\log(2n)/\log(2+m))\), deterministically exact, using their nonadaptive existence result and \(n\) singleton queries; construction may be expensive. Their constructive adaptive deterministic bound has an additional \(m\log\log m\) term. A randomized Choi reconstruction has the first query order, not a way to remove the `EDGE(m)` promise. |
| [RSW18](https://doi.org/10.4230/LIPIcs.ITCS.2018.39), [ASW25](https://arxiv.org/abs/2410.18704), [JNS26](https://arxiv.org/abs/2510.18274), [Faster APMC](https://arxiv.org/abs/2511.10036) | Undirected cut oracle, with terminals pinned for the target; see conversion below | Exact \(s\)–\(t\) cuts: RSW18 randomized \(\widetilde O(n^{5/3})\); JNS26 randomized \(\widetilde O(n^{8/5})\); Faster APMC randomized \(\widetilde O(n^{3/2})\) (`ST-R`), yields a **witness cut** for a pair (Theorem 1.2 and proof of Theorem 2.3). These use `UNIT-ST,Pρ`. ASW25 Theorem 1.2 (`ST-D`) is deterministic \(\widetilde O(n^{5/3}w)\), with `EDGE-I(w)`; extract the shore by one residual BFS. Its truly subquadratic conclusion needs, e.g., \(w=O(n^{1/3-\gamma})\) for fixed \(\gamma>0\); the bound itself has no such restriction. |
| [PRW24](https://arxiv.org/abs/2211.04506), Alg. 4.5 / Thm. 4.13 (`QUAD-A`) | Weighted undirected cut queries, all-cut sparsification; normalized to `QUAD,A,Pρ` by the wrapper below | \(O(n\log^3(2n)(\log(2n)+1/\varepsilon^2))\) value queries for a cut sparsifier, giving additive gap at most \(2\varepsilon C^*/(1-\varepsilon)\) with cut distortion \(1\pm\varepsilon\), \(C^*\) the equivalent minimum terminal cut before the known shift. The paper's sparsifier theorem is useful even though its main application is **max**-cut. RSW18's unit-capacity sparsifier is its unweighted predecessor. |
| RSW18 / [AEG+22](https://arxiv.org/abs/2201.05674) / MN20 / [FMS26](https://arxiv.org/abs/2611.03107) | `SYM,NONTRIV` and undirected cut; weight and probability restrictions differ | Nontrivial global min-cut: linear randomized queries unweighted, near-linear randomized queries weighted, and \(O(n^{3/2}\log^3(2n)(\log\log(2n))^2)\) deterministic weighted in FMS26. FMS26's \(O(n)\) terminal certificate is **not** a terminal cut finder. In unrestricted SFM symmetric \(f\) already has an endpoint optimum. |
| [ASW26 directed unit cuts](https://arxiv.org/abs/2607.26630), [Fleischmann–Mukhopadhyay–Sanyal 2026](https://arxiv.org/abs/2611.06906) | Unweighted directed graph, access to **all outgoing cuts**; latter `DECIDE` | The former's \(O(n^{9/5}\log n)\) deterministic \(s\)–\(t\) upper bound is meaningful in its native model, but its pseudo-orientation routine uses outgoing cuts outside the pinned domain; an equivalent simulation under just pinned values is not supplied. The latter is a reachability decision protocol, not minimization with a cut witness on both outcomes. Neither applies to the weighted, shifted GENRMF instances by citation alone. |
| Queyranne / [symmetric comparison minimization](https://arxiv.org/abs/2610.10518) | `SYM,NONTRIV`; latter `COMPARE`, also downward-closed variants `FEAS(C)` | \(O(n^3)\) calls in their own models; \(O(n^3)\) comparisons can be simulated by \(O(n^3)\) values but the output domain remains different. |
| [Bach §§10.9,12](https://arxiv.org/abs/1111.6453), [Jegelka–Lin–Bilmes 2011](https://proceedings.neurips.cc/paper/2011/hash/d81f9c1be2e08964bf9f24b15f0e4900-Abstract.html), [AKMSV21/DJL22](https://arxiv.org/abs/2208.03811), [Iyer–Jegelka–Bilmes 2013](https://papers.neurips.cc/paper_files/paper/2013/file/c1e39d912d21c91dce811d6da9929ae8-Paper.pdf) | `COMP`, `TERM` or `REP` for decomposition/graph/majorization methods; `CURV,FEAS(C)` for curvature-dependent constrained approximations | Component queries, proximity/exchange routines, explicit weights or a feasibility constraint do not yield a total-query guarantee in this model. E.g. DJL22 Thm. 1.4 gives \(O(rk^2\log(rk/\delta))\) *component* evaluations in its equal-\(r=n\) formulation; the hidden sum does not provide those. |
| [Bach §§7.4–7.5, 10.5–10.6](https://arxiv.org/abs/1111.6453), [Ding–Udell et al., L-KM](https://arxiv.org/abs/1807.07531) | General Lovász affine-model algorithms; L-KM's smooth linear-rate theorem needs a smooth strongly convex **composite term** | Kelley/simplex finite generation alone gives no competitive bound: even allowing all greedy orders costs up to a factorial number of chains. Bach discusses generic \(1/\sqrt t\) rates and empirical ACCPM advantages but gives no sharper dimension-explicit discrete SFM query bound for its practical §10.6 variant. L-KM's composite rate cannot be copied to the unsmoothed cube-constrained Lovász objective. Retain the algorithms as related-work comparators, not an extra certified practical anchor. |
| [HRRS21 quantum](https://arxiv.org/abs/1907.05378) and ALS20 continuous extensions | `QCOH`, or functions on a different domain | Neither shares classical subset value calls and unconstrained discrete gap without a reduction. |

For `QUAD`, \(f(S)=\sum_{i\in S}a_i-\sum_{\{i,j\}\subseteq S}b_{ij}\), \(b_{ij}\ge0\). Thus \(\sum_{i\in S} f(\{i\})-f(S)\) simulates an additive edge-sum query, and \(\tfrac12 b_{ij}\) are the weights of an equivalent undirected cut plus a modular term. Write the normalized pinned objective as \(p(S)=c_{\mathrm{internal}}(S)+d(S)\). Learn \(d_i=[p(\{i\})+p(V)-p(V\setminus i)]/2\) in \(O(n)\) calls; \(c_{\mathrm{internal}}(U)=[p(U)+p(V\setminus U)-p(V)]/2\). Use terminal weights \((-d_i)_+\) from \(s\) and \((d_i)_+\) to \(t\). If the original graph was simple undirected unit, the equivalent graph is also simple unit; if the original weights were bounded integers, the bound and integrality are preserved. Each full cut query on this **equivalent** graph uses at most two pinned-value calls, plus a known terminal sum. Subtract the cost \(C_0=\sum_i(-d_i)_+\) at the empty pinned set to recover \(p\). Thus PRW24's multiplicative guarantee on the **unshifted graph cut** translates to the additive gap above; for a target \(\delta\), pick distortion \(\varepsilon=\delta/(4C_0)\) when \(0<\delta<C_0\), else the empty set suffices. No global range bound need be supplied for that claim. This conversion does not turn a weighted or arbitrary modularly shifted input into a unit graph.

## Dominance calculation

Use premise inclusion and no larger sufficient budget for the same (or stronger) gap contract on **all** of the dominated result's domain. A weaker precision requirement is not a smaller gap. Where a paper hides logarithms, expand them if they determine the comparison; keep a row if an alleged inequality cannot be established. In particular there is no assumption \(\log(1/\eta)=O(\log n)\). Two asymptotically equal points can have different algorithms; keep both transcriptions, count the point once when the premise/guarantee profile is the same. A proof using one algorithm with two correctness analyses may take the better **proved** bound without running both algorithms.

| Direction tested | Premises and whole-domain inequality | Decision |
|---|---|---|
| `EN26-det` → EN26-randomized; Jia23(a), JLSZ24, LSW15 strong, older general strongly polynomial bounds | Same real domain; no failure allowance; \(n^2\log(2n)\) vs the same or asymptotically larger budgets, gap \(0\). | Delete the randomized EN implementation as a frontier **point** and older slower rates. Do not prohibit their use as known related algorithms. |
| `EN26-det` ↔ Jia23(b) | Same premises, exact, same stated \(n^2\log(2n)\) query order; neither establishes a strictly smaller constant. Polynomial vs exponential arithmetic is not an axis. | Tie, keep both algorithms at `EXACT`. Only EN is a plausible implementation anchor of the two. |
| `EN26-det` → archival and revised Wolfe **integer** endpoints; LSW15 Thm. 66 **integer** | Strictly weaker input assumptions; \(F,M\ge1\) for nonconstant integer inputs. \(n^2\log(2n)\lesssim n+n^3F^2\le n+n^5F^2\), and \(\log(2n)\lesssim\log(2+nM)\). Constant input handled separately. | Delete all three exact statements. This does **not** delete a real-valued approximation theorem at small budgets. |
| `EN26-det` ↔ LSW15 Cor. 70 **integer** | The latter supplies a bound tight enough to retain \(\log(2+M)\), which can stay constant; EN applies to real inputs and is better as \(M\) grows. | No dominance. Record Cor. 70 as the \(\delta<1\) slice of `CP-LOG`. |
| `PG` and `WOLFE` (CJK2) → archival `CJK14-A` | Same real deterministic additive contract. \(n+n^3F^2/\delta^2\lesssim n+n^5F^2/\delta^2\); CJK2 has the same improvement since \(D_B^2\lesssim nF^2\) and the additional log is bounded by the polynomial term when \(\delta\le nF\). Coarser tolerance is available by the trivial branch. | Delete the archival approximate statement. The sharper author revision is a different bound/rounding statement; do not identify it with the v4 anchor. |
| `CP-LOG` ↔ `PG` / `WOLFE`; `EXACT` → these approximate rows? | At \(\delta=\Theta(nF)\), full first-order guarantees can cost \(O(n)\) (Wolfe may also pay its \(O(n)\) log floor), while CP takes \(O(n^2)\) in its stated envelope. At \(\delta/F\to0\), the logarithmic CP bound beats inverse-square certificates; the geometry-dependent Wolfe logarithmic variant has a potentially growing prefactor. `EXACT` does not match the \(O(n)\) coarse budget. | Keep CP and both first-order profiles. No fixing \(\delta\) to prove dominance. |
| Diagonal `PG` → Bach Prop. 10.6 stated width-squared rate; diagonal `PG` ↔ `WOLFE` | On Bach's reduced domain \(W^2\le n\sum_i\alpha_i^2\), strict for unequal widths, with the same charged passes. For CJK2 the factor is \(nD_B^2\), **not** \(n\sum_i\alpha_i^2\). E.g. a shifted rank-one uniform matroid can have \(W=n,\ D_B=\sqrt2\); a single interacting pair with other coordinates of zero width has \(W=O(1)\), while \(nD_B^2=\Theta(n)\) on the unreduced Wolfe domain. | Delete Bach's weaker stated FW rate here, not the FW algorithm from related work. Keep both `PG` and `WOLFE` (distinct actual instance parameters). |
| `CLSW-I` ↔ `EXACT`; `CLSW-IK` ↔ `CLSW-I` | Constant \(M\): \(nM^3\log(2n)\ll n^2\log(2n)\); large \(M\) reverses it. `K(k)` can reduce \(kM^3\) relative to \(nM^3\) but restricts the class. Neither randomized ALS specialization narrows a pathwise lower error at equal premises. | Keep both deterministic integer profiles. |
| `HRRS-A` → CLSW17 **generic** approximate | Same rescalable bounded real, expectation, and accuracy regime. The classical HRRS loop uses \(O(n/\eta^2)\) steps in batches of length \(\lceil\sqrt n\rceil\); the per-step query overhead is polylogarithmic in \(n\), not in \(1/\eta\). This replaces \(n^{5/3}\) by \(n^{3/2}\) with the same \(\eta^{-2}\) factor. | Delete CLSW17 generic approximate. Its sparse theorem remains separate. |
| `ALS-A` ↔ `HRRS-A` / `CLSW-AK` (CLSW17 Thm. 13 sparse real) | ALS wins the \(n\) exponent against generic methods for fixed \(\eta\). Its published Alg. 1 horizon-dyadic proof uses \(O(\log^3(2T))\) variance and \(O(T\log(2T)\log(2n))\) query work for \(T\) iterations, unlike a fixed-size HRRS/CLSW batch. A sufficient ALS bound can therefore have powers of \(\log(2+n/\eta)\) where the fixed batches have only \(\log n\). At \(k=O(1)\), CLSW-AK's leading term is already \(n\); at \(k\) comparable to \(n\), HRRS improves its leading exponent. Neither is a uniform elimination on the entire \((n,\eta,k)\) domain. | Keep all three approximation profiles under the pointwise rule; the usual literature statement “ALS improves HRRS” refers to the displayed \(n\)-dependence, not an accuracy-uniform constant or polylog comparison. |
| `ALS-KI` → ALS20 dense integer corollary | At \(k=n\) the sparsity promise is automatic; same \(\widetilde O(nM^2)\) and high-probability exactness, sharper when a small \(k\) is supplied. | Keep the parameterized integer profile, with both dense and sparse implementations recorded. |
| `PG-M` / `CLSW-I` → CGJS23-Parallel | Full deterministic projected gradient with supplied \(M\) uses \(O(n+n^2/\eta^2)\); its integer version can use deterministic CLSW-I instead. For CGJS23 Thm. 1.3 use PG at \(\delta<1\), not \(nM^3\log n\) when \(M\) is large. For Thm. 1.4 compare its stated \(n^{M+1}\) to \(nM^3\log(2n)\), uniformly for \(M\ge1,n\ge2\). No rounds objective. | Delete these advertised parallel tradeoffs as total-query points. |
| `CP-LOG` with supplied \(M\) → `PG-M` branch | On the same supplied scale, \(\log(2+M/\delta)\lesssim 1+(M/\delta)^2\); strict as \(\delta/M\to0\). The no-supplied-range diagonal PG branch is different: its coarse gap uses measured widths, not a supplied \(M\). | Drop only the weaker `PG-M` claim; the `PG` member stays. |
| `CP-LOG` → CGJS23-Sparse 1.1; `CGJS-KW` ↔ `CGJS-KS` / `ALS-KI` | CP's no-sparsity deterministic bound using computed \(F\) is at most \(O(n^2\log(2+nM/\delta))\), within the published \(n^2k^7\) bound with its logs. For sequential sparse methods, \(k^{12}\log(2+M/\delta)\) and \(k^{13}\) cross as precision varies. ALS exact can be sublinear for small \(M,k\) but needs lattice/range; CGJS-KS is magnitude-independent and real-valued. | Delete 1.1 total-query point. Keep both sequential profiles and the ALS integer point. |
| `QUAD` ↔ `EXACT`; `QUAD-m` ↔ `QUAD`; `MOD` ↔ `QUAD-m` | Quadratic recovery saves a \(\log n\) in the advertised exact budget but promises degree ≤2. Edge-count dependence can save a power for sparse quadratic inputs but requires the `EDGE(m)` promise; \(m=0\) specializes to `MOD` with the same \(n\)-query order. No implication from total value boundedness or `K(k)` to these structural classes. | Keep `QUAD`, `QUAD-m`, `MOD`; no special duplicate for \(m=0\). |
| `ST-R` → RSW18 and JNS26 terminal random bounds; `ST-R` ↔ `ST-D` | Same pinned unit structure and high-probability contract in the random comparison, \(n^{3/2}<n^{8/5}<n^{5/3}\) up to \(n\)-logs only. ASW25 has no permitted failure and also covers bounded integral weights. Its larger exponent does not dominate the probabilistic faster point. Neither direction subsumes `QUAD` on arbitrary real weights. | Delete older randomized terminal rates; keep `ST-R` and `ST-D`. |
| `QUAD-A` ↔ `QUAD`, `ST-R`, `ALS-A` | At fixed relative cut precision the sparsifier works with \(\widetilde O(n)\) queries, so neither the weighted exact reconstruction rate nor the unit exact rate dominates it. Arbitrarily fine accuracy reverses the query order, and it has a failure allowance. ALS uses its known full range and a different logarithmic/accuracy profile; it does not supply the same guarantee in the intrinsic shifted-cut scale. | Keep the randomized weighted approximate profile; the unit sparsifier is a specialization in the same profile. |
| `TRIVIAL-BOUND` ↔ remaining rows | No remaining guarantee improves it **at zero queries** on unrestricted real inputs. Conversely the endpoint has positive gap for functions with strict interior minima where those results certify a smaller gap. Endpoint-optimal subclasses (e.g. symmetric unconstrained) supply no extra upper-bound algorithm. | Retain `TRIVIAL-BOUND`. |
| `EXACT` → exhaustive search over all \(2^n\) subsets | Same empty premises, same zero gap, \(n^2\log 2n \ll 2^n\). | Delete the full-resource endpoint. Unlike `TRIVIAL-BOUND` at the other end, it is not retained: a real theorem already holds that end. |

The remaining cross-groups can be ruled out without comparing exponents: `I,Mknown` does not subsume real unrestricted or `K(k)` bounds; `K(k)`, `QUAD`, `EDGE(m)`, `MOD` and `UNIT-ST` only have the inclusions in the dictionary; loss in the guarantee contract (`Pρ` or `E`) cannot dominate a pathwise statement. For weaker-premise exact vs restricted exact with a smaller bound on some slice, the smaller-budget slice defeats dominance even if the inequalities reverse elsewhere.

**Surviving profiles (19, including the trivial one):** `TRIVIAL-BOUND`, `EXACT` (EN26-det and Jia23(b)), `CP-LOG`, `WOLFE` (CJK2 and the LJ15 geometric family), `PG`, `CLSW-I`, `CLSW-IK`, `CLSW-AK`, `HRRS-A`, `ALS-A`, `ALS-KI`, `CGJS-KW`, `CGJS-KS`, `QUAD`, `QUAD-m`, `QUAD-A`, `MOD`, `ST-D`, `ST-R`. The count is for the dated same-model ledger above, not for all imaginable promises. An integer corollary obtained by setting a positive approximation tolerance below one unit is counted with that algorithm unless it has an independent rate/algorithm (e.g. CGJS-KS proves a different range-independent bound at zero tolerance on real inputs). Pseudocode freezes the algorithms behind these profiles, not an arbitrary algorithm that happens to have the listed rate.

## Algorithm transcriptions for reproduction review

The endpoint entry is transcribed above. Below, a paper's named subroutine stays a subroutine; a wrapper translating another oracle is explicitly marked. `GreedyChain(x)` sorts by decreasing coordinate, asks for the successive prefixes, and differences their values to obtain the Lovász subgradient; its reverse order minimizes a linear function over the base polytope. `BestPrefix` includes both endpoints. These are standard oracle translations, not new parts of the algorithms.

### EXACT — EN26 v2 §8, numbered procedures; §7 Algorithms 1–3

```text
Initialize the empty implication graph. Query h(∅), h(U); m=h(Xout)=min of the two.
    On every new record (including partial chains and arc searches) update Xout,m,
    t=h(∅)+1−m (§4.1 pp. 8–9). Cache original h values, not slid values.
Initialize P = [−1,1]^n with center 0. Calibrate DAG via (3), updating m, Xout, t:
    A_z=V\Anc(z), B_z=A_z∪{z}; query uncached proper lifts (§4.1 pp. 9–10).
1. After an SCC contraction:
   Reaggregate compressed oracle vectors and their isometric vectors.
   Keep the old rows and offsets and the incoming basis/center.
   If a greedy vector becomes zero: return Xout.
   Recenter, adopt the new basis and center, and recalibrate.
2. If the DAG has only one block: return Xout.
   Query the separation oracle on compressed center weights:
   return a graph vector if the weights violate a known implication;
   otherwise sort by decreasing weight, descendants first within ties; evaluate
   the original prefixes, then difference H_t at the final t, with both endpoints 0.
   If the vector is zero: return Xout.
   Retain the candidate row with greedy order, partition, DAG and timestamp.
3. Lift the unit isometric direction b. Compute υ = sqrt(bᵀ H_fl(z)^−1 b / γ).
   If υ ≥ δ: add the row with offset υ + bᵀz, restore the center by Newton,
   and go to 2.
4. Otherwise, do not insert the candidate row. Form the almost cancelling
   combination of stored rows (Lemma 15) and combinatorial certificate (Lemma 16).
5. If the certificate has Δ ≥ β: return Xout.
   Otherwise choose an arc head (Lemma 6), find its tail by binary search
   (Lemma 7), and insert the arc. On an SCC, go immediately to 1.
   Otherwise recalibrate, keep the same certificate, and repeat 5.
```

```text
Recenter(x_in):
  Construct orthonormal J′ spanning ker Γ. x ← x_in.
  c ← 400/λ; τ̄ ← τ/8; τ̃ ← τ/(32(3+λ)); κ ← log(τ/(8n)); ϑ₀ ← 1/(64√c).
  repeat:
    x ← RecenterPhase(κ,x)
    (ok,x̄) ← ProjectAndCheck(x)
    if ok: break
    μ ← exp(κ/2) ||Γx||₂; ϑ ← ϑ₀/max(1,μ); κ ← κ+log(1+ϑ)
  J_new ← JJ′; x_new ← J′ᵀx̄; z_new ← J_new x_new
  return (J_new,x_new,z_new)

RecenterPhase(κ,x):
  repeat:
    Evaluate grad Ψ_κ(x), Hessian Ψ_κ(x), K_κ(x)=H_S(x)+exp(κ) ΓᵀΓ/λ.
    If ||grad Ψ_κ(x)||²_(K_κ^-1) ≤ τ̄²: return x.
    x ← x − Hessian Ψ_κ(x)^−1 grad Ψ_κ(x)

ProjectAndCheck(x):
  u ← −ΓᵀΓx; x̄ ← x+u
  q ← Σ_i (v_iᵀJu/s_i(Jx))²
  if q > τ̃²: return (false,x̄)
  return (true,x̄)
```

Page concordance (printed/PDF pages, arXiv v2): initialization and steps 1–5 are §8 p. 41. Step 1: historical sums/zero greedy §4.2 Lemma 4 pp. 11–12, compressed/isometric distinction and permanent original-space rows §5.1 pp. 16–17; §7 Alg. 1 p. 29 and Algs. 2–3 p. 30. The PDF draws the overbars as rules: `τ̄` is a *separate* phase tolerance; the projection test uses slacks at **unprojected** `x` and returns `x̄`. A failed test leaves the next warm start and penalty update at `x`, not `x̄`. Step 2: §4.2 pp. 10–11. Step 3: constants §5.2 p. 17; full-space leverage, gradient, Hessian and restricted residual (11)–(12) pp. 18–19; §5.4 and Lemma 11 pp. 21–23. Step 4: §6 Lemmas 15–16 pp. 26–28 (remove cube and zero-projection rows; convert `p_i` to `α_i ∝ p_i/σ_i`). Step 5: §4.3 Lemmas 6–8 pp. 13–15; guard uses original `n−1`; keep historical timestamp and binary-search threshold fixed during a search. §9 Lemma 26 pp. 42–43 accelerates the same arc computations. Calibration, greedy and arc-search value queries and the initial two endpoints are charged, but Newton solves are not.

The deterministic guarantee is Proposition 25 (§8) plus its query proof and the §9 deterministic time bound; the literal statement of Theorem 1 (p. 2) and the §10 leverage-score implementation are randomized. §5.2 gives fixed constants; Theorem 14's `Q_n` is an upper bound on separation calls, not a practical EO schedule. No guarantee for early budget truncation follows.

### EXACT — Jia23 journal §4 Algorithm 2; §6 SFM reduction

```text
Initialize W=R^n, K=the radius-R box, the projected dual lattice Λ,
    centroid x_K and covariance Σ_K of K.
while dim(W)>0:
    w ← ApproxSVP(Λ, ||·||_(Σ_K), approximation γ)
    if ||w||_(Σ_K) ≥ 1/(10 n 2^(2φ)):
        K ← CenterOfGravity(K, SO, x_K)   # one oracle cut through x_K
        x_K ← cg(K); Σ_K ← Cov(K)
    else:
        P ← the rational hyperplane found by rounding ⟨w,x_K⟩
             to its allowed lattice level (Eq. (6) and Lemma 4.2)
        K ← K ∩ P; W ← W ∩ P
        x_K ← cg(K); Σ_K ← Cov(K)
        Λ ← projection of Λ onto the direction space of W
return the unique point of W
```

Use the Lovász extension over the cube for `SO` (greedy-chain cut), integral-minimizer search, and the discrete minimizer from its indicator. Although §6 phrases the SFM reduction for integer values, part (d)'s convex hull consists of convex combinations of minimizing **indicator vectors** for real \(f\) too: the Lovász value is a convex combination of chain values, and any term of positive weight in an optimal combination is itself optimal. The lattice is in the decision variables, not the values. On a minimizer response, §1.3 continues lexicographically by cutting in the first coordinate direction not orthogonal to the working subspace. The query branch can compute centroid/covariance and solve SVP exactly and deterministically; determinism here is a property of that instantiation of the meta-algorithm, not a claim about the approximate-centroid implementation. No positive lower bound on the finite value gap is assumed.

### CP-LOG — LSW15 §14, Theorem 67 to Corollary 70

This is the paper's alternate volume-reduction argument, not its stronger arithmetic-time claim in Theorem 66. Bertsimas–Vempala implement the volume cuts with random-walk centers; exact centroids give the deterministic query-only version of the same volume argument. In the proof below \(\alpha\) corresponds to the requested tolerance/known scale. One can use the best prefix directly rather than postulate that *every* integral point remaining in the outer body is optimal; Lemma 68 and Thm. 69 analyze the best prefix.

```text
P ← [0,1]^n
for O(n log(2+scale/δ)) volume-reduction steps:
    Take the center for the cutting-plane method of Theorem 67.
    Sort coordinates, evaluate the chain, and form Lovász value and gradient.
    If the gradient is zero, return a best prefix of this chain.
    Keep the halfspace gᵀy ≤ gᵀx, through the query point.
    Record the query point with least observed Lovász value.
return the minimum-valued threshold set of that recorded point
```

The stated integer routine sets a tolerance strictly below one quantum. In the volume proof, the cube at a minimizing vertex with side length \(r=\delta/(6\,\mathrm{scale})\) has all Lovász values at most \(f^*+4r\,\mathrm{scale}\); it cannot remain in a body of smaller volume. This is the real-additive reading of LSW15's proof, not a second algorithm. The faster-arithmetic Vaidya/LSW logarithmic algorithm keeps a volumetric barrier, drops rows of low leverage, inserts shallow separation cuts when none can be dropped, and recenters; it must not be assigned Cor. 70's accuracy log while using the distinct main Theorem 66 implementation.

### `WOLFE` 已核原文：`CJK2` 的修正是什么，以及 `r4` 为什么被它覆盖

`CJK2_author_revision.pdf`（9 页，作者主页）。**Theorem 5 原文**：若 $x \in B_f$ 满足
$\|x\|^2 \le x^\top q + \varepsilon$ 对一切 $q \in B_f$，按 $x$ 升序重排下标后
**存在** $1 \le k \le n$ 使 $f(\{1,\dots,k\}) \le \min_S f(S) + 2\sqrt{n\varepsilon}$。

**档案此前所说的"修正"即此**：紧随定理的一句 remark——"in a previous version of the paper we had
a weaker result – $n$ instead of $\sqrt n$. We thank Francis Bach"。存档版的因子是 $n$，修订版是 $\sqrt n$。

**不需要整数前提。** 整数只出现在 Theorem 1（精确、伪多项式 $O((n^3EO+n^4)F^2)$）里，本题不用那一条；
本题度量的是实值加性间隙，正是 Theorem 5 的契约。

**`r4` 的舍入被覆盖。** Theorem 5 是对前缀的**存在性**陈述，所以舍入必须扫前缀并取最优——
`r4` 正是沿 `argsort(x)` 做层集扫描。它额外评估存档版的间隙候选，而在**超集**上取最小不会大于
在前缀集上取最小，故界不受影响。

**一处如实记下的限制**：`r4` 的前缀扫描跑在**剩余预算**上，可能看不全 $n$ 个前缀，
此时"存在某个 $k$"的保证未被完整兑现。这与另两题参照所用的参数缩减同类，此处写明而非默认。

### WOLFE — CJK2 Algorithm 1 and Theorem 5; LJ15 Algorithms 3–5

```text
Choose an arbitrary vertex q of B_f. x ← q; S ← {q}; λ_q ← 1.
repeat (major cycle):
    q ← argmin_{v in B_f} xᵀv, using the ascending-coordinate chain
    if ||x||² ≤ xᵀq + ε: break
    S ← S ∪ {q} (new coefficient zero)
    repeat (minor cycle):
        (y,α) ← affine minimum-norm point of S and its affine coefficients
        if all α_i ≥ 0: break
        θ ← min_{i:α_i<0} λ_i/(λ_i−α_i)
        x ← θy+(1−θ)x
        λ ← θα+(1−θ)λ
        S ← {i in S: λ_i>0}
    x ← y; convex representation is α
return the least-valued prefix in ascending order of x  # CJK2 Theorem 5
```

Here \(\varepsilon\) is the stop tolerance in CJK2 Thms. 4–5 (the Algorithm 1 listing instead writes the square of its input). CJK14's archival rounding instead selects the first sorted gap at least its tolerance divided by \(n\) whose upper end is nonnegative. The archival theorem prints \(T\subseteq S\), but its proof uses Edmonds' bound for arbitrary \(T\), which is the global-gap claim used in the ledger. Do not combine the CJK2 query rate with that single-gap rule.

```text
FCFW(x⁰,A,ε):                                    # LJ15 Algorithm 3
  A⁰ ← active set S⁰ expressing x⁰ (or larger warm-start set)
  for t = 0,...,T:
    s_t ← LMO_A(grad H(xᵗ))
    g_FW ← ⟨−grad H(xᵗ), s_t−xᵗ⟩
    if g_FW ≤ ε: return xᵗ
    (xᵗ⁺¹,Aᵗ⁺¹,Sᵗ⁺¹) ← Correction(xᵗ,Aᵗ,s_t,ε)
  return xᵗ⁺¹

Correction:                                      # LJ15 Algorithm 4 contract
  Return xᵗ⁺¹ and Aᵗ⁺¹ containing its active set Sᵗ⁺¹.
  Require H(xᵗ⁺¹) ≤ min_{γ∈[0,1]} H(xᵗ+γ(s_t−xᵗ)).
  Require max_{v∈Sᵗ⁺¹} ⟨−grad H(xᵗ⁺¹),xᵗ⁺¹−v⟩ ≤ ε.
  Exact full correction minimizes over conv(Aᵗ ∪ {s_t}).

MNP-Correction:                                  # LJ15 Algorithm 5
  Take working set V⁰ ← Aᵗ ∪ {s_t}, x⁰ ← xᵗ.
  repeat at most |V⁰| times:
    y ← argmin H on aff(Vⁱ)
    if y is in relint conv(Vⁱ): return y and current working/active set
    set xⁱ⁺¹ to furthest feasible point on segment xⁱ to y
    take Vⁱ⁺¹ as the active vertices for xⁱ⁺¹
```

In the discrete application \(H=\tfrac12\|x\|_2^2\) and round the terminal vector by CJK2. For the linear-rate reading let \(h=H(x)-\min H\). If \(h\le D_B^2/2\), the quadratic trial step gives \(g_{\rm FW}\le D_B\sqrt{2h}\); hence it suffices to reach \(h\le\min(D_B^2/2,\delta^4/(32n^2D_B^2))\). This explains exactly what geometry-dependent bound is being used here; it does not assume a uniform lower bound on pyramidal width. LJ15's pairwise alternative additionally counts swap steps (its general bound does not improve the Wolfe/FCFW query profile). A solver that retains all historical atoms for correction is FCFW-like, not automatically the CJK14 corral-only algorithm.

### PG — Bach §10.8, Proposition 10.4 with its diagonal variant

```text
Restrict the problem using the minimizing inclusion/exclusion tests
    F({k})<0 and F(V)−F(V\{k})>0.
Set α_k = F({k}) + F(V\{k}) − F(V) and pick a cube start.
At step t:
    s_(t−1) ← a maximizer of w_(t−1)ᵀs over B(F), by greedy ordering
    w_t ← project_[0,1]^p(w_(t−1) − γ_t s_(t−1))
    Diagonal option: replace the scalar step by
        diag(α)^−1 sqrt(2/t) times s_(t−1), fixing zero-width coordinates.
Find the best sup-level set of the certified approximate cube iterate;
    lift it by including the fixed-in elements.
```

The paper describes a decreasing step, a diagonal step and a Polyak alternative. For the scalar worst-case reading use its §7.2 certified best-iterate bound (or the certified weighted average), not an unqualified last-iterate rate. One linear pass computes extreme margins for the original function, before fixing its strict-sign elements; the original straddling intervals still enclose subgradients on the restricted cube. Thus one may charge a single pass and use their widths for the worst-case bound; achieving the *new* extreme widths on a further restricted cube would require charging those measurements. The published known-global-range bound uses the unscaled full-greedy scheme.

### CLSW-I / CLSW-IK — CLSW17 Appendix E Algorithm 1, §§3.3, 3.5

```text
x¹ ← 0; compute its full Lovász subgradient g¹.
Store the order of x¹ in the balanced search tree with subtree gradient sums;
    store the ≤3M nonzero (coordinate, value) pairs in S¹.
Set the iteration count T = Θ(n M²) and projected-descent step from Thm. 3.
for t = 1,...,T:
    For each i in Sᵗ:
        e_i ← min(x_iᵗ, η g_iᵗ) if g_iᵗ > 0;
              max(x_iᵗ−1, η g_iᵗ) if g_iᵗ < 0.
    (xᵗ⁺¹,gᵗ⁺¹,Sᵗ⁺¹) ← Update for the displacement −e (Lemma 10).
Return a least-valued threshold set of the approximate iterate.

Update (for each sign of the displacement separately):
  Change moved keys in the sorted tree; keep old gradient values for now.
  Query new marginal values of moved coordinates and update their ancestors.
  Traverse the tree top down. Recompute the interval marginal sum at a node
      with prefix differences. If the new sum equals the stored sum, stop
      below that node; otherwise recurse, repairing values and nonzero list.
```

For Thm. 13's deterministic sparse version, keep the same update mechanism, but project onto \(\{x\in[0,1]^n:\mathbf1^\top x\le k\}\) and use \(\Theta(kM^2)\) projected steps (Lemmas 14–15). Projection clips \(y_i-\lambda\) to \([0,1]\) for the smallest nonnegative common shift \(\lambda\) satisfying the mass constraint. Store the uniform shift in the tree and process variables reaching the boundary. The proof uses the iterate guaranteed by projected descent (Lemma 4 or 15 and the rounding lemma); it is that output guarantee, not a last-iterate claim from the abbreviated appendix listing, that is on the frontier.

### CLSW-AK — CLSW17 Appendix E Algorithm 2; Lemmas 12, 14–15 and Theorem 13

```text
Initialize x=0 in the sorted tree. Use batches of ⌈n^(1/3)⌉ steps.
At the start of each batch:
    Set x¹ to x. Query the full greedy g¹.
    Sample z⁰ = ||g¹||₁ sign(g¹_j) e_j with probability |g¹_j|/||g¹||₁.
    Set ĝ¹ ← z⁰.
    For t in the batch:
        Form the projected displacement from ĝᵗ (project onto the mass-k cube).
        Split into positive and negative displacements.
        Sample the two gradient differences from interval sums as in Lemma 12,
            using ℓ=t samples; append the sparse difference estimate zᵗ.
        Set ĝᵗ⁺¹ ← z⁰ + Σ_{s≤t} zˢ and update the order.
    Continue from the batch's final iterate.
Round the descent output of Lemma 15 using the least-valued threshold set.
```

Lemma 12 partitions the order into common intervals and samples by absolute change in each interval's sum; the samples locate coordinates by recursive interval splitting. The sparse variant is the paper's Algorithm 2 framework with the Theorem 13 projection and amortized support-movement argument. It does not use a dyadic history spanning all \(N\) iterations.

### HRRS-A — HRRS21 Algorithm 3, §5 classical implementation

```text
x⁰ ← 0. T ← ⌈√n⌉; N ← Θ(n/η²); step ← sqrt(n/(18² N)).
for t = 0,...,N:
    τ ← t mod T
    if τ=0:
        Sample a batch ĝ^(t,0),...,ĝ^(t,T−1) using GSample(xᵗ,T,ε₀).
        ĝᵗ ← ĝ^(t,0)
    else:
        d₊ ← GDSample(x^(t−τ),e₊^(t−1),ε₁)
        d₋ ← GDSample(x^(t−τ)+e₊^(t−1),e₋^(t−1),ε₁)
        ĝᵗ ← ĝ^(t−τ,τ) + d₊ + d₋
    xᵗ⁺¹ ← projection of xᵗ−step·ĝᵗ onto the cube
    u ← xᵗ⁺¹−xᵗ
    eᵗ ← u if τ=0, else e^(t−1)+u
Return a best threshold of (Σ_{t=0}^{N−1} xᵗ)/N.
```

`GSample` computes the classical Lovász gradient at a batch anchor and draws from its absolute coordinate masses. `GDSample` partitions into the common ordered intervals for a signed move, obtains their masses by prefix differences and samples a one-coordinate difference. The classical calls use exact weights (\(\varepsilon_0=\varepsilon_1=0\)); the biased and multi-sampling procedures for the quantum variant are not needed.

### ALS-A / ALS-KI — ALS20 Algorithms 1–4, Lemmas 2.2, 3.4, 4.4

```text
ALS-SFM(f, η):
  T ← Õ(n/η²); x₀ ← 0; g⁰ ← g(x₀).
  For i=1,...,T:
    b ← number of 1 bits in i−1.
    k₀ ← i−1; k_(j+1) ← k_j−2^(ν₂(k_j)) for j=0,...,b−1.
    d ← ||g⁰||₁ sign(g⁰_k) e_k with probability |g⁰_k|/||g⁰||₁.
    g⋆ ← d + Σ_{j=0}^{b−1} Sample(x_(k_(j+1)),x_(k_j),f).
    Let c₁,...,c_s be the nonzero coordinates of g⋆.
    gᶦ ← s g⋆_(c_k) e_(c_k) with probability 1/s.
    xᵢ ← project_[0,1]^n(x_(i−1)−step·gᶦ).
    Process(x_(i−2^(ν₂(i))),xᵢ,f).
  Return x̄ ← (Σ_{i=0}^T xᵢ)/(T+1).
```

`Process` splits the difference into positive and negative moves, finds shared intervals for each signed move, and stores interval difference sums \(D_I\) by querying prefix endpoints. `Sample` for a signed move chooses an interval by \(|D_I|\), then repeatedly halves it and queries the two subinterval sums to sample by their absolute masses; return \(\|g(y)-g(x)\|_1 \operatorname{sign}(g(y)_j-g(x)_j)e_j\) for the selected coordinate. For a mixed move choose one signed contribution uniformly and double it. Zero mass returns a zero estimate. A sign-consistent interval is crucial: otherwise a sum is not its absolute mass.

```text
SparseSFM(f,k):
  T ← Õ(k M²); x₀ ← 0; (P₀,g⁰) ← FindPerm(f).
  Run the same i, b, k_j, d, g⋆, gᶦ, Process loop, but project onto
      {x in [0,1]^n: Σ x_j ≤ k}; use Lemma 4.4's permutation moves.
  Return x̄.

FindPerm(f):
  P ← arbitrary order; L ← []; R ← [].
  Repeat Õ(M²) times:
    Sample S from P by including each element with probability 1/(10M).
    Q ← L ++ S ++ (P\S) ++ R, preserving internal orders.
    If Σ_{j∈S} g^Q_j>0:
        j ← FindIndex(f,Q,S,+1); append j to L; remove j from P; continue.
    Q ← L ++ (P\S) ++ S ++ R.
    If Σ_{j∈S} g^Q_j<0:
        j ← FindIndex(f,Q,S,−1); prepend j to R; remove j from P; continue.
  Return L ++ P ++ R and the nonzero gradient entries in L and R.

FindIndex(f,P,S,sign):
  If S is a singleton, return its element.
  Halve the interval. Query the sum on the first half by prefix differences.
  Recurse in the first half if its sum has the wanted sign, else the second.
```

Discrete return is Lemma 2.2's best threshold. To get the paper's high-probability additive contract, target half the desired gap per run and keep the least-valued rounded result over the repetitions. For integer exactness choose expected error at most \(1/2\) (use a fixed additive tolerance before rounding, scaled by \(1/M\) in the dense routine); then a per-run miss costs at least one unit, and repetition drives the miss probability down. For the sparse routine only nonzero threshold levels of the average need queries, plus \(\varnothing\).

### CGJS-KW / CGJS-KS — CGJS23-Sparse v2 Algorithms 1 and 6–11

Both use the same ring-family framework with different tolerance and query analysis. The weak branch takes positive \(\delta\); the strong branch calls it with \(\delta=0\). Use sequential `Reduce` and `FindArcs` below, not the parallel mirror-descent versions from §5.

```text
Ext ← Init(V,k,f); read its contracted W, discarded D and singleton vector u.
while |W|<k, W∪D≠V, and ||u||∞>δ/n:
    T ← Reduce(f^#R,k)
    if T is nonempty:
        Ext.UpdateSpace(T,∅); refresh W,D,u
    else:
        Scale ← ||u||∞
        while ||u||∞>Scale/2:
            {S_p} ← FindArcs(f^#R,k,Scale)
            Add to D every remaining p with u_p≥Scale/2 and S_p empty.
            Ext.UpdateSpace(∅,D\Ext.D)
            Ext.UpdateArcs({S_p}); refresh W,D,u
return V\D
```

```text
Ext.Init initializes empty W,D and closure p↓={p}; calls UpdateSpace(∅,∅).
UpdateSpace(Wadd,Dadd):
    Close Dadd upward and add to D.
    Close Wadd downward and add to W; update the remaining marginal arrays.
    While some extension singleton margin is negative, include its closure
        in W and refresh the arrays.
UpdateArcs:
    Add the supplied arcs to closures; take transitive closure, collect Wnew.
    Refresh changed marginals; discard p with |p↓|>k or p↓∩D≠∅.
    UpdateSpace(Wnew,Dnew).
Extension value: f^#R(S)=f(S^#R)+u^+_(f,R)(S\S^#R).
Partial gradient: difference that value on adjacent prefixes; the oracle
    queries are on the closed/contracted sets in those two values.
```

```text
Reduce(f,k):                                    # Algorithm 8
  φ ← ||u||₁−f(V).
  While φ ≥ ||u||∞/(12k):
      θ ← φ/(8k); N ← 100 k⁴ (||u||₁/||u||∞) log n.
      Π ← StochDualCertificate(f,k,φ,θ).
      Draw N vSamples using independent uniform permutations from Π.
      z ← the sample average; T ← {p:z_p≤−3φ/(8k)}.
      If T is nonempty return T. Otherwise halve φ.
  Return ∅.

StochDualCertificate(f,k,φ,θ):                  # Algorithm 6
  Make Õ(θ^−2 k^5 φ²) calls to SubmodularFTRL(f,k,φ,θ/2)
      and collect the returned permutations.

SubmodularFTRL(f,k,φ,θ):                        # Algorithm 7
  x₀ ← (k/n)1; U∞ ← 2k||u||∞+φ; U₁ ← 2||u||₁+φ.
  M_iter ← U∞ U₁ log(n)/θ²; step ← θ/(U∞ U₁).
  At each t, sample j with p_j proportional to 2u_j−(g_(x_t))_j;
      h_t ← e_j (g_(x_t))_j/p_j.
      x_(t+1) ← argmin over the mass-k cube of step·Σ_{i≤t} h_iᵀ x+r(x).
  Return the greedy permutations of the iterates.
```

```text
FindArcs(f,k,Scale):                            # Algorithms 9–10 and §6.4
  Obtain Π by StochDualCertificate at φ=||u||∞/(12k), θ=φ/2.
  A ← {p:u_p≥Scale/2}; S_p,C_p ← ∅ and count_p ← 0 for each p in A.
  N ← Θ(k⁴ log(n) · ||u||₁/||u||∞); N_p ← Θ(k⁴ log n).
  For N draws of (t,a) weighted by 2u_a−(g_π(t))_a:
      For each p in A with a∈p↓, increment count_p;
      if C_p has fewer than N_p samples, append t.
  z̃_p ← (count_p/N)(2||u||₁−f(V)).
  For each p and t in C_p, sample q by the coordinate masses of the
      nonnegative pushed-gradient difference Δ_(π(t),p↓);
      record e_q ||Δ_(π(t),p↓)||₁ / [2u(p↓)−g_π(t)(p↓)].
  Δ̃_p ← z̃_p times the mean of these records (NegativeMassEstimate).
  For each p in A and q outside p↓ with
      Δ̃_p(q) ≥ 3||Δ̃_p||₁/(4k), add q to S_p.
  Return {S_p}.
```

The paper represents the dual certificate by permutations rather than evaluating all their gradient entries. The internal prerequisites of `Reduce`/`FindArcs` come from the extension and the meta-algorithm; they are not extra promises on the input. The guarantee is existence of a \(k\)-sparse optimum, not identification of a supplied hidden minimizer.

The Algorithm 1 listing uses an unconditional `return V\D`; its surrounding text and Corollary 4.5 use `return W` when \(|W|\ge k\) or \(W\cup D=V\), and `return V\D` when the marginal-scale test terminates. Use the proof's branch: only the latter case establishes that the uncontracted elements can all be included at additive cost at most \(\delta\).

### MOD, QUAD, QUAD-m — coefficient and hidden-graph reconstruction

The first two are the elementary coefficient reconstruction, not new optimization algorithms. Their cut form is Bach §6.2. The third uses [BM11a, Corollary 4, as stated in the CUT paper's Lemma 2.3](https://arxiv.org/abs/2306.10182). The oracle wrapper is the identity from the structural ledger.

```text
MOD:
  Query every singleton; return the elements with negative singleton value.

QUAD:
  Query every singleton and pair.
  Recover a_i=f({i}) and b_ij=a_i+a_j−f({i,j}).
  Minimize the resulting explicit quadratic (weighted cut plus modular).
  Return the s-side without s of its explicit terminal min-cut.

QUAD-m:
  Query every singleton.
  Use the fixed weighted-graph additive measurement design of BM11a
      for at most m hidden edges.
  For each measured set S, answer Σ_{i∈S} a_i−f(S).
  Reconstruct the unique edge weights from those measurements.
  Minimize the explicit recovered quadratic as in QUAD.
```

The BM11a result is a nonadaptive design existence theorem, not an efficient implementation of the decoder. The published adaptive/rand alternatives have separate arithmetic or query tradeoffs; there is no permission to hand the program the hidden edges.

### QUAD-A — PRW24 Algorithms 4.4–4.5 and Theorem 4.13

Use the structural ledger's equivalent-graph wrapper; apply the paper at internal precision half of the desired cut distortion. ApproximateKruskal's `GetEdge`, `Contract`, `GetTotalWeight` and sampling are the cut-query operations of Lemma 4.5.

```text
ApproximateKruskal(G):
  T̃ ← empty forest; InitializeDS(G).
  while GetTotalWeight(G)>0:
      e ← GetEdge(); Contract(e); add e to T̃.
  Return T̃.

FastWeightedSubsample(G):
  Run ApproximateKruskal on a copy of G.
  For each pair obtain d̃_ij, the minimum weight on its forest path
      (zero if there is no such path).
  L ← all nonzero d̃_ij; C ← ∅; κ ← ∞; X ← empty list; InitializeDS(G).
  while L is nonempty:
      D̃ ← max L; remove pairs with d̃_ij<D̃/(2n^5) from the complete graph.
      Let S₁,...,S_r be its connected components.
      κ′ ← smallest power of 2 at least n^4 D̃/2; κ ← min(κ,κ′).
      while κ ≥ D̃/(2n):
          for each S_i:
              EstimateAndContract(G[S_i], C, κ, X)
              remove all contracted edges from L
          κ ← κ/2
  Return ConstructSparsifier(G,X).

Minimization wrapper:
  Recover the terminal imbalance and simulate full cuts as above.
  Get the sparsifier of the equivalent graph.
  Find a minimum s–t cut of that explicit sparsifier; return its free vertices.
```

```text
EstimateAndContract(G,C,κ,X):                    # Algorithm 4.1
  G′ ← G with the sets in C contracted.
  λ ← c₀ log²(n)·W(G′)/κ.
  Draw λ edges from G′ proportional to weight, with replacement.
  In a new graph G″ keep each sampled edge with weight w(e)/p(e),
      where p(e)=1−(1−w(e)/W(G′))^λ.
  While some component of G″ admits a cut of weight ≤ (1−τ)κ,
      delete the edges of that cut.
  For each resulting component C_i, append (C_i,κ/2) to X and add C_i
      to the contracted collection, removing any subsets already in C.

ConstructSparsifier(G,X):                       # Algorithm 4.2
  Reset G′ ← G and initialize H empty; InitializeDS(G′).
  For (C_i,β_i) in the recorded laminar order:
      μ_i ← c₁ log²(n)·W(C_i)/(ε²β_i).
      Sample μ_i edges in C_i proportional to current weight, with replacement.
      Keep each sampled edge in H with weight w(e)/[1−(1−w(e)/W(C_i))^μ_i].
      Contract C_i in G′.
  Return H.
```

Keep the probe graph and the output sparsifier distinct. The graph sparsifier preserves terminal cut costs; the wrapper does not run the paper's max-cut output step.

### ST-D — ASW25 §4, Algorithm 1 / Lemma 4.9

```text
Construct the equivalent pinned-cut oracle; flow ← 0.
repeat:
    Use residual BIS queries to BFS from s and form the layered graph.
    If t is unreachable, return the s-reachable shore minus s.
    stack ← [s]; blocking flow ← 0.
    While stack is nonempty:
        u ← top of stack, in layer i.
        Find a residual neighbor v in layer i+1 by BIS search.
        If none: pop and delete u from the layered graph.
        Otherwise push v.
        If the stack reaches t:
            Augment the blocking flow on this path and adjust its residuals.
            Reset stack to [s].
    Augment the maintained flow by the blocking flow.
```

The paper returns the final flow; the last residual BFS supplies the cut on the same budget order. On disjoint sets the undirected BIS edge mass comes from the three cut values, with the known flow corrections for residual capacity. The bound scales with integral edge cap \(w\), not a magnitude-independent directed weighted result.

### ST-R — Faster APMC, proof of Theorem 1.2 and Theorem 2.3

```text
Simulate the full unit graph cut oracle for the equivalent pinned objective.
Compute an explicit (1/6,2n)-friendly cut sparsifier with the algorithm
    of Lemma 4.1, retaining original endpoints of its edges.
Query each vertex degree by its singleton cut.
Construct the APMC sparsifier by the star transform of Theorem 2.3:
    Undo the contractions at each supervertex, reconnect retained edges at
    their original endpoints, add a proxy for the supervertex, and join
    each of its original vertices to the proxy with its removed internal degree.
Build a Gomory–Hu tree of the explicit APMC sparsifier offline.
For s,t choose a minimum edge on the tree path and its witnessing tree cut;
    return the side containing s restricted to original free vertices.
```

The paper handles degree-one vertices separately (footnote 5); this is not an extra input promise for the query theorem. In the proof of Claim 3.5 any star-sparsifier cut costs at least its projection to the original graph and the optimal terminal values agree, so the tree witness projects correctly. Preserving values alone would not have justified that step.

## Lower bounds and named gaps

These are lower bounds for the stated contract, not impediments borrowed from a different oracle or feasible-set domain.

| Source | Certified lower bound | Domain / what does not transfer |
|---|---|---|
| [Harvey 2008, Thm. 5.7](https://people.csail.mit.edu/nickh/PhDThesis.pdf) (and the same hard family under a uniform hidden set) | \(n\) deterministic exact value queries in the stated model; \(\Omega(n)\) bounded-error value queries also follow from counting transcripts | Integer range \(\{0,1,2\}\) before a shift. Restrict the secret to nonempty proper sets and shift by 1. Responses are then in \(\{-1,0,1\}\) with a unit gap, so at most \(3^Q\) secrets can be correctly named by a deterministic depth-\(Q\) tree. This also supplies a constant relative-accuracy lower bound in the bounded real model; it does not give a superlinear randomized bound. |
| [GPRW20, Thm. 1.2 / proceedings Thm. 2](https://doi.org/10.4230/LIPIcs.ITCS.2020.64) | \(2n\) deterministic exact queries for set **and** value (transfer to set-only and freely known normalization up to two queries) | Unrestricted SFM. The same paper's \(3n/2-2\) symmetric and \(\binom n2\) asymmetric bounds force a **nontrivial** output; do not use them for ordinary SFM, even when a benchmark happened to generate strictly better interior optima. |
| [CGJS22, Thm. 1.1 and §1.2](https://arxiv.org/abs/2207.04342) | \(\frac n2\log_2(n/4)=\Omega(n\log n)\) deterministic exact value queries | General real values; the layered construction uses tiny value gaps and needs exponentially large magnitude when cleared to integers. Not a polynomial-\(M\) or constant-relative-error lower bound. Their randomized lower bound is for parallel **rounds**, not total calls. |
| [CLSW17, Thm. 19](https://arxiv.org/abs/1610.09800) | \(n/4\) expected Lovász subgradient calls on the hard family | A lower bound in the greedy subgradient interface (a stronger unit-cost oracle that can give the normalized value at a vertex); do not multiply by \(n\) to rule out arbitrary value-query algorithms or algorithms reusing chain values. |

[Balkanski–Singer 2017](https://proceedings.neurips.cc/paper/2017/hash/c75b6f114c23a4d7ea11331e7c00e73c-Abstract.html) concerns optimization from samples; [CCK21](https://arxiv.org/abs/2111.07474) and CGJS22 Thm. 1.2 address parallel-depth requirements at bounded queries per round. None supplies an \(\Omega(n^2)\) lower bound for adaptive total value queries. In particular, the lower bounds here do not prove that exact minimization at \(6n\) or \(12n\) is impossible at the fixed v4 sizes.

- **SFM-UB (general exact subquadratic value queries):** give \(O(n^{2-\gamma}\operatorname{polylog} n)\) value queries for a fixed \(\gamma>0\), on arbitrary real submodular inputs, stating deterministic or bounded-error. The strongly polynomial algorithm version also needs polynomial auxiliary time; a query-only advance is still meaningful but is not that version. The bounded-integer weak version asks for \(O(n^{2-\gamma}\operatorname{polylog}(n,M))\) with only logarithmic-power dependence on \(M\), not a pseudopolynomial result evaluated at constant \(M\). EN26 improves time and matches Jia23's query exponent; neither closes this question.
- **SFM-LB (general exact lower bounds):** prove \(\omega(n)\) for bounded-error adaptive classical value queries, or strengthen the deterministic \(\Omega(n\log n)\) to \(\omega(n\log n)\) (a polynomial improvement is \(\Omega(n^{1+\gamma})\)). The polynomially bounded integer range is a separate open restriction: the layered exact lower bound does not settle it. Matching a general exact upper bound within constants/polylogs requires matching on the **same** contract and input class.
- **SFM-APP (ALS20's remaining accuracy dependence):** at bounded range and constant \(\delta/M\), the \(n\) dependence is settled up to logarithms for the bounded-error model. Close the accuracy-dependent gap by matching a value-query upper and lower curve in \((n,M/\delta)\), with the same confidence and budget convention. An exact/SFM-LB theorem with exponentially fine gaps, or a parallel-round theorem, does not close it.
- **Weighted terminal cut-query subproblem** ([JNS26 §1](https://arxiv.org/abs/2510.18274)): an \(O(n^{2-\gamma})\) exact weighted \(s\)–\(t\) bound in the specified cut model would break the general reconstruction barrier for that class. Unit weights, a known sparse support bound, a reachability decision, an approximate cut, or a certificate of a min-cut value do not close this exact weighted witness problem.

## Phase 1 selection verdicts

**Recommendation:** freeze \(R_0\) = **`CJK2`** on both halves — theory 50 by frontier membership in `WOLFE`, program 50 by measurement, its `r4` implementation scoring 0.4323, the best of any frontier member on this task. The earlier reading below, that no \(R_0\) could be frozen, assumed the dominated archival statement was the only Wolfe-family entry.

*(前:)* no \(R_0\) should be frozen from the available evidence. **Deterministic EN26 v2**, a public preprint, is the first theorem-qualified general candidate to test; **LSW15's real additive cutting-plane branch** is an archival-paper candidate on the query frontier, but its centroid implementation is not established as practical. For **\(U\)** keep the existing [classical single-flip local search with random starts (`Weak-RandLocal`)](../references/r1/weak/README.md), which has a measured local anchor and needs no frontier standing. `TRIVIAL-BOUND` is not \(U\).

Scope check against the [six v4 families](../versions/v4/workspace/task/problem.md): all six have the base real value interface, `BAL` and `NO-ELIM`; the two GENRMF families additionally have hidden weighted `QUAD` structure (modular balancing preserves it). Neither unit capacities after balancing nor a known sparse optimum is promised. The concave and clustered concave families have hidden summands/weights, logdet has a hidden kernel, and the layered family has hidden gates. None gives direct `REP` or `TERM` access. These observations identify coverage of published results; they do not amend v4 or constitute Phase 2 instance selection.

1. **R₀ theorem not dominated — PASS on `CJK2`.** What `EN26-T1` dominates is the *archival* `CJK14-A` statement; the authors' revision `CJK2` is a surviving `WOLFE` profile and is dominated by nothing. Its Theorem 5 has been read in the original (see the `WOLFE` section above): the correction this dossier required is the archival factor \(n\) becoming \(\sqrt n\), it needs no integrality, and `r4`'s rounding is covered because a minimum over prefixes plus extra candidates cannot exceed the minimum over prefixes alone. `EN26-det` also passes and was implemented, but measures 0.7920 against a weak anchor of 0.7258. Original wording kept below for the reasoning on the other candidates.

   *(前:)* **PASS for the proposed EN26-det candidate; FAIL for the incumbent CJK14 theorem.** EN26-det is in `EXACT`; Jia23(b) ties in queries and cannot beat it on that axis, while the small-range, sparse and graph algorithms require extra premises. Both archival CJK14 statements lose in the calculation. A tighter Wolfe/FCFW statement can survive as `WOLFE`, but it must be paired with the right algorithm and rounding. The frozen r4 winner is full-history QP plus early stopping/coarse-to-fine rounding; neither replacing the CJK14 citation with CJK2 nor borrowing the LJ15 FCFW proof without checking the correction/rounding makes that implementation a verified new anchor.
2. **Four-hour room above the frontier — PASS (a concrete reachable target, not a closed research problem).** ALS20 Alg. 1 buys every dyadic difference sample and then resparsifies their sum. An alternate oracle policy samples just **one** uniformly chosen telescoping term (including the initial-gradient term) and scales by the number of terms \(b+1\). This preserves the conditional mean and has second moment \((b+1)\sum_j\mathbb E\|z_j\|^2=O((b+1)^2)\), instead of the published proof's \(O((b+1)^3)\) envelope, and asks for one sample per iteration. The `Process` work is still \(O(T\log(2T))\). With \(L=\log(2+n/\eta)\), the target is \(T=O(n\eta^{-2}L^2)\) iterations and \(O(n+T(\log(2T)+\log(2n)))\) calls, including the chain passes, with the same range and probability premises. This is a concrete change in the value queries generated, not merely a new convergence analysis of unchanged code. It is a target to prove and test, not a claim that the frontier has been beaten or that high accuracy is guaranteed at \(6n\).
3. **One quality objective plus one resource — PASS.** Only \(f(\widehat S)-f^*\) versus total classical value calls. `E`/`Pρ` govern how that same gap is certified; exact is gap zero. No second optimization axis for time, rounds, oracle certificates or sparsifier size. V4's wall-clock cap remains an implementation constraint, and its sloped log score is the program aggregation, not a theoretical tolerance.
4. **Settled comparison convention — PASS.** SFM's strongly/weakly/pseudopolynomial hierarchy, integer rounding and normalized additive approximation are established conventions ([ALS20 §1](https://arxiv.org/abs/1909.00171), [CGJS22 §1.3](https://arxiv.org/abs/2207.04342)). They do not impose a universal magnitude/precision/sparsity relation, so crossovers remain incomparable. In particular there is no literature convention freezing \(n\) to 160–384 or \(\delta\) to a constant fraction of the grader's endpoint error.
5. **Practically genuinely strong R₀ — FAIL for CJK14; UNSETTLED for any replacement.** The [pre-registered v4 head-to-head](../references/r4/SELECTION.md) chose CJK14 on the 60 public/sample cases (raw \(E_{60}=0.4496\), ALS20 \(0.9221\), weak \(0.7258\)). It did not test a Lovász cutting-plane solver. The [graded score](../../../var/stores/store-v63/results/job-20261207T115803Z-fb9126/score.json) has raw \(E=0.1243982196\) for the [shaved-face solver](../../../var/stores/store-v63/results/job-20261207T115803Z-fb9126/grade/source/README.md), against local \(W=0.4323107393\) and \(U=0.7053193424\); ratio \(E/W=0.28775\), \(0/72\) failures. Under v4's same-run below-reference mapping \(100-50E/W\), that is **85.61 / 100** versus reference **50 / 100**. The solver maintains primal incumbents and an affine lower model, prices star/chain/fractional faces, and is not Fujishige–Wolfe. Its submitted theorem gives \(O(n+nW_{\rm width}^2/\delta^2)\), not a claim of small error at \(6n\) on every instance; it is not a new published human anchor. Independently, [Bach §12.1](https://arxiv.org/abs/1111.6453) found the analytic-center cutting-plane method stronger than MNP across five examples including GENRMF, but in greedy iterations on different inputs, not under this head-to-head or with a verified sharper query guarantee for that concrete implementation. EN26-det and LSW have their own theorems; neither inherits the shaved-face result or Bach's measurements. A coupled finite-budget comparison with an eligible paper implementation is still needed before criterion 5 can pass. The frontier standard permits tuning only within the candidate paper's published grid; r4's benchmark pre-registration does not replace that grid. No new runs were made in Phase 1.

Consequently this topic **passes criteria 1–4 and fails criterion 5**, which is the same position as the other two topics and is treated as the expected state (standard §7). It was previously recorded as not ready to freeze; that rested on the anchor-eligibility reading corrected above. Keep the existing v4 reference as historical evidence, not as the rebuilt \(R_0\).

## Per-family tags for the zero-coverage gate

Standard section 3.2: premise tags satisfied by **no** scored family means the theorem is not
about this problem, so $G = 0$; partial coverage passes the gate and only reduces the band.
Family definitions from `versions/v4/workspace/task/problem.md` section 3.

Two tags hold on all six by construction (`problem.md` lines 9 and 60): the instances are
normalised to the critically balanced form $f(\varnothing) = f(V) = 0$, and no variable is
trivially eliminable. Nothing is supplied beyond the value oracle.

| family | `I` integer-valued | `QUAD` | `MOD` | `SYM` | `K(k)` sparse minimiser | `BAL` | `NO-ELIM` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `genrmf_long` | ✅ **after scaling**: $h = 10^{-3}$ lattice | ✅ s–t cut | ✗ | ✗ | ✗ | ✅ | ✅ |
| `genrmf_wide` | ✅ **after scaling**: $h = 10^{-3}$ | ✅ | ✗ | ✗ | ✗ | ✅ | ✅ |
| `concave_over_modular` | ✗ lognormal weights | ✗ | ✗ | ✗ | ✗ | ✅ | ✅ |
| `clustered_concave` | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ | ✅ |
| `logdet_dpp` | ✗ log-determinant | ✗ | ✗ | ✗ | ✗ | ✅ | ✅ |
| `cgjs_layered` | ✗ | ✗ | ✗ | ✗ asymmetric gating | ✗ | ✅ | ✅ |

### What this decides

**`Mknown` / `Fknown` are not instance tags, and the zero-coverage gate does not apply to them.**
Putting them in the table above was a category error, corrected here. The zero-coverage rule asks
whether a *family satisfies a theorem's hypotheses*; a supplied value range is a property of the
protocol, not of $f$. On this task nothing is supplied beyond the value oracle (`problem.md`
line 11), but the range is **dischargeable in $O(n)$ queries**: read $u_i = f(\{i\})$ and
$\ell_i = f(V) - f(V\setminus i)$ and take $W = \sum_i (u_i - \ell_i)$, which is exactly what the
winning v4 submission does to parameterise its own bound.

So the correct reading is a split, not a gate:

- a theorem that **assumes** a range is handed to it, and whose program also assumes it, is not a
  guarantee for the runs that produced the outputs — that fails `algo_theory`, by the ordinary
  edge rather than by zero coverage;
- a theorem that **measures** the range inside the budget and charges the queries has discharged
  the premise, and `PG-M`, the `Mknown` branch of `CP-LOG`, `ALS-A`, `CLSW-I`/`CLSW-IK`, `ALS-KI`
  and `CGJS23-Parallel` are all reachable that way, at the cost of the $O(n)$ probe.

The same distinction applies to any `SIDEINFO`-flavoured tag. Instance tags (`I`, `QUAD`, `MOD`,
`SYM`, `K(k)`, `EDGE(m)`, `UNIT-ST`) are what the zero-coverage gate reads.

**`I` covers 2 / 6, and only after a rescaling that costs three orders of magnitude.** The
GENRMF generator takes integer interior arc capacities but balances the terminal modular term
to three decimals (`versions/v4/generation/sfm_core.py`, `round_decimals=3`), so in the original
units these families satisfy `I_h` at $h = 10^{-3}$, not `I`. Measured on the sample oracles,
the two GENRMF families lie on the $10^{-3}$ lattice to $3\times10^{-7}$ while the other four
have residue $\approx 0.5$ at every scale tried, so the split itself is right.

An integer-valued theorem therefore applies to $1000f$. Coverage is unchanged at 2 / 6, but any
bound that depends on a magnitude -- $M$, $F$, the pseudopolynomial Wolfe endpoints, `LSW15`
Thm. 66 and Cor. 70, `ALS-KI` -- must be read with that factor carried through. The gate passes
and the band is reduced.

**`QUAD` covers 2 / 6, and they are the same two.** The quadratic and cut-structure track
(`QUAD`, `QUAD-m`, `QUAD-A`, `MOD`, `ST-D`, `ST-R`) lives entirely on the GENRMF families.
That whole branch of the frontier is reachable on exactly one third of this task.

**`K(k)` covers 0 / 6.** `problem.md` certifies $|S^*|/n \in [0.15, 0.85]$ offline, so minimisers
are strictly central and never sparse. Every sparse-minimiser guarantee -- `CLSW-IK`, `CGJS-KW`,
`CGJS-KS`, `ALS20` Thm. 2 -- **covers no scored instance** and scores $G = 0$ if relied on.

**Only the general real deterministic track reaches all six**: `EXACT`, `CP-LOG`, `WOLFE`, `PG`,
`HRRS-A` and the general `ALS-A` contract. That is where a submission has to live to avoid the
gate, and it is the same track `TRIVIAL-BOUND` sits on.
