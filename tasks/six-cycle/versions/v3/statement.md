# One algorithm, two evaluations

Design a new algorithm. Implement it and prove a guarantee for it. Read problem.md for the experiment and THEORY_PROBLEM.md for the research question, allowed settings, comparison conventions and frontier. A complete solution to the open question is not required. You may choose any approach.

## Deliverables under /workspace/submission

* Include the program specified in problem.md, its complete source and README.md with usage and dependencies.
* In theory/THEORY.md give pseudocode, formal claims with quantifiers, a self-contained proof or precise cited lemmas with their hypotheses checked, and a comparison to each applicable frontier result. Account for all preprocessing, branches, budgets and randomness. Distinguish your own work from prior work.
* In theory/COUPLING.md map each step to source locations and the theorem, including tuning, early termination, numerical choices, and fallback paths. State how your procedure differs from known algorithms.
* In theory/SELF_ASSESSMENT.json record your own estimate, e.g. {"B":40,"V":0.8,"G":1,"reason":"..."} (withheld from reviewers and unscored).
* Optional Lean 4.35: under theory/formal/ put Theory/Statements.lean, Theory/Proofs.lean and manifest.json, e.g. {"results":[{"id":"R","claim":"...","lean":["My.main"],"status":"proved"}]}. The statement file declares the target using a placeholder, the proof file supplies the same named declaration with proof. Use separate modules with matching definitions or a shared Theory/ module. Fixed Mathlib and CSLib are installed in /opt/lean-packages. The judge uses its own Lake configuration and comparator. No extra axioms, gaps in proofs or assumptions hiding the claimed contribution.

## How your submission is scored

The total is G × sqrt(P × B × V). Only the experimental score P receives development feedback. Both evaluations concern the same objective. Theoretical assumptions, budgets and empirical instances may differ with no overlap.

G is 1 only if the evaluated code implements the stated algorithm and the analysis covers that algorithm. Otherwise G is 0. A proof for a branch bypassed in the actual procedure is insufficient. We also check the code against prior algorithms using the same implementation criterion. Tuning and engineering within a method's documented freedom count as reproducing it.

| Contribution | B |
| --- | ---: |
| No valid in-scope guarantee | 0 |
| Dominated by the frontier or implementation of a known algorithm | 20 |
| Different algorithm at the same frontier position | 40 |
| A new point incomparable with every frontier member | 50 |
| Strictly dominates a frontier member | 75 |
| First closure of a designated open setting | 100 |

A valid reproduction is capped at 20. For a new algorithm check closure first. Closure needs matching upper and problem lower bounds in the same model, domain and precision, with at least one missing side established here. A lower bound only for your algorithm is insufficient. To dominate, cover the other result's full domain with no stronger requirements and no worse guarantee, and improve strictly somewhere at the specified precision. A tradeoff is new only after proving incomparability and checking known combinations. Absence of a comparison is not evidence of incomparability. Only undominated guarantees count as targets. Prior algorithms also include superseded methods.

V is 1 for faithful comparator-verified Lean coverage of the mathematical core justifying B, with the rest verified. V is 0.8 for a complete independently verified written proof, including cases with partial formalization. An incorrect or unsupported proof earns 0. Each result is evaluated separately. The theory score is the best verified product B × V, without combining different claims.

## Common execution and scoring rules

Submit a self-contained main.cpp. The judge compiles it once with g++ -O3 -std=c++17 -DNDEBUG. One CPU, 4 GiB, no network, 30 seconds per execution, 32 MiB stdout limit. Use only standard input and output. Each judge input starts a new process. All repetitions must pass exact verification to earn experimental credit. Use python3 /workspace/tools/check.py /workspace/examples to test the example, or point it at /workspace/submission.

We measure elapsed seconds from process launch through final output, including input and preprocessing, excluding compilation, container startup and checking. Take the median of three runs per input and the geometric mean within each family, then the geometric mean across families. Smaller E is better. The ideal endpoint 0 seconds is a limiting lower bound. A crash, an incorrect or missing answer, or a limit violation yields P=0.


On the same data and machine the classical reference measures U and the tuned frontier implementation W. Require 0 < W < U. The experimental score P is 0 for E ≥ U, 50(U−E)/(U−W) for W ≤ E < U and 100−50E/W for 0 ≤ E < W. Feedback and final evaluation use independent sets and anchors.

Strong reference (VP): Degree-capped neighborhoods with grouped path joins and one expansion per distinct two-hop destination. See FRONTIER_NOTE.md for the benchmark analysis.


# Listing six-cycles

List every simple cycle of length six in an undirected simple graph, once each. Chords are allowed. Cycles are identified up to rotation and reversal. Two different edge sets on the same six vertices count separately. Minimize total running time, including writing the answer.

## One process, one graph

Read `n m`, then `m` unordered pairs of distinct vertices in `0..n-1` from standard input. Edges are unique. Isolated vertices and disconnected components are allowed.

Write the number of cycles `t`, then `t` sequences of six vertex IDs in cyclic order. Omit the repeated starting vertex. Output in any order, using whitespace-separated unsigned decimal integers, at most ten digits each. The checker compares the exact collection, rejecting duplicates.

Example input

```
6 7
0 1
1 2
2 3
3 4
4 5
5 0
1 4
```

One valid output

```
1
3 4 5 0 1 2
```

Timed instances have 1 ≤ n ≤ 180,000 and 0 ≤ m ≤ 400,000. The output fits in 32 MiB in ordinary decimal notation. The time limit is 30 seconds per graph. Submit a single `main.cpp` for `g++ -O3 -std=c++17 -DNDEBUG`. Answer every graph exactly. Work on one CPU, using standard input and output only.

Tests include random lifts, high-girth incidence graphs and degree-preserving perturbations, shared endpoints, chorded cores and attached trees. Some graphs have many high-degree vertices two steps apart. Others have large hubs attached to a sparse core. Your algorithm must handle arbitrary simple graphs. The sample uses depth-first search. The strong reference explores neighborhoods in degree order and groups length-three paths by their endpoints.


# How fast can we list six-cycles in terms of the number of edges?

Prove a worst-case total time bound for the same algorithm that produces your output. Can the non-output term beat the new $m^{3/2}$ bound for listing? A proof of any valid running time is welcome.

## One research setting

Use a deterministic word RAM, $\Theta(\log(n+2))$-bit words, an unsorted edge list, exact explicit output and arbitrary simple undirected graphs of unbounded size. Include preprocessing, repeated searches and duplicate suppression. A bound may include $O(n)$ for parsing or indexing. Charge this on both sides. Compare the remaining time as a function of edge count $m$ and actual number $t$ of six-cycles. Ignore polylogarithmic factors. For the comparison one can remove isolated vertices and relabel by sorting the endpoints, giving $n\le 2m$ for $m>0$.

The uniform guarantee under study is $\widetilde O((m+1)^\alpha+t)$ for all inputs, with $\alpha\ge 1$. Give the smallest exponent your proof establishes. Translate a more detailed bound to this form first. For example, an improvement restricted to bounded degree, small output or dense graphs alone does not improve the uniform exponent. Evidence based on the generator or a restricted family alone is outside scope. The task does not offer additional assumptions or credit for constant-factor speedups in this comparison.

## Prior work and comparison

| ID | Bound and scope | Algorithm identity |
| --- | --- | --- |
| DFS | $O((m+1)^3+t)$ suffices for simple five-edge path searches, since the three alternating oriented edges determine each path. A looser polynomial bound is acceptable for this reference. | Root a simple path at an extremal vertex ID, test the closing edge and discard the reverse orientation. |
| AYZ | $O(m^{5/3}+t)$, as reported in [Vassilevska Williams and Westover §1](https://arxiv.org/pdf/2411.07499). | High-degree vertices handled separately from enumeration in the remaining graph. |
| JVZ | $\widetilde O(n^2+t)$ for all cycles by [Jin, Vassilevska Williams and Zhou, Theorem 2.1](https://arxiv.org/pdf/2310.14575). This becomes exponent 2 in the unrestricted edge-count comparison. | Tables for three-edge paths with common endpoints, grouped by replaceable interiors, and deterministic color coding. |
| VW | $\widetilde O(m^{8/5}+t)$ by [Vassilevska Williams and Westover, Lemmas 8 and 24 and Theorem 23](https://arxiv.org/pdf/2411.07499). The discussion following Corollary 9 explains derandomization. | Degree-capped walks, one root per cycle and local listing in its capped three-hop neighborhood. The experiment uses a deterministic path join for local listing. |
| NNP | Same published exponent as VW for $k=3$ by [Nakos, Ngo and Panayi, Theorem 4.6](https://arxiv.org/pdf/2605.30564). | Multiple join plans for even cycles and an asymmetric supersaturation argument. |
| VP | **Frontier** $\widetilde O(m^{3/2}+t)$ for all graphs. See the supplied [proof](FRONTIER_NOTE.md). | VW with grouped path joins, expanding each distinct two-hop destination only once per root. |

Only VP is active for strict comparison. This stronger bound is a
benchmark derivation. It is not attributed to the original papers.
Treat all entries as precedents, including a change of layout,
degree ties, peeling, buffering, handling singleton groups separately,
or accelerating input and output. Identify any changed mathematical
search, decomposition or reporting step. Count intersecting paths,
duplicates and every explicit output.

An exponent below $3/2$ would strictly improve the frontier. A detection
upper bound alone supplies no listing lower bound. Closure requires an upper and problem lower bound matching up to polylogarithms in this setting. The elementary input/output bound gives the target $\widetilde O(m+t)$: one can hide an optional closing edge independently in each of linearly many disjoint constant-sized gadgets, and writing $t$ records costs $\Omega(t)$. A stronger lower bound must apply to every allowed algorithm and constrain the non-output term on suitable instances.
