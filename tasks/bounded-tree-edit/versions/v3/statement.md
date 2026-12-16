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

Strong reference (KS): Kociumaka and Shahali, ESA 2025, Section 3 and Theorem 1.2. A pruned Klein DP on parenthesis intervals, with exact half-edit accounting.


# Thresholded ordered tree edit distance

Given rooted, ordered, labeled trees A and B, return their edit distance if it is at most k and return k+1 otherwise. Minimize running time.

Each operation costs one.

* Change a vertex label.
* Delete a vertex. Its ordered children take its place, in order.
* Insert a vertex around a consecutive block of siblings, possibly empty. The chosen siblings become its ordered children.

The original roots may be deleted or inserted. Equivalently, hang both trees below identical dummy parents that cannot be edited. Edits can pass through forests. Deleting a vertex keeps all its descendants.

## Input and output

The first integer is the number q of pairs. For each pair read `a b k`, then a records for A, then b records for B. Each record is `parent label` for the next vertex in preorder. Number vertices from 0 separately for each tree. The root has parent -1, every other parent is an earlier vertex, and siblings occur in left-to-right order.

Print one decimal integer per pair in input order. Timed batches have 1 ≤ q ≤ 64, 1 ≤ a,b ≤ 2,000, 0 ≤ k ≤ 24 and integer labels in 0..255. The distance can exceed k. The algorithm must handle arbitrary tree shapes.

Example input

```
2
5 4 1
-1 0
0 1
1 2
1 3
0 4
-1 0
0 2
0 3
0 4
1 1 0
-1 2
-1 3
```

Expected output

```
1
1
```

The first pair can be matched by deleting vertex 1 of A and promoting its two children. The second pair is over threshold.

Tests start from combs in both directions, alternating or mixed spines, full binary trees, bounded-fanout trees and shallow wide trees. Expect equal sizes with changed ancestry, identical labels, changes of root, identical trees and distances near k. An optimal string alignment of the traversal labels need not respect ancestry.

Implement the algorithm in defined C++17. In particular compute an in-bounds
index before adding it to a pointer. A demonstrated execution of undefined
behavior on an allowed input fails the implementation check, even if the
compiler happens to recover an in-bounds final address. A possible warning
alone is not such a demonstration.


# How much does the threshold cost?

For a pair of rooted ordered trees with $N$ real vertices in total, can one improve on the $\widetilde O(Nk^2)$ running time of thresholded tree edit distance at moderate thresholds? Give the strongest bound you can prove for your implementation's algorithm.

## One comparison setting

Use the same unit edits, ordered forest semantics and exact truncated output as in the experiment. Analyze one pair in the deterministic word RAM with $\Theta(\log(N+2))$-bit words and one word per label. Allow arbitrary labeled trees of unbounded size. The threshold $k$ is given. There is no promise that the true distance is at most $k$.

Compare worst-case total time including input and preprocessing, as a function of $(N,k)$ throughout
$$
\lceil N^{1/4}\rceil \le k \le \lfloor N^{1/2}\rfloor .
$$
This is the range from the crossover of the two parameterized algorithms below to the threshold at which the banded method costs quadratic time. The program must also answer smaller and larger thresholds in the experimental range. A stronger full-domain theorem can be restricted to this comparison range.

Ignore polylogarithmic factors in $N$. A strict improvement needs no loss throughout the range and a gain beyond polylogs on at least one subrange. For example, prove a fixed power saving uniformly for $k=\Theta(N^c)$ for some declared constant $1/4\le c\le1/2$, or on a wider interval. Include exact and over-threshold cases. Promises on fanout, shape, repeated labels or how the two trees were generated are outside the research setting.

## Published methods and guarantees

| ID | Time and scope | Key steps |
| --- | --- | --- |
| ZS | [Zhang and Shasha](https://doi.org/10.1137/0218082), $O(N^4)$ worst case, often much less. | Postorder keyroots, forest prefix tables and reuse of subtree distances. |
| AJ | [Akmal and Jin, ICALP 2021](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICALP.2021.12), $O(Nk^2\log N)$. | Prune Klein's forest decomposition by three size discrepancies. |
| KS | **Frontier**, [Kociumaka and Shahali, ESA 2025, §3 and Theorem 1.2](https://arxiv.org/pdf/2507.02701), same position as AJ. | Encode both ends of each vertex, prune Klein states by endpoint displacement, and charge each parenthesis half an edit. |
| KS-low | Same paper, Theorem 1.1, $O(N+k^6\log(k+2))$. | Compress repetitive tree structure and accelerate banded DP, most useful below the comparison range. |
| General TED | [Nogler et al., STOC 2025](https://arxiv.org/pdf/2411.06502), $\widetilde O(N^{(3+\omega)/2})$ for unit edits and unrestricted distance, with matrix multiplication exponent $\omega$. | Bounded monotone products. Even granting this bound, it is above the banded frontier in our range. |

Only the AJ/KS position is active. A bound in terms of the true distance needs a time guarantee when the distance exceeds k. Section 3 of KS uses the supplied threshold directly. Explain which search, recurrence or decomposition differs from prior methods.

Existing techniques include swapping inputs, forced edits, memoization, storage changes and [traversal string bounds](https://arxiv.org/pdf/2609.03078). The benchmark's KS implementations also test prefix and suffix string bounds on Euler intervals and cancel identical complete subtrees at the active boundary. The current KS reference also applies the two-endpoint displacement test
described below and fills the interval tables in bottom-up order. These
refinements preserve the stated order.

Count endpoint deletions or insertions as one unit and charge one unit
at each endpoint for a relabeling. Let $D$ be the difference in total
endpoint counts, and $x,y$ the two B-minus-A displacements of a matched
node's opening and closing tokens. With relabeling indicator $c$, every
such match must have $|x|+|y-x|+|D-y|+2c\le 2k$. This charges disjoint
sections of the Euler alignment. When a traversal reaches the second
endpoint it can also use the lower bound up to the first endpoint plus
the intervening displacement cost and both label charges. This only
tightens safe pruning. The table recurrence is unchanged.

Closure requires matching upper and problem lower bounds up to polylogarithms throughout this setting. Reading labels forces $\Omega(N)$ time. On two identical all-zero paths of equal length, changing more than $k$ uninspected labels on one side forces more than $k$ edits. Adjacent unequal lengths give the same argument when the longer path is altered. A hardness result for weighted edits, for unrestricted distances, or only for a family of dynamic programs cannot establish closure here.
