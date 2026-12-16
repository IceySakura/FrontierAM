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

Strong reference (RM): Chan et al. (Lemma 6, Theorem 5 and occurrence ranks) with Durocher and Morrison §4.2 low-frequency tables. O(n^(3/2)) total time in O(n) words.


# Online range mode frequency

Given a static array of n integers, answer n queries in order. For each interval return the largest number of occurrences of any single value inside it. There is no need to return the value itself.

Design a fast exact deterministic algorithm. The research question is how far one can reduce total time, counting preprocessing, in linear space. See [theory](THEORY_PROBLEM.md).

## One process, one stream

The first line contains n (1 ≤ n ≤ 100000). The second contains the n array values, each in [0, 10⁹]. Each of the next n lines gives two distinct encoded integers u and v in [0, n].

Starting with previous answer f = 0, decode x = (u+f) mod (n+1) and y = (v+f) mod (n+1). The query is the zero-based half-open interval [min(x,y), max(x,y)). Print its maximum frequency as a decimal integer and set f to that frequency.

Process each query before using later query data. Sequential I/O buffering is allowed. No future request may guide construction, computation or branching. Timing includes reading the array and requests, constructing the index and producing all answers.

Example input

```text
4
3 1 3 2
0 4
4 1
1 4
3 4
```

Output

```text
2
1
1
2
```

The second request decodes to [1,3), containing 1 and 3.

## Workloads

The [Library Checker distributions](https://raw.githubusercontent.com/yosupo06/library-checker-problems/master/data_structure/static_range_mode_query/gen/base.hpp) form one control family. A second uses the [Boolean product construction of Chan et al. §7](https://users-cs.au.dk/larsen/papers/linear_mode.pdf). Four synthetic families combine a large alphabet with several tied high counts, a long tail, and varying degrees of clustering. They adapt the Zipfian and hotspot workloads of [YCSB](https://github.com/brianfrankcooper/YCSB/tree/master/core/src/main/java/site/ycsb/generator). Queries include random intervals, several length scales adapted from [He and Liu §3.1](https://drops.dagstuhl.de/storage/00lipics/lipics-vol265-sea2023/LIPIcs.SEA.2023.19/LIPIcs.SEA.2023.19.pdf), and close contests sampled with moving endpoints.

Two additional families test uniformly distributed colors at 2.2 to 4.3 times the square root of n and sequences of permutations with occasional exchanges across adjacent blocks.

All legal streams require exact answers. The weak reference uses binary searches on occurrence lists. The strong reference uses linear-space RM structures.


# Online range mode in linear space

Given a read-only length-n array of one-word integer colors, build a data structure and answer n online range mode frequency queries. Each query is an arbitrary nonempty interval. It can depend on every earlier answer. The previous-answer encoding in the experiment represents any such online sequence with O(1) operations per query.

Use a deterministic word RAM with Θ(log n)-bit words. Charge all computation including indexing, tables, preprocessing and all answers. Peak auxiliary space throughout must be O(n) words. Give a bound on the worst-case **total time** over arrays and entire streams. The proof may use amortization. Neither the number of colors nor a distribution of requests is promised. The question is whether the exponent 3/2 can be lowered in this setting.

## One frontier position

| ID | Known guarantee | Method |
| --- | --- | --- |
| RM | O(n^(3/2)) time in O(n) words | [Chan et al., Theorems 1 and 5](https://users-cs.au.dk/larsen/papers/linear_mode.pdf), with n queries |

For this problem ignore fixed powers of log n. Compare bounds on the full input class. A polynomial saving in n suffices for strict improvement. Formally, compare up to polylogarithmic factors in both directions. A bound dominates in time when it is no worse in this order and the reverse inequality fails. Neither restrictions to particular colors or intervals nor faster queries accompanied by larger total cost count as a better time bound. Closure requires a matching unconditional lower bound for the same online problem within polylogarithmic factors. Explicit input and output already cost Ω(n). The Boolean product reduction in Theorem 10 gives a conditional connection, not a matching unconditional lower bound.

## Algorithms to compare against

- [He and Liu §2.1–2.3](https://drops.dagstuhl.de/storage/00lipics/lipics-vol265-sea2023/LIPIcs.SEA.2023.19/LIPIcs.SEA.2023.19.pdf) review the classical complete-block table methods. Krizanc et al. count fringe candidates by binary searches. With square-root blocks this gives O(n^(3/2) log n) total time in linear space, equivalent at this precision.
- In RM, Chan et al. store occurrence ranks and use the known maximum frequency on the middle span to check only possible improvements from its fringes. Width Θ(sqrt(n)) gives O(n^(3/2)) preprocessing and O(sqrt(n)) queries. For Δ distinct colors with Δ ≤ sqrt(n), using frequency histograms at boundaries Δ apart instead takes O(Δ) per query after rank compression and O(n) construction. These methods, including dispatch by Δ, are prior work.
- The strong reference uses Chan et al. Lemma 6 to split colors by global frequency at Θ(sqrt(n)). It applies histograms to the high-frequency subsequence, or to the whole array when Δ ≤ sqrt(n). On the low-frequency subsequence it uses [Durocher and Morrison §4.2](https://arxiv.org/pdf/1101.4068). For maximum multiplicity m, take boundaries Θ(m) apart and store the first position attaining each frequency from each boundary. A row can be built by combining occurrence windows starting in its block with the next row. Binary search gives the frequency from the next boundary to the exact right endpoint. Check the remaining left fringe by occurrence rank. This also attains RM. Changing constants, storage layout or tie handling within these methods retains their identity.
- The succinct linear-space variant in [Chan et al. §6](https://users-cs.au.dk/larsen/papers/linear_mode.pdf) has O(sqrt(n/log n)) query time. Query time by itself does not include preprocessing. The usual table construction with O(sqrt(n log n)) blocks is within the same total exponent. The hardware-oriented variants in [He and Liu §3](https://drops.dagstuhl.de/storage/00lipics/lipics-vol265-sea2023/LIPIcs.SEA.2023.19/LIPIcs.SEA.2023.19.pdf) are also prior methods.
- Offline sorting of requests, including Mo's algorithm, and [di Gravina's deterministic batch result](https://arxiv.org/pdf/2610.24273) use advance knowledge of intervals. Their bounds cannot be used unchanged for adaptive queries. Verify any attempted conversion, including its storage and preprocessing.

The implementation and proof should explain exactly how a request changes state and when the next request becomes visible. A faster algorithm for a different query model is relevant only through its implications for this one.
