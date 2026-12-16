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

Strong reference (FSC): Björklund et al., Theorem 1, ranked zeta transforms, rank products and Möbius inversion. O(n² 2^n) exact operations.


# Subset convolution

Two arrays f and g are indexed by the subsets of an n-element universe. Compute, for every S,

$$h(S)=\sum_{T\subseteq S}f(T)g(S\setminus T).$$

Design a fast exact algorithm. The [theory](THEORY_PROBLEM.md) asks how far the time can be reduced over general rings. Implement the same algorithm using residues modulo 998244353.

## One process, one input

The first line contains n (0 ≤ n ≤ 20). Each of the next two lines contains 2^n integers in [0, 998244353), first f and then g. Index i denotes the subset of bit positions set in i, starting with the empty set at i = 0.

Print all 2^n values h in increasing mask order as decimal integers in [0, 998244353). The time includes reading, preprocessing and writing the complete output.

Example input

```text
2
1 2 3 4
4 3 2 1
```

Output

```text
4 11 14 30
```

The benchmark adapts [Library Checker's Subset Convolution](https://raw.githubusercontent.com/yosupo06/library-checker-problems/master/set_power_series/subset_convolution/info.toml), including three dense maximum-size tests. It adds data concentrated near the modular boundary, including an n=20 input with both arrays within 32 of the modulus, to exercise reduction and cancellation. The weak anchor enumerates submasks. The strong anchor implements the ranked transform FSC.


# How small can the overhead over 2^n be?

Compute the entire subset convolution of two functions on the n-dimensional Boolean lattice, exactly and deterministically for arbitrary commutative rings with identity. The program specializes this algorithm to the given modular ring. Arithmetic optimizations implementing its scalar operations are welcome.

## One research setting

Use an algebraic RAM with unit-cost ring addition, subtraction and multiplication. Elements are opaque scalars and may be copied. Constants 0 and 1 are available. Count all scalar operations, memory accesses, control and ordinary operations on Θ(n)-bit address words. Masks, indices and addresses occupy a constant number of words. Charge all tables and preprocessing. No division, coefficient-bit access, free roots of unity or encoding many arbitrary ring elements into one integer. Give a uniform worst-case running time as n grows.

| ID | Known time | Method |
| --- | --- | --- |
| FSC | O(n² 2^n) | [Björklund et al., STOC 2007, Theorem 1 and §2](https://arxiv.org/pdf/cs/0611101) |

Keep polynomial and logarithmic factors in n. Compare up to constant factors across all large n. For instance, O(n² 2^n / log n) would strictly improve FSC. A lower exponent of 2 alone is unachievable for explicit output, which costs Ω(2^n). Closure needs an unconditional matching problem lower bound within constant factors for this setting. Counting multiplications alone or hiding the n dependence inside O* does not settle this question.

## Prior algorithms and identity

- Enumerating every submask for each output takes O(3^n) time. Overlap is forbidden. Ordinary OR or XOR convolution alone computes different functions.
- FSC groups each function by subset cardinality, takes subset sums for each rank, multiplies the two rank polynomials at each mask and inverts the subset sums. At a set S use coefficient |S|. Implementations may interchange independent transform stages, prune ranks known to be zero or irrelevant, fuse loops, tile data, delay exact reductions or switch to direct enumeration at small sizes.
- [Stoian, Theorem 1](https://arxiv.org/pdf/2404.18522) uses Fourier transforms of cardinality slices. This is additional prior art for identity. A proof using Fourier inversion has to establish the arithmetic requirements for this problem's rings. Fast operations on an NTT-friendly field at the experimental sizes alone do not give a bound over the full setting.
- A small [bilinear rank](https://drops.dagstuhl.de/storage/00lipics/lipics-vol383-ccc2026/html/LIPIcs.CCC.2026.11/LIPIcs.CCC.2026.11.html) need not imply a small total running time. Account for all linear maps as well as products and any coefficient construction.

State the mathematical algorithm at general n, map it to the modular implementation, and justify reduction frequency and integer widths. The same code path must genuinely implement the claimed algorithm at the tested sizes.
