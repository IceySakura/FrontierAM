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

Strong reference (S): Kutz length layers screened by LIS bounds, with a work cap and exact one-row Sakai fallback. O(n²) time, O(n) words.


# Longest common increasing subsequence

Given two integer arrays A and B of length n, return the length of their longest common **strictly increasing** subsequence. Choose increasing positions in each array. The values at corresponding positions must be equal and must strictly increase along the subsequence. Return zero if the arrays have no common value.

Design a fast exact deterministic algorithm. Prove a worst-case running time for it and implement it. Can you save time over quadratic DP within linear workspace? An alternative direction allows unrestricted workspace. See [theory](THEORY_PROBLEM.md) for what is compared.

## Timed batches

Read a batch from standard input. The first integer is the number of pairs of arrays. Each pair consists of three lines giving n, the n values of A, and the n values of B, respectively. Print one decimal length per pair in order.

Each process handles one batch of 1–128 pairs, with 1 ≤ n ≤ 24,000 and sum of n at most 60,000. Entries are signed 32-bit integers. Use standard C++17. The timer includes input, all preprocessing, computation and output. All answers must be exact. The executable need not enforce an asymptotic space bound mechanically. The theory review checks actual auxiliary storage against the track claimed.

For example,

```text
3
5
2 1 3 2 4
1 2 2 3 4
2
1 1
1 1
1
0
-4
```

has output

```text
3
1
0
```

In the first pair, 1, 2, 4 is feasible. The second pair tests strictness.

The large batches reproduce the alphabet regimes in [Agrawal §6.2](https://wmi.uwr.edu.pl/wp-content/uploads/sites/288/2022/07/praca-agrawal.pdf) and the separator construction with many significant matches in [Duraj, Appendix B](https://arxiv.org/pdf/1902.06864). These include perturbed companions and small checks. Additional full-size batches combine long common increasing subsequences, high-frequency keys and conflicting orders. Two further families use overlapping alphabet windows and long, incompatibly ordered decoys flanking repeated permutations. The full algorithm must work on arbitrary input. The weak anchor is textbook DP. The tuned anchor implements the linear-space frontier S.


# Can an exact LCIS use fewer operations?

Give a correct deterministic algorithm for every pair of length-n integer arrays and bound its worst-case running time. Count initialization and preprocessing. Allow a word RAM with Θ(log n)-bit words large enough for input keys and addresses, ordinary integer arithmetic, shifts and Boolean operations on words. No nonuniform lookup tables are supplied. The input is read-only, with one integer per word. Only the length is required. The theory ranges over all n, independent of the experimental size limits.

## Research settings and frontier

Pick either of the following settings. State the time bound and total peak auxiliary words, including stack, tables and copies. Each setting has one benchmark time position.

| ID | Allowed auxiliary workspace | Known time |
| --- | --- | --- |
| S | O(n) words | O(n²), [Sakai 2006](https://www.sciencedirect.com/science/article/pii/S0020019006001347), length recurrence in [Agrawal §2.4](https://wmi.uwr.edu.pl/wp-content/uploads/sites/288/2022/07/praca-agrawal.pdf) |
| U | No additional cap | O(n² (log log n)² / (log n)^(2/3)), [Agrawal 2021 thesis, Chapter 5](https://wmi.uwr.edu.pl/wp-content/uploads/sites/288/2022/07/praca-agrawal.pdf) |

The table compares the two caps, not exact space inside a cap. An S guarantee also applies to U. A U guarantee alone does not apply to S. Keep logarithmic and iterated-logarithmic factors. Compare upper bounds up to a constant uniformly for all large n. Strictly faster means a little-o time bound. For example, an O(n²/log n) result is a research target from [Agrawal and Gawrychowski §7](https://arxiv.org/pdf/2003.13589), not a proof of optimality.

General integer sequences include repetitions. A result parameterized by alphabet, answer length or match count is compared through its implied worst case over unrestricted arrays. No separate score for a distribution, subset of inputs, small fixed alphabet or finite-size speedup. For closure in S or U, match a problem lower bound for all algorithms in that setting within a constant factor, including logs. Reading alone costs Ω(n) in the worst case. The [conditional hardness reduction of Duraj, Künnemann and Polak, Theorem 3](https://arxiv.org/pdf/1709.10075) connects a truly subquadratic algorithm to breaking SETH. It supplies no matching unconditional lower bound here.

## Prior algorithms and identity

- The quadratic DP tracks either minimum tails by length ([Yang, Huang and Chao](https://www.csie.ntu.edu.tw/~kmchao/papers/2005_IPL_LCIS.pdf)) or maximum length ending at each position of B (S). S uses the best smaller endpoint seen during each row. Standard filtering, input transposition, loop changes, word packing alone and improved memory layout retain this identity.
- [Chan et al. §2](https://par.cse.nsysu.edu.tw/resource/paper/2007/071024/fulltext.pdf) rank matching position pairs by strict three-coordinate dominance. [Kutz et al. Fig. 2](https://www.cs.au.dk/~gerth/papers/jda11.pdf) advance by target length, tracking earliest feasible B endpoints with bounded prefix minima and occurrence successors. Their output-dependent bound uses the answer length. That length can be n. The quicker sparse or short-answer cases do not improve the table automatically.
- A prior S portfolio runs Kutz's length layers with a prefix-min tree and occurrence lists up to a fixed work cap, then restarts S. The tuned version removes noncommon keys and adjacent duplicates and takes one LIS per array. The number L of values shared by those two LIS is a lower bound. Scan the array with the shorter LIS. At each position, keep only lengths k no larger than its ending LIS length, with k plus the maximum number of strictly larger successors in increasing order at least L+1. These tests preserve every prefix of every chain longer than L. At each layer and eligible position, retain the earliest feasible endpoint in the other array. A smaller endpoint is always sufficient. If layer k is empty, return max(L,k-1).
- Process strips of 128 layers. Include candidates eligible anywhere in the strip or its preceding layer. Search each occurrence list by binary search or by a decreasing cursor when twice L is below the shorter LIS length. Prefix minima for a fixed key never increase during a layer. Thus cursors move at most O(n) times per layer. Charge all candidate visits, including ineligible positions scanned within a layer. After at most n²/floor(log2(2n)) such visits, switch to S if necessary. Visits cost O(log n) each. Initialization, cursor moves and strip filtering take O(n) per layer or strip, with at most n layers. This combination preserves S's bounds. Changing this screening, cap or search tuning alone retains identity.
- [Duraj, STACS 2020](https://arxiv.org/pdf/1902.06864) bounds significant pairs, saving a factor (log n)^(1/6)/(log log n)² over quadratic time. [Agrawal and Gawrychowski, ISAAC 2020](https://arxiv.org/pdf/2003.13589) use tabulation and a frequent/rare split, saving sqrt(log n)/log log n. U uses variable-size blocks and the significant-pair bound together. Their stored structures cannot simply be assumed to take linear space. A faithful improvement needs its own storage and time accounting.

Explain the algorithmic change and why each branch is covered by your theorem. Give costs for any parameter that is fixed in code for machine word size. A mathematically faster branch disconnected from scored outputs does not justify a claim for the implementation.
