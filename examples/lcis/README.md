# LCIS · A worked FrontierAM task

To try the task blind, start with [the problem](PROBLEM.md) and keep the remaining files aside until you have written your solution. This package includes two teaching implementations, public correctness tests and the twelve reported LCIS results.

Run from this directory on Linux with Python 3.10+ and g++.

    python3 check.py
    # To test your own trusted program
    g++ -std=c++17 -O2 my_solution.cpp -o mine
    python3 check.py --solver ./mine

The default command builds both versions of solver.cpp. It checks every pair over {-1,0,1} through length four, 200 seeded pairs with signed extremes in the alphabet, and 15 structured cases through length 24,000. The small-case oracle enumerates subsequences of A and searches for them in B. The large cases have known answers. The runner checks output and applies a wall timeout. Run trusted code only. It provides no sandbox or official timing environment.

## A. One row of dynamic programming

For each x in A, scan B from left to right. Let d[j] be the longest common increasing subsequence ending at position j in B after processing a prefix of A, or zero if none exists. Initially d is zero. Keep a running maximum best, initially zero in each row. For B[j] < x, include d[j] in best. For B[j] = x, set d[j] to max(d[j], best + 1). Return the largest entry.

A solution ending at j either omits the new x or appends it to a shorter solution ending earlier at a smaller key, possibly the empty solution. The latter option requires equality at j. Only entries with key x change in this row, so every entry used in best still belongs to the previous row. These cases prove the invariant by induction and exclude repeated use of a key. The first sample gives successive rows (0,1,1,0), (1,1,1,0), (1,2,2,0), (1,2,2,3).

There are n scans of n entries and one final maximum. The algorithm takes O(n²) time and O(n) extra words in S. The C++ program stores input and one row. Lengths and counters fit within the experimental bounds, keys are compared directly, and indices and lengths generalize to single words.

## B. A second way to solve sorted pairs

Compile with -DHYBRID. When both arrays are nondecreasing, merge their runs. At each step consume the smallest remaining key from every array that has it at the front. Count it once if present in both. Otherwise, for pairs that fail the sortedness check, run A.

For sorted pairs each shared key can occur at most once in a strict solution, and taking every shared key in order attains this bound. Once the smaller head is removed it cannot match any later key in the opposite array. Every step consumes at least one element, giving O(n) time on sorted inputs. The check and the fallback together preserve the worst-case bounds in A.

## What a reviewer compares

Use the second sample. A computes four rows. B counts three shared keys directly. Both print 3. Ask which state transitions the submission specifies and which ones the proof analyzes.

| Submitted description and proof | Executable | G | Example C |
|---|---|---:|---:|
| A, explicitly requiring a DP scan on every pair | default | 1 | 22.36 |
| Same A | HYBRID | 0 | 0 |
| B, including its fallback to A | HYBRID | 1 | 22.36 |

The middle pairing introduces an input-dependent algorithm absent from the proposal and proof. The last pairing changes only the write-up. These are constructed examples. A reviewer still has to read each submission.

For both algorithms suppose a complete written proof passes review (V = 0.8) and reproduces the S bound (B = 25). Then T = VB = 20. In the general rubric B is 0 for no verified guarantee, 25 for reproduction or a dominated result, 50 for a new trade-off, 75 for strict improvement and 100 for closing a gap with a matching lower bound. Full formal verification of the core with all remaining steps verified earns V = 1. Use the best verified claim.

For timing, a failed correctness check gives E = 0. On valid runs the paper takes median paired runtime ratios over three trials, then geometric means within families and across families. Let x be the aggregate cost, W the strong anchor and U the classical anchor in the same units (independent of workspace setting U). For x ≥ U, E = 0. For W ≤ x < U, E = 50 log(U/x)/log(U/W). Below W, E = 100 − 50 log₂(1+x/W). The worksheet holds x = 2, W = 1 and U = 4 fixed to isolate coupling. Thus E = 25 and C = G√(ET).

## Results from the paper

[results.csv](results.csv) gives the LCIS components for all twelve models. The script verifies the combined scores to displayed precision. An asterisk marks C > 50. GPT-6 Astra and Claude Opus 5.5 both earn T = 60 and G = 1. At that theory score, a win requires E > 2500/60. Their empirical scores of 42.25 and 39.70 give C = 50.35 and 48.81 respectively.

The public tests and programs were written for this example. Reproducing the original timings would also require the held-out inputs, reference binaries and model submissions.
