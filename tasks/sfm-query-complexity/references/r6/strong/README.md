# SFM v6 strong reference: fully corrective Fujishige–Wolfe

`./run.sh` is a standalone Python 3 + NumPy JSON-lines executable. The
algorithm is from the `CJK2` / `WOLFE` lineage:
[Chakrabarty, Jain & Kothari, *Provable Submodular Minimization using Wolfe's
Algorithm*, author revision](https://deeparnab.github.io/PUBS/CJK2.pdf),
Algorithm 1 and Theorem 5, with the full-history correction of
[Lacoste-Julien & Jaggi, *On the Global Linear Convergence of Frank-Wolfe
Optimization Variants*, NeurIPS 2015](https://arxiv.org/abs/1511.05932),
Algorithms 3–5. Search and rounding are unchanged from [`r5/strong`](../../r5/strong/README.md).

## What runs

1. Price an Edmonds greedy chain, then repeat greedy pricing and fully
   corrective minimum-norm solves over the collected bases. A positive
   diagonal metric rescales the observed coordinate magnitudes. Within a
   correction, a rank-revealing least-squares solve on **differences** of
   active vertices avoids squaring the condition number with a Gram matrix.
   Wolfe's minor cycles move to the affine minimizer or hit a simplex face;
   the full vertex history is available for re-entry.
2. Carry a small fraction of the preceding Wolfe direction into the weak-sign
   band selection. Run **the same** fully corrective solver on the exact
   contraction/restriction minor around that band. This is the base-polytope
   face construction in [Bach, 2013](https://arxiv.org/abs/1111.6453),
   Proposition 4.7. The band is a budgeted working set, not a claim that the
   fixed labels belong to a global optimum.
3. Keep the best evaluated prefix and test additional threshold blocks and
   neighboring sets. Before these additional evaluations, screen with the
   full-space affine lower envelope \(\max_j q_j(S)\le f(S)\),
   since each priced \(q_j\) is a true Edmonds base. The minor direction
   affects the proposal ordering but is never used as a global lower bound.

For a fixed positive diagonal \(D\), the sign threshold of an exact minimizer
of \(x^\top D x/2\) on \(B_f\) is still a minimizer of \(f\): it is the negative
level set of the exposing direction \(Dx\), so its inequality is tight and
attains the Edmonds lower bound. The implementation uses changing observed
diagonals, a budget-limited minor, and possibly a truncated prefix sweep; it
does **not** claim the unmodified CJK2 iteration bound for that schedule.

## Stopping

The solver uses only `n`, `t_max`, the published endpoint values and `eval_bits`
responses. It runs the existing search and rounding schedule with the
internal allowance `min(t_max, floor(20.92*n))`, then sends its best queried
subset in one `done` message. It can stop before spending the full allowance
when the schedule has no more candidates. The allowance was selected on the
public set before private grading; see [`SELECTION.md`](../SELECTION.md).
The solver does not receive \(f^\star\), and makes no claim that its stopping
target certifies exactness. Only the host checks the answer.
