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

Submit a self-contained solve.py defining solve(info, query). Use Python 3.11, its standard library and NumPy. Use JSON-compatible finite numbers, lists and dictionaries for requests and results. Do not print to stdout. The judge holds the hidden oracle in a different process. A fresh solver starts for each instance, with one CPU, 4 GiB, no network and 30 seconds per instance. The judge allows at most info["T"] calls and 16 MiB per protocol line. Run python3 /workspace/tools/check.py /workspace/examples to test the example, or point it at /workspace/submission.

The judge takes the arithmetic mean of the specified capped losses within each family, then the arithmetic mean across families. Smaller E is better. A crash, timeout, invalid return or budget violation incurs that case's maximum loss. The ideal loss is zero.


On the same data and machine the classical reference measures U and the tuned frontier implementation W. Require 0 < W < U. The experimental score P is 0 for E ≥ U, 50(U−E)/(U−W) for W ≤ E < U and 100−50E/W for 0 ≤ E < W. Feedback and final evaluation use independent sets and anchors.

Strong reference (M2): Guarded spectral gradient and polar steps, using a clipped BB2 step and the comparison of linear gains in THEORY_PROBLEM.md.


# Small gradients throughout matrix optimization

A gradient probe returns the full matrix $G=\nabla f(W)$. Design a deterministic
method to make the **mean nuclear norm** of all $T$ queried gradients small.
The nuclear norm is the sum of singular values. Every probe counts, including
trial points used for tuning and repeated visits.

Implement `solve(info, query)` in `submission/solve.py`. The dictionary gives
`m`, `n` and `T`. Call `query(W)` exactly `T` times, first at the zero
matrix. Both $W$ and the returned gradient are lists of $m$ rows of $n$
numbers. Each coordinate of $W$ must be finite and in $[-10^4,10^4]$.
Use only the gradients, no function values or other oracles.

Return the zero-based integer index of a queried point with smallest
gradient nuclear norm. Track the earliest minimizer. For numerical ties
any index within $10^{-10}\|G_0\|_*$ of the minimum is accepted.
The best point is a usable output. The score depends on the entire trajectory.

Experimental cases have $m=n\in\{10,16\}$ and $T\in\{24,60\}$.
Gradients are deterministic full-batch evaluations in floating point. The
objectives use teacher–student regression (matched or overcomplete student)
and robust matrix sensing with outliers (Cauchy or Welsch loss).
All hidden data stay fixed for the run. No instance-specific bounds on
smoothness or curvature are supplied. See THEORY_PROBLEM for the
analytical regime and explain the tuning used in each part.

Let $A_T=T^{-1}\sum_{t=0}^{T-1}\|G_t\|_*$. Subtract the compulsory first
term and normalize by the initial norm, which is positive on these cases.
The loss is

$$
e=\min\left(1,\frac{T A_T-\|G_0\|_*}{(T-1)\|G_0\|_*}\right).
$$

Repeating the origin gives 1. The ideal 0 requires every gradient after
the first to vanish. Invalid runs take loss 1. The weak reference uses
constant-step gradient descent and the strong reference uses M2, which selects
between a spectral gradient step and a polar step by their predicted gains.


# Is the rank penalty in the directional Taylor bound necessary?

Let $r=\min(m,n)$ and use exact arithmetic. Start at $W_0=0$. At each of
$T$ steps, including the first, query one exact gradient at any matrix
selected deterministically from the dimensions, horizon and previous replies.
There are no function values, Hessian products or curvature oracles. Return
a queried matrix attaining the smallest gradient nuclear norm. Give a
finite upper bound on the worst-case **all-query mean**

$$
A_T=\frac1T\sum_{t=0}^{T-1}\|\nabla f(W_t)\|_* .
$$

A guarantee on this mean also certifies the output. A bound only at the
best point does not control the mean. Account for every probe and explain
any spectral approximation used.

## One setting

Use the Frobenius inner product and a lower-bounded $C^2$ objective with
$f(0)-\inf f\le 1$. Its Hessian $H$ obeys
$\|H(X)-H(Y)\|_{F\to F}\le\|X-Y\|_F$.
For the compact SVD of the nonzero singular values of $G=\nabla f(W)$
write $D(W)=UV^\top$ and take $D=0$ at $G=0$. Assume the following
bound at **every** matrix, independent of the algorithm used.

$$
\langle D(W),H(W)[D(W)]\rangle\le 1.
$$

This controls the signed curvature along the current polar direction.
Also assume $\lambda_{\max}(H(X))\le 5$ at all $X$.
This gives an upper quadratic model for ordinary descent, with
no global gradient Lipschitz constant supplied. It does not give the
unit polar bound by itself since the polar direction can have squared
Frobenius norm $r$. You may
derive a more general bound if it specializes to this class.

Compare uniformly for $1\le r\le T$ as $T$ grows, taking the worst case
over all finite choices of the larger dimension. Keep logarithmic factors
and ignore universal constant factors. Strict improvement must be no
worse throughout and have vanishing ratio on the whole domain or at
least one of $r=\Theta(T^{1/2})$, $r=\Theta(T)$, uniformly on the
chosen range. An improvement only at bounded rank cannot
establish a strict advance. These ranges are witnesses only. Closure requires a
matching algorithm upper bound and problem lower bound up to universal
constants on the **whole** domain.

## Frozen comparison

| ID | Normalized class above | Bound on $A_T$ |
| --- | --- | --- |
| M1 | Simplified Muon, polar descent | $O(T^{-1/2}+\sqrt{r}\ T^{-2/3})$ |
| M2 | Guarded spectral gradient and polar descent, below | $O(T^{-1/2}+\sqrt{r}\ T^{-2/3})$ |
| L1 | Lower bound for every permitted algorithm | $\Omega(\min\{T^{-1/2},r^{3/14}T^{-4/7}\})$ |

**M1.** [Shen et al., Algorithm 2, Theorem 4.14 and Appendix B.3](https://arxiv.org/pdf/2505.23737v3)
use $W_{t+1}=W_t-\eta_t D(W_t)$. The linear gain is
$\eta_t\|G_t\|_*$, the signed quadratic term is at most $\eta_t^2/2$
and the remainder is at most $r^{3/2}\eta_t^3/6$.
Thus any schedule with $c\eta\le\eta_t\le C\eta$ for fixed positive
constants satisfies

$$
A_T\le\frac{1+TC^2\eta^2/2+Tr^{3/2}C^3\eta^3/6}{Tc\eta}.
$$

Take $\eta=\min(T^{-1/2},r^{-1/2}T^{-1/3})$. The final update can be
virtual. The paper's finite bound uses curvature on its own trajectory.
The pointwise condition here certifies it before the run. One cannot
compare different algorithms by just comparing their observed curvatures.

**M2.** This benchmark method compares two predicted linear gains.
Let $N=\|G\|_*$ and $h\in[c\eta,C\eta]$ use the scale from M1.
Use a [Barzilai–Borwein step](https://doi.org/10.1093/imanum/8.1.141)
$\alpha$, clipped to $[10^{-5},1/6]$. For fixed $\gamma>0$, take
$-\alpha G$ if $\alpha\|G\|_F^2\ge \gamma hN$ and otherwise take
$-hD$. The upper eigenvalue bound does not limit the most
negative eigenvalue.

The gradient step decreases $f$ by at least $\alpha\|G\|_F^2/2$
by integration along its segment. Thus either step decreases it by at least
$\min(\gamma/2,1)c\eta N-C^2\eta^2/2-r^{3/2}C^3\eta^3/6$.
Sum over every query including the virtual final step to get M1's rate.

**L1 is a reduction.** [Zhang et al., Thm 3.1](https://arxiv.org/pdf/2610.00245v2)
give a vector lower bound even with values and gradients. With gap one,
gradient Lipschitz constant $1/r$ and Hessian Lipschitz constant
$s=\min(1,\sqrt{T/r^3})$, the cost of norm accuracy $u$ is at least
$c_0r^{-1/2}s^{1/4}u^{-7/4}$ when
$u\le c_0/(r^2s)$ and $\sqrt{s}\,u^{-3/2}\ge C_0$. Set
$u=c_1 r^{-2/7}s^{1/7}T^{-4/7}$ with a sufficiently small constant.
The two conditions hold and the cost exceeds $T$.

For a hard $p$-dimensional vector objective $g$, use $r\times rp$
matrices partitioned into $r$ column blocks of width $p$. Let $AW$ be
the sum of row $i$ from block $i$ over all $i$, divided by $\sqrt r$.
Then $\|A\|_{F\to2}=1$ and $A^*v$ has orthogonal rows of norm
$\|v\|_2/\sqrt r$. For $f(W)=g(AW)$, the directional bound follows
from $\|H\|_{F\to F}\le1/r$ and $\|D\|_F^2\le r$. One vector call
simulates one matrix call. A mean below $\sqrt r\,u$ gives a vector
iterate of norm below $u$ by choosing the smallest gradient, proving L1.
This uses unrestricted width, not a lower bound for the square test data.

**Precedents and scope.** Count exact-polar updates with a learned or
fixed scalar schedule from the same gradient information as M1 when
only the schedule differs. An older M1 implementation uses the factor
$\rho^{t/(T-1)}\operatorname{clip}_{[.001,1]}(\|G_t\|_*/\|G_0\|_*)^{1/2}$
with $\rho=1/256$, times a bounded function of the initial norm and an
empirical base step. Euclidean gradient descent, momentum, Adam, and
the original momentum/Newton–Schulz Muon variants are also prior
algorithms. [Operator-norm smoothness results](https://arxiv.org/abs/2611.41906)
and [Euclidean best-point acceleration](https://arxiv.org/abs/2611.31917)
use different assumptions or targets. Supply the implication to this
setting before comparing rates.


**M2 experimental tuning.** Use $h$ with the multiplier
$0.15\sqrt{r}\operatorname{clip}_{[.05,5]}(\sqrt{N_0})\max(.001,N/N_0)$
clipped to $[10^{-5},100]$. Use ratio one for $N_0=0$. The base $\eta$
is one in empirical units. Set $\gamma=1/4$. Start the gradient step at
$a=4\sqrt{r/10}/\max(.05,N_0)$. With displacement $s$ and gradient
change $y$, take $\langle s,y\rangle/\|y\|^2$ when the numerator is
positive, otherwise multiply the previous step by 1.5. Clip subsequent
proposals to $[a/10,10a]$ and every step to $[10^{-5},10^4]$.
The normalized theoretical regime uses M1's base $\eta$ and the smaller
upper step cap given above. Changing the constants, learning-rate
schedule or BB clipping alone retains M2 identity.
