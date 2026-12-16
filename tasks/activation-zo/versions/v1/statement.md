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

Strong reference (P1): Coordinate finite-difference descent with a safeguarded L-BFGS trial and Armijo search.


# Stationarity from forward passes

A model is frozen except for a fixed orthonormal basis of trainable directions.
You can evaluate the loss in those coordinates, one scalar per call. How small
can you make the squared norm of its gradient with a fixed number of calls?

Write `solve(info, query)` in `submission/solve.py`. Use a **deterministic**
method. The start is the zero vector. The dictionary gives the dimension
`k` and budget `T`. Each `query(x)` takes a Python list of `k` numbers and
returns one float. The return value of `solve` is a point in the same
format, possibly unqueried. Every coordinate sent or returned must be
finite and in $[-10^4,10^4]$. Every call counts, including repeats. The
evaluator uses floating point without added noise. Do not print to stdout.

The hidden loss is a rotated and rescaled classical test objective.
Families cover the MINPACK discrete boundary value, Broyden tridiagonal
and trigonometric residual sums of squares, rotated Rosenbrock, and a smooth
nonconvex zero-chain. Cases have $k\in\{16,32\}$ and $T/k\in\{10,22\}$.
The solver sees neither the transformation nor a family label. Set all
algorithm parameters from the available information. The oracle gives no
smoothness certificate.

For returned point $x$, we compute the true gradient analytically and record

$$
r=\frac{\|\nabla\phi(x)\|^2}{\|\nabla\phi(0)\|^2},\qquad
e=\min\left\{1,\frac{\log(1+10^8r)}{\log(1+10^9)}\right\}.
$$

The denominator of $r$ is positive on every instance. Zero is ideal. Invalid
answers take loss 1. We average losses within family and then over families
equally. The logarithm keeps changes over several orders of magnitude visible.
The weak reference uses coordinate differences with steepest descent. The
strong reference uses guarded finite-difference L-BFGS (P1 in the theory brief).

Give a theorem about this same method. The theoretical oracle uses real
arithmetic on the whole space. Some finite test functions only have a local
smoothness bound. Explain the differences in tuning and numerical arithmetic.


# Can deterministic value queries exploit a moving curvature subspace?

The loss is $\phi(x)=F(\theta_0+Ux)$, where $U^\top U=I_k$ is fixed.
Only $\phi$ is accessible. A query at any real vector costs one and returns
the exact value. The output may be unqueried. No derivatives, projections,
randomness or dataset access. We care about stationarity in the $k$ trainable
coordinates. The ambient space adds no restriction since any $\phi$ can be
lifted by orthogonal projection.

## Two questions

Fix $L,\Delta>0$. The gradient of $\phi$ is globally $L$-Lipschitz and
$\phi(0)-\inf\phi\le\Delta$. Write $A=\{x:\phi(x)<\phi(0)\}$.
Here $1\le E\le k$ is a known upper bound on effective positive curvature.

* **P, pointwise.** Almost everywhere in $A$, the sum of positive
  eigenvalues of $\nabla^2\phi(x)$ is at most $LE$. Can the query
  dependence improve even as the eigenspaces change?
* **B, common envelope.** On $A$ one unknown matrix
  $0\preceq H\preceq LI$, $\mathrm{tr}(H)\le LE$ dominates the Hessian
  almost everywhere. Can one remove the remaining logarithmic gap?

B implies P. Choose either or both. Assume $k,L,\Delta,E$ and the budget
$T=kb$ are supplied for theoretical tuning, for integer $b\ge E$.
Give a finite bound on the worst-case **squared gradient norm of your
returned point**. Compare its order divided by $L\Delta$ as $b\to\infty$,
uniformly for $1\le E\le b$ and $k\ge b^3$. This high-dimensional
window lies inside the known lower-bound regime and keeps both questions
on the same domain. Finite small budgets can use the trivial $2L\Delta$
bound at zero. State all tuning inputs, estimation bias, query costs and
output selection. A bound on an unobservable best gradient needs a way to
return a certified point.

## Frozen comparison

Keep logarithmic factors. Ignore universal constant multipliers. A
strict rate improvement must be no worse throughout the domain, with a
vanishing ratio at least on one of the predeclared ranges (whole domain,
$E=1$, or $E=\Theta(b)$, uniformly in the remaining variables). A
theorem restricted to only one range does not cover the domain. Either
whole setting can be closed by the first upper and problem lower bounds
matching within a universal constant.

| ID | Class | Normalized upper guarantee | Algorithm |
| --- | --- | --- | --- |
| P1 | P | $O(1/b)$ | Coordinate finite-difference descent, including the safeguarded implementation below |
| B1 | B | $O(E/b^2)$ | Restarted deterministic subspace search |

For **both** classes the known normalized lower guarantee is
$\Omega(E/(b^2\log(e+b)))$. The lower bound is for algorithms, not
a requirement that any particular function exhibit it.

**Source and conversion.** [Peng, Tang and Jia (2026), Thm 3.2, App. B
and §7](https://arxiv.org/pdf/2610.27550) give deterministic query bounds
for B to reach norm $\epsilon$, with $h=L\Delta/\epsilon^2$ and $Eh\le k$.
B1 repeatedly estimates the gradient within a learned span, pays for a
full estimate on exhaustion and restarts after a bounded number of
expansions. Its cost is $O(k\min(h,\sqrt{Eh}))$. Taking
$h=c b^2/E$ with sufficiently small constant $c$ gives B1. For the
lower bound take $h=C b^2\log(e+b)/E$. For sufficiently large constant
$C$ and then sufficiently large $b$, $Eh\le k$, while the lower bound
$c_0 k\min(h,\sqrt{Eh/\log(e+h)})$ exceeds $kb$. The hard instances
also belong to P. The paper's local pointwise class is broader than P.
The upper bound here uses the stated global smoothness. The paper's
logarithmic gap and deterministic pointwise question motivate this task.

**P1 and the experimental reference.** At each iterate estimate the
gradient $g$ by coordinate forward differences of radius $u$. The error
is at most $a=L u\sqrt{k}/2$. Optionally try at most eight steps,
accepting only if the decrease is at least $\|g\|^2/(4L)$.
Otherwise take $-g/L$. Smoothness and Cauchy–Schwarz give decrease at
least $\|g\|^2/(4L)-a^2/L$ in either branch. Cache accepted values and
reserve the next gradient's budget. Each completed update uses at most
$k+9$ new calls after the initial estimate. With $m=\Omega(b)$ updates
and the smallest observed estimate norm, the returned squared norm is at
most $8L\Delta/m+10a^2$ by summation. An exactly zero estimate can stop
early. Take $u^2\le\Delta/(kLb)$. The strong implementation proposes
standard [finite-difference L-BFGS](https://arxiv.org/pdf/1803.10173)
steps with Armijo backtracking, curvature filtering and the stated guard.
Its finite-test settings are memory 32, initial scale 0.1, $u=10^{-7}$,
and a tuning value $10^6$ for $L$. This value is not a theorem about
the test functions.

**Algorithm precedents.** Include forward/central coordinate differences,
gradient descent with line search, BFGS and its limited-memory form, P1
with its specified safeguards, and B1 with its known- and unknown-trace
schedules. Swapping a step constant, radius, memory length or algebraic
implementation retains identity. [ZO-Act, Thm 2](https://arxiv.org/pdf/2607.01125v1)
uses Gaussian directions on the supplied basis. Its expected guarantee,
[the randomized trace bound](https://arxiv.org/pdf/2612.06907), and
randomized two- or three-point schemes in Peng et al. do not certify
deterministic success. A fixed random seed alone does not convert these
guarantees.

In the finite interface only, P1 skips trial steps outside the box with
two forward radii of slack and clips any fallback to that interior box.
The whole-space model imposes no box.
