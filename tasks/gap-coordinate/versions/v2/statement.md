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

Strong reference (G1): Accelerated projected coordinate method (Lobanov, Algorithm 3) with a calibrated practical weight schedule.


# One partial derivative at a time

Minimize a hidden convex function from zero. Its curvature can grow with
the objective gap. How small a gap can you obtain on a fixed budget?

Write `solve(info, query)` in `submission/solve.py`. The dictionary gives

* dimension `d`, query budget `T` and a distance bound `R` to a minimizer,
* an upper bound `Delta` on the initial gap, and two arrays `H0`, `H1`
  satisfying the local coordinate inequality in THEORY_PROBLEM.md.

Call `query([i, x])` to get one floating-point partial derivative at
`x` in coordinate `i`, indexed from 0. Each call counts. Return a point,
possibly unqueried. All points are lists of `d` finite numbers in
$[-10^4,10^4]$. No noise is added. Use fixed seeds for reproducibility.
The experimental interface accepts arbitrary query points in the box.

The tests use $d\in\{64,96\}$ and $T/d\in\{8,18\}$. They cover mixed
capped hyperbolic cosines, a densely rotated chain, correlated Poisson regression
and a rotated quadratic with condition number $10^6$. No family, design
matrix or minimizer is supplied. The curvature bounds include independent positive slack. The exact generator is in `tools/generate.py`.

At the given budget we measure the gap $F(x)=f(x)-\min f$ of the returned
point. Each case has $F(0)>0$. We normalize and score on a logarithmic scale,

$$
r=F(x)/F(0),\qquad e=\min\{1,\log(1+10^5 r)/\log(1+10^6)\}.
$$

Zero is ideal. Invalid answers take loss 1. The weak reference is uniform
coordinate descent on the initial local quadratic bound. The strong
reference is the accelerated projected coordinate method G1.
Give a theorem for your method in the model below. Explain how to set
its parameters and any differences between its experimental and
theoretical runs.


# Can accelerated coordinate sampling save a logarithm at high accuracy?

The curvature of a convex objective may grow with the remaining gap.
For small target gaps, is a full logarithmic factor in the number of
partial derivatives necessary? Design a method and prove its guarantee.
You may also improve the problem lower bound.

## One setting

Write $F=f-\min f$ for differentiable convex $f$ on $\mathbb R^d$.
Some minimizer has norm at most 1 and $F(0)\le4$. Given coordinate
bounds $0<H_{0,i}\le4$ and $0\le H_{1,i}\le\kappa$, assume
$$
f(x+ue_i)\le f(x)+u\partial_i f(x)
              +(H_{0,i}+H_{1,i}F(x))u^2,
\qquad |u|\le\frac1{(2\sqrt3+\sqrt6)\sqrt{H_{1,i}}}
$$
for every $x$ and coordinate $i$. Zero growth means infinite radius.
The known parameters satisfy $\kappa\ge 2$,
$\lceil\kappa^{2/3}\rceil\le m\le d\le m\kappa^{1/4}$ and
$\sum_i\sqrt{H_{1,i}}\le m\sqrt\kappa$. Bounds need not be tight.

Pay one call per exact partial derivative. There is no other access
to $f$. Use real arithmetic. Starting at zero, query points and the
output may have nonzero entries only at indices where a nonzero
derivative has already been observed. One can query any index at such
a point. This is the coordinate span convention. Charge all setup calls.

Give a finite guarantee on $\mathbb E F(x_{\rm out})$ at a given
budget $T$ for your algorithm. The expectation is over its internal
randomness. The call cap must hold on every run. At small budgets you
may return zero with bound 4. We compare **calls sufficient to achieve**
$\mathbb E F(x_{\rm out})\le\varepsilon=\kappa^{-1/2}$.
A lower-bound submission also needs a valid upper guarantee for its
own algorithm.

## Frozen comparison

| ID | Sufficient calls | Method |
| --- | --- | --- |
| G1 | $O(m\sqrt\kappa\log\kappa)$ | Nonuniform accelerated projected coordinate method (APCM) |

The known problem lower bound is $\Omega(m\sqrt{\kappa\log\kappa})$.
Compare up to universal factors as $\kappa\to\infty$, uniformly over
all allowed $d,m$. Keep all logarithms. A strict improvement requires a
vanishing ratio throughout this domain (reverse for a lower bound).
Closure requires matching upper and problem lower bounds up to universal
constants over this domain. The restriction on $d/m$ keeps the ordinary
smooth term from masking the growth term.

**Upper bound.** [Lobanov v3, Assumption 8, Algorithm 3 and Theorem 9](https://arxiv.org/pdf/2608.04884v3#page=10)
uses a mixture of the two normalized square-root profiles, dropping the
second if zero. Each partial at a coupling point drives a projected
auxiliary step and a corrected primal update. At radius 1 and initial
bound 4 the cost is
$O(d/\sqrt\varepsilon+(1+m\sqrt\kappa)(1+\log(4/\varepsilon)))$,
which gives G1. Computing a full gradient costs $d$ calls.

The [lower-bound note](FRONTIER_NOTE.md) adapts Appendix F.4 of the same paper
to this accuracy and accounts for the cost of finding hidden coordinates.
Use it as a benchmark result. A bound for uniform sampling alone would
not suffice for the permitted adaptive algorithms.

## Prior algorithms

Include ordinary cyclic and randomized coordinate descent, classical
square-root accelerated sampling, uniform and nonuniform APCM with
their theoretical and practical schedules, and segment-search variants.
Changing scalar parameters, derivative-memory initialization or data
layout retains identity. Segment minimization and function values are
unavailable. The experimental G1 implementation uses the APCM recurrence
with a tuned schedule based on Appendix E.5. Its practical coefficients
do not carry the certificate of Theorem 9.

In the experimental G1 schedule, use the supplied certificates and
the mixture probabilities above. Initialize derivative memory to zero.
The multiplier on the ceiling is one and the cap on the inverse
derivative scale is 128. No preliminary probes are used in this variant.
