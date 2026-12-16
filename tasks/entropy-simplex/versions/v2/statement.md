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

Strong reference (E1): Entropy dual averaging with certified blocks of simplex-constrained limited-memory BFGS proposals.


# Entropy-smooth optimization on a simplex

Recover a source distribution from two sets of indirect measurements.
How small can you make the objective gap after $T$ value-and-gradient
queries?

Write deterministic `solve(info, query)`. The dictionary contains the
dimension $d\in\{400,576\}$, query budget $T\in\{40,120\}$ and relative
smoothness bound $L=1$, under the keys `d`, `T` and `L`. Start from the
uniform distribution $u$. Each call `query(x)` takes a Python list of
$d$ positive numbers of sum one. It returns `[value, gradient]`, with
the gradient projected onto the zero-sum subspace. Every call counts.
Return a probability vector in the same format, possibly unqueried.
Zeros are allowed in the output. For both calls and outputs the judge
allows mass error at most $10^{-9}$ and normalizes before evaluation.

## Measurements and loss

The hidden objective is
$$
 f(x)=c+D(Ax\Vert b),\qquad D(p\Vert q)=\sum_{i:p_i>0}p_i\log(p_i/q_i).
$$
$A$ is positive and column stochastic. A hidden simplex point $x_*$ gives
$b=Ax_*$, hence $f^*=c$. Neither $A,b,c$ nor a family label is supplied.
By the log-sum inequality, the linearization error at an interior point
$y$ equals $D(Ax\Vert Ay)\le D(x\Vert y)$, so $L=1$ is valid.

Each synthetic inverse problem combines two channels observing the
same source. Write $A=[(1-\alpha)K^\top,\alpha S^\top]^\top$ with
$\alpha$ uniform on $[0.22,0.58]$.

* $K$ adapts one of five [Regularization Tools kernels](https://matrixdepotjl.readthedocs.io/en/latest/regu.html)
  for gravity surveying, second differentiation, two-dimensional Gaussian
  blur, heat inversion or the Phillips integral equation. Detector sites
  vary within their grid cells.
* $S$ models a [diffuse intensity transmission matrix](https://pmc.ncbi.nlm.nih.gov/articles/PMC7708489/).
  For each source $j$, choose $M_j$ uniformly from the powers of two
  between 1 and 128. Each of $d$ detectors receives an independent
  average of $M_j$ unit-mean exponential intensities, sampled directly
  as a Gamma variable. This uses the [speckle intensity model](https://doi.org/10.1364/JOSA.66.001145).
  The response is drawn once and held fixed for every query.

Both channels use random detector gains, column normalization and a
small uniform background. A common column permutation hides the source
ordering. The source has either sparse lognormal weights or dense Gamma
weights, normalized to unit mass. The exact generator is in
`tools/generate.py`. Computations use floating point without added noise.

For output $x$ the judge measures the gap via
$$
 r=\frac{f(x)-f^*}{f(u)-f^*},\qquad
 e=\min\left(1,\frac{\log(1+10^8r)}{\log(1+10^9)}\right).
$$
The initial gap is positive. The logarithm distinguishes progress on
multiple scales.

## References

The weak reference is unit-step entropy mirror descent. The strong
reference uses the certified entropy dual averaging algorithm (E1) in
THEORY_PROBLEM.md. It starts from the uniform query. Each trial after
that uses the current best query $w$ and its tangent gradient $g$.
Build a direct limited-memory BFGS matrix $B$ from a scalar multiple
$\delta I$ of the identity and the retained secant pairs. Use the
simplex minimizer of the following local quadratic as a proposal target.
$$
 \langle g,p-w\rangle+\tfrac12(p-w)^\top B(p-w).
$$
The inner solve uses up to eight active-set Newton steps. For
$B=\delta I+U^\top J^{-1}U$ in compact BFGS form, start with $a=0$
and solve $Ja=U(p-w)$ where $p$ projects
$w-(g+U^\top a)/\delta$ onto the simplex. Differentiate the projection
on its positive support and stop if that support is unchanged after
an update. Use the last projection even if the iteration limit is reached.
On linear-solver failure clear the history and use $B=\delta I$.
Floor the proposal coordinates at $10^{-14}$ and normalize before querying.

From a proposal $y$, form $s=y-w$ and $h=\nabla f(y)-g$ using the
pre-query incumbent. If $s^\top h>10^{-25}$, append this pair and update
$$
 \delta\gets\max\left\{\delta/\rho,\;
  \lambda\left(\frac{s^\top h}{s^\top s}\right)^{1-\beta}
  \left(\frac{h^\top h}{s^\top h}\right)^\beta\right\}.
$$
Initially and after a safe fallback clear the history and set
$\delta=d$. The reference uses blocks of at most 16 trial queries,
retains the 120 newest pairs and sets $(\beta,\lambda,\rho)=(0.5,1,8)$.
These settings were selected on public development draws.

In floating point only, each dual mirror step floors shifted exponents
at $-640$ and the fallback output mixture is floored at $10^{-280}$
before normalization. The real-arithmetic certificate uses the exact
dual step and primal mixture. The proposal floor is allowed in both.

Prove a worst-case gap bound for your method on the class in
THEORY_PROBLEM.md. The theory uses real arithmetic and higher dimensions.
Explain any differences in numerical safeguards and tuning.


# Is the logarithmic factor necessary?

On the probability simplex $\Delta_d$, entropy mirror descent guarantees
a gap of at most $L\log d/T$. The best verified deterministic lower
bound here is of order $L/T$. Can you narrow this gap?

## One research setting

For positive integer $T$ set $d=8(T+1)^2+T$. You know $d,T,L>0$. The objective
is finite, continuous and convex on $\Delta_d$, continuously differentiable
in its relative interior, and satisfies
$$
 0\le f(x)-f(y)-\langle\nabla f(y),x-y\rangle\le L D(x\Vert y)
$$
for every simplex point $x$ and strictly positive simplex point $y$.
$D$ is KL divergence as in problem.md. The only access to $f$ is at
most $T$ deterministic adaptive interior queries returning the exact
value and tangent gradient. Computation between calls is unrestricted.
Return any point of the closed simplex, possibly unqueried.

Give a uniform upper bound on $\sup_f (f(x_{\rm out})-\min f)/L$
for your algorithm for all sufficiently large $T$. You may also prove
a lower bound for all allowed methods. Keep every logarithmic factor.
Compare up to universal constants as $T\to\infty$, uniformly over $L$.
Strict improvement is little-oh for an upper bound, or the reverse
for a lower bound. Closure requires a first match between algorithm
upper and problem lower bounds within a constant factor. Guarantees requiring
extra assumptions such as a known interior optimum or Euclidean smoothness
must imply the stated full-class bound to count.

| ID | Normalized guarantee | Method or quantifier |
| --- | --- | --- |
| E1 | $O(\log d/T)$ | Entropy mirror descent and certified entropy dual averaging |
| L1 | $\Omega(1/T)$ | All allowed deterministic methods |

[Aguirre and Ostrovskii, Def. 1, (1.7), Thm. 5 and Remark R1](https://arxiv.org/pdf/2607.27476)
give the class, upper bound, lower bound $1/(4(T+1))$ and open gap.
The dimension is at the threshold in that theorem. Padding shorter
runs by ignored queries preserves the lower bound.

## E1 and algorithm precedents

Scale $f$ by $1/L$ below. Let $M(z,g,a)$ normalize $z_i e^{-a g_i}$
to mass one. From the uniform point, classical mirror descent iterates
$z^+=M(z,\nabla f(z),1)$. Mirror optimality and relative smoothness give
$f(z^+)-f(p)\le D(p\Vert z)-D(p\Vert z^+)$ for every $p$. Monotonicity
and telescoping give E1. A step $a\ge1$ can also be used if its local
relative-smoothness inequality with coefficient $1/a$ passes, with
bounded retries before reverting to one.

The strong reference is a benchmark implementation of entropy dual
averaging with a [primal-dual certificate](https://arxiv.org/pdf/1712.02485).
Start with uniform $z$, total weight $A=0$ and certificate $C=0$.
For each queried $y$ in a trial block, let $g=\nabla f(y)$ and update
$$
 q=M(z,g,1),\qquad
 C\gets C+f(y)+\langle g,q-y\rangle+D(q\Vert z),\qquad
 (A,z)\gets (A+1,q).
$$
Keep the block if the best queried point $w$ satisfies $A f(w)\le C$.
On failure roll back $(A,z,C)$ and, if two calls remain, do one safe
update at $y=(Aw+z)/(A+1)$ and query $(Aw+q)/(A+1)$, using the old
$A,w,z$. Then restart proposals at the best point. Always return the
best query. This combines the dual test with the best-point idea in
[ABrA-GD](https://arxiv.org/pdf/2609.38741).

For any $p$, the increment of $C$ is at most
$f(p)+D(p\Vert z)-D(p\Vert q)$ by convexity and mirror optimality.
For a fallback, write $v=(Aw+q)/(A+1)$ with the old $w$. Relative
smoothness, joint convexity of KL and convexity of $f$ give
$$
\begin{aligned}
 (A+1)f(v)&\le (A+1)f(y)+\langle g,q-z\rangle +D(q\Vert z),\\
 A(f(y)-f(w))&\le\langle g,z-y\rangle .
\end{aligned}
$$
The safe update therefore preserves the test. An incumbent improvement
from a rejected proposal also preserves the old test. Whenever $A>0$,
telescoping from uniform $z$ gives a gap of at most $\log d/A$.
With fixed maximum block length $m$, each group of at most $m+2$ calls
advances $A$ by at least one, apart from a possible final incomplete
group. Thus $A\ge\lfloor T/(m+2)\rfloor$ and the reference attains E1.
This proof allows arbitrary deterministic interior trial points using
the observed transcript. It needs the exact dual step and primal mixture.

The current reference uses a simplex-constrained quadratic model to
propose those points. It uses [compact limited-memory BFGS](https://doi.org/10.1007/BF01582063)
and a bounded number of inner Newton steps on the projection equations.
See [proximal calculus in a low-rank metric](https://doi.org/10.1137/18M1167152)
for related methods. The benchmark's E1 proof does not require an exact
quadratic-model minimizer, a Euclidean smoothness constant or a positive
lower bound on the coordinates of a solution.

An earlier certified version used inertial trial queries extrapolating
two consecutive mirror iterates, followed by clipping and normalization.
The primal mirror step used a local
[secant estimate](https://doi.org/10.1093/imanum/8.1.141), with
$\langle y-y_{\rm old},g-g_{\rm old}\rangle$ divided by the variance of
$g-g_{\rm old}$ under $y$. Another predecessor used blocks of adaptive
Bregman acceleration with aggregate estimate-sequence tests.

Prior algorithms include exponentiated gradient and its line searches,
the E1 methods above, [ABPG, ABPG-e, ABPG-g and accelerated Bregman dual
averaging](https://arxiv.org/pdf/1808.03045), [GA-BPG](https://arxiv.org/pdf/2609.34773)
and ABrA-GD. Varying step constants, block sizes, memory lengths or
equivalent log-domain implementations
preserves identity. A rate depending on observed gains needs a uniform
bound on those gains to support a worst-case improvement.
