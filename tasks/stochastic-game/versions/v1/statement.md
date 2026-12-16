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

Strong reference (P1): Projected stochastic Halpern with decaying optimism and a single fresh reply per played point.


# Playing a game under noisy feedback

Every query is a move. Can you keep the strategies you actually play
close to equilibrium as you learn an unknown two-player game?

Minimize in $x$ and maximize in $y$, each in the Euclidean unit ball in
$\mathbb R^d$. Write $z=(x,y)$ and $F=(\nabla_x f,-\nabla_y f)$ for the
loss gradients of the two players. The game is smooth and convex-concave.
Its gap at a move is

$$
g(z)=\max_{u\in Z}\langle F(z),z-u\rangle
=\langle F(z),z\rangle+\|F_x(z)\|_2+\|F_y(z)\|_2 .
$$

Here $Z$ is the product of the balls. For affine-bilinear payoffs this
equals the usual primal-dual gap. In every game it vanishes at equilibrium.

Implement **solve(info, query)**. Read the integers **d** and **T** from
info. Make exactly $T$ calls. Each call takes a flat list of $2d$ finite
numbers, $x$ followed by $y$, and returns a fresh unbiased noisy estimate
of $F(z)$ in the same format. Each block norm may exceed one by at most
$10^{-10}$ and is projected back if necessary. Return the exact list used
for the final call. Use a fixed seed for any internal randomization.

The judge measures squared gaps at the played points using the hidden
mean field. The case loss is
$$
\min\left\{64,\ \frac{2}{T(T+1)}\sum_{t=0}^{T-1}(t+1)g(z_t)^2\right\}.
$$
Later moves weigh more. Every exploratory call counts.

Cases use $d\in\{24,50\}$ and $T\in\{128,320\}$. Hidden shifts and
rotations vary across dense bilinear, random singular spectrum,
first-difference chain and quartic games. The field is 1-Lipschitz on
$Z$ and the conditional mean squared noise norm is at most $0.58^2$.
You see no family label, true gradients, payoffs or gap estimates.
The horizon is public here. In theory the policy must also work without
knowing when play ends.


# How fast can actual play approach equilibrium?

An average recommendation may converge while players still cycle. Can
one improve the worst-case rate of the **squared gap of each move** using
only fresh feedback from that move?

## One open setting

Let $Z$ be any known nonempty compact convex set of Euclidean diameter
at most 3, in arbitrary finite dimension. Projection is free. The unknown
map $F:Z\to\mathbb R^n$ is monotone, 1-Lipschitz and bounded in norm by 3.
At each $t=0,1,\ldots$ a policy plays $z_t\in Z$ and receives one vector
$v_t$ with
$$
\mathbb E_t v_t=F(z_t),\qquad
\mathbb E_t\|v_t-F(z_t)\|^2\le 1,
$$
conditional on all past observations and the current move. There are no
side observations. Repeated moves each take a round. A sample cannot be
reevaluated at another point. Arbitrary memory, computation and private
randomness are allowed. Use one policy for all horizons, with no horizon
input.

Prove a finite, vanishing upper bound valid at **every deterministic round** on
$$
R_A(t)=\sup_{Z,F,\mathrm{oracle}}
\mathbb E\left[\left(\max_{u\in Z}\langle F(z_t),z_t-u\rangle\right)^2\right].
$$
The supremum includes dimension and all admissible conditional noise
laws. An auxiliary output counts only if actually played. A guarantee for
some selected rounds leaves the remaining rounds to be bounded.

The experiment aggregates this same squared gap over the trajectory. For
any game covered by the theorem, linearity of expectation bounds the mean
case loss by $2\sum_{t<T}(t+1)R_A(t)/(T(T+1))$. Thus a per-round rate
$O((t+1)^{-p})$ for $0<p<2$ gives $O(T^{-p})$ in the experiment's
aggregation, including P1 with $p=1/2$. The reverse implication can fail.

## Comparison

| ID | Uniform rate | Method |
| --- | --- | --- |
| P1 | $O((t+1)^{-1/2})$ | Projected stochastic Halpern, including the extension below |

Compare full-domain rates up to universal factors as $t\to\infty$,
retaining logarithms. Strict improvement requires a vanishing ratio.
A new algorithm with a valid slower guarantee still earns credit.
Closure requires matching upper and problem lower rates up to a constant.
For a lower rate $r$, every admissible policy must incur
$R_A(t)\ge c\,r(t)$ for arbitrarily large $t$, with universal $c>0$.

**Known lower bound.** $\Omega(1/(t+1))$. On $[-1,1]$ take a constant
field with unknown sign and magnitude $\delta=1/(4\sqrt{t+1})$ and add
independent standard Gaussian noise. The first $t$ replies have KL
divergence $2t\delta^2\le1/8$ between the two signs. Their total variation
distance is at most $1/4$ by Pinsker. Thus even a randomized sign guess
errs with probability at least $3/8$ under a uniform sign. Guess the
opposite sign of the move, breaking ties arbitrarily. An error implies
gap at least $\delta$.

## Algorithm precedents

[Kim and Alacaoglu, Alg. 1 and Thm. 2.1](https://arxiv.org/pdf/2609.15257)
give an anytime root-mean-square gradient mapping bound of order
$t^{-1/4}$. Compactness and projection convert it to P1. Their variance
reduction approach evaluates a shared sample twice, outside this oracle.
[Ito et al.](https://proceedings.mlr.press/v306/ito26a.html) analyze
regularized gradient and optimistic gradient play, with a squared-gap
rate of $O(t^{-2/5})$ at unit noise. [Independent-sample extragradient](https://arxiv.org/pdf/2608.06182)
projects a predictor and then corrects from the same base with fresh
feedback at the predictor. Its averaged certificate alone does not
control every play. Other precedents include simultaneous projected
gradient play and projected optimistic play with $2v_t-v_{t-1}$.
Changing step constants or implementing these methods in different
coordinates does not constitute a new algorithm.

**P1 implementation.** Start at any deterministic $z_0\in Z$, set
$v_{-1}=v_0$ on the first move, $s=t+b$, $\beta_t=a/s$,
$\eta_t=c/s^{3/4}$. For fixed numerical constants $b\ge a\ge1/2$,
$c>0,h\ge0$ use
$$
z_{t+1}=\Pi_Z\big[(1-\beta_t)z_t+\beta_t z_0-
\eta_t\big(v_t+h(v_t-v_{t-1})/\sqrt{s}\big)\big].
$$
The paper's normalized rule uses $b=a\ge2,c=1,h=0$.
The following extension to decaying optimism and other fixed constants
is supplied as part of this benchmark's prior work.

**Rate check.** Write $w_t$ for the deterministic trajectory with the
same anchor, exact field and $h=0$. Put
$\Delta_t=\|w_t-w_{t-1}\|$ and $r=\eta_t/\eta_{t-1}$ for $t\ge1$.
In the projection defining $w_t$, rescale the normal displacement from
$w_t$ by $r>0$. Comparing this equivalent projection with the next one
by nonexpansiveness, monotonicity and Lipschitzness gives
$$
\Delta_{t+1}\le
\sqrt{r^2(1-\beta_{t-1})^2+\eta_t^2}\,\Delta_t+
3|\beta_t-r\beta_{t-1}|.
$$
The multiplier is $1-(a+3/4)/s+O(s^{-3/2})$ and the remainder
$O(s^{-2})$. Thus $\Delta_{t+1}=O(1/s)$ by induction.
Projection optimality then gives
$g(w_t)\le 3(\Delta_{t+1}+3\beta_t)/\eta_t+3\Delta_{t+1}=O(s^{-1/4})$.

For $e_t^2=\mathbb E\|z_t-w_t\|^2$, separate the optimistic correction
by the triangle inequality in $L^2$. Conditional centering of the current
noise, nonexpansiveness and $\mathbb E\|v_i\|^2\le10$ give
$$
e_{t+1}\le\sqrt{[(1-\beta_t)^2+\eta_t^2]e_t^2+\eta_t^2}
            +2\sqrt{10}\,h\eta_t/\sqrt{s}.
$$
Substituting $e_t\le K s^{-1/4}$ gives a bound
$K s^{-1/4}[1+(-a+c^2/(2K^2)+2\sqrt{10}hc/K)/s+O(s^{-3/2})]$.
For large fixed $K$ the coefficient is below $-1/4$. The expansion is
uniform for $K\ge1$, so enlarge $K$ to cover the finite prefix by
diameter. This proves the induction. Finally $g$ is 6-Lipschitz by
the diameter and field bounds. Taking the squared $L^2$ bound proves P1.
