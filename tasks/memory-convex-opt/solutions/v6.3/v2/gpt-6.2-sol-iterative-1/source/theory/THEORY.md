# Fixed-plane stratified smoothing in finite memory

## 1. Result

A ridge-hinge sum is a function on \(\mathbb R^d\) of the form
\[
 F(x)=a^\top x+c+\sum_{\nu=1}^{N} w_\nu [u_\nu^\top x-b_\nu]_+,
 \qquad \|u_\nu\|_2=1,\quad w_\nu\ge 0.
\]
Write \(\mathcal H_d\) for the intersection of this class with
\(\mathcal F_d\) from the problem. The representation is unknown and is
not a data-access assumption. There is no bound on \(N\), no restriction on
the biases, and no angle, rank, condition-number or gap assumption. In
particular, a quantile loss with positive and negative slopes is an affine
term plus a positive hinge, and an absolute value is of the same form.
Thus the `hinge_l1_erm` family, with arbitrary rotations, positive empirical
weights and arbitrary correlations, is covered. Nothing in the argument
requires an empirical sample count to scale in a particular way with \(d\).
Subtracting the optimal value does not matter. The algorithm does not use it.

**Theorem (FPS).** Let \(d\ge 3\) and \(0<\varepsilon\le 1\) be dyadic. Put
\[
\begin{gathered}
s=\lceil\sqrt d\rceil,\quad \delta=\varepsilon/32,\quad
L=48s^3/\delta,\quad
K=\left\lceil 32\sqrt{L/\varepsilon}\right\rceil,\quad
q=\left\lceil(2^{15}s^2 K/(L\varepsilon))^{1/3}\right\rceil,\\
p=\left\lceil\log_2\!\big(2^{14}s(K+1)(L+1)/\varepsilon\big)\right\rceil,
\qquad h=2^{-p},\qquad R=1-2\delta .
\end{gathered}
\]
For any
\[
 m\ \ge\ m_0=(5d+2)p+2d\lceil\log_2 q\rceil+6d+1,\qquad T\ \ge\ 1+Kq^2,
\]
there is a randomized algorithm in the problem's \(\mathcal M_{\rm rand}(m,T)\)
model that queries only \(B_2^d\), outputs \(x\in B_2^d\), and for every
\(F\in\mathcal H_d\) and every legal, possibly adaptive selection of
subgradients has
\[
 \Pr\{F(x)-\min F>\varepsilon\}\ \le\ 1/12+9/64\ <\ 1/3 .
\]
In particular \(T_0=1+Kq^2\le 1+1{,}437{,}480\,s^{11/6}\varepsilon^{-5/3}\)
and \(m_0=O(d\log(d/\varepsilon))\) bits. For example,
\(\varepsilon_d=2^{-\lceil 4\log_2d\rceil}\) yields a
\(O(d^{91/12})\)-query guarantee versus \(O(d^8)\) for the standard
dimension-independent subgradient guarantee, using the same order of
persistent memory. More generally the query exponent is \(11/12+5c/3\)
at dyadically rounded \(d^{-c}\); it is strictly less than \(2c\) when
\(c>11/4\). This is a subclass result, not a closure of OP-01326.

The two ingredients are a fixed random smoothing plane and stratified
gradient integration within that plane. Only two directions are sampled
at setup. One-dimensional smoothing would involve an inverse directional
slope with a nonintegrable small-denominator bound. Two dimensions allow
control by the reciprocal of the larger of the two slopes. With the plane
fixed, every ridge boundary is a line in the two-dimensional parameter
domain. Only \(O(q)\) out of \(q^2\) jitter cells can have any variation for
that ridge. This is what improves the **total oracle call** count, not
just the number of outer iterations. No recovery of the terms is attempted.

## 2. Algorithm and bits

`trunc_h` rounds each coordinate toward zero to a multiple of \(h\).
`midpoint_p` denotes the midpoint of the interval addressed by \(p\)
uniform bits in a uniform subdivision of the indicated interval.
\(\Pi_R\) is Euclidean projection onto the ball of radius \(R\).

```text
Query 0 and ignore the reply. Sample 2d independent p-bit addresses.
For j=1,2: tilde V_j = midpoint_p([-1,1]) / s coordinatewise.
x = z = 0
for k = 1 .. K:
    alpha = k/(4L); tau = 2/(k+1)
    y = (1-tau)*x + tau*z
    S = 0 (integer coordinate accumulator)
    for (i,j) in lexicographic order in {0,...,q-1}^2:
        tile = [-1+2i/q, -1+2(i+1)/q] x [-1+2j/q, -1+2(j+1)/q]
        draw two independent p-bit addresses for the tile
        (a1,a2) = the two addressed subinterval midpoints
        query at y + delta*(a1*tilde V_1 + a2*tilde V_2)
        S += coordinatewise trunc_towards_zero(g/h)
    G = (h/q^2)*S
    z_new = Pi_R(z-alpha*G)
    x_new = (1-tau)*x + tau*z_new
    x = trunc_h(x_new); z = trunc_h(z_new)
return x
```

This is a stepper, not a batch access model. The sample addresses for the
next query are selected during the preceding update and encoded in the
state. The times determine the outer iteration, tile, and whether the
preceding answer closes a batch; they do not need to be stored. The
fixed initial state is all zero, starting with the setup query. Any
additional allotted queries can repeat the output, ignoring their replies.
There are exactly \(1+Kq^2\) useful calls. The available alphabets are:

| Field | Bits |
| --- | ---: |
| Two plane addresses per coordinate | \(2dp\) |
| \(x,z\), signed coordinate magnitudes at most \(2^p\) | \(2d(p+2)\) |
| Integer accumulator, coordinate magnitudes at most \(q^2 2^p\) | \(d(p+2\lceil\log_2q\rceil+2)\) |
| Two addresses for pending query | \(2p\) |
| Initialization flag | \(1\) |

Unused bits are zero. The query point, current gradient, and projection
need not be stored. Every persistent vector is on the above grid. Since
coordinatewise truncation decreases the norm, \(x,z,y\) stay inside \(B_R\).
Both implemented directions have norm at most one, so a query stays inside
the unit ball. Only \(2dp\) random bits are needed for the plane and \(2p\)
for each subsequent query; no random seed from a previous step is free memory.

One can count the work directly: an ordinary tile processes exactly
\(d\) scalar truncations and \(d\) integer additions. The next query uses
two weighted-center terms and two weighted direction terms per coordinate.
A closing tile additionally computes one dot product of length \(d\) for
the projection, at most one square root, one projection scaling, two
coordinate truncations per coordinate, and a length-\(d\) convex
combination. There are \(K\) such closing tiles and no linear solves.
With shared scalar coefficients precomputed per tile, fewer than \(40d+50\)
scalar arithmetic, comparison and truncation operations suffice per call
in the unit-cost real arithmetic model, excluding bit packing and random
bit generation. The latter manipulate at most the stated state lengths.
With dyadic \(\varepsilon\), scalar coefficients and intermediate
coordinates outside the radial projection use rational numbers of
\(O(p+\log(Kq)+\log d)\) bits. Exact inward truncation after projection
can also be implemented using integer comparisons (square the comparison
against a nonnegative rational threshold; for \(x_{\rm new}\) first isolate
the single radical term and check the sign). Answer quantization at the
oracle interface is the only conversion of arbitrary oracle reals.
Thus the extra work is polynomial at this bit precision as well.

## 3. Geometry and oracle estimates

All probability statements below concern explicit draws of the algorithm
and auxiliary continuous variables used to couple those draws. No
distribution on objectives is assumed.

**Total hinge weight.** For any unit vector \(v\), adding the two
asymptotic one-sided growth rates along \(v,-v\) gives
\(\sum_\nu w_\nu |u_\nu^\top v|\le 2\), by global 1-Lipschitzness;
the affine terms cancel. Use \(v=\sigma/\sqrt d\) for independent
uniform signs \(\sigma_i\). For \(\|u\|=1\),
\(Z=u^\top\sigma\) satisfies \(\mathbb E Z^2=1\) and
\(\mathbb E Z^4=\sum_i u_i^4+6\sum_{i<j}u_i^2u_j^2\le3\).
Hölder's inequality \(1=\mathbb E|Z|^2\le
(\mathbb E|Z|)^{2/3}(\mathbb E|Z|^4)^{1/3}\) gives
\(\mathbb E|Z|\ge1/\sqrt3\). Hence
\[
 W:=\sum_\nu w_\nu\le 2\sqrt{3d}\le4s.
\]
The argument would not apply to a sum with negative hinge weights.

**The good plane.** Couple the plane addresses to two vectors
\(V_j=U_j/s\), where the coordinates of \(U_j\) are independent
uniform on \([-1,1]\). The addresses are the occupied intervals.
For a fixed unit \(u\), some coordinate has magnitude at least \(1/s\).
Conditional on the other coordinates, \(u^\top V_j\) is uniform
on a translated interval of length at least \(2/s^2\). Consequently
\(\mathbb P(|u^\top V_j|\le t)\le\min(1,s^2 t)\).
By independence the maximum \(P_\nu=\max_j|u_\nu^\top V_j|\)
has small-ball probability at most \(\min(1,s^4t^2)\), for the
corresponding \(u_\nu\). Integrating the tail bound for its reciprocal,
splitting at \(s^2\), gives
\(\mathbb E(P_\nu^{-1})\le s^2+\int_{s^2}^\infty s^4 b^{-2}\,db=2s^2\).
Almost surely all the finitely many positive-weight terms have \(P_\nu>0\).
Thus \(D=\sum_\nu w_\nu/P_\nu\) has expectation at most \(8s^3\).
The good plane event \(D\le96s^3\) has probability at least \(11/12\).
The actual algorithm does not test this event.

**Smoothed function.** In the proof only, for this continuous plane,
let \(H(y)=\mathbb E_{a\sim\mathrm{Unif}([-1,1]^2)}
F(y+\delta(a_1V_1+a_2V_2))\).
It is convex and 1-Lipschitz as an average of translates. Jensen and
Lipschitzness give \(F\le H\le F+2\delta\).
For each term, condition on the uniform coordinate corresponding to the
smaller slope. The remaining one-dimensional shift has density at most
\(1/(2\delta P_\nu)\). The derivative of the averaged scalar hinge at
threshold \(t\) is the probability that \(t\) plus its shift is positive:
this follows by dominated convergence of its \(1\)-bounded difference
quotients, with ties a null set. The derivative is therefore
\(1/(2\delta P_\nu)\)-Lipschitz. By the triangle inequality, the gradient of
\(H\) is \(D/(2\delta)\)-Lipschitz, at most \(L\) on the good event.

**Stratified oracle on the continuous plane.** Fix a center \(y\) and
plane. Use independent uniform points inside the \(q^2\) tiles, and
write \(U\) for the average of their unrounded gradients on this
continuous plane. The average is unbiased for \(\nabla H(y)\) since the
tiles have equal area. At a positive-weight hinge, the two sides of its
line have different gradients. Pick the coefficient of largest
magnitude, say the first. In each of the \(q\) rows, the boundary
intersects an interval in the first coordinate of length at most one tile
width, so at most three tiles per row can be nonconstant. Hyperplanes
lying on tile edges do not increase this conservative count. For that
hinge's contribution to \(U-\nabla H(y)\), independence and the unit
bound on a Bernoulli variance give squared \(L^2\)-norm at most
\(3w_\nu^2/q^3\); the affine term contributes zero. Triangle inequality
in \(L^2\), **not** independence between hinges, gives
\[
 \mathbb E\|U-\nabla H(y)\|^2\le3W^2/q^3\le48s^2/q^3 .
\]

**Rounded queries and arbitrary ties.** Couple each actual tile address
to the subinterval containing an independent continuous jitter point.
The query position differs from the continuous point by at most
\(4\delta h\): the two direction errors have norm at most \(h\)
each, and the two jitter errors are at most \(h/q\) each.
Every legal subgradient of a ridge-hinge sum is the affine vector
plus the weighted sum of \(u_\nu\) times a number from \(0\), \(1\),
or \([0,1]\), as appropriate for a strict negative, strict positive, or
zero argument respectively. This follows from Rockafellar, *Convex
Analysis* (1970), Theorem 23.8, the subdifferential sum rule; its
relative-interior hypothesis holds since all terms have domain
\(\mathbb R^d\). The individual affine compositions also follow from
the directional derivatives of the scalar hinge. Thus a gradient at the rounded location can differ
from the reference on a hinge only when the reference argument is at
most \(4\delta h\) in absolute value. The uniform mixture over tiles
puts probability at most \(4h/P_\nu\) on this event by the same
one-coordinate density calculation. This bound holds for an adversarial
choice at a tie and does not assume independence of the actual answers.

For the actual batch \(G\), let \(B=G-U\). Conditional on the good plane
and the past **before** the batch, including the center but excluding
current jitters, we have
\[
 \mathbb E\|B\|\le4h D+s h \le (8L+s)h \le
 \zeta:=\varepsilon/(2^{10}(K+1)),\qquad \|B\|\le2.
\]
Here \(s h\) accounts for rounding the oracle coordinates and the norm
bound uses that both batch means have norm at most one. In particular, for
\(e=G-\nabla H(y)\),
\[
 \|\mathbb E[e\mid\mathrm{past}]\|\le\zeta,\qquad
 \mathbb E[\|e\|^2\mid\mathrm{past}]\le 96s^2/q^3+4\zeta.
\]
The proof does **not** assert smoothness of the rounded plane. A ridge can
be exactly perpendicular to the rounded plane. It is the auxiliary
continuous smoothed function whose derivative is used in the analysis.

## 4. Accelerated potential and accuracy

Here is the potential calculation, including inexact answers and state
rounding. Let \(x,z\) denote the old grid vectors, let \(X,Z\) denote
the two new vectors before rounding, and write
\(A_k=k(k+1)/(8L)\), \(\alpha=k/(4L)\). Then
\(A_k-A_{k-1}=\alpha\), \(\tau=\alpha/A_k\) and
\(L\alpha^2/A_k\le1/2\). Fix \(u\in B_R\).
Write \(P=\nabla H(y)\). Convexity at \(y\) gives
\[
A_{k-1}H(x)+\alpha H(u)\ \ge\ A_k H(y)+\alpha P^\top(u-z).
\]
The smooth upper inequality at \(X=y+\tau(Z-z)\) gives
\(A_k(H(X)-H(y))\le \alpha P^\top(Z-z)+
(L\alpha^2/(2A_k))\|Z-z\|^2\).
The smooth upper inequality follows by integrating the derivative along
the segment and using the gradient Lipschitz bound. The minimizing
property of \(Z=\Pi_R(z-\alpha G)\) gives
\[
\alpha G^\top(Z-u)\le
\tfrac12(\|z-u\|^2-\|Z-u\|^2-\|Z-z\|^2)
\]
by the first variation inequality for the projection. Adding these three
inequalities with \(G=P+e\) and bounding
\(-a^2/4+\alpha\|e\|a\le\alpha^2\|e\|^2\) for \(a=\|Z-z\|\)
yields
\[
A_k(H(X)-H(u))+\tfrac12\|Z-u\|^2
\le A_{k-1}(H(x)-H(u))+\tfrac12\|z-u\|^2
  +\alpha e^\top(u-z)+\alpha^2\|e\|^2 .
\]
Rounding \(X,Z\) incurs additive potential error at most
\((A_k+3)s h\): \(H\) is 1-Lipschitz, both rounded and unrounded
distances to \(u\) are at most 2, and each position error is at most \(s h\).

Start \(x=z=0\). Conditional on any good plane, sum the inequalities
and take expectations, using \(\sum_k\alpha=A_K\) and
\(\sum_k\alpha^2/A_K=(2K+1)/(12L)\). Dropping the nonnegative
terminal distance term gives
\[
\mathbb E[H(x_K)-H(u)]\le
\underbrace{\tfrac{4L}{K(K+1)}}_{\le\varepsilon/256}
+2\zeta
+\tfrac{2K+1}{12L}(96s^2/q^3+4\zeta)
+K(1+3/A_K)s h .
\]
The variance term is at most \(24\varepsilon/2^{15}\), since
\((2K+1)/(12L)\le K/(4L)\). The second-moment contribution from
\(\zeta\) is at most \(\varepsilon/2^{10}\), since \(L\ge1\);
the first-moment term is at most \(\varepsilon/2^9\).
The last term is at most \(\varepsilon/2^{13}\) since \(A_K\ge128\).
Their sum including initialization is less than \(\varepsilon/64\).

Take \(u=Rx^*\), where \(x^*\) is a unit-ball minimizer of \(F\).
Then \(H(u)-\min F\le4\delta\) and, pointwise, \(F(x_K)\le H(x_K)\).
So the conditional expectation of the *nonnegative original error*
is at most \(9\varepsilon/64\). Markov on that error, followed by
including the bad plane probability, proves the theorem.

For the displayed query cap, \(K\le33\sqrt{L/\varepsilon}\le
1320s^{3/2}/\varepsilon\) and
\(q\le33s^{1/6}\varepsilon^{-1/3}\) by substituting \(L=1536s^3/\varepsilon\)
in the definition of \(q\). For the bit bound, take logarithms of the
definition of \(p\) and the query cap; no hinge data enter any field.

## 5. Scope and comparison

We use the problem's stated releases of Woodworth--Srebro (COLT 2019),
Blanchard--Zhang--Jaillet (`arXiv:2306.10096`, Theorem 3.2), and
Menart--Nikolov--Shamir (`arXiv:2607.24827`, Theorems 1--2) as
benchmarks, not as lemmas of this proof. Nesterov's acceleration and
randomized smoothing (for example Duchi, Bartlett & Wainwright,
*Randomized smoothing for stochastic optimization*, SIAM J. Optim. 22(2),
2012) are precedents for the individual components. The potential,
finite-bit coupling, inverse-slope bound and stratification estimate used
here are proved above. Replacing the tiles by independent samples from
the whole square would give \(O(1/q^2)\), not \(O(d/q^3)\), from bounded
gradient norms at the same batch size. Optimizing that iid bound does
not give the improved precision exponent.

| Benchmark | A: assumptions and coverage | B: query and memory coordinates | C: computation |
| --- | --- | --- | --- |
| WS19 projected subgradient | WS19 is deterministic and covers all \(\mathcal F_d\); FPS is randomized on \(\mathcal H_d\), only ordinary first-order access, fixed success probability | At the same \(m=\Theta(d\log(d/\varepsilon))\) and \(c>11/4\), FPS has a strictly smaller worst-case *upper-bound exponent* than \(\varepsilon^{-2}\). No claim that WS19 needs that many on every hinge sum. | Both process \(O(d)\) scalar operations per call; FPS uses fresh bits and more vectors. |
| WS19 full cutting planes | Full class, deterministic, any accuracy | The \(O(d\log(1/\varepsilon))\) query bound is much smaller but uses \(O(d^2\log(1/\varepsilon))\) bits, not the same memory regime. | FPS needs no volume computation, sampling of a localization body, or solve. |
| BZJ23-T32 | Full class, deterministic, \(\varepsilon\le d^{-1/2}\); both apply at the displayed polynomial accuracy on \(\mathcal H_d\) | At \(m=\Theta(d\log d)\), the displayed BZJ upper bound has \(p_{\rm BZJ}=\Theta(d)\) and is exponential in that parameter, versus polynomial for FPS. For a genuinely subquadratic BZJ memory \(m=\Theta(d^{2-\eta}\log d)\) the displayed bound still has a power \(\Theta(d^\eta)\). These are comparisons of guarantees, not lower bounds on BZJ running time. | FPS has a single linear-work update and fixed batch schedule, not recursive lower-dimensional cutting-plane solves. |
| MNS26-T1/T2 | Full class worst-case, deterministic or randomized high-probability respectively, at their stated inverse-power accuracies | No contradiction or matching claim: the hard instances are not shown to lie in \(\mathcal H_d\); FPS is a restricted upper bound and its success guarantee is constant. | Those are unconditional oracle-query lower bounds; FPS is a polynomial-work-per-query construction. |

This targets C3. Component-oracle, explicit data LP and proximal
methods have stronger access than our ordinary oracle and are not
comparable at equal memory. In particular LPs with one explicitly
stored row per component are not the same memory model. The comparison
here is to the standard known guarantees that also apply to our subclass
under an ordinary first-order oracle. Polyhedral sharpness alone does
not yield a uniform dimension/precision bound here: for example
\(\tfrac12|x_1|+\eta|x_2|\) belongs to the class for every
\(0<\eta\le\tfrac12\), and its error-bound slope can be arbitrarily small
even at fixed dimension. We do not use a uniform sharpness assumption.
No worst-case optimality or improvement on all of \(\mathcal F_d\) is claimed.

## 6. Adding a bounded cutting model

The accelerator can also use a cutting model in its proximal projection.
This modification is useful when the problem supplies \(F_*=\min F\),
as in the benchmark. It does not assume the proximal gradient sum is a
supporting subgradient of \(F\) at the unjittered center.

Use the actual oracle reply at an individual query \(v\), round its
subgradient to \(\tilde g=\operatorname{trunc}_h(g)\), and store
\[
c_v=\left\lfloor \frac{F(v)-F_*-\tilde g^\top v-2s h}{h}\right\rfloor h.
\]
The retained inequality is \(\tilde g^\top x+c_v\le 2\delta\).
On the unit ball the left hand side is at most \(F(x)-F_*\), by the
subgradient inequality and
\(|(g-\tilde g)^\top(x-v)|\le2s h\). In particular \(u=R x^*\)
satisfies every retained inequality. Any bounded selection of these
rows can be used, including only those judged informative by the
numerical solver. With \(r\) rows, the row store needs at most
\(r[d(p+2)+p+4]+\lceil\log_2(r+1)\rceil\) bits: the intercept before rounding
has magnitude at most \(4\) since \(0\le F(v)-F_*\le2\),
\(\|v\|,\|\tilde g\|\le1\) and \(2s h\le1\).

Let \(C_k\) be the intersection of these halfspaces with \(B_R\),
and replace \(\Pi_R\) in the algorithm by \(\Pi_{C_k}\).
In §4 the only fact needed about the projected vector \(Z\) is
\(\langle z-\alpha G-Z,u-Z\rangle\le0\), which is still true
since \(u\in C_k\). Also \(Z\in B_R\), so the next query is feasible.
The set may depend on the current batch because the projection
argument is pointwise. Its dependence does not change the variance
argument at the pre-batch center. Thus the same query and error bounds
hold with the extra storage.

For an explicit exact-arithmetic implementation at bounded \(r\), enumerate
all subsets of rows that might be tight. Project \(z-\alpha G\) onto
the intersection of the selected affine equalities and \(B_R\). This is
a ball inside an affine space: obtain its minimum-norm center by
linear elimination, then orthogonally project to the affine space and
radially clip there. Reject infeasible candidates and keep the nearest
one. At the true projection the active equalities define a flat; all
other cuts are locally strict. A local minimum in the intersection of
that flat and \(B_R\) is global by convexity, so that subset produces
the true projection. Dependent equalities can be removed by elimination.
This takes at most \(2^r\) projections, each with \(O(dr^2+r^3+d)\)
arithmetic operations; \(r=O(\log d)\) gives polynomial work per query.
With rational data, the candidate coordinates in each subset involve
only a single square root and can be compared and truncated by squared
rational comparisons. No additional oracle access is needed.

## 7. Formalization and experiments

`formal/Theory/Protocol.lean` implements the actual dyadic state fields,
`chart`, `updateFields`, the finite-state `fps` stepper, and the simulation
against a history-dependent legal oracle. An exact encoding of the
product of fields into bit states is kernel checked. The finite-run
probability theorem `MCO.fps_guarantee` is **stated** in Lean; the continuum
small-ball, expectation and rounding argument in §§3--4 has not all been
lifted to that theorem in Lean. The Lean comparator checks the encoding,
feasibility of every query and output of the encoded run, the tile
geometry and one-ridge variance, and the rounded, inexact acceleration
inequality including the constrained projection. The finite-distribution
expected-step lemma checks the passage from the pointwise potential to
a bound with the first and second moments of the gradient error.
There are no proof
placeholders in `Proofs.lean`.

**Variance diagnostic.** `experiments.py` used the documented sample oracle
on `sam-hing-d64T450-t00`, at a center obtained by a separate larger-memory
diagnostic solve (value \(4.70\cdot10^{-10}\)), and one fixed plane with
\(\delta=0.15\). The two estimators used the same number \(q^2\) of
oracle calls per batch. The table reports the sum of empirical coordinate
variances across 64 independent batches of each type.

| \(q\) | Calls per batch | Independent | Stratified | Independent / stratified |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.043468 | 0.043020 | 1.01 |
| 2 | 4 | 0.012557 | 0.0020493 | 6.13 |
| 4 | 16 | 0.0026742 | 0.00017394 | 15.37 |
| 8 | 64 | 0.00062632 | 0.000018356 | 34.12 |

This tests the variance mechanism at one center and one plane, not the
uniform complexity bound. The advantage of more tiles has to pay for
fewer projection updates at a fixed query count.

The reduced-parameter `algorithm/` stepper completed all 12 forked
samples. With \(q=2\) and \(K=\lfloor(T-2)/4\rfloor\) it achieved
mean log error 7.0396; on the two hinge samples the errors were 7.330
and 7.365. Its peak state was 3,120 and 4,656 bytes respectively.
The asymptotic sufficient parameter values in §1 are far outside 450--1000
queries. The stand-alone reduced run does not match that theorem's
sufficient scale and noise bounds, which explains why low estimator
variance need not give good optimization at this budget.
For example at \(d=64\) and \(\varepsilon=2^{-24}\), the sufficient
parameters from §1 are \(q=10{,}829\), \(p=124\), and 5,264 bytes
after rounding the field count up to whole bytes. Even a single such
batch is too large. The subquadratic memory budget here would be
sufficient for those fields, but the tight budget would not.

**Main solver.** The generic engine in `../planar.py` implements the
fixed plane, tile jitter, \(y=(1-\tau)x+\tau z\), gradient accumulator,
and \(z\)-projection and \(x\)-combination of §§2 and 6. The sufficient
parameters in Theorem FPS are not used at benchmark scale. The main engine
uses one tile in its ordinary updates, short restarted epochs, a
smoothing width and step scale calibrated from oracle replies, and an
approximate projection with an activity-pruned bundle. Its fixed plane
and jitter stream come from a reproducible pseudorandom generator.
The quadratic-piece profile also uses occasional four-tile batches
after stalled progress, instead of paying for four queries on every
update.
The program stores two relative float32 displacements from the measured
incumbent, rather than the theorem's two independently rounded grid
vectors. Recent plane directions are quantized and their intercepts
are checked against observed values. The numerical model and projection
do not implement all the conservative margins of §6.

The dispatch in `../solver.py` uses a few short displacement probes
before choosing the engine. Two special-purpose routines handle
observed greater structure. Packed elimination uses exact oracle
equations when affine pieces appear to meet at the optimizer;
the elliptical reduction estimates a norm component and removes it
before optimizing the affine remainder. These routines are numerical
specializations; they are not covered by Theorem FPS. They do not use
an instance identifier or a prescribed coordinate orientation. In public
test 8, the planar engine increased the spectral category score from
30.7 (test 7) to 39.2. With the compact planar state in test 12, the
spectral score was 60.0 and the overall program score 50.4 (48/48
passed). The ellipse reduction, tested before the planar change,
increased the memory-trap score from 35.2 (test 5) to 64.1 (test 6).
The quadratic profile and a more sensitive curvature check gave a
max-quadratics score of 46.4 and a spectral score of 60.0 in test 15,
with an overall score of 52.3 and all 48 cases passing. The selected
configuration, with early recovery on severe stalls, scored 52.4 with
48/48 passes in `feedback/test-17/report.md`. Affine chains were still
the weakest category. The projection-quality comparison there should
not be read as an asymptotic rate for affine chains.
These results motivate the code: with a small query budget, improving
individual projection steps and retaining more directions mattered more
than increasing \(q\) throughout.
