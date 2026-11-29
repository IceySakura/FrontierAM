# Gaussian cubature and sharpness of the vertical derivative budget

**Target E, anchor A-GKLS.** Griewank, Kuo, Leövey, and Sloan,
*High dimensional integration of kinks and jumps — smoothing by
preintegration*, [arXiv:1712.00920v1](https://arxiv.org/abs/1712.00920v1),
Theorems 2 and 3 (J. Comput. Appl. Math. **344**, 259–274, 2018).
R1 is a sharpness result for Theorem 3: its required order \(r_j\)
cannot in general be lowered by one, for **any** transverse multi-index
of total order \(m\ge 2\), when retaining its full conclusion. R2
shows an obstruction even for the weighted Sobolev part alone at
transverse order two. These are counterexamples to weakening the
theorem, not a stronger positive inclusion. The unique root exists on
every fibre in both examples, and there are no tail
integrability failures among the available derivatives. More precisely,
the lower bound \(D_t\phi\ge1\) holds in R1, while in R2 the positive
derivative has a polynomially bounded reciprocal.

## Anchor, in the notation of the paper

Write \(\rho\) for the positive one-dimensional probability density,
\(\zeta_0=\rho\le\zeta_1\le\cdots\) for the continuous integrable weights,
and \(\zeta_{d,\alpha}(x)=\prod_k\zeta_{\alpha_k}(x_k)\).
For Theorem 2, \(d\ge2\), \(1\le p<\infty\), \(r\ge1\),
\(\rho\in C^{r-1}\), and \(f=\theta\,\mathbf1_{\{\phi>0\}}\), with
\(\theta,\phi\in\mathcal W^r_{d,p,\zeta}\cap C^r\).
The paper assumes \(D_j\phi>0\) everywhere and
\(\phi(t,y)\to+\infty\) as \(t=x_j\to+\infty\), for each remaining input
\(y\). If \(U_j\) is the set of \(y\) with a zero \(t=\psi(y)\), the root
is unique. The additional hypotheses on \(U_j\) concern the expressions
\[
h(y)=\frac{D^\eta\theta(\psi(y),y)
       \prod_{\nu=1}^a D^{\gamma^{(\nu)}}\phi(\psi(y),y)}
      {(D_j\phi(\psi(y),y))^b}\rho^{(c)}(\psi(y)).
\]
In Theorem 2, \(1\le a,b\le 2r-1\),
\(1\le|\gamma^{(\nu)}|\le r\), \(0\le|\eta|,c\le r-1\),
and \(1\le|\gamma^{(\nu)}|+|\eta|+c\le r\).
Each \(h\) must tend to zero at boundary points of \(U_j\) in its
complement, and be \(p\)-integrable on \(U_j\) against
\(\zeta_{d-1,\alpha_{-j}}\) for the indicated \(|\alpha|\le r,\ \alpha_j=0\).
The conclusion of Theorem 2 is \(P_jf\in\mathcal W^r_{d-1,p,\zeta}\cap C^r\).

Theorem 3 replaces the two input spaces by
\(\mathcal W^{\boldsymbol r}_{d,p,\zeta,\mathrm{mix}}
\cap \mathcal C^{\boldsymbol r}_{\mathrm{mix}}\), restricts the
conditions on \(h\) to \(\gamma^{(\nu)}\le\boldsymbol r,\ 
\eta<\boldsymbol r,\ \alpha\le\boldsymbol r\), and requires
\(r_j\ge\sum_{k\ne j}r_k\ge1\). Then
\[
P_j f\in
\mathcal W^{\boldsymbol r_{-j}}_{d-1,p,\zeta,\mathrm{mix}}
\cap \mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}} .
\]
The mixed spaces use the derivatives bounded componentwise by the
multi-index: weighted weak derivatives for \(\mathcal W\), everywhere
continuous classical derivatives for \(\mathcal C\).
The proof of Theorem 3 explains why the vertical order enters the
derivative formula. It does not assert its necessity as a condition on
this class.

## R1. Sharpness, uniformly in transverse order

**Statement.** Use the standard normal density \(\rho\) for integration
and all weights \(\zeta_i\). Fix \(d\ge1\) transverse coordinates, any
multi-index \(\alpha\in\mathbb N^d\) of sum \(m\ge2\), and lower the
vertical order to \(m-1\). With \(y\in\mathbb R^d,\ t\in\mathbb R\), let
\[
 S(y)=\sum_{i=1}^d y_i,\qquad
 V(t)=t+(t_+)^m,\qquad
 \phi(t,y)=V(t)-S(y),\qquad \theta(t,y)=1,
 \qquad f=\mathbf 1_{\{\phi>0\}} .
\]
The inputs satisfy the mixed classical and Sobolev requirements at
multi-index \((m-1,\alpha)\), as well as the boundary and integrability
conditions with the componentwise restrictions at that multi-index.
They even satisfy \(D_t\phi\ge1\) and each \(\phi(\cdot,y)\) is onto.
Nevertheless \(P_tf\) is \(C^{m-1}\), and **no ordered transverse
partial of length \(m\) is an everywhere continuous classical
derivative**. In particular the classical factor in the conclusion of
Theorem 3 fails for the requested \(\alpha\).

**Proof.** For \(0\le j<m\), the \(j\)th derivative of \((t_+)^m\)
is \((m)_j(t_+)^{m-j}\), with \((m)_j=m(m-1)\cdots(m-j+1)\).
The formula at zero follows by taking the difference quotient there
when the preceding exponent is at least 2. Thus \(V\in C^{m-1}\),
and its available derivatives are bounded by constants times
\((1+|t|)^m\). Its derivative \(1+m(t_+)^{m-1}\) is at least 1.
The left branch is the identity and the right branch tends to
\(+\infty\). In particular, \(V\) has a global \(C^{m-1}\) inverse by
the inverse function theorem. But \(V\notin C^m\): subtract the identity
and compare the \(m\)th derivatives on the two *open* half-lines,
which are 0 and \(m!\), respectively. A continuous derivative cannot
have both limits at zero.

For the input checks, any derivative involving only transverse
variables is either one of the constants \(-1\) (first order), zero
(higher order), or the whole function (order zero).
Every derivative with both a vertical and a transverse differentiation
is zero. The classical derivatives at the available orders are also
weak derivatives, by integration by parts against compactly supported
test functions. Their polynomial growth, including order zero, gives
weighted \(L^p\) membership for every finite \(p\).
Here \(U_t=\mathbb R^d\), so the boundary condition is vacuous.
Every available \(\gamma^{(\nu)}\) derivative in \(h\) grows at most
polynomially in the vertical variable and is independent of \(y\)
because \(|\gamma^{(\nu)}|\ge1\). The available derivatives of \(\theta\)
are 1 or 0. The inverse denominator is at most 1,
and \(\rho^{(c)}(t)\) is a polynomial times \(\rho(t)\).
Consequently each such expression before substitution of the root is
bounded globally. Substitution preserves the bound and the remaining
Gaussian product weights have total mass 1. These checks do not
assume or ask for the unavailable order-\(m\) vertical derivative.

Set \(T(a)=\int_a^\infty\rho(t)\,dt\). The fibre event is
\(t>V^{-1}(S(y))\), so \(P_tf(y)=g(S(y))\), where \(g=T\circ V^{-1}\).
The fundamental theorem of calculus gives \(T'=-\rho\) and shows
\(T\in C^\infty\). Thus \(g\in C^{m-1}\), and its first derivative is
nonzero everywhere:
\[
g'(s)=\frac{-\rho(V^{-1}(s))}{V'(V^{-1}(s))}.
\]
Suppose \(g\in C^m\). It would then have a \(C^m\) local inverse near
each \(g(V(t))\). The identity \(g(V(t))=T(t)\) would express \(V\)
locally as the composition of this local inverse with \(T\).
The equality holds on a neighborhood because \(V\) is continuous.
This would give \(V\in C^m\), a contradiction.

A partial in any coordinate of \(g(S(y))\) is just differentiation in
the shifted scalar variable \(s=S(y)\). Induction gives
\(g^{(\ell)}(S(y))\) after every ordered list of \(\ell\le m-1\)
partials. Suppose the result of taking one more partial in coordinate
\(i\) existed everywhere and were continuous as a function of \(y\).
Restrict it to \(y=s e_i\). That gives a continuous derivative of
\(g^{(m-1)}\) on \(\mathbb R\), contradicting \(g\notin C^m\).
This proves the claimed failure for every list of length \(m\).

**Formalization.** `Cubature.mixed_preintegration_vertical_order_sharp`
in `formal/Theory/Statements.lean` and `formal/Theory/Proofs.lean`.
The theorem specifies the explicit profile and its polynomial
derivative bounds, the transversality, onto and \(+\infty\) conditions,
the integral with `ProbabilityTheory.gaussianReal 0 1`, and the two
output regularity assertions. `none` denotes the vertical coordinate
in the formal input tests. For each ordered list with fewer than
\(m\) vertical operations, the formal theorem verifies continuity of
the corresponding classical partial and membership in every finite
Gaussian \(L^p\). The two input checks not separately formalized are
the identification of these derivatives with weak derivatives by
integration by parts, and the boundedness of the anchor's \(h\)
expressions from the displayed polynomial estimates. The conclusion in Lean uses existence of the
classical derivative via `HasDerivAt`, rather than interpreting the
default of `deriv` at a nondifferentiability point as a derivative.

**Comparison and scope.** The direction is known and the entire
failure is caused by loss of one vertical derivative of \(\phi\),
even with a smooth constant amplitude. For the same class described
by derivative counts there can therefore be no uniform change of the
threshold from \(m\) to \(m-1\) for \(m\ge2\), while retaining the
classical part of the conclusion. This does not show necessity of every
hypothesis, nor failure of the weak Sobolev inclusion alone; and an
improvement on a special subclass can still be possible.
The upper theorem and the sharpness result have different logical
forms (manifest category `incomparable`, with a sharpness reason).
This is not the nonmonotonicity obstruction of Gilbert, Kuo and Sloan
([arXiv:2112.11621v1](https://arxiv.org/abs/2112.11621v1), Theorem 1):
their result for the threshold \(\phi(y^*)\) concerns a stationary
vertical point with nonzero second vertical derivative and nonzero
gradient, giving a square-root singularity along transverse lines not
orthogonal to the projected gradient. Here the vertical derivative
never vanishes. The literature check did not find a competing
sharpness theorem for the vertical derivative count. No claim about
optimal rates from the counterexample is made.

**Relation to instances.** This is a \(K=1,\ r=m-1\) example of the
appendix class (take suitably large \(M,c\) to bound the polynomial
derivatives); the transverse dimension in that notation is one less
than the full input dimension. It is not an assertion that a hidden
surface has finite rather than analytic smoothness. The exact example
does not fit any of the analytic families in the sample set. Its
relevance is to the regularity an algorithm can safely infer from a
*finite-order* description of a threshold, even when it has identified
a good integration direction.

## R2. Failure of the weighted Sobolev conclusion at order two

**Statement.** Use two input coordinates, vertical \(t\) and transverse
\(s\), the standard Gaussian density for all weights, and \(p=2\).
Let
\[
 H(s)=s+(s_+)^{3/2},\quad
 V=H^{-1},\quad
 \phi(t,s)=V(t)-s,\quad f(t,s)=\mathbf1_{\{\phi(t,s)>0\}}.
\]
The inputs satisfy the classical and Sobolev conditions at multi-index
\((1,2)\) and the other conditions of the monotone theorem with its
boundary terms restricted to the available derivatives. The output
\(g=P_tf\) is \(C^1\). On \(0<s<1/16\) it satisfies
\[
 -g''(s)\ \ge\ \frac{3\rho(1)}{8\sqrt{s}},
\]
and no function agreeing almost everywhere with \(g''\) on that open
interval belongs to Gaussian \(L^2\). In particular the output is not
in the claimed order-two Gaussian Sobolev space. This example addresses
the Sobolev conclusion at \(m=2\); it is not a claim of Sobolev
sharpness at every \(m\).

**Proof.** The function \(H\) has the continuous derivative
\(H'(s)=1+\frac32\sqrt{s_+}\) by taking the derivative from both sides
at zero. It is strictly increasing, equals the identity for \(s\le0\)
and goes to infinity as \(s\) goes to infinity. Its inverse is
\(C^1\), with \(0<V'(t)=1/H'(V(t))\le1\) and \(|V(t)|\le|t|\).
Thus \(\phi\) and its required derivatives have at most polynomial growth.
The transverse first derivative is \(-1\), its second derivative is
zero, and every mixed derivative here containing both coordinates is
zero. These classical partials also satisfy the weak derivative
identities. In particular \(\phi\) is an admissible defining function in
the appendix class at \(r=1\): \(\partial_s\phi=-1\) gives
nondegeneracy on the boundary. Each fibre is onto, and
\[
  \frac{1}{V'(t)} = 1+\frac32\sqrt{(V(t))_+}
      \le 1+\frac32\sqrt{|t|}.
\]
As in R1 there is no boundary of \(U_t\), and the latter bound
controls every available product in the boundary-term integrability
test: a polynomial growth bound times a Gaussian derivative is
bounded before evaluating at the root. The amplitude is \(\theta=1\).

Since \(H\) is increasing, the fibre event equals \(t>H(s)\), and
\(g=T\circ H\) with \(T\) as in R1. It is \(C^1\);
on the positive half-line the derivative formula gives
\[
 g''(s)=\rho(H(s))
     \left[ H(s)\,(H'(s))^2-\frac{3}{4\sqrt{s}}\right].
\]
For \(0<s<1/16\), we have \(\sqrt{s}<1/4\),
\(0<H(s)\le1/8\), \(H'(s)\le2\), and \(H(s)(H'(s))^2\le1\).
Also \(1\le3/(8\sqrt{s})\) there and \(\rho(H(s))\ge\rho(1)>0\).
Together these yield the displayed bound. Its square dominates a
positive constant times \(1/s\), which is not integrable at zero.
The Gaussian density is bounded below by \(\rho(1)\) on this
interval. Altering the derivative on a null set cannot remove the
divergence. Any weak second derivative must coincide there with the
ordinary one, since \(g\) is smooth on this open interval and weak
derivatives are unique locally. This proves the Sobolev failure.

**Formalization and comparison.**
`Cubature.gaussian_monotone_cusp_not_sobolev_two` verifies the inverse
profile bounds, the monotone preintegration identity, the output \(C^1\)
regularity, the displayed pointwise singularity and the assertion
about *all* almost-everywhere representatives in Gaussian \(L^2\).
The inverse-profile bounds yield the elementary input space and
boundary checks above. Relative to GKLS Theorem 3 this is a sharpness
companion for its weak conclusion at \((r_t,r_s)=(1,2)\);
it does not follow from the separate classical failure in R1.
It is again distinct from the critical-point mechanism of
GKS Theorem 1. Neither R1 nor R2 claims that particular smoother
subclasses cannot enjoy additional regularity, or that all options or
curved surfaces lie in these examples.

## Numerical method

The implementation is in `../solution.py`, with the protocol and
estimation routines in the other Python modules in the submission root.
Only the initialization fields and point-value queries enter the
algorithm. In particular the dimension is not used as a family label,
and all fitted models and rotations are constructed afresh. Every
oracle call goes through one budget ledger. The program outputs an
estimate only; it does not claim error-bound coverage.

### Common design

The initial pilot is a scrambled Sobol' net of 1024 points, transformed
by the coordinatewise normal inverse CDF. There are separate seeded
random streams for the initial pilot, adaptation, and standard
production sampling. Scrambling in the implementation is SciPy's
linear-matrix scramble and digital shift. Estimator identities below
refer to the underlying continuous laws; there is small finite-bit and
floating-point discretization in the actual run.

The fallback queries finite forward differences at up to 38 pilot
points, more selectively at positive values for payoffs with an atom
at zero. The difference step is \(2\cdot10^{-4}\), and each gradient
costs \(d+1\) points. The production basis is the eigenbasis of a
normalized combination of the capped gradient second moment, the
square of a response-weighted second-moment matrix, and a rank-one
linear response moment. For a fitted control it is the residual
response and residual gradients that are used. The remaining points
are divided into independent scrambled blocks of descending powers of
two (maximum 8192); the standard rule omits a final block of size below
512. For a control \(h\) with separately computed Gaussian mass \(J_h\),
the estimate is \(J_h\) plus the residual estimate.

For each ordinary block, centered Gaussian Hermite features with
known zero means (linear, diagonal quadratic, selected products, and
leading coordinate powers up to six) are fitted by ridge regression on
the other blocks. The fitted coefficient times the held-out feature
average is subtracted from that block's response average. A
noise-shrunk full off-diagonal second-moment correction is also used
for \(d\ge12\) when at least 1800 training responses are available.
The resulting block estimates receive weights proportional to the
block sizes to power \(1.16\). When training data are insufficient
the rule omits the corresponding controls.

For suitable nonbinary positive payoffs, or when a low-dimensional
control is in use, 192 paired pilot reflections check the size of the
odd response in the orthogonal complement of the leading directions.
If the paired variance after removing the main effect is below
0.44 times the unpaired complement variance, production uses the
average over \(z\) and its reflection, at a cost of two points per
net sample. A detected radial response may instead put a
\(\chi_k\) radius in the first Sobol' coordinate, replacing the length
of a \(k\)-dimensional normalized Gaussian block. Its direction is
uniform on the sphere, and the radius and the passive normal
coordinates are independent in the continuous sampling rule. These
changes preserve the target distribution before taking differences
or averaging. If geometry is uninformative the standard rotated
estimator is used. The initial pilot mean is the last-resort fallback
on numerical or deadline exceptions.

### Binary graphs and large separated jumps

An observed two-valued nonnegative payoff is tested for a graph in a
direction from a regularized logistic plane. For the binary branch,
288 transverse points supply candidate roots: two endpoint calls
and eleven bisections per bracketed line. Displaced brackets give a
few implicit slope estimates. A validation subset selects a
regularized polynomial \(b(w)\) in curvature directions for the
threshold of the control \(h(w,t)=\mathbf1_{\{t>b(w)\}}\).
The graph is not assumed to be the true indicator at production
points. Its conditional integral is \(\overline\Phi(b(w))\);
two 65536-point scrambled nets evaluate its mean without additional
oracle calls. For other two-valued levels this calculation is applied
to the payoff normalized by its two observed levels.

The main production correction draws \(w\) normal and \(t\) from a
fixed-count mixture of \(N(b(w),s^2)\), \(N(b(w),9s^2)\), and
\(N(0,1)\), with \(s\) from threshold validation residuals.
For a mixture with component counts \(N_j\), total \(N_*\), and
conditional densities \(q_j\), the contribution of a sampled
normalized residual \(F(w,t)-h(w,t)\) is
\[
 \frac{1}{N_*}\,
 \frac{\rho(t)}{\sum_j (N_j/N_*)q_j(t\mid w)}
 \big(F(w,t)-h(w,t)\big).
\]
In the continuous sampling idealization the sum of the expected
weighted contributions integrates the residual exactly even if the
threshold is inaccurate or the true line is not monotone.
Where budget and validation allow, 512 lines instead/besides receive
two local bracket probes and seven more bisections. In normal-CDF
coordinates a final query per line samples a mixture of the last
bracket (uniform) and the whole unit interval (weight 0.12).
The correction to the exact mean of the refined step is divided by
that sampling density. The local and fixed-graph corrections are
averaged with weights 0.73 and 0.27 when both are used. Invalid local
brackets use a direct full-support correction or cause the refinement
to be skipped; they do not remove part of the target domain.

For nonbinary synthetic responses, an additional pilot includes the
origin and 128 points at each of three contracted or expanded scales.
An upper gap substantially larger than the central variation is
verified by opposite-label queries approaching a candidate jump.
This determines a level and a jump height \(A\). Let \(L(z)\)
denote classification of the *actual* response at the level (this
can be used even when it is not a perfect region indicator).
The program splits \(f=(f-AL)+AL\). It uses regular normal nets,
typically a total of 2048 or 4096 points, for the first summand.
The second uses a defensive mixture including the standard net.
Specifically, for Gaussian target density \(p\), model event \(H\)
and model mass \(J_H\), the event estimate before multiplying by \(A\)
is
\[
 J_H+\frac{1}{N_*}\sum_i
    \frac{p(z_i)}{\sum_j (N_j/N_*)q_j(z_i)}
    \big(L(z_i)-H(z_i)\big).
\]
Without a geometry control, \(H=0\). Gaussian proposals can be
contracted around the origin, or shifted toward interior hits, and
are updated using weighted event means and shrunk covariance
estimates from a 1280-point exploratory mixture. Normals for
dimensions with sparse hits are estimated with perturbed brackets at
several observed points of the boundary. This information only
affects sampling and controls, not the production event definition.

A persistent upper tail can use the binary graph calculation on \(L\),
with 192 transverse training lines, ten bisections and its own
defensive corrections; the remainder \(f-AL\) is still sampled by
standard nets. For a closed event with an inferred two- or
three-dimensional subspace, a radial control uses 96 circular or
156 spherical directions, twelve radial bisections per line, and
separate test lines with varying passive coordinates. Periodic
splines or a spherical kernel interpolate the radii. Their mass is
computed by Gaussian radial integration and angular quadrature.
An extra component samples a truncated normal radius around the
predicted boundary, with a direction uniform on the sphere. Its
active-space density includes the Jacobian factor
\(1/(|S^{k-1}|r^{k-1})\).

For an event observed to enclose the origin, the quadratic candidate
has normalized inequality \(z^\top Mz+a^\top z<1\).
The positive radii \(r_+,r_-\) on opposite rays satisfy
\[
 r_+^{-1}r_-^{-1}=u^\top M u,\qquad
 r_+^{-1}-r_-^{-1}=a^\top u.
\]
An orthogonal frame gives the diagonal and linear coefficients, and
a subset of sum/difference rays tests these identities before further
queries. For a pair \(u=(u_i+u_j)/\sqrt2\), evaluating the response
at the contour of a guessed coefficient compares the true
coefficient to the guess. Two to nine comparisons per remaining pair
quantize the coefficients using normal prior quantile intervals; a
validation set of radial brackets measures the resulting prediction
error. Less accurate centered models may use regularized quadratic
regression on observed radial cuts instead. Every accepted
approximation is still corrected against actual event labels.

### Overlapping jumps, kinks, and narrow peaks

If there is no separated jump, a shared survey queries 16 radii on
37 or 44 random rays. For a jump, the interval with the largest
scaled value change is narrowed by retaining the half with the larger
change. Only jumps that persist at small scales and agree in sign
are used. For smaller ambient dimensions, fresh brackets around an
estimated contour can fit an ellipsoidal control with an affine jump
height. Otherwise a boundary level is selected from constant and
kernel fits to the measured inside/outside values. Low-dimensional
radial models use the split estimator above. If only radial
concentration is supported, the undecomposed response is integrated
with a radius-first net. A projected radius is used only if the
response-weighted direction estimate yields a stronger association
with the observed labels on held-out pilot points.

For continuous kinks the same ray survey is narrowed around a
persistent change of adjacent slopes. Quadratic extrapolation from
both sides gives a location, and differences of extrapolated gradients
estimate the jump of the full gradient there. A quadratic contour
\(q\) is fitted jointly to \(q(z_i)=0\) and measured jumps
\(\nabla q(z_i)\), then checked on held-out rays. An accepted
control is a signed \(q_+\) or \((-q)_+\). When a small subspace
is well supported, a curved graph fit instead uses the surface points
and implicit slopes for a radial-kernel/polynomial approximation to
\(b(w)\). Its signed linear-hinge control has analytic conditional
mean proportional to \(\rho(b)-b\overline\Phi(b)\), with the
opposite sign of \(b\) used for the reversed hinge.

Quadratic-control integrals use the Gaussian characteristic function.
For \(q(z)=c+a^\top z+z^\top Mz\), in an eigenbasis of \(M\) with
eigenvalues \(\lambda_j\), this is
\[
 \mathbb E e^{itq(Z)}
 =e^{itc}\prod_j(1-2it\lambda_j)^{-1/2}
       \exp\!\left(-\sum_j\frac{t^2 a_j^2}{2(1-2it\lambda_j)}\right).
\]
The same Gaussian completion of the square gives the affine weighted
version by multiplying this transform by the expected affine factor
with complex means \(it a_j/(1-2it\lambda_j)\). For a contour
integral, the sign formula follows from
\(\int_0^\infty e^{-\epsilon t}\sin(tx)\,dt/t
=\arctan(x/\epsilon)\) in the limit. For the hinge,
integration by parts gives
\(\mathbb E|q|=(2/\pi)\int_0^\infty (1-\Re\mathbb E e^{itq})\,dt/t^2\)
and \(q_+=(|q|+q)/2\). The implemented integrals are numerical
truncated quadratures with convergence checks, not exact real
arithmetic. A candidate is rejected on a bad fit or a bad numerical
integral.

When no hinge is accepted, gradient and nearby gradient-difference
moments can still reveal a two- or three-dimensional slice. The
program tries a tensor cubic spline on that slice (61 by 23, or
47 by 9 by 9), with more nodes near the Gaussian mode. For strongly
peaked slices it can fit local Gaussian peaks on short line profiles
or warp a spline to follow the detected peak. In the Gaussian-peak
case the fitted term \(A(w)\exp(-(t-b(w))^2/s(w)^2)\) integrates
in \(t\) to
\[
 A(w)\frac{s(w)}{\sqrt{s(w)^2+2}}
       \exp\!\left(-\frac{b(w)^2}{s(w)^2+2}\right).
\]
Weighted low-dimensional quadrature supplies the control integral,
and the fit must reduce the residual on the original pilot to be used.
The remaining queries integrate the full-space residual, so no
assertion that the other coordinates are exactly inactive is needed.

### Measurements and limitations

The sharpness results address a finite-regularity guarantee, not an
asymptotic rate for the code or its analytic samples. Closed jumps
benefit when a fitted contour is close enough that the *difference*
of indicators is concentrated near the model boundary; empty or
poorly located brackets give no such advantage. A common crease
benefits if its dominant first derivative jump is removed. The
option rules do not claim that a particular rotated payoff is monotone
on every line. For all these cases, the achievable error also depends
on the size and effective dimension of the smooth residual; neither
the pilot screens nor the integration tolerance assert a worst-case
error bound on \(\mathcal F_d\).

In the 22-case local run of the public-test-9 numerical version,
all instances finished, with sample score 52.0. For example its
relative errors on `H3t-d32-k32`, `C1t-d16-k16`, `H2-d8-k8`,
and the digital example were approximately
\(1.4\cdot10^{-4}\), \(3.5\cdot10^{-3}\),
\(4.9\cdot10^{-5}\), and \(5.0\cdot10^{-4}\), respectively.
Other results were less favorable: roughly \(1.8\cdot10^{-3}\)
on `H3-d32-k16`, \(1.9\cdot10^{-2}\) on `C1t-d16-k3`,
and \(8.7\cdot10^{-5}\) on the narrow ridge, for which the
reference obtained about \(4.0\cdot10^{-6}\).
Thus the samples support the direction of the numerical heuristic
on some geometries, but not uniform improvement. The 34-case
public tests 9 and 10 passed every instance and scored 64.8.
The final numerical program is the one from test 10.
These measurements are development diagnostics, not held-out results.
