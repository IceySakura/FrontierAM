# Black-box cubature with an independent stratified safeguard

The program returns the projected estimate described below. Its provisional
estimate is normally much more accurate than the center of the projection
interval; the theorem does not rely on this. In particular, learning a
subspace is not treated as observing it. The results use squared RMSE and
explicit bounds on the probability of an accepted inaccurate estimate.
They do not interpret the observed spread as a confidence interval.

## Algorithm and information

Only `init` and point values are used. There is no input identifying the
family, background, subspace, center, strike, or volatility. Let \(N\)
denote the query budget. For \(N\ge256\), reserve
\[
 n_A=2^{\lfloor\log_2 N\rfloor-4},\qquad m=n_A/2.
\]
Thus the reserve is 1,024 in the experiment. In the following, a transcript
includes the entire provisional computation, but not the random numbers
or the replies for the reserve. The reserved replies are obtained just
after the initial pilot in a separate random stream, kept out of
provisional fitting, and used only at final projection.
Ideal random draws in the document mean independent
draws when the program takes fresh draws. The mathematical analysis uses
real arithmetic, a continuous uniform jitter after the digital digits,
and completion of the reserved protocol messages. It is not a bound on
hardware failures, floating-point library errors, or killed processes.
No exactness of the provisional quadrature, root calculations, or fitted
models is used to extend these results to the final output.

**Provisional computation.** `solver.py` first queries \(n_P=\min(1024,
\max(16,\lfloor(N-n_A)/14\rfloor))\) independent standard normal points
truncated to the legal cube \([-39.875,39.875]^d\), the origin, and two
scaled Sobol' clouds of \(\lfloor n_P/3\rfloor\) points. The three initial
routes are chosen as follows (the inequalities and tolerances are in
`pilot`).

* An amplified rare phase is proposed when there is a value at least
  \(44.99\), every value is either at most \(8.0001\) or at least \(44.99\),
  the minimum is at least \(-5.0001\), and the large values have range
  at most \(12.0001\). The phase test inside this route is \(f>25\).
* Exact zeros and a single positive value on the numerical plateau
  indicate a digital payoff. A substantial fraction of zeros in
  otherwise nonnegative data without a detected plateau indicates a
  possible nonconstant positive payoff.
* Other transcripts are routed to the general synthetic probes.
  After an unsuccessful jump probe, a low-spread transcript can
  receive a second scaled search for the amplified rare phase.

The following algorithms construct \(T\), the provisional answer.
The table is also a map from the analysis to the implementation; none of
the indicated structures is a required input.

| Source | Probe, structure estimate, and provisional integration |
| --- | --- |
| `jumps.py` | On nonrare data, try a radial scan from the origin. Refine large contrasts and require a persisting positive jump. Fit the exponential amplitude to two-sided differences and a quadratic to the observed background side and phase-subtracted replies. On rare data, bracket along rays from a hit using \(f>25\), or test the far field for a graph and bracket along a logistic direction. Refine several brackets further for a constant amplitude. Estimate normals by displaced roots in a random frame, sometimes first learning a less tangent direction from local signed moments. Inspect singular values and re-estimate transverse components for a retained small plane. Test a projected interior candidate and rescalings; do not assert it is a star center. |
| `jumps.py`, `rareis.py` main | Use the detected plane or ambient space. Test a quadratic prior from axial and pair-direction roots; otherwise fit a kernel radius or graph threshold when possible. Integrate phase-subtracted background on fresh Gaussian points. Use polar or line sampling with a fitted step and randomized correction in both the band and complement. For some shifted quadratics, base rays at the Gaussian (possibly tilted) mean and use both radial crossings of the proxy. Low-dimensional charts use defensive histograms; a high-dimensional rare polar route can use a cheap angular frame and stratified selection in its cumulative proposal weights. Cheap control means use line/ray integration or characteristic-function inversion. An untrusted rare chart can use a defensive Gaussian mixture fitted to exact-label conditional proposals. |
| `smooth.py`, `active.py`, `quadcontrol.py` | Take forward differences and a gradient singular basis. Probe derivative contrasts on lines and re-estimate the plane from two-sided gradient differences when indicated. Try a kernel slice or fitted hinge, pulse, or dome sections, with targeted queries to refine some fits. Test the ambient residual on fresh pairs for spread and complement antithesis. Integrate the predictor analytically or by cheap low-dimensional quadrature. Correct in the full space, possibly with Gaussian widening in active directions and its density ratio. With an unsuitable slice, try a rectified quadratic from a measured Hessian and held-out prediction tests; otherwise use rotated Hermite blocks or the ordinary rotated rule. |
| `options.py`, `payoff.py` | Estimate a positive-payoff direction from finite differences, discarding stencils that cross zero. High-line probes choose between a positive-set importance proposal and a line rule. In the likely call regime try a log-payoff control with a symmetric Hessian fit and tapered low-degree corrections. Integrate it by its Gaussian line formula, and correct in the ambient space; residual sampling can use a predicted cutoff and a defensive full-line component. Otherwise use an integrated piecewise cubic line control with stratified residuals. The digital route uses a logistic direction, displaced-bracket normals when available, and a fitted root prior. It corrects the bracket and its complement as in R3. |
| Fallbacks | A failed fit, absent contrast, excessive center shift, lack of positive stencils, or insufficient budget for a proposal leads to a less structured estimator. The final safeguard below is unchanged. |

For the common jump split, ambiguous pilot contrasts can soften
the phase weight used in integration; the binary contrast still
locates brackets. The complementary background always subtracts
the exact same fitted phase term. On Gaussian-origin quadratic
charts a pilot covariance can also give weight to a correction of
that background on the phase queries, using the inverse tilt.
On curved large planes the radius kernel can include angular
features from the tangential parts of the measured normals; a
held-out radius loss decides whether those features are retained.
For smooth data, high-point curvature probes can recover a narrow
plane when the original singular spectrum is inconclusive. A
strongly decreasing radial dependence can use `polar.py` with a
one-dimensional spline control in chi-radius probability. A fitted
quadratic envelope may contain two active pieces and then uses
piecewise Gaussian moments as its cheap control integrand.
All these alternatives still go through the final safeguard.

The provisional `error_bound` is deliberately not reported by the program.
No tolerance, covariance eigengap, root count, correct orientation,
or observation of a true function decomposition is presupposed.

**The final rule.** `audit.py` and `design.py` implement this part. Before
the reserve, use the first \(n_P-2m_v\) nominal pilot replies to fit a
quadratic \(q\), where \(m_v=\lfloor n_P/6\rfloor\). Use orthonormal multivariate Hermites of degree at most two,
including \((z_i^2-1)/\sqrt{2}\) and \(z_i z_j\) for \(i<j\). Rescale
the nonconstant coefficient vector to Euclidean norm at most six.
Use the remaining nominal replies as \(m_v\) independent pairs to
choose between its nonconstant part and zero by the sign of the
paired loss below. Keep the intercept in either case.
Let \(g\) and \(H\) be the linear vector and Hessian of the retained
quadratic. If the coefficient norm is at least \(10^{-9}\) and the leading
three eigenvalues of \(gg^\top+H^2\) carry at least \(69\%\) of
its trace, use the descending eigenbasis for \(V\). Let \(r\le3\)
be the smallest prefix count carrying at least \(72\%\) of the
trace (or 3 if none does). Otherwise use \(V=I_d,r=0\). Let
\[
 L=\min\!\left(8,\frac{39.875}{\max_i\sum_j |V_{ij}|}\right),\quad
 b_L=\Phi(-L),\qquad
 z(u)=V\,\Phi^{-1}\!\bigl(b_L+(1-2b_L)u\bigr)
\]
where the scalar map is applied coordinatewise. The support is inside the
query cube. Write \(\gamma'\) for this Gaussian conditioned on the
rotated box, and \(I'=\int f\,d\gamma'\). The product truncated normals
have mean zero and scalar variance
\(v_L=1-2L\varphi(L)/(1-2b_L)\). Thus \(q_0=\int q\,d\gamma'\)
is its constant coefficient plus \((v_L-1)/\sqrt{2}\) times the sum of
its standardized diagonal coefficients. Set
\[
 G(u)=f(z(u))-q(z(u))+q_0 .
\]
Write \(h=\log_2 m\) and \(\ell=\lfloor h/(2d)\rfloor\).
Divide \([0,1]^d\) into Cartesian dyadic cells \(C\) with coordinate
depths \(\ell_j=\ell\), plus an extra
\(\max(0,\lfloor (h-d\ell-2)/(2r)\rfloor)\) for \(j\le r\)
when \(r>0\). All cells have equal probability. Each replicate
uses \(s=m/2^{\sum_j\ell_j}\) points in each cell. Independently
for each cube and each replicate, generate the grouped rule below,
then rescale into the cube. Use the same cell at matching row positions
of the two replicates. Let \(Y_i,Y'_i\), \(1\le i\le m\), denote the
resulting values of \(G\). Compute
\[
 \bar Y=\frac{\sum_i(Y_i+Y'_i)}{2m},\qquad
 D=\frac{\sum_i(Y_i-Y'_i)^2}{2m},\qquad
 R=\frac{5\sqrt D+F}{\sqrt{2m}} .
\]
Here \(F=55\) when the amplified rare route was triggered and \(F=0.4\)
otherwise. Return \(\widehat I=\min(\bar Y+R,\max(\bar Y-R,T))\).
The added term is a deterministic operational choice conditional on
the transcript; it is not a claimed confidence adjustment. The radius
floor decreases with \(N\). All \(n_A\) replies contribute to the
center as well as to \(D\); they are not an extra validation budget.

## R1. Finite variance and failure control without a structural oracle

**Families:** H3, C1, C2, C3, C4, C6, lv_call. The statement actually
holds on the larger class of measurable \(f\in L^2(\gamma_d)\); the
geometric estimates below specialize it to the families. It also
applies to R2 and R3. The radius in R1 is computed even on a fallback
or an incorrect initial route. Put
\[
 {\cal V}={1\over \#C}\sum_C\operatorname{Var}(G(U)\mid U\in C),
 \qquad
 {\cal B}={116{\cal V}+4F^2\over n_A}+4(I'-I)^2 .
\]
For **every** provisional history with finite \(T\), conditional
squared RMSE is at most \({\cal B}\). For \(t>0\) the conditional
probability of \(|\widehat I-I|\ge t\) is at most
\(\min(1,{\cal B}/t^2)\).

The audit's identification decision is whether to accept the provisional
structure's answer unchanged. Define harmful identification at tolerance
\(t\) as accepting \(T\) with \(|T-I|\ge t\). This event has the same
probability bound. No probability of exact recovery of the latent
coordinates is claimed: for example a constant graph may not specify
a unique three-dimensional plane. The failure definition is in
integration error, not in an arbitrary labeling of such coordinates.
The *output error* bound holds on rejected as well as accepted
transcripts. Integrating over all the histories gives
\(\mathbb E|\widehat I-I|^2\le\mathbb E{\cal B}\) and the corresponding
unconditional failure bound. Relative squared RMSE is obtained by
division by \(I^2\) when \(I\ne0\).

### Qualification of the fitted control

This check of a fitted model uses only replies already counted in
the nominal pilot. Let \(\nu_P\) be the nominal pilot law.
Conditional on the fitting prefix, put \(v_0=\operatorname{Var}_{\nu_P}f\)
and \(v_1=\operatorname{Var}_{\nu_P}(f-q)\) for the capped fit.
For a pair with differences \(\Delta f,\Delta q\), define
\(D_v=(\Delta q)^2/2-\Delta f\,\Delta q\). Keep the nonconstant
control only if its sample mean \(\bar D_v<0\).
This is half the difference of the squared pair losses
(corrected minus raw), so \(\mathbb E D_v=v_1-v_0\).

With \(R_P=39.875\sqrt d\) and \(Q_P=12R_P(1+\sqrt{2}R_P)\),
the capped Hermite gradient bound gives \(|\Delta q|\le Q_P\).
Thus \(\operatorname{Var}(D_v)\le \mathbb E D_v^2\le
M_P:=Q_P^4/2+4Q_P^2 v_0\), using
\((u-v)^2\le2u^2+2v^2\) and \(\mathbb E(\Delta f)^2=2v_0\).
The selected variance has regret \(v_{\rm sel}-\min(v_0,v_1)\)
at most \(|\bar D_v-(v_1-v_0)|\): reversing the order
requires an error at least as large as the variance gap.
Independence and Chebyshev give
\[
 \Pr\bigl(v_{\rm sel}-\min(v_0,v_1)\ge t
       \mid\text{fitting prefix}\bigr)
 \le \min(1,M_P/(m_v t^2)),\qquad t>0. \tag{8}
\]
Since \(v_0\le S_f^2/(1-\eta_P)\), the envelope has explicit
profile dependence. The rotated audit box lies in the pilot box,
so \(\mathcal V\le v_{\rm sel}/(1-\eta_d)\).
One may use \([\min(v_0,v_1)+t]/(1-\eta_d)\) in place of
\(\mathcal V\) in R1's failure bounds, adding (8) to their
probabilities. Equation (1) is valid regardless of selection.
The conservative \(M_P\) is not claimed to be small at \(N=2^{14}\).

### Observable radius from the matched replicates

The same computed \(D\) gives a further nonasymptotic statement
without extra calls. In a cell \(C\) let \(U,U'\) be independent
uniform points in the cell, and put
\[
 \mathcal W=\frac1{\#C}\sum_C
     \operatorname{Var}\bigl((G(U)-G(U'))^2/2\bigr).
\]
The variance of the internally used statistic \(D\) is at most
\(4\mathcal W/m\). Within each cell its rows use the independent
group nets of **both** replicates. Every group, including the
first in each replicate, uses its own row permutation. The same
product-gain proof therefore applies on the paired cell space.
Independence is between groups and cells, not between \(D\) and
the center estimate.

If \(b\ge |I'-I|\) is a deterministic bound, then for \(a,t,e>0\),
\[
 \Pr\!\left(|\widehat I-I|>R+b+a\sqrt{D+t+e}\right)
 \le \min\!\left(1,\,\frac{4}{n_A a^2}+
                   \frac{4\mathcal W}{m t^2}\right). \tag{9}
\]
Except on an event of probability \(4\mathcal W/(m t^2)\),
\(\mathcal V\le D+t\). Except on an event of probability
at most \(4/(n_A a^2)\), the center error is at most
\(a\sqrt{\mathcal V+e}\), by its R1 second moment and
\(\mathcal V/(\mathcal V+e)\le1\). Apply the pointwise projection
inequality on the intersection. In particular
\(a^2=4/(n_A\alpha)\) and \(t^2=4W_0/(m\delta)\) for a
positive bound \(W_0\ge\mathcal W\) give coverage
at least \(1-\alpha-\delta\).

For a payoff bound \(M_\square\) on the audit domain, put
\(\rho_\square=\sqrt d\,L\) and \(Q_\square=12\rho_\square(1+\sqrt2\rho_\square)\).
Then \(|G(U)-G(U')|\le 2M_\square+Q_\square\); one can take
\(W_0=(2M_\square+Q_\square)^4/16\) by the variance bound
for a variable in an interval. Sufficient \(M_\square\) values
are \(8+\alpha e^{\|w\|\rho_\square}\) for H3/C1,
\(8+a_{\rm rare}/p\) for amplified rare phases, \(8+\alpha\)
for C2/C6, \(8+\alpha\max(1,s_{\rm slope})(\rho_\square+5.5)\)
for C3/C4 (use 1 in C3), \(100e^{0.9\sqrt{T_{\rm exp}}\rho_\square}\)
for the call, and \(10e^{-rT_{\rm exp}}\) for the digital.
The \(b\) term can use (1) below. These envelopes can be loose.
This is a bound using class constants available to an analyst,
not a diagnostic asserted by the protocol. It concerns the same
projected estimate and needs only \(O(1)\) arithmetic after
recording the audit.

### Parameter bounds

Here are deterministic majorants for the inputs of R1. Let
\(S_f\ge \operatorname{sd}_{\gamma_d}(f)\). For the dimensions at issue
the following numbers are strictly less than one:
\[
 \eta_d=2d\,\Phi\bigl(-\min(8,39.875/\sqrt d)\bigr),\qquad
 \eta=1-(1-2b_L)^d\le\eta_d .
\]
By Cauchy-Schwarz on \(f-I\) and the centered indicator of the
truncation box,
\[
 |I'-I|^2\le S_f^2\,\frac{\eta}{1-\eta},\qquad
 {\cal V}\le \frac{(S_f+6)^2}{1-\eta}.
 \tag{1}
\]
Indeed, conditioning can bound the variance of either \(f\) or \(q\)
by the unconditioned centered second moment divided by \(1-\eta\);
also \(\operatorname{sd}_\gamma(q)\le6\). These inequalities are uniform
over the rotation and predictor estimates, not only over a good fit.
For a guaranteed bound a priori one may take \(F\le55\), and in the
families whose values never reach \(44.99\) take \(F=0.4\).

The following choices require no information at runtime. \(\alpha,a,w,
\varepsilon,s_{\rm slope},T_{\rm exp},r\) refer to the profile
parameters (not to the provisional estimate or the replicate size).

| Family | Sufficient \(S_f\) |
| --- | --- |
| H3, C1 | \(6+\alpha\min(e^{\|w\|^2/2},\,e^{3\|w\|^2/2}p^{1/4})\) |
| H3t, C1t, C5 | \(6+a\sqrt{(1-p)/p}\) |
| C2 | \(6+\alpha/2\) |
| C3 | \(6+\alpha(1+5.5)\) |
| C4 | \(6+\alpha s_{\rm slope}(1+5.5)\) |
| C6 | \(6+\alpha/2\) |
| lv_call | \(100\exp(0.81T_{\rm exp}/2)\) |
| lv_digital | \(10e^{-rT_{\rm exp}}\sqrt{p(1-p)}\), \(p=\Pr(S_T>K)\) |

For the first row use the exponential amplitude's second and fourth
moments and Cauchy-Schwarz on the support indicator. For C2 and C6,
the nonnegative structured term is bounded by \(\alpha\), so its
standard deviation is at most \(\alpha/2\). For C3 and C4 use
\(0\le S\le\alpha\max(1,s_{\rm slope})(|x_1|+5.5)\) and the
triangle inequality in \(L^2\). The background's centered norm is
at most six. For a call, discard the strike for an upper bound;
conditional on the past, the second moment of the discounted asset
multiplier is \(e^{\sigma_j^2\Delta t}\). Iterating conditional
expectations bounds the discounted asset's second moment by
\(100^2 e^{0.81 T_{\rm exp}}\). The digital second moment follows from
the Bernoulli payoff. In all synthetic cases \(I\ge 1\), with \(I\ge
1.5\) in the amplified rare cases. For the digital \(I=10e^{-rT}p\).
For a fully parametric (very conservative) positive call denominator,
let \(b=(\log(1.5)+0.405T_{\rm exp}+1)/(0.08\sqrt{dT_{\rm exp}})\).
On the event \(y_j>b\) for every \(j\), the discounted payoff exceeds
\(100e^{-rT_{\rm exp}}(1.5e-1.35)\). Thus that number times
\(\Phi(-b)^d\) is a positive lower bound. The same event gives a
positive lower bound on \(p\) for the digital; sufficiently negative
increments give a positive lower bound on \(1-p\). These elementary
bounds do not assume monotonicity along any learned direction.

For completeness, Cartesian refinement gives the following
within-cell estimates in addition to (1). They can be used even if
the selected plane intersects the true surface transversally.
Set \(\Delta=\sqrt d\,2^{-\ell}/\varphi(L)\), an upper bound on
the distance between the images of two points in one cube, and
\(L_q=6(1+\sqrt{2d}\,L)\), a Lipschitz bound for the quadratic
there. The gradient bound for \(q\) follows by writing the
quadratic as \(b\cdot z+\tfrac12z^\top H z+c\); its coefficient cap
gives \(|b|\le6\) and \(\|H\|_{\rm F}\le6\sqrt{2}\).
If \(f\) is \(L_f\)-Lipschitz on this box, then
\[
 {\cal V}\le \tfrac12(L_f+L_q)^2\Delta^2.
 \tag{2}
\]
We may use, respectively, \(4+2\alpha(1+11)/0.1\) (C2),
\(4+\alpha\sqrt{50}\) (C3),
\(4+\alpha s_{\rm slope}\sqrt{50}\) (C4), and
\(4+\alpha\sqrt{50}/(\varepsilon\sqrt e)\) (C6).
For C2 differentiate the radial gauge on the two smooth pieces and
use continuity at the center and boundary; the gauge
\(\rho(x)=|x-c|/R((x-c)/|x-c|)\) is \((1+11)/0.1\)-Lipschitz.
For C6 maximize \(t e^{-t^2/2}\) at \(t=1\).

For a jump \(f=B+A(z)1_E\), let \(L_* \) bound the Lipschitz constants
on the box of \(B-q\) plus \(A\), and \(A_*\) bound the absolute
amplitude there. If a level function \(\rho\) has boundary
\(\rho=0\) and Lipschitz constant \(L_\rho\) on the box, then
\[
 {\cal V}\le L_*^2\Delta^2+
 A_*^2\min\bigl(1,\gamma_d\{|\rho|\le L_\rho\Delta\}/(1-\eta)\bigr).
 \tag{3}
\]
For instance take \(A_*=\alpha e^{\|w\|\sqrt d L}\),
\(L_*=4+L_q+\|w\|A_*\) for H3/C1; for a constant amplified
amplitude take \(A_*=a/p\), \(L_*=4+L_q\).
For C5 the level is \(x_1-h(v)\), \(L_\rho=\sqrt{50}\), and the
unconditional slab probability is at most \(2L_\rho\Delta/\sqrt{2\pi}\),
by the independent standard normal \(x_1\).

For C1/C1t use the star gauge above minus one. For H3/H3t
use \(\rho=\|A^{1/2}(x-m)\|-1\); for this paragraph \(A\) is
the ellipse matrix. Its Lipschitz constant is \(1/R_{\min}\).
The ellipsoidal radii satisfy
\[
 R_{\min}\ge (p/c_k)^{1/k}/3,\qquad
 R_{\max}\le3\left(|m|+\sqrt{k/(1-p)}\right),\quad
 c_k=\frac{1}{2^{k/2}\Gamma(1+k/2)} .
\]
The first bound uses Gaussian density at most \((2\pi)^{-k/2}\) and
condition number nine. For the second, the event contains a centered
ball of radius \((R_{\min}-|m|)^+\), whose mass is at least
\(1-k/(R_{\min}-|m|)^2\) when the denominator is positive.
For either closed shape, write \(\delta=L_\rho\Delta\).
If \(\delta<1\), the radial slab at its actual center has thickness
at most \(2R_{\max}\delta\), with radius at most \(2R_{\max}\).
Its probability is at most
\[
 \min\bigl(1,\,2R_{\max}\delta\, M_k\,e^{2|c|R_{\max}}\bigr),\quad
 M_k=\max_{r\ge0}
 \frac{2^{1-k/2}}{\Gamma(k/2)}r^{k-1}e^{-r^2/2}.
\]
For \(\delta\ge1\) use one. The formula follows from polar
integration of a centered Gaussian and the density ratio of its
translation. In particular, this bound depends on \(k\) and \(p\)
but is valid with no access to the actual center or projection.

For both options, on the box let
\[
 b_j=1+2.5(0.9\Delta t+\sqrt{\Delta t}\sqrt d\,L),\quad
 D_0=0,\quad D_{j+1}=b_jD_j+0.9\sqrt{\Delta t}.
\]
The gradient norm of the terminal log price \(x_d\) is at most \(D_d\), by differentiating
one step. For the call use
\(L_f=100 e^{0.9\sqrt{T_{\rm exp}}\sqrt d L}D_d\) in (2);
the bound on \(x_m-rT-x_0\) follows from Cauchy-Schwarz on the
path increments. For the digital use \(D_d\) as \(L_\rho\) in
(3), with \(L_*=L_q\) and \(A_*=10e^{-rT_{\rm exp}}\).
Conditioning on all intrinsic increments except the last,
the unconditional slab probability for \(\rho=x_m-\log K\)
is at most \(2D_d\Delta/(0.08\sqrt{\Delta t}\sqrt{2\pi})\).
This is an analysis conditioning only, not a claim that the
program finds the last direction. Bounds (1)--(3) include the
tail bias and can be combined by taking the minimum for \(\mathcal V\).
The Cartesian bound is primarily a scaling statement:
\(\ell=0\) in the evaluation range, and it should not be used to
predict the observed accuracy at those budgets.

### Dependence on the pilot's projection

The anisotropic cells give a bound with a separate subspace error
term. For a coordinate of depth \(\ell_j\), let \(\nu_j\) be the
average conditional variance over its \(J=2^{\ell_j}\) equal
truncated-Gaussian quantile intervals. It is nonrandom conditional
on the pilot and can be written without integration:
\[
 \nu_j=v_L-\frac1J\sum_{i=0}^{J-1}
   \left(\frac{\varphi(z_i)-\varphi(z_{i+1})}
                    {(1-2b_L)/J}\right)^2,\qquad
 z_i=\Phi^{-1}\!\left(b_L+(1-2b_L)i/J\right).
\]
This is the variance decomposition across intervals; the mean
on each interval follows from \(-\varphi'(z)=z\varphi(z)\).
Thus \(\nu_j\le v_L\le1\), and also
\(\nu_j\le 2^{-2\ell_j}/(4\varphi(L)^2)\) by the interval
length bound. Using the exact \(\nu_j\) is much tighter for the
small depth used by the evaluation.

For the unknown true structural projection \(P\) put
\[
 E_P=\sum_{j=1}^d \nu_j\|PV_j\|^2,\qquad
 E_P\le \min\left(v_L k,\ 
       \sum_{j\le r}\nu_j+v_L\sum_{j>r}\|PV_j\|^2\right).
 \tag{10}
\]
Here \(V_j\) is column \(j\) of the **estimated** basis.
For two independent points in one cell, the coordinate
differences are centered and independent within that cell.
Expansion of the squared projection therefore gives
mean squared displacement \(2E_P\) averaged over cells.
Consequently a Lipschitz structured term \(S=\tilde S(Pz)\)
has within-cell variance at most \(L_S^2 E_P\), where the
profile-specific \(L_S\) can be taken as \(L_f-4\) in (2).
For \(G=f-q+q_0\), the inequality is
\(\mathcal V\le 2\mathcal V_{B-q}+2L_S^2 E_P\), with
\(\mathcal V_{B-q}\le 144/(1-\eta)\). This applies to all
of C2/C3/C4/C6. The subspace loss in (10) is not presumed
small, even on a transcript selecting \(r=3\). If it is
large, (1), (2), and the observed-radius bound remain valid.

For jump profiles, split according to whether the projected
displacement is at most \(u>0\). The disagreement probability
in the pair proof of (3) is then at most
\[
 \min\left(1,\ \gamma_d\{|\rho|\le L_\rho u\}/(1-\eta)
                  +2 E_P/u^2\right).
\]
The first term is the level slab using the actual geometry;
the second is Markov on the exact conditional projection
energy. This bound accounts for the missing directions,
without identifying a latent center or knowing \(P\).
The dimension-blind bounds and the calibrated diagnostic
still apply if the pilot does not recover an informative plane.

### Proof of the finite-sample rule

**One group.** View \(s=2^h\) point indices as binary vectors of
length \(h\). The first digit matrix in a group is the identity
and the second reverses the order of its rows. If there is a
third coordinate its row \(i\), column \(j\) is
\(\binom{j}{i}\bmod2\), with zero-based indices. Specifying leading
digits of total count \(h\) specifies exactly one point.
To see this, the identity and reversal fix the two ends of the
index, and the remaining leading Pascal rows are restricted to
a consecutive interval of columns. For \(c\) remaining columns
beginning at \(a\), the identity
\(\binom{a+j}{i}=\sum_k\binom a{i-k}\binom jk\) factors the
\(c\)-by-\(c\) matrix into lower and upper triangular matrices
with unit diagonal. Thus it is invertible also over \(\mathbb F_2\).

Each coordinate gets its own independent random unit lower
triangular binary scramble and uniform binary shift. Extra
digits beyond the index length are independent linear rows;
the implementation generates 50 bits and jitters below that
resolution. Every point is uniform. For two fixed distinct
indices in one coordinate, if they share \(a\) leading original
digits, their common prefix after scrambling is uniform,
their next digits are opposite, and all following bits in the two
points are independent uniform bits. For a difference vector,
the bit at its first nonzero position is unchanged by the unit
diagonal; at each later row its coefficient is a fresh fair bit.
The independent shift makes the first member uniform independently
of the digit differences. The extra jitter gives the same law
below 50 bits, since a distinct pair in that coordinate differs
among its first \(h\) bits. We use the analysis for \(h\le50\).

For a normalized mean-zero binary Haar wavelet of level \(l\),
the two-point multiplier conditional on this common prefix
length is \(2\,1_{a\ge l+1}-1_{a\ge l}\). Distinct wavelets
have zero cross moment: if their supports differ at the same
level simultaneous activation either has measure zero or the
two signs are conditionally centered; at distinct levels the
finer sign has conditional mean zero on the coarser prefixes.
For a tensor of \(v\) nonconstant Haar factors with sum \(j\)
of levels, expand the product of these multipliers. The number
of ordered pairs, including the diagonal, per point sharing
prescribed prefixes of total length \(l\) is \(P(l)=2^{(h-l)^+}\).
Consequently the one-group Haar gains for \(v=1,2,3\) are
\[
 2P(j+1)-P(j),\quad
 4P(j+2)-4P(j+1)+P(j),\quad
 8P(j+3)-12P(j+2)+6P(j+1)-P(j).
\]
They belong to \(\{0,1,2,4\}\): substitute \(P(j)=1\) for
\(j\ge h\); otherwise use \(P(j)=2P(j+1)\).

**Groups, cells, and closure.** Independent uniform permutations
of the groups' rows precede their combination (a common
permutation of all rows is immaterial). For a fixed pair of
distinct row positions, a group with gain \(g\) has mean
off-diagonal multiplier \((g-1)/(s-1)\).
One may also uniformly permute the first group for the proof:
common relabeling and the uniform independent other permutations
do not change the distribution of the average. For an active
set \(J\ne\varnothing\) of groups, multiply their multipliers.
The full gain is
\[
 1+(s-1)\prod_{j\in J}\frac{g_j-1}{s-1}.
\]
For \(s\ge4\) it is at most four, and with at least two active
groups it is at most \(1+9/(s-1)\). Indeed each factor in
absolute value is at most \(3/(s-1)\le1\); use one or two
such factors. The case of constant factors needs no multiplier.
For a finite Haar expansion the squared error integral is
the sum of squared coefficients times their gains divided by
\(s\). This follows by expanding the square of the point average,
using one-point orthogonality for equal row indices and the
calculated pair moments for distinct indices. For \(L^2\) integrands,
take the conditional expectations on successively finer dyadic
partitions. The step functions are dense in \(L^2\) (continuous
functions on the cube are dense and are approximated uniformly
by dyadic averages). The point average is continuous for this
limit in \(L^2\) by Jensen and the uniform marginal at every
row. Independent cells give variance at most \(4\mathcal V/m\).
Equivalently one can normalize each cell's Haar tags by
\(\sqrt{\#C}\) and give the entire replicate a dummy uniform
row permutation. The resulting off-diagonal multiplier for
one cell's tag is \((g-1)/(m-1)\); tags in different cells are
uncorrelated. This is the form used by `HaarLaw` in Lean.

**Matching the two replicates.** \(\bar Y\) is centered at
\(I'\); independence gives \(\mathbb E(\bar Y-I')^2\le
4\mathcal V/(2m)\). For each row, the two laws are the same
uniform law in the row's cell and are independent, so half
the expected squared difference equals the variance in that
cell. Thus \(\mathbb ED=\mathcal V\); the within-replicate
dependencies are allowed. This equality is not the assertion
that the realized \(D\) equals the variance.
The projection gives
\(|\widehat I-I|\le|\bar Y-I'|+5\sqrt{D/n_A}+F/\sqrt{n_A}+|I'-I|\).
Square and use \((u+v+w+x)^2\le4(u^2+v^2+w^2+x^2)\).
Integrating yields \(4(4+25)\mathcal V/n_A+4F^2/n_A+4(I'-I)^2\).
Apply Markov to this squared error. On harmful acceptance the
output equals the provisional estimate, proving the decision bound.
Equations (2) and (3) follow again from the independent pair
formula for cell variance. In (3), disagreement puts both
points in the slab, and the difference of the two function
values is bounded by \(L_*\Delta+A_*1_{\rm disagree}\).

### Cost and comparison

Total queries are at most \(N\), including the following:

| Stage | Query accounting |
| --- | --- |
| Initial probes | \(n_P+1+2\lfloor n_P/3\rfloor\) |
| Jump discovery | 72 or 96 rays. Nonrare: five new scan points per ray and at most 12 bisection points per kept ray. Rare: at most one initial test along each ray, one repeated base, one center trial, 13 bisections per ray and 17 extra at up to eight surviving brackets. |
| Structure fitting | Up to seven displacement bisections in \(d\) coordinates for each of up to 12 normals. The initial far-field and local-moment screens add at most 832 and \(8(2d+14)\) queries respectively. Transverse refinement uses 12 midpoint and two orientation tests per selected site and 12 per displaced coordinate. Quadratic chart tests use two axes per coordinate, two directions per validation ray, and budget-limited pair tests. A Hessian stencil uses \(1+2d+d(d-1)/2\) calls. Slice fitting includes up to 20 derivative-contrast lines, at most 1,776 basic kernel slice replies or budgeted analytic sections, at most 1,536 additional ambient fit replies and 256 validation replies. A forward stencil costs \(d\) calls per known base. Option positive-line probes cost 256; log-control fitting uses up to 1,152 extra replies plus at most 256 validation replies. |
| Provisional sampling | Background plus fitted chart, rotated ordinary blocks, importance mixture, or line controls consume only the unspent part of \(N-n_A\); count two additional correction queries per line when used. The digital schedule and cost are given in R3. |
| Final rule | Exactly \(n_A\) calls. Neither the new quadratic fit nor its analytic moment uses oracle calls. |

For auxiliary work let \(q_d=1+2d+d(d-1)/2\). Ridge fits with
\(b\) rows and \(q\) columns cost at most \(O(bq^2+q^3)\)
arithmetic and \(O(bq+q^2)\) storage, or solve a smaller dual
system when used. Rotations/covariances use dense linear algebra.
With at most \(C\) kernel centers, training costs
\(O(C^3+C^2d)\) and control evaluation on \(M\) cheap nodes
costs \(O(MCd)\); evaluations are blocked. Line splines and
bisection updates are bounded work per knot per line, and
output-point transforms use at most \(O(Nd^2)\) arithmetic.
The final rule has additional dense work
\(O(n_P q_d^2+q_d^3+n_A d^2 + d(n_A+2^{\sum_j\ell_j}h^2))\)
and peak storage \(O(n_Pq_d+q_d^2+n_A d)\) with fixed digit
precision. This includes the work of generating the cell nets,
and serialized oracle batches are at most the stated maximum.
These are upper bounds, not claims of equal cost to the reference.

All seven R1 comparisons use **[B-GPCA], Profiles §0** on the
same \(N\). On A, treating the family name as irrelevant is natural
also for GPCA, so we claim equality, not an improvement for naming.
On B, the dimension-independent variance multiplier and the
identification bounds improve the dimension and decision dependence.
There is a reserve fraction, a factor from projection, and the
explicit truncation term, so the overall comparison is a tradeoff.
We do not claim a pointwise improvement over the unknown actual
GPCA variance or a uniformly better asymptotic rate than \(o(1/n)\).
On C, the extra auxiliary
work is worse; the reserve changes the allocation but not the
budget. Family-specific distinctions:

| Family | Application and comparison of the error bounds |
| --- | --- |
| H3 | No dependence on knowing the quadratic or exact roots; (3) with the ellipsoid radius bounds. Does not reach the exact quadratic ceiling. |
| C1 | Handles even rejected radial charts and nonconvex sets; (3) uses the specified log-radius derivative without requiring that the estimated center be a star center. |
| C2 | (2) uses continuity across the whole radial boundary, not the recovery of an interior branch. |
| C3 | (2) holds even if the provisional rotation has no monotone direction in its first coordinate. No claim of the known-direction preintegration rate. |
| C4 | The max Lipschitz bound accounts for both internal and external kinks; there is no ordering hypothesis on \(h_1,h_2\). |
| C6 | (2) displays the narrow-scale cost through \(L_f=O(\varepsilon^{-1})\); no uniform mixed-derivative assumption of high order. |
| lv_call | The bound uses the true path's second moment, not constant volatility or a monotone learned direction. The finite-box derivative bound can be very large. |

All reference comparisons here concern the guarantees fixed in the
profiles, rather than asserting a new general theorem about Sobol'
rules. [B-GPCA] is the protocol instantiation of Xiao and Wang,
*Computational Economics* 54 (2019), pp. 343--366. Its comparison
line is the conditional \(L^2\) variance bound and \(o(1/n)\) in
Profiles §0, drawing on Owen's scrambled rules (SIAM J. Numer.
Anal. 34 (1997), 1884--1910; J. Complexity 14 (1998), 466--489).
A sharper comparison for binary digital nets is Z. Pan and A. B.
Owen, *The nonzero gain coefficients of Sobol's sequences are
always powers of two*, arXiv:2106.10534 (source version of
J. Complexity 75, 2023, 101700), Corollary 3. In a binary
digital \((t,h,d)\) net the gain for an active coordinate set \(u\)
is at most \(2^{t+|u|-1}\); taking the maximum gives \(2^{t+d-1}\).
This applies to the reference under its stated scramble-variance
equivalence. It still depends exponentially on dimension as a
worst-case guarantee, but at low \(d,t\) it can give a smaller
certificate than our rule after reservation. It is not a lower
bound on the actual reference variance.
No scrambled-net asymptotic result is assumed in the proof above.
The finite digit, covariance-product, and projection calculations
are given here; they should not be read as claiming invention of
Haar expansions, digital scrambles, or control variates.

## R2. Amplified rare-phase identification and error with a failed fit

**Families:** H3t, C1t, C5, with all the parameters and geometric
classes in their profiles. Identification does not use \(p\), the
amplitude, or any structure label as input. Given the initial
large-value gate, every observed \(f(z)>25\) is exactly an event
label. Write \(p_P=\Pr(Z\in E\mid Z\in[-39.875,39.875]^d)\),
\(\eta_P=\Pr(Z\notin[-39.875,39.875]^d)\).
The probability of missing the initial large-value route is at
most
\[
 (1-p_P)^{n_P}\le
 \left(1-\max(0,(p-\eta_P)/(1-\eta_P))\right)^{n_P}.
 \tag{4}
\]
If the structure chart is rejected or wrong after detection,
R1 controls the final error, including the event of incorrectly
accepting its answer. In R1 use \(S_f=6+a\sqrt{(1-p)/p}\),
\(I\ge1+a\), and the appropriate slab in (3). Thus the combined
probability of *either* missing the initial gate or accepting
an answer of relative error at least \(\epsilon\) is at most
\((1-p_P)^{n_P}+\mathbb E{\cal B}/(\epsilon I)^2\), capped at one.
The RMSE bound itself needs no gate-success assumption.

Proof of (4): \(B\in[-5,8]\), \(a/p\ge50\). All non-events
have value at most 8; all events have value at least 45 and the
large values have range at most 12. Thus any hit in the nominal
pilot portion suffices, and the nominal hit count is binomial.
Removing the cube complement can lose at most \(\eta_P\) of its
unconditional probability. This uses only the rare scaling, so
the same proof works for nonconvex star shapes and curved graphs.

There is also a separate bound for the structural decomposition
used after a successful hit and a retained bracket. Write
\(A=a/p\). If a retained bracket has endpoints of opposite
labels at distance \(b\), the amplitude difference
\(\widehat A=f(z_{\rm in})-f(z_{\rm out})\) differs from \(A\)
by at most \(4b\), by the directional bound on \(B\).
The median of such differences obeys the same bound with the
largest of the retained lengths. The radial bisection passes in
`find_jumps` give \(b\le(2.7\sqrt d+3)2^{-30}\);
the far-field graph brackets give \(b\le17\,2^{-29}\).
The actual phase-subtracted background has standard deviation
at most \(6+4b\sqrt{p(1-p)}\); this part of the estimator
does not pay an \(O(p^{-1/2})\) amplification. These inequalities
do not require a unique crossing of any of the brackets.
They do not by themselves guarantee that the radial or graph
proposal has captured the event mass. The residual in the
program samples both the fitted band and its complement with
the change-of-measure weights, and the safeguard controls any
remaining chart failure and numerical integration error.

Cost is the amplified-rare row of the algorithm/cost table plus
the same reserve. Relative to **[B-RAREIS], Profiles §0**:
A is improved by learning the large-jump trigger without a
family label and quantifying its miss probability; it does not
require mixing assumptions. B is a tradeoff: the background
part is bounded separately and we have explicit identification
control, but the uniform \(p^{-1/2}N^{-1/2}\) contribution
remains, with a larger worst-case constant. C is a tradeoff:
an accepted chart avoids a chain; on rejection a defensive
conditional mixture can still be used. Plane, root and histogram
fits can cost more than a single covariance fit. For H3t the
quadratic reconstruction is tested rather than assumed.
For C1t no convexity or single dominating point is invoked.
For C5 no monotone direction is furnished to the solver.
The comparison is to the defensive bound in the profiles,
whose implementation is based on Au and Beck (1999), pCN
(Cotter, Roberts, Stuart and White, 2013), and the defensive
mix literature cited there. None of their mixing or
large-deviation results is used as a hypothesis.

## R3. Digital residual correction even with a wrong root model

**Family:** lv_digital in its entirety. Write
\(A=10e^{-rT_{\rm exp}}\), \(p=\Pr(S_T>K)\). The pilot
recognizes two different levels if both are present. The probability
of missing this detection is at most
\[
 (1-p_P)^{n_P}+p_P^{n_P},
 \tag{5}
\]
with \(p_P\) the payoff probability in the nominal pilot cube.
The bound is a union bound on the two constant histories.
Direction estimation can be ill-conditioned; the rule below
does not require a correct recovered direction, and R1 covers
falling back without one.

In the digital route use \(n_{\rm tr}=64\) (48 in larger dimension)
training lines plus the optional normal stencils. Let \(w\) be
one outer point in the learned orthogonal complement and \(t\)
its independent Gaussian coordinate along the learned direction.
Probe at two adaptive bracket endpoints, and do a budgeted
number \(j\) of bisections. This supplies \(l\le h\), whether or
not the original probes truly bracketed a single jump. Let
\(b=\Phi(h)-\Phi(l)\), and let \(g(t)=1_{\{t>h\}}\).
Take independent conditional draws \(T_b\) in \([l,h]\) and
\(T_o\) in its complement by Gaussian CDF arithmetic. Omitting
the terms of zero weight, the formula for the line estimate is
\[
 M(w)= A(1-\Phi(h))
        + A b\,1_{\{S_T(w+T_b v)>K\}}
        + A(1-b)\big(1_{\{S_T(w+T_o v)>K\}}-g(T_o)\big).
 \tag{6}
\]
Let \(\epsilon_o\) be the conditional probability of disagreement
with \(g\) outside the bracket. Conditional on the probes and
outer point, its mean is the exact Gaussian line integral,
and its variance is at most
\[
 A^2\bigl(b^2/4+(1-b)^2\epsilon_o\bigr).
 \tag{7}
\]
The proof is just partitioning the integral of the indicator
minus the step into two strata. In the inner stratum the
residual is Bernoulli, with variance at most \(1/4\).
In the outer stratum the squared signed residual is exactly
the disagreement indicator. Independence gives the sum.
In particular there is no term for assumed bisection
success, missed roots, or a globally monotone terminal map.
Additional crossings contribute to \(\epsilon_o\) and may
increase variance, but do not create bias in (6).
The outer Sobol' block, antithetic pairing, and a fitted
quadratic control are provisional. R1 is the finite-\(N\)
bound for the actual projected output, with the digital values
of \(S_f,L_\rho,A_*\) above. The bound for the union of
missed digital detection and harmful acceptance follows by
adding (5) and the R1 failure probability. These conclusions
are valid on the nonmonotone members of the full local-volatility
class.

The optional direction stencils use at most ten lines, 12
binary searches per line before their displaced tests, and
at most \(7d+1\) extra tests per selected line. The root model
uses ten queries on each of the 48 or 64 training lines.
Main digital lines cost \(j+4\) each, including the two outside
endpoints and both correction points. \(j\) is chosen from
7, 7, 6, 6, 5, 4 based on the available budget; the program
never spends the reserve on them.
Relative to **[B-TAILPRE], Profiles §0**, A improves by removing
the assumption of a correct line root count and quantifying
the plateau detection risk. B is a tradeoff: eliminates the
uncontrolled line bias on a missed jump, while (7) permits large
variance on a poor direction and the final uniform bound pays
for a safeguard. C is a tradeoff: line cost is smaller than
the 38-query successful binary-line cost of the reference, but
we use independent residual probes and the reserve. The exact
preintegration comparison is Liu and Owen, *SIAM J. Numer.
Anal.* 61 (2023), 495--514, Theorem 3.2: for exact conditioning
over the first coordinate of the net, preintegration does not
increase its variance. It does not say that an approximate
single-root routine is unbiased on the nonmonotone part of this
class; it is not used to infer (6) or (7).

## Formalization map

`Theory/Pascal.lean` proves the consecutive Pascal-block identity.
`Theory/Collisions.lean` proves the prefix collision count from
equal occupied fibres and expands the three-coordinate gain.
`Theory/Net.lean` proves the small-group gains and bounds the
tensor and interaction gains. `Theory/Factory.lean` verifies
the two-point product moment from the independent group laws.
`Theory/Moments.lean`
derives the finite Haar-polynomial second moment from the
one- and two-point laws. `Theory/Spectrum.lean` transfers it to
the limiting grouped rule. The `HaarLaw` premises are the
digit-level moment law and the two \(L^2\) limits explicitly
constructed in the proof above, not a premise on the variance of
the rule or on accuracy of the structure estimate.
`Theory/Audit.lean` and `Theory/Certified.lean` derive the
replicate and diagnostic identities and the squared-error and
failure bounds. `Theory/Truncation.lean` proves the tail bias
inequality, `Theory/Cells.lean` the conditional variance and
projection-energy lemmas, and
`Theory/Selection.lean` the paired calibration bound (8).
`Theory/Coverage.lean` proves the observable radius bound (9).
`Theory/Routing.lean` formalizes exact amplified
label discrimination, high-value gate, and independent pilot miss probabilities.
The bounded Gaussian and geometric calculations explain admissible
values of the moment inputs on all the profiles. No claim is made
that floating-point fitting, the operating system, or the query
implementation has been verified in Lean.
