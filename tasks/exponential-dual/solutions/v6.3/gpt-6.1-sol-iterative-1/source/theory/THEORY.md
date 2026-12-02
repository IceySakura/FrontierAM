# Zero-degree-loss comparisons from Galerkin energy and interpolation

## 1. Scope and status

The principal result is an **unrestricted-PSD improvement of the
time-maximized comparison**, not a closure of the same-time open problem.
Complementary results remove the time maximum for the exponential on a
spectral-width subclass, and for phi1 on the entire PSD class.
All statements concern the ordinary Lanczos-FA iterate in exact real
arithmetic and the Euclidean norm.
There is no change of algorithm and no comparison with a best uniform
approximation.

Write

\[
 E_k(t;A,b)=\min_{\deg v<k}\|\exp(-tA)b-v(A)b\|_2.
\]

For every real symmetric PSD matrix \(A\), including singular matrices,
every \(b\), \(t>0\), and \(k\ge1\), the principal conclusion is

\[
 \boxed{\quad
 \|\exp(-tA)b-\operatorname{lan}_k\|_2
 \le \sqrt{1+\tfrac12t\|A\|_2}\,
           \max_{0\le s\le t}E_k(s;A,b).
 \quad}                                                     \tag{R3}
\]

This improves the reference prefactor's large-\(t\|A\|_2\) order from
\((t\|A\|_2)^2\) to \((t\|A\|_2)^{1/2}\), and eliminates both lost
polynomial degrees, for the **entire** matrix class in the problem.
The time maximum remains. A stronger integral statement is

\[
 \|\exp(-tA)b-\operatorname{lan}_k\|_2^2
 \le E_k(t;A,b)^2+
       {\|A\|_2\over2}\int_0^t E_k(s;A,b)^2\,ds.             \tag{R3i}
\]

Both follow from a general orthogonal Galerkin energy estimate, proved
below. Lean proves the maximum and norm-integral energy estimates and their application to the
actual power-series operator exponential and Krylov projector.
The latter theorem has no ODE solution or matrix-function error bound
as a hypothesis.
For phi1, the same coefficient gives an unrestricted same-time
comparison with the best Krylov approximation (R5b).

### Complementary same-time results

For every finite-dimensional real symmetric PSD matrix, including singular
matrices, every vector, every \(t>0\), and every \(k\ge1\), we prove

\[
 \boxed{\quad
 \|\exp(-tA)b-\operatorname{lan}_k\|_2
 \le \cosh\!\left({t(\beta-\alpha)\over2}\right)E_k(t;A,b)
 \quad}                                                     \tag{R1}
\]

whenever \(\sigma(A)\subseteq[\alpha,\beta]\), with
\(0\le\alpha\le\beta\). In particular one can take the extreme eigenvalues.
The statement is also valid for any real symmetric matrix if the interval is
allowed to extend below zero. The coefficient has no dependence on dimension
or spectral weights, and is invariant under scalar spectral shifts.

Here is the polynomial-prefactor consequence used as the principal subclass
result. For every \(D\ge1\), if

\[
                 t(\beta-\alpha)\le\log D,
\]

then

\[
 \boxed{\quad
 \|\exp(-tA)b-\operatorname{lan}_k\|_2
       \le {D+1\over2\sqrt D}\,E_k(t;A,b).
 \quad}                                                     \tag{R2}
\]

Two useful fully explicit specializations, with \(\eta=t\|A\|_2\), are

\[
\begin{split}
t(\beta-\alpha)\le2\log(k+1)
&\Longrightarrow\
\|\exp(-tA)b-\operatorname{lan}_k\|_2
\le {\,k+1+(k+1)^{-1}\over2}E_k(t;A,b)
\le {k+2\over2}E_k(t;A,b),                                  \tag{R2a}\\
t(\beta-\alpha)\le2\log(1+\eta)
&\Longrightarrow\
\|\exp(-tA)b-\operatorname{lan}_k\|_2
\le {\,1+\eta+(1+\eta)^{-1}\over2}E_k(t;A,b)
\le (1+\eta/2)E_k(t;A,b).                                  \tag{R2b}
\end{split}
\]

Thus the degree discount is \(c=0\), the comparison is at exactly the
requested time, and the factors in these subclasses are polynomial.
For a fixed spectral-width budget \(t(\beta-\alpha)\le B\), (R1) gives the
constant \(\cosh(B/2)\), for every dimension and every \(k\).
For example, a width budget of 2 gives the constant
\((e+e^{-1})/2<1.544\).

These subclasses are not invariance or exactness conditions. For example,
take \(t=1\), \(A=\sigma I+H\), with any \(\sigma\ge0\) and any PSD \(H\)
with spectrum in \([0,2]\). The theorem applies for every dimension,
arbitrarily many distinct eigenvalues, arbitrary \(b\), and every \(k\),
with the same constant below 1.544. The quantity \(t\|A\|_2\) is unbounded
in this example. General shifted reaction-diffusion operators are included.
The logarithmic-width classes also allow the width budget to grow with
\(k\) or \(\eta\).

There is deliberately **no claim that the coefficient of (R1) is optimal
for exponential Lanczos**, or that it is polynomial for unrestricted
spectral width. No matching lower bound is asserted.
Section 6 also gives the broader finite-iteration same-time regime
\(t(\beta-\alpha)\le k\), with polynomial coefficient
\(\sqrt{1+t(\beta-\alpha)/2}\) (R6).

## 2. The unrestricted Galerkin energy estimate

### Theorem R3-G

Let \(A\) be a bounded self-adjoint PSD operator on a real Hilbert space,
and let \(P\) be an orthogonal projector. Suppose
\(\langle x,Ax\rangle\le\rho\|x\|^2\) for every \(x\), with \(\rho\ge0\).
Let

\[
 u'=-Au+g(s),\qquad v'=-PAv+Pg(s),\qquad
 Pv=v,\qquad v(0)=Pu(0).
\]

For any \(t\ge0\), set
\(\zeta(s)=(I-P)u(s)\) and \(\xi(s)=Pu(s)-v(s)\).
Then

\[
 \|u(t)-v(t)\|^2
 \le\|\zeta(t)\|^2+\frac12\int_0^t
                     \langle\zeta(s),A\zeta(s)\rangle\,ds
 \le\|\zeta(t)\|^2+\frac{\rho}{2}\int_0^t\|\zeta(s)\|^2\,ds. \tag{13}
\]

In particular, if \(\|\zeta(s)\|\le M\) on \([0,t]\), where \(M\ge0\),

\[
                  \|u(t)-v(t)\|^2\le(1+\rho t/2)M^2.       \tag{14}
\]

Zero forcing \(g=0\) gives the exponential setting. Constant forcing
will give the phi1 consequence below. The source terms cancel in the
projected error equation; no source-dependent constant is introduced.
No regularity of a best-approximation polynomial is assumed.
The same conclusion holds if, at each \(s\), an arbitrary vector
\(w(s)\) in the range of \(P\) satisfies \(\|u(s)-w(s)\|\le M\);
the path \(w\) need not be differentiable or even continuous.

**Proof.**
The two error parts are orthogonal, so

\[
             \|u(s)-v(s)\|^2=\|\zeta(s)\|^2+\|\xi(s)\|^2.   \tag{15}
\]

As \(P\xi=\xi\), their equations give

\[
 \xi'=-PA(\xi+\zeta),\qquad
 {d\over ds}\|\xi\|^2
       =-2\langle\xi,A\xi\rangle-2\langle\xi,A\zeta\rangle. \tag{16}
\]

The crucial estimate uses positivity rather than bounding the coupling
by \(\|A\|\):

\[
\begin{split}
0&\le\langle\xi+\tfrac12\zeta,A(\xi+\tfrac12\zeta)\rangle\\
 &=\langle\xi,A\xi\rangle+\langle\xi,A\zeta\rangle
                          +\tfrac14\langle\zeta,A\zeta\rangle.
\end{split}
\]

Self-adjointness justifies the cross term. Thus (16) implies

\[
             {d\over ds}\|\xi\|^2
                      \le\tfrac12\langle\zeta,A\zeta\rangle
                      \le\tfrac{\rho}{2}\|\zeta\|^2.       \tag{17}
\]

Since \(\xi(0)=0\), integration and (15) prove (13), and (14) follows.
Alternatively, the scalar mean value theorem applied to
\(\|\xi(s)\|^2\), whose derivative is at most \(\rho M^2/2\),
proves (14) directly. This latter proof is the one formalized in Lean.

Finally, for every \(w\) in the range of \(P\), Pythagoras gives
\[
 \|u-w\|^2=\|(I-P)u\|^2+\|Pu-w\|^2\ge\|(I-P)u\|^2.
\]
This proves the arbitrary-comparison-path assertion. \(\square\)

### Application to Lanczos, including breakdown

Take \(S=\mathcal K_k(A,b)\), and let \(V\) be an orthonormal basis for
its actual dimension (which may be smaller than \(k\)). Put
\[
 P=VV^\mathsf T,\quad B=V^\mathsf TAV,\quad
 u(s)=e^{-sA}b,\quad v(s)=Ve^{-sB}V^\mathsf Tb.
\]
Equivalently,
\[
                   v(s)=P e^{-sPAP}P b.                    \tag{19}
\]
Indeed \((PAP)V=VB\), and induction gives
\((PAP)^mP=VB^mV^\mathsf T\) for all integers \(m\ge0\),
including \(m=0\). Applying the absolutely convergent exponential
series proves (19); the outside \(P\) acts as the identity on its
right-hand side. This is the projector form used by the formal
operator-exponential theorem.

Then \(P\) is self-adjoint and idempotent, and \(Pv=v\).
Term-by-term differentiation of the exponential power series gives
\(u'=-Au\) and \(v'=-PAv\); in finite dimensions this differentiation
is justified by uniform absolute convergence of the series and its
derivative on every compact time interval. Also \(v(0)=Pb\).
The compressed operator is PSD because
\(y^\mathsf TBy=(Vy)^\mathsf TA(Vy)\ge0\).
Thus this \(v(t)\) is precisely the basis-independent Lanczos-FA
iterate specified in the problem, not an alternative approximation.

For \(\rho=\|A\|_2\), Cauchy-Schwarz and the operator norm inequality
give \(\langle x,Ax\rangle\le\rho\|x\|^2\).
The best Euclidean approximation in \(S\) is \(Pu(s)\), so
\(\|\zeta(s)\|=E_k(s;A,b)\).
This quantity is continuous in \(s\), since \(P\) is fixed, and
therefore has a finite maximum on \([0,t]\).
Applying (13) and (14) proves (R3i) and (R3).
If \(b=0\), or the Krylov space is invariant because of early
breakdown, these definitions still apply and give the exact answer.
No separate nonbreakdown or invertibility assumption was used in this
energy argument.

### R5: extension to phi1 on the full PSD class

Define the ordinary Galerkin/Lanczos approximation and its best
Krylov error by
\[
\begin{split}
 \operatorname{lan}^{\varphi}_k(t)
    &=V\varphi_1(-tV^\mathsf TAV)V^\mathsf Tb,\\
 E^\varphi_k(s)&=\min_{\deg p<k}
       \|\varphi_1(-sA)b-p(A)b\|_2 .
\end{split}
\]
For every PSD \(A\), \(b\), \(t>0\), and \(k\ge1\),
\[
 \boxed{\quad
 \|\varphi_1(-tA)b-\operatorname{lan}^{\varphi}_k(t)\|_2
 \le\sqrt{1+t\|A\|_2/2}\,
                 \max_{0\le s\le t}E^\varphi_k(s).
 \quad}                                                     \tag{R5a}
\]
This has exactly the same unrestricted-spectrum factor and zero
degree loss as (R3). Singular matrices cause no difficulty.

**Proof.**
Apply Theorem R3-G with zero initial state and constant source \(g=b\).
The exponential power series, or direct termwise differentiation,
gives
\(u(s)=s\varphi_1(-sA)b\) and
\(v(s)=sV\varphi_1(-sV^\mathsf TAV)V^\mathsf Tb\).
Both are zero at \(s=0\) and satisfy the stated forced ODEs.
If \(M=\max_{0\le s\le t}E^\varphi_k(s)\), then
\(\|(I-P)u(s)\|=sE^\varphi_k(s)\le sM\le tM\).
Equation (14), divided by \(t^2>0\) and followed by a square root,
proves (R5a). Continuity at \(s=0\) follows from the phi1 power series,
so the maximum exists. This proof does not assert that phi1 is a
Stieltjes function. \(\square\)

**Stronger same-time form (R5b).** In fact, for this entire PSD class,
with no restriction on \(t\|A\|_2\),
\[
 \boxed{\quad
 \|\varphi_1(-tA)b-\operatorname{lan}^{\varphi}_k(t)\|_2
 \le\sqrt{1+t\|A\|_2/2}\,E^\varphi_k(t).
 \quad}                                                     \tag{R5b}
\]
Thus phi1 has a same-time, zero-degree-loss polynomial-factor
near-instance-optimality guarantee on the unrestricted PSD class.
This does not close the corresponding exponential question.

**Proof.**
Use the full cyclic Lanczos coordinates with alternating column
signs, as constructed in the proof of R6 below. The semigroup
coordinates \(h_j(r)\) in (22) are continuous and nonnegative for
every \(r\ge0\), with no cutoff on time.
For the zero-initial-state, constant-source solution
\(u(s)=s\varphi_1(-sA)b\), its coordinates are
\[
                         w_j(s)=\int_0^s h_j(r)\,dr.
\]
Each is nonnegative and nondecreasing. The best Krylov projection
error is the norm of coordinates with \(j\ge k\), so
\[
 \|(I-P)u(s)\|^2=\sum_{j\ge k}w_j(s)^2
                       \le\sum_{j\ge k}w_j(t)^2
                       =t^2E^\varphi_k(t)^2 .
\]
Apply (14) with \(M=tE^\varphi_k(t)\), and divide by \(t^2\).
Only the tail of \(s\varphi_1(-sA)b\) is asserted to be monotone;
monotonicity of the unscaled phi1 error is not needed. \(\square\)

The growth order is necessary for a \(c=0\) guarantee uniform over
all \(k\ge1\). On the two-point family of R4 below, put
\(p=1-\eta^{-1}\) and write
\(q(x)=\varphi_1(-x)\), so \(q(0)=1\),
\(q(1)=1-e^{-1}\), and \(0<q(\eta)<1\). The first Lanczos
iterate is \(q(1)b\), and
\[
\begin{split}
\|q(A)b-q(1)b\|^2
   &=p e^{-2}+\eta^{-1}(q(\eta)-q(1))^2,\\
\big(E^\varphi_1(1)\big)^2
   &=p\eta^{-1}(1-q(\eta))^2.
\end{split}
\]
Their ratio is at least \(e^{-1}\sqrt\eta\).
For \(\eta\ge2\), the upper coefficient in R5b is at most
\(\sqrt\eta\), giving matching growth within the absolute factor
\(e\). This is not a claim of an optimal leading constant or a
result about every fixed degree discount.

### R4: a matching growth-order lower bound, with its exact scope

The square-root growth in (R3) cannot be replaced by a smaller
growth order in a guarantee with \(c=0\) uniform over **all \(k\ge1\)**.
This is a statement about the time-maximized, zero-degree-loss theorem,
not a lower bound against every fixed degree discount or against a
theorem restricted to \(k\ge2\).

For every real \(\eta\ge2\), choose
\[
 t=1,\qquad A=\operatorname{diag}(0,\eta),\qquad
 b=(\sqrt{1-\eta^{-1}},\sqrt{\eta^{-1}}),\qquad k=1.
\]
Here \(\|b\|=1\), \(b^\mathsf TAb=1\), and the ordinary first
Lanczos iterate is \(e^{-1}b\). There is no breakdown: both spectral
weights are positive and the two eigenvalues are distinct.
Put \(p=1-\eta^{-1}\). Direct calculation gives
\[
\begin{split}
\|e^{-A}b-\operatorname{lan}_1\|^2
 &=p(1-e^{-1})^2+\eta^{-1}(e^{-\eta}-e^{-1})^2,\\
E_1(s;A,b)^2&=p\eta^{-1}(1-e^{-s\eta})^2.
\end{split}                                                \tag{18}
\]
The second identity is just the weighted variance of the two values
\(1,e^{-s\eta}\): the minimizing constant is
\(p+\eta^{-1}e^{-s\eta}\). It is increasing with \(s\ge0\), so its
maximum on \([0,1]\) occurs at 1. Consequently
\[
 {\|e^{-A}b-\operatorname{lan}_1\|
       \over\max_{0\le s\le1}E_1(s;A,b)}
 \ge { (1-e^{-1})\sqrt\eta\over1-e^{-\eta}}
 \ge (1-e^{-1})\sqrt\eta.                                  \tag{R4}
\]
The denominator is strictly positive. Since
\(\sqrt{1+\eta/2}\le\sqrt\eta\) for \(\eta\ge2\), the upper
and lower factors are within the absolute factor
\((1-e^{-1})^{-1}<1.583\) throughout this range.
Only the growth order for the stated \(c=0,\ k\ge1\) theorem is
claimed optimal; neither an optimal leading constant nor an
unrestricted same-time closure is claimed.

## 3. A finite-dimensional inequality

### Lemma R0

Let \(r,e,z,q\in\mathbb R^N\), let \(0<m\le M\), and suppose

\[
 r_i=q_i z_i,\qquad m\le q_i\le M,\qquad
                  \langle r-e,z\rangle=0.
\]

Then

\[
                 4mM\|r\|_2^2\le(m+M)^2\|e\|_2^2.          \tag{1}
\]

**Proof.**
Set \(Z=\|z\|_2^2\), \(R=\|r\|_2^2\), \(E=\|e\|_2^2\), and
\(B=\langle r,z\rangle=\langle e,z\rangle\).
The scalar inequality \((q_i-m)(M-q_i)\ge0\), multiplied by \(z_i^2\)
and summed, gives

\[
                   R\le (m+M)B-mMZ.                        \tag{2}
\]

Cauchy-Schwarz gives \(B^2\le EZ\).
If \(Z=0\), then \(r=0\) and the assertion follows.
Otherwise multiply (2) by \(4mMZ\) and use

\[
 4mMZ\{(m+M)B-mMZ\}\le(m+M)^2B^2,
\]

which is precisely the nonnegativity of
\(((m+M)B-2mMZ)^2\).
It follows that
\(4mMRZ\le(m+M)^2B^2\le(m+M)^2EZ\).
Cancel \(Z>0\). This proves (1). \(\square\)

The important point is the orthogonality to one residual direction \(z\),
not a uniform bound on \(r\) or on the function being approximated.

## 4. Lanczos and orthogonal polynomial identities

We give the reductions explicitly to specify all hypotheses used later.
If \(b=0\), both sides of (R1) vanish. If Lanczos breaks down before or at
step \(k\), its generated space is invariant under \(A\) and its functional
calculus is exact. In those cases define the iterate by that invariant
space, and again both sides vanish. Hence it suffices to consider

\[
          b\ne0,\qquad \dim\mathcal K_{k+1}(A,b)=k+1.         \tag{3}
\]

Let \(q_1=b/\|b\|_2\), and use the usual Lanczos recurrence with
positive subdiagonal coefficients \(\gamma_j\):

\[
 A q_j=\gamma_{j-1}q_{j-1}+a_jq_j+\gamma_jq_{j+1}.
\]

Put \(\pi_0(x)=1\) and let
\(\pi_j(x)=\det(xI-T_j)\). Expansion of a tridiagonal determinant gives

\[
 \pi_{j+1}(x)=(x-a_{j+1})\pi_j(x)-\gamma_j^2\pi_{j-1}(x).
\]

Induction with the Lanczos recurrence therefore proves

\[
 \pi_j(A)b=\|b\|_2(\gamma_1\cdots\gamma_j)q_{j+1},
                    \qquad 0\le j\le k.                   \tag{4}
\]

In particular

\[
                    \pi_k(A)b\perp\mathcal K_k(A,b).       \tag{5}
\]

The \(k\) eigenvalues \(\theta_1,\ldots,\theta_k\) of \(T_k\) are in
\([\alpha,\beta]\), by the Rayleigh quotient identity
\(y^\mathsf T T_k y=(Q_ky)^\mathsf T A(Q_ky)\).
They are distinct: an eigenvector of an irreducible symmetric tridiagonal
matrix is determined by its first component through its row equations,
and if that component vanishes then all components vanish. Each
eigenspace is thus at most one-dimensional; the spectral theorem makes
algebraic and geometric multiplicities equal.
Consequently

\[
                     \pi_k(x)=\prod_{j=1}^k(x-\theta_j).    \tag{6}
\]

Let \(p\) be the unique degree-\(<k\) interpolant of \(f(x)=e^{-tx}\)
at these distinct nodes. The spectral theorem for \(T_k\) gives
\(p(T_k)=f(T_k)\).
For every polynomial of degree \(<k\), the Lanczos recurrence also gives
the polynomial exactness identity

\[
             p(A)b=\|b\|_2 Q_kp(T_k)e_1.                   \tag{7}
\]

For completeness, powers \(0,\ldots,k-1\) satisfy this identity by
induction: a walk of length \(j<k\) from the first coordinate of a
tridiagonal matrix cannot have reached coordinate \(k+1\). Equivalently,
successive multiplication of the Lanczos recurrence has no boundary
term until degree \(k\). Linearity proves (7).
It follows that the ordinary, unmodified Lanczos-FA iterate is

\[
                         \operatorname{lan}_k=p(A)b.       \tag{8}
\]

These are the usual orthogonal-polynomial and interpolation descriptions
of Lanczos; no instance-optimality result is being assumed in (4)-(8).

## 5. Exponential interpolation remainder

For any \(x\in[\alpha,\beta]\) that is not an interpolation node, set

\[
 C_x={f(x)-p(x)\over\pi_k(x)}.
\]

The function \(g(s)=f(s)-p(s)-C_x\pi_k(s)\) has \(k+1\) distinct zeros
in the interval. Applying Rolle's theorem \(k\) times yields a point
\(\xi_x\in[\alpha,\beta]\) with \(g^{(k)}(\xi_x)=0\).
Since \(p^{(k)}=0\) and \(\pi_k^{(k)}=k!\), this says

\[
 f(x)-p(x)
    ={(-t)^k\over k!}e^{-t\xi_x}\pi_k(x).                  \tag{9}
\]

At an interpolation node both sides are zero, and any point of the
interval can be chosen as \(\xi_x\). Thus (9) holds at every spectral
point. The hypotheses used by Rolle are satisfied: the exponential is
infinitely differentiable, and the two other terms are polynomials.
This also proves the requisite interpolation-error formula directly.

For attribution of the explicit classical input used in Lean, this is
the Lagrange interpolation error formula in Stoer and Bulirsch,
*Introduction to Numerical Analysis*, 3rd edition, Springer, 2002,
section 2.1 (polynomial interpolation). Its general hypothesis is a \(C^k\) function on an interval,
\(k\) distinct interpolation nodes there, and its degree-\(<k\)
interpolant; its conclusion is
\(f(x)-p(x)=f^{(k)}(\xi_x)\prod_j(x-\theta_j)/k!\).
The preceding paragraph gives an independent proof of exactly the
specialization used here.

## 6. Proof of R1 and R2

Use an orthonormal eigenbasis of \(A\), and write the spectral
coordinates of \(b\) as \(b_i\), with eigenvalues \(\lambda_i\).
Neither distinct eigenvalues nor nonzero coordinates are required.
For any competitor polynomial \(v\) of degree \(<k\), define

\[
\begin{split}
r_i&=(e^{-t\lambda_i}-p(\lambda_i))b_i,\\
e_i&=(e^{-t\lambda_i}-v(\lambda_i))b_i,\\
z_i&={(-t)^k\over k!}\pi_k(\lambda_i)b_i,\qquad
q_i=e^{-t\xi_{\lambda_i}}.
\end{split}                                                \tag{10}
\]

Equation (9) gives \(r_i=q_i z_i\). Since \(t>0\),

\[
          m=e^{-t\beta}\le q_i\le M=e^{-t\alpha},\qquad m>0.
\]

Moreover \(r-e=(v-p)(A)b\), in these coordinates, and
\(\deg(v-p)<k\). By (5), \(r-e\) is orthogonal to \(z\).
Lemma R0 therefore applies and gives

\[
\|r\|_2^2\le
 { (e^{-t\alpha}+e^{-t\beta})^2
       \over4e^{-t\alpha}e^{-t\beta}}\|e\|_2^2.              \tag{11}
\]

The coefficient in (11) is exactly
\(\cosh^2(t(\beta-\alpha)/2)\). Taking nonnegative square roots and
using (8), then minimizing over \(v\), proves (R1).
The minimum exists because \(\mathcal K_k\) is a finite-dimensional,
therefore closed, linear subspace of Euclidean space.
Orthogonal changes of spectral basis preserve every norm and inner
product used above. This finishes all matrix, vector, and breakdown
cases.

For R2, put \(d=e^{t(\beta-\alpha)}=M/m\).
The assumption says \(1\le d\le D\), and

\[
 \cosh^2(t(\beta-\alpha)/2)={ (d+1)^2\over4d}
                  \le{(D+1)^2\over4D}.                   \tag{12}
\]

To check the last inequality without calculus, multiply by \(4dD>0\);
the difference of the resulting numerator expressions is
\((D-d)(Dd-1)\ge0\).
Taking square roots proves (R2).
Choosing \(D=(k+1)^2\) or \(D=(1+\eta)^2\) proves (R2a) and (R2b).
The final simpler coefficients follow respectively from
\((k+1)^{-1}\le1\) and \((1+\eta)^{-1}\le1\).

### R6: a polynomial-factor same-time regime up to width k

For every symmetric PSD \(A\), \(b\), \(t>0\), and integer \(k\ge1\),
if \(0\le\alpha\le\beta\), \(\sigma(A)\subseteq[\alpha,\beta]\), and
\(t(\beta-\alpha)\le k\), then
\[
 \boxed{\quad
 \|e^{-tA}b-\operatorname{lan}_k\|_2
 \le\sqrt{1+t(\beta-\alpha)/2}\,E_k(t;A,b).
 \quad}                                                     \tag{R6}
\]
In particular \(t\|A\|_2\le k\) suffices, including singular matrices.
This is a finite-\(k\), same-time comparison with no degree discount,
with coefficient at most \(\sqrt{1+k/2}\). It is not an unrestricted
closure: the scaled-width condition is essential to this proof.
For example, at \(k=100\) it covers width 100, whereas R2a covers
width \(2\log101\). At small width R1 can have the better coefficient;
the bounds can be used together.

**Proof for spectrum in \([0,\rho]\), with \(t\rho\le k\).**
The zero vector and invariant-space cases are exact, so consider the
full cyclic Lanczos space of dimension \(r>k\).
Continue the exact Lanczos process to an orthonormal basis of that
space; this continuation is used only in the analysis, not by the
algorithm. Alternating its column signs changes the full projected
Jacobi matrix to a symmetric tridiagonal \(J\) with nonpositive
off-diagonal entries. Its diagonal entries are Rayleigh quotients,
so lie in \([0,\rho]\). Therefore
\[
                          B=\rho I-J
\]
is entrywise nonnegative and tridiagonal. Index its coordinates by
\(j=0,\ldots,r-1\), with \(b=\|b\|e_0\) in this basis.
The exact solution coordinates are nonnegative and equal
\[
 h_j(s)=\|b\|e^{-\rho s}
          \sum_{m=0}^{\infty}\frac{s^m}{m!}(B^m)_{j0}.
                                                               \tag{22}
\]
This is the ordinary exponential power series, since
\(J=\rho I-B\). Products of nonnegative matrices are nonnegative.
Tridiagonality also gives \((B^m)_{j0}=0\) for \(m<j\):
each factor can change an index by at most one.
These two claims can equally be proved by induction on \(m\).

For every tail coordinate \(j\ge k\), all nonzero terms in (22)
have \(m\ge j\ge k\). Each scalar function
\[
 s\longmapsto e^{-\rho s}s^m
\]
is nondecreasing on \([0,t]\), because its derivative is
\(e^{-\rho s}s^{m-1}(m-\rho s)\ge0\) there.
The series converges absolutely, and its terms are nonnegative,
so termwise comparison yields \(0\le h_j(s)\le h_j(t)\) for
\(0\le s\le t\).
The orthogonal Krylov projection consists of the first \(k\)
coordinates. Consequently
\[
 E_k(s;A,b)^2=\sum_{j=k}^{r-1}h_j(s)^2
                  \le\sum_{j=k}^{r-1}h_j(t)^2=E_k(t;A,b)^2.
\]
Inserting this inequality in R3 proves R6 for \([0,\rho]\).

For the general interval, use \(H=A-\alpha I\), with
\(\rho=\beta-\alpha\). Binomial expansion of powers in both
directions gives \(\mathcal K_k(H,b)=\mathcal K_k(A,b)\).
The exact exponential, its compressed exponential, and the best
approximation error at time \(t\) are all multiplied by
\(e^{-t\alpha}\) on passing from \(H\) to \(A\).
Applying the proved result to \(H\), then multiplying by that
positive factor, proves the stated form. \(\square\)

## 7. Comparison with the reference

The reference is Druskin, Greenbaum and Knizhnerman, *Using nonorthogonal
Lanczos vectors in the computation of matrix functions*, SIAM J. Sci.
Comput. 19(1), 1998, 38-54, equation (45):

\[
 \|\exp(-tA)b-\operatorname{lan}_k\|_2
 \le3t^2\|A\|_2^2\max_{0\le s\le t}E_{k-2}(s;A,b).
\]

The comparison is for the same \(k\), norm, and ordinary Lanczos iterate.

| Aspect | Reference | Principal result R3 |
|---|---|---|
| Matrices | Symmetric PSD, possibly singular | Same, no spectral-width or gap restriction |
| Vector | Arbitrary | Arbitrary |
| Arithmetic and norm | Exact, Euclidean | Same |
| Time on the right | Maximum over \([0,t]\) | Same maximum; R3i also gives an integral version |
| Polynomial degree | \(<k-2\) | \(<k\), no discount |
| Factor | \(3\eta^2\) | \(\sqrt{1+\eta/2}\), at most \(1+\eta/4\) |
| Iteration range | Meaningful for \(k>2\) | Every \(k\ge1\) |

For the same \(k\ge3\), put \(M_j=\max_{0\le s\le t}E_j(s;A,b)\).
Besides the immediate inequality \(M_k\le M_{k-2}\), one has
\[
                         M_k\le\frac{\eta^2}{2}M_{k-2}.    \tag{20}
\]
Here is a proof, to cover the small-\(\eta\) comparison as well.
Let \(P_{k-2}\) be the orthogonal projector onto
\(\mathcal K_{k-2}\), and use
\[
 u(s)=b-sAb+A^2\int_0^s(s-r)u(r)\,dr.
\]
This identity follows by integrating \(u''=A^2u\) twice.
Replace \(u(r)\) inside the integral by \(P_{k-2}u(r)\).
The resulting vector is in \(\mathcal K_k\): its first two terms
are in that space and \(A^2\mathcal K_{k-2}\subseteq\mathcal K_k\).
The integrand is continuous and the finite-dimensional subspace is
closed, so the integral also has the stated membership. Its error
is at most
\(\|A\|^2\int_0^s(s-r)E_{k-2}(r)\,dr
\le\|A\|^2s^2M_{k-2}/2\).
Taking the maximum proves (20).

Thus R3, when converted to the reference's weaker comparison space,
gives
\[
 \|\exp(-tA)b-\operatorname{lan}_k\|_2
 \le\sqrt{1+\eta/2}\min\{1,\eta^2/2\}\,M_{k-2}.             \tag{21}
\]
Its coefficient is smaller than \(3\eta^2\) for every \(\eta>0\).
Indeed for \(0<\eta\le1\) it is at most
\(\sqrt{3/2}\,\eta^2/2<3\eta^2\); for \(\eta\ge1\) it is at most
\(\sqrt{3\eta/2}\le\sqrt{3/2}\,\eta^2<3\eta^2\).
For \(\eta=0\) both methods are exact.
This verifies an improvement for the same matrix class, time range,
iteration number, norm, and even the reference's original right-hand
comparison space, not merely a large-\(\eta\) tradeoff.

R3 is submitted as a **substantial improvement**: the same unrestricted
matrix class, a much lower prefactor order, and a stronger polynomial
comparison space. It does not remove the time maximum, so does not
claim closure of the unrestricted same-time question.

R1 is a complementary tradeoff: its unrestricted-width factor is exponential,
so it does **not** establish the requested unrestricted closure, and
does not uniformly dominate the reference. Its compensation is the
same-time comparison and elimination of both lost degrees.
R2 is a polynomial-factor near-instance-optimality result on
an explicitly described spectral subclass of unbounded dimension,
unbounded \(t\|A\|_2\), and nontrivial Lanczos error. It is submitted
as a **subclass improvement**. The unrestricted-width
problem remains open here.
R6 enlarges the same-time polynomial-factor regime to scaled width
at most \(k\), with coefficient at most \(\sqrt{1+k/2}\), while
retaining the same norm, iterate, and zero degree discount. It is
an additional subclass improvement, not an asymptotic \(k\to\infty\)
statement.

This is not a uniform approximation argument in disguise.
For example take \(k=1\),
\(A=\operatorname{diag}(0,1,2)\) and \(b=(1,\varepsilon,\varepsilon)\),
with \(t>0\) fixed and \(\varepsilon>0\).
The constant competitor \(v=1\) shows
\(E_1(t;A,b)\le\sqrt2\,\varepsilon\), whereas the best constant
uniform error on \([0,2]\) is \((1-e^{-2t})/2\), independent of
\(\varepsilon\). Also \(b\) has support on three distinct eigenvalues,
so this example is not an invariant one-dimensional exactness case.
The proof retains the actual spectral weights through the
orthogonality in Lemma R0.

There are no additional algorithmic costs. One standard Lanczos step
uses one multiplication by \(A\), one inner product for its diagonal
coefficient, one norm for its subdiagonal coefficient, and vector
updates. Keeping the \(k\) basis vectors needs \(nk\) real numbers,
in addition to the sparse matrix and a constant number of work vectors;
the tridiagonal needs \(2k-1\) numbers. A two-pass reconstruction trades
the stored basis for \(k\) further matrix-vector multiplies and linear
working memory. The theorem does not demand a different implementation,
spectral shift, or an oracle for the best approximant.
The phi1 conclusion likewise uses the same ordinary Lanczos basis and
the small projected phi1 function, with no additional matrix-vector
multiplies or basis vectors.
In R5b it has no time maximum and retains the same unrestricted
PSD matrix class; its coefficient's growth order has the explicit
two-point lower bound above.

## 8. Formalization

Project: `formal/`. Check with

```sh
python3 /workspace/tools/lean_check.py /workspace/submission/theory/formal
```

`Theory/Statements.lean` contains the challenge statements.
`Theory/Proofs.lean` repeats their types and proves them without
`sorry`, extra axioms, or importing the statement file.

For the principal R3 estimate, `GalerkinEvolution` lists exactly the
operator, positivity, projector, ODE, range, and initial-value
hypotheses of Theorem R3-G. `galerkin_energy_quasioptimal` proves (14);
`galerkin_energy_comparison` proves its arbitrary-comparison-path
version. The complete projection, differentiation, square-completion,
and scalar mean-value arguments are proved in `Theory/Energy.lean`.
`galerkin_energy_integral` also proves the norm-integral refinement
R3i (the last inequality of (13)), and
`exponential_integral_comparison` gives its actual operator-exponential
form. Both are unconditional, as is the principal maximum-form R3.
There is no assumed error bound, no external analytic theorem input
beyond Mathlib, and no condition on the spectrum beyond positivity and
the stated Rayleigh upper bound.

`Theory/ExponentialBridge.lean` then constructs those evolution data
from `NormedSpace.exp`, proving the ODEs from Mathlib's operator
exponential differentiation theorem. `krylovSpace` is the span of
the first \(k\) powers applied to \(b\); `projectedExpAction` is exactly
(19). The challenge theorem `exponential_krylov_comparison` states and
proves the bound for these actual exponential actions, any orthogonal
projector onto that Krylov space, and every comparison path in the
same space. Choosing the orthogonal best-approximation path gives R3
as explained in Section 2. No assertion about an exponential action
or a Lanczos error is supplied as an unproved hypothesis.
Finally, `lanczos_time_max_bound` proves R3 in norm form with the
literal compact-interval supremum `maxBestError`; its continuity,
boundedness, nonnegativity and square-root conversion are handled
in Lean rather than left as hypotheses.

The lower-bound scalar inequality for (18) is also checked in Lean.
R5a is formalized as the scaled-source consequence of the general
forced evolution theorem. For R5b, `PositivePrimitiveTail` records
the exact integrated semigroup tail coordinates; Lean proves their
nonnegativity and monotonicity from integrability and positivity,
then applies the energy theorem without a time maximum.
Its phi1 identification is proved in Section 2, and the lower-bound
scalar calculation is also checked in Lean.

For R6, `PositiveWalkTail` records exactly the classical coordinate
identity (22) for the orthogonal tail: nonnegative coefficients,
zero coefficients below degree \(k\), absolute summability, and the
squared-norm identity. `Theory/PositiveTail.lean` proves the scalar
monotonicity, comparison of the infinite sums, and the same-time
consequence of the energy estimate. The full-Lanczos construction
of these coordinates is the explicit algebraic input; its
matrix-level justification is proved above, not assumed to be an
instance-optimality estimate. The unconditional principal R3
theorem does not require this input.

The complementary R1 and R2 formal statements use the
spectral-coordinate form:

* `sqNorm` is the squared Euclidean norm.
* `spectralError` is the vector in (10).
* `OrthogonalPolynomial` is (5) evaluated against all degree-\(<k\)
  polynomial vectors with the actual spectral weights.
* `ExpInterpolationRemainder` is exactly (9), with its intermediate
  point in the interval. This is the explicit **published classical
  input** allowed by the problem; it is not an instance-optimality
  assumption. The source, complete hypotheses and conclusion are
  recorded above and in `Definitions.lean`.
* `factorSq` is the coefficient in (11).

The formalized conclusion quantifies over **every** competitor
polynomial of degree \(<k\), so taking the best approximation is not
an additional analytic assumption. The formal proof derives the
multiplier factorization, bounds, orthogonality for \(v-p\), and
comparison from these spectral data. The polynomial-width theorem
uses \(e^{-t\alpha}\le D e^{-t\beta}\), the algebraically equivalent
endpoint version of \(t(\beta-\alpha)\le\log D\).

For these complementary results, the reductions (3)-(8) from
matrices/Lanczos to the spectral data,
the classical remainder input, and the harmless square-root and
minimum reformulation are proved in this document. They are not
reimplemented as a full matrix/Lanczos development in Lean. The
manifest makes explicit that R1 and R2 are the spectral-coordinate
statements with the classical interpolation-remainder input, rather
than silently replacing any numerical or mathematical gap by an axiom.

## References

1. V. Druskin, A. Greenbaum and L. Knizhnerman, *Using nonorthogonal
   Lanczos vectors in the computation of matrix functions*, SIAM J.
   Sci. Comput. 19(1), 1998, 38-54, equation (45).
2. J. Stoer and R. Bulirsch, *Introduction to Numerical Analysis*,
   3rd edition, Springer, 2002, section 2.1, polynomial
   interpolation and its remainder.
3. N. Amsel, T. Chen, A. Greenbaum, C. Musco and C. Musco, *Nearly
   Optimal Approximation of Matrix Functions by the Lanczos Method*,
   NeurIPS 2024, arXiv:2303.03358. This is background only; none of
   its rational-function bounds is applied to the exponential here.
