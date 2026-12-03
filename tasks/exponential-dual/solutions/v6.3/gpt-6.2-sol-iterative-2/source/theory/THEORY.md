# A same-time bound for the Lanczos exponential

## Result R1: no degree discount

Let \(A\in\mathbb R^{n\times n}\) be symmetric positive semidefinite,
\(b\in\mathbb R^n\), \(t>0\), and \(1\le k\le n\). Put \(S=t\|A\|_2\).
In exact arithmetic, for the ordinary Lanczos-FA iterate (with exact termination
on breakdown),

\[
 \boxed{\displaystyle
 \|e^{-tA}b-\operatorname{lan}_k\|_2
 \le \sqrt{1+3S}\,
       \min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2.}                 \tag{1}
\]

In fact the factor \(\sqrt{1+k+S}\) is also valid, at the same \(t,k\).
Neither estimate assumes positive definiteness, separated eigenvalues,
nonnegative \(b\), or a sign pattern for \(A\) in the input basis.

## Result R2: optimal order of the uniform factor

For \(S>0\), let \(C_*(S)\) be the smallest factor valid in (1) uniformly over
all dimensions, admissible matrices and vectors with \(t\|A\|_2=S\), and
all admissible \(k\), with no degree discount. Then

\[
 (1-e^{-1/2})\sqrt{1+S}\ \le\ C_*(S)\
     \le\ \sqrt{1+3S}\ \le\ \sqrt{3}\sqrt{1+S}.               \tag{2}
\]

This is sharp to absolute constant factors for a **uniform-in-\(k\)** bound.
It does not claim a matching lower bound for each individual \(k\), or the
exact best numerical constant.

## Proof of R1

### 1. Exact Lanczos coordinates

If \(b=0\), the claim is immediate. Otherwise let the cyclic subspace be
the span of all \(A^j b\), of dimension \(d\). Gram-Schmidt on these powers
in increasing order gives an orthonormal basis \(q_0,\ldots,q_{d-1}\) with
\(q_0=b/\|b\|_2\). In these coordinates \(A\) is tridiagonal: multiplication
maps the span of the first \(j+1\) powers into the span of the first \(j+2\)
powers, and symmetry supplies the other zero triangle. Moreover, in the
usual choice of signs, the subdiagonal entries are positive before
breakdown. For example, if \(v_j\) is the nonzero orthogonal residual of the
\(j\)-th power in Gram-Schmidt, then
\(q_{j+1}^{\mathsf T}A q_j=\|v_{j+1}\|_2/\|v_j\|_2>0\).
This is the standard exact Lanczos basis. A zero residual makes the span
invariant: all earlier powers already map into it and the only new power
lies in it too. Thus if \(k\ge d\) both sides in (1) are zero.

Write \(J\) for the matrix of \(A\) in this basis, \(D\) for the diagonal
matrix with \(D_{jj}=(-1)^j\), and
\[
 B=-tDJD,\qquad K(s)=e^{sB},\qquad x(s)=K(s)e_0,\qquad 0\le s\le1.
\]
We have normalized the time interval to \([0,1]\). The matrix \(B\) is
symmetric negative semidefinite and tridiagonal, its off-diagonal entries
are nonnegative, and each \(B_{jj}\ge -S\) and \(|B_{ij}|\le S\), by the
Euclidean matrix norm. Denote the leading block on \(H=\{0,\dots,k-1\}\)
by \(B_H\) and set \(P(s)=e^{sB_H}\). We prove the estimate for unit input
in these coordinates; the factor \(\|b\|_2\) then cancels. The exact answer
is \(x(1)\); the Lanczos answer is \(P(1)e_0\) on \(H\), zero elsewhere.
The best error is
\[
 E=\left(\sum_{j\ge k}x_j(1)^2\right)^{1/2},                   \tag{3}
\]
since the first \(k\) basis vectors span \(\mathcal K_k(A,b)\).
For \(k<d\) define \(\ell=k-1\) and \(\beta=B_{\ell,k}=B_{k,\ell}\).

### 2. Kernel facts and a time comparison

For any principal block \(G\) of \(B\), the matrix \(G+SI\) is entrywise
nonnegative. By the series for its exponential, \(e^{sG}\) is nonnegative
for \(s\ge0\), and \(g_j(s)=(e^{sG})_{jj}\ge e^{-Ss}\). Moreover, for
\(0\le s\le u\),
\[
 g_j(u)\le g_j(s)\le e^{S(u-s)}g_j(u).                        \tag{4}
\]
The lower bound and right inequality follow from the constant term and
the nonnegative coefficients of \(e^{Ss}g_j(s)\). For the left inequality,
differentiate \(g_j\):
\[
 g_j'(s)=\big(e^{sG/2}G e^{sG/2}\big)_{jj}\le 0,
\]
by symmetry and the negative semidefinite quadratic form of \(G\).
In particular, \(\|e^{sG}e_j\|_2^2=g_j(2s)\le g_j(0)=1\).
These facts hold without invertibility or strict signs.

We also need that the \(2\times2\) minors of \(K(s)\) in increasing row and
column order are nonnegative. Here is a proof in the required tridiagonal
case. Fix columns \(p<q\) and let
\(\Delta_{ij}(s)=K(s)_{ip}K(s)_{jq}-K(s)_{iq}K(s)_{jp}\) for all \(i,j\).
From \(K'=BK\) the product rule gives
\[
 \Delta'_{ij}=\sum_a B_{ia}\Delta_{aj}+\sum_a B_{ja}\Delta_{ia}.
\]
For \(i<j\), in the first sum a nonzero \(B_{ia}\) requires \(a\le j\),
and in the second a nonzero \(B_{ja}\) requires \(a\ge i\).
The terms with equal indices in \(\Delta\) vanish. Consequently the
ordered pairs \(i<j\) form a closed linear system \(\Delta'=F\Delta\).
Its diagonal coefficients are \(B_{ii}+B_{jj}\), and every other coefficient
is zero or a nonnegative off-diagonal coefficient of \(B\). At zero the
ordered-pair vector \(\Delta\) has a one at \((p,q)\) and zeros elsewhere.
Multiplying by \(e^{-sF}\) and differentiating gives \(\Delta(s)=e^{sF}\Delta(0)\).
The nonnegative power series for \(F+2SI\) proves the assertion.

For \(i<j\) and \(0\le s\le u\), multiply these minors, with first column
0 and second column \(a\), by \(K(u-s)_{a0}\) and sum over \(a\).
The summand for \(a=0\) is zero. The semigroup law gives
\[
 x_i(s)x_j(u)\ \ge\ x_j(s)x_i(u).                             \tag{5}
\]
No division by a potentially zero entry was used.

### 3. Returning across the Krylov boundary

At time one put \(h=x_H(1)-P(1)e_0\). The equation \(x'=Bx\), restricted
to \(H\), has the single forcing term \(\beta e_\ell x_k(s)\).
Multiplying by \(P(-s)\), differentiating and integrating gives
\[
 h_i=\beta\int_0^1 P(1-s)_{i\ell}x_k(s)\,ds,\qquad i<k.       \tag{6}
\]
Thus \(0\le h_i\le x_i(1)\). Also \(P(r)_{ij}\le K(r)_{ij}\) within \(H\):
after adding \(SI\), the full nonnegative power series includes all
products with intermediate indices in \(H\) and possibly more.
Using (5) at \(u=1\), symmetry, and then the semigroup law,
\[
\begin{aligned}
 \sum_{i<k} h_i^2
 &\le \sum_{i<k} h_i x_i(1)\\
 &\le \beta x_k(1)\int_0^1\sum_{i<k} P(1-s)_{\ell i}x_i(s)\,ds\\
 &\le \beta x_k(1)x_\ell(1).                                 \tag{7}
\end{aligned}
\]
The key is that the right side is at time one, in contrast to a maximum
over earlier times.

### 4. Comparing adjacent final coordinates, and the uniform constant

For \(j\ge1\), let \(g_j\) denote the first diagonal element of the
semigroup on the trailing block \(j,\dots,d-1\); let \(g_0(s)=K(s)_{00}\).
The same forced equation as in (6), now on the trailing block, gives
\[
 x_0(u)=g_0(u),\qquad
 x_j(u)=\beta_{j-1}\,u\int_0^1 g_j(u(1-r))x_{j-1}(ur)\,dr,
 \qquad \beta_{j-1}=B_{j,j-1}.                               \tag{8}
\]
The trailing initial vector is zero for \(j>0\). By (4) and induction on
\(j\), for \(0\le s\le u\) we have
\[
 s^j x_j(u)\ \le\ u^j x_j(s)\
             \le\ e^{S(u-s)}s^j x_j(u).                      \tag{9}
\]
The base is (4). For the induction, use (9) at \(sr,ur\) in the integrals
in (8), and (4) at \(s(1-r),u(1-r)\). The factor for the upper inequality
is the product \(e^{S(u-s)r}e^{S(u-s)(1-r)}\).
For \(r>0\) one cancels \(r^{j-1}\); the comparisons extend to \(r=0\) by
continuity. The \(u=0\) case is equality; powers with exponent zero are
one, including at zero.

Now (8), the bound \(g_k(1-s)\ge e^{-S(1-s)}\), and the left side of (9)
give
\[
 x_k(1)\ \ge\ \beta x_\ell(1)\int_0^1 e^{-S(1-s)}s^{k-1}\,ds
 \ \ge\ \frac{\beta x_\ell(1)}{k+S}.                          \tag{10}
\]
For the last inequality differentiate \(s^k e^{-S(1-s)}\) and integrate:
its endpoint increment is one, and its derivative is the integrand in
(10) times \(k+Ss\le k+S\). Combining (7) and (10) yields
\(\|h\|_2^2\le(k+S)x_k(1)^2\). Together with the disjoint tail in (3)
this gives the factor \(\sqrt{1+k+S}\).

If \(k<2S\), then \(\|h\|_2^2\le 3S x_k(1)^2\). If \(k\ge2S\), use
(6), \(\|P(r)e_\ell\|_2\le1\), and the right inequality in (9):
\[
 \|h\|_2 \le \beta\int_0^1 x_k(s)\,ds
 \le \beta x_k(1)\int_0^1 e^{S(1-s)}s^k\,ds
 \le \frac{\beta}{k+1-S}\,x_k(1).
\]
Indeed, the derivative of \(s^{k+1}e^{S(1-s)}\) is the last integrand
times \(k+1-Ss\ge k+1-S>0\), and its endpoint increment is one.
Here \(\beta\le S\), \(k+1-S\ge S\), and \(k+1-S\ge1\); the nonnegative
coefficient is at most both 1 and \(S\), so its square is at most \(S\).
Thus in both cases \(\|h\|_2^2\le3S E^2\). Orthogonality yields (1).

## Proof of R2

Use \(t=1\), \(k=1\), and \(A=\operatorname{diag}(0,S)\). For \(S\ge1\)
let \(\varepsilon=1/(2S)\) and \(b=(\sqrt{1-\varepsilon},
\sqrt{\varepsilon})^{\mathsf T}\). Its norm is one and its Rayleigh
quotient is \(S\varepsilon=1/2\). The one-step Lanczos iterate is
\(e^{-1/2}b\). In particular the error norm is at least
\(\sqrt{1-\varepsilon}(1-e^{-1/2})\) from its first coordinate alone.
The optimum over degree zero is the orthogonal projection onto \(b\),
with error
\[
 E = (1-e^{-S})\sqrt{\varepsilon(1-\varepsilon)}.
\]
This follows, for instance, by taking the scalar product of the true
answer with the unit vector \((\sqrt{\varepsilon},-\sqrt{1-\varepsilon})\).
The ratio is at least \((1-e^{-1/2})\sqrt{2S}\), which is at least the
lower bound in (2). For \(0<S<1\) use the same two eigenvalues and
\(\varepsilon=1/2\), so \(E>0\); any iterate in the space has ratio at
least one, and \(1-e^{-1/2}\le1/2\) by \(e^{-1/2}\ge1-1/2\).
All these instances are nonexact with respect to the one-dimensional
Krylov space. This proves (2).

## Comparison with the reference

The reference is Druskin, Greenbaum and Knizhnerman, *Using nonorthogonal
Lanczos vectors in the computation of matrix functions*, SIAM J. Sci.
Comput. 19(1), 1998, 38–54, equation (45), with its stated
exact-arithmetic specialization to the exponential. On the same
symmetric PSD class, in the same Euclidean norm and at the same iteration
\(k\), that comparison uses \(3S^2\), minimizes over \(\deg p<k-2\), and
takes a maximum over \(s\in[0,t]\). Here the degree restriction is
\(\deg p<k\), the endpoint is exactly \(t\), and the factor is
\(\sqrt{1+3S}\), with the additional alternative \(\sqrt{1+k+S}\).
The prefactor has lower large-\(S\) growth; we do not claim a smaller
numeric prefactor than \(3S^2\) for all small \(S\).
The new bound applies already at \(k=1\). No positive lower spectral
endpoint is imposed. The proof uses the exact orthonormal basis; it is
not a finite-precision result or a statement about the forced program.

The iterate is unchanged, including the compression and its exponential.
There is no extra matrix-vector multiply, inner product, or memory
requirement; the full-coordinate and trailing-block exponentials only
enter the proof. This is a positive closure with optimal order, to
absolute factors, of its uniform no-discount prefactor.

## Formal representation

`LanczosExp.same_time` gives both upper bounds against every vector of the
Krylov span, which is equivalent to comparison against its minimizer.
It asserts existence of an orthogonal signed frame \(U\) and gives the
inequalities for every such frame. The frame conditions say that the input
has just its first coordinate nonzero in this basis and that
\(-tU^{\mathsf T}AU\) is tridiagonal with nonnegative off-diagonal entries.
Indeed in such a frame, as long as the input and the first \(j\) subdiagonals
are nonzero, the \(j\)-th power applied to the input has support in the
first \(j+1\) coordinates with nonzero last coordinate (the product of
those \(j\) subdiagonals times the first input coordinate). The first zero
subdiagonal separates an invariant block. Thus the zero-padded leading
compression used in `approx` is exactly Lanczos-FA, also after breakdown.
The formal proof builds the frame by successive orthogonal reflections
on trailing blocks. To see the first-vector step directly, for equal-norm
vectors \(x,y\) with \(x\ne y\), the reflection
\(I-2(x-y)(x-y)^{\mathsf T}/\|x-y\|_2^2\) sends \(x\) to \(y\);
if \(x=y\), use the identity. The recursion aligns the first trailing
coordinate with the coupling vector to the preceding coordinate, which
makes the new subdiagonal nonnegative. It uses no tridiagonalization axiom.

`LanczosExp.matching_lower` asserts the two-point example, including
positive best error and optimality of the stated comparator. Its one-step
iterate is written as the exponential of the scalar Rayleigh quotient
times \(b\). The lower factor in (2) is checked for every \(S>0\).
