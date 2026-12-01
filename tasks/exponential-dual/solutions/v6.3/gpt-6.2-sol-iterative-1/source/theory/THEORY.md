# Fixed-time instance optimality of the Lanczos exponential

## Result

Let \(A\) be any finite real symmetric positive semidefinite matrix,
including singular matrices. Let \(b\) be any real vector, \(t>0\),
and \(k\geq 1\) an integer. In exact arithmetic let
\(\ell_k(t)=\operatorname{lan}_k(e^{-t x})\) be the exponential of the
orthogonal compression to \(\mathcal K_k(A,b)\), lifted to the
ambient space and applied to \(b\). On breakdown, use the compression
to the actual Krylov space (and set \(\ell_k=0\) for \(b=0\)).
With \(z=t\|A\|_2\), we prove

\[
\boxed{\quad
\|e^{-tA}b-\ell_k(t)\|_2
\ \le\ \sqrt{2+2z}\ 
\min_{\deg p<k}\|e^{-tA}b-p(A)b\|_2 .
\quad} \tag{1}
\]

In particular the constant is bounded by the polynomial \(2+z\),
with zero iteration discount and no time maximum. The square-root
dependence is optimal up to absolute factors for a bound uniform
in the iteration count, at this zero discount. More precisely, for
each \(z>0\) take the supremum of the ratio in (1) over all admissible
instances with that \(z\), over \(k\ge 1\), excluding zero denominators.
This uniform constant lies between \(\sqrt{1+z}/5\) and
\(\sqrt{2}\sqrt{1+z}\). We do not claim an exact best coefficient
or sharp pointwise dependence on \(k\) if a bound may depend on \(k\).
If \(z=0\), all instances are exact.

## Proof of the upper bound

We use three elementary facts about finite matrices. If \(G\) is
*Metzler*, meaning \(G_{ij}\geq 0\) for \(i\ne j\), then
\(e^{sG}\) has nonnegative entries for \(s\geq 0\):
add a multiple of the identity to make the whole matrix nonnegative,
apply the exponential power series, and remove the positive scalar
factor. Also, \(XG=HX\) implies \(X e^{sG}=e^{sH}X\), including when
\(X\) is rectangular; this follows term by term from the same series.
Finally, if \(v'=Gv+h\) with \(v(0)\geq 0\) and continuous
\(h(s)\geq 0\) on \([0,a]\), then \(v(a)\geq 0\). In fact for
\(0\leq s\leq a\), the derivative of \(e^{(a-s)G}v(s)\) is
\(e^{(a-s)G}h(s)\geq 0\) componentwise. These facts use no stability
or invertibility hypothesis on \(G\).

### Jacobi coordinates

The zero input is immediate. Otherwise, run exact Lanczos on
\(-A\) starting with \(b/\|b\|_2\), all subdiagonal coefficients
chosen positive, until the \(d\)-dimensional cyclic subspace is
exhausted. Here is the reduction: orthogonalize the powers of \(-A\)
applied to \(b\) in their given order, taking the residual at each
step divided by its positive norm. The \(j\)-th basis vector has a
positive leading coefficient as a polynomial of degree \(j-1\)
applied to \(b\). Multiplication by \(-A\) sends its first \(j\)
basis vectors into the span of the first \(j+1\).
Thus the representation \(G\) is upper Hessenberg; symmetry makes
it tridiagonal, and the ratio of consecutive positive leading
coefficients gives the positive subdiagonal. At a zero residual
the span is invariant, and all subsequent powers remain in it.
The Krylov spaces for \(A\) and \(-A\) are identical.
Consequently \(-G\) is positive semidefinite with
\(\|-G\|_2\leq \rho=\|A\|_2\). The full exponential agrees in this
invariant subspace by the exponential series.

When \(k\geq d\) the iterate is exact. For \(1\leq k<d\), divide out
the common factor \(\|b\|_2\). In the new coordinates the full vector
is \(u(s)=e^{sG}e_1\), and the Lanczos vector has first \(k\) entries
\(v(s)=e^{sK}e_1\) and zeros elsewhere, where \(K=G_{1:k,1:k}\).
The best Krylov error is exactly the Euclidean norm of the tail
\(u_{k+1:d}(t)\), by orthogonal projection. The leading inclusion in
these coordinates is valid for any choice of orthonormal basis
of the Krylov space, since orthogonal similarity commutes with the
matrix exponential.

### Monotonicity after the top Ritz shift

Let \(\alpha=\lambda_{\max}(K)\leq 0\). There is an eigenvector
\(q>0\) of \(K\) for \(\alpha\). To see this, take a unit eigenvector
at the largest eigenvalue of the real symmetric \(K\), and replace
its entries by absolute values. The Rayleigh quotient cannot decrease
(off-diagonal entries are nonnegative), and equality at its maximum
forces the new vector to be an eigenvector, by the spectral theorem.
A zero entry would force all adjacent entries to be zero by the
eigenvector equation and the strictly positive subdiagonal. Propagate
along the chain to get a contradiction. This proof also covers
\(k=1\).

Set \(K'=K-\alpha I\). For \(j=1,\ldots,k-1\), let row \(j\) of
\(D\) be \(e_j^\mathsf{T}/q_j-e_{j+1}^\mathsf{T}/q_{j+1}\) and let
\(W_{jj}=K_{j,j+1}q_j q_{j+1}>0\), with \(W\) diagonal. Then
\[
K'=-D^\mathsf{T} W D .
\tag{2}
\]
Indeed the two sides agree off the diagonal by inspection and both
annihilate \(q\); since \(q_i>0\) their diagonals agree too.
The generator \(H=-D D^\mathsf{T} W\) is Metzler: distinct rows of
\(D\) are disjoint except for adjacent rows, which overlap with
opposite signs. Since \(D K'=H D\) and \(De_1\geq0\),
we have \(D e^{sK'}e_1=e^{sH}De_1\geq 0\).
The last column of \(D\) is nonpositive. By (2), the last component
of \(\widetilde v(s)=e^{sK'}e_1\) therefore has nonnegative derivative.
For \(k=1\) the difference matrix has zero rows, \(K'=0\), and
the endpoint is constant, as the same computation states.

Now write \(G'=G-\alpha I\), \(\widetilde u=e^{sG'}e_1\), and let
\(\widehat v\) be \(\widetilde v\) padded by zeros. With
\(\beta=G_{k+1,k}>0\), put \(w=\widetilde u-\widehat v\). Then
\[
w'=G'w+\beta\,\widetilde v_k(s)e_{k+1},\qquad w(0)=0.
\]
Both \(G'\) and \(K'\) are Metzler, so \(\widetilde v\geq 0\) and
the comparison fact gives \(w\geq0\). In addition \(w\) is
componentwise nondecreasing for \(s\geq 0\): for any \(h\geq 0\),
the difference \(w(s+h)-w(s)\) starts at \(w(h)\geq 0\), and
its forcing is \(\beta(\widetilde v_k(s+h)-\widetilde v_k(s))e_{k+1}
\geq 0\). In particular \(f(s)=\widetilde u_{k+1}(s)=w_{k+1}(s)\)
is nonnegative and nondecreasing. This monotonicity assertion is
for the *shifted first neglected coefficient*, not for the entire
unshifted Krylov approximation error.

### The energy comparison at the final time

Let \(r=\widetilde u_{1:k}-\widetilde v=w_{1:k}\).
The equations for \(r\) and \(f\) give, for \(s\geq0\),
\[
r'=K'r+\beta f e_k,\qquad
f'\geq -\rho f+\beta r_k .
\tag{3}
\]
For the second inequality, the tail's own diagonal at \(k+1\)
in \(G'\) is \(G_{k+1,k+1}-\alpha\geq-\rho\), its other
tail terms are nonnegative, and its leading input is
\(\beta\widetilde u_k=\beta(r_k+\widetilde v_k)\).
Because \(K'\) is negative semidefinite and \(f\geq0\), (3) yields
\[
\frac{d}{ds}\bigl(\|r(s)\|_2^2-f(s)^2\bigr)
\ \le\ 2\rho f(s)^2\ \le\ 2\rho f(t)^2
\quad (0\leq s\leq t).
\]
Both terms on the left vanish at 0, so
\(\|r(t)\|_2^2\leq(1+2\rho t)f(t)^2\).
The shifted Lanczos error squared is \(\|r(t)\|_2^2+
\|\widetilde u_{k+1:d}(t)\|_2^2\), and
\(f(t)^2\leq\|\widetilde u_{k+1:d}(t)\|_2^2\).
Undoing the shift, and restoring \(\|b\|_2\), multiplies the
two error norms by the same strictly positive scalar.
This gives (1).

## Uniform lower bound

For \(z>0\) take \(n=2\), \(k=1\), \(t=z\), and \(b=e_1\).
Set \(\theta=1/\max(4,z)\) and
\(a=(\sqrt{\theta},\sqrt{1-\theta})^\mathsf T\), and use
\(A=aa^\mathsf T\). This orthogonal projection is PSD and has
\(\|A\|_2=1\). Its exponential is \(I+(e^{-z}-1)A\), because
\(A^j=A\) for \(j\geq1\). The Lanczos estimate and best error are
\[
\ell_1=e^{-z\theta}e_1,\qquad
E_{\rm best}=(1-e^{-z})\sqrt{\theta(1-\theta)}>0 .
\]
The true first component is \(1-\theta(1-e^{-z})\).
For \(z\geq 4\) it is at least \(3/4\), whereas the first
Lanczos component is \(e^{-1}\leq1/2\) (use \(e^1\geq1+1\)).
Thus the first-component error is at least \(1/4\), and
\(E_{\rm best}\leq1/\sqrt z\). The ratio is at least
\(\sqrt z/4\geq\sqrt{1+z}/5\). For \(0<z<4\) the ratio is
at least 1, since the Lanczos estimate belongs to the one-dimensional
Krylov space. This is also at least \(\sqrt{1+z}/5\).

## Comparison with DGK98, equation (45)

The reference is V. Druskin, A. Greenbaum and L. Knizhnerman,
“Using nonorthogonal Lanczos vectors in the computation of matrix
functions,” *SIAM Journal on Scientific Computing* **19**(1)
(1998), pp. 38–54, (45), in the form specified in the task.
Their guarantee in exact arithmetic for the real symmetric PSD
exponential and the Euclidean norm has prefactor \(3z^2\), best
polynomial degree \(<k-2\), and a maximum over \(0\leq s\leq t\)
of that best error at time \(s\). The proof above does not use (45).
The external linear algebra fact used in the natural language
argument is the real symmetric spectral theorem: a finite real
symmetric matrix has an orthonormal eigenbasis, so its Rayleigh
quotient is a convex combination of its eigenvalues and the
maximum is attained exactly on the top eigenspace. This applies
to the real symmetric compression \(K\); the formal proof uses
Mathlib v4.35.0's `Matrix.IsHermitian.spectral_theorem`.

| Dimension | Comparison at the same \(k\) |
|---|---|
| A: assumptions and coverage | Same real symmetric PSD class, including singular matrices, same exponential, same exact arithmetic and Euclidean norm. The bound is meaningful already at \(k=1\) and includes early termination. |
| B: estimate | No time maximum; the same-time best error is in the full step-\(k\) space, not a smaller space. For \(z\geq1\), \(\sqrt{2+2z}\leq 3z^2\), and the large-\(z\) order improves from quadratic to square root. For small \(z\) the bare prefactors are not ordered in that direction: they multiply different best-error quantities. The lower example matches the new uniform prefactor dependence at discount zero. |
| C: cost | The very same Lanczos-FA iterate. No change to matrix-vector products, inner products, the basis storage or the projected exponential computation. The extra full cyclic continuation as well as the incidence and shifted matrices are only proof devices, not computational steps. |

This is a positive closure of the reference's fixed-time question.
At zero discount it also gives an optimal uniform constant up to
absolute factors, in the sense of Section 4(c) of the task.
