# Checkpoint sketches and orthogonal-front readout for HSS approximation

## 1. Result and scope

Let \(k,L\ge1\), \(N=2^{L+1}k\), and use the real matvec/rmatvec and exact
arithmetic model of the task. Write \(E=E_{L,k}(A)\) for the minimum
**squared** Frobenius error over the given binary HSS class. There are no
assumptions on \(A\).

The strongest depth bound is Theorem 2 in Section 8. Theorem 1 below
develops the two-batch acquisition and the explicit rank-\(k\) rounder
used in its proof.

Set \(h=\max(1,\lfloor(\log_2 L)/2\rfloor)\), \(D=\max(1,L-h)\), and
\(d_j=\min(jh,D)\) for \(1\le j\le m=\lceil D/h\rceil\), with \(d_0=0\).
Retain only these depths, identifying a node's children with its descendants
at the next retained depth. Set \(p=kh\), \(s=256p\), and
\[
r=\max\{2^{L-D+1}k,\ \max_{1\le j\le m}2^{d_j-d_{j-1}}p\}.
\]
**Theorem 1 (checkpoint acquisition and recompression).** The coarse schedule below
outputs \(B\in\mathcal S_{L,k}\), uses exactly
\[
q=(4s+2p)m+r\ \le\ 1028 kL
\]
queries in two adaptive batches, and satisfies
\[
\mathbb E\|A-B\|_F^2
 \ \le\ 512(k+1)\left(1+2^{175}\frac{m}{h}\right)E.                 \tag{1}
\]
The extra operation count is at most \(2^{50}N^{22}\) in units charging an
\(a\times b\) SVD \(ab\min(a,b)\); the explicit iteration count for the
expensive branch is given below. The constants are deliberately loose.

There is also a binary schedule for the same acquisition: use all nonroot
depths, \(p=k\), \(s=256k\), and \(r=2k\). It uses exactly
\((4s+2k)L+2k\le1028kL\) queries and has squared factor
\(12(1+2^{175}L)\). The recommended algorithm compares this number to the
factor in (1) and uses the schedule with the smaller bound, using the binary
one on ties. The decision uses only \(L,k\), so the overall factor is the
minimum with the same worst-case operation and query bounds.

In particular the factor is \(O_k(L/(\log_2 L)^2)\) at each fixed rank, a
logarithmic-squared depth improvement over the black-box depth-linear
guarantee. It is **not** an \(o(L)\) bound uniformly over growing \(k\),
does not close either open problem, and is not a claim of optimality.
There is also a query/error tradeoff: use \(p=k\max(1,\lfloor\sqrt h\rfloor)\)
in exactly the same algorithm and formula for \(q\). Then the result holds
with \(m/h\) in (1) replaced by \(mk/p\); the query count is \(o(kL)\)
uniformly in \(k\) as \(L\to\infty\), and the error remains \(o(L)E\) for
each fixed \(k\). The main construction is the acquisition of an intermediate
matrix \(S_{\rm est}\) with squared error at most
\(12(1+2^{175}mk/p)E\) in expectation. Its rank and tree are *relaxed*;
the final rank-\(k\) conclusion is obtained only after binary recompression.

## 2. Complete algorithm

All frames below are matrices with orthonormal columns; frames supported on
a node are extended by zero to \(N\) rows when multiplied by a global
matrix. All randomness in distinct batches, orientations, or columns is
independent unless the same random variable is explicitly reused.
In the exact algorithm one can sort eigenvalues, and in each tied left
singular space project the coordinate vectors and apply Gram-Schmidt
in coordinate order, skipping zero residuals. This fixes a measurable
tie rule; a spectral projector is a polynomial in the Gram matrix
with coefficients determined by its distinct eigenvalues. The same
tie rule suffices for the explicit rounder.

```text
CHECKPOINT(A-oracle; k, L, depths, p, s)
  A. For each retained depth and each orientation T in {A, A^T}:
       Draw an N x s standard Gaussian X and independent labels
       alpha(I,a) uniform in [-1,1], one per node I and column a.
       Set Z(i,a) = alpha(node_of(i),a) X(i,a).
       Query T X and T Z. For each node I, keep the columns
       (T Z)[I,a] - alpha(I,a) (T X)[I,a].
     All of these input vectors can be chosen before any reply.

  B. Visit retained nodes bottom-up. For the row orientation let H_I
       be the direct sum of its children's retained frames (identity
       on a coarse leaf). Take p leading left singular vectors of its
       local sketch after multiplying on the left by H_I^T.
       Complete these to an orthonormal basis of the front coordinates.
       Lift the first p columns by H_I to U_I and the rest to F_I.
     Independently apply this rule to the adjoint sketch, giving V_I,G_I.
     The root F_0,G_0 are the direct sums of its children's U,V, with no
       retained columns at the root.

  C. For each retained depth draw independent signs a_I,b_I.
       Query A sum_I a_I V_I and A^T sum_I b_I U_I (p columns each).
       Record R_I = a_I F_I^T (first reply) and
              C_I = b_I (second reply)^T G_I.
     Draw one sign e_I per detail frame, including the root.
       Let J_I = [I_{width(F_I)} 0] with r columns.
       Query A X_0 for X_0 = sum_I e_I G_I J_I (r columns).
     All C probes are functions only of the bases and new randomness,
       not any C reply, so they form a single adaptive batch.
     Form Zhat = sum_{I != root}(F_I R_I V_I^T + U_I C_I G_I^T).
     Form Dhat_I = e_I F_I^T (A X_0 - Zhat X_0) J_I^T.
     S_est = Zhat + sum_I F_I Dhat_I G_I^T.

  D. Apply EXPLICIT-ROUND (Section 5) to S_est on the original binary
       tree and at the original rank k. Return its telescoping factors.
```

Uniform labels require no extra sampling primitive: draw three independent
standard Gaussians and use \(g_1/(g_1^2+g_2^2+g_3^2)^{1/2}\).
By rotation invariance the direction is uniform on the two-sphere,
whose horizontal slices give a uniform first coordinate on \([-1,1]\).
Use 0 on the probability-zero zero-radius event; square roots can use the
singular value of a column. Signs can be the signs of a Gaussian, with either
choice at zero. The code uses the direct `uniform` and sign generators.

## 3. Masked sketches: analysis

The following calculations are for one node and orientation. Condition on
the finer-level basis computations, so its child frame \(H\) is fixed and
the current queries are still fresh. Under the subtraction in A, the
remaining sketch is exactly \(M X_\Delta\), where
\(M=H^\top A[I,I^c]\) in that orientation and the \(a\)-th column \(x_a\)
of \(X_\Delta\) has entries
\((\alpha(J,a)-\alpha(I,a))X(i,a)\), \(i\in J\subset I^c\).
There is no within-node term, even for a large front.

Let \(M=M_0+R\) with \(\operatorname{rank}M_0=d\le k\), and \(V\) a
right orthonormal row-space frame of \(M_0\). In this section only, \(V\)
denotes that comparison frame, not an algorithm output. Put \(Y=V^\top
X_\Delta\). We first establish, for \(d\ge1\) and \(s\ge256k\),
\[
\mathbb E\|Y^\dagger\|_2^4\le 2^{161}/s^2,\qquad
\mathbb E\|Y^\dagger\|_2^8\le 2^{321}/s^4.                         \tag{2}
\]
Indeed, for a fixed unit \(v\in\mathbb R^d\), the scalar \(v^\top V^\top x_a\)
is conditionally normal with variance
\(w=\sum_J\|(Vv)[J]\|^2(\alpha_J-\alpha_I)^2\le4\).
The conditional probability of absolute value at most \(t\) is at most
\(\min(1,t/\sqrt w)\le t^{1/2}w^{-1/4}\).
By convexity of \(u^{-1/4}\) and the integral of \(|u-a|^{-1/2}\)
against a uniform \([-1,1]\) law, \(\mathbb E[w^{-1/4}\mid\alpha_I]\le2\).
The integral is maximized at \(a=0\), where it equals 2.

Here are details that ensure finiteness of the inverse moments rather than
just a high-probability embedding. If \(\|Y^\top v\|\le t\sqrt s\), at
least \(s/2\) columns have scalar absolute value at most \(\sqrt2\,t\).
Independence across columns and a union bound over the subsets give
\(\Pr(\|Y^\top v\|\le t\sqrt s)\le (4t^{1/4})^s\).
For the upper tail, conditional on all labels the variances are at most
4; the moment generating function of the sum of squares at \(1/16\)
is at most \(2^{s/2}\). A \(1/2\)-net of the sphere of size at most \(5^d\)
gives
\(\Pr(\|Y\|_2>16\sqrt{s}/t)\le 5^d2^{s/2}\exp(-4s/t^2)
\le\exp(-2s/t^2)\) for \(0<t\le1\).
We use the elementary sphere-net bound \((1+2/\epsilon)^d\): take a
maximal \(\epsilon\)-separated set, and compare the volumes of the
disjoint radius-\(\epsilon/2\) balls with their radius-\(1+\epsilon/2\)
container. The \(1/2\)-net gives an operator norm within a factor 2
by the triangle inequality.
On the complementary operator-norm event, if the least singular value
is at most \(t\sqrt s\), a \(t^2/16\)-net contains a vector with image
norm at most \(2t\sqrt s\). Its size is at most \((33/t^2)^d\).
Thus for \(t\le t_0=2^{-40}\) the probability of a least singular value
at most \(t\sqrt s\) is at most
\[
33^d\,8^s t^{s/4-2d}+\exp(-2s/t^2)\le 2t^{s/16},
\]
using \(d\le s/256\). In particular \(Y\) has full row rank almost
surely. Integrating the tail of its inverse normalized singular value,
for \(j=4,8\) the bound is \(t_0^{-j}+2j\int_0^{t_0}
t^{s/16-j-1}\,dt\le2t_0^{-j}\). This proves (2).

For any fixed matrix \(T\), conditional Gaussianity and the bound 4 on the
input coordinate variances give
\(\mathbb E\|TX_\Delta\|_F^4\le48s^2\|T\|_F^4\). To see this, diagonalize
the output covariance of each column; the fourth moment of its norm is
at most three times the squared covariance trace, which is at most
\((4\|T\|_F^2)^2\). Then use \((\sum_a b_a)^2\le s\sum_a b_a^2\).
In the same way, the eighth moment of one column norm is at most
\(105(4\|T\|_F^2)^4\); this follows from convexity of \(z\mapsto z^4\)
with weights the normalized covariance eigenvalues, and the standard
normal eighth moment 105 (successive integration by parts). Unconditionally
each \(x_a\) has covariance \((2/3)I\): distinct coordinates have independent
centered Gaussian factors, and the expected squared label difference is
\(2/3\).

Let \(P\) be the leading-\(p\) left projector of \(MX_\Delta\).
If \(d=0\) the local residual is just the projection of \(R\).
Otherwise, put \(R_\perp=R(I-VV^\top)\) and \(F=(I-P)M\).
Since \(X_\Delta Y^\dagger=V+(I-VV^\top)X_\Delta Y^\dagger\),
\[
\|F\|_F^2\le
 2\|F X_\Delta Y^\dagger\|_F^2+
 2\|R_\perp X_\Delta Y^\dagger\|_F^2+
 \|(I-P)R\|_F^2.                                                \tag{3}
\]
Here we used column orthogonality to split \(F\) along \(V\) and its
complement. The first term without its factor 2 is at most
\[
 \frac{d}{p+1-d}\|R X_\Delta\|_F^2\|Y^\dagger\|_2^2.
\]
This follows since \(\|F X_\Delta\|_2=\sigma_{p+1}(M X_\Delta)\) (or 0
if the index is beyond the dimension), and the squared singular value
tail beyond rank \(d\) is at most \(\|R X_\Delta\|_F^2\).
The latter is the ordinary SVD optimality property for Frobenius error:
orthogonally projecting to any \(d\)-dimensional range captures at most
the sum of the \(d\) leading eigenvalues of the output Gram matrix.
For the second term, use the identity
\[
R_\perp X_\Delta Y^\dagger =
 \bigg(\sum_a (R_\perp x_a)(V^\top x_a)^\top\bigg)(Y Y^\top)^{-1}.
\]
The summands are independent and centered (by covariance \(2I/3\)).
The eighth-moment estimates and Cauchy-Schwarz show that each summand's
fourth Frobenius moment is at most \(105\cdot4^4d^2\|R\|_F^4\).
For independent centered vectors in a real Euclidean space the fourth
moment of a sum is at most \(3s^2\) times the largest fourth moment:
expand the squared inner product of the sum with itself; only four equal
indices and two pairs survive, and the pair terms are bounded by
Cauchy-Schwarz. Thus the fourth moment of the parenthesized sum is at most
\(2^{17}s^2 d^2\|R\|_F^4\). Using (2) and Cauchy-Schwarz in (3) bounds
the first two terms by \(2^{88}\frac{d}{p+1-d}\|R\|_F^2+
2^{170}\frac{d}{s}\|R\|_F^2\).

If \(k\le p<2k\), an alternative estimate avoids the small denominator:
\(\|F X_\Delta\|_F\le\|R X_\Delta\|_F\), and
\(\|(I-P)M_0\|_F\le2\|R X_\Delta\|_F\|Y^\dagger\|_2\).
The triangle inequality squared and (2) give
\(\mathbb E\|F\|_F^2\le 2^{88}\|R\|_F^2\).
Together, both cases prove
\[
\mathbb E\|F\|_F^2\le\mathbb E\|(I-P)R\|_F^2+
       2^{175}(k/p)\|R\|_F^2.                                   \tag{4}
\]
For \(p\ge2k\) use \(d/(p+1-d)\le 2k/p\) and \(s=256p\).

## 4. From local loss to the intermediate matrix

Fix a closest \(A_*\in\mathcal S_{L,k}\) and write \(R_*=A-A_*\).
Such a minimizer exists since the rank-constraint set is closed in finite
dimensions, nonempty, and one can restrict the search to a compact ball
using the zero competitor. At each retained cut
\(M_0=H^\top A_*[I,I^c]\) has rank at most \(k\). In (4) take
\(R=H^\top R_*[I,I^c]\). The detail frames \(F_I\) over **all** retained
nodes are mutually orthogonal: descendants' discarded ranges are
orthogonal to the child retained ranges that generate every ancestor
frame. Thus, *for every outcome*, the sum of the first terms before
expectation is at most \(\|R_*\|_F^2\), by omitting the column masks
and projecting onto disjoint row spaces. At one depth the sum of
\(\|H^\top R_*[I,I^c]\|_F^2\) is at most \(\|R_*\|_F^2\) by disjoint
row supports and contraction. Both statements hold with the transpose.

Let \(\mathcal V\) be the linear space with these fixed nested retained
spaces: at a first split \(I,J\) into distinct children of a retained
parent, the block belongs to \(\{U_I C V_J^\top:C\}\); coarse leaf
diagonals are free. The orthogonal projection \(S\) of \(A\) onto
\(\mathcal V\) retains the leaf diagonals and uses
\(U_I U_I^\top A[I,J] V_J V_J^\top\) on the disjoint split blocks.
For each such block its projection error is bounded by the sum of the
two separate one-sided projection errors (orthogonal splitting).
Expand \(I-U_IU_I^\top\) in the orthogonal details in \(I\)'s subtree
and sum over split blocks; for a fixed detail \(F_K\), every column
outside \(K\) occurs once. The adjoint argument applies to every \(G_K\).
Consequently (4) gives
\[
\mathbb E\|A-S\|_F^2\le 2(1+2^{175}mk/p)E.                      \tag{5}
\]

**Orthogonal-front readout.** This step needs \(2pm+r\), not \(rm\),
queries. In addition to the disjoint split-block description, the same
space \(\mathcal V\) is the orthogonal sum of the following rectangular
coefficient spaces:
\[
F_I R_I V_I^\top,\qquad U_I C_I G_I^\top,\qquad
F_I D_I G_I^\top \quad (I\ne0),\qquad F_0 D_0 G_0^\top.          \tag{6}
\]
To see equality, decompose each coarse-leaf dense diagonal into its
four frame quadrants, set aside the three detail-containing quadrants
in (6), and pass the retained-by-retained quadrant to the parent. Each
parent's compressed diagonal consists of all such child quadrants plus
the arbitrary child-to-child couplings. Repeat this operation to the
root; orthogonal frame changes are invertible, so all parameters in
(6) are free. The summands are orthogonal: distinct same-orientation
detail supports are orthogonal as spaces. For the two cross types,
disjoint nodes give zero; for nested nodes, the descendant detail is
orthogonal to the restriction of the ancestor retained/detail frame
on the appropriate side. For the same node \(F_I^\top U_I=0\),
\(G_I^\top V_I=0\). This also proves orthogonality to all detail-detail
blocks in (6).

Conditional on the bases, let \(R_0=A-S\), and let \(Z_0\) be the
two cross types in (6) for \(S\). Since \(F_I^\top S V_J=0\) for
distinct \(I,J\) at the same retained depth, the error of the estimated
row-type coefficient is exactly
\(\sum_{J\ne I} a_Ia_J F_I^\top R_0 V_J\). Squared Frobenius expectation
is the sum of the squared norms because the signs have zero pairwise
cross moments. Within a depth the \(V_J\)'s are mutually orthogonal, so
this sum is bounded by \(\|F_I^\top R_0\|_F^2\). The \(F_I\)'s over
all depths are orthogonal, hence the sum is at most \(\|R_0\|_F^2\).
The transpose proves the same for the second cross type. Therefore
\(\mathbb E[\|\widehat Z-Z_0\|_F^2\mid S]\le2\|R_0\|_F^2\).

For the final independent sign batch, conditional also on the cross
estimators, take \(T=R_0+Z_0-\widehat Z\). Its same-front detail
blocks vanish by projection and orthogonality. The error in the
estimator at \(I\) is \(\sum_{J\ne I}e_I e_J F_I^\top T G_J J_J
J_I^\top\). The padded identity products are contractions. Averaging
the signs and summing the errors gives at most \(\|T\|_F^2\), by
orthogonality of *all* row and column detail frames, including the
root. Since \(R_0\perp\mathcal V\), \(\|T\|_F^2=\|R_0\|_F^2+
\|\widehat Z-Z_0\|_F^2\). The error terms in (6) are mutually
orthogonal and are orthogonal to \(R_0\). Combining the two batches
gives \(\mathbb E[\|A-S_{\rm est}\|_F^2\mid S]\le6\|R_0\|_F^2\).
This argument does not assume any full-rank event for a sign sketch.

## 5. Explicit binary recompression

This section specifies the final deterministic subroutine, including a
scale-independent polynomial solver. Its target \(T\) is an explicitly
available matrix (here \(S_{\rm est}\)). The relaxation and the nested
rounding approach are related to Fang's explicit-access result; the
following algorithm and error calculation are given directly so that
no external optimizer or relative-precision oracle is required.

First compute a greedy binary-tree fit \(T_{\rm g}\): at each level
from leaves to root, compress the current off-diagonal block rows and
columns with leading \(k\) singular frames; keep the full original
leaf diagonals and output the corresponding projections of all
binary sibling blocks. Each level's separate row and column loss is
at most \(E_{L,k}(T)\): compare in the current child coordinates with
a closest HSS matrix, then use orthogonality of the row blocks at a
level. The same detail splitting as in Section 4 gives
\(\tau=\|T-T_{\rm g}\|_F^2\le2LE_{L,k}(T)\). If \(\tau=0\) or
\(L\le2k\), return \(T_{\rm g}\).

Otherwise solve the following row-side optimization, and independently
repeat for \(T^\top\). For binary non-root \(I\) of size \(n_I\) write
\(K_I=T[I,\operatorname{sib}(I)]T[I,\operatorname{sib}(I)]^\top\)
and \(M_I=T[I,I^c]\). Fractional discards \(D_I\) would satisfy
\[
0\preceq D_I\preceq I,\quad \operatorname{tr}D_I\ge n_I-k,\quad
 D_I\succeq \bigoplus_{J\text{ child}}D_J.
\]
Their linear cost is \(\sum_I\operatorname{tr}(K_I D_I)\).
The exact discards of a closest binary HSS competitor are feasible;
their cost is at most \(E_{L,k}(T)\), by disjoint sibling rectangles.
They also satisfy \(\operatorname{tr}(M_I M_I^\top D_I)\le E_{L,k}(T)\)
for *each* \(I\).

Use \(W_I=(I+M_I M_I^\top/\tau)^{1/2}\), variables \(Z_I=W_I D_I W_I\),
and let \(R_{IJ}\) be the isometric coordinate inclusion of child
\(J\) into \(I\). Set \(Q_{IJ}=W_I R_{IJ}W_J^{-1}\) and
\(C_I=W_I^{-1}K_I W_I^{-1}/\tau\).
Then \(0\preceq C_I\preceq I\), and \(\|Q_{IJ}\|_2\le1\):
the exterior of \(J\) includes that of its parent, so
\(W_J^2\succeq R_{IJ}^\top W_I^2R_{IJ}\).
The closest-competitor-scaled variables have
\(\operatorname{tr}Z_I\le n_I+1\), and hence lie within the joint
Frobenius ball of radius \(R=2N^2\).

Set \(\delta=1/(64N^4)\), \(\eta=1/(16L)\), \(\lambda=2/\delta\),
and \(M=1024N^6\). On the product positive semidefinite cone
intersected with the ball of radius \(R\), minimize the penalized function
\[
f(Z)=\sum_I\operatorname{tr}(C_I Z_I)+\lambda\sum_I\big[
(n_I-k-\operatorname{tr}(W_I^{-2}Z_I))_+
+\lambda_{\max}(Z_I-W_I^2)_+
+\lambda_{\max}(\sum_{J\text{ child}}Q_{IJ}Z_JQ_{IJ}^\top-Z_I)_+
\big].                                                        \tag{7}
\]
Omit the last summand on coarse-independent binary leaves. Here
\(a_+=\max(a,0)\). The algorithm starts at zero; for exactly
\((16 L RM)^2\) iterations record the current \(f\), take one
subgradient step of length \(\eta/M^2\), project each block onto the
positive cone by clipping eigenvalues, then rescale jointly if the
radius is exceeded. Use the iterate of least \(f\). For a positive
trace violation the gradient block is \(-W_I^{-2}\); for a positive
eigenvalue violation use a top unit eigenvector \(x\), gradient
\(xx^\top\) for the upper bound, and \(-xx^\top\) at the parent with
\((Q_{IJ}^\top x)(Q_{IJ}^\top x)^\top\) at each child for nesting.
An inactive term has gradient zero. The clipping and joint radial
scaling give the Euclidean projection onto the intersection: after
diagonalizing each block, the negative part has nonpositive inner
product with every positive matrix and is orthogonal to the clipped
part, and radial scaling minimizes over the ball in the direction of
that clipped part. These subgradients have joint norm at most \(M\)
by summing the block norms \(\sqrt{n_I},1,\sqrt3\) per constraint and
using fewer than \(N\) nodes. By nonexpansiveness of projection and
the subgradient inequality, for any feasible scaled competitor \(Z_*\),
\[
2a\sum_{t=0}^{u-1}(f(Z_t)-f(Z_*))
\le \|Z_0-Z_*\|_F^2+ua^2 M^2,\qquad a=\eta/M^2 .
\]
With the stated \(u\) this gives a best value at most \(f(Z_*)+\eta\).
In particular \(f(Z)\le E_{L,k}(T)/\tau+\eta<2\). All terms are
nonnegative, so every constraint violation is at most \(\delta\).

For a node at binary depth \(d\), let \(b_I=2^{L-d+1}-1\). Repair by
\[
D_I=\frac{W_I^{-1}(Z_I+b_I\delta I)W_I^{-1}}{1+(N+1)\delta}.
\]
Since \(b_I=1+\sum_{J\text{ child}}b_J\), the nesting constraint is
restored using \(\|Q_{IJ}\|_2\le1\). Positivity holds, and
\(D_I\preceq I\) follows from \(b_I\le N\) and \(W_I^{-2}\preceq I\).
The trace is at least \(n_I-k-\frac14\), since its loss relative to
\(n_I-k\) is bounded by \((1+n_I(N+1))\delta\). The normalized cost
increase is at most \(\delta\sum_I b_I\operatorname{tr} C_I
\le \delta N^2 L\le1/(64L)\). Thus the repaired row cost is at most
\(E_{L,k}(T)+\tau/(8L)\). Same for the transpose.

For clarity, here is the complete rounding rule for the repaired
matrices. Let \(\beta=2(k+1)\). Process bottom-up. If \(P\) is the
already discarded projector from the children (zero at a leaf), it
satisfies \(P\preceq \beta D_I\) by nesting and induction. In orthonormal
coordinates for \(\operatorname{im}P\) and its complement, form
\(\beta D_I-P=\left[\begin{smallmatrix}A&B\\B^\top&C\end{smallmatrix}\right]\).
Choose the \(n_I-k-\operatorname{rank}P\) leading eigenvectors of
\(C-B^\top A^\dagger B\) and add their orthogonal projector to \(P\)
in the complementary coordinates. To verify availability, the trace
bound and \(D_I\preceq I\) imply that at most \(k\) eigenvalues of
\(\beta D_I\) are \(\le1\): \(k+1\) such eigenvalues would give trace
deficit at least \((k+1)(1-1/\beta)=k+\frac12\). Also
\(\operatorname{im} B\subseteq\operatorname{im} A\): a vector in
\(\ker A\) with nonzero cross term would violate positivity by
varying its scalar multiple. Block triangular congruence therefore
diagonalizes \(\beta D_I-I\) to
\(\operatorname{diag}(A,C-B^\top A^\dagger B-I)\). Congruence preserves
the number of positive eigenvalues, by characterizing it as the
maximal dimension of a subspace on which the quadratic form is positive
definite. At least \(n_I-k-\operatorname{rank}P\) of the complementary
eigenvalues exceed 1. Subtracting their projector from the Schur
complement preserves positivity. The same block congruence now
proves that the new discarded projector is at most \(\beta D_I\).

Take the complementary rank-\(k\) retained frames and project the
binary sibling blocks on both sides, leaving the leaf diagonals exact.
The retained frames are nested by construction; their transfers in
the children's frame and the projected sibling blocks give the
required telescoping factors (all non-leaf diagonal quadrants may
be zero). By the separate row and column projection error bound and
the rounded cost bounds, the total squared error is at most
\[
2\beta(E_{L,k}(T)+\tau/(8L))\le5(k+1)E_{L,k}(T).
\]
Including the direct branch, the bound \(6(k+1)E_{L,k}(T)\) suffices.

## 6. Composition, resources, and comparisons

Put \(d=\|A-S_{\rm est}\|_F^2\) and \(g=6(k+1)\).
For the returned rank-\(k\) matrix,
\(\|A-B\|_F^2\le (2+4g)d+4gE\), by two squared triangle
inequalities, using \(A_*\) as a competitor for \(S_{\rm est}\). Now
apply (5) and the factor-six readout guarantee. This gives (1).

The first batch uses \(4sm\) columns and the second \(2pm+r\).
There are two adaptive rounds regardless of \(L\); linear algebra
within each round may be done at each node independently once its
descendant frames are known. \(hm\le L\), \(h2^h\le L\) for \(L\ge4\),
and direct evaluation at \(L=1,2,3\) gives \(r\le2kL\) there as well.
Thus the displayed query bound follows and covers both rank choices.
For the smaller rank choice, divide the same exact query formula by
\(kL\) to obtain a quantity tending to zero as \(h\to\infty\).

In the binary schedule \(\mathcal V\) consists of binary HSS matrices.
Consequently the explicit greedy routine applied to \(S_{\rm est}\)
only converts it to the telescoping factors in exact arithmetic: its
error bound is zero. Equation (5) and the same signed readout argument
give the binary factor by setting \(p=k\) and \(m=L\).

Here are resource counts for a simple dense implementation. There
are fewer than \(N\) nodes in each relevant tree and every frame has
at most \(N\) rows and columns. Acquisition uses two SVDs at every
retained non-root node, besides \(2Nsm\) Gaussian test entries and
at most \(6Nsm\) Gaussian draws for the labels. Every other
matrix construction during acquisition/readout is a product or
addition of matrices of extent at most \(N+q\); in fact \(r\le N\)
and \(s\le256N\), with at most a constant number per node. The
scale matrices and the initial binary fit use at most a constant
number of such products and SVDs per binary node. The two (7)
optimizations use at most \((16LRM)^2=2^{30}N^{16}L^2\) iterations
each. Each iteration uses at most three symmetric eigendecompositions
and a fixed number of matrix products per node. A signed symmetric
eigendecomposition can use an SVD of the matrix shifted by
\((1+\|M_{\rm sym}\|_F)I\), then subtract the shift from the values.
Pseudoinverses use SVD and zero comparison. The Schur complement
rounding uses at most two eigendecompositions per node and orientation.
These counts give the stated \(2^{50}N^{22}\) upper bound with
schoolbook products, \(L\le N\), and the normalized SVD charge.
There is no iteration bound depending on a norm ratio or a condition
number. The proof works at \(E=0\), using the zero-scale branch.

| Axis | Against AMSEL26-T13 (general black box) | Against AMSEL26-T6 and FANG26 (general explicit access) |
|---|---|---|
| A: assumptions | Same \(A,k,L\), no PSD or locality condition. | Same matrices and rank target, weaker access to input. |
| B: squared error and queries | At most \(1028kL\); logarithmic-squared improvement in depth at fixed \(k\) and a depth-linear bound for all ranks. The smaller-rank coarse schedule saves queries asymptotically with the indicated rank-dependent factor. | No claim to improve their explicit error bounds for every pair \((L,k)\); extra access is not free, but the algorithm only needs the stated matvecs instead of reading \(N^2\) entries. |
| C: operations and adaptivity | Two adaptive oracle batches instead of a new independent adaptive sketch on each compressed level. Larger polynomial extra work in the worst case, chiefly the final recompression. | Adds two oracle batches and a dense intermediate. The explicit branch is polynomial but not claimed faster than either explicit reference. |

The comparisons use the references specified in the task: Amsel et al.,
*Quasi-optimal Hierarchically Semi-separable Matrix Approximation*, SIMAX
47(2), 2026, pp. 586–621, arXiv:2505.16937, Thms. 6 and 13
(general real matrices, exact SVD model, respectively explicit and
matvec access as described in the task); and Fang, *Depth-independent
approximation at fixed hierarchically semiseparable rank*, preprint
2026-11-27, doi:10.5281/zenodo.24596345 (general real matrices, explicit
access, exact SVD model, deterministic polynomial-time squared factor
\(\min\{2L-1,2(k+1)+\delta\}\) for \(0<\delta\le1\)).
No approximation theorem from these papers is needed as a proof premise.
Checkpoint bases here use independent masked tests of the *original*
operator, not dense-front block nullification or an identical reused
compressed sketch. Orthogonal-front readout and the all-node charging
in (4)–(5) are the new algorithmic steps.

## 7. Implementation and Lean

`algorithm/coarse.py` implements A–C. `algorithm/rounding.py` implements D,
using symmetric eigensolvers instead of the equivalent shifted SVD
and allowing earlier certified termination at the sum of the separate
sibling singular-value tails. `algorithm/solve.py` selects the theorem
parameters whenever the full selected schedule fits the input budget. With a
smaller budget it searches feasible checkpoints, sketch widths and working
ranks; the theorem makes no claim about those smaller parameter
choices. The public-range binary rounding always uses the direct
branch \(L\le2k\). The sample oracle also tests the same readout on
actual matrices without exposing explicit entries. The only matrices
formed densely are computed from the replies. Numerical near-zero
eigenvalues in pseudoinversion are thresholded in the floating-point
code.

`formal/` defines the actual binary HSS class by the ranks of its
dyadic cut rows and columns, squared Frobenius error, and the two-batch
matvec interface. The complete randomized guarantee is marked `stated`.
The cancellation of the inner blocks, finite signed-readout second
moment identity and matrix-level bound, Frobenius frame isometry,
the projected regression split (3), and the rank-constrained
recompression composition inequality are marked `proved`.
The Gaussian inverse moments, rank oversampling
aggregation and explicit scaled rounding are proved on paper above;
they are not certified by Lean.

## 8. Theorem 2: square-root depth by a shared virtual-front pass

This variant does not read wide fronts densely. Fix the same unrestricted
\(k,L,A,N\) and exact arithmetic model. Use the following parameters:
\[
a=\lceil\sqrt L\rceil,\quad D'=\max(1,L-a),\quad
m'=\lceil D'/a\rceil,\quad p'=km',\quad K=k+2p',\quad C=2^{175}.
\]
The outer depths are \(\min(ja,D')\), \(j=1,\ldots,m'\). Use
\(s'=256p'\) there. The inner stage is binary of depth \(a\), working rank
\(K\) and sketch width \(256K\). Let
\[
q' = 1026 p' m'+ (1026a+2)K,\qquad
G'=2^{15}(k+1)(1+C)^2(1+a).
\]
**Theorem 2.** The algorithm below uses exactly \(q'\le16500 kL\)
forward/transpose columns in three adaptive batches, at most
\(2^{51}N^{22}\) extra operations in the SVD charge model, and produces
rank-\(k\) binary HSS factors with \(\mathbb E\|A-B\|_F^2\le G'E\).
One may instead choose the binary schedule of Theorem 1 when
\(12(1+CL)\le G'\). The resulting bound is the minimum of the two,
so the depth-linear bound continues to hold at growing ranks. The
new \(O((k+1)\sqrt L)\) estimate is sublinear for fixed \(k\),
and, for example, is \(o(L)\) on any regime with \(k=o(\sqrt L)\).
It is not a uniform \(o(L)\) claim for arbitrary growing \(k\).

The same construction has a sublinear-query variant. Replace \(p'=km'\)
by \(p'=k\lceil\sqrt{m'}\rceil\), recomputing \(K=k+2p'\). It uses at
most \(22000 k L^{3/4}\) queries and has squared factor at most
\(2^{15}(k+1)(1+C)^2(1+a)(1+\sqrt a)\). The error is
\(O_k(L^{3/4})E\) for fixed rank. This is a parameter tradeoff,
not an \(O(L)E\) claim uniform in \(k\) with sublinear-in-depth queries.

### 8.1 Algorithm and simulation

1. Use A–B of `CHECKPOINT` with the outer schedule above. Store both
   the inside-front child frames \(H_I^u,H_I^v\) and the resulting
   \(U_I,V_I,F_I,G_I\). At the root \(U_0,V_0\) have zero columns.
   Use only the two cross types of C to form \(\widehat Z\); do not
   make the outer \(r\)-column detail readout.
2. For each outer front, including the root, form the rectangular
   coordinate maps
   \[
   P_I=H_I^u-U_I(U_I^\top H_I^u),\qquad
   Q_I=H_I^v-V_I(V_I^\top H_I^v).
   \]
   Their columns are in the **unrotated child coordinates**, not
   the detail eigenbasis. On an outer leaf the front is the identity
   in its physical coordinates. The unpadded coordinate tree of a
   non-leaf front has leaves of size \(p'\) (the retained child blocks)
   and depth equal to the gap to the next outer depth. The outer leaf
   has the original binary tree below it, of depth \(L-D'\) and leaf
   size \(2k\). Each of these depths is at most \(a\). Pad all fronts
   to the same binary depth \(a\) and leaf size
   \(b=\max(p',2k)\): put the original leaves in the leading dyadic
   subtree and put their original coordinates first in each padded
   leaf, extending all maps by zero. Inferring the dyadic depths and
   doing this padding uses only the previously declared dimensions.
   Write \(P=(P_I)_I,\ Q=(Q_I)_I\) for the padded maps concatenated
   by groups.
3. On the virtual operator
   \(M=P^\top(A-\widehat Z)Q\), consider the bundle of diagonal
   groups \(M_{II}\). One simultaneous query sends one virtual
   vector \(x_J\) per group via the single physical probe
   \(\sum_J Q_J x_J\). Subtract \(\widehat Z\sum_J Q_J x_J\) from
   the reply and obtain all outputs by applying \(P_I^\top\).
   The analogous transpose query interchanges the maps and uses
   \(A^\top-\widehat Z^\top\). Use the following two phases:
   - For the inner basis phase, for each orientation independently
     draw one sign per *outer group*. Hold these signs fixed across
     all the inner basis queries in that orientation. Run A–B of
     `CHECKPOINT` at all depths \(1,\dots,a\), with identical
     \(b2^a\)-row Gaussian inputs and labels in every group, and
     with the local rank cap \(K\). Sign the common inputs by their
     group sign, and sign each group's outputs by its group sign.
     This is exactly masked acquisition of a fixed aliased matrix
     within each group for that orientation. Within the SVD rule
     use \(\min(K,\text{front dimension})\) retained columns, so it
     works when \(b<K\).
   - Once all inner frames are fixed, perform C in parallel across all
     groups and inner nodes. In each depth's cross tests, every node
     in every group has its own fresh independent signs. Pad the
     retained frames with zero columns to width \(K\) for this test;
     for its estimator use just the first actual retained-width reply
     columns. For the last detail test include the root detail of
     each group and give every detail front its own fresh sign and
     padded identity of width \(2K\). Subtract the inner cross
     estimate in that test, as in C. Form the block diagonal
     matrix \(\widehat M\) of the resulting inner models, with no
     off-group blocks.
4. Form the explicit surrogate
   \(A^\sharp=\widehat Z+P\widehat M Q^\top\). Apply
   `EXPLICIT-ROUND` at the original \(L,k\) to \(A^\sharp\).

The maps used to simulate the inner basis probes are fixed after the
outer bases, so these probes and the outer cross probes belong to one
adaptive batch. Subtracting \(\widehat Z\) acts on their *replies*.
The final inner readout depends on the inner frames, not on any
other readout reply. Thus the three batches are: outer basis
probes, outer cross plus inner basis probes, and inner readout.

### 8.2 Approximation proof

Let \(S\) be the projection onto the outer fixed-basis space,
let \(Z_0\) be its cross portion as in (6), and let \(S_{\rm d}=S-Z_0\).
Define the noise matrix
\[
T=A-S+Z_0-\widehat Z,\qquad u=\|T\|_F^2.
\]
It has zero same-front detail blocks, by the two orthogonalities
from Section 4: \(A-S\perp\mathcal V\), and the cross types are
orthogonal to the detail-diagonal types. The cross estimate and (5),
writing \(\rho=m'k/p'\), give
\[
\mathbb E u\le3\mathbb E\|A-S\|_F^2\le6(1+C\rho)E.                \tag{8}
\]

Indeed \(P_I P_I^\top=F_I F_I^\top\) and
\(Q_I Q_I^\top=G_I G_I^\top\), since these products are the
projectors onto the portions of \(H_I^{u,v}\) orthogonal to the
retained frames. Hence \(PP^\top=QQ^\top=I_N\).
Using the orthogonality and zero-block facts above, \(M_{II}=P_I^\top
A Q_I\) and the off-group matrix of \(M\) is \(P^\top TQ\);
its squared Frobenius norm is \(u\) (and in particular at most \(u\)).

The comparator \(M_{*,I}=P_I^\top A_* Q_I\) has all its off-diagonal
binary block row and column ranks at most \(K\), in the padded
coordinate tree. Before the two complementary projections, the
matrix \((H_I^u)^\top A_* H_I^v\) has these ranks at most \(k\):
each binary cut in the front corresponds to a union of the correct
child checkpoints, which is an original binary subtree. Left and
right compressions are block diagonal with respect to that cut,
and restriction to the front does not increase rank. At the coarse
leaves this statement is just the original rank constraint, with
the front maps equal to the identity. Multiplying by the complementary
projectors inside the front changes this matrix by a matrix of rank
at most \(2p'\): if \(P_u,P_v\) denote the two rank-\(p'\) retained
projectors in front coordinates, the change is
\(-P_u X-(I-P_u)X P_v\). Padding preserves these rank bounds;
cuts above the embedded dyadic subtree have zero cross-blocks.
Also, for every set of outer frames,
\[
\sum_I \|M_{II}-M_{*,I}\|_F^2\le \|P^\top(A-A_*)Q\|_F^2=E.       \tag{9}
\]

Condition on the outer frames and their cross estimates. In the
forward inner basis phase, its sign for group \(I\) being \(\xi_I\),
the exact virtual diagonal target observed by the broadcast probes
is \(M_{II}+\Lambda_I\), with
\(\Lambda_I=\sum_{J\ne I}\xi_I\xi_J M_{IJ}\). The signs are
fixed during the entire batch, independent of the Gaussian masks.
They have zero mean leakage and, by the same squared moment
calculation as in Section 4,
\[
\mathbb E_\xi\sum_I\|\Lambda_I\|_F^2
 = \sum_{I\ne J}\|M_{IJ}\|_F^2\le u.
\]
The transpose orientation has the symmetric argument with its own
independent sign vector. The one-sided version of (5), with
working rank \(K\) and \(a\) depths, gives error at most
\((1+Ca)\|M_{II}+\Lambda_I-M_{*,I}\|_F^2\) in expectation for the
row projection of this aliased matrix, conditional on the signs.
This bound still applies if some front has dimension less than
\(K\): there is then no loss at that front. The nontrivial
SVD truncations have exactly rank budget \(K\).

For the same learned one-sided projection \(\mathcal P\), the
true group's error is at most twice the aliased error plus
\(2\|\Lambda_I\|_F^2\), by the squared triangle inequality and
contractivity of \(I-\mathcal P\). The norm of
\(M_{II}+\Lambda_I-M_{*,I}\) squared averages to the sum of
the two squared norms, because the alias is centered.
Use (9), bound the column errors in the same way, and include
the off-group errors. The expected squared projection error for
the **whole** virtual operator \(M\) to its block diagonal
fixed-basis model is at most \(9(1+Ca)(E+u)\).

The factor-six signed readout proof applies unchanged to this
model on the full list of inner groups: every cross or detail
row/column frame is supported on one group in the virtual
coordinates. Off-group errors are just more off-block terms
in the variance sums. The row detail frames from *all* groups
remain mutually orthogonal in those coordinates. Unequal frames
are handled by the padded identities, with contractions as
in Section 4. The virtual oracle implements those exact products,
so no independent error model beyond the displayed sign average
is needed. Thus the expected squared error of \(\widehat M\)
is bounded by \(54(1+Ca)(E+\mathbb E u)\). Since
\(A-\widehat Z=PMQ^\top\), multiplying by \(P,Q^\top\) cannot
increase the virtual Frobenius errors. By (8) this proves
\[
\mathbb E\|A-A^\sharp\|_F^2
\le 54(1+Ca)(7+6C\rho)E .
\]
This is at most \(512(1+C)^2(1+a)E\) in the full schedule
\(\rho=1\). In the sublinear-query variant, use \(\rho\le\sqrt{m'}\le
\sqrt a\) and multiply that bound by \(1+\sqrt a\). The composition
estimate in Section 6 with \(g=6(k+1)\) now gives the stated factors.
All the estimates also apply at \(E=0\).

### 8.3 Counts, comparison, and implementation

The first two phases spend \(1026p'm'\) outer columns. The
inner basis and cross stages spend \(1026Ka\) columns and the
last detail stage exactly \(2K\). Here \(m'\le a\) follows from
\(D'\le L\le a^2\); also \(K\le3ka\) and \(a^2\le4L\).
Thus \(q'\le(4104a^2+6a)k\le16440kL\le16500kL\).
For the thinner schedule \(p'\le2k\sqrt a\) and \(K\le5k\sqrt a\),
so \(q'\le7192k a^{3/2}\le22000k L^{3/4}\).
The outer leaves have at least \(p'\) physical coordinates:
for \(L\ge2\), \(L-D'\ge a-1\), so their size is at least
\(2^ak\ge ak\ge p'\); \(L=1\) has size \(2k\).
The inner padded dimension is \(b2^a\le N^2\):
\(a\le L\), \(b\le k(L+2)\), and \(L+2\le2N\).
There are fewer than \(N\) outer fronts and fewer than \(2^{a+1}\le N\)
inner nodes per front. Besides the stated acquisition costs per
node, simulating each column uses one constant-size list of
products per chart and subtraction of \(\widehat Z\); products
are between arrays of extents at most \(N^2+q'\), with
\(q'\le16500N\). Counting the fixed loops in steps 1–4 by
schoolbook matrix products and at most two basis SVDs per
inner node gives fewer than \(2^{40}N^{10}\) operations before
the final recompression. The latter has the Section 6 count,
giving \(2^{51}N^{22}\) in total.

| Axis | AMSEL26-T13 | AMSEL26-T6 and FANG26 |
|---|---|---|
| A | Same all-real input class and \(k,L\ge1\). | Same class, but no explicit input access. |
| B | At most \(16500kL\), a fixed-rank square-root depth bound and depth-linear fallback. No claim of uniform sublinearity for growing ranks. | Not an improvement in the explicit-access model; uses fewer than a full matrix read in the large-\(L\) regime, while preserving the original rank. |
| C | Three adaptive batches, with more polynomial extra work. Inner fronts are processed in parallel using the same query columns. | Uses additional sketching and a dense inferred surrogate; no improvement in time claimed. |

The new step is the simultaneous view of the front diagonals after
subtracting the outer cross estimate. The shared signs are used
to bound off-group leakage; they are not being substituted for
the Gaussian sketch distribution in an existing approximation theorem.
`algorithm/bundled.py` implements this complete algorithm.
`algorithm/solve.py` uses the Theorem 2 schedule if it fits,
or the recommended binary schedule when its factor is smaller
and it fits. For smaller budgets it chooses feasible outer and
inner widths/ranks and runs the same shared-front construction;
only the full theorem schedule carries the factor above. If no
two-stage schedule fits, it tries the flat checkpoint algorithm.
`algorithm/check.py` tests the virtual products and complete
surrogate on nonsymmetric exact HSS matrices with dense leaf
diagonals, and checks the query count against the formula.
The optional `HSS_THEORY_THIN=1` setting selects the thinner full
schedule if it fits the input budget.

The three-batch conclusion is stated in Lean as
`HSSApprox.bundled_checkpoint_approximation`. The matrix lemmas used
for the signed virtual leakage, rank increase to \(k+2p'\), lifting
the Frobenius error, and the exact batch budget are checked in Lean.
The full randomized construction and its integrated error estimate
are not formalized.
