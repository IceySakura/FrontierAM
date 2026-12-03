# Nonadaptive and displacement-structured black-box HSS approximation

## 1. Result and model

Let \(k,L\geq 1\) be integers, \(N=2^{L+1}k\), and let the tree be the
consecutive dyadic partition of \([N]\) with \(2k\)-element leaves. Write
\(\bar t\) for the sibling of a nonroot node \(t\); a node also denotes its
index set. Set
\[
\mathcal S_{L,k}
 =\{C\in\mathbb R^{N\times N}:
        \operatorname{rank}C[t,t^c],\operatorname{rank}C[t^c,t]\leq k
        \text{ for every nonroot }t\},
\qquad
E_{L,k}(A)=\min_{C\in \mathcal S_{L,k}}\|A-C\|_F^2 .
\]
Only \(Ax\) and \(A^\top x\) queries are charged, one per column. All
postprocessing uses exact real arithmetic, including comparisons, Gaussian
samples, and exact SVDs at the cost specified in the problem. The input is
an arbitrary real matrix, without symmetry, a gap, or a bound on its entries.

**Theorem 1 (nonadaptive, or two rounds with less postprocessing).**
Put \(K=2^{20}\). There are two algorithms with the following bounds:

| Algorithm | Total matvecs | Adaptive rounds | Extra arithmetic | Expected squared error |
| --- | ---: | ---: | ---: | ---: |
| G | \((66L+4)k+1\) | 1 | \(O(Nk^2L^2)\) | \(\le 4KL E_{L,k}(A)\) |
| W | \((66L+4)k\) | 2 | \(O(Nk^2L)\) | \(\le 4KL E_{L,k}(A)\) |

Both output a member of \(\mathcal S_{L,k}\) on **every** outcome (including
null events), in telescoping form. A round means that none of the queries
in that round depends on any of its answers. In particular, in G **every
query vector is chosen before the first answer**, even though the processing
of the answers is bottom-up. These are improvements in query parallelism,
not in the asymptotic number of queries or the error factor. No closure of
OP-00176 or OP-00177 is claimed.

## 2. A local sketch bound

Use independent standard real Gaussian entries in all matrices described
as Gaussian. For a rectangular matrix \(F\) with between \(k\) and \(2k\) rows,
partition its columns arbitrarily into nonempty groups \(j\). Put \(p=16k\).
Let \(\mathsf D=\operatorname{diag}(G_j)\), where \(G_j\) has one row per
column in group \(j\) and \(p\) columns. Let \(H\) be an independent
Gaussian matrix with \(p\) columns and as many rows as \(\mathsf D\) has
columns. If \(P\) is the projector onto a top \(k\) left singular space of
\(F\mathsf D H\), with an orthonormal completion if needed, then
\[
  \mathbb E\|(1-P)F\|_F^2
       \le K\min_{\operatorname{rank}M\le k}\|F-M\|_F^2.             \tag{1}
\]
Here and below \(1\) in a matrix expression is the identity of the indicated
size. Rank-deficient cases of \(F\) are allowed. In the algorithm the number
of rows of \(F\) is exactly \(2k\).

**Gaussian moment estimates.** We use one published tail bound here:
Halko, Martinsson and Tropp, *Finding Structure with Randomness*, SIAM
Review 53(2), 2011, Proposition 10.4 (arXiv:0909.4061, Appendix A.2,
Proposition 28 in the current HTML numbering). For a standard real Gaussian
\(g\) of size \(d\times p\), \(p\ge d\ge 2\), it bounds
\[
 \Pr(\|g^\dagger\|_2>u)\le
 (2\pi a)^{-1/2}(e\sqrt p/(a u))^a,\qquad a=p-d+1,\quad u>0.
\]
It applies for \(2\le d\le 2k,\ p=16k\) here. For \(d=1\) in the argument
below, append a second independent Gaussian row and use Rayleigh
monotonicity on the principal submatrix for both extreme eigenvalues.
For \(W=gg^\top/p\), the bound gives
\[
 \mathbb E\lambda_{\min}(W)^{-2}
 =\mathbb E\| (g/\sqrt p)^\dagger\|_2^4
 \le 4^4\bigl(1+4/(a-4)\bigr)\le512.
\]
Indeed \(a\ge 14k+1\), \(ep/a<4\), and the tail integral above level \(4\)
is at most \(4\int_4^\infty u^3(4/u)^a\,du\); below level \(4\) use the
bound \(1\) on probability. All these Gaussians have full row rank almost
surely, by the nonzero minor polynomial test and their Lebesgue densities.

For completeness, to bound \(\mathbb E\lambda_{\max}(W)^2\), take a
\(1/2\)-net on the unit sphere in \(\mathbb R^d\) of size at most \(5^d\)
(disjoint radius \(1/4\) balls around a maximal separated set lie in the
radius \(5/4\) ball). The operator norm is at most twice its maximum on the
net. For a fixed net point \(v\), \(\|g^\top v\|_2^2\) is \(\chi_p^2\),
with moment generating function \(2^{p/2}\) at \(1/4\), by the Gaussian
integral. The union bound gives
\(\Pr(\lambda_{\max}(W)>y)\le5^d 2^{p/2}e^{-py/16}\le e^{-py/32}\)
for \(y\ge32\), since \(d\le p/8\). Tail integration yields at most
\(32^2+2(32/p)^2\le2048\). Consequently
\(\mathbb E\kappa(W)\le\sqrt{2048\cdot512}=1024\), where
\(\kappa=\lambda_{\max}/\lambda_{\min}\) acts on positive definite Gram
matrices.

**Block restriction.** Let \(V\) be an orthonormal basis of the row space
of \(F\), viewed as a matrix with \(d\le2k\) columns. The \(d=0\) case of
(1) is immediate. Partition the rows of \(V\) into the same groups. The
Gram matrix after the first sketch is
\[
 S=\sum_j V_j^\top G_j G_j^\top V_j/p.
\]
Conditional on all \(G_j\), it is the average over independent fair signs
of
\((\sum_j\epsilon_j V_j^\top G_j)(\sum_j\epsilon_j V_j^\top G_j)^\top/p\).
Unconditionally each signed sum is a standard \(d\times p\) Gaussian:
per-column covariance is \(\sum_j V_j^\top V_j=1\) and columns are
independent. Thus each of the finitely many signed Gram matrices is positive
definite almost surely, as is \(S\). The two functions
\(\lambda_{\max}^2\) and \(\lambda_{\min}^{-2}\) are convex on positive
definite matrices. Indeed, the extreme eigenvalues are respectively the
maximum and minimum of the unit-vector quadratic forms, and \(x^2\) is
increasing convex on \(x\ge0\) while \(x^{-2}\) is decreasing convex on
\(x>0\). Jensen and the same Cauchy--Schwarz estimate give
\(\mathbb E\kappa(S)\le1024\), irrespective of the number or sizes of the
groups.

Conditional on \(\mathsf D\), \(V^\top\mathsf D H/p\) has the law of
\(S^{1/2} g/\sqrt p\): its independent columns are centered Gaussian with
covariance \(S/p\). Thus its Gram \(T\) satisfies
\(\mathbb E[\kappa(T)\mid\mathsf D]\le1024\kappa(S)\), by the Rayleigh
bounds for \(S^{1/2} W S^{1/2}\). In particular
\(\mathbb E\kappa(T)\le K\). For any left projector \(Q\),
\[
 \lambda_{\min}(T)\|(1-Q)F\|_F^2
 \le \|(1-Q)F\mathsf D H/p\|_F^2
 \le \lambda_{\max}(T)\|(1-Q)F\|_F^2 ,
\]
because every row of \((1-Q)F\) belongs to the row space of \(F\).
Compare the sketched minimizer with the top \(k\) left space of \(F\);
the deterministic SVD identity here is Eckart--Young (the best Frobenius
rank-\(k\) error is the sum of squared singular values beyond \(k\)).
This proves (1), including the zero-residual case. Tensoring the
two sketch stages does not assert that their product is itself Gaussian.

## 3. The shared basis stage

For each depth \(h=1,\ldots,L\), draw probes independently across depths
and directions. For the forward batch, on each node \(j\) at depth \(h\)
put \(X_h[j,:]=G_j H_j\), with \(G_j\) of size \(|j|\times p\) and
\(H_j\) of size \(p\times 2p\), all independent. Query the \(2p\) columns
of \(Y_h=AX_h\). Make a separate, identically specified batch for
\(A^\top\). This costs \(4pL=64kL\) queries. The leaf diagonal of \(A\)
and all other entries are unknown.

Compute the left bases bottom-up. At a leaf \(t\), take \(J_t=1_{2k}\).
At an internal nonroot node, \(J_t=\operatorname{diag}(U_{t_1},U_{t_2})\),
where the child matrices \(U_c\) are orthonormal \(k\)-frames in their
physical coordinates. In either case \(J_t\) has \(2k\) orthonormal
columns. From the SVD of \(H_t\), obtain a \(2p\times p\) orthonormal
matrix \(R_t\) in its nullspace. Use a top \(k\) left singular frame
\(Q_t\) of \(J_t^\top Y_h[t,:]R_t\), set \(U_t=J_t Q_t\), and write
\(W_t=J_t Q_t^\perp\) for the \(k\) discarded columns. The frame
\(Q_t^\perp\) is the orthonormal complement *in \(2k\) coordinates*.
Repeat on the transpose probes to obtain \(V_t\) and discarded frames
\(W'_t\).

**Why (1) applies.** The diagonal contribution vanishes regardless of
its rank since \(G_t H_tR_t=0\). Conditional on all deeper batches and on
\(H_t\), the matrix being compressed is \(F=J_t^\top A[t,t^c]\), and the
blocks \(H_j R_t,\ j\ne t\), are mutually independent standard \(p\times p\)
Gaussians independent of the block \(G_j\)'s. Hence the small SVD is
exactly on the data in (1). The argument for \(A^\top\) is identical.
There is no conditioning on the other outputs at depth \(h\) and no
claim of independence among node errors at that depth.

**Error accounting.** Define a linear space \(\mathcal M(U,V)\) of
matrices whose leaf diagonal blocks are arbitrary and whose directed
sibling blocks have the form \(U_t C_t V_{\bar t}^\top\), for arbitrary
\(k\times k\) matrices \(C_t\). The leaf diagonals and directed sibling
blocks partition the entries. Nesting implies \(\mathcal M(U,V)\subseteq
\mathcal S_{L,k}\): restricting an ancestor's left frame to \(t\) lies in
the span of \(U_t\), and \([N]\setminus t\) is the disjoint union of
the siblings along its ancestor path. The same argument holds on the right.
The output can thus be encoded by the \(Q_t\)'s and the analogous right
transfers, with the \(C_t\)'s as the off-diagonal parts of the parent
coefficient blocks and the leaf diagonals as the last diagonal level.

Let \(\Pi=\Pi_{U,V}\) be the Frobenius orthogonal projection onto
\(\mathcal M(U,V)\). On sibling blocks, this is \(A[t,\bar t]\mapsto
U_t U_t^\top A[t,\bar t]V_{\bar t}V_{\bar t}^\top\); on leaf diagonals it
is the identity. Let \(\Pi_U,\Pi_V\) impose only the left and right
conditions respectively. They commute, since they act on opposite sides
of each disjoint block. Pythagoras or the two commuting projections gives
\[
 \|(1-\Pi)A\|_F^2\le\|(1-\Pi_U)A\|_F^2+\|(1-\Pi_V)A\|_F^2.           \tag{2}
\]
To compute the first cost, in any node \(t\), the orthogonal complement
of \(U_t\) is the direct orthogonal sum of \(W_a\) over all descendants
\(a\subseteq t\) including \(t\). This follows from
\(J_tJ_t^\top=U_t U_t^\top+W_tW_t^\top\), by induction. In the sum of the
left losses over disjoint directed blocks \(t\times\bar t\), interchange
the sums over \(t\) and \(a\). For a fixed \(a\), the column sets
\(\bar t\) for ancestors \(t\supseteq a\) partition \(a^c\). Thus
\[
 \|(1-\Pi_U)A\|_F^2=\sum_{a\ne\mathrm{root}}\|W_a^\top A[a,a^c]\|_F^2. \tag{3}
\]
Let \(B_*\) be any comparator in \(\mathcal S_{L,k}\). In (1) use
\(J_a^\top B_*[a,a^c]\) as a feasible rank-\(k\) comparator, conditional
on the deeper batches. The resulting right-hand side is at most
\(K\|(A-B_*)[a,a^c]\|_F^2\) by contraction. At one depth the row supports
are disjoint, so these terms sum to at most \(K\|A-B_*\|_F^2\). Equations
(2) and (3), and the same proof on the transpose, give
\[
 \mathbb E\|(1-\Pi)A\|_F^2\le 2KL E_{L,k}(A).                       \tag{4}
\]
It is important that no estimate of a diagonal block has been used in
learning either basis. In particular there is no diagonal-estimation error
to transfer through a subsequent sketch.

## 4. Algorithm G: coefficient recovery without a second round

Before obtaining any oracle answers, also draw \(\Omega\) of size
\(N\times s\), independent of all earlier random variables, where
\(d=(L+2)k\) and \(s=2d+1\), and query \(Y=A\Omega\). For a leaf \(i\),
let \(Z_i\) have \(d\) orthonormal columns: the \(2k\) coordinate vectors
in \(i\), and the right physical frames \(V_{\bar t}\), extended by zero
to \([N]\), for nonroot ancestors \(t\supseteq i\) including \(i\).
These are on disjoint supports, and every row of every candidate in
\(\mathcal M(U,V)\) with row index in \(i\) lies in this template. Estimate
the rows in \(i\) by
\[
  \widetilde A[i,:]=Y[i,:](Z_i^\top\Omega)^\dagger Z_i^\top .
\]
Output \(\Pi\widetilde A\).

Fix the bases, write \(A_i=A[i,:]\), \(R_i=A_i(1-Z_i Z_i^\top)\) and
\(X_i=Z_i^\top\Omega\). We have
\[
 \widetilde A[i,:]=(A_i Z_i+R_i\Omega X_i^\dagger)Z_i^\top
 \quad\text{almost surely}.
\]
The two Gaussian components \(X_i\) and \((1-Z_iZ_i^\top)\Omega\) are
independent by orthogonal invariance and covariance zero; crucially the
query \(Y\) is not used for bases. Conditional on \(X_i\), the mean of
the correction is zero and its expected squared Frobenius norm is
\(\|R_i\|_F^2\|X_i^\dagger\|_F^2\), by expanding the sums over independent
columns of \(R_i\Omega\). We use Halko--Martinsson--Tropp, cited above,
Proposition 10.2 (arXiv HTML Appendix A.3, Proposition 30): for a
standard real \(d\times s\) Gaussian with \(s-d\ge2\),
\(\mathbb E\|X_i^\dagger\|_F^2=d/(s-d-1)\). Here \(d\ge3\),
\(s=2d+1\), so the ratio is 1.

The per-leaf template projection \(\mathcal T\), defined by right
multiplication by \(Z_i Z_i^\top\) on leaf \(i\), is Frobenius orthogonal,
and its range contains \(\operatorname{ran}\Pi\). Hence
\(\Pi\mathcal T A=\Pi A\) and \(\|(1-\mathcal T)A\|_F^2\le
\|(1-\Pi)A\|_F^2\). Conditional on the bases,
\[
 \mathbb E\|A-\Pi\widetilde A\|_F^2
 =\|(1-\Pi)A\|_F^2+\mathbb E\|\Pi(\widetilde A-\mathcal T A)\|_F^2
 \le 2\|(1-\Pi)A\|_F^2 .
\]
The sum of the regression variances needs no independence across leaves.
Combine with (4) and count \(64kL+2d+1\) queries. At a singular least
squares design use the pseudoinverse or a zero coefficient fallback;
neither choice changes the expectation or the output class.

## 5. Algorithm W: a two-round orthogonal tree sketch

In each of the left and right coordinates, the \(W_t\) over nonroot nodes
(embedded on their supports) and the \(2k\) columns \(J_{\rm root}\) formed
from the root's two child frames give a full orthonormal basis. This is the
telescoping orthogonal decomposition used in (3). Let \(M\) be \(A\)
in these two bases. For any \(C\in\mathcal M(U,V)\), its transformed block
\((t,s)\) vanishes when \(t,s\) are incomparable: \(W_t^\top C[t,t^c]=0\)
and \(W'_s\) is supported outside \(t\). (The root is comparable to all
nodes.) Therefore retention of just comparable block pairs is a
Frobenius orthogonal projection \(\mathcal P\) whose range contains
the transformed \(\mathcal M(U,V)\).

At each depth \(h=0,\ldots,L\), send forward queries from the right
orthogonal tree coordinates at that depth: the test is \(b_h\) columns,
with \(\epsilon_s I_{b_h}\) in every block \(s\) of the depth and zero
elsewhere; \(b_0=2k\), \(b_h=k\) otherwise. Lift to physical coordinates
before sending the queries and analyze the replies in the left
orthogonal tree coordinates. Draw fair independent signs, using the sign
of a fresh standard Gaussian (and any choice at zero). For each row
node \(t\) of depth at least \(h\), keep the resulting row block,
multiplied by the sign of the unique ancestor \(s\) at depth \(h\).
This estimates \(M[t,s]\) where \(s\) is an ancestor of \(t\), including
equality. Use transpose probes, with independent signs and the same
construction, to estimate \(M[t,s]\) for \(t\) a **proper** ancestor of
\(s\). All queries in this paragraph form a single round. Fill the
incomparable positions with zero.

For a forward-estimated pair, the error is a sum of the other column
blocks at that depth times the signs \(\epsilon_s\epsilon_j\).
The competing nodes at that depth are disjoint from \(t\); the conditional
expected squared Frobenius norm is the sum of the squared norms of those
blocks. Each off-mask block \(M[t,j]\) with
\(\operatorname{depth}(j)\le\operatorname{depth}(t)\) is counted exactly
once in this way. Each other off-mask block is counted exactly once in
the transpose step, since that step uses strict ancestry. Therefore the
variance of the masked estimate, in Frobenius norm squared about
\(\mathcal P M\), is exactly \(\|(1-\mathcal P)M\|_F^2\). In particular
it is no greater than \(\|(1-\Pi)A\|_F^2\), by inclusion of the spaces.
Synthesize back to physical coordinates and project to \(\Pi\), as in
G; its conditional error is at most \(2\|(1-\Pi)A\|_F^2\). This gives
the claimed factor using (4) and costs \(64kL+2(2k+kL)\) queries.

## 6. Arithmetic, implementation details, and comparison

The algorithms only use standard SVD, pseudoinverse/least squares, matrix
multiplication, and orthogonal triangularizations. Square roots needed
for a thin QR (e.g. orthogonalization of an independent appended row
frame) are permitted by an SVD of a one-column matrix. On exceptional
rank-deficient designs one can return zero after a pivot test; on costly
exceptional paths no additional queries or operations are needed.
For measurability one may break SVD ties by sorting singular values and
orthonormalizing the projections of coordinate vectors in each tied
subspace, taking first nonzero choices. This is a Borel rule and no
argument assumes unique singular subspaces.

Here are explicit polynomial operation bounds, with absolute constants
in the multiplication/SVD cost convention. They count Gaussian draws as
operations. Write \(n_h=2^h\), \(m=2k\), \(p=16k\), and \(s=2(L+2)k+1\).
For the shared stage:

- Probe products and draws, both directions: bounded by an absolute
  constant times \(L(Np^2+Np)+p^2\sum_{h=1}^L n_h\).
- Applying child transfers to the replies to reach each depth costs
  at most a constant times \(L m^2p\sum_{h=1}^L n_h\). To see this,
  for each of the \(L\) RHS panels the sum of the number of blocks it
  passes through is at most \(\sum n_h\), and one such multiplication
  uses at most \(2m^2p\) scalar products of length one.
- Local \(H_t\)-nullification, small SVDs and transfers cost a constant
  times \((p^3+m p^2+m^2 p)\sum n_h\).

Since \(\sum_{h=1}^L n_h<N/k\), the total is \(O(Nk^2L)\). There is
no formation of dense physical frames in this stage. For G, first
reduce the coefficient probe by all right transfers, \(O(Nks)\).
The list of rows in \(Z_i^\top\Omega\) is built from root towards leaves:
on an edge to \(t\) append the \(k\) reduced rows at \(\bar t\), and at a
leaf append its \(2k\) physical rows. At each node maintain a thin QR
and an inverse triangular factor of the inherited row list. Appending at
most \(2k\) rows to a list of at most \(d\) costs \(O(sdk+dk^2+k^3)\):
orthogonalize the new columns of the transposed list against the old
orthogonal columns, perform a thin QR on the residual, and use the
block triangular inverse formula. Multiplying the resulting pseudoinverse
against the \(2k\times s\) reply at each leaf costs \(O((s+d)dk)\).
Retain the local leaf diagonal estimates and express the other estimated
leaf rows in their already known right template coordinates. Project onto
the corresponding left \(U_t\)'s by bottom-up contraction: at a node
there are at most \(L\) \(k\)-column panels for the ancestors'
interactions and each transfer costs \(O(k^3 L)\). This obtains directly
all \(C_t\), without forming \(\widetilde A\). The coefficient-stage
operation count is at most an absolute constant times
\[
 Nks+(1+\textstyle\sum n_h)((s+d)dk+k^3L)
 =O(Nk^2 L^2).
\]

For W, applying the left/right orthogonal tree analysis/synthesis to
all \(2(2k+kL)\) columns costs \(O(Nk^2L)\) by the same sum of the
numbers of transfer blocks. The mask storage is \(O(NkL)\), since
each node has at most \(L+1\) ancestors. To project from this mask to
output coefficients, work from the root down. For each nonroot node
store the coordinates of \(U_t\) (and \(V_t\)) in its proper ancestor
wavelet blocks, plus a \(k\times k\) retained--retained coefficient
block. These coordinates are inherited by multiplying by a \(k\times k\)
row block of the child transfer and appending the current discarded
coordinates. The root's \(2k\times2k\) sketch coefficient is already in
its child-retained coordinates. At a nonroot node, combine the inherited
retained--retained coefficient with the measured discarded--discarded
block at that node. For the two other \(k\times k\) quadrants, multiply
the stored proper ancestor coordinates against the mask blocks coupling
the ancestor wavelets with the node's wavelets. This is valid because a
retained frame is orthogonal to its own and all descendant wavelets, and
to all disjoint wavelets. Invert the local orthogonal change of coordinates
\([Q_t,Q_t^\perp]\) on the left and its right counterpart. At an internal
node the two off-diagonal quadrants are the required sibling couplings;
the two diagonal ones are the retained--retained blocks for the children.
At a leaf this recovers the physical leaf diagonal directly. The work at
node \(t\) is bounded by an absolute constant times
\(k^3(1+\operatorname{depth}(t))\); summing gives \(O(Nk^2L)\).

**A (coverage).** Same as all three references: arbitrary real input
and all positive integers \(L,k\), Frobenius error at exactly the target
HSS rank cap. This is not a noise-free recovery statement.

**B (queries and approximation).** Theorems G and W match AMSEL26-T13
in the orders \(kL\) and \(L\); the constants displayed here are
deliberately conservative and do not purport to improve the finite
constants of that reference. They operate without entry access. Against
the explicit guarantees AMSEL26-T6 (\(2L-1\) with root pairing) and
FANG26 (\(\min\{2L-1,2(k+1)+\delta\}\) for \(0<\delta\le1\)), the
error factors here are worse, especially for \(k\ll L\) versus FANG26.
Neither explicit theorem itself supplies a matvec algorithm with these
query counts. Simply reading the matrix takes \(N\) queries; neither
construction here does so.

**C (cost and parallelism).** AMSEL26-T13 with \(s=5k\) takes
\(O(Nk^2L)\) non-oracle operations. Its queries are adaptive across the
\(L\) levels, as stated explicitly in Section 4.4 of arXiv:2505.16937v2
(and as given by its lifted query formula, Eq. 15). W uses the same
arithmetic order with two rounds; G gives full query parallelism at the
cost of one additional factor \(L\) in arithmetic. The leading exact
SVD computations are on local \(O(k)\)-sized sketches and are parallel
within a level. AMSEL26-T6 uses \(O(N^2k)\) explicit arithmetic;
FANG26 uses polynomial explicit arithmetic with SDP and SVD
(here only compared as stated in the problem, not invoked).
The one-round query schedule is best possible **in number of rounds**:
with no round, the output law is independent of \(A\), whereas zero
expected loss on both distinct exact HSS inputs \(0\) and \(I\) would
require two distinct almost-sure outputs. There is no claim of
query-count or approximation-factor optimality.

## 7. Sources and proof boundaries

The two Gaussian pseudoinverse results specified in Sections 2 and 4 and
the classical SVD optimality identity are the external numerical
linear-algebra tools used by the proofs. The first two are from
N. Halko, P.-G. Martinsson and J. A. Tropp, *SIAM Review* 53(2)
(2011), 217--288, doi:10.1137/090771806, arXiv:0909.4061. Orthogonal
invariance of standard real Gaussians follows from their density
proportional to \(\exp(-\|x\|_2^2/2)\). The block-restriction moment
argument, independent physical probing, separate one-sided tree cost
decomposition, and the two coefficient stages are proved above; no
HODLR bound or assumption of adaptive Gaussian reuse is used. The
closest black-box comparison is Amsel et al., *SIAM J. Matrix Anal.
Appl.* 47(2) (2026), 586--621, arXiv:2505.16937v2, Algorithm 2 and
Theorem 13. The explicit comparison uses their Theorem 6 and Y. Fang,
*Depth-independent approximation at fixed hierarchically semiseparable
rank*, Zenodo, 2026-11-27, doi:10.5281/zenodo.24596345.

## 8. Depth-independent query count on a noisy, displacement-structured class

This is a separate result with a narrower pure relative guarantee. Its
additive guarantee below holds for all inputs. Fix known vectors
\(a,b\in[1,2]^N\) (they may be chosen as fixed functions of \(N\)).
Let \(D_a,D_b\) be their diagonal matrices and define the Sylvester
displacement
\[
 {\cal D}(M)=D_a M+M D_b,\qquad
 {\cal C}_k=\{M:\operatorname{rank}{\cal D}(M)\le k\},\qquad
 F_k(A)=\min_{M\in{\cal C}_k}\|A-M\|_F^2.
\]
The coefficients \(a_i+b_j\) lie in \([2,4]\). Thus \({\cal D}\) is
invertible by entrywise division, \({\cal C}_k\) is closed, and the minimum
is attained. Displacement rank is *not* the HSS rank.

**Theorem 2 (robust displacement transfer).** In the same model, with
at most \(8k+8\le16k\) queries in two rounds and \(O(N^2 k)\) extra
arithmetic, one can return \(B\in\mathcal S_{L,k}\) satisfying
\[
 \mathbb E\|A-B\|_F^2 \le 8L E_{L,k}(A)+80L F_k(A).                  \tag{5}
\]
For the subclass \(F_k(A)\le E_{L,k}(A)\) the bound is \(88L E_{L,k}(A)\).
The algorithm does not need a certificate of the subclass hypothesis or
an estimate of either optimal error.

**Proof.** Put \(T={\cal D}(A)\), and draw an \(N\times s_0\) standard
Gaussian \(\Omega\) with \(s_0=2k+2\). Compute
\(Y=T\Omega=D_a(A\Omega)+A(D_b\Omega)\) with two batches of \(s_0\)
forward products. Obtain an orthonormal \(N\times s_0\) frame \(Q\)
containing the columns of \(Y\) by SVD, completing arbitrarily when
needed. This is possible since \(N\ge4k\ge s_0\). Compute \(T^\top Q\)
from \(D_b(A^\top Q)+A^\top(D_a Q)\) with two more batches of \(s_0\)
products, and form \(\widehat T=Q(T^\top Q)^\top\).

For clarity, the standard Gaussian range-finder estimate in *squared*
Frobenius norm is
\[
 \mathbb E\|T-\widehat T\|_F^2
 \le \Bigl(1+\frac{k}{s_0-k-1}\Bigr)
     \min_{\operatorname{rank}H\le k}\|T-H\|_F^2.                   \tag{6}
\]
This is the squared-error estimate in the proof of Halko--Martinsson--Tropp
(2011), Theorem 10.5; here is the derivation to include \(k=1\) and
degenerate \(T\). Write \(T=T_1+T_2\) from a full SVD with \(k\) head
right vectors \(V_1\) and remaining vectors \(V_2\). Put \(X_j=V_j^\top
\Omega\). The candidate \(Y X_1^\dagger V_1^\top\) lies in the sampled
range and its head term reconstructs \(T_1\) almost surely. Its error
squared is \(\|T_2\|_F^2+\|\Sigma_2 X_2 X_1^\dagger\|_F^2\), by
orthogonality on the right. The conditional expectation of the second
term is \(\|T_2\|_F^2\|X_1^\dagger\|_F^2\) given \(X_1\), by independence
of the Gaussian SVD coordinates. Proposition 10.2, as in Section 4
(including \(m=1\), or directly the inverse \(\chi^2_{s_0}\) moment
\(1/(s_0-2)\)), gives (6). Orthogonal projection onto \(Q\) can only
decrease this error. The null-event choices of \(Q\) are harmless.

Now form \(\widetilde A={\cal D}^{-1}(\widehat T)\), without any entry
queries to \(A\). For any \(M\in{\cal C}_k\),
\(\|T-{\cal D}(M)\|_F^2\le16\|A-M\|_F^2\), and
\(\|A-\widetilde A\|_F^2\le\frac14\|T-\widehat T\|_F^2\).
Equation (6), with ratio less than 2, gives
\(\mathbb E\|A-\widetilde A\|_F^2\le8F_k(A)\).

Apply the published explicit approximation AMSEL26-T6, Algorithm 1
with exact local SVD and exact diagonal correction, to \(\widetilde A\).
The specialization used here is: for any real matrix of size \(2^{L+1}k\)
and the balanced tree with leaves of size \(2k\), there is a deterministic
explicit-entry algorithm of cost \(O(N^2k)\) with output in
\(\mathcal S_{L,k}\) and squared error at most \(2L\) times the best
squared error in that class. The tree and rank are unchanged when
passing from \(A\) to \(\widetilde A\). Let \(C\) be any comparator in
\(\mathcal S_{L,k}\). Using \(\|x+y\|^2\le2\|x\|^2+2\|y\|^2\) twice,
\[
 \|A-B\|_F^2\le
 8L\|A-C\|_F^2+(2+8L)\|A-\widetilde A\|_F^2.
\]
Taking expectations, \(8(2+8L)\le80L\) for \(L\ge1\). This proves (5).
The formation/SVD of \(Y\) costs \(O(N(2k+2)^2)\), formation of the
proxy costs \(O(N^2(2k+2))\), and the explicit compression costs
\(O(N^2k)\). The first round is determined before any oracle answers;
the second uses \(Q\) from the first. Only the per-entry scaling of the
*proxy* is explicit.

**The subclass is not exact rank-\(k\) HSS.** Take distinct nodes \(a_i\)
and distinct \(b_j\) in \([1,2]\), for instance \(a_i=b_i=1+i/(N+1)\)
with 1-based indices. Then the Cauchy matrix \(C_{ij}=1/(a_i+b_j)\)
has displacement rank 1, but its root off-diagonal block has rank
\(N/2>k\). Indeed, a linear combination of its \(m=N/2\) columns that
vanishes at \(m\) distinct \(a_i\)'s gives a polynomial of degree at
most \(m-1\) after multiplying by the product of \(x+b_j\)'s; the
polynomial must vanish identically, and evaluation at \(-b_j\) forces
each coefficient to zero. Thus \(E_{L,k}(C)>0\) by closedness of the
rank constraints. For any perturbation \(H\) with
\(\|H\|_F<\frac12\sqrt{E_{L,k}(C)}\), we have
\(F_k(C+H)\le\|H\|_F^2<E_{L,k}(C+H)\) by the triangle inequality for
distance to the closed HSS class. This contains an open neighborhood of
dense, HSS-inexact inputs, including inputs of full displacement rank:
for \(a=b\), take \(H=\epsilon I\) with sufficiently small
\(\epsilon>0\), so that \({\cal D}(C+H)\) is all-ones plus a positive
diagonal. The result is stable to general perturbations in this
neighborhood; it is not an exact compressed recovery theorem.

**Comparison.** (A) The pure relative guarantee trades generality for
the known diagonal displacement and \(F_k\le E_{L,k}\); (5) itself has
no subclass hypothesis. (B) On this subclass, the query count removes
the factor \(L\) from AMSEL26-T13's \(O(kL)\) at the same order of
quasi-optimality, although AMSEL26-T13 has no displacement condition.
Against AMSEL26-T6 and FANG26 there is no entry access to the input;
the error factor is linear in \(L\), not the stronger \(O(k)\)
alternative of FANG26 for large \(L\). (C) Two rounds replace growing
query adaptivity at the expense of \(O(N^2k)\), rather than
\(O(Nk^2L)\), postprocessing; this is the arithmetic order of AMSEL26-T6,
used only on the recovered proxy. No result for general matrices with
both \(O(k)\) queries and purely \(O(L)E_{L,k}(A)\) error follows
without the subclass condition. Neither query optimality nor constant
factor approximation in \(k,L\) is claimed for this subclass.

## 9. Arbitrary leaf diagonals: four independent commutator sketches

The preceding result can be extended to a larger class, by replacing
uniformly invertible displacement recovery with a random left inverse.
For the same \(a,b,{\cal D}\) as in Section 8, define
\[
 {\cal C}^{\rm leaf}_k
 = \{M:\ {\cal D}(M)=R+H,\ \operatorname{rank}R\le k,\
                         H \text{ block diagonal on the leaves}\},\qquad
 F^{\rm leaf}_k(A)=\inf_{M\in{\cal C}^{\rm leaf}_k}\|A-M\|_F^2.
\]
We do not require a minimizing completion in this definition. Adding any
leaf-block-diagonal matrix to \(A\) leaves both \(F^{\rm leaf}_k(A)\) and
\(E_{L,k}(A)\) unchanged.

**Theorem 3 (four-label commutator recovery and transfer).** In the
model of Section 1, there is a two-round algorithm making at most
\(130k+64\le194k\) queries, with \(O(N^2k)\) extra arithmetic, that
returns \(B\in\mathcal S_{L,k}\) and satisfies
\[
 \mathbb E\|A-B\|_F^2\le 8L E_{L,k}(A)+640L F^{\rm leaf}_k(A)
 \qquad\text{for every real }A.                                     \tag{7}
\]
In particular the factor is \(648L\) on the subclass
\(F^{\rm leaf}_k(A)\le E_{L,k}(A)\). The algorithm also produces an
explicit dense proxy \(P\) satisfying
\(\mathbb E\|A-P\|_F^2\le64F^{\rm leaf}_k(A)\); no HSS guarantee is
asserted for this intermediate proxy. The comparison class for (7)
includes the open neighborhoods in Section 8 and permits *arbitrary*
changes to their leaf diagonals, with no dependence on their size,
condition number, sign, or rank.

**Queries.** Write \(T={\cal D}(A)\). For \(\ell=1,2,3,4\), draw a
standard Gaussian \(g_{\ell,I}\) for each leaf \(I\), independently.
Let \(\Lambda_\ell\) be diagonal on physical indices, with this value
repeated across \(I\). For each \(\ell\), run the range approximation
of Section 8 on the commutator \(T_\ell=\Lambda_\ell T-T\Lambda_\ell\),
with rank parameter \(2k\) and \(s_1=4k+2\) Gaussian columns. Complete the
frame to \(\min(N,s_1)\) columns, which in the small case \(s_1\ge N\)
gives \(T_\ell\) exactly. Denote the result by \(\widehat T_\ell\).
Use independent range sketches for the stages; the computation of
\(\widehat T_\ell\) uses **no** labels from other stages.

One application of \(T_\ell\) to \(x\) costs four applications of \(A\):
apply \(T\) to \(x\) and to \(\Lambda_\ell x\), each via Section 8,
then combine. For its transpose the same holds with \(A^\top\),
using \(T_\ell^\top=T^\top\Lambda_\ell-\Lambda_\ell T^\top\). The queries
for the four forward sketches can all be issued before the first
answer; the four transpose sketches form the second round. In the first
round also request \(AX_{\mathrm d}\), where \(X_{\mathrm d}\) has
\(2k\) columns and leaf block \(\epsilon_I I_{2k}\) for independent
fair signs \(\epsilon_I\), independent of the labels and range finders.
The latter observation is reserved for diagonal recovery. Thus the
total cost is bounded by \(4\cdot 8(4k+2)+2k\).

**Risk of the commutator estimates.** Fix any comparison matrix \(M\)
in the class defining \(F^{\rm leaf}_k(A)\), and set \(E'=T-{\cal D}(M)\).
The leaf diagonal part of \({\cal D}(M)\) commutes with each
\(\Lambda_\ell\). The other part \(R\) satisfies
\(\operatorname{rank}(\Lambda_\ell R-R\Lambda_\ell)\le2k\) by the rank
sum inequality. Thus (6), applied conditional on \(\Lambda_\ell\),
gives
\[
 \mathbb E[\|\widehat T_\ell-T_\ell\|_F^2\mid\Lambda_\ell]
        \le 2\|[\Lambda_\ell,E']\|_F^2 .
\]
In the full-frame small case this also holds trivially. Put
\({\rm off}(E')\) for \(E'\) with leaf diagonal blocks zeroed.
For any physical pair \(i,j\) on different leaves, the multiplier
\(\delta_{\ell,ij}=g_{\ell,I(i)}-g_{\ell,I(j)}\) has second moment 2,
while on a leaf it is zero. Hence
\[
             \mathbb E\|\widehat T_\ell-T_\ell\|_F^2
                         \le 4\|{\rm off}(E')\|_F^2.                \tag{8}
\]

**Entry reconstruction with a leave-one-out inverse weight.** For
different leaves, reconstruct
\[
   \widehat T_{ij} =
    \frac{\sum_\ell\delta_{\ell,ij}(\widehat T_\ell)_{ij}}
         {\sum_\ell\delta_{\ell,ij}^2}.
\]
Use zero on a zero denominator and on the leaf diagonal. Let
\(e_{\ell,ij}=(\widehat T_\ell-T_\ell)_{ij}\). For different leaves,
almost surely,
\[
 |\widehat T_{ij}-T_{ij}|^2
 \le\frac{\sum_\ell |e_{\ell,ij}|^2}{\sum_r\delta_{r,ij}^2}
 \le\sum_\ell\frac{|e_{\ell,ij}|^2}{\sum_{r\ne\ell}\delta_{r,ij}^2}.  \tag{9}
\]
The first inequality is Cauchy--Schwarz. For each individual term on
the right, the numerator is independent of its denominator, by the
query and reconstruction schedule. The denominator is the sum of
squares of three independent \(N(0,2)\) variables; its reciprocal has
mean \(1/2\). Indeed, for a standard three-dimensional Gaussian \(z\)
the radial integrals give
\[
 \mathbb E\|z\|^{-2} =
 \frac{\int_0^\infty e^{-r^2/2}\,dr}{\int_0^\infty r^2 e^{-r^2/2}\,dr}
 =1
\]
by integration by parts, and the scale \(N(0,2)\) divides this by \(2\).
There are finitely many pairs so null denominators do not affect the
expectation. Crucially, no inverse moment of the *minimum* separation
among all pairs is used, and no independence of an error from the
labels used to produce that error is assumed. Taking expectations in
(9), summing over the off-diagonal entries, and applying (8) gives
\[
       \mathbb E\|\widehat T-{\rm off}(T)\|_F^2
                               \le 8\|{\rm off}(E')\|_F^2.
\]
Undo the displacement entrywise to obtain a zero-leaf-diagonal matrix
\(P_{\rm off}\). The squared-norm factors \(1/4\) and \(16\) from
Section 8 give
\(\mathbb E\|P_{\rm off}-{\rm off}(A)\|_F^2\le32\|A-M\|_F^2\).

**Diagonal recovery and output.** For leaf \(I\) set \(P[I,I]\) to its
row block of \(AX_{\mathrm d}-P_{\rm off}X_{\mathrm d}\) times
\(\epsilon_I\). Use \(P_{\rm off}\) elsewhere. Conditional on
\(P_{\rm off}\), the squared error of the diagonal estimate summed over
leaves is exactly \(\|P_{\rm off}-{\rm off}(A)\|_F^2\) in expectation,
by expansion of independent signs as in Section 5. The diagonal and
off-diagonal entries are disjoint. Consequently
\(\mathbb E\|A-P\|_F^2\le64\|A-M\|_F^2\).
Apply the same explicit AMSEL26-T6 compressor as in Section 8 to \(P\).
For each \(C\in\mathcal S_{L,k}\), the deterministic bound is
\(8L\|A-C\|_F^2+(2+8L)\|A-P\|_F^2\).
Since \(64(2+8L)\le640L\), taking the two infima proves (7).
Arbitrary null-event choices still go through the explicit compressor
and thus still output a legal HSS matrix. The range SVDs cost
\(O(N(4k+2)^2)\) each, the matrix reconstructions and application to
\(X_{\mathrm d}\) cost \(O(N^2(4k+2))\), and recompression costs
\(O(N^2k)\); there are a constant number of sketches. The only
external algorithm guarantees used are (6) and AMSEL26-T6 with the
assumptions given in Section 8.

**Comparison.** (A) The pure relative result is on the stated
displacement subclass, while the additive result covers every real
matrix and all positive \(k,L\). It permits full-rank displaced
perturbations and arbitrary leaf diagonals; it is not a theorem about
zero-error HSS input. (B) For this subclass, it replaces the \(kL\)
query order of AMSEL26-T13 with \(k\) at the same linear-in-\(L\)
approximation-factor order, with no condition-number limit. Compared
with AMSEL26-T6 and FANG26, the input is not accessed explicitly;
neither a smaller finite constant nor a better explicit
approximation-factor order is claimed. (C) There are two oracle
rounds, with the tradeoff of \(O(N^2k)\) extra work rather than
AMSEL26-T13's \(O(Nk^2L)\). This is the same arithmetic order as
AMSEL26-T6, applied to the proxy, and polynomial as in FANG26's
explicit-access model. This result does not close either open
problem on unrestricted inputs.

## 10. Lean artifact

The project in `formal/` defines the dyadic cut-rank predicate and squared
Frobenius norm on actual matrices. Theorems 2 and 3 are formalized against
arbitrary comparison matrices \(C,D\); taking the two infima gives (5)
and (7). The statements use explicit parameters for the published
AMSEL26-T6 compressor and the Gaussian range and inverse moment facts
from HMT (2011), as indicated at their declarations. For Theorem 3 the
inverse moment premise is precisely the one-row, three-column case of
the same Gaussian pseudoinverse formula, with the variance-2 rescaling.
The commutator rank bound and oracle identities, the independence of the
leave-one-out denominator, the weighted Frobenius error transfer, the
signed leaf-diagonal identity, and recompression of the proxy are proved.

For Theorem 1 the nonadaptive algorithm and expectation bound are stated,
with several proved matrix lemmas and a proved query count. The full
Gaussian restricted-product analysis for Theorem 1G and the global
assembly of Theorem 1W are presently verified only by the written
proof. The manifest distinguishes these statuses.
