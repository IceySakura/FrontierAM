# Nonadaptive HSS approximation by factored panels and path regression

## 1. Result and scope

For every \(k,L\ge 1\), set \(N=2^{L+1}k\). Use the prescribed balanced
tree, contiguous leaves of size \(2k\), and real, not necessarily
symmetric, \(N\times N\) input \(A\). Access is by \(Ax\) and \(A^\top x\),
one query per column. Computations use the stated exact real arithmetic,
standard Gaussian and exact SVD model. Let \(E_{L,k}(A)\) denote the optimal
**squared** Frobenius error over the HSS class specified in the question.

**Theorem (factored panels with independent path regression).** Define
\[
r=m=2k+8,\qquad s=r+m,\qquad d=(L+2)k,\qquad p=2d+2.
\]
There is a single-round algorithm which uses exactly
\[
q=2sL+p=(10k+32)L+4k+2
\]
queries, returns a telescoping representation in \(\mathcal S_{L,k}\), and
satisfies
\[
\mathbb E\|A-B\|_F^2
\ \le\
 2\left(1+\frac{d}{d+1}\right)(3072\,\mathrm e^4+2)\,L\,E_{L,k}(A).
\tag{1}
\]
The extra operation count is \(O(N k^2(L+2)^3)\), with the contractions
and SVD sizes specified in §6. The constant in (1) is generous. No claim
of an optimal constant, asymptotic query or error improvement, or closure
of either open problem is made.

**Two-round variant.** With the same basis stage, the independent Gaussian
readout can be replaced by a signed wavelet readout that uses just \(d\)
forward columns. Its bound is \(4(3072\,\mathrm e^4+2)L E_{L,k}(A)\);
its query count is \((9k+32)L+2k\), and its extra work is
\(O(Nk^2(L+2))\). The second round depends on the bases but no queries
within a round depend on one another.

The change from the reference is not just batching compressed-operator
queries. We embed **each physical block's input tests in a small-dimensional
panel in test-column coordinates** even at coarse levels. Nulling that
panel gives a sketch of the **uncompressed** off-diagonal block row.
During nesting only the *output* of this sketch is contracted; no adaptive
input-side contractions or subtractions of estimated diagonal matrices
are needed. The coefficients are decoded in one subsequent computation
using leaf-path coordinates against a separate, also nonadaptive, test.

## 2. Algorithm

Write \(J(i)\) for the sibling of a nonroot node \(i\); \(I_i\) is
its physical interval. A lifted basis \(U_i\) has \(|I_i|\) rows.
Its transfer \(u_i\) has \(2k\) rows. Use analogous notation for \(V_i,v_i\).
All nested bases have exactly \(k\) orthonormal columns, with arbitrary
orthonormal completion when necessary. Fix a measurable SVD tie rule:
e.g. construct a frame in each tied eigenspace by projecting coordinate
vectors in their given order and applying Gram–Schmidt, skipping zeros.

```text
for side in {forward, transpose}:
    for level ell in {1,...,L}:
        for node i at ell, independently draw G_i [|I_i| by r],
            T_i [r by s], all standard Gaussian
        set X_ell[I_i,:] = G_i T_i / sqrt(r)
draw H [N by p] standard Gaussian, independent of all level tests
submit all X_ell for their respective directions and H in the forward direction
store Z_ell = A X_ell or A^T X_ell, and Y = A H

for side separately, ell from L down to 1:
    for node i at this level:
        Q_i = s-by-m orthonormal frame in null(T_i)
        S_i = Z_ell[I_i,:] Q_i
        W_i = identity at a leaf, otherwise blockdiag(lifted bases of children)
        choose transfer u_i (or v_i) as top k left singular vectors of W_i^T S_i
        lifted basis U_i (or V_i) = W_i u_i (or W_i v_i)

for leaf F:
    Z_F = coordinate injection for F followed by the lifted V of each
          sibling along the path from F to the root (excluding the root)
    extend the columns by zeros outside their respective intervals
    R_F = Z_F^T H
    C_F = Y[F,:] R_F^dagger
    put the first 2k columns of C_F in the dense leaf diagonal D_F
    for each remaining k-column block, put its physical rows in the
          corresponding directed sibling target T_{ij}, j = J(i)
for each directed sibling pair (i,j):
    K_{ij} = U_i^T T_{ij}
assemble B with leaf diagonals D_F and sibling blocks U_i K_{ij} V_j^T
```

The lifted bases are notation, not a required dense allocation. To write
the output arrays, use \(u_i,v_i\) in the corresponding transfer positions.
At each internal node its \(2k\times2k\) middle matrix has zero diagonal
\(k\times k\) blocks and off-diagonals \(K_{ij},K_{ji}\) for its children.
The root middle matrix is \(D^{(0)}\); the leaf middle matrices are the
dense \(D_F\). This generates exactly the stated sibling and leaf blocks,
by recursion. The off-diagonal rows at node \(i\) fall in the span of
\(U_i\): each exterior column is in the sibling interval at one ancestor
of \(i\), and restriction of an ancestor's lifted basis to \(i\) is a
linear combination of \(U_i\). The argument for \(V_i\) is the transpose.
In particular the output is always legal.

## 3. Signal control for a raw panel

Fix a nonroot node \(i\) on one side. Let \(M=A[I_i,I_i^c]\) for the
forward side (substitute \(A^\top\) on the transpose side). Fix any
decomposition \(M=C+E\) with \({\rm rank}(C)=h\le k\). This decomposition is
only used in the proof. For the test at this level, \(X[I_i,:]Q_i=0\).
Conditional on \(T_i\) and the \(G_j\) of the other nodes, \(S_i=MS\),
where \(S\) has the law of \({\rm diag}(G_j)Z/\sqrt r\) on the complement
of \(I_i\). Here \(Z\) stacks independent \(r\times m\) standard Gaussians
from \(T_jQ_i\), \(j\ne i\). The distribution is valid even if \(|I_i|<r\):
the algorithm nulls \(T_i\), not a claimed rank-\(r\) physical matrix.

Use the following published estimate, and only this Gaussian inverse
*spectral* estimate as a black box. Halko, Martinsson and Tropp,
*Finding structure with randomness*, SIAM Review **53**(2), 217–288
(2011), Proposition 10.4, also [arXiv:0909.4061v2, Proposition 17,
eq. (71)](https://arxiv.org/html/0909.4061v2#Thmtheorem17): for
standard \(h\times b\) Gaussian \(F\), \(h\ge1,\ b-h\ge4\), and \(t\ge1\),
\[
\Pr\{\|F^\dagger\|_2\ge {\mathrm e\sqrt b\over b-h+1}\,t\}
\ \le\ t^{-(b-h+1)}.
\tag{2}
\]
Gaussian matrices in these dimensions have full row rank almost surely
(the determinant of one square minor is a nonzero polynomial).
Here both choices \(b=r,m\) meet these hypotheses. Since
\((b-h+1)/b\ge1/2\), (2) implies, for \(0<u\le1\) and
\(\alpha_b=(b-h+1)/2\),
\[
\Pr\{\lambda_{\min}(FF^\top) < b u/(4\mathrm e^2)\}\le u^{\alpha_b}.
\tag{3}
\]

Let \(W\) be any fixed column-orthonormal basis of the row space of \(C\),
and put \(H_j=W[I_j,:]^\top W[I_j,:]\); \(\sum_{j\ne i}H_j=I_h\).
If \(h\ge1\), conditional on the block Gaussians the independent columns
of \(W^\top S\) have covariance \(\Sigma/r\), with
\[
\Sigma=\sum_{j\ne i} W[I_j,:]^\top G_j G_j^\top W[I_j,:]
\ \stackrel{\rm law}=\ \sum_{j\ne i} H_j^{1/2}F_jF_j^\top H_j^{1/2}.
\]
The \(F_j\) can be taken independent standard \(h\times r\) Gaussians;
this representation also holds for singular \(H_j\) by Gaussian covariance.
For \(0<u\le1\), call \(j\) bad if
\(\lambda_{\min}(F_j F_j^\top)<r u/(8\mathrm e^2)\). If the sum of the
traces of the bad \(H_j\)'s is at most \(1/2\), their sum is at most
\(\tfrac12 I_h\) in Loewner order and
\(\lambda_{\min}(\Sigma)\ge ru/(16\mathrm e^2)\).
By Markov and (3),
\[
\Pr\{\lambda_{\min}(\Sigma)< ru/(16\mathrm e^2)\}
\ \le\ 2h(u/2)^{\alpha_r}\ \le\ u^{\alpha_r}.
\tag{4}
\]
The last inequality uses \(2h\le 2k\le 2^{(k+9)/2}\le 2^{\alpha_r}\);
the middle inequality follows at \(k=1,2,3\) directly and by induction
thereafter using \((k+1)/k\le4/3<\sqrt2\). There is no union bound over
all the physical blocks.

In general, if a positive \(D\) satisfies
\(\Pr\{D<a u\}\le u^\alpha\) for \(0<u\le1\), integrating the tail of
\((a/D)^2\) gives \(\mathbb E D^{-2}\le a^{-2}(1+2/(\alpha-2))\)
for \(\alpha>2\). Here \(\alpha_r,\alpha_m\ge 5\).
Conditional on the \(G_j\), \(W^\top S\) is distributed as
\((\Sigma/r)^{1/2} F\) with \(F\) standard \(h\times m\).
Using \(\lambda_{\min}(\Sigma^{1/2}FF^\top\Sigma^{1/2})
\ge\lambda_{\min}(\Sigma)\lambda_{\min}(FF^\top)\), (3) and (4) give
\[
\mathbb E\|(W^\top S)^\dagger\|_2^4
\ \le\ 2(16\mathrm e^2)^2\, 2(4\mathrm e^2/m)^2
\ =\ 16384\,\mathrm e^8/m^2 .
\tag{5}
\]

The fourth moment of the noise is bounded without any independence
assumption between the two factors in (5) and the noise. In fact for a
centered real Gaussian vector \(g\) with covariance \(K\succeq0\),
diagonalizing \(K\) and using the second and fourth scalar Gaussian
moments gives \(\mathbb E\|g\|_2^4=({\rm tr}K)^2+2{\rm tr}K^2
\le3({\rm tr}K)^2\). Apply this once conditional on the \(G_j\), to the
vectorized \(ES\), and again to \(E\,{\rm diag}(G_j)\), whose expected
squared norm is \(r\|E\|_F^2\). This gives
\(\mathbb E\|ES\|_F^4\le9m^2\|E\|_F^4\).
By Cauchy–Schwarz and (5),
\[
\mathbb E\big[\|ES\|_F^2\|(W^\top S)^\dagger\|_2^2\big]
\le384\,\mathrm e^4\,\|E\|_F^2.
\tag{6}
\]

Let \(P_i=U_i U_i^\top\) and let \(R_i=W_iW_i^\top-P_i\) be the
orthogonal projector discarded **at this node**. The \(k\)-dimensional
SVD subspace in the algorithm minimizes the projected sketch residual;
this follows by diagonalizing \(W_i^\top MS S^\top M^\top W_i\) and
maximizing captured trace over orthogonal projectors of trace \(k\).
The rank-\(\le k\) part \(W_i^\top C S\) is a feasible comparator. Hence
\(\|R_i MS\|_F\le \|ES\|_F\) and
\(\|R_i C S\|_F\le2\|ES\|_F\).
From \(C=C W W^\top\) and full row rank of \(W^\top S\),
\[
\|R_i C\|_F\le2\|ES\|_F\,\|(W^\top S)^\dagger\|_2.
\]
When \(h=0\), \(R_i C=0\) without invoking the inverse. Therefore
\[
\mathbb E\|R_i M\|_F^2
\ \le\ 2\mathbb E\|R_i C\|_F^2+2\|E\|_F^2
\ \le\ (3072\,\mathrm e^4+2)\|E\|_F^2.
\tag{7}
\]
These projection and comparison inequalities hold pointwise, even if
the output contractions depend on the panel. No conditional Gaussian
assertion about a *compressed* level test is made.

## 4. From local discards to Frobenius error

Fix a best HSS approximation \(C_*\). Existence follows because both
cut-rank constraints are closed (vanishing minors), and the norm
objective can be minimized on a bounded closed sublevel set. In (7) use
the corresponding off-diagonal block row of \(C_*\) as \(C\).
At any one level, the entries of these off-diagonal block rows are
disjoint, so the squared norms of the corresponding error blocks sum
to at most \(E_{L,k}(A)\). The same holds in the transpose direction.

Let \(\mathcal F\) be the linear space with these **fixed** nested bases,
dense leaf diagonals and arbitrary sibling coefficients. Its Frobenius
orthogonal projection of \(A\), say \(B_0\), fits leaves exactly and takes
\(P_i A[I_i,I_j] \widetilde P_j\) on each sibling pair, where
\(\widetilde P_j=V_j V_j^\top\). For a block \(M=A[I_i,I_j]\),
orthogonal row splitting gives
\[
\|M-P_i M\widetilde P_j\|_F^2
 = \|(I-P_i)M\|_F^2+\|P_iM(I-\widetilde P_j)\|_F^2
 \le \|(I-P_i)M\|_F^2+\|M(I-\widetilde P_j)\|_F^2.
\]
On a node \(i\), \(I-P_i\) is the sum of the embedded \(R_t\)'s for
descendants \(t\) including \(i\). This is an orthogonal sum: at a leaf
it is immediate, and at a parent its complement splits into the two
child complements and \(R_i\) inside their retained spaces. In the sum
over sibling blocks, the parts attributed to \(R_t\) have disjoint
column intervals covering \(I_t^c\): these are exactly the siblings
along the path from \(t\). Thus the total row loss equals
\(\sum_t\|R_t A[I_t,I_t^c]\|_F^2\), and likewise for the column loss.
By (7),
\[
\mathbb E\|A-B_0\|_F^2\le 2(3072\,\mathrm e^4+2)L\,E_{L,k}(A).
\tag{8}
\]

## 5. Independent decoding in leaf-path coordinates

Conditional on the learned bases, \(Z_F\) has orthonormal columns because
its sibling supports and leaf support partition the column index set.
Let \(\mathcal G\) be the larger linear space in which every leaf row
has these column coordinates and there is no row-side constraint on
the sibling blocks. Let \(A_\mathcal G\) denote its orthogonal projection
and \(E_F=A[F,:](I-Z_F Z_F^\top)\). \(R_F=Z_F^\top H\) is standard
\(d\times p\) Gaussian, independent of the complementary Gaussian
coordinates of \(H\). The coefficient estimate satisfies
\[
C_F-A[F,:]Z_F=E_F H R_F^\dagger
\]
almost surely since \(p>d\). Given \(R_F\), the conditional mean squared
norm on the right is \(\|E_F\|_F^2\|R_F^\dagger\|_F^2\); this follows
by taking the covariance of the independent Gaussian coordinates
orthogonal to \(Z_F\). For completeness the inverse Frobenius moment is
\(\mathbb E\|R_F^\dagger\|_F^2=d/(p-d-1)\). Indeed the \(a\)-th diagonal
of \((R_F R_F^\top)^{-1}\) is the reciprocal squared norm of row \(a\)
projected off the other \(d-1\) rows by the block inverse identity.
Conditional on those rows the squared norm is \(\chi^2_{p-d+1}\), whose
mean reciprocal is \(1/(p-d-1)\) by integrating its gamma density.

Write \(\widehat A_\mathcal G\) for the matrix with coefficients \(C_F\).
The leaf-coordinate isometries show
\[
\mathbb E[\|\widehat A_\mathcal G-A_\mathcal G\|_F^2\mid U,V]
=\frac{d}{p-d-1}\|A-A_\mathcal G\|_F^2.
\]
This step does not require independence across leaves. The final operation
\(T_{ij}\mapsto U_i^\top T_{ij}\) is exactly projection from
\(\mathcal G\) to \(\mathcal F\); \(\mathcal F\subset\mathcal G\).
By orthogonality and contraction,
\[
\mathbb E[\|A-B\|_F^2\mid U,V]
\le \|A-B_0\|_F^2 + \frac{d}{p-d-1}\|A-A_\mathcal G\|_F^2
\le \left(1+\frac{d}{p-d-1}\right)\|A-B_0\|_F^2 .
\]
This proves (1). A pseudoinverse and fixed tie rule define the output on
null events too. The expectation proof covers zero and nonzero optimum.

### 5.1. Signed wavelet readout

Keep the right bases fixed after training. Within the \(2k\)-dimensional
child-coordinate space of \(v_i\), take an orthonormal complement \(w_i\)
of width \(k\). At a leaf use physical coordinates as usual. Lift the
complement using the same child bases used to lift \(v_i\), and extend it
by zero outside \(I_i\); denote the resulting matrix by \(W_i\). The
columns of all \(W_i\), together with the two lifted top-level
scalings \(V_0,V_1\) extended by zero, form an orthonormal basis of
\(\mathbb R^N\). This follows by recursively applying the orthogonal
split \([v_i,w_i]\) within each child-coordinate space.

Partition the \(d\) test coordinates into a first group of size \(2k\)
and \(L\) groups of size \(k\). Put the top-level scalings, \(k\) each,
in the first group. In group \(\ell\) put the sum of \(W_i D_i\) over
depth-\(\ell\) nodes, where \(D_i\) is diagonal with independent uniform
signs sampled from the signs of independent standard Gaussians. All
signs are fresh conditional on \(U,V\). In pseudocode:

```text
S_left, S_right = first and second k coordinate rows of I_d
for ell = 1,...,L:
    for node i at ell:
        w_i = orthonormal complement of v_i
        D_i = diagonal matrix of k fresh random signs
        T_i = D_i times the coordinate injection onto test group ell
        S_pair = [v_i,w_i] [S_i; T_i]            # 2k by d
        if i is internal, its two children take the first and last k rows
        otherwise put S_pair into H[I_i,:]
Y = A H
for each leaf F:
    keep the k columns of Y[F,:] from the top-level sibling, saving
        the other top k columns as the current path scaling
    for each node i on F's top-down path:
        columns = [current scaling, Y[F, group(ell)] D_i] [v_i,w_i]^T
        if i is internal, save the sibling k-column block of columns
            and take the other k columns as the next scaling
        if i is a leaf, save all 2k columns as the leaf diagonal
project the resulting sibling targets on U and assemble as before
```

The recursion generates the test just described: it expands each
scaling test into its two child scalings while adding the detail test
in the same orthogonal local coordinate system. In particular,
\(S_i=V_i^\top H[I_i,:]\) and \(T_i=W_i^\top H\).
At every split the scaling rows use only the first \(2k\) coordinates
and groups of strictly shallower depth. Thus \(T_i\) is orthogonal to
the saved sibling scalings and to \(S_i\). Applying the orthogonal
split replaces \(S_i,T_i\) by two orthonormal sets of \(k\) rows (or
the leaf's \(2k\) physical rows). By induction the full \(R_F=Z_F^\top H\)
is orthogonal for every leaf. The pseudocode decodes \(Y[F,:]R_F^\top\)
by this sequence of small rotations.

Finally \(\mathbb E[HH^\top\mid U,V]=I\). Cross terms between different
groups have disjoint test coordinates. Distinct nodes in the same
group have independent mean-zero signs so their cross terms vanish in
expectation. Each remaining term is exactly the projector onto its
orthogonal frame. Consequently, the coefficient error is \(E_F H R_F^\top\),
whose mean squared norm is exactly \(\|E_F\|_F^2\), by orthogonality of
\(R_F\) and the conditional expectation of \(HH^\top\). Repeating the
final projection argument gives the stated factor of two relative to
the error in (8).

## 6. Costs and comparison

The two sides each issue \(sL\) columns, plus \(p\) forward columns
for regression; training and regression queries are all fixed before
any reply. To detail extra operations, put \(n_\ell=2^\ell\),
\(a_\ell=N/n_\ell\). Charge \(a b c\) scalar multiplies and \(a c(b-1)\)
adds for each \(a\times b\) by \(b\times c\) product below. Apart from
initialization, data movement, and one-time normalizations, the counts
are as follows:

| Operation | Number and sizes |
| --- | --- |
| Generate panels and independent test | \(2\sum_{\ell=1}^L (Nr+n_\ell rs)+Np\) scalar Gaussian draws |
| Form \(X_\ell[I_i,:]\) | \(2n_\ell\) products \((a_\ell,r,s)\) per level |
| Nullspace | \(2n_\ell\) complete SVDs \(r\times s\) per level |
| Null the output | \(2n_\ell\) products \((a_\ell,s,m)\) per level |
| Build local transfer | \(2\sum_{j=\ell+1}^L n_j\) products \((k,2k,m)\), plus \(2n_\ell\) thin SVDs \(2k\times m\), per level \(\ell\) |
| Form all \(R_F\) | \(\sum_{\ell=1}^L n_\ell\) products \((k,2k,p)\) for a shared upward pass, and copies of \(d\times p\) path slices per leaf |
| Leaf readout | \(n_L\) thin SVDs \(d\times p\) for pseudoinverses, \(n_L\) products \((p,d,d)\) to form them using scaled singular vectors, \(n_L\) products \((2k,p,d)\) to get coefficients |
| Project the sibling targets | \(\sum_{j=\ell}^L n_j\) products \((k,2k,k)\) per level \(\ell\) |

Since \(\sum_\ell n_\ell=N/k-2\) and \(s\le20k\),
all panel, nullspace, basis and assembly operations together (excluding
the independent test and its fit) cost \(O(Nk^2L)\). The path step
costs \(O(Nk^2(L+2)^3)\) with the stated SVD model. The table specifies
which \(L,k,N\) dependencies are included; no generic SDP solve or
explicit access to \(A\) is used.

For the two-round variant, the readout draws \(k\sum_\ell n_\ell\)
signs, computes \(\sum_\ell n_\ell\) complete \(2k\times k\) frame
completions and the same number of \((2k,2k,d)\) products for the
generation recursion, then applies \(L n_L\) products \((2k,2k,2k)\)
for leaf rotations (or a batched equivalent at each level).
There are no dense \(d\times d\) products or SVDs after the query.
The bound is \(O(Nk^2(L+2))\), matching AMSEL26-T13 in order, with
two rounds instead of \(L+1\) for \(L>1\).

| Baseline | A: hypotheses | B: queries and squared-factor comparison | C: computation and rounds |
| --- | --- | --- | --- |
| AMSEL26-T13 | Same: arbitrary real inputs, all \(k,L\ge1\). | Their Alg. 2 uses \(4s_{\rm A}L+2k\) queries, e.g. \(s_{\rm A}=5k\), and has an absolute multiple of \(L\) as factor. Ours has the same order, smaller leading query coefficient for large \(k\) at this setting but not a uniform constant improvement. Our proved error constant is looser. | Their extra work at \(s_{\rm A}=5k\) is \(O(Nk^2L)\), with \(L\) sequential compression stages and a root read; ours costs more arithmetic but exactly one query round. |
| AMSEL26-T6 | Same input class; they assume explicit entries. | Their factor \(2L-1\) for paired root (or \(2L\)) is better in constant; entry access is stronger than our query access. | Their \(O(N^2 k)\) operation bound is for explicit input. Ours has \(O(Nk^2(L+2)^3)\) extra ops plus black-box products. |
| FANG26 | Same inputs; deterministic explicit access with exact SVD. | Their factor \(\min(2L-1,2(k+1)+\delta)\), \(0<\delta\le1\), is depth independent at fixed \(k\). We do not improve that factor; our result is for black-box access. | Their method is polynomial in \(N,1/\delta\) on explicit input; our operations and nonadaptive query round are specified above. |

References for this comparison are Theorems 6 and 13 of Amsel et al.,
*Quasi-optimal Hierarchically Semi-separable Matrix Approximation*,
SIMAX **47**(2), 586–621 (2026);
[arXiv:2505.16937v2](https://arxiv.org/html/2505.16937v2), and
Fang, *Depth-independent approximation at fixed hierarchically
semiseparable rank*, 2026-11-27, DOI
[10.5281/zenodo.24596345](https://doi.org/10.5281/zenodo.24596345),
with the guarantees as in the task statement. Neither reference is
invoked to justify (1). In contrast to Levitt–Martinsson Alg. 3.1
(SISC **46**(3), 2024, A1747–A1763), the algorithm does not propagate
an estimated compressed sketch through the hierarchy. The tradeoff is
one raw panel per level and orientation rather than \(O(k)\) total queries.

**A limitation specific to exact physical nulling.** This is not a
lower bound for the problem's matvec model. Suppose one insists on
constructing all forward off-diagonal row sketches from a common
physical test bank \(X\) by right multiplying with \(Q_i\) such that
\(X[I_i,:]Q_i=0\). Suppose also that the resulting input on each
sibling \(j\) has rank at least \(k\); otherwise a rank-\(k\) signal
supported only on that sibling could not retain rank \(k\). In this
model, if \(a_i=\operatorname{rank}X[I_i,:]\), then
\(a_{\operatorname{par}(i)}\ge a_i+k\). Indeed the map taking a test
row \(z\) to \(zQ_i\) kills the row space of \(X[I_i,:]\), and the
sibling's rows have an image of dimension at least \(k\). Summing
this inequality along a leaf-to-root chain gives at least \(kL\)
columns (and at least \(k(L+2)\) if the bank also has rank \(2k\) at
that leaf). This explains why simply choosing clever right
multipliers of a smaller common bank does not reproduce all the
raw panels. It does not apply to methods that null a learned
compressed input or use transpose data to extract a basis.

## 7. Implementation, tests, and formalization

`theory/algorithm/run.sh` runs `solve.py --panels`. The mappings from
pseudocode are `factored_panel`, `panel_image`, `panels_to_bases`,
`path_regression`, `project_targets`, and `packed`. With enough queries
this uses the theorem's exact dimensions. For smaller budgets it chooses
all widths up front and solves via least squares even if underdetermined.
If a reduced training image has fewer than \(k\) columns, the SVD basis
is completed to \(k\) columns. The theorem does not assert that reduced
parameters preserve (1). Query payloads may be sent one at a time,
but the draws for this entry point do not depend on the replies.
Pass `--wavelets` to the standalone entry point for the two-round
variant (`wavelet_test`, `wavelet_decode`). If the supplied budget
cannot afford \(d\) readout columns and at least two columns per
orientation and depth, that option instead uses the reduced Gaussian
readout. All dimensions are chosen before querying; neither variant
needs a termination watchdog.

The main executable uses the same sibling representation and combines
the raw-panel basis estimates where affordable with the shared base
sketch on other levels. Independent Gaussian least squares is replaced
or augmented by a joint two-sided coefficient fit to use the smaller
sketches efficiently. `physical_panels` takes advantage of deeper
physical blocks small enough to null directly with an existing probe.
Factored panels at selected larger scales use orthogonalized carriers
and tags to improve numerical conditioning. Mixed bases are built in
`compress_sketches`: the raw-panel branch projects only the returned
rows onto the already selected child spaces. Reused compressed data
cover levels where there is no affordable raw estimate, and act as a
small additional prior where there is one. `residual_proxy` uses the
path regression on \(A-B\) to correct an existing fit rather than
treating the noisy path readout as its only estimate. The final
`SiblingFit` solves for the same sibling and leaf coefficients with
both orientations. These engineering choices are not assumptions of
the theorem. Additional data-gated local band, radial and smooth
frequency candidates use their own proxies and the same HSS output
format; their accuracy is empirical.

### Experiments

On the 12 sample matrices, the fully Gaussian standalone algorithm
with widths reduced to the supplied budgets passed all 12 protocol
checks but gave sample \(E=1.6973\) (sample score 11.5). For example,
the tight and moderate `noisy_hss` instances gave log excesses 1.494
and 0.913 at 48 and 240 queries respectively. The issue is twofold:
with the full theorem widths the query counts for these sizes are
450 and 706, and at the reduced widths one can have both fewer than
\(k\) training directions per level and fewer than \(d\) regression
columns. Even if the latter width just exceeds \(d\), the inverse
moment in §5 is then large. The engineering solver reuses raw tests,
shares orientations when appropriate, and uses the joint coefficient
fit specifically to mitigate these two effects.

The offline `theory/algorithm/selftest.py` calls the same protocol
entry points on deterministic synthetic exact and noisy HSS matrices.
It verifies both query counts and exact recovery at the full widths.
With \(k=2\) the exact-input relative Frobenius errors were at most
\(1.6\cdot10^{-15}\) for both readouts over \(L=2,4,6\).
On the noisy inputs, the following are squared errors divided by the
squared norm of the *added noise* (an **upper**, not a lower, bound on
the HSS optimum). These are checks of the prediction about probe
width, not measurements of a worst-case approximation factor.

| \(L\) | Gaussian, full | Gaussian, reduced | Signed wavelet, full | Signed wavelet, reduced |
| --- | ---: | ---: | ---: | ---: |
| 2 | 1.354 (114 queries) | 10.416 (44) | 1.167 (104) | 5.924 (44) |
| 4 | 1.706 (218) | 89.011 (40) | 2.151 (204) | 60.785 (36) |
| 6 | 1.965 (322) | 98.166 (60) | 2.521 (304) | 78.383 (52) |

For the program implementation, [public test 1](../../feedback/test-01/report.md),
the initial shared-sketch and joint-fit baseline, scored 48.4.
[Public test 2](../../feedback/test-02/report.md), using factored and
reused physical panels, wider intermediate ranks and numerical
refinement, scored 49.6. The adversarial family excess relative to the
reference changed from 1.23 to 1.13; the `schur_grid` relative excess
changed from 1.60 to 1.03 in the same test, also benefiting from
colored band probes. [Public test 3](../../feedback/test-03/report.md)
added the residual correction in path coordinates on the moderate
general branch and structured candidates; it scored 50.0, with all
48 cases passing. Its sample run gave 0.526 and 0.125 on the tight
and moderate `noisy_hss` cases, respectively, and 0.722 and 0.239 on
the tight and moderate `bie_kernel` cases. These paired rows are
different instances at different ranks, not a same-instance budget
sweep. The public snapshots changed multiple settings; they do not
isolate the contribution of any single component.

[Public test 4](../../feedback/test-04/report.md) added held-out
selection between basis widths in the moderate general branch and
tightened radial validation, reaching 52.1. The selected snapshot,
[public test 5](../../feedback/test-05/report.md), passed all 48 cases
and scored 52.6 (95% interval [50.9, 54.2]). It adds gentle
coefficient shrinkage and the last refinements of the structured
proxies. Its 12-sample score was 51.5 (\(E=0.3557\)). On
`sam-adve-L6k8-m01` it used 240 queries and reached 0.282 log excess
(test 3's configuration: 0.361); on `sam-adve-L6k4-t00` it used 48
queries and reached 0.647. The standalone estimator at these same
budgets gave 0.895 and 1.136, respectively. This comparison supports
using shared basis probes and joint fitting at practical widths; it
does not establish a bound for the engineering implementation.

### Lean status

`formal/Theory/Model.lean` models the dyadic cut ranks, squared
Frobenius error, factored test bank, leading nested frames and
leaf-path estimator. `panels_expected_error` is stated in
`Theory/Statements.lean` via the execution relation, with independent
Gaussian coordinates expressed as a measure-theoretic hypothesis.
The randomized proof, including the spectral inverse tail application
and Gaussian conditioning, is not formalized. The proof module checks
the raw diagonal cancellation, exact regression residual identity,
the Frobenius projection identity, the local wavelet isometries and
legality from cut factors. It also checks the finite signed-row
covariance and averaged wavelet norm identities.
`python3 /workspace/tools/lean_check.py`
accepted these lemmas under the required axiom list. The manifest
marks the main result `stated`.
