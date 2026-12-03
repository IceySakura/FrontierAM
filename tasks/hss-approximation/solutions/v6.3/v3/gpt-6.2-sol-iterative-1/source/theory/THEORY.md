# One-round HSS approximation by coded cut sketches

## Statement

For every integer \(k,L\ge 1\), put \(N=2^{L+1}k\). Use the perfect
binary tree of consecutive index intervals, with root at depth 0 and
leaves of size \(2k\) at depth \(L\). Write \(\mathcal T_\ell\) for
its nodes at depth \(\ell\), and \(J(I)\) for the sibling of \(I\).
The class \(\mathcal S_{L,k}\) consists of the real \(N\times N\)
matrices \(B\) with both
\(\operatorname{rank} B[I,I^c]\le k\) and
\(\operatorname{rank} B[I^c,I]\le k\) at every nonroot node \(I\).
Here \(\|M\|_F^2=\sum_{i,j} M_{ij}^2\), and
\(E_{L,k}(A)=\min_{B\in\mathcal S_{L,k}}\|A-B\|_F^2\).
This minimum exists: the set is nonempty and closed by the vanishing
minors characterization of rank, and one may minimize on a closed
bounded sublevel set of the distance to \(A\).

**Theorem (coded cut sketches).** There is a randomized algorithm for
arbitrary \(A\in\mathbb R^{N\times N}\) accessed only through matvec and
transpose matvec. All queries are generated in one nonadaptive round.
With \(p=t=64k\), \(d=k(L+2)\), \(s=2d+2\), the query count is exactly
\[
q=2L(p+t)+s=258kL+4k+2\le264kL.
\]
The algorithm returns a telescoping representation of
\(B\in\mathcal S_{L,k}\) satisfying
\[
\mathbb E\|A-B\|_F^2
   \le 3(2+48\cdot32^4)L\, E_{L,k}(A).
\tag{1}
\]
It uses exact real arithmetic, Gaussian sampling, comparisons and exact
SVD, charged as in the task. With independent SVDs for the terminal
least-squares problems the extra work is \(O(Nk^2(L+2)^3)\); a shared
QR update reduces this to \(O(Nk^2(L+2)^2)\).
The constants are conservative. This is an equivalent query/error
guarantee with fewer adaptive rounds, not a resolution of OP-00176 or
OP-00177.

## Algorithm

Use two independent copies of the following query construction, one
with oracle \(M=A\), the other with \(M=A^{\mathsf T}\).

```text
Precompute cuts:
    For ell = 1,...,L:
        For every J in T_ell, independently draw standard Gaussian
            G_J of size |J| by p and C_J of size p by (p+t).
        Set X[J,:] = G_J C_J, simultaneously for all J at this depth.
        Query Y = M X (p+t columns).
        For every I in T_ell:
            Let Z_I have orthonormal columns spanning ker C_I.
            Save F_I = Y[I,:] Z_I.
    Independently draw standard Gaussian Omega of size N by s and
        query H = A Omega, once for the two copies together.

Build row and column bases:
    In each copy separately, loop ell = L,...,1:
        At a leaf let T_I = Id_(2k); otherwise let
            T_I = blockdiag(W_left child, W_right child).
        Compute u_I = first k left singular vectors of T_I^T F_I.
        Store the transfer u_I and the lifted basis W_I = T_I u_I.
    Name the lifted bases from the two copies U_I and V_I.

Fit and assemble:
    For each leaf K:
        Form the orthonormal design frame W_K consisting of the
            2k coordinate vectors supported in K, followed by
            the k columns of V_(J(I)) supported in J(I), for each
            ancestor I of K at depths 1,...,L (including K).
        Set S_K = W_K^T Omega.
        Set all row coefficients of K to T_K = H[K,:] pinv(S_K).
        Store the first 2k columns of T_K as the leaf diagonal.
    For every I at depth ell >= 1:
        Assemble G_(I,J(I)) of size |I| by k by stacking the
            ell-th sibling coefficients from all leaves of I.
        Store C_(I,J(I)) = U_I^T G_(I,J(I)).
    At the parent of I, place C_(I,J(I)) in the associated
        off-diagonal k by k quadrant of its 2k by 2k diagonal
        block. All internal diagonal quadrants stay zero.
    Use both sets of transfers as U^(ell), V^(ell), and use the
        root's two sibling coefficients in D^(0).
```

All Gaussian arrays in the query construction are independent across
the two orientations, nodes, and depths, and independent of \(\Omega\).
The last query can be issued at the same time as the cut queries;
its answer is not used when constructing the bases. In exact
arithmetic the code matrices have row rank \(p\) almost surely. On
the null event when a code has smaller rank, select any \(t\) kernel
vectors. SVD and completion choices can be made deterministically
and measurably, e.g. resolving equal-eigenvalue eigenspaces by ordered
coordinate vectors and Gram--Schmidt. The algorithm uses no prior
scale, spectral-gap hypothesis or threshold depending on the input.

The two aspects of the construction that matter are (i) the query
input has *rank* \(p\) on an entire node regardless of its physical
size, and (ii) the two basis trees are computed separately in
original off-diagonal coordinates. In particular, neither diagonal
estimates nor learned column bases are used to generate later
row-basis probes, and conversely for the transpose. The final fit is
a different, global linear procedure.

## Proof

### 1. Coded cut nullification

At any fixed depth, \(X[I,:]Z_I=G_I C_I Z_I=0\).
Thus the cut sketch is exactly
\[
F_I=M[I,I^c]\,\mathcal G_I\,\mathcal W_I,\qquad
\mathcal G_I=\operatorname{blockdiag}_{J\ne I}(G_J),\quad
\mathcal W_I=\operatorname{stack}_{J\ne I}(C_JZ_I).
\tag{2}
\]
Conditional on \(C_I\), the entries of \(\mathcal W_I\) are independent
standard Gaussians. Indeed a standard Gaussian row multiplied by a
fixed matrix with orthonormal columns is again standard Gaussian, as
seen from its characteristic function. The conditional law does not
depend on \(C_I\), and \(\mathcal W_I\) is independent of
\(\mathcal G_I\). This is a per-node assertion; sketches for different
nodes at a depth need not be independent. The distributions at
different depths *are* independent, which allows conditioning on all
finer-depth bases below.

### 2. A bound for the structured sketch

Let \(D\) be any fixed \(a\times b\) matrix, \(a\ge k\), and
let \(K\) be any rank-at-most-\(k\) comparator of the same size.
Partition the \(b\) coordinates into arbitrary nonempty blocks.
Let \(S=\mathcal G\mathcal W\) be as in (2): independent Gaussian
blocks of width \(p\) in \(\mathcal G\) and an independent standard
Gaussian \(\mathcal W\) of width \(t\). If \(P\) projects onto the
top \(k\) left singular vectors of \(DS\), then
\[
\mathbb E\|(1-P)D\|_F^2\le C_0\|D-K\|_F^2,\qquad C_0=2+48\cdot32^4.
\tag{3}
\]
Here and below \(1\) in a matrix expression means the identity.

We give a small-singular-value estimate to justify taking expectations
of pseudoinverses. Let \(V\in\mathbb R^{b\times r}\) have orthonormal
columns with \(1\le r\le k\). For any fixed unit \(z\),
\(\|z^{\mathsf T}V^{\mathsf T}\mathcal G\|^2\) is distributed as
\(\sum_j w_j \chi_{p,j}^2\) with \(w_j=\|V[J_j,:]z\|^2\)
and \(\sum_j w_j=1\). The chi-squares are independent, and zero
weights are harmless. Convexity of the exponential and the Gaussian
integral give its moment generating function bounded by
\((1-2u)^{-p/2}\), for every \(u<1/2\). Consequently for
\(H=V^{\mathsf T}\mathcal G\) and fixed \(z\),
\[
\Pr(\|H^{\mathsf T}z\|\ge M\sqrt p)\le 2^{p/2}e^{-pM^2/4},
\qquad
\Pr(\|H^{\mathsf T}z\|\le v\sqrt p)\le (\sqrt e\,v)^p .
\]
The lower bound on the argument of the probability here is not
needed: the second inequality follows by Markov with
\(u=-1/(2v^2)\) for every \(v>0\).

The unit sphere has an \(\epsilon\)-net of size at most
\((1+2/\epsilon)^r\): the balls of radius \(\epsilon/2\) about a
maximal \(\epsilon\)-separated set are disjoint inside the ball of
radius \(1+\epsilon/2\), and maximality implies covering. For
\(0<x\le 1/32\), a \(1/2\)-net bounds
\(\Pr(\|H\|_{\rm op}>\sqrt p/x)\) by
\(5^r 2^{p/2}e^{-p/(16x^2)}\), using
\(\|H\|_{\rm op}\le2\max_{\text{net}}\|H^{\mathsf T}z\|\).
On its complement, if
\(\sigma_{\min}(H)<x\sqrt p\) then a point of the \(x^2\)-net
has norm of its image at most \(2x\sqrt p\).
Hence
\[
\Pr(\sigma_{\min}(H)<x\sqrt p)
\le 5^r 2^{p/2}e^{-p/(16x^2)}
     +3^r (2\sqrt e)^p x^{p-2r}
\le 2 x^{p/2}.
\]
For the last step, \(r/p\le 1/64\),
\(5^{r/p}\sqrt2<2\) and \(2e^{-1/(16x^2)}\le32x^2\le\sqrt x\).
Also \(3^{r/p}2\sqrt e<4\) and
\(4x^{1/2-2r/p}\le4(1/32)^{15/32}<1\).
Integrating this power bound around zero gives full row rank almost
surely and
\[
\mathbb E\,\sigma_{\min}(H)^{-4}
 \le \frac{32^4 +2\cdot32^{4-p/2}/(p/8-1)}{p^2}
 \le \frac{D_0}{p^2},\qquad D_0=2\cdot32^4 .
\]
Indeed the tail integral for the normalized inverse fourth power
above \(32^4\) is bounded by
\(\int_{32^4}^\infty 2 y^{-p/8}\,dy\).
The same proof applies to a single ordinary Gaussian block of width
\(t\). Conditional on \(H\), \(H\mathcal W\) has the distribution of
\((HH^{\mathsf T})^{1/2}Z\) for a standard \(r\times t\) Gaussian
\(Z\). Multiplying the inverse-fourth-moment bounds via this
conditional law shows
\[
\mathbb E\|(V^{\mathsf T}S)^\dagger\|_{\rm op}^4
  \le D_0^2/(p^2t^2).
\tag{4}
\]

Put \(R=D-K\). For a fixed matrix \(T\), one Gaussian column has
\(\mathbb E\|Tg\|^4=(\operatorname{tr}T^{\mathsf T}T)^2+
2\operatorname{tr}((T^{\mathsf T}T)^2)\le3\|T\|_F^4\);
this follows by diagonalizing \(T^{\mathsf T}T\) and using
the second and fourth moments \(1,3\) of a standard real Gaussian.
Cauchy--Schwarz for the sum of the squared column norms then gives
\(\mathbb E\|T Z\|_F^4\le3 t^2\|T\|_F^4\) for a \(t\)-column
Gaussian matrix \(Z\). For \(R\mathcal G\), the triangle inequality
in scalar \(L^2\) applied to
\(\|R\mathcal G\|_F^2=\sum_j\|R[:,J_j]G_j\|_F^2\) similarly bounds
its fourth moment by \(3p^2\|R\|_F^4\).
Conditioning on \(\mathcal G\) yields
\[
\mathbb E\|RS\|_F^4\le9p^2t^2\|R\|_F^4.
\tag{5}
\]

Take \(V\) to span the row space of \(K\) (if \(K=0\), the desired
bound is immediate by contraction). SVD optimality in the sketched
problem gives \(\|(1-P)DS\|_F\le\|RS\|_F\), by competing against a
projector containing the column space of \(K\). Thus
\(\|(1-P)KS\|_F\le2\|RS\|_F\). The identity
\(K=KS(V^{\mathsf T}S)^\dagger V^{\mathsf T}\) then gives
\[
\|(1-P)D\|_F^2\le
  2\|R\|_F^2+8\|RS\|_F^2\|(V^{\mathsf T}S)^\dagger\|_{\rm op}^2 .
\]
Cauchy--Schwarz with (4) and (5) proves (3), with no claim of
independence between the last two factors. All quantities in the
argument for (3) were fixed before drawing the cut sketch.

### 3. From cut estimates to nested projection errors

Let \(A_\star\in\mathcal S_{L,k}\) minimize the error, and put
\(E=A-A_\star\). Work first with the row tree, with a column tree
proof obtained by applying the same argument to \(A^{\mathsf T}\).
At depth \(\ell\), condition on the finer-depth sketches and bases.
Then \(T_I\) is fixed, and (2)--(3) applied to
\[
D=T_I^{\mathsf T}A[I,I^c],\qquad
K=T_I^{\mathsf T}A_\star[I,I^c]
\]
give
\[
\mathbb E\left[
\|(T_I T_I^{\mathsf T}-U_I U_I^{\mathsf T})A[I,I^c]\|_F^2
 \mid\text{finer-depth data}\right]\le C_0\|E[I,I^c]\|_F^2 .
\tag{6}
\]
Indeed \(K\) has rank at most \(k\), \(T_I\) has orthonormal columns,
and the structured sketch is the original cut sketch followed by
\(T_I^{\mathsf T}\); all hypotheses of (3) hold after conditioning.

Write \(P^\ell=\operatorname{blockdiag}_{I\in\mathcal T_\ell}
U_I U_I^{\mathsf T}\) as a full \(N\times N\) projector, and
\(P^{L+1}=1\). Due to nesting,
\(P^\ell P^{\ell+1}=P^{\ell+1}P^\ell=P^\ell\), so
\(\Delta_\ell=P^{\ell+1}-P^\ell\) are pairwise orthogonal
projectors, block diagonal at their own depths. Write
\(\mathcal O_\ell(A)\) for \(A\) with all depth-\(\ell\)
diagonal blocks set to zero (\(\mathcal O_0=0\)).
For the one-sided sibling-block projection \(\Pi_r\), keep
the leaf diagonal and map each off-diagonal sibling block
\(A[I,J]\) to \(U_IU_I^{\mathsf T}A[I,J]\).
Then
\[
\|A-\Pi_r A\|_F^2
 =\sum_{\ell=1}^L\|\Delta_\ell\mathcal O_\ell(A)\|_F^2 .
\tag{7}
\]
In fact, decompose \(A\) into the disjoint leaf diagonals and the
masks \(A_h=\mathcal O_h(A)-\mathcal O_{h-1}(A)\).
The loss at mask \(h\) is
\((1-P^h)A_h=\sum_{\ell\ge h}\Delta_\ell A_h\), with mutually
orthogonal summands as matrices in the Frobenius inner product.
For fixed \(\ell\), the matrices \(\Delta_\ell A_h\), \(h\le\ell\),
retain their disjoint supports, since \(\Delta_\ell\) is block
diagonal at depth \(\ell\), finer than or equal to each mask.
Their squared norms therefore sum to
\(\|\Delta_\ell\mathcal O_\ell(A)\|_F^2\). This gives (7).

At each particular depth, the sum of \(\|E[I,I^c]\|_F^2\)
over nodes is \(\|\mathcal O_\ell(E)\|_F^2\le\|E\|_F^2\).
Using (6) and (7), we have
\(\mathbb E\|A-\Pi_r A\|_F^2\le C_0 L\|E\|_F^2\).
For the one-sided column projection \(\Pi_c\) defined using \(V_J\)
on the right, the same bound holds. The two projections are
orthogonal in Frobenius inner product and commute (they act on
opposite sides of each disjoint block). Consequently
\[
\|A-\Pi_r\Pi_c A\|_F^2
=\|A-\Pi_c A\|_F^2+\|(1-\Pi_r)\Pi_c A\|_F^2
\le\|A-\Pi_c A\|_F^2+\|A-\Pi_r A\|_F^2 .
\tag{8}
\]

### 4. Fit without reading sibling blocks

Condition on both basis trees, fixed independently of \(\Omega\).
For a row \(a\) of a leaf \(K\), \(W_K W_K^{\mathsf T}\)
projects on exactly the permitted row spaces of \(\Pi_c\):
the own leaf diagonal and one block for each ancestor sibling.
The supports of all its subframes are disjoint, so \(W_K\) has
\(d\) orthonormal columns. With \(\alpha=aW_K\),
\(r=a-\alpha W_K^{\mathsf T}\), and \(S_K=W_K^{\mathsf T}\Omega\),
the observed row is
\[
a\Omega=\alpha S_K+r\Omega .
\]
\(S_K\) is standard Gaussian, and \(r\Omega\) is independent of it
with iid \(N(0,\|r\|_2^2)\) entries (or all zero when \(r=0\)).
If \(\tilde A\) is the matrix of fitted rows, the fitted
coefficient difference is \(r\Omega S_K^\dagger\) a.s. Its
conditional expected squared norm given \(S_K\) is
\(\|r\|_2^2\operatorname{tr}((S_K S_K^{\mathsf T})^{-1})\).
For a diagonal entry of the inverse Gram, the Schur complement
is the squared norm of one Gaussian row of \(S_K\) projected onto
the complement of the other rows. The other rows have dimension
\(d-1\) a.s., so this squared norm is \(\chi_{s-d+1}^2\).
For \(\chi_\nu^2\), \(\nu>2\), integrating \(1/x\) against
\(x^{\nu/2-1} e^{-x/2}/(2^{\nu/2}\Gamma(\nu/2))\)
gives \(1/(\nu-2)\) by the gamma recursion. Thus
\[
\mathbb E_\Omega\|\tilde A-\Pi_c A\|_F^2
   =\frac{d}{s-d-1}\|A-\Pi_c A\|_F^2 .
\tag{9}
\]
No independence between fitted rows is needed.

The algorithm's assembled output is \(B=\Pi_r\tilde A\).
The two terms in
\(A-B=(A-\Pi_r A)+\Pi_r(A-\tilde A)\) are orthogonal, hence
\(\|A-B\|_F^2\le\|A-\Pi_r A\|_F^2+\|A-\tilde A\|_F^2\).
The fit lies in the range of \(\Pi_c\), so
\(\|A-\tilde A\|_F^2=\|A-\Pi_c A\|_F^2+
\|\tilde A-\Pi_c A\|_F^2\).
By (9) and \(d/(s-d-1)\le 1\), its conditional expectation
is at most \(2\|A-\Pi_c A\|_F^2\). The one-sided bounds
following (7) now give (1). Finiteness of the expectations
follows from the same estimates.

More precisely, the argument can use *any* comparator
\(C\in\mathcal S_{L,k}\) in place of \(A_\star\) in (6). If
\((A-C)_h=\mathcal O_h(A-C)-\mathcal O_{h-1}(A-C)\), keeping the
cut norms instead of bounding each by the full error gives
\[
\mathbb E\|A-B\|_F^2 \le
3 C_0 \inf_{C\in\mathcal S_{L,k}}\sum_{h=1}^L
                   (L-h+1)\|(A-C)_h\|_F^2 .
\]
This follows by exchanging the two finite sums of the disjoint
mask errors. It is a data-dependent refinement: for example, if
an optimal comparator differs from \(A\) only at the last \(h_0\)
off-diagonal levels, their weights are at most \(h_0\). We make
no assumption of this type about any benchmark family.

To check membership directly, each sibling block of \(B\) is
\(U_I C_{I,J} V_J^{\mathsf T}\); at a node \(P\), all blocks
to its outside come from these forms at \(P\) or its ancestors.
By nesting the restriction of the lifted ancestor basis to
\(P\) has range contained in \(U_P\), and likewise for \(V_P\).
This proves both cut rank conditions. Equivalently the specified
telescoping factor expands each sibling coefficient by the two
sets of transfers, and the leaf diagonals are unrestricted.

## Accounting and comparison

The exact count is two batches of \(p+t\) columns per depth and
one \(s\)-column fit batch. No count depends on spectral data,
and there is only one round (postprocessing has a bottom-up pass).
All SVDs at a fixed depth and all regressions at the leaves can
be carried out in parallel. With classical dense multiplication,
the following are extra work bounds; for SVDs we give the sum of
the \(ab\min(a,b)\) charges from the task, before a primitive
implementation's absolute constant.

| Operation | Work bound or SVD charge |
|---|---:|
| Cut Gaussian samples | \(2L N p + 2(2^{L+1}-2)p(p+t)\) draws |
| Products building \(X\) and nullifying \(Y\) | at most \(4LN(p+t)^2\) scalar multiplications/additions |
| Code SVDs, including full right factors | \(2(2^{L+1}-2)p^2(p+t)\) charge |
| Compress cut responses and build lifted bases | at most \(8LNkt+16LNk^2\) multiplications/additions |
| Cut SVDs for bases | at most \(2(2^{L+1}-2)(2k)^2t\) charge |
| Fit Gaussian samples | \(Ns\) draws |
| Fit SVDs if computed separately | \(2^L d^2s\) charge |
| Project fit probes, apply pseudoinverses and apply left bases | at most \(4LNks+2Nsd+4LNk^2\) multiplications/additions |

Storage and indexing, including saving and packing per-cut data,
take at most a constant times \(LN(p+t)+Nsd\) entry operations
(this deliberately loose bound also covers copying the fit arrays).
Pseudoinverse formation by accounting for ordinary products of the
thin singular factors takes at most \(2\cdot2^L s d^2\) arithmetic
operations beyond the SVDs. The same result is obtained by a
shared QR for the fit on the full-rank event. Order each support's
rows by top-to-bottom sibling features followed by the leaf feature.
Their transpose design has a common QR prefix for leaves with a
common path. Traverse the tree and append the \(k\) design columns
at each node (and \(2k\) more at each leaf); one exact
Gram--Schmidt append costs at most \(8sd\) operations per column.
At a leaf apply \(Q^{\mathsf T}\) and triangular substitution to its
\(2k\) right-hand sides, at most \(2Nsd+2Nd^2\) operations total
over leaves. There are fewer than \(2N\) appended columns overall.
At zero pivots use the separate SVD fit; if a worst-case time
bound at the smaller exponent is desired, it is enough to output
zeros at zero pivots, a null event at the theorem's parameters.

**A (coverage).** This uses exactly the task's arbitrary real
matrices at every \(k,L\ge1\); no symmetry, distribution of
inputs or near-exact regime is assumed. This agrees with all
three reference theorems' coverage.

**B (queries and error).** Like AMSEL26-T13 we use \(O(kL)\)
queries and attain \(O(L)\) squared Frobenius error relative to
the optimal rank-\(k\) HSS error. AMSEL26-T13 uses four sketches
per level and a \(2k\)-column root read, i.e. \(4s_{\rm ref}L+2k\)
for \(s_{\rm ref}\ge3k+2\); at \(s_{\rm ref}=5k\) our explicit
query constant is larger. AMSEL26-T6 gives the better explicit
constant \(2L\) (or \(2L-1\) with the paired root).
FANG26 gives \(\min\{2L-1,2(k+1)+\delta\}\), \(0<\delta\le1\),
and can be depth-independent. These two comparisons are with
explicit access, not with a bound on the oracle queries needed
to run those explicit algorithms.

**C (work and rounds).** AMSEL26-T13 takes
\(O(Nk^2L)\) extra work at \(s_{\rm ref}=5k\) and has
\(L\) sequential, data-dependent calls for the levels plus a
root read. Here the basis work is also \(O(Nk^2 L)\);
the final independent fit incurs the extra \(L\) or \(L^2\)
factor in arithmetic work described above. In exchange all
oracle calls can run in parallel, without scheduling any based
on an earlier answer. AMSEL26-T6 costs \(O(N^2 k)\) at
explicit access. FANG26 is polynomial in \(N,1/\delta\)
at explicit access; we do not make a claim about comparing its
exponent to ours. There is no lower-bound or optimality claim.

For reference comparison only, sources are Amsel, Chen, Duman
Keles, Halikias, Musco, Musco and Persson, *Quasi-optimal
Hierarchically Semi-separable Matrix Approximation*, SIMAX 47(2)
(2026), pp. 586--621, Theorems 6 and 13 (Algorithm 2 for the
query count; arXiv:2505.16937), and Y. Fang, *Depth-independent
approximation at fixed hierarchically semiseparable rank*,
Zenodo preprint, 2026-11-27, DOI:10.5281/zenodo.24596345.
No theorem about HSS approximation from those sources is used
in the proof of (1).

## Implementation and relation to the program

`algorithm/run.sh` executes the pseudocode with independent code
blocks, one-sided basis trees and leaf-wise regression using the
SVD of each design. This is the separate constructive algorithm;
its query distribution and fit are not the same as those of the
score-tuned solver. It implements the same operations for smaller
sketch widths because the evaluation budgets are smaller than
the sufficient theoretical count. The error bound is only
asserted at the theorem's widths. With too few columns at a
depth it completes the SVD basis or, at zero width, takes
the leading coordinate vectors. In floating point it uses a
relative numerical tolerance for least-squares pseudoinverses.
The main solver uses the decoupling insight in its moderate
budget: when estimating bases for two levels from a fresh batch,
it cancels the raw diagonal before row compression instead of
propagating previously estimated diagonal blocks.

## Formalization status

The Lean project specifies the finite product Gaussian law, exact
oracle query matrices, coded annihilators, singular-frame choice,
nested projected spaces, path design frames and Moore--Penrose fit.
The comparator checks matrix theorems for (2), the deterministic
comparison used for (3), membership in the cut-rank class, (7), and
the expectation aggregation (including the exact count) from the
cut and fit moment premises. The unconditional randomized theorem
is marked `stated`: the Gaussian moment and measurability arguments,
including (4), (5), and (9), are proved here in prose rather than
certified by Lean. The integrability premise in that formal statement
is explicit for a parameterized run; the integrability of the
described measurable choices follows from the estimates above.
