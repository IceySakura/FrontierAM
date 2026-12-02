# The sharp depth dependence of explicit greedy HSS approximation

## Result and scope

Use the perfect binary tree, leaf size \(2k\), real square matrices of
order \(N=2^{L+1}k\), and the two-sided block-rank definition of
\(\mathcal S_{L,k}\) in the question. Write \(G(A)\) for any output of
the explicit, bottom-up greedy algorithm of Amsel et al.: use exact
top-\(k\) left and right singular subspaces of the current off-diagonal
block rows and columns, save the diagonal blocks exactly, and compress.
The squared Frobenius norm is used throughout.

**Theorem 1 (depth-dependent lower bound, independent of SVD ties).**
For every \(k,L\ge 1\) and real \(0<t<1\) there is an explicit
\(A=A_{L,k,t}\) with
\[
    0 < k t^2 \le E_{L,k}(A)\le k,\qquad
    \|A-G(A)\|_F^2=(2L-1)kt^2
\]
for **every** choice of singular subspaces in the algorithm. In
particular, for every \(\eta>0\) the worst-case ratio at these **same**
\((k,L)\) is at least \(2L-1-\eta\). For example, take
\(t=1-\min(1/2,\eta/(4L))\). The example uses a partial matching of scalar
matrix entries and only \(2Lk\) nonzeros.

**Sharpness for the named algorithm.** If the two spaces at the final
level are taken from the same SVD of each directed sibling block
("paired at the root"), its worst-case ratio is exactly \(2L-1\)
as a supremum, for each \(k,L\ge1\). Without a pairing requirement,
the upper bound is \(2L\), and the supremum over all inputs **and
allowed tie choices** is \(2L\). The first statement does not require
pairing, nor is its lower bound caused by singular-value ties. No lower
bound for all HSS approximation algorithms, or for the randomized
black-box algorithm, is asserted.

The counterexamples and analysis concern explicit entry access in the
question's exact-real model with exact SVD. No matvec queries are used,
and no assumptions are made about the oracle of any black-box
algorithm.

## Construction and feasible competitor

Number groups of \(k\) consecutive coordinates by \(0,\ldots,2^{L+1}-1\),
so a leaf has two groups. Use \(h=2^L\) and \(m=L-1\). A directed edge
\((p,q)\) of weight \(b\) denotes the \(k\times k\) block \(bI_k\) in
**row** group \(p\), **column** group \(q\). All unlisted entries are zero.
The edge of weight 1 is
\[
 (0,h).
\]
The edges of weight \(t\) are
\[
\begin{array}{lll}
    (2^j,2^{j+1}), & (h+2^{j+1},h+2^j), & 0\le j<m,\\[1mm]
    (2^m,h+2^m). &&
\end{array}
\]
These are distinct in row groups and in column groups. The latter
edges form a directed path, increasing in the left half and decreasing
in the right half, with one bridge between halves. Let \(C\) delete
just \((0,h)\). Each nonroot node is an interval contained in one half,
so the path vertices in the node form a consecutive segment of the
path (possibly empty). At most one edge enters the node and at most one
leaves it. Thus \(C[I,I^c]\) and \(C[I^c,I]\) each contain at most one
nonzero \(k\times k\) block of the form \(tI_k\) and have rank at most
\(k\). This includes a node containing an endpoint and the case
\(m=0\). Therefore \(C\in\mathcal S_{L,k}\) and \(\|A-C\|_F^2=k\).

Conversely, the left-to-right root block, restricted to row groups
\(0,2^m\) and column groups \(h,h+2^m\), is
\(\operatorname{diag}(I_k,tI_k)\). For any \(B\in\mathcal S_{L,k}\) the
same restriction has rank at most \(k\), so its kernel contains \(k\)
orthonormal vectors. On each of them the squared norm of the action
of the restricted error is at least \(t^2\). Extend those vectors
to an orthonormal basis and sum the squared norms: this is bounded
above by the full squared Frobenius error. This proves the claimed
positive lower bound on \(E_{L,k}(A)\).

## What the greedy algorithm does

Use stages \(j=0,\ldots,m\) in bottom-up order. Stage \(j\) has nodes
of width \(2^{j+1}\) groups in original coordinates. We use an
equivalent view in those coordinates: the current compressed matrix is
embedded back via the isometric block-diagonal bases built in previous
stages. Before stage \(j\), the state contains the edge \((0,h)\), the
bridge \((2^m,h+2^m)\), and the two edges for each \(r\ge j\) with
\(r<m\). Each surviving coordinate group is contained in the
corresponding previous row or column basis span.

Here is why the isometric view gives the actual decisions and output.
If \(X\) is the current compressed matrix, with block-diagonal
isometries \(P,Q\) from the preceding stages, its lift is \(PXQ^\top\).
For a current node \(I\), its off-diagonal block row is
\(P_I X[I,I^c] Q_{I^c}^\top\) in the corresponding compressed
partition. Multiplication by these isometries preserves nonzero
singular values and lifts the associated left singular spaces.
The same holds on the column side. More explicitly, if the local
block row consists of disjoint weighted identities on distinct
group rows and column groups, its row Gram matrix acts as \(b^2 I\)
on each active row group of weight \(b\), and as zero on the remaining
coordinates. If there is exactly one active group, the top-\(k\)
projection fixes that group. If there are two with weights \(1,t\),
it fixes just the weight-1 group and annihilates the other. The
matrix after subtraction of the exact diagonal blocks and compression,
lifted by the updated isometries, is obtained by applying these row
and column projections to the off-diagonal blocks. Zero singular
directions cannot create entries in this operation. The output is the
sum of the lifted saved diagonal blocks and the final lifted
compressed matrix. This argument uses the defining singular-vector
equations \(XX^\top u=\sigma^2u\) and \(X^\top Xv=\sigma^2v\).

At stage \(j<m\), the live positions below \(2^{j+1}\) in the left
half are 0 and \(2^j\), and the live positions below \(h+2^{j+1}\)
in the right half are \(h\) and \(h+2^j\). Every other position of
a live group is a multiple of the stage width. Thus:

- The first node of the left half has the row competition
  between the anchor at 0 and the satellite at \(2^j\).
- The first node of the right half has the column competition
  between the anchor at \(h\) and the satellite at \(h+2^j\).
- There is no other competition in the same orientation in any
  node. All live edges cross their respective stage nodes: the
  left satellite's destination \(2^{j+1}\) is in the next left node,
  the right satellite's source \(h+2^{j+1}\) is in the next right
  node, all subsequent edges join distinct nodes, and the anchor
  and bridge cross the halves.

The stated projections therefore delete precisely those two
satellites. The stage saves no nonzero diagonal entries. This proves
the invariant by induction from the physical matrix at \(j=0\).
At \(j=m\) the two nodes are the halves. The only remaining edges
are the anchor and bridge, with weight \(1>t\). The bridge is
annihilated and the anchor survives. Thus \(G(A)\) consists of just
the weight-1 anchor; the squared loss is exactly \((2L-1)kt^2\).
The proof is algebraic, with no numerical or computational
assumptions about the example.

## Sharp upper bound with root pairing, and the role of ties

The following argument also proves the comparison upper bound rather
than assuming the point at issue. At any stage let \(X\) be the
current matrix, \(M\) its off-diagonal part in the current block
partition, and \(U,V\) the greedy block-diagonal isometries. Write
\(P=UU^\top,\,Q=VV^\top\). If \(Y\) is a comparator in the remaining
HSS class, let \(Z\) be its off-diagonal part in the same partition.
Its block rows and columns have rank at most \(k\).
Projection onto the spans of those block rows and columns, compared
with the optimal singular subspaces, proves
\[
   \|(I-P)M\|_F^2\le \|M-Z\|_F^2,\qquad
   \|M(I-Q)\|_F^2\le \|M-Z\|_F^2.
\]
For instance, in a block row choose a rank-\(k\) space containing
the column space of the comparator's block row; it annihilates that
row under the complementary projection, a contraction. The optimality
used here follows by diagonalizing the Gram matrix: the captured
energy is the sum of eigenvalues times the diagonal of the projector
in the eigenbasis, whose entries lie in \([0,1]\) and sum to \(k\).
That sum is maximized by the top \(k\) eigenvalues.
By the orthogonality of the left ranges,
\[
   \|M-PMQ\|_F^2
   =\|(I-P)M\|_F^2+\|PM(I-Q)\|_F^2
   \le 2\|X-Y\|_F^2.
\]

Propagate \(Y\) to \(U^\top ZV\). It belongs to the remaining
HSS class: a remaining node comprises whole current nodes, so its
cross-block restrictions are obtained by multiplying cross-block
restrictions of \(Y\) on each side, which cannot increase rank.
Moreover,
\(\|U^\top(M-Z)V\|_F^2\le\|X-Y\|_F^2\).
Starting from an optimal \(Y\), all these errors are at most
\(E_{L,k}(A)\). The local squared losses
\(\|M-PMQ\|_F^2\) sum exactly to the final squared error by
orthogonality: at each reconstruction step the residual
\(M-PMQ\) is perpendicular to every matrix \(UHV^\top\), and
\(H\mapsto UHV^\top\) is isometric. The diagonal saved at that
stage is added back exactly.

At the last stage there are two directed off-diagonal blocks.
With paired singular vectors on each, \(PMQ\) gives its best rank-\(k\)
approximation, so this stage costs at most \(E_{L,k}(A)\), not
\(2E_{L,k}(A)\). For completeness, the best-approximation assertion
follows from the captured-energy argument above: any rank-\(k\)
candidate has column space of dimension at most \(k\), and projecting
the original into that space is no worse than the candidate. Hence
the upper bounds are \(2(L-1)+1\) with pairing and \(2L\) with
independent choices. Theorem 1 makes the paired bound sharp and
proves the same result for the worst case restricted to inputs
whose final directed blocks have a unique rank-\(k\) truncation
(a zero block also has a unique truncation).

For the independent-tie supremum, change only the bridge weight
to 1. It has no effect on the stage-\(j<m\) competitions, where
its groups lie outside the two first nodes. At the final stage take
the row projection onto the anchor's row group and the column
projection onto the bridge's column group for the left-to-right
block. Both are legal top-\(k\) subspaces now, but neither edge
survives. This is true also when \(L=1\), with no prior stages.
The competitor obtained by deleting the anchor still costs \(k\),
and the lower-bound argument with the restricted identity shows
the optimum is \(k\). The ratio is \(2+(2L-2)t^2\), which tends
to \(2L\).

## Comparison, cost, and sources

**A (coverage).** The upper analysis applies to all real inputs and
all \(k,L\ge1\) in the explicit model, just as AMSEL26-T6. The lower
bound concerns that same algorithm and input class, at every \(k,L\),
improving AMSEL26-T12. Restricting its witnesses to a sparse family
does not restrict the resulting worst-case lower bound. Neither
this analysis nor the counterexamples impose a lower bound on
AMSEL26-T13. The program outside `theory/` is not part of this claim.

**B (squared-error and queries).** With explicit entries, there
are zero oracle calls for the named algorithm. AMSEL26-T12's
approximation-ratio lower bound \(2-\varepsilon\) is replaced by
\(2L-1-\eta\) for arbitrary tie choices, and the latter is sharp for
the paired variant. AMSEL26-T6's upper bound is \(2L\); it is
unimprovable as a bound permitting all tie choices, and its linear
order is unimprovable even without exploiting ties. This is a
sharpness result **for explicit greedy SVD**, not a closure of
OP-00176 or OP-00177. AMSEL26-T13 instead gives an expected all-input
bound via independent sketches. With \(s=5k\), its query count can
be \(20kL+2k\) and its factor is at most
\(4(1+2\sqrt{3}\,e)^2 L\), by substituting into its constants
\(\Gamma= L(\Gamma_{\rm r}+\Gamma_{\rm c})(1+\Gamma_{\rm d})\),
\(\Gamma_{\rm r}=\Gamma_{\rm c}=(1+2e(s-2k)/\sqrt{(s-3k)^2-1})^2\),
\(\Gamma_{\rm d}=2k/(s-2k-1)\).
The query count is the four \(s\)-column sketch batches per stage
and the final \(2k\)-column extraction. There is no black-box
upper-bound improvement asserted here.

**C (arithmetic and rounds).** The sparse witness can be generated
with at most \(100(1+Lk)\) elementary operations on indices and
weights, or as a dense array using at most \(N^2\) additional zero
writes. To quantify the explicit algorithm, let \(c_{\rm svd}\)
bound the cost of an exact \(a\times b\) SVD by
\(c_{\rm svd}ab\min(a,b)\) in the stated primitive cost model.
At current order \(n\), all block-row and block-column SVDs together
cost at most \(4c_{\rm svd}n^2k\); there are \(n/(2k)\) of each
and each has dimensions \(2k\) and \(n-2k\). The two block multiplications
cost at most \(3n^2k\) scalar adds and multiplies, as each of the
\((n/(2k))^2\) blocks costs at most \(12k^3\). Copying, packing and
zeroing can be done in at most \(8n^2\) further operations. Since
\(\sum_{j=0}^{L-1}(N/2^j)^2<4N^2/3\), the explicit algorithm can
be implemented within \(20(1+c_{\rm svd})N^2k\) operations, and
root pairing does not increase this bound. The \(L\) compression
stages are sequential; all node SVDs in a stage can run in parallel.
There are no adaptive query rounds. By comparison, T13 needs
\(L+1\) adaptive rounds (parallel batches within each stage) and
at most a reference absolute-constant multiple of
\(5Nk^2L+25Nk^2\) extra operations with \(s=5k\).

**Reference.** N. Amsel, T. Chen, F. Duman Keles, D. Halikias,
C. Musco, C. Musco, and D. Persson, *Quasi-optimal Hierarchically
Semi-separable Matrix Approximation*, SIAM J. Matrix Anal. Appl.
47(2), 586–621 (2026); [arXiv:2505.16937v2](https://arxiv.org/abs/2505.16937v2).
The numbering T6, T12, T13 is the numbering in the question/SIMAX
version. For explicit access we use the specification of the greedy
meta-algorithm with the choice in the paragraph **Explicit matrices**:
save the exact diagonal blocks, independently use optimal two-sided
local singular spaces, and compress the remainder. T6 is its
all-input \(2L\) bound, T12 the existence of a \(2-\varepsilon\)
lower-bound example. In T13 the hypotheses are arbitrary real \(A\)
of the same size, exact matvecs in both orientations, and
\(s\ge3k+2\); the conclusions are the query, computational and
expected squared-error comparisons used above. These reference
bounds are used for comparison only. The new construction, its
greedy evolution, and the paired upper bound are proved here.

## Formalization

`formal/Theory/Statements.lean` and `formal/Theory/Proofs.lean` state
and prove Theorem 1 as `HSSApprox.greedy_depth_obstruction`.
Lean uses \(m=L-1\) and indices \((p,a)\) in
`Fin (2^(m+2)) × Fin k`, identified with the original index \(pk+a\).
It states the two bounds on the optimum without introducing an
argmin: one bound holds for every feasible matrix and the other
is witnessed by the explicit competitor. Its `Greedy` relation
describes the lifted matrices and allows **all** block-local
projectors maximizing captured energy, not only coordinate
projectors. In an actual SVD run each cut's data lies in the
previous isometries' ranges, so allowing projections in the full
physical space does not raise the maximum: positive singular
directions lie in those ranges, and adding a direction in the
nullspace has no effect. The formalized property includes the
existence of a run and the same exact loss for every such run.
The general upper bound and the tied variant are separate
mathematical comparisons in this document.
