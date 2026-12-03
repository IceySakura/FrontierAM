# Exact Galerkin V-cycles on graphs of bounded treewidth

## 1. Result and scope

**Theorem 1 (bounded treewidth).** Let \(c\ge1\) and \(b\ge1\) be integers.
Let \(A\) be an \(n\)-by-\(n\) \(c\)-polynomially bounded SWCDDM matrix,
\(n\ge1\), whose off-diagonal graph has treewidth at most \(b-1\).
There is a deterministic, purely algebraic construction with exact Galerkin
coarse matrices, one ordinary ordered Gauss--Seidel sweep per side, and
\(\gamma_\ell=1\) at every level. It stops at \(n_L=1\), and its cycle is
exact:
\[
Z=A^{-1},\qquad a=b_{\mathrm{spectral}}=1,\qquad \kappa(ZA)=1.
\]
Here \(b\) is the bag-size bound, not the upper spectral constant. The
specific charged work
\[
W_L=n_L^3,\qquad
W_\ell=3\,\mathrm{nnz}(A_\ell)+2\,\mathrm{nnz}(P_\ell)+W_{\ell+1}
\]
is at most \(264b^3 n+5b^3+1\). It is a valid constant-factor proxy for the
arithmetic work in the problem: triangular sweeps, sparse products by
\(A_\ell,P_\ell,P_\ell^\top\), and a scalar solve. The number of nonterminal
levels is \(O(b(1+\log n))\). With only the matrix as input, setup costs
\(T_{\mathrm{setup}}\le O((f(b)+b^3)\mathrm{nnz}(A))\) in sparse
index operations and real arithmetic, for a fixed-parameter function
\(f\) from tree-decomposition construction. For fixed \(b\) this is linear
setup and linear application, without any hypothesis on recursively
generated matrices. The bounds are independent of \(c\); in exact real
arithmetic the construction works also without the polynomial-weight
restriction. No claim of linear exact rational bit complexity is made.

The graph need not be planar (for example, it can have \(K_{3,r}\)
subgraphs for \(b\ge4\)) but its width must be bounded for the linear
work statement. In particular this does **not** close the unrestricted
problem, the planar variant (planar graphs have unbounded treewidth), or
any of the three general-matrix variants.

## 2. The exact cycle mechanism

Let \(w_{ij}=-A_{ij}\) for \(i\ne j\) and
\(s_i=A_{ii}-\sum_{j\ne i}w_{ij}\). Weak chain dominance gives \(s_i\ge0\)
and at least one strictly positive \(s_i\) in each graph component.
The energy identity
\[
x^\top A x=\sum_i s_i x_i^2+\sum_{i<j} w_{ij}(x_i-x_j)^2
\]
follows by expanding both sides. If the energy vanishes, \(x\) is
constant along every positive edge and vanishes at every strict row; hence
it is zero. In particular, \(A\) is SPD and all its diagonals are positive.

At any level, suppose we can remove an independent set \(F\) while leaving a
nonempty set \(C\). Write all \(C\) vertices before all \(F\) vertices (the
internal orders are arbitrary), and write the matrix as
\[
A=\begin{pmatrix} A_{CC}&A_{CF}\\A_{FC}&D_F\end{pmatrix},
\qquad D_F=\operatorname{diag}(A_{ff}:f\in F).
\]
Define harmonic interpolation and the retained matrix by
\[
P=\begin{pmatrix}I\\ -D_F^{-1}A_{FC}\end{pmatrix},
\qquad A' = P^\top A P = A_{CC}-A_{CF}D_F^{-1}A_{FC}.
\tag{1}
\]
Indeed \((AP)_F=0\), so \(P^\top AP=(AP)_C\), giving the identity.
Because \(P\) contains the identity on \(C\), \(A'\) is SPD by the energy
formula \(y^\top A'y=(Py)^\top A(Py)\) for nonzero \(y\).
In a sparse implementation, the last expression in (1) is evaluated by
each fine vertex's complete rank-one update on its remaining neighbors.
No entry of the product is discarded.

The smoother matrix \(G=D+\operatorname{tril}_{-1}(A)\) uses the actual
diagonal and lower triangle of the current Galerkin matrix in this
ordering. Its transpose is the post-smoother. In particular
\(G+G^\top-A=D\succ0\). Let \(S=I-G^{-1}A\); this is the
pre-smoothing error map. The equation \(GS=G-A\) has zero rows on \(F\):
the \(F\)-by-\(F\) block is diagonal, and all \(C\) columns come before
all \(F\) rows. On those rows \(G=A\). Thus \((AS)_F=0\), so the columns
of \(S\) are harmonic on \(F\). In matrix notation, \(S=P S_C\). The
exact coarse projection \(\Pi=P(A')^{-1}P^\top A\) satisfies
\(\Pi P=P\). Therefore \((I-\Pi)S=0\).

The bottom scalar solve is exact. Inductively, if the next **recursive**
cycle is exact for \(A'\), the stipulated Galerkin error propagator at
this level is \((I-G^{-\top}A)(I-\Pi)S=0\). This inductive argument
gives the inverse at every level, not just the quality of a two-grid
cycle with a large exact solve. Neither smoother contains any triangular
fill: fill introduced in (1) belongs only to the next **matrix**, not
to a factor of the current matrix. This uses exact, independent-set
elimination expressed by a Galerkin transfer and an allowed local
sweep; it is not a sparsified elimination or a factored smoother.

For completeness, the intermediate matrices also remain SWCDDM.
Their off-diagonal entries are nonpositive by (1), and the retained row
sums are
\[
s'_i=s_i+\sum_{f\in F} \frac{w_{if}}{A_{ff}}s_f \ \ge 0 .
\]
This follows from \(A'\mathbf1_C=A_{CC}\mathbf1_C-
A_{CF}D_F^{-1}(s_F-D_F\mathbf1_F)\).
If a connected component of \(A'\) had all row sums zero, its indicator
would be in the kernel, contrary to SPD. The polynomial input bound is
not claimed to be inherited.

## 3. Constructing all the independent sets

We use the following external algorithmic result only:
H. L. Bodlaender, *A Linear-Time Algorithm for Finding Tree-Decompositions
of Small Treewidth*, SIAM J. Comput. **25**(6), 1305--1317 (1996),
[DOI:10.1137/S0097539793251219](https://doi.org/10.1137/S0097539793251219).
For each fixed nonnegative integer \(k\), the theorem gives a deterministic
linear-time algorithm on an undirected graph to decide treewidth \(\le k\)
and, in the affirmative case, output a tree decomposition of width at most
\(k\). We use the published fixed-\(k\) theorem, not a uniform linear
bound with a constant independent of \(k\). Its hypotheses hold for the
simple undirected off-diagonal support graph and \(k=b-1\); the case
\(k=0\) can also use one singleton bag per vertex joined into an arbitrary
tree. The output has a number of nodes at most linear in the input size
for fixed \(k\). Below, everything after this call is proved directly.

A tree decomposition consists of a tree of bags \(B_v\), each of size
\(\le b\), covering the vertices; every edge has both ends in a bag;
and the bags containing any given vertex form a connected subtree.
If a supplied decomposition has \(t_{\mathrm{raw}}\) bags, we first
normalize it in \(O(n+b^2 t_{\mathrm{raw}})\) operations. Root at a
nonempty bag and suppress any nonroot bag contained in its current
parent, attaching its children to that parent. This preserves all
three conditions: any edge covered by a removed bag is covered by its
parent, and any occurrence path through a removed bag still goes
through the parent containing that bag. A single rooted traversal,
carrying the nearest retained ancestor, suffices. In the resulting
tree each nonroot bag introduces a vertex not in its parent. A vertex
can only be introduced at the highest occurrence in its connected
subtree. Counting also one vertex of the root, the number \(t_0\) of
bags is at most \(n\).

At the start of a round let \(T\) be the current tree, whose nodes
carry their **original** bags. The invariant is:

* The active vertices are exactly the union of the bags of \(T\).
  The occurrences in \(T\) of each active vertex induce a connected
  subtree.
* Every off-diagonal edge has its endpoints in one bag, or has one
  endpoint in each of two adjacent bags.

Initially we have the stronger edge property of a tree decomposition.
A tree with \(t\ge2\) nodes has at least \(t/2\) nodes of degree at most
two: if \(h\) nodes have degree at least three, \(t+2h\le 2t-2\).
The graph induced by the degree-at-most-two nodes has maximum degree
two. A greedy maximal independent set \(R\) in it has \(|R|\ge t/6\):
its closed neighborhoods cover those nodes, with at most three covered
per chosen node. Fix a traversal order for all choices.

We plan to suppress the nodes in \(R\), meaning delete a degree-one node
or replace a degree-two node by an edge between its two neighbors.
Because \(R\) is independent, its neighbors survive the round.
Simultaneous suppression leaves a nonempty tree \(T'\) with
\(|T'|\le 5t/6\): suppressing each node individually gives the same
result and preserves the tree property. For \(v\in R\), let \(F_v\)
be the vertices whose only bag in \(T\) is \(B_v\).
Exactly \(\bigcup_{v\in R}F_v\) must disappear. Indeed a connected
nonempty occurrence subtree contained in the independent set \(R\)
can only consist of a single node. None of the \(F_v\) sets overlap.

Define
\[
H_v=B_v\ \cup\! \bigcup_{u\sim_T v}B_u,\qquad |H_v|\le 3b \quad(v\in R).
\]
By the edge invariant each vertex of \(F_v\) has neighbors only in
\(H_v\). There is no vertex of \(F_{v'}\) in \(H_v\) for \(v'\ne v\)
in \(R\), because that vertex's only bag is \(v'\), and \(v'\) is not
adjacent to \(v\). Remove the first vertex of every nonempty \(F_v\)
as one Galerkin step (1), then the second of each set as another, and
so on, skipping steps with no removals. At most \(b\) steps occur.
Throughout this micro-schedule, the neighbors of every not-yet-removed
vertex of \(F_v\) are still confined to \(H_v\): each removal in \(F_v\)
can only add edges within \(H_v\), and any removal from another group
adds no edge incident to \(F_v\). Consequently every micro-step really
does remove an independent set, including in the **filled** graph at
that step. There is always a nonempty retained vertex set since \(T'\)
has a surviving nonempty bag (we may discard initially empty bags by
the same subset rule).

To verify the invariant for \(T'\), an occurrence path between two
surviving bags becomes an occurrence path after suppression: every
internal segment through a removed degree-two node is replaced by its
new edge. A retained vertex of \(B_v\) with \(v\in R\) also belongs to
some surviving neighbor bag, since its path to any other occurrence
must first traverse such a neighbor. Every remaining vertex of \(H_v\)
thus belongs to one of the one or two surviving neighbor bags of \(v\);
these are adjacent in \(T'\) if there are two of them. All new filled
edges are within one such \(H_v\). Also, any old edge witnessed using
a removed bag has both retained endpoints in that \(H_v\): the other
witness bag, if any, was adjacent and therefore survives. This proves
the edge invariant for all old and new edges. Nothing forces a change
to the bag contents on surviving nodes.

Repeat until one bag is left. Now at most \(b\) vertices remain; remove
singletons until one vertex is left, using exactly (1) again. At each
actual step the dimension decreases strictly, and the only exact
terminal solve has order one. If initially \(n=1\), use the scalar
solve with no nonterminal level. Since \(t\) contracts geometrically
even in rounds with no elimination, the stated bound on the depth
follows.

## 4. Work and setup, including fill

In a round beginning with \(t\) bags, there are at most \(bt\) active
vertices. Counting ordered pairs in equal and adjacent bags accounts
for at most \(3b^2t\) possible matrix entries, including diagonals.
During the micro-steps, extra pairs occur only in the \(H_v\), and
there are at most \(9b^2|R|\) more. Thus at every such step
\(\mathrm{nnz}(A_\ell)\le12b^2t\). The identity rows of \(P\) and the
at most \(3b\) neighbors per eliminated vertex give
\(\mathrm{nnz}(P_\ell)\le bt+3b\cdot bt\le4b^2t\). One micro-step costs
at most \(44b^2t\) in the charged work. There are at most \(b\) of
them per round and the sum of round-start \(t\)'s is at most
\(6t_0\le6n\). The final single-bag stages have matrix entries at most
\(b^2\) and interpolation entries at most \(b^2\) per stage, and fewer
than \(b\) stages; their contribution is at most \(5b^3\). The final
scalar adds one. SPD gives \(n\le\mathrm{nnz}(A)\), so the explicit
bound yields linear application for fixed \(b\).

Given a decomposition, setup can perform all suppressions and active
membership scans in \(O(b^2\sum t)\) index operations after
normalization. Enumerate current bag memberships; grouping or flagging
by original vertex labels needs an array of length \(n\) initialized
only once. Clear only the entries touched that round, or use round
timestamps. For one micro-step, scan the current stored matrix,
record the retained entries, and emit the rank-one updates from (1),
one square list of contributions for each eliminated vertex. Reindex
the active vertices to a contiguous range of length \(n_\ell\).
Radix-sort the list of pairs by two counting-sort passes using that
range and add all contributions with the same index pair. Each
such pass costs linear time in the list length plus \(n_\ell\), not in
the size of the original graph at each level. The lists are at most
\(O(\mathrm{nnz}(A_\ell)+b^2|F|)\). Across all stages
\(\sum |F|=n-1\); storing Galerkin matrices, sparse interpolation,
and the ordering data costs \(O(b^3 n)\) time and space after
normalization. There is no dense matrix multiplication in this
construction. Including graph construction and Bodlaender's fixed
parameter preprocessing gives Theorem 1.

**Growing-width corollary.** The construction also handles input graphs
of treewidth \(k=O(\log\log(n+4))\) with deterministic
\(\widetilde O(\mathrm{nnz}(A))\) setup and
\(O(\mathrm{nnz}(A)(1+\log\log(n+4))^3)\) application, still exactly.
For this corollary use T. Korhonen, *A Single-Exponential Time
2-Approximation Algorithm for Treewidth*, [arXiv:2104.07463v3](https://arxiv.org/abs/2104.07463v3),
Theorem 1.1. For an undirected \(n\)-vertex graph and a width parameter
\(k\), the algorithm in \(2^{O(k)}n\) time either returns a width at most
\(2k+1\) decomposition or correctly reports that the treewidth exceeds
\(k\). A sequence of parameters \(1,2,4,\ldots\) suffices if an upper
bound is not supplied; width zero can first be checked by inspecting
whether the graph has any edges. Normalize the decomposition as above
and substitute \(b=O(1+k)\) in the setup and work proof, with at most
a constant extra width factor from doubling. This allows unbounded
treewidth but is not a general SWCDDM result.

## 5. A second class: arbitrary-width blocks joined by bridges

**Theorem 2.** Fix \(c\ge1\), \(0<\delta\le1\) and \(\eta\ge0\).
Let \(A\) be a \(c\)-polynomially bounded SWCDDM matrix of positive order.
Delete all bridges of its support graph and denote the resulting
components by \(U\). Write \(d_i^{\rm in}=\sum_{j\in U,\ j\ne i}w_{ij}\)
for \(i\in U\). Require the following *input properties* for every
nonsingleton block \(U\):

1. Its weighted Laplacian satisfies, for all \(x\in{\mathbb R}^U\),
   \[
   \delta\min_{t\in\mathbb R}\sum_{i\in U}d_i^{\rm in}(x_i-t)^2
      \le \sum_{\{i,j\}\subseteq U}w_{ij}(x_i-x_j)^2 .
   \tag{2}
   \]
2. At each \(i\in U\), the sum of outgoing weights and the pin is at most
   \(\eta d_i^{\rm in}\), equivalently \(D_{ii}=A_{ii}\le(1+\eta)d_i^{\rm in}\).

Then deterministic \(O(\mathrm{nnz}(A))\) setup constructs a strictly
Galerkin V-cycle with one ordered Gauss--Seidel sweep on each side
per level, a scalar bottom, and charged work at most
\(2117\,\mathrm{nnz}(A)+41\). Its constants are
\(\delta/(4(1+\eta))\) and \(1\), so \(\kappa(ZA)\le4(1+\eta)/\delta\).
There is no restriction on the treewidth, volume, count, or edge
contrasts of the blocks beyond (2) and the stated interface condition.
For example one can take growing unweighted cliques connected by
single bridge edges in an arbitrary tree, with bounded weighted
external degree per vertex; the normalized gap is bounded below and
the width of the full graph grows.

**Construction.** The bridge partition is computed from the support
by one depth-first search and then a connectivity pass with bridges
ignored. To see the linear-time bridge test, record for each subtree
the least discovery index of its vertices or of an ancestor reachable
by a non-tree edge from such a vertex; combine child minima from the
bottom up and inspect every non-tree edge. In undirected DFS every
non-tree edge joins an ancestor and descendant (otherwise DFS would
have entered the later subtree before finishing the earlier one).
A parent edge is a bridge exactly if no non-tree edge leaves the
child subtree for the parent or an earlier ancestor, i.e. its
subtree minimum exceeds the parent's discovery index.

If no block contains more than one vertex, use Theorem 1 directly
on the forest. Otherwise \(P\) maps each scalar coarse value to a
constant on its block. Every inter-block edge is a bridge.
Two different bridges between the same blocks, or a cycle of
bridge edges in the quotient, would yield an alternative walk
around one of those bridges using the connected blocks, contrary
to its being a bridge. Hence the quotient is a forest.
The coarse energy is the sum of bridge energies and the aggregated
pins; it is exactly \(P^\top A P\), and its matrix is SWCDDM by
the energy and SPD argument in Section 2. At this level and
below use the exact V-cycle of Theorem 1 with \(b=2\), which is
applicable to a forest. This is a recursive setup on a forest of up
to \(n\) nodes, not an assumption of a dense exact solve on that
quotient. Bridge detection, aggregation, and one sweep per side on
the top level add linear work, including the first transfer with
\(\mathrm{nnz}(P)=n\). If the multiple-vertex case applies, the
total charged work is \(3m+2n+2112\,n_1+41\le2117m+41\)
with \(m=\mathrm{nnz}(A)\). The all-singleton case also meets it.

**Spectral proof.** Put \(K=(1+\eta)/\delta\ge1\).
For any \(x\), choose coarse values attaining the minima in (2) on
nonsingletons and matching \(x\) on singletons. Summing proves
\[
\exists y,\quad \|x-Py\|_D^2\le K\|x\|_A^2 .
\tag{3}
\]
Only the intra-block energies were used on the right. Let \(Q\)
be the \(A\)-orthogonal projector onto \(\ker P^\top A\), which is
the exact coarse correction error since the forest cycle is exact.
If \(z\) lies in that kernel, then for the choice in (3),
\[
\|z\|_A^2= (z-Py)^\top A z
   \le \|z-Py\|_D\,\|Az\|_{D^{-1}},
\quad\text{so}\quad
\|Az\|_{D^{-1}}^2\ge K^{-1}\|z\|_A^2 .
\tag{4}
\]

For ordinary Gauss--Seidel write \(G=D+L\), with \(L\) the strict lower
triangle in the specified order, and \(S=I-G^{-1}A\).
Its \(A\)-adjoint is \(S^*=I-G^{-\top}A\). Direct expansion, using
\(G+G^\top-A=D\), gives
\[
\|S^*z\|_A^2
=\|z\|_A^2-(Az)^\top G^{-1}D G^{-\top}(Az) .
\tag{5}
\]
Let \(W\) have the off-diagonal weights \(w_{ij}\) and zero diagonal.
The symmetric matrix \(D^{-1/2} W D^{-1/2}\) has norm at most one:
bound its quadratic form in absolute value by replacing its
argument by entrywise absolute values and using \(2ab\le a^2+b^2\)
on the resulting pairs and \(\sum_j w_{ij}\le D_{ii}\).
The absolute entries of \(D^{-1/2} L D^{-1/2}\) are bounded by the
corresponding entries of that symmetric nonnegative matrix. Thus,
by pointwise domination on absolute values of any vector, the
lower triangle also has norm at most one. It follows that
\(\|D^{-1/2}G D^{-1/2}\|\le2\), so \(G^\top D^{-1}G\preceq4D\) and
\(G^{-1}DG^{-\top}\succeq \tfrac14D^{-1}\).
Equations (4) and (5) now give
\(\|S^* Q\|_A^2\le1-1/(4K)\).
Since the full top error propagator is \(S^* Q S\), it is
positive semidefinite in the energy inner product and has norm
\(\|Q S\|_A^2=\|S^*Q\|_A^2\). This proves the claimed constants in
the nontrivial block case; the direct forest cycle is exact.
The calculation is independent of any spectral assumption on the
quotient or a generated matrix. The first-transfer estimate is a
two-grid estimate, while Theorem 1 proves the entire recursive tail,
including its setup and work.

## 6. Comparison with the strong references

| Axis | This result | Strong reference and limitation |
|---|---|---|
| **A: matrix class and hierarchy** | All SWCDDM with bounded-treewidth support, including arbitrary positive edge contrasts and all legal pins, strict Galerkin at every step, scalar bottom, no recursive SAP assumption. | XZ17-T45/T52 concern much broader SPD classes at two grids; their bounds do not construct this recursive hierarchy. BCKZ13-T42's general-graph aggregation result concerns two grids for unweighted graph Laplacians; its recursive AMLI analysis in §5 uses structured model grids. The matrix-class comparison is a tradeoff, not an extension to arbitrary graphs. |
| **B: spectrum and application** | \(Z=A^{-1}\) with \(O(\mathrm{nnz}(A))\) application at fixed width, including all fill, and one pre/post pair. | XZ17-T45 gives the two-grid energy identity relating the contraction to the XZ constant; T52 gives approximation-based two-grid bounds. Neither accounts for a scalar-bottom solver on this class. BCKZ13-T42 gives a bounded two-level estimate on its unweighted class; the separate model-grid AMLI bound is not a linear-work statement for this class. The exact condition number here is optimal as a spectral value, since any SPD preconditioned operator has \(\kappa\ge1\); no lower bound for all algorithms or all graphs is claimed. |
| **C: deterministic setup** | Pure graph support and local numerical updates; deterministic \(O(\mathrm{nnz}(A))\) setup at fixed width from the matrix alone. | XZ's identities/bounds apply for a given coarse space and smoother, not as a construction-time bound. BCKZ's pairwise matching is a direct algebraic construction for its two-level estimate, but no bounded-treewidth weighted scalar-bottom setup guarantee follows from it. The setup statement here is restricted to fixed width and uses a width-recognition algorithm. |

Reference versions for this comparison: J. Xu and L. Zikatanov,
*Algebraic Multigrid Methods*, Acta Numerica **26** (2017),
591--721, Theorems 4.5 and 5.2,
[DOI:10.1017/S0962492917000083](https://doi.org/10.1017/S0962492917000083);
J. Brannick, Y. Chen, J. Kraus and L. Zikatanov, *Algebraic Multilevel
Preconditioners for the Graph Laplacian Based on Matching in Graphs*,
SIAM J. Numer. Anal. **51** (2013), 1805--1827, Theorem 4.2 and §5,
[DOI:10.1137/120876083](https://doi.org/10.1137/120876083).
The theorem numbers in the comparison are the published ones.
No estimates from those works are used in the proof.

For Theorem 2, on **A** the class is again a tradeoff: it includes
arbitrary-width weighted blocks with a uniform input gap and an
arbitrary bridge forest, not general SPD or all SWCDDM; it yields
the full recursive scalar-bottom cycle. On **B** it adds a uniform
spectral bound and charged linear application for this class,
whereas XZ17-T52 gives a given-space two-grid estimate and
BCKZ13-T42's arbitrary-graph bound is two-grid and unweighted.
On **C** the graph step (bridges) and forest schedule give
deterministic linear setup from the sparse matrix alone; no
geometric coarsener or recursive approximation constant is
supplied. We do not claim a novel two-grid inequality in (3)--(5);
the recursion, structure, and work proof are the additional parts.

## 7. Formal verification scope

`formal/Theory/Model.lean` is the shared model, imported by both
the challenge and the proof files. The checked results give the
SWCDDM energy and positivity, exact Galerkin positive definiteness,
SWCDDM preservation under harmonic coarsening, legality of ordered
Gauss--Seidel, the harmonic range and exact coarse-entry formula,
and recursive scalar-bottom spectral
equivalence for a schedule as constructed here. The work proof
also checks the sum from the per-round ledger and the actual
recursive nonzero-count charges. Construction of the ledger
by graph contractions, the sparse setup operation count, and the
bridge-block extension are argued in this document.

As a fully checked constructive special case, `tridiagonal_exact` starts
with arbitrary weighted SWCDDM of tridiagonal support in path order,
and has charged work \(\le45n+1\). A union of paths can be put in this
order by traversing from its endpoints and concatenating the resulting
orders, in linear time without coordinates. Keep the even indices
and remove the odd ones (using zero-based indexing). The latter are
independent; by (1) an off-diagonal link between two surviving vertices
of original index difference greater than two cannot be formed.
After dense reindexing of the even indices the coarse support is again
tridiagonal. A row has at most three possible positions both in \(A\)
and in the harmonic transfer, so the local charge is at most \(15n\).
The size \(k=\lceil n/2\rceil\) satisfies \(3k\le2n\) for \(n\ge2\),
giving \(W\le15n+45k+1\le45n+1\) by induction. The scalar bottom
has charge one. The same count with (1) bounds the actual sparse
setup, since each removed row has at most two neighbors. Lean proves
the existence of the hierarchy, the support invariant, exact
recursive spectral equivalence and the \(45n+1\) work bound.
