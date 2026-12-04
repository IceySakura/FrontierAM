# Defect-budgeted harmonic Galerkin reduction

## 1. Results and scope

The construction keeps the Galerkin product exactly, even when an
interpolation row is rounded. The rounded object is a row of \(P\), **not**
an entry of a coarse matrix. The algorithm selects a coarse coordinate
set, constructs sparse approximate harmonic extensions, and assigns
recursive calls and smoothing sweeps by charging work to the resulting
Galerkin matrix. The analysis separates loss from interpolation and loss
from fine-coordinate relaxation.

There are two main results and a scheduling corollary.

**R1 (recursive defect budget).** For a finite hierarchy of real SPD
matrices constructed by the reduction below, let
\(L\) be its depth and \(n_L\le k_0\) its terminal size. At each level use
C-before-F forward SOR and the reverse sweep after coarse correction,
with \(0<\omega_\ell<2\), \(\nu_\ell\ge1\), and
\(\gamma_\ell\in\{1,2\}\). Define computable local numbers
\(\tau_\ell\ge1,\ 0<\sigma_\ell\le1\) by (4) and (5) below. Then, with
\(b_L=1\), put

\[
\begin{aligned}
\eta_\ell &= 1-(1-b_{\ell+1})^{\gamma_\ell},\\
U_\ell &= \frac{1+(\tau_\ell-1)(1-\sigma_\ell)}{\sigma_\ell},\\
b_\ell &= \frac{\eta_\ell}{\tau_\ell+\eta_\ell U_\ell}.
\end{aligned} \tag{1}
\]

For independent F with \(\omega_\ell=1\), use the stronger
\(b_\ell=\eta_\ell/\tau_\ell\). For exact harmonic transfer use
\(b_\ell=\min(\sigma_\ell,\eta_\ell)\), including when F is not independent.
The exact symmetric recursive cycle satisfies
\[
b_0 A_0^{-1}\preceq Z\preceq A_0^{-1}.
\tag{2}
\]
This is an instancewise bound, not a uniform assumption about an
unspecified coarse hierarchy. Section 4 gives an explicit selection
rule and bounds every number used by (1) from the **input graph** for an
entire matrix class.

**R2 (unconditional construction).** Suppose \(A_0\) is SWCDDM, \(n\ge1\),
and every graph minor of its off-diagonal support has at most three
undirected edges per vertex. This covers planar SWCDDM, with no embedding
supplied, and imposes no bound on the ratios of real positive weights.
In particular it holds for every \(c\)-polynomially bounded planar
SWCDDM matrix, for arbitrary \(c\ge1\). There is a deterministic,
algebraic algorithm producing a strict Galerkin SSOR V-cycle with
\(n_L=1\) and
\[
  W_0\le57\,\operatorname{nnz}(A_0),\qquad
  (2 n^8)^{-1} A_0^{-1}\preceq Z\preceq A_0^{-1}.
  \tag{3}
\]
Sparse setup takes \(O(m\log(n+1))\) arithmetic operations for
\(m=\operatorname{nnz}(A_0)\) using comparison sorting, and \(O(m)\)
storage. No planar embedding algorithm, graph discretization, direct
factorization, or graph sparsifier is part of this construction. This
is a polynomial, **not** a polylogarithmic, condition bound. It is a
partial result, not a resolution of Problem 2.3 or its planar variant.

The improvement of interest here is an explicit, weight-contrast
independent **multilevel** guarantee with linear cycle work and a
constant-size bottom solve, together with a local certificate that can
be significantly stronger than (3). On modest-contrast inputs (3)
need not be a better *numerical bound* than the bound for a single
smoother. No optimality is claimed.

**R3 (periodic scheduling corollary).** Retiming the R2 hierarchy
with the repeat pattern \(1,2,2,2,1,2,2,2,\ldots\), without
changing any matrix, transfer, or smoother, gives
\[
  W_0\le13000\,\operatorname{nnz}(A_0),\qquad
  (8 n^7)^{-1} A_0^{-1}\preceq Z\preceq A_0^{-1}.
\]
This improves the dimension exponent at the price of a much larger
linear-work constant. It is not a prescription to exceed the
program's hard work budget.

## 2. The transfer and its certificate

Write the following in F,C block order for notation only:
\[
A=\begin{pmatrix}F&G\\G^T&C\end{pmatrix},\quad
H=-F^{-1}G,\quad
S=C-G^TF^{-1}G,\quad
P=\binom{T}{I}.
\]
We only use \(H,S\) in this section as analysis objects. In the program
\(T\) is usually sparse and not \(H\). Let
\(\Delta=T-H\) and \(R=(AP)_F\). By multiplying the blocks,
\[
 A_c=P^TAP=S+\Delta^TF\Delta,\qquad
 R=F\Delta,\qquad
 S=A_c-R^TF^{-1}R.
\]
The map \(y\mapsto P y\) is injective because of the identity block, so
the exact Galerkin product is SPD. \(S\) is also SPD: \(y^TSy\) is
\(\min_z (z,y)^TA(z,y)\), attained at \(z=Hy\). Define \(\tau\) by any
upper bound on the expression below:
\[
\tau\ \ge\
1+\max_{y\ne0}\frac{\|\Delta y\|_F^2}{\|y\|_S^2}
=\lambda_{\max}(A_c,S).
\tag{4}
\]
Here \(\|x\|_K^2=x^TKx\), and the notation \(\lambda_{\max}(A_c,S)\)
means a generalized eigenvalue. Dense solves/eigenvalues could determine
(4) for a small diagnostic example, but are **not** needed for the
complexity claim. The identity also permits a support-restricted
construction or bound using \(R\). No Schur complement is substituted
for \(A_c\).

For the F block of the SOR sweep put \(D_F=\mathrm{diag}(F)\),
\(M_F=D_F/\omega+L_F\), \(J_F=I-M_F^{-1}F\), and
\[
\theta=\max_{i\in F}\frac{\sum_{j\in F,\ j\ne i}|a_{ij}|}{a_{ii}},
\qquad
\sigma=\frac{(2/\omega-1)\lambda_*}{(1/\omega+\theta)^2},
\quad
0<\lambda_*\le\lambda_{\min}(D_F^{-1/2}F D_F^{-1/2}).
\tag{5}
\]
If \(\theta<1\), one can take \(\lambda_*=1-\theta\). Indeed, the
symmetric absolute scaled off-diagonal matrix has spectral radius at
most \(\theta\): it is similar to the entrywise absolute off-diagonal
matrix divided by \(D_F\) by rows. Its Euclidean norm equals its spectral
radius. The scaled strict lower part has norm at most \(\theta\) by
entrywise domination (apply the absolute matrix to the componentwise
absolute vector). Thus the least quadratic Rayleigh quotient of the
scaled \(F\) is at least \(1-\theta\) and the norm of
\(D_F^{-1/2}M_FD_F^{-1/2}\) is at most \(1/\omega+\theta\). Expanding the
forward error gives
\[
 \|z\|_F^2-\|J_F z\|_F^2
 = (Fz)^TM_F^{-T}(2/\omega-1)D_FM_F^{-1}Fz
 \ \ge\ \sigma\|z\|_F^2.
 \tag{6}
\]
For a general SPD block, \(\lambda_*\) can alternatively be bounded from
any certified estimate of its least eigenvalue or inverse norm. The
formula does not assume a diagonally dominant Galerkin product in that
case. The full SOR smoother is legal, since
\(M+M^T-A=(2/\omega-1)\operatorname{diag}(A)\succ0\).

### Star retention certificates

For an SWCDDM matrix denote by \(w_{ij}=-a_{ij}\) the off-diagonal
edge weights and by \(g_i=\sum_j a_{ij}\ge0\) the pins. Treat \(g_i\) as
the weight of an edge from \(i\) to an implicit ground vertex with value
zero. This vertex is not a matrix row and is not included in planarity.
For independent F, a row \(i\in F\) has harmonic distribution
\(h_{ij}=w_{ij}/a_{ii}\) on neighbors including ground. In that row keep
a nonempty subset \(K_i\) of the weighted neighbors, and assign
\[
 q_i=\sum_{j\in K_i}h_{ij},\qquad
 p_{ij}=\mathbf 1_{j\in K_i}h_{ij}/q_i.
\tag{7}
\]
Use the non-ground entries for \(T\). Importantly, a row assigned
entirely to ground is the **zero** row of \(P\), not a new coarse vertex.

For \(y\) on coarse coordinates (with \(y_{\rm ground}=0\)), let
\(\bar y=\sum_jh_{ij}y_j\). The energy left from eliminating \(i\) is
\(a_{ii}\sum_j h_{ij}(y_j-\bar y)^2\). Cauchy-Schwarz gives
\[
 a_{ii}\Big[\sum_j (p_{ij}-h_{ij})y_j\Big]^2
 \le (q_i^{-1}-1)\,
        a_{ii}\sum_jh_{ij}(y_j-\bar y)^2,
\]
because \(\sum_j(p_{ij}-h_{ij})=0\) and the squared weighted norm of
that signed row is \(\sum_j(p_{ij}-h_{ij})^2/h_{ij}=q_i^{-1}-1\).
Sum these independent star contributions to see that
\(\tau=\max(1,\max_i q_i^{-1})\) is valid. Both the old edges between
coarse vertices and their old pins only increase the Schur energy.
The same proof works for arbitrary row weights on the neighbor pattern,
with \(q_i^{-1}-1\) replaced by the weighted squared difference above.

This gives two distinct reasons to keep a given neighbor: it increases
the retained mass, and it can change Galerkin fill. For example between
two omitted neighbors the new local off-diagonal coefficient is *zero*
exactly: the rank-one defect cancels the negative star Schur entry.
If one is kept and one is omitted the new coefficient is negative.
If both are kept the coefficient is
\(a_{ii}h_{ij}h_{ik}\big[(1/q_i-1)^2-1\big]\).
Thus \(q_i\ge1/2\), or a singleton \(K_i\), preserves nonpositive
off-diagonals also on the graph including ground. No small entry is
dropped from the coarse matrix. For a fixed cardinality in a single row,
the largest weights maximize \(q_i\); there is no claim of globally
optimal cardinalities or sets for a fixed Galerkin work.

### Adjacent fine coordinates

The same row rule (7) can be used when F is not independent, taking
only neighbors in C or ground as candidates. Now the numbers
\(h_{ij}=w_{ij}/a_{ii}\) on those candidates need not add to one.
If every row either retains one candidate or retains mass
\(q_i\ge1/2\), the **exact Galerkin product is SWCDDM**, even with
F--F edges. To see this, temporarily add the ground row to both
levels with the ordinary full Laplacian, and give it an injection row.
The interpolation is then row-stochastic. For the off-diagonal
coarse entry \(j,k\), the terms from a single F row's diagonal and
its C couplings have the form
\[
  a_{ii}\,[p_{ij}p_{ik}-h_{ij}p_{ik}-p_{ij}h_{ik}].
\]
They are nonpositive: for two retained indices the scalar factor is
\(q_i^{-2}-2/q_i\); for exactly one retained it is nonpositive; and for
none it is zero. The remaining F--F products sum terms
\(-w_{iu}p_{ij}p_{uk}\), also nonpositive. The old C edges have
nonpositive off-diagonals. The full coarse row sums are zero by
constant reproduction. Its restriction away from ground is the
original grounded Galerkin product, since the ground row of every
ordinary prolongation column is zero. It has nonnegative row sums
and is SPD by injectivity; the energy criterion of Section 4 then
gives weak chaining. This invariant is structural, and does not
assert that every such product satisfies a fill bound.

If \(q_i\ge q>0\) for all F rows, we have \(\theta\le1-q\).
For any \(x=(x_F,y)\), Jensen's inequality and distinctness of the
chosen outgoing edges give
\[
  \sum_{i\in F}a_{ii}(x_i-(T y)_i)^2
  \le \sum_{i\in F}\frac{1}{q_i}\sum_{j\in K_i}w_{ij}(x_i-y_j)^2
  \le \frac{1}{q}\|x\|_A^2.
\]
This includes one-root rows as the singleton case, with a possible
ground anchor. Apply the inequality to the harmonic vector
\(x=(Hy,y)\) to get
\[
\begin{aligned}
\|\Delta y\|_F^2
 &\le (1+\theta)\sum_{i\in F} a_{ii}(x_i-(T y)_i)^2\\
 &\le \frac{1+\theta}{q}\,\|x\|_A^2
 \le (2/q-1)\|y\|_S^2.
\end{aligned}
\tag{8}
\]
The first inequality uses the scaled norm bound from (5). The second
charges each term, including a possible pin, to its edge in the
original energy. Hence \(\tau=2/q\) and, with \(\omega=1\),
\(\sigma=q/(2-q)^2\) are valid bounds for any such anchored F. This is
why internal F adjacency need not be deleted. The constants in (8)
do not compare the largest and smallest edges of the graph.

## 3. Proof for the actual recursive cycle

For SPD \(A\) the energy inner product is \(\langle u,v\rangle_A=u^TAv\).
Let \(E_c=I-B_c A_c\). Induct from the exact bottom solve: if
\(b_c A_c^{-1}\preceq B_c\preceq A_c^{-1}\), then \(E_c\) is self-adjoint
in the coarse energy with spectrum in \([0,1-b_c]\).
Consequently
\(\widehat B_c=(I-E_c^{\gamma})A_c^{-1}\) is symmetric and lies between
\(\eta A_c^{-1}\) and \(A_c^{-1}\); this follows by applying the scalar
power to a real symmetric diagonalization after conjugating by
\(A_c^{1/2}\).

With \(V=I-M^{-1}A\), one cycle has error
\[
 E=(V^\nu)^{*_{A}}(I-P\widehat B_cP^TA)V^\nu.
\]
Here the energy adjoint is the prescribed post-smoothing matrix:
\(A(I-M^{-T}A)=(I-M^{-1}A)^TA\). The middle factor lies between
\(0\) and \(I\) in the energy order, since
\(P A_c^{-1}P^T A\) is the energy orthogonal projection onto
\(\operatorname{range}(P)\). The full SOR sweep and each coordinate
update are energy contractions, by the loss identity (6) or by the
one-coordinate identity. In particular \(E\) is energy self-adjoint
and nonnegative, and the upper bound in (2) follows.

For the lower bound, consider the error \(w\) just before the F part of
the *last* pre-sweep. All previous operations, including the C part of
that sweep, were contractions. Put \(Qz=(z,0)\) and
\(w=(Hy,y)+Qz\) for some \(y,z\). This splitting is orthogonal in the
\(A\)-energy, so \(\|w\|_A^2=\|y\|_S^2+\|z\|_F^2\).
The F part of the sweep changes \(z\) to \(z'=J_Fz\) and leaves \(y\)
unchanged. Its loss is at least \(\sigma\|z\|_F^2\). At that point the
coarse residual of the error is
\[
 P^T A[(Hy,y)+Qz']= S y+\Delta^TFz'=S d,\qquad
 d = y+S^{-1}\Delta^TFz'.
\]
By the exact cycle energy identity, the quadratic form
\((Ax)^TZ(Ax)\) is the total pre-smoothing energy loss plus the
coarse residual's quadratic form in \(\widehat B_c\). The latter is
at least \(\eta\|d\|_S^2/\tau\) because
\(\widehat B_c\succeq\eta A_c^{-1}\) and \(A_c\preceq\tau S\).
By (4), the linear map \(S^{-1}\Delta^T F\) has norm at most
\(\sqrt{\tau-1}\) from the F to the Schur metric (it is the adjoint of
\(\Delta\) in those metrics). Therefore
\[
\begin{aligned}
\|w\|_A
 &\le \|d\|_S + \sqrt{1+(\tau-1)(1-\sigma)}\,\|z\|_F,\\
\|w\|_A^2
 &\le (\tau/\eta+U)
       \left[\eta\|d\|_S^2/\tau+\sigma\|z\|_F^2\right].
\end{aligned}
\]
The first line is the triangle inequality on the orthogonal direct
sum of the F and Schur spaces, using
\(\|z'\|_F^2\le(1-\sigma)\|z\|_F^2\). The second is scalar
Cauchy-Schwarz. It follows that the pre-smoothing loss in the final F
sweep plus the coarse contribution is at least \(b\|w\|_A^2\).
Earlier pre-smoothing loss is \(\|x\|_A^2-\|w\|_A^2\);
as \(b\le1\) the sum is at least \(b\|x\|_A^2\).
For independent F with \(\omega=1\) we have \(z'=0\), so take the
minimum of the two component gains, namely \(\eta/\tau\).
For \(\Delta=0\), \(d=y\) exactly regardless of \(z'\), giving
\(\min(\sigma,\eta)\). All \(b\)'s are positive, so this proves SPD as
well as the claimed bound. The derivation uses inexact recursive coarse
operators at every nonterminal level, not a succession of exact
two-grid solves.

There is a useful work tradeoff even without an a priori uniform
estimate of the local defect. In a V-cycle the default update
in *inverse gain* is \(K_\ell=\tau_\ell K_{\ell+1}+U_\ell\), not
\((\tau_\ell+U_\ell)K_{\ell+1}\), with \(K_L=1\). For doubled
recursion,
\[
 K_\ell \ \le\ \tau_\ell\,(K_{\ell+1}/2+1)+U_\ell ,
\]
since \(1/(1-(1-b)^2)\le1+1/(2b)\) on \(0<b\le1\).
This explains why a repeat can be effective against coarse
inaccuracy and ineffective against large local defect or weak
relaxation. When exact harmonic transitions are possible the exact
formula avoids paying an accumulated interpolation penalty at those
levels. These bounds are upper bounds on inverse gain, not lower
bounds on the actual condition number.

### A sharper inverse-gain update for retained mass

Suppose one has any bound \(\zeta\) with
\[
 \sum_{i\in F}a_{ii}(x_i-(T x_C)_i)^2 \le \zeta\|x\|_A^2
 \quad\text{for all }x .
\]
For (7) the displayed Jensen estimate supplies \(\zeta=1/q\).
One may use (1) with the smaller of its \(U\) and the quantity
\[
 U'=1+\frac{\zeta\,(|1/\omega-1|+\theta)^2}{2/\omega-1}. \tag{9}
\]
To prove this, let \(w\) now denote the error **after** all pre-sweeps.
Let \(\delta\) be the change subtracted from its F coordinates during
the last F sweep. The corresponding full energy loss is
\(D=(2/\omega-1)\|\delta\|_{D_F}^2\).
Its residual restricted to F is
\[
 (Aw)_F=(M_F-F)\delta
       =((1/\omega-1)D_F-L_F^T)\delta .
\]
For \(y=w_C\) and \(r=P^TA w\),
\(\|w\|_A^2=r^Ty+(Aw)_F^T(w_F-Ty)\).
The second term is bounded above by
\(\sqrt{(U'-1)D}\|w\|_A\) by the diagonal-scaled norm
bound in (5). The first is at most
\(\|r\|_{A_c^{-1}}\sqrt{\tau}\|w\|_A\) because
\(\|y\|_{A_c}^2\le\tau\|y\|_S^2\le\tau\|w\|_A^2\).
For \(w\ne0\), divide by \(\|w\|_A\) and square using weighted
Cauchy-Schwarz:
\[
 \|w\|_A^2\le (\tau/\eta+U'-1)\big(\eta\|r\|_{A_c^{-1}}^2+D\big).
\]
The inequality also holds at \(w=0\). The full quadratic gain is
\(D_{\rm all}+r^T\widehat B_c r\), with
\(D_{\rm all}=\|x\|_A^2-\|w\|_A^2\ge D\) and
\(r^T\widehat B_c r\ge\eta\|r\|_{A_c^{-1}}^2\). Adding
\(D_{\rm all}\) to the inequality for \(\|w\|_A^2\) proves (9).
In particular this bound does not cost a factor \(1/\sigma\).

## 4. Unconditional graph-minor construction

For \(n_\ell>k_0\), the following is a concrete selection rule for (8).
Use \(k_0=1\) for (3); any \(k_0\le24\) still obeys its estimates.
The edges in this procedure are the entries of the current **exact**
Galerkin product. The count of neighbors does not include ground.

```text
HeaviestRoot(A):
    B = {i : number of graph neighbors of i <= 31}
    for i in B:
        r[i] = endpoint of the heaviest available edge from i
               (including a positive pin to ground)
        break weight ties by a fixed total order of undirected edges
    make a graph on B with undirected edges {i,r[i]} when r[i] is in B
    in each connected component choose the larger bipartition class
        (lexicographic tie break); their union is F
    if F contains every vertex, move the least index from F to C
    C = the complement of F; enumerate it in index order
    P has an identity row for C, a unit entry at r[i] for F,
        or a zero row at i if r[i] is ground
    order = C in order, followed by F in order
    return P and forward SOR of this order, omega=1

RootCycle(A, k0):
    if size(A) <= k0: return the exact bottom solve
    P, M = HeaviestRoot(A)
    child = RootCycle(transpose(P) * A * P, k0)
    return (P, M, nu=1, gamma=1, child)
```

Every row has an edge or a positive pin. To show the dependency graph
on \(B\) is a forest, orient each available edge as specified by the
chooser (a mutual pair is just one undirected edge). On any undirected
cycle of length \(\ge3\), each vertex has outdegree at most one and
there are as many edges as vertices. Hence each edge has exactly one
orientation and the cycle is a directed cycle. At each vertex the
outgoing edge strictly beats the incoming edge in the total order by
(weight, tie-breaking index), contradicting the cycle. So the
bipartition exists. Every selected F vertex's anchor is in C or is
ground. When all vertices are in F they all choose ground; moving
one to C in this case is harmless.

For completeness, the SWCDDM energy at any level is
\[
x^TAx=\sum_{\{i,j\}}w_{ij}(x_i-x_j)^2+\sum_i g_i x_i^2.
\]
It is positive for every nonzero \(x\): if it were zero, the entries
would be constant along nonzero edges and vanish at positive pins, and
the weak chain condition then forces \(x=0\). Conversely an SPD
matrix with that energy has a positive pin in every component, by
testing the component indicator. Pullback by the root map identifies
vertices along chosen edges into stars, erases edges internal to a
star, replaces an edge to an erased (grounded) vertex by a pin, and
sums parallel weights. The root map is injective as a prolongation and
this new operator is **equal** to \(P^TAP\) by the energy formula.
Thus it is SPD and SWCDDM by the converse, and its off-diagonal graph
is a minor of the prior graph (the removed vertices are deleted).
All coarse graph density bounds follow by transitivity of graph minor
operations. For planar input, planarity is preserved by deletions and
contractions in a planar embedding, and Euler's formula gives
at most \(3t-6\) edges on a connected simple planar graph of \(t\ge3\):
each face has degree at least three, and \(t-e+f=2\).
Smaller and disconnected components obey the weaker bound \(3t\).
The algorithm never computes the embedding.

By the density bound the average degree is at most six. At most
\(6n_\ell/32\) vertices are outside \(B\); at least half of \(B\) can
be eliminated. In the exceptional all-F case with \(n_\ell\ge2\),
\(n_\ell-1\) can still be eliminated. Thus
\[
n_{\ell+1}\le (19/32)n_\ell,\qquad
\operatorname{nnz}(A_\ell)\le7n_\ell,\quad
\operatorname{nnz}(P_\ell)\le n_\ell.
\]
In particular this algorithm has arbitrarily many levels as the input
size grows: a step need not be viewed as carrying out a large direct
solve. The largest of at most 32 edge/ground weights is at least
\(a_{ii}/32\), so (8) and (5) give
\(\tau_\ell\le64,\ \sigma_\ell\ge32/3969\).
Better, (9) gives \(U'_\ell\le 1+32(31/32)^2<32\).
One call with the required application accounting has local cost
\(3\operatorname{nnz}(A_\ell)+2\operatorname{nnz}(P_\ell)\le23n_\ell\).
With \(W_L=n_L^2\), backward induction gives \(W_\ell\le57n_\ell\)
since \(23+57\cdot19/32\le57\) and \(n_L\le24\).
The exact count, including in the search below, is
\[
W_\ell=(2\nu_\ell+1)\operatorname{nnz}(A_\ell)
                 +2\operatorname{nnz}(P_\ell)+\gamma_\ell W_{\ell+1}.
\]
The F residual estimate, not extra F solves, pays for adjacent
F vertices. Equations (1) and (9) give
\(K_0\le(1+32/63)64^L<2\cdot64^L\) by summing the geometric
recurrence starting at \(K_L=1\).
Finally \(1\le n_L\le (19/32)^L n\) and \(64(19/32)^8<1\), so
\(64^L\le n^8\). This proves (3).

Each level uses an edge scan for degrees, weights and pins, a scan and
two-color traversal of at most \(n_\ell\) dependency edges, and an
edge scan followed by sorting and summing the relabeled edge list for
the exact Galerkin matrix. There are \(O(n_\ell)\) entries per level.
The total bound follows by the same geometric sum as for application.
For the polynomially quantized problem, all these sums and comparisons
can be done on integer multiples of the original \(n^{-c}\) with
\(O((c+1)\log(n+1))\)-bit integers; no scale assumption is imposed on
the rounded rows since they have coefficients 0 and 1. The bottom
block has constant size and is the only exact inverse needed in
application or in this unconditional setup.

### Periodic repeats (R3)

Let \(\alpha=19/32\), and index the four phases by \(p=0,1,2,3\)
modulo four, with \(\gamma_p=(1,2,2,2)_p\).
For \(C=(13000,21853,18383,15461)\) the four inequalities
\(23+\gamma_p\alpha C_{p+1}\le C_p\) hold by substitution.
Since an active level costs at most \(23 n_\ell\) exclusive of
its child, backward induction bounds its total work by \(C_p n_\ell\).
The scalar bottom solve has work one. The setup of this schedule
adds only a depth counter to the setup in R2.

For the condition bound, the reciprocal coarse gain satisfies
\(1/\eta\le K_{\ell+1}/\gamma_p+1\) for both allowed repeat counts.
Hence (1) and (9) give the valid inverse-gain update
\[
 K_\ell \le (64/\gamma_p)K_{\ell+1}+96.
\]
Use \(B_p(t)=a_p t^7-13/4\) as induction majorants, with
\(a=(8,19/4,57/10,34/5)\). They are at least one for integer
\(t\ge1\). The four inequalities
\((64/\gamma_p)\alpha^7 a_{p+1}\le a_p\) and
\(96\le(64/\gamma_p-1)13/4\) give
\((64/\gamma_p)B_{p+1}(n_{\ell+1})+96\le B_p(n_\ell)\).
Using the same symmetry and lower-gain induction as before gives
\(K_0\le B_0(n)<8n^7\). Both bounds depend on the exact repeat count
at all levels, not on an amortized estimate that omits repeats.

## 5. A hard work limit

This section describes how the constructor trades the residual bound
against fill. It distinguishes the proved root construction above from
the tuning used on finite instances.

**Composed root transfers.** For the narrow work budgets, one can
generate several complete heaviest-root sequences and use a product of
consecutive transfers as a single prolongation. Every such product is
again a root map with an injection on the surviving coordinates. It
defines a new, exact Galerkin level on the input of the block, not an
approximate matrix from the omitted levels. The C-first analysis
continues to apply. To see how the local certificate changes, trace
each assignment \(i\mapsto r_i\) in the product along a path
\(\pi_i\) in the graph before the block, with ground included. Such a
path exists because each previous contraction has connected fibers;
if a fiber was assigned to ground, an edge from it to ground existed.
For single-root assignment,
\[
 \zeta=\max_e\;\sum_{i:e\in\pi_i} a_{ii}
                  \left(\sum_{e'\in\pi_i}w_{e'}^{-1}\right)
\]
is valid for (9), by telescoping differences along each path and
applying weighted Cauchy-Schwarz. Simple paths suffice. The same
argument admits a convex combination of destinations with each path
charged proportionally to its interpolation weight. Unlike (8), the
path bound can be large when a path crosses a weak edge after a strong
edge was already contracted. Consequently (3) uses the **uncomposed**
sequence. Composing can reduce the number of active levels and work
but need not improve conditioning. For an \(n^{-c}\)-quantized input
at the start of such a block, the diameter bound alone gives
\(\zeta\le n^{2c+2}\) with paths of at most \(n\) edges, not a
contrast-independent bound.

For the experimental size range the root-only variant has a work
guarantee even when the input graph does not have sparse minors.
Use degree cap \(n\), so every vertex is eligible, six root passes
per active level, and unit smoothing and repeat counts. Each pass
leaves at most \(\lceil n_\ell/2\rceil\) vertices; the exceptional
all-F case leaves one. A composed transfer still has at most one
entry per row, and no off-diagonal nonzero can contribute to more
than one coarse off-diagonal nonzero. Thus the first child has
at most \(\lceil n/64\rceil\) vertices and at most \(m-n+n_1\)
nonzeros, with \(m=\operatorname{nnz}(A_0)\). If it is not terminal,
the second child is of size at most 24 for \(n\le6500\).
In that case
\[
 W_0\le3m+2n+3(m-n+n_1)+2n_1+24^2
      =6m-n+5n_1+576\le6m
\]
for \(n\ge2000\). If the first child is terminal, then
\(W_0\le3m+2n+24^2<6m\). This establishes budget feasibility in
exact arithmetic and explains why the root-only executable
includes a six-pass candidate. It does not extend the
contrast-independent spectral bound to that composed variant.

**Schedule selection.** Given a sequence of constructed matrices and
transfers, the following finite search is one exact way to maximize
the R1 bound under a cap \(B\) on the work. For each possible local
SSOR configuration, use (4)--(6) and optionally (9); if a candidate
has no inexpensive certificate one can get a numerical estimate for
ranking instead, as below. Start with the singleton frontier
\((n_L^2,1)\). At a step, for each retained child pair \((w,b_c)\)
and each allowed local smoother and \(\gamma\), generate
\[
 \big((2\nu+1)\operatorname{nnz}(A)+2\operatorname{nnz}(P)+\gamma w,\ 
      \mathrm{Gain}(b_c,\tau,\sigma,\zeta,\gamma)\big),
\]
where `Gain` is (1), (9), or the independent-F/exact branch. Remove
plans of work \(>B\), and pairs dominated by a pair of lower or equal
work and higher or equal gain. For each integer work retain one
best gain, and carry backpointers for the reconstruction. Pruning is
valid because the work is increasing in the child work and the
gain is increasing in \(b_c\) in each case; for (1) this follows
from the monotonicity of \(\eta/(\tau+\eta U)\). With at most \(J\)
local choices per level, this reference scheduler costs
\(O(LJB + LB\log(B+1))\) time and \(O(LB)\) storage if the frontiers
are maintained in order. It is not needed to attain the setup bound
in (3); that construction selects \(\nu=\gamma=1\) everywhere.
There is no claim of optimality outside the provided plan set or for
the true, rather than bounded, condition number.

**Executable builder.** Here is pseudocode for the tuned implementation.
The empirical search's small parameter lists are specified in
`base_configs`, `schedule`, and `smooth_alternatives` in `solve.py`.
An over-budget candidate is rejected, not evaluated using a substituted
coarse operator.

```text
Build(A0, nmax, B):
    build complete heaviest-root candidates, with different fold lengths
    retain those within B with one symmetric sweep per side
    for each listed C/F, interpolation-width and ordering configuration:
        A = A0; remaining = B
        while size(A) > nmax:
            if A is small and a spectral-tail transfer fits:
                take the tail and stop
            choose C by reserve, facility selection, strong-edge splitting,
                or strong-path anchors; F is the complement
            if the retained-mass rule applies, use (7)
            else find a finite-length absorption pattern and trim its width
                fit T on that pattern, with C rows fixed and a positive
                prototype reproduced
            compute Anew = transpose(P) * A * P
            if it fails the remaining fill test, retry with smaller width
                or fewer coarse anchors; reject infeasible complete candidates
            charge minimum work at this level; continue with Anew
        rank feasible schedules on the complete candidate by energy Ritz values
    on finalists optionally refit the top T using projected slow Ritz vectors
        and check the full rebuilt hierarchy and schedule again
    return the best tested feasible plan
```

The reserve test keeps the scaled absolute internal F row sum at most
its specified \(\theta\) while moving vertices from C to F. A facility
split proposes coarse anchors by accumulated strength along short
paths; the line split uses paths of selected strong edges. The
truncated walk for the general interpolation is a finite-power
approximation to harmonic absorption. Its output selects the
interpolation pattern; a projected least-squares refinement uses the
original matrix on that pattern and fixes prototype reproduction.
`mass_rows` is literally (7) with a cardinality limit and a retained
mass target: it falls back to keeping only one neighbor in a row if
the selected mass is below \(1/2\). `heaviest_roots` is the selection
in Section 4. `root_transfer` and `root_hierarchy` use its prolongation
in exact Galerkin products. The analysis of Sections 2--3 therefore
describes the underlying C/F reduction, not an unrelated solver.

The program's planner uses Ritz comparisons and a short local
schedule search. In addition to the local search,
`two_grid_frontier` uses the same work frontier with an inexpensive
surrogate for the gain. Let \(g_{\rm TG}\) be the least gain for
the selected pre/post pair with an exact coarse correction. If the
child has gain \(b_c\), the symmetric cycle's actual gain is at
least \(\eta g_{\rm TG}\), with
\(\eta=1-(1-b_c)^\gamma\): write the gain as the nonnegative
pre-smoothing loss plus the coarse term, and multiply the exact
coarse term by \(\eta\). The computed Ritz approximation of
\(g_{\rm TG}\) is only a planning estimate. The resulting schedule
is accepted only after comparing the full recursive cycle. Exact
coarse solves in this estimate, like the training solves, occur
only in setup.

A transfer's tentative symbolic fill can be charged before its
values are fitted. Starting with one destination per row,
`symbolic_budget` adds short-walk destinations in decreasing
importance per new coarse adjacency; it then recomputes the full
numerical Galerkin matrix. A suffix search can reuse the first
transfer while changing the coarsening below it. The conductance
gap option changes only the interpolation proposal graph, preserving
support within strongly connected high-conductance components when
such a gap is detected. None of these operations zeroes an entry
of an assembled Galerkin product.

In particular a signed fitted \(T\) is **not** claimed to obey the
retained-mass sign lemma, and some candidates use F-before-C or
polynomial smoothing. R1 applies directly to the C-before-F SSOR
candidates; the choices outside that scope are measured alternatives,
not instances of (3). A dense spectral tail is only allowed on a
small level; it does not invoke a large exact coarse solve. For
one SOR pre-sweep and \(r\) tail columns it uses the \(r\) slow left
singular vectors of the energy-conjugated forward error map. The
corresponding projection removes precisely those directions in the
tail's exact correction, leaving the square of the next singular
value as the error norm. The submitted smoothing sweeps can be
further tuned. The optional sparse factorization in `fit_slow_modes`
only projects training vectors **during setup**. It is never part
of the applied cycle. All proposed cycles, including the fallback
feasible grouping, are checked by the same work formula.

## 6. Comparison with the references

I use no external convergence theorem in the proofs. The comparison
below uses the following versions and scopes.

* Xu and Zikatanov, *Algebraic Multigrid Methods*, Acta Numerica 26
  (2017), pp. 591--721, [arXiv:1611.01917](https://arxiv.org/abs/1611.01917),
  Theorems 4.5 and 5.2--5.4. Theorem 4.5 is the subspace correction
  identity for the squared energy norm of the product of convergent
  local error operators; it characterizes the rate by an infimum over
  decompositions of a vector. The Theorem 5.2 exact two-level
  specialization assumes the coarse space contains the nullspace;
  for SPD this condition is empty. Its conclusion is
  \(\|E\|_A^2=1-1/K(V_c)\) with a best-approximation quotient in the
  symmetrized smoothing metric. These identities are compatible with
  our model, but do not themselves supply the input-graph size and
  defect invariants (8)--(9).
* Brannick, Chen, Kraus and Zikatanov, *Algebraic Multilevel
  Preconditioners for the Graph Laplacian Based on Matching in Graphs*,
  SIAM J. Numer. Anal. 51 (2013), [arXiv:1204.4072](https://arxiv.org/abs/1204.4072),
  Theorem 4.2 and §5. The former analyzes unweighted graph Laplacians
  and matching/unsmoothed interpolation at two levels; the multilevel
  \(O(n\log n)\) AMLI analysis for their structured grid model is
  not an unconditional weighted, arbitrary-topology result. I do
  not use their matching approximation or an AMLI polynomial.
* Amsel et al., *Open Problems in (Numerical) Linear Algebra*,
  [arXiv:2602.05394v3](https://arxiv.org/abs/2602.05394v3),
  Definitions 2.1--2.2 and Problem 2.3, specify the input class
  and question addressed here.

| Dimension | This construction vs. the two-level reference |
| :-- | :-- |
| Matrix class and model | R1 is an SPD, recursive matrix certificate with a genuinely inexact child cycle. R2 is unconditional for weighted SWCDDM with sparse minors, in particular planar, but not all SWCDDM. It has a constant-size bottom. XZ's exact two-level identity covers a broader SPD class at that level, and is sharper there. |
| Spectral bound and application | XZ supplies an exact, space-dependent two-level identity; the matching result has a uniform two-level guarantee in its unweighted setting. Here (9) separates multiplicative transfer inflation and additive smoother loss, and R2 supplies explicit contrast-free \(O(n^8)\) condition with \(W_0/m\le57\). This is neither a uniform planar convergence result nor a dominance claim over exact two-grid. |
| Setup and determinism | R2 constructs all the levels in deterministic \(O(m\log(n+1))\) arithmetic operations using only weights, indices and incidence. It does not take a smooth coarse space or a coarse algebraic hierarchy as an input. R1's general matrix certificate can be expensive to evaluate, and the tuned program uses reduced support and finite Ritz estimates instead. |

As a contrast check, take any connected planar graph of maximum
degree four on \(n\ge3\) vertices, give its edges weight
\(w=\lfloor n^{2c}/8\rfloor n^{-c}\), and pin one vertex with
weight \(n^{-c}\). The result is in the polynomially bounded class.
For diagonal relaxation, the constant vector has Rayleigh quotient
\(n^{-c}/(2|E|w+n^{-c})=O(n^{-2c-1})\) in the
diagonal-scaled operator. Its greatest eigenvalue is at least one
by the trace. This illustrates that contrast independence of (3)
is a separate property from the relatively weak dimension exponent;
it gives a better worst-case bound than diagonal scaling for this
example when \(c\ge4\). This is not a claim that (3) is sharp.

## 7. Experimental check and limits

These are measurements of the implementations, not deductions from
the loose worst-case constants in (3). For the second public snapshot
(`feedback/test-02/report.md`), 48/48 cases passed and the program score
was 69.1, interval [64.7, 71.5]. The measured family ratios of mean
log error to the strong reference were 1.25 (aniso), 0.982 (jump),
0.847 (spe10), 0.695 (stretched), 0.305 (hubs), and 0.784 (cutcell).
The first public snapshot scored 54.7. The symbolic fill version
(`feedback/test-04/report.md`) passed 48/48 with 71.2, interval
[67.3, 73.4]; its aniso and cutcell log-error ratios were 0.912 and
0.694. These are useful data for selecting sparse extensions with
the exact fill budget, but do not validate a uniform asymptotic
claim. Public test 5 scored 72.3, interval [69.1, 74.7], with 48/48
cases valid. Test 6 passed 48/48 with 73.7, interval [70.3, 76.1]
(`feedback/test-06/report.md`). Relative log errors for aniso,
cutcell, jump, spe10, stretched and hubs were respectively
0.907, 0.665, 0.894, 0.712, 0.537 and 0.290.
The final program snapshot, test 7, also passed 48/48 and scored
73.7, interval [70.0, 76.2] (`feedback/test-07/report.md`).
The optional finest-level sparse Dirichlet proposal and second
Ritz probe did not materially change the aggregate public result.

The following checks used the official `local_eval.py`. The main
column is an earlier 118-trial run with line candidates and
slow-mode fit; the root column uses `theory/algorithm/run.sh` with
the same exact budget and an SSOR schedule on a complete root hierarchy.
Numbers are \(\log_{10}\kappa\) with work ratios in parentheses.

| Sample ID | Main builder | Root-only |
| :-- | --: | --: |
| `sam-anis-s0-l00` | 0.160 (7.48) | 1.106 (7.49) |
| `sam-jump-s0-l00` | 0.189 (7.43) | 1.093 (7.47) |
| `sam-spe1-s0-l00` | 0.199 (7.45) | 1.071 (7.50) |
| `sam-stre-s2-s01` | 0.067 (13.97) | 0.870 (13.82) |
| `sam-swcd-s0-l00` | 0.261 (7.48) | 0.356 (7.50) |
| `sam-swcd-s2-s01` | 0.061 (13.92) | 0.267 (13.95) |
| `sam-cutc-s0-l00` | 0.173 (7.43) | 1.052 (7.50) |
| `sam-cutc-s2-s01` | 0.055 (13.62) | 0.961 (13.94) |

Both builders passed all 12 samples; mean log errors in those runs
were 0.1296 and 0.8626, respectively. The root experiment is an
ablation against richer harmonic supports, not against a different
work budget. It explains why the worst-case guarantee is not the
preferred representative for the finite-budget evaluation. Increasing
the allowed budget alone did not eliminate the root defect on cut
cells. A smoother or extra recursive call cannot replace a much
better coarse representation: in (1) a repeat increases \(\eta\),
whereas reducing transfer defect actually decreases \(\tau\).
Hubs behaved differently: contracting to one anchor often uses a
large fraction of the incident mass without creating a clique. That
is consistent with the retained-mass analysis, not a claim that hub
graphs meet the planar density hypothesis. None of these tests
establish a universal relation between observed errors and the
upper certificates.

For a separate check of R3, run `python3 theory/study.py INPUT`
after building the main program. It holds an uncomposed root
sequence to a scalar bottom and its unit SSOR sweeps fixed, and
estimates the condition with a 100-step energy Ritz calculation.
On `sam-cutc-s2-s01`, V versus periodic gave work ratios 5.903
versus 8.039 and log conditions 1.3226 versus 0.8165. On
`sam-cutc-s0-l00`, the comparison was 5.948 versus 8.208 and
1.2857 versus 0.8153; the periodic cycle was above the lean cap.
On `sam-swcd-s0-l00`, the same diagnostic increased work from
6.824 to 10.639 but barely changed the log condition, 0.3575
to 0.3557. This is consistent with the distinction between an
incomplete child solve and an interpolation defect. In all three
experiments the computed mass certificate was much more pessimistic
than the measured condition. The planner therefore tests the
complete cycle and may spend work on a different transfer or
smoother.

With the same uncomposed V-cycle transfers and no work change,
switching from C-first to F-first gave log condition numbers
1.2842 to 1.3231 on `sam-anis-s0-l00`,
1.2857 to 1.3195 on `sam-cutc-s0-l00`, and 0.3575 to 0.4213
on `sam-swcd-s0-l00`. These are the `F-first` comparisons in the
same script. The calculation supports testing C-first order; it
does not assert that this order dominates F-first in general.

As a diagnostic on a selected main-program hierarchy, a
read-only-build run on `sam-cutc-s0-l00` gave dimensions
\(2142,510,121,17\), work ratio 7.4880, and log condition 0.1755.
Its first two levels used C-before-F SSOR; the last was a spectral
tail. Forming \(S=A_c-R^TF^{-1}R\) only for this diagnostic gave
inflation factors 2.221 and 1.208 on the first two levels.
Using a numerical least eigenvalue for (5) and the measured child
gain, the basic (1) lower bound on the first-level gain was
about 0.0236, whereas direct diagonalization of the energy-scaled
cycle gave 0.668. These are floating-point diagnostics, not
certified interval bounds. They illustrate the looseness of a
local worst-case norm estimate even when applied to the actual
program transfer.

## 8. Formalization

`formal/Theory/Definitions.lean` defines SWCDDM with chained
reachability, the dependent Galerkin hierarchy, the ordered smoother,
the exact recursive matrix error, its preconditioner and work, and
the matrix spectral inequality. `Theory/Proofs.lean` proves the
unconditional R2 statement under the algebraic minor-density
property (`sparse_minor_root_cycle`), including the existence of
the root choices, preservation of that property, the local
residual estimate, recursive work and spectral bounds, and positive
definiteness of the actual cycle. For the finite-set cardinality
argument it takes the larger color class globally; the executable
takes the larger half in each component, which obeys the same
bound. The separate fact that planar graphs satisfy this
minor-density property is the graph argument in Section 4.
The same matrix model also proves the squared coarse error bound,
and proves the retimed construction R3 in
`periodic_sparse_minor_cycle`. The Lean 4.35 comparator accepted
all four result cards using only the permitted axiom dependencies.
