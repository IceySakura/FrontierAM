# Exact minimization by overlapping cardinality splits

## 1. Result and scope

Let \(V\) have \(n\ge 2\) elements, and let \(f:2^V\to\mathbb R\).
For distinct \(i,j\notin A\), write

\[
d_f(A;i,j)=f(A+i)+f(A+j)-f(A)-f(A+i+j).
\]

Fix an integer \(\kappa\ge 1\). The **uniform interaction** promise is
that there is an unknown \(d>0\) with
\(d\le d_f(A;i,j)\le\kappa d\) for every such triple. Only \(\kappa\)
is given, not \(d\) or a representation of \(f\).

**Theorem (cardinality split).** There is a deterministic adaptive value-oracle
algorithm returning an exact minimizer on this class, in strongly polynomial
arithmetic time for fixed \(\kappa\), for arbitrary real values and arbitrary
modular terms. More explicitly, let

\[
L=1+\lfloor\log_2 n\rfloor,\quad K=4\kappa^2,\quad C=5K+3,\quad
J=128CL,\quad B=2+\lceil\log_2 J\rceil,\quad T=K^2J^4.
\]

It uses at most
\[
4+12nL\,[B(4+2(T+4))+4]+256(2nL+1)
\tag{1}
\]
queries and \(O(n^2 L\,[B(T+1)+256])\) auxiliary real-RAM operations
with an absolute constant. In particular for fixed \(\kappa\) this is
\(O_\kappa(n\log^5(n+1)(1+\log\log(n+2)))\) queries. There is no bound
\(M\) on the values and no requested approximation tolerance \(\varepsilon\).
Neither scale, singleton cancellation, nor the gap to the next-best solution
affects (1). All randomness is absent; batch rounds can, in particular, be
bounded by (1).

The graph specialization consists of weighted complete/background-coupled
cuts with a bounded ratio of largest to smallest edge weight, plus an
arbitrary modular term and an additive constant. The equality
\(d_f(A;i,j)=2w_{ij}\), independent of the context \(A\), shows exactly how to
apply the theorem. In particular, for multiscale dense graph cuts with a
positive background on every pair, if the background lies between \(c b\)
and \(C_b b\) and bridge/block contributions per pair are at most \(C_s b\)
for fixed positive constants, use
\(\kappa=\lceil(C_b+C_s)/c\rceil\). The advertised spread of block scales
need not be the spread of the full edge weights. A positive uniform
background and a bounded *full* spread are the coverage criterion for
`graph_cut`; just edge density or a bound on nonzero weights would not
suffice if some pairs had zero coupling. The theorem is not probabilistic
over weights or over a hidden permutation. The promise also permits
context-dependent second differences and is not limited to graph-cut
representable objectives. For example, for \(\kappa>1\) one can add
a positive coverage term \(w\,\mathbf{1}[X\cap E\ne\varnothing]\)
on a three-element set \(E\) to a uniform complete cut of drop \(d\),
with \(0<w\le(\kappa-1)d\). The drop of this term for a pair in \(E\)
changes when the third element enters the context, so the result is not
a quadratic cut plus a modular term.

For any fixed \(\kappa>1\), the class cannot be read out by a near-linear
number of queries. (This readout claim is not for the degenerate
\(\kappa=1\) parameter.)
For example, let each of the \(\binom n2\) complete-graph weights range
independently in a small open interval about \(3/2\) whose endpoint ratio
is below \(\kappa\), and fix the modular
coefficients. Every reply gives one linear measurement of the weight
vector, and the full set function determines the vector by the pair
differences. In a deterministic execution at the center point, fewer than
\(\binom n2\) queries leave a nonzero null direction. An arbitrarily small
perturbation in that direction is still in the box and has the same
adaptive execution but a different function. For randomized recovery,
take the uniform density on this box: for every fixed random seed and
fixed sequence of fewer than \(\binom n2\) subsets, Fubini in coordinates
parallel and perpendicular to the measurement kernel gives probability
zero of exact identification (assuming measurable algorithms). Union
over the finitely many possible subset sequences and integrate over seeds.
This obstruction even applies on an open part of the critically balanced
class with no singleton eliminations: for even \(n\ge4\), at the center
take coefficients \(-n\) on the first half and \(n\) on the second. For a
given size, the best cut takes as many first-half elements as possible.
On either half of the size domain the resulting objective is strictly
concave in the size, and the first-half cut has value \(-n^2/8\), below
both endpoints. It is the unique minimizer; the singleton, endpoint
marginal, and uniqueness inequalities persist in a small open box.
This is a **readout** lower bound, not an SFM lower bound.

## 2. Basic notation and inequalities

At the root query \(f(\varnothing),f(V),f(\{i_0\}),f(V-i_0)\) for a
fixed index \(i_0\). The quantity

\[
s=\frac{f(\{i_0\})-f(\varnothing)-f(V)+f(V-i_0)}{n-1}
\]

is the average of \(n-1\) elementary drops along any chain from
\(\varnothing\) to \(V-i_0\). Thus \(d\le s\le \kappa d\).
Set \(a=s/(4\kappa)>0\) and \(H=\kappa s=Ka\). Every drop lies in
\([4a,H]\). Restricting to an interval \([I,I\cup R]\), with free
set \(R\) disjoint from \(I\), preserves these bounds for the function
\(F(X)=f(I\cup X)\) on \(X\subseteq R\). Use the unchanged \(a,H\)
throughout. Below write \(m=|R|\); within this interval the ground set is \(R\).

For \(t\in[0,m]\), define the penalized function
\(h_t(X)=F(X)+a(|X|-t)^2\). It has elementary drops in \([2a,H]\),
since the penalty subtracts \(2a\) from every drop. Two consequences
for \(h_t\) will be used:

1. A marginal \(\Delta_i h_t(A)=h_t(A+i)-h_t(A)\), for \(i\notin A\),
   decreases by an amount in \([2a|D\setminus A|,H|D\setminus A|]\) on
   enlarging the context from \(A\) to \(D\) not containing \(i\).
   This is a telescoping sum of elementary drops.
2. For all \(P,S\), the uncrossing slack
   \(h_t(P)+h_t(S)-h_t(P\cup S)-h_t(P\cap S)\) is at least
   \(2a\,|S\setminus P|\,|P\setminus S|\). To see this, add
   \(S\setminus P\) in the same order to \(P\cap S\) and to \(P\);
   each term in the difference of the two sums is at least
   \(2a|P\setminus S|\).

Also, the marginal of \(h_t-h_k\) at any insertion is \(2a(k-t)\).
If \(S\) minimizes \(F\) and \(k=|S|\), it minimizes \(h_k\), since
its own penalty is zero and every penalty is nonnegative.

## 3. A reliable approximate split

Fix \(r>0\) and let \(P\) be any subset with
\(h_t(P)\le \min_X h_t(X)+a r^2\). Query its single toggles and let

\[
\begin{split}
\theta&=(5H+2a)r,\\
U(P,t)&=P\ \cup\ \{i\in R\setminus P: h_t(P+i)-h_t(P)\le\theta\},\\
D(P,t)&=P\ \setminus\ \{i\in P: h_t(P-i)-h_t(P)\le\theta\}.
\end{split}
\]

Then:

* Any exact minimizer \(S\) of \(F\) with \(|S|\le t+r\) is a subset of
  \(U(P,t)\).
* Any exact minimizer \(S\) of \(F\) with \(|S|\ge t-r\) contains
  \(D(P,t)\).
* Both \(|U(P,t)\setminus P|\) and \(|P\setminus D(P,t)|\) are
  at most \(Cr+1\), where \(C=5H/a+3\).

**Proof of the first two assertions.** Put \(p=|P|\), \(k=|S|\),
\(x=|S\setminus P|\) and \(y=|P\setminus S|\).
From \(h_t(P)\le h_t(S)+a r^2\) and \(F(P)\ge F(S)\),

\[
(p-t)^2\le (k-t)^2+r^2.                                      \tag{2}
\]

Combining uncrossing for \(h_t\) with the exact optimality of \(S\)
for \(h_k\) gives

\[
ar^2\ge 2ax(y+t-k),\qquad ar^2\ge 2ay(x+k-t).                \tag{3}
\]

For the first inequality, expand
\(h_t(P)+h_k(S)-h_t(P\cup S)-h_k(P\cap S)\).
The first portion is the \(h_t\) uncrossing slack, and the rest
is \(2a(t-k)x\). Its upper bound is \(ar^2\) by the two
optimality inequalities. The second uses instead
\(h_t(P\cap S)+h_k(P\cup S)\), and the remaining shift is \(2a(k-t)y\).

If \(k\le t+r\), then \(p\ge k-3r\). For \(k\le t\) this
is immediate if \(p\ge k\); otherwise \((t-p)^2\ge (t-k)^2+(k-p)^2\)
implies \(k-p\le r\) by (2). For \(t<k\le t+r\), (2) implies
\(|p-t|\le 2r\). Hence \(y=p-k+x\ge x-3r\), and \(y+t-k\ge x-4r\).
The first inequality of (3) rules out \(x>5r\).
Now suppose \(i\in S\setminus P\). Since \(P\subseteq P\cup(S-i)\)
and \(S-i\subseteq P\cup(S-i)\), the upper bound on marginal drops
and their nonnegativity give

\[
\Delta_i h_t(P)\le \Delta_i h_t(S-i)+ H|(S-i)\setminus P|
\le \Delta_i h_k(S-i)+2a(k-t)+5Hr\le \theta.
\]

This proves the subset assertion. For the superset assertion,
apply the entire preceding argument to \(X\mapsto F(R\setminus X)\),
with \(P,S,t,k\) replaced by their complements or by \(m-t,m-k\).
Complementation preserves the elementary bounds and the penalized
values. The added singleton's cost in that problem is the removed
singleton's cost in the present one.

**Proof of the width assertions.** Let \(W\) be the added elements of
\(U(P,t)\), of size \(w\). Adding them in any order, the \(j\)-th
marginal (starting at \(j=0\)) is at most \(\theta-2aj\).
Approximate optimality at \(P\) therefore implies

\[
-a r^2\le h_t(P\cup W)-h_t(P)\le \theta w-aw(w-1).
\tag{4}
\]

If \(w>1+\theta/a+r=1+Cr\), then
\(w(w-1-\theta/a)>wr>r^2\), a contradiction. The removal width
is the same result after complementation. This proof does not
assume \(P\) is a local minimum, or any quantitative separation
between the exact optima.

## 4. How to obtain \(P\) with few queries

This is a deterministic approximate routine for \(h=h_t\) with error
\(\delta=ar^2\). For each free coordinate use oracle queries to compute
the upper margin \(u_i=h(\{i\})-h(\varnothing)\) and the lower margin
\(\ell_i=h(R)-h(R-i)\). Constrain \(x_i=1\) if \(u_i\le0\);
otherwise constrain \(x_i=0\) if \(\ell_i\ge0\). By diminishing
marginals any set can be moved into this face by one toggle at a time
without increasing \(h\), so this face contains an optimum. For every
unconstrained coordinate, \(\ell_i<0<u_i\) and both magnitudes are
at most \(H(m-1)\). Use any initial vector in the face; for concreteness
use \(x_i=-\ell_i/(u_i-\ell_i)\) on the free coordinates.

Let \(\widehat h\) denote the Lovász extension including the \(h(\varnothing)\)
constant. At each \(x\), sort the indices by nonincreasing \(x_i\)
(ties by index), query all prefixes \(P_j\), and set
\(g_i=h(P_j)-h(P_{j-1})\) at the position of \(i\). Here are the two
elementary facts about this routine. For any \(Q\subseteq R\), adding
the elements of \(Q\) in this same order yields
\(g(Q)\le h(Q)-h(\varnothing)\) by diminishing returns. The inequalities
are equalities on the queried prefixes. Multiplying these inequalities by
the nonnegative successive differences of the sorted coordinates of any
\(z\in[0,1]^m\), we obtain \(h(\varnothing)+g\cdot z\le\widehat h(z)\),
with equality at \(x\). Thus \(g\) is a subgradient at \(x\). Also
\(\widehat h(x)\) is a convex combination of the queried prefix values
(including the empty and full sets). So the best prefix value is
at most \(\widehat h(x)\). These arguments include ties and do not
require differentiability.

Use the constant step \(\eta=\delta/(H^2 m^3)\), following it by
coordinatewise projection onto the face. The sum of squared free
gradient coordinates is at most \(H^2m^3\), from the upper and lower
margins. For an optimal indicator \(z\) in the face, each projection
can only decrease distance to \(z\), so

\[
\|x_{\rm new}-z\|^2\le
\|x-z\|^2-2\eta(\widehat h(x)-h(z))+\eta^2H^2m^3.
\]

Sum this inequality for
\(T=\lceil H^2m^4/\delta^2\rceil\) steps, using
\(\|x_0-z\|^2\le m\). The smallest gap is at most
\(m/(2\eta T)+\eta H^2m^3/2\le\delta\).
Return the best \(h\)-valued prefix seen. One optional early stop:
sum \(h(\varnothing)\), the fixed-one entries of \(g\), and
\(\min(0,g_i)\) for the free entries to get a valid lower bound on
the face optimum. If the best prefix is at most that bound plus
\(\delta\), it can be returned immediately. This uses no extra queries.
The implementation optionally uses four warm chain calls before the
\(T\) fixed-step iterations. After the first chain it reverses the two
pieces inside and outside the best prefix separately, preserving fixed
coordinates. It next ranks by the average of the first two vectors.
Subsequent warm rankings use a convex combination with the new vector
that minimizes squared norm on the free coordinates along the segment.
Rankings are mapped to points of the face. It also keeps a convex
combination that maximizes the affine lower-bound certificate along the
segment from the previous combination to the new vector. The lower
bound along a segment is piecewise linear concave, with breakpoints
where a free coordinate changes sign; sorting and scanning those
breakpoints gives the line optimum in \(O(m\log(m+1))\) arithmetic
operations. A convex combination remains a lower bound by the same
greedy inequalities. The proof uses only that the warm phase leaves the
point in the face, so \(\|x_0-z\|^2\le m\) at the start of the proved
fixed-step phase.

## 5. Full algorithm and cost

All queries inside `Solve(I,R)` evaluate \(f(I\cup X)\) for the local
subset \(X\subseteq R\). The call returns a witnessed minimizing set and
its value. Retain the best original objective value seen at any query.
Deduplication and batching are optional. Smaller masks break ties.

```text
Approx(t):
    compute the F-derived endpoint margins of h_t by the 2m+2 endpoint queries
    constrain the coordinates and initialize x as in Section 4
    for up to 4 warm steps and T fixed-step iterations:
        query consecutively sorted prefixes of x, including empty and full
        compute their h_t values and update best prefix P seen
        compute g by prefix differences
        optionally stop if the lower-bound certificate in Section 4 passes
        update by the warm ranking or the fixed projected step of Section 4
    return P

Solve(I,R):
    m := |R|
    if m <= 8, query all subsets of R with I adjoined and return the best
    r := m/J; delta := a*r*r; eta := delta/(H*H*m^3)
    P := Approx(0)
    if |P| >= m/3:
        compute D(P,0) by querying removals
        return Solve(I union D, R minus D)
    Q := Approx(m)
    if |Q| <= 2m/3:
        compute U(Q,m) by querying insertions
        return Solve(I,U)
    (lo,hi) := (0,m); (P_lo,P_hi) := (P,Q)
    while hi - lo > r:
        t := (lo+hi)/2; W := Approx(t)
        if m/3 <= |W| <= 2m/3:
            (lo,hi) := (t,t); (P_lo,P_hi) := (W,W); break
        if |W| < m/3: (lo,P_lo) := (t,W)
        else:          (hi,P_hi) := (t,W)
    query insertions at P_lo and removals at P_hi
    U := U(P_lo,lo); D := D(P_hi,hi)
    return the better of Solve(I,U), Solve(I union D,R minus D)

Calibrate a,H at the root using the four specified queries.
Return the witnessed minimum from Solve(empty,V).
```

When there is one child, Section 3 covers all sizes, because the center
is at an endpoint. In the two-child case, if \(k\le \mathrm{hi}\) then
\(k\le\mathrm{lo}+r\), and if \(k>\mathrm{hi}\) then \(k\ge\mathrm{hi}-r\).
Thus every minimum is retained by at least one child. The returned
value is the true minimum by induction on the free dimension.

To check termination and the bound, the maximum child size is
\(2m/3+Cr+1\le (4/5)m\) for \(m\ge9\). In the two-child case the two
sizes sum to at most \(m+2(Cr+1)\) because
\(|P_{\mathrm{lo}}|\le |P_{\mathrm{hi}}|\) (they are equal in the
balanced case). Define the weight of an internal node to be \(m-2\).
If both children are internal, their weights sum to at most
\(m-2+2Cr\le (1+1/(40L))(m-2)\); for a sole internal child
the inequality follows just from size shrinkage. The depth of
internal nodes is less than \(4L\), since \((4/5)^4<1/2\) and
\(n<2^L\). The internal weight of any level is at most
\(n(1+1/(40L))^{4L}<2n\) (for example use the exponential series at
\(1/10\)). Since \(m/(m-2)\le9/7\), the sum of internal dimensions is
at most \(12nL\). There are at most \(2nL+1\) leaves: there are at
most \(12nL/9\) internal nodes, and a unary/binary tree has at most
one more leaf than internal nodes. This also covers a root leaf.

There are at most \(B\) calls to `Approx` at any internal node:
unsuccessful bisections halve the parameter width, and \(m/r=J\).
The iteration count in Section 4 is exactly \(K^2J^4=T\).
Each `Approx` costs at most \(2m+2+(T+4)(m+1)\le (4+2(T+4))m\) queries.
At most two toggle batches cost a total of at most \(2m+2\le4m\)
including their base values. Each leaf costs at most 256 queries.
This proves (1), including calibration. Auxiliary work for an
`Approx` is \(O(nm(T+1))\) even when each query set is materialized
as an \(n\)-bit array (sort by deterministic comparison sorting at
each iteration). Other internal work is \(O(nm(B+1))\), and leaf
work is \(O(256n)\). These counts prove the asserted arithmetic
bound. No iteration depends on \(1/a\), \(H\) separately, or a
precision/separation parameter derived from \(F^*\).

## 6. Reference comparison and relation to existing methods

No external algorithm or theorem is a premise of the proof above.
The comparison below is to the frozen reference statements, not
to results assumed by our recursion.

| Dimension | Comparison |
| --- | --- |
| A: assumptions and coverage | `EN26-T1` applies to all real submodular functions on \(n\ge2\); `CGJS22-T1.1` is worst-case for that class; `ALS20-T1` provides a guarantee on *all* functions with range \([-1,1]\). Our bounded-ratio positive elementary interaction assumption is much narrower, but the theorem is for all real values within that class; no integrality, minimum size, bit bound, or graph representation is required. |
| B: queries | For fixed \(\kappa\), (1) is \(o(n^2)\) and near-linear up to logarithms, versus the general exact upper bound \(O(n^2\log n)\) of `EN26-T1`. The unrestricted deterministic lower bound \((n/2)\log_2(n/4)\) of `CGJS22-T1.1` is not an asserted lower bound on our class. For \([-1,1]\) functions within the promise our result is exact with (1) independent of \(\varepsilon\); `ALS20-T1` uses \(\widetilde O(n/\varepsilon^2)\) for additive expected error on the larger class. At constant \(\varepsilon\) both bounds are near-linear up to logs, and this is not an \(\varepsilon\)-exponent improvement for general functions. |
| C: arithmetic and adaptivity | Like the deterministic variant of `EN26-T1`, we use strongly polynomial real arithmetic and adaptive deterministic queries, with success probability one; our simple explicit implementation has the auxiliary bound above. The randomized version of `EN26-T1` is high probability and `ALS20-T1` allows expectation error; neither is used. `CGJS22-T1.1` permits arbitrary adaptive deterministic algorithms, regardless of computation. Our bisection queries are adaptive; within a chain the sets are fixed before the replies. |

References: Ene and Nguyen, *A Faster Strongly Polynomial Time Algorithm
for Submodular Function Minimization*, arXiv:2610.25403v2, Theorem 1
(general real-valued exact SFM, adaptive value oracle);
Chakrabarty, Graur, Jiang and Sidford, *Improved Lower Bounds for Submodular
Function Minimization*, FOCS 2022, arXiv:2207.04342, Theorem 1.1
(deterministic general exact SFM);
Axelrod, Liu and Sidford, *Near-optimal Approximate Discrete and Continuous
Submodular Function Minimization*, SODA 2020, arXiv:1909.00171, Theorem 1
(randomized additive approximation, normalized bounded values).
The use of the Lovász extension and projected subgradient descent
as an approximate engine is standard; the new algorithm is the
cardinality penalty, exact marginal restriction, and overlapping
bisection recursion that converts coarse approximations into an
exact minimizer without learning the full function. It is not for
global minimum cut, unweighted graphs only, or symmetric SFM only.
We make no optimality claim, and do not close either general SFM
open problem.

## 7. Executable and formalization

`theory/algorithm/` implements this algorithm, including interruption
at the experimental oracle budget. Its guarantee is for a budget
of (1), not the much shorter \(6n/12n\) prefix of an execution. It
returns the best original value witnessed so far when interrupted.
The experimental solver uses separate heuristics; in particular it
also uses single-toggle scans to restrict attention to likely changes,
but without assuming the structural promise or declaring a heuristic
restriction exact.

The Lean development's main theorem is `SFM.cardinality_split_exact`.
It builds the calibrated adaptive query program and proves its exact
output and query cap. It uses the variant without optional warm
iterations, deduplication or early cutoff. The statement uses
`SFM.provedBudget`, namely (1) with the warm-call margin omitted.
`SFM.approximation_queries`, `SFM.split_restriction`, and
`SFM.split_query_cost` also check the corresponding intermediate bounds.
