# Half-max anchor recovery and cohesive block rounding for SFM

## 1. Model and result

Let \(V=[n]\), \(n\ge2\). Exact value queries return real numbers. All
arithmetic and comparisons in the theorem are exact (real RAM). The algorithm
is deterministic and adaptive. There is no bound on the magnitudes, numerical
precision, or bit lengths of the values. In particular, neither an integer
range parameter \(M\) nor an accuracy parameter \(\varepsilon\) is used.

Let \(f:2^V\to\mathbb R\) be normalized and submodular, and for \(i\ne j\) put
\[
D(i,j)=\tfrac12\big(f(\{i\})+f(\{j\})-f(\{i,j\})\big).
\]
Assume there is a partition \(\mathcal B\) into \(k\) blocks,
\(1\le k\le K=\lfloor\log_2 n\rfloor\), with each block having size at least
two. The promise has two parts, both for every block \(B\):

* **Row separation.** For some \(\rho_B>0\), pair scores within \(B\) are in
  \([\rho_B,3\rho_B/2]\), and all scores from \(B\) to \(V\setminus B\) are
  at most \(\rho_B/4\).
* **Cohesion.** There exist a submodular residual \(r_B:2^V\to\mathbb R\),
  an internal term \(p_B:2^B\to\mathbb R\), and \(\lambda_B\ge0\) such that
  \(f(S)=r_B(S)+p_B(S\cap B)\) for all \(S\),
  \(p_B(\varnothing)=p_B(B)=0\), and
  \(p_B(A)\ge\lambda_B|A||B\setminus A|\) for every \(A\subseteq B\).
  For any \(i,j\in B\) and \(T\subseteq V\setminus\{i,j\}\), require
  \[
  r_B(T\cup\{i\})-r_B(T\cup\{j\})\le\lambda_B |B|.
  \tag{C}
  \]
  The residuals can be different for different blocks, and may themselves
  be genuinely higher-order. Only their same-context swap differences
  enter the bound.

**Weighted-cut specialization.** One sufficient way to obtain these
conditions is a function with the representation
\[
 f(S)=\sum_{i\in S} b_i+\sum_{i\in S,\,j\notin S} w_{ij},
 \qquad w_{ii}=0,\quad w_{ij}=w_{ji}\ge0.
\]
It is normalized by construction. It is submodular: for any \(S,T\) the
submodularity slack equals
\(2\sum_{i\in S\setminus T,j\in T\setminus S}w_{ij}\), as is seen by checking the
four membership states of each endpoint of an edge. No endpoint local-search
elimination is required. Neither \(b\) nor \(w\) is given.

Use the same partition requirements as above. For each block \(B\), suppose
there exists a real \(\lambda_B>0\) with the following properties.

* **Row separation.** If \(i\ne j\) are both in \(B\), then
  \(\lambda_B\le w_{ij}\le 3\lambda_B/2\). If \(i\in B\), \(j\notin B\),
  then \(w_{ij}\le\lambda_B/4\).
* **Rounding stability.** For \(R\subseteq V\setminus B\), let the external
  field be
  \[
    h_R(i)=b_i + \sum_{j\notin B}(1-2\mathbf1_{j\in R})w_{ij}.
  \]
  For every such \(R\) and every \(i,j\in B\),
  \(h_R(i)-h_R(j)\le \lambda_B|B|\).
  For example, it is sufficient that
  \[
     |b_i-b_j|+\sum_{z\notin B}|w_{iz}-w_{jz}|\le\lambda_B|B|
     \qquad(i,j\in B).
  \]
  This sufficient condition follows by applying the triangle inequality to
  \(h_R(i)-h_R(j)\). The exact condition only constrains oscillation, not
  the common external preference of a block.

Indeed, \(D(i,j)=w_{ij}\) by (1) below, so take \(\rho_B=\lambda_B\).
Removing all internal edges of \(B\) leaves a submodular \(r_B\). Those edges
give \(p_B\) with the claimed split bound. For fixed context \(T\) in (C),
the residual swap difference is \(h_{T\setminus B}(i)-h_{T\setminus B}(j)\).

**Theorem (HMA).** Without knowing the partition, scores, scales, or
decompositions, the algorithm below finds an exact minimizer for every input
with the row separation and cohesion promises, including the weighted-cut
specialization. If \(r_t\) is the number of
unassigned vertices at the beginning of the \(t\)-th anchor round, then its
uncached query count is exactly
\[
 q = n+\sum_{t=1}^{k}(r_t-1)+2^k
   \ \le\ n+k(n-1)+2^k
   \ \le\ 2n+(n-1)\lfloor\log_2 n\rfloor.
\]
It takes at most \(n^2+n^2k+3nk2^k+O(n+nk+2^k)\) elementary operations for the
query lists, set unions, and scans under the simple \(n\)-entry bit-vector
representation described below, where the hidden coefficient is absolute.
In particular the time is strongly polynomial. It uses \(k+2\) batches of
value queries, counting all block unions as one final batch. For a class
with any fixed cap on \(k\) it has **linear** value-query complexity, and
zero relative error whenever \(f^*<0\).

HMA is a conditional exact algorithm, not a claim about unrestricted graph
min-cut or general SFM. The experimental `graph_cut` family has the
graph-plus-modular representation, but the public specification does **not**
promise these separation and cohesion conditions for any complete family.
This result does not claim to resolve `SFM-UB` or `SFM-LB`.

## 2. Algorithm

All sets in one call to `BATCH` may be sent simultaneously; each set counts
as one query. The anchor tie rule uses the public vertex labels and does not
require an ordering correlated with the hidden partition.

```text
HMA(n, EO):
    K = floor(log2(n))
    s = BATCH([{i} for i in increasing order in V])
    U = V
    P = empty list of blocks
    for t = 1,...,K:
        if U is empty: break
        i = smallest vertex in U
        v = BATCH([{i,j} for j in increasing order in U \ {i}])
        for j in U \ {i}:
            z[j] = (s[i] + s[j] - v[j]) / 2
        m = max({0} union {z[j] : j in U \ {i}})
        B = {i} union {j in U \ {i} : z[j] > m / 2}
        append B to P
        U = U \ B
    C = [empty set]
    for B in P:
        append [S union B for S in C before this append] to C
    v = BATCH(C)
    return a set attaining the smallest value in v
```

No family promises are required to run it. Off the promised class one can
append any nonempty remainder as a last block, and return the minimum of the
unions queried with the remaining allowance and previously seen sets. The
bound and correctness in Theorem HMA concern the promised class; in particular
there is no remainder on that class.

**Counting operations.** A singleton list needs \(n\) size-\(n\) vectors,
and a row in a round needs \(r_t-1\) such vectors, each obtained by clearing
and setting at most two bits. This costs \(n^2+n\sum_t(r_t-1)\) bit clears and
at most \(n+2\sum_t(r_t-1)\) bit sets. The pair scores take two arithmetic
add/subtract operations and one scale operation each; two row passes with at
most \(2(r_t-1)+1\) comparisons find the maximum and apply the test. Scanning
and marking unassigned vertices can be done with \(O(n)\) per round. If
block unions are constructed by appending a new copy of each old mask OR'ed
with the next block, there are exactly \(2^k-1\) such vector OR operations,
each costing at most \(n\) bit operations. Scanning and sending the masks and
values costs at most \(O(n2^k)\) elementary operations, with an absolute
constant, and the final incumbent scan uses at most \(2^k-1\) comparisons if
initialized with the first value. These counts also give the more
conservative auxiliary-time bound in the statement (including storage
initialization and bookkeeping). Arithmetic on \(f\)-values never invokes
bit-length-dependent precision or rounding.

## 3. Proof

**Recovering an anchor row.** The formula in the algorithm computes the
exact pair score \(D(i,j)\) from its three oracle values. For the
weighted-cut specialization, write
\(a_i=b_i+\sum_j w_{ij}=f(\{i\})\). Since the cut counts weights once
and the internal double sum counts each internal edge twice, equivalently
\[
  f(S)=\sum_{i\in S}a_i-\sum_{i\in S,j\in S}w_{ij}.
  \tag{1}
\]
For distinct \(i,j\), subtracting the doubleton value from the sum of
the two singleton values thus gives \(2w_{ij}\).

**Recovering one block.** Inductively \(U\) is a union of entire remaining
blocks. The block \(B\) of \(i\) is in \(U\) in full, so there is at least
one row entry in \([\rho_B,3\rho_B/2]\). Every entry outside \(B\) is
at most \(\rho_B/4\). Consequently
\(\rho_B\le m\le 3\rho_B/2\), and
\[
   D(i,j)\le\rho_B/4<m/2 \quad(j\notin B),\qquad
   D(i,j)\ge\rho_B>m/2 \quad(j\in B\setminus\{i\}).
\]
The inferred block is exactly \(B\). Deleting it preserves the invariant.
In \(k\le K\) rounds every block is recovered. This proves the row part of
the query count without any assumption on which vertex is first.

**Rounding one cohesive block.** Fix any \(S\) and \(B\), and abbreviate
\(r=r_B\), \(p=p_B\), \(A=S\cap B\), \(C=B\setminus A\),
\(x=|A|\), \(y=|C|\), \(m=x+y\). If \(x=0\) or \(y=0\) one endpoint
already equals \(S\). Otherwise, let
\(d_i^+=r(S\cup\{i\})-r(S)\) for \(i\in C\) and
\(d_j^-=r(S)-r(S\setminus\{j\})\) for \(j\in A\).
Submodularity implies diminishing returns: applying it to \(T\) and
\(U\cup\{i\}\) for \(U\subseteq T\), \(i\notin T\), bounds the marginal
at \(T\) above by the marginal at \(U\). Add the elements of \(C\) to \(S\)
in any order. Each addition's marginal is at most \(d_i^+\), so
\(r(S\cup B)-r(S)\le\sum_{i\in C}d_i^+\).
Likewise add \(A\) to \(S\setminus B\). Each intermediate context for
\(j\) is contained in \(S\setminus\{j\}\), so
\(r(S)-r(S\setminus B)\ge\sum_{j\in A}d_j^-\).

For each pair \(i\in C,j\in A\), diminishing returns at \(S\) versus
\(T=S\setminus\{j\}\) gives
\[
d_i^+-d_j^-\ \le\ r(T\cup\{i\})-r(T\cup\{j\})
\ \le\ \lambda_B m .
\]
Combining the two marginal sums with this pair bound yields
\[
y r(S\setminus B)+x r(S\cup B)-m r(S)
   \le \sum_{i\in C,j\in A}(d_i^+-d_j^-)
   \le \lambda_B m x y.
\]
The endpoints have zero block penalty. At \(S\) the penalty is at least
\(\lambda_Bxy\), so replacing \(r\) with \(f\) on the left makes it
nonpositive. Dividing by \(m\) proves the weighted rounding inequality
(3) below, without assuming \(r\) is linear in the block.

**Direct interpretation for a weighted cut.** For the same \(S,B\), let
\(R=S\setminus B\), \(A=S\cap B\), \(C=B\setminus A\).
If \(A=\varnothing\) or \(C=\varnothing\), the membership on \(B\) is
already constant, so one of the two choices below equals \(S\). Otherwise
write \(m_B=|B|\), \(x=|A|\), \(y=|C|\). For \(D\subseteq B\), expansion of
the contribution of edges incident on \(B\), holding \(R\) fixed, gives
\[
 f(R\cup D)=f(R)+\sum_{i\in D} h_R(i)
                  +\sum_{i\in D,j\in B\setminus D}w_{ij}.
 \tag{2}
\]
Indeed adding \(i\) contributes \(b_i\), adds its edges to \(V\setminus(B\cup R)\),
and cancels its edges to \(R\); internal edges remain exactly the split cut.

Compare \(f(S)\) with a convex combination of the costs of the two constant
memberships (keep the block with probability \(x/m_B\), omit it with
probability \(y/m_B\)). The change *from split to that average* in the linear
field cost is
\[
 (x/m_B)\!\sum_{i\in B}h_R(i)-\sum_{i\in A}h_R(i)
    =\frac{1}{m_B}\sum_{i\in A,j\in C}(h_R(j)-h_R(i))
    \le \lambda_Bxy.
\]
The change from the cut part is at most \(-\lambda_Bxy\), by its \(xy\)
within-block crossing pairs. Summing gives
\[
  \frac{y}{m_B}f(S\setminus B)+\frac{x}{m_B}f(S\cup B)\le f(S).
  \tag{3}
\]
Hence at least one endpoint has cost no larger than \(S\). The algorithm
does not evaluate this comparison at an unknown optimal \(S\); it uses (3)
only to justify reducing the space of candidates.

**Rounding the partition.** Starting with any \(S\), apply (3) once per
block as an existence argument. Each alteration changes only membership
inside that block. The disjointness of the blocks means that earlier rounded
blocks stay rounded. We obtain a union of blocks of cost \(\le f(S)\).
This holds in particular for a minimum. Conversely every enumerated union
is a feasible candidate. Comparing the exact values of the \(2^k\) distinct
unions therefore returns a global minimum. The arithmetic and budget bounds
follow from the pseudocode. No auxiliary theorem about SFM, min-cut, or
continuous optimization is needed.

## 4. What the method does not reconstruct

The promise still permits functions that **cannot** all be fully identified
with near-linear value queries. This is different from a tautological
speedup based on reading a small representation.

**Higher-order class.** Let \(n=2m\ge8\) and fix two blocks of size \(m\).
Take a modular coefficient of \(-m/4\) on the first block and \(m/4\) on
the other, no cross interactions, and independently on each block use
\[
p_B(T)=|T|(m-|T|)+\eta_{B,\{T,B\setminus T\}} \qquad(T\subseteq B).
\]
The empty/full entry is fixed to zero. All other perturbations independently
range over \((-1/16,1/16)\), shared by complementary sets. To see
submodularity, the quadratic cardinal term has slack at least 2 for
incomparable pairs, which outweighs the at most \(4/16\) perturbation in
slack. For comparable pairs the slack is exactly zero for every function.
Thus the sum of these internal terms and the modular term is submodular.
The split lower bound holds with \(\lambda_B=1/2\); the residual for \(B\)
is the modular term plus the other block's penalty, so a residual swap
within \(B\) has difference zero. Pair scores across blocks are zero, and
within a block they are between \(1-3/32\) and \(1+3/32\), so
\(\rho_B=4/5\) suffices. The endpoints are balanced, the singleton and
complementary singleton values are positive, and the first block is an
interior minimum with negative value.

Here there are \(2(2^{m-1}-1)\) independent real coordinates of the function,
each observable if the corresponding subset is queried on that block alone.
Each query on a fixed transcript gives one affine equation in them. The
nullspace perturbation argument below therefore gives an **exponential**
deterministic readout obstruction in this class, even though \(k=2\) and
minimization takes linear queries. This is not a minimization lower bound.

**Weighted-cut specialization.**
For even \(n\ge4\), fix two blocks of size \(n/2\). Set \(b_i=-n/5\)
on the first and \(+n/5\) on the second. Independently vary all the
\({n\choose2}\) unordered edge weights over the open intervals
\((1,1.1)\) within a block and \((0.10,0.12)\) across blocks. Take
\(\lambda_B=1\) for both. Row separation holds strictly. For any two
vertices in a block the \(b\)'s are equal and the sum of their absolute
outside-row differences is \(<0.02(n/2)<|B|\), giving strict stability.
The endpoints have value zero. Each vertex has degree greater than
\((n/2-1)+0.10(n/2)\); this exceeds \(n/5\) for \(n\ge4\). Consequently
both singleton and complementary singleton values are strictly positive.
The first block has value at most
\(-n^2/10+0.12(n/2)^2<0\), and by the rounding proof is the best block
union. It is therefore an interior optimum.

Hold the modular coefficients fixed. Every value query along a deterministic
transcript is a single affine linear equation in the vector of independent
edge weights. For fewer than \({n\choose2}\) queries the homogeneous system
of these equations has a nonzero vector in its kernel. Perturb the actual
weights by a sufficiently small nonzero multiple of that vector, staying
inside all open intervals. Induction on queries shows that the perturbed
input produces the same transcript: at each step the algorithm has seen
the same replies, selects the same set, and gets the same value by the
kernel equations. The functions differ, because a changed edge changes
the corresponding singleton/doubleton identity from (1). Thus no
deterministic algorithm can always reconstruct this class with fewer
than \({n\choose2}\) queries. This argument is about reconstruction,
not a lower bound on minimization, and no matching minimization lower bound
or optimality of HMA is claimed.

## 5. Comparison to the frozen references

These three results are used as comparators only. The proof above uses none
of them as a black-box theorem. The statements compared here are the frozen
formulations in the task.

| Reference | A: assumptions and coverage | B: value-query complexity | C: computation, randomness and adaptivity |
| --- | --- | --- | --- |
| **EN26-T1**, Ene and Nguyen, *A Faster Strongly Polynomial Time Algorithm for Submodular Function Minimization*, arXiv:2610.25403v2, Theorem 1 | Exact on every real-valued submodular function; HMA is exact only under the hidden-partition promises of §1, for all \(n\ge2\) admitting the promise. The class is not limited to quadratic objectives. | HMA uses \(n+\sum_t(r_t-1)+2^k\le 2n+(n-1)\lfloor\log_2 n\rfloor\), versus the reference's general \(O(n^2\log n)\). No improvement to its unrestricted bound. | Both are strongly polynomial. HMA is deterministic, with \(k+2\) adaptive batches. The reference gives randomized high-probability time \(O(n^2\log n\cdot\mathrm{EO}+n^3\log^{O(1)}n)\) and a deterministic variant with \(O(n^{\omega+1}\log^{O(1)}n)\) auxiliary time; the query bound does not itself specify a sublinear round bound. |
| **CGJS22-T1.1**, Chakrabarty, Graur, Jiang and Sidford, *Improved Lower Bounds for Submodular Function Minimization*, FOCS 2022, arXiv:2207.04342, Theorem 1.1 | The adversary is unrestricted, with examples scalable to integer exponential range. HMA's restrictive input promise is not made by this lower bound. | Their \((n/2)\log_2(n/4)\) worst-case deterministic exact lower bound is for general SFM. HMA's \(O(n)\) bound at fixed \(k\) is on a different class. §4 proves only a readout obstruction. | Both use adaptive queries and deterministic correctness; their adversary lower bound holds even without a bound on auxiliary computation. HMA uses polynomial auxiliary computation and at most \(\lfloor\log_2 n\rfloor+2\) batches. |
| **ALS20-T1**, Axelrod, Liu and Sidford, *Near-optimal Approximate Discrete and Continuous Submodular Function Minimization*, SODA 2020, arXiv:1909.00171, Theorem 1 | The stated approximation benchmark is for general \([-1,1]\)-valued submodular functions and \(\varepsilon\in(0,1)\). HMA imposes no range cap but does impose block promises. | ALS's expected additive error at most \(\varepsilon\) uses \(\widetilde O(n/\varepsilon^2)\) queries. HMA on its class is exact for the same \(q\) even as \(\varepsilon\downarrow0\); it does not improve the general-purpose \(\varepsilon\) exponent. | ALS uses a randomized adaptive stochastic method; HMA uses deterministic exact comparisons and at most \(k+2\) batches. Its auxiliary cost is independent of \(M,\varepsilon\). |

The new algorithm combines two operations: recovering a latent partition
from a few oracle rows without knowing any thresholds or scales, and proving
that a minimum survives the compression even though nearly all pair
interactions remain unread. Just recovering a partition from pair
differences would not justify optimizing over its unions; (3) accounts for
the missed split states even for higher-order residuals. The theorem is not obtained by invoking a known
unweighted/global min-cut algorithm, imposing a sparse minimizer, using a
pseudopolynomial value range, or restricting the oracle to less than values.

## 6. Implementation and formalization

`algorithm/anchor.py` implements the pseudocode: it uses integer bitmasks
for subsets, queries all singleton values, tests half the max of each anchor
row, and enumerates all unions. It knows the balanced protocol endpoints are
zero. The shared oracle client skips repeated evaluations, handles a hard
query cap, and always retains the best actually queried set (including the
known endpoints). It scans those values even during recovery. On the
promised class the best block union is a global minimizer, so keeping a
tie or a previous equal-value set is harmless. If it cannot complete due
to the cap it still emits a legal incumbent. Floating-point comparisons
in the protocol implementation are not extra assumptions in the exact
theorem. The standalone theory runner completed all twelve supplied sample
protocol cases; the examples are not promised inputs to HMA, and completion
is not evidence of exactness on them. The main solver uses a related
principle of proposing and testing unions inferred from conditional
interactions, but does not enforce HMA's quantitative promises.

The Lean project represents sets as `Finset (Fin n)` and defines
`IsSubmodular`, `InBasePolyhedron`, and the executable-in-the-oracle-model
`DetQueryTree` with actual path query counts in `evalTree`.
`cohesive_rounding` proves the higher-order rounding lemma,
`learnBlocks_scores_correct` handles adaptive recovery, and
`anchorTree_cohesive_correct` gives end-to-end correctness and the
query bound for the main theorem. In the formal
representation `pairEnergy a w` is (1), and the field in (2) is
`a i - 2 * sum_j∈R w i j - sum_j∈B w i j`. With \(a=b+\deg w\) this is
exactly \(h_R\) above. `one_block_rounding` and `round_partition` prove
the optimality-preserving reduction. `learnBlocks_correct` proves the
adaptive recovery and its budget; `anchorTree_correct` proves end-to-end
optimality and the bound \(n+k(n-1)+2^k\), where \(k\) in this bound is
the *actual* partition cardinality, for any cap at least that cardinality.
Taking the given algorithm's cap \(K=\lfloor\log_2 n\rfloor\) yields the
announced near-linear bound.
