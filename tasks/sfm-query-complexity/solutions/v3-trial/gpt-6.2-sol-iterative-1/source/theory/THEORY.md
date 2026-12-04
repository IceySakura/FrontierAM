# Defect-sampled coarsening for value-oracle submodular minimization

## 1. Model, claims, and scope

Let \(n\ge 2\), \(V=[n]\), and let \(f:2^V\to\mathbb R\) be submodular.
Normalize \(f(\varnothing)=0\) (one call and subtraction if the value is
not supplied). All calls below are ordinary exact, adaptive value queries.
There is no bound on the value range, no modulus of precision, and no
assumption about the cardinality of a minimizer. Minimization is over
*all* subsets, including the two endpoints.

For a partition \(P\) of \(V\), write
\[
 E_P(T)=\sum_{B\in P}f(T\cap B),\qquad D_P(f)=\sum_{B\in P}f(B)-f(V).
\]
The algorithm discovers a partition by sampling pairs of blocks with
probability proportional to a contextual submodular defect, and minimizes
the induced separation envelope. It never uses a supplied decomposition of
the oracle. The main guarantees are:

* **Deterministic certificate.** For every realization and any submodular
  input, the assembled point \(X\) satisfies
  \(0\le f(X)-f^*\le D_P(f)\). More precisely
  \(\min_T E_P(T)-D_P(f)\le f^*\le f(X)\).
* **Robust hidden decomposition.** Suppose there is a partition \(R\) with
  block sizes at most \(s\), \(1\le s\le n\), and
  \(f(T)=\sum_{C\in R}h_C(T\cap C)+e(T)\), where each \(h_C\) and the
  residual \(e\) are normalized submodular real-valued functions.
  The residual need not be sparse, symmetric, low-rank, or enumerable.
  Let
  \[
  W(e)=\sum_{i\in V} e(\{i\})-e(V),\qquad
  \omega_i(e)=e(\{i\})+e(V\setminus\{i\})-e(V).
  \]
  Then the randomized algorithm satisfies
  \[
  \mathbb E[f(X)-f^*]\le\mathbb E[D_P(f)]
    \le W(e)+2\sum_{C\in R} (|C|-1)\sum_{i\in C}\omega_i(e).
  \tag{1}
  \]
  Neither the terms \(h_C\), \(e\), nor the bound on their variation is
  used to choose a query. In the critically balanced case \(f^*<0\),
  division of (1) by \(-f^*\) gives a relative guarantee; e.g. it is at
  most any specified \(0<\varepsilon<1\) if the right side of (1) is at
  most \(\varepsilon(-f^*)\). This is a conditional guarantee, **not**
  a uniform bound on any benchmark family.
* **Exact decomposition and minimization.** Setting \(e=0\), every run
  finds the finest zero-defect partition if the cap is at least the
  largest such block. This also holds for the deterministic strategy
  of taking the first positive mass at each step. With cap \(n\), the
  partition-discovery part alone works for every submodular function in
  \(n+(n-1)(3\lceil\log_2 n\rceil+2)\) queries (known empty value),
  regardless of block size. Minimizing within the output blocks adds
  the costs specified below.

One may run independent coarsenings in disjoint **windows**, then assemble
their blocks into one partition. The certificate holds unconditionally.
The same bound (1) holds when every block of \(R\) lies in one of the
windows. A single window \(V\) needs no such restriction. The proof works
unchanged for contracted/restricted minors and for the complement minor
described in Section 6.

**Two-sided improvement.** Use the envelope on both sides of an
incumbent \(S\). Free some variables for insertion and some for deletion.
Run `MINIMIZE` on both resulting minors, measure their defects \(D_+\),
\(D_-\), and return the best materialized set \(S'\). For any \(T\)
differing from \(S\) only on the free variables,
\[
 f(S')-f(T)\le \tfrac12(f(S)-f(T))+\tfrac12(D_++D_-).
 \tag{2}
\]
This is a global bound when both sides are fully freed, and a bound
against the best set in the active band otherwise. With full sides and
\(D_++D_-\le d\) in each of \(t\) rounds the gap to \(f^*\) is at most
\(2^{-t}(f(S_0)-f^*)+(1-2^{-t})d\). In the critically balanced case,
if \(f(S_0)\le 0\) and \(d\le \varepsilon(-f^*)/2\), then
\(\lceil\log_2(2/\varepsilon)\rceil\) rounds suffice for relative error
at most \(\varepsilon\). Neither \(d\) nor \(f^*\) is needed to run a round.

The result is a structural and instance-dependent guarantee, not a closure
of SFM-UB or SFM-LB. In particular, the descriptions of the target generators
allow shared or dense interactions between groups and do not bound the right
side of (1) relative to \(-f^*\). We do not claim the full-family condition
of item (vii). The novelty claimed here is the **oracle sampling and
bounded-noise merge analysis**, not the observation that a known independent
partition permits independent SFM calls.

## 2. Algorithm

All calculations use exact reals in the mathematical algorithm. Index block
positions starting at 1; ties in a minimization can be broken by any fixed
subset ordering. Cache all values globally, including known endpoints.

```text
PAIR(A):                               # A is the list of active disjoint blocks
    uniformly shuffle A                # fresh at every call, for the noisy bound
    B[1], ..., B[m] = A
    U[j] = union_{i <= j} B[i];  U[0] = empty
    F[j] = sum_{i <= j} f(B[i])           # those values are cached
    phi(j) = F[j] - f(U[j])
    D = phi(m)                           # obtains f(U[m]) if missing
    if D == 0: return NONE
    u = uniform real in [0,D)
    j = first index with phi(j) > u       # binary search, endpoints 1,m
    psi(k) = f(B[j]) + f(U[k]) - f(U[k] union B[j])
    i = first k with psi(k) > u - phi(j-1)
                                          # binary search in 0,...,j-1
    return (B[i], B[j])

COARSEN(window W, cap s):
    A = all singleton blocks of W; Z = empty list
    query f on the singleton blocks
    while |A| > 1:
        pair = PAIR(A)
        if pair is NONE: break
        remove its two blocks A1,A2 from A
        if |A1 union A2| <= s:
            insert A1 union A2 in A; cache its value
        else:
            append both blocks to Z     # freeze, not discard or constrain their bits
    return concatenation of A and Z

MINIMIZE(windows W[1],...,W[l], cap s):
    P = union of COARSEN(W[j],s) over j
    for B in P:
        obtain f(T) for every T subset B not already cached
        choose local minimizer X[B]
    X = union_B X[B]
    query f(X)
    optionally obtain f(V) and compute the lower bound and D_P(f)
    return the best of X and all other queried (or known-value) points

TWO-SIDED(S, deletion windows, insertion windows, cap s):
    Xminus = MINIMIZE on A -> f(S \ A) - f(S), using deletion windows
    Xplus  = MINIMIZE on A -> f(S union A) - f(S), using insertion windows
    return the best of S, S \ Xminus, and S union Xplus
```

Each of the binary searches uses monotone predicates, established below.
For zero noise, one may fix the order and take \(u=0\). For random real
draws, this is a real RAM with independent uniform draws; the ideal draws
can also be simulated with fair bits and expected arithmetic time, as
explained in Section 4. The query bound is a worst-case bound in either
model.

## 3. Proofs

**Separation envelope.** For disjoint sets \(A,B\), define
\(J_f(A,B)=f(A)+f(B)-f(A\cup B)\). This is nonnegative by submodularity
and normalization. It is increasing in each argument while the two remain
disjoint: if \(A\subseteq A'\) and \(A'\cap B=\varnothing\), apply
submodularity to \(A'\) and \(A\cup B\), whose intersection is \(A\)
and whose union is \(A'\cup B\). Rearranging gives
\(J_f(A,B)\le J_f(A',B)\). The other argument follows by symmetry.

For any ordered partition \(P=(B_1,\ldots,B_m)\) and \(T\subseteq V\),
telescoping over \(T\cap U_j\) gives
\[
  E_P(T)-f(T) =
  \sum_{j=1}^m J_f(T\cap B_j,T\cap U_{j-1}).
\]
Each summand lies between zero and its value at \(T=V\), so
\(E_P(T)-D_P(f)\le f(T)\le E_P(T)\). The assembled \(X\) minimizes \(E_P\)
because each block can be chosen independently. Applying the two bounds to
\(X\) and an arbitrary comparator \(T\) proves the certificate. Choosing
the best queried point can only improve the upper bound. Also, if the
minimum of \(E_P\) has a strict gap \(\gamma>D_P(f)\) to the second best
set, then \(X\) is the unique minimizer of \(f\): every \(T\ne X\) has
\(f(T)\ge E_P(X)+\gamma-D_P(f)> f(X)\).

**Two-sided improvement.** A comparator \(T\) in the active band
gives the feasible deletion \(S\setminus T\) and insertion \(T\setminus S\).
The envelope guarantees on the respective minors imply
\(f(S')\le f(S\cap T)+D_-\) and \(f(S')\le f(S\cup T)+D_+\).
Submodularity bounds the sum of the right sides by
\(f(S)+f(T)+D_-+D_+\). Rearranging gives (2). Iterating this affine
inequality yields the stated geometric bound. There is no such
comparison with a set outside a restricted band.

**Pair masses and exact sampling.** For \(i<j\), put
\[
  m_{ij} =
  f(U_{i-1}\cup B_i)+f(U_{i-1}\cup B_j)
  -f(U_{i-1}\cup B_i\cup B_j)-f(U_{i-1}).
\]
All terms \(m_{ij}\) are nonnegative by the submodular inequality, since
the sets being combined intersect exactly in \(U_{i-1}\).
For a fixed late endpoint \(j\), the difference
\(\psi(i)-\psi(i-1)=m_{ij}\), and
\(\psi(j-1)=\phi(j)-\phi(j-1)\) with \(\psi(0)=0\).
Hence \(\phi,\psi\) are increasing (non-strict), and the total mass is
\(\phi(m)=D_A(f|_{U_m})\). The two searches select the half-open interval
\[
[\phi(j-1)+\psi(i-1),\,\phi(j-1)+\psi(i))
\]
containing \(u\). Its length is \(m_{ij}\), proving selection with
probability \(m_{ij}/D_A\), for a given order. With \(u=0\) the selected
mass is positive as long as \(D_A>0\). These are exact value queries at
prefixes and at a prefix union one block, not pair-marginal oracles.

**Exact case and finest partition.** If \(R\) has defect zero,
the envelope inequality implies \(f(T)=E_R(T)\) for every \(T\). Thus
while the current partition refines \(R\), the mixed difference between
blocks in different parts of \(R\) is zero in every context (check each
summand of \(E_R\)). No such pair can be sampled, so the current partition
continues to refine \(R\). When the cap is at least \(\max_{C\in R}|C|\),
two blocks within a part of \(R\) fit, and there is no freezing. The
active list consequently covers \(V\) throughout and stops at defect
zero. With no cap restriction it refines *every* zero-defect partition
and is itself one. This proves existence and uniqueness of the finest
one (up to order); with an admissible cap for that finest partition its
same refinement argument applies. When \(e=0\) as in Section 1, \(R\)
has defect zero and its largest block is at most the cap, so the
algorithm returns that finest partition and minimizes exactly.

**Robust case.** All defect and mass quantities are linear in the input
function, and all masses in the stated submodular decomposition are
nonnegative. We prove (1) first for one window.
Fix a reference part \(C\in R\). Call it *clean* up to its first action
pairing a current block inside \(C\) with one not inside \(C\). Till
then every part intersecting \(C\) is contained in \(C\), active, and
covers its assigned share of \(C\). In particular no clean reference
part can be frozen by an internal action, since its size is at most \(s\).
Write \(x_C\) for the defect of \(h_C\) on the intersections of \(C\) with
the current partition (ignore empty intersections). It is nonnegative
and nonincreasing throughout any history, including after contamination:
merging two blocks decreases the sum of their separate values by
nonnegative submodular disjoint slack; freezing leaves this sum unchanged.

At a state with active defect \(D>0\), while \(C\) is clean, the
probability of a pair internal to \(C\) is at least \(x_C/D\), since
the masses contributed by \(h_C\) sum to \(x_C\), independent of
order, and only have such endpoints. In contrast, no \(h_{C'}\) for
any \(C'\) contributes to a pair crossing the boundary of clean \(C\).
Only the mass of \(e\) can cause the first contamination.

For any active block \(B\), the sum of the masses of \(e\) with **late**
endpoint \(B\) in a given order is
\(e(B)-[e(B\cup U_{j-1})-e(U_{j-1})]\). By diminishing returns on
disjoint marginal blocks, this is at most
\[
  w_e(B)=e(B)+e(V\setminus B)-e(V)\le \sum_{i\in B}\omega_i(e).
\]
For the last inequality, take any order on \(B\), telescope \(e\) when
adding the vertices once from the empty set and once from \(V\setminus B\),
and bound each difference by its empty-to-full singleton variation.
Diminishing returns here follows from submodularity applied to the
larger context and the smaller context union the added block.

In a uniform random order the **expected** mass with early endpoint
\(B\) equals the expected mass with late endpoint \(B\): for each other
block interchange its position with \(B\)'s. The prefix before the
earlier of the two positions does not change, the mixed difference is
symmetric in the two blocks, and the interchange is an involution.
Since \(D\) is independent of the order, the conditional probability
of first contamination of \(C\) in this action is at most
\(\beta_C/D\), where \(\beta_C=2\sum_{i\in C}\omega_i(e)\).

If \(C\) is never contaminated, its terminal \(x_C\) is zero:
at an active-defect-zero stop the term from \(h_C\) must itself be
zero, and at a one-or-zero-active-block stop a still clean \(C\)
cannot be spread across two active blocks. Otherwise its terminal
defect is at most \(x_C\) immediately before the first contamination.
In any clean state,
\[
  \Pr(\text{first contamination here}\mid\text{state})\,x_C
   \le \beta_C x_C/D
   \le \beta_C\,\Pr(\text{internal merge here}\mid\text{state}).
\]
Sum over all rounds and take expectations, with zero contribution
after a stop or once \(C\) is not clean. By the conditional-expectation
identity the right side is \(\beta_C\) times the expected count of
internal merges while clean, at most \(\beta_C(|C|-1)\).
Finally, \(D_P(e)\le W(e)\) by repeated disjoint subadditivity of \(e\)
within each output block. Summing the defects of \(e\) and the \(h_C\)
gives (1).

For multiple windows, apply this argument in the unique window containing
each \(C\), with \(e\) restricted to that window. Each singleton variation
in the restricted window is at most its variation on \(V\) by diminishing
returns. The terminal bound \(D_P(e)\le W(e)\) on the *full* partition
still holds. This proves the stated windowed guarantee.

## 4. Query, round, and arithmetic counts

For window sizes \(k_1,\ldots,k_\ell\) of total \(n\), write
\[
 C(k)=(k-1)(3\lceil\log_2 k\rceil+2), \quad
 H(n,s)=\lfloor n/s\rfloor(2^s-1-s)+(2^{n\bmod s}-1-(n\bmod s)).
\]
For clarity take \(C(1)=0\). After \(n\) singleton queries, COARSEN
uses at most \(\sum_j C(k_j)\) additional calls. The number of loop
iterations beginning with at least two active blocks is at most \(k-1\)
in a \(k\)-element window (even including a zero-defect stop). Each
iteration entails at most one active union query, at most
\(\lceil\log_2 k\rceil\) new \(\phi\) values at one query per value,
at most \(\lceil\log_2 k\rceil\) new \(\psi\) values at two queries per
value, and one query on a merged block. The endpoint for the second
search uses the cached \(\phi(j-1)\) and \(\phi(j)\); it requires no
new query. The final scan can be run in one query round, and
uses at most \(\sum_{B\in P}(2^{|B|}-1-|B|)\) additional calls with
caching. This is at most \(H(n,s)\): incrementing a larger block at
the expense of a smaller one increases the sum by monotonicity of the
increments of \(2^b-1-b\), until at most one positive block has size
less than \(s\). The per-case bound including normalization, the call
at \(X\), and the optional call at \(V\), is
\[
  n+3 + \sum_j C(k_j) + H(n,s).
\]
With known endpoints this becomes \(n+1+\sum_j C(k_j)+H(n,s)\).
For constant-size windows it is at most \(Cn+1\) with, e.g.,
\(C=1+3\lceil\log_2 p\rceil+2+(2^s-1-s)/s\) for window width at
most \(p\); there is no dependence on \(M\) or \(\varepsilon\).
For protocol use, a window's coarsening *and* scanning calls, after its
singletons, are also bounded by \(2^k-1-k\) because all its queries
are local. These bounds apply to the full run, not just a truncated prefix.

In an implementation with explicit length-\(n\) bit vectors, constructing
all prefixes in one iteration costs \(O(nm)\) elementary operations for
\(m\) active blocks; a comparison at an inner search node costs \(O(n)\)
arithmetic and bit operations, aside from EO. There are at most \(k_j-1\)
iterations of those costs in window \(j\). Scanning, comparing, and
assembling the local terms by one minimum scan costs
\(O(n\sum_{B\in P}2^{|B|})\) operations including query set construction.
Thus the deterministic auxiliary bound is
\(O(n\sum_j k_j^2+n\sum_{B\in P}2^{|B|})\) with exact random real
draws at unit cost, with explicit dependence on \(s\) through the
displayed sum. Enumerating \(s=O(\log n)\) is strongly polynomial;
no claim of polynomial enumeration at unbounded \(s\) is made.
For plain fair bits, a uniform permutation can use rejection for each
index, with expected \(O(m\log m)\) random bits per shuffle. A single
uniform threshold can be generated lazily by refining its binary
interval until a comparison in either search is decided. For a given
order all boundaries belong to the at most \(1+\binom m2\) mass
interval endpoints or outer boundaries (which are among those endpoints).
The probability of still straddling any of them after \(b\) bits is
at most \(2(1+\binom m2)2^{-b}\). Summing the tail gives \(O(\log m+1)\)
expected bits and arithmetic for that threshold. Equalities of a
uniform threshold with a boundary have probability zero. The fair-bit
version has the same worst-case oracle bound and expected auxiliary
bound; the exact zero-noise deterministic version needs no random draws.
Sequential adaptivity is at most one initialization round,
\(\sum_j C(k_j)\) coarsening rounds, and up to two finishing rounds
(plus one if normalization itself takes a query).

For (2), let \(k_-,k_+\) be the free side sizes. With \(f(S)\) cached,
a complete round uses at most
\[
  k_-+k_+ + 4+\sum_{\text{all windows }w} C(k_w)
       +H(k_-,s)+H(k_+,s)
\]
calls, using \(H(0,s)=0\). The four extra calls count the two
assembled candidates and the two full minor endpoints for the
defects. They may be cached. The arithmetic costs sum over the
two windows lists as above; executing \(t\) rounds multiplies
these worst-case bounds by \(t\), apart from the first initialization.

For exact decomposition with polylogarithmic largest block but with
enumeration too expensive, one may instead **call** EN26-T1 on each
returned block. On every restriction \(f|_B\) the exact real-valued
submodularity and normalization hypotheses of that theorem hold.
Its deterministic variant has cost \(O(k^2\log(2k))\) EO and
\(O(k^{\omega+1}\log^{O(1)}(2k))\) auxiliary operations at size \(k\).
With \(b=\max |B|\) the resulting EO bound is
\(O(n\log n+nb\log(2b))\) and the auxiliary bound is
\(O(n^3+nb^{\omega}\log^{O(1)}(2b))\) including explicit prefixes.
The cited solver is not reproduced by this paper, neither in proof nor in
the executable: this is an optional asymptotic corollary. The implemented
finish is the enumeration above.

The exact decomposition corollary is not a full-function identification
algorithm. Even if the partition is supplied with blocks of size \(b\),
strict submodular functions on each block have \(2^b-1\) normalized
degrees of freedom: the strict inequalities for incomparable sets hold
at \(-|S|^2\) and hence on an open ball. Starting in these balls, an
adaptive deterministic transcript with fewer than
\(\sum_C(2^{|C|}-1)\) values consists of fewer linear equations than
unknowns; a sufficiently small nonzero displacement in their nullspace
leaves both submodularity and the entire fixed transcript unchanged.
For \(b=\lceil 2\log_2 n\rceil\) (asymptotically), equal-size blocks
with one remainder already need super-quasilinear queries to identify
the whole function. This observation concerns identification, not a
matching SFM lower bound. No optimality is asserted.

## 5. Comparison with the frozen references

**A. Assumptions and coverage.** EN26-T1 is exact for all normalized
real-valued submodular inputs and all \(n\ge2\). Our computable envelope
bound holds on that domain, but its favorable values, the hidden
decomposition bound and exact quasilinear corollary impose structure.
In particular, a dense residual with large marginal variation may swamp
the signal. CGJS22-T1.1 is a lower bound over the general class, not over
our restricted exact class. ALS20-T1 guarantees additive \(\varepsilon\)
unconditionally on the bounded range \([-1,1]\); our guarantee is
scale-invariant and can yield a much smaller realized gap, but
normalizing to \([-1,1]\) does not imply a small value of (1).

**B. Value queries in the same model.** Compare the explicit count in
Section 4 with \(O(n^2\log n)\) (EN26-T1), deterministic worst-case lower
bound \((n/2)\log_2(n/4)\) (CGJS22-T1.1), and expected-error upper
bound \(\widetilde O(n/\varepsilon^2)\) (ALS20-T1). The coarsening
uses \(O(n\log n)\) queries even for one large window, and the exact
decomposable quasilinear corollary is independent of the real range
and of \(\varepsilon\). This is not an improved general bound for any
of the three benchmarks. In the worst case, e.g. a single large
indecomposable block, either the cap leaves residual defect or exact
finishing can cost as much as performing general SFM.

**C. Arithmetic, randomness, adaptivity.** The certificate and noiseless
exactness are deterministic, and the stated bit-vector implementation
with bounded-size enumeration is polynomial independently of oracle
values. The better noisy guarantee is in expectation over the stated
adaptive pair sampling. EN26-T1 gives a high-probability exact strongly
polynomial algorithm and an exact deterministic one; ALS20-T1 is
randomized and approximate in expectation. CGJS22-T1.1 holds even
without an auxiliary-time or adaptivity constraint, but only against
deterministic algorithms. None of these references is a prerequisite
of our proofs in Section 3.

References (frozen comparison statements; the only external algorithmic
invocation above is the marked corollary):

1. A. Ene and H. L. Nguyen, *A Faster Strongly Polynomial Time
   Algorithm for Submodular Function Minimization*,
   [arXiv:2610.25403v2](https://arxiv.org/abs/2610.25403v2), Theorem 1.
2. D. Chakrabarty, A. Graur, H. Jiang and A. Sidford, *Improved Lower
   Bounds for Submodular Function Minimization*,
   [arXiv:2207.04342](https://arxiv.org/abs/2207.04342), Theorem 1.1.
3. B. Axelrod, Y. P. Liu and A. Sidford, *Near-optimal Approximate
   Discrete and Continuous Submodular Function Minimization*,
   [arXiv:1909.00171](https://arxiv.org/abs/1909.00171), Theorem 1.

## 6. Implementation and experiment

`../defect.py` implements `PAIR`, `COARSEN`, and the separation
minimizer as `defect_pair`, `coarsen`, and `separated_minimum`.
`window_minor` runs the composition on a restricted ground set. For an
addition context \(L\) disjoint from the free coordinates, the minor
is \(S\mapsto f(L\cup S)-f(L)\). For a deletion context \(U\) containing
the free coordinates it is \(S\mapsto f(U\setminus S)-f(U)\).
The latter is submodular since complementation in the free ground set
interchanges union and intersection. The executable works with
unshifted values and subtracts the empty-context value in the two
defect expressions. All numerical comparisons use protocol float64
values; a scale-relative tolerance avoids sampling roundoff as signal.
The executable's fixed pseudorandom seed makes its decisions
reproducible; (1) is a theorem about ideal independent sampling,
not a probability assertion about that fixed seed.

The standalone `driver.py` first takes a short rank scan from the
singleton and complement marginal bounds, then runs the planned
number of full two-sided rounds with triple windows. The number of
rounds is picked *before* any calls: the entire round uses at most
\(\lceil 7n/3\rceil+4\) calls since the table in every triple is
memoized. For small budgets it falls back to the complete single
windowed solve with preselected widths. That variant is also accessible
with `./run.sh --empty-windows`. The rank order is an initialization
heuristic, not a promise that the true hidden parts fit in the windows.

### Synthetic check of the guarantees

Run `PYTHONDONTWRITEBYTECODE=1 python3 theory/algorithm/check_theory.py`
from the submission directory. The script constructs three hidden
blocks of four permuted variables. Each has internal graph edges of
weight 4 and signed modular biases. A residual scaled by \(\lambda\)
adds dense heterogeneous crossing edges and a high-order submodular
term \(\frac12(|T|/n-\mathbf 1[T=V])\); all endpoints remain balanced.
The script enumerates all \(2^{12}\) values for an independent optimum
and runs the value-only coarsener with cap 4 on one window, 256 seeds
per \(\lambda\). It checks the deterministic envelope bounds on every
trial and the two-sided inequality from a fixed interior set.

| \(\lambda\) | exact partitions / 256 | mean EO calls | mean gap | mean defect | bound (1) |
|---:|---:|---:|---:|---:|---:|
| 0 | 256 | 94.477 | 0 | 0 | 0 |
| 0.02 | 231 | 93.984 | 0.840898 | 4.961003 | 11.086667 |
| 0.10 | 160 | 90.953 | 3.496094 | 22.470312 | 55.433333 |
| 0.50 | 38 | 84.805 | 7.084961 | 69.443685 | 277.166667 |
| 1.00 | 7 | 82.199 | 3.0 | 107.414062 | 554.333333 |

At \(\lambda=0.10\), for example, the observed next gap of the
two-sided round was 14.7 and its bound (2) was 31.820833. The
certificate is conservative, and at high noise the gap is not
monotone with \(\lambda\) because the optimum itself can change.
The declining exact-partition count illustrates contamination
rather than any violation of the deterministic certificate.

### Budgeted protocol experiments

The standalone solver finished all 12 sample cases without errors
in `python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm`.
Examples: `sam-grap-n192-t00` used 862/1152 calls with smoothed-log error
0.5987; `sam-logd-n240-m01` used 1632/2880 with error 0.6447.
The empty-seeded variant also finished all 12, but had error 1.0000 on
all of them: there may be no profitable move within any triple at an
endpoint. The full-side defect may still be large after moving the
seed into the interior. This is exactly the additive correction in
(2); small window size is a query saving, not a promise of a small
error floor.

The main program uses `sided_round` from the same module. In
`solve.py`, `envelope_move` has the full addition and deletion
sides; a small number of windows of size three are placed around
weak current marginal signs, and singleton windows cover the
rest. The primary marginal rounds in `centered_sweep`,
`dense_search`, and `acquire` call it with the star of singleton
differences already cached. `theory_step` also runs a reduced
active-band version and scores the combined flip as an additional
candidate. In the symmetric nonlinear branch, `row_coarsen` uses
`defect_pair` itself to seed the interaction-row search. This last
operation is a heuristic extension, not the exact small-block
decomposition guarantee.

The solver can also probe along a marginal rank, build local cut
surrogates, or infer tentative coverage supports to start or
supplement envelope rounds. The weakest links in (2) for the
benchmark are large cross-window variation and the possibility of
multiple widely separated promising basins. The extra proposals
are checked by the original oracle; their use cannot invalidate
the bound for a completed round, but there is no global \(6n\)- or
\(12n\)-query error guarantee for the entire search.

In public test 11 the integrated program scored 41.1/100 with
48/48 valid cases; its `graph_cut` error was 0.703 times the strong
reference error and its `hypergraph_cut` error was 1.23 times the
reference. On the 12 samples the integrated program had \(E=0.2534\)
and 68.6/100. Running the same program with `SFM_NO_ENVELOPE=1`
gave the same final sample objectives at those two budgets, e.g.
the moderate log-det case was exact with 2716 rather than 2847
queries; the moderate graph case was exact with 2795 rather than
2867. Thus the nominally better bound from allowing a few grouped
moves did not improve those final outputs: their incumbent ranks
and subsequent search already supplied the useful moves or the
cross-window correction was too large. The theoretical prediction
was tested directly on the synthetic cases above. The ablation
is not a statistically significant public-set claim.

The selected budget allocation in test 16 used the defect-seeded
row search for tight-budget coverage and kept support discovery for
moderate-budget coverage. It obtained 45.8/100 and 48/48 valid cases,
with coverage error 1.51 times the strong reference instead of 2.16
in test 11. The row search's tight coverage sample
`sam-cove-n192-t00` improved from error 1.0000 to 0.3032 at the same
1152-query budget. Support discovery still found the exact moderate
coverage sample. This tradeoff concerns how to find the anchor and
the scope of the moves, not a change to the theorem's guarantee.

## 7. Formal scope

The formal project uses `Finset (Fin n)`, genuine submodularity,
and an exact-depth `DetQueryTree`. It checks the mass telescope,
nonnegativity and refinement of every zero-defect partition along
the positive merge trace through the finest terminal partition, the envelope
bound, the exact query count and comparator gap of the finishing
tree, and (2) for the actual query-tree composition that translates
and scores both minors. The robust randomized contamination argument
and the two binary-search budgets are supplied in full above; they
are not claimed as verified by the Lean checker.
