# A randomized value-query lower bound for exact SFM

## 1. Result

There are absolute constants \(c>0\) and \(m_0\ge4\) such that the following
holds. Let \(n\ge2\), \(m=\lfloor n/2\rfloor\), and suppose \(m\ge m_0\).
An algorithm that returns an exact minimizer with probability at least
\(2/3\) on **each** normalized real submodular function on \(n\) elements
cannot have a worst-case budget \(q\) with
\[
     3q < \tfrac{2c}{3}\,m\log_2\log_2 m-\tfrac23 m-1.             \tag{1}
\]
Queries are arbitrary subsets, answers are exact values, and adaptivity is
unrestricted. The lower bound applies to exact real RAM algorithms, even
with no bound on their auxiliary computation. For \(m<m_0\), (1) is not
asserted. In particular, the randomized worst-case query complexity is
\(\Omega(n\log\log n)\), not just \(\omega(n)\).

The hard real functions already lie in \([-1/2,1/2]\); this is a statement
about **exact** minimization, with no \(\varepsilon\) parameter. With
\(D=2(n+1)\), the same lower bound holds for exact integer-valued SFM on
\([-M,M]\) for every \(M\ge D^m/2\). We do not claim it for
\(M=\mathrm{poly}(n)\). There is no constraint on the returned subset
other than being a minimizer of the ordinary, unconstrained SFM problem.

## 2. External input: hidden permutation

Use the randomized lower-bound part of **Theorem 4** of P. Afshani,
M. Agrawal, B. Doerr, C. Doerr, K. G. Larsen and K. Mehlhorn,
*The Query Complexity of Finding a Hidden Permutation*, in
*Space-Efficient Data Structures, Streams, and Algorithms*, LNCS 8066
(2013), pp. 1--11, DOI
[10.1007/978-3-642-40273-9_1](https://doi.org/10.1007/978-3-642-40273-9_1);
full version [ECCC TR12-087, rev. 1](https://eccc.weizmann.ac.il/report/2012/087/revision/1/).
The theorem is also stated for unrestricted LeadingOnes in B. Doerr,
*Complexity Theory for Discrete Black-Box Optimization Heuristics*,
[arXiv:1801.02037](https://arxiv.org/abs/1801.02037), Theorem 21.
Here is the form we use. The unknowns are a binary string \(z\) on
\([m]\) and a permutation \(\pi\) of \([m]\). A query is any binary
string \(x\); the reply is
\[
       L_{z,\pi}(x)=\max\{k\in\{0,\ldots,m\}:
                x_{\pi(j)}=z_{\pi(j)}\ \text{for all }1\le j\le k\}.
\]
For some absolute \(c>0,m_0\ge4\), every zero-error randomized algorithm
recovering \((z,\pi)\) in this model has worst-input expected query
count at least \(c\,m\log_2\log_2 m\) when \(m\ge m_0\). No unbiased
mutation, nonadaptive-query, or time restriction is imposed. This use
only needs the zero-error expected-cost lower bound, not a lower
bound for Monte Carlo recovery of the string alone.

**Consequence, with its conversion proved here.** A randomized string
recovery algorithm of depth \(r\) and pointwise success probability at
least \(2/3\) satisfies
\[
       r\ \ge\ H_c(m):=\tfrac{2c}{3}m\log_2\log_2 m-\tfrac{2}{3}m-1.
                                                               \tag{2}
\]
Run independent trials, each with at most \(r\) queries, and check a
trial's answer \(x\) with one more query. The check \(L_{z,\pi}(x)=m\)
holds exactly for \(x=z\). For every input the expected number of
trials is at most \(3/2\), so the expected query count for finding \(z\)
is at most \(3(r+1)/2\). After the first successful trial, for each
\(i\in[m]\) query the string obtained by flipping only bit \(i\) of
\(z\). Its score plus one is \(\pi^{-1}(i)\); the \(m\) extra queries
recover \(\pi\) without error. Thus
\(c\,m\log_2\log_2 m\le 3(r+1)/2+m\), giving (2). In particular, it is
not necessary to assume that the hidden-permutation theorem demands
only \(z\) as its output.

Everything below is the SFM construction and reduction. Pair gates
are motivated by the recursion in Chakrabarty--Graur--Jiang--Sidford,
but no submodularity, hardness, or transcript bound for their
construction is invoked.

## 3. Submodular encoding

The public ground set has the \(m\) labeled pairs
\(\{(i,0),(i,1)\}\), \(i\in[m]\), and \(n-2m\) unused elements.
We may identify it with \(\{1,\ldots,n\}\) by a fixed bijection.
In the order \(\pi\) use the oriented pairs
\((p,d)=((i,z_i),(i,1-z_i))\), for \(i=\pi(1),\ldots,\pi(m)\).
The desired flag at a pair is \(10\) in the orientation \((p,d)\).
Set \(W=n+1\) and \(D=2W\). For a set \(S\) at a gate, let
\(T=S\setminus\{p,d\}\), \(t=|T|\).
The gate with continuation \(g:2^V\to[0,1]\) returns
\[
 \begin{array}{c|cccc}
    (\mathbf1_{p\in S},\mathbf1_{d\in S}) & 00 & 10 & 01 & 11 \\ \hline
    D\cdot G_{p,d,g}(S) & W+t & g(T) & 2W & W-t .
 \end{array}                                                     \tag{3}
\]
The last continuation is the all-zero function. Compose from last
gate to first, always on the same ground set but with the two current
items erased before a continuation call. Denote the result by \(F\).
The oracle supplied to SFM is \(f=F-1/2\).
For odd \(n\) the unused element can affect the count \(t\) at a failed
gate; no query or proof assumes it was absent. It is unconstrained at
the minimum. For even \(n\) there is no unused element.

**Submodularity of (3).** Write \(H_a\) for the unscaled branch
function of \(T\) at flags \(a\in\{00,10,01,11\}\).
Each branch is submodular in \(T\) if \(g\) is: the new branches
are modular or constant. For \(X\subseteq Y\), put \(b=|Y|-|X|\).
Then
\[
     -b\le g(Y)-g(X)\le b.
\]
For \(X=Y\) both sides are zero; otherwise \(b\ge1\) and
the inequality follows from \(0\le g\le1\).
Thus for any comparable flags \(a\le a'\) coordinatewise,
\[
   H_{a'}(Y)-H_{a'}(X)\le H_a(Y)-H_a(X).
\]
Indeed the \(00,11\) differences are \(b,-b\); \(01\) has
difference zero, and \(10\) has difference in \([-b,b]\).
For subsets with residuals \(A,B\) and comparable flags \(a\le a'\),
let \(I=A\cap B\). By branch submodularity at \(a'\) and the preceding
inequality for \(I\subseteq A\),
\[
   H_{a'}(A\cup B)+H_a(I)
   \le H_{a'}(B)+[H_{a'}(A)-H_{a'}(I)]+H_a(I)
   \le H_{a'}(B)+H_a(A).
\]
Erasing both gate elements commutes with both union and intersection.
The only incomparable flags are \(10,01\). For these the unscaled
sum at the union and intersection is
\(2W-|A\cup B|+|A\cap B|\le 2W\),
whereas the sum at the two inputs is \(2W+g(A)\ge2W\) when \(A\) is the
residual at \(10\). Division by the positive \(D\) preserves all
inequalities. This proves submodularity for all input pairs.

Since \(0\le t\le n=W-1\), the three bad branches take values in
\([1,D]\) before dividing. The good branch takes a value in \([0,1]\)
before dividing. Consequently \(0\le G\le1\), and \(G=0\) holds exactly
when the flags are \(10\) and \(g(T)=0\). Induction on the suffix of
gates now proves \(F\) submodular, \(0\le F\le1\), and
\[
            F(S)=0\quad\Longleftrightarrow\quad
         S\cap\{(i,0),(i,1)\}=\{(i,z_i)\}\quad\text{for all }i.
                                                               \tag{4}
\]
For the induction on (4), the pairs do not intersect, so erasing the
current pair does not change any later flags. Taking exactly the
desired items yields a zero, hence every exact minimizer yields \(z\).
The first gate at \(\emptyset\) returns \(W/D=1/2\), so \(f\) is
normalized. Multiplying by \(D^m\) gives integer values, since each
gate divides by \(D\), its bad-branch numerator is integral, the
terminal value is zero, and \(D\) is even. The resulting values have
absolute value at most \(D^m/2\). The scaling is public and does not
change the minimizers.

## 4. Simulating a full value query with three prefix queries

The simulation does not know \(z\) or \(\pi\). At a subset query \(S\)
of the SFM algorithm, form three binary completions \(x^0,x^E,x^H\).
If the pair at \(i\) has just one member in \(S\), all completions
set \(x_i\) to that member's bit. Otherwise \(x^0_i=0\).
The completion \(x^E\) changes this default to \(1\) on empty pairs
only, and \(x^H\) changes it to \(1\) on full pairs only.
Let \(a_0,a_E,a_H\) be their three scores and \(k=\min(a_0,a_E,a_H)\).

All three scores certify that the first \(k\) positions agree with
\(z\) in all three completions. A nonsingleton pair cannot have all
three completion bits equal. Thus the first \(k\) gates are good,
and if \(k=m\), \(F(S)=0\). If \(k<m\), at position \(k+1\)
the indices of scores that exceed \(k\) are exactly those whose
completion bit is correct there. The possibilities are:

| First bad pair | Which completion bits agree with one another | Test on scores |
| --- | --- | --- |
| Wrong singleton \(01\) | All three, and all are wrong | All three scores equal \(k\) |
| Empty \(00\) | Base and full agree, empty is opposite | Exactly one of \(a_0,a_E\) equals \(k\) |
| Full \(11\) | Base and empty agree, full is opposite | Exactly one of \(a_0,a_H\) equals \(k\) |

This distinguishes the failed flag without determining the identity
of the pair. The good prefix erased exactly \(k\) selected items.
Therefore the residual \(t\) at the failed gate is \(|S|-k\) on
the empty branch and \(|S|-k-2\) on the full branch. The wrong
singleton branch uses no cardinality. The correct value of \(F(S)\)
is the indicated unscaled numerator from (3) divided by \(D^{k+1}\).
Subtract \(1/2\) (and multiply by \(D^m\) in the integer variant)
to reproduce the exact SFM answer.

Thus for each fixed internal random outcome of an adaptive SFM
algorithm we can reproduce its transcript query by query. Its final
set decodes to a string by taking the chosen bit on singleton pairs
and zero otherwise. For an optimal set, (4) makes this string \(z\).
Using the same randomness gives pointwise string-recovery probability
at least \(2/3\); there is no conditioning on a favorable transcript.
The budget becomes \(r=3q\), giving (1) by (2). The three queries in a
simulation step need not be adaptive within that step. In an exact
RAM, the completions, cardinalities, and arithmetic use \(O(n)\)
operations per step with a publicly precomputed \(O(n)\) table of
powers of \(D\). The reduction needs no time bound on the SFM
algorithm. Padding a bounded-depth tree with ignored queries
preserves its output and justifies the fixed-depth formal model.
The hard family at a fixed size is finite. For a fixed depth, restrict
each deterministic random seed to the histories that can occur on this
family. There are finitely many possible such decision tables: both the
query and output sets are finite and only finitely many real replies
can occur on the family. Thus even a nonatomic source of random seeds
induces finite probability masses on the tables relevant to the
reduction. The transcript argument itself works with the original
randomness, without any restriction on the seed space.

The same simulation, verification and rank-recovery argument also
gives an expected-cost lower bound if the original algorithm has a
worst-input bound on expected cost: in repeated trials the expected
total cost is the expected single-trial cost divided by the success
probability, by independence across trials.

To see the asymptotic rate explicitly, \(n\le3m\), and for large
enough \(m\) one has \(m\ge m_0\) and \(H_c(m)\ge
(c/3)m\log_2\log_2 m\). For example it suffices that
\(\log_2\log_2 m\ge 5/c\). For \(n\ge 9\),
\(\log_2\log_2 m\ge\log_2\log_2 n-1\);
for \(n\ge16\) this is at least
\(\tfrac12\log_2\log_2 n\).
Thus for all sufficiently large \(n\) the budget satisfies
\(q\ge (c/54)n\log_2\log_2 n\).

## 5. Comparison and scope

| Reference and original setting | A: assumptions and coverage | B: value queries | C: time, randomness, adaptivity |
| --- | --- | --- | --- |
| `EN26-T1`, Ene--Nguyen, arXiv:2610.25403v2, Theorem 1 | Arbitrary real-valued submodular input, exact minimizer. Our lower bound is for that input class and already witnessed within normalized bounded reals. | Their upper bound is \(O(n^2\log n)\). Our lower bound (1) leaves a polynomial gap. | Their randomized strongly polynomial bound holds with high probability, with \(O(n^2\log n\cdot\mathrm{EO}+n^3\log^{O(1)} n)\) time; their deterministic variant has the same query bound. Our bound applies even with unbounded auxiliary computation and full adaptivity, and requires only \(2/3\) pointwise success. |
| `CGJS22-T1.1`, Chakrabarty--Graur--Jiang--Sidford, FOCS 2022, arXiv:2207.04342, Theorem 1.1 | Same general real-valued exact SFM class. Neither result needs a restricted output domain. Both allow rapidly growing integer range; ours explicitly uses \(M\ge [2(n+1)]^{\lfloor n/2\rfloor}/2\) for the integer consequence. | Their deterministic lower bound is \((n/2)\log_2(n/4)\), asymptotically stronger than (1) *on deterministic algorithms*. (1) improves the previously linear lower bound for randomized exact SFM. | Both permit full adaptivity and arbitrary extra computation. Their deterministically selected adversarial transcript is not used here. The randomized transfer uses exact answers even on subsets that do not choose one member per pair. A single randomly passed gate does not reveal the hidden string, and no estimate about the probability of passing the first gate is used. |
| `ALS20-T1`, Axelrod--Liu--Sidford, SODA 2020, arXiv:1909.00171, Theorem 1 | Bounded-real \(f:2^V\to[-1,1]\), expected additive error \(\varepsilon>0\). Our witness fits the same value range but demands exact optimality. | Their bound is \(\widetilde O(n/\varepsilon^2)\) (only polylogarithms in \(n,1/\varepsilon\)), not an exact bound independent of precision. The integer consequence is \(\widetilde O(nM^2)\), which does not contradict (1) for our \(M\). | Their method is randomized with adaptive queries and nearly linear time in its approximate query bound, not strongly polynomial in precision for exact input. Our result is a bounded-error exact lower bound without auxiliary-time restrictions. |

There is no claim of general optimality, of a polynomial exponent
improvement over linear, or of an \(\varepsilon\)-exponent bound.
This establishes the superlinear randomized alternative in part (i),
not the polynomial-exponent closure in part (b). Merely applying the
CGJS22 deterministic adversary to randomized queries would not give
this result: the new step here is the reduction from the
hidden-permutation problem, including the simulation of arbitrary
subset values. The ordinary minimizer, not a constrained nontrivial
minimizer, is used throughout.

## 6. Formalization

`formal/Theory/Proofs.lean` checks the gate inequality and range,
the minimizer characterization on actual `Finset (Fin n)` inputs,
the three-score decoder, the adaptive tree simulation, and the PMF
success transfer. It proves (1) for both the general and bounded-real
classes, the explicit eventual bound \((c/54)n\log_2\log_2 n\), and
the divergence of \(q(n)/n\). The external hypothesis `LOBudgetLower` is exactly
the bounded-error string-query lower bound (2) derived in Section 2
from the published hidden-permutation theorem. The formal proof
does not assume a lower bound for any submodular function.
