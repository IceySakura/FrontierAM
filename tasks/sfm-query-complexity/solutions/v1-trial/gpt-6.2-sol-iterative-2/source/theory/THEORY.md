# A randomized value-query lower bound for exact SFM

## Result and model

Let \(n\ge 2\), \(m=\lfloor n/2\rfloor\), \(B=n+1\), \(K=2B\), and \(M_n=K^m\). There is a family of normalized integer submodular functions on \(2^{[n]}\) with values in \([-M_n,M_n]\) for which the worst-case query complexity of exact minimization with per-input success probability at least \(2/3\) is
\[
\Omega(n\log\log n).
\]
The bound applies to exact-real value queries, arbitrary subsets, full adaptivity and unrestricted auxiliary computation. In particular the algorithm can know the family, its value bound, and the public pairing described below. The constructed instance need not satisfy \(f([n])=0\); that additional promise belongs to the separate experimental task. Exactness is required; no claim for fixed positive approximation error or polynomial \(M\) is made.

More precisely, use natural logarithms and let \(c>0,m_0\ge 3\) be absolute constants in the LeadingOnes lower bound stated below. For every \(n\) with \(m\ge m_0\), if a solver uses at most \(q\) queries, then
\[
c\,m\ln\ln m\ \le\ \tfrac32(3q+1)+m .
\tag{1}
\]
The same implication holds if \(q\) bounds the expected query count separately on every input. Thus (1) is meaningful even when no tail bound on the query count is assumed. For example, for all sufficiently large \(n\) the lower bound is at least \((c/54)n\ln\ln n\), with no dependence on value magnitudes beyond the explicit range \(M_n\).

## External input: permuted LeadingOnes

For \(z\in\{0,1\}^m\) and a permutation \(\pi\) of \([m]\), the oracle on a binary string \(x\) returns
\[
L_{z,\pi}(x)=\max\{k: 0\le k\le m,\ \ x_{\pi(j)}=z_{\pi(j)}\text{ for every }1\le j\le k\}.
\]
An external result used here is **Theorem 5.1** of P. Afshani, M. Agrawal, B. Doerr, C. Doerr, K. G. Larsen and K. Mehlhorn, *The Query Complexity of a Permutation-Based Variant of Mastermind*, [arXiv:1812.08480v1](https://arxiv.org/abs/1812.08480v1), [Discrete Applied Mathematics, doi:10.1016/j.dam.2019.01.007](https://doi.org/10.1016/j.dam.2019.01.007). It lower bounds the worst-input expected query count of a randomized strategy that identifies **both** \(z,\pi\) with certainty by \(c m\ln\ln m\), for every \(m\ge m_0\). Queries are unrestricted binary strings, and the model allows fully adaptive strategies and does not charge their auxiliary computation. Their hard distribution, with \(\pi\) uniform and \(z_{\pi(j)}=j\bmod 2\), is a subset of the inputs to the reduction here. No part of their potential-function proof is used separately.

We need a consequence for bounded-error recovery of \(z\) *alone*. Let such a strategy succeed with probability at least \(2/3\) on each \((z,\pi)\) and use at most \(Q\) queries in expectation on each input. Run fresh independent attempts, verifying each returned \(x\) by checking \(L_{z,\pi}(x)=m\). The probability of needing attempt \(i\) is at most \((1/3)^{i-1}\); its cost, given that it is needed, has expectation at most \(Q+1\), since it uses fresh randomness. The expected cost up to acceptance is at most \(\tfrac32(Q+1)\), whether or not cost and success within an attempt are correlated. Once \(z\) is verified, flip just bit \(i\) in \(z\), for each \(i\in[m]\). The reply is \(\pi^{-1}(i)-1\), so these \(m\) extra queries recover \(\pi\). This gives an always-correct, almost surely terminating strategy in the cited model. Consequently
\[
c m\ln\ln m\le \tfrac32(Q+1)+m .
\tag{2}
\]
In particular the theorem for identifying a permutation is **not** assumed to be a theorem about finding a string without this argument.

## Paired submodular functions

Use public, disjoint pairs \(\{u_{i,0},u_{i,1}\}\) for \(i\in[m]\); leave the unpaired element, if any, free. The secret order of the pairs is \(\pi(1),\ldots,\pi(m)\). In pair \(i\) let \(a_i=u_{i,z_i}\) be its desired element and \(b_i=u_{i,1-z_i}\) its other element. Say \(S\) matches a pair if it contains \(a_i\) and not \(b_i\).

For an ordered list of \(t\) remaining pairs define a function \(F\) recursively, starting with \(F=0\) for the empty list. At the first pair \((a,b)\), let \(g\) denote the function for the remaining \(t-1\) pairs, \(D=K^{t-1}\), and \(T=S\setminus\{a,b\}\). Define
\[
\begin{array}{c|c|l}
\text{state }(\mathbf{1}_{a\in S},\mathbf{1}_{b\in S}) & &F(S) \\ \hline
00 && B D+D|T|\\
01 && 2B D\\
10 && g(T)\\
11 && B D-D|T| .
\end{array}
\tag{3}
\]
The cardinality here includes any unpaired element. All four formulas are used; queries are not required to choose exactly one element per pair. This construction uses the general idea of a recursive gate from CGJS22, §2, but (3) and the three-probe simulation below are proved here. In particular we do not use their deterministic adversary and do not assume that hitting an isolated random pair requires many queries.

**Range and minimum.** Since \(B>n\), each nonmatching value is a positive integer between \(D\) and \(K D\). By induction \(0\le g\le D\); hence \(0\le F\le K^t\) and all values are integral. A set has \(F(S)=0\) exactly when it matches every pair, since at a matching pair the recursion removes its members without affecting any other pair. In particular \(\{a_i:i\in[m]\}\) attains zero. The unpaired element can be present or absent at a minimum. Write \(F_{z,\pi}\) for the full function. Its value at the empty set is the public constant \(B K^{m-1}\), so set
\[
f_{z,\pi}(S)=F_{z,\pi}(S)-B K^{m-1}.
\]
This normalizes the empty set and preserves minimizers and integrality, with \(|f_{z,\pi}(S)|\le M_n\).

**Submodularity.** We prove the assertion by induction on \(t\). The zero function is submodular. For the induction step write \(h_e(T)\) for the four rows of (3), and order the two-bit states coordinatewise. Each \(h_e\) is submodular in \(T\): three are modular, and the fourth is \(g\).
For any \(X\subseteq Y\), the increment of \(g\) from \(X\) to \(Y\) lies between \(-D(|Y|-|X|)\) and \(D(|Y|-|X|)\). If \(X=Y\) this is equality; otherwise \(|Y|-|X|\ge 1\) and this follows from \(0\le g\le D\). The four rows therefore have increments antitone in the state: the \(00\) increment is \(D(|Y|-|X|)\), it bounds both middle increments from above, and the \(11\) increment \(-D(|Y|-|X|)\) bounds both from below.

Now take any two subsets with states \(e,e'\) and tails \(X,Y\). If the states are comparable, exchange the subsets if needed so \(e\le e'\). Antitonicity followed by submodularity of \(h_{e'}\) gives
\[
h_e(X)-h_e(X\cap Y)
\ \ge\ h_{e'}(X)-h_{e'}(X\cap Y)
\ \ge\ h_{e'}(X\cup Y)-h_{e'}(Y).
\]
These are the desired four terms since the states of intersection and union are \(e\) and \(e'\). In the incomparable case use \(e=10,e'=01\), by exchange if necessary. Their sum is \(g(X)+2BD\), while the union and intersection values add to \(2BD-D(|X\cup Y|-|X\cap Y|)\). The inequality follows from \(g\ge 0\) and \(|X\cup Y|\ge |X\cap Y|\). This covers all pairs of subsets. Subtracting the normalization constant preserves submodularity.

## Three ordinary queries simulate any subset query

Given \(S\), build three binary strings using the public pairs. At a pair with exactly one member in \(S\), all three strings give the index (0 or 1) of that member. At any other pair, \(x^0\) puts 0 and \(x^1\) puts 1. The third string \(x^\diamond\) puts 0 at a pair with neither member in \(S\) and 1 at a pair with both. Query the three strings and denote the scores \(p_0,p_1,p_\diamond\).

Let \(p=\min(p_0,p_1)\). Every pair before position \(p+1\) must match \(S\): two different bits cannot both be right, so it is a singleton pair with the right bit. Conversely a matching pair passes in both strings. If \(p=m\), return raw value 0. Otherwise the first nonmatching pair is at position \(p+1\). There are two cases.

1. If \(p_0=p_1\), both strings fail at this pair, so it is a wrong singleton, state \(01\).
2. If \(p_0\ne p_1\), one string fails and one passes, so this pair is empty or full. The test \(p_\diamond=p\) says the third string chose the failing bit there. It cannot fail earlier because the earlier pairs match in all three strings. Therefore the pair is empty exactly when \((p_\diamond=p)\) and \((p_0=p)\) have the same truth value. Otherwise it is full.

All first \(p\) pairs have been removed by passing through matching cases of (3); each of those pairs contributed one element to \(|S|\). If the first nonmatching pair is empty, its tail has size \(|S|-p\); if full, the tail size is \(|S|-p-2\). Its scale is \(D=K^{m-p-1}\). Thus (3) determines the exact raw \(F_{z,\pi}(S)\) with only public arithmetic and the three scores, without knowing \(\pi\) or \(z\). Subtract \(BK^{m-1}\) to answer the normalized oracle query. This simulation remains valid for every adaptive query and does not leak any information to the simulated solver beyond its exact requested value. Its cost is exactly three ordinary score queries (batchable in one round). The bit strings and \(|S|\) can be computed by a scan of the ground set; the \(m+1\) powers of \(K\) can be precomputed once, taking at most \(m\) multiplications. The extra arithmetic per oracle simulation is \(O(n)\) in the exact RAM, independent of \(M_n\) except for the integer word sizes, which are \(O(n\log n)\) bits.

## Transfer and comparisons

Given an SFM solver, keep its internal random choices and simulate each query with the preceding construction. A minimizing output chooses the correct singleton in every pair, so reading the right member of each singleton returns \(z\). For other outputs decode by declaring bit 1 exactly when the 1-member is present; nothing is required of those outputs. Thus for every \((z,\pi)\) recovery succeeds with probability at least \(2/3\). The query count is at most \(3q\), including in worst-input expectation if \(q\) is an expectation. Substitute \(Q=3q\) in (2) to obtain (1). This argument holds for all \(n\), including odd \(n\); the asymptotic estimate follows from \(m\ge n/3\) for \(n\ge 2\), \(\ln\ln m\ge \tfrac12\ln\ln n\) for all sufficiently large \(n\), and absorption of the linear and constant terms as \(\ln\ln m\to\infty\).

For the bounded-depth case, fixing a solver's random choices gives a deterministic tree. On the hard family the query, reply and output alphabets are finite, so the restriction to that alphabet yields a distribution on finitely many depth-\(q\) trees, even if the solver originally had continuous random choices. One can extend such trees arbitrarily to other real replies and pad early stops with ignored queries. This is the decision-tree model in the Lean formalization. It verifies (1) for a worst-case cap, with (2) as the documented external premise, and proves the submodular construction and exact oracle simulation internally. The worst-input expected-budget extension follows from the restart calculation above.

| Reference | A: assumptions and coverage | B: value queries | C: auxiliary time, adaptivity and randomness |
| --- | --- | --- | --- |
| Ene–Nguyen, [arXiv:2610.25403v2](https://arxiv.org/abs/2610.25403v2), Thm. 1 (`EN26-T1`) | They solve arbitrary real submodular functions; the hard integer family here is contained in that class. | Their \(O(n^2\log n)\) exact upper bound does not match (1). No improvement of their upper bound is claimed. | Their randomized algorithm succeeds with high probability in strong polynomial time, with \(O(n^3\log^{O(1)}n)\) auxiliary arithmetic. Their deterministic variant has the same query bound and \(O(n^{\omega+1}\log^{O(1)}n)\) auxiliary arithmetic. Our lower bound has no time or round restriction. |
| Chakrabarty–Graur–Jiang–Sidford, [arXiv:2207.04342](https://arxiv.org/abs/2207.04342), Thm. 1.1 (`CGJS22-T1.1`) | Both are worst-case exact SFM bounds on real inputs; the hard instances can be integers of nonpolynomial magnitude. Here the public pairs are known, and the upper bound on magnitude is \((2n+2)^{\lfloor n/2\rfloor}\). | Their \(\tfrac n2\log_2(n/4)=\Omega(n\log n)\) deterministic lower bound is stronger for deterministic solvers. This \(\Omega(n\log\log n)\) lower bound applies to randomized solvers and exceeds the previously cited randomized \(\Omega(n)\) bound. | Both allow unbounded computation and full adaptivity. Here success is per-input \(2/3\) (or larger), rather than deterministic correctness. The first failure index can be learned cheaply at some inputs; the hardness is in recovering all the bits with the order hidden. |
| Axelrod–Liu–Sidford, [arXiv:1909.00171](https://arxiv.org/abs/1909.00171), Thm. 1 (`ALS20-T1`) | Their domain is range \([-1,1]\) and expected additive error \(\varepsilon>0\); our statement is exact. | Their \(\tilde O(n/\varepsilon^2)\) approximate upper bound (and \(\tilde O(nM^2)\) pseudopolynomial exact consequence on integer range) addresses another regime. Our range bound is exponential in \(O(n\log n)\), and we claim no improvement of the approximate \(\varepsilon\)-dependence. | They give a randomized approximation algorithm with an expectation guarantee. Our lower bound is for exact successful outputs, with no computational restriction and no restriction on adaptive rounds. |

This is a randomized superlinear query lower bound, item (i) of the improvement band. It does not assert \(n^{1+\delta}\) hardness, an optimal complexity, a matching upper bound for general SFM, or a lower bound under polynomial integer range. It does not follow from a parallel round lower bound and does not force the minimizer to be nontrivial as a constraint. The only external mathematical theorem used in the proof is the stated LeadingOnes theorem; the SFM reference results above are used for comparison only.

The source in `formal/` can be checked with `python3 /workspace/tools/lean_check.py`. The optional `verify_reduction.py` exhaustively tests (3), the decoder, and the submodular inequalities on small paired and odd-size grounds. The proof does not rely on the test.
