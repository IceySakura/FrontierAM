# An unbounded error ratio for the original single-sketch HSS reuse algorithm

## 1. Claim and scope

Use the perfect dyadic tree, the off-diagonal rank definition of
\(\mathcal S_{L,k}\), and \(E_{L,k}(A)=\min_{B\in\mathcal S_{L,k}}\|A-B\|_F^2\)
from the problem. In particular, the leaf size is \(2k\). Count an application
of \(A\) or \(A^\top\) to one vector as one query. Arithmetic is exact over
the reals, with Gaussian sampling and SVD as in the problem. Expectations
of nonnegative variables can be extended-real.

Here is an algorithm-specific negative result, not an
information-theoretic lower bound. It concerns the **original**
Levitt–Martinsson reuse algorithm at output rank \(r=k\), i.e., with
\(k\) null vectors used for each basis call (not the entire nullspace),
and the last, one-sided least-squares solve as published.

**Theorem 1 (false far block from reused samples).** Let \(k=1\), \(L\ge 2\),
\(N=2^{L+1}\), and let \(s\ge 3\) be any integer. Index coordinates from zero
and let \(e_j\) be the coordinate vectors. For \(0<\eta\le 1/128\), set
\[
A_\eta = e_0e_2^\top + \eta e_1e_3^\top .
\]
Let \(B\) be the original algorithm's output using two independent
\(N\times s\) standard Gaussian test matrices. Use the unpivoted QR convention
\(\texttt{col}(0,1)=e_0\) in the local coordinates, as obtained by taking the
first column of the identity QR completion of a zero sample. Let
\(H_0,H_1\) be the left and right root halves. Then
\[
E_{L,1}(A_\eta)=\eta^2,\qquad
\mathbb E\,\|B[H_0,H_1]\|_F^2
\ \ge\ \frac{\eta}{2^{32}s^2}.
\tag{1}
\]
The input block \(A_\eta[H_0,H_1]\) is *zero*. In particular, for every fixed
admissible oversampling constant (take \(s=\lceil Ck\rceil\ge 3\)) and every
\(L\ge 2\), the explicit family
\[
\eta=\eta_{L,s}=\frac{1}{2^{32}s^2(L+1)^2}
\]
has \(E_{L,1}>0\) and expected squared error ratio at least \((L+1)^2\).
In fact at **each** \(L\ge2\) the ratio is unbounded as \(\eta\downarrow0\),
for every finite \(s\ge3\), even if \(s\) is allowed to depend on \(L\).
This result only needs one target rank in the quantified problem; it does
not assert the same bound at every rank, for basis queries using the full
nullspace, or for over-ranked output followed by a separate recompression.

The algorithm uses exactly \(2s\) queries, all in one nonadaptive batch.
At rank one, a conservative bound for extra arithmetic is
\(2000Ns^2\) operations, including Gaussian draws and writing the factors
but not forming a dense output. Indeed, each non-root node works on two
rows with \(s\) entries, builds two QR factorizations of \(s\times2\)
matrices (at most two Householder reflectors each, even if their action
on a full \(s\times s\) identity is computed), and uses at most two small
least-squares solves, two vector normalizations, and the products in
Section 2. Fewer than \(1000s^2\) operations suffice at each node,
including the root, using two-by-two Gram inversion when the rows are
independent and a rank-one formula otherwise. There are \(N-1\) nodes,
and \(2Ns\) random entries. All tests, zero branches and QR conventions
may be taken deterministic given the sampled data.

## 2. Source algorithm

The algorithm used here is J. Levitt and P.-G. Martinsson,
*Linear-complexity black-box randomized compression of rank-structured
matrices*, SIAM J. Sci. Comput. 46(3) (2024), A1747–A1763, Algorithm 3.1
(arXiv:2205.02990, pseudocode “Compressing an HBS matrix,” and basis/null
conventions in the preliminaries). Precisely, it takes Gaussian
\(\Omega,\Psi\) and receives \(Y=A\Omega,\ Z=A^\top\Psi\). At a non-root
node \(\tau\), initially on its two physical leaf rows and subsequently
on the two scalar rows returned by its children, it has
\(\Omega_\tau,\Psi_\tau,Y_\tau,Z_\tau\in\mathbb R^{2\times s}\).
It takes unit vectors \(p_\tau\in\ker\Omega_\tau,\ q_\tau\in\ker\Psi_\tau\)
and takes \(u_\tau,v_\tau\in\mathbb R^2\) to be unit bases of
\(Y_\tau p_\tau,Z_\tau q_\tau\), respectively. The \(\texttt{null}\) call
uses only the local test matrix; the paper's QR recipe takes the last
column of the full QR factor. Our estimates don't need that particular
choice of unit null vector. Write \(P_u=u_\tau u_\tau^\top\) and
\(P_v=v_\tau v_\tau^\top\). The algorithm stores a diagonal discrepancy
and passes the following rows to the parent:
\[
\begin{split}
D_\tau &=(I-P_u)Y_\tau\Omega_\tau^\dagger+
  P_u\big((I-P_v) Z_\tau\Psi_\tau^\dagger\big)^\top,\\
\omega_\tau^+&=v_\tau^\top\Omega_\tau,&
y_\tau^+&=u_\tau^\top(Y_\tau-D_\tau\Omega_\tau),\\
\psi_\tau^+&=u_\tau^\top\Psi_\tau,&
z_\tau^+&=v_\tau^\top(Z_\tau-D_\tau^\top\Psi_\tau).
\end{split}
\tag{2}
\]
At the root, the output core is \(D^{(0)}=Y_{\rm root}
\Omega_{\rm root}^{\dagger}\). The factors \(u,v,D\) at other nodes
are used in the telescoping representation. This prescription gives a
member of \(\mathcal S_{L,1}\) even off the exact-rank model. Almost-sure
statements below do not require conventions for a singular root solve.

The source's exact-recovery argument concerns inputs having the required
rank bounds. Neither that proof nor any approximation bound from the
source is assumed here. Equations (2) and the root rule specify the
algorithm being analyzed. All the estimates below are for the original
single-view algorithm on *nonzero-error* inputs.

## 3. Proof of Theorem 1

**Comparator error.** The matrix \(e_0e_2^\top\) belongs to
\(\mathcal S_{L,1}\); every submatrix has rank at most one. Thus \(E\le\eta^2\).
On the leaf pair \(I=\{0,1\}, J=\{2,3\}\), if \(B'\in\mathcal S_{L,1}\),
the \(2\times2\) matrix \(B'[I,J]\) has rank at most one. For a unit vector
in its kernel,
\(\| \operatorname{diag}(1,\eta)-B'[I,J]\|_F^2\) is at least the squared
norm of its action on that vector, hence at least \(\eta^2\).

**A column basis with a large discarded signal.** Write \(a,b\) for
the two rows of \(\Omega_J\), in order. At \(I\),
\(Y_I=[a;\eta b]\) (semicolon stacks rows) and \(Z_I=0\). Consequently
\(v_I=e_0\) and \(u_I^\top D_I=0\) by (2). At \(J\), for
\(G=\Psi[0,:]q_J,\ H=\Psi[1,:]q_J\), the local column sample is
\[
Z_Jq_J=(G,\eta H)^\top .
\]
Conditionally on the two rows \(\Psi_J\), \(G,H\) are independent
standard normals since \(q_J\) is a local unit vector and the two rows
of \(\Psi_I\) are independent standard Gaussian vectors. Define
\[
\mathcal V=\{|G|\le\eta,\ 1\le H\le 2\}.
\]
The standard normal density exceeds \(1/32\) throughout \([-2,2]\)
(use \(e^2<8\) and \(\sqrt{2\pi}<3\)). Integrating over the two intervals
gives \(\mathbb P(\mathcal V)\ge \eta/512\).
On this event, \(v_J\) is a normalized multiple of \((G,\eta H)\)
and its second coordinate has absolute value at least \(1/\sqrt2\).
Thus, perpendicular to \(v_J\) there is a large component of the first
physical coordinate of \(J\). This event only involves \(\Psi\),
independently of \(\Omega\).

**A component surviving compression.** Let \(P=I\cup J\) be the
leftmost node immediately above the leaves. It is not the root. Its
test matrix and the first row of its response matrix satisfy
\[
\Omega_P=[v_I^\top\Omega_I;\ v_J^\top\Omega_J],
\qquad (Y_P)_{0,:}=u_I^\top[a;\eta b].
\tag{3}
\]
The latter identity uses \(u_I^\top D_I=0\); the second response row
may be arbitrary. On \(\mathcal V\) fix \(\Psi\). Put
\(w=v_J^\top\Omega_J,\ t=v_J^{\perp\,\top}\Omega_J\), with \(v_J^\perp\)
any of the two unit perpendiculars. By Gaussian orthogonal invariance,
conditional on \(\Psi\), \(w,t\) are independent standard Gaussian rows,
also independent of \(\Omega_I\). Write \(a=\alpha w+\beta t\) with
\(|\beta|\ge 1/\sqrt2\). Conditional on \(\Omega_I,w\), both \(p_I,p_P\)
are fixed unit vectors; \(\Omega_P\) has full row rank almost surely
since its two rows are independent standard Gaussian rows. Each of
\(a p_I,a p_P\) is normal with variance \(\beta^2\ge1/2\); they need not
be independent. Their densities are bounded by 1, so each has
probability at most \(1/4\) of absolute value less than \(1/8\).

Unconditionally over \(\Omega_I,w,t\) with \(\Psi\) still fixed,
\(b p_I\) has second moment 1, since \(b\) is independent of the local
test \(\Omega_I\). Also \(b p_P\) has second moment at most 1: conditional
on \(\Omega_I,w\), its \(w\)-component vanishes and its \(t\)-coefficient
has magnitude at most 1. Each has probability at most \(1/16\) of
absolute value exceeding 4, by Markov's inequality. Hence with
conditional probability at least \(3/8\) the event
\[
\mathcal W=\{|a p_I|,|a p_P|\ge 1/8,\ |b p_I|,|b p_P|\le 4\}
\]
holds. On \(\mathcal V\cap\mathcal W\), the first coordinate of \(u_I\)
has magnitude at least \(1/2\), by normalizing
\((a p_I,\eta b p_I)\) and using \(4\eta\le 1/32\). Its second coordinate
has magnitude at most 1. Thus
\[
|(Y_P p_P)_0|\ \ge\ (1/2)(1/8)-4\eta\ \ge\ 1/32.
\]
The algorithm takes \(u_P\) as a unit basis of this nonzero vector.
Since \(\Omega_Pp_P=0\), the diagonal correction, including the part
using the transpose sketch, cannot change this sample:
\[
|y_P^+ p_P|=|u_P^\top Y_P p_P|=\|Y_P p_P\|_2\ge 1/32,
\qquad \omega_P^+p_P=0.
\tag{4}
\]
In particular \(y_P^+\) is not a genuine sketch of any scalar
multiple of \(\omega_P^+\). This is a discrepancy of the **coarse**
sketch, beyond the inability of the fine basis to contain all the
leaf exterior.

**Transmission to the root and absence of cancellation.** All leaf
response rows on both sides are zero outside \(I,J\). A subtree
disjoint from \(P\) receives zero responses and sends zero responses,
with \(D=0\) and both bases the first coordinate in its local
coordinates. At a non-root ancestor of \(P\), the incoming responses
have only their first rows potentially nonzero. Either the corresponding
nullified response is a nonzero multiple of \(e_0\), or the zero
convention chooses \(e_0\). Therefore both bases are \(e_0\) up to sign.
Both terms of \(D\) vanish, and the incoming first rows are transmitted
unchanged up to sign. This holds on every such ancestor, including
when some transpose response vanishes, so no further penalty depending
on \(L\) occurs.

The root receives \(\Omega_{\rm root}=[h;g],\ Y_{\rm root}=[y;0]\).
Here \(h=\omega_P^+\), \(y=y_P^+\) up to signs and \(h\ne0\) by
the full row rank of \(\Omega_P\). The right row \(g\) is precisely
the test row for the first physical coordinate of \(H_1\), an
independent standard Gaussian vector conditional on all sketches
in the left half. Because (4) witnesses a unit direction
orthogonal to \(h\), \(d=y-\operatorname{proj}_{h} y\) satisfies
\(\|d\|_2\ge1/32\). The least-squares coefficient \(D^{(0)}_{01}\)
for \(g\) in the first root response is found by first eliminating
the \(h\)-component, and equals
\[
\theta=\frac{\langle d,g_\perp\rangle}{\|g_\perp\|^2},
\qquad g_\perp=g-\operatorname{proj}_h g .
\tag{5}
\]
This follows by minimizing \(\|d-\theta g_\perp\|^2\);
the row rank is two almost surely. In an orthonormal basis of
\(h^\perp\) starting in the direction of \(d\), \(g_\perp\) has
\(m=s-1\) independent standard normal coordinates \(g_j'\).
By exchangeability and \(\sum_j(g_j')^2=\|g_\perp\|^2\),
\[
\mathbb E[\theta^2\mid h,y]
=\frac{\|d\|^2}{m}\,\mathbb E[1/\|g_\perp\|^2]
\ \ge\ \frac{\|d\|^2}{m^2}.
\tag{6}
\]
The last step uses \(\mathbb E\|g_\perp\|^2=m\) and either convexity
or Cauchy–Schwarz (the inequality also holds for infinite inverse
moment). The same inequality holds conditioning on all left-half
sketch data. The use of this independent right row does not require
any independence of the adaptively produced \(h,y\) from the inputs
on their *own* half.

Only \(D^{(0)}\) contributes across the root halves: all other \(D\)'s
have support inside individual halves. Its \((0,1)\) scalar is
lifted by a unit row basis in \(H_0\) and a unit column basis in \(H_1\);
the lifted vectors are unit by composition of the nested
orthonormal factors. Thus \(\|B[H_0,H_1]\|_F^2=\theta^2\), with
no possible cancellation. The probability of \(\mathcal V\cap\mathcal W\)
is at least \(3\eta/(8\cdot512)\). Equations (4)–(6) give
\[
\mathbb E\|B[H_0,H_1]\|_F^2
\ge \frac{3\eta}{2^{22}(s-1)^2},
\]
which is slightly stronger than (1). The normal-law facts used here follow directly
from the density proportional to \(\exp(-\|x\|^2/2)\), orthogonal
change of variables, and the mean-zero and unit-variance integrals
of the standard normal. No inverse-Wishart formula or assumption
of independence across the reused levels is used.

**Equivalent estimates used in the formal proof.** The checked
constant in (1) follows from the following bounds, which avoid an
inverse-moment calculation. With \(p_I\) fixed by \(\Omega_I\), first
retain \(w\) with \(|wp_I|\le2\) (probability at least \(3/4\)).
Conditional on such \(w\), require \(|tp_I|\le2,\ |tp_P|\le4\) and
the two small-ball exclusions for \(a p_I,a p_P\). The four failure
probabilities are bounded by \(1/4,1/16,1/4,1/4\), respectively.
This suffices for \(\mathcal W\), since both coefficients in the
rotation of \(b\) are at most one in magnitude, and \(wp_P=0\).
Thus the conditional mass of \(\mathcal W\) is at least
\((3/4)(3/16)\ge1/8\), even with \(\Omega_I\) fixed. At the root,
\(\langle g,d\rangle/\|d\|\) is standard normal and \(\mathbb E\|g\|^2=s\).
With probability at least \(1/4\) both
\(|\langle g,d\rangle|\ge\|d\|/4\) and \(\|g\|^2\le4s\) hold
(small-ball failure at most \(1/2\), norm failure at most \(1/4\)).
The nonzero numerator then gives
\(|\theta|\ge \|d\|/(16s)\ge 1/(512s)\) by (5). The three
lower bounds multiply to
\((\eta/512)(1/8)/(2^{20}s^2)=\eta/(2^{32}s^2)\).

**What depends on reuse.** The small signal event \(\mathcal V\) is
possible because the original basis call uses just one null vector
even when \(s\) is very large. The error being charged in (1) is
*not* the tail or projection error at that call, which takes place
entirely within \(H_0\). For the *same realized bases* at every
level, exact compression of \(A_\eta\) to the two root coordinates
would have zero cross-half entries. Every diagonal discrepancy
subtraction is also local to a half. A fresh, genuine sketch of the
true compressed root matrix would solve to that matrix when the
root test has full row rank, and would produce no far-block error.
The far block proved above is from fitting the unresolved component
of a reused response to an independent but unrelated column at
the root.

## 4. Reference comparison and limitations

All error factors here are for **squared** Frobenius loss at the
*same* rank and dyadic tree. The relevant baseline is Amsel, Chen,
Duman Keles, Halikias, Musco, Musco and Persson,
*Quasi-optimal Hierarchically Semi-separable Matrix Approximation*,
SIMAX 47(2) (2026), 586–621, arXiv:2505.16937, Theorems 13 and 6.
The explicit-access benchmark is also Y. Fang, *Depth-independent
approximation at fixed hierarchically semiseparable rank*,
Zenodo v. 2026-11-27, doi:10.5281/zenodo.24596345, as specified in the
task. These reference results are used for comparison only, not as
lemmas in the proof.

| Axis | This result about the original algorithm | AMSEL26-T13 |
|---|---|---|
| A: model / coverage | Exact-real matvec and rmatvec. Explicit nonsymmetric counterexamples, \(k=1\), every \(L\ge2\), all integer \(s\ge3\). Not an all-input upper bound. | Same oracle/arithmetic model. All real \(A\), \(k,L\ge1\); per-sketch width \(s_{\rm ref}\ge3k+2\). |
| B: queries / error | \(2s\), independent of \(L\); for \(s=\lceil Ck\rceil\ge3\) at \(k=1\), expected ratio \(\ge(L+1)^2\) on the specified family, and unbounded at fixed \(L\). | Four width-\(s_{\rm ref}\) batches per level plus a root solve using \(O(s_{\rm ref})\) queries. At \(s_{\rm ref}=5k\), \(O(kL)\) queries and expected squared factor \(C_{\rm ref}L\) for an absolute constant. In particular its guarantee applies to all the matrices here. |
| C: work / rounds | At most \(2000Ns^2\) extra operations at \(k=1\), one nonadaptive query round, \(L\) bottom-up local algebra stages. Independent nodes at a level can be processed in parallel. | \(O(Nks_{\rm ref}L+Ns_{\rm ref}^2)\) extra work; fresh query batches for bases and discrepancies at each successive level, i.e. \(O(L)\) adaptive rounds, with within-level parallelism. |

With explicit input, AMSEL26-T6 guarantees \(2L\) (or \(2L-1\) with
paired treatment at the root) and uses \(O(N^2k)\) work. Fang gives
\(\min(2L-1,2(k+1)+\delta)\) for \(0<\delta\le1\), with explicit
deterministic polynomial-time computation; at \(k=1\) the latter
factor is at most \(4+\delta\). These two algorithms have no black-box
query-round guarantee, since they are given the matrix. At rank one
they have better error guarantees than LM even at a fixed depth;
the present bound concerns the cost of the particular nonadaptive
reuse prescription, not the sharpness of either explicit algorithm.
There is no claim of optimality, matching lower bounds, or a
closure of OP-00176 or OP-00177. In particular, modifying the
information used to select bases or replacing the final regression
could avoid this construction.

## 5. Lean formalization

`Theory.Model` defines the dyadic rank constraints, the actual matrix
input and squared Frobenius loss, the two-sided elimination formula,
and the far block produced by the active two-leaf packet. The law of
that packet suffices for all depths: the check includes the axial
transmission identity from Section 3, and unused zero subtrees furnish
only the one independent forward test row at the root. For basis
normalization the code takes the sample divided by its norm when the
second coordinate is nonzero and \(e_0\) in the axial case. This is a
choice of sign of the QR basis for nonzero samples, and the stated
zero convention otherwise. The source algorithm leaves this sign
free. The Gaussian lower bound uses only a measurable local unit null
selector, so includes the QR choice. Root regression is represented by
(5), which agrees with the root solve on its probability-one domain.
`Theory.GaussianAux` proves the ordinary Gaussian probability estimates
from Mathlib's distribution and orthogonal-invariance theorems.
`HSSApprox.reuse_far_risk` in `Theory.Proofs` proves both assertions
in (1) without a hypothesis on the probability of a sketch event.
