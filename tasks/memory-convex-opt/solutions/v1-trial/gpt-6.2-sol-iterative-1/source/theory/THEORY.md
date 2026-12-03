# A subquadratic-memory obstruction with fixed strong convexity

## 1. Results and scope

Write \(\mathcal S_d(\mu)\) for the subclass of \(\mathcal F_d\) consisting
of functions for which \(x\mapsto F(x)-(\mu/2)\|x\|_2^2\) is convex **on**
\(B_2^d\). In particular, a member of \(\mathcal S_d(1/2)\) is still
convex and 1-Lipschitz on all of \(\mathbb R^d\), with a global minimizer
in \(B_2^d\). Strong convexity is not imposed outside the ball. No
smoothness assumption is made.

**Deterministic lower bound.** Use the absolute constants \(C_3,d_0\)
of MNS26-T1 (increasing \(d_0\) if needed for its hard-instance
construction). For every integer \(d\ge d_0\) and
\[
d\log d\le m\le d^2/(128\log d),
\]
any \(\mathcal M_{\rm det}(m,T)\) algorithm that guarantees error at most
\[
\eta_{\rm det}(d)=\frac{1}{4096d^{13}}
\]
on \(\mathcal S_d(1/2)\) must make at least
\[
\frac{\min\{d^{8/5},\,d^{8/3}/m^{2/3}\}}{C_3\log d}
\]
queries. Neither the query points nor the final output are required to
lie in the ball for this lower bound.

**Randomized counterpart.** In the MNS26-T2 regime
\(d\log d\le m\le d^2/(256\log d)\), put \(k=32m/d\). For all
sufficiently large \(d\), success probability \(2/3\) at accuracy
\[
\eta_{\rm rand}(d,m)=\frac{\sqrt{k}}{512d^{25/2}}
\]
on the same class requires at least \(d^2/(C_4\sqrt m\log d)\) queries,
where \(C_4\) is the absolute constant in the hard-distribution bound of
MNS26-T2. This uses the size of a good point in that distribution, not
merely the statement of a bound over the whole unit ball. If only the
radius-one distributional statement is used, the conclusion holds at
accuracy \(1/(256d^{14})\).

The new ingredient is an exact reduction for bounded-oracle hardness
with a comparison point of radius \(R\). It uses the same dimension,
bit limit, and number of queries, including for algorithms that query
outside the ball. At \(\mu=1/2\) and high accuracy the transfer gives
error \(\delta^2/(256 R^2)\) from an input gap \(\delta\) and a hard
comparison point of norm at most \(R\). This gives a polynomial gap
from the unrestricted query bound at fixed curvature. It does not
improve the unrestricted-class exponents in MNS26, prove a matching
strongly convex tradeoff, or resolve OP-01326.

## 2. Input model for the transfer

The input is a convex, 1-Lipschitz \(f\) on \(B_2^d\), with
\(|f(0)|\le1\). At \(y\in B_2^d\) the input oracle returns \(f(y)\)
and a legal supporting vector \(g_y\) with \(\|g_y\|_2\le1\); legality
means that its affine lower bound holds throughout \(B_2^d\). In
particular, this includes restriction to the ball of a first-order
oracle of a globally 1-Lipschitz convex function. The source
algorithms use the same \(m\)-bit state and the same time-dependent
maps as in the question, with queries and outputs required to be in
the ball.

For \(0\le R\le 1\), \(\delta>0\), call such an input hard for a
particular run if there is \(w\) with \(\|w\|\le R\) and
\(f(\hat y)>f(w)+\delta\). Here \(w\) can be a comparison point, not
necessarily a global minimizer. Deterministic hardness at
\((d,m,T,R,\delta)\) means every bounded algorithm has such a run.
Distributional hardness means that a fixed distribution of inputs
and their legal selectors gives such a run with at least the stated
probability for every algorithm. The norm of the comparison point
only has to be small on the bad event.

**Exact transfer theorem.** Let \(0<r\le1\), \(0\le\mu\le1/2\), and
\(\eta\ge0\) satisfy
\[
 \eta+\frac{\mu}{2}(rR)^2\ \le\ \frac{r\delta}{16}. \tag{1}
\]
A strongly convex solver at accuracy \(\eta\) would solve the source
problem against the hard comparisons at accuracy \(\delta\), without
increasing \(m\) or \(T\). More precisely, from any candidate strongly
convex solver we obtain a bounded source algorithm such that, run by
run, failure on the source comparison implies failure on the lifted
objective. The transfer also preserves source failure probabilities.

## 3. Proof of the exact transfer

Throughout, all vector norms are Euclidean. At arbitrary
\(x\in\mathbb R^d\), define
\[
s_x=\max\{r,\|x\|\},\qquad y_x=x/s_x,\qquad
v_x=\begin{cases}0 & \|x\|\le r,\\ x/\|x\| & \|x\|>r.\end{cases}
\]
In particular \(y_x\in B_2^d\) and \(x=s_xy_x\). Use the radial
Huber function and its gradient
\[
Q(x)=
\begin{cases}
\|x\|^2/2 & \|x\|\le1,\\
\|x\|-1/2 & \|x\|>1,
\end{cases}
\qquad
p_x=\frac{x}{\max\{1,\|x\|\}} .
\]
The function \(Q\) is nonnegative, convex and nondecreasing in the
radius, and \(\nabla Q(x)=p_x\) also at the sphere and the origin.
For example, \(Q(x)=\max_{\|p\|\le1}\{\langle p,x\rangle-\|p\|^2/2\}\):
the maximum is attained at \(p_x\) (complete the square and project onto
the ball). This directly gives the supporting inequality using \(p_x\).

Define the global objective
\[
H(x)=\frac{s_x(f(y_x)+4)-4r}{16}+\mu Q(x). \tag{2}
\]
Let \(b_x=f(y_x)+4-\langle g_{y_x},y_x\rangle\). Since
\(|f(y_x)|\le |f(0)|+1\le2\) and
\(|\langle g_{y_x},y_x\rangle|\le1\), we have \(1\le b_x\le7\).
The first term in (2) has a supporting vector
\((g_{y_x}+b_xv_x)/16\) at every \(x\). Indeed the source supporting
inequality at \(y_x\), multiplied by \(s_z>0\), gives
\[
\begin{aligned}
 s_z(f(y_z)+4)-s_x(f(y_x)+4)
 &\ge \langle g_{y_x},z-x\rangle+b_x(s_z-s_x)\\
 &\ge \langle g_{y_x}+b_xv_x,z-x\rangle .
\end{aligned}
\]
The last step uses \(s_z-s_x\ge\langle v_x,z-x\rangle\), the
supporting inequality for the maximum of a constant and the norm;
it also holds with our choice \(v_x=0\) at \(\|x\|=r\). Thus a legal
reply is
\[
\left(H(x),\,\frac{g_{y_x}+b_xv_x}{16}+\mu p_x\right). \tag{3}
\]
The convexity of the first term follows from the existence of
these global supporting affine functions touching it at every
point (it is their pointwise supremum). The same argument applies
to \(H\). The vector in (3) has norm at most
\((1+7)/16+\mu\le1\); the two supporting inequalities at any pair
of points therefore imply that \(H\) is globally 1-Lipschitz.
On \(B_2^d\), subtracting \((\mu/2)\|x\|^2\) from (2) just removes
the second term, so \(H\) has the required curvature there.

For any \(x\) let \(x'=r y_x\). Then \(\|x'\|\le r\),
\(\|x'\|\le\|x\|\) and \(y_{x'}=y_x\). Since \(s_x\ge r\) and
\(f(y_x)+4\ge2\),
\[
H(x)\ \ge\ \frac{r}{16}f(y_x)+\mu Q(x)\ \ge\ H(x').
\]
By continuity and compactness there is a global minimizer in the
closed radius-\(r\) ball. This verifies \(H\in\mathcal S_d(\mu)\).

The simulator uses the strong solver's state bits verbatim. To
simulate a query \(x_t\) from those bits, it queries the input
oracle once at \(y_{x_t}\). Both quantities in (3) are then computed
exactly from \(x_t,r,\mu\) and the input reply. No stored real
offset, second query, or auxiliary persistent state is needed.
For deterministic algorithms \(x_t\) can be recomputed inside
the update from the bits and the time index. In the randomized
model, the same fresh coins and temporary variables within the
step can be used to produce \(x_t\) and then to update the
state. No coin from any past step has to be reconstructed.
Induction on \(t\) gives identical states for the simulation and the
run against \(H\) with (3). A fixed legal source selector induces a
fixed legal selector for \(H\); correctness against all selectors
implies correctness against this one. The final map of the source
algorithm applies \(x\mapsto y_x\) to the strong solver's output.
The computation uses \(O(d)\) extra real arithmetic per step,
including norms, with only transient storage.

If \(\|w\|\le R\), then
\(H(rw)=(r/16)f(w)+(\mu/2)(r\|w\|)^2\). For any \(\hat x\), including
outside the unit ball, \(H(\hat x)\ge (r/16) f(y_{\hat x})\).
Consequently
\[
H(\hat x)-\min H
 \ \ge\ \frac{r}{16}(f(y_{\hat x})-f(w))
                 -\frac{\mu}{2}(rR)^2 .
\]
A source error strictly exceeding \(\delta\) therefore implies
a lifted error strictly exceeding \(\eta\) by (1). The event
inclusion holds for each random tape, proving the probability
claim. This proves the transfer.

For explicit parameter choices, when \(\mu R^2>0\) take
\(r=\min\{1,\delta/(16\mu R^2)\}\) and \(\eta=r\delta/32\).
Since \(\mu rR^2\le\delta/16\), these satisfy (1).
For \(\mu R^2=0\), one can take \(r=1\), \(\eta=\delta/16\).
In particular, for \(\mu=1/2\), \(0<R\le1\) and \(\delta\le8R^2\),
we may take \(r=\delta/(8R^2)\) and
\(\eta=\delta^2/(256R^2)\).

### Unknown additive offsets

The hypothesis \(|f(0)|\le1\) allows the exact zero-overhead
transfer above. It can be completely removed with one extra query
and one extra bit. Query \(v=f(0)\) and let
\(n=\lfloor(v+2)/4\rfloor\). Store just \(n\bmod 2\), not \(v\) or
\(n\). Write \(b=4(n\bmod2)\in\{0,4\}\). For each subsequent value
\(u=f(y)\), \(\|y\|\le1\), evaluate
\[
a_b(u)=8\left\lfloor\frac{u-b+4}{8}\right\rfloor+b.
\]
The number \(4n\) is a center of the grid \(8\mathbb Z+b\) and
lies within 2 of \(v\). By Lipschitzness, \(u\) lies within 3 of
\(4n\), strictly inside its grid cell of radius 4. Hence
\(a_b(u)=4n\) for every reply, even for arbitrarily large or negative
offsets. Returning \(((u-a_b(u))/2,g_y/2)\) simulates a fixed
convex objective \((f-4n)/2\), with value in \([-1,1]\) at zero
and a valid 1-Lipschitz oracle. The decoder just drops the phase bit
when returning the source answer. One initial query determines the
phase; each later query/update uses only that bit, the simulated
state, and the current reply. The normalization uses exact flooring
in addition to the real arithmetic, an allowed map in the model.

Consequently a deterministic bounded-oracle lower bound with gap
\(\delta\) at \((m+1,T+1)\) bits/queries implies the normalized-input
hardness at \((m,T)\) with gap \(\delta/2\). Composing with the
transfer at \((\mu,r)=(0,1)\) gives a global 1-Lipschitz lower bound
at error \(\delta/32\), with global queries and outputs permitted.
Thus the passage from the constrained oracle problem to the global
oracle problem alone need not square the accuracy or double the
number of queries. Compare Marsden, Sharan, Sidford and Valiant,
*Efficient Convex Optimization Requires Superlinear Memory*,
[arXiv:2203.15260](https://arxiv.org/abs/2203.15260), Appendix A.3,
Lemma 44: its black-box transfer uses up to two source queries per
query and, after normalization to 1-Lipschitz, gives accuracy of
order \(\delta^2\) for a 1-Lipschitz input. The present perspective
formula also handles every boundary query with a legal support
recovered directly from the relative support on the source ball.

## 4. Instantiation of the published lower bounds

The external lower bounds used here are from M. Menart, A. Nikolov and
O. Shamir, *Stronger Memory-Query Tradeoffs for Convex Optimization:
The Limitations of Subquadratic Memory*, [arXiv:2607.24827v1](https://arxiv.org/abs/2607.24827v1),
21 July 2026. We use the original statements on the constrained unit
ball, and inspect the hard functions to check the hypotheses of the
transfer; we do not assume a result for the strongly convex class.

For Theorem 1, the hard function of Section 4.1, Eq. (1), is divided
by \(4d^6\). It is a maximum of globally affine pieces of slopes
of norm at most \(1\) after normalization. Its value at the origin
is \(\max\{-\gamma_1-\gamma_2,-\rho\}/(4d^6)\), which lies in
\([-1,1]\) for the parameters of the proof. The maximizer selector
returns a norm-bounded supporting vector. The proof, including its
monotonicity-in-memory argument for low \(m\), gives a bounded hard run
with comparison point in \(B_2^d\) and gap
\(\delta=1/(4d^{13/2})\). These are exactly the hypotheses of
the transfer at \(R=1\). Taking \(\mu=1/2\) gives
\(\eta=\delta^2/256=1/(4096d^{13})\), at the same \(m,T\).

For Theorem 2 the normalized hard objective is Section 5.1, Eq. (4),
divided by \(d^6\); the distribution and true oracle in the proof of
Theorem 2 are fixed before the randomized optimizer is run. In
particular the conclusion of Section 5.1 gives success probability at
most \(O(1/d)\) below its query bound under the distribution at
\(\delta=d^{-7}\), not just failure probability of order \(1/d\).
All its components are globally convex and 1-Lipschitz after
normalization: the barrier is the maximum of signed rows, the
Nemirovski part is a maximum of signed linear functions with offsets,
and the wall is a maximum of affine functions with unit slopes.
At zero the barrier is zero, the wall negative and the Nemirovski
part at most \(2/d\) before normalization. Thus \(|f(0)|\le1\).

The witness in the proof of MNS26 Lemma 9 (Appendix D.1) is
\[
w=\sum_{j=1}^N \frac{2}{d\,\|\widetilde x_j\|^2}\widetilde x_j ,
\qquad N=\left\lfloor \frac1{48}\sqrt{d/k}\right\rfloor .
\]
The projected vectors \(\widetilde x_j\) are mutually orthogonal.
On the event in that lemma that all \(\|\widetilde x_j\|\ge1/2\),
which has probability \(1-2^{-\Omega(d)}\), we have \(f(w)=0\).
It is a minimum since the barrier is nonnegative. On the same event,
\[
\|w\|^2=\sum_{j=1}^N\frac{4}{d^2\|\widetilde x_j\|^2}
  \le\frac{16N}{d^2}
  \le\frac{1}{3\sqrt{k}\,d^{3/2}}
  \le R^2,\qquad R^2=\frac{2}{\sqrt{k}\,d^{3/2}}.
\]
Intersect the failure event in Theorem 2 with this witness event;
the combined failure probability is still \(1-O(1/d)\). For large
\(d\), \(R\le1\) and \(\delta\le8R^2\) throughout the stated memory
range. The theorem with \(\mu=1/2\) gives
\(\eta=\delta^2/(256R^2)=\sqrt{k}/(512d^{25/2})\).
For randomized solvers with success at least \(2/3\) on each lifted
input the combined failure probability would be at most \(1/3\).
For sufficiently large \(d\) this contradicts the bound. This
argument does not require boosting success probability or storing
multiple runs.

## 5. Comparisons

**A. Functions, model, accuracy.** The model is the standard
persistent-bit model: arbitrary arithmetic and transient memory are
permitted within a step. The strongly convex class is a strict
subclass of the unrestricted Lipschitz class used by MNS26-T1/T2,
BZJ23-T32, and WS19. The curvature \(1/2\) is independent of \(d,m\)
and is compatible with global Lipschitzness because it is imposed on
the ball only. Compared with the MNS26 precisions \(1/(4d^{13/2})\)
and \(d^{-7}\), the stated subclass lower bounds use finer accuracies.
At the *same* triple \((d,m,\eta)\), MNS26 already supplies a lower
bound over the full class by monotonicity, but does not as stated
rule out an easier strongly convex class. BZJ23-T32 and WS19
are upper bounds valid at the displayed accuracies on both classes.
No assertion about smooth functions follows from this result.

**B. Query and memory exponents.** The lower bounds preserve the
exact bit limit and the \(1/\log d\) terms of MNS26. For
\(m=\Theta(d^{2-\sigma})\) in range, fixed \(0<\sigma<1\), the
deterministic query exponent is
\(\min\{8/5,\,4/3+2\sigma/3\}\); the randomized one is \(1+\sigma/2\).
At near-linear memory \(m=d\,\operatorname{polylog}d\) in range the
exponents are \(8/5\) and \(3/2\), respectively, with the randomized
denominator retaining the factor \(\sqrt{m/d}\log d\).
In both instantiations \(\log(1/\eta)=\Theta(\log d)\).
The unrestricted-memory cutting-plane comparison from WS19 is
\(O(d\log d)\) queries at these same precisions, also on the subclass.
The \(p=1\) case of BZJ23-T32 supplies a finite-bit implementation of
that query order with \(O(d^2\log d)\) bits.
Thus a polynomial query gap with respect to unrestricted memory
is proved for the subclass; it is not merely an output-encoding lower
bound. WS19's \(O(\eta^{-2})\) projected subgradient upper bound at
\(O(d\log d)\) bits is much larger and does not match these lower
bounds. BZJ23-T32 at parameter \(p\) gives an upper bound of
\(O((C(d/p)\log d)^p)\) using \(O(d^2\log d/p)\) bits here. For
polynomially subquadratic budgets the tradeoff formula requires
polynomially growing \(p\) to exhibit the memory saving, and does not
give a matching polynomial query guarantee. This comparison is
with the guarantee, not a lower bound on the BZJ algorithm's running time.

**C. Computation.** The lower bounds are information-theoretic;
there is no computational-complexity assumption on the solver or on
the subgradient selector. The transfer itself adds \(O(d)\)
exact-real arithmetic and no additional oracle calls per query.
The WS19 center-of-gravity guarantee is a query bound and does not
charge for finding the center. The BZJ recursive construction uses
cutting-plane subroutines with linear algebra and auxiliary linear
programs. No solver based on these operations is constructed or
needed for the lower bound.

Other references used in this comparison: B. Woodworth and N. Srebro,
[*Open Problem: The Oracle Complexity of Convex Optimization with
Limited Memory*](https://proceedings.mlr.press/v99/woodworth19a.html),
COLT 2019, PMLR 99 (WS19); M. Blanchard, J. Zhang
and P. Jaillet, *Memory-Constrained Algorithms for Convex Optimization
via Recursive Cutting-Planes*,
NeurIPS 2023, Theorem 3.2, [arXiv:2306.10096](https://arxiv.org/abs/2306.10096)
(BZJ23-T32). The transfer uses no separation-oracle hardness theorem.

## 6. Lean coverage

`formal/Theory/Model.lean` defines the Euclidean domain, convexity and
the supporting inequalities, the \(m\)-bit state (`Fin m → Bool`),
the time-indexed exact first-order oracle interaction, the output
error guarantee, and the simulator. `MCO.strongConvexTransfer`
proves the deterministic transfer theorem with `BallHardAt` as an
explicit source hypothesis. `MCO.fixedCurvatureAt` instantiates its
radius-one fixed-curvature consequence. `MCO.randomStrongConvexTransfer`
uses time-local coin inputs and proves the corresponding implication
for failure probabilities by inclusion of the bad events. The
arithmetic, convexity,
Lipschitzness, existence of a global minimizer, validity of all
simulated replies, exact state induction, and error comparison are
proved in Lean. The published oracle lower bounds and their
application to the hard inputs are cited and checked in the text,
not postulated as Lean axioms.
`MCO.removeOffsetHardness` proves the unknown-offset reduction,
including the floor identities and the simulation on `Bits (m+1)`
with `T+1` first-order oracle calls.
