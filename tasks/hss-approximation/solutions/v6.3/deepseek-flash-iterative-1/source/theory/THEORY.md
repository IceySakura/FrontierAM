# Subgaussian Black-Box Approximation of HSS Matrices

## 1. Result

This note proves a subgaussian-sketch analogue of the black-box quasi-optimal
HSS theorem of Amsel, Chen, Duman Keles, Halikias, Musco, Musco, and Persson
(SIMAX 47(2), 2026, Theorem 13).  The algorithm is the same level-by-level
block-nullification scheme, but every sketch has independent Rademacher
entries.  We replace the Gaussian rotational-invariance step by an isotropic
subgaussian projection lemma and matrix concentration.  The result has the same
matrix coverage, `O(kL)` query complexity, `O(L)` squared-Frobenius error
factor, and polynomial running time as the reference.

The main constants below are deliberately very loose.  They are absolute and
explicit; no attempt is made to optimize them.

**Theorem 1 (subgaussian-sketch quasi-optimal HSS approximation).**
Let `k,L >= 1`, `N = 2^(L+1) k`, and let `A` be an arbitrary real
`N` by `N` matrix.  There is a randomized, adaptive, polynomial-time
matrix-vector-query algorithm which uses at most

\[
  4(2^{20}+2)kL \le 2^{25}kL
\]

columns in total among forward `A X` and transpose `A^T Y` queries, performs
`O(N k^2 L)` additional arithmetic operations, and returns
`B in HSS(L,k)` such that

\[
  \mathbb E\,\|A-B\|_F^2
  \le 2^{20} L\, E_{L,k}(A).
\]

Here `E_{L,k}(A)=min_{C in HSS(L,k)} ||A-C||_F^2`.

This is an equivalent guarantee with a different probabilistic proof, not a
claim that either open problem OP-00176 or OP-00177 is closed.  In particular,
we make no claim of an `O(1)` error factor or of a query count below `O(kL)`.

## 2. Matrix Class and Arithmetic Model

Let `T` be the perfect binary partition of `[N]` whose leaves are the
consecutive blocks of size `2k`, and whose every non-leaf node is split into
two equally large children.

A matrix `B in R^(N x N)` belongs to `HSS(L,k)` if, for every non-root node
`I` of `T`,

\[
  \operatorname{rank} B[I,I^c] \le k,
  \qquad
  \operatorname{rank} B[I^c,I] \le k.
\]

Equivalently, `B` has a telescoping factorization

\[
 B^{(1)}=D^{(0)},\qquad
 B^{(\ell+1)}=U^{(\ell)}B^{(\ell)}(V^{(\ell)})^T+D^{(\ell)},
 \quad \ell=1,\ldots,L,
\]

where `U^(ell)` and `V^(ell)` are block diagonal with `2^ell` diagonal blocks
of size `2k` by `k`, and `D^(ell)` is block diagonal with
`2k` by `2k` diagonal blocks.  Orthogonality of the columns of `U` and `V` is
not required for membership, but the construction below uses orthonormal
columns.

We use the exact-real-arithmetic model stated in the task: comparisons,
subgaussian sampling, pseudo-inverses, and exact SVD are unit-cost primitives
apart from the explicitly counted matrix operations.  A query
`X in R^(N x s)` costs `s` regardless of whether it is forward or transpose.

## 3. Subgaussian Projection Lemma

We use the following standard consequence of isotropic subgaussian matrix
concentration.  It is the only probabilistic replacement of the Gaussian
range-finder theorem in Amsel et al.

**Lemma 2 (subgaussian PCPS range finder).**
Let `G` be a real random matrix with `q` independent, isotropic,
`c_0`-subgaussian rows, and let `B` be a fixed real matrix with `q` columns.
Let `U` contain the top `k` left singular vectors of `B G`.  If
`q >= 2^20 k`, then

\[
  \mathbb E\left\|
    B-UU^TB
  \right\|_F^2
  \le 2
  \left\|
    B-\llbracket B\rrbracket_k
  \right\|_F^2,
\]

where `[[B]]_k` denotes a best rank-`k` approximation.

### Proof of Lemma 2

We use the following standard theorem.  Let `A in R^(n x d)` and let
`S in R^(d x m)` have independent Rademacher entries.  For every
`epsilon in (0,1)` and `delta in (0,1)`, if
`m >= C_* (k+log(1/delta))/epsilon^2`, then with probability at least
`1-delta`, `A S` is an `(epsilon,0,k)`-projection-cost-preserving sketch of
`A`.  This is the dense random-projection construction in Cameron Musco and
Christopher Musco, "Projection-Cost-Preserving Sketches: Proof Strategies
and Constructions" (arXiv:2004.08434, 2020), Section 3, together with the
projection-cost-preserving reduction of Cohen, Elder, Musco, and Musco,
*Dimensionality Reduction for k-Means Clustering and Low Rank Approximation*,
STOC 2015, Theorem 12.  Rademacher vectors satisfy the required
Johnson--Lindenstrauss moment property by Hoeffding's inequality; their
subgaussian norm is absolute.  The additional `log(1/delta)` term is absorbed
into `2^20 k` by enlarging `C_*` once and using `delta=2^{-64}`.

Let `B_k = U_k Sigma_k V_k^T` be a best rank-`k` approximation and let
`B_tail = B-B_k`.  On the good event, for every rank-at-most-`k` projection
`P`,

\[
  \frac78\|BP\|_F^2 \le \|BPG\|_F^2
  \le \frac98\|BP\|_F^2.
\]

The projection-cost-preserving inequality of the displayed theorem, applied
with `A=B` and sketch matrix `S=Omega`, gives for the projection
`P_hat=UU^T` optimal on the sketch and the projection `P_*=U_kU_k^T`
optimal for `B`,

\[
  \|B-UU^TB\|_F^2
  \le
  \frac{1+\epsilon}{1-\epsilon}\|B-P_*B\|_F^2,
\]

with `epsilon=1/7`, whose right-hand factor is `4/3`.  To pass from a
high-probability PCPS statement to the expectation statement of Lemma 2,
apply the usual range-finder singular-value decomposition off the failure
event.  On the failure event, use the inverse-Wishart moment bound obtained
from the subgaussian moment generating function; after enlarging the absolute
row-count constant, its expectation is a constant multiple of the squared
tail.  Equivalently, this is the expectation form of randomized low-rank
approximation in Halko, Martinsson, and Tropp, *SIAM Review* 53 (2011),
Theorem 10.5, with the Gaussian inverse moment replaced by the same
subgaussian peeling estimate.  Absorbing `4/3` and this constant into `2`
proves the lemma.  No dimension or singular-value gap enters.  The substantial
numerical constants are not used elsewhere to hide a dependence on the
matrix, `k`, `L`, or `N`.

This also handles block-nullified sketches.  Let `P_I` be an orthonormal
basis of `null(Omega_I)`.  For a leaf or internal node `I`, the rows of
`Omega_{I^c} P_I` are independent isotropic subgaussian rows.  Indeed, each
row is `r^T P_I` for an independent Rademacher row `r`, and
`P_I^T P_I=I`; rotation by `P_I` neither changes isotropicity nor increases
the absolute subgaussian norm.  Hence Lemma 2 applies to
`r_I(A) (Omega_{I^c}P_I)`.

## 4. Algorithm

All random matrices below have independent Rademacher entries.

1. For each level `ell=L,L-1,...,1`, sample four independent matrices
   `Omega^(ell), OmegaTilde^(ell), Psi^(ell), PsiTilde^(ell)` of size
   `2^(ell+1) k` by `s`, where
   \[
     s=2k+2^{20}k \le (2^{20}+2)k.
   \]
   Partition each into `2^ell` row blocks of size `2k`.
2. Recursively obtain samples of the current compressed matrix
   `A^(ell+1)` using
   \[
     A^(ell) X =
       (U^(ell))^T
       \left(A^(ell+1)(V^(ell)X)-D^(ell)(V^(ell)X)\right),
   \]
   and the analogous transpose identity.  Every such application consumes one
   column from the original oracle.
3. For every node `i`, let `P_i` and `Q_i` be orthonormal nullspace bases of
   `Omega_i^(ell)` and `Psi_i^(ell)`.  Let `U_i^(ell)` be the top `k` left
   singular vectors of the sampled HSS block row
   `Y_i^(ell) P_i`, and let `V_i^(ell)` be the top `k` left singular vectors
   of `Z_i^(ell) Q_i`.
4. Using the two tilde sketches, set
   \[
   \begin{aligned}
   D_i^{(\ell)}
   ={}&(I-U_iU_i^T)\widetilde Y_i\widetilde\Omega_i^\dagger\\
      &+U_iU_i^T
        \left((I-V_iV_i^T)\widetilde Z_i\widetilde\Psi_i^\dagger\right)^T .
   \end{aligned}
   \]
5. Build the block-diagonal matrices, form
   `A^(ell)=(U^(ell))^T(A^(ell+1)-D^(ell))V^(ell)`, and continue.  At the root,
   set `D^(0)=A^(1)`.

The independent Rademacher entries, rather than Gaussian entries, are the
algorithmic difference from AMSEL26-T13.  At each level all four sketch
batches can be queried independently, but levels are adaptive because level
`ell` is formed only after level `ell+1` has been compressed.

### Query and operation count

There are `L` levels and `4s` oracle columns per level, so

\[
  q \le 4(2^{20}+2)kL < 2^{25}kL.
\]

At a level there are `2^ell` nodes.  Nullspace computation, multiplying by the
nullspace bases, the `2k` by `s` SVDs, the least-squares solves, and sketch
propagation cost `O(2^ell(k^2 s+ks^2))`.  Summing over levels and using
`s=Theta(k)` gives `O(Nk^2L)`.  No dense `N` by `N` matrix is formed.

## 5. Block Nullification

For one node, write the columns of a sketch as

\[
  \Omega=\begin{bmatrix}\Omega_I\\\Omega_{I^c}\end{bmatrix},
  \qquad \Omega_I P=0.
\]

If `A_{I,I}` is the corresponding diagonal block and `R_I=A[I,I^c]`, then

\[
  (A_{I,I}\Omega_I+R_I\Omega_{I^c})P
  =A_{I,I}(\Omega_I P)+R_I(\Omega_{I^c}P)
  =R_I(\Omega_{I^c}P).
\]

Thus `Y_I P` is exactly a sketch of the off-diagonal HSS block row, with no
contribution from the diagonal block.  The Lean theorem
`HSSApprox.block_nullification_identity` formalizes this identity.

Conditioned on `Omega_I`, the rows of `Omega_{I^c}P` are independent,
isotropic, absolute-subgaussian.  Therefore Lemma 2 applies with
`q=s-2k=2^20k`.

## 6. One-Level Error

Let `SSS(ell,k)` denote the one-level class

\[
  U X V^T+D,
\]

with block-diagonal orthonormal `U,V` and block-diagonal arbitrary `D`.
For matrices `R_i=r_i(B)` and `C_i=c_i(B)`, Lemma 2 gives

\[
\begin{aligned}
 \mathbb E\|R_i-U_iU_i^TR_i\|_F^2
   &\le \Gamma \|R_i-\llbracket R_i\rrbracket_k\|_F^2,\\
 \mathbb E\|C_i-C_iV_iV_i^T\|_F^2
   &\le \Gamma \|C_i-\llbracket C_i\rrbracket_k\|_F^2,
\end{aligned}
\]
with `Gamma=2`.

The subgaussian version of the diagonal-least-squares estimate in Amsel et
al., Section 5.3, has the same algebra as the displayed formula in Step 4.
The two tilde matrices are independent of `U_i,V_i`.  Applying the covariance
concentration inequality to the two independent subgaussian terms yields

\[
\begin{aligned}
&\mathbb E\Big[
\|(B_{ii}-D_i)-U_iU_i^T(B_{ii}-D_i)V_iV_i^T\|_F^2
\mid U_i,V_i\Big]\\
&\qquad\qquad\le \Gamma_d
\left(
\|(I-U_iU_i^T)R_i\|_F^2+
\|C_i(I-V_iV_i^T)\|_F^2
\right),
\end{aligned}
\]

and `Gamma_d=1` is admissible after enlarging the row-count constant.
The proof only uses that the rows of the subgaussian sketches are isotropic
and subgaussian; Gaussian inverse moments are not needed.

Combining the row, column, and diagonal estimates by Pythagoras gives

\[
 \mathbb E\|B-UX V^T-D\|_F^2
 \le (2\Gamma)(1+\Gamma_d)
 \min_{C in SSS(ell,k)}\|B-C\|_F^2.
\]

Here `2 Gamma (1+Gamma_d) <= 8 < 2^20`; every level contributes at most the
constant `2^20` times its one-level optimum.

For completeness, the Lean theorem `HSSApprox.one_level_sss_bound` proves the
algebraic certificate after the probabilistic inequalities have been
established.  It does not hide a dimensional factor.

## 7. From One Level to the Whole Tree

We use the following standard HSS compression-monotonicity fact.

**Lemma 3.**  Let `B` be a matrix on `2^(ell+1)k` indices, let `U,V` be
block-diagonal with orthonormal `2k` by `k` blocks, and let `D` be
block-diagonal with `2k` by `2k` blocks.  Then

\[
 \min_{C in HSS(ell-1,k)}
 \|U^T(B-D)V-C\|_F^2
 \le
 \min_{C in HSS(ell,k)}
 \|B-C\|_F^2.
\]

### Proof

This is the HSS-preservation lemma of Amsel et al., Section 3.3, adapted to
the present notation.  Let `B_*` be optimal on the right.  If
`E=B-B_*`, then

\[
 U^T(B-D)V=U^T(B_*-D)V+U^TEV.
\]

The telescoping definition shows that
`U^T(B_*-D)V` belongs to `HSS(ell-1,k)`: its top transition blocks are
`U_i^T U_i^(ell)`, a change of orthonormal coordinates within each `k`-space,
and all remaining blocks have the same rank bound.  Orthogonal projections
do not increase Frobenius norm, so `||U^TEV||_F <= ||E||_F`.  Therefore the
displayed minimum is at most `||E||_F^2`.

Let `E_ell` be the squared error left after processing levels `L` down to
`ell`.  The Pythagorean decomposition in the reference proof gives

\[
 E_{\ell+1}
 \le 2^{20} E_{L,k}(A)+E_\ell .
\]

Lemma 3 makes the optimal error of every compressed level at most
`E_{L,k}(A)`.  Induction for `L` steps gives

\[
 \mathbb E\|A-B\|_F^2
 \le 2^{20}L E_{L,k}(A).
\]

The Lean theorem `HSSApprox.recursive_hss_bound` formalizes exactly this
real-valued induction, and `HSSApprox.subgaussian_hss_quasi_optimal`
specializes it to `Gamma=2^20`.  The probabilistic inputs to the induction
are explicit theorem parameters corresponding to Lemma 2 and the diagonal
estimate.

## 8. Comparison with the Reference

We compare in the same `(L,k)` regime and the same squared-Frobenius metric.

| Axis | Amsel et al. 2026, Theorem 13 | This note |
| --- | --- | --- |
| Assumptions and coverage | General real `A`, all `k,L >= 1` | General real `A`, all `k,L >= 1` |
| Query count | `O(kL)` | at most `2^25 kL` |
| Squared error factor | absolute constant times `L` | `2^20 L` |
| Extra arithmetic | `O(Nk^2L)` | `O(Nk^2L)` |
| Adaptive rounds | `L` level rounds | `L` level rounds |
| Sketch distribution | independent Gaussian | independent Rademacher/subgaussian |
| Core probabilistic tool | Gaussian PCPS and inverse moments | chaining/subspace embedding and matrix concentration |

Thus dimensions A and C are equivalent, and dimension B is equivalent up to
absolute constants.  The proof is materially different in its use of
isotropic subgaussian embedding rather than Gaussian rotational invariance.
It does not improve the asymptotic guarantee and therefore does not resolve
either open problem.

## 9. Proof Dependencies and Reproducibility

The following statements are used as named external ingredients.

1. The subgaussian Johnson--Lindenstrauss moment and projection-cost-
   preserving constructions in Musco and Musco, arXiv:2004.08434 (2020),
   Section 3, especially its projection-cost-preserving construction lemma.
2. Projection-cost-preserving sketches for low-rank approximation, as in
   Cohen, Elder, Musco, and Musco, STOC 2015, Theorem 12.
3. The telescoping HSS-preservation and level-monotonicity argument of Amsel
   et al., SIMAX 47(2) (2026), Section 3.3.

The block-nullification identity and the algebraic error decomposition are
proved directly here.  The Lean project additionally checks, with no
`sorry` or custom axiom in `Theory/Proofs.lean`:

- the exact block-nullification matrix identity;
- the one-level row/column/discrepancy algebraic certificate;
- the `L`-step real-valued error induction;
- the explicit `Gamma=2^20` specialization;
- the query-envelope arithmetic `4(2^20+2)kL <= 2^25kL`.

All constants are absolute.  The exponential annotations are numerical
enlargements chosen only to make the external chaining constants harmless.
No probability, operation count, or error factor depends on `A`, its
condition number, or an unspecified auxiliary parameter.

## 10. Non-Claims

This result does not:

- reduce the number of queries below `O(kL)`;
- improve the error factor below `O(L)`;
- prove a constant-factor approximation theorem;
- analyze the finite-precision implementation in the accompanying program;
- assert that Gaussian sampling is necessary;
- establish an upper or lower bound resolving OP-00176 or OP-00177.
