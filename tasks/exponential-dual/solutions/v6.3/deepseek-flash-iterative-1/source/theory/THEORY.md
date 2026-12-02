# An Improved Duhamel Bound for Lanczos Approximation of the Matrix Exponential

## 1. Result

Let `A` be a real symmetric positive semidefinite `n x n` matrix, including
the singular case, let `b` be a nonzero real vector, and let `t >= 0`. Let
`K_k(A,b) = span{b, Ab, ..., A^(k-1)b}` and let

```text
lan_k(exp(-t x); A,b)
  = ||b||_2 Q_k exp(-t T_k) e_1,
```

where `Q_k` and `T_k` are the standard exact-arithmetic Lanczos basis and
tridiagonal matrix. Equivalently, this is
`V exp(-t V^T A V) V^T b` for any orthonormal basis `V` of `K_k(A,b)`.

For `1 <= k`, set

```text
E_k(s) = min_{deg p < k} ||exp(-sA)b - p(A)b||_2,   0 <= s <= t.
```

Let `beta_(k+1)` be the next Lanczos off-diagonal coefficient in the
nonterminated exact Lanczos process. If the recurrence has terminated by step
`k`, set `beta_(k+1) = 0`.

**Theorem 1 (Duhamel bound).** In exact real arithmetic,

```text
||exp(-tA)b - lan_k(exp(-t x);A,b)||_2
    <= E_k(t) + beta_(k+1) integral_0^t E_k(s) ds.       (1)
```

Consequently,

```text
||exp(-tA)b - lan_k(exp(-t x);A,b)||_2
    <= (1 + beta_(k+1) t)
       max_{0 <= s <= t} E_k(s).                         (2)
```

Since `beta_(k+1) <= ||A||_2`, (2) gives the weaker inequality

```text
||exp(-tA)b - lan_k(exp(-t x);A,b)||_2
    <= (1 + t ||A||_2)
       max_{0 <= s <= t} E_k(s).                         (3)
```

The result is for the Euclidean vector norm, for every finite `n`, every
`t >= 0`, and every `k >= 1`. The matrix may be singular. The arithmetic model
is exact real arithmetic; a finite-precision perturbation statement is not
claimed.

## 2. Complete Proof

Only standard facts about finite-dimensional symmetric matrices, the
matrix exponential, and Bochner integration are used.

### 2.1 Full Krylov representation

Let `M` be the termination index of exact Lanczos with starting vector `b`, so
`1 <= M <= n` and `K_M(A,b) = K_M+1(A,b)`. Let

```text
Q_M = [q_1, ..., q_M],       q_1 = b / ||b||_2,
```

and let `T_M = Q_M^T A Q_M`. Because `K_M(A,b)` is `A`-invariant,

```text
exp(-tA)b = Q_M exp(-tT_M)e_1.                           (4)
```

For `k < M`, write `Q_M = [Q_k,U]`, where `Q_k` is the first `k` Lanczos
vectors and `U` is orthonormal and orthogonal to `Q_k`. The exact
tridiagonal matrix has the block form

```text
       [ T_k       beta_(k+1) e_k e_1^T ]
T_M =  [                                ] .               (5)
       [ beta_(k+1) e_1 e_k^T     S    ]
```

For `k = M`, the same argument below is trivial because the Lanczos
approximation is exact. Thus assume `k < M`.

Partition the exponential coefficient vector as

```text
[ x(t) ]              [ e_1 ]
[ z(t) ] = exp(-tT_M) [  0  ],      x(t) in R^k, z(t) in R^(M-k).
```

Then

```text
exp(-tA)b = Q_k x(t) + U z(t).                           (6)
```

The Lanczos approximation is

```text
y(t) = exp(-tT_k)e_1,
lan_k(exp(-t x);A,b) = Q_k y(t).                         (7)
```

Because `U` is an orthonormal basis for the orthogonal complement of
`K_k(A,b)` inside `K_M(A,b)`, (6) also shows

```text
E_k(t) = ||z(t)||_2.                                     (8)
```

Indeed, projection of (6) onto `K_k(A,b)` is `Q_k x(t)`, and its orthogonal
remainder is `U z(t)`.

### 2.2 Coupled first-block equation

Differentiate (6)'s coefficient equation. Let `z_1(t)` be the first
coordinate of `z(t)`. From (5),

```text
x'(t) = -T_k x(t) - beta_(k+1) e_k z_1(t),   x(0)=e_1,
y'(t) = -T_k y(t),                            y(0)=e_1.
```

Put `d(t) = x(t)-y(t)`. Subtraction gives

```text
d'(t) = -T_k d(t) - beta_(k+1) e_k z_1(t),   d(0)=0.    (9)
```

The integrating factor for (9) is `exp(-(t-s)T_k)`. Duhamel's formula gives,
for `0 <= t`,

```text
d(t) = -beta_(k+1) integral_0^t
          exp(-(t-s)T_k) e_k z_1(s) ds.                 (10)
```

The identity follows directly by differentiating the right side of (10); the
integrand is continuous because `T_k` is fixed and `z_1` is continuous.

### 2.3 Norm estimate

The compression `T_k = Q_k^T A Q_k` is symmetric positive semidefinite. Hence,
for every `0 <= s <= t`,

```text
||exp(-(t-s)T_k) e_k||_2 <= 1.                          (11)
```

Taking norms in (10), applying the triangle inequality for the vector
integral, and using (11) yields

```text
||d(t)||_2
 <= beta_(k+1) integral_0^t
       ||exp(-(t-s)T_k)e_k||_2 |z_1(s)| ds
 <= beta_(k+1) integral_0^t ||z(s)||_2 ds.               (12)
```

The final inequality uses
`|z_1(s)| <= ||z(s)||_2`. We also use `beta_(k+1) >= 0`, which follows from
the definition of the Lanczos norm.

Subtracting (7) from (6) gives

```text
exp(-tA)b - lan_k(exp(-t x);A,b)
    = Q_k d(t) + U z(t).
```

The columns `[Q_k,U]=Q_M` are orthonormal. Combining the triangle inequality
with (8) and (12),

```text
||Q_k d(t)+U z(t)||_2
 <= ||d(t)||_2 + ||z(t)||_2
 <= E_k(t) + beta_(k+1) integral_0^t E_k(s) ds.
```

This proves (1).

Because `E_k(s)` is nonnegative and bounded above by its maximum on `[0,t]`,

```text
integral_0^t E_k(s) ds <= t max_{0 <= s <= t} E_k(s).
```

This proves (2). Finally, `T_k=Q_k^T A Q_k` implies
`beta_(k+1)^2 <= ||T_M||_2 = ||A||_2^2`, hence
`beta_(k+1) <= ||A||_2`; this proves (3).

At Lanczos termination, `beta_(k+1)=0`, (10) has zero right side, and the
Lanczos approximation is exact on the invariant Krylov subspace. The theorem
therefore also covers singular matrices and early breakdown.

## 3. Comparison with DGK98, Equation (45)

The reference result is

```text
||exp(-tA)b - lan_k(exp(-t x);A,b)||_2
 <= 3 ||A||_2^2 t^2
    max_{0 <= s <= t}
      min_{deg p < k-2} ||exp(-sA)b-p(A)b||_2.            (DGK)
```

The comparison is at the same `k`, in the same Euclidean norm, for the same
real symmetric positive semidefinite matrices and nonzero starting vectors.

| Axis | Comparison |
| --- | --- |
| A, assumptions | Equal: exact arithmetic, real symmetric PSD `A`, singular allowed, arbitrary real `b`, `t >= 0`. |
| B, bound | Better in several explicit ways. The best-approximation space has degree `< k`, rather than `< k-2`. The coupling coefficient is the actual nonnegative Lanczos coefficient `beta_(k+1)`, rather than `3 ||A||_2^2 t^2`. The time dependence is an integral of the exact comparator, rather than only its maximum. |
| C, cost | Equal: both conclusions concern ordinary Lanczos-FA, one matrix-vector product and `O(k)` vector storage per iteration; no solve, extra Krylov family, or block basis is used. |

Because `E_k(s) <= B_(k-2)(s)`, where `B_(k-2)` is the comparator in (DGK),
the max-form corollary (3) can also be compared as

```text
3 ||A||_2^2 t^2 B_max   versus   (1 + t||A||_2) B_max.
```

For `t||A||_2 >= 1`, the new prefactor is smaller; at
`x=t||A||_2=1`, it is `2` versus `3`, and it grows like `x` rather than
`3x^2`. For very short times the max-form constant alone is not the sharpest
comparison, because (1) retains the exact Duhamel integral and the endpoint
term separately.

The max over `s` is not removed. Therefore this result does **not** answer the
open question stated after DGK (45), and it is not claimed to be an optimal or
unimprovable constant. Its classification is a substantive improvement
without closure.

## 4. Scope and Limitations

1. The proof is exact-arithmetic. It does not model loss of orthogonality,
   rounding in the tridiagonal eigensolver, or finite-precision evaluation of
   the matrix exponential.
2. The statement is for the exponential, not for `phi_1`. The experimental
   program separately evaluates `t phi_1(-tL)b_1`; no theoretical guarantee
   for that term is claimed here.
3. No lower bound is asserted. In particular, this work does not claim an
   absolute-constant-optimal instance-optimality theorem.
4. The inequality uses the actual Lanczos coefficient. In a practical
   computation it is available after the next Lanczos step; (3) provides a
   coarser bound using only `||A||_2`.

## 5. Formalization

The Lean files formalize the analytic Duhamel inequality and the final
orthogonal-tail triangle step in an arbitrary real normed vector space. The
main conditional theorem `LanczosExp.exponential_duhamel_bound` states the
paper's reduced estimate: once the coupled error is represented by the
Duhamel integral of its Lanczos residual and the tail is identified with the
optimal Krylov error, the claimed norm bound follows. The block-tridiagonal
reduction and the identification of the tail are proved above but are not
encoded as a Mathlib spectral-calculus construction.

Formal files:

```text
theory/formal/Theory/Statements.lean
theory/formal/Theory/Proofs.lean
theory/formal/manifest.json
```

The local comparator accepts both proved declarations using only the permitted
axioms `propext`, `Quot.sound`, and `Classical.choice`.

## References

1. V. Druskin, A. Greenbaum, and L. Knizhnerman. "Using Nonorthogonal
   Lanczos Vectors in the Computation of Matrix Functions." SIAM Journal on
   Scientific Computing 19(1), 1998, pp. 38-54, equation (45).
2. N. Amsel, T. Chen, A. Greenbaum, C. Musco, and C. Musco. "Nearly Optimal
   Approximation of Matrix Functions by the Lanczos Method." NeurIPS 2024,
   arXiv:2303.03358.
3. M. Schweitzer. "Near Instance Optimality of the Lanczos Method for
   Stieltjes and Related Matrix Functions." SIAM Journal on Matrix Analysis
   and Applications 46(3), 2025, arXiv:2503.04427.
4. T. Chen and D. Persson. "Optimal near-optimality bounds for the Lanczos
   method for matrix functions." arXiv:2608.07160, 2026.
