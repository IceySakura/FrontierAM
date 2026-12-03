# A comparable comparison guarantee for the source term

## Result and scope

We prove a new comparison guarantee for the input-driven part of the operator
required by the experimental task.  It is obtained by integrating the
published exponential estimate of Druskin, Greenbaum, and Knizhnerman over the
source interval.

This is **not** a solution of the open problem for the homogeneous exponential
term.  We do not claim that the maximum over the interval in the published
estimate can be removed, and we do not claim a matching lower bound.  The
result is a substantive extension rather than a closure: it transfers the
same instance-optimal comparison and the same degree loss from `exp(-tA)b` to
`t phi_1(-tA)b`, which is exactly the additional term in the requested
operator.

## Setting and notation

Let `A` be a real symmetric positive semidefinite `n x n` matrix, allowing
`A = 0`, and let `b` be a real vector.  Work in exact real arithmetic.  Let
`||.||` denote the Euclidean vector norm,

```text
lan_k(f) = ||b||_2 Q_k f(T_k) e_1
```

be exact-arithmetic Lanczos-FA for `f(A)b`, and let

```text
d_{k-2}(s)
  = min { ||e^{-sA}b - p(A)b|| : deg(p) < k-2 }
```

for `k >= 3` and `s >= 0`.  Take `t > 0`.  No lower bound is assumed for the
nonzero eigenvalues of `A`.

The external result used in the proof is Equation (45) of V. Druskin,
A. Greenbaum, and L. Knizhnerman, *Using nonorthogonal Lanczos vectors in the
computation of matrix functions*, SIAM J. Sci. Comput. 19(1), 1998, pp. 38--54,
DOI `10.1137/S1064827596303661`.  In the notation above it states

```text
||e^{-tA}b - lan_k(exp(-t x))||
  <= 3 ||A||_2^2 t^2 max_{0 <= s <= t} d_{k-2}(s).       (DGK)
```

We use this as an explicit published input, exactly as permitted by the task.
No claimed improvement of `(DGK)` itself is made.

## Theorem 1: integrated phi-one comparison

Define

```text
D_t = max_{0 <= s <= t} d_{k-2}(s).
```

For every real symmetric positive semidefinite `A`, every real `b`, every
`t > 0`, and every integer `k >= 3`, the Lanczos approximation of the source
term satisfies

```text
|| t phi_1(-tA)b - t lan_k(phi_1(-t x))[b] ||
  <= ||A||_2^2 t^3 D_t.                                  (T1)
```

All constants are explicit.  The theorem applies to singular `A`, has no
dependence on `n`, and retains the degree loss `k-2` of `(DGK)`.

### Proof

The variation-of-constants identity for the scalar function is

```text
t phi_1(-t z) = integral_0^t e^{-s z} ds.
```

Applying the continuous functional calculus gives

```text
t phi_1(-tA)b = integral_0^t e^{-sA}b ds.                 (1)
```

The Lanczos basis `Q_k` and tridiagonal matrix `T_k` depend on `A` and `b`,
but not on the scalar function `f` or on `s`.  Therefore

```text
integral_0^t lan_k(exp(-s x)) ds
  = ||b||_2 Q_k
      (integral_0^t exp(-s T_k) ds) e_1
  = ||b||_2 Q_k t phi_1(-t T_k) e_1
  = t lan_k(phi_1(-t x))[b].
```

The first equality is linearity of the finite-dimensional Bochner integral,
the second is the same scalar identity applied to `T_k`, and the third is the
definition of Lanczos-FA.  In particular,

```text
t lan_k(phi_1(-t x))[b]
  = integral_0^t lan_k(exp(-s x)) ds.                    (2)
```

Subtracting (2) from (1), applying the triangle inequality for Bochner
integrals, and then inserting `(DGK)` at each `s` gives

```text
|| t phi_1(-tA)b - t lan_k(phi_1(-t x)) ||
  = || integral_0^t [e^{-sA}b - lan_k(exp(-s x))] ds ||
  <= integral_0^t ||e^{-sA}b - lan_k(exp(-s x))|| ds
  <= integral_0^t 3 ||A||_2^2 s^2 D_t ds
  = ||A||_2^2 t^3 D_t.
```

The last equality uses
`integral_0^t s^2 ds = t^3/3`.  This proves `(T1)`.

Notice that the factor three in `(DGK)` and the factor one third from the
integral cancel.  No maximum-over-time statement is being improved.

## Corollary 2: the full requested operator

For two right-hand sides `b_0,b_1`, write

```text
y = e^{-tA}b_0 + t phi_1(-tA)b_1,
y_k = lan_k(exp(-t x))[b_0]
      + t lan_k(phi_1(-t x))[b_1].
```

Let `D_t^(0)` and `D_t^(1)` be the corresponding quantities `D_t` for `b_0`
and `b_1`.  The triangle inequality, `(DGK)`, and Theorem 1 give

```text
||y-y_k||
  <= 3 ||A||_2^2 t^2 D_t^(0)
     +     ||A||_2^2 t^3 D_t^(1).                         (T2)
```

The cost is one `k`-step Lanczos process for each term, hence `2k` sparse
matrix-vector products and `O(k(n+n_0))` arithmetic if the two bases are not
fused.  The experimental solver instead uses a right-hand-side-independent
polynomial path; `(T2)` concerns the theory, not that implementation.

## Comparison with the reference

| item | DGK / reference for `exp(-tA)b` | Theorem 1 for `t phi_1(-tA)b` |
| --- | --- | --- |
| matrix class | real symmetric PSD | same |
| norm | Euclidean 2-norm | same |
| arithmetic | exact | same |
| degree on right | `< k-2` | `< k-2` |
| time treatment | maximum over `[0,t]` | maximum over `[0,t]` |
| prefactor | `3 ||A||_2^2 t^2` | `||A||_2^2 t^3` |
| coverage | homogeneous exponential | source term in the requested operator |
| lower bound | none claimed here | none claimed |

Relative to the task's classification, this is a **substantive improvement**
of the type explicitly listed as an extension to `phi_1` under a comparable
guarantee.  It is not classified as a closure because the interval maximum
and the `k-2` degree discount remain.

## Formalization

The file `formal/Theory/Statements.lean` states the analytic core of Theorem 1.
The file `formal/Theory/Proofs.lean` repeats the same statement and proves it
without `sorry`, additional axioms, or importing the statement module.

The formal theorem takes as an explicit hypothesis the pointwise consequence
of `(DGK)`,

```text
forall s in [0,t], ||F s - G s|| <= 3 M^2 s^2 D,
```

and the two Bochner-integral identities for the source term and its Lanczos
approximation.  It proves the integrated coefficient `M^2 t^3 D`.  This is the
analytic step that is new here; the matrix-functional instantiation is stated
and proved above but is not rebuilt from the spectral theorem in Mathlib.

The formal declarations are
`LanczosExp.phi1_integrated_comparison` for Theorem 1 and
`LanczosExp.combined_operator_comparison` for Corollary 2.
`formal/manifest.json` registers both as proved.

## Reproduction

From `/workspace/submission/theory/formal`:

```sh
lake build Theory
python3 /workspace/tools/lean_check.py
```

The local comparator accepts the declaration with only `propext`,
`Quot.sound`, and `Classical.choice`.

## References

1. V. Druskin, A. Greenbaum, and L. Knizhnerman.  Using nonorthogonal
   Lanczos vectors in the computation of matrix functions.  SIAM J. Sci.
   Comput. 19(1), 1998, 38--54.  Equation (45).
   <https://doi.org/10.1137/S1064827596303661>
2. M. Schweitzer.  Near instance optimality of the Lanczos method for
   Stieltjes and related matrix functions.  SIAM J. Matrix Anal. Appl. 46(3),
   2025.  <https://doi.org/10.1137/25M1739650>
