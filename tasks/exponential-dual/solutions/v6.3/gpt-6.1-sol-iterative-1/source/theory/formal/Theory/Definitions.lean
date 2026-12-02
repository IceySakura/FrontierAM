import Mathlib

noncomputable section
open scoped BigOperators

namespace LanczosExp

def sqNorm {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ :=
  ∑ i, v i ^ 2

def spectralError {ι : Type*} (t : ℝ) (lam rhs : ι → ℝ)
    (p : Polynomial ℝ) : ι → ℝ :=
  fun i => (Real.exp (-t * lam i) - p.eval (lam i)) * rhs i

/-- Orthogonality of the degree-k monic orthogonal polynomial for the spectral
measure sum_i rhs_i^2 delta_lam_i. This is the standard Lanczos characteristic
polynomial identity, not an error estimate. -/
def OrthogonalPolynomial {ι : Type*} [Fintype ι] (k : ℕ)
    (lam rhs : ι → ℝ) (pi : Polynomial ℝ) : Prop :=
  ∀ p : Polynomial ℝ, p.degree < (k : WithBot ℕ) →
    ∑ i, (pi.eval (lam i) * rhs i) * (p.eval (lam i) * rhs i) = 0

/-- Classical Lagrange interpolation remainder, specialized to exp(-t*x).
For k distinct interpolation nodes in [a,b], pi their monic nodal polynomial,
and p the degree-<k interpolant, this follows from the repeated Rolle theorem:
f(x)-p(x) = f^(k)(xi) pi(x)/k!.
See Stoer--Bulirsch, Introduction to Numerical Analysis, 3rd ed., 2002,
section 2.1, the interpolation error formula. It is an explicit published
input to the spectral-coordinate theorem, as permitted by the problem. -/
def ExpInterpolationRemainder {ι : Type*} (k : ℕ) (t a b : ℝ)
    (lam : ι → ℝ) (pi p : Polynomial ℝ) : Prop :=
  ∀ i, ∃ xi : ℝ, xi ∈ Set.Icc a b ∧
    Real.exp (-t * lam i) - p.eval (lam i) =
      ((-t) ^ k / (k.factorial : ℝ)) * Real.exp (-t * xi) * pi.eval (lam i)

/-- Square of cosh(t*(b-a)/2), written in endpoint form to avoid square roots. -/
def factorSq (t a b : ℝ) : ℝ :=
  (Real.exp (-t * a) + Real.exp (-t * b)) ^ 2 /
    (4 * Real.exp (-t * a) * Real.exp (-t * b))

/-- Exact bounded self-adjoint PSD evolution with a source, and its orthogonal
Galerkin evolution. Zero source gives the exponential, and constant source
gives phi1. No approximation or error conclusion is included in these data. -/
structure GalerkinEvolution (H : Type*) [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] where
  A : H →L[ℝ] H
  P : H →L[ℝ] H
  rho : ℝ
  T : ℝ
  rho_nonneg : 0 ≤ rho
  time_nonneg : 0 ≤ T
  A_self : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y)
  A_pos : ∀ x, 0 ≤ inner ℝ x (A x)
  A_upper : ∀ x, inner ℝ x (A x) ≤ rho * ‖x‖ ^ 2
  P_self : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y)
  P_idem : ∀ x, P (P x) = P x
  u : ℝ → H
  uk : ℝ → H
  forcing : ℝ → H
  u_deriv : ∀ s ∈ Set.Icc 0 T, HasDerivAt u (-A (u s) + forcing s) s
  uk_deriv : ∀ s ∈ Set.Icc 0 T,
    HasDerivAt uk (-P (A (uk s)) + P (forcing s)) s
  uk_in_range : ∀ s ∈ Set.Icc 0 T, P (uk s) = uk s
  initial : uk 0 = P (u 0)

def krylovSpace {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (k : ℕ) (A : H →L[ℝ] H) (b : H) : Submodule ℝ H :=
  Submodule.span ℝ (Set.range (fun j : Fin k => (A ^ j.val) b))

/-- The operator exponential, defined by Mathlib's convergent power series. -/
def expAction {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (A : H →L[ℝ] H) (s : ℝ) (b : H) : H :=
  (NormedSpace.exp (s • (-A))) b

/-- Projector form of ordinary Galerkin/Lanczos-FA:
P exp(-s P A P) P b = V exp(-s V* A V) V* b. -/
def projectedExpAction {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (A P : H →L[ℝ] H) (s : ℝ) (b : H) : H :=
  P (expAction (P * A * P) s (P b))

/-- With P the orthogonal Krylov projector, this is exactly
max_{0 <= s <= T} min_{v in K_k} ||exp(-s A)b-v||. Continuity and boundedness
on the nonempty compact interval are proved when this definition is used. -/
def maxBestError {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (A P : H →L[ℝ] H) (b : H) (T : ℝ) : ℝ :=
  sSup ((fun s : ℝ => ‖expAction A s b - P (expAction A s b)‖) '' Set.Icc 0 T)

/-- The classical full-Lanczos Jacobi coordinate input for the early-time
corollary. After alternating basis signs, B = rho*I-J is entrywise nonnegative
and tridiagonal, so the tail coefficients are ||b||*(B^m)_{j,0}/m! with j>=k.
The norm identity below is just the power-series exponential in those
orthonormal coordinates, not an assumed error comparison. The construction
and its hypotheses are proved explicitly in THEORY.md, R6. -/
structure PositiveWalkTail {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (D : GalerkinEvolution H) (k : ℕ)
    (ι : Type*) [Fintype ι] where
  coeff : ι → ℕ → ℝ
  coeff_nonneg : ∀ i m, 0 ≤ coeff i m
  low_zero : ∀ i m, m < k → coeff i m = 0
  summable : ∀ i s, s ∈ Set.Icc 0 D.T →
    Summable (fun m => coeff i m * Real.exp (-D.rho * s) * s ^ m)
  norm_identity : ∀ s ∈ Set.Icc 0 D.T,
    ‖D.u s - D.P (D.u s)‖ ^ 2 =
      ∑ i, (∑' m, coeff i m * Real.exp (-D.rho * s) * s ^ m) ^ 2

/-- For the constant-source/phi1 flow, full Lanczos tail coordinates are
integrals of continuous nonnegative semigroup coordinates. As with
PositiveWalkTail, this is an exact orthonormal coordinate identity. -/
structure PositivePrimitiveTail {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (D : GalerkinEvolution H)
    (ι : Type*) [Fintype ι] where
  integrand : ι → ℝ → ℝ
  continuous : ∀ i, Continuous (integrand i)
  nonneg : ∀ i s, s ∈ Set.Icc 0 D.T → 0 ≤ integrand i s
  norm_identity : ∀ s ∈ Set.Icc 0 D.T,
    ‖D.u s - D.P (D.u s)‖ ^ 2 =
      ∑ i, (∫ r in (0 : ℝ)..s, integrand i r) ^ 2

end LanczosExp
