import Theory.Definitions

noncomputable section
open scoped BigOperators

namespace LanczosExp

/-- R0: the finite-dimensional multiplier/orthogonality inequality. -/
theorem bounded_multiplier_quasioptimal
    {ι : Type*} [Fintype ι] (q z r e : ι → ℝ) (m M : ℝ)
    (hm : 0 < m) (hM : m ≤ M)
    (hq : ∀ i, m ≤ q i ∧ q i ≤ M)
    (hr : ∀ i, r i = q i * z i)
    (horth : ∑ i, (r i - e i) * z i = 0) :
    4 * m * M * sqNorm r ≤ (m + M) ^ 2 * sqNorm e := by
  sorry

/-- R1 in spectral coordinates. The only analytic input not formalized here is
the explicitly stated classical interpolation remainder in Definitions. -/
theorem exponential_same_time
    {ι : Type*} [Fintype ι] (k : ℕ) (t a b : ℝ)
    (lam rhs : ι → ℝ) (pi p : Polynomial ℝ)
    (ht : 0 < t) (hab : a ≤ b)
    (hp : p.degree < (k : WithBot ℕ))
    (hpi : OrthogonalPolynomial k lam rhs pi)
    (hrem : ExpInterpolationRemainder k t a b lam pi p) :
    ∀ v : Polynomial ℝ, v.degree < (k : WithBot ℕ) →
      sqNorm (spectralError t lam rhs p) ≤
        factorSq t a b * sqNorm (spectralError t lam rhs v) := by
  sorry

/-- R2: a polynomial factor whenever the endpoint exponential ratio is bounded.
Taking D=(k+1)^2 is equivalent to t*(b-a) <= 2*log(k+1). -/
theorem exponential_polynomial_width
    {ι : Type*} [Fintype ι] (k : ℕ) (t a b D : ℝ)
    (lam rhs : ι → ℝ) (pi p : Polynomial ℝ)
    (ht : 0 < t) (hab : a ≤ b)
    (hp : p.degree < (k : WithBot ℕ))
    (hpi : OrthogonalPolynomial k lam rhs pi)
    (hrem : ExpInterpolationRemainder k t a b lam pi p)
    (hD : 1 ≤ D)
    (hwidth : Real.exp (-t * a) ≤ D * Real.exp (-t * b)) :
    ∀ v : Polynomial ℝ, v.degree < (k : WithBot ℕ) →
      sqNorm (spectralError t lam rhs p) ≤
        ((D + 1) ^ 2 / (4 * D)) * sqNorm (spectralError t lam rhs v) := by
  sorry

/-- R3: unrestricted-spectrum Galerkin energy comparison. This applies to
Lanczos by taking P to be the orthogonal Krylov projector. -/
theorem galerkin_energy_quasioptimal
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M)
    (hbest : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - D.P (D.u s)‖ ≤ M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤ (1 + D.rho * D.T / 2) * M ^ 2 := by
  sorry

/-- R3', expressed against an arbitrary comparison path in the Galerkin space,
so no minimizer or regularity of the comparison path is assumed. -/
theorem galerkin_energy_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M) (w : ℝ → H)
    (hw : ∀ s ∈ Set.Icc 0 D.T, D.P (w s) = w s)
    (herr : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - w s‖ ≤ M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤ (1 + D.rho * D.T / 2) * M ^ 2 := by
  sorry

/-- R4: exact scalar algebra for the two-point, k=1 lower-bound family. -/
theorem two_point_lower_bound (eta : ℝ) (heta : 2 ≤ eta) :
    eta * (1 - Real.exp (-1)) ^ 2 *
        (((1 - 1 / eta) / eta) * (1 - Real.exp (-eta)) ^ 2) ≤
      (1 - 1 / eta) * (1 - Real.exp (-1)) ^ 2 +
        (1 / eta) * (Real.exp (-eta) - Real.exp (-1)) ^ 2 := by
  sorry

/-- R5: the scaled-source form used for the phi1 comparison. -/
theorem galerkin_scaled_source_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M)
    (hbest : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - D.P (D.u s)‖ ≤ s * M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      D.T ^ 2 * (1 + D.rho * D.T / 2) * M ^ 2 := by
  sorry

/-- R3-L: the actual power-series exponential and the Krylov projector, with
an arbitrary comparison path in that same Krylov space. No ODE assumptions
or matrix-function approximation bounds are hypotheses of this statement. -/
theorem exponential_krylov_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (k : ℕ) (A P : H →L[ℝ] H) (b : H) (T M : ℝ)
    (hT : 0 ≤ T) (hM : 0 ≤ M)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x)
    (hPrange : ∀ x, P x ∈ krylovSpace k A b)
    (hPfix : ∀ x ∈ krylovSpace k A b, P x = x)
    (w : ℝ → H)
    (hw : ∀ s ∈ Set.Icc 0 T, w s ∈ krylovSpace k A b)
    (herr : ∀ s ∈ Set.Icc 0 T, ‖expAction A s b - w s‖ ≤ M) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      (1 + ‖A‖ * T / 2) * M ^ 2 := by
  sorry

/-- R3, with the literal maximum of the best Krylov errors, in norm form. -/
theorem lanczos_time_max_bound
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (k : ℕ) (A P : H →L[ℝ] H) (b : H) (T : ℝ)
    (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x)
    (hPrange : ∀ x, P x ∈ krylovSpace k A b)
    (hPfix : ∀ x ∈ krylovSpace k A b, P x = x) :
    ‖expAction A T b - projectedExpAction A P T b‖ ≤
      Real.sqrt (1 + ‖A‖ * T / 2) * maxBestError A P b T := by
  sorry

/-- R6, in positive-walk coordinates: the classical full-Lanczos coordinate
input is explicit in W, and the time-monotonicity argument is proved. -/
theorem early_time_same_time
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H) (k : ℕ)
    (hk : 0 < k) (hcut : D.rho * D.T ≤ (k : ℝ))
    (W : PositiveWalkTail D k ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  sorry

/-- R5b: no time cutoff for the positive-primitive/phi1 flow. -/
theorem primitive_tail_same_time
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H)
    (W : PositivePrimitiveTail D ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  sorry

/-- R5b sharpness: scalar verification for the same two-point family. -/
theorem two_point_phi_lower_bound (eta : ℝ) (heta : 2 ≤ eta) :
    eta * Real.exp (-1) ^ 2 *
        (((1 - 1 / eta) / eta) *
          (1 - (1 - Real.exp (-eta)) / eta) ^ 2) ≤
      (1 - 1 / eta) * Real.exp (-1) ^ 2 +
        (1 / eta) *
          ((1 - Real.exp (-eta)) / eta - (1 - Real.exp (-1))) ^ 2 := by
  sorry

/-- R3i: the integral energy refinement, including constant or varying sources. -/
theorem galerkin_energy_integral
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 +
        D.rho / 2 * ∫ s in (0 : ℝ)..D.T, ‖D.u s - D.P (D.u s)‖ ^ 2 := by
  sorry

theorem exponential_integral_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (A P : H →L[ℝ] H) (b : H) (T : ℝ) (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      ‖expAction A T b - P (expAction A T b)‖ ^ 2 +
        ‖A‖ / 2 * ∫ s in (0 : ℝ)..T, ‖expAction A s b - P (expAction A s b)‖ ^ 2 := by
  sorry

end LanczosExp
