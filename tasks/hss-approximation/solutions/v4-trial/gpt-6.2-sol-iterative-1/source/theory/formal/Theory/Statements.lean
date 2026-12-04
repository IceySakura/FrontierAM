import Theory.Model

open scoped BigOperators Matrix
open MeasureTheory ProbabilityTheory

namespace HSSApprox

theorem panel_annihilation {a b c r s m : Type*}
    [Fintype b] [Fintype c] [Fintype r] [Fintype s]
    (D : Matrix a b ℝ) (G : Matrix b r ℝ) (T : Matrix r s ℝ)
    (M : Matrix a c ℝ) (F : Matrix c s ℝ) (Q : Matrix s m ℝ)
    (hn : T * Q = 0) :
    (D * (G * T) + M * F) * Q = M * (F * Q) := by
  sorry

theorem path_regression_noise {a b c p : Type*}
    [Fintype b] [Fintype c] [Fintype p] [DecidableEq c]
    (A : Matrix a b ℝ) (Z : Matrix b c ℝ) (H : Matrix b p ℝ) (J : Matrix p c ℝ)
    (hj : (Zᵀ * H) * J = 1) :
    (A * H) * J - A * Z = ((A - (A * Z) * Zᵀ) * H) * J := by
  sorry

theorem frob_pythagoras {a b : Type*} [Fintype a] [Fintype b]
    (X Y : Matrix a b ℝ) (h : Xᵀ * Y = 0) :
    frobSq (X + Y) = frobSq X + frobSq Y := by
  sorry

theorem double_projection_pythagoras {a b : Type*} [Fintype a] [Fintype b]
    (A : Matrix a b ℝ) (P : Matrix a a ℝ) (V : Matrix b b ℝ)
    (ht : Pᵀ = P) (hp : P * P = P) :
    frobSq (A - P*A*V) = frobSq (A - P*A) + frobSq (P*A - P*A*V) := by
  sorry

theorem wavelet_rotate {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (R : Matrix a b ℝ) (Q : Matrix a a ℝ)
    (hr : R * Rᵀ = 1) (hq : Q * Qᵀ = 1) :
    (Q*R) * (Q*R)ᵀ = 1 := by
  sorry

theorem wavelet_frob_isometry {a b c : Type*}
    [Fintype a] [Fintype b] [Fintype c] [DecidableEq b]
    (A : Matrix a b ℝ) (R : Matrix b c ℝ) (hr : R * Rᵀ = 1) :
    frobSq (A * R) = frobSq A := by
  sorry

theorem wavelet_average {Ω a b c e : Type*}
    [Fintype Ω] [Fintype a] [Fintype b] [Fintype c] [Fintype e]
    [DecidableEq b] [DecidableEq c]
    (A : Matrix a b ℝ) (w : Ω → ℝ) (H : Ω → Matrix b c ℝ)
    (R : Ω → Matrix c e ℝ) (hr : ∀ j, R j * (R j)ᵀ = 1)
    (hc : (∑ j, w j • (H j * (H j)ᵀ)) = 1) :
    ∑ j, w j * frobSq ((A * H j) * R j) = frobSq A := by
  sorry

theorem signed_rows_covariance {b c : Type*} [Fintype b] [Fintype c] [DecidableEq b]
    (C : Matrix b c ℝ) (h : ∀ i, (C*Cᵀ) i i = 1) :
    (∑ s : b → Bool, ((Fintype.card (b → Bool) : ℝ)⁻¹) •
      (signedRows C s * (signedRows C s)ᵀ)) = 1 := by
  sorry

theorem rank_cut_factors {L k : ℕ} (A : Mat L k)
    (h : ∀ ell id : ℕ, 1 ≤ ell → ell ≤ L → id < 2^ell →
      (∃ U : Matrix (InNode (L := L) (k := k) ell id) (Fin k) ℝ,
        ∃ W : Matrix (Fin k) (OutNode (L := L) (k := k) ell id) ℝ, offRow A ell id = U * W) ∧
      (∃ V : Matrix (Fin k) (InNode (L := L) (k := k) ell id) ℝ,
        ∃ W : Matrix (OutNode (L := L) (k := k) ell id) (Fin k) ℝ, offCol A ell id = W * V)) :
    IsHSS A := by
  sorry

/-- The probability argument in Sections 3 through 5 is not yet formalized. -/
theorem panels_expected_error {L k : ℕ} (hL : 1 ≤ L) (hk : 1 ≤ k)
    (A : Mat L k) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → Panels L k) (B : Ω → Mat L k)
    (hindep : iIndepFun (fun c w => (X w).entry c) μ)
    (hGaussian : ∀ c, Measure.map (fun w => (X w).entry c) μ = gaussianReal 0 1)
    (hMeas : ∀ c, Measurable (fun w => (X w).entry c))
    (hOut : ∀ᵐ w ∂μ, Output A (X w) (B w))
    (hB : ∀ i j, Measurable (fun w => B w i j)) :
    q L k = (10*k+32)*L+4*k+2 ∧
    (∀ᵐ w ∂μ, IsHSS (B w)) ∧
    Integrable (fun w => frobSq (A - B w)) μ ∧
    ∫ w, frobSq (A - B w) ∂μ ≤ factor L k * optimum A := by
  sorry

end HSSApprox
