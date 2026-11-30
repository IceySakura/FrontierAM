import Theory.Spectrum
import Mathlib.MeasureTheory.Integral.Pi

namespace Cubature

open MeasureTheory
open scoped BigOperators

/-- Independent group laws yield the joint Haar moment. The premises concern
only evaluations within individual groups, and allow an arbitrary finite
selection of nonconstant tags. -/
theorem product_pair_moment {J : Type*} [Fintype J] {Ω : J → Type*}
    [∀ j, MeasurableSpace (Ω j)] (μ : ∀ j, Measure (Ω j))
    [∀ j, IsProbabilityMeasure (μ j)] {n : ℕ}
    (φ : ∀ j, ℕ → Fin n → Ω j → ℝ) (ρ : J → ℕ → ℝ)
    (hφ : ∀ j a b i k, (∫ x, φ j a i x * φ j b k x ∂μ j) =
      if a = b then (if i = k then 1 else ρ j a) else 0)
    (a b : J → ℕ) (i k : Fin n) :
    (∫ x : (j : J) → Ω j, (∏ j, φ j (a j) i (x j)) * (∏ j, φ j (b j) k (x j))
        ∂Measure.pi μ) =
      if a = b then (if i = k then 1 else ∏ j, ρ j (a j)) else 0 := by
  classical
  have he (x : (j : J) → Ω j) :
      (∏ j, φ j (a j) i (x j)) * (∏ j, φ j (b j) k (x j)) =
      ∏ j, φ j (a j) i (x j) * φ j (b j) k (x j) := by
    rw [Finset.prod_mul_distrib]
  simp_rw [he]
  rw [integral_fintype_prod_eq_prod (fun j x => φ j (a j) i x * φ j (b j) k x)]
  simp_rw [hφ]
  by_cases h : a = b
  · subst b
    by_cases hi : i = k <;> simp [hi]
  · have hj : ∃ j, a j ≠ b j := by
      by_contra hh
      push_neg at hh
      exact h (funext hh)
    obtain ⟨j, hj⟩ := hj
    rw [if_neg h, Finset.prod_eq_zero (Finset.mem_univ j)]
    simp [hj]

/-- Turning the product of marginal pair multipliers into the joint gain.
Coordinates with a constant Haar factor have multiplier one. -/
theorem independent_group_gain {J : Type*} [Fintype J] [DecidableEq J] (n : ℝ) (S : Finset J)
    (g : J → ℝ) :
    1+(n-1)*(∏ j, if j ∈ S then (g j-1)/(n-1) else 1) = tensorGain n S g := by
  classical
  rw [tensorGain, ← Finset.prod_filter]
  simp

end Cubature
