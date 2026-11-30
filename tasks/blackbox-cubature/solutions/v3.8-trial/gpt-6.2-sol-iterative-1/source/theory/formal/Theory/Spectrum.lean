import Theory.Moments
import Mathlib.Topology.Algebra.Order.LiminfLimsup

namespace Cubature

open MeasureTheory Filter
open scoped Topology BigOperators

/-- The active groups of a nonconstant Haar tensor in a Cartesian cell. -/
structure HaarTag where
  digits : ℕ
  two_le_digits : 2 ≤ digits
  groups : ℕ
  support : Finset (Fin groups)
  support_nonempty : support.Nonempty
  active : Fin groups → ℕ
  depth : Fin groups → ℕ
  active_range : ∀ j ∈ support, 1 ≤ active j ∧ active j ≤ 3

noncomputable def HaarTag.gain (h : HaarTag) : ℝ :=
  tensorGain (2 ^ h.digits) h.support (fun j => localGain h.digits (h.active j) (h.depth j))

theorem HaarTag.gain_le (h : HaarTag) : h.gain ≤ 4 := by
  have hi : (2 : ℝ)^2 ≤ 2^h.digits := pow_le_pow_right₀ (by norm_num) h.two_le_digits
  apply tensorGain_le_four (by linarith) _ h.support_nonempty
  intro j hj
  exact localGain_bounds _ _ _ (h.active_range j hj)

/-- A Haar description of a centered, equal-weight randomized rule.
For approximation level `l`, the tags are the nonconstant terms of its
cellwise dyadic conditional expectation. The two limits express
Parseval in the sampling space and L2 continuity of the point average,
respectively. The covariance premise is the digit-level two-point law. -/
structure HaarLaw {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (n : ℕ) (withinCellVariance : ℝ) (centeredAverage : Ω → ℝ) where
  terms : ℕ → ℕ
  tag : ∀ l, Fin (terms l) → HaarTag
  coefficient : ∀ l, Fin (terms l) → ℝ
  evaluation : ∀ l, Fin (terms l) → Fin n → Ω → ℝ
  product_integrable : ∀ l a b i j,
    Integrable (fun x => evaluation l a i x * evaluation l b j x) μ
  pair_moment : ∀ l a b i j,
    (∫ x, evaluation l a i x * evaluation l b j x ∂μ) =
      if a = b then if i = j then 1 else ((tag l a).gain - 1) / ((n : ℝ)-1)
      else 0
  energy_limit : Tendsto (fun l => ∑ a, (coefficient l a)^2) atTop (𝓝 withinCellVariance)
  error_limit : Tendsto (fun l => ∫ x,
    ((∑ a, coefficient l a * (∑ i, evaluation l a i x)) / (n : ℝ))^2 ∂μ)
    atTop (𝓝 (∫ x, (centeredAverage x)^2 ∂μ))

theorem grouped_l2_bound {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {n : ℕ} (hn : 2 ≤ n) {v : ℝ} {g : Ω → ℝ} (W : HaarLaw μ n v g) :
    (∫ x, (g x)^2 ∂μ) ≤ 4*v/(n : ℝ) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast (by omega : 0 < n)
  have hn1 : (n : ℝ)-1 ≠ 0 := by
    have h : (2 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  apply le_of_tendsto_of_tendsto W.error_limit
    ((tendsto_const_nhds.mul W.energy_limit).div_const (n : ℝ))
  apply Eventually.of_forall
  intro l
  dsimp only
  rw [haar_polynomial_mse (by omega) (W.evaluation l) (W.coefficient l)
      (fun a => ((W.tag l a).gain - 1) / ((n : ℝ)-1)) (W.product_integrable l) (W.pair_moment l)]
  have hg (a : Fin (W.terms l)) :
      1+((n : ℝ)-1)*(((W.tag l a).gain-1)/((n : ℝ)-1)) = (W.tag l a).gain := by
    field_simp
    ring
  simp_rw [hg, Finset.mul_sum]
  apply div_le_div_of_nonneg_right _ hn0.le
  apply Finset.sum_le_sum
  intro a _
  rw [mul_comm 4]
  exact mul_le_mul_of_nonneg_left (W.tag l a).gain_le (sq_nonneg _)

end Cubature
