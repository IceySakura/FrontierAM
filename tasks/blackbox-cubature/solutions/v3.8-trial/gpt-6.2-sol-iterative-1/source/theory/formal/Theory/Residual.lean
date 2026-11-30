import Theory.Routing
import Mathlib.Probability.Moments.Variance
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace Cubature

open MeasureTheory ProbabilityTheory

variable {X : Type*} [MeasurableSpace X]

/-- The amplitude is the difference of two values from opposite sides,
so only the smooth background's change is an error. -/
theorem amplified_bracket_error {Z : Type*} [PseudoMetricSpace Z]
    (B : Z → ℝ) (hB : ∀ x y, |B x-B y| ≤ 4*dist x y)
    (xIn xOut : Z) (A : ℝ) :
    |(B xIn + A - B xOut)-A| ≤ 4 * dist xIn xOut := by
  convert hB xIn xOut using 1
  congr 1
  ring

/-- Estimate the residual separately in the band and in its complement.
The sum of the three means is valid for any measurable control and band. -/
theorem line_mean_partition {μ : Measure X} {J : Set X}
    (hJ : MeasurableSet J) {f g : X → ℝ} (hf : Integrable f μ) (hg : Integrable g μ)
    {w₀ w₁ : ℝ} (h₀ : w₀ ≠ 0) (h₁ : w₁ ≠ 0) :
    (∫ x, g x ∂μ) + w₀ * ((∫ x in J, f x-g x ∂μ)/w₀) +
      w₁ * ((∫ x in Jᶜ, f x-g x ∂μ)/w₁) = (∫ x, f x ∂μ) := by
  have hsub : Integrable (fun x => f x-g x) μ := hf.sub hg
  have hs := integral_add_compl hJ hsub
  have hterm (z w : ℝ) (hw : w ≠ 0) : w*(z/w) = z := by field_simp
  rw [hterm _ _ h₀,hterm _ _ h₁,add_assoc,hs,integral_sub hf hg]
  ring

/-- Variance contribution of the two line corrections. `inner` is an
indicator; `outer` is the signed difference from the fitted step. -/
theorem digital_residual_variance {μ : Measure X} [IsProbabilityMeasure μ]
    (inner outer : X → ℝ) (A b constant : ℝ)
    (hi : MemLp inner 2 μ) (ho : MemLp outer 2 μ)
    (h_indep : IndepFun inner outer μ) (hmi : Measurable inner) (hmo : Measurable outer)
    (hbin : ∀ᵐ x ∂μ, 0 ≤ inner x ∧ inner x ≤ 1)
    (hdisc : ∀ᵐ x ∂μ, outer x = 0 ∨ outer x = 1 ∨ outer x = -1) :
    variance (fun x => A * (constant + b*inner x+(1-b)*outer x)) μ ≤
      A^2 * (b^2/4+(1-b)^2*(μ.real {x | outer x ≠ 0})) := by
  have hconst : (fun x => A * (constant + b*inner x+(1-b)*outer x)) =
      fun x => A*constant + A*(b*inner x+(1-b)*outer x) := by
    funext x
    ring
  have hmi' : Measurable (fun x => b*inner x+(1-b)*outer x) := by fun_prop
  have hmi2 : Measurable (fun x => A*(b*inner x+(1-b)*outer x)) := by fun_prop
  have hind' : IndepFun (fun x => b*inner x) (fun x => (1-b)*outer x) μ :=
    h_indep.comp (measurable_const_mul b) (measurable_const_mul (1-b))
  have hIcc : ∀ᵐ x ∂μ, inner x ∈ Set.Icc (0 : ℝ) 1 := hbin
  have hv1 := variance_le_sq_of_bounded hIcc hmi.aemeasurable
  have hset : MeasurableSet {x | outer x ≠ 0} := (hmo (measurableSet_singleton (0 : ℝ))).compl
  have hq : (∫ x, outer x^2 ∂μ) = μ.real {x | outer x ≠ 0} := by
    have heq : (fun x => outer x^2) =ᵐ[μ] Set.indicator {x | outer x ≠ 0} (fun _ => (1 : ℝ)) := by
      filter_upwards [hdisc] with x hx
      rcases hx with hx | hx | hx <;> simp [Set.indicator, hx]
    rw [integral_congr_ae heq,integral_indicator hset]
    simp
  have hv2 := variance_le_expectation_sq (μ := μ) hmo.aestronglyMeasurable
  change variance outer μ ≤ (∫ x, outer x^2 ∂μ) at hv2
  rw [hq] at hv2
  rw [hconst,variance_const_add hmi2.aestronglyMeasurable,variance_const_mul,
      hind'.variance_fun_add (hi.const_mul _) (ho.const_mul _),
      variance_const_mul,variance_const_mul]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
  apply add_le_add
  · have hi' : variance inner μ ≤ 1/4 := by norm_num at hv1 ⊢; exact hv1
    simpa [div_eq_mul_inv,mul_assoc] using mul_le_mul_of_nonneg_left hi' (sq_nonneg b)
  · exact mul_le_mul_of_nonneg_left hv2 (sq_nonneg _)

end Cubature
