import Theory.Audit
import Theory.Spectrum

namespace Cubature

open MeasureTheory
open scoped ENNReal BigOperators

variable {Ω : Type*} [MeasurableSpace Ω]

noncomputable def blockMean {m : ℕ} (y : Fin m → Ω → ℝ) (ω : Ω) : ℝ :=
  (∑ j, y j ω) / (m : ℝ)

noncomputable def withinVariance {m : ℕ} (μ : Measure Ω) (y : Fin m → Ω → ℝ) : ℝ :=
  (∑ j, ((∫ ω, (y j ω)^2 ∂μ) - (∫ ω, y j ω ∂μ)^2)) / (m : ℝ)

noncomputable def observedCenter {m : ℕ} (y : Fin m → Ω → ℝ) (ω : Ω × Ω) : ℝ :=
  (blockMean y ω.1 + blockMean y ω.2)/2

noncomputable def observedSpread {m : ℕ} (y : Fin m → Ω → ℝ) (ω : Ω × Ω) : ℝ :=
  (∑ j, (y j ω.1-y j ω.2)^2/2)/(m : ℝ)

noncomputable def auditedAnswer {m : ℕ} (y : Fin m → Ω → ℝ)
    (T floor : ℝ) (ω : Ω × Ω) : ℝ :=
  projectAnswer T (observedCenter y ω) (auditRadius (2*(m : ℝ)) floor (observedSpread y ω))

noncomputable def auditBudget (m : ℕ) (v floor target truncated : ℝ) : ℝ :=
  (116*v+4*floor^2)/(2*(m : ℝ)) + 4*(truncated-target)^2

private theorem paired_square_int {μ : Measure Ω} [IsProbabilityMeasure μ] (f : Ω → ℝ)
    (hf : Integrable f μ) (hfs : Integrable (fun x => f x ^ 2) μ) (c : ℝ) :
    Integrable (fun x : Ω × Ω => (f x.1+c*f x.2)^2) (μ.prod μ) := by
  have h1 : Integrable (fun x : Ω × Ω => f x.1 ^ 2) (μ.prod μ) := hfs.comp_fst μ
  have h2 : Integrable (fun x : Ω × Ω => f x.2 ^ 2) (μ.prod μ) := hfs.comp_snd μ
  have h3 : Integrable (fun x : Ω × Ω => f x.1 * f x.2) (μ.prod μ) := hf.mul_prod hf
  have heq : (fun x : Ω × Ω => (f x.1 + c*f x.2)^2) =
      fun x => (f x.1)^2 + c^2*(f x.2)^2 + (2*c)*(f x.1*f x.2) := by
    funext x
    ring
  rw [heq]
  exact (h1.add (h2.const_mul _)).add (h3.const_mul _)

private theorem spread_integrable {m : ℕ} {μ : Measure Ω} [IsProbabilityMeasure μ]
    {y : Fin m → Ω → ℝ} (hi : ∀ j, Integrable (y j) μ)
    (hs : ∀ j, Integrable (fun x => (y j x) ^ 2) μ) :
    Integrable (observedSpread y) (μ.prod μ) := by
  unfold observedSpread
  apply Integrable.div_const
  apply integrable_finsetSum
  intro j _
  apply Integrable.div_const
  simpa [sub_eq_add_neg] using paired_square_int (y j) (hi j) (hs j) (-1)

private theorem spread_integral {m : ℕ} {μ : Measure Ω} [IsProbabilityMeasure μ]
    {y : Fin m → Ω → ℝ} (hi : ∀ j, Integrable (y j) μ)
    (hs : ∀ j, Integrable (fun x => (y j x)^2) μ) :
    (∫ ω, observedSpread y ω ∂μ.prod μ) = withinVariance μ y := by
  unfold observedSpread withinVariance
  rw [integral_div, integral_finsetSum _]
  · simp_rw [paired_dispersion (y _) (hi _) (hs _)]
  · intro j _
    apply Integrable.div_const
    simpa [sub_eq_add_neg] using paired_square_int (y j) (hi j) (hs j) (-1)

/-- The full assurance rule, conditional on an arbitrary provisional
history. No condition is placed on the tentative estimate. -/
theorem certified_audit {m : ℕ} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (hm : 2 ≤ m) (y : Fin m → Ω → ℝ)
    (hMeas : ∀ j, Measurable (y j)) (hi : ∀ j, Integrable (y j) μ)
    (hs : ∀ j, Integrable (fun x => (y j x)^2) μ)
    (T floor target truncated : ℝ) (hf : 0 ≤ floor)
    (hZ : (∫ x, blockMean y x ∂μ) = truncated)
    (hS : Integrable (fun x => (blockMean y x-truncated)^2) μ)
    (W : HaarLaw μ m (withinVariance μ y) (fun x => blockMean y x-truncated)) :
    Integrable (fun w => (auditedAnswer y T floor w-target)^2) (μ.prod μ) ∧
    (∫ w, (auditedAnswer y T floor w-target)^2 ∂μ.prod μ) ≤
      auditBudget m (withinVariance μ y) floor target truncated := by
  have hp : (0 : ℝ) < m := by exact_mod_cast (by omega : 0 < m)
  have hB : Measurable (blockMean y) := by
    unfold blockMean
    fun_prop
  have hC : Measurable (observedCenter y) := by
    unfold observedCenter
    fun_prop
  have hR : Measurable (observedSpread y) := by
    unfold observedSpread
    fun_prop
  have hzI : Integrable (blockMean y) μ := by
    unfold blockMean
    apply Integrable.div_const
    exact integrable_finsetSum _ (fun j _ => hi j)
  let minus := fun x => blockMean y x-truncated
  have hminus : Integrable minus μ := hzI.sub (integrable_const _)
  have hzero : ∫ x, minus x ∂μ = 0 := by
    simp [minus, integral_sub hzI (integrable_const _), hZ]
  have hcEq : (fun w : Ω × Ω => (observedCenter y w-truncated)^2) =
      fun w => ((minus w.1 + minus w.2)/2)^2 := by
    funext w
    unfold observedCenter
    dsimp [minus]
    ring
  have hCInt : Integrable (fun w => (observedCenter y w-truncated)^2) (μ.prod μ) := by
    rw [hcEq]
    simp_rw [div_pow]
    apply Integrable.div_const
    simpa using paired_square_int minus hminus hS 1
  have hCBound : (∫ w, (observedCenter y w-truncated)^2 ∂μ.prod μ) ≤
      4*withinVariance μ y/(2*(m : ℝ)) := by
    rw [hcEq, paired_average_mse minus hminus hS hzero]
    have h := grouped_l2_bound hm W
    change (∫ x, minus x^2 ∂μ) ≤ _ at h
    calc
      _ ≤ (4*withinVariance μ y/(m : ℝ))/2 := by linarith
      _ = _ := by ring
  have hRInt := spread_integrable hi hs
  have hrpos (w : Ω × Ω) : 0 ≤ observedSpread y w := by
    unfold observedSpread
    positivity
  obtain ⟨hint, hbound⟩ := projected_mse_core T (observedCenter y) (observedSpread y)
    (2*(m : ℝ)) floor target truncated (by positivity) hf hrpos hC hR hCInt hRInt
  refine ⟨hint, hbound.trans ?_⟩
  rw [spread_integral hi hs]
  unfold auditBudget
  calc
    _ ≤ 4 * (4*withinVariance μ y/(2*(m : ℝ)) + 25*withinVariance μ y/(2*(m : ℝ)) +
        floor^2/(2*(m : ℝ))+(truncated-target)^2) := by linarith only [hCBound]
    _ = _ := by ring

theorem projected_failure_le {μ : Measure Ω} [IsProbabilityMeasure μ] (answer : Ω → ℝ)
    (target u B : ℝ) (hu : 0 < u)
    (hI : Integrable (fun x => (answer x-target)^2) μ)
    (hM : (∫ x, (answer x-target)^2 ∂μ) ≤ B) :
    μ.real {x | u ≤ |answer x-target|} ≤ B/u^2 := by
  apply (le_div_iff₀ (by positivity : 0 < u^2)).2
  have hset : {x | u ≤ |answer x-target|} ⊆ {x | u^2 ≤ (answer x-target)^2} := by
    intro x hx
    change u ≤ |answer x-target| at hx
    change u^2 ≤ (answer x-target)^2
    rw [← sq_abs (answer x-target)]
    exact pow_le_pow_left₀ hu.le hx 2
  have hmon := measureReal_mono (μ := μ) hset
  have hf := mul_meas_ge_le_integral_of_nonneg
    (μ := μ) (ae_of_all _ fun x => sq_nonneg (answer x-target)) hI (u^2)
  rw [mul_comm]
  exact (mul_le_mul_of_nonneg_left hmon (sq_nonneg u)).trans (hf.trans hM)

/-- An unchanged provisional answer of error at least `t` is part of
the audit's error event, even under a misclassified provisional history. -/
theorem harmful_acceptance_le {m : ℕ} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (y : Fin m → Ω → ℝ) (T floor target t B : ℝ) (ht : 0 < t)
    (hI : Integrable (fun w => (auditedAnswer y T floor w-target)^2) (μ.prod μ))
    (hM : (∫ w, (auditedAnswer y T floor w-target)^2 ∂μ.prod μ) ≤ B) :
    (μ.prod μ).real {w | auditedAnswer y T floor w = T ∧ t ≤ |T-target|} ≤ B/t^2 := by
  have hsub : {w | auditedAnswer y T floor w = T ∧ t ≤ |T-target|} ⊆
      {w | t ≤ |auditedAnswer y T floor w-target|} := by
    intro w hw
    change auditedAnswer y T floor w = T ∧ t ≤ |T-target| at hw
    change t ≤ |auditedAnswer y T floor w-target|
    simpa [hw.1] using hw.2
  exact (measureReal_mono hsub).trans
    (projected_failure_le (auditedAnswer y T floor) target t B ht hI hM)

end Cubature
