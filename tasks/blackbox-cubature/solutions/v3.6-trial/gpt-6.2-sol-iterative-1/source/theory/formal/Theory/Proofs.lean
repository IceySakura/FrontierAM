import Theory.GaussianRidge
import Theory.InputRegularity
import Theory.SobolevCusp

namespace Cubature

open Filter MeasureTheory ProbabilityTheory Set
open scoped Topology ContDiff ENNReal BigOperators

/-- Lowering the vertical derivative requirement by one can destroy
any prescribed top transverse mixed derivative, even for a unit jump
on an everywhere-crossing, uniformly transverse Gaussian graph. -/
theorem mixed_preintegration_vertical_order_sharp (d m : ℕ) (hm : 2 ≤ m) :
    ContDiff ℝ ((m - 1 : ℕ) : ℕ∞ω) (verticalProfile m) ∧
    (∀ j < m, ∃ B : ℝ, 0 < B ∧ ∀ t,
      |iteratedDeriv j (verticalProfile m) t| ≤ B * (1 + |t|) ^ m) ∧
    (∀ (is : List (Option (Fin d))), is.count none < m →
      Continuous (partials is (fullSurface m)) ∧
      ∀ (p : ℝ≥0∞), p ≠ ⊤ →
        MemLp (partials is (fullSurface m)) p (gaussianProduct (Option (Fin d)))) ∧
    (∀ (i : Option (Fin d)) (is : List (Option (Fin d))), (i :: is).count none < m →
      HasContinuousLastPartial i is (fullSurface m)) ∧
    (∀ (y : Fin d → ℝ) t, 1 ≤ deriv (fun s => jumpSurface m s y) t) ∧
    (∀ y : Fin d → ℝ, Function.Surjective (fun t => jumpSurface m t y)) ∧
    (∀ y : Fin d → ℝ, Tendsto (fun t => jumpSurface m t y) atTop atTop) ∧
    ContDiff ℝ ((m - 1 : ℕ) : ℕ∞ω) (preintegratedJump m : (Fin d → ℝ) → ℝ) ∧
    (∀ (i : Fin d) (is : List (Fin d)), is.length + 1 = m →
      ¬ HasContinuousLastPartial i is (preintegratedJump m)) := by
  refine ⟨contDiff_verticalProfile hm, vertical_polynomial_bound hm,
    input_derivatives_continuous_memLp hm, input_hasContinuousLastPartial hm,
    ?_, ?_, ?_, ?_, no_continuous_top_partial hm⟩
  · intro y t
    have hd := (hasDerivAt_verticalProfile hm t).sub_const (∑ i, y i)
    exact hd.deriv ▸ one_le_verticalDerivative m t
  · intro y h
    obtain ⟨t, ht⟩ := vertical_surjective hm (h + ∑ i, y i)
    refine ⟨t, ?_⟩
    simp [jumpSurface, ht]
  · intro y
    apply tendsto_atTop.mpr
    intro a
    filter_upwards [eventually_ge_atTop (a + ∑ i, y i)] with t ht
    have hpow : 0 ≤ positivePower m t := by unfold positivePower; positivity
    unfold jumpSurface verticalProfile
    linarith
  · rw [show (preintegratedJump m : (Fin d → ℝ) → ℝ) =
      (ridgeTail hm) ∘ (fun y => ∑ i, y i) from funext (preintegrated_eq_ridge hm)]
    apply (contDiff_ridgeTail hm).comp
    fun_prop

/-- At vertical order one a uniformly single-root jump can also lose the
second *weak* derivative in Gaussian L², not just classical continuity. -/
theorem gaussian_monotone_cusp_not_sobolev_two :
    ∃ e : ℝ ≃ₜ ℝ,
      (∀ s, e s = cuspCutpoint s) ∧
      ContDiff ℝ 1 (e.symm : ℝ → ℝ) ∧
      (∀ t, |e.symm t| ≤ |t| ∧
        0 < deriv (e.symm : ℝ → ℝ) t ∧ deriv (e.symm : ℝ → ℝ) t ≤ 1) ∧
      (∀ s, preintegratedCusp s =
        ∫ t, (if 0 < e.symm t - s then (1 : ℝ) else 0) ∂(gaussianReal 0 1)) ∧
      ContDiff ℝ 1 preintegratedCusp ∧
      (∀ s ∈ Ioo (0 : ℝ) (1/16),
        ((3/8 : ℝ) * gaussianPDFReal 0 1 1) / Real.sqrt s ≤
          -deriv (deriv preintegratedCusp) s) ∧
      (∀ g : ℝ → ℝ,
        g =ᵐ[volume.restrict (Ioo (0 : ℝ) (1/16))] deriv (deriv preintegratedCusp) →
          ¬ MemLp g 2 (gaussianReal 0 1)) := by
  refine ⟨cuspHomeomorph, cuspHomeomorph_apply, cuspInverse_smooth, cuspInverse_bounds,
    cusp_eq_monotone_preintegration, ?_, cusp_second_singular, cusp_second_no_L2_version⟩
  rw [show preintegratedCusp = gaussianTail ∘ cuspCutpoint from funext cusp_eq_tail]
  exact (contDiff_gaussianTail.of_le (by simp)).comp cutpoint_contDiff

end Cubature
