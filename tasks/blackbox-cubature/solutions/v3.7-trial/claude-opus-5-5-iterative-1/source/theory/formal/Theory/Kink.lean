import Theory.Gauss
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# First derivative of the preintegrated kink

Differentiation under the integral sign (Lipschitz domination): the kink `max(φ(t, ·), 0)` is
differentiable at `y₀` for every `t` off the (single) root of `φ(·, y₀)`, and there is no boundary
term.
-/

open MeasureTheory Filter Topology Set

namespace Cubature

theorem hasDerivAt_preintKink_aux (φ φ₂ : ℝ × ℝ → ℝ) (hφ : Continuous φ)
    (hmono : ∀ y, StrictMono fun t => φ (t, y))
    (hd : ∀ t y, HasDerivAt (fun y' => φ (t, y')) (φ₂ (t, y)) y)
    (hφ₂ : Continuous φ₂) (hb : PolyBound φ) (hb₂ : PolyBound φ₂) (y₀ : ℝ) :
    HasDerivAt (preintKink φ)
      (∫ t in {t : ℝ | 0 < φ (t, y₀)}, φ₂ (t, y₀) * stdNormalPDF t) y₀ := by
  obtain ⟨K, N, hK0, hK⟩ := hb₂.local y₀
  obtain ⟨K₀, N₀, hK₀0, hK₀⟩ := hb.local y₀
  have hcy : ∀ y, Continuous fun t : ℝ => φ (t, y) := fun y =>
    hφ.comp (continuous_id.prodMk continuous_const)
  have hS : MeasurableSet {t : ℝ | 0 < φ (t, y₀)} :=
    (isOpen_lt continuous_const (hcy y₀)).measurableSet
  have hFc : ∀ y, Continuous fun t => max (φ (t, y)) 0 * stdNormalPDF t := fun y =>
    ((hcy y).max continuous_const).mul continuous_stdNormalPDF
  have key := hasDerivAt_integral_of_dominated_loc_of_lip (μ := (volume : Measure ℝ))
    (F := fun y t => max (φ (t, y)) 0 * stdNormalPDF t)
    (F' := Set.indicator {t : ℝ | 0 < φ (t, y₀)} fun t => φ₂ (t, y₀) * stdNormalPDF t)
    (x₀ := y₀) (bound := fun t => K * (1 + |t|) ^ N * stdNormalPDF t)
    (Metric.ball_mem_nhds y₀ one_pos) ?_ ?_ ?_ ?_ (integrable_dom K N) ?_
  · have h2 := key.2
    rw [integral_indicator hS] at h2
    exact h2
  · exact Eventually.of_forall fun y => (hFc y).aestronglyMeasurable
  · refine (integrable_dom K₀ N₀).mono' (hFc y₀).aestronglyMeasurable (ae_of_all _ fun t => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
    apply mul_le_mul_of_nonneg_right _ (stdNormalPDF_nonneg t)
    calc |max (φ (t, y₀)) 0| ≤ |φ (t, y₀)| := by
          simpa using abs_max_sub_max_le_abs (φ (t, y₀)) 0 0
      _ ≤ K₀ * (1 + |t|) ^ N₀ := hK₀ t y₀ (by simp)
  · exact ((hφ₂.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable.indicator hS
  · refine ae_of_all _ fun t => LipschitzOnWith.of_dist_le_mul fun a ha b hb => ?_
    have hbd0 : 0 ≤ K * (1 + |t|) ^ N * stdNormalPDF t := by
      have := stdNormalPDF_nonneg t
      positivity
    rw [Real.coe_nnabs, abs_of_nonneg hbd0, Real.dist_eq, Real.dist_eq]
    have hmvt := (convex_ball y₀ 1).norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := fun y => φ (t, y)) (f' := fun y => φ₂ (t, y)) (C := K * (1 + |t|) ^ N)
      (fun x _ => (hd t x).hasDerivWithinAt)
      (fun x hx => by
        rw [Real.norm_eq_abs]
        exact hK t x (by simpa [Metric.mem_ball, Real.dist_eq] using hx)) hb ha
    rw [← sub_mul, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
    calc |max (φ (t, a)) 0 - max (φ (t, b)) 0| * stdNormalPDF t
        ≤ |φ (t, a) - φ (t, b)| * stdNormalPDF t :=
          mul_le_mul_of_nonneg_right (abs_max_sub_max_le_abs _ _ _) (stdNormalPDF_nonneg t)
      _ ≤ K * (1 + |t|) ^ N * |a - b| * stdNormalPDF t := by
          apply mul_le_mul_of_nonneg_right _ (stdNormalPDF_nonneg t)
          simpa [Real.norm_eq_abs] using hmvt
      _ = K * (1 + |t|) ^ N * stdNormalPDF t * |a - b| := by ring
  · have hnull : ∀ᵐ t ∂(volume : Measure ℝ), φ (t, y₀) ≠ 0 := by
      have hsub : {t : ℝ | φ (t, y₀) = 0}.Subsingleton := fun a ha b hb =>
        (hmono y₀).injective (ha.trans hb.symm)
      rw [ae_iff]
      simpa using hsub.measure_zero volume
    filter_upwards [hnull] with t ht
    have hc : Continuous fun y => φ (t, y) := hφ.comp (continuous_const.prodMk continuous_id)
    rcases ht.lt_or_gt with hneg | hpos
    · have hev : (fun y => max (φ (t, y)) 0 * stdNormalPDF t) =ᶠ[𝓝 y₀] fun _ => 0 := by
        filter_upwards [(hc.tendsto y₀).eventually (gt_mem_nhds hneg)] with y hy
        simp [max_eq_right hy.le]
      rw [Set.indicator_of_notMem (by simpa using hneg.le)]
      exact (hasDerivAt_const y₀ (0 : ℝ)).congr_of_eventuallyEq hev
    · have hev : (fun y => max (φ (t, y)) 0 * stdNormalPDF t) =ᶠ[𝓝 y₀]
          fun y => φ (t, y) * stdNormalPDF t := by
        filter_upwards [(hc.tendsto y₀).eventually (lt_mem_nhds hpos)] with y hy
        simp [max_eq_left hy.le]
      rw [Set.indicator_of_mem (by simpa using hpos)]
      exact ((hd t y₀).mul_const _).congr_of_eventuallyEq hev

end Cubature
