import Theory.Defs
import Mathlib.Analysis.Distribution.TemperateGrowth
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

/-!
# Non-vacuity: `φ(t, y) = t + sin y` satisfies all hypotheses (with `δ = 1`)
-/

namespace Cubature

theorem kink_hypotheses_example_aux (n : ℕ) :
    let φ : ℝ × ℝ → ℝ := fun p => p.1 + Real.sin p.2
    ContDiff ℝ (n - 1 : ℕ) φ ∧
      (∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
        1 ≤ deriv (fun t' => φ (t', y)) t) ∧
      (∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y) ∧
      ContDiff ℝ (n - 1 : ℕ) (fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
        |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ i ≤ n - 1, ∀ x : ℝ × ℝ,
        ‖iteratedFDeriv ℝ i φ x‖ ≤ C * (1 + ‖x‖) ^ N) := by
  intro φ
  have hφ : φ = fun p => p.1 + Real.sin p.2 := rfl
  have hT : φ.HasTemperateGrowth := by
    rw [hφ]
    have h1 : (fun p : ℝ × ℝ => p.1).HasTemperateGrowth :=
      (ContinuousLinearMap.fst ℝ ℝ ℝ).hasTemperateGrowth
    have h2 : (fun p : ℝ × ℝ => Real.sin p.2).HasTemperateGrowth :=
      Real.hasTemperateGrowth_sin.comp (ContinuousLinearMap.snd ℝ ℝ ℝ).hasTemperateGrowth
    exact h1.add h2
  refine ⟨?_, fun t y => ⟨?_, ?_⟩, fun t y => ?_, ?_, ⟨1, 1, fun b hb t y => ?_⟩, ?_⟩
  · exact contDiff_infty.1 hT.1 (n - 1)
  · simp only [hφ]
    fun_prop
  · simp [hφ]
  · simp only [hφ]
    fun_prop
  · have : (fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2) = fun p => Real.cos p.2 := by
      funext p
      simp [hφ]
    rw [this]
    exact Real.contDiff_cos.comp contDiff_snd
  · simp only [hφ]
    rcases Nat.eq_zero_or_pos b with rfl | hb0
    · simp only [iteratedDeriv_zero, pow_one, one_mul]
      have := Real.abs_sin_le_one y
      have := abs_add_le t (Real.sin y)
      have := abs_nonneg y
      linarith
    · rw [iteratedDeriv_const_add hb0]
      have := Real.abs_iteratedDeriv_sin_le_one b y
      have := abs_nonneg y
      have := abs_nonneg t
      simp only [pow_one, one_mul]
      linarith
  · obtain ⟨N, C, hC, h⟩ := hT.norm_iteratedFDeriv_le_uniform (n - 1)
    exact ⟨C, N, h⟩

end Cubature
