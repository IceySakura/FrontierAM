import Theory.GeneralD.Mix
import Mathlib.Analysis.Calculus.Deriv.Pi
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-!
# Non-vacuity of the class `MixK`: smooth functions with temperate growth belong to every class
-/

namespace Cubature.GeneralD

variable {m : ℕ}

lemma norm_prod_le' (t : ℝ) (y : Fin m → ℝ) : ‖((t, y) : ℝ × (Fin m → ℝ))‖ ≤ |t| + ‖y‖ := by
  rw [Prod.norm_def, Real.norm_eq_abs]
  exact max_le (le_add_of_nonneg_right (norm_nonneg y)) (le_add_of_nonneg_left (abs_nonneg t))

/-- A function all of whose derivatives have polynomial growth is in every class `MixK a β`. -/
theorem MixK.of_TG_aux : ∀ a (β : Fin m → ℕ), ∀ G : ℝ × (Fin m → ℝ) → ℝ,
    (∀ n, TG n G) → MixK a β G := by
  refine ord_induction fun a β ih G hG => ?_
  have hGd : Differentiable ℝ G := (hG 1).1.differentiable (by simp)
  have hT : ∀ t (y : Fin m → ℝ), HasDerivAt (fun s => G (s, y)) (fderiv ℝ G (t, y) (1, 0)) t :=
    fun t y => HasFDerivAt.comp_hasDerivAt (f := fun s => (s, y)) t (hGd (t, y)).hasFDerivAt
      ((hasDerivAt_id t).prodMk (hasDerivAt_const t y))
  have hY : ∀ (k : Fin m) t (y : Fin m → ℝ), HasDerivAt (fun s => G (t, Function.update y k s))
      (fderiv ℝ G (t, y) (0, Pi.single k 1)) (y k) := by
    intro k t y
    have h := HasFDerivAt.comp_hasDerivAt (f := fun s => (t, Function.update y k s)) (y k)
      (by simpa only [Function.update_eq_self] using (hGd (t, y)).hasFDerivAt)
      ((hasDerivAt_const (y k) t).prodMk (hasDerivAt_update y k (y k)))
    exact h
  have hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ t y, |G (t, y)| ≤ C * (1 + |t| + ‖y‖) ^ N := by
    obtain ⟨-, C, N, hC, hb⟩ := hG 0
    refine ⟨C, N, fun t y => ?_⟩
    have h := hb 0 le_rfl (t, y)
    rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs] at h
    refine h.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ N) hC)
    linarith [norm_prod_le' t y]
  refine MixK.intro (hG 0).1.continuous hgrowth (fun _ t y => (hT t y).differentiableAt)
    (fun ha => ?_) (fun k _ t y => (hY k t y).differentiableAt) (fun k hk => ?_)
  · have e : pdt G = fun p => fderiv ℝ G p (1, 0) := by
      funext p
      exact (hT p.1 p.2).deriv
    rw [e]
    exact ih _ _ (ord_t_lt β ha) _ fun n => (hG (n + 1)).fderiv_apply (1, 0)
  · have e : pdk k G = fun p => fderiv ℝ G p (0, Pi.single k 1) := by
      funext p
      exact (hY k p.1 p.2).deriv
    rw [e]
    exact ih _ _ (ord_y_lt a hk) _ fun n => (hG (n + 1)).fderiv_apply (0, Pi.single k 1)

theorem MixK.of_hasTemperateGrowth {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ}
    (hG : G.HasTemperateGrowth) : MixK a β G :=
  MixK.of_TG_aux a β G fun n => TG.of_hasTemperateGrowth hG n

/-- Example: `φ(t, y) = t + ∑_k sin y_k` is in every class `MixK r_t r` and `∂_t φ = 1`. -/
theorem example_general_aux (rt : ℕ) (r : Fin m → ℕ) :
    MixK rt r (fun p : ℝ × (Fin m → ℝ) => p.1 + ∑ k, Real.sin (p.2 k)) ∧
      ∀ (t : ℝ) (y : Fin m → ℝ),
        1 ≤ deriv (fun s => (fun p : ℝ × (Fin m → ℝ) => p.1 + ∑ k, Real.sin (p.2 k)) (s, y)) t := by
  refine ⟨MixK.of_hasTemperateGrowth ?_, fun t y => ?_⟩
  · have h1 : (fun p : ℝ × (Fin m → ℝ) => p.1).HasTemperateGrowth :=
      (ContinuousLinearMap.fst ℝ ℝ (Fin m → ℝ)).hasTemperateGrowth
    have h2 : (fun p : ℝ × (Fin m → ℝ) => ∑ k, Real.sin (p.2 k)).HasTemperateGrowth := by
      apply Function.HasTemperateGrowth.sum
      intro k _
      exact Real.hasTemperateGrowth_sin.comp
        ((ContinuousLinearMap.proj k).comp
          (ContinuousLinearMap.snd ℝ ℝ (Fin m → ℝ))).hasTemperateGrowth
    exact h1.add h2
  · simp

end Cubature.GeneralD
