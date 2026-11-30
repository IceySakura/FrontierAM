import Theory.GeneralD.Jump
import Theory.Kink

/-!
# Mixed smoothness of the preintegrated kink in dimension `d = m + 1`
-/

open MeasureTheory Filter Topology Set

namespace Cubature.GeneralD

variable {m : ℕ}

/-- **Classical part, general `d`.** -/
theorem mixB_preintKinkD (rt : ℕ) (r : Fin m → ℕ) (φ : ℝ × (Fin m → ℝ) → ℝ) (δ : ℝ)
    (hδ : 0 < δ) (hK : MixK rt r φ) (hrt : 1 ≤ rt) (hR : ∑ k, r k ≤ rt + 1)
    (hφt : ∀ t y, δ ≤ deriv (fun s => φ (s, y)) t) :
    MixB r (preintKinkD φ) := by
  have hrt' : 0 < rt := hrt
  have hφc := hK.continuous
  have hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y) := fun y t₁ t₂ h =>
    mul_sub_le_image_sub_of_le_deriv (fun t => hK.diffT hrt' t y) (fun t => hφt t y) h
  have hsm : ∀ y, StrictMono fun t => φ (t, y) := fun y =>
    strictMono_of_deriv_pos fun t => lt_of_lt_of_le hδ (hφt t y)
  choose ψ hψ using exists_rootD hδ hφc hmono
  have hψc := continuous_rootD hδ hφc hmono hψ
  have hψpg := pg_rootD hδ hK.pg hmono hψ
  have hpos_iff : ∀ t y, 0 < φ (t, y) ↔ ψ y < t := fun t y => by
    rw [← hψ y]
    exact (hsm y).lt_iff_lt
  have hPJ : preintKinkD φ = JD φ ψ := by
    funext y
    simp only [preintKinkD, JD]
    rw [← integral_indicator measurableSet_Ioi]
    congr 1
    funext t
    by_cases ht : ψ y < t
    · rw [Set.indicator_of_mem (show t ∈ Ioi (ψ y) from ht),
        max_eq_left ((hpos_iff t y).2 ht).le]
    · rw [Set.indicator_of_notMem (show t ∉ Ioi (ψ y) from ht),
        max_eq_right (not_lt.1 (mt (hpos_iff t y).1 ht)), zero_mul]
  have hPline : ∀ k, 0 < r k → ∀ y, HasDerivAt (fun s => preintKinkD φ (Function.update y k s))
      (JD (pdk k φ) ψ y) (y k) := by
    intro k hk y
    have h := hasDerivAt_preintKink_aux (fun q : ℝ × ℝ => φ (q.1, Function.update y k q.2))
      (fun q : ℝ × ℝ => pdk k φ (q.1, Function.update y k q.2))
      (hφc.comp (continuous_line y k)) (fun s => hsm (Function.update y k s))
      (fun t s => hK.hasDerivAt_y hk t y s) ((hK.mixY hk).continuous.comp (continuous_line y k))
      (hK.pg.line y k) ((hK.mixY hk).pg.line y k) (y k)
    have hset : {t : ℝ | 0 < φ (t, y)} = Ioi (ψ y) := by
      ext t
      simp [hpos_iff]
    simp only [Function.update_eq_self] at h
    rw [hset] at h
    exact h
  have hψmix := mixK_rootD hδ hK hrt' hφt hψ hψc hψpg
  apply MixK.toB
  refine MixK.intro ((hPJ ▸ continuous_JD hK.continuous hK.pg hψc).comp continuous_snd) ?_
    (fun h0 => absurd h0 (lt_irrefl 0)) (fun h0 => absurd h0 (lt_irrefl 0))
    (fun k hk t y => (hPline k hk y).differentiableAt) (fun k hk => ?_)
  · rw [hPJ]
    exact (pg_JD hK.pg ψ).growth
  · have e : pdk k (fun p : ℝ × (Fin m → ℝ) => preintKinkD φ p.2) =
        fun p => JD (pdk k φ) ψ p.2 := by
      funext p
      exact (hPline k hk p.2).deriv
    rw [e]
    have hsum := sum_update_pred hk
    exact mixK_JD_aux hψc rt _ (pdk k φ) (by omega) (hK.mixY hk)
      (hψmix _ (update_pred_le_self r k) (by omega))

end Cubature.GeneralD
