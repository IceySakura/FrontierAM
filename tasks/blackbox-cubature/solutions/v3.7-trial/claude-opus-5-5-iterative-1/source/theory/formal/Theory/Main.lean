import Theory.Kink
import Theory.Jump
import Theory.Root

/-!
# Main theorem: `C^n` regularity of the preintegrated kink in the boundary case (d = 2)
-/

open MeasureTheory Filter Topology Set

namespace Cubature

theorem contDiff_preintKink_main (φ : ℝ × ℝ → ℝ) (n : ℕ) (hn : 1 ≤ n) (δ : ℝ) (hδ : 0 < δ)
    (hφ : ContDiff ℝ (n - 1 : ℕ) φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : ContDiff ℝ (n - 1 : ℕ) fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
      |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N) :
    ContDiff ℝ n (preintKink φ) := by
  obtain ⟨C, N, hC⟩ := hgrowth
  have hφc : Continuous φ := hφ.continuous
  have hθc : Continuous (pd₂ φ) := hφ₂.continuous
  have hb0 : PolyBound φ := ⟨C, N, fun t y => by simpa using hC 0 (by omega) t y⟩
  have hb1 : PolyBound (pd₂ φ) :=
    ⟨C, N, fun t y => by simpa [iteratedDeriv_one, pd₂] using hC 1 hn t y⟩
  have hmono' : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y) := fun y t₁ t₂ h =>
    mul_sub_le_image_sub_of_le_deriv (fun t => (hφ₁ t y).1) (fun t => (hφ₁ t y).2) h
  have hmono : ∀ y, StrictMono fun t => φ (t, y) := fun y =>
    strictMono_of_deriv_pos fun t => lt_of_lt_of_le hδ (hφ₁ t y).2
  choose ψ hψ using exists_root hδ hφc hmono'
  have hψc : Continuous ψ := continuous_root hδ hφc hmono' hψ
  have hpos_iff : ∀ t y, 0 < φ (t, y) ↔ ψ y < t := fun t y => by
    rw [← hψ y]
    exact (hmono y).lt_iff_lt
  have hP : ∀ y, HasDerivAt (preintKink φ) (tailInt (pd₂ φ) (ψ y) y) y := by
    intro y
    have h := hasDerivAt_preintKink_aux φ (pd₂ φ) hφc hmono
      (fun t y => (hφ₂_diff t y).hasDerivAt) hθc hb0 hb1 y
    have hset : {t : ℝ | 0 < φ (t, y)} = Ioi (ψ y) := by
      ext t
      simp [hpos_iff]
    rw [hset] at h
    exact h
  have hPd : deriv (preintKink φ) = fun y => tailInt (pd₂ φ) (ψ y) y :=
    funext fun y => (hP y).deriv
  have hPdiff : Differentiable ℝ (preintKink φ) := fun y => (hP y).differentiableAt
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rcases m with _ | m
  · -- n = 1: `P' = J[∂₂φ]` is continuous
    have h01 : ((0 + 1 : ℕ) : WithTop ℕ∞) = 1 := by norm_num
    rw [h01, contDiff_one_iff_deriv]
    refine ⟨hPdiff, ?_⟩
    rw [hPd]
    exact (continuous_tailInt hθc hb1).comp (hψc.prodMk continuous_id)
  · -- n = m + 2: jump lemma for `θ = ∂₂φ`
    rw [Nat.cast_succ, contDiff_succ_iff_deriv]
    refine ⟨hPdiff, by simp, ?_⟩
    rw [hPd]
    have hφ' : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) φ := by simpa using hφ
    have hθs : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) (pd₂ φ) := by
      show ContDiff ℝ _ (fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
      simpa using hφ₂
    have hφd : Differentiable ℝ φ := hφ'.differentiable (by simp)
    have hD₁pos : ∀ p, fderiv ℝ φ p (1, 0) ≠ 0 := by
      intro p h0
      have h := HasFDerivAt.comp_hasDerivAt (f := fun t' => (t', p.2)) p.1
        (hφd (p.1, p.2)).hasFDerivAt ((hasDerivAt_id p.1).prodMk (hasDerivAt_const p.1 p.2))
      have h2 : deriv (fun t' => φ (t', p.2)) p.1 = fderiv ℝ φ p (1, 0) := h.deriv
      have h3 := (hφ₁ p.1 p.2).2
      rw [h2, h0] at h3
      linarith
    have hψs : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) ψ :=
      contDiff_root (by omega) hφ' hD₁pos hψ hψc
    have := contDiff_tailInt_comp ψ m (pd₂ φ) (by simpa using hθs) (by simpa using hψs)
      (fun b hb => ⟨C, N, fun t y => by
        simp only
        rw [iteratedDeriv_pd₂]
        exact hC (b + 1) (by omega) t y⟩)
    simpa using this

end Cubature
