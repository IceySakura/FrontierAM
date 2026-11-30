import Theory.GeneralD.Main
import Mathlib.MeasureTheory.Integral.Pi

/-!
# Weighted Sobolev part in dimension `d = m + 1`
-/

open MeasureTheory Set

namespace Cubature.GeneralD

variable {m : ℕ}

namespace MixB

variable {β : Fin m → ℕ} {F : (Fin m → ℝ) → ℝ}

lemma continuous' (h : MixB β F) : Continuous F := by
  cases h with
  | intro hc _ _ _ => exact hc

lemma growth' (h : MixB β F) : ∃ C : ℝ, ∃ N : ℕ, ∀ y, |F y| ≤ C * (1 + ‖y‖) ^ N := by
  cases h with
  | intro _ hg _ _ => exact hg

lemma mixY' (h : MixB β F) {k : Fin m} (hk : 0 < β k) :
    MixB (Function.update β k (β k - 1)) (pdy k F) := by
  cases h with
  | intro _ _ _ hm => exact hm k hk

end MixB

/-- Every iterated partial derivative `∂_{y_{k_n}} ⋯ ∂_{y_{k_1}} F` with at most `β k`
derivatives in each `y_k` is continuous and polynomially bounded. -/
theorem MixB.iterPartial_bound : ∀ (L : List (Fin m)) (β : Fin m → ℕ) (F : (Fin m → ℝ) → ℝ),
    MixB β F → (∀ k, L.count k ≤ β k) →
      Continuous (iterPartial L F) ∧
        ∃ C : ℝ, ∃ N : ℕ, ∀ y, |iterPartial L F y| ≤ C * (1 + ‖y‖) ^ N := by
  intro L
  induction L with
  | nil =>
    intro β F hF _
    exact ⟨hF.continuous', hF.growth'⟩
  | cons k L ih =>
    intro β F hF hL
    have hk : 0 < β k := by
      have := hL k
      rw [List.count_cons_self] at this
      omega
    refine ih _ (pdy k F) (hF.mixY' hk) fun j => ?_
    by_cases hj : j = k
    · subst hj
      have := hL j
      rw [List.count_cons_self] at this
      simp only [Function.update_self]
      omega
    · have := hL j
      rw [List.count_cons_of_ne (Ne.symm hj)] at this
      simp only [Function.update_of_ne hj]
      exact this

lemma one_add_norm_le_prod (y : Fin m → ℝ) : 1 + ‖y‖ ≤ ∏ k, (1 + |y k|) := by
  have hP : 1 ≤ ∏ k, (1 + |y k|) :=
    Finset.one_le_prod₀ fun k _ => by have := abs_nonneg (y k); linarith
  have hy : ‖y‖ ≤ ∏ k, (1 + |y k|) - 1 := by
    refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun j => ?_
    rw [Real.norm_eq_abs]
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
    have h1 : 1 ≤ ∏ k ∈ Finset.univ.erase j, (1 + |y k|) :=
      Finset.one_le_prod₀ fun k _ => by have := abs_nonneg (y k); linarith
    have h2 : 0 ≤ 1 + |y j| := by positivity
    nlinarith
  linarith

/-- A continuous function of polynomial growth on `ℝ^m` is in every `L^p` of the product
Gaussian measure. -/
theorem integrable_rpow_mul_prod_stdNormalPDF {f : (Fin m → ℝ) → ℝ} (hf : Continuous f)
    {C : ℝ} {N : ℕ} (hb : ∀ y, |f y| ≤ C * (1 + ‖y‖) ^ N) {p : ℝ} (hp : 1 ≤ p) :
    Integrable (fun y => |f y| ^ p * ∏ k, stdNormalPDF (y k)) := by
  have hC : 0 ≤ C := by
    have h0 := hb 0
    simp only [norm_zero, add_zero, one_pow, mul_one] at h0
    exact (abs_nonneg _).trans h0
  set M := N * ⌈p⌉₊ with hM
  have hint : Integrable (fun y : Fin m → ℝ => C ^ p * ∏ k, ((1 + |y k|) ^ M * stdNormalPDF (y k))) := by
    have h := Integrable.fintype_prod (f := fun (_ : Fin m) (t : ℝ) => (1 + |t|) ^ M * stdNormalPDF t)
      (μ := fun _ => (volume : Measure ℝ))
      (fun _ => integrable_one_add_abs_pow_mul_stdNormalPDF M)
    rw [← volume_pi] at h
    exact h.const_mul _
  refine hint.mono' ?_ (ae_of_all _ fun y => ?_)
  · exact ((hf.abs.rpow_const fun _ => Or.inr (by linarith)).mul
      (continuous_finsetProd _ fun k _ =>
        continuous_stdNormalPDF.comp (continuous_apply k))).aestronglyMeasurable
  · have hprodρ : 0 ≤ ∏ k, stdNormalPDF (y k) :=
      Finset.prod_nonneg fun k _ => stdNormalPDF_nonneg _
    have hy1 : 1 ≤ 1 + ‖y‖ := by linarith [norm_nonneg y]
    have h1 : |f y| ^ p ≤ (C * (1 + ‖y‖) ^ N) ^ p :=
      Real.rpow_le_rpow (abs_nonneg _) (hb y) (by linarith)
    have h2 : (C * (1 + ‖y‖) ^ N) ^ p ≤ C ^ p * (1 + ‖y‖) ^ M := by
      rw [Real.mul_rpow hC (by positivity)]
      apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hC _)
      rw [← Real.rpow_natCast (1 + ‖y‖) N, ← Real.rpow_mul (by positivity),
        ← Real.rpow_natCast (1 + ‖y‖) M, hM]
      apply Real.rpow_le_rpow_of_exponent_le hy1
      push_cast
      exact mul_le_mul_of_nonneg_left (Nat.le_ceil p) (Nat.cast_nonneg N)
    have h3 : (1 + ‖y‖) ^ M ≤ ∏ k, (1 + |y k|) ^ M := by
      rw [Finset.prod_pow]
      exact pow_le_pow_left₀ (by positivity) (one_add_norm_le_prod y) M
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _),
      abs_of_nonneg hprodρ, Finset.prod_mul_distrib]
    calc |f y| ^ p * ∏ k, stdNormalPDF (y k)
        ≤ C ^ p * (1 + ‖y‖) ^ M * ∏ k, stdNormalPDF (y k) :=
          mul_le_mul_of_nonneg_right (h1.trans h2) hprodρ
      _ ≤ C ^ p * (∏ k, (1 + |y k|) ^ M) * ∏ k, stdNormalPDF (y k) := by
          apply mul_le_mul_of_nonneg_right _ hprodρ
          exact mul_le_mul_of_nonneg_left h3 (Real.rpow_nonneg hC _)
      _ = C ^ p * ((∏ k, (1 + |y k|) ^ M) * ∏ k, stdNormalPDF (y k)) := by ring

/-- **Classical and weighted Sobolev part, general `d`.** -/
theorem preintKinkD_main (rt : ℕ) (r : Fin m → ℕ) (φ : ℝ × (Fin m → ℝ) → ℝ) (δ : ℝ)
    (hδ : 0 < δ) (hK : MixK rt r φ) (hrt : 1 ≤ rt) (hR : ∑ k, r k ≤ rt + 1)
    (hφt : ∀ t y, δ ≤ deriv (fun s => φ (s, y)) t) :
    MixB r (preintKinkD φ) ∧
      ∀ L : List (Fin m), (∀ k, L.count k ≤ r k) → ∀ p : ℝ, 1 ≤ p →
        Integrable (fun y => |iterPartial L (preintKinkD φ) y| ^ p * ∏ k, stdNormalPDF (y k)) := by
  have hP := mixB_preintKinkD rt r φ δ hδ hK hrt hR hφt
  refine ⟨hP, fun L hL p hp => ?_⟩
  obtain ⟨hc, C, N, hb⟩ := hP.iterPartial_bound L r _ hL
  exact integrable_rpow_mul_prod_stdNormalPDF hc hb hp

end Cubature.GeneralD
