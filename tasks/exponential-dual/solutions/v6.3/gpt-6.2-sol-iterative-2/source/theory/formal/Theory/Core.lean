import Theory.Estimates

open Matrix
open scoped Matrix

namespace LanczosExp
noncomputable section

variable {n : ℕ} {B : Mat (Fin (n+1))} {S : ℝ}

lemma sqNorm_nonneg {ι : Type*} [Fintype ι] (v : ι → ℝ) : 0 ≤ sqNorm v :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma sqNorm_smul {ι : Type*} [Fintype ι] (c : ℝ) (v : ι → ℝ) :
    sqNorm (c • v) = c^2 * sqNorm v := by
  simp [sqNorm, Pi.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]

lemma jacobi_sq_comparison (h : HeatBounds B S) {k : ℕ} (hk : 0 < k)
    (w : Fin (n+1) → ℝ) (hw : ∀ i, k ≤ i.val → w i = 0) :
    sqNorm (col0 B 1 - col0 (head B k) 1) ≤ (1+3*S) * sqNorm (col0 B 1 - w) ∧
    sqNorm (col0 B 1 - col0 (head B k) 1) ≤ (1+(k:ℝ)+S) * sqNorm (col0 B 1 - w) := by
  by_cases hkn : k < n+1
  · let j : Fin (n+1) := ⟨k, hkn⟩
    let E := ∑ i ∈ Finset.univ.filter (fun (i : Fin (n+1)) => ¬ i.val < k), (col0 B 1 i)^2
    let H := ∑ i ∈ leadSet (n := n) k, (headErr B j i)^2
    have hdecomp :
        sqNorm (col0 B 1 - col0 (head B k) 1) = H + E := by
      simp only [sqNorm, Pi.sub_apply]
      rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun (i : Fin (n+1)) => i.val < k)]
      congr 1
      apply Finset.sum_congr rfl
      intro i hi
      have hki : k ≤ i.val := le_of_not_gt (Finset.mem_filter.mp hi).2
      rw [head_col_out B hk hki, sub_zero]
    have hE : E ≤ sqNorm (col0 B 1 - w) := calc
      E = ∑ i ∈ Finset.univ.filter (fun (i : Fin (n+1)) => ¬ i.val < k), (col0 B 1 i - w i)^2 := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [hw i (le_of_not_gt (Finset.mem_filter.mp hi).2), sub_zero]
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => sq_nonneg _)
    have hj : (col0 B 1 j)^2 ≤ E :=
      Finset.single_le_sum (f := fun i => (col0 B 1 i)^2) (fun _ _ => sq_nonneg _)
        (by simp [j])
    have h1 : H ≤ 3*S*E := (uniform_energy h j hk).trans
      (mul_le_mul_of_nonneg_left hj (mul_nonneg (by norm_num) h.scale))
    have h2 : H ≤ ((k:ℝ)+S)*E := (k_dependent_energy h j hk).trans
      (mul_le_mul_of_nonneg_left hj (add_nonneg (Nat.cast_nonneg _) h.scale))
    rw [hdecomp]
    constructor
    · calc
        H + E ≤ (1+3*S)*E := by linarith only [h1]
        _ ≤ _ := mul_le_mul_of_nonneg_left hE (by linarith [h.scale])
    · calc
        H + E ≤ (1+(k:ℝ)+S)*E := by linarith only [h2]
        _ ≤ _ := mul_le_mul_of_nonneg_left hE (by linarith [h.scale, Nat.cast_nonneg (α := ℝ) k])
  · have he : head B k = B := by
      ext i j
      have hi : i.val < k := lt_of_lt_of_le i.isLt (le_of_not_gt hkn)
      have hj : j.val < k := lt_of_lt_of_le j.isLt (le_of_not_gt hkn)
      simp [head, hi, hj]
    rw [he, sub_self]
    have e0 : sqNorm (0 : Fin (n+1) → ℝ) = 0 := by simp [sqNorm]
    rw [e0]
    exact ⟨mul_nonneg (by linarith [h.scale]) (sqNorm_nonneg _),
      mul_nonneg (by linarith [h.scale, Nat.cast_nonneg (α := ℝ) k]) (sqNorm_nonneg _)⟩

lemma jacobi_scaled (h : HeatBounds B S) {k : ℕ} (hk : 0 < k) (c : ℝ)
    (w : Fin (n+1) → ℝ) (hw : ∀ i, k ≤ i.val → w i = 0) :
    sqNorm (c • col0 B 1 - c • col0 (head B k) 1) ≤ (1+3*S) * sqNorm (c • col0 B 1 - w) ∧
    sqNorm (c • col0 B 1 - c • col0 (head B k) 1) ≤ (1+(k:ℝ)+S) * sqNorm (c • col0 B 1 - w) := by
  by_cases hc : c = 0
  · have h0 : sqNorm (0 : Fin (n+1) → ℝ) = 0 := by simp [sqNorm]
    simp only [hc, zero_smul, sub_self, h0]
    exact ⟨mul_nonneg (by linarith [h.scale]) (sqNorm_nonneg _),
      mul_nonneg (by linarith [h.scale, Nat.cast_nonneg (α := ℝ) k]) (sqNorm_nonneg _)⟩
  · have h' := jacobi_sq_comparison h hk (c⁻¹ • w) (fun i hi => by simp [hw i hi])
    have hmul : c • (c⁻¹ • w) = w := by simp [smul_smul, hc]
    have hL : sqNorm (c • col0 B 1 - c • col0 (head B k) 1) =
        c^2 * sqNorm (col0 B 1 - col0 (head B k) 1) := by
      rw [← smul_sub, sqNorm_smul]
    have hR : sqNorm (c • col0 B 1 - w) = c^2 * sqNorm (col0 B 1 - c⁻¹ • w) := by
      rw [← sqNorm_smul, smul_sub, hmul]
    rw [hL, hR]
    exact ⟨by simpa [mul_left_comm (1+3*S)] using mul_le_mul_of_nonneg_left h'.1 (sq_nonneg c),
      by simpa [mul_left_comm (1+(k:ℝ)+S)] using mul_le_mul_of_nonneg_left h'.2 (sq_nonneg c)⟩

lemma sqrt_comparison {ι : Type*} [Fintype ι] {v w : ι → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (h : sqNorm v ≤ C * sqNorm w) : norm2 v ≤ Real.sqrt C * norm2 w := by
  simpa only [norm2, Real.sqrt_mul hC] using Real.sqrt_le_sqrt h

end
end LanczosExp
