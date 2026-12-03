import Theory.OrderedMinors

open Matrix MeasureTheory Set
open scoped Matrix

namespace LanczosExp
noncomputable section

variable {n : ℕ}

def prev (k : Fin (n+1)) : Fin (n+1) := ⟨k.val-1, by omega⟩

@[simp] lemma prev_val (k : Fin (n+1)) : (prev k).val = k.val-1 := rfl

abbrev col0 (B : Mat (Fin (n+1))) (s : ℝ) (i : Fin (n+1)) := flow B s i 0

abbrev diagTail (B : Mat (Fin (n+1))) (s : ℝ) (i : Fin (n+1)) :=
  flow (trailing B i.val) s i i

abbrev headErr (B : Mat (Fin (n+1))) (k : Fin (n+1)) (i : Fin (n+1)) : ℝ :=
  col0 B 1 i - col0 (head B k.val) 1 i

private lemma one_port {ι : Type*} [Fintype ι] [DecidableEq ι]
    {B : Mat ι} {H : ι → Prop} [DecidablePred H]
    {a b i j : ι} (hi : H i) (ha : H a) (hb : ¬ H b)
    (hport : ∀ l m, H l → ¬ H m →
      B l m = if l = a ∧ m = b then B a b else 0) (s u : ℝ) :
    (flow (restrict B H) (u-s) * (B - restrict B H) * flow B s) i j =
      flow (restrict B H) (u-s) i a * (B a b * flow B s b j) := by
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  calc
    _ = ∑ l, if l = a then flow (restrict B H) (u-s) i a * (B a b * flow B s b j) else 0 := by
      apply Finset.sum_congr rfl
      intro l _
      by_cases hl : H l
      · have hrow (m : ι) :
            (B-restrict B H) l m = if l = a ∧ m = b then B a b else 0 := by
          by_cases hm : H m
          · have hmb : m ≠ b := fun h => hb (h ▸ hm)
            simp [hl, hm, hmb]
          · simp [hl, hm, hport l m hl hm]
        rw [Matrix.mul_apply]
        simp only [hrow, ite_mul, zero_mul]
        by_cases ela : l = a
        · subst l
          simp
        · simp [ela]
      · have hil : i ≠ l := fun e => hl (e ▸ hi)
        have hla : l ≠ a := fun e => hl (e.symm ▸ ha)
        simp [restrict_flow_out B H (u-s) i l hl, Matrix.one_apply_ne hil, hla]
    _ = _ := by simp

lemma head_col_out (B : Mat (Fin (n+1))) {k : ℕ} (hk : 0 < k) {i : Fin (n+1)}
    (hi : k ≤ i.val) (u : ℝ) : col0 (head B k) u i = 0 := by
  have hi' : ¬ i.val < k := by omega
  have hin : (0 : Fin (n+1)) ≠ i := by
    intro he
    have h : i.val = 0 := by simp [← he]
    omega
  have hp (m : ℕ) : ((head B k) ^ (m+1)) i 0 = 0 := by
    simp [pow_succ', Matrix.mul_apply, head, hi']
  change flow (head B k) u i 0 = 0
  rw [← (flow_hasSum (head B k) u i 0).tsum_eq,
    (flow_hasSum (head B k) u i 0).summable.tsum_eq_zero_add]
  simp [hp, Matrix.one_apply_ne (Ne.symm hin)]

lemma head_formula {B : Mat (Fin (n+1))} (hBand : Band B) (k : Fin (n+1))
    (hk : 0 < k.val) (i : Fin (n+1)) (hi : i.val < k.val) (u : ℝ) :
    col0 B u i - col0 (head B k.val) u i =
      B (prev k) k * ∫ s in (0 : ℝ)..u, flow (head B k.val) (u-s) i (prev k) * col0 B s k := by
  have hport (l m : Fin (n+1)) (hl : l.val < k.val) (hm : ¬ m.val < k.val) :
      B l m = if l = prev k ∧ m = k then B (prev k) k else 0 := by
    by_cases h : l = prev k ∧ m = k
    · simp [h, h.1, h.2]
    · rw [if_neg h]
      apply hBand
      left
      have hf : l.val ≠ (prev k).val ∨ m.val ≠ k.val := by
        by_contra! hn
        exact h ⟨Fin.ext hn.1, Fin.ext hn.2⟩
      simp only [prev_val] at hf
      omega
  rw [duhamel B (head B k.val) u i 0, ← intervalIntegral.integral_const_mul]
  congr 1
  funext s
  have he := one_port (H := fun i => i.val < k.val) (a := prev k) (b := k)
    (j := (0 : Fin (n+1))) hi (show (prev k).val < k.val by rw [prev_val]; omega)
    (not_lt_of_ge le_rfl) hport s u
  change _ = B (prev k) k * (flow (head B k.val) (u-s) i (prev k) * col0 B s k)
  rw [show head B k.val = restrict B (fun (i : Fin (n+1)) => i.val < k.val) from rfl, he]
  ring

lemma tail_formula {B : Mat (Fin (n+1))} (hBand : Band B) (k : Fin (n+1))
    (hk : 0 < k.val) (u : ℝ) :
    col0 B u k = B k (prev k) * ∫ s in (0 : ℝ)..u, diagTail B (u-s) k * col0 B s (prev k) := by
  have hport (l m : Fin (n+1)) (hl : k.val ≤ l.val) (hm : ¬ k.val ≤ m.val) :
      B l m = if l = k ∧ m = prev k then B k (prev k) else 0 := by
    by_cases h : l = k ∧ m = prev k
    · simp [h, h.1, h.2]
    · rw [if_neg h]
      apply hBand
      right
      have hf : l.val ≠ k.val ∨ m.val ≠ (prev k).val := by
        by_contra! hn
        exact h ⟨Fin.ext hn.1, Fin.ext hn.2⟩
      simp only [prev_val] at hf
      omega
  have out0 : ¬ k.val ≤ (0 : Fin (n+1)).val := by rw [Fin.val_zero]; omega
  have hk0 : k ≠ 0 := fun h => out0 (h ▸ le_rfl)
  have hzero : flow (trailing B k.val) u k 0 = 0 := by
    have he := restrict_flow_out B (fun (i : Fin (n+1)) => k.val ≤ i.val) u k 0 out0
    simpa only [trailing, Matrix.one_apply_ne hk0] using he
  calc
    col0 B u k = flow B u k 0 - flow (trailing B k.val) u k 0 := by rw [hzero, sub_zero]
    _ = ∫ s in (0 : ℝ)..u, (flow (trailing B k.val) (u-s) * (B-trailing B k.val) * flow B s) k 0 :=
      duhamel B (trailing B k.val) u k 0
    _ = _ := by
      rw [← intervalIntegral.integral_const_mul]
      congr 1
      funext s
      have he := one_port (H := fun i => k.val ≤ i.val) (a := k) (b := prev k)
        (j := (0 : Fin (n+1))) le_rfl le_rfl
        (show ¬ k.val ≤ (prev k).val by rw [prev_val]; omega) hport s u
      change _ = B k (prev k) * (flow (trailing B k.val) (u-s) k k * col0 B s (prev k))
      rw [show trailing B k.val = restrict B (fun (i : Fin (n+1)) => k.val ≤ i.val) from rfl, he]
      ring

lemma tail_unit_interval {B : Mat (Fin (n+1))} (hBand : Band B) (k : Fin (n+1))
    (hk : 0 < k.val) (u : ℝ) :
    col0 B u k = (B k (prev k) * u) *
      ∫ r in (0 : ℝ)..1, diagTail B (u*(1-r)) k * col0 B (u*r) (prev k) := by
  rw [tail_formula hBand k hk u]
  have hh := intervalIntegral.smul_integral_comp_mul_left
    (fun s => diagTail B (u-s) k * col0 B s (prev k)) (a := 0) (b := 1) u
  simp only [smul_eq_mul, mul_zero, mul_one] at hh
  have he : (fun r => diagTail B (u-u*r) k * col0 B (u*r) (prev k)) =
      (fun r => diagTail B (u*(1-r)) k * col0 B (u*r) (prev k)) := by
    funext r
    rw [show u-u*r = u*(1-r) by ring]
  rw [he] at hh
  rw [← hh, mul_assoc]

lemma head_err_nonneg {B : Mat (Fin (n+1))} {S : ℝ} (hS : 0 ≤ S) (hB : Metzler B)
    (hD : ∀ i, -S ≤ B i i) (hBand : Band B) {k : Fin (n+1)} (hk : 0 < k.val)
    (i : Fin (n+1)) (hi : i.val < k.val) : 0 ≤ headErr B k i := by
  have hnn := shifted_nn hB hD
  have hhead := shifted_nn (restrict_off hB (fun i => i.val < k.val))
    (restrict_diag hS hD (fun i => i.val < k.val))
  have hprev : prev k ≠ k := by
    intro he
    have := congrArg Fin.val he
    simp at this
    omega
  rw [headErr, head_formula hBand k hk i hi]
  apply mul_nonneg (hB _ _ hprev)
  apply intervalIntegral.integral_nonneg zero_le_one
  intro s hs
  exact mul_nonneg (flow_nn_shift hhead (sub_nonneg.mpr hs.2) _ _) (flow_nn_shift hnn hs.1 _ _)

end
end LanczosExp
