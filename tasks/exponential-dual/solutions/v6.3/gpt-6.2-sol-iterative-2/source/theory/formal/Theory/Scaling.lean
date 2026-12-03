import Theory.Boundary
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.GCongr

open Matrix MeasureTheory Set
open scoped Matrix

namespace LanczosExp
noncomputable section

variable {n : ℕ}

structure HeatBounds (B : Mat (Fin (n+1))) (S : ℝ) : Prop where
  symm : B.IsSymm
  quad : nsd B
  off : Metzler B
  band : Band B
  scale : 0 ≤ S
  entry : ∀ i j, |B i j| ≤ S

variable {B : Mat (Fin (n+1))} {S : ℝ}

lemma HeatBounds.diag (h : HeatBounds B S) (i : Fin (n+1)) : -S ≤ B i i :=
  (abs_le.mp (h.entry i i)).1

lemma HeatBounds.col_nn (h : HeatBounds B S) {s : ℝ} (hs : 0 ≤ s) (i : Fin (n+1)) :
    0 ≤ col0 B s i :=
  flow_nn_shift (shifted_nn h.off h.diag) hs i 0

lemma HeatBounds.tail_shift (h : HeatBounds B S) (j : Fin (n+1)) :
    nn (trailing B j.val + S • 1) :=
  shifted_nn (restrict_off h.off (fun i => j.val ≤ i.val))
    (restrict_diag h.scale h.diag (fun i => j.val ≤ i.val))

lemma HeatBounds.head_shift (h : HeatBounds B S) (j : Fin (n+1)) :
    nn (head B j.val + S • 1) :=
  shifted_nn (restrict_off h.off (fun i => i.val < j.val))
    (restrict_diag h.scale h.diag (fun i => i.val < j.val))

lemma prev_ne {j : Fin (n+1)} (hj : 0 < j.val) : prev j ≠ j := by
  intro e
  have h := congrArg Fin.val e
  rw [prev_val] at h
  omega

lemma HeatBounds.beta_nn (h : HeatBounds B S) {j : Fin (n+1)} (hj : 0 < j.val) :
    0 ≤ B (prev j) j :=
  h.off _ _ (prev_ne hj)

lemma integral_compare {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g)
    (hl : ∀ r ∈ Icc (0 : ℝ) 1, f r ≤ g r) :
    (∫ r in (0:ℝ)..1, f r) ≤ ∫ r in (0:ℝ)..1, g r :=
  intervalIntegral.integral_mono_on zero_le_one (hf.intervalIntegrable 0 1)
    (hg.intervalIntegrable 0 1) hl

lemma integral_compare_open {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g)
    (hl : ∀ r ∈ Ioo (0 : ℝ) 1, f r ≤ g r) :
    (∫ r in (0:ℝ)..1, f r) ≤ ∫ r in (0:ℝ)..1, g r :=
  intervalIntegral.integral_mono_on_of_le_Ioo zero_le_one (hf.intervalIntegrable 0 1)
    (hg.intervalIntegrable 0 1) hl

lemma col_scale_aux (h : HeatBounds B S) (m : ℕ) (hm : m < n+1)
    {s u : ℝ} (hs : 0 ≤ s) (hsu : s ≤ u) :
    s^m * col0 B u ⟨m, hm⟩ ≤ u^m * col0 B s ⟨m, hm⟩ ∧
    u^m * col0 B s ⟨m, hm⟩ ≤ Real.exp (S*(u-s)) * (s^m * col0 B u ⟨m, hm⟩) := by
  induction m generalizing s u with
  | zero =>
    have e : (⟨0, hm⟩ : Fin (n+1)) = 0 := rfl
    simp only [e, pow_zero, one_mul]
    exact ⟨diag_antitone h.symm h.quad 0 hsu,
      flow_upper_growth (shifted_nn h.off h.diag) hs hsu 0 0⟩
  | succ m ih =>
    let j : Fin (n+1) := ⟨m+1, hm⟩
    let l := prev j
    have hj : 0 < j.val := by simp [j]
    have hl : l.val = m := by simp [l, j]
    have hl' : l = ⟨m, by omega⟩ := Fin.ext hl
    let β := B j l
    have hb : 0 ≤ β := h.off _ _ (Ne.symm (prev_ne hj))
    let F (v r : ℝ) := diagTail B (v*(1-r)) j * col0 B (v*r) l
    have hF (v : ℝ) : Continuous (F v) := by
      unfold F
      exact ((flow_entry_cont _ _ _).comp (continuous_const.mul (continuous_const.sub continuous_id))).mul
        ((flow_entry_cont _ _ _).comp (continuous_const.mul continuous_id))
    have he (v : ℝ) : col0 B v j = (β*v) * ∫ r in (0:ℝ)..1, F v r :=
      tail_unit_interval h.band j hj v
    have hp (r : ℝ) (hr : r ∈ Ioo (0:ℝ) 1) :
        s^m * F u r ≤ u^m * F s r ∧
        u^m * F s r ≤ Real.exp (S*(u-s)) * (s^m * F u r) := by
      have hr0 : 0 ≤ r := hr.1.le
      have hr1 : 0 ≤ 1-r := sub_nonneg.mpr hr.2.le
      have hp0 : 0 < r^m := pow_pos hr.1 _
      have hi := ih (by omega) (mul_nonneg hs hr0) (mul_le_mul_of_nonneg_right hsu hr0)
      rw [← hl'] at hi
      have hx₁ : s^m * col0 B (u*r) l ≤ u^m * col0 B (s*r) l := by
        apply le_of_mul_le_mul_right _ hp0
        simpa only [mul_pow, mul_right_comm] using hi.1
      have hx₂ : u^m * col0 B (s*r) l ≤ Real.exp (S*(u*r-s*r)) * (s^m * col0 B (u*r) l) := by
        apply le_of_mul_le_mul_right _ hp0
        calc
          _ = (u*r)^m * col0 B (s*r) l := by rw [mul_pow]; ring
          _ ≤ _ := hi.2
          _ = _ := by rw [mul_pow]; ring
      have hg₁ : diagTail B (u*(1-r)) j ≤ diagTail B (s*(1-r)) j :=
        diag_antitone (restrict_symm h.symm (fun i => j.val ≤ i.val))
          (restrict_nsd h.quad (fun i => j.val ≤ i.val)) j (mul_le_mul_of_nonneg_right hsu hr1)
      have hg₂ :=
        flow_upper_growth (h.tail_shift j) (mul_nonneg hs hr1) (mul_le_mul_of_nonneg_right hsu hr1) j j
      have hgu : 0 ≤ diagTail B (u*(1-r)) j :=
        flow_nn_shift (h.tail_shift j) (mul_nonneg (hs.trans hsu) hr1) j j
      have hgs : 0 ≤ diagTail B (s*(1-r)) j :=
        flow_nn_shift (h.tail_shift j) (mul_nonneg hs hr1) j j
      have hxu : 0 ≤ s^m * col0 B (u*r) l :=
        mul_nonneg (pow_nonneg hs _) (h.col_nn (mul_nonneg (hs.trans hsu) hr0) l)
      have hex : Real.exp (S*(u*(1-r)-s*(1-r))) * Real.exp (S*(u*r-s*r)) =
          Real.exp (S*(u-s)) := by rw [← Real.exp_add]; congr 1; ring
      constructor
      · calc
          _ = diagTail B (u*(1-r)) j * (s^m * col0 B (u*r) l) := by dsimp [F]; ring
          _ ≤ diagTail B (s*(1-r)) j * (u^m * col0 B (s*r) l) :=
            mul_le_mul hg₁ hx₁ hxu hgs
          _ = _ := by dsimp [F]; ring
      · calc
          _ = diagTail B (s*(1-r)) j * (u^m * col0 B (s*r) l) := by dsimp [F]; ring
          _ ≤ (Real.exp (S*(u*(1-r)-s*(1-r))) * diagTail B (u*(1-r)) j) *
                (Real.exp (S*(u*r-s*r)) * (s^m * col0 B (u*r) l)) :=
            mul_le_mul hg₂ hx₂
              (mul_nonneg (pow_nonneg (hs.trans hsu) _) (h.col_nn (mul_nonneg hs hr0) l))
              (mul_nonneg (Real.exp_nonneg _) hgu)
          _ = _ := by
            dsimp [F]
            rw [← hex]
            ring
    have hi₁ : s^m * (∫ r in (0:ℝ)..1, F u r) ≤ u^m * (∫ r in (0:ℝ)..1, F s r) := by
      rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul]
      exact integral_compare_open (continuous_const.mul (hF u)) (continuous_const.mul (hF s))
        (fun r hr => (hp r hr).1)
    have hi₂ : u^m * (∫ r in (0:ℝ)..1, F s r) ≤
        Real.exp (S*(u-s)) * (s^m * (∫ r in (0:ℝ)..1, F u r)) := by
      rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
        ← intervalIntegral.integral_const_mul]
      exact integral_compare_open (continuous_const.mul (hF s))
        (continuous_const.mul (continuous_const.mul (hF u))) (fun r hr => (hp r hr).2)
    change s^(m+1) * col0 B u j ≤ u^(m+1) * col0 B s j ∧
      u^(m+1) * col0 B s j ≤ Real.exp (S*(u-s)) * (s^(m+1) * col0 B u j)
    rw [he s, he u, pow_succ s, pow_succ u]
    have hh : 0 ≤ β*u*s := mul_nonneg (mul_nonneg hb (hs.trans hsu)) hs
    constructor
    · calc
        _ = (β*u*s) * (s^m * ∫ r in (0:ℝ)..1, F u r) := by ring
        _ ≤ (β*u*s) * (u^m * ∫ r in (0:ℝ)..1, F s r) := mul_le_mul_of_nonneg_left hi₁ hh
        _ = _ := by ring
    · calc
        _ = (β*u*s) * (u^m * ∫ r in (0:ℝ)..1, F s r) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hi₂ hh
        _ = _ := by ring

lemma col_scale_one (h : HeatBounds B S) (j : Fin (n+1)) {s : ℝ} (hs : 0 ≤ s) (hs1 : s ≤ 1) :
    s^j.val * col0 B 1 j ≤ col0 B s j ∧
    col0 B s j ≤ Real.exp (S*(1-s)) * (s^j.val * col0 B 1 j) := by
  simpa only [one_pow, one_mul] using col_scale_aux h j.val j.isLt hs hs1

lemma int_moment_identity (m : ℕ) (c : ℝ) :
    (∫ r in (0:ℝ)..1, (((m:ℝ)+1)+c*r)* (r^m * Real.exp (c*(r-1)))) = 1 := by
  have hd (r : ℝ) : HasDerivAt (fun x : ℝ => x^(m+1)* Real.exp (c*(x-1)))
      ((((m:ℝ)+1)+c*r)*(r^m * Real.exp (c*(r-1)))) r := by
    have hx r : HasDerivAt (fun x : ℝ => c*(x-1)) c r := by
      simpa only [mul_one] using ((hasDerivAt_id' r).sub_const 1).const_mul c
    convert (hasDerivAt_pow (m+1) r).mul ((hx r).exp) using 1
    simp only [Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one, pow_succ]
    ring
  have hc : Continuous (fun r : ℝ => (((m:ℝ)+1)+c*r)* (r^m * Real.exp (c*(r-1)))) := by fun_prop
  simpa using intervalIntegral.integral_eq_sub_of_hasDerivAt (fun r _ => hd r) (hc.intervalIntegrable 0 1)

lemma lower_moment (m : ℕ) {S : ℝ} (hS : 0 ≤ S) :
    1 ≤ ((m:ℝ)+1+S) * ∫ r in (0:ℝ)..1, r^m * Real.exp (S*(r-1)) := by
  calc
    1 = ∫ r in (0:ℝ)..1, (((m:ℝ)+1)+S*r)*(r^m * Real.exp (S*(r-1))) :=
      (int_moment_identity m S).symm
    _ ≤ _ := by
      rw [← intervalIntegral.integral_const_mul]
      apply integral_compare (by fun_prop) (by fun_prop)
      intro r hr
      apply mul_le_mul_of_nonneg_right _ (mul_nonneg (pow_nonneg hr.1 _) (Real.exp_nonneg _))
      have := mul_le_mul_of_nonneg_left hr.2 hS
      linarith

lemma upper_moment (m : ℕ) {S : ℝ} (hS : 0 ≤ S) :
    ((m:ℝ)+1-S) * (∫ r in (0:ℝ)..1, r^m * Real.exp (S*(1-r))) ≤ 1 := by
  calc
    _ ≤ ∫ r in (0:ℝ)..1, (((m:ℝ)+1)+(-S)*r)*(r^m * Real.exp ((-S)*(r-1))) := by
      rw [← intervalIntegral.integral_const_mul]
      apply integral_compare (by fun_prop) (by fun_prop)
      intro r hr
      rw [show -S*(r-1) = S*(1-r) by ring]
      apply mul_le_mul_of_nonneg_right _ (mul_nonneg (pow_nonneg hr.1 _) (Real.exp_nonneg _))
      have := mul_le_mul_of_nonneg_left hr.2 hS
      linarith
    _ = 1 := int_moment_identity m (-S)

lemma adjacent_fin (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val) :
    B (prev k) k * col0 B 1 (prev k) ≤ ((k.val : ℝ)+S)*col0 B 1 k := by
  let l := prev k
  let β := B l k
  have hb : 0 ≤ β := h.beta_nn hk
  have hcx := h.col_nn zero_le_one l
  have hm := lower_moment l.val h.scale
  have hl : (l.val : ℝ) + 1 = k.val := by
    have hn : l.val + 1 = k.val := by dsimp [l]; omega
    exact_mod_cast hn
  rw [hl] at hm
  have hI :
      col0 B 1 l * (∫ r in (0:ℝ)..1, r^l.val * Real.exp (S*(r-1))) ≤
        ∫ r in (0:ℝ)..1, diagTail B (1-r) k * col0 B r l := by
    rw [← intervalIntegral.integral_const_mul]
    apply integral_compare (by fun_prop)
      (((flow_entry_cont _ _ _).comp (continuous_const.sub continuous_id)).mul (flow_entry_cont _ _ _))
    intro r hr
    have hg := flow_diag_lower (h.tail_shift k) (sub_nonneg.mpr hr.2) k
    rw [show -((1-r)*S) = S*(r-1) by ring] at hg
    calc
      _ = Real.exp (S*(r-1)) * (r^l.val * col0 B 1 l) := by ring
      _ ≤ _ := mul_le_mul hg (col_scale_one h l hr.1 hr.2).1
        (mul_nonneg (pow_nonneg hr.1 _) hcx)
        (flow_nn_shift (h.tail_shift k) (sub_nonneg.mpr hr.2) k k)
  have hks : 0 ≤ (k.val : ℝ)+S := add_nonneg (Nat.cast_nonneg _) h.scale
  have ht := tail_formula h.band k hk 1
  rw [h.symm.apply (prev k) k] at ht
  rw [ht]
  calc
    _ = (β * col0 B 1 l) * 1 := by ring
    _ ≤ (β * col0 B 1 l) * (((k.val : ℝ)+S) * (∫ r in (0:ℝ)..1, r^l.val * Real.exp (S*(r-1)))) :=
      mul_le_mul_of_nonneg_left hm (mul_nonneg hb hcx)
    _ = ((k.val : ℝ)+S)*β*(col0 B 1 l * (∫ r in (0:ℝ)..1, r^l.val * Real.exp (S*(r-1)))) := by ring
    _ ≤ ((k.val : ℝ)+S)*β*(∫ r in (0:ℝ)..1, diagTail B (1-r) k * col0 B r l) :=
      mul_le_mul_of_nonneg_left hI (mul_nonneg hks hb)
    _ = _ := by change _ = ((k.val : ℝ)+S)*(β*(∫ r in (0:ℝ)..1, diagTail B (1-r) k * col0 B r l)); ring

end
end LanczosExp
