import Theory.Scaling

open Matrix MeasureTheory Set
open scoped Matrix

namespace LanczosExp
noncomputable section

variable {n : ℕ} {B : Mat (Fin (n+1))} {S : ℝ}

def leadSet (k : ℕ) : Finset (Fin (n+1)) := Finset.univ.filter (fun i => i.val < k)

@[simp] lemma mem_leadSet {k : ℕ} {i : Fin (n+1)} :
    i ∈ leadSet k ↔ i.val < k := by simp [leadSet]

abbrev portCol (B : Mat (Fin (n+1))) (k : Fin (n+1)) (s : ℝ) (i : Fin (n+1)) :=
  flow (head B k.val) (1-s) i (prev k)

lemma port_cont (B : Mat (Fin (n+1))) (k : Fin (n+1)) (i : Fin (n+1)) :
    Continuous (fun s => portCol B k s i) :=
  (flow_entry_cont _ _ _).comp (continuous_const.sub continuous_id)

lemma port_nn (h : HeatBounds B S) (k : Fin (n+1)) {s : ℝ} (hs : s ≤ 1) (i : Fin (n+1)) :
    0 ≤ portCol B k s i :=
  flow_nn_shift (h.head_shift k) (sub_nonneg.mpr hs) _ _

lemma head_sum_identity (hBand : Band B) (k : Fin (n+1)) (hk : 0 < k.val)
    (v : Fin (n+1) → ℝ) :
    (∑ i ∈ leadSet k.val, v i * headErr B k i) =
      B (prev k) k * (∫ s in (0:ℝ)..1, ∑ i ∈ leadSet k.val, v i * portCol B k s i * col0 B s k) := by
  have hc i : Continuous (fun s => v i * portCol B k s i * col0 B s k) :=
    (continuous_const.mul (port_cont B k i)).mul (flow_entry_cont B k 0)
  rw [intervalIntegral.integral_finsetSum (fun i _ => (hc i).intervalIntegrable 0 1), Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  simp only [headErr, head_formula hBand k hk i (mem_leadSet.mp hi) 1]
  rw [show (fun s => v i * portCol B k s i * col0 B s k) =
      (fun s => v i * (portCol B k s i * col0 B s k)) by funext s; ring,
      intervalIntegral.integral_const_mul]
  ring

lemma port_bridge (h : HeatBounds B S) {k : Fin (n+1)} (hk : 0 < k.val) {s : ℝ}
    (hs : s ∈ Icc (0 : ℝ) 1) :
    (∑ i ∈ leadSet k.val, portCol B k s i * col0 B s i) ≤ col0 B 1 (prev k) := by
  have hp : (prev k).val < k.val := by rw [prev_val]; omega
  have hsy : (head B k.val).IsSymm := restrict_symm h.symm (fun i => i.val < k.val)
  calc
    _ ≤ ∑ i ∈ leadSet k.val, flow B (1-s) (prev k) i * col0 B s i := by
      apply Finset.sum_le_sum
      intro i hi
      apply mul_le_mul_of_nonneg_right _ (h.col_nn hs.1 i)
      change flow (head B k.val) (1-s) i (prev k) ≤ _
      rw [(flow_symm hsy _).apply (prev k) i]
      exact restrict_flow_le h.scale h.off h.diag (fun i => i.val < k.val)
        (sub_nonneg.mpr hs.2) _ _ hp (mem_leadSet.mp hi)
    _ ≤ ∑ i, flow B (1-s) (prev k) i * col0 B s i := by
      apply Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
      intro i _ _
      exact mul_nonneg (flow_nn_shift (shifted_nn h.off h.diag) (sub_nonneg.mpr hs.2) _ _)
        (h.col_nn hs.1 i)
    _ = col0 B 1 (prev k) := by
      change (flow B (1-s) * flow B s) (prev k) 0 = _
      rw [← flow_add, sub_add_cancel]

lemma returned_energy (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val) :
    (∑ i ∈ leadSet k.val, (headErr B k i)^2) ≤ B (prev k) k * col0 B 1 k * col0 B 1 (prev k) := by
  have hβ := h.beta_nn hk
  have cx := h.col_nn zero_le_one k
  have hc : Continuous (fun s => ∑ i ∈ leadSet k.val, col0 B 1 i * portCol B k s i * col0 B s k) := by
    apply continuous_finsetSum
    intro i _
    exact (continuous_const.mul (port_cont B k i)).mul (flow_entry_cont B k 0)
  calc
    _ ≤ ∑ i ∈ leadSet k.val, col0 B 1 i * headErr B k i := by
      apply Finset.sum_le_sum
      intro i hi
      have e0 := head_err_nonneg h.scale h.off h.diag h.band hk i (mem_leadSet.mp hi)
      have e1 : headErr B k i ≤ col0 B 1 i :=
        sub_le_self _ (flow_nn_shift (h.head_shift k) zero_le_one i 0)
      exact by simpa only [pow_two] using mul_le_mul_of_nonneg_right e1 e0
    _ = _ := head_sum_identity h.band k hk (col0 B 1)
    _ ≤ B (prev k) k * ∫ _s in (0:ℝ)..1, col0 B 1 k * col0 B 1 (prev k) := by
      apply mul_le_mul_of_nonneg_left _ hβ
      apply integral_compare hc continuous_const
      intro s hs
      calc
        _ ≤ ∑ i ∈ leadSet k.val, col0 B 1 k * (portCol B k s i * col0 B s i) := by
          apply Finset.sum_le_sum
          intro i hi
          have ht := time_cross h.band h.off h.diag hs.1 hs.2
            (show i < k from mem_leadSet.mp hi)
          calc
            _ = (col0 B s k * col0 B 1 i) * portCol B k s i := by ring
            _ ≤ (col0 B s i * col0 B 1 k) * portCol B k s i :=
              mul_le_mul_of_nonneg_right ht (port_nn h k hs.2 i)
            _ = _ := by ring
        _ ≤ _ := by
          rw [← Finset.mul_sum]
          exact mul_le_mul_of_nonneg_left (port_bridge h hk hs) cx
    _ = _ := by simp [mul_assoc]

lemma k_dependent_energy (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val) :
    (∑ i ∈ leadSet k.val, (headErr B k i)^2) ≤ ((k.val : ℝ)+S)*(col0 B 1 k)^2 := by
  calc
    _ ≤ B (prev k) k * col0 B 1 k * col0 B 1 (prev k) := returned_energy h k hk
    _ = (B (prev k) k * col0 B 1 (prev k)) * col0 B 1 k := by ring
    _ ≤ (((k.val : ℝ)+S)*col0 B 1 k) * col0 B 1 k :=
      mul_le_mul_of_nonneg_right (adjacent_fin h k hk) (h.col_nn zero_le_one k)
    _ = _ := by ring

lemma integrated_port_bound (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val) :
    (∑ i ∈ leadSet k.val, (headErr B k i)^2) ≤
      (B (prev k) k * ∫ s in (0:ℝ)..1, col0 B s k)^2 := by
  let β := B (prev k) k
  let a := ∑ i ∈ leadSet k.val, (headErr B k i)^2
  let J := ∫ s in (0:ℝ)..1, col0 B s k
  have ha : 0 ≤ a := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hb := h.beta_nn hk
  have hJ : 0 ≤ J := intervalIntegral.integral_nonneg zero_le_one (fun _ hs => h.col_nn hs.1 k)
  have hPc : ∀ s ∈ Icc (0:ℝ) 1, (∑ i ∈ leadSet k.val, (portCol B k s i)^2) ≤ 1 := by
    intro s hs
    have hsy : (head B k.val).IsSymm := restrict_symm h.symm (fun i => i.val < k.val)
    have hq : nsd (head B k.val) := restrict_nsd h.quad (fun i => i.val < k.val)
    have hp := col_sq_le_one hsy hq (sub_nonneg.mpr hs.2) (prev k)
    exact (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
      (fun _ _ _ => sq_nonneg _)).trans hp
  have hcauch s (hs : s ∈ Icc (0:ℝ) 1) :
      (∑ i ∈ leadSet k.val, headErr B k i * portCol B k s i) ≤ Real.sqrt a := by
    refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_
    calc
      _ ≤ Real.sqrt a * Real.sqrt 1 :=
        mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (hPc s hs)) (Real.sqrt_nonneg a)
      _ = _ := by simp
  have hc : Continuous (fun s => ∑ i ∈ leadSet k.val, headErr B k i * portCol B k s i * col0 B s k) := by
    apply continuous_finsetSum
    intro i _
    exact (continuous_const.mul (port_cont B k i)).mul (flow_entry_cont B k 0)
  have hh : a ≤ Real.sqrt a * (β*J) := calc
    a = β * (∫ s in (0:ℝ)..1, ∑ i ∈ leadSet k.val, headErr B k i * portCol B k s i * col0 B s k) := by
      simpa only [a, pow_two] using head_sum_identity h.band k hk (headErr B k)
    _ ≤ β * ∫ s in (0:ℝ)..1, Real.sqrt a * col0 B s k := by
      apply mul_le_mul_of_nonneg_left _ hb
      apply integral_compare hc (continuous_const.mul (flow_entry_cont B k 0))
      intro s hs
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (hcauch s hs) (h.col_nn hs.1 k)
    _ = _ := by rw [intervalIntegral.integral_const_mul]; change β*(Real.sqrt a * J) = _; ring
  change a ≤ (β*J)^2
  by_cases hzero : a = 0
  · rw [hzero]
    exact sq_nonneg _
  have hsq := Real.sq_sqrt ha
  have hroot : Real.sqrt a ≤ β*J := by
    apply le_of_mul_le_mul_left _ (Real.sqrt_pos.2 (lt_of_le_of_ne ha (Ne.symm hzero)))
    rwa [← pow_two, hsq]
  calc
    a = (Real.sqrt a)^2 := hsq.symm
    _ ≤ _ := pow_le_pow_left₀ (Real.sqrt_nonneg _) hroot _

lemma k_large_energy (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val)
    (hlarge : 2*S ≤ (k.val : ℝ)) :
    (∑ i ∈ leadSet k.val, (headErr B k i)^2) ≤ S*(col0 B 1 k)^2 := by
  let β := B (prev k) k
  let X := col0 B 1 k
  let J := ∫ s in (0:ℝ)..1, col0 B s k
  let I := ∫ s in (0:ℝ)..1, s^k.val * Real.exp (S*(1-s))
  have hb := h.beta_nn hk
  have hble : β ≤ S := (abs_le.mp (h.entry (prev k) k)).2
  have hx : 0 ≤ X := h.col_nn zero_le_one k
  have hI : 0 ≤ I := intervalIntegral.integral_nonneg zero_le_one fun s hs =>
    mul_nonneg (pow_nonneg hs.1 _) (Real.exp_nonneg _)
  have hJ : 0 ≤ J := intervalIntegral.integral_nonneg zero_le_one fun _ hs => h.col_nn hs.1 k
  have hIJ : J ≤ X * I := by
    rw [show I = (∫ s in (0:ℝ)..1, s^k.val * Real.exp (S*(1-s))) from rfl, ← intervalIntegral.integral_const_mul]
    apply integral_compare (flow_entry_cont B k 0) (by fun_prop)
    intro s hs
    convert (col_scale_one h k hs.1 hs.2).2 using 1
    dsimp [X]
    ring
  have hi := upper_moment k.val h.scale
  change ((k.val : ℝ)+1-S) * I ≤ 1 at hi
  have oneI : I ≤ 1 := calc
    I = 1 * I := by ring
    _ ≤ ((k.val : ℝ)+1-S) * I :=
      mul_le_mul_of_nonneg_right (by linarith [h.scale]) hI
    _ ≤ 1 := hi
  have βI : β * I ≤ 1 := calc
    _ ≤ ((k.val : ℝ)+1-S) * I :=
      mul_le_mul_of_nonneg_right (by linarith) hI
    _ ≤ 1 := hi
  have hy : β * J ≤ (β * I)*X := by
    convert mul_le_mul_of_nonneg_left hIJ hb using 1
    ring
  have hy1 : β * J ≤ X := hy.trans (by simpa using mul_le_mul_of_nonneg_right βI hx)
  have hy2 : β * J ≤ S * X :=
    hy.trans (mul_le_mul_of_nonneg_right (by simpa using mul_le_mul hble oneI hI h.scale) hx)
  calc
    _ ≤ (β * J)^2 := integrated_port_bound h k hk
    _ ≤ X * (S*X) := by
      rw [pow_two]
      exact mul_le_mul hy1 hy2 (mul_nonneg hb hJ) hx
    _ = _ := by ring

lemma uniform_energy (h : HeatBounds B S) (k : Fin (n+1)) (hk : 0 < k.val) :
    (∑ i ∈ leadSet k.val, (headErr B k i)^2) ≤ (3*S)*(col0 B 1 k)^2 := by
  by_cases hk' : 2*S ≤ (k.val : ℝ)
  · exact (k_large_energy h k hk hk').trans
      (mul_le_mul_of_nonneg_right (by linarith [h.scale]) (sq_nonneg _))
  · exact (k_dependent_energy h k hk).trans
      (mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _))

end
end LanczosExp
