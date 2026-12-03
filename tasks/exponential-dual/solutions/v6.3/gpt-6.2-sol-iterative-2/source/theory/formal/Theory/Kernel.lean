import Theory.Definitions
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

open NormedSpace Matrix MeasureTheory
open scoped Matrix Matrix.Norms.Operator

namespace LanczosExp
noncomputable section

section Basic
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def entry (i j : ι) : Mat ι →L[ℝ] ℝ :=
  { toLinearMap :=
      { toFun := fun A => A i j
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    cont := continuous_apply_apply i j }

@[simp] lemma entry_apply (i j : ι) (B : Mat ι) : entry i j B = B i j := rfl

@[simp] lemma flow_zero (B : Mat ι) : flow B 0 = 1 := by simp [flow]

lemma flow_add (B : Mat ι) (s u : ℝ) : flow B (s+u) = flow B s * flow B u := by
  unfold flow
  rw [add_smul, Matrix.exp_add_of_commute _ _ (((Commute.refl B).smul_left s).smul_right u)]

lemma flow_comm (B : Mat ι) (s : ℝ) : B * flow B s = flow B s * B :=
  ((Commute.refl B).smul_right s).exp_right

lemma flow_symm {B : Mat ι} (hB : B.IsSymm) (s : ℝ) : (flow B s).IsSymm :=
  (hB.smul s).exp

lemma flow_diff (B : Mat ι) (s : ℝ) :
    HasDerivAt (flow B) (B * flow B s) s :=
  hasDerivAt_exp_smul_const' B s

lemma flow_cont (B : Mat ι) : Continuous (flow B) :=
  continuous_iff_continuousAt.mpr fun s => (flow_diff B s).continuousAt

lemma flow_entry_cont (B : Mat ι) (i j : ι) : Continuous (fun s => flow B s i j) :=
  (entry i j).continuous.comp (flow_cont B)

lemma flow_entry_diff (B : Mat ι) (s : ℝ) (i j : ι) :
    HasDerivAt (fun r => flow B r i j) ((B * flow B s) i j) s := by
  exact (entry i j).hasFDerivAt.comp_hasDerivAt s (flow_diff B s)

lemma flow_diff_sub (B : Mat ι) (u s : ℝ) :
    HasDerivAt (fun r => flow B (u-r)) (-(flow B (u-s) * B)) s := by
  have hh : HasDerivAt (fun r : ℝ => u-r) (-1) s := by
    exact (hasDerivAt_id' s).const_sub u
  have h := (flow_diff B (u-s)).scomp s hh
  rw [neg_one_smul, flow_comm] at h
  exact h

lemma duhamel (B C : Mat ι) (u : ℝ) (i j : ι) :
    flow B u i j - flow C u i j =
      ∫ s in (0 : ℝ)..u, (flow C (u-s) * (B-C) * flow B s) i j := by
  symm
  have hd (s : ℝ) : HasDerivAt (fun r => flow C (u-r) * flow B r)
      (flow C (u-s) * (B-C) * flow B s) s := by
    have he : -(flow C (u-s) * C) * flow B s + flow C (u-s) * (B * flow B s) =
        flow C (u-s) * (B-C) * flow B s := by
      simp only [Matrix.mul_sub, Matrix.sub_mul, neg_mul, Matrix.mul_assoc]
      abel
    rw [← he]
    exact (flow_diff_sub C u s).mul (flow_diff B s)
  have hd' (s : ℝ) : HasDerivAt (fun r => (flow C (u-r) * flow B r) i j)
      ((flow C (u-s) * (B-C) * flow B s) i j) s :=
    (entry i j).hasFDerivAt.comp_hasDerivAt s (hd s)
  have hc : Continuous (fun s => (flow C (u-s) * (B-C) * flow B s) i j) :=
    (entry i j).continuous.comp
      ((((flow_cont C).comp (continuous_const.sub continuous_id)).mul continuous_const).mul
        (flow_cont B))
  simpa using intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => hd' s) (hc.intervalIntegrable 0 u)

lemma flow_shift (B : Mat ι) (S s : ℝ) :
    flow (B + S • 1) s = Real.exp (s*S) • flow B s := by
  have hdiag : s • (S • (1 : Mat ι)) = Matrix.diagonal (fun _ => s*S) := by
    ext i j
    by_cases he : i = j
    · subst j; simp [Matrix.diagonal_apply_eq]
    · simp [Matrix.one_apply_ne he, Matrix.diagonal_apply_ne _ he]
  have hediag : NormedSpace.exp (s • (S • (1 : Mat ι))) = Real.exp (s*S) • (1 : Mat ι) := by
    rw [hdiag, Matrix.exp_diagonal]
    ext i j
    by_cases he : i = j
    · subst j; simp [Real.exp_eq_exp_ℝ]
    · simp [Matrix.one_apply_ne he, Matrix.diagonal_apply_ne _ he]
  unfold flow
  rw [smul_add, Matrix.exp_add_of_commute _ _
    (((Commute.one_right B).smul_left s).smul_right S |>.smul_right s),
    hediag, Matrix.mul_smul, Matrix.mul_one]

lemma flow_unshift (B : Mat ι) (S s : ℝ) :
    flow B s = Real.exp (-(s*S)) • flow (B + S • 1) s := by
  rw [flow_shift, smul_smul, ← Real.exp_add]
  simp

lemma shifted_nn {B : Mat ι} {S : ℝ} (hb : Metzler B)
    (hd : ∀ i, -S ≤ B i i) : nn (B + S • 1) := by
  intro i j
  by_cases h : i = j
  · subst j
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one]
    linarith [hd i]
  · simpa [Matrix.one_apply_ne h] using hb i j h

lemma pow_nn {A : Mat ι} (hA : nn A) (m : ℕ) : nn (A^m) := by
  induction m with
  | zero =>
    intro i j
    by_cases he : i = j <;> simp [Matrix.one_apply, he]
  | succ m ih =>
    intro i j
    rw [pow_succ, Matrix.mul_apply]
    exact Finset.sum_nonneg fun l _ => mul_nonneg (ih i l) (hA l j)

lemma pow_entry_mono {A B : Mat ι} (hA : nn A) (hB : nn B)
    (hAB : ∀ i j, A i j ≤ B i j) (m : ℕ) (i j : ι) :
    (A^m) i j ≤ (B^m) i j := by
  induction m generalizing i j with
  | zero => simp
  | succ m ih =>
    simp only [pow_succ, Matrix.mul_apply]
    exact Finset.sum_le_sum fun l _ => mul_le_mul (ih i l) (hAB l j) (hA l j) (pow_nn hB m i l)

lemma flow_hasSum (B : Mat ι) (s : ℝ) (i j : ι) :
    HasSum (fun m : ℕ => ((m.factorial : ℝ)⁻¹ * s^m) * (B^m) i j) (flow B s i j) := by
  have h := (expSeries_summable' (𝕂 := ℝ) (s • B)).hasSum
  convert h.map (entry i j) (entry i j).continuous using 1
  · ext m
    simp only [Function.comp_apply, entry_apply, smul_pow, smul_smul,
      Matrix.smul_apply, smul_eq_mul]
  · rw [flow, congr_fun (exp_eq_tsum ℝ) (s • B)]
    rfl

lemma flow_nn {B : Mat ι} (hB : nn B) {s : ℝ} (hs : 0 ≤ s) : nn (flow B s) := by
  intro i j
  rw [← (flow_hasSum B s i j).tsum_eq]
  exact tsum_nonneg fun m => mul_nonneg (by positivity) (pow_nn hB m i j)

lemma flow_nn_shift {B : Mat ι} {S : ℝ} (hB : nn (B + S • 1))
    {s : ℝ} (hs : 0 ≤ s) : nn (flow B s) := by
  intro i j
  rw [flow_unshift B S s, Matrix.smul_apply, smul_eq_mul]
  exact mul_nonneg (Real.exp_nonneg _) (flow_nn hB hs i j)

lemma flow_diag_lower {B : Mat ι} {S : ℝ} (hB : nn (B + S • 1))
    {s : ℝ} (hs : 0 ≤ s) (j : ι) : Real.exp (-(s*S)) ≤ flow B s j j := by
  let F := B + S • (1 : Mat ι)
  have h := (flow_hasSum F s j j).summable.le_tsum 0
    (fun m _ => mul_nonneg (by positivity) (pow_nn hB m j j))
  rw [(flow_hasSum F s j j).tsum_eq] at h
  simp at h
  rw [flow_unshift B S s, Matrix.smul_apply, smul_eq_mul]
  simpa using mul_le_mul_of_nonneg_left h (Real.exp_nonneg (-(s*S)))

lemma flow_upper_growth {B : Mat ι} {S : ℝ} (hB : nn (B + S • 1))
    {s u : ℝ} (hs : 0 ≤ s) (hsu : s ≤ u) (i j : ι) :
    flow B s i j ≤ Real.exp (S*(u-s)) * flow B u i j := by
  let F := B + S • (1 : Mat ι)
  have hm := (flow_hasSum F s i j).summable.tsum_le_tsum
    (f := fun m : ℕ => ((m.factorial : ℝ)⁻¹ * s^m) * (F^m) i j)
    (g := fun m : ℕ => ((m.factorial : ℝ)⁻¹ * u^m) * (F^m) i j)
    (fun m => mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hs hsu _) (by positivity)) (pow_nn hB m i j))
    (flow_hasSum F u i j).summable
  rw [(flow_hasSum F s i j).tsum_eq, (flow_hasSum F u i j).tsum_eq] at hm
  rw [flow_unshift B S s, flow_unshift B S u]
  simp only [Matrix.smul_apply, smul_eq_mul]
  rw [← mul_assoc, ← Real.exp_add, show S * (u-s) + -(u*S) = -(s*S) by ring]
  exact mul_le_mul_of_nonneg_left hm (Real.exp_nonneg _)

lemma flow_shift_mono {A B : Mat ι} {S : ℝ} (hA : nn (A + S • 1)) (hB : nn (B + S • 1))
    (hAB : ∀ i j, A i j ≤ B i j) {s : ℝ} (hs : 0 ≤ s) (i j : ι) :
    flow A s i j ≤ flow B s i j := by
  rw [flow_unshift A S s, flow_unshift B S s]
  simp only [Matrix.smul_apply, smul_eq_mul]
  apply mul_le_mul_of_nonneg_left _ (Real.exp_nonneg _)
  rw [← (flow_hasSum (A + S • 1) s i j).tsum_eq, ← (flow_hasSum (B + S • 1) s i j).tsum_eq]
  apply Summable.tsum_le_tsum _ (flow_hasSum _ _ _ _).summable (flow_hasSum _ _ _ _).summable
  intro m
  exact mul_le_mul_of_nonneg_left
    (pow_entry_mono hA hB (fun a b => add_le_add (hAB a b) le_rfl) m i j) (by positivity)

lemma diag_antitone {B : Mat ι} (hB : B.IsSymm) (hQ : nsd B) (i : ι) :
    Antitone (fun s => flow B s i i) := by
  apply antitone_of_deriv_nonpos (fun s => (flow_entry_diff B s i i).differentiableAt)
  intro s
  rw [(flow_entry_diff B s i i).deriv,
    show s = s/2 + s/2 by ring, flow_add, ← Matrix.mul_assoc, flow_comm,
    Matrix.mul_assoc, Matrix.mul_apply]
  have hsym : ∀ j, flow B (s/2) i j = flow B (s/2) j i := fun j =>
    (flow_symm hB (s/2)).apply j i
  simpa only [dotProduct, Matrix.mulVec, Matrix.mul_apply, hsym] using
    hQ (fun j => flow B (s/2) j i)

lemma col_sq_le_one {B : Mat ι} (hB : B.IsSymm) (hQ : nsd B)
    {s : ℝ} (hs : 0 ≤ s) (j : ι) :
    (∑ i, (flow B s i j)^2) ≤ 1 := by
  have h := diag_antitone hB hQ j (show (0 : ℝ) ≤ s+s by positivity)
  change flow B (s+s) j j ≤ flow B 0 j j at h
  rw [flow_add, flow_zero, Matrix.one_apply_eq, Matrix.mul_apply] at h
  have hs' : ∀ i, flow B s j i = flow B s i j := fun i => (flow_symm hB s).apply i j
  simpa only [hs', pow_two] using h

@[simp] lemma restrict_apply (B : Mat ι) (H : ι → Prop) [DecidablePred H] (i j : ι) :
    restrict B H i j = if H i ∧ H j then B i j else 0 := rfl

lemma restrict_symm {B : Mat ι} (hB : B.IsSymm) (H : ι → Prop) [DecidablePred H] :
    (restrict B H).IsSymm :=
  Matrix.IsSymm.ext fun i j => by by_cases hi : H i <;> by_cases hj : H j <;>
    simp [hi, hj, hB.apply i j]

lemma restrict_nsd {B : Mat ι} (hQ : nsd B) (H : ι → Prop) [DecidablePred H] :
    nsd (restrict B H) := by
  intro v
  let z (i : ι) := if H i then v i else 0
  convert hQ z using 1
  simp only [dotProduct, Matrix.mulVec]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : H i
  · simp only [z, hi, if_true, restrict_apply, true_and]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : H j <;> simp [hj]
  · simp [z, hi]

lemma restrict_off {B : Mat ι} (hB : Metzler B) (H : ι → Prop) [DecidablePred H] :
    Metzler (restrict B H) := by
  intro i j hn
  by_cases h : H i ∧ H j <;> simp [h, hB i j hn]

lemma restrict_diag {B : Mat ι} {S : ℝ} (hS : 0 ≤ S) (hB : ∀ i, -S ≤ B i i)
    (H : ι → Prop) [DecidablePred H] : ∀ i, -S ≤ restrict B H i i := by
  intro i
  by_cases h : H i
  · simpa [h] using hB i
  · simpa [h] using neg_nonpos.mpr hS

lemma restrict_flow_out (B : Mat ι) (H : ι → Prop) [DecidablePred H] (s : ℝ)
    (i j : ι) (hj : ¬ H j) : flow (restrict B H) s i j = (1 : Mat ι) i j := by
  have hp (m : ℕ) : (restrict B H ^ (m+1)) i j = 0 := by
    simp [pow_succ, Matrix.mul_apply, hj]
  rw [← (flow_hasSum (restrict B H) s i j).tsum_eq,
    (flow_hasSum (restrict B H) s i j).summable.tsum_eq_zero_add]
  simp [hp]

lemma restrict_flow_le {B : Mat ι} {S : ℝ} (hS : 0 ≤ S) (hB : Metzler B)
    (hD : ∀ i, -S ≤ B i i) (H : ι → Prop) [DecidablePred H]
    {s : ℝ} (hs : 0 ≤ s) (i j : ι) (hi : H i) (hj : H j) :
    flow (restrict B H) s i j ≤ flow B s i j := by
  -- After shifting, discard all entries outside the compressed block,
  -- including the artificial padded diagonal.
  let F := restrict (B + S • 1) H
  let G := restrict B H + S • (1 : Mat ι)
  have hF : nn F := by
    intro a b
    by_cases h : H a ∧ H b
    · simpa only [F, restrict_apply, if_pos h] using shifted_nn hB hD a b
    · simp [F, h]
  have hFG : ∀ m : ℕ, ∀ a b, H a → H b → (F^m) a b = (G^m) a b := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      intro a b ha hb
      simp only [pow_succ, Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro c _
      by_cases hc : H c
      · simp [F, G, ha, hb, hc, ih c b hc hb, ih a c ha hc]
      · have hcb : c ≠ b := fun e => hc (e.symm ▸ hb)
        simp [F, G, hc, Matrix.one_apply_ne hcb]
  have hF_le : ∀ a b, F a b ≤ (B + S • 1) a b := by
    intro a b
    by_cases h : H a ∧ H b
    · simp [F, h]
    · simpa only [F, restrict_apply, if_neg h] using shifted_nn hB hD a b
  rw [flow_unshift (restrict B H) S s, flow_unshift B S s]
  simp only [Matrix.smul_apply, smul_eq_mul]
  apply mul_le_mul_of_nonneg_left _ (Real.exp_nonneg _)
  rw [← (flow_hasSum G s i j).tsum_eq, ← (flow_hasSum (B + S • 1) s i j).tsum_eq]
  apply Summable.tsum_le_tsum _ (flow_hasSum G s i j).summable (flow_hasSum _ s i j).summable
  intro m
  rw [← hFG m i j hi hj]
  exact mul_le_mul_of_nonneg_left (pow_entry_mono hF (shifted_nn hB hD) hF_le m i j) (by positivity)

end Basic
end
end LanczosExp
