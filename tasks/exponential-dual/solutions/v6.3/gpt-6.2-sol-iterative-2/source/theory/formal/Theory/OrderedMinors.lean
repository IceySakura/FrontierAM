import Theory.Kernel
import Mathlib.Analysis.Calculus.Deriv.Pi

open Matrix MeasureTheory
open scoped Matrix Matrix.Norms.Operator

namespace LanczosExp
noncomputable section

abbrev Pair (n : ℕ) := {p : Fin n × Fin n // p.1 < p.2}

def compound {n : ℕ} (B : Mat (Fin n)) : Mat (Pair n) :=
  Matrix.of fun i j =>
    (if i.val.2 = j.val.2 then B i.val.1 j.val.1 else 0) +
    (if i.val.1 = j.val.1 then B i.val.2 j.val.2 else 0)

lemma compound_off {n : ℕ} {B : Mat (Fin n)} (hB : Metzler B) :
    Metzler (compound B) := by
  intro i j hij
  by_cases h₁ : i.val.1 = j.val.1
  · have h₂ : i.val.2 ≠ j.val.2 := fun h => hij (Subtype.ext (Prod.ext h₁ h))
    simpa [compound, h₁, h₂] using hB i.val.2 j.val.2 h₂
  · by_cases h₂ : i.val.2 = j.val.2
    · simpa [compound, h₁, h₂] using hB i.val.1 j.val.1 h₁
    · simp [compound, h₁, h₂]

lemma compound_diag {n : ℕ} {B : Mat (Fin n)} {S : ℝ} (hD : ∀ i, -S ≤ B i i) :
    ∀ i, -(2*S) ≤ compound B i i := by
  intro i
  simp [compound]
  linarith [hD i.val.1, hD i.val.2]

def minorAt {n : ℕ} (B : Mat (Fin n)) (s : ℝ) (i j p q : Fin n) : ℝ :=
  flow B s i p * flow B s j q - flow B s i q * flow B s j p

def minors {n : ℕ} (B : Mat (Fin n)) (s : ℝ) : Mat (Pair n) :=
  Matrix.of fun i j => minorAt B s i.val.1 i.val.2 j.val.1 j.val.2

lemma minor_diag {n : ℕ} (B : Mat (Fin n)) (s : ℝ) (i p q : Fin n) :
    minorAt B s i i p q = 0 := by unfold minorAt; ring

lemma minorAt_diff {n : ℕ} (B : Mat (Fin n)) (s : ℝ) (i j p q : Fin n) :
    HasDerivAt (fun r => minorAt B r i j p q)
      ((∑ a, B i a * minorAt B s a j p q) + ∑ a, B j a * minorAt B s i a p q) s := by
  have d₁ := (flow_entry_diff B s i p).mul (flow_entry_diff B s j q)
  have d₂ := (flow_entry_diff B s i q).mul (flow_entry_diff B s j p)
  convert d₁.sub d₂ using 1
  · rfl
  · simp only [minorAt, Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul, mul_sub,
      ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro a _
    ring

private lemma sum_pair_left {n : ℕ} (j : Fin n) (f : Fin n → ℝ) :
    (∑ x : Pair n, if x.val.2 = j then f x.val.1 else 0) =
      ∑ a : Fin n, if a < j then f a else 0 := by
  classical
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  refine Finset.sum_bij (fun x _ => x.val.1) ?_ ?_ ?_ ?_
  · intro x hx
    have he : x.val.2 = j := (Finset.mem_filter.mp hx).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, he ▸ x.property⟩
  · intro x hx y hy he
    exact Subtype.ext (Prod.ext he ((Finset.mem_filter.mp hx).2.trans (Finset.mem_filter.mp hy).2.symm))
  · intro a ha
    exact ⟨⟨(a, j), (Finset.mem_filter.mp ha).2⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩, rfl⟩
  · intros
    rfl

private lemma sum_pair_right {n : ℕ} (i : Fin n) (f : Fin n → ℝ) :
    (∑ x : Pair n, if x.val.1 = i then f x.val.2 else 0) =
      ∑ a : Fin n, if i < a then f a else 0 := by
  classical
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  refine Finset.sum_bij (fun x _ => x.val.2) ?_ ?_ ?_ ?_
  · intro x hx
    have he : x.val.1 = i := (Finset.mem_filter.mp hx).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, he ▸ x.property⟩
  · intro x hx y hy he
    exact Subtype.ext (Prod.ext ((Finset.mem_filter.mp hx).2.trans (Finset.mem_filter.mp hy).2.symm) he)
  · intro a ha
    exact ⟨⟨(i, a), (Finset.mem_filter.mp ha).2⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩, rfl⟩
  · intros
    rfl

lemma minors_diff {n : ℕ} {B : Mat (Fin n)} (hBand : Band B) (s : ℝ) (i j : Pair n) :
    HasDerivAt (fun r => minors B r i j) ((compound B * minors B s) i j) s := by
  have hi := i.property
  change i.val.1.val < i.val.2.val at hi
  simp only [Matrix.mul_apply, compound, minors, Matrix.of_apply, add_mul, ite_mul, zero_mul,
    Finset.sum_add_distrib]
  have e₁ :
      (∑ x : Pair n, if i.val.2 = x.val.2 then
        B i.val.1 x.val.1 * minorAt B s x.val.1 x.val.2 j.val.1 j.val.2 else 0) =
      ∑ a, B i.val.1 a * minorAt B s a i.val.2 j.val.1 j.val.2 := by
    calc
      _ = ∑ x : Pair n, if x.val.2 = i.val.2 then
        B i.val.1 x.val.1 * minorAt B s x.val.1 i.val.2 j.val.1 j.val.2 else 0 := by
          apply Finset.sum_congr rfl
          intro x _
          by_cases he : x.val.2 = i.val.2
          · simp [he]
          · simp [he, Ne.symm he]
      _ = ∑ a, if a < i.val.2 then B i.val.1 a * minorAt B s a i.val.2 j.val.1 j.val.2 else 0 :=
        sum_pair_left _ (fun a => B i.val.1 a * minorAt B s a i.val.2 j.val.1 j.val.2)
      _ = _ := by
        apply Finset.sum_congr rfl
        intro a _
        by_cases h : a < i.val.2
        · simp [h]
        · by_cases h' : a = i.val.2
          · simp [h, h', minor_diag]
          · have : i.val.2.val < a.val := (show i.val.2 < a from
              lt_of_le_of_ne (le_of_not_gt h) (Ne.symm h'))
            simp [h, hBand i.val.1 a (Or.inl (by omega))]
  have e₂ :
      (∑ x : Pair n, if i.val.1 = x.val.1 then
        B i.val.2 x.val.2 * minorAt B s x.val.1 x.val.2 j.val.1 j.val.2 else 0) =
      ∑ a, B i.val.2 a * minorAt B s i.val.1 a j.val.1 j.val.2 := by
    calc
      _ = ∑ x : Pair n, if x.val.1 = i.val.1 then
        B i.val.2 x.val.2 * minorAt B s i.val.1 x.val.2 j.val.1 j.val.2 else 0 := by
          apply Finset.sum_congr rfl
          intro x _
          by_cases he : x.val.1 = i.val.1
          · simp [he]
          · simp [he, Ne.symm he]
      _ = ∑ a, if i.val.1 < a then B i.val.2 a * minorAt B s i.val.1 a j.val.1 j.val.2 else 0 :=
        sum_pair_right _ (fun a => B i.val.2 a * minorAt B s i.val.1 a j.val.1 j.val.2)
      _ = _ := by
        apply Finset.sum_congr rfl
        intro a _
        by_cases h : i.val.1 < a
        · simp [h]
        · by_cases h' : a = i.val.1
          · simp [h', minor_diag]
          · have : a.val < i.val.1.val := (show a < i.val.1 from lt_of_le_of_ne (le_of_not_gt h) h')
            simp [h, hBand i.val.2 a (Or.inr (by omega))]
  rw [e₁, e₂]
  exact minorAt_diff B s _ _ _ _

lemma minors_zero {n : ℕ} (B : Mat (Fin n)) : minors B 0 = 1 := by
  classical
  ext i j
  have hi := i.property
  have hj := j.property
  have h : ¬(i.val.1 = j.val.2 ∧ i.val.2 = j.val.1) := by
    rintro ⟨ha, hb⟩
    rw [ha, hb] at hi
    exact (not_lt_of_ge hj.le hi)
  by_cases h' : i = j
  · subst j
    simp [minors, minorAt, Matrix.one_apply_ne (ne_of_lt hi), Matrix.one_apply_ne (ne_of_gt hi)]
  · have hd : ¬(i.val.1 = j.val.1 ∧ i.val.2 = j.val.2) :=
      fun ⟨ha, hb⟩ => h' (Subtype.ext (Prod.ext ha hb))
    simp only [minors, Matrix.of_apply, minorAt, flow_zero, Matrix.one_apply_ne h']
    by_cases e₁ : i.val.1 = j.val.1 <;> by_cases e₂ : i.val.1 = j.val.2 <;>
      by_cases e₃ : i.val.2 = j.val.1 <;> by_cases e₄ : i.val.2 = j.val.2 <;>
      simp_all [Matrix.one_apply]

lemma minors_eq_flow {n : ℕ} {B : Mat (Fin n)} (hBand : Band B) (u : ℝ) :
    minors B u = flow (compound B) u := by
  let F := compound B
  ext i j
  have hd (s : ℝ) :
      HasDerivAt (fun r => (flow F (u-r) * minors B r) i j)
        ((-(flow F (u-s) * F) * minors B s + flow F (u-s) * (F * minors B s)) i j) s := by
    simp only [Matrix.add_apply, Matrix.mul_apply, ← Finset.sum_add_distrib]
    apply HasDerivAt.fun_sum
    intro a _
    have hk : HasDerivAt (fun r => flow F (u-r) i a) ((-(flow F (u-s) * F)) i a) s :=
      (entry i a).hasFDerivAt.comp_hasDerivAt s (flow_diff_sub F u s)
    exact hk.mul (minors_diff hBand s a j)
  have hzero (s : ℝ) : HasDerivAt (fun r => (flow F (u-r) * minors B r) i j) 0 s := by
    simpa [neg_mul, Matrix.mul_assoc] using hd s
  have hft := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => hzero s) (continuous_const.intervalIntegrable (μ := volume) 0 u)
  exact sub_eq_zero.mp (by simpa [F, minors_zero] using hft.symm)

lemma ordered_minor_nn {n : ℕ} {B : Mat (Fin n)} {S : ℝ} (hBand : Band B)
    (hB : Metzler B) (hD : ∀ i, -S ≤ B i i) {s : ℝ} (hs : 0 ≤ s)
    {i j p q : Fin n} (hij : i < j) (hpq : p < q) :
    0 ≤ minorAt B s i j p q := by
  change 0 ≤ minors B s (⟨(i,j), hij⟩ : Pair n) ⟨(p,q), hpq⟩
  rw [minors_eq_flow hBand]
  exact flow_nn_shift (shifted_nn (compound_off hB) (compound_diag hD)) hs _ _

lemma time_cross {n : ℕ} {B : Mat (Fin (n+1))} {S : ℝ} (hBand : Band B)
    (hB : Metzler B) (hD : ∀ i, -S ≤ B i i) {s u : ℝ} (hs : 0 ≤ s) (hsu : s ≤ u)
    {i j : Fin (n+1)} (hij : i < j) :
    flow B s j 0 * flow B u i 0 ≤ flow B s i 0 * flow B u j 0 := by
  have hn a : 0 ≤ minorAt B s i j 0 a := by
    by_cases ha : a = 0
    · simp [ha, minorAt]
    · exact ordered_minor_nn hBand hB hD hs hij (bot_lt_iff_ne_bot.mpr ha)
  have hm : flow B u = flow B s * flow B (u-s) := by rw [← flow_add]; congr 1; ring
  rw [hm, Matrix.mul_apply, Matrix.mul_apply, Finset.mul_sum, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  have h := mul_le_mul_of_nonneg_right (sub_nonneg.mp (hn a))
    (flow_nn_shift (shifted_nn hB hD) (sub_nonneg.mpr hsu) a 0)
  simpa only [mul_assoc, mul_left_comm (flow B s j 0), mul_left_comm (flow B s i 0)] using h

end
end LanczosExp
