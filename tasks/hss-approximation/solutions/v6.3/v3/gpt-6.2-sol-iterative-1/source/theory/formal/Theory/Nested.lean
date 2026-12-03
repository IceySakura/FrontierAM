import Theory.Algebra

open scoped BigOperators Matrix

namespace HSSApprox

abbrev HMat (L k : ℕ) := RMat (Fin (Size L k)) (Fin (Size L k))

/- The full orthoprojectors at a depth, including identity at the
uncompressed depth L+1. `mono_mul` is the nesting of their ranges. -/
structure TreeProjectors (L k : ℕ) where
  P : ℕ → HMat L k
  symm : ∀ h, (P h)ᵀ = P h
  mono_mul : ∀ h j, h ≤ j → P h * P j = P h
  support : ∀ h, 1 ≤ h → h ≤ L+1 → diagAt h (P h)
  last : P (L+1) = 1

def diff {L k : ℕ} (P : TreeProjectors L k) (h : ℕ) : HMat L k :=
  P.P (h+1) - P.P h

def offThrough {L k : ℕ} (A : HMat L k) (h : ℕ) : HMat L k :=
  ∑ j ∈ Finset.Icc 1 h, siblingPart L j A

def rowResidual {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) : HMat L k :=
  ∑ h ∈ Finset.Icc 1 L, (siblingPart L h A - P.P h * siblingPart L h A)

def rowProjection {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) : HMat L k :=
  A - rowResidual P A

def colProjection {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) : HMat L k :=
  (rowProjection P Aᵀ)ᵀ

theorem TreeProjectors.symm_mul {L k : ℕ} (P : TreeProjectors L k) {h j : ℕ} (hle : h ≤ j) :
    P.P j * P.P h = P.P h := by
  have ht := congrArg Matrix.transpose (P.mono_mul h j hle)
  simpa only [Matrix.transpose_mul, P.symm] using ht

theorem diff_symmetric {L k : ℕ} (P : TreeProjectors L k) (h : ℕ) :
    (diff P h)ᵀ = diff P h := by
  simp only [diff, Matrix.transpose_sub, P.symm]

theorem diff_orthogonal {L k : ℕ} (P : TreeProjectors L k) {h j : ℕ} (hne : h ≠ j) :
    (diff P h)ᵀ * diff P j = 0 := by
  have helper (a b : ℕ) (hab : a < b) : diff P a * diff P b = 0 := by
    simp only [diff, Matrix.sub_mul, Matrix.mul_sub]
    rw [P.mono_mul (a+1) (b+1) (by omega), P.mono_mul (a+1) b (by omega),
      P.mono_mul a (b+1) (by omega), P.mono_mul a b (by omega)]
    abel
  rw [diff_symmetric]
  rcases lt_or_gt_of_ne hne with hh|hh
  · exact helper h j hh
  · simpa only [Matrix.transpose_mul, diff_symmetric, Matrix.transpose_zero]
      using congrArg Matrix.transpose (helper j h hh)

theorem diff_support {L k : ℕ} (P : TreeProjectors L k) {h : ℕ}
    (hh : 1 ≤ h) (hL : h ≤ L) : diagAt h (diff P h) := by
  intro i j hij
  have hnext : blockId (Size L k) (h+1) i ≠ blockId (Size L k) (h+1) j := by
    intro hsame
    exact hij (@refine_cut L k h (h+1) (by omega) (by omega) i j hsame)
  change P.P (h+1) i j - P.P h i j = 0
  rw [P.support (h+1) (by omega) (by omega) i j hnext,
    P.support h hh (by omega) i j hij, sub_zero]

/-- Premultiplication by a matrix supported on depth-e blocks does
not move entries across the sibling mask at any coarser depth. -/
theorem mul_sibling_support {L k e h : ℕ} (hh : 1 ≤ h) (hhe : h ≤ e) (heL : e ≤ L)
    (P A : HMat L k) (hP : diagAt e P)
    (i j : Fin (Size L k)) (hneq : splitDepth (Size L k) L i j ≠ h) :
    (P * siblingPart L h A) i j = 0 := by
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro r _
  by_cases hsame : blockId (Size L k) e i = blockId (Size L k) e r
  · have hrj : splitDepth (Size L k) L r j ≠ h := by
      intro hr
      have hs := @split_sep (Size L k) L r j (by omega)
      rw [hr] at hs
      have hd : blockId (Size L k) e r ≠ blockId (Size L k) e j := by
        intro eq
        exact hs (@refine_cut L k h e hhe (by omega) r j eq)
      apply hneq
      exact (@split_agree_in_cut L k e (hh.trans hhe) heL i r j hsame hd).trans hr
    simp [siblingPart, hrj]
  · rw [hP i r hsame, zero_mul]

theorem cross_masks_zero {n L h j : ℕ} (X Y : RMat (Fin n) (Fin n)) (hne : h ≠ j)
    (hx : ∀ a b, splitDepth n L a b ≠ h → X a b = 0)
    (hy : ∀ a b, splitDepth n L a b ≠ j → Y a b = 0) :
    frobInner X Y = 0 := by
  apply Finset.sum_eq_zero
  intro a _
  apply Finset.sum_eq_zero
  intro b _
  by_cases hab : splitDepth n L a b = h
  · rw [hy a b (hab ▸ hne), mul_zero]
  · rw [hx a b hab, zero_mul]

theorem offThrough_sq_le {L k : ℕ} (A : HMat L k) (ell : ℕ) :
    frobSq (offThrough A ell) ≤ frobSq A := by
  classical
  apply Finset.sum_le_sum
  intro i _
  apply Finset.sum_le_sum
  intro j _
  unfold offThrough
  rw [Matrix.sum_apply]
  let e := splitDepth (Size L k) L i j
  change (∑ h ∈ Finset.Icc 1 ell, (if e = h then A i j else 0))^2 ≤ (A i j)^2
  by_cases he : e ∈ Finset.Icc 1 ell
  · rw [Finset.sum_eq_single_of_mem e he, ite_eq_left rfl]
    intro h _ hne
    exact ite_eq_right (Ne.symm hne)
  · have hz : (∑ h ∈ Finset.Icc 1 ell, if e = h then A i j else 0) = 0 := by
      apply Finset.sum_eq_zero
      intro h hh
      exact ite_eq_right (fun eq : e = h => he (eq ▸ hh))
    rw [hz, zero_pow (by decide)]
    exact sq_nonneg _

set_option backward.isDefEq.respectTransparency false in
theorem nested_projection_identity {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) :
    frobSq (rowResidual P A) =
      ∑ e ∈ Finset.Icc 1 L, frobSq (diff P e * offThrough A e) := by
  classical
  let S := Finset.Icc 1 L
  let M (h : ℕ) := siblingPart L h A
  let R (h : ℕ) := M h - P.P h*M h
  let F (h e : ℕ) := if h ≤ e then diff P e*M h else 0
  have hsupport (h : ℕ) (hh : h ∈ S) (i j : Fin (Size L k))
      (hij : splitDepth (Size L k) L i j ≠ h) : R h i j = 0 := by
    have hh' := Finset.mem_Icc.mp hh
    change M h i j - (P.P h*M h) i j = 0
    have h₁ : M h i j = 0 := ite_eq_right hij
    rw [h₁, mul_sibling_support hh'.1 le_rfl hh'.2 (P.P h) A
      (P.support h hh'.1 (by omega)) i j hij, sub_zero]
  have hsum (h : ℕ) (hh : h ∈ S) : R h = ∑ e ∈ S, F h e := by
    have hh' := Finset.mem_Icc.mp hh
    have eq1 : S.filter (fun e => h ≤ e) = Finset.Ico h (L+1) := by
      ext x
      simp only [S, Finset.mem_filter, Finset.mem_Icc, Finset.mem_Ico]
      omega
    calc
      _ = (1-P.P h)*M h := by simp only [R, Matrix.sub_mul, Matrix.one_mul]
      _ = (∑ e ∈ Finset.Ico h (L+1), diff P e)*M h := by
        rw [show (∑ e ∈ Finset.Ico h (L+1), diff P e) = 1-P.P h by
          rw [show (∑ e ∈ Finset.Ico h (L+1), diff P e) =
            ∑ e ∈ Finset.Ico h (L+1), (P.P (e+1)-P.P e) by rfl,
            Finset.sum_Ico_sub P.P (by omega : h ≤ L+1), P.last]]
      _ = _ := by rw [Matrix.sum_mul, ← eq1, Finset.sum_filter]
  have heorth (h e f : ℕ) (_ : e ∈ S) (_ : f ∈ S) (hne : e ≠ f) :
      frobInner (F h e) (F h f) = 0 := by
    by_cases he : h ≤ e
    · by_cases hf : h ≤ f
      · simp only [F, ite_eq_left he, ite_eq_left hf, inner_trace, Matrix.transpose_mul,
          Matrix.mul_assoc]
        rw [← Matrix.mul_assoc (diff P e)ᵀ (diff P f) (M h), diff_orthogonal P hne,
          Matrix.zero_mul, Matrix.mul_zero, Matrix.trace_zero]
      · simp [F, hf, inner_zero_right]
    · simp [F, he, inner_zero_left]
  have hFsum (e : ℕ) (he : e ∈ S) : (∑ h ∈ S, F h e) = diff P e * offThrough A e := by
    have he' := Finset.mem_Icc.mp he
    have eq2 : S.filter (fun h => h ≤ e) = Finset.Icc 1 e := by
      ext x
      simp only [S, Finset.mem_filter, Finset.mem_Icc]
      omega
    change (∑ h ∈ S, if h ≤ e then diff P e*M h else 0) = _
    rw [← Finset.sum_filter, eq2, offThrough, Matrix.mul_sum]
  have hsuppF (e : ℕ) (he : e ∈ S) (h : ℕ) (hh : h ∈ S) (i j : Fin (Size L k))
      (hij : splitDepth (Size L k) L i j ≠ h) : F h e i j = 0 := by
    by_cases h₁ : h ≤ e
    · exact (congrFun (congrFun (ite_eq_left h₁ (t:=diff P e*M h) (e:=0)) i) j).trans
        (mul_sibling_support (Finset.mem_Icc.mp hh).1 h₁ (Finset.mem_Icc.mp he).2
          (diff P e) A (diff_support P (Finset.mem_Icc.mp he).1 (Finset.mem_Icc.mp he).2) i j hij)
    · simp [F, h₁]
  change frobSq (∑ h ∈ S, R h) = _
  rw [sq_sum_orthogonal S R (fun h hh j hj hne =>
    cross_masks_zero _ _ hne (hsupport h hh) (hsupport j hj))]
  calc
    _ = ∑ h ∈ S, ∑ e ∈ S, frobSq (F h e) := by
      apply Finset.sum_congr rfl
      intro h hh
      rw [hsum h hh, sq_sum_orthogonal S (F h) (fun e he f hf hn => heorth h e f he hf hn)]
    _ = ∑ e ∈ S, ∑ h ∈ S, frobSq (F h e) := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro e he
      rw [← sq_sum_orthogonal S (fun h => F h e) (fun h hh j hj hne =>
        cross_masks_zero _ _ hne (hsuppF e he h hh) (hsuppF e he j hj)), hFsum e he]

end HSSApprox
