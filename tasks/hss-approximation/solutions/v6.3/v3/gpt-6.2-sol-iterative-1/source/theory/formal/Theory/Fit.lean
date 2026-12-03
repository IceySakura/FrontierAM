import Theory.Nested

open scoped BigOperators Matrix

namespace HSSApprox

section Inner

variable {m n : Type*} [Fintype m] [Fintype n]

theorem inner_sub_left (A B C : RMat m n) :
    frobInner (A-B) C = frobInner A C - frobInner B C := by
  simp [frobInner, sub_mul, Finset.sum_sub_distrib]

theorem inner_sub_right (A B C : RMat m n) :
    frobInner A (B-C) = frobInner A B - frobInner A C := by
  simp [frobInner, mul_sub, Finset.sum_sub_distrib]

theorem inner_premultiply (M : RMat m m) (A B : RMat m n) :
    frobInner (M*A) B = frobInner A (Mᵀ*B) := by
  simp only [inner_trace, Matrix.transpose_mul, Matrix.mul_assoc]

structure FrobProj (f : RMat m n → RMat m n) : Prop where
  sub : ∀ A B, f (A-B) = f A - f B
  proj : ∀ A, f (f A) = f A
  symm : ∀ A B, frobInner (f A) B = frobInner A (f B)

theorem FrobProj.orth_compl {f : RMat m n → RMat m n} (hf : FrobProj f) (A B : RMat m n) :
    frobInner (A-f A) (f B) = 0 := by
  rw [inner_sub_left, hf.symm A (f B), hf.proj, sub_self]

theorem FrobProj.contract {f : RMat m n → RMat m n} (hf : FrobProj f) (A : RMat m n) :
    frobSq (f A) ≤ frobSq A := by
  calc
    _ ≤ frobSq (A-f A) + frobSq (f A) := by linarith [sq_nonnegative (A-f A)]
    _ = frobSq A := by
      rw [← sq_add_orthogonal _ _ (hf.orth_compl A A), sub_add_cancel]

theorem FrobProj.apply_fit {f : RMat m n → RMat m n} (hf : FrobProj f) (A B : RMat m n) :
    frobSq (A-f B) = frobSq (A-f A) + frobSq (f (A-B)) := by
  have h : A-f B = (A-f A) + f (A-B) := by rw [hf.sub]; abel
  rw [h, sq_add_orthogonal _ _ (hf.orth_compl A (A-B))]

end Inner

theorem sibling_sub {n L h : ℕ} (A B : RMat (Fin n) (Fin n)) :
    siblingPart L h (A-B) = siblingPart L h A - siblingPart L h B := by
  ext i j
  by_cases he : splitDepth n L i j = h <;> simp [siblingPart, he]

theorem sibling_self_adjoint {n L h : ℕ} (A B : RMat (Fin n) (Fin n)) :
    frobInner (siblingPart L h A) B = frobInner A (siblingPart L h B) := by
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  by_cases he : splitDepth n L i j = h <;> simp [siblingPart, he]

theorem sibling_fix_of_support {n L h : ℕ} (A : RMat (Fin n) (Fin n))
    (hA : ∀ i j, splitDepth n L i j ≠ h → A i j = 0) :
    siblingPart L h A = A := by
  ext i j
  by_cases he : splitDepth n L i j = h <;> simp [siblingPart, he, hA]

set_option backward.isDefEq.respectTransparency false in
theorem sibling_mul_commute {L k h : ℕ} (M A : HMat L k)
    (hh : 1 ≤ h) (hL : h ≤ L) (hM : diagAt h M) :
    siblingPart L h (M*A) = M*siblingPart L h A := by
  apply Matrix.ext
  intro i j
  by_cases hij : splitDepth (Size L k) L i j = h
  · have hd := @split_sep (Size L k) L i j (by omega)
    rw [hij] at hd
    simp only [siblingPart, hij, ite_true, Matrix.mul_apply]
    apply Finset.sum_congr rfl
    intro r _
    by_cases hr : blockId (Size L k) h r = blockId (Size L k) h i
    · have hsep := @split_agree_in_cut L k h hh hL r i j hr hd
      rw [hsep, hij, ite_eq_left rfl]
    · rw [hM i r (Ne.symm hr), zero_mul, zero_mul]
  · have hz := mul_sibling_support hh le_rfl hL M A hM i j hij
    rw [hz]
    exact ite_eq_right hij

theorem siblingPart_rowProjection {L k h : ℕ} (P : TreeProjectors L k) (A : HMat L k)
    (hh : 1 ≤ h) (hL : h ≤ L) :
    siblingPart L h (rowProjection P A) = P.P h * siblingPart L h A := by
  classical
  ext i j
  by_cases hij : splitDepth (Size L k) L i j = h
  · have hsum : rowResidual P A i j =
        (siblingPart L h A - P.P h*siblingPart L h A) i j := by
      rw [rowResidual, Matrix.sum_apply, Finset.sum_eq_single_of_mem h (Finset.mem_Icc.mpr ⟨hh,hL⟩)]
      intro b hb hne
      simp only [Matrix.sub_apply]
      have hneq : splitDepth (Size L k) L i j ≠ b := by exact hij ▸ Ne.symm hne
      have hb' := Finset.mem_Icc.mp hb
      rw [mul_sibling_support hb'.1 le_rfl hb'.2 _ _ (P.support b hb'.1 (by omega)) i j hneq]
      simp [siblingPart, hneq]
    simp [siblingPart, hij, rowProjection, hsum]
  · rw [mul_sibling_support hh le_rfl hL _ _ (P.support h hh (by omega)) i j hij]
    simp [siblingPart, hij]

set_option backward.isDefEq.respectTransparency false in
theorem rowProjection_isFrob {L k : ℕ} (P : TreeProjectors L k) :
    FrobProj (rowProjection P) := by
  classical
  constructor
  · intro A B
    have hr : rowResidual P (A-B) = rowResidual P A - rowResidual P B := by
      unfold rowResidual
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro h _
      rw [sibling_sub, Matrix.mul_sub]
      abel
    simp only [rowProjection, hr]
    abel
  · intro A
    have hz : rowResidual P (rowProjection P A) = 0 := by
      unfold rowResidual
      apply Finset.sum_eq_zero
      intro h hh
      obtain ⟨hh1,hh2⟩ := Finset.mem_Icc.mp hh
      rw [siblingPart_rowProjection P A hh1 hh2, ← Matrix.mul_assoc,
        P.mono_mul h h le_rfl, sub_self]
    rw [show rowProjection P (rowProjection P A) = rowProjection P A -
        rowResidual P (rowProjection P A) by rfl, hz, sub_zero]
  · intro A B
    have hterm (h : ℕ) (hh : h ∈ Finset.Icc 1 L) :
        frobInner (siblingPart L h A - P.P h*siblingPart L h A) B =
        frobInner A (siblingPart L h B - P.P h*siblingPart L h B) := by
      obtain ⟨h1,hL⟩ := Finset.mem_Icc.mp hh
      rw [inner_sub_left, inner_sub_right, sibling_self_adjoint, inner_premultiply, P.symm]
      rw [sibling_self_adjoint]
      rw [sibling_mul_commute (P.P h) B h1 hL (P.support h h1 (by omega))]
    simp only [rowProjection, inner_sub_left, inner_sub_right, rowResidual, inner_left_sum, inner_right_sum]
    congr 1
    exact Finset.sum_congr rfl (fun h hh => by
      simpa only [inner_sub_left, inner_sub_right] using hterm h hh)

theorem loss_fit_bound {L k : ℕ} (P : TreeProjectors L k) (A F : HMat L k) :
    frobSq (A-rowProjection P F) ≤ frobSq (rowResidual P A) + frobSq (A-F) := by
  have hp := rowProjection_isFrob P
  rw [hp.apply_fit A F, show A-rowProjection P A = rowResidual P A by
    simp only [rowProjection, sub_sub_cancel]]
  exact add_le_add_right (hp.contract (A-F)) _

end HSSApprox
