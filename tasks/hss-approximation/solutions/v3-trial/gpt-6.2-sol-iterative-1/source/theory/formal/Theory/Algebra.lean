import Theory.Model

open scoped BigOperators Matrix

namespace HSSApprox

section Matrices

variable {m n l : Type*} [Fintype m] [Fintype n] [Fintype l]

theorem sq_nonnegative (A : RMat m n) : 0 ≤ frobSq A := by
  exact Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))

theorem sq_transpose (A : RMat m n) : frobSq Aᵀ = frobSq A := by
  exact Finset.sum_comm

theorem inner_trace (A B : RMat m n) : frobInner A B = (Aᵀ * B).trace := by
  simp only [frobInner, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

theorem inner_comm (A B : RMat m n) : frobInner A B = frobInner B A := by
  simp [frobInner, mul_comm]

theorem inner_add_left (A B C : RMat m n) :
    frobInner (A+B) C = frobInner A C + frobInner B C := by
  simp [frobInner, add_mul, Finset.sum_add_distrib]

theorem inner_add_right (A B C : RMat m n) :
    frobInner A (B+C) = frobInner A B + frobInner A C := by
  simp [frobInner, mul_add, Finset.sum_add_distrib]

theorem inner_zero_left (A : RMat m n) : frobInner 0 A = 0 := by
  simp [frobInner]

theorem inner_zero_right (A : RMat m n) : frobInner A 0 = 0 := by
  simp [frobInner]

theorem sq_eq_inner (A : RMat m n) : frobSq A = frobInner A A := by
  simp only [frobSq, frobInner, pow_two]

theorem sq_add (A B : RMat m n) :
    frobSq (A+B) = frobSq A + frobSq B + 2*frobInner A B := by
  rw [sq_eq_inner (A+B), inner_add_left, inner_add_right, inner_add_right,
    ← sq_eq_inner, ← sq_eq_inner, inner_comm B A]
  ring

theorem sq_add_orthogonal (A B : RMat m n) (h : frobInner A B = 0) :
    frobSq (A+B) = frobSq A + frobSq B := by
  rw [sq_add, h, mul_zero, add_zero]

theorem sq_pythagoras (A B : RMat m n) (h : Aᵀ * B = 0) :
    frobSq (A+B) = frobSq A + frobSq B := by
  apply sq_add_orthogonal
  rw [inner_trace, h, Matrix.trace_zero]

theorem inner_left_sum {ι : Type*} (s : Finset ι) (f : ι → RMat m n) (A : RMat m n) :
    frobInner (∑ i ∈ s, f i) A = ∑ i ∈ s, frobInner (f i) A := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [inner_zero_left]
  | insert i s hi ih => simp [hi, inner_add_left, ih]

theorem inner_right_sum {ι : Type*} (s : Finset ι) (A : RMat m n) (f : ι → RMat m n) :
    frobInner A (∑ i ∈ s, f i) = ∑ i ∈ s, frobInner A (f i) := by
  have h := inner_left_sum s f A
  simpa only [inner_comm] using h

theorem sq_sum_orthogonal {ι : Type*} (s : Finset ι) (F : ι → RMat m n)
    (h : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → frobInner (F i) (F j) = 0) :
    frobSq (∑ i ∈ s, F i) = ∑ i ∈ s, frobSq (F i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [frobSq]
  | insert a s ha ih =>
    have h1 : frobInner (F a) (∑ i ∈ s, F i) = 0 := by
      rw [inner_right_sum]
      apply Finset.sum_eq_zero
      intro i hi
      exact h a (Finset.mem_insert_self a s) i (Finset.mem_insert_of_mem hi)
        (fun e => ha (e ▸ hi))
    rw [Finset.sum_insert ha, Finset.sum_insert ha, sq_add_orthogonal _ _ h1]
    congr 1
    exact ih (fun i hi j hj => h i (Finset.mem_insert_of_mem hi) j (Finset.mem_insert_of_mem hj))

theorem left_proj_pythagoras (P : RMat m m) (hP : IsOrthProj P) (A : RMat m n) :
    frobSq A = frobSq (P*A) + frobSq (A-P*A) := by
  have ho : (P*A)ᵀ * (A-P*A) = 0 := by
    rw [Matrix.transpose_mul, hP.1, Matrix.mul_assoc, Matrix.mul_sub,
      ← Matrix.mul_assoc P P A, hP.2, sub_self, Matrix.mul_zero]
  have hf := sq_pythagoras (P*A) (A-P*A) ho
  simpa only [add_comm (P*A), sub_add_cancel] using hf

theorem left_proj_contract (P : RMat m m) (hP : IsOrthProj P) (A : RMat m n) :
    frobSq (P*A) ≤ frobSq A := by
  have h := left_proj_pythagoras P hP A
  linarith [sq_nonnegative (A-P*A)]

end Matrices

theorem coded_cancel {n b p w t : Type*} [Fintype n] [Fintype p] [Fintype w]
    [DecidableEq b] (block : n → b) (i₀ : b) (G : RMat n p)
    (C : b → RMat p w) (Z : RMat w t) (A : RMat n n)
    (hZ : C i₀ * Z = 0) :
    (A * codedInput block G C) * Z = (A * outsideInput block i₀ (codedInput block G C)) * Z := by
  have hid : codedInput block G C * Z = outsideInput block i₀ (codedInput block G C) * Z := by
    ext i j
    by_cases hi : block i = i₀
    · have hentry : (codedInput block G C * Z) i j = (G * (C i₀ * Z)) i j := by
        rw [← Matrix.mul_assoc]
        simp only [Matrix.mul_apply, codedInput, hi]
      rw [hentry, hZ, Matrix.mul_zero]
      simp [Matrix.mul_apply, outsideInput, hi]
    · simp [Matrix.mul_apply, outsideInput, hi]
  simp only [Matrix.mul_assoc, hid]

theorem zero_in_class (L k : ℕ) : IsHSS L k (0 : RMat (Fin (Size L k)) (Fin (Size L k))) := by
  intro ell b _ _ _
  simp [cutRow, cutCol]

section Tree

theorem size_div {L k h : ℕ} (hh : h ≤ L+1) :
    Size L k / 2^h = 2^(L+1-h)*k := by
  unfold Size
  have e : h + (L+1-h) = L+1 := by omega
  conv_lhs => rw [← e, pow_add, mul_assoc]
  exact Nat.mul_div_cancel_left _ (by positivity)

theorem refine_cut {L k h ell : ℕ} (hhe : h ≤ ell) (heL : ell ≤ L+1)
    (i j : Fin (Size L k)) (heq : blockId (Size L k) ell i = blockId (Size L k) ell j) :
    blockId (Size L k) h i = blockId (Size L k) h j := by
  unfold blockId at *
  have ee : L+1-h = (L+1-ell)+(ell-h) := by omega
  have hh : h ≤ L+1 := by omega
  have he : ell ≤ L+1 := by omega
  rw [size_div hh, ee, pow_add, mul_right_comm, ← size_div he, ← Nat.div_div_eq_div_mul,
    ← Nat.div_div_eq_div_mul, heq]

theorem split_positive {n L : ℕ} (i j : Fin n) : 1 ≤ splitDepth n L i j := by
  unfold splitDepth
  omega

theorem split_le_of_sep {n L h : ℕ} (i j : Fin n) (hh : 1 ≤ h) (hL : h ≤ L)
    (hneq : blockId n h i ≠ blockId n h j) : splitDepth n L i j ≤ h := by
  have hs : h-1 ∈ splitSet n L i j := by
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_range.mpr (by omega), Or.inl ?_⟩
    rwa [show h-1+1 = h by omega]
  have hm := Finset.min'_le _ _ hs
  unfold splitDepth
  omega

theorem split_sep {n L : ℕ} (i j : Fin n) (hm : splitDepth n L i j ≤ L) :
    blockId n (splitDepth n L i j) i ≠ blockId n (splitDepth n L i j) j := by
  unfold splitDepth at hm ⊢
  let s := splitSet n L i j
  have hne : s.Nonempty := by
    refine ⟨L, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (Nat.lt_succ_self _), ?_⟩⟩
    exact Or.inr rfl
  have hh : s.min' hne ∈ s := Finset.min'_mem _ _
  rcases (Finset.mem_filter.mp hh).2 with h|h
  · exact h
  · change s.min' hne + 1 ≤ L at hm
    omega

theorem split_symm {n L : ℕ} (i j : Fin n) : splitDepth n L i j = splitDepth n L j i := by
  have h : splitSet n L i j = splitSet n L j i := by
    ext x
    simp only [splitSet, Finset.mem_filter]
    rw [ne_comm]
  unfold splitDepth
  simp only [h]

theorem split_agree_in_cut {L k ell : ℕ} (he : 1 ≤ ell) (heL : ell ≤ L)
    (i i₀ j : Fin (Size L k))
    (heq : blockId (Size L k) ell i = blockId (Size L k) ell i₀)
    (hneq : blockId (Size L k) ell i₀ ≠ blockId (Size L k) ell j) :
    splitDepth (Size L k) L i j = splitDepth (Size L k) L i₀ j := by
  have hn : blockId (Size L k) ell i ≠ blockId (Size L k) ell j := heq ▸ hneq
  have h1 := split_le_of_sep i j he heL hn
  have h2 := split_le_of_sep i₀ j he heL hneq
  have he1 := refine_cut h1 (Nat.le_succ_of_le heL) i i₀ heq
  have he2 := refine_cut h2 (Nat.le_succ_of_le heL) i i₀ heq
  apply le_antisymm
  · apply split_le_of_sep i j (split_positive i₀ j) (h2.trans heL)
    rw [he2]
    exact split_sep i₀ j (h2.trans heL)
  · apply split_le_of_sep i₀ j (split_positive i j) (h1.trans heL)
    rw [← he1]
    exact split_sep i j (h1.trans heL)

set_option backward.isDefEq.respectTransparency false in
theorem assemble_rank_row {L k ell b : ℕ} (he : 1 ≤ ell) (heL : ell ≤ L)
    (U V : NestedLifts (Size L k) L k)
    (C : ℕ → ℕ → RMat (Fin k) (Fin k)) (D : RMat (Fin (Size L k)) (Fin (Size L k))) :
    (cutRow (assemble U V C D) ell b).rank ≤ k := by
  classical
  let n := Size L k
  let T : RMat (Inside n ell b) (Fin k) := (U.lift ell b).submatrix Subtype.val id
  suffices ∃ R : RMat (Fin k) (Outside n ell b), cutRow (assemble U V C D) ell b = T * R by
    obtain ⟨R, hr⟩ := this
    rw [hr]
    exact (Matrix.rank_mul_le_left T R).trans (by simpa using Matrix.rank_le_card_width T)
  by_cases hn : Nonempty (Inside n ell b)
  · obtain ⟨base⟩ := hn
    let h (j : Outside n ell b) := splitDepth n L base j
    let R : RMat (Fin k) (Outside n ell b) := fun a j =>
      (U.link (h j) ell b *
        (C (h j) (blockId n (h j) base) * (V.lift (h j) (blockId n (h j) j))ᵀ)) a j
    refine ⟨R, ?_⟩
    apply Matrix.ext
    intro i j
    have hi : blockId n ell i = b := i.property
    have hj : blockId n ell j ≠ b := j.property
    have hb : blockId n ell base = b := base.property
    have hd : blockId n ell base ≠ blockId n ell j := by rw [hb]; exact Ne.symm hj
    have hh : h j ≤ ell := @split_le_of_sep n L ell base.val j.val he heL hd
    have hh₀ : 1 ≤ h j := @split_positive n L base.val j.val
    have hag : splitDepth n L i j = h j :=
      @split_agree_in_cut L k ell he heL i.val base.val j.val (hi.trans hb.symm) hd
    have hid : blockId n (h j) i = blockId n (h j) base :=
      @refine_cut L k (h j) ell hh (Nat.le_succ_of_le heL) i.val base.val (hi.trans hb.symm)
    change (assemble U V C D) i.val j.val = (T*R) i j
    unfold assemble
    rw [show splitDepth (Size L k) L i.val j.val = h j from hag, ite_eq_left (hh.trans heL)]
    let F := C (h j) (blockId n (h j) base) * (V.lift (h j) (blockId n (h j) j))ᵀ
    rw [hid, Matrix.mul_assoc]
    change (U.lift (h j) (blockId n (h j) base) * F) i j = (T*R) i j
    calc
      _ = ((U.lift ell b * U.link (h j) ell b) * F) i j := by
        simp only [Matrix.mul_apply]
        apply Finset.sum_congr rfl
        intro a _
        have hrow := U.restrict_link (h j) ell b i hh₀ hh heL hi a
        rw [hid, Matrix.mul_apply] at hrow
        rw [hrow]
      _ = (T*R) i j := by
        rw [Matrix.mul_assoc]
        rfl
  · refine ⟨0, ?_⟩
    apply Matrix.ext
    intro i j
    exact False.elim (hn ⟨i⟩)

set_option backward.isDefEq.respectTransparency false in
theorem assemble_rank_col {L k ell b : ℕ} (he : 1 ≤ ell) (heL : ell ≤ L)
    (U V : NestedLifts (Size L k) L k)
    (C : ℕ → ℕ → RMat (Fin k) (Fin k)) (D : RMat (Fin (Size L k)) (Fin (Size L k))) :
    (cutCol (assemble U V C D) ell b).rank ≤ k := by
  classical
  let n := Size L k
  let T : RMat (Fin k) (Inside n ell b) := ((V.lift ell b).submatrix Subtype.val id)ᵀ
  suffices ∃ R : RMat (Outside n ell b) (Fin k), cutCol (assemble U V C D) ell b = R * T by
    obtain ⟨R, hr⟩ := this
    rw [hr]
    exact (Matrix.rank_mul_le_right R T).trans (by simpa using Matrix.rank_le_card_height T)
  by_cases hn : Nonempty (Inside n ell b)
  · obtain ⟨base⟩ := hn
    let h (i : Outside n ell b) := splitDepth n L i base
    let R : RMat (Outside n ell b) (Fin k) := fun i a =>
      (U.lift (h i) (blockId n (h i) i) * C (h i) (blockId n (h i) i) *
        (V.link (h i) ell b)ᵀ) i a
    refine ⟨R, ?_⟩
    apply Matrix.ext
    intro i j
    have hj : blockId n ell j = b := j.property
    have hi : blockId n ell i ≠ b := i.property
    have hb : blockId n ell base = b := base.property
    have hd : blockId n ell i ≠ blockId n ell base := by rwa [hb]
    have hh : h i ≤ ell := @split_le_of_sep n L ell i.val base.val he heL hd
    have hh₀ : 1 ≤ h i := @split_positive n L i.val base.val
    have hag : splitDepth n L i j = h i := by
      rw [@split_symm n L i.val j.val,
        @split_agree_in_cut L k ell he heL j.val base.val i.val (hj.trans hb.symm) (Ne.symm hd),
        @split_symm n L base.val i.val]
    change (assemble U V C D) i.val j.val = (R*T) i j
    unfold assemble
    rw [show splitDepth (Size L k) L i.val j.val = h i from hag, ite_eq_left (hh.trans heL)]
    let F := U.lift (h i) (blockId n (h i) i) * C (h i) (blockId n (h i) i)
    change (F * (V.lift (h i) (blockId n (h i) j))ᵀ) i j = (R*T) i j
    calc
      _ = (F * (V.lift ell b * V.link (h i) ell b)ᵀ) i j := by
        simp only [Matrix.mul_apply, Matrix.transpose_apply]
        apply Finset.sum_congr rfl
        intro a _
        have hrow := V.restrict_link (h i) ell b j hh₀ hh heL hj a
        rw [Matrix.mul_apply] at hrow
        rw [hrow]
      _ = (R*T) i j := by
        rw [Matrix.transpose_mul, ← Matrix.mul_assoc]
        rfl
  · refine ⟨0, ?_⟩
    apply Matrix.ext
    intro i j
    exact False.elim (hn ⟨j⟩)

theorem assembled_in_class {L k : ℕ} (U V : NestedLifts (Size L k) L k)
    (C : ℕ → ℕ → RMat (Fin k) (Fin k)) (D : RMat (Fin (Size L k)) (Fin (Size L k))) :
    IsHSS L k (assemble U V C D) := by
  intro ell b he heL _
  exact ⟨assemble_rank_row he heL U V C D, assemble_rank_col he heL U V C D⟩

end Tree

end HSSApprox
