import Theory.Core

open Finset Matrix
open scoped BigOperators

namespace HSSApprox

noncomputable section

section Diagonals

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {b : ι → ℕ} {k : ℕ} {P : Square ι}

lemma LocalProjector.entry_symm (h : LocalProjector k b P) (i j : ι) : P i j = P j i :=
  (congrFun (congrFun h.symmetric i) j).symm

lemma LocalProjector.diag_eq_sum (h : LocalProjector k b P) (i : ι) :
    P i i = ∑ j, P j i ^ 2 := by
  have he := congrFun (congrFun h.idempotent i) i
  calc
    P i i = (P * P) i i := he.symm
    _ = ∑ j, P j i ^ 2 := by
      simp only [Matrix.mul_apply, sq]
      apply Finset.sum_congr rfl
      intro j _
      rw [h.entry_symm i j]

lemma LocalProjector.diag_nonneg (h : LocalProjector k b P) (i : ι) :
    0 ≤ P i i := by
  rw [h.diag_eq_sum]
  exact Finset.sum_nonneg (fun j _ => sq_nonneg _)

lemma LocalProjector.diag_le_one (h : LocalProjector k b P) (i : ι) :
    P i i ≤ 1 := by
  have hl : P i i ^ 2 ≤ ∑ j, P j i ^ 2 :=
    Finset.single_le_sum (fun j _ => sq_nonneg (P j i)) (Finset.mem_univ i)
  rw [← h.diag_eq_sum] at hl
  by_contra! ht
  have hp : 0 < P i i := by linarith
  nlinarith [mul_pos hp (sub_pos.mpr ht)]

lemma LocalProjector.col_zero (h : LocalProjector k b P) {i : ι} (hi : P i i = 0) (j : ι) :
    P j i = 0 := by
  have z := h.diag_eq_sum i
  rw [hi] at z
  have le : P j i ^ 2 ≤ ∑ q, P q i ^ 2 :=
    Finset.single_le_sum (fun q _ => sq_nonneg (P q i)) (Finset.mem_univ j)
  rw [← z] at le
  nlinarith

lemma LocalProjector.col_fixed (h : LocalProjector k b P) {i : ι} (hi : P i i = 1) (j : ι) :
    P j i = if i = j then 1 else 0 := by
  by_cases he : i = j
  · simpa [he] using hi
  · have z := (Finset.sum_erase_add univ (fun q => P q i ^ 2) (Finset.mem_univ i)).trans
        (h.diag_eq_sum i).symm
    rw [hi] at z
    have le : P j i ^ 2 ≤ ∑ q ∈ univ.erase i, P q i ^ 2 :=
      Finset.single_le_sum (fun q _ => sq_nonneg (P q i))
        (Finset.mem_erase.mpr ⟨Ne.symm he, mem_univ _⟩)
    simp only [if_neg he]
    have hzero : P j i ^ 2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
    exact sq_eq_zero_iff.mp hzero

end Diagonals

section Lanes

variable {α γ : Type*} [DecidableEq α] [DecidableEq γ] [Fintype γ] {k : ℕ}
variable {b : γ → ℕ} {P : Square (Sites γ k)}

lemma mass_nonneg (h : LocalProjector k (b ∘ Prod.fst) P) (x : γ) : 0 ≤ mass P x :=
  Finset.sum_nonneg (fun a _ => h.diag_nonneg (x,a))

lemma mass_budget (h : LocalProjector k (b ∘ Prod.fst) P) (s : Finset γ) (block : ℕ)
    (hs : ∀ x ∈ s, b x = block) :
    ∑ x ∈ s, mass P x ≤ (k : ℝ) := by
  unfold mass
  rw [← Finset.sum_product s univ (fun i : Sites γ k => P i i)]
  apply le_trans (Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun i _ _ => h.diag_nonneg i))
    (h.budget block)
  intro i hi
  exact Finset.mem_filter.mpr ⟨mem_univ _, hs _ (Finset.mem_product.mp hi).1⟩

lemma mass_le (h : LocalProjector k (b ∘ Prod.fst) P) (x : γ) : mass P x ≤ (k : ℝ) := by
  simpa using mass_budget h {x} (b x) (by simp)

lemma mass_pair_le (h : LocalProjector k (b ∘ Prod.fst) P) {x y : γ} (hne : x ≠ y)
    (hblock : b x = b y) : mass P x + mass P y ≤ (k : ℝ) := by
  simpa [hne] using mass_budget h {x,y} (b x) (by
    intro z hz
    simp only [mem_insert, mem_singleton] at hz
    rcases hz with rfl|rfl
    · rfl
    · exact hblock.symm)

lemma col_fixed_of_mass (h : LocalProjector k (b ∘ Prod.fst) P)
    {x : γ} (hx : mass P x = (k : ℝ)) (a : Fin k) (i : Sites γ k) :
    P i (x,a) = if (x,a) = i then 1 else 0 := by
  apply h.col_fixed
  have z : ∑ l : Fin k, (1 - P (x,l) (x,l)) = 0 := by
    rw [Finset.sum_sub_distrib, ← mass, hx]
    simp
  have le : 1 - P (x,a) (x,a) ≤ ∑ l : Fin k, (1 - P (x,l) (x,l)) :=
    Finset.single_le_sum (fun l _ => sub_nonneg.mpr (h.diag_le_one (x,l))) (mem_univ a)
  linarith [h.diag_le_one (x,a)]

lemma col_zero_of_mass (h : LocalProjector k (b ∘ Prod.fst) P)
    {x : γ} (hx : mass P x = 0) (a : Fin k) (i : Sites γ k) :
    P i (x,a) = 0 := by
  apply h.col_zero
  have le : P (x,a) (x,a) ≤ mass P x :=
    Finset.single_le_sum (fun l _ => h.diag_nonneg (x,l)) (mem_univ a)
  linarith [h.diag_nonneg (x,a)]

def pick (k : ℕ) (s : Finset γ) : Square (Sites γ k) :=
  Matrix.diagonal (fun i => if i.1 ∈ s then 1 else 0)

lemma mass_pick (s : Finset γ) (x : γ) :
    mass (pick k s) x = if x ∈ s then (k : ℝ) else 0 := by
  by_cases hx : x ∈ s <;> simp [mass, pick, hx]

lemma pick_local (s : Finset α) (f : α → γ) (hf : Function.Injective f)
    (hb : ∀ e ∈ s, ∀ e' ∈ s, b (f e) = b (f e') → e = e') :
    LocalProjector k (b ∘ Prod.fst) (pick k (s.image f)) := by
  classical
  refine ⟨by simp [pick], ?_, ?_, ?_⟩
  · simp only [pick, Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    by_cases h : i.1 ∈ s.image f <;> simp [h]
  · intro i j h
    have hij : i ≠ j := fun he => h (congrArg (b ∘ Prod.fst) he)
    simp [pick, Matrix.diagonal_apply_ne _ hij]
  · intro block
    simp only [pick, diagonal_apply_eq, Function.comp_apply, Finset.sum_filter]
    rw [sum_on_used_columns s f hf _ (fun i h => by
      have hn : i.1 ∉ s.image f := fun hi => by
        obtain ⟨e, he, eq⟩ := Finset.mem_image.mp hi
        exact h e he eq
      by_cases hh : b i.1 = block <;> simp [hh, hn])]
    have heq : (∑ e ∈ s, ∑ _ : Fin k,
        if b (f e) = block then (if f e ∈ s.image f then (1 : ℝ) else 0) else 0)
        = ∑ e ∈ s.filter (fun e => b (f e) = block), (k : ℝ) := by
      rw [Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro e he
      by_cases h : b (f e) = block <;> simp [h, Finset.mem_image_of_mem f he]
    rw [heq, Finset.sum_const, nsmul_eq_mul]
    have hcard : (s.filter (fun e => b (f e) = block)).card ≤ 1 := by
      apply Finset.card_le_one.mpr
      intro e h e' h'
      obtain ⟨he, heq⟩ := Finset.mem_filter.mp h
      obtain ⟨he', heq'⟩ := Finset.mem_filter.mp h'
      exact hb e he e' he' (heq.trans heq'.symm)
    have hreal : ((s.filter (fun e => b (f e) = block)).card : ℝ) ≤ 1 := by exact_mod_cast hcard
    simpa using mul_le_mul_of_nonneg_right hreal (show (0 : ℝ) ≤ k by positivity)

/-- Each node has one retained group, except for the contest between `a` and
`lose`. The strict weight gap makes every maximizing projector agree on all
nonzero data, even if its action on the null directions is non-unique. -/
theorem best_matching (s : Finset α) (a lose : α) (f g : α → γ) (w : α → ℝ)
    (hf : Function.Injective f) (hg : Function.Injective g)
    (ha : a ∈ s) (hl : lose ∉ s) (hab : b (f a) = b (f lose))
    (hb : ∀ e ∈ s, ∀ e' ∈ s, b (f e) = b (f e') → e = e')
    (hw : ∀ e ∈ s, 0 < (w e)^2)
    (hgap : (w lose)^2 < (w a)^2) :
    Best k (b ∘ Prod.fst) (matching k (insert lose s) f g w) (pick k (s.image f)) ∧
    ∀ P : Square (Sites γ k),
      Best k (b ∘ Prod.fst) (matching k (insert lose s) f g w) P →
      (∀ e ∈ s, ∀ l : Fin k, ∀ i, P i (f e,l) = if (f e,l) = i then 1 else 0) ∧
      (∀ l : Fin k, ∀ i, P i (f lose,l) = 0) := by
  classical
  let A := matching k (insert lose s) f g w
  let P₀ := pick k (s.image f)
  have hm₀ : ∀ e, mass P₀ (f e) = if e ∈ s then (k : ℝ) else 0 := by
    intro e
    rw [mass_pick]
    simp [Finset.mem_image, hf.eq_iff]
  have hne : f a ≠ f lose := fun eq => hl ((hf eq) ▸ ha)
  let da (P : Square (Sites γ k)) := (k : ℝ) - mass P (f a)
  let db (P : Square (Sites γ k)) := (k : ℝ) - mass P (f a) - mass P (f lose)
  let tail (P : Square (Sites γ k)) :=
    ∑ e ∈ s.erase a, (w e)^2 * ((k : ℝ) - mass P (f e))
  have diff (P : Square (Sites γ k)) :
      capture A P₀ - capture A P =
        ((w a)^2 - (w lose)^2) * da P + (w lose)^2 * db P + tail P := by
    simp only [A, capture_matching _ _ _ _ hg, Finset.sum_insert hl, hm₀, if_neg hl,
      mul_zero, zero_add]
    rw [← Finset.sum_erase_add _ _ ha, ← Finset.sum_erase_add _ _ ha]
    have heq : (∑ e ∈ s.erase a, w e ^ 2 * (if e ∈ s then (k : ℝ) else 0)) =
        ∑ e ∈ s.erase a, w e ^ 2 * (k : ℝ) := by
      apply Finset.sum_congr rfl
      intro e he
      rw [if_pos (Finset.mem_of_mem_erase he)]
    rw [heq, if_pos ha]
    simp only [da, db, tail, mul_sub, Finset.sum_sub_distrib]
    ring
  have ha_nonneg (P : Square (Sites γ k)) (hP : LocalProjector k (b ∘ Prod.fst) P) :
      0 ≤ da P := sub_nonneg.mpr (mass_le hP (f a))
  have hb_nonneg (P : Square (Sites γ k)) (hP : LocalProjector k (b ∘ Prod.fst) P) :
      0 ≤ db P := by
    have hh := mass_pair_le hP hne hab
    dsimp [db]
    linarith
  have htail (P : Square (Sites γ k)) (hP : LocalProjector k (b ∘ Prod.fst) P) :
      0 ≤ tail P :=
    Finset.sum_nonneg (fun e _ => mul_nonneg (sq_nonneg _) (sub_nonneg.mpr (mass_le hP _)))
  refine ⟨⟨pick_local s f hf hb, ?_⟩, ?_⟩
  · intro P hP
    apply sub_nonneg.mp
    rw [diff]
    exact add_nonneg (add_nonneg (mul_nonneg (sub_nonneg.mpr hgap.le) (ha_nonneg P hP))
      (mul_nonneg (sq_nonneg _) (hb_nonneg P hP))) (htail P hP)
  · intro P hP
    have hh : capture A P₀ - capture A P ≤ 0 :=
      sub_nonpos.mpr (hP.2 _ (pick_local s f hf hb))
    rw [diff] at hh
    have h₁ := mul_nonneg (sub_nonneg.mpr hgap.le) (ha_nonneg P hP.1)
    have h₂ := mul_nonneg (sq_nonneg (w lose)) (hb_nonneg P hP.1)
    have h₃ := htail P hP.1
    have hanchor : mass P (f a) = k := by
      have zz : ((w a)^2 - (w lose)^2) * da P = 0 := by linarith
      have hz := (mul_eq_zero.mp zz).resolve_left (ne_of_gt (sub_pos.mpr hgap))
      simpa [da, sub_eq_zero, eq_comm] using hz
    have hlose : mass P (f lose) = 0 := by
      have h := mass_pair_le hP.1 hne hab
      linarith [mass_nonneg hP.1 (f lose)]
    refine ⟨?_, col_zero_of_mass hP.1 hlose⟩
    intro e he
    apply col_fixed_of_mass hP.1
    by_cases heq : e = a
    · simpa [heq] using hanchor
    · have hle : (w e)^2 * ((k : ℝ) - mass P (f e)) ≤ tail P :=
        Finset.single_le_sum
          (fun d _ => mul_nonneg (sq_nonneg (w d)) (sub_nonneg.mpr (mass_le hP.1 (f d))))
          (Finset.mem_erase.mpr ⟨heq, he⟩)
      have z : (w e)^2 * ((k : ℝ) - mass P (f e)) = 0 := by
        have hz := mul_nonneg (sq_nonneg (w e)) (sub_nonneg.mpr (mass_le hP.1 (f e)))
        linarith
      simpa [sub_eq_zero, eq_comm] using (mul_eq_zero.mp z).resolve_left (ne_of_gt (hw e he))

theorem mul_matching_left (s t : Finset α) (f g : α → γ) (w : α → ℝ)
    (P : Square (Sites γ k)) (ht : t ⊆ s)
    (hP : ∀ e ∈ s, ∀ a : Fin k, ∀ i,
      P i (f e,a) = if e ∈ t ∧ (f e,a) = i then 1 else 0) :
    P * matching k s f g w = matching k t f g w := by
  classical
  simp only [matching, Matrix.mul_sum]
  -- Work termwise after expressing the retained sum as a masked sum over `s`.
  have ht' : t = s.filter (fun e => e ∈ t) := by
    ext e
    constructor
    · intro he
      exact Finset.mem_filter.mpr ⟨ht he, he⟩
    · intro he
      exact (Finset.mem_filter.mp he).2
  conv_rhs => rw [ht', Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro e he
  by_cases hkeep : e ∈ t
  · simp only [ite_eq_left hkeep]
    apply Finset.sum_congr rfl
    intro a _
    ext i j
    by_cases hj : j = (g e,a)
    · subst j
      rw [Matrix.mul_single_apply_same, hP e he]
      by_cases hi : (f e,a) = i <;> simp [Matrix.single_apply, hkeep, hi]
    · rw [Matrix.mul_single_apply_of_ne _ _ _ _ _ hj]
      exact (Matrix.single_apply_of_col_ne _ _ (Ne.symm hj) _).symm
  · simp only [ite_eq_right hkeep]
    apply Finset.sum_eq_zero
    intro a _
    ext i j
    by_cases hj : j = (g e,a)
    · subst j
      simp [Matrix.mul_single_apply_same, hP e he, hkeep]
    · simp [Matrix.mul_single_apply_of_ne _ _ _ _ _ hj]

theorem mul_matching_right (s t : Finset α) (f g : α → γ) (w : α → ℝ)
    (P : Square (Sites γ k)) (hsym : Pᵀ = P) (ht : t ⊆ s)
    (hP : ∀ e ∈ s, ∀ a : Fin k, ∀ i,
      P i (g e,a) = if e ∈ t ∧ (g e,a) = i then 1 else 0) :
    matching k s f g w * P = matching k t f g w := by
  have h := congrArg Matrix.transpose (mul_matching_left s t g f w P ht hP)
  simpa only [Matrix.transpose_mul, matching_transpose, hsym] using h

end Lanes

end

end HSSApprox
