import Theory.Geometry

open Finset Matrix

namespace HSSApprox

noncomputable section

lemma path_out_uniq {m j n : ℕ} (hj : j ≤ m) (e f : Fin (2*m+1))
    (he : siteBlock j (head e) = n) (he' : siteBlock j (next e) ≠ n)
    (hf : siteBlock j (head f) = n) (hf' : siteBlock j (next f) ≠ n) :
    e = f := by
  apply Fin.ext
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact he' ((address_node_interval hj (a := e.val) (b := e.val+1) (c := f.val) (by omega) hlt
      (he.trans hf.symm)).trans he)
  · exact hf' ((address_node_interval hj (a := f.val) (b := f.val+1) (c := e.val) (by omega) hgt
      (hf.trans he.symm)).trans hf)

lemma path_in_uniq {m j n : ℕ} (hj : j ≤ m) (e f : Fin (2*m+1))
    (he : siteBlock j (next e) = n) (he' : siteBlock j (head e) ≠ n)
    (hf : siteBlock j (next f) = n) (hf' : siteBlock j (head f) ≠ n) :
    e = f := by
  apply Fin.ext
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact hf' ((address_node_interval hj (a := e.val+1) (b := f.val) (c := f.val+1) hlt (by omega)
      (he.trans hf.symm)).trans he)
  · exact he' ((address_node_interval hj (a := f.val+1) (b := e.val) (c := e.val+1) hgt (by omega)
      (hf.trans he.symm)).trans hf)

lemma rank_le_of_rows_in_site {γ ι κ : Type*} [Fintype ι] [Fintype κ]
    {k : ℕ} (x : γ) (f : ι → Sites γ k) (hf : Function.Injective f) (B : Matrix ι κ ℝ)
    (h : ∀ i : ι, (f i).1 ≠ x → ∀ j : κ, B i j = 0) : B.rank ≤ k := by
  classical
  let s := (univ : Finset ι).filter (fun i => (f i).1 = x)
  have hcard : s.card ≤ k := by
    let g : {i // i ∈ s} → Fin k := fun i => (f i.val).2
    have hi : Function.Injective g := by
      intro u v he
      apply Subtype.ext
      apply hf
      apply Prod.ext
      · exact ((Finset.mem_filter.mp u.property).2).trans ((Finset.mem_filter.mp v.property).2).symm
      · exact he
    simpa using Fintype.card_le_of_injective g hi
  refine (Matrix.rank_le_card_of_support_subset B s ?_).trans hcard
  intro i hi
  by_contra hn
  have hh : (f i).1 ≠ x := fun he => hn (mem_filter.mpr ⟨mem_univ _, he⟩)
  exact hi (funext (h i hh))

lemma cut_rank_matching {α γ : Type*} [DecidableEq α] [DecidableEq γ] [Fintype γ]
    (k : ℕ) (s : Finset α) (f g : α → γ) (w : α → ℝ) (b : γ → ℕ) (a : ℕ)
    (hh : ∀ e ∈ s, ∀ e' ∈ s,
      b (f e) = a → b (g e) ≠ a → b (f e') = a → b (g e') ≠ a → e = e') :
    ((matching k s f g w).submatrix
      (Subtype.val : InBlock (b ∘ Prod.fst : Sites γ k → ℕ) a → Sites γ k)
      (Subtype.val : OutsideBlock (b ∘ Prod.fst : Sites γ k → ℕ) a → Sites γ k)).rank ≤ k := by
  classical
  let A := (matching k s f g w).submatrix
    (Subtype.val : InBlock (b ∘ Prod.fst : Sites γ k → ℕ) a → Sites γ k)
    (Subtype.val : OutsideBlock (b ∘ Prod.fst : Sites γ k → ℕ) a → Sites γ k)
  change A.rank ≤ k
  by_cases he : ∃ e ∈ s, b (f e) = a ∧ b (g e) ≠ a
  · obtain ⟨e, he, hf, hg⟩ := he
    apply rank_le_of_rows_in_site (f e) Subtype.val Subtype.val_injective A
    intro i hi j
    apply matching_not_supported
    intro e' he' h
    have h₁ : b (f e') = a := (congrArg b h.1).trans i.property
    have h₂ : b (g e') ≠ a := (congrArg b h.2) ▸ j.property
    have eq := hh e he e' he' hf hg h₁ h₂
    exact hi (by rw [eq]; exact h.1.symm)
  · have hzero : A = 0 := by
      ext i j
      apply matching_not_supported
      intro e he' h
      exact he ⟨e, he', (congrArg b h.1).trans i.property, (congrArg b h.2) ▸ j.property⟩
    simp [hzero]

theorem competitor_hss (m k : ℕ) (t : ℝ) : HSS m k (competitor m k t) := by
  intro j hj a
  constructor
  · apply cut_rank_matching
    intro e he f hf h₁ h₂ h₃ h₄
    obtain ⟨e', _, rfl⟩ := Finset.mem_map.mp he
    obtain ⟨f', _, rfl⟩ := Finset.mem_map.mp hf
    exact congrArg Sum.inr (path_out_uniq hj e' f' h₁ h₂ h₃ h₄)
  · rw [← Matrix.rank_transpose, Matrix.transpose_submatrix]
    unfold competitor
    rw [matching_transpose]
    apply cut_rank_matching
    intro e he f hf h₁ h₂ h₃ h₄
    obtain ⟨e', _, rfl⟩ := Finset.mem_map.mp he
    obtain ⟨f', _, rfl⟩ := Finset.mem_map.mp hf
    exact congrArg Sum.inr (path_in_uniq hj e' f' h₁ h₂ h₃ h₄)

lemma path_anchor_disjoint (m : ℕ) : Disjoint ({anchor} : Finset (Edge m)) (pathEdges m) := by
  rw [Finset.disjoint_left]
  simp [anchor, pathEdges]

lemma state_sum (m k : ℕ) (t : ℝ) :
    state m k 0 t = anchorMatrix m k t + competitor m k t := by
  rw [state, live_start, matching_disjoint _ _ (path_anchor_disjoint m)]
  rfl

theorem competitor_error (m k : ℕ) (t : ℝ) :
    frobSq (state m k 0 t - competitor m k t) = (k : ℝ) := by
  rw [state_sum, add_sub_cancel_right]
  simp [anchorMatrix, frob_matching _ _ _ _ (dst_injective m), weights, anchor]

theorem anchor_error (m k : ℕ) (t : ℝ) :
    frobSq (state m k 0 t - anchorMatrix m k t) = (2 * (m : ℝ) + 1) * k * t^2 := by
  rw [state_sum, add_sub_cancel_left]
  unfold competitor pathEdges
  rw [frob_matching _ _ _ _ (dst_injective m), Finset.sum_map]
  simp [weights]
  ring

end

end HSSApprox
