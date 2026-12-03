import Theory.Model
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

namespace GalerkinAMG

open Finset Matrix
open scoped Matrix

noncomputable section

private theorem weights_symm {n : ℕ} {A : Mat n n} (h : A.IsSymm) (i j : Fin n) :
    weight A i j = weight A j i := by
  by_cases hij : i = j
  · subst j
    rfl
  · have hh : A i j = A j i := (congrFun (congrFun h j) i)
    simp [weight, hij, Ne.symm hij, hh]

private theorem pair_energy {n : ℕ} {A : Mat n n} (h : A.IsSymm) (x : Fin n → ℝ) :
    x ⬝ᵥ A.mulVec x =
      (∑ i, surplus A i * (x i)^2) +
        (∑ i, ∑ j, weight A i j * (x i - x j)^2) / 2 := by
  let d := ∑ i, A i i * (x i)^2
  let r := ∑ i, ∑ j, weight A i j * (x i)^2
  let c := ∑ i, ∑ j, weight A i j * x i * x j
  have hAp : ∀ i j, A i j = (if i = j then A i i else 0) - weight A i j := by
    intro i j
    by_cases hij : i = j <;> simp [weight, hij]
  have hq : x ⬝ᵥ A.mulVec x = d - c := by
    unfold dotProduct
    simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
    unfold d c
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    have hterm (j : Fin n) :
        x i * (A i j * x j) =
          x i * ((if i = j then A i i else 0) * x j) - weight A i j * x i * x j := by
      rw [hAp i j]
      ring
    simp_rw [hterm, Finset.sum_sub_distrib]
    congr 1
    · rw [Finset.sum_eq_single i]
      · simp
        ring
      · intro j _ hj
        simp [Ne.symm hj]
      · simp
  have hs : (∑ i, surplus A i * (x i)^2) = d - r := by
    simp only [surplus, sub_mul, Finset.sum_mul, Finset.sum_sub_distrib, d, r]
  have hr' : (∑ i, ∑ j, weight A i j * (x j)^2) = r := by
    unfold r
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [weights_symm h j i]
  have he : (∑ i, ∑ j, weight A i j * (x i - x j)^2) = r - 2*c + r := by
    have heq : ∀ i j, weight A i j * (x i - x j)^2 =
        weight A i j * (x i)^2 - 2 * (weight A i j * x i * x j) +
          weight A i j * (x j)^2 := by
      intro a b
      ring
    simp_rw [heq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hr']
  rw [hq, hs, he]
  ring

theorem swcddm_posDef {n : ℕ} {A : Mat n n} (h : IsSWCDDM A) :
    A.PosDef := by
  rcases h with ⟨sym, off, hs, reach⟩
  apply Matrix.PosDef.of_dotProduct_mulVec_pos
  · exact Matrix.isHermitian_iff_isSymm.mpr sym
  intro x hx
  change 0 < x ⬝ᵥ A.mulVec x
  rw [pair_energy sym x]
  have hw : ∀ i j, 0 ≤ weight A i j := by
    intro i j
    by_cases h : i = j
    · simp [weight, h]
    · simpa [weight, h] using off i j h
  have h₁ : ∀ i, 0 ≤ surplus A i * (x i)^2 :=
    fun i => mul_nonneg (hs i) (sq_nonneg _)
  have h₂ : ∀ i j, 0 ≤ weight A i j * (x i - x j)^2 :=
    fun i j => mul_nonneg (hw i j) (sq_nonneg _)
  have s₁ : 0 ≤ ∑ i, surplus A i * (x i)^2 := Finset.sum_nonneg (fun i _ => h₁ i)
  have s₂ : 0 ≤ ∑ i, ∑ j, weight A i j * (x i - x j)^2 :=
    Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => h₂ i j))
  by_contra! hc
  have z₁ : (∑ i, surplus A i * (x i)^2) = 0 := by linarith
  have z₂ : (∑ i, ∑ j, weight A i j * (x i - x j)^2) = 0 := by linarith
  have heq : ∀ i j, edge A i j → x i = x j := by
    intro i j hij
    have e₁ := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
      Finset.sum_nonneg (fun j _ => h₂ i j))).mp z₂ i (Finset.mem_univ i)
    have e₂ := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => h₂ i j)).mp e₁ j (Finset.mem_univ j)
    have hn : weight A i j ≠ 0 := by simpa [weight, hij.1] using hij.2
    have hsq := (mul_eq_zero.mp e₂).resolve_left hn
    exact sub_eq_zero.mp (by nlinarith)
  apply hx
  funext i
  rcases reach i with ⟨j, path, hj⟩
  have equal : x i = x j := by
    clear hj
    induction path with
    | refl => rfl
    | tail _ hstep ih => exact ih.trans (heq _ _ hstep)
  have e := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => h₁ i)).mp z₁ j (Finset.mem_univ j)
  have hsq := (mul_eq_zero.mp e).resolve_left (ne_of_gt hj)
  change x i = 0
  rw [equal]
  nlinarith

private theorem harmonic_keep {n k : ℕ} (A : Mat n n) (keep : Fin k ↪ Fin n)
    (i j : Fin k) :
    harmonic A keep (keep i) j = if i = j then 1 else 0 := by
  classical
  by_cases hij : i = j
  · simp [harmonic, hij]
  · have hh : keep i ≠ keep j := fun h => hij (keep.injective h)
    simp [harmonic, hij, hh]

theorem galerkin_harmonic_posDef {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) :
    (galerkin A (harmonic A keep)).PosDef := by
  have hv (x : Fin k → ℝ) (i : Fin k) : (harmonic A keep).mulVec x (keep i) = x i := by
    simp [Matrix.mulVec, dotProduct, harmonic_keep]
  have hj : Function.Injective (harmonic A keep).mulVec := by
    intro x y hy
    funext i
    rw [← hv x i, ← hv y i, hy]
  simpa only [galerkin, Matrix.conjTranspose_eq_transpose_of_trivial] using
    h.conjTranspose_mul_mul_same hj

theorem forwardGS_legal {n : ℕ} {A : Mat n n} (h : A.PosDef)
    (rank : Fin n ≃ Fin n) :
    LegalSmoother A (forwardGS A rank) := by
  refine ⟨⟨rank, rfl⟩, ?_⟩
  have hdiag : forwardGS A rank + (forwardGS A rank)ᵀ - A =
      Matrix.diagonal (fun i => A i i) := by
    ext i j
    have hh : A i j = A j i := by simpa using (Matrix.IsHermitian.apply h.isHermitian j i)
    by_cases hij : i = j
    · subst j
      simp [forwardGS]
    · rcases lt_or_gt_of_ne (fun h => hij (rank.injective h)) with h₁ | h₂
      · simp [forwardGS, hij, not_le_of_gt h₁, le_of_lt h₁, hh]
      · simp [forwardGS, hij, not_le_of_gt h₂, le_of_lt h₂]
  rw [hdiag, Matrix.posDef_diagonal_iff]
  exact fun i => h.diag_pos

private theorem forwardGS_unit {n : ℕ} {A : Mat n n} (h : A.PosDef)
    (rank : Fin n ≃ Fin n) :
    IsUnit (forwardGS A rank).det := by
  let G := forwardGS A rank
  let G' := Matrix.reindex rank rank G
  have htri : G'.IsLowerTriangular := by
    intro i j hij
    change i < j at hij
    simp [G', G, forwardGS, not_le_of_gt hij]
  change IsUnit G.det
  rw [← Matrix.det_reindex_self rank G, Matrix.det_of_isLowerTriangular _ htri]
  apply isUnit_iff_ne_zero.mpr
  apply Finset.prod_ne_zero_iff.mpr
  intro i _
  have hh : 0 < A (rank.symm i) (rank.symm i) := h.diag_pos
  simpa [G', G, forwardGS] using ne_of_gt hh

private theorem apply_on_fine {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (rank : Fin n ≃ Fin n)
    (hf : fineIndependent A keep) (ho : coarseFirst keep rank) :
    ∀ i, i ∉ Set.range keep → ∀ j,
      (A * (1 - (forwardGS A rank)⁻¹ * A)) i j = 0 := by
  let G := forwardGS A rank
  let S : Mat n n := 1 - G⁻¹ * A
  have hprod : G * S = G - A := by
    simp [S, mul_sub, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ (forwardGS_unit h rank), G]
  have hsame (i) (hi : i ∉ Set.range keep) : ∀ j, G i j = A i j := by
    intro j
    by_cases hij : i = j
    · subst j
      simp [G, forwardGS]
    · by_cases hj : j ∈ Set.range keep
      · rcases hj with ⟨l, rfl⟩
        simp [G, forwardGS, le_of_lt (ho i hi l)]
      · simp [G, forwardGS, hf i j hi hj hij]
  intro i hi j
  change (A * S) i j = 0
  calc
    (A * S) i j = (G * S) i j := by simp [Matrix.mul_apply, hsame i hi]
    _ = (G - A) i j := by rw [hprod]
    _ = 0 := by simp [hsame i hi]

theorem harmonic_range_after_GS {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (rank : Fin n ≃ Fin n)
    (hf : fineIndependent A keep) (ho : coarseFirst keep rank) :
    let S : Mat n n := 1 - (forwardGS A rank)⁻¹ * A
    S = harmonic A keep * S.submatrix keep id := by
  classical
  intro S
  ext i j
  by_cases hi : i ∈ Set.range keep
  · rcases hi with ⟨l, rfl⟩
    simp [Matrix.mul_apply, harmonic_keep]
  · let K : Finset (Fin n) := Finset.univ.map keep
    have hni : i ∉ K := by
      intro hm
      obtain ⟨j, _, rfl⟩ := Finset.mem_map.mp hm
      exact hi ⟨j, rfl⟩
    have hs : A i i * S i j + (∑ l, A i (keep l) * S (keep l) j) = 0 := by
      calc
        _ = ∑ l ∈ insert i K, A i l * S l j := by
          rw [Finset.sum_insert hni, Finset.sum_map]
        _ = (A * S) i j := by
          rw [Matrix.mul_apply]
          apply Finset.sum_subset (Finset.subset_univ _)
          intro l _ hl
          have hn : l ≠ i := fun h => hl (h ▸ Finset.mem_insert_self i K)
          have hr : l ∉ Set.range keep := by
            rintro ⟨m, rfl⟩
            exact hl (Finset.mem_insert_of_mem (Finset.mem_map.mpr ⟨m, Finset.mem_univ _, rfl⟩))
          simp [hf i l hi hr hn.symm]
        _ = 0 := apply_on_fine h keep rank hf ho i hi j
    have hnot (l : Fin k) : i ≠ keep l := fun eq => hi ⟨l, eq.symm⟩
    rw [Matrix.mul_apply]
    simp only [harmonic, Matrix.of_apply, Matrix.submatrix_apply, id_eq, hnot, hi, ite_false]
    have hp (l : Fin k) : -A i (keep l) / A i i * S (keep l) j =
        -(A i (keep l) * S (keep l) j) / A i i := by ring
    simp_rw [hp, ← Finset.sum_div, Finset.sum_neg_distrib]
    apply (eq_div_iff (ne_of_gt (h.diag_pos (i := i)))).mpr
    linarith

private theorem harmonic_induction {n : ℕ} {A : Mat n n} (hA : A.PosDef)
    (h : Hierarchy n) (hs : HarmonicSchedule A h) :
    LegalHierarchy A h ∧ cycleError A h = 0 ∧ coarsest h = 1 := by
  induction h with
  | terminal n =>
    exact ⟨⟨hA, trivial⟩, rfl, hs⟩
  | level kp kd P rank gamma next ih =>
    obtain ⟨hg, ⟨keep, hP, hf, ho⟩, hnext⟩ := hs
    subst gamma
    subst P
    rename_i k
    let P := harmonic A keep
    let Ac := galerkin A P
    have hAc : Ac.PosDef := galerkin_harmonic_posDef hA keep
    rcases ih hAc hnext with ⟨hleg, herr, hone⟩
    refine ⟨⟨hA, Nat.zero_lt_one, forwardGS_legal hA rank, hleg⟩, ?_, hone⟩
    let S : Mat _ _ := 1 - (forwardGS A rank)⁻¹ * A
    let post : Mat _ _ := 1 - ((forwardGS A rank)ᵀ)⁻¹ * A
    have hS : S = P * S.submatrix keep id := harmonic_range_after_GS hA keep rank hf ho
    have hproj : (P * Ac⁻¹ * Pᵀ * A) * P = P := by
      have hh : Pᵀ * (A * P) = Ac := by simp [Ac, galerkin, Matrix.mul_assoc]
      simp only [Matrix.mul_assoc]
      rw [hh, Matrix.nonsing_inv_mul _ (Ac.isUnit_iff_isUnit_det.mp hAc.isUnit), Matrix.mul_one]
    have hz : (1 - P * Ac⁻¹ * Pᵀ * A) * S = 0 := by
      have hk : (1 - P * Ac⁻¹ * Pᵀ * A) * P = 0 := by
        rw [Matrix.sub_mul, Matrix.one_mul, hproj, sub_self]
      rw [hS, ← Matrix.mul_assoc, hk, Matrix.zero_mul]
    change post * (1 - P * (1 - cycleError Ac next ^ 1) * Ac⁻¹ * Pᵀ * A) * S = 0
    rw [pow_one, herr, sub_zero, Matrix.mul_one, Matrix.mul_assoc, hz, Matrix.mul_zero]

theorem harmonic_schedule_exact {n : ℕ} {A : Mat n n} (hA : IsSWCDDM A)
    (h : Hierarchy n) (hs : HarmonicSchedule A h) :
    LegalHierarchy A h ∧ coarsest h = 1 ∧ cycle A h = A⁻¹ ∧
      (cycle A h).PosDef ∧ SpectralEquiv A (cycle A h) 1 1 := by
  have hp := swcddm_posDef hA
  rcases harmonic_induction hp h hs with ⟨hh, herr, hsmall⟩
  have hz : cycle A h = A⁻¹ := by simp [cycle, herr]
  refine ⟨hh, hsmall, hz, hz ▸ hp.inv, ?_⟩
  rw [hz]
  intro x
  have hv : A⁻¹.mulVec (A.mulVec x) = x := by
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ (A.isUnit_iff_isUnit_det.mp hp.isUnit),
      Matrix.one_mulVec]
  simp only [hv, one_mul]
  rw [dotProduct_comm (A.mulVec x) x]
  exact ⟨le_rfl, le_rfl⟩

private theorem A_mul_harmonic_entry {n k : ℕ} (A : Mat n n) (keep : Fin k ↪ Fin n)
    (i : Fin n) (j : Fin k) :
    (A * harmonic A keep) i j =
      A i (keep j) -
        ∑ l, if l ∈ Set.range keep then 0 else A i l * A l (keep j) / A l l := by
  classical
  have hp (l : Fin n) :
      A i l * harmonic A keep l j =
        (if l = keep j then A i (keep j) else 0) -
          (if l ∈ Set.range keep then 0 else A i l * A l (keep j) / A l l) := by
    by_cases he : l = keep j
    · have hmem : l ∈ Set.range keep := ⟨j, he.symm⟩
      subst l
      simp [harmonic, hmem]
    · by_cases hmem : l ∈ Set.range keep
      · simp only [harmonic, Matrix.of_apply, he, hmem, ite_false, ite_true, mul_zero, sub_zero]
      · simp only [harmonic, of_apply, he, hmem, ↓reduceIte, zero_sub]
        ring
  simp_rw [Matrix.mul_apply, hp, Finset.sum_sub_distrib]
  rw [Finset.sum_eq_single (keep j)]
  · simp
  · intro i _ hi
    simp [hi]
  · simp

private theorem A_mul_harmonic_on_fine {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep)
    (i : Fin n) (hi : i ∉ Set.range keep) (j : Fin k) :
    (A * harmonic A keep) i j = 0 := by
  classical
  rw [A_mul_harmonic_entry]
  rw [Finset.sum_eq_single i]
  · simp only [hi, ↓reduceIte]
    rw [mul_comm, mul_div_assoc, div_self (ne_of_gt (h.diag_pos (i := i))), mul_one, sub_self]
  · intro l _ hl
    by_cases hr : l ∈ Set.range keep
    · exact ite_eq_left hr
    · simp only [hr, ite_false, hf i l hi hr (Ne.symm hl), zero_mul, zero_div]
  · simp

theorem harmonic_galerkin_entry {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) (i j : Fin k) :
    (galerkin A (harmonic A keep)) i j =
      A (keep i) (keep j) -
        ∑ l, if l ∈ Set.range keep then 0 else A (keep i) l * A l (keep j) / A l l := by
  classical
  rw [galerkin, Matrix.mul_assoc, Matrix.mul_apply, Finset.sum_eq_single (keep i)]
  · simpa [harmonic_keep] using A_mul_harmonic_entry A keep (keep i) j
  · intro l _ hl
    rw [Matrix.transpose_apply]
    by_cases hr : l ∈ Set.range keep
    · obtain ⟨p, rfl⟩ := hr
      have hpi : p ≠ i := fun e => hl (congrArg keep e)
      simp [harmonic_keep, hpi]
    · simp [A_mul_harmonic_on_fine h keep hf l hr]
  · simp

theorem harmonic_no_extra_fill {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) (i j : Fin k)
    (h0 : A (keep i) (keep j) = 0)
    (hpath : ∀ l, l ∉ Set.range keep → A (keep i) l = 0 ∨ A l (keep j) = 0) :
    (galerkin A (harmonic A keep)) i j = 0 := by
  classical
  rw [harmonic_galerkin_entry h keep hf, h0, zero_sub]
  apply neg_eq_zero.mpr
  apply Finset.sum_eq_zero
  intro l _
  by_cases hl : l ∈ Set.range keep
  · simp [hl]
  · rcases hpath l hl with h₁ | h₂
    · simp only [hl, ite_false, h₁, zero_mul, zero_div]
    · simp only [hl, ite_false, h₂, mul_zero, zero_div]

private theorem surplus_eq_row_sum {n : ℕ} (A : Mat n n) (i : Fin n) :
    surplus A i = ∑ j, A i j := by
  have ht (j : Fin n) : weight A i j + A i j = if j = i then A i i else 0 := by
    by_cases h : j = i
    · subst j
      simp [weight]
    · simp [weight, h, Ne.symm h]
  have h : (∑ j, (weight A i j + A i j)) = ∑ j, if j = i then A i i else 0 := by
    apply Finset.sum_congr rfl
    exact fun j _ => ht j
  simp [Finset.sum_add_distrib] at h
  unfold surplus
  linarith

private theorem swcddm_of_posDef_sddm {n : ℕ} {A : Mat n n} (hA : A.PosDef)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hs : ∀ i, 0 ≤ surplus A i) :
    IsSWCDDM A := by
  classical
  refine ⟨hA.isHermitian.isSymm, hoff, hs, ?_⟩
  intro i
  by_contra! hfail
  let reach := fun j => Relation.ReflTransGen (edge A) i j
  let x : Fin n → ℝ := fun j => if reach j then 1 else 0
  have hx : x ≠ 0 := by
    intro h
    have hhere : reach i := Relation.ReflTransGen.refl
    have bad := congrFun h i
    simp [x, hhere] at bad
  have hmul : A.mulVec x = 0 := by
    funext j
    change (∑ k, A j k * x k) = 0
    by_cases hj : reach j
    · calc
        (∑ k, A j k * x k) = ∑ k, A j k := by
          apply Finset.sum_congr rfl
          intro k _
          by_cases ha : A j k = 0
          · simp [ha]
          · have hk : reach k := by
              by_cases he : j = k
              · simpa [← he] using hj
              · exact hj.tail ⟨he,ha⟩
            simp only [x, hk, ite_true, mul_one]
        _ = surplus A j := (surplus_eq_row_sum A j).symm
        _ = 0 := le_antisymm (hfail j hj) (hs j)
    · apply Finset.sum_eq_zero
      intro k _
      by_cases hk : reach k
      · have ha : A j k = 0 := by
          by_contra hh
          have hne : k ≠ j := fun eq => hj (eq ▸ hk)
          have hsym : A k j = A j k := by
            simpa using Matrix.IsHermitian.apply hA.isHermitian j k
          exact hj (hk.tail ⟨hne, fun z => hh (hsym ▸ z)⟩)
        simp [ha]
      · simp only [x, hk, ite_false, mul_zero]
  exact hx (hA.mulVec_injective (hmul.trans (Matrix.mulVec_zero A).symm))

private theorem sum_keep_rest {n k : ℕ} (keep : Fin k ↪ Fin n) (x : Fin n → ℝ) :
    (∑ j, x (keep j)) + (∑ i, if i ∈ Set.range keep then 0 else x i) = ∑ i, x i := by
  classical
  have hmem (i : Fin n) : i ∈ Finset.univ.map keep ↔ i ∈ Set.range keep := by
    simp
  have hm : (∑ j, x (keep j)) = ∑ i, if i ∈ Set.range keep then x i else 0 := by
    rw [← Finset.sum_map]
    have he : Finset.univ.map keep = (Finset.univ.filter fun i => i ∈ Set.range keep) := by
      ext i
      simp
    rw [he, Finset.sum_filter]
  rw [hm, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : i ∈ Set.range keep <;> simp only [h, ite_true, ite_false, zero_add, add_zero]

private theorem harmonic_row_sum {n k : ℕ} {A : Mat n n} (hA : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) (i : Fin k) :
    (∑ j, (galerkin A (harmonic A keep)) i j) =
      (∑ j, A (keep i) j) -
        ∑ l, if l ∈ Set.range keep then 0 else A (keep i) l * (∑ j, A l j) / A l l := by
  classical
  let s (u : Fin n) := ∑ j, A u j
  let u := keep i
  have hrow (l : Fin n) (hl : l ∉ Set.range keep) :
      (∑ j, A l (keep j)) = s l - A l l := by
    have hd : (∑ z, if z ∈ Set.range keep then 0 else A l z) = A l l := by
      rw [Finset.sum_eq_single l]
      · exact ite_eq_right hl
      · intro z _ hz
        by_cases hc : z ∈ Set.range keep
        · exact ite_eq_left hc
        · simp only [hc, ite_false, hf l z hl hc (Ne.symm hz)]
      · simp
    linarith [sum_keep_rest keep (A l)]
  simp_rw [harmonic_galerkin_entry hA keep hf, Finset.sum_sub_distrib]
  change (∑ j, A u (keep j)) -
      (∑ j, ∑ l, if l ∈ Set.range keep then 0 else A u l * A l (keep j) / A l l) =
    s u - ∑ l, if l ∈ Set.range keep then 0 else A u l * s l / A l l
  rw [Finset.sum_comm]
  have ht (l : Fin n) :
      (∑ j, if l ∈ Set.range keep then 0 else A u l * A l (keep j) / A l l) =
        (if l ∈ Set.range keep then 0 else A u l * s l / A l l) -
          (if l ∈ Set.range keep then 0 else A u l) := by
    by_cases hl : l ∈ Set.range keep
    · simp only [hl, ite_true, Finset.sum_const_zero, sub_self]
    · simp only [hl, ite_false, ← Finset.sum_div, ← Finset.mul_sum]
      rw [hrow l hl]
      have hd : A l l ≠ 0 := ne_of_gt (hA.diag_pos (i := l))
      field_simp
  simp_rw [ht, Finset.sum_sub_distrib]
  linarith [sum_keep_rest keep (A u)]

theorem harmonic_preserves_SWC {n k : ℕ} {A : Mat n n} (hA : IsSWCDDM A)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) :
    IsSWCDDM (galerkin A (harmonic A keep)) := by
  classical
  have h := swcddm_posDef hA
  have hoff := hA.2.1
  have hsur := hA.2.2.1
  have hmem (i : Fin k) (l : Fin n) (hl : l ∉ Set.range keep) : keep i ≠ l :=
    fun e => hl ⟨i,e⟩
  refine swcddm_of_posDef_sddm (galerkin_harmonic_posDef h keep) ?_ ?_
  · intro i j hij
    rw [harmonic_galerkin_entry h keep hf]
    have hn : 0 ≤ ∑ l, if l ∈ Set.range keep then 0 else A (keep i) l * A l (keep j) / A l l := by
      apply Finset.sum_nonneg
      intro l _
      by_cases hl : l ∈ Set.range keep
      · simp only [hl, ite_true, le_refl]
      · simp only [hl, ite_false]
        exact div_nonneg (mul_nonneg_of_nonpos_of_nonpos (hoff _ _ (hmem i l hl))
          (hoff _ _ (Ne.symm (hmem j l hl)))) (le_of_lt (h.diag_pos (i := l)))
    linarith [hoff _ _ (fun e => hij (keep.injective e))]
  · intro i
    rw [surplus_eq_row_sum, harmonic_row_sum h keep hf i]
    have hn : (∑ l, if l ∈ Set.range keep then 0 else A (keep i) l * (∑ j, A l j) / A l l) ≤ 0 := by
      apply Finset.sum_nonpos
      intro l _
      by_cases hl : l ∈ Set.range keep
      · simp only [hl, ite_true, le_refl]
      · simp only [hl, ite_false]
        have hs : 0 ≤ ∑ j, A l j := by rw [← surplus_eq_row_sum]; exact hsur l
        exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg
          (hoff _ _ (hmem i l hl)) hs) (le_of_lt (h.diag_pos (i := l)))
    rw [← surplus_eq_row_sum]
    exact sub_nonneg.mpr (hn.trans (hsur (keep i)))

private theorem harmonic_work_eq {n : ℕ} {A : Mat n n}
    (h : Hierarchy n) (hs : HarmonicSchedule A h) :
    cycleWork A h = (stepCharges A h).sum + 1 := by
  induction h with
  | terminal n =>
    change n = 1 at hs
    simp [cycleWork, stepCharges, hs]
  | level _ _ P rank gamma next ih =>
    obtain ⟨hg, _, hnext⟩ := hs
    subst gamma
    simp [cycleWork, stepCharges, ih hnext, Nat.add_assoc]

private theorem contracts_sum (ts : List ℕ) (h : Contracts ts) :
    ts.sum ≤ 6 * ts.headD 0 := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    cases ts with
    | nil => simp; omega
    | cons u r =>
      obtain ⟨h₁, h₂⟩ := h
      have h₃ := ih h₂
      simp only [List.sum_cons, List.headD_cons] at *
      omega

private theorem list_sum_const_bound (s : List ℕ) (c : ℕ) (h : ∀ x ∈ s, x ≤ c) :
    s.sum ≤ c * s.length := by
  induction s with
  | nil => simp
  | cons x s ih =>
    have hx := h x (List.mem_cons_self ..)
    have hs := ih (fun k hk => h k (List.mem_cons_of_mem _ hk))
    simp only [List.sum_cons, List.length_cons, Nat.mul_succ]
    omega

private theorem round_costs_sum (b : ℕ) {bags : List ℕ} {charges : List (List ℕ)}
    (h : List.Forall₂ (RoundBound b) bags charges) :
    charges.flatten.sum ≤ 44 * b^3 * bags.sum := by
  induction h with
  | nil => simp
  | @cons t costs _ _ q _ ih =>
    have hc₁ := list_sum_const_bound costs (44*b^2*t) q.2
    have hc₂ : costs.sum ≤ 44*b^3*t := by
      calc
        costs.sum ≤ (44*b^2*t)*costs.length := hc₁
        _ ≤ (44*b^2*t)*b := Nat.mul_le_mul_left _ q.1
        _ = 44*b^3*t := by ring
    simp only [List.flatten_cons, List.sum_append, List.sum_cons, Nat.mul_add]
    omega

theorem harmonic_work_of_ledger {n b : ℕ} {A : Mat n n}
    (h : Hierarchy n) (hs : HarmonicSchedule A h)
    (bags : List ℕ) (charges : List (List ℕ)) (final : List ℕ)
    (hhead : bags.headD 0 ≤ n) (hcon : Contracts bags)
    (hround : List.Forall₂ (RoundBound b) bags charges)
    (hlast : final.length ≤ b ∧ ∀ x ∈ final, x ≤ 5 * b^2)
    (hpartition : stepCharges A h = charges.flatten ++ final) :
    cycleWork A h ≤ 264*b^3*n + 5*b^3 + 1 := by
  rw [harmonic_work_eq h hs, hpartition, List.sum_append]
  have hgen := Nat.mul_le_mul_left (44*b^3) ((contracts_sum bags hcon).trans
    (Nat.mul_le_mul_left 6 hhead))
  have hflat := (round_costs_sum b hround).trans hgen
  have hfin := (list_sum_const_bound final (5*b^2) hlast.2).trans
    (Nat.mul_le_mul_left _ hlast.1)
  have h₁ : 44*b^3*(6*n) = 264*b^3*n := by ring
  have h₂ : 5*b^2*b = 5*b^3 := by ring
  rw [h₁] at hflat
  rw [h₂] at hfin
  omega

private theorem band_count {n k : ℕ} (P : Mat n k) (jidx : Fin k → ℕ)
    (hjidx : Function.Injective jidx)
    (hb : ∀ i j, P i j ≠ 0 → i.val ≤ jidx j + 1 ∧ jidx j ≤ i.val + 1) :
    nnz P ≤ 3*n := by
  classical
  let dst : Finset (Fin n × Fin 3) := Finset.univ
  let encode (ij : Fin n × Fin k) : Fin n × Fin 3 :=
    (ij.1, ⟨min 2 (jidx ij.2 + 1 - ij.1.val), by omega⟩)
  have hcard : nnz P ≤ dst.card := by
    unfold nnz
    apply Finset.card_le_card_of_injOn encode
    · intro v _
      simp [dst]
    · intro v hv w hw he
      have h₁ := (Finset.mem_filter.mp hv).2
      have h₂ := (Finset.mem_filter.mp hw).2
      obtain ⟨a,b⟩ := v
      obtain ⟨c,d⟩ := w
      have e₁ : a = c := congrArg Prod.fst he
      subst c
      have e₂ := congrArg (fun z : Fin n × Fin 3 => z.2.val) he
      change min 2 (jidx b+1-a.val) = min 2 (jidx d+1-a.val) at e₂
      have p := hb a b h₁
      have q := hb a d h₂
      have hbd : b = d := hjidx (by omega)
      simp [hbd]
  simpa [dst, Fintype.card_prod, Nat.mul_comm] using hcard

private def evenKeep (n : ℕ) : Fin ((n+1)/2) ↪ Fin n where
  toFun j := ⟨2*j.val, by omega⟩
  inj' i j h := Fin.ext (by
    have he := congrArg Fin.val h
    change 2*i.val = 2*j.val at he
    omega)

private theorem mem_even_range {n : ℕ} (i : Fin n) :
    i ∈ Set.range (evenKeep n) ↔ i.val % 2 = 0 := by
  constructor
  · rintro ⟨j, rfl⟩
    change (2*j.val) % 2 = 0
    omega
  · intro hi
    refine ⟨⟨i.val/2, by omega⟩, Fin.ext ?_⟩
    change 2*(i.val/2) = i.val
    omega

private def evenOrderMap (n : ℕ) (i : Fin n) : Fin n :=
  ⟨if i.val % 2 = 0 then i.val / 2 else (n+1)/2 + i.val/2, by
    split <;> omega⟩

private def evenOrder (n : ℕ) : Fin n ≃ Fin n :=
  Equiv.ofBijective (evenOrderMap n) (Finite.injective_iff_bijective.mp (by
    intro i j h
    apply Fin.ext
    have h' := congrArg Fin.val h
    change (if i.val % 2 = 0 then i.val/2 else (n+1)/2+i.val/2) =
      (if j.val % 2 = 0 then j.val/2 else (n+1)/2+j.val/2) at h'
    split at h' <;> split at h' <;> omega))

private theorem even_coarse_first (n : ℕ) : coarseFirst (evenKeep n) (evenOrder n) := by
  intro i hi j
  have p : i.val % 2 ≠ 0 := fun e => hi ((mem_even_range i).mpr e)
  have j0 : (2*j.val) % 2 = 0 := by omega
  change ((if (2*j.val) % 2 = 0 then (2*j.val)/2 else (n+1)/2+(2*j.val)/2) : ℕ) <
    (if i.val % 2 = 0 then i.val/2 else (n+1)/2+i.val/2)
  rw [ite_eq_left j0, ite_eq_right p]
  omega

private theorem even_independent {n : ℕ} {A : Mat n n} (hb : TridiagonalSupport A) :
    fineIndependent A (evenKeep n) := by
  intro i j hi hj hij
  by_contra h
  obtain ⟨h₁,h₂⟩ := hb i j h
  have hi' : i.val % 2 ≠ 0 := fun e => hi ((mem_even_range i).mpr e)
  have hj' : j.val % 2 ≠ 0 := fun e => hj ((mem_even_range j).mpr e)
  exact hij (Fin.ext (by omega))

private theorem even_transfer_count {n : ℕ} {A : Mat n n} (hb : TridiagonalSupport A) :
    nnz (harmonic A (evenKeep n)) ≤ 3*n := by
  apply band_count _ (fun j => 2*j.val) (fun i j h => Fin.ext (by
    change 2*i.val = 2*j.val at h
    omega))
  classical
  intro i j h
  by_cases e : i = evenKeep n j
  · subst i
    change 2*j.val ≤ 2*j.val+1 ∧ 2*j.val ≤ 2*j.val+1
    omega
  · have hz : i ∉ Set.range (evenKeep n) := by
      intro hr
      apply h
      simp only [harmonic, Matrix.of_apply, e, hr, ite_false, ite_true]
    have hx : A i (evenKeep n j) ≠ 0 := by
      intro h0
      apply h
      simp only [harmonic, Matrix.of_apply, e, hz, h0, ite_false, neg_zero, zero_div]
    exact hb i (evenKeep n j) hx

private theorem even_galerkin_band {n : ℕ} {A : Mat n n} (hA : A.PosDef)
    (hb : TridiagonalSupport A) :
    TridiagonalSupport (galerkin A (harmonic A (evenKeep n))) := by
  intro i j hn
  by_contra! hw
  apply hn
  apply harmonic_no_extra_fill hA (evenKeep n) (even_independent hb) i j
  · by_contra h
    obtain ⟨h₁,h₂⟩ := hb (evenKeep n i) (evenKeep n j) h
    change 2*i.val ≤ 2*j.val+1 at h₁
    change 2*j.val ≤ 2*i.val+1 at h₂
    omega
  · intro l _
    by_cases h : A (evenKeep n i) l = 0
    · exact Or.inl h
    · right
      by_contra h'
      obtain ⟨h₁,h₂⟩ := hb (evenKeep n i) l h
      obtain ⟨h₃,h₄⟩ := hb l (evenKeep n j) h'
      change 2*i.val ≤ l.val+1 at h₁
      change l.val ≤ 2*i.val+1 at h₂
      change l.val ≤ 2*j.val+1 at h₃
      change 2*j.val ≤ l.val+1 at h₄
      omega

private theorem tridiagonal_schedule {n : ℕ} (A : Mat n n) (hn : 0 < n)
    (hA : A.PosDef) (hb : TridiagonalSupport A) :
    ∃ h : Hierarchy n, HarmonicSchedule A h ∧ cycleWork A h ≤ 45*n+1 := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases ht : n = 1
    · subst n
      exact ⟨.terminal 1, rfl, by norm_num [cycleWork]⟩
    · let k := (n+1)/2
      have hk : 0 < k := by dsimp [k]; omega
      have hd : k < n := by dsimp [k]; omega
      let P := harmonic A (evenKeep n)
      let Ac := galerkin A P
      obtain ⟨h, hs, hwork⟩ :=
        ih k hd Ac hk (galerkin_harmonic_posDef hA (evenKeep n)) (even_galerkin_band hA hb)
      refine ⟨.level hk hd P (evenOrder n) 1 h,
        ⟨rfl, ⟨evenKeep n, rfl, even_independent hb, even_coarse_first n⟩, hs⟩, ?_⟩
      have hnn : nnz A ≤ 3*n := band_count A Fin.val Fin.val_injective hb
      have hp : nnz P ≤ 3*n := even_transfer_count hb
      have ratio : 3*k ≤ 2*n := by dsimp [k]; omega
      change 3*nnz A + 2*nnz P + 1*cycleWork Ac h ≤ 45*n+1
      omega

theorem tridiagonal_exact {n c : ℕ} (A : Mat n n)
    (hn : 0 < n) (_hc : 0 < c) (hA : IsSWCDDM A) (_hw : PolynomialWeights A c)
    (hb : TridiagonalSupport A) :
    ∃ h : Hierarchy n, HarmonicSchedule A h ∧ LegalHierarchy A h ∧ coarsest h = 1 ∧
      cycleWork A h ≤ 45*n+1 ∧ cycle A h = A⁻¹ ∧
      (cycle A h).PosDef ∧ SpectralEquiv A (cycle A h) 1 1 := by
  obtain ⟨h, hs, hwork⟩ := tridiagonal_schedule A hn (swcddm_posDef hA) hb
  obtain ⟨hl, hc, hz, hp, he⟩ := harmonic_schedule_exact hA h hs
  exact ⟨h, hs, hl, hc, hwork, hz, hp, he⟩

end

end GalerkinAMG
