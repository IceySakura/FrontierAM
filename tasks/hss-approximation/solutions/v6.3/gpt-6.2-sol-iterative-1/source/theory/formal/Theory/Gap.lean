import Theory.Competitor
import Mathlib.Analysis.InnerProductSpace.PiL2

open Finset Matrix
open scoped RealInnerProductSpace BigOperators

namespace HSSApprox

noncomputable section

lemma frob_submatrix_le {ι κ ι' κ' : Type*}
    [Fintype ι] [Fintype κ] [Fintype ι'] [Fintype κ']
    (M : Matrix ι κ ℝ) (f : ι' ↪ ι) (g : κ' ↪ κ) :
    frobSq (M.submatrix f g) ≤ frobSq M := by
  classical
  unfold frobSq
  simp only [Matrix.submatrix_apply]
  have h (j : κ) : (∑ i : ι', M (f i) j ^ 2) ≤ ∑ i : ι, M i j ^ 2 := by
    refine (Finset.sum_map (univ : Finset ι') f (fun i => M i j ^ 2)).symm.le.trans ?_
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun i _ _ => sq_nonneg _)
  calc
    (∑ j : κ', ∑ i : ι', M (f i) (g j) ^ 2) ≤ ∑ j : κ', ∑ i : ι, M i (g j) ^ 2 :=
      Finset.sum_le_sum fun j _ => h (g j)
    _ ≤ _ := by
      refine (Finset.sum_map (univ : Finset κ') g (fun j => ∑ i, M i j ^ 2)).symm.le.trans ?_
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ =>
        Finset.sum_nonneg fun i _ => sq_nonneg _)

/-- A diagonal matrix with all entries at least `t ≥ 0` pays at least one
`t²` per kernel dimension of a competing matrix. -/
theorem diagonal_rank_gap {ι : Type*} [Fintype ι] [DecidableEq ι]
    (B : Square ι) (d : ι → ℝ) (r : ℕ) (hB : B.rank ≤ r)
    (t : ℝ) (ht : 0 ≤ t) (hd : ∀ i, t ≤ d i) :
    ((Fintype.card ι - r : ℕ) : ℝ) * t^2 ≤ frobSq (Matrix.diagonal d - B) := by
  let E := EuclideanSpace ℝ ι
  let T : E →ₗ[ℝ] E := B.toEuclideanLin
  let n := Module.finrank ℝ T.ker
  let U : OrthonormalBasis (Fin n) ℝ T.ker := stdOrthonormalBasis ℝ T.ker
  let v (j : Fin n) : E := (U j).val
  let R := Matrix.diagonal d - B
  have orth : Orthonormal ℝ v := U.orthonormal.comp_linearIsometry T.ker.subtypeₗᵢ
  have hnull (j : Fin n) : T (v j) = 0 := (U j).property
  have hdim : B.rank + n = Fintype.card ι := by
    have h := T.finrank_range_add_finrank_ker
    rw [show Module.finrank ℝ T.range = B.rank by
      rw [Matrix.rank_eq_finrank_range_toLin B (EuclideanSpace.basisFun ι ℝ).toBasis
        (EuclideanSpace.basisFun ι ℝ).toBasis]
      rfl] at h
    simpa [E, n] using h
  have hv_zero (j : Fin n) (i : ι) : ∑ l : ι, B i l * v j l = 0 := by
    have h : Matrix.toLpLin 2 2 B (v j) = 0 := hnull j
    rw [Matrix.toLpLin_apply] at h
    exact congrArg (fun x : E => x i) h
  have hR (j : Fin n) (i : ι) :
      ∑ l : ι, R i l * v j l = d i * v j i := by
    simp only [R, Matrix.sub_apply, sub_mul, Finset.sum_sub_distrib, hv_zero, sub_zero]
    simp [Matrix.diagonal_apply]
  have hver (j : Fin n) : t^2 ≤ ∑ i : ι, (∑ l : ι, R i l * v j l)^2 := by
    have hnorm : ∑ i : ι, (v j i)^2 = 1 := by
      rw [← EuclideanSpace.real_norm_sq_eq, orth.1 j]
      norm_num
    calc
      t^2 = ∑ i : ι, t^2 * (v j i)^2 := by rw [← Finset.mul_sum, hnorm, mul_one]
      _ ≤ _ := by
        apply Finset.sum_le_sum
        intro i _
        rw [hR, mul_pow]
        exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ ht (hd i) _) (sq_nonneg _)
  have hrow (i : ι) : ∑ j : Fin n, (∑ l : ι, R i l * v j l)^2 ≤ ∑ l : ι, (R i l)^2 := by
    let x : E := WithLp.toLp 2 (R i)
    have h := orth.sum_inner_products_le (s := (Finset.univ : Finset (Fin n))) x
    rw [EuclideanSpace.real_norm_sq_eq] at h
    have hin (j : Fin n) : ⟪v j, x⟫ = ∑ l : ι, R i l * v j l := by
      change @inner ℝ (PiLp 2 (fun _ : ι => ℝ)) _ (v j) x = _
      rw [PiLp.inner_apply]
      simp [x, real_inner_comm, Real.inner_apply, mul_comm]
    simpa only [hin, Real.norm_eq_abs, sq_abs] using h
  have hnat : Fintype.card ι - r ≤ n := by omega
  have hreal : ((Fintype.card ι - r : ℕ) : ℝ) ≤ (n : ℝ) := by exact_mod_cast hnat
  calc
    _ ≤ (n : ℝ) * t^2 := mul_le_mul_of_nonneg_right hreal (sq_nonneg _)
    _ = ∑ j : Fin n, t^2 := by simp
    _ ≤ ∑ j : Fin n, ∑ i : ι, (∑ l : ι, R i l * v j l)^2 :=
      Finset.sum_le_sum fun j _ => hver j
    _ = ∑ i : ι, ∑ j : Fin n, (∑ l : ι, R i l * v j l)^2 := Finset.sum_comm
    _ ≤ ∑ i : ι, ∑ l : ι, (R i l)^2 := Finset.sum_le_sum fun i _ => hrow i
    _ = frobSq R := Finset.sum_comm

abbrev RootIndex (k : ℕ) := Bool × Fin k

def rootEdge (m : ℕ) (b : Bool) : Edge m :=
  if b then Sum.inr ⟨m, by omega⟩ else anchor

def rootRows (m k : ℕ) (i : RootIndex k) : Index m k := (src (rootEdge m i.1), i.2)
def rootCols (m k : ℕ) (i : RootIndex k) : Index m k := (dst (rootEdge m i.1), i.2)

lemma rootEdge_inj (m : ℕ) : Function.Injective (rootEdge m) := by
  rintro (a|a) (b|b) h <;> simp [rootEdge, anchor] at *

lemma rootRows_inj (m k : ℕ) : Function.Injective (rootRows m k) := by
  intro a b he
  exact Prod.ext (rootEdge_inj m (src_injective m (congrArg Prod.fst he)))
    (congrArg (fun x : Index m k => x.2) he)

lemma rootCols_inj (m k : ℕ) : Function.Injective (rootCols m k) := by
  intro a b he
  exact Prod.ext (rootEdge_inj m (dst_injective m (congrArg Prod.fst he)))
    (congrArg (fun x : Index m k => x.2) he)

lemma rootRows_left (m k : ℕ) (i : RootIndex k) : blocks m k m (rootRows m k i) = 0 := by
  rcases i with ⟨a, i⟩
  cases a
  · exact (anchor_blocks (m := m) (j := m) le_rfl).1
  · change address m m / 2^(m+1) = 0
    simp [address, div_pow_low (Nat.lt_succ_self m)]

lemma rootCols_right (m k : ℕ) (i : RootIndex k) : blocks m k m (rootCols m k i) ≠ 0 := by
  rcases i with ⟨a, i⟩
  cases a
  · change half m / 2^(m+1) ≠ 0
    rw [block_half_val le_rfl]
    positivity
  · change address m (m+1) / 2^(m+1) ≠ 0
    have h : 2*m+1-(m+1) = m := by omega
    rw [address, ite_eq_right (by omega), h, shift_block le_rfl, block_half_val le_rfl]
    positivity

lemma root_diag (m k : ℕ) (t : ℝ) :
    (state m k 0 t).submatrix (rootRows m k) (rootCols m k) =
      Matrix.diagonal (fun p : RootIndex k => if p.1 then t else 1) := by
  ext i j
  change matching k (live m 0) src dst (weights t) (rootRows m k i) (dst (rootEdge m j.1), j.2)
    = Matrix.diagonal (fun p : RootIndex k => if p.1 then t else 1) i j
  rw [matching_col _ _ _ _ (dst_injective m) _ (mem_live.mpr (Nat.zero_le _))]
  change (if rootRows m k i = rootRows m k j then weights t (rootEdge m j.1) else 0) = _
  have hw : weights t (rootEdge m j.1) = if j.1 then t else 1 := by
    cases j.1 <;> rfl
  by_cases h : i = j
  · subst i
    simp [hw]
  · simp [h, rootRows_inj m k |>.ne h, Matrix.diagonal_apply_ne _ h]

set_option maxHeartbeats 1000000 in
theorem optimum_floor (m k : ℕ) (t : ℝ) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (B : Square (Index m k)) (hB : HSS m k B) :
    (k : ℝ) * t^2 ≤ frobSq (state m k 0 t - B) := by
  let f : RootIndex k ↪ Index m k := ⟨rootRows m k, rootRows_inj m k⟩
  let g : RootIndex k ↪ Index m k := ⟨rootCols m k, rootCols_inj m k⟩
  let f₀ (i : RootIndex k) : InBlock (blocks m k m) 0 := ⟨f i, rootRows_left m k i⟩
  let g₀ (i : RootIndex k) : OutsideBlock (blocks m k m) 0 := ⟨g i, rootCols_right m k i⟩
  let S := B.submatrix f g
  let T := B.submatrix
    (Subtype.val : InBlock (blocks m k m) 0 → Index m k)
    (Subtype.val : OutsideBlock (blocks m k m) 0 → Index m k)
  have hS : S.rank ≤ k := by
    have hr : T.rank ≤ k := (hB m le_rfl 0).1
    have heq : T.submatrix f₀ g₀ = S := rfl
    exact heq ▸ (Matrix.rank_submatrix_le T f₀ g₀).trans hr
  have hcard : Fintype.card (RootIndex k) - k = k := by
    simp [RootIndex]
    omega
  have hgap := diagonal_rank_gap S (fun p => if p.1 then t else 1) k hS t ht
    (fun p => by cases p.1 <;> simp [ht'])
  rw [hcard] at hgap
  have he : (state m k 0 t - B).submatrix f g =
      Matrix.diagonal (fun p : RootIndex k => if p.1 then t else 1) - S := by
    exact congrArg (fun D : Square (RootIndex k) => D - S) (root_diag m k t)
  exact hgap.trans (he ▸ frob_submatrix_le (state m k 0 t - B) f g)

end

end HSSApprox
