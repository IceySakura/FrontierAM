import Theory.Basic
import Mathlib.Algebra.Order.Star.Real

/-! The shifted endpoint of a finite Jacobi chain is nondecreasing. -/

namespace LanczosExp

open Matrix Set
open scoped Matrix

set_option linter.unusedSectionVars false

structure Jacobi {m : ℕ} (K : Mat (Fin (m+1)) (Fin (m+1))) : Prop where
  herm : K.IsHermitian
  band : ∀ i j, i.val+1 < j.val ∨ j.val+1 < i.val → K i j = 0
  edge : ∀ i : Fin m, 0 < K i.castSucc i.succ

theorem herm_apply {ι : Type*} {K : Mat ι ι} (hK : K.IsHermitian) (i j : ι) :
    K j i = K i j := by
  simpa only [Matrix.conjTranspose_apply, star_trivial] using
    congrArg (fun (M : Mat ι ι) => M i j) hK.eq

theorem Jacobi.metzler {m : ℕ} {K : Mat (Fin (m+1)) (Fin (m+1))} (h : Jacobi K) :
    Metzler K := by
  intro i j hij
  by_cases hfar : i.val+1 < j.val ∨ j.val+1 < i.val
  · rw [h.band _ _ hfar]
  have hv : i.val ≠ j.val := fun h => hij (Fin.ext h)
  by_cases hl : i.val < j.val
  · let f : Fin m := ⟨i.val, by omega⟩
    have h1 : i = f.castSucc := Fin.ext rfl
    have h2 : j = f.succ := Fin.ext (by change j.val = i.val+1; omega)
    rw [h1, h2]
    exact (h.edge f).le
  · let f : Fin m := ⟨j.val, by omega⟩
    have h1 : j = f.castSucc := Fin.ext rfl
    have h2 : i = f.succ := Fin.ext (by change i.val = j.val+1; omega)
    rw [herm_apply h.herm j i, h1, h2]
    exact (h.edge f).le

theorem neg_shift_psd {ι : Type*} [Fintype ι] [DecidableEq ι] {K : Mat ι ι}
    (hK : K.IsHermitian) {α : ℝ} (hα : ∀ j, hK.eigenvalues j ≤ α) :
    (-shift K α).PosSemidef := by
  let U : Mat ι ι := hK.eigenvectorUnitary
  have hU : U * Uᴴ = 1 := Unitary.coe_mul_star_self hK.eigenvectorUnitary
  have hspec : K = U * diagonal hK.eigenvalues * Uᴴ := by
    simpa only [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, RCLike.ofReal_real_eq_id,
      Function.id_comp] using hK.spectral_theorem
  have heq : -shift K α = U * diagonal (fun i => α - hK.eigenvalues i) * Uᴴ := by
    have hd : diagonal (fun i => α - hK.eigenvalues i) =
        α • (1 : Mat ι ι) - diagonal hK.eigenvalues := by
      rw [← Matrix.diagonal_one, ← Matrix.diagonal_smul, ← Matrix.diagonal_sub]
      congr 2
      funext i
      exact (mul_one α).symm
    rw [hd, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.mul_one, smul_mul_assoc, hU,
      ← hspec, shift, neg_sub]
  rw [heq]
  exact (Matrix.posSemidef_diagonal_iff.mpr fun i => sub_nonneg.mpr (hα i)).mul_mul_conjTranspose_same U

theorem sqNorm_pos {ι : Type*} [Fintype ι] [DecidableEq ι] (v : ι → ℝ) (hv : v ≠ 0) :
    0 < sqNorm v := by
  have he : ∃ i, v i ≠ 0 := by
    by_contra! h
    exact hv (funext h)
  obtain ⟨i, hi⟩ := he
  exact (sq_pos_of_ne_zero hi).trans_le (sqNorm_ge v i)

theorem dot_shift (m : ℕ) (K : Mat (Fin (m+1)) (Fin (m+1))) (α : ℝ)
    (q : Fin (m+1) → ℝ) : q ⬝ᵥ (-shift K α) *ᵥ q = α * sqNorm q - q ⬝ᵥ (K *ᵥ q) := by
  rw [shift, neg_sub, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
    dotProduct_smul]
  rfl

/-- A largest eigenvalue has a strictly positive eigenvector in an irreducible Jacobi chain.
The proof uses the variational comparison with the componentwise absolute value. -/
theorem Jacobi.pos_eigen {m : ℕ} {K : Mat (Fin (m+1)) (Fin (m+1))}
    (hK : Jacobi K) (hneg : (-K).PosSemidef) :
    ∃ (α : ℝ) (q : Fin (m+1) → ℝ), α ≤ 0 ∧ (∀ i, 0 < q i) ∧ shift K α *ᵥ q = 0 := by
  obtain ⟨j, -, hj⟩ := Finset.exists_max_image Finset.univ hK.herm.eigenvalues
    Finset.univ_nonempty
  let α := hK.herm.eigenvalues j
  let v : Fin (m+1) → ℝ := ⇑(hK.herm.eigenvectorBasis j)
  let q : Fin (m+1) → ℝ := fun i => |v i|
  have hv : K *ᵥ v = α • v := hK.herm.mulVec_eigenvectorBasis j
  have hv0 : v ≠ 0 := by
    intro hz
    apply hK.herm.eigenvectorBasis.orthonormal.ne_zero j
    exact PiLp.ext fun i => congrFun hz i
  have ha : α ≤ 0 := by
    have hh := hneg.dotProduct_mulVec_nonneg v
    rw [star_trivial, Matrix.neg_mulVec, hv, dotProduct_neg, dotProduct_smul] at hh
    exact nonpos_of_mul_nonpos_left (neg_nonneg.mp hh) (sqNorm_pos v hv0)
  have hsem := neg_shift_psd hK.herm (fun i => hj i (Finset.mem_univ i))
  have hqn : sqNorm q = sqNorm v := by
    simp only [sqNorm, dotProduct, q, abs_mul_abs_self]
  have hcomp : v ⬝ᵥ K *ᵥ v ≤ q ⬝ᵥ K *ᵥ q := by
    simp only [dot_mulVec_eq_sum_sum]
    apply Finset.sum_le_sum
    intro i _
    apply Finset.sum_le_sum
    intro l _
    by_cases he : l = i
    · subst l
      simp only [q]
      calc v i * K i i * v i = K i i * (v i * v i) := by ring
        _ = K i i * (|v i| * |v i|) := by rw [abs_mul_abs_self]
        _ = |v i| * K i i * |v i| := by ring
        _ ≤ _ := le_rfl
    · simp only [q]
      calc v l * K l i * v i = K l i * (v l * v i) := by ring
        _ ≤ K l i * |v l * v i| := mul_le_mul_of_nonneg_left (le_abs_self _) (hK.metzler _ _ he)
        _ = |v l| * K l i * |v i| := by rw [abs_mul]; ring
  have he : shift K α *ᵥ q = 0 := by
    have hz1 : 0 ≤ q ⬝ᵥ (-shift K α) *ᵥ q := by
      simpa only [star_trivial] using hsem.dotProduct_mulVec_nonneg q
    have hz2 : q ⬝ᵥ (-shift K α) *ᵥ q ≤ 0 := by
      rw [dot_shift, hqn, sub_nonpos]
      simpa only [hv, dotProduct_smul, smul_eq_mul, sqNorm] using hcomp
    have hzero : (-shift K α) *ᵥ q = 0 :=
      hsem.dotProduct_mulVec_zero_iff.mp (by simpa only [star_trivial] using le_antisymm hz2 hz1)
    simpa only [Matrix.neg_mulVec, neg_eq_zero] using hzero
  have hqstep (i l : Fin (m+1)) (hik : 0 < K i l) (hi0 : q i = 0) : q l = 0 := by
    have hh := congrFun he i
    rw [shift, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.sub_apply,
      Pi.smul_apply, hi0, smul_zero, sub_zero] at hh
    change ∑ j, K i j * q j = 0 at hh
    have hnn (k : Fin (m+1)) : 0 ≤ K i k * q k := by
      by_cases hk : i = k
      · subst k
        rw [hi0, mul_zero]
      · exact mul_nonneg (hK.metzler _ _ hk) (abs_nonneg _)
    have hl := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => hnn k)).mp hh l (Finset.mem_univ l)
    exact (mul_eq_zero.mp hl).resolve_left hik.ne'
  have hall (i : Fin (m+1)) : q i = 0 ↔ q 0 = 0 := by
    induction i using Fin.induction with
    | zero => rfl
    | succ i ih =>
      exact (⟨hqstep _ _ (by rw [herm_apply hK.herm i.castSucc i.succ]; exact hK.edge i),
        hqstep _ _ (hK.edge i)⟩ : q i.succ = 0 ↔ q i.castSucc = 0).trans ih
  refine ⟨α, q, ha, fun i => lt_of_le_of_ne (abs_nonneg _) ?_, he⟩
  intro hi
  have hz : q = 0 := funext fun l => (hall l).mpr ((hall i).mp hi.symm)
  exact hv0 (funext fun i => abs_eq_zero.mp (congrFun hz i))

/-- Unweighted oriented incidence, with the columns divided by the positive mode `q`. -/
noncomputable def inc {m : ℕ} (q : Fin (m+1) → ℝ) : Mat (Fin m) (Fin (m+1)) :=
  Matrix.of fun j i => if i = j.castSucc then (q i)⁻¹ else if i = j.succ then -(q i)⁻¹ else 0

noncomputable def weight {m : ℕ} (K : Mat (Fin (m+1)) (Fin (m+1))) (q : Fin (m+1) → ℝ) :
    Fin m → ℝ :=
  fun j => K j.castSucc j.succ * q j.castSucc * q j.succ

theorem inc_mul_mode {m : ℕ} (q : Fin (m+1) → ℝ) (hq : ∀ i, 0 < q i) :
    inc q *ᵥ q = 0 := by
  ext j
  have hj : j.succ ≠ j.castSucc := by simp [Fin.ext_iff]
  have hh (i : Fin (m+1)) :
      inc q j i * q i = (if i = j.castSucc then 1 else 0) - (if i = j.succ then 1 else 0) := by
    by_cases h₁ : i = j.castSucc
    · subst i
      simp [inc, hj.symm, (hq _).ne']
    · by_cases h₂ : i = j.succ
      · subst i
        simp [inc, hj, (hq _).ne']
      · simp [inc, h₁, h₂]
  simp only [Matrix.mulVec_apply_eq_sum, hh, Finset.sum_sub_distrib, Finset.sum_ite_eq',
    Finset.mem_univ, if_true, sub_self, Pi.zero_apply]

private theorem inc_cross_zero {m : ℕ} (q : Fin (m+1) → ℝ) (j : Fin m)
    {i l : Fin (m+1)} (h : i.val < l.val) (hn : ¬ (i = j.castSucc ∧ l = j.succ)) :
    inc q j i * inc q j l = 0 := by
  by_cases hi : i = j.castSucc
  · have hl : l ≠ j.castSucc := fun he => by simpa only [hi, he, lt_self_iff_false] using h
    have hh : l ≠ j.succ := fun he => hn ⟨hi, he⟩
    simp [inc, hl, hh]
  · by_cases hi' : i = j.succ
    · have hl : l ≠ j.castSucc := fun he => by
        rw [hi', he, Fin.val_succ, Fin.val_castSucc] at h
        omega
      have hh : l ≠ j.succ := fun he => by simpa only [hi', he, lt_self_iff_false] using h
      simp [inc, hl, hh]
    · simp [inc, hi, hi']

theorem inc_factor {m : ℕ} {K : Mat (Fin (m+1)) (Fin (m+1))}
    (hK : Jacobi K) (q : Fin (m+1) → ℝ) (hq : ∀ i, 0 < q i) {α : ℝ}
    (he : shift K α *ᵥ q = 0) :
    shift K α = -(inc q)ᵀ * diagonal (weight K q) * inc q := by
  let D := inc q
  let W := diagonal (weight K q)
  let Z := Dᵀ * W * D
  have hZ : Zᵀ = Z := by simp [Z, W, Matrix.transpose_mul, Matrix.mul_assoc]
  have hZ_off (i l : Fin (m+1)) (h : i.val < l.val) : Z i l = -K i l := by
    simp only [Z, Matrix.mul_assoc, Matrix.mul_apply, Matrix.transpose_apply]
    have hwd (j : Fin m) : (W * D) j l = weight K q j * D j l := by
      simp [W, Matrix.diagonal_mul]
    change (∑ j, D j i * (W * D) j l) = _
    simp only [hwd]
    by_cases hadj : i.val+1 = l.val
    · let j : Fin m := ⟨i.val, by omega⟩
      have hi : i = j.castSucc := Fin.ext rfl
      have hl : l = j.succ := Fin.ext (by change l.val = i.val+1; omega)
      rw [Finset.sum_eq_single j]
      · rw [hi, hl]
        have hf : j.succ ≠ j.castSucc := by simp [Fin.ext_iff]
        simp only [D, inc, Matrix.of_apply, if_neg hf, weight, ite_self, ite_true]
        field_simp [(hq j.castSucc).ne', (hq j.succ).ne']
        <;> ring
      · intro p _ hp
        have hh : ¬ (i = p.castSucc ∧ l = p.succ) := by
          intro hh
          exact hp (Fin.ext (by rw [hh.1] at hi; exact congrArg (fun x : Fin (m+1) => x.val) hi))
        rw [← mul_assoc, mul_right_comm, show D p i * D p l = 0 from inc_cross_zero q p h hh, zero_mul]
      · simp
    · rw [hK.band _ _ (Or.inl (by omega)), neg_zero]
      apply Finset.sum_eq_zero
      intro j _
      have hh : ¬ (i = j.castSucc ∧ l = j.succ) := by
        rintro ⟨hi, hl⟩
        apply hadj
        simp [hi, hl]
      rw [← mul_assoc, mul_right_comm, show D j i * D j l = 0 from inc_cross_zero q j h hh, zero_mul]
  have hOff (i l : Fin (m+1)) (h : i ≠ l) : (shift K α + Z) i l = 0 := by
    have hv : i.val ≠ l.val := fun he => h (Fin.ext he)
    rw [Matrix.add_apply, shift_apply_ne _ _ h]
    by_cases hlt : i.val < l.val
    · rw [hZ_off i l hlt, add_neg_cancel]
    · have hh : Z i l = Z l i := congrArg (fun M : Mat _ _ => M l i) hZ
      rw [hh, hZ_off l i (by omega), herm_apply hK.herm i l, add_neg_cancel]
  have hnull : (shift K α + Z) *ᵥ q = 0 := by
    simp only [Matrix.add_mulVec, he, Z, ← Matrix.mulVec_mulVec, D, inc_mul_mode q hq,
      Matrix.mulVec_zero, add_zero]
  have hmat : shift K α + Z = 0 := by
    ext i l
    by_cases h : i = l
    · subst l
      have hh := congrFun hnull i
      change (∑ j, (shift K α + Z) i j * q j) = 0 at hh
      rw [Finset.sum_eq_single i] at hh
      · exact (mul_eq_zero.mp hh).resolve_right (hq i).ne'
      · exact fun j _ hj => by rw [hOff i j hj.symm, zero_mul]
      · simp
    · exact hOff _ _ h
  simpa only [Z, W, D, Matrix.neg_mul] using eq_neg_of_add_eq_zero_left hmat

theorem inc_dual_metzler {m : ℕ} {K : Mat (Fin (m+1)) (Fin (m+1))}
    (hK : Jacobi K) (q : Fin (m+1) → ℝ) (hq : ∀ i, 0 < q i) :
    Metzler (-(inc q * (inc q)ᵀ) * diagonal (weight K q)) := by
  intro i j hij
  rw [Matrix.mul_diagonal, Matrix.neg_apply]
  apply mul_nonneg _ (by exact mul_nonneg (mul_nonneg (hK.edge j).le (hq _).le) (hq _).le)
  rw [neg_nonneg, Matrix.mul_apply]
  apply Finset.sum_nonpos
  intro l _
  simp only [Matrix.transpose_apply, inc, Matrix.of_apply]
  split_ifs with hi hi' hj hj' <;> first
    | simp only [mul_zero, zero_mul]; exact le_rfl
    | exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr (hq _).le) (neg_nonpos.mpr (inv_nonneg.mpr (hq _).le))
    | exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (inv_nonneg.mpr (hq _).le)) (inv_nonneg.mpr (hq _).le)
    | exfalso; simp_all only [Fin.ext_iff, Fin.val_castSucc, Fin.val_succ]; omega

theorem Jacobi.shifted_corner {m : ℕ} {K : Mat (Fin (m+1)) (Fin (m+1))}
    (hK : Jacobi K) (q : Fin (m+1) → ℝ) (hq : ∀ i, 0 < q i) {α : ℝ}
    (he : shift K α *ᵥ q = 0) :
    MonotoneOn (fun s => flow (shift K α) (e 0) s (Fin.last m)) (Ici 0) := by
  let D := inc q
  let W := diagonal (weight K q)
  let K' := shift K α
  let H := -(D * Dᵀ) * W
  have hfact : K' = -Dᵀ * W * D := inc_factor hK q hq he
  have hI : D * K' = H * D := by
    rw [hfact]
    simp only [H, Matrix.mul_assoc, Matrix.mul_neg, Matrix.neg_mul]
  have hd (j : Fin m) : 0 ≤ (D *ᵥ e 0) j := by
    change 0 ≤ (D *ᵥ Pi.single 0 1) j
    rw [Matrix.mulVec_single_one]
    change 0 ≤ D j 0
    have h0 : (0 : Fin (m+1)) ≠ j.succ := by simp [Fin.ext_iff]
    by_cases h : (0 : Fin (m+1)) = j.castSucc
    · simp [D, inc, h, (hq _).le]
    · simp [D, inc, h, h0]
  have hlast (j : Fin m) : D j (Fin.last m) ≤ 0 := by
    have h : Fin.last m ≠ j.castSucc := fun eq => by
      have he := congrArg Fin.val eq
      simp only [Fin.val_last, Fin.val_castSucc] at he
      omega
    simp only [D, inc, Matrix.of_apply, if_neg h]
    split_ifs <;> simp [inv_nonneg.mpr (hq _).le]
  have dd (s : ℝ) := hasDerivAt_flow K' (e 0) s (Fin.last m)
  apply monotoneOn_of_deriv_nonneg (convex_Ici _)
  · exact fun s _ => (dd s).continuousAt.continuousWithinAt
  · exact fun s _ => (dd s).differentiableAt.differentiableWithinAt
  · intro s hs
    have hs0 : 0 ≤ s := interior_subset hs
    rw [(dd s).deriv]
    nth_rw 1 [hfact]
    simp only [← Matrix.mulVec_mulVec, Matrix.neg_mulVec, Pi.neg_apply]
    apply neg_nonneg.mpr
    rw [Matrix.mulVec_apply_eq_sum]
    apply Finset.sum_nonpos
    intro j _
    rw [Matrix.transpose_apply, Matrix.mulVec_diagonal]
    apply mul_nonpos_of_nonpos_of_nonneg (hlast j)
    apply mul_nonneg (mul_nonneg (mul_nonneg (hK.edge j).le (hq _).le) (hq _).le)
    rw [flow_intertwine _ _ _ hI]
    exact flow_metzler_nonneg (inc_dual_metzler hK q hq) hd hs0 j

end LanczosExp
