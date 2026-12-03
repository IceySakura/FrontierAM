import Theory.Core
import Mathlib.LinearAlgebra.Matrix.PosDef

open Matrix WithLp
open scoped Matrix Matrix.Norms.L2Operator

namespace LanczosExp
noncomputable section

lemma sqNorm_eq_dot {ι : Type*} [Fintype ι] (v : ι → ℝ) : sqNorm v = dotProduct v v := by
  simp only [sqNorm, dotProduct, pow_two]

lemma norm2_lp {ι : Type*} [Fintype ι] (v : ι → ℝ) :
    norm2 v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ ι)‖ := by
  have h := EuclideanSpace.real_norm_sq_eq (WithLp.toLp 2 v)
  change ‖(WithLp.toLp 2 v : EuclideanSpace ℝ ι)‖ ^ 2 = sqNorm v at h
  rw [norm2, ← h, Real.sqrt_sq (norm_nonneg _)]

lemma sqNorm_orth {ι : Type*} [Fintype ι] [DecidableEq ι] {U : Mat ι} (h : Uᵀ * U = 1)
    (v : ι → ℝ) : sqNorm (U *ᵥ v) = sqNorm v := by
  rw [sqNorm_eq_dot, sqNorm_eq_dot]
  have he := Matrix.dotProduct_transpose_mulVec Uᵀ (U *ᵥ v) v
  rw [Matrix.transpose_transpose, Matrix.mulVec_mulVec, h, Matrix.one_mulVec] at he
  exact he

lemma norm2_orth {ι : Type*} [Fintype ι] [DecidableEq ι] {U : Mat ι} (h : Uᵀ * U = 1)
    (v : ι → ℝ) : norm2 (U *ᵥ v) = norm2 v := by rw [norm2, sqNorm_orth h, norm2]

lemma opNorm_orth {ι : Type*} [Fintype ι] [DecidableEq ι] {U : Mat ι} (h : Uᵀ * U = 1) :
    ‖U‖ ≤ 1 := by
  rw [← Matrix.l2_opNorm_toEuclideanCLM]
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  have he : x = WithLp.toLp 2 x.ofLp := rfl
  rw [he, Matrix.toEuclideanCLM_toLp, ← norm2_lp, norm2_orth h, norm2_lp, one_mul]

lemma abs_entry_op {ι : Type*} [Fintype ι] [DecidableEq ι] (A : Mat ι) (i j : ι) :
    |A i j| ≤ ‖A‖ := by
  let x : EuclideanSpace ℝ ι := WithLp.toLp 2 (Pi.single j 1)
  let F := Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) A
  have hx : ‖x‖ = 1 := by
    change ‖PiLp.single (β := fun _ : ι => ℝ) 2 j (1 : ℝ)‖ = 1
    rw [PiLp.norm_single, norm_one]
  have hm : (F x) i = A i j := by
    simp [F, x, Matrix.mulVec_single_one]
  calc
    |A i j| = ‖(F x) i‖ := by rw [hm, Real.norm_eq_abs]
    _ ≤ ‖F x‖ := PiLp.norm_apply_le _ _
    _ ≤ ‖F‖ * ‖x‖ := F.le_opNorm x
    _ = _ := by rw [hx, mul_one]; rfl

variable {n : ℕ} {A U : Mat (Fin (n+1))} {b : Fin (n+1) → ℝ} {t : ℝ}

lemma heat_of_frame (hA : A.PosSemidef) (ht : 0 ≤ t) (hU : SignedFrame A b t U) :
    HeatBounds ((-t) • (Uᵀ * A * U)) (t * opNorm A) := by
  let J := Uᵀ * A * U
  have hJ : J.PosSemidef := by simpa [J] using hA.conjTranspose_mul_mul_same U
  have hUL := opNorm_orth hU.left
  have hUR : ‖Uᵀ‖ ≤ 1 := opNorm_orth (by simpa only [Matrix.transpose_transpose] using hU.right)
  have hnorm : ‖J‖ ≤ ‖A‖ := calc
    ‖J‖ ≤ ‖Uᵀ * A‖ * ‖U‖ := norm_mul_le _ _
    _ ≤ (‖Uᵀ‖ * ‖A‖) * ‖U‖ := mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _)
    _ ≤ (1 * ‖A‖) * 1 :=
      mul_le_mul (mul_le_mul_of_nonneg_right hUR (norm_nonneg _)) hUL (norm_nonneg _) (by positivity)
    _ = _ := by ring
  refine ⟨hJ.1.isSymm.smul (-t), ?_, hU.off, hU.band, mul_nonneg ht (norm_nonneg _), ?_⟩
  · intro v
    change dotProduct v (((-t) • J) *ᵥ v) ≤ 0
    rw [Matrix.smul_mulVec, dotProduct_smul]
    apply mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr ht)
    simpa using hJ.dotProduct_mulVec_nonneg v
  · intro i j
    calc
      _ ≤ ‖(-t) • J‖ := abs_entry_op _ i j
      _ = t * ‖J‖ := by rw [norm_smul, norm_neg, Real.norm_of_nonneg ht]
      _ ≤ t * ‖A‖ := mul_le_mul_of_nonneg_left hnorm ht
      _ = _ := rfl

open scoped Matrix.Norms.Operator in
lemma exact_frame (hU : SignedFrame A b t U) :
    Uᵀ *ᵥ (flow A (-t) *ᵥ b) =
      flow ((-t) • (Uᵀ * A * U)) 1 *ᵥ (Uᵀ *ᵥ b) := by
  have hc : SemiconjBy Uᵀ ((-t) • A) ((-t) • (Uᵀ * A * U)) := by
    change Uᵀ * ((-t) • A) = ((-t) • (Uᵀ * A * U)) * Uᵀ
    rw [Matrix.mul_smul, smul_mul_assoc, Matrix.mul_assoc (Uᵀ * A), hU.right, Matrix.mul_one]
  have he := hc.exp_right.eq
  unfold flow
  simp only [one_smul, Matrix.mulVec_mulVec]
  exact congrArg (fun M : Mat (Fin (n+1)) => M *ᵥ b) he

lemma approx_frame (hU : SignedFrame A b t U) (k : ℕ) :
    Uᵀ *ᵥ approx A U b t k =
      flow (head ((-t) • (Uᵀ * A * U)) k) 1 *ᵥ (Uᵀ *ᵥ b) := by
  rw [approx, Matrix.mulVec_mulVec, hU.left, Matrix.one_mulVec]

lemma power_band {J : Mat (Fin (n+1))} (hB : Band J) (m : ℕ)
    (i : Fin (n+1)) (hi : m < i.val) : (J^m) i 0 = 0 := by
  induction m generalizing i with
  | zero =>
    have he : i ≠ 0 := by intro h; rw [h, Fin.val_zero] at hi; omega
    simp [Matrix.one_apply_ne he]
  | succ m ih =>
    rw [pow_succ', Matrix.mul_apply]
    apply Finset.sum_eq_zero
    intro j _
    by_cases hj : m < j.val
    · simp [ih j hj]
    · simp [hB i j (Or.inr (by omega))]

lemma krylov_band (ht : t ≠ 0) (hU : SignedFrame A b t U) {k : ℕ}
    {w : Fin (n+1) → ℝ} (hw : w ∈ krylov A b k) :
    ∀ i, k ≤ i.val → (Uᵀ *ᵥ w) i = 0 := by
  let J := Uᵀ * A * U
  have hB : Band J := by
    intro i j hij
    have hh := hU.band i j hij
    change ((-t) • J) i j = 0 at hh
    rw [Matrix.smul_apply, smul_eq_mul, mul_eq_zero] at hh
    exact hh.resolve_left (neg_ne_zero.mpr ht)
  have hc : SemiconjBy Uᵀ A J := by
    change Uᵀ * A = (Uᵀ * A * U) * Uᵀ
    rw [Matrix.mul_assoc (Uᵀ * A), hU.right, Matrix.mul_one]
  obtain ⟨c, hfirst⟩ := hU.first
  unfold krylov at hw
  refine Submodule.span_induction (p := fun v _ => ∀ i, k ≤ i.val → (Uᵀ *ᵥ v) i = 0)
    ?_ ?_ ?_ ?_ hw
  · intro v hv i hi
    obtain ⟨j, hj, rfl⟩ := hv
    rw [Matrix.mulVec_mulVec, (hc.pow_right j).eq, ← Matrix.mulVec_mulVec,
      hfirst, Matrix.mulVec_smul, Pi.smul_apply, Matrix.mulVec_single_one]
    change c • (J ^ j) i 0 = 0
    rw [power_band hB j i (hj.trans_le hi), smul_zero]
  · simp
  · intro x y _ _ hx hy i hi
    simp [Matrix.mulVec_add, hx i hi, hy i hi]
  · intro s x _ hx i hi
    simp [Matrix.mulVec_smul, hx i hi]

lemma comparison_in_frame (hA : A.PosSemidef) (ht : 0 < t) (hU : SignedFrame A b t U)
    {k : ℕ} (hk : 0 < k) {w : Fin (n+1) → ℝ} (hw : w ∈ krylov A b k) :
    norm2 (flow A (-t) *ᵥ b - approx A U b t k) ≤
      Real.sqrt (1+3*(t*opNorm A)) * norm2 (flow A (-t) *ᵥ b - w) ∧
    norm2 (flow A (-t) *ᵥ b - approx A U b t k) ≤
      Real.sqrt (1+(k:ℝ)+t*opNorm A) * norm2 (flow A (-t) *ᵥ b - w) := by
  let B := (-t) • (Uᵀ * A * U)
  have hb : HeatBounds B (t * opNorm A) := heat_of_frame hA ht.le hU
  obtain ⟨c, hc⟩ := hU.first
  have hcmp := jacobi_scaled hb hk c (Uᵀ *ᵥ w) (krylov_band ht.ne' hU hw)
  have horth : (Uᵀ)ᵀ * Uᵀ = 1 := by simpa only [Matrix.transpose_transpose] using hU.right
  have hleft : norm2 (flow A (-t) *ᵥ b - approx A U b t k) =
      norm2 (c • col0 B 1 - c • col0 (head B k) 1) := by
    rw [← norm2_orth horth, Matrix.mulVec_sub, exact_frame hU, approx_frame hU k,
      hc, Matrix.mulVec_smul, Matrix.mulVec_smul, Matrix.mulVec_single_one, Matrix.mulVec_single_one]
    rfl
  have hright : norm2 (flow A (-t) *ᵥ b - w) = norm2 (c • col0 B 1 - Uᵀ *ᵥ w) := by
    rw [← norm2_orth horth, Matrix.mulVec_sub, exact_frame hU,
      hc, Matrix.mulVec_smul, Matrix.mulVec_single_one]
    rfl
  rw [hleft, hright]
  exact ⟨sqrt_comparison (by linarith [hb.scale]) hcmp.1,
    sqrt_comparison (by linarith [hb.scale, Nat.cast_nonneg (α := ℝ) k]) hcmp.2⟩

end
end LanczosExp
