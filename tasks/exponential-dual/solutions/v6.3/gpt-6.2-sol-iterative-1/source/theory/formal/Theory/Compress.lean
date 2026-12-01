import Theory.Definitions
import Theory.Energy

/-! Coordinate-independent facts about the orthogonal compression. -/

namespace LanczosExp

open Matrix Set Submodule
open scoped Matrix

set_option linter.unusedSectionVars false

section

variable {ι κ η : Type*}
  [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ] [Fintype η] [DecidableEq η]

theorem op_range (M : Mat ι κ) :
    LinearMap.range (op M) = span ℝ (Set.range (fun j => liftVec (M.col j))) := by
  apply le_antisymm
  · rintro _ ⟨v, rfl⟩
    have he : M *ᵥ v.ofLp = ∑ j, v.ofLp j • M.col j := by
      ext i
      simp only [Matrix.mulVec_apply_eq_sum, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
        Matrix.col_apply, mul_comm]
    rw [Matrix.toLpLin_apply, he]
    change (WithLp.linearEquiv 2 ℝ (ι → ℝ)).symm (∑ i, v.ofLp i • M.col i) ∈
      span ℝ (Set.range (fun j => liftVec (M.col j)))
    rw [map_sum]
    apply Submodule.sum_mem
    intro j _
    rw [map_smul]
    exact (span ℝ _).smul_mem _ (subset_span ⟨j, rfl⟩)
  · apply span_le.mpr
    rintro _ ⟨j, rfl⟩
    refine ⟨liftVec (e j), ?_⟩
    rw [Matrix.toLpLin_apply]
    change liftVec (M *ᵥ Pi.single j 1) = _
    rw [Matrix.mulVec_single_one]

theorem proj_fixes (V : Mat ι κ) (hV : Vᵀ * V = 1) {x : ι → ℝ}
    (hx : liftVec x ∈ LinearMap.range (op V)) :
    V *ᵥ Vᵀ *ᵥ x = x := by
  obtain ⟨v, hv⟩ := hx
  have he : V *ᵥ v.ofLp = x := congrArg WithLp.ofLp hv
  rw [← he, Matrix.mulVec_mulVec v.ofLp Vᵀ V, hV, Matrix.one_mulVec]

theorem proj_fixes_cols (V : Mat ι κ) (W : Mat ι η) (hV : Vᵀ * V = 1)
    (h : LinearMap.range (op W) ≤ LinearMap.range (op V)) :
    (V * Vᵀ) * W = W := by
  ext i j
  have hx : liftVec (W.col j) ∈ LinearMap.range (op W) :=
    (op_range W).symm ▸ subset_span ⟨j, rfl⟩
  have hh := congrFun (proj_fixes V hV (h hx)) i
  rw [Matrix.mulVec_mulVec] at hh
  exact hh

theorem projectors_eq (V : Mat ι κ) (W : Mat ι η) (hV : Vᵀ * V = 1) (hW : Wᵀ * W = 1)
    (h : LinearMap.range (op W) = LinearMap.range (op V)) :
    V * Vᵀ = W * Wᵀ := by
  have h1 := proj_fixes_cols V W hV h.le
  have h2 := proj_fixes_cols W V hW h.ge
  have h3 : (V * Vᵀ) * (W * Wᵀ) = W * Wᵀ := by rw [← Matrix.mul_assoc, h1]
  have h4 : (W * Wᵀ) * (V * Vᵀ) = V * Vᵀ := by rw [← Matrix.mul_assoc, h2]
  have hh := congrArg Matrix.transpose h4
  simpa only [Matrix.transpose_mul, Matrix.transpose_transpose, h3] using hh.symm

theorem compression_projected (G : Mat ι ι) (b : ι → ℝ) (V : Mat ι κ) (hV : Vᵀ * V = 1)
    (hb : liftVec b ∈ LinearMap.range (op V)) (t : ℝ) :
    compression G b V t = flow ((V * Vᵀ) * G * (V * Vᵀ)) b t := by
  have he : V * (Vᵀ * G * V) = ((V * Vᵀ) * G * (V * Vᵀ)) * V := by
    simp only [Matrix.mul_assoc, hV, Matrix.mul_one]
  rw [compression, flow_intertwine _ _ _ he, proj_fixes V hV hb]

theorem compression_basis_indep (G : Mat ι ι) (b : ι → ℝ) (V : Mat ι κ) (W : Mat ι η)
    (hV : Vᵀ * V = 1) (hW : Wᵀ * W = 1) (h : LinearMap.range (op W) = LinearMap.range (op V))
    (hb : liftVec b ∈ LinearMap.range (op V)) (t : ℝ) :
    compression G b V t = compression G b W t := by
  rw [compression_projected _ _ _ hV hb, compression_projected _ _ _ hW (h.symm ▸ hb),
    projectors_eq V W hV hW h]

theorem invariant_compression (G : Mat ι ι) (V : Mat ι κ) (hV : Vᵀ * V = 1)
    (hInv : ∀ v ∈ LinearMap.range (op V), op G v ∈ LinearMap.range (op V)) :
    G * V = V * (Vᵀ * G * V) := by
  have hsub : LinearMap.range (op (G * V)) ≤ LinearMap.range (op V) := by
    rintro _ ⟨v, rfl⟩
    change toLpLin 2 2 (G * V) v ∈ _
    rw [Matrix.toLpLin_mul_same, LinearMap.comp_apply]
    exact hInv _ ⟨v,rfl⟩
  have hh := proj_fixes_cols V (G * V) hV hsub
  rwa [Matrix.mul_assoc V Vᵀ, ← Matrix.mul_assoc Vᵀ, eq_comm] at hh

theorem compression_exact (G : Mat ι ι) (b : ι → ℝ) (V : Mat ι κ) (hV : Vᵀ * V = 1)
    (hb : liftVec b ∈ LinearMap.range (op V))
    (hInv : ∀ v ∈ LinearMap.range (op V), op G v ∈ LinearMap.range (op V))
    (t : ℝ) :
    compression G b V t = flow G b t := by
  rw [compression, flow_intertwine _ _ _ (invariant_compression G V hV hInv).symm,
    proj_fixes V hV hb]

theorem isometry_sqNorm (V : Mat ι κ) (hV : Vᵀ * V = 1) (v : κ → ℝ) :
    sqNorm (V *ᵥ v) = sqNorm v := by
  simp only [sqNorm, ← Matrix.dotProduct_transpose_mulVec (A := V) (x := v) (y := V *ᵥ v),
    Matrix.mulVec_mulVec, hV, Matrix.one_mulVec]

theorem flow_const_smul (G : Mat ι ι) (c : ℝ) (v : ι → ℝ) (t : ℝ) :
    flow G (c • v) t = c • flow G v t := by
  simp [flow, Matrix.mulVec_smul]

def leftMat : Mat (ι ⊕ κ) ι := Matrix.of (fun i j => left (e j) i)

@[simp] theorem leftMat_mulVec (v : ι → ℝ) :
    (leftMat : Mat (ι ⊕ κ) ι) *ᵥ v = left v := by
  ext (i | j)
  · simp only [Matrix.mulVec_apply_eq_sum, leftMat, Matrix.of_apply, left_inl, e,
      Pi.single_apply, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  · simp [Matrix.mulVec_apply_eq_sum, leftMat]

@[simp] theorem leftMat_trans_mulVec (v : ι ⊕ κ → ℝ) :
    (leftMat : Mat (ι ⊕ κ) ι)ᵀ *ᵥ v = head v := by
  ext i
  simp only [Matrix.mulVec_apply_eq_sum, Matrix.transpose_apply, leftMat, Matrix.of_apply,
    Fintype.sum_sum_type, left_inl, left_inr, zero_mul, Finset.sum_const_zero, add_zero, e,
    Pi.single_apply, ite_mul, one_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, head_apply]

@[simp] theorem leftMat_isometry :
    (leftMat : Mat (ι ⊕ κ) ι)ᵀ * (leftMat : Mat (ι ⊕ κ) ι) = 1 := by
  apply Matrix.mulVec_injective
  funext v
  rw [← Matrix.mulVec_mulVec, leftMat_mulVec, leftMat_trans_mulVec, Matrix.one_mulVec]
  rfl

theorem strip_leftMat (M : Mat (ι ⊕ κ) (ι ⊕ κ)) :
    leftMatᵀ * M * leftMat = Matrix.submatrix M Sum.inl Sum.inl := by
  apply Matrix.mulVec_injective
  funext v
  simp only [← Matrix.mulVec_mulVec, leftMat_mulVec, leftMat_trans_mulVec]
  ext i
  simp only [head_apply, Matrix.mulVec_apply_eq_sum, Fintype.sum_sum_type, left_inl, left_inr,
    mul_zero, Finset.sum_const_zero, add_zero, Matrix.submatrix_apply]

theorem leftMat_cols (Q : Mat η (ι ⊕ κ)) :
    Q * leftMat = Matrix.submatrix Q id Sum.inl := by
  apply Matrix.mulVec_injective
  funext v
  rw [← Matrix.mulVec_mulVec, leftMat_mulVec]
  ext i
  simp only [Matrix.mulVec_apply_eq_sum, Fintype.sum_sum_type, left_inl, left_inr, mul_zero,
    Finset.sum_const_zero, add_zero, Matrix.submatrix_apply, id_eq]

end

end LanczosExp
