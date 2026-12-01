import Theory.Krylov
import Theory.Compress

/-! From the ambient matrix and its Krylov span to the tridiagonal estimate. -/

namespace LanczosExp

open Matrix Set Submodule InnerProductSpace
open scoped Matrix InnerProductSpace

set_option linter.unusedSectionVars false

section

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]
  (G : Mat ι ι) (b : ι → ℝ) (idx : κ → ℕ)

noncomputable def orthoMat : Mat ι κ :=
  Matrix.of fun i j => (unitOrtho G b (idx j)).ofLp i

theorem orthoMat_span {k : ℕ} (hf : Set.range idx = Iio k) :
    LinearMap.range (op (orthoMat G b idx)) = krylov G b k := by
  rw [op_range]
  change span ℝ (Set.range (unitOrtho G b ∘ idx)) = _
  rw [Set.range_comp, hf]
  exact (span_gramSchmidtNormed (𝕜 := ℝ) (powers G b) (Iio k)).trans
    (span_gramSchmidt_Iio ℝ (powers G b) k)

theorem orthoMat_isometry (hf : Function.Injective idx) (hn : ∀ i, ortho G b (idx i) ≠ 0) :
    (orthoMat G b idx)ᵀ * orthoMat G b idx = 1 := by
  ext i j
  change (unitOrtho G b (idx i)).ofLp ⬝ᵥ (unitOrtho G b (idx j)).ofLp = _
  have hh := unitOrtho_inner G b (j := idx j) (hn i)
  rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct_comm] at hh
  rw [hh]
  by_cases h : i = j
  · simp [Matrix.one_apply, h]
  · have h' : idx i ≠ idx j := fun he => h (hf he)
    simp [Matrix.one_apply, h, h']

noncomputable def jacobiMat : Mat κ κ :=
  (orthoMat G b idx)ᵀ * G * orthoMat G b idx

theorem jacobiMat_inner (i j : κ) :
    jacobiMat G b idx i j = ⟪unitOrtho G b (idx i), op G (unitOrtho G b (idx j))⟫_ℝ := by
  unfold jacobiMat
  rw [matrix_inner, Matrix.mul_assoc]
  rfl

theorem jacobiMat_herm (hG : G.IsHermitian) : (jacobiMat G b idx).IsHermitian := by
  have h := Matrix.isHermitian_conjTranspose_mul_mul (orthoMat G b idx) hG
  simpa only [jacobiMat, Matrix.conjTranspose_eq_transpose_of_trivial] using h

theorem jacobiMat_band (hG : G.IsHermitian) (i j : κ)
    (h : idx i + 1 < idx j ∨ idx j + 1 < idx i) : jacobiMat G b idx i j = 0 := by
  rw [jacobiMat_inner]
  cases h with
  | inl hi =>
    rw [op_symmetric G hG]
    exact unitOrtho_orth G b _ (krylov_mono G b (by omega)
      (op_into_succ G b (unitOrtho_mem G b (idx i))))
  | inr hj =>
    exact unitOrtho_orth G b _ (krylov_mono G b (by omega)
      (op_into_succ G b (unitOrtho_mem G b (idx j))))

theorem jacobiMat_edge (i j : κ) (h : idx j = idx i + 1)
    (hn : ∀ i, ortho G b (idx i) ≠ 0) : 0 < jacobiMat G b idx j i := by
  rw [jacobiMat_inner, h]
  exact ortho_edge G b (hn i) (h ▸ hn j)

theorem jacobiMat_metzler (hG : G.IsHermitian) (hinj : Function.Injective idx)
    (hn : ∀ i, ortho G b (idx i) ≠ 0) : Metzler (jacobiMat G b idx) := by
  intro i j hij
  by_cases h₁ : idx i + 1 < idx j ∨ idx j + 1 < idx i
  · rw [jacobiMat_band G b idx hG i j h₁]
  have hne : idx i ≠ idx j := fun h => hij (hinj h)
  by_cases h₀ : idx i < idx j
  · rw [← herm_apply (jacobiMat_herm G b idx hG) i j]
    exact (jacobiMat_edge G b idx i j (by omega) hn).le
  · exact (jacobiMat_edge G b idx j i (by omega) hn).le

end

section

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

theorem fixed_time_aux
    (A : Mat ι ι) (b : ι → ℝ) (k : ℕ) (t ρ : ℝ)
    (hk : 0 < k) (ht : 0 ≤ t) (hρ : 0 ≤ ρ) (hA : A.PosSemidef)
    (hBound : (ρ • (1 : Mat ι ι) - A).PosSemidef)
    (V : Mat ι κ) (hV : Vᵀ * V = 1) (hVk : LinearMap.range (op V) = krylov A b k)
    (y : ι → ℝ) (hy : liftVec y ∈ krylov A b k) :
    sqNorm (flow (-A) b t - compression (-A) b V t) ≤
      (2 + 2*t*ρ) * sqNorm (flow (-A) b t - y) := by
  let G := -A
  have hG : G.IsHermitian := hA.isHermitian.neg
  have hVrange : LinearMap.range (op V) = krylov G b k := (krylov_neg A b k).symm ▸ hVk
  have hbr : liftVec b ∈ LinearMap.range (op V) := hVrange ▸ start_mem G b hk
  have hyr : liftVec y ∈ LinearMap.range (op V) := hVk ▸ hy
  change sqNorm (flow G b t - compression G b V t) ≤ _
  obtain ⟨d, hd, hmin⟩ := Nat.findX (ortho_has_zero G b)
  by_cases hs : d ≤ k
  · have hInv : ∀ v ∈ LinearMap.range (op V), op G v ∈ LinearMap.range (op V) := by
      rw [hVrange, krylov_stabilizes G b hd hs]
      exact ortho_breakdown G b hd
    rw [compression_exact G b V hV hbr hInv, sub_self]
    simpa only [sqNorm, zero_dotProduct] using
      mul_nonneg (show 0 ≤ 2 + 2*t*ρ by positivity) (sqNorm_nonneg (flow G b t-y))
  have hkd : k < d := by omega
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hk)
  let r := d - (m+1) - 1
  have hdr : (m+1)+(r+1) = d := by dsimp [r]; omega
  let σ : Fin (m+1) ⊕ Fin (r+1) ≃ Fin ((m+1)+(r+1)) := finSumFinEquiv
  let idx : Fin (m+1) ⊕ Fin (r+1) → ℕ := Fin.val ∘ σ
  have hi (i : Fin (m+1)) : idx (Sum.inl i) = i.val := rfl
  have hj (j : Fin (r+1)) : idx (Sum.inr j) = (m+1) + j.val := rfl
  have hinj : Function.Injective idx := Fin.val_injective.comp σ.injective
  have hin (p) : idx p < d := hdr ▸ (σ p).isLt
  have hr : Set.range idx = Iio d := by
    ext s
    constructor
    · rintro ⟨p, rfl⟩
      exact hin p
    · intro h
      change s < d at h
      refine ⟨σ.symm ⟨s, hdr.symm ▸ h⟩, ?_⟩
      simp [idx]
  have hn (p) : ortho G b (idx p) ≠ 0 := fun hh => hmin _ (hin p) hh
  let Q := orthoMat G b idx
  let J := jacobiMat G b idx
  have hQ : Qᵀ * Q = 1 := orthoMat_isometry G b idx hinj hn
  have hQR : LinearMap.range (op Q) = krylov G b d := orthoMat_span G b idx hr
  have hJG : Q * J = G * Q := (invariant_compression G Q hQ (hQR.symm ▸ ortho_breakdown G b hd)).symm
  have hJB (i j : Fin (m+1) ⊕ Fin (r+1)) (h : idx i + 1 < idx j ∨ idx j + 1 < idx i) :
      J i j = 0 := jacobiMat_band G b idx hG i j h
  have hJS : J.IsHermitian := jacobiMat_herm G b idx hG
  let C : Mat ι (Fin (m+1)) := Q * leftMat
  have hC : Cᵀ * C = 1 := by
    change (Q * leftMat)ᵀ * (Q * leftMat) = _
    rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ, hQ, Matrix.one_mul,
      leftMat_isometry]
  have hCR : LinearMap.range (op C) = krylov G b (m+1) := by
    change LinearMap.range (op (Q * leftMat)) = _
    rw [leftMat_cols]
    change LinearMap.range (op (orthoMat G b (idx ∘ Sum.inl))) = _
    apply orthoMat_span
    ext i
    constructor
    · rintro ⟨j, rfl⟩
      exact j.isLt
    · intro hi
      exact ⟨⟨i, hi⟩, rfl⟩
  let K := J.submatrix Sum.inl Sum.inl
  let F := J.submatrix Sum.inr Sum.inr
  let β := J (Sum.inr (0 : Fin (r+1))) (Sum.inl (Fin.last m))
  have hβ : 0 ≤ β := (jacobiMat_edge G b idx _ _ (by simp [hi, hj, Fin.val_last]) hn).le
  have hK : Jacobi K := by
    refine ⟨hJS.submatrix _, ?_, ?_⟩
    · intro i j hh
      exact hJB _ _ (by simpa only [hi] using hh)
    · intro i
      change 0 < J (Sum.inl i.castSucc) (Sum.inl i.succ)
      rw [← herm_apply hJS]
      exact jacobiMat_edge G b idx _ _ (by simp [hi]) hn
  have hJblock : J = chainBlock K F (Fin.last m) 0 β := by
    have hcross (i : Fin (m+1)) (j : Fin (r+1)) :
        J (Sum.inl i) (Sum.inr j) = join β (Fin.last m) 0 i j := by
      by_cases h : i = Fin.last m ∧ j = 0
      · obtain ⟨rfl, rfl⟩ := h
        rw [← herm_apply hJS]
        simp [β, join, vecMulVec_apply]
      · have hh : i.val + 1 < m+1+j.val := by
          by_contra! he
          apply h
          have hI := i.isLt
          refine ⟨Fin.ext ?_, Fin.ext ?_⟩
          · simp only [Fin.val_last]
            omega
          · simp only [Fin.val_zero]
            omega
        have hz := hJB (Sum.inl i) (Sum.inr j) (Or.inl (by simpa only [hi, hj] using hh))
        rw [hz]
        push_neg at h
        by_cases hi' : i = Fin.last m <;> simp [join, vecMulVec_apply, hi', h]
    ext (i | i) (j | j)
    · rfl
    · exact hcross i j
    · rw [← herm_apply hJS]
      exact (hcross j i).trans
        (congrArg (fun (M : Mat (Fin (r+1)) (Fin (m+1))) => M i j)
          (join_transpose β (Fin.last m) (0 : Fin (r+1))))
    · rfl
  have hKcomp : Cᵀ * G * C = K := by
    calc Cᵀ * G * C = leftMatᵀ * J * leftMat := by
          change (Q * leftMat)ᵀ * G * (Q * leftMat) = leftMatᵀ * (Qᵀ * G * Q) * leftMat
          simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = K := strip_leftMat J
  have hneg : (-K).PosSemidef := by
    rw [← hKcomp]
    simpa only [G, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.mul_neg,
      Matrix.neg_mul, neg_neg] using hA.conjTranspose_mul_mul_same C
  have hF : Metzler F := fun i j hne => jacobiMat_metzler G b idx hG hinj hn _ _
    (fun he => hne (Sum.inr.inj he))
  have hdiag : -ρ ≤ F 0 0 := by
    have hm := hBound.conjTranspose_mul_mul_same Q
    have he : Qᴴ * (ρ • (1 : Mat ι ι) - A) * Q = ρ • 1 + J := by
      rw [Matrix.conjTranspose_eq_transpose_of_trivial,
        Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul,
        hQ, sub_eq_add_neg]
      change ρ • 1 + -(Qᵀ * A * Q) = ρ • 1 + (Qᵀ * (-A) * Q)
      rw [Matrix.mul_neg, Matrix.neg_mul]
    rw [he] at hm
    have h0 := hm.diag_nonneg (i := Sum.inr (0 : Fin (r+1)))
    change 0 ≤ (ρ • 1 + J) (Sum.inr 0) (Sum.inr 0) at h0
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one] at h0
    change -ρ ≤ J (Sum.inr 0) (Sum.inr 0)
    linarith
  let c := ‖ortho G b 0‖
  have hstartC : b = C *ᵥ (c • e 0) := by
    rw [Matrix.mulVec_smul]
    change b = c • (C *ᵥ Pi.single 0 1)
    rw [Matrix.mulVec_single_one]
    have he := congrArg WithLp.ofLp (ortho_from_unit G b 0)
    rw [ortho_zero] at he
    rw [show C = Q.submatrix id Sum.inl from leftMat_cols Q]
    change b = ‖ortho G b 0‖ • (unitOrtho G b 0).ofLp
    rw [ortho_zero]
    exact he
  have hstart : b = Q *ᵥ (c • left (e 0)) := by
    simpa only [C, ← Matrix.mulVec_mulVec, leftMat_mulVec, Matrix.mulVec_smul] using hstartC
  have hstartc : Cᵀ *ᵥ b = c • e 0 := by
    rw [hstartC, Matrix.mulVec_mulVec, hC, Matrix.one_mulVec]
  let u := flow J (left (e 0)) t
  let v := flow K (e 0) t
  have hexact : flow G b t = Q *ᵥ (c • u) := by
    conv_lhs => rw [hstart, ← flow_intertwine J G Q hJG, flow_const_smul]
  have hcomp : compression G b V t = Q *ᵥ left (c • v) := by
    rw [compression_basis_indep G b V C hV hC (hCR.trans hVrange.symm) hbr, compression,
      hKcomp, hstartc, flow_const_smul]
    simp only [C, ← Matrix.mulVec_mulVec, leftMat_mulVec, v]
  have htail := chain_bound K F 0 β ρ t hK hneg hF hβ hρ hdiag ht
  change sqNorm (flow (chainBlock K F (Fin.last m) 0 β) (left (e 0)) t - left v) ≤ _ at htail
  rw [← hJblock] at htail
  change sqNorm (u - left v) ≤ (2+2*ρ*t) * sqNorm (tail u) at htail
  have hscale : c • u - left (c • v) = c • (u - left v) := by
    ext (i | j) <;> simp [mul_sub]
  have hApprox : sqNorm (flow G b t - compression G b V t) ≤
      (2+2*ρ*t) * (c^2 * sqNorm (tail u)) := by
    rw [hexact,hcomp, ← Matrix.mulVec_sub, isometry_sqNorm Q hQ, hscale, sqNorm_smul, mul_left_comm]
    exact mul_le_mul_of_nonneg_left htail (sq_nonneg _)
  obtain ⟨ycoords, hY⟩ := (hVrange.trans hCR.symm : LinearMap.range (op V) = _) ▸ hyr
  have hY' : Q *ᵥ left ycoords.ofLp = y := by
    have he := congrArg WithLp.ofLp hY
    change C *ᵥ ycoords.ofLp = y at he
    simpa only [C, ← Matrix.mulVec_mulVec, leftMat_mulVec] using he
  have hbest : c^2 * sqNorm (tail u) ≤ sqNorm (flow G b t - y) := by
    rw [hexact, ← hY', ← Matrix.mulVec_sub, isometry_sqNorm Q hQ, split_square]
    rw [show tail (c • u) = c • tail u from rfl, sqNorm_smul]
    exact le_add_of_nonneg_left (sqNorm_nonneg _)
  rw [show 2+2*t*ρ = 2+2*ρ*t by ring]
  exact hApprox.trans (mul_le_mul_of_nonneg_left hbest (by positivity))

end

end LanczosExp
