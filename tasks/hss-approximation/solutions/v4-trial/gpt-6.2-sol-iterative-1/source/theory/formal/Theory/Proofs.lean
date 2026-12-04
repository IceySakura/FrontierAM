import Theory.Model

open scoped BigOperators Matrix

namespace HSSApprox

theorem panel_annihilation {a b c r s m : Type*}
    [Fintype b] [Fintype c] [Fintype r] [Fintype s]
    (D : Matrix a b ℝ) (G : Matrix b r ℝ) (T : Matrix r s ℝ)
    (M : Matrix a c ℝ) (F : Matrix c s ℝ) (Q : Matrix s m ℝ)
    (hn : T * Q = 0) :
    (D * (G * T) + M * F) * Q = M * (F * Q) := by
  rw [Matrix.add_mul, Matrix.mul_assoc D, Matrix.mul_assoc G, hn,
    Matrix.mul_zero, Matrix.mul_zero, zero_add, Matrix.mul_assoc]

theorem path_regression_noise {a b c p : Type*}
    [Fintype b] [Fintype c] [Fintype p] [DecidableEq c]
    (A : Matrix a b ℝ) (Z : Matrix b c ℝ) (H : Matrix b p ℝ) (J : Matrix p c ℝ)
    (hj : (Zᵀ * H) * J = 1) :
    (A * H) * J - A * Z = ((A - (A * Z) * Zᵀ) * H) * J := by
  classical
  rw [Matrix.sub_mul, Matrix.sub_mul, Matrix.mul_assoc (A * Z) Zᵀ H,
    Matrix.mul_assoc (A * Z), hj, Matrix.mul_one]

theorem frob_pythagoras {a b : Type*} [Fintype a] [Fintype b]
    (X Y : Matrix a b ℝ) (h : Xᵀ * Y = 0) :
    frobSq (X + Y) = frobSq X + frobSq Y := by
  unfold frobSq
  rw [Finset.sum_comm]
  nth_rw 1 [Finset.sum_comm (f := fun i j => X i j ^ 2)]
  nth_rw 1 [Finset.sum_comm (f := fun i j => Y i j ^ 2)]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [← Finset.sum_add_distrib]
  have hx : (∑ i, X i j * Y i j) = 0 := by
    have hh := congrArg (fun Z : Matrix b b ℝ => Z j j) h
    simpa [Matrix.mul_apply] using hh
  simp only [Matrix.add_apply]
  calc
    (∑ i, (X i j + Y i j)^2) =
        ∑ i, (X i j ^ 2 + Y i j ^ 2 + 2*(X i j * Y i j)) := by
      exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = _ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, hx, mul_zero, add_zero]

theorem double_projection_pythagoras {a b : Type*} [Fintype a] [Fintype b]
    (A : Matrix a b ℝ) (P : Matrix a a ℝ) (V : Matrix b b ℝ)
    (ht : Pᵀ = P) (hp : P * P = P) :
    frobSq (A - P*A*V) = frobSq (A - P*A) + frobSq (P*A - P*A*V) := by
  have hcancel : (A - P*A) + (P*A - P*A*V) = A - P*A*V := by abel
  rw [← hcancel]
  apply frob_pythagoras
  have hz : (Aᵀ - Aᵀ*P)*P = 0 := by
    rw [Matrix.sub_mul, Matrix.mul_assoc Aᵀ P P, hp, sub_self]
  rw [Matrix.transpose_sub, Matrix.transpose_mul, ht, Matrix.mul_sub,
    ← Matrix.mul_assoc (Aᵀ - Aᵀ*P) P A, hz, Matrix.zero_mul,
    ← Matrix.mul_assoc (Aᵀ - Aᵀ*P) (P*A) V,
    ← Matrix.mul_assoc (Aᵀ - Aᵀ*P) P A, hz, Matrix.zero_mul, Matrix.zero_mul, sub_self]

theorem wavelet_rotate {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (R : Matrix a b ℝ) (Q : Matrix a a ℝ)
    (hr : R * Rᵀ = 1) (hq : Q * Qᵀ = 1) :
    (Q*R) * (Q*R)ᵀ = 1 := by
  rw [Matrix.transpose_mul, ← Matrix.mul_assoc (Q*R), Matrix.mul_assoc Q R Rᵀ,
    hr, Matrix.mul_one, hq]

private theorem frob_diagonal {a b : Type*} [Fintype a] [Fintype b]
    (X : Matrix a b ℝ) :
    frobSq X = ∑ i, (X * Xᵀ) i i := by
  simp [frobSq, Matrix.mul_apply, pow_two]

theorem wavelet_frob_isometry {a b c : Type*}
    [Fintype a] [Fintype b] [Fintype c] [DecidableEq b]
    (A : Matrix a b ℝ) (R : Matrix b c ℝ) (hr : R * Rᵀ = 1) :
    frobSq (A * R) = frobSq A := by
  rw [frob_diagonal, frob_diagonal, Matrix.transpose_mul, ← Matrix.mul_assoc (A*R),
    Matrix.mul_assoc A R Rᵀ, hr, Matrix.mul_one]

theorem wavelet_average {Ω a b c e : Type*}
    [Fintype Ω] [Fintype a] [Fintype b] [Fintype c] [Fintype e]
    [DecidableEq b] [DecidableEq c]
    (A : Matrix a b ℝ) (w : Ω → ℝ) (H : Ω → Matrix b c ℝ)
    (R : Ω → Matrix c e ℝ) (hr : ∀ j, R j * (R j)ᵀ = 1)
    (hc : (∑ j, w j • (H j * (H j)ᵀ)) = 1) :
    ∑ j, w j * frobSq ((A * H j) * R j) = frobSq A := by
  have mat :
      (∑ j, w j • (A * (H j * (H j)ᵀ) * Aᵀ)) = A * Aᵀ := by
    calc
      (∑ j, w j • (A * (H j * (H j)ᵀ) * Aᵀ)) =
          (∑ j, A * (w j • (H j * (H j)ᵀ))) * Aᵀ := by
        rw [Matrix.sum_mul]
        apply Finset.sum_congr rfl
        intro j _
        rw [Matrix.mul_smul, Matrix.smul_mul]
      _ = A * Aᵀ := by rw [← Matrix.mul_sum, hc, Matrix.mul_one]
  calc
    (∑ j, w j * frobSq ((A * H j) * R j)) =
        ∑ j, ∑ i, (w j • (A * (H j * (H j)ᵀ) * Aᵀ)) i i := by
      apply Finset.sum_congr rfl
      intro j _
      rw [wavelet_frob_isometry _ _ (hr j), frob_diagonal, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [Matrix.smul_apply, smul_eq_mul, Matrix.transpose_mul,
        ← Matrix.mul_assoc (A * H j), Matrix.mul_assoc A]
    _ = ∑ i, (A * Aᵀ) i i := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Matrix.sum_apply, mat]
    _ = frobSq A := (frob_diagonal A).symm

private theorem sign_sum {b : Type*} [Fintype b] [DecidableEq b] (i j : b) :
    (∑ s : b → Bool, signBit s i * signBit s j) =
      if i = j then (Fintype.card (b → Bool) : ℝ) else 0 := by
  by_cases hij : i = j
  · subst j
    have hh (s : b → Bool) : signBit s i * signBit s i = 1 := by
      cases h : s i <;> norm_num [signBit, h]
    simp [hh]
  · rw [ite_eq_right hij]
    let flip (s : b → Bool) (t : b) := if t = i then !(s t) else s t
    have hinv : Function.Involutive flip := by
      intro s
      funext t
      by_cases ht : t = i <;> simp [flip, ht]
    let eqv : (b → Bool) ≃ (b → Bool) := ⟨flip, flip, hinv, hinv⟩
    have hf (s : b → Bool) :
        signBit (eqv s) i * signBit (eqv s) j = -(signBit s i * signBit s j) := by
      have hji : j ≠ i := Ne.symm hij
      change signBit (flip s) i * signBit (flip s) j = _
      cases hi : s i <;> cases hj : s j <;> norm_num [signBit, flip, hi, hj, hji]
    have hh := eqv.sum_comp (fun s => signBit s i * signBit s j)
    simp_rw [hf] at hh
    rw [Finset.sum_neg_distrib] at hh
    linarith

theorem signed_rows_covariance {b c : Type*} [Fintype b] [Fintype c] [DecidableEq b]
    (C : Matrix b c ℝ) (h : ∀ i, (C*Cᵀ) i i = 1) :
    (∑ s : b → Bool, ((Fintype.card (b → Bool) : ℝ)⁻¹) •
      (signedRows C s * (signedRows C s)ᵀ)) = 1 := by
  ext i j
  have hs (s : b → Bool) :
      (signedRows C s * (signedRows C s)ᵀ) i j =
        (signBit s i * signBit s j) * (C*Cᵀ) i j := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply, signedRows, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro t _
    ring
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, hs]
  rw [← Finset.mul_sum, ← Finset.sum_mul, sign_sum]
  by_cases hij : i = j
  · subst j
    simp [h]
  · simp [hij]

theorem rank_cut_factors {L k : ℕ} (A : Mat L k)
    (h : ∀ ell id : ℕ, 1 ≤ ell → ell ≤ L → id < 2^ell →
      (∃ U : Matrix (InNode (L := L) (k := k) ell id) (Fin k) ℝ,
        ∃ W : Matrix (Fin k) (OutNode (L := L) (k := k) ell id) ℝ, offRow A ell id = U * W) ∧
      (∃ V : Matrix (Fin k) (InNode (L := L) (k := k) ell id) ℝ,
        ∃ W : Matrix (OutNode (L := L) (k := k) ell id) (Fin k) ℝ, offCol A ell id = W * V)) :
    IsHSS A := by
  classical
  intro ell id hl hu hi
  obtain ⟨⟨U,W,hrow⟩,⟨V,Z,hcol⟩⟩ := h ell id hl hu hi
  rw [hrow,hcol]
  have hU : U.rank ≤ k := (Matrix.rank_le_card_width U).trans_eq (Fintype.card_fin k)
  refine ⟨(Matrix.rank_mul_le_left U W).trans hU, ?_⟩
  have hr : (Vᵀ).rank ≤ k := (Matrix.rank_le_card_width Vᵀ).trans_eq (Fintype.card_fin k)
  rw [Matrix.rank_transpose] at hr
  exact (Matrix.rank_mul_le_right Z V).trans hr

end HSSApprox
