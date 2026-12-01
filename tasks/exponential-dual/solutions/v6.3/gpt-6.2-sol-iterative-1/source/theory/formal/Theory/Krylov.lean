import Theory.Definitions
import Theory.Chain
import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho

/-! Orthogonalization of the cyclic powers, including exact termination. -/

namespace LanczosExp

open Matrix Set Submodule InnerProductSpace
open scoped Matrix InnerProductSpace

set_option linter.unusedSectionVars false

section

variable {ι : Type*} [Fintype ι] [DecidableEq ι] (G : Mat ι ι) (b : ι → ℝ)

theorem powers_zero : powers G b 0 = liftVec b := by simp [powers]

theorem powers_succ (j : ℕ) : powers G b (j+1) = op G (powers G b j) := by
  simp [powers, pow_succ']

theorem krylov_mono {i j : ℕ} (h : i ≤ j) : krylov G b i ≤ krylov G b j :=
  span_mono (image_mono (fun _ hi => lt_of_lt_of_le hi h))

theorem krylov_neg (k : ℕ) : krylov (-G) b k = krylov G b k := by
  have hup (H : Mat ι ι) : krylov (-H) b k ≤ krylov H b k := by
    apply span_le.mpr
    rintro _ ⟨j, hj, rfl⟩
    have h (i : ℕ) : powers (-H) b i = ((-1 : ℝ) ^ i) • powers H b i := by
      induction i with
      | zero => simp only [powers_zero, pow_zero, one_smul]
      | succ i ih =>
        rw [powers_succ, powers_succ, ih, map_smul, pow_succ, mul_smul, neg_one_smul]
        rw [show op (-H) = -(op H) from map_neg (toLpLin 2 2) H, LinearMap.neg_apply]
    rw [h j]
    exact (krylov H b k).smul_mem _ (subset_span ⟨j, hj, rfl⟩)
  exact le_antisymm (hup G) (by simpa only [neg_neg] using hup (-G))

theorem start_mem {k : ℕ} (hk : 0 < k) : liftVec b ∈ krylov G b k :=
  subset_span ⟨0, hk, powers_zero G b⟩

theorem op_into_succ {j : ℕ} {v : Eu ι} (hv : v ∈ krylov G b j) :
    op G v ∈ krylov G b (j+1) := by
  change v ∈ span ℝ (powers G b '' Iio j) at hv
  refine Submodule.span_induction ?_ ?_ ?_ ?_ hv
  · rintro _ ⟨i, hi, rfl⟩
    exact subset_span ⟨i+1, Nat.succ_lt_succ hi, powers_succ G b i⟩
  · simp
  · intro x y _ _ hx hy
    exact map_add (op G) x y ▸ add_mem hx hy
  · intro a x _ hx
    rw [map_smul]
    exact (krylov G b (j+1)).smul_mem _ hx

noncomputable def ortho (j : ℕ) : Eu ι := gramSchmidt ℝ (powers G b) j

noncomputable def unitOrtho (j : ℕ) : Eu ι := gramSchmidtNormed ℝ (powers G b) j

theorem ortho_zero : ortho G b 0 = liftVec b := by
  change gramSchmidt ℝ (powers G b) ⊥ = _
  rw [gramSchmidt_bot]
  exact powers_zero G b

theorem unitOrtho_norm (j : ℕ) (h : ortho G b j ≠ 0) :
    ‖unitOrtho G b j‖ = 1 := by
  apply gramSchmidtNormed_unit_length'
  exact smul_ne_zero (inv_ne_zero (norm_ne_zero_iff.mpr h)) h

theorem ortho_from_unit (j : ℕ) : ortho G b j = ‖ortho G b j‖ • unitOrtho G b j := by
  by_cases h : ortho G b j = 0
  · simp [h]
  · change ortho G b j = ‖ortho G b j‖ • (‖ortho G b j‖⁻¹ • ortho G b j)
    rw [smul_inv_smul₀ (norm_ne_zero_iff.mpr h)]

theorem ortho_remainder (j : ℕ) : powers G b j - ortho G b j ∈ krylov G b j := by
  unfold ortho
  rw [gramSchmidt_def]
  simp only [sub_sub_cancel]
  unfold krylov
  rw [← span_gramSchmidt_Iio]
  apply Submodule.sum_mem
  intro i hi
  rw [starProjection_singleton]
  exact (span ℝ _).smul_mem _ (subset_span ⟨i, Finset.mem_Iio.mp hi, rfl⟩)

theorem ortho_mem (j : ℕ) : ortho G b j ∈ krylov G b (j+1) := by
  change gramSchmidt ℝ (powers G b) j ∈ _
  apply Submodule.span_mono (image_mono (s := Iic j) ?_) (gramSchmidt_mem_span ℝ _ le_rfl)
  exact fun i hi => Nat.lt_succ_of_le hi

theorem unitOrtho_mem (j : ℕ) : unitOrtho G b j ∈ krylov G b (j+1) :=
  (krylov G b (j+1)).smul_mem _ (ortho_mem G b j)

theorem unitOrtho_orth (i : ℕ) {x : Eu ι} (hx : x ∈ krylov G b i) :
    ⟪unitOrtho G b i, x⟫_ℝ = 0 := by
  change x ∈ span ℝ (powers G b '' Iio i) at hx
  refine Submodule.span_induction ?_ ?_ ?_ ?_ hx
  · rintro _ ⟨j, hj, rfl⟩
    simp only [unitOrtho, gramSchmidtNormed, real_inner_smul_left,
      gramSchmidt_inv_triangular ℝ (powers G b) hj, mul_zero]
  · simp
  · intro x y _ _ hx hy
    simp [inner_add_right, hx, hy]
  · intro a x _ hx
    simp [real_inner_smul_right, hx]

theorem unitOrtho_inner {i j : ℕ} (h : ortho G b i ≠ 0) :
    ⟪unitOrtho G b i, unitOrtho G b j⟫_ℝ = if i = j then 1 else 0 := by
  rcases lt_trichotomy i j with hlt | rfl | hgt
  · rw [if_neg hlt.ne, real_inner_comm]
    exact unitOrtho_orth G b j (krylov_mono G b hlt (unitOrtho_mem G b i))
  · simp [real_inner_self_eq_norm_sq, unitOrtho_norm G b _ h]
  · rw [if_neg hgt.ne']
    exact unitOrtho_orth G b i (krylov_mono G b hgt (unitOrtho_mem G b j))

theorem ortho_has_zero : ∃ d, ortho G b d = 0 := by
  by_contra! hn
  let N := Fintype.card ι
  let v : Fin (N+1) → Eu ι := fun i => unitOrtho G b i.val
  have hv : Orthonormal ℝ v :=
    ⟨fun i => unitOrtho_norm G b _ (hn _), fun i j hij => by
      change ⟪unitOrtho G b i.val, unitOrtho G b j.val⟫_ℝ = _
      rw [unitOrtho_inner G b (hn _), if_neg (fun he => hij (Fin.ext he))]⟩
  have hh := hv.linearIndependent.fintype_card_le_finrank
  have hN : N+1 ≤ N := by simpa only [Fintype.card_fin, finrank_euclideanSpace] using hh
  omega

theorem ortho_breakdown {d : ℕ} (hd : ortho G b d = 0) :
    ∀ x ∈ krylov G b d, op G x ∈ krylov G b d := by
  have hp : powers G b d ∈ krylov G b d := by simpa [hd] using ortho_remainder G b d
  have heq : krylov G b (d+1) = krylov G b d := by
    apply le_antisymm _ (krylov_mono G b (Nat.le_succ _))
    apply span_le.mpr
    rintro _ ⟨i, hi, rfl⟩
    rcases (Nat.lt_succ_iff_lt_or_eq.mp hi) with hlt | rfl
    · exact subset_span ⟨i, hlt, rfl⟩
    · exact hp
  intro x hx
  rw [← heq]
  exact op_into_succ G b hx

theorem krylov_stabilizes {d : ℕ} (hd : ortho G b d = 0) {k : ℕ} (hk : d ≤ k) :
    krylov G b k = krylov G b d := by
  refine le_antisymm ?_ (krylov_mono G b hk)
  by_cases h0 : d = 0
  · subst d
    have hB : liftVec b = 0 := by simpa only [ortho_zero] using hd
    unfold krylov
    simp [powers, hB]
  · apply span_le.mpr
    rintro _ ⟨i, hi, rfl⟩
    induction i with
    | zero => rw [powers_zero]; exact start_mem G b (Nat.pos_of_ne_zero h0)
    | succ i ih => exact powers_succ G b i ▸ ortho_breakdown G b hd _ (ih (Nat.lt_of_succ_lt hi))

theorem ortho_edge {j : ℕ} (h₁ : ortho G b j ≠ 0) (h₂ : ortho G b (j+1) ≠ 0) :
    0 < ⟪unitOrtho G b (j+1), op G (unitOrtho G b j)⟫_ℝ := by
  let u := unitOrtho G b (j+1)
  have ht : op G (powers G b j - ortho G b j) ∈ krylov G b (j+1) :=
    op_into_succ G b (ortho_remainder G b j)
  have hh : ortho G b (j+1) - op G (ortho G b j) ∈ krylov G b (j+1) := by
    have h := sub_mem ht (ortho_remainder G b (j+1))
    rw [map_sub, ← powers_succ] at h
    convert h using 1
    abel
  have he := unitOrtho_orth G b (j+1) hh
  rw [inner_sub_right, sub_eq_zero] at he
  rw [ortho_from_unit G b j, map_smul, ortho_from_unit G b (j+1)] at he
  simp only [real_inner_smul_right, real_inner_self_eq_norm_sq, unitOrtho_norm G b _ h₂,
    one_pow, mul_one] at he
  exact pos_of_mul_pos_right (he ▸ norm_pos_iff.mpr h₂) (norm_nonneg _)

theorem matrix_inner (M : Mat ι ι) (v w : Eu ι) :
    ⟪v, op M w⟫_ℝ = v.ofLp ⬝ᵥ (M *ᵥ w.ofLp) := by
  simp [EuclideanSpace.inner_eq_star_dotProduct, Matrix.toLpLin_apply, star_trivial,
    dotProduct_comm]

theorem op_symmetric (hG : G.IsHermitian) (v w : Eu ι) :
    ⟪v, op G w⟫_ℝ = ⟪w, op G v⟫_ℝ := by
  rw [matrix_inner, matrix_inner, ← Matrix.dotProduct_transpose_mulVec]
  congr 2

end

end LanczosExp
