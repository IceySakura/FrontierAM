import Theory.Run

open scoped BigOperators Matrix
open MeasureTheory

namespace HSSApprox

def stageLoss {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) (e : ℕ) : ℝ :=
  frobSq (diff P e * offThrough A e)

def TrialIntegrable {L k : ℕ} {A : HMat L k}
    (R : (x : Draw L k) → CodedTrial A x) : Prop :=
  (∀ o : Orient, ∀ e ∈ Finset.Icc 1 L,
    Integrable (fun x => stageLoss ((R x).basis o).proj (orientMatrix A o) e) (drawing L k)) ∧
  Integrable (fun x => frobSq (A - (R x).prefit)) (drawing L k)

/-- The expectation of (6) after first conditioning on the finer levels.
This analytic estimate is established in THEORY.md, §§1--3. -/
def CutMoments {L k : ℕ} {A : HMat L k}
    (R : (x : Draw L k) → CodedTrial A x) : Prop :=
  ∀ C : HMat L k, IsHSS L k C → ∀ o : Orient, ∀ e ∈ Finset.Icc 1 L,
    (∫ x, stageLoss ((R x).basis o).proj (orientMatrix A o) e ∂drawing L k) ≤
      localConstant * frobSq (offThrough (orientMatrix (A-C) o) e)

/-- Equation (9), followed by orthogonality of the row fits and
`d/(s-d-1) ≤ 1`; integrated over both the basis and fitting draws. -/
def FitMoments {L k : ℕ} {A : HMat L k}
    (R : (x : Draw L k) → CodedTrial A x) : Prop :=
  (∫ x, frobSq (A - (R x).prefit) ∂drawing L k) ≤
    2 * ∫ x, frobSq (rowResidual ((R x).basis 1).proj Aᵀ) ∂drawing L k

theorem local_constant_pos : 0 < localConstant := by
  norm_num [localConstant]

theorem expected_row_loss {L k : ℕ} {A : HMat L k}
    (R : (x : Draw L k) → CodedTrial A x)
    (hi : TrialIntegrable R) (hm : CutMoments R) (C : HMat L k) (hC : IsHSS L k C)
    (o : Orient) :
    (∫ x, frobSq (rowResidual ((R x).basis o).proj (orientMatrix A o)) ∂drawing L k) ≤
      localConstant * (L : ℝ) * frobSq (A-C) := by
  simp_rw [nested_projection_identity]
  change (∫ x, ∑ e ∈ Finset.Icc 1 L,
      stageLoss ((R x).basis o).proj (orientMatrix A o) e ∂drawing L k) ≤ _
  rw [integral_finsetSum _ (hi.1 o)]
  calc
    _ ≤ ∑ e ∈ Finset.Icc 1 L, localConstant * frobSq (A-C) := by
      apply Finset.sum_le_sum
      intro e he
      apply (hm C hC o e he).trans
      apply mul_le_mul_of_nonneg_left _ local_constant_pos.le
      apply (offThrough_sq_le _ e).trans
      by_cases ho : o = 0
      · rw [orientMatrix, ite_eq_left ho]
      · rw [orientMatrix, ite_eq_right ho, sq_transpose]
    _ = _ := by
      rw [Finset.sum_const, Nat.card_Icc, add_tsub_cancel_right, nsmul_eq_mul]
      ring

theorem row_loss_integrable {L k : ℕ} {A : HMat L k}
    (R : (x : Draw L k) → CodedTrial A x) (hi : TrialIntegrable R) (o : Orient) :
    Integrable (fun x => frobSq (rowResidual ((R x).basis o).proj (orientMatrix A o))) (drawing L k) := by
  simp_rw [nested_projection_identity]
  exact integrable_finsetSum _ (hi.1 o)

theorem expected_output_from_moments {L k : ℕ} (hL : 1 ≤ L) (A : HMat L k)
    (R : (x : Draw L k) → CodedTrial A x)
    (hi : TrialIntegrable R) (hc : CutMoments R) (hf : FitMoments R) :
    (∫ x, frobSq (A - (R x).output) ∂drawing L k) ≤
      3 * localConstant * (L : ℝ) * optSq A := by
  have hr0 : Integrable (fun x => frobSq (rowResidual ((R x).basis 0).proj A)) (drawing L k) := by
    simpa [orientMatrix] using row_loss_integrable R hi 0
  have hp : 0 < 3 * localConstant * (L : ℝ) := by
    have hn : 0 < L := by omega
    have hl : (0:ℝ) < (L:ℝ) := by exact_mod_cast hn
    exact mul_pos (mul_pos (by norm_num) local_constant_pos) hl
  have hcAll (C : HMat L k) (hC : IsHSS L k C) :
      (∫ x, frobSq (A - (R x).output) ∂drawing L k) ≤
        3 * localConstant * (L : ℝ) * frobSq (A-C) := by
    have hR := expected_row_loss R hi hc C hC 0
    have hT := expected_row_loss R hi hc C hC 1
    simp [orientMatrix] at hR
    have hne : (1 : Orient) ≠ 0 := by decide
    simp only [orientMatrix, ite_eq_right hne] at hT
    calc
      _ ≤ ∫ x, (frobSq (rowResidual ((R x).basis 0).proj A) +
          frobSq (A - (R x).prefit)) ∂drawing L k := by
        apply integral_mono_of_nonneg (ae_of_all _ fun x => sq_nonnegative _)
          (hr0.add hi.2)
        apply ae_of_all
        intro x
        change frobSq (A-(R x).output) ≤ _
        rw [CodedTrial.output, (R x).assemble_spec]
        exact loss_fit_bound _ A (R x).prefit
      _ ≤ _ := by
        rw [integral_add hr0 hi.2]
        unfold FitMoments at hf
        linarith
  rw [mul_comm _ (optSq A)]
  apply (div_le_iff₀ hp).mp
  change (∫ x, frobSq (A - (R x).output) ∂drawing L k) / _ ≤ sInf _
  apply le_csInf
  · exact ⟨frobSq (A-0), 0, zero_in_class L k, rfl⟩
  · intro z hz
    obtain ⟨C, hC, rfl⟩ := hz
    exact (div_le_iff₀ hp).2 (by simpa only [mul_comm (frobSq (A-C))] using hcAll C hC)

theorem count_exact {L k : ℕ} (hL : 1 ≤ L) (hk : 1 ≤ k) :
    columns L k = 258*k*L+4*k+2 ∧ columns L k ≤ 264*k*L := by
  unfold columns pWidth tWidth fitWidth pathDim
  constructor
  · ring
  · have h₁ : k ≤ k*L := Nat.le_mul_of_pos_right _ (by omega)
    have h₂ : 1 ≤ k*L := hk.trans h₁
    nlinarith

end HSSApprox
