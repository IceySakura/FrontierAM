import Theory.Transport
import Theory.SharpDefinition
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace LanczosExp
noncomputable section

private lemma line_mem {n : ℕ} (A : Mat (Fin n)) (b z : Fin n → ℝ) :
    z ∈ krylov A b 1 ↔ ∃ c : ℝ, c • b = z := by
  have h : {v : Fin n → ℝ | ∃ j < (1 : ℕ), v = A ^ j *ᵥ b} = {b} := by
    ext v
    simp only [Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨j, hj, rfl⟩
      have h0 : j = 0 := by omega
      simp [h0]
    · rintro rfl
      exact ⟨0, by omega, by simp⟩
  rw [krylov, h, Submodule.mem_span_singleton]

lemma twoPoint_properties {S : ℝ} (hS : 0 ≤ S) :
    (twoPoint S).PosSemidef ∧ opNorm (twoPoint S) = S := by
  unfold twoPoint
  constructor
  · apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
    · exact Matrix.isHermitian_iff_isSymm.mpr (Matrix.isSymm_diagonal _)
    · intro v
      simp only [dotProduct, Matrix.mulVec_diagonal, Pi.mul_apply, Pi.star_apply, star_trivial]
      refine Finset.sum_nonneg fun i _ => ?_
      have hd : 0 ≤ (if i = (0 : Fin 2) then 0 else S) := by split_ifs <;> simp [hS]
      rw [mul_left_comm]
      exact mul_nonneg hd (mul_self_nonneg _)
  · rw [opNorm, Matrix.l2_opNorm_toEuclideanCLM, Matrix.l2_opNorm_diagonal]
    let d (i : Fin 2) : ℝ := if i = 0 then 0 else S
    change ‖d‖ = S
    refine le_antisymm ((pi_norm_le_iff_of_nonneg hS).mpr fun i => ?_) ?_
    · by_cases hi : i = 0 <;> simp [d, hi, hS, abs_of_nonneg hS]
    · have h := norm_le_pi_norm d (1 : Fin 2)
      simpa [d, Real.norm_of_nonneg hS] using h

lemma twoPoint_lower (S : ℝ) (hS : 0 < S) :
    ∃ b w : Fin 2 → ℝ,
      norm2 b = 1 ∧ w ∈ krylov (twoPoint S) b 1 ∧
      (∀ z ∈ krylov (twoPoint S) b 1,
        norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ≤ norm2 (flow (twoPoint S) (-1) *ᵥ b - z)) ∧
      0 < norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ∧
      (1 - Real.exp (-(1/2 : ℝ))) * Real.sqrt (1+S) * norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ≤
        norm2 (flow (twoPoint S) (-1) *ᵥ b - oneStep (twoPoint S) b) := by
  let ε : ℝ := if 1 ≤ S then 1/(2*S) else 1/2
  have he : 0 < ε := by
    dsimp only [ε]
    split_ifs <;> positivity
  have he' : ε < 1 := by
    dsimp only [ε]
    split_ifs with h
    · exact (div_lt_one (by positivity)).mpr (by linarith)
    · norm_num
  let a := Real.sqrt (1-ε)
  let c := Real.sqrt ε
  let d := Real.exp (-S)
  have ha : 0 < a := Real.sqrt_pos.2 (sub_pos.mpr he')
  have hc : 0 < c := Real.sqrt_pos.2 he
  have ha2 : a^2 = 1-ε := Real.sq_sqrt (sub_nonneg.mpr he'.le)
  have hc2 : c^2 = ε := Real.sq_sqrt he.le
  have hd0 : 0 < d := Real.exp_pos _
  have hd1 : d < 1 := Real.exp_lt_one_iff.mpr (neg_neg_of_pos hS)
  let b (i : Fin 2) := if i = 0 then a else c
  have b0 : b 0 = a := by simp [b]
  have b1 : b 1 = c := by simp [b]
  let A := twoPoint S
  let x := flow A (-1) *ᵥ b
  have x0 : x 0 = a := by
    simp [x, A, twoPoint, flow, ← Matrix.diagonal_smul, Matrix.exp_diagonal, Matrix.mulVec_diagonal,
      ← Real.exp_eq_exp_ℝ, b0]
  have x1 : x 1 = d*c := by
    simp [x, A, twoPoint, flow, ← Matrix.diagonal_smul, Matrix.exp_diagonal, Matrix.mulVec_diagonal,
      ← Real.exp_eq_exp_ℝ, b1, d]
  have hRay : dotProduct b (A *ᵥ b) = S*ε := by
    have e : c*c = ε := by simpa only [pow_two] using hc2
    simp only [A, twoPoint, Matrix.mulVec_diagonal, dotProduct, Fin.sum_univ_two, Pi.mul_apply,
      if_pos rfl, ite_true, show (1 : Fin 2) ≠ 0 by decide, if_false,
      b0, b1, zero_mul, mul_zero, zero_add]
    rw [mul_comm c, mul_assoc, e]
  have hUnitSq : sqNorm b = 1 := by
    rw [sqNorm, Fin.sum_univ_two, b0, b1, ha2, hc2]
    ring
  have hOne : oneStep A b = (Real.exp (-(S*ε))) • b := by
    rw [oneStep, hRay, ← sqNorm_eq_dot, hUnitSq, div_one]
  let α := (1-ε)+ε*d
  let w := α • b
  let tail := (1-d)*a*c
  have hTail : 0 < tail := mul_pos (mul_pos (sub_pos.mpr hd1) ha) hc
  have hPolynomial (z : ℝ) : sqNorm (x - z • b) = (1-ε)*(1-z)^2 + ε*(d-z)^2 := by
    have e0 : a - z*a = (1-z)*a := by ring
    have e1 : d*c - z*c = (d-z)*c := by ring
    simp only [sqNorm, Fin.sum_univ_two, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      b0, b1, x0, x1, e0, e1, mul_pow, ha2, hc2]
    ring
  have hPolyTail : (1-ε)*(1-α)^2 + ε*(d-α)^2 = tail^2 := by
    dsimp only [α, tail]
    rw [mul_pow, mul_pow, ha2, hc2]
    ring
  have hBest (z : ℝ) : tail ≤ norm2 (x - z • b) := by
    have h := hPolynomial z
    rw [norm2, ← Real.sqrt_sq hTail.le]
    apply Real.sqrt_le_sqrt
    calc
      tail^2 ≤ tail^2 + (z-α)^2 := by nlinarith [sq_nonneg (z-α)]
      _ = _ := by rw [h, ← hPolyTail]; dsimp only [α]; ring
  have hBestEq : norm2 (x - w) = tail := by
    change Real.sqrt (sqNorm (x - α • b)) = tail
    rw [hPolynomial, hPolyTail, Real.sqrt_sq hTail.le]
  have hest0 (z : ℝ) (hz : z ≤ 1) : a*(1-z) ≤ norm2 (x - z • b) := by
    rw [norm2, ← Real.sqrt_sq (mul_nonneg ha.le (sub_nonneg.mpr hz))]
    apply Real.sqrt_le_sqrt
    rw [hPolynomial, mul_pow, ha2]
    linarith only [mul_nonneg he.le (sq_nonneg (d-z))]
  refine ⟨b, w, by simp [norm2, hUnitSq], (line_mem A b w).mpr ⟨α, rfl⟩, ?_, ?_, ?_⟩
  · intro z hz
    obtain ⟨z', rfl⟩ := (line_mem A b z).mp hz
    rw [show flow (twoPoint S) (-1) *ᵥ b = x from rfl, hBestEq]
    exact hBest z'
  · change 0 < norm2 (x - w)
    rwa [hBestEq]
  · change _ * _ * norm2 (x - w) ≤ norm2 (x - oneStep A b)
    rw [hBestEq, hOne]
    have hC : 0 ≤ 1 - Real.exp (-(1/2:ℝ)) :=
      sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by norm_num))
    by_cases hS' : 1 ≤ S
    · have hmul : S*ε = 1/2 := by
        dsimp only [ε]
        rw [if_pos hS']
        field_simp
      rw [hmul]
      have hf : Real.sqrt (1+S) * c ≤ 1 := by
        change Real.sqrt (1+S) * Real.sqrt ε ≤ 1
        rw [← Real.sqrt_mul (by linarith : 0 ≤ 1+S)]
        refine (Real.sqrt_le_sqrt ?_).trans_eq Real.sqrt_one
        dsimp only [ε]
        rw [if_pos hS', ← mul_div_assoc, mul_one]
        exact (div_le_one (by positivity)).mpr (by linarith)
      have hdU : 1-d ≤ 1 := by linarith only [hd0]
      have haux : (Real.sqrt (1+S) * c) * (1-d) ≤ 1 :=
        (mul_le_mul hf hdU (sub_nonneg.mpr hd1.le) zero_le_one).trans_eq (by ring)
      calc
        _ = (a*(1-Real.exp (-(1/2:ℝ)))) * ((Real.sqrt (1+S)*c)*(1-d)) := by dsimp [tail]; ring
        _ ≤ (a*(1-Real.exp (-(1/2:ℝ)))) * 1 := mul_le_mul_of_nonneg_left haux (mul_nonneg ha.le hC)
        _ ≤ _ := by
          simpa only [mul_one] using hest0 (Real.exp (-(1/2:ℝ)))
            (Real.exp_le_one_iff.mpr (by norm_num))
    · have hroot : Real.sqrt (1+S) ≤ 2 :=
        (Real.sqrt_le_sqrt (show 1+S ≤ (4:ℝ) by linarith)).trans_eq
          (by rw [show (4:ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num : (0:ℝ) ≤ 2)])
      have hC' : 1-Real.exp (-(1/2:ℝ)) ≤ 1/2 := by
        linarith [Real.add_one_le_exp (-(1/2:ℝ))]
      have h : (1-Real.exp (-(1/2:ℝ)))*Real.sqrt (1+S) ≤ 1 := by
        have ht := mul_le_mul hC' hroot (Real.sqrt_nonneg _) (by norm_num : (0:ℝ) ≤ 1/2)
        norm_num at ht ⊢
        exact ht
      have ht : (1-Real.exp (-(1/2:ℝ)))*Real.sqrt (1+S)*tail ≤ tail := by
        simpa only [one_mul] using mul_le_mul_of_nonneg_right h hTail.le
      exact ht.trans (hBest (Real.exp (-(S*ε))))

end
end LanczosExp
