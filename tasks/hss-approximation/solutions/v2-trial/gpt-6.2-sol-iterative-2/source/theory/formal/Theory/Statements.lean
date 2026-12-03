import Theory.Model

open scoped BigOperators Matrix ENNReal
open MeasureTheory ProbabilityTheory Classical

namespace HSSApprox

theorem basis_unit (x : Row 2) : dd (basis x) (basis x) = 1 := by
  sorry

theorem eliminate_null_response {s} (select : Probe s → Row s) (hselect : unitNull select)
    (X : InNode s) :
    dd (eliminate select X).omega (select X.omega) = 0 ∧
    dd (eliminate select X).y (select X.omega) =
      dd (eliminate select X).u (colMul X.y (select X.omega)) := by
  sorry

theorem eliminate_zero_transpose {s} (select : Probe s → Row s)
    (X : InNode s) (hz : X.z = 0) :
    (eliminate select X).v = coord 0 ∧
    (eliminate select X).y = rowMul (eliminate select X).u X.y := by
  sorry

theorem eliminate_axial {s} (select : Probe s → Row s) (X : InNode s)
    (hy : X.y = rows (X.y 0) 0) (hz : X.z = rows (X.z 0) 0) :
    (eliminate select X).u = coord 0 ∧ (eliminate select X).v = coord 0 ∧
    (eliminate select X).diagonal = 0 ∧
    (eliminate select X).omega = X.omega 0 ∧ (eliminate select X).psi = X.psi 0 ∧
    (eliminate select X).y = X.y 0 ∧ (eliminate select X).z = X.z 0 := by
  sorry

theorem opt_input (L : ℕ) (hL : 2 ≤ L) (η : ℝ) (hη : 0 ≤ η) (hη₁ : η ≤ 1) :
    optSq (input L η) = η ^ 2 := by
  sorry

theorem packet_discrepancy {s} (select : Probe s → Row s) (hn : unitNull select)
    (η : ℝ) (hη : 0 ≤ η) (hη₁ : η ≤ 1/128)
    (XI XJ WI WJ : Probe s) (hg : goodForward select η XI XJ WI WJ) :
    let P := packet select η XI XJ WI WJ
    ∃ p : Row s, dd p p = 1 ∧ dd P.omega p = 0 ∧ 1 / 32 ≤ |dd P.y p| := by
  sorry

theorem falseBlock_norm (L : ℕ) (hL : 2 ≤ L) {s} (select : Probe s → Row s)
    (η : ℝ) (XI XJ WI WJ : Probe s) (g : Row s) :
    let P := packet select η XI XJ WI WJ
    frobSq (falseBlock L select η XI XJ WI WJ g) = (crossCoeff P.omega P.y g) ^ 2 := by
  sorry

theorem reuse_far_risk (L s : ℕ) (hL : 2 ≤ L) (hs : 3 ≤ s)
    (select : Probe s → Row s) (hn : unitNull select) (hm : Measurable select)
    (η : ℝ) (hη : 0 < η) (hη₁ : η ≤ 1/128) :
    optSq (input L η) = η ^ 2 ∧
    ENNReal.ofReal (η / (2^32 * (s : ℝ)^2)) ≤ farRisk L s select η := by
  sorry

theorem depth_family (L s : ℕ) (hL : 2 ≤ L) (hs : 3 ≤ s)
    (select : Probe s → Row s) (hn : unitNull select) (hm : Measurable select) :
    let η := familyEta L s
    0 < optSq (input L η) ∧
    ENNReal.ofReal (((L : ℝ) + 1)^2 * optSq (input L η)) ≤ farRisk L s select η := by
  sorry

theorem root_coeff_matches {s : ℕ} (h y g : Row s)
    (hh : dd h h ≠ 0) (hd : dd h h * dd g g - (dd h g)^2 ≠ 0) :
    (rows y 0 * mp (rows h g)) 0 1 = crossCoeff h y g := by
  sorry

end HSSApprox
