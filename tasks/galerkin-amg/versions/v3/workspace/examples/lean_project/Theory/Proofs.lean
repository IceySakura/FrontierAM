/-
Solution module (statements + complete proofs, no `sorry`, no custom `axiom`, must NOT import Theory.Statements).
-/
import Mathlib.Data.Real.Basic

namespace GalerkinAMG

theorem energy_nonneg_example (x : ℝ) : 0 ≤ x ^ 2 := by
  exact sq_nonneg x

end GalerkinAMG
