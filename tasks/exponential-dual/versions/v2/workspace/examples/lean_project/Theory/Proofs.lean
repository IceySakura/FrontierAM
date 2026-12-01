import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Proofs

Every statement of `Theory/Statements.lean`, with the same name and type, and a complete proof (no `sorry`, no new
axioms). Helper lemmas and other submission modules may be used; `Theory.Statements` may not be imported.
-/

namespace LanczosExp

theorem exp_zero_example : Real.exp 0 = 1 := by
  simp

end LanczosExp
