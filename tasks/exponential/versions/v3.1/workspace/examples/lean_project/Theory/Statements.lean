import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Statement layer

The formal statements of the results claimed in `THEORY.md`, each with the proof `sorry`. Reviewers read this file
(and the submission modules it imports, such as shared definitions of the Krylov space and of the Lanczos-FA iterate)
to decide whether each statement says what `THEORY.md` claims. Published results that Mathlib lacks may enter a
statement as explicit hypotheses, with the source in a comment; no `axiom`. `Theory/Proofs.lean` repeats every
statement verbatim with its proof and must not import this file. The entry below only shows the layout; replace it.
-/

namespace LanczosExp

/-- Example only: `exp 0 = 1`. -/
theorem exp_zero_example : Real.exp 0 = 1 := by
  sorry

end LanczosExp
