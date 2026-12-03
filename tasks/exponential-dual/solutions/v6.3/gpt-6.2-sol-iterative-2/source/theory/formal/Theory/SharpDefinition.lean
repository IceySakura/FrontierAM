import Theory.Definitions
import Mathlib.LinearAlgebra.Matrix.PosDef

open scoped Matrix

namespace LanczosExp

def twoPoint (S : ℝ) : Mat (Fin 2) :=
  Matrix.diagonal (fun i => if i = 0 then 0 else S)

/-- The 1-by-1 compression, at time one. -/
noncomputable def oneStep {n : ℕ} (A : Mat (Fin n)) (b : Fin n → ℝ) : Fin n → ℝ :=
  Real.exp (-(dotProduct b (A *ᵥ b) / dotProduct b b)) • b

end LanczosExp
