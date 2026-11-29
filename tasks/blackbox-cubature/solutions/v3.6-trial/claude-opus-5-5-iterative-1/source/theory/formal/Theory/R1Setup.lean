import Theory.Defs

/-!
# R1: the counterexample (definitions only)

`m = r_j ≥ 1`. The profile `κ_m(t) = t + (max t 0)^(m+1)` is `C^m` but not `C^{m+1}` at `0`, strictly increasing
with `κ_m' ≥ 1`, and a bijection of `ℝ`; `ξ_m = κ_m⁻¹`.
`θ ≡ 1`, `φ(x) = κ_m(x_j) - ∑_{k ≠ j} x_k`, implicit function `ψ(y) = ξ_m(∑_k y_k)`.
-/

namespace Cubature.R1

open ProbabilityTheory

/-- The standard Gaussian density. -/
noncomputable abbrev ρ : ℝ → ℝ := gaussianPDFReal 0 1

/-- The one-dimensional profile `κ_m(t) = t + (max t 0)^(m+1)`. -/
noncomputable def κ (m : ℕ) (t : ℝ) : ℝ := t + (max t 0) ^ (m + 1)

/-- The inverse function `ξ_m = κ_m⁻¹` (`κ_m` is a bijection of `ℝ`, see `R1Kappa`). -/
noncomputable def ξ (m : ℕ) : ℝ → ℝ := Function.invFun (κ m)

/-- `θ ≡ 1`. -/
def θ (n : ℕ) : (Fin (n + 1) → ℝ) → ℝ := fun _ => 1

/-- `φ(x) = κ_m(x_j) - ∑_{k ≠ j} x_k`. -/
noncomputable def φ (n m : ℕ) (j : Fin (n + 1)) : (Fin (n + 1) → ℝ) → ℝ :=
  fun x => κ m (x j) - ∑ k : Fin n, x (j.succAbove k)

/-- The implicit function `ψ(y) = ξ_m(∑_k y_k)`: `φ(x_j, y) = 0 ↔ x_j = ψ(y)`. -/
noncomputable def ψimp (n m : ℕ) : (Fin n → ℝ) → ℝ := fun y => ξ m (∑ k, y k)

end Cubature.R1
