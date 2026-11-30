import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# Definitions

* `Cubature.stdNormalPDF`: the standard normal density `ρ(t) = exp(-t²/2) / √(2π)`.
* `Cubature.preintKink`: preintegration of the kink `max(φ, 0)` of a function `φ : ℝ × ℝ → ℝ` with
  respect to its first ("vertical") coordinate against `ρ`:
  `preintKink φ y = ∫_ℝ max(φ(t, y), 0) ρ(t) dt`.
-/

namespace Cubature

/-- The standard normal density `ρ(t) = exp(-t²/2) / √(2π)`. -/
noncomputable def stdNormalPDF (t : ℝ) : ℝ :=
  Real.exp (-t ^ 2 / 2) / Real.sqrt (2 * Real.pi)

/-- Preintegration of the kink `max(φ, 0)` along the first coordinate `t` (the preintegration
variable), as a function of the second coordinate `y`:
`preintKink φ y = ∫_ℝ max(φ(t, y), 0) ρ(t) dt`. -/
noncomputable def preintKink (φ : ℝ × ℝ → ℝ) (y : ℝ) : ℝ :=
  ∫ t, max (φ (t, y)) 0 * stdNormalPDF t

end Cubature
