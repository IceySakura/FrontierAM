import Mathlib.Analysis.Calculus.Deriv.Shift
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Probability.Distributions.Gaussian.Real

namespace Cubature

open MeasureTheory
open scoped BigOperators

/-- The positive part raised to an integer power. -/
noncomputable def positivePower (m : ℕ) (t : ℝ) : ℝ := (max t 0) ^ m

/-- Vertical profile of the defining function, not the cutpoint. -/
noncomputable def verticalProfile (m : ℕ) (t : ℝ) : ℝ := t + positivePower m t

/-- The graph is transverse to the integration direction `t`. -/
noncomputable def jumpSurface (m : ℕ) {d : ℕ} (t : ℝ) (y : Fin d → ℝ) : ℝ :=
  verticalProfile m t - ∑ i, y i

/-- In a single coordinate space, `none` denotes the integration coordinate. -/
noncomputable def fullSurface (m : ℕ) {d : ℕ} (x : Option (Fin d) → ℝ) : ℝ :=
  jumpSurface m (x none) (fun i => x (some i))

/-- Product standard Gaussian in the displayed coordinates. -/
noncomputable def gaussianProduct (ι : Type) [Fintype ι] : Measure (ι → ℝ) :=
  Measure.pi (fun _ : ι => ProbabilityTheory.gaussianReal 0 1)

/-- Preintegrate the unit jump over the standard Gaussian in `t`. -/
noncomputable def preintegratedJump (m : ℕ) {d : ℕ} (y : Fin d → ℝ) : ℝ :=
  ∫ t, (if 0 < jumpSurface m t y then (1 : ℝ) else 0) ∂(ProbabilityTheory.gaussianReal 0 1)

/-- A scalar cutpoint for the quadratic Sobolev counterexample. -/
noncomputable def cuspCutpoint (s : ℝ) : ℝ := s + (max s 0) ^ (3 / 2 : ℝ)

/-- Exact Gaussian preintegration of the cusp example's unit jump. -/
noncomputable def preintegratedCusp (s : ℝ) : ℝ :=
  ∫ t, (if cuspCutpoint s < t then (1 : ℝ) else 0) ∂(ProbabilityTheory.gaussianReal 0 1)

/-- An ordered list `i :: is` stands for `D_i (D_is f)`.
The variation is `y + t e_i`, differentiated at zero. -/
noncomputable def partials {ι : Type} [DecidableEq ι] :
    List ι → ((ι → ℝ) → ℝ) → (ι → ℝ) → ℝ
  | [], f => f
  | i :: is, f => fun y => deriv (fun t : ℝ => partials is f (y + Pi.single i t)) 0

/-- Existence of a continuous classical derivative in the last operation.
Using `HasDerivAt` instead of just `Continuous (partials (i :: is) f)`
does not mistake the default value of `deriv` for a derivative. -/
def HasContinuousLastPartial {ι : Type} [DecidableEq ι] (i : ι) (is : List ι)
    (f : (ι → ℝ) → ℝ) : Prop :=
  ∃ g : (ι → ℝ) → ℝ, Continuous g ∧ ∀ y,
    HasDerivAt (fun t : ℝ => partials is f (y + Pi.single i t)) (g y) 0

end Cubature
