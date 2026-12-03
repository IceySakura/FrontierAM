import Mathlib

/-!
# Statements

This file states the integrated comparison core for the source term
`t * phi_1(-t A) b`.  The pointwise hypothesis is the published
Druskin--Greenbaum--Knizhnerman estimate (SIAM J. Sci. Comput. 19 (1998),
equation (45)).  The theorem below performs the new integration step and does
not import the proof module.
-/

noncomputable section

open MeasureTheory intervalIntegral

namespace LanczosExp

/--
If the Lanczos error for every exponential `exp (-s A) b`, `0 ≤ s ≤ t`, is
bounded by `3 * M^2 * s^2 * D`, then the error of the integrated source term
has the sharper coefficient `M^2 * t^3 * D`.

In the intended instantiation, `F s = exp (-s A) b`,
`G s = lan_k (exp (-s .))`, `phiExact = t * phi_1 (-t A) b`, and
`phiLan = t * lan_k (phi_1 (-t .))`.  The two equality hypotheses record the
semigroup identity `t * phi_1 (-t A) b = ∫_0^t exp (-s A) b ds` and linearity
of finite-dimensional Lanczos-FA.
-/
theorem phi1_integrated_comparison
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {F G : ℝ → E} {phiExact phiLan : E} {M t D : ℝ}
    (ht : 0 ≤ t) (_hM : 0 ≤ M) (_hD : 0 ≤ D)
    (hFint : IntervalIntegrable F volume 0 t)
    (hGint : IntervalIntegrable G volume 0 t)
    (hDruskin : ∀ s ∈ Set.Icc 0 t,
      ‖F s - G s‖ ≤ 3 * M ^ 2 * s ^ 2 * D)
    (hExact : phiExact = ∫ s in (0 : ℝ)..t, F s)
    (hLan : phiLan = ∫ s in (0 : ℝ)..t, G s) :
    ‖phiExact - phiLan‖ ≤ M ^ 2 * t ^ 3 * D := by
  sorry

/--
Combining the homogeneous exponential estimate with
`phi1_integrated_comparison` by the triangle inequality gives the stated
comparison for the full operator `exp(-tA)b0 + t phi_1(-tA)b1`.
-/
theorem combined_operator_comparison
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {exact0 lan0 exact1 lan1 exactTotal lanTotal : E} {M t D0 D1 : ℝ}
    (hExp : ‖exact0 - lan0‖ ≤ 3 * M ^ 2 * t ^ 2 * D0)
    (hPhi : ‖exact1 - lan1‖ ≤ M ^ 2 * t ^ 3 * D1)
    (hExact : exactTotal = exact0 + exact1)
    (hLan : lanTotal = lan0 + lan1) :
    ‖exactTotal - lanTotal‖
      ≤ 3 * M ^ 2 * t ^ 2 * D0 + M ^ 2 * t ^ 3 * D1 := by
  sorry

end LanczosExp
