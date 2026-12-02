import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Statements for the exponential Lanczos bound

The full matrix calculation reduces the proof to the following analytic
Duhamel estimate. `q` is the coupling term and `z` is the tail of the full
Krylov representation, which is exactly the best approximation error. The
statement is kept free of matrix-specific notation so the comparator checks the
norm and integration step without relying on unproved spectral-calculus glue.
-/

open MeasureTheory
open scoped Interval

namespace LanczosExp

noncomputable section

/-- The norm of a Duhamel integral is bounded by the integral of its
pointwise norm. This is the analytic core of the improved exponential bound. -/
theorem duhamel_norm_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (d : E) (q z : ℝ → E) (beta t : ℝ)
    (ht : 0 ≤ t)
    (hd : d = ∫ s in (0 : ℝ)..t, q s)
    (hz : IntervalIntegrable (fun s => ‖z s‖) volume 0 t)
    (hq : ∀ᵐ s ∂volume, s ∈ Set.Ioc (0 : ℝ) t → ‖q s‖ ≤ beta * ‖z s‖) :
    ‖d‖ ≤ beta * ∫ s in (0 : ℝ)..t, ‖z s‖ := by
  rw [hd]
  calc
    ‖∫ s in (0 : ℝ)..t, q s‖
        ≤ ∫ s in (0 : ℝ)..t, beta * ‖z s‖ :=
      intervalIntegral.norm_integral_le_of_norm_le ht hq (hz.const_mul beta)
    _ = beta * ∫ s in (0 : ℝ)..t, ‖z s‖ := by
      rw [intervalIntegral.integral_const_mul]

/-- Adding the orthogonal tail costs exactly its norm. -/
theorem add_tail_norm_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (d z : E) (beta : ℝ) (integralError : ℝ)
    (hd : ‖d‖ ≤ beta * integralError) :
    ‖d + z‖ ≤ ‖z‖ + beta * integralError := by
  have htriangle := norm_add_le d z
  nlinarith

/-- Conditional analytic form of the paper's main bound after the block-ODE
reduction. In the human proof, `d` is the coupled first-block error, `z` is the
orthogonal optimal Krylov tail, `q` is the Duhamel integrand, and `beta` is the
Lanczos off-diagonal coupling. -/
theorem exponential_duhamel_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (d : E) (z q : ℝ → E) (beta t : ℝ)
    (ht : 0 ≤ t)
    (hd : d = ∫ s in (0 : ℝ)..t, q s)
    (hz : IntervalIntegrable (fun s => ‖z s‖) volume 0 t)
    (hq : ∀ᵐ s ∂volume, s ∈ Set.Ioc (0 : ℝ) t → ‖q s‖ ≤ beta * ‖z s‖) :
    ‖d + z t‖ ≤ ‖z t‖ + beta * ∫ s in (0 : ℝ)..t, ‖z s‖ := by
  sorry

end

end LanczosExp
