import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Proofs for the exponential Lanczos bound

These proofs formalize the analytic Duhamel estimate and the final triangle
step used in `THEORY.md`.
-/

open MeasureTheory
open scoped Interval

namespace LanczosExp

noncomputable section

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

theorem add_tail_norm_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (d z : E) (beta : ℝ) (integralError : ℝ)
    (hd : ‖d‖ ≤ beta * integralError) :
    ‖d + z‖ ≤ ‖z‖ + beta * integralError := by
  have htriangle := norm_add_le d z
  nlinarith

theorem exponential_duhamel_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (d : E) (z q : ℝ → E) (beta t : ℝ)
    (ht : 0 ≤ t)
    (hd : d = ∫ s in (0 : ℝ)..t, q s)
    (hz : IntervalIntegrable (fun s => ‖z s‖) volume 0 t)
    (hq : ∀ᵐ s ∂volume, s ∈ Set.Ioc (0 : ℝ) t → ‖q s‖ ≤ beta * ‖z s‖) :
    ‖d + z t‖ ≤ ‖z t‖ + beta * ∫ s in (0 : ℝ)..t, ‖z s‖ := by
  have hd_beta : ‖d‖ ≤ beta * ∫ s in (0 : ℝ)..t, ‖z s‖ :=
    duhamel_norm_bound d q z beta t ht hd hz hq
  exact add_tail_norm_bound d (z t) beta (∫ s in (0 : ℝ)..t, ‖z s‖) hd_beta

end

end LanczosExp
