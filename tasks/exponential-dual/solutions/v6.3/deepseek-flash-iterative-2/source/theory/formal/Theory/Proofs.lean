import Mathlib

/-!
# Proofs

Complete proof of the integrated comparison theorem stated in
`Theory/Statements.lean`.
-/

noncomputable section

open MeasureTheory intervalIntegral

namespace LanczosExp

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
  subst phiExact
  subst phiLan
  rw [← intervalIntegral.integral_sub hFint hGint]
  calc
    ‖∫ s in (0 : ℝ)..t, F s - G s‖
        ≤ ∫ s in (0 : ℝ)..t, ‖F s - G s‖ :=
          intervalIntegral.norm_integral_le_integral_norm ht
    _ ≤ ∫ s in (0 : ℝ)..t, 3 * M ^ 2 * s ^ 2 * D := by
          apply intervalIntegral.integral_mono_on ht
          · exact (hFint.sub hGint).norm
          · exact (by
              fun_prop : Continuous fun s : ℝ => 3 * M ^ 2 * s ^ 2 * D).intervalIntegrable 0 t
          · intro s hs
            exact hDruskin s hs
    _ = M ^ 2 * t ^ 3 * D := by
          have hrewrite :
              (fun s : ℝ => 3 * M ^ 2 * s ^ 2 * D) =
                (fun s : ℝ => (3 * M ^ 2 * D) * s ^ 2) := by
            funext s
            ring
          rw [hrewrite, intervalIntegral.integral_const_mul]
          have hsquare : (∫ x in (0 : ℝ)..t, x ^ 2) = t ^ 3 / 3 := by
            rw [integral_pow]
            norm_num
          rw [hsquare]
          ring

theorem combined_operator_comparison
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {exact0 lan0 exact1 lan1 exactTotal lanTotal : E} {M t D0 D1 : ℝ}
    (hExp : ‖exact0 - lan0‖ ≤ 3 * M ^ 2 * t ^ 2 * D0)
    (hPhi : ‖exact1 - lan1‖ ≤ M ^ 2 * t ^ 3 * D1)
    (hExact : exactTotal = exact0 + exact1)
    (hLan : lanTotal = lan0 + lan1) :
    ‖exactTotal - lanTotal‖
      ≤ 3 * M ^ 2 * t ^ 2 * D0 + M ^ 2 * t ^ 3 * D1 := by
  subst exactTotal
  subst lanTotal
  calc
    ‖exact0 + exact1 - (lan0 + lan1)‖
        = ‖(exact0 - lan0) + (exact1 - lan1)‖ := by abel_nf
    _ ≤ ‖exact0 - lan0‖ + ‖exact1 - lan1‖ := norm_add_le _ _
    _ ≤ 3 * M ^ 2 * t ^ 2 * D0 + M ^ 2 * t ^ 3 * D1 :=
      add_le_add hExp hPhi

end LanczosExp
