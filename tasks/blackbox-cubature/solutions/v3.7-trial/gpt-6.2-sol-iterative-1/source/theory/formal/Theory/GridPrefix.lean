import Mathlib.Algebra.Field.GeomSum
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators
open Finset

namespace Cubature.Grid

private theorem geometric_tail_bound {z : ℝ} (hz : 1 < z) (L : ℕ) :
    (∑ k ∈ range (L+1), z^k) ≤ z^L/(1-z⁻¹) := by
  have h0 : 0 < z := zero_lt_one.trans hz
  have h1 : 0 < z-1 := sub_pos.mpr hz
  have hi : z⁻¹ < 1 := inv_lt_one_of_one_lt₀ hz
  have h2 : 0 < 1-z⁻¹ := sub_pos.mpr hi
  rw [geom_sum_eq hz.ne']
  calc
    _ ≤ z^(L+1)/(z-1) := div_le_div_of_nonneg_right (sub_le_self _ zero_le_one) h1.le
    _ = _ := by
      rw [pow_succ]
      field_simp [h0.ne', h1.ne', h2.ne']

/-- Combine the errors of aligned base-`b` blocks without an independence assumption. -/
theorem geometric_block_aggregation {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {b budget : ℝ} (hb : 1 < b) {L : ℕ} (hsize : b^L ≤ budget)
    (digits : ℕ → ℕ) (hdigit : ∀ k ≤ L, (digits k : ℝ) ≤ b-1)
    (errors : ℕ → ℕ → E) {D r : ℝ} (hD : 0 ≤ D) (hr : r < 1)
    (hs : ∀ k ≤ L, ∀ j < digits k, ‖errors k j‖ ≤ D/(b^k)^r) :
    ‖∑ k ∈ range (L+1), ∑ j ∈ range (digits k), (b^k/budget) • errors k j‖ ≤
      (D*(b-1)/(1-(b^(1-r))⁻¹))/budget^r := by
  have hb0 : 0 < b := zero_lt_one.trans hb
  have hB : 0 < budget := (pow_pos hb0 _).trans_le hsize
  have ha : 0 < 1-r := sub_pos.mpr hr
  let z := b^(1-r)
  have hz : 1 < z := Real.one_lt_rpow hb ha
  have hz0 : 0 < z := zero_lt_one.trans hz
  have hzden : 0 ≤ 1-z⁻¹ := (sub_pos.mpr (inv_lt_one_of_one_lt₀ hz)).le
  have hterm (k j : ℕ) (hk : k ∈ range (L+1)) (hj : j ∈ range (digits k)) :
      ‖(b^k/budget) • errors k j‖ ≤ (D/budget)*z^k := by
    have hn : 0 < b^k := pow_pos hb0 _
    have hpow : (b^k)^(1-r) = z^k := by
      dsimp [z]
      rw [← Real.rpow_natCast_mul hb0.le, mul_comm (k : ℝ), Real.rpow_mul hb0.le,
        Real.rpow_natCast]
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hn.le hB.le)]
    calc
      _ ≤ (b^k/budget)*(D/(b^k)^r) :=
        mul_le_mul_of_nonneg_left
          (hs k (Nat.le_of_lt_succ (mem_range.mp hk)) j (mem_range.mp hj)) (by positivity)
      _ = (D/budget)*((b^k)^(1-r)) := by
        rw [Real.rpow_sub hn, Real.rpow_one]
        ring
      _ = _ := by rw [hpow]
  have hmax : z^L ≤ budget^(1-r) := by
    dsimp [z]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hb0.le, mul_comm (1-r),
      Real.rpow_natCast_mul hb0.le]
    exact Real.rpow_le_rpow (pow_nonneg hb0.le _) hsize ha.le
  calc
    _ ≤ ∑ k ∈ range (L+1), ∑ j ∈ range (digits k), ‖(b^k/budget) • errors k j‖ :=
      (norm_sum_le _ _).trans (Finset.sum_le_sum fun _ _ => norm_sum_le _ _)
    _ ≤ ∑ k ∈ range (L+1), ∑ _j ∈ range (digits k), (D/budget)*z^k :=
      Finset.sum_le_sum fun k hk => Finset.sum_le_sum fun j hj => hterm k j hk hj
    _ = (D/budget) * ∑ k ∈ range (L+1), (digits k : ℝ)*z^k := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      simp [nsmul_eq_mul, mul_left_comm]
    _ ≤ (D/budget)*(b-1)*(∑ k ∈ range (L+1), z^k) := by
      have hc : (∑ k ∈ range (L+1), (digits k : ℝ)*z^k) ≤
          (b-1)*(∑ k ∈ range (L+1), z^k) := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun k hk =>
          mul_le_mul_of_nonneg_right (hdigit k (Nat.le_of_lt_succ (mem_range.mp hk)))
            (pow_nonneg hz0.le k)
      simpa only [mul_assoc] using mul_le_mul_of_nonneg_left hc (div_nonneg hD hB.le)
    _ ≤ (D/budget)*(b-1)*(budget^(1-r)/(1-z⁻¹)) := by
      exact mul_le_mul_of_nonneg_left
        (geometric_tail_bound hz L |>.trans (div_le_div_of_nonneg_right hmax hzden))
        (by positivity)
    _ = _ := by
      rw [Real.rpow_sub hB, Real.rpow_one]
      change D/budget*(b-1)*( (budget/budget^r) / (1-z⁻¹)) =
        (D*(b-1)/(1-z⁻¹))/budget^r
      have hp : 0 < budget^r := Real.rpow_pos_of_pos hB _
      field_simp [hB.ne', hp.ne', (ne_of_gt (sub_pos.mpr (inv_lt_one_of_one_lt₀ hz)))]
      <;> ring

end Cubature.Grid
