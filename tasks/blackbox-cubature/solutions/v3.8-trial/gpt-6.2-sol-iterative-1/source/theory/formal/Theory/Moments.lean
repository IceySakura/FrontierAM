import Theory.Net
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Constructions.Pi

namespace Cubature

open MeasureTheory
open scoped BigOperators ENNReal

variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι]

private theorem sum_over_blocks {n : ℕ} [DecidableEq ι] (a b : ι) (v : ℝ) :
    (∑ i : Fin n, ∑ j : Fin n,
      if a = b then (if i = j then (1 : ℝ) else v) else 0) =
    if a = b then (n : ℝ) * (1 + (n - 1 : ℕ) * v) else 0 := by
  classical
  by_cases hab : a = b
  · simp only [hab, if_true]
    have h (i : Fin n) : (∑ j : Fin n, if i = j then (1 : ℝ) else v) =
        1 + (n - 1 : ℕ) * v := by
      have hi : i ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ _
      rw [← Finset.add_sum_erase _ _ hi]
      rw [if_pos rfl]
      have hh (j : Fin n) (hj : j ∈ Finset.univ.erase i) : ¬i = j :=
        (Finset.ne_of_mem_erase hj).symm
      simp_rw [Finset.sum_congr rfl (fun j hj => if_neg (hh j hj))]
      simp [Finset.card_erase_of_mem hi]
    simp_rw [h]
    simp <;> ring
  · simp [hab]

/-- Second moment of the exact cubature error for a finite Haar polynomial.
`ψ a i` is Haar tag `a` at point `i`, and no tag is constant. The inputs are
one-point orthogonality and the two-point correlations, not an error bound. -/
theorem haar_polynomial_mse [DecidableEq ι] {μ : Measure Ω}
    {n : ℕ} (hn : 0 < n) (ψ : ι → Fin n → Ω → ℝ) (c ρ : ι → ℝ)
    (hI : ∀ a b i j, Integrable (fun x => ψ a i x * ψ b j x) μ)
    (hM : ∀ a b i j, (∫ x, ψ a i x * ψ b j x ∂μ) =
      if a = b then (if i = j then (1 : ℝ) else ρ a) else 0) :
    (∫ x, ((∑ a, c a * (∑ i, ψ a i x)) / (n : ℝ)) ^ 2 ∂μ) =
    (∑ a, c a ^ 2 * (1 + ((n : ℝ) - 1) * ρ a)) / (n : ℝ) := by
  classical
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hnsub : ((n-1 : ℕ) : ℝ) = (n : ℝ)-1 := by
    rw [Nat.cast_sub (by omega)]
    norm_num
  have hcross (a b : ι) :
      (∫ x, (∑ i, ψ a i x) * (∑ j, ψ b j x) ∂μ) =
      if a = b then (n : ℝ) * (1 + ((n : ℝ) - 1) * ρ a) else 0 := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [integral_finsetSum _ (fun i _ => integrable_finset_sum _ (fun j _ => hI a b i j))]
    simp_rw [integral_finsetSum _ (fun j _ => hI a b _ j), hM]
    rw [sum_over_blocks, hnsub]
  have hcrossI (a b : ι) :
      Integrable (fun x => (∑ i, ψ a i x) * (∑ j, ψ b j x)) μ := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    exact integrable_finset_sum _ (fun i _ => integrable_finset_sum _ (fun j _ => hI a b i j))
  have hpoly :
      (fun x => ((∑ a, c a * (∑ i, ψ a i x)) / (n : ℝ)) ^ 2) =
      fun x => (∑ a, ∑ b, (c a * c b) * ((∑ i, ψ a i x) * (∑ j, ψ b j x))) /
        (n : ℝ) ^ 2 := by
    funext x
    let u : ι → ℝ := fun a => ∑ i, ψ a i x
    change ((∑ a, c a * u a) / (n : ℝ)) ^ 2 =
      (∑ a, ∑ b, (c a * c b) * (u a * u b)) / (n : ℝ)^2
    rw [div_pow, pow_two (∑ a, c a * u a), Finset.sum_mul]
    congr 1
    apply Finset.sum_congr rfl
    intro a _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro b _
    ring
  rw [hpoly, integral_div]
  rw [integral_finsetSum _ (fun a _ => integrable_finset_sum _
    (fun b _ => (hcrossI a b).const_mul (c a * c b)))]
  have hh (a : ι) :
      (∫ x, ∑ b, (c a * c b) * ((∑ i, ψ a i x) * (∑ j, ψ b j x)) ∂μ) =
      c a * c a * ((n : ℝ) * (1 + ((n : ℝ) - 1) * ρ a)) := by
    rw [integral_finsetSum _ (fun b _ => (hcrossI a b).const_mul _)]
    simp_rw [integral_const_mul, hcross, mul_ite, mul_zero]
    simp
  simp_rw [hh]
  have hfactor (a : ι) :
      c a * c a * ((n : ℝ) * (1 + ((n : ℝ) - 1) * ρ a)) =
      (n : ℝ) * (c a ^ 2 * (1 + ((n : ℝ) - 1) * ρ a)) := by ring
  simp_rw [hfactor, ← Finset.mul_sum]
  field_simp

end Cubature
