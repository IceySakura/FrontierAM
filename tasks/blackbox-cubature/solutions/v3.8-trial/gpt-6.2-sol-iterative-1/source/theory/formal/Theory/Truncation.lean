import Mathlib.Probability.Moments.Variance
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace Cubature

open MeasureTheory ProbabilityTheory

variable {X : Type*} [MeasurableSpace X]

/-- A finite second-moment bound after removing any measurable tail.
The geometry of the rotated legal query box is used only to bound `μ.real S`. -/
theorem truncation_bias {μ : Measure X} [IsProbabilityMeasure μ]
    (S : Set X) (hS : MeasurableSet S) (f : X → ℝ)
    (hf : Integrable f μ) (hF : Integrable (fun x => (f x-(∫ a, f a ∂μ))^2) μ)
    (hpos : 0 < μ.real S) (hlt : μ.real S < 1) :
    (((∫ x in S, f x ∂μ) / μ.real S) - (∫ x, f x ∂μ))^2 ≤
      ((1-μ.real S) / μ.real S) * (∫ x, (f x-(∫ a, f a ∂μ))^2 ∂μ) := by
  let p := μ.real S
  let g := fun x => f x - (∫ a, f a ∂μ)
  let a := (∫ x in S, g x ∂μ) / p
  have hg : Integrable g μ := hf.sub (integrable_const _)
  have hgt : (∫ x, g x ∂μ) = 0 := by
    simp [g, integral_sub hf (integrable_const _)]
  have hp : 0 < p := hpos
  have hq : 0 < 1-p := by dsimp [p]; linarith
  have hpc : μ.real Sᶜ = 1-p := by
    rw [measureReal_compl hS]
    simp [p]
  have ha : ∫ x in S, g x ∂μ = p*a := by
    dsimp [a]
    field_simp
  have hb : ∫ x in Sᶜ, g x ∂μ = -(p*a) := by
    have h := integral_add_compl hS hg
    rw [hgt,ha] at h
    linarith
  have component (A : Set X) (v : ℝ) :
      2 * v * (∫ x in A, g x ∂μ) - v^2 * μ.real A ≤
        (∫ x in A, (g x)^2 ∂μ) := by
    have heq : (fun x => (g x-v)^2) =
        (fun x => ((g x)^2 - (2*v)*(g x)) + v^2) := by
      funext x
      ring
    have hI : Integrable (fun x => (g x)^2) (μ.restrict A) := hF.integrableOn
    have hJ : Integrable (fun x => 2*v*g x) (μ.restrict A) :=
      (hg.const_mul _).integrableOn
    have he : 0 ≤ (∫ x in A, (g x-v)^2 ∂μ) := integral_nonneg (fun _ => sq_nonneg _)
    have h1 := integral_sub hI hJ
    have h2 := integral_add (hI.sub hJ) (integrable_const (v^2))
    simp only [Pi.sub_apply] at h2
    rw [heq,h2,h1,integral_const_mul,integral_const] at he
    rw [measureReal_restrict_apply_univ] at he
    simp only [smul_eq_mul] at he
    nlinarith
  have h1 := component S a
  rw [ha] at h1
  have h2 := component Sᶜ (-(p*a)/(1-p))
  rw [hpc,hb] at h2
  have hsum := integral_add_compl hS hF
  have hd :
      2 * (-(p*a)/(1-p)) * (-(p*a)) - (-(p*a)/(1-p))^2*(1-p) =
        p^2*a^2/(1-p) := by field_simp; ring
  rw [hd] at h2
  have he : p*a^2+p^2*a^2/(1-p) ≤ (∫ x, (g x)^2 ∂μ) := by
    dsimp [g] at *
    nlinarith only [h1,h2,hsum]
  have hre : p*a^2+p^2*a^2/(1-p) = p*a^2/(1-p) := by field_simp; ring
  rw [hre] at he
  have ha' : a = ((∫ x in S, f x ∂μ)/p) - (∫ x, f x ∂μ) := by
    dsimp [a,g]
    rw [integral_sub hf.integrableOn (integrable_const _),integral_const,
      measureReal_restrict_apply_univ,smul_eq_mul]
    change ((∫ x in S, f x ∂μ)-p*(∫ x, f x ∂μ))/p = _
    field_simp
  change (((∫ x in S, f x ∂μ) / p) - (∫ x, f x ∂μ))^2 ≤
    ((1-p) / p) * (∫ x, (g x)^2 ∂μ)
  rw [← ha']
  have hh := (div_le_iff₀ hq).1 he
  have hh2 := (le_div_iff₀ hp).2 (show a^2*p ≤ (1-p)*(∫ x, (g x)^2 ∂μ) by linarith)
  rw [mul_div_assoc, mul_comm] at hh2
  simpa only [div_mul_eq_mul_div, mul_comm (1-p)] using hh2

end Cubature
