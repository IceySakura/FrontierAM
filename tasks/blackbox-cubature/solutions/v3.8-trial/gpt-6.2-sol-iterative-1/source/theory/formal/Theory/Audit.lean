import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace Cubature

open MeasureTheory
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Projection onto the closed observed interval. -/
def projectAnswer (provisional center radius : ℝ) : ℝ :=
  min (center + radius) (max (center - radius) provisional)

/-- The radius used by `audit.py`. `spread` is the average of half the
squared differences of two independent samples in the same cells. -/
noncomputable def auditRadius (queries floor spread : ℝ) : ℝ :=
  5 * Real.sqrt (spread / queries) + floor / Real.sqrt queries

theorem pointwise_projection (h c r i j : ℝ) (hr : 0 ≤ r) :
    |projectAnswer h c r - i| ≤ |c-j| + r + |j-i| := by
  have hlo : c-r ≤ projectAnswer h c r := le_min (by linarith) (le_max_left _ _)
  have hhi : projectAnswer h c r ≤ c+r := min_le_left _ _
  have habs : |projectAnswer h c r-c| ≤ r := abs_le.mpr ⟨by linarith, by linarith⟩
  calc
    |projectAnswer h c r-i| ≤ |projectAnswer h c r-c| + |c-j| + |j-i| := by
      calc
        _ = |(projectAnswer h c r-c + (c-j)) + (j-i)| := by congr 1 <;> ring
        _ ≤ |(projectAnswer h c r-c) + (c-j)| + |j-i| :=
          abs_add_le ((projectAnswer h c r-c) + (c-j)) (j-i)
        _ ≤ _ := by
          have h' := abs_add_le (projectAnswer h c r-c) (c-j)
          linarith
    _ ≤ _ := by linarith

/-- Mean and second moment of the diagnostic from two independent draws
from a single stratum. -/
theorem paired_dispersion {μ : Measure Ω} [IsProbabilityMeasure μ] (f : Ω → ℝ)
    (hf : Integrable f μ) (hfs : Integrable (fun x => f x ^ 2) μ) :
    (∫ x : Ω × Ω, (f x.1 - f x.2) ^ 2 / 2 ∂μ.prod μ) =
      (∫ x, f x ^ 2 ∂μ) - (∫ x, f x ∂μ) ^ 2 := by
  have h1 : Integrable (fun x : Ω × Ω => f x.1 ^ 2) (μ.prod μ) :=
    hfs.comp_fst μ
  have h2 : Integrable (fun x : Ω × Ω => f x.2 ^ 2) (μ.prod μ) :=
    hfs.comp_snd μ
  have h3 : Integrable (fun x : Ω × Ω => f x.1 * f x.2) (μ.prod μ) :=
    hf.mul_prod hf
  have heq : (fun x : Ω × Ω => (f x.1 - f x.2)^2/2) =
      fun x => ((f x.1)^2 + (f x.2)^2 - 2 * (f x.1 * f x.2))/2 := by
    funext x
    ring
  have hd := integral_sub (h1.add h2) (h3.const_mul 2)
  have ha := integral_add h1 h2
  have hleft := integral_fun_fst (μ := μ) (ν := μ) (fun x => f x ^ 2)
  have hright := integral_fun_snd (μ := μ) (ν := μ) (fun x => f x ^ 2)
  simp only [Pi.add_apply] at hd
  rw [heq, integral_div, hd, ha, integral_const_mul, integral_prod_mul, hleft, hright]
  simp [measureReal_def] <;> ring

/-- Independence of the two replicates halves their centered second
moment. The estimator in the second replicate is the same rule applied
to the other independent seed. -/
theorem paired_average_mse {μ : Measure Ω} [IsProbabilityMeasure μ] (f : Ω → ℝ)
    (hf : Integrable f μ) (hfs : Integrable (fun x => f x ^ 2) μ)
    (hcenter : ∫ x, f x ∂μ = 0) :
    (∫ x : Ω × Ω, ((f x.1 + f x.2) / 2) ^ 2 ∂μ.prod μ) =
      (∫ x, f x ^ 2 ∂μ) / 2 := by
  have h1 : Integrable (fun x : Ω × Ω => f x.1 ^ 2) (μ.prod μ) := hfs.comp_fst μ
  have h2 : Integrable (fun x : Ω × Ω => f x.2 ^ 2) (μ.prod μ) := hfs.comp_snd μ
  have h3 : Integrable (fun x : Ω × Ω => f x.1 * f x.2) (μ.prod μ) := hf.mul_prod hf
  have heq : (fun x : Ω × Ω => ((f x.1 + f x.2)/2)^2) =
      fun x => ((f x.1)^2 + (f x.2)^2 + 2 * (f x.1 * f x.2))/4 := by
    funext x
    ring
  have hd := integral_add (h1.add h2) (h3.const_mul 2)
  have ha := integral_add h1 h2
  have hleft := integral_fun_fst (μ := μ) (ν := μ) (fun x => f x ^ 2)
  have hright := integral_fun_snd (μ := μ) (ν := μ) (fun x => f x ^ 2)
  simp only [Pi.add_apply] at hd
  rw [heq, integral_div, hd, ha, integral_const_mul, integral_prod_mul, hcenter, hleft, hright]
  simp [measureReal_def] <;> ring

theorem projected_mse_core {μ : Measure Ω} [IsProbabilityMeasure μ]
    (provisional : ℝ) (center spread : Ω → ℝ)
    (n floor target truncated : ℝ) (hn : 0 < n) (hf : 0 ≤ floor)
    (hs : ∀ ω, 0 ≤ spread ω) (hm : Measurable center) (hsm : Measurable spread)
    (hcenter : Integrable (fun ω => (center ω - truncated)^2) μ)
    (hspread : Integrable spread μ) :
    Integrable (fun ω => (projectAnswer provisional (center ω) (auditRadius n floor (spread ω)) -
          target)^2) μ ∧
    (∫ ω, (projectAnswer provisional (center ω) (auditRadius n floor (spread ω)) -
          target)^2 ∂μ) ≤
      4 * ((∫ ω, (center ω-truncated)^2 ∂μ) + 25 * (∫ ω, spread ω ∂μ) / n +
        floor^2/n + (truncated-target)^2) := by
  let e := fun ω => (projectAnswer provisional (center ω) (auditRadius n floor (spread ω)) - target)^2
  let M := fun ω => 4*((center ω-truncated)^2 + (25/n)*spread ω +
      (floor^2/n+(truncated-target)^2))
  have hM : Integrable M μ := ((hcenter.add (hspread.const_mul _)).add (integrable_const _)).const_mul _
  have hpoint (ω : Ω) : e ω ≤ M ω := by
    let a := |center ω-truncated|
    let b := 5 * Real.sqrt (spread ω/n)
    let c := floor/Real.sqrt n
    let d := |truncated-target|
    have ha : 0 ≤ a := abs_nonneg _
    have hb : 0 ≤ b := by dsimp [b]; positivity
    have hc : 0 ≤ c := by dsimp [c]; positivity
    have hd : 0 ≤ d := abs_nonneg _
    have hr : 0 ≤ auditRadius n floor (spread ω) := add_nonneg hb hc
    have h := pointwise_projection provisional (center ω) _ target truncated hr
    change |projectAnswer provisional (center ω) (auditRadius n floor (spread ω))-target| ≤
      a + (b+c) + d at h
    have hh := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs] at hh
    have hsum : (a+(b+c)+d)^2 ≤ 4*(a^2+b^2+c^2+d^2) := by
      nlinarith [sq_nonneg (a-b),sq_nonneg (a-c),sq_nonneg (a-d),
        sq_nonneg (b-c),sq_nonneg (b-d),sq_nonneg (c-d)]
    have hrewrite : 4*(a^2+b^2+c^2+d^2)=M ω := by
      dsimp [a,b,c,d,M]
      rw [sq_abs,sq_abs,mul_pow,Real.sq_sqrt (div_nonneg (hs ω) hn.le),div_pow,
        Real.sq_sqrt hn.le]
      ring
    exact hh.trans (hsum.trans_eq hrewrite)
  have he : Measurable e := by
    unfold e projectAnswer auditRadius
    fun_prop
  have heI : Integrable e μ := hM.mono' he.aestronglyMeasurable
    (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ e ω from sq_nonneg _)]
      exact hpoint ω)
  refine ⟨heI, ?_⟩
  calc
    _ ≤ ∫ ω, M ω ∂μ := integral_mono heI hM hpoint
    _ = _ := by
      dsimp [M]
      have ha := integral_add hcenter (hspread.const_mul (25/n))
      have hb := integral_add (hcenter.add (hspread.const_mul (25/n)))
        (integrable_const (floor^2/n+(truncated-target)^2 : ℝ))
      simp only [Pi.add_apply] at hb
      rw [integral_const_mul, hb, ha, integral_const_mul, integral_const]
      simp <;> ring

end Cubature
