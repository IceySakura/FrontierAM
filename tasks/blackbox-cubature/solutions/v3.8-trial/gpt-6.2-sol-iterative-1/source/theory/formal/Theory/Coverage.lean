import Theory.Certified

namespace Cubature

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- An observable radius from the same samples as the audit. No independence
between `center` and `spread` is used in this final union bound. The `HaarLaw`
for the spread uses the independent groups of both matched replicates. -/
theorem observable_projection_bound {μ : Measure Ω} [IsProbabilityMeasure μ]
    (T floor target truncated n v W scale t e : ℝ)
    (hn : 0 < n) (hv : 0 ≤ v) (hscale : 0 < scale) (ht : 0 < t) (he : 0 < e)
    {m : ℕ} (hm : 2 ≤ m) (center spread : Ω → ℝ)
    (hfloor : 0 ≤ floor) (hspread : ∀ x, 0 ≤ spread x)
    (hc₂ : Integrable (fun x => (center x-truncated)^2) μ)
    (hs₂ : Integrable (fun x => (spread x-v)^2) μ)
    (hc : (∫ x, (center x-truncated)^2 ∂μ) ≤ 4*v/n)
    (H : HaarLaw μ m W (fun x => spread x-v)) :
    μ.real {x |
      auditRadius n floor (spread x) + |truncated-target| +
        scale * Real.sqrt (spread x+t+e) <
      |projectAnswer T (center x) (auditRadius n floor (spread x))-target|} ≤
      4/(n*scale^2) + (4*W)/((m : ℝ)*t^2) := by
  let a := scale*Real.sqrt (v+e)
  have ha : 0 < a := by
    dsimp [a]
    positivity
  let C : Set Ω := {x | a ≤ |center x-truncated|}
  let D : Set Ω := {x | t ≤ |spread x-v|}
  have hp := projected_failure_le center truncated a (4*v/n) ha hc₂ hc
  have hpc : μ.real C ≤ 4/(n*scale^2) := by
    apply hp.trans
    have ht0 : 0 < v+e := by linarith
    have hA : a^2 = scale^2*(v+e) := by
      dsimp [a]
      rw [mul_pow,Real.sq_sqrt ht0.le]
    rw [hA]
    have hnscale : 0 < n*scale^2 := by positivity
    calc
      _ = (4/(n*scale^2))*(v/(v+e)) := by field_simp
      _ ≤ 4/(n*scale^2)*1 :=
        mul_le_mul_of_nonneg_left ((div_le_one ht0).2 (by linarith)) (by positivity)
      _ = _ := by ring
  have hd0 := grouped_l2_bound hm H
  have hpd := projected_failure_le spread v t (4*W/(m : ℝ)) ht hs₂ hd0
  have hpd' : μ.real D ≤ (4*W)/((m : ℝ)*t^2) := by
    simpa [D,div_div] using hpd
  have hsubset : {x |
      auditRadius n floor (spread x) + |truncated-target| +
        scale * Real.sqrt (spread x+t+e) <
      |projectAnswer T (center x) (auditRadius n floor (spread x))-target|} ⊆ C ∪ D := by
    intro x hx
    by_contra hnmem
    have hnx : x ∉ C ∧ x ∉ D := by simpa using hnmem
    have h1 : |center x-truncated| < a := lt_of_not_ge hnx.1
    have h2 : |spread x-v| < t := lt_of_not_ge hnx.2
    have hs : v+e ≤ spread x+t+e := by
      have hb := le_abs_self (v-spread x)
      rw [abs_sub_comm] at hb
      linarith
    have htop : a ≤ scale*Real.sqrt (spread x+t+e) :=
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hs) hscale.le
    have hrad : 0 ≤ auditRadius n floor (spread x) := by
      unfold auditRadius
      positivity
    have hh := pointwise_projection T (center x) _ target truncated hrad
    change auditRadius n floor (spread x) + |truncated-target| +
        scale * Real.sqrt (spread x+t+e) <
      |projectAnswer T (center x) (auditRadius n floor (spread x))-target| at hx
    linarith
  exact (measureReal_mono hsubset).trans <|
    (measureReal_union_le C D).trans (add_le_add hpc hpd')

end Cubature
