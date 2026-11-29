import Theory.GaussianRidge
import Mathlib.Analysis.SpecialFunctions.NonIntegrable
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Function.LpSpace.Basic

namespace Cubature

open Set Filter MeasureTheory ProbabilityTheory
open scoped Topology ContDiff Interval

noncomputable def cuspSlope (s : ℝ) : ℝ := 1 + (3 / 2 : ℝ) * Real.sqrt (max s 0)

theorem cuspSlope_atLeastOne (s : ℝ) : 1 ≤ cuspSlope s := by
  unfold cuspSlope
  exact le_add_of_nonneg_right (by positivity)

theorem cutpoint_deriv (s : ℝ) : HasDerivAt cuspCutpoint (cuspSlope s) s := by
  unfold cuspCutpoint cuspSlope
  apply (hasDerivAt_id s).add
  rcases lt_trichotomy s 0 with h | rfl | h
  · rw [max_eq_right h.le, Real.sqrt_zero, mul_zero]
    apply (hasDerivAt_const s (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds h] with t ht
    simp [max_eq_right ht.le, Real.zero_rpow (by norm_num : (3 / 2 : ℝ) ≠ 0)]
  · have h0 : HasDerivAt (fun t : ℝ => t ^ (3 / 2 : ℝ)) 0 0 := by
      have h := Real.hasDerivAt_rpow_const (x := 0) (p := 3/2) (Or.inr (by norm_num))
      convert h using 1
      norm_num [Real.zero_rpow (by norm_num : (3 / 2 : ℝ) - 1 ≠ 0)]
    have hR := h0.hasDerivWithinAt (s := Ici (0 : ℝ))
    have hi : HasDerivWithinAt (fun t : ℝ => max t 0 ^ (3 / 2 : ℝ)) 0 (Ici 0) 0 :=
      hR.congr (fun t ht => by rw [max_eq_left (mem_Ici.mp ht)]) (by simp)
    have ho : HasDerivWithinAt (fun t : ℝ => max t 0 ^ (3 / 2 : ℝ)) 0 (Iic 0) 0 := by
      apply ((hasDerivAt_const (0 : ℝ) (0 : ℝ)).hasDerivWithinAt (s := Iic (0 : ℝ))).congr
      · intro t ht
        simp [max_eq_right (mem_Iic.mp ht), Real.zero_rpow (by norm_num : (3 / 2 : ℝ) ≠ 0)]
      · simp [Real.zero_rpow (by norm_num : (3 / 2 : ℝ) ≠ 0)]
    have ha := ho.union hi
    rw [Iic_union_Ici, hasDerivWithinAt_univ] at ha
    simpa using ha
  · rw [max_eq_left h.le, Real.sqrt_eq_rpow, show (1 / 2 : ℝ) = 3 / 2 - 1 by norm_num]
    apply (Real.hasDerivAt_rpow_const (Or.inl h.ne')).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds h] with t ht
    simp [max_eq_left ht.le]

theorem cutpoint_contDiff : ContDiff ℝ 1 cuspCutpoint := by
  rw [contDiff_one_iff_deriv, show deriv cuspCutpoint = cuspSlope from
    funext fun s => (cutpoint_deriv s).deriv]
  refine ⟨fun s => (cutpoint_deriv s).differentiableAt, ?_⟩
  unfold cuspSlope
  fun_prop

theorem cutpoint_strictMono : StrictMono cuspCutpoint :=
  strictMono_of_deriv_pos fun s => by
    rw [(cutpoint_deriv s).deriv]
    exact zero_lt_one.trans_le (cuspSlope_atLeastOne s)

private theorem cutpoint_nonpos {s : ℝ} (h : s ≤ 0) : cuspCutpoint s = s := by
  simp [cuspCutpoint, max_eq_right h, Real.zero_rpow (by norm_num : (3 / 2 : ℝ) ≠ 0)]

theorem cutpoint_surjective : Function.Surjective cuspCutpoint := by
  intro s
  have ha : cuspCutpoint (min s 0) ≤ s := by rw [cutpoint_nonpos (min_le_right _ _)]; exact min_le_left _ _
  have hb : s ≤ cuspCutpoint (max s 0) :=
    (le_max_left _ _).trans (le_add_of_nonneg_right (Real.rpow_nonneg (le_max_right _ _) _))
  obtain ⟨t, _, ht⟩ := intermediate_value_Icc
    ((min_le_right s 0).trans (le_max_right s 0)) cutpoint_contDiff.continuous.continuousOn ⟨ha,hb⟩
  exact ⟨t, ht⟩

noncomputable def cuspHomeomorph : ℝ ≃ₜ ℝ :=
  (cutpoint_strictMono.orderIsoOfSurjective _ cutpoint_surjective).toHomeomorph

@[simp] theorem cuspHomeomorph_apply (t : ℝ) : cuspHomeomorph t = cuspCutpoint t := rfl

theorem cuspInverse_smooth : ContDiff ℝ 1 (cuspHomeomorph.symm : ℝ → ℝ) :=
  cuspHomeomorph.contDiff_symm_deriv
    (fun s => (zero_lt_one.trans_le (cuspSlope_atLeastOne s)).ne') cutpoint_deriv cutpoint_contDiff

theorem cuspInverse_bounds (t : ℝ) :
    |cuspHomeomorph.symm t| ≤ |t| ∧
      0 < deriv (cuspHomeomorph.symm : ℝ → ℝ) t ∧ deriv (cuspHomeomorph.symm : ℝ → ℝ) t ≤ 1 := by
  let s := cuspHomeomorph.symm t
  have hc : cuspCutpoint s = t := cuspHomeomorph.apply_symm_apply t
  have hn := zero_lt_one.trans_le (cuspSlope_atLeastOne s)
  have hd := cuspHomeomorph.toOpenPartialHomeomorph.hasDerivAt_symm
    (by simp : t ∈ cuspHomeomorph.toOpenPartialHomeomorph.target) hn.ne' (cutpoint_deriv s)
  have hder : HasDerivAt (cuspHomeomorph.symm : ℝ → ℝ) (cuspSlope s)⁻¹ t := hd
  change |s| ≤ |t| ∧ 0 < deriv (cuspHomeomorph.symm : ℝ → ℝ) t ∧
    deriv (cuspHomeomorph.symm : ℝ → ℝ) t ≤ 1
  rw [hder.deriv]
  refine ⟨?_, inv_pos.mpr hn, inv_le_one_of_one_le₀ (cuspSlope_atLeastOne s)⟩
  by_cases hs : s ≤ 0
  · rw [cutpoint_nonpos hs] at hc
    simp [hc]
  · have hh : s ≤ cuspCutpoint s := le_add_of_nonneg_right (Real.rpow_nonneg (le_max_right _ _) _)
    rw [hc] at hh
    rw [abs_of_nonneg (le_of_not_ge hs), abs_of_nonneg ((le_of_not_ge hs).trans hh)]
    exact hh

theorem cusp_eq_tail (s : ℝ) :
    preintegratedCusp s = gaussianTail (cuspCutpoint s) := by
  unfold preintegratedCusp
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
  have he : (fun t => gaussianPDFReal 0 1 t • if cuspCutpoint s < t then (1 : ℝ) else 0) =
      (Ioi (cuspCutpoint s)).indicator (gaussianPDFReal 0 1) := by
    funext t
    simp [Set.indicator, mem_Ioi, smul_eq_mul, mul_ite]
  rw [he, integral_indicator measurableSet_Ioi]
  rfl

theorem cusp_eq_monotone_preintegration (s : ℝ) :
    preintegratedCusp s =
      ∫ t, (if 0 < cuspHomeomorph.symm t - s then (1 : ℝ) else 0) ∂(gaussianReal 0 1) := by
  have he (t : ℝ) : cuspCutpoint s < t ↔ 0 < cuspHomeomorph.symm t - s := by
    have ht : cuspCutpoint (cuspHomeomorph.symm t) = t := cuspHomeomorph.apply_symm_apply t
    calc
      cuspCutpoint s < t ↔ cuspCutpoint s < cuspCutpoint (cuspHomeomorph.symm t) := by rw [ht]
      _ ↔ 0 < cuspHomeomorph.symm t - s := cutpoint_strictMono.lt_iff_lt.trans sub_pos.symm
  simp only [preintegratedCusp, he]

private theorem density_deriv (t : ℝ) :
    HasDerivAt (gaussianPDFReal 0 1) (-t * gaussianPDFReal 0 1 t) t := by
  simp only [gaussianPDFReal_def, sub_zero, NNReal.coe_one, mul_one]
  have h := (((hasDerivAt_id t).pow 2).neg.div_const (2 : ℝ)).exp.const_mul
    ((Real.sqrt (2 * Real.pi))⁻¹)
  convert h using 1 <;> simp [id_eq, div_eq_mul_inv] <;> ring

private theorem cuspSlope_deriv {s : ℝ} (hs : 0 < s) :
    HasDerivAt cuspSlope ((3 / 4 : ℝ) / Real.sqrt s) s := by
  have h := ((Real.hasDerivAt_sqrt hs.ne').const_mul (3/2 : ℝ)).const_add (1 : ℝ)
  have hh : (3/2 : ℝ) * (1/(2 * Real.sqrt s)) = (3/4 : ℝ) / Real.sqrt s := by ring
  rw [hh] at h
  apply h.congr_of_eventuallyEq
  filter_upwards [lt_mem_nhds hs] with t ht
  simp [cuspSlope, max_eq_left ht.le]

theorem cusp_deriv (s : ℝ) :
    HasDerivAt preintegratedCusp (-(gaussianPDFReal 0 1 (cuspCutpoint s)) * cuspSlope s) s := by
  have hh := (gaussianTail_hasDerivAt (cuspCutpoint s)).comp s (cutpoint_deriv s)
  simpa only [Function.comp_def, ← cusp_eq_tail] using hh

theorem cusp_second_deriv {s : ℝ} (hs : 0 < s) :
    deriv (deriv preintegratedCusp) s =
      gaussianPDFReal 0 1 (cuspCutpoint s) *
        (cuspCutpoint s * (cuspSlope s)^2 - (3 / 4 : ℝ) / Real.sqrt s) := by
  rw [show deriv preintegratedCusp = fun z =>
    -(gaussianPDFReal 0 1 (cuspCutpoint z)) * cuspSlope z from funext fun z => (cusp_deriv z).deriv]
  have h := (((density_deriv (cuspCutpoint s)).comp s (cutpoint_deriv s)).neg.mul
    (cuspSlope_deriv hs)).deriv
  change deriv (fun z => -(gaussianPDFReal 0 1 (cuspCutpoint z)) * cuspSlope z) s = _ at h
  rw [h]
  simp only [Pi.neg_apply, Function.comp_def]
  ring

private theorem density_lower {c : ℝ} (h₀ : 0 ≤ c) (h₁ : c ≤ 1) :
    gaussianPDFReal 0 1 1 ≤ gaussianPDFReal 0 1 c := by
  simp only [gaussianPDFReal_def, sub_zero, NNReal.coe_one, mul_one]
  apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
  nlinarith

theorem cusp_second_singular (s : ℝ) (hs : s ∈ Ioo (0 : ℝ) (1/16)) :
    ((3/8 : ℝ) * gaussianPDFReal 0 1 1) / Real.sqrt s ≤ -deriv (deriv preintegratedCusp) s := by
  have hpos : 0 < s := hs.1
  have hsmall : s < 1/16 := hs.2
  have hr := Real.sqrt_pos_of_pos hpos
  have hsqrt : Real.sqrt s ≤ 1/4 := by
    have h := Real.sq_sqrt hpos.le
    nlinarith
  have hp : s ^ (3/2 : ℝ) = s * Real.sqrt s := by
    calc
      s ^ (3/2 : ℝ) = s ^ ((1 : ℝ) + 1/2) := by norm_num
      _ = s * Real.sqrt s := by rw [Real.rpow_add hpos, Real.rpow_one, ← Real.sqrt_eq_rpow]
  have hcut0 : 0 ≤ cuspCutpoint s := by unfold cuspCutpoint; positivity
  have hcut1 : cuspCutpoint s ≤ 1/8 := by
    rw [cuspCutpoint, max_eq_left hpos.le, hp]
    nlinarith [mul_le_mul_of_nonneg_left hsqrt hpos.le]
  have hsl : cuspSlope s ≤ 2 := by
    rw [cuspSlope, max_eq_left hpos.le]
    linarith
  have hsl0 : 0 ≤ cuspSlope s := zero_le_one.trans (cuspSlope_atLeastOne s)
  have hprod : cuspCutpoint s * (cuspSlope s)^2 ≤ 1 := by
    calc
      _ ≤ (1/8 : ℝ) * (2 : ℝ)^2 :=
        mul_le_mul hcut1 (pow_le_pow_left₀ hsl0 hsl 2) (sq_nonneg _) (by norm_num)
      _ ≤ _ := by norm_num
  have hupper : 1 ≤ (3/8 : ℝ) / Real.sqrt s := (le_div_iff₀ hr).2 (by linarith)
  have hh : (3/8 : ℝ) / Real.sqrt s ≤ (3/4 : ℝ) / Real.sqrt s -
      cuspCutpoint s * (cuspSlope s)^2 := by
    have he : (3/4 : ℝ) / Real.sqrt s = 2 * ((3/8 : ℝ) / Real.sqrt s) := by ring
    linarith
  have hD := density_lower hcut0 (hcut1.trans (by norm_num))
  rw [cusp_second_deriv hpos]
  have hmul := mul_le_mul hD hh (by positivity : 0 ≤ (3/8 : ℝ) / Real.sqrt s)
    (gaussianPDFReal_nonneg _ _ _)
  convert hmul using 1 <;> ring

theorem cusp_second_not_square_integrable :
    ¬ IntegrableOn (fun s => (deriv (deriv preintegratedCusp) s)^2)
      (Ioo (0 : ℝ) (1/16)) := by
  let J := Ioo (0 : ℝ) (1/16)
  let C := (3/8 : ℝ) * gaussianPDFReal 0 1 1
  have hc : 0 < C := mul_pos (by norm_num) (gaussianPDFReal_pos _ _ _ (by norm_num))
  intro h
  have hg : IntegrableOn (fun s : ℝ => s⁻¹) J := by
    refine (h.const_mul (C^2)⁻¹).mono' (by fun_prop) ((ae_restrict_mem measurableSet_Ioo).mono ?_)
    intro s hs
    have hn : 0 < s := hs.1
    have hd := cusp_second_singular s hs
    have hs' := pow_le_pow_left₀ (show 0 ≤ C / Real.sqrt s by positivity) hd 2
    rw [div_pow, Real.sq_sqrt hn.le, neg_sq] at hs'
    rw [Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hn.le)]
    convert mul_le_mul_of_nonneg_left hs' (inv_nonneg.mpr (sq_nonneg C)) using 1
    field_simp [hc.ne', hn.ne']
  have hi : IntervalIntegrable (fun s : ℝ => s⁻¹) volume 0 (1/16) := by
    rw [intervalIntegrable_iff_integrableOn_Ioo_of_le (by norm_num : (0 : ℝ) ≤ 1/16)]
    exact hg
  have hz := intervalIntegrable_inv_iff.mp hi
  norm_num at hz

theorem cusp_second_no_L2_version (g : ℝ → ℝ)
    (he : g =ᵐ[volume.restrict (Ioo (0 : ℝ) (1/16))] deriv (deriv preintegratedCusp)) :
    ¬ MemLp g 2 (gaussianReal 0 1) := by
  intro h
  have hg := h.norm_rpow (by norm_num) (by simp)
  have gg : Integrable (fun t => (g t)^2) (gaussianReal 0 1) := by
    apply memLp_one_iff_integrable.mp
    simpa [Real.norm_eq_abs, Real.rpow_natCast, sq_abs] using hg
  have hm : AEStronglyMeasurable (fun t => (g t)^2) (volume.restrict (Ioo (0 : ℝ) (1/16))) :=
    gg.aestronglyMeasurable.mono_ac
      ((Measure.absolutelyContinuous_of_le Measure.restrict_le_self).trans
        (gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : NNReal) ≠ 0)))
  rw [gaussianReal_of_var_ne_zero _ (by norm_num)] at gg
  have hh := (integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
    (ae_of_all _ (fun _ => gaussianPDF_lt_top))).mp gg
  simp only [toReal_gaussianPDF, smul_eq_mul] at hh
  have hn : 0 < gaussianPDFReal 0 1 1 := gaussianPDFReal_pos _ _ _ (by norm_num)
  have hloc : IntegrableOn (fun t => (g t)^2) (Ioo (0 : ℝ) (1/16)) := by
    refine ((hh.integrableOn.const_mul (gaussianPDFReal 0 1 1)⁻¹)).mono'
      hm ((ae_restrict_mem measurableSet_Ioo).mono ?_)
    intro t ht
    have hD := density_lower ht.1.le (ht.2.le.trans (by norm_num))
    have hnorm : 1 ≤ (gaussianPDFReal 0 1 1)⁻¹ * gaussianPDFReal 0 1 t := by
      have h' := mul_le_mul_of_nonneg_left hD (inv_nonneg.mpr hn.le)
      rwa [inv_mul_cancel₀ hn.ne'] at h'
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← mul_assoc]
    simpa only [one_mul] using mul_le_mul_of_nonneg_right hnorm (sq_nonneg (g t))
  apply cusp_second_not_square_integrable
  apply hloc.congr
  filter_upwards [he] with t ht
  rw [ht]

end Cubature
