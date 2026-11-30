import Theory.Graph
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import Mathlib.MeasureTheory.Constructions.Pi

open Filter MeasureTheory ProbabilityTheory Set
open scoped Topology ENNReal NNReal

namespace Cubature

noncomputable abbrev normal1 : Measure ℝ := gaussianReal 0 1
noncomputable abbrev density : ℝ → ℝ := gaussianPDFReal 0 1
noncomputable abbrev normalProduct (ι : Type*) [Fintype ι] : Measure (Point ι) :=
  Measure.pi (fun _ : ι => normal1)

section Moments

variable {E : Type*} [NormedAddCommGroup E] [MeasurableSpace E] [BorelSpace E]
  [SecondCountableTopology E] {μ : Measure E} [IsFiniteMeasure μ]

theorem moment_envelope
    (h : ∀ p : ℝ≥0, MemLp (id : E → E) p μ) (p : ℝ≥0) (n : ℕ) :
    MemLp (fun x : E => (1 + ‖x‖)^n) p μ := by
  cases n with
  | zero => simpa using (memLp_const (μ := μ) (p := (p : ℝ≥0∞)) (1 : ℝ))
  | succ n =>
    let q : ℝ≥0 := (n+1 : ℕ)
    have hq : (q : ℝ≥0∞) ≠ 0 := by
      simp [q]
    have hh : MemLp (fun x : E => 1 + ‖x‖) ((p*q : ℝ≥0) : ℝ≥0∞) μ :=
      (memLp_const (1 : ℝ)).add (h (p*q)).norm
    have H := hh.norm_rpow_div (q : ℝ≥0∞)
    rw [ENNReal.coe_mul, ENNReal.mul_div_cancel_right hq (by simp)] at H
    have he : (q : ℝ≥0∞).toReal = ((n+1 : ℕ) : ℝ) := by
      rw [ENNReal.coe_toReal]
      exact NNReal.coe_natCast _
    rw [he] at H
    have hf (x : E) : ‖(1 : ℝ) + ‖x‖‖ = 1 + ‖x‖ :=
      abs_of_nonneg (by positivity)
    simpa only [hf, Real.rpow_natCast] using H

theorem normal_moment (n : ℕ) : Integrable (fun t : ℝ => (1 + ‖t‖)^n) normal1 := by
  exact memLp_one_iff_integrable.mp
    (moment_envelope (fun p => memLp_id_gaussianReal p) 1 n)

theorem cpoly_memLp_normal {ι : Type*} [Fintype ι] {g : Point ι → ℝ}
    (hg : CPoly g) (p : ℝ≥0) : MemLp g p (normalProduct ι) := by
  have h : ∀ q : ℝ≥0, MemLp (id : Point ι → Point ι) q (normalProduct ι) := by
    intro q
    apply memLp_pi_iff.mpr
    intro i
    exact (memLp_id_gaussianReal (μ := 0) (v := 1) q).comp_measurePreserving
      (measurePreserving_eval (fun _ : ι => normal1) i)
  obtain ⟨C, hC, n, hn⟩ := hg.2
  refine ((moment_envelope h p n).const_mul C).mono hg.1.aestronglyMeasurable ?_
  exact ae_of_all _ fun x => by
    simpa only [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ C * (1+‖x‖)^n by positivity)]
      using hn x

end Moments

section Tail

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

noncomputable def gaussianTail (f : ℝ × E → ℝ) (p : ℝ × E) : ℝ :=
  ∫ t in Ioi p.1, f (t, p.2) ∂normal1

theorem growth_split {f : ℝ × E → ℝ} {C : ℝ} (hC : 0 ≤ C) {n : ℕ}
    (h : ∀ p, ‖f p‖ ≤ C * (1+‖p‖)^n) (t : ℝ) (x : E) :
    ‖f (t,x)‖ ≤ (C * (1+‖x‖)^n) * (1+‖t‖)^n := by
  have h₁ : 1 + ‖(t,x)‖ ≤ (1+‖x‖) * (1+‖t‖) := by
    rw [Prod.norm_def]
    rcases le_total ‖t‖ ‖x‖ with ht | hx
    · rw [max_eq_right ht]
      nlinarith [mul_nonneg (norm_nonneg t) (norm_nonneg x), norm_nonneg t]
    · rw [max_eq_left hx]
      nlinarith [mul_nonneg (norm_nonneg t) (norm_nonneg x), norm_nonneg x]
  calc
    ‖f (t,x)‖ ≤ C * (1+‖(t,x)‖)^n := h _
    _ ≤ C * ((1+‖x‖)*(1+‖t‖))^n := by gcongr
    _ = _ := by rw [mul_pow, mul_assoc]

theorem fiber_integrable {f : ℝ × E → ℝ} (hf : CPoly f) (x : E) :
    Integrable (fun t => f (t,x)) normal1 := by
  obtain ⟨C, hC, n, hn⟩ := hf.2
  exact ((normal_moment n).const_mul (C*(1+‖x‖)^n)).mono'
    (hf.1.comp (continuous_id.prodMk continuous_const)).aestronglyMeasurable
    (ae_of_all _ fun t => growth_split hC hn t x)

theorem gaussianTail_cpoly {f : ℝ × E → ℝ} (hf : CPoly f) : CPoly (gaussianTail f) := by
  obtain ⟨C, hC, n, hn⟩ := hf.2
  constructor
  · refine continuous_iff_continuousAt.mpr fun p => ?_
    change ContinuousAt (fun v : ℝ × E => ∫ t in Ioi v.1, f (t,v.2) ∂normal1) p
    simp_rw [← integral_indicator measurableSet_Ioi]
    let M := C * (1 + (‖p.2‖ + 1))^n
    have hμ : normal1 ≪ (volume : Measure ℝ) := gaussianReal_absolutelyContinuous 0 (by norm_num)
    apply continuousAt_of_dominated (bound := fun t => M * (1+‖t‖)^n)
    · exact Eventually.of_forall fun v =>
        ((hf.1.comp (continuous_id.prodMk continuous_const)).aestronglyMeasurable.indicator
          measurableSet_Ioi)
    · have hn₂ : ∀ᶠ v : ℝ × E in 𝓝 p, ‖v.2‖ ≤ ‖p.2‖+1 :=
        (continuousAt_snd.norm.eventually_lt continuousAt_const (by linarith)).mono
          fun v hv => hv.le
      filter_upwards [hn₂] with v hv
      exact ae_of_all _ fun t => by
        by_cases ht : t ∈ Ioi v.1
        · rw [indicator_of_mem ht]
          exact (growth_split hC hn t v.2).trans (by dsimp [M]; gcongr)
        · rw [indicator_of_notMem ht, norm_zero]
          dsimp [M]
          positivity
    · exact (normal_moment n).const_mul M
    · have hvol : ∀ᵐ t : ℝ ∂volume, t ≠ p.1 := by
        rw [ae_iff]
        simp
      have ht : ∀ᵐ t ∂normal1, t ≠ p.1 := hμ.ae_le hvol
      filter_upwards [ht] with t ht
      rcases lt_or_gt_of_ne ht with ht | ht
      · have he : ∀ᶠ v : ℝ × E in 𝓝 p, t < v.1 :=
          continuousAt_const.eventually_lt continuousAt_fst ht
        have hz : ContinuousAt (fun _ : ℝ × E => (0 : ℝ)) p := continuousAt_const
        refine hz.congr ?_
        filter_upwards [he] with v hv
        exact (indicator_of_notMem (show t ∉ Ioi v.1 from not_lt_of_ge hv.le) _).symm
      · have he : ∀ᶠ v : ℝ × E in 𝓝 p, v.1 < t :=
          continuousAt_fst.eventually_lt continuousAt_const ht
        have hz : ContinuousAt (fun v : ℝ × E => f (t,v.2)) p :=
          (hf.1.comp (continuous_const.prodMk continuous_snd)).continuousAt
        refine hz.congr ?_
        filter_upwards [he] with v hv
        exact (indicator_of_mem (show t ∈ Ioi v.1 from hv) (fun t => f (t,v.2))).symm
  · let A := ∫ t : ℝ, (1+‖t‖)^n ∂normal1
    have hA : 0 ≤ A := integral_nonneg fun t => by positivity
    refine ⟨C*A, by positivity, n, fun p => ?_⟩
    calc
      ‖gaussianTail f p‖ ≤ ∫ t in Ioi p.1, ‖f (t,p.2)‖ ∂normal1 :=
        norm_integral_le_integral_norm _
      _ ≤ ∫ t : ℝ, ‖f (t,p.2)‖ ∂normal1 :=
        setIntegral_le_integral (fiber_integrable hf p.2).norm (ae_of_all _ fun _ => norm_nonneg _)
      _ ≤ ∫ t : ℝ, (C*(1+‖p.2‖)^n)*(1+‖t‖)^n ∂normal1 :=
        integral_mono (fiber_integrable hf p.2).norm ((normal_moment n).const_mul _) fun t =>
          growth_split hC hn t p.2
      _ = (C*(1+‖p.2‖)^n)*A := integral_const_mul ..
      _ ≤ (C*A)*(1+‖p‖)^n := by
        have hle : ‖p.2‖ ≤ ‖p‖ := norm_snd_le p
        calc
          (C * (1 + ‖p.2‖)^n)*A = C*A*(1+‖p.2‖)^n := by ring
          _ ≤ _ := by gcongr

theorem density_cont : Continuous density := by
  unfold density gaussianPDFReal
  fun_prop

theorem tail_vertical {f : ℝ × E → ℝ} (hf : CPoly f) (a : ℝ) (x : E) :
    HasDerivAt (fun u => gaussianTail f (u,x)) (-(density a * f (a,x))) a := by
  let h : ℝ → ℝ := fun t => density t * f (t,x)
  have hc : Continuous h := density_cont.mul (hf.1.comp (continuous_id.prodMk continuous_const))
  have he (u : ℝ) : gaussianTail f (u,x) = ∫ t in Ioi u, h t := by
    rw [gaussianTail, ← integral_indicator measurableSet_Ioi,
      integral_gaussianReal_eq_integral_smul (by norm_num), ← integral_indicator measurableSet_Ioi]
    apply integral_congr_ae
    exact ae_of_all _ fun t => by by_cases ht : t ∈ Ioi u <;> simp [ht, h, smul_eq_mul]
  have hg : Integrable h := by
    have F := fiber_integrable hf x
    change Integrable (fun t => f (t,x)) (gaussianReal 0 1) at F
    rw [gaussianReal_of_var_ne_zero _ (show (1 : ℝ≥0) ≠ 0 by norm_num)] at F
    simpa [h, density, smul_eq_mul, toReal_gaussianPDF] using
      (integrable_withDensity_iff_integrable_smul' (μ := volume) (measurable_gaussianPDF 0 1)
        (ae_of_all _ fun _ => gaussianPDF_lt_top)).mp F
  have heq (u : ℝ) : gaussianTail f (u,x) =
      gaussianTail f (0,x) - ∫ t in 0..u, h t := by
    rw [he u, he 0, ← intervalIntegral.integral_Ioi_sub_Ioi' hg.integrableOn hg.integrableOn]
    abel
  have hh := intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable 0 a)
    hc.aestronglyMeasurable.stronglyMeasurableAtFilter hc.continuousAt
  rw [funext heq]
  exact hh.const_sub (gaussianTail f (0,x))

end Tail

section Moving

variable {ι : Type*} [Fintype ι] [DecidableEq ι]
  {f g : ℝ × Point ι → ℝ} {i : ι}

theorem tail_horizontal (hf : CPoly f) (hg : CPoly g)
    (hd : ∀ t, PartialAlong i (fun x => f (t,x)) (fun x => g (t,x))) (a : ℝ) :
    PartialAlong i (fun x => gaussianTail f (a,x)) (fun x => gaussianTail g (a,x)) := by
  intro x
  obtain ⟨C, hC, n, hn⟩ := hg.2
  let M := C*(1+(‖x‖+‖axis i‖))^n
  have hb : ∀ᵐ t ∂normal1.restrict (Ioi a), ∀ u ∈ Metric.ball (0 : ℝ) 1,
      ‖g (t,x+u • axis i)‖ ≤ M * (1+‖t‖)^n := by
    exact ae_of_all _ fun t u hs => by
      have hs' : ‖u‖ ≤ 1 := by
        simpa only [dist_zero_right] using (show dist u 0 < 1 from hs).le
      have hx : ‖x+u • axis i‖ ≤ ‖x‖+‖axis i‖ := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_smul]
        calc
          ‖x‖ + ‖u‖ * ‖axis i‖ ≤ ‖x‖ + 1 * ‖axis i‖ :=
            add_le_add_right (mul_le_mul_of_nonneg_right hs' (norm_nonneg _)) _
          _ = _ := by rw [one_mul]
      exact (growth_split hC hn t _).trans (by dsimp [M]; gcongr)
  have H := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := normal1.restrict (Ioi a)) (x₀ := 0) (s := Metric.ball 0 1)
    (F := fun s t => f (t,x+s • axis i)) (F' := fun s t => g (t,x+s • axis i))
    (bound := fun t => M * (1+‖t‖)^n) (Metric.ball_mem_nhds _ zero_lt_one)
    (Eventually.of_forall fun _ => (fiber_integrable hf _).restrict.aestronglyMeasurable)
    (fiber_integrable hf _).restrict (fiber_integrable hg _).restrict.aestronglyMeasurable hb
    ((normal_moment n).const_mul M).restrict
    (ae_of_all _ fun t s _ => along_recenter (hd t) x s)).2
  simpa only [gaussianTail, HasLineDerivAt, zero_smul, add_zero] using H

theorem moving_tail (hf : CPoly f) (hg : CPoly g)
    (hd : ∀ t, PartialAlong i (fun x => f (t,x)) (fun x => g (t,x)))
    {u u' : Point ι → ℝ} (hu : PartialAlong i u u') :
    PartialAlong i (fun x => gaussianTail f (u x,x))
      (fun x => gaussianTail g (u x,x) + -(density (u x) * f (u x,x)) * u' x) :=
  along_graph (tail_vertical hf) (tail_horizontal hf hg hd)
    ((density_cont.comp continuous_fst).mul hf.1).neg (gaussianTail_cpoly hg).1 hu

end Moving

end Cubature
