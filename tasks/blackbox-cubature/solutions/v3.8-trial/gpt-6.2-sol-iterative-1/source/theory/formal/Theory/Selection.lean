import Theory.Certified
import Mathlib.Probability.Moments.Variance

namespace Cubature

open MeasureTheory ProbabilityTheory
open scoped BigOperators

noncomputable def varianceChoice (v₀ v₁ score : ℝ) : ℝ :=
  if score < 0 then v₁ else v₀

theorem variance_choice_regret (v₀ v₁ score : ℝ) :
    0 ≤ varianceChoice v₀ v₁ score - min v₀ v₁ ∧
    varianceChoice v₀ v₁ score - min v₀ v₁ ≤ |score-(v₁-v₀)| := by
  unfold varianceChoice
  by_cases h : score < 0 <;> by_cases h' : v₀ ≤ v₁
  · rw [if_pos h,min_eq_left h',abs_of_nonpos (by linarith)]
    constructor <;> linarith
  · rw [if_pos h,min_eq_right (le_of_not_ge h')]
    simp
  · rw [if_neg h,min_eq_left h']
    simp
  · rw [if_neg h,min_eq_right (le_of_not_ge h'),abs_of_nonneg (by linarith)]
    constructor <;> linarith

/-- Difference in squared pair losses, with the two controls sharing the
same pair. It estimates a difference of variances without knowing an
integral or estimating the mean of either residual. -/
noncomputable def pairedLoss (f q : X → ℝ) (a b : X) : ℝ :=
  let dy := f a-f b
  let dq := q a-q b
  dq^2/2-dy*dq

theorem pairedLoss_mean {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] (f q : X → ℝ)
    (hf : MemLp f 2 μ) (hres : MemLp (fun x => f x-q x) 2 μ) :
    (∫ x : X × X, pairedLoss f q x.1 x.2 ∂μ.prod μ) =
    variance (fun x => f x-q x) μ - variance f μ := by
  let r := fun x => f x-q x
  have hf' : Integrable f μ := hf.integrable (by norm_num)
  have hr' : Integrable r μ := hres.integrable (by norm_num)
  have hfs : Integrable (fun x => f x^2) μ := hf.integrable_sq
  have hrs : Integrable (fun x => r x^2) μ := hres.integrable_sq
  have hI (g : X → ℝ) (hg : Integrable g μ) (hg2 : Integrable (fun x => g x^2) μ) :
      Integrable (fun x : X × X => (g x.1 - g x.2)^2/2) (μ.prod μ) := by
    have ha : Integrable (fun x : X × X => (g x.1)^2) (μ.prod μ) := hg2.comp_fst μ
    have hb : Integrable (fun x : X × X => (g x.2)^2) (μ.prod μ) := hg2.comp_snd μ
    have hc : Integrable (fun x : X × X => g x.1*g x.2) (μ.prod μ) := hg.mul_prod hg
    have e : (fun x : X × X => (g x.1-g x.2)^2/2) =
        (fun x => ((g x.1)^2+(g x.2)^2-2*(g x.1*g x.2))/2) := by
      funext x
      ring
    rw [e]
    exact ((ha.add hb).sub (hc.const_mul 2)).div_const 2
  have he : (fun x : X × X => pairedLoss f q x.1 x.2) =
      (fun x => (r x.1-r x.2)^2/2-(f x.1-f x.2)^2/2) := by
    funext x
    dsimp [pairedLoss,r]
    ring
  rw [he,integral_sub (hI r hr' hrs) (hI f hf' hfs),
    paired_dispersion r hr' hrs,paired_dispersion f hf' hfs,
    variance_eq_sub hres,variance_eq_sub hf]
  rfl

/-- Probability of making a variance decision of regret at least `t`. The
event includes all fits for which either of the two controls is worse. -/
theorem variance_gate_failure {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] {m : ℕ} (hm : 0 < m) (D : X → ℝ)
    (hD : MemLp D 2 μ) (v₀ v₁ t M : ℝ) (ht : 0 < t)
    (hmean : (∫ x, D x ∂μ) = v₁-v₀)
    (hvar : variance D μ ≤ M) :
    (Measure.pi (fun _ : Fin m => μ)).real
        {x : Fin m → X |
          t ≤ varianceChoice v₀ v₁ ((∑ i, D (x i))/(m : ℝ))-min v₀ v₁} ≤ M/((m : ℝ)*t^2) := by
  let ν := Measure.pi (fun _ : Fin m => μ)
  let S := fun x : Fin m → X => (∑ i, D (x i))/(m : ℝ)
  have h0 : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hp : (0 : ℝ) < m := by exact_mod_cast hm
  have hmp (i : Fin m) : MeasurePreserving (fun x : Fin m → X => x i) ν μ :=
    measurePreserving_eval _ i
  have hLp (i : Fin m) : MemLp (fun x : Fin m → X => D (x i)) 2 ν :=
    hD.comp_measurePreserving (hmp i)
  have hS : MemLp S 2 ν := by
    have hsum : MemLp (fun x : Fin m → X => ∑ i : Fin m, D (x i)) 2 ν :=
      memLp_finsetSum Finset.univ (fun i _ => hLp i)
    simpa [S,div_eq_inv_mul] using hsum.const_mul (m : ℝ)⁻¹
  have hZ (i : Fin m) : (∫ x : Fin m → X, D (x i) ∂ν) = v₁-v₀ :=
    calc
      _ = ∫ z, D z ∂Measure.map (fun x : Fin m → X => x i) ν := by
        symm
        apply integral_map (hmp i).measurable.aemeasurable
        rw [(hmp i).map_eq]
        exact hD.aestronglyMeasurable
      _ = _ := by rw [(hmp i).map_eq,hmean]
  have hSM : (∫ x, S x ∂ν) = v₁-v₀ := by
    unfold S
    rw [integral_div,integral_finsetSum _ (fun i _ => (hLp i).integrable (by norm_num))]
    simp_rw [hZ]
    simp
    field_simp
  have hVS : variance S ν = variance D μ/(m : ℝ) := by
    unfold S
    simp_rw [div_eq_inv_mul]
    rw [variance_const_mul]
    have hu :
        variance (fun x : Fin m → X => ∑ i, D (x i)) ν =
          ∑ _ : Fin m, variance D μ :=
      by
        have heq : (∑ i : Fin m, fun x : Fin m → X => D (x i)) =
            (fun x : Fin m → X => ∑ i : Fin m, D (x i)) := by
          funext x
          simp
        rw [← heq]
        exact variance_sum_pi (X := fun _ : Fin m => D) (fun _ => hD)
    rw [hu]
    simp
    field_simp
  have hsub : {x | t ≤ varianceChoice v₀ v₁ (S x)-min v₀ v₁} ⊆ {x | t ≤ |S x-(v₁-v₀)|} :=
    fun x h => h.trans (variance_choice_regret v₀ v₁ (S x)).2
  have hI : Integrable (fun x => (S x-(v₁-v₀))^2) ν := by
    apply MemLp.integrable_sq
    exact hS.sub (memLp_const _)
  have hsec : (∫ x, (S x-(v₁-v₀))^2 ∂ν) ≤ M/(m : ℝ) := by
    rw [← hSM,← variance_eq_integral hS.aemeasurable,hVS]
    exact div_le_div_of_nonneg_right hvar hp.le
  have h := (measureReal_mono (μ := ν) hsub).trans
    (projected_failure_le S (v₁-v₀) t (M/(m : ℝ)) ht hI hsec)
  simpa [ν,S,div_div] using h

theorem pairedLoss_variance_bound {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] (f q : X → ℝ)
    (hf : MemLp f 2 μ)
    (hD : MemLp (fun x : X × X => pairedLoss f q x.1 x.2) 2 (μ.prod μ))
    (Q : ℝ) (hQ : 0 ≤ Q) (hq : ∀ a b, |q a-q b| ≤ Q) :
    variance (fun x : X × X => pairedLoss f q x.1 x.2) (μ.prod μ) ≤
      Q^4/2 + 4*Q^2*variance f μ := by
  have hf' : Integrable f μ := hf.integrable (by norm_num)
  have hfs : Integrable (fun x => f x^2) μ := hf.integrable_sq
  have hLf : Integrable (fun x : X × X => (f x.1-f x.2)^2) (μ.prod μ) := by
    have h1 : Integrable (fun x : X × X => f x.1^2) (μ.prod μ) := hfs.comp_fst μ
    have h2 : Integrable (fun x : X × X => f x.2^2) (μ.prod μ) := hfs.comp_snd μ
    have h3 : Integrable (fun x : X × X => f x.1*f x.2) (μ.prod μ) := hf'.mul_prod hf'
    have h : (fun x : X × X => (f x.1-f x.2)^2) =
         (fun x => f x.1^2+f x.2^2-2*(f x.1*f x.2)) := by
      funext x
      ring
    rw [h]
    exact (h1.add h2).sub (h3.const_mul 2)
  have hpoint (w : X × X) : (pairedLoss f q w.1 w.2)^2 ≤
      Q^4/2 + (2*Q^2)*(f w.1-f w.2)^2 := by
    let d := q w.1-q w.2
    let b := f w.1-f w.2
    have h := pow_le_pow_left₀ (abs_nonneg _) (hq w.1 w.2) 2
    rw [sq_abs] at h
    change d^2 ≤ Q^2 at h
    have hsq := mul_le_mul h h (sq_nonneg d) (sq_nonneg Q)
    have hprod := mul_le_mul_of_nonneg_right h (sq_nonneg b)
    have heq : pairedLoss f q w.1 w.2 = d^2/2-b*d := rfl
    rw [heq]
    change (d^2/2-b*d)^2 ≤ Q^4/2+(2*Q^2)*b^2
    nlinarith only [hsq,hprod,sq_nonneg (d^2/2+b*d)]
  have hp := paired_dispersion f hf' hfs
  have hV := variance_eq_sub hf
  change variance f μ = (∫ x, f x^2 ∂μ) - (∫ x, f x ∂μ)^2 at hV
  rw [integral_div,← hV] at hp
  have ha : (∫ x : X × X, (f x.1-f x.2)^2 ∂μ.prod μ) = 2*variance f μ := by linarith
  have hI : Integrable (fun w : X × X => Q^4/2+(2*Q^2)*(f w.1-f w.2)^2) (μ.prod μ) :=
    (integrable_const (Q^4/2)).add (hLf.const_mul (2*Q^2))
  calc
    _ ≤ ∫ x : X × X, (pairedLoss f q x.1 x.2)^2 ∂μ.prod μ :=
      variance_le_expectation_sq hD.aestronglyMeasurable
    _ ≤ _ := integral_mono hD.integrable_sq hI hpoint
    _ = _ := by
      have h := integral_add (integrable_const (Q^4/2)) (hLf.const_mul (2*Q^2))
      rw [h,integral_const,integral_const_mul,ha]
      simp
      ring

end Cubature
