import Theory.Gauss
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Calculus.FDeriv.Partial
import Mathlib.Analysis.Calculus.ContDiff.Deriv
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Tail integrals `∫_{t > s} θ(t, y) ρ(t) dt` and the jump lemma
-/

open MeasureTheory Filter Topology Set

namespace Cubature

/-- Tail integral `∫_{t > s} g(t, y) ρ(t) dt`. -/
noncomputable def tailInt (g : ℝ × ℝ → ℝ) (s y : ℝ) : ℝ :=
  ∫ t in Ioi s, g (t, y) * stdNormalPDF t

/-- Partial derivative in the second variable, as a function on `ℝ × ℝ`. -/
noncomputable def pd₂ (θ : ℝ × ℝ → ℝ) : ℝ × ℝ → ℝ := fun p => deriv (fun y' => θ (p.1, y')) p.2

lemma PolyBound.integrable {g : ℝ × ℝ → ℝ} (hg : Continuous g) (hb : PolyBound g) (y : ℝ) :
    Integrable (fun t => g (t, y) * stdNormalPDF t) := by
  obtain ⟨K, N, hK0, hK⟩ := hb.local y
  refine (integrable_dom K N).mono'
    ((hg.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable (ae_of_all _ fun t => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
  exact mul_le_mul_of_nonneg_right (hK t y (by simp)) (stdNormalPDF_nonneg t)

/-- Joint continuity of `(s, y) ↦ ∫_{t > s} g(t, y) ρ(t) dt`. -/
lemma continuous_tailInt {g : ℝ × ℝ → ℝ} (hg : Continuous g) (hb : PolyBound g) :
    Continuous fun p : ℝ × ℝ => tailInt g p.1 p.2 := by
  have heq : (fun p : ℝ × ℝ => tailInt g p.1 p.2) =
      fun p => ∫ t, Set.indicator (Ioi p.1) (fun t => g (t, p.2) * stdNormalPDF t) t := by
    funext p
    rw [integral_indicator measurableSet_Ioi]
    rfl
  rw [heq, continuous_iff_continuousAt]
  rintro ⟨s₀, y₀⟩
  obtain ⟨K, N, hK0, hK⟩ := hb.local y₀
  apply continuousAt_of_dominated (bound := fun t => K * (1 + |t|) ^ N * stdNormalPDF t)
  · exact Eventually.of_forall fun p => ((hg.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable.indicator measurableSet_Ioi
  · have hnear : ∀ᶠ p : ℝ × ℝ in 𝓝 (s₀, y₀), |p.2 - y₀| < 1 := by
      have hc : Continuous fun p : ℝ × ℝ => |p.2 - y₀| :=
        (continuous_snd.sub continuous_const).abs
      have h0 : |(s₀, y₀).2 - y₀| < 1 := by simp
      exact (hc.tendsto (s₀, y₀)).eventually (gt_mem_nhds h0)
    filter_upwards [hnear] with p hp
    refine ae_of_all _ fun t => ?_
    rw [Real.norm_eq_abs]
    by_cases ht : t ∈ Ioi p.1
    · rw [Set.indicator_of_mem ht, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
      exact mul_le_mul_of_nonneg_right (hK t p.2 hp) (stdNormalPDF_nonneg t)
    · rw [Set.indicator_of_notMem ht, abs_zero]
      have := stdNormalPDF_nonneg t
      positivity
  · exact integrable_dom K N
  · have hne : ∀ᵐ t ∂(volume : Measure ℝ), t ≠ s₀ := by simp [ae_iff]
    filter_upwards [hne] with t ht
    rcases ht.lt_or_gt with hlt | hgt
    · have hev : ∀ᶠ p : ℝ × ℝ in 𝓝 (s₀, y₀),
          Set.indicator (Ioi p.1) (fun t => g (t, p.2) * stdNormalPDF t) t = 0 := by
        filter_upwards [(continuous_fst.tendsto (s₀, y₀)).eventually (lt_mem_nhds hlt)] with p hp
        exact Set.indicator_of_notMem (by simp only [mem_Ioi, not_lt]; exact hp.le) _
      exact continuousAt_const.congr (hev.mono fun p hp => hp.symm)
    · have hev : ∀ᶠ p : ℝ × ℝ in 𝓝 (s₀, y₀),
          Set.indicator (Ioi p.1) (fun t => g (t, p.2) * stdNormalPDF t) t =
            g (t, p.2) * stdNormalPDF t := by
        filter_upwards [(continuous_fst.tendsto (s₀, y₀)).eventually (gt_mem_nhds hgt)] with p hp
        exact Set.indicator_of_mem (by simpa using hp) _
      have hc : Continuous fun p : ℝ × ℝ => g (t, p.2) * stdNormalPDF t :=
        (hg.comp (continuous_const.prodMk continuous_snd)).mul continuous_const
      exact hc.continuousAt.congr (hev.mono fun p hp => hp.symm)

/-- Derivative of the tail integral in the lower limit. -/
lemma hasDerivAt_tailInt_fst {g : ℝ × ℝ → ℝ} (hg : Continuous g) (hb : PolyBound g) (s y : ℝ) :
    HasDerivAt (fun s' => tailInt g s' y) (-(g (s, y) * stdNormalPDF s)) s := by
  set f : ℝ → ℝ := fun t => g (t, y) * stdNormalPDF t with hf_def
  have hfc : Continuous f :=
    (hg.comp (continuous_id.prodMk continuous_const)).mul continuous_stdNormalPDF
  have hfi : Integrable f := hb.integrable hg y
  have heq : (fun s' => tailInt g s' y) = fun s' => (∫ t in Ioi s, f t) - ∫ t in s..s', f t := by
    funext s'
    rw [← intervalIntegral.integral_Ioi_sub_Ioi' hfi.integrableOn hfi.integrableOn]
    simp only [tailInt, f]
    ring
  rw [heq]
  have h := intervalIntegral.integral_hasDerivAt_right (hfc.intervalIntegrable s s)
    (hfc.stronglyMeasurableAtFilter _ _) hfc.continuousAt
  exact ((hasDerivAt_const s _).sub h).congr_deriv (by simp [f])

/-- Derivative of the tail integral in the parameter `y` (differentiation under the integral). -/
lemma hasDerivAt_tailInt_snd {θ θ₁ : ℝ × ℝ → ℝ} (hθ : Continuous θ) (hb : PolyBound θ)
    (hθ₁ : Continuous θ₁) (hb₁ : PolyBound θ₁)
    (hd : ∀ t y, HasDerivAt (fun y' => θ (t, y')) (θ₁ (t, y)) y) (s y₀ : ℝ) :
    HasDerivAt (fun y => tailInt θ s y) (tailInt θ₁ s y₀) y₀ := by
  obtain ⟨K, N, hK0, hK⟩ := hb₁.local y₀
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := (volume : Measure ℝ).restrict (Ioi s))
    (F := fun y t => θ (t, y) * stdNormalPDF t) (F' := fun y t => θ₁ (t, y) * stdNormalPDF t)
    (x₀ := y₀) (bound := fun t => K * (1 + |t|) ^ N * stdNormalPDF t)
    (Metric.ball_mem_nhds y₀ one_pos) ?_ ?_ ?_ ?_ ?_ ?_
  · exact key.2
  · exact Eventually.of_forall fun y => ((hθ.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable
  · exact (hb.integrable hθ y₀).integrableOn
  · exact ((hθ₁.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable
  · refine ae_of_all _ fun t y hy => ?_
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
    exact mul_le_mul_of_nonneg_right
      (hK t y (by simpa [Metric.mem_ball, Real.dist_eq] using hy)) (stdNormalPDF_nonneg t)
  · exact (integrable_dom K N).integrableOn
  · exact ae_of_all _ fun t y _ => (hd t y).mul_const _

lemma continuous_smulRight_one {X : Type*} [TopologicalSpace X] {c : X → ℝ} (hc : Continuous c) :
    Continuous fun x => (1 : ℝ →L[ℝ] ℝ).smulRight (c x) := by
  have : (fun x => (1 : ℝ →L[ℝ] ℝ).smulRight (c x)) = fun x => c x • (1 : ℝ →L[ℝ] ℝ) := by
    funext x
    ext
    simp
  rw [this]
  exact hc.smul continuous_const

/-- **Leibniz rule with a moving lower limit**: the derivative of `y ↦ ∫_{t > ψ(y)} θ(t, y) ρ(t) dt`
is `-θ(ψ(y), y) ρ(ψ(y)) ψ'(y) + ∫_{t > ψ(y)} ∂₂θ(t, y) ρ(t) dt`. -/
lemma hasDerivAt_tailInt_comp {θ θ₁ : ℝ × ℝ → ℝ} (hθ : Continuous θ) (hb : PolyBound θ)
    (hθ₁ : Continuous θ₁) (hb₁ : PolyBound θ₁)
    (hd : ∀ t y, HasDerivAt (fun y' => θ (t, y')) (θ₁ (t, y)) y)
    {ψ : ℝ → ℝ} {ψ' y₀ : ℝ} (hψ : HasDerivAt ψ ψ' y₀) :
    HasDerivAt (fun y => tailInt θ (ψ y) y)
      (-(θ (ψ y₀, y₀) * stdNormalPDF (ψ y₀)) * ψ' + tailInt θ₁ (ψ y₀) y₀) y₀ := by
  have hc₁ : Continuous fun p : ℝ × ℝ =>
      (1 : ℝ →L[ℝ] ℝ).smulRight (-(θ (p.1, p.2) * stdNormalPDF p.1)) :=
    continuous_smulRight_one ((hθ.mul (continuous_stdNormalPDF.comp continuous_fst)).neg)
  have hc₂ : Continuous fun p : ℝ × ℝ => (1 : ℝ →L[ℝ] ℝ).smulRight (tailInt θ₁ p.1 p.2) :=
    continuous_smulRight_one (continuous_tailInt hθ₁ hb₁)
  have hstrict := hasStrictFDerivAt_uncurry_coprod (𝕜 := ℝ) (u := (ψ y₀, y₀))
    (f := fun s y => tailInt θ s y)
    (f₁ := fun s y => (1 : ℝ →L[ℝ] ℝ).smulRight (-(θ (s, y) * stdNormalPDF s)))
    (f₂ := fun s y => (1 : ℝ →L[ℝ] ℝ).smulRight (tailInt θ₁ s y))
    (Eventually.of_forall fun v => (hasDerivAt_tailInt_fst hθ hb v.1 v.2).hasFDerivAt)
    (Eventually.of_forall fun v => (hasDerivAt_tailInt_snd hθ hb hθ₁ hb₁ hd v.1 v.2).hasFDerivAt)
    hc₁.continuousAt hc₂.continuousAt
  have hpath : HasDerivAt (fun y => (ψ y, y)) (ψ', 1) y₀ := hψ.prodMk (hasDerivAt_id y₀)
  have h := HasFDerivAt.comp_hasDerivAt (f := fun y => (ψ y, y)) y₀ hstrict.hasFDerivAt hpath
  refine h.congr_deriv ?_
  simp [Function.HasUncurry.uncurry, ContinuousLinearMap.coprod_apply]
  ring

lemma hasDerivAt_pd₂ {θ : ℝ × ℝ → ℝ} (hθ : Differentiable ℝ θ) (t y : ℝ) :
    HasDerivAt (fun y' => θ (t, y')) (pd₂ θ (t, y)) y := by
  have h : DifferentiableAt ℝ (fun y' => θ (t, y')) y :=
    (HasFDerivAt.comp_hasDerivAt (f := fun y' => (t, y')) y (hθ (t, y)).hasFDerivAt
      ((hasDerivAt_const y t).prodMk (hasDerivAt_id y))).differentiableAt
  exact h.hasDerivAt

lemma pd₂_eq_fderiv {θ : ℝ × ℝ → ℝ} (hθ : Differentiable ℝ θ) :
    pd₂ θ = fun p => fderiv ℝ θ p (0, 1) := by
  funext p
  have h := HasFDerivAt.comp_hasDerivAt (f := fun y' => (p.1, y')) p.2 (hθ (p.1, p.2)).hasFDerivAt
    ((hasDerivAt_const p.2 p.1).prodMk (hasDerivAt_id p.2))
  exact h.deriv

lemma contDiff_pd₂ {θ : ℝ × ℝ → ℝ} {k : ℕ} (hθ : ContDiff ℝ (k + 1) θ) :
    ContDiff ℝ k (pd₂ θ) := by
  rw [pd₂_eq_fderiv (hθ.differentiable (by simp))]
  exact (hθ.fderiv_right le_rfl).clm_apply contDiff_const

lemma iteratedDeriv_pd₂ (θ : ℝ × ℝ → ℝ) (b : ℕ) (t y : ℝ) :
    iteratedDeriv b (fun y' => pd₂ θ (t, y')) y =
      iteratedDeriv (b + 1) (fun y' => θ (t, y')) y := by
  rw [iteratedDeriv_succ']
  rfl

/-- **Jump lemma.** If `θ ∈ C^{m+1}(ℝ²)`, `ψ ∈ C^{m+1}(ℝ)`, and the `y`-derivatives
`∂₂^b θ` (`b ≤ m + 1`) have polynomial growth, then `y ↦ ∫_{t > ψ(y)} θ(t, y) ρ(t) dt` is
`C^{m+1}`. -/
theorem contDiff_tailInt_comp (ψ : ℝ → ℝ) (m : ℕ) : ∀ θ : ℝ × ℝ → ℝ, ContDiff ℝ (m + 1) θ →
    ContDiff ℝ (m + 1) ψ →
    (∀ b ≤ m + 1, PolyBound fun p => iteratedDeriv b (fun y' => θ (p.1, y')) p.2) →
    ContDiff ℝ (m + 1) (fun y => tailInt θ (ψ y) y) := by
  induction m with
  | zero =>
    intro θ hθ hψ hb
    simp only [Nat.cast_zero, zero_add] at hθ hψ ⊢
    have hθd : Differentiable ℝ θ := hθ.differentiable (by simp)
    have hθ₁c : Continuous (pd₂ θ) := (contDiff_pd₂ (k := 0) (by simpa using hθ)).continuous
    have hb0 : PolyBound θ := by
      obtain ⟨C, N, hC⟩ := hb 0 (by norm_num)
      exact ⟨C, N, fun t y => by simpa using hC t y⟩
    have hb1 : PolyBound (pd₂ θ) := by
      obtain ⟨C, N, hC⟩ := hb 1 le_rfl
      exact ⟨C, N, fun t y => by simpa [iteratedDeriv_one, pd₂] using hC t y⟩
    have hψd : Differentiable ℝ ψ := hψ.differentiable (by simp)
    have hderiv : ∀ y, HasDerivAt (fun y => tailInt θ (ψ y) y)
        (-(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y) y :=
      fun y => hasDerivAt_tailInt_comp hθ.continuous hb0 hθ₁c hb1 (hasDerivAt_pd₂ hθd)
        (hψd y).hasDerivAt
    rw [contDiff_one_iff_deriv]
    refine ⟨fun y => (hderiv y).differentiableAt, ?_⟩
    rw [show deriv (fun y => tailInt θ (ψ y) y) = fun y =>
        -(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y from
      funext fun y => (hderiv y).deriv]
    have hψc := hψ.continuous
    have hψ'c : Continuous (deriv ψ) := hψ.continuous_deriv le_rfl
    exact (((hθ.continuous.comp (hψc.prodMk continuous_id)).mul
      (continuous_stdNormalPDF.comp hψc)).neg.mul hψ'c).add
      ((continuous_tailInt hθ₁c hb1).comp (hψc.prodMk continuous_id))
  | succ m ih =>
    intro θ hθ hψ hb
    have hθd : Differentiable ℝ θ := hθ.differentiable (by simp)
    have hθ₁ : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) (pd₂ θ) := contDiff_pd₂ hθ
    have hb0 : PolyBound θ := by
      obtain ⟨C, N, hC⟩ := hb 0 (by norm_num)
      exact ⟨C, N, fun t y => by simpa using hC t y⟩
    have hb1 : PolyBound (pd₂ θ) := by
      obtain ⟨C, N, hC⟩ := hb 1 (by omega)
      exact ⟨C, N, fun t y => by simpa [iteratedDeriv_one, pd₂] using hC t y⟩
    have hψd : Differentiable ℝ ψ := hψ.differentiable (by simp)
    have hderiv : ∀ y, HasDerivAt (fun y => tailInt θ (ψ y) y)
        (-(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y) y :=
      fun y => hasDerivAt_tailInt_comp hθ.continuous hb0 hθ₁.continuous hb1 (hasDerivAt_pd₂ hθd)
        (hψd y).hasDerivAt
    rw [contDiff_succ_iff_deriv]
    refine ⟨fun y => (hderiv y).differentiableAt, by simp, ?_⟩
    rw [show deriv (fun y => tailInt θ (ψ y) y) = fun y =>
        -(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y from
      funext fun y => (hderiv y).deriv]
    have hψ' : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) (deriv ψ) := (contDiff_succ_iff_deriv.1 hψ).2.2
    have hψm : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) ψ := hψ.of_le le_self_add
    have hθm : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) θ := hθ.of_le le_self_add
    have hpath : ContDiff ℝ ((m + 1 : ℕ) : WithTop ℕ∞) fun y => (ψ y, y) :=
      hψm.prodMk contDiff_id
    refine ContDiff.add (((hθm.comp hpath).mul (contDiff_stdNormalPDF.comp hψm)).neg.mul hψ') ?_
    have := ih (pd₂ θ) (by simpa using hθ₁) (by simpa using hψm) (fun b hbm => by
      obtain ⟨C, N, hC⟩ := hb (b + 1) (by omega)
      exact ⟨C, N, fun t y => by
        have h := hC t y
        simp only at h ⊢
        rw [iteratedDeriv_pd₂]
        exact h⟩)
    simpa using this

end Cubature
