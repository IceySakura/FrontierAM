import Mathlib.Analysis.Calculus.ImplicitFunction.Bivariate
import Mathlib.Analysis.Calculus.ContDiff.Deriv
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Topology.Order.IntermediateValue

/-!
# The kink location `ψ(y)`: the root of `t ↦ φ(t, y)`

Existence (intermediate value theorem), continuity, and `C^k` regularity (implicit function
theorem + bootstrapping `ψ' = -∂₂φ(ψ, y) / ∂₁φ(ψ, y)`).
-/

open Filter Topology Set

namespace Cubature

variable {φ : ℝ × ℝ → ℝ} {δ : ℝ}

lemma exists_root (hδ : 0 < δ) (hφc : Continuous φ)
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y)) (y : ℝ) :
    ∃ t, φ (t, y) = 0 := by
  set a := |φ (0, y)| / δ with ha
  have ha0 : 0 ≤ a := by positivity
  have hδa : δ * a = |φ (0, y)| := by rw [ha]; field_simp
  have h1 : φ (-a, y) ≤ 0 := by
    have h := hmono y (-a) 0 (by linarith)
    rw [sub_neg_eq_add, zero_add, hδa] at h
    linarith [le_abs_self (φ (0, y))]
  have h2 : 0 ≤ φ (a, y) := by
    have h := hmono y 0 a ha0
    rw [sub_zero, hδa] at h
    linarith [neg_abs_le (φ (0, y))]
  obtain ⟨t, -, ht⟩ := intermediate_value_Icc (show -a ≤ a by linarith)
    ((hφc.comp (continuous_id.prodMk continuous_const)).continuousOn) ⟨h1, h2⟩
  exact ⟨t, ht⟩

lemma root_dist (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (y y₀ : ℝ) :
    δ * |ψ y - ψ y₀| ≤ |φ (ψ y₀, y)| := by
  rcases le_total (ψ y₀) (ψ y) with h | h
  · have h' := hmono y (ψ y₀) (ψ y) h
    rw [hψ y] at h'
    rw [abs_of_nonneg (sub_nonneg.2 h)]
    linarith [neg_abs_le (φ (ψ y₀, y))]
  · have h' := hmono y (ψ y) (ψ y₀) h
    rw [hψ y] at h'
    rw [abs_of_nonpos (sub_nonpos.2 h), neg_sub]
    linarith [le_abs_self (φ (ψ y₀, y))]

lemma continuous_root (hδ : 0 < δ) (hφc : Continuous φ)
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) : Continuous ψ := by
  rw [continuous_iff_continuousAt]
  intro y₀
  rw [ContinuousAt, tendsto_iff_norm_sub_tendsto_zero]
  have h1 : Tendsto (fun y => |φ (ψ y₀, y)| / δ) (𝓝 y₀) (𝓝 0) := by
    have hc : Continuous fun y => φ (ψ y₀, y) := hφc.comp (continuous_const.prodMk continuous_id)
    have := ((hc.tendsto y₀).abs).div_const δ
    simpa [hψ y₀] using this
  refine squeeze_zero (fun y => norm_nonneg _) (fun y => ?_) h1
  rw [Real.norm_eq_abs, le_div_iff₀ hδ, mul_comm]
  exact root_dist hmono hψ y y₀

lemma continuous_smulRight_one' {X : Type*} [TopologicalSpace X] {c : X → ℝ} (hc : Continuous c) :
    Continuous fun x => (1 : ℝ →L[ℝ] ℝ).smulRight (c x) := by
  have : (fun x => (1 : ℝ →L[ℝ] ℝ).smulRight (c x)) = fun x => c x • (1 : ℝ →L[ℝ] ℝ) := by
    funext x
    ext
    simp
  rw [this]
  exact hc.smul continuous_const

/-- Differentiability of the root via the implicit function theorem, with
`ψ' = -∂₂φ(ψ, y) / ∂₁φ(ψ, y)`. -/
lemma hasDerivAt_root (hφ : ContDiff ℝ 1 φ) (hpos : ∀ p, fderiv ℝ φ p (1, 0) ≠ 0)
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ) (y₀ : ℝ) :
    HasDerivAt ψ (-(fderiv ℝ φ (ψ y₀, y₀) (0, 1)) / fderiv ℝ φ (ψ y₀, y₀) (1, 0)) y₀ := by
  set D₁ : ℝ × ℝ → ℝ := fun p => fderiv ℝ φ p (1, 0) with hD₁
  set D₂ : ℝ × ℝ → ℝ := fun p => fderiv ℝ φ p (0, 1) with hD₂
  have hdiff : Differentiable ℝ φ := hφ.differentiable (by simp)
  have hDc : Continuous (fderiv ℝ φ) := hφ.continuous_fderiv (by simp)
  have hD₁c : Continuous D₁ := hDc.clm_apply continuous_const
  have hD₂c : Continuous D₂ := hDc.clm_apply continuous_const
  have hd₁ : ∀ t y, HasDerivAt (fun t' => φ (t', y)) (D₁ (t, y)) t := fun t y =>
    HasFDerivAt.comp_hasDerivAt (f := fun t' => (t', y)) t (hdiff (t, y)).hasFDerivAt
      ((hasDerivAt_id t).prodMk (hasDerivAt_const t y))
  have hd₂ : ∀ t y, HasDerivAt (fun y' => φ (t, y')) (D₂ (t, y)) y := fun t y =>
    HasFDerivAt.comp_hasDerivAt (f := fun y' => (t, y')) y (hdiff (t, y)).hasFDerivAt
      ((hasDerivAt_const y t).prodMk (hasDerivAt_id y))
  have hne : D₁ (ψ y₀, y₀) ≠ 0 := hpos _
  have if₂u : ((1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (ψ y₀, y₀))).IsInvertible :=
    ContinuousLinearMap.IsInvertible.of_inverse
      (g := (1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (ψ y₀, y₀))⁻¹) (by ext; simp [hne]) (by ext; simp [hne])
  have hdf₁ : ∀ᶠ v : ℝ × ℝ in 𝓝 (y₀, ψ y₀), HasFDerivAt (fun x => φ (v.2, x))
      ((1 : ℝ →L[ℝ] ℝ).smulRight (D₂ (v.2, v.1))) v.1 :=
    Eventually.of_forall fun v => (hd₂ v.2 v.1).hasFDerivAt
  have hdf₂ : ∀ᶠ v : ℝ × ℝ in 𝓝 (y₀, ψ y₀), HasFDerivAt (fun x => φ (x, v.1))
      ((1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (v.2, v.1))) v.2 :=
    Eventually.of_forall fun v => (hd₁ v.2 v.1).hasFDerivAt
  have hcf₁ : ContinuousAt (fun v : ℝ × ℝ => (1 : ℝ →L[ℝ] ℝ).smulRight (D₂ (v.2, v.1)))
      (y₀, ψ y₀) :=
    (continuous_smulRight_one' (hD₂c.comp (continuous_snd.prodMk continuous_fst))).continuousAt
  have hcf₂ : ContinuousAt (fun v : ℝ × ℝ => (1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (v.2, v.1)))
      (y₀, ψ y₀) :=
    (continuous_smulRight_one' (hD₁c.comp (continuous_snd.prodMk continuous_fst))).continuousAt
  have heq := eventually_apply_eq_iff_implicitFunctionOfBivariate (u := (y₀, ψ y₀))
    (f := fun y t => φ (t, y))
    (f₁ := fun y t => (1 : ℝ →L[ℝ] ℝ).smulRight (D₂ (t, y)))
    (f₂ := fun y t => (1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (t, y))) hdf₁ hdf₂ hcf₁ hcf₂ if₂u
  have hstrict := hasStrictFDerivAt_implicitFunctionOfBivariate (u := (y₀, ψ y₀))
    (f := fun y t => φ (t, y))
    (f₁ := fun y t => (1 : ℝ →L[ℝ] ℝ).smulRight (D₂ (t, y)))
    (f₂ := fun y t => (1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (t, y))) hdf₁ hdf₂ hcf₁ hcf₂ if₂u
  have hpath : Tendsto (fun y => (y, ψ y)) (𝓝 y₀) (𝓝 (y₀, ψ y₀)) :=
    (continuous_id.prodMk hψc).tendsto y₀
  have hge := (hpath.eventually heq).mono fun y hy => hy.1 (by simp [hψ])
  have hψd : DifferentiableAt ℝ ψ y₀ :=
    hstrict.differentiableAt.congr_of_eventuallyEq (hge.mono fun y hy => hy.symm)
  have hcomp := HasFDerivAt.comp_hasDerivAt (f := fun y => (ψ y, y)) y₀
    (hdiff (ψ y₀, y₀)).hasFDerivAt (hψd.hasDerivAt.prodMk (hasDerivAt_id y₀))
  have hzero : HasDerivAt (fun y => φ (ψ y, y)) 0 y₀ := by
    simp only [hψ]
    exact hasDerivAt_const _ _
  have huniq := hcomp.unique hzero
  have hlin : fderiv ℝ φ (ψ y₀, y₀) (deriv ψ y₀, 1) =
      deriv ψ y₀ * D₁ (ψ y₀, y₀) + D₂ (ψ y₀, y₀) := by
    have : ((deriv ψ y₀, 1) : ℝ × ℝ) = deriv ψ y₀ • ((1, 0) : ℝ × ℝ) + ((0, 1) : ℝ × ℝ) := by
      ext <;> simp
    rw [this, map_add, map_smul, smul_eq_mul]
  have hval : deriv ψ y₀ = -(D₂ (ψ y₀, y₀)) / D₁ (ψ y₀, y₀) := by
    rw [eq_div_iff hne]
    linarith
  rw [← hval]
  exact hψd.hasDerivAt

/-- `C^k` regularity of the root, `k ≥ 1`, from `φ ∈ C^k` and `∂₁φ ≠ 0`. -/
lemma contDiff_root {k : ℕ} (hk : 1 ≤ k) (hφ : ContDiff ℝ k φ)
    (hpos : ∀ p, fderiv ℝ φ p (1, 0) ≠ 0)
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ) : ContDiff ℝ k ψ := by
  have hφ1 : ContDiff ℝ 1 φ := hφ.of_le (by exact_mod_cast hk)
  have hder : deriv ψ = fun y => -(fderiv ℝ φ (ψ y, y) (0, 1)) / fderiv ℝ φ (ψ y, y) (1, 0) :=
    funext fun y => (hasDerivAt_root hφ1 hpos hψ hψc y).deriv
  have hdiffψ : Differentiable ℝ ψ := fun y => (hasDerivAt_root hφ1 hpos hψ hψc y).differentiableAt
  have hD : ContDiff ℝ ((k - 1 : ℕ) : WithTop ℕ∞) (fderiv ℝ φ) :=
    hφ.fderiv_right (by exact_mod_cast (by omega : k - 1 + 1 ≤ k))
  have key : ∀ j : ℕ, j ≤ k → ContDiff ℝ j ψ := by
    intro j
    induction j with
    | zero => intro _; exact contDiff_zero.2 hψc
    | succ j ih =>
      intro hj
      have hψj := ih (by omega)
      rw [Nat.cast_succ, contDiff_succ_iff_deriv]
      refine ⟨hdiffψ, by simp, ?_⟩
      rw [hder]
      have hDj : ContDiff ℝ j (fderiv ℝ φ) := hD.of_le (by exact_mod_cast (by omega : j ≤ k - 1))
      have hpath : ContDiff ℝ j (fun y => (ψ y, y)) := hψj.prodMk contDiff_id
      have h1 : ContDiff ℝ j (fun y => fderiv ℝ φ (ψ y, y) (0, 1)) :=
        (hDj.comp hpath).clm_apply contDiff_const
      have h2 : ContDiff ℝ j (fun y => fderiv ℝ φ (ψ y, y) (1, 0)) :=
        (hDj.comp hpath).clm_apply contDiff_const
      exact h1.neg.div h2 (fun y => hpos _)
  exact key k le_rfl

end Cubature
