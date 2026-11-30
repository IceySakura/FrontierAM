import Theory.MixedBase
import Mathlib.Analysis.Calculus.ImplicitFunction.Bivariate

open Filter Set
open scoped Topology

namespace Cubature

section Bivariate

open ContinuousLinearMap

private noncomputable def scalarCLM (a : ℝ) : ℝ →L[ℝ] ℝ := toSpanSingleton ℝ a

@[simp] private theorem scalarCLM_apply (a x : ℝ) : scalarCLM a x = x * a := rfl

private theorem scalarCLM_continuous : Continuous scalarCLM :=
  (toSpanSingletonLIE ℝ ℝ).continuous

private theorem scalar_comp_inverse {a : ℝ} (ha : a ≠ 0) :
    scalarCLM a ∘L scalarCLM a⁻¹ = ContinuousLinearMap.id ℝ ℝ ∧
    scalarCLM a⁻¹ ∘L scalarCLM a = ContinuousLinearMap.id ℝ ℝ := by
  constructor <;> ext <;> simp [ha]

private theorem partial_fd {f da db : ℝ × ℝ → ℝ}
    (ha : ∀ t x, HasDerivAt (fun u => f (u, x)) (da (t, x)) t)
    (hb : ∀ t x, HasDerivAt (fun u => f (t, u)) (db (t, x)) x)
    (hda : Continuous da) (hdb : Continuous db) (p : ℝ × ℝ) :
    HasStrictFDerivAt f ((scalarCLM (da p)).coprod (scalarCLM (db p))) p := by
  exact hasStrictFDerivAt_uncurry_coprod (f := fun t x => f (t, x))
    (f₁ := fun t x => scalarCLM (da (t, x)))
    (f₂ := fun t x => scalarCLM (db (t, x)))
    (Eventually.of_forall fun v => (ha v.1 v.2).hasFDerivAt)
    (Eventually.of_forall fun v => (hb v.1 v.2).hasFDerivAt)
    (scalarCLM_continuous.comp hda).continuousAt (scalarCLM_continuous.comp hdb).continuousAt

/-- The derivative of a composition along two scalar curves, using continuous partials. -/
theorem bivariate_curve {f da db : ℝ × ℝ → ℝ}
    (ha : ∀ t x, HasDerivAt (fun u => f (u, x)) (da (t, x)) t)
    (hb : ∀ t x, HasDerivAt (fun u => f (t, u)) (db (t, x)) x)
    (hda : Continuous da) (hdb : Continuous db)
    {u : ℝ → ℝ} {u' x : ℝ} (hu : HasDerivAt u u' x) :
    HasDerivAt (fun s => f (u s, s)) (db (u x, x) + da (u x, x) * u') x := by
  have h := (partial_fd ha hb hda hdb (u x, x)).hasFDerivAt.comp_hasDerivAt_of_eq x
    (hu.prodMk (hasDerivAt_id x)) rfl
  simpa [Function.comp_def, ContinuousLinearMap.coprod_apply, add_comm, mul_comm] using h

/-- First derivative of the unique zero in the second coordinate. -/
theorem bivariate_root {f da db : ℝ × ℝ → ℝ}
    (ha : ∀ t x, HasDerivAt (fun u => f (u, x)) (da (t, x)) t)
    (hb : ∀ t x, HasDerivAt (fun u => f (t, u)) (db (t, x)) x)
    (hda : Continuous da) (hdb : Continuous db)
    {u : ℝ → ℝ} (hzero : ∀ s, f (s, u s) = 0)
    (huniq : ∀ s t, f (s, t) = 0 → t = u s) {x : ℝ} (hn : db (x, u x) ≠ 0) :
    HasDerivAt u (- da (x, u x) * (db (x, u x))⁻¹) x := by
  let p : ℝ × ℝ := (x, u x)
  have d₁ : ∀ᶠ v : ℝ × ℝ in 𝓝 p,
      HasFDerivAt (fun s => f (s, v.2)) (scalarCLM (da v)) v.1 :=
    Eventually.of_forall fun v => (ha v.1 v.2).hasFDerivAt
  have d₂ : ∀ᶠ v : ℝ × ℝ in 𝓝 p,
      HasFDerivAt (fun t => f (v.1, t)) (scalarCLM (db v)) v.2 :=
    Eventually.of_forall fun v => (hb v.1 v.2).hasFDerivAt
  have c₁ : ContinuousAt (fun v => scalarCLM (da v)) p :=
    (scalarCLM_continuous.comp hda).continuousAt
  have c₂ : ContinuousAt (fun v => scalarCLM (db v)) p :=
    (scalarCLM_continuous.comp hdb).continuousAt
  obtain ⟨h₁, h₂⟩ := scalar_comp_inverse hn
  have hi : (scalarCLM (db p)).IsInvertible := IsInvertible.of_inverse h₁ h₂
  let v := implicitFunctionOfBivariate (f := fun s t => f (s, t))
    (f₁ := fun s t => scalarCLM (da (s, t))) (f₂ := fun s t => scalarCLM (db (s, t)))
    d₁ d₂ c₁ c₂ hi
  have hv : HasDerivAt v (- da (x, u x) * (db (x, u x))⁻¹) x := by
    have hv := (hasStrictFDerivAt_implicitFunctionOfBivariate
      (f := fun s t => f (s, t)) (f₁ := fun s t => scalarCLM (da (s, t)))
      (f₂ := fun s t => scalarCLM (db (s, t))) d₁ d₂ c₁ c₂ hi).hasFDerivAt.hasDerivAt
    rw [inverse_eq h₁ h₂] at hv
    simpa [p, ← neg_mul] using hv
  have he : v =ᶠ[𝓝 x] u := by
    filter_upwards [eventually_apply_implicitFunctionOfBivariate
      (f := fun s t => f (s, t)) (f₁ := fun s t => scalarCLM (da (s, t)))
      (f₂ := fun s t => scalarCLM (db (s, t))) d₁ d₂ c₁ c₂ hi] with s hs
    exact huniq s (v s) (hs.trans (hzero x))
  exact hv.congr_of_eventuallyEq he.symm

end Bivariate

section Graph

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem along_recenter {f g : Point ι → ℝ} {i : ι} (h : PartialAlong i f g)
    (x : Point ι) (s : ℝ) :
    HasDerivAt (fun u => f (x + u • axis i)) (g (x + s • axis i)) s := by
  have h₁ : HasDerivAt (fun u : ℝ => f ((x + s • axis i) + u • axis i))
      (g (x + s • axis i)) (0 : ℝ) := h _
  have h₂ := h₁.comp_of_eq s ((hasDerivAt_id s).sub_const s) (by simp)
  have he (u : ℝ) : (x + s • axis i) + (u-s) • axis i = x+u • axis i := by
    rw [add_assoc, ← add_smul]
    congr 2
    ring
  simpa [Function.comp_def, he] using h₂

theorem along_graph {f da db : ℝ × Point ι → ℝ} {i : ι}
    (ha : ∀ t x, HasDerivAt (fun u => f (u, x)) (da (t, x)) t)
    (hb : ∀ t, PartialAlong i (fun x => f (t, x)) (fun x => db (t, x)))
    (hda : Continuous da) (hdb : Continuous db)
    {u u' : Point ι → ℝ} (hu : PartialAlong i u u') :
    PartialAlong i (fun x => f (u x, x)) (fun x => db (u x, x) + da (u x, x) * u' x) := by
  intro x
  have hc : Continuous (fun p : ℝ × ℝ => (p.1, x + p.2 • axis i)) := by fun_prop
  have h := bivariate_curve (f := fun p => f (p.1, x + p.2 • axis i))
    (da := fun p => da (p.1, x + p.2 • axis i)) (db := fun p => db (p.1, x + p.2 • axis i))
    (fun t s => ha t (x+s • axis i)) (fun t s => along_recenter (hb t) x s)
    (hda.comp hc) (hdb.comp hc) (hu x)
  simpa [HasLineDerivAt] using h

omit [DecidableEq ι] in
theorem root_data {φ a : ℝ × Point ι → ℝ} {δ : ℝ}
    (hδ : 0 < δ) (hφ : CPoly φ)
    (hd : ∀ t x, HasDerivAt (fun s => φ (s, x)) (a (t, x)) t)
    (hlo : ∀ p, δ ≤ a p) :
    ∃ u : Point ι → ℝ, CPoly u ∧ (∀ x, φ (u x, x) = 0) ∧
      ∀ x, StrictMono (fun t => φ (t, x)) := by
  have rise (x : Point ι) {s t : ℝ} (h : s ≤ t) :
      δ * (t - s) ≤ φ (t, x) - φ (s, x) :=
    mul_sub_le_image_sub_of_le_deriv (fun t => (hd t x).differentiableAt)
      (fun t => by rw [(hd t x).deriv]; exact hlo _) h
  have mono (x : Point ι) : StrictMono (fun t => φ (t, x)) := by
    intro s t h
    linarith [rise x h.le, mul_pos hδ (sub_pos.mpr h)]
  have exists_zero (x : Point ι) : ∃ t, φ (t, x) = 0 := by
    let b := (‖φ (0, x)‖+1) / δ
    have hb : 0 < b := div_pos (by positivity) hδ
    have hδb : δ * b = ‖φ (0, x)‖+1 := by
      dsimp [b]
      field_simp
    have h₀ := rise x (neg_nonpos.mpr hb.le)
    have h₁ := rise x hb.le
    rw [zero_sub, neg_neg, hδb] at h₀
    rw [sub_zero, hδb] at h₁
    have hh : 0 ∈ Icc (φ (-b, x)) (φ (b, x)) := by
      rw [Real.norm_eq_abs] at h₀ h₁
      exact ⟨by linarith [le_abs_self (φ (0,x))],
        by linarith [neg_abs_le (φ (0,x))]⟩
    obtain ⟨t, _, ht⟩ := intermediate_value_Icc (show -b ≤ b by linarith)
      (show ContinuousOn (fun t => φ (t,x)) _ from
        (hφ.1.comp (continuous_id.prodMk continuous_const)).continuousOn) hh
    exact ⟨t, ht⟩
  choose u hu using exists_zero
  have bound (x : Point ι) (s : ℝ) : ‖u x - s‖ ≤ δ⁻¹ * ‖φ (s, x)‖ := by
    rw [Real.norm_eq_abs, Real.norm_eq_abs, ← div_eq_inv_mul, le_div_iff₀ hδ]
    by_cases h : s ≤ u x
    · have hr := rise x h
      rw [hu x] at hr
      rw [abs_of_nonneg (sub_nonneg.mpr h), mul_comm]
      linarith [neg_abs_le (φ (s,x))]
    · have hr := rise x (le_of_not_ge h)
      rw [hu x] at hr
      rw [abs_of_nonpos (sub_nonpos.mpr (le_of_not_ge h)), neg_sub, mul_comm]
      linarith [le_abs_self (φ (s,x))]
  refine ⟨u, ⟨continuous_iff_continuousAt.mpr fun x => ?_, ?_⟩, hu, mono⟩
  · rw [Metric.continuousAt_iff]
    intro ε hε
    have hc : ContinuousAt (fun y => δ⁻¹ * ‖φ (u x, y)‖) x :=
      continuousAt_const.mul (hφ.1.comp (continuous_const.prodMk continuous_id)).continuousAt.norm
    obtain ⟨η, hη, h⟩ := Metric.continuousAt_iff.mp hc ε hε
    refine ⟨η, hη, fun y hy => ?_⟩
    have he := h hy
    simp only [hu x, norm_zero, mul_zero, Real.dist_eq, sub_zero] at he
    rw [dist_eq_norm]
    exact (bound y (u x)).trans_lt ((le_abs_self _).trans_lt he)
  · obtain ⟨C, hC, n, h⟩ := hφ.2
    exact ⟨δ⁻¹*C, by positivity, n, fun x => by
      simpa [Prod.norm_def, mul_assoc] using
        (bound x 0).trans (mul_le_mul_of_nonneg_left (h (0,x)) (inv_nonneg.mpr hδ.le))⟩

theorem root_partial {φ a b : ℝ × Point ι → ℝ} {i : ι}
    (ha : ∀ t x, HasDerivAt (fun s => φ (s, x)) (a (t, x)) t)
    (hb : ∀ t, PartialAlong i (fun x => φ (t, x)) (fun x => b (t, x)))
    (hca : Continuous a) (hcb : Continuous b)
    {u : Point ι → ℝ} (hu : ∀ x, φ (u x, x) = 0)
    (hm : ∀ x, StrictMono (fun t => φ (t, x))) (hn : ∀ p, a p ≠ 0) :
    PartialAlong i u (fun x => - b (u x, x) * (a (u x, x))⁻¹) := by
  intro x
  have hc : Continuous (fun p : ℝ × ℝ => (p.2, x + p.1 • axis i)) := by fun_prop
  have hh := bivariate_root (f := fun p => φ (p.2, x + p.1 • axis i))
    (da := fun p => b (p.2, x + p.1 • axis i))
    (db := fun p => a (p.2, x + p.1 • axis i))
    (fun s t => along_recenter (hb t) x s) (fun s t => ha t (x+s • axis i))
    (hcb.comp hc) (hca.comp hc)
    (u := fun s => u (x + s • axis i)) (fun s => hu _)
    (fun s t ht => (hm _).injective (ht.trans (hu _).symm)) (x := 0) (hn _)
  simpa [HasLineDerivAt] using hh

end Graph

end Cubature
