import Theory.GeneralD.Comp
import Theory.Root

/-!
# The kink location `ψ(y)` in dimension `d = m + 1` and its mixed smoothness
-/

open Filter Topology Set

namespace Cubature.GeneralD

variable {m : ℕ}

/-- Implicit differentiation in two variables from continuous partial derivatives. -/
lemma hasDerivAt_root_of_partials {φ D₁ D₂ : ℝ × ℝ → ℝ} (hD₁c : Continuous D₁)
    (hD₂c : Continuous D₂) (hd₁ : ∀ t y, HasDerivAt (fun t' => φ (t', y)) (D₁ (t, y)) t)
    (hd₂ : ∀ t y, HasDerivAt (fun y' => φ (t, y')) (D₂ (t, y)) y) (hpos : ∀ p, D₁ p ≠ 0)
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ) (y₀ : ℝ) :
    HasDerivAt ψ (-(D₂ (ψ y₀, y₀)) / D₁ (ψ y₀, y₀)) y₀ := by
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
    (continuous_smulRight_one (hD₂c.comp (continuous_snd.prodMk continuous_fst))).continuousAt
  have hcf₂ : ContinuousAt (fun v : ℝ × ℝ => (1 : ℝ →L[ℝ] ℝ).smulRight (D₁ (v.2, v.1)))
      (y₀, ψ y₀) :=
    (continuous_smulRight_one (hD₁c.comp (continuous_snd.prodMk continuous_fst))).continuousAt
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
  have hchain := hasDerivAt_comp_partials (f := fun a b => φ (a, b))
    (f₁ := fun a b => D₁ (a, b)) (f₂ := fun a b => D₂ (a, b)) (fun a b => hd₁ a b)
    (fun a b => hd₂ a b) hD₁c hD₂c hψd.hasDerivAt (hasDerivAt_id y₀)
  have hzero : HasDerivAt (fun s => φ (ψ s, id s)) 0 y₀ := by
    simp only [id, hψ]
    exact hasDerivAt_const _ _
  have huniq := hchain.unique hzero
  simp only [id, mul_one] at huniq
  have hval : deriv ψ y₀ = -(D₂ (ψ y₀, y₀)) / D₁ (ψ y₀, y₀) := by
    rw [eq_div_iff hne]
    linarith
  rw [← hval]
  exact hψd.hasDerivAt

variable {φ : ℝ × (Fin m → ℝ) → ℝ} {δ : ℝ}

lemma exists_rootD (hδ : 0 < δ) (hφc : Continuous φ)
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y)) (y : Fin m → ℝ) :
    ∃ t, φ (t, y) = 0 :=
  Cubature.exists_root (φ := fun q : ℝ × ℝ => φ (q.1, y)) hδ
    (hφc.comp (continuous_fst.prodMk continuous_const)) (fun _ t₁ t₂ h => hmono y t₁ t₂ h) 0

lemma root_distD (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : (Fin m → ℝ) → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (y : Fin m → ℝ) (s : ℝ) :
    δ * |ψ y - s| ≤ |φ (s, y)| := by
  rcases le_total s (ψ y) with h | h
  · have h' := hmono y s (ψ y) h
    rw [hψ y] at h'
    rw [abs_of_nonneg (sub_nonneg.2 h)]
    linarith [neg_abs_le (φ (s, y))]
  · have h' := hmono y (ψ y) s h
    rw [hψ y] at h'
    rw [abs_of_nonpos (sub_nonpos.2 h), neg_sub]
    linarith [le_abs_self (φ (s, y))]

lemma continuous_rootD (hδ : 0 < δ) (hφc : Continuous φ)
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : (Fin m → ℝ) → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) : Continuous ψ := by
  rw [continuous_iff_continuousAt]
  intro y₀
  rw [ContinuousAt, tendsto_iff_norm_sub_tendsto_zero]
  have h1 : Tendsto (fun y => |φ (ψ y₀, y)| / δ) (𝓝 y₀) (𝓝 0) := by
    have hc : Continuous fun y => φ (ψ y₀, y) := hφc.comp (continuous_const.prodMk continuous_id)
    have := ((hc.tendsto y₀).abs).div_const δ
    simpa [hψ y₀] using this
  refine squeeze_zero (fun y => norm_nonneg _) (fun y => ?_) h1
  rw [Real.norm_eq_abs, le_div_iff₀ hδ, mul_comm]
  exact root_distD hmono hψ y (ψ y₀)

lemma pg_rootD (hδ : 0 < δ) (hφ : PG φ)
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : (Fin m → ℝ) → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) :
    PG (fun p : ℝ × (Fin m → ℝ) => ψ p.2) := by
  obtain ⟨C, N, hC, h⟩ := hφ
  refine ⟨C / δ, N, by positivity, fun t y => ?_⟩
  have h1 := root_distD hmono hψ y 0
  rw [sub_zero] at h1
  have h2 : |φ (0, y)| ≤ C * (1 + |t| + ‖y‖) ^ N := by
    calc |φ (0, y)| ≤ C * (1 + |(0 : ℝ)| + ‖y‖) ^ N := h 0 y
      _ ≤ C * (1 + |t| + ‖y‖) ^ N := by
          apply mul_le_mul_of_nonneg_left _ hC
          apply pow_le_pow_left₀ (by positivity)
          simp only [abs_zero, add_zero]
          linarith [abs_nonneg t]
  show |ψ y| ≤ C / δ * (1 + |t| + ‖y‖) ^ N
  rw [div_mul_eq_mul_div, le_div_iff₀ hδ]
  nlinarith [abs_nonneg (ψ y)]

/-- Line derivative of the root: `∂_{y_k} ψ = -∂_{y_k}φ(ψ, y) / ∂_tφ(ψ, y)`. -/
lemma hasDerivAt_rootD_line {rt : ℕ} {r : Fin m → ℕ} (hδ : 0 < δ) (hφ : MixK rt r φ)
    (hrt : 0 < rt) (hφt : ∀ t y, δ ≤ deriv (fun s => φ (s, y)) t)
    {ψ : (Fin m → ℝ) → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ)
    {k : Fin m} (hk : 0 < r k) (y : Fin m → ℝ) :
    HasDerivAt (fun s => ψ (Function.update y k s))
      (-(pdk k φ (ψ y, y)) / pdt φ (ψ y, y)) (y k) := by
  have h := hasDerivAt_root_of_partials (φ := fun q : ℝ × ℝ => φ (q.1, Function.update y k q.2))
    (D₁ := fun q => pdt φ (q.1, Function.update y k q.2))
    (D₂ := fun q => pdk k φ (q.1, Function.update y k q.2))
    ((hφ.mixT hrt).continuous.comp (continuous_line y k))
    ((hφ.mixY hk).continuous.comp (continuous_line y k))
    (fun t s => show HasDerivAt (fun t' => φ (t', Function.update y k s))
      (pdt φ (t, Function.update y k s)) t from hφ.hasDerivAt_t hrt t _)
    (fun t s => hφ.hasDerivAt_y hk t y s)
    (fun q => (lt_of_lt_of_le hδ (hφt q.1 _)).ne')
    (ψ := fun s => ψ (Function.update y k s)) (fun s => hψ _)
    (hψc.comp (continuous_const.update k continuous_id)) (y k)
  simpa only [Function.update_eq_self] using h

/-- **Mixed smoothness of the kink location.** -/
theorem mixK_rootD {rt : ℕ} {r : Fin m → ℕ} (hδ : 0 < δ) (hφ : MixK rt r φ) (hrt : 0 < rt)
    (hφt : ∀ t y, δ ≤ deriv (fun s => φ (s, y)) t)
    {ψ : (Fin m → ℝ) → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ)
    (hψpg : PG (fun p : ℝ × (Fin m → ℝ) => ψ p.2)) :
    ∀ β : Fin m → ℕ, β ≤ r → ∑ k, β k ≤ rt → MixK 0 β (fun p : ℝ × (Fin m → ℝ) => ψ p.2) := by
  have hpos : ∀ p, δ ≤ pdt φ p := fun p => hφt p.1 p.2
  have key : ∀ (a : ℕ) (β : Fin m → ℕ), β ≤ r → ∑ k, β k ≤ rt →
      MixK 0 β (fun p : ℝ × (Fin m → ℝ) => ψ p.2) := by
    refine ord_induction fun a β ih hβr hβrt => ?_
    refine MixK.intro (hψc.comp continuous_snd) hψpg.growth (fun h0 => absurd h0 (lt_irrefl 0))
      (fun h0 => absurd h0 (lt_irrefl 0))
      (fun k hk t y => (hasDerivAt_rootD_line hδ hφ hrt hφt hψ hψc
        (lt_of_lt_of_le hk (hβr k)) y).differentiableAt) (fun k hk => ?_)
    have hrk : 0 < r k := lt_of_lt_of_le hk (hβr k)
    have e : pdk k (fun p : ℝ × (Fin m → ℝ) => ψ p.2) = fun p =>
        (fun q => -pdk k φ q * (pdt φ q)⁻¹) (ψ p.2, p.2) := by
      funext p
      rw [show pdk k (fun p : ℝ × (Fin m → ℝ) => ψ p.2) p = pdy k ψ p.2 from rfl]
      simp only [pdy]
      rw [(hasDerivAt_rootD_line hδ hφ hrt hφt hψ hψc hrk p.2).deriv, div_eq_mul_inv, neg_mul]
    rw [e]
    have hsum := sum_update_pred hk
    have hlt := ord_y_lt a hk
    have hle : Function.update β k (β k - 1) ≤ Function.update r k (r k - 1) :=
      update_pred_le hβr k
    have hF : MixK (rt - 1) (Function.update r k (r k - 1))
        (fun q => -pdk k φ q * (pdt φ q)⁻¹) :=
      ((hφ.mixY hrk).mono (by omega) le_rfl).neg.mul
        (((hφ.mixT hrt).inv hδ hpos).mono le_rfl (update_pred_le_self r k))
    refine MixK.comp (a := rt - 1) (by omega) (hF.mono le_rfl hle) ?_
    exact ih a _ hlt ((update_pred_le_self β k).trans hβr) (by omega)
  exact key 0

end Cubature.GeneralD
