import Theory.GeneralD.Root
import Theory.Sobolev

/-!
# `J[θ](y) = ∫_{t > ψ(y)} θ(t, y) ρ(t) dt` in dimension `d = m + 1` and the mixed jump lemma
-/

open MeasureTheory Filter Topology Set

namespace Cubature.GeneralD

variable {m : ℕ}

/-- `J[θ](y) = ∫_{t > ψ(y)} θ(t, y) ρ(t) dt`. -/
noncomputable def JD (θ : ℝ × (Fin m → ℝ) → ℝ) (ψ : (Fin m → ℝ) → ℝ) (y : Fin m → ℝ) : ℝ :=
  ∫ t in Ioi (ψ y), θ (t, y) * stdNormalPDF t

lemma norm_update_le (y : Fin m → ℝ) (k : Fin m) (s : ℝ) :
    ‖Function.update y k s‖ ≤ ‖y‖ + |s| := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  by_cases hj : j = k
  · subst hj
    simp only [Function.update_self, Real.norm_eq_abs]
    linarith [norm_nonneg y]
  · simp only [Function.update_of_ne hj]
    linarith [norm_le_pi_norm y j, abs_nonneg s]

lemma PG.local {θ : ℝ × (Fin m → ℝ) → ℝ} (h : PG θ) (y₀ : Fin m → ℝ) :
    ∃ K : ℝ, ∃ N : ℕ, 0 ≤ K ∧ ∀ t y, ‖y - y₀‖ < 1 → |θ (t, y)| ≤ K * (1 + |t|) ^ N := by
  obtain ⟨C, N, hC, hb⟩ := h
  refine ⟨C * (2 + ‖y₀‖) ^ N, N, by positivity, fun t y hy => ?_⟩
  have hy' : |‖y‖| ≤ 1 + ‖y₀‖ := by
    rw [abs_norm]
    have := norm_sub_norm_le y y₀
    linarith
  calc |θ (t, y)| ≤ C * (1 + |t| + |‖y‖|) ^ N := by rw [abs_norm]; exact hb t y
    _ ≤ C * ((1 + (1 + ‖y₀‖)) ^ N * (1 + |t|) ^ N) :=
        mul_le_mul_of_nonneg_left (one_add_abs_add_abs_pow_le t ‖y‖ _ hy' N) hC
    _ = C * (2 + ‖y₀‖) ^ N * (1 + |t|) ^ N := by ring

/-- 2D polynomial bound along a coordinate line. -/
lemma PG.line {θ : ℝ × (Fin m → ℝ) → ℝ} (h : PG θ) (y : Fin m → ℝ) (k : Fin m) :
    PolyBound (fun q : ℝ × ℝ => θ (q.1, Function.update y k q.2)) := by
  obtain ⟨C, N, hC, hb⟩ := h
  refine ⟨C * (1 + ‖y‖) ^ N, N, fun t s => ?_⟩
  have h1 := norm_update_le y k s
  have h2 : 1 + |t| + ‖Function.update y k s‖ ≤ (1 + ‖y‖) * (1 + |t| + |s|) := by
    have := norm_nonneg y
    have := abs_nonneg t
    have := abs_nonneg s
    nlinarith
  calc |θ (t, Function.update y k s)| ≤ C * (1 + |t| + ‖Function.update y k s‖) ^ N := hb t _
    _ ≤ C * ((1 + ‖y‖) * (1 + |t| + |s|)) ^ N :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) h2 N) hC
    _ = C * (1 + ‖y‖) ^ N * (1 + |t| + |s|) ^ N := by rw [mul_pow]; ring

/-- Joint continuity of `(s, y) ↦ ∫_{t > s} θ(t, y) ρ(t) dt`. -/
lemma continuous_tailIntD {θ : ℝ × (Fin m → ℝ) → ℝ} (hθ : Continuous θ) (hb : PG θ) :
    Continuous fun q : ℝ × (Fin m → ℝ) => ∫ t in Ioi q.1, θ (t, q.2) * stdNormalPDF t := by
  have heq : (fun q : ℝ × (Fin m → ℝ) => ∫ t in Ioi q.1, θ (t, q.2) * stdNormalPDF t) =
      fun q => ∫ t, Set.indicator (Ioi q.1) (fun t => θ (t, q.2) * stdNormalPDF t) t := by
    funext q
    rw [integral_indicator measurableSet_Ioi]
  rw [heq, continuous_iff_continuousAt]
  rintro ⟨s₀, y₀⟩
  obtain ⟨K, N, hK0, hK⟩ := hb.local y₀
  apply continuousAt_of_dominated (bound := fun t => K * (1 + |t|) ^ N * stdNormalPDF t)
  · exact Eventually.of_forall fun q => ((hθ.comp (continuous_id.prodMk continuous_const)).mul
      continuous_stdNormalPDF).aestronglyMeasurable.indicator measurableSet_Ioi
  · have hnear : ∀ᶠ q : ℝ × (Fin m → ℝ) in 𝓝 (s₀, y₀), ‖q.2 - y₀‖ < 1 := by
      have hc : Continuous fun q : ℝ × (Fin m → ℝ) => ‖q.2 - y₀‖ :=
        (continuous_snd.sub continuous_const).norm
      have h0 : ‖(s₀, y₀).2 - y₀‖ < 1 := by simp
      exact (hc.tendsto (s₀, y₀)).eventually (gt_mem_nhds h0)
    filter_upwards [hnear] with q hq
    refine ae_of_all _ fun t => ?_
    rw [Real.norm_eq_abs]
    by_cases ht : t ∈ Ioi q.1
    · rw [Set.indicator_of_mem ht, abs_mul, abs_of_pos (stdNormalPDF_pos t)]
      exact mul_le_mul_of_nonneg_right (hK t q.2 hq) (stdNormalPDF_nonneg t)
    · rw [Set.indicator_of_notMem ht, abs_zero]
      have := stdNormalPDF_nonneg t
      positivity
  · exact integrable_dom K N
  · have hne : ∀ᵐ t ∂(volume : Measure ℝ), t ≠ s₀ := by simp [ae_iff]
    filter_upwards [hne] with t ht
    rcases ht.lt_or_gt with hlt | hgt
    · have hev : ∀ᶠ q : ℝ × (Fin m → ℝ) in 𝓝 (s₀, y₀),
          Set.indicator (Ioi q.1) (fun t => θ (t, q.2) * stdNormalPDF t) t = 0 := by
        filter_upwards [(continuous_fst.tendsto (s₀, y₀)).eventually (lt_mem_nhds hlt)] with q hq
        exact Set.indicator_of_notMem (by simp only [mem_Ioi, not_lt]; exact hq.le) _
      exact continuousAt_const.congr (hev.mono fun q hq => hq.symm)
    · have hev : ∀ᶠ q : ℝ × (Fin m → ℝ) in 𝓝 (s₀, y₀),
          Set.indicator (Ioi q.1) (fun t => θ (t, q.2) * stdNormalPDF t) t =
            θ (t, q.2) * stdNormalPDF t := by
        filter_upwards [(continuous_fst.tendsto (s₀, y₀)).eventually (gt_mem_nhds hgt)] with q hq
        exact Set.indicator_of_mem (by simpa using hq) _
      have hc : Continuous fun q : ℝ × (Fin m → ℝ) => θ (t, q.2) * stdNormalPDF t :=
        (hθ.comp (continuous_const.prodMk continuous_snd)).mul continuous_const
      exact hc.continuousAt.congr (hev.mono fun q hq => hq.symm)

lemma continuous_JD {θ : ℝ × (Fin m → ℝ) → ℝ} (hθ : Continuous θ) (hb : PG θ)
    {ψ : (Fin m → ℝ) → ℝ} (hψ : Continuous ψ) : Continuous (JD θ ψ) :=
  (continuous_tailIntD hθ hb).comp (hψ.prodMk continuous_id)

lemma pg_JD {θ : ℝ × (Fin m → ℝ) → ℝ} (hb : PG θ) (ψ : (Fin m → ℝ) → ℝ) :
    PG (fun p : ℝ × (Fin m → ℝ) => JD θ ψ p.2) := by
  obtain ⟨C, N, hC, h⟩ := hb
  refine ⟨C * ∫ t, (1 + |t|) ^ N * stdNormalPDF t, N,
    mul_nonneg hC (integral_dom_nonneg N), fun t y => ?_⟩
  have h1 := abs_setIntegral_poly_le (Ioi (ψ y)) (fun t' => θ (t', y)) C N ‖y‖ hC
    (fun t' => by rw [abs_norm]; exact h t' y)
  rw [abs_norm] at h1
  refine h1.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ N)
    (mul_nonneg hC (integral_dom_nonneg N)))
  linarith [abs_nonneg t]

/-- Derivative of `J[θ]` along the `k`-th coordinate line (moving lower limit). -/
lemma MixK.hasDerivAt_JD_line {A : ℕ} {β : Fin m → ℕ} {θ : ℝ × (Fin m → ℝ) → ℝ}
    (hθ : MixK A β θ) {k : Fin m} (hk : 0 < β k) {ψ : (Fin m → ℝ) → ℝ} (y : Fin m → ℝ)
    {ψ' : ℝ} (hψ : HasDerivAt (fun s => ψ (Function.update y k s)) ψ' (y k)) :
    HasDerivAt (fun s => JD θ ψ (Function.update y k s))
      (-(θ (ψ y, y) * stdNormalPDF (ψ y)) * ψ' + JD (pdk k θ) ψ y) (y k) := by
  have h := hasDerivAt_tailInt_comp (θ := fun q : ℝ × ℝ => θ (q.1, Function.update y k q.2))
    (θ₁ := fun q : ℝ × ℝ => pdk k θ (q.1, Function.update y k q.2))
    (hθ.continuous.comp (continuous_line y k)) (hθ.pg.line y k)
    ((hθ.mixY hk).continuous.comp (continuous_line y k)) ((hθ.mixY hk).pg.line y k)
    (fun t s => hθ.hasDerivAt_y hk t y s) hψ
  simpa only [tailInt, JD, Function.update_eq_self] using h

/-- **Mixed jump lemma.** If `θ` has mixed smoothness `(A, β)` with `|β| ≤ A + 1` and `ψ` has
mixed smoothness `β`, then `J[θ]` has mixed smoothness `β`. -/
theorem mixK_JD_aux {ψ : (Fin m → ℝ) → ℝ} (hψc : Continuous ψ) : ∀ A (β : Fin m → ℕ),
    ∀ θ : ℝ × (Fin m → ℝ) → ℝ, ∑ k, β k ≤ A + 1 → MixK A β θ →
      MixK 0 β (fun p : ℝ × (Fin m → ℝ) => ψ p.2) →
      MixK 0 β (fun p : ℝ × (Fin m → ℝ) => JD θ ψ p.2) := by
  refine ord_induction fun A β ih θ hβA hθ hψ => ?_
  have hψline : ∀ k, 0 < β k → ∀ y : Fin m → ℝ,
      HasDerivAt (fun s => ψ (Function.update y k s)) (pdy k ψ y) (y k) :=
    fun k hk y => (hψ.diffY hk 0 y).hasDerivAt
  refine MixK.intro ((continuous_JD hθ.continuous hθ.pg hψc).comp continuous_snd)
    (pg_JD hθ.pg ψ).growth (fun h0 => absurd h0 (lt_irrefl 0))
    (fun h0 => absurd h0 (lt_irrefl 0))
    (fun k hk t y => (hθ.hasDerivAt_JD_line hk y (hψline k hk y)).differentiableAt)
    (fun k hk => ?_)
  have e : pdk k (fun p : ℝ × (Fin m → ℝ) => JD θ ψ p.2) = fun p =>
      -((fun q : ℝ × (Fin m → ℝ) => θ q * stdNormalPDF q.1) (ψ p.2, p.2)) *
        pdk k (fun p : ℝ × (Fin m → ℝ) => ψ p.2) p + JD (pdk k θ) ψ p.2 := by
    funext p
    exact (hθ.hasDerivAt_JD_line hk p.2 (hψline k hk p.2)).deriv
  rw [e]
  have hsum := sum_update_pred hk
  have hlt := ord_y_lt A hk
  have hψ' : MixK 0 (Function.update β k (β k - 1)) (fun p : ℝ × (Fin m → ℝ) => ψ p.2) :=
    hψ.mono le_rfl (update_pred_le_self β k)
  have hG : MixK A (Function.update β k (β k - 1))
      (fun q : ℝ × (Fin m → ℝ) => θ q * stdNormalPDF q.1) :=
    (hθ.mono le_rfl (update_pred_le_self β k)).mul MixK.stdNormalPDF_fst
  have hB := ((MixK.comp (by omega) hG hψ').neg).mul (hψ.mixY hk)
  exact hB.add (ih A _ hlt (pdk k θ) (by omega) (hθ.mixY hk) hψ')

end Cubature.GeneralD
