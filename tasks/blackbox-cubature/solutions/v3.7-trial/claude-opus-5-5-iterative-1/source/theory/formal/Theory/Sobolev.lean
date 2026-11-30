import Theory.Main
import Theory.Temperate

/-!
# Polynomial growth of all derivatives of the preintegrated kink (weighted Sobolev part, d = 2)
-/

open MeasureTheory Filter Topology Set

namespace Cubature

lemma PolyBound.const_nonneg {g : ℝ × ℝ → ℝ} {C : ℝ} {N : ℕ}
    (hC : ∀ t y, |g (t, y)| ≤ C * (1 + |t| + |y|) ^ N) : 0 ≤ C := by
  have h := hC 0 0
  simp only [abs_zero, add_zero, one_pow, mul_one] at h
  exact (abs_nonneg _).trans h

lemma abs_setIntegral_poly_le (S : Set ℝ) (h : ℝ → ℝ) (C : ℝ) (N : ℕ) (y : ℝ) (hC : 0 ≤ C)
    (hb : ∀ t, |h t| ≤ C * (1 + |t| + |y|) ^ N) :
    |∫ t in S, h t * stdNormalPDF t| ≤
      (C * ∫ t, (1 + |t|) ^ N * stdNormalPDF t) * (1 + |y|) ^ N := by
  have hint : Integrable (fun t => C * (1 + |y|) ^ N * (1 + |t|) ^ N * stdNormalPDF t) :=
    integrable_dom _ N
  have hpt : ∀ t, |h t * stdNormalPDF t| ≤
      C * (1 + |y|) ^ N * (1 + |t|) ^ N * stdNormalPDF t := by
    intro t
    rw [abs_mul, abs_of_pos (stdNormalPDF_pos t)]
    apply mul_le_mul_of_nonneg_right _ (stdNormalPDF_nonneg t)
    calc |h t| ≤ C * (1 + |t| + |y|) ^ N := hb t
      _ ≤ C * ((1 + |y|) ^ N * (1 + |t|) ^ N) :=
          mul_le_mul_of_nonneg_left (one_add_abs_add_abs_pow_le t y |y| le_rfl N) hC
      _ = _ := by ring
  calc |∫ t in S, h t * stdNormalPDF t| ≤ ∫ t in S, |h t * stdNormalPDF t| :=
        abs_integral_le_integral_abs
    _ ≤ ∫ t in S, C * (1 + |y|) ^ N * (1 + |t|) ^ N * stdNormalPDF t :=
        integral_mono_of_nonneg (ae_of_all _ fun t => abs_nonneg _) hint.integrableOn
          (ae_of_all _ hpt)
    _ ≤ ∫ t, C * (1 + |y|) ^ N * (1 + |t|) ^ N * stdNormalPDF t :=
        setIntegral_le_integral hint (ae_of_all _ fun t => by
          have := stdNormalPDF_nonneg t
          positivity)
    _ = (C * ∫ t, (1 + |t|) ^ N * stdNormalPDF t) * (1 + |y|) ^ N := by
        rw [show (fun t => C * (1 + |y|) ^ N * (1 + |t|) ^ N * stdNormalPDF t) =
          fun t => (C * (1 + |y|) ^ N) * ((1 + |t|) ^ N * stdNormalPDF t) from
            funext fun t => by ring, integral_const_mul]
        ring

lemma integral_dom_nonneg (N : ℕ) : 0 ≤ ∫ t, (1 + |t|) ^ N * stdNormalPDF t :=
  integral_nonneg fun t => by
    have := stdNormalPDF_nonneg t
    positivity

lemma tailInt_comp_bound {θ : ℝ × ℝ → ℝ} (hb : PolyBound θ) (ψ : ℝ → ℝ) :
    ∃ C : ℝ, ∃ N : ℕ, 0 ≤ C ∧ ∀ y, |tailInt θ (ψ y) y| ≤ C * (1 + |y|) ^ N := by
  obtain ⟨C, N, hC⟩ := hb
  have hC0 := PolyBound.const_nonneg hC
  exact ⟨C * ∫ t, (1 + |t|) ^ N * stdNormalPDF t, N,
    mul_nonneg hC0 (integral_dom_nonneg N),
    fun y => abs_setIntegral_poly_le _ _ C N y hC0 fun t => hC t y⟩

lemma tg0_tailInt_comp {θ : ℝ × ℝ → ℝ} (hθ : Continuous θ) (hb : PolyBound θ) {ψ : ℝ → ℝ}
    (hψ : Continuous ψ) : TG 0 (fun y => tailInt θ (ψ y) y) := by
  obtain ⟨C, N, hC0, hC⟩ := tailInt_comp_bound hb ψ
  refine ⟨contDiff_zero.2 ((continuous_tailInt hθ hb).comp (hψ.prodMk continuous_id)),
    C, N, hC0, fun i hi y => ?_⟩
  obtain rfl : i = 0 := by omega
  rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs, Real.norm_eq_abs]
  exact hC y

lemma tg_boundary {m : ℕ} {θ : ℝ × ℝ → ℝ} {ψ : ℝ → ℝ} (hθ : TG m θ) (hψ : TG (m + 1) ψ) :
    TG m (fun y => -(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y) := by
  have hψm : TG m ψ := hψ.mono (Nat.le_succ m)
  have h1 : TG m (fun y => θ (ψ y, y)) := hθ.comp (hψm.prodMk (TG.id' m))
  have h2 : TG m (fun y => stdNormalPDF (ψ y)) :=
    (TG.of_hasTemperateGrowth hasTemperateGrowth_stdNormalPDF m).comp hψm
  exact ((h1.mul h2).neg).mul hψ.derivTG

lemma hasDerivAt_J {θ : ℝ × ℝ → ℝ} (hθ : ContDiff ℝ 1 θ) (hb0 : PolyBound θ)
    (hb1 : PolyBound (pd₂ θ)) {ψ : ℝ → ℝ} (hψ : Differentiable ℝ ψ) (y : ℝ) :
    HasDerivAt (fun y => tailInt θ (ψ y) y)
      (-(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y) y :=
  hasDerivAt_tailInt_comp hθ.continuous hb0
    (contDiff_pd₂ (k := 0) (by simpa using hθ)).continuous hb1
    (hasDerivAt_pd₂ (hθ.differentiable (by simp))) (hψ y).hasDerivAt

lemma polyBound_iteratedDeriv_zero {θ : ℝ × ℝ → ℝ}
    (h : PolyBound fun p => iteratedDeriv 0 (fun y' => θ (p.1, y')) p.2) : PolyBound θ := by
  obtain ⟨C, N, hC⟩ := h
  exact ⟨C, N, fun t y => by simpa using hC t y⟩

lemma polyBound_iteratedDeriv_one {θ : ℝ × ℝ → ℝ}
    (h : PolyBound fun p => iteratedDeriv 1 (fun y' => θ (p.1, y')) p.2) : PolyBound (pd₂ θ) := by
  obtain ⟨C, N, hC⟩ := h
  exact ⟨C, N, fun t y => by simpa [iteratedDeriv_one, pd₂] using hC t y⟩

/-- **Jump lemma with bounds.** -/
theorem tg_tailInt_comp (ψ : ℝ → ℝ) (m : ℕ) : ∀ θ : ℝ × ℝ → ℝ, ContDiff ℝ (m + 1) θ → TG m θ →
    (∀ b ≤ m + 1, PolyBound fun p => iteratedDeriv b (fun y' => θ (p.1, y')) p.2) →
    TG (m + 1) ψ → TG (m + 1) (fun y => tailInt θ (ψ y) y) := by
  induction m with
  | zero =>
    intro θ hθ hθT hb hψ
    have hθ1 : ContDiff ℝ 1 θ := by simpa using hθ
    have hb0 := polyBound_iteratedDeriv_zero (hb 0 (by omega))
    have hb1 := polyBound_iteratedDeriv_one (hb 1 (by omega))
    have hψd : Differentiable ℝ ψ := hψ.1.differentiable (by simp)
    have hd := hasDerivAt_J hθ1 hb0 hb1 hψd
    have hderiv : deriv (fun y => tailInt θ (ψ y) y) = fun y =>
        -(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y :=
      funext fun y => (hd y).deriv
    refine TG.of_deriv (fun y => (hd y).differentiableAt) (tailInt_comp_bound hb0 ψ) ?_
    rw [hderiv]
    exact (tg_boundary hθT hψ).add (tg0_tailInt_comp
      (contDiff_pd₂ (k := 0) (by simpa using hθ)).continuous hb1 hψ.1.continuous)
  | succ m ih =>
    intro θ hθ hθT hb hψ
    have hθ1 : ContDiff ℝ 1 θ := hθ.of_le (by
      have : (1 : WithTop ℕ∞) ≤ ((m + 1 : ℕ) : WithTop ℕ∞) + 1 := le_add_self
      exact_mod_cast this)
    have hb0 := polyBound_iteratedDeriv_zero (hb 0 (by omega))
    have hb1 := polyBound_iteratedDeriv_one (hb 1 (by omega))
    have hψd : Differentiable ℝ ψ := hψ.1.differentiable (by simp)
    have hd := hasDerivAt_J hθ1 hb0 hb1 hψd
    have hderiv : deriv (fun y => tailInt θ (ψ y) y) = fun y =>
        -(θ (ψ y, y) * stdNormalPDF (ψ y)) * deriv ψ y + tailInt (pd₂ θ) (ψ y) y :=
      funext fun y => (hd y).deriv
    refine TG.of_deriv (fun y => (hd y).differentiableAt) (tailInt_comp_bound hb0 ψ) ?_
    rw [hderiv]
    refine (tg_boundary hθT hψ).add ?_
    have hθd : Differentiable ℝ θ := hθ1.differentiable (by simp)
    apply ih (pd₂ θ)
    · have := contDiff_pd₂ hθ
      exact_mod_cast this
    · rw [pd₂_eq_fderiv hθd]
      exact hθT.fderiv_apply (0, 1)
    · intro b hbm
      obtain ⟨C, N, hC⟩ := hb (b + 1) (by omega)
      exact ⟨C, N, fun t y => by
        have h := hC t y
        simp only at h ⊢
        rw [iteratedDeriv_pd₂]
        exact h⟩
    · exact hψ.mono (by omega)

variable {φ : ℝ × ℝ → ℝ} {δ : ℝ}

lemma root_abs_le (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (y : ℝ) : δ * |ψ y| ≤ |φ (0, y)| := by
  rcases le_total 0 (ψ y) with h | h
  · have h' := hmono y 0 (ψ y) h
    rw [hψ y] at h'
    rw [abs_of_nonneg h]
    linarith [neg_abs_le (φ (0, y))]
  · have h' := hmono y (ψ y) 0 h
    rw [hψ y] at h'
    rw [abs_of_nonpos h]
    linarith [le_abs_self (φ (0, y))]

/-- Derivatives of the kink location `ψ` up to order `k` have polynomial growth. -/
lemma tg_root {k : ℕ} (hk : 1 ≤ k) (hφ : TG k φ) (hδ : 0 < δ)
    (hD₁ : ∀ p, δ ≤ fderiv ℝ φ p (1, 0))
    (hmono : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y))
    {ψ : ℝ → ℝ} (hψ : ∀ y, φ (ψ y, y) = 0) (hψc : Continuous ψ) : TG k ψ := by
  have hφ1 : ContDiff ℝ 1 φ := hφ.1.of_le (by exact_mod_cast hk)
  have hpos : ∀ p, fderiv ℝ φ p (1, 0) ≠ 0 := fun p => (lt_of_lt_of_le hδ (hD₁ p)).ne'
  have hder : ∀ y, HasDerivAt ψ
      (-(fderiv ℝ φ (ψ y, y) (0, 1)) / fderiv ℝ φ (ψ y, y) (1, 0)) y :=
    hasDerivAt_root hφ1 hpos hψ hψc
  have hψd : Differentiable ℝ ψ := fun y => (hder y).differentiableAt
  obtain ⟨hφc, C, N, hC, hb⟩ := hφ
  have h0 : ∃ C' : ℝ, ∃ N' : ℕ, 0 ≤ C' ∧ ∀ y, |ψ y| ≤ C' * (1 + |y|) ^ N' := by
    refine ⟨C / δ, N, by positivity, fun y => ?_⟩
    have h1 := root_abs_le hmono hψ y
    have h2 : |φ (0, y)| ≤ C * (1 + |y|) ^ N := by
      have := hb 0 (Nat.zero_le _) (0, y)
      rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs] at this
      have hn : ‖((0 : ℝ), y)‖ = |y| := by simp [Prod.norm_def]
      rwa [hn] at this
    rw [div_mul_eq_mul_div, le_div_iff₀ hδ]
    nlinarith [abs_nonneg (ψ y)]
  have hφT : TG ((k - 1) + 1) φ := by
    rw [show k - 1 + 1 = k by omega]
    exact ⟨hφc, C, N, hC, hb⟩
  have hD₁T : TG (k - 1) (fun p => fderiv ℝ φ p (1, 0)) := hφT.fderiv_apply (1, 0)
  have hD₂T : TG (k - 1) (fun p => fderiv ℝ φ p (0, 1)) := hφT.fderiv_apply (0, 1)
  have hFT : TG (k - 1) (fun p => -(fderiv ℝ φ p (0, 1)) * (fderiv ℝ φ p (1, 0))⁻¹) :=
    hD₂T.neg.mul (hD₁T.inv hδ hD₁)
  have key : ∀ j : ℕ, j ≤ k → TG j ψ := by
    intro j
    induction j with
    | zero =>
      intro _
      obtain ⟨C', N', hC', h'⟩ := h0
      refine ⟨contDiff_zero.2 hψc, C', N', hC', fun i hi y => ?_⟩
      obtain rfl : i = 0 := by omega
      rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs, Real.norm_eq_abs]
      exact h' y
    | succ j ih =>
      intro hj
      refine TG.of_deriv hψd h0 ?_
      have hderψ : deriv ψ = (fun p => -(fderiv ℝ φ p (0, 1)) * (fderiv ℝ φ p (1, 0))⁻¹) ∘
          (fun y => (ψ y, y)) := by
        funext y
        rw [(hder y).deriv]
        simp [div_eq_mul_inv]
      rw [hderψ]
      exact (hFT.mono (by omega)).comp ((ih (by omega)).prodMk (TG.id' j))
  exact key k le_rfl

/-- All derivatives of order `≤ n` of the preintegrated kink have polynomial growth. -/
theorem preintKink_TG (φ : ℝ × ℝ → ℝ) (n : ℕ) (hn : 1 ≤ n) (δ : ℝ) (hδ : 0 < δ)
    (hφ : ContDiff ℝ (n - 1 : ℕ) φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : ContDiff ℝ (n - 1 : ℕ) fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
      |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N)
    (hgrowth_all : ∃ C : ℝ, ∃ N : ℕ, ∀ i ≤ n - 1, ∀ x : ℝ × ℝ,
      ‖iteratedFDeriv ℝ i φ x‖ ≤ C * (1 + ‖x‖) ^ N) :
    TG n (preintKink φ) := by
  obtain ⟨C, N, hC⟩ := hgrowth
  obtain ⟨C', N', hC'⟩ := hgrowth_all
  have hφc : Continuous φ := hφ.continuous
  have hθc : Continuous (pd₂ φ) := hφ₂.continuous
  have hC₀ : ∀ t y, |φ (t, y)| ≤ C * (1 + |t| + |y|) ^ N := fun t y => by
    simpa using hC 0 (by omega) t y
  have hb0 : PolyBound φ := ⟨C, N, hC₀⟩
  have hb1 : PolyBound (pd₂ φ) :=
    ⟨C, N, fun t y => by simpa [iteratedDeriv_one, pd₂] using hC 1 hn t y⟩
  have hmono' : ∀ y t₁ t₂, t₁ ≤ t₂ → δ * (t₂ - t₁) ≤ φ (t₂, y) - φ (t₁, y) := fun y t₁ t₂ h =>
    mul_sub_le_image_sub_of_le_deriv (fun t => (hφ₁ t y).1) (fun t => (hφ₁ t y).2) h
  have hmono : ∀ y, StrictMono fun t => φ (t, y) := fun y =>
    strictMono_of_deriv_pos fun t => lt_of_lt_of_le hδ (hφ₁ t y).2
  choose ψ hψ using exists_root hδ hφc hmono'
  have hψc : Continuous ψ := continuous_root hδ hφc hmono' hψ
  have hpos_iff : ∀ t y, 0 < φ (t, y) ↔ ψ y < t := fun t y => by
    rw [← hψ y]
    exact (hmono y).lt_iff_lt
  have hP : ∀ y, HasDerivAt (preintKink φ) (tailInt (pd₂ φ) (ψ y) y) y := by
    intro y
    have h := hasDerivAt_preintKink_aux φ (pd₂ φ) hφc hmono
      (fun t y => (hφ₂_diff t y).hasDerivAt) hθc hb0 hb1 y
    have hset : {t : ℝ | 0 < φ (t, y)} = Ioi (ψ y) := by
      ext t
      simp [hpos_iff]
    rw [hset] at h
    exact h
  have hPd : deriv (preintKink φ) = fun y => tailInt (pd₂ φ) (ψ y) y :=
    funext fun y => (hP y).deriv
  have hPdiff : Differentiable ℝ (preintKink φ) := fun y => (hP y).differentiableAt
  have hP0 : ∃ C₀ : ℝ, ∃ N₀ : ℕ, 0 ≤ C₀ ∧ ∀ y, |preintKink φ y| ≤ C₀ * (1 + |y|) ^ N₀ := by
    have hC0 := PolyBound.const_nonneg hC₀
    refine ⟨C * ∫ t, (1 + |t|) ^ N * stdNormalPDF t, N,
      mul_nonneg hC0 (integral_dom_nonneg N), fun y => ?_⟩
    have h := abs_setIntegral_poly_le univ (fun t => max (φ (t, y)) 0) C N y hC0 (fun t =>
      (by simpa using abs_max_sub_max_le_abs (φ (t, y)) 0 0 : |max (φ (t, y)) 0| ≤ |φ (t, y)|).trans
        (hC₀ t y))
    rwa [setIntegral_univ] at h
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  refine TG.of_deriv hPdiff hP0 ?_
  rw [hPd]
  rcases m with _ | m
  · exact tg0_tailInt_comp hθc hb1 hψc
  · have hφT : TG (m + 1) φ := by
      refine ⟨by simpa using hφ, C', N', ?_, fun i hi x => hC' i (by omega) x⟩
      have h := hC' 0 (by omega) 0
      simp only [norm_iteratedFDeriv_zero, norm_zero, add_zero, one_pow, mul_one] at h
      exact (norm_nonneg _).trans h
    have hφd : Differentiable ℝ φ := hφT.1.differentiable (by simp)
    have hD₁ : ∀ p, δ ≤ fderiv ℝ φ p (1, 0) := by
      intro p
      have h := HasFDerivAt.comp_hasDerivAt (f := fun t' => (t', p.2)) p.1
        (hφd (p.1, p.2)).hasFDerivAt ((hasDerivAt_id p.1).prodMk (hasDerivAt_const p.1 p.2))
      have h2 : deriv (fun t' => φ (t', p.2)) p.1 = fderiv ℝ φ p (1, 0) := h.deriv
      rw [← h2]
      exact (hφ₁ p.1 p.2).2
    have hψT : TG (m + 1) ψ := tg_root (by omega) hφT hδ hD₁ hmono' hψ hψc
    apply tg_tailInt_comp ψ m (pd₂ φ)
    · show ContDiff ℝ _ (fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
      simpa using hφ₂
    · rw [pd₂_eq_fderiv hφd]
      exact hφT.fderiv_apply (0, 1)
    · intro b hb
      exact ⟨C, N, fun t y => by
        simp only
        rw [iteratedDeriv_pd₂]
        exact hC (b + 1) (by omega) t y⟩
    · exact hψT

/-- `C^n` regularity, polynomial growth of all derivatives up to order `n`, and membership of
every derivative in `L^p(ρ)`, `1 ≤ p < ∞`. -/
theorem preintKink_sobolev_main (φ : ℝ × ℝ → ℝ) (n : ℕ) (hn : 1 ≤ n) (δ : ℝ) (hδ : 0 < δ)
    (hφ : ContDiff ℝ (n - 1 : ℕ) φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : ContDiff ℝ (n - 1 : ℕ) fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
      |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N)
    (hgrowth_all : ∃ C : ℝ, ∃ N : ℕ, ∀ i ≤ n - 1, ∀ x : ℝ × ℝ,
      ‖iteratedFDeriv ℝ i φ x‖ ≤ C * (1 + ‖x‖) ^ N) :
    ContDiff ℝ n (preintKink φ) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ k ≤ n, ∀ y : ℝ,
        |iteratedDeriv k (preintKink φ) y| ≤ C * (1 + |y|) ^ N) ∧
      ∀ k ≤ n, ∀ p : ℝ, 1 ≤ p →
        Integrable (fun y => |iteratedDeriv k (preintKink φ) y| ^ p * stdNormalPDF y) := by
  have hCn := contDiff_preintKink_main φ n hn δ hδ hφ hφ₁ hφ₂_diff hφ₂ hgrowth
  obtain ⟨-, C, N, hC, hbd⟩ :=
    preintKink_TG φ n hn δ hδ hφ hφ₁ hφ₂_diff hφ₂ hgrowth hgrowth_all
  have hbd' : ∀ k ≤ n, ∀ y : ℝ, |iteratedDeriv k (preintKink φ) y| ≤ C * (1 + |y|) ^ N := by
    intro k hk y
    have := hbd k hk y
    rwa [norm_iteratedFDeriv_eq_norm_iteratedDeriv, Real.norm_eq_abs, Real.norm_eq_abs] at this
  refine ⟨hCn, ⟨C, N, hbd'⟩, fun k hk p hp => ?_⟩
  have hcont : Continuous (iteratedDeriv k (preintKink φ)) :=
    hCn.continuous_iteratedDeriv k (by exact_mod_cast hk)
  refine (integrable_dom (C ^ p) (N * ⌈p⌉₊)).mono' ?_ (ae_of_all _ fun y => ?_)
  · exact ((hcont.abs.rpow_const fun _ => Or.inr (by linarith)).mul
      continuous_stdNormalPDF).aestronglyMeasurable
  · have h1 := hbd' k hk y
    have hy1 : 1 ≤ 1 + |y| := le_add_of_nonneg_right (abs_nonneg y)
    have h2 : |iteratedDeriv k (preintKink φ) y| ^ p ≤ (C * (1 + |y|) ^ N) ^ p :=
      Real.rpow_le_rpow (abs_nonneg _) h1 (by linarith)
    have h3 : (C * (1 + |y|) ^ N) ^ p ≤ C ^ p * (1 + |y|) ^ (N * ⌈p⌉₊) := by
      rw [Real.mul_rpow hC (by positivity)]
      apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hC _)
      rw [← Real.rpow_natCast (1 + |y|) N, ← Real.rpow_mul (by positivity),
        ← Real.rpow_natCast (1 + |y|) (N * ⌈p⌉₊)]
      apply Real.rpow_le_rpow_of_exponent_le hy1
      push_cast
      exact mul_le_mul_of_nonneg_left (Nat.le_ceil p) (Nat.cast_nonneg N)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _),
      abs_of_pos (stdNormalPDF_pos y)]
    exact mul_le_mul_of_nonneg_right (h2.trans h3) (stdNormalPDF_nonneg y)

end Cubature
