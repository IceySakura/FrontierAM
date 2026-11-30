import Theory.GeneralD.Mix
import Theory.Jump
import Mathlib.Analysis.Calculus.FDeriv.Partial

/-!
# Chain rule along coordinate lines and composition `y ↦ G(ψ(y), y)` in the mixed classes
-/

open Filter Topology

namespace Cubature.GeneralD

variable {m : ℕ}

/-- Two-variable chain rule from continuous partial derivatives. -/
lemma hasDerivAt_comp_partials {f f₁ f₂ : ℝ → ℝ → ℝ}
    (h₁ : ∀ a b, HasDerivAt (fun a' => f a' b) (f₁ a b) a)
    (h₂ : ∀ a b, HasDerivAt (fun b' => f a b') (f₂ a b) b)
    (hc₁ : Continuous fun q : ℝ × ℝ => f₁ q.1 q.2) (hc₂ : Continuous fun q : ℝ × ℝ => f₂ q.1 q.2)
    {u v : ℝ → ℝ} {u' v' s₀ : ℝ} (hu : HasDerivAt u u' s₀) (hv : HasDerivAt v v' s₀) :
    HasDerivAt (fun s => f (u s) (v s)) (f₁ (u s₀) (v s₀) * u' + f₂ (u s₀) (v s₀) * v') s₀ := by
  have hstrict := hasStrictFDerivAt_uncurry_coprod (𝕜 := ℝ) (u := (u s₀, v s₀)) (f := f)
    (f₁ := fun a b => (1 : ℝ →L[ℝ] ℝ).smulRight (f₁ a b))
    (f₂ := fun a b => (1 : ℝ →L[ℝ] ℝ).smulRight (f₂ a b))
    (Eventually.of_forall fun q => (h₁ q.1 q.2).hasFDerivAt)
    (Eventually.of_forall fun q => (h₂ q.1 q.2).hasFDerivAt)
    (continuous_smulRight_one hc₁).continuousAt (continuous_smulRight_one hc₂).continuousAt
  have hpath : HasDerivAt (fun s => (u s, v s)) (u', v') s₀ := hu.prodMk hv
  have h := HasFDerivAt.comp_hasDerivAt (f := fun s => (u s, v s)) s₀ hstrict.hasFDerivAt hpath
  refine h.congr_deriv ?_
  simp [Function.HasUncurry.uncurry, ContinuousLinearMap.coprod_apply]
  ring

lemma continuous_line (y : Fin m → ℝ) (k : Fin m) :
    Continuous fun q : ℝ × ℝ => (q.1, Function.update y k q.2) :=
  continuous_fst.prodMk (continuous_const.update k continuous_snd)

/-- Chain rule along the `k`-th coordinate line for `s ↦ G(u(s), y + (s - y_k) e_k)`. -/
lemma MixK.hasDerivAt_comp_line {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ}
    (hG : MixK a β G) (ha : 0 < a) {k : Fin m} (hk : 0 < β k) {u : ℝ → ℝ} {u' : ℝ}
    (y : Fin m → ℝ) (hu : HasDerivAt u u' (y k)) :
    HasDerivAt (fun s => G (u s, Function.update y k s))
      (pdt G (u (y k), y) * u' + pdk k G (u (y k), y)) (y k) := by
  have hc₁ : Continuous fun q : ℝ × ℝ => pdt G (q.1, Function.update y k q.2) :=
    (hG.mixT ha).continuous.comp (continuous_line y k)
  have hc₂ : Continuous fun q : ℝ × ℝ => pdk k G (q.1, Function.update y k q.2) :=
    (hG.mixY hk).continuous.comp (continuous_line y k)
  have h := hasDerivAt_comp_partials (f := fun a b => G (a, Function.update y k b))
    (f₁ := fun a b => pdt G (a, Function.update y k b))
    (f₂ := fun a b => pdk k G (a, Function.update y k b))
    (fun a b => hG.hasDerivAt_t ha a _) (fun a b => hG.hasDerivAt_y hk a y b) hc₁ hc₂ hu
    (hasDerivAt_id (y k))
  simpa only [Function.update_eq_self, id, mul_one] using h

lemma PG.comp {G : ℝ × (Fin m → ℝ) → ℝ} (hG : PG G) {ψ : (Fin m → ℝ) → ℝ}
    (hψ : PG (fun p : ℝ × (Fin m → ℝ) => ψ p.2)) : PG (fun p => G (ψ p.2, p.2)) := by
  obtain ⟨C, N, hC, h⟩ := hG
  obtain ⟨C', N', hC', h'⟩ := hψ
  refine ⟨C * (2 + C') ^ N, (N' + 1) * N, by positivity, fun t y => ?_⟩
  set X := 1 + |t| + ‖y‖ with hXdef
  have hX : 1 ≤ X := one_le_X t y
  have hψy : |ψ y| ≤ C' * X ^ N' := h' t y
  have e1 : X ^ N' ≤ X ^ (N' + 1) := pow_le_pow_right₀ hX (Nat.le_succ _)
  have e2 : X ≤ X ^ (N' + 1) := by
    calc X = X ^ 1 := (pow_one X).symm
      _ ≤ X ^ (N' + 1) := pow_le_pow_right₀ hX (by omega)
  have e3 : 1 ≤ X ^ (N' + 1) := one_le_pow₀ hX
  have hy : ‖y‖ ≤ X := by
    have := abs_nonneg t
    linarith
  have key : 1 + |ψ y| + ‖y‖ ≤ (2 + C') * X ^ (N' + 1) := by
    have e4 : C' * X ^ N' ≤ C' * X ^ (N' + 1) := mul_le_mul_of_nonneg_left e1 hC'
    nlinarith
  calc |G (ψ y, y)| ≤ C * (1 + |ψ y| + ‖y‖) ^ N := h (ψ y) y
    _ ≤ C * ((2 + C') * X ^ (N' + 1)) ^ N := by
        apply mul_le_mul_of_nonneg_left _ hC
        exact pow_le_pow_left₀ (by positivity) key N
    _ = C * (2 + C') ^ N * X ^ ((N' + 1) * N) := by
        rw [mul_pow, ← pow_mul]
        ring

/-- **Composition in the mixed classes.** If `G` has mixed smoothness `(a, β)` with
`a ≥ |β|` and `ψ` has mixed smoothness `β`, then `y ↦ G(ψ(y), y)` has mixed smoothness `β`. -/
theorem MixK.comp_aux (ψ : (Fin m → ℝ) → ℝ) : ∀ a (β : Fin m → ℕ), ∀ G : ℝ × (Fin m → ℝ) → ℝ,
    ∑ k, β k ≤ a → MixK a β G → MixK 0 β (fun p => ψ p.2) →
      MixK 0 β (fun p => G (ψ p.2, p.2)) := by
  refine ord_induction fun a β ih G hβa hG hψ => ?_
  have hψline : ∀ k, 0 < β k → ∀ y : Fin m → ℝ,
      HasDerivAt (fun s => ψ (Function.update y k s)) (pdy k ψ y) (y k) :=
    fun k hk y => (hψ.diffY hk 0 y).hasDerivAt
  have hderiv : ∀ k, 0 < β k → ∀ y : Fin m → ℝ,
      HasDerivAt (fun s => G (ψ (Function.update y k s), Function.update y k s))
        (pdt G (ψ y, y) * pdy k ψ y + pdk k G (ψ y, y)) (y k) := by
    intro k hk y
    have hak : 0 < a := by
      have : β k ≤ ∑ j, β j := Finset.single_le_sum (fun j _ => Nat.zero_le _) (Finset.mem_univ k)
      omega
    have h := hG.hasDerivAt_comp_line hak hk y (hψline k hk y)
    simpa only [Function.update_eq_self] using h
  refine MixK.intro (hG.continuous.comp (hψ.continuous.prodMk continuous_snd))
    (hG.pg.comp hψ.pg).growth (fun h0 => absurd h0 (lt_irrefl 0))
    (fun h0 => absurd h0 (lt_irrefl 0)) (fun k hk t y => (hderiv k hk y).differentiableAt)
    (fun k hk => ?_)
  have e : pdk k (fun p : ℝ × (Fin m → ℝ) => G (ψ p.2, p.2)) =
      fun p => pdt G (ψ p.2, p.2) * pdk k (fun p : ℝ × (Fin m → ℝ) => ψ p.2) p +
        pdk k G (ψ p.2, p.2) := by
    funext p
    exact (hderiv k hk p.2).deriv
  rw [e]
  have hsum := sum_update_pred hk
  have hlt := ord_y_lt a hk
  set β' := Function.update β k (β k - 1) with hβ'
  have hak : 0 < a := by
    have : β k ≤ ∑ j, β j := Finset.single_le_sum (fun j _ => Nat.zero_le _) (Finset.mem_univ k)
    omega
  have hψ' : MixK 0 β' (fun p : ℝ × (Fin m → ℝ) => ψ p.2) :=
    hψ.mono le_rfl (update_pred_le_self β k)
  have h1 : MixK 0 β' (fun p : ℝ × (Fin m → ℝ) => pdt G (ψ p.2, p.2)) :=
    ih (a - 1) β' (by omega) (pdt G) (by omega)
      ((hG.mixT hak).mono le_rfl (update_pred_le_self β k)) hψ'
  have h2 : MixK 0 β' (fun p : ℝ × (Fin m → ℝ) => pdk k G (ψ p.2, p.2)) :=
    ih a β' hlt (pdk k G) (by omega) (hG.mixY hk) hψ'
  exact (h1.mul (hψ.mixY hk)).add h2

theorem MixK.comp {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} {ψ : (Fin m → ℝ) → ℝ}
    (hβa : ∑ k, β k ≤ a) (hG : MixK a β G) (hψ : MixK 0 β (fun p => ψ p.2)) :
    MixK 0 β (fun p => G (ψ p.2, p.2)) :=
  MixK.comp_aux ψ a β G hβa hG hψ

/-- `MixB` as `MixK` with no `t`-dependence. -/
theorem MixB.toK {β : Fin m → ℕ} {F : (Fin m → ℝ) → ℝ} (h : MixB β F) :
    MixK 0 β (fun p => F p.2) := by
  induction h with
  | intro hc hg hd hm ih =>
    refine MixK.intro (hc.comp continuous_snd) ?_ (fun h0 => absurd h0 (lt_irrefl 0))
      (fun h0 => absurd h0 (lt_irrefl 0)) (fun k hk t y => hd k hk y) (fun k hk => ih k hk)
    obtain ⟨C, N, hC⟩ := hg
    have hC0 : 0 ≤ C := by
      have h0 := hC 0
      simp only [norm_zero, add_zero, one_pow, mul_one] at h0
      exact (abs_nonneg _).trans h0
    refine ⟨C, N, fun t y => (hC y).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith [abs_nonneg t]) N) hC0)⟩

theorem MixK.toB : ∀ (β : Fin m → ℕ) (F : (Fin m → ℝ) → ℝ), MixK 0 β (fun p => F p.2) →
    MixB β F := by
  suffices h : ∀ n, ∀ β : Fin m → ℕ, ∑ k, β k = n → ∀ F : (Fin m → ℝ) → ℝ,
      MixK 0 β (fun p => F p.2) → MixB β F from fun β F hF => h _ β rfl F hF
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro β hn F hF
    refine MixB.intro (hF.continuous.comp
      ((continuous_const : Continuous fun _ : Fin m → ℝ => (0 : ℝ)).prodMk continuous_id)) ?_
      (fun k hk y => hF.diffY hk 0 y) (fun k hk => ?_)
    · obtain ⟨C, N, hC⟩ := hF.pg.growth
      exact ⟨C, N, fun y => by simpa using hC 0 y⟩
    · have := sum_update_pred hk
      exact ih _ (by omega) _ rfl (pdy k F) (hF.mixY hk)

end Cubature.GeneralD
