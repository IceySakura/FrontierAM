import Theory.Defs
import Mathlib.Analysis.Distribution.TemperateGrowth
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.ZPow
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.ContDiff.Bounds

/-!
# Functions of class `C^k` whose derivatives up to order `k` have polynomial growth

`TG k f` (finite-order version of Mathlib's `Function.HasTemperateGrowth`), with closure under
sums, products, compositions, inversion of functions bounded below, and (in dimension one)
differentiation / integration.
-/

open Set

namespace Cubature

variable {E F G : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F]
  [NormedSpace ℝ F] [NormedAddCommGroup G] [NormedSpace ℝ G]

/-- `f` is `C^k` and its iterated derivatives of order `≤ k` have (uniform) polynomial growth. -/
def TG (k : ℕ) (f : E → F) : Prop :=
  ContDiff ℝ k f ∧ ∃ C : ℝ, ∃ N : ℕ, 0 ≤ C ∧
    ∀ i ≤ k, ∀ x, ‖iteratedFDeriv ℝ i f x‖ ≤ C * (1 + ‖x‖) ^ N

omit [NormedSpace ℝ E] in
lemma one_le_one_add_norm (x : E) : 1 ≤ 1 + ‖x‖ := le_add_of_nonneg_right (norm_nonneg x)

omit [NormedSpace ℝ E] in
lemma pow_le_pow_max_left (x : E) (N M : ℕ) : (1 + ‖x‖) ^ N ≤ (1 + ‖x‖) ^ max N M :=
  pow_le_pow_right₀ (one_le_one_add_norm x) (le_max_left _ _)

omit [NormedSpace ℝ E] in
lemma pow_le_pow_max_right (x : E) (N M : ℕ) : (1 + ‖x‖) ^ M ≤ (1 + ‖x‖) ^ max N M :=
  pow_le_pow_right₀ (one_le_one_add_norm x) (le_max_right _ _)

lemma TG.mono {k j : ℕ} {f : E → F} (h : TG k f) (hj : j ≤ k) : TG j f := by
  obtain ⟨hc, C, N, hC, hb⟩ := h
  exact ⟨hc.of_le (by exact_mod_cast hj), C, N, hC, fun i hi => hb i (hi.trans hj)⟩

lemma TG.of_hasTemperateGrowth {f : E → F} (h : f.HasTemperateGrowth) (k : ℕ) : TG k f := by
  obtain ⟨N, C, hC, hb⟩ := h.norm_iteratedFDeriv_le_uniform k
  exact ⟨h.1.of_le (by exact_mod_cast le_top), C, N, hC, hb⟩

lemma TG.const (k : ℕ) (c : F) : TG k (fun _ : E => c) :=
  TG.of_hasTemperateGrowth (Function.HasTemperateGrowth.const c) k

lemma TG.clm (k : ℕ) (L : E →L[ℝ] F) : TG k (fun x => L x) :=
  TG.of_hasTemperateGrowth L.hasTemperateGrowth k

lemma TG.id' (k : ℕ) : TG k (fun x : E => x) :=
  TG.of_hasTemperateGrowth Function.HasTemperateGrowth.id' k

/-- Composition, outer function controlled only on a set containing the range of the inner one. -/
lemma TG.comp_within {k : ℕ} {g : F → G} {f : E → F} {t : Set F} (ht : range f ⊆ t)
    (ht' : UniqueDiffOn ℝ t) (hg₁ : ContDiffOn ℝ k g t)
    (hg₂ : ∃ C : ℝ, ∃ N : ℕ, 0 ≤ C ∧
      ∀ i ≤ k, ∀ z ∈ t, ‖iteratedFDerivWithin ℝ i g t z‖ ≤ C * (1 + ‖z‖) ^ N)
    (hf : TG k f) : TG k (g ∘ f) := by
  obtain ⟨hfc, C₁, N₁, hC₁, h₁⟩ := hf
  obtain ⟨C₂, N₂, hC₂, h₂⟩ := hg₂
  refine ⟨hg₁.comp_contDiff hfc (fun x => ht ⟨x, rfl⟩),
    (k.factorial : ℝ) * (C₂ * (1 + C₁) ^ N₂) * (1 + C₁) ^ k, N₁ * N₂ + N₁ * k,
    by positivity, fun i hi x => ?_⟩
  set a : ℝ := (1 + ‖x‖) ^ N₁ with ha
  have ha1 : 1 ≤ a := one_le_pow₀ (one_le_one_add_norm x)
  have hfx : ‖f x‖ ≤ C₁ * a := by simpa using h₁ 0 (Nat.zero_le _) x
  have hD1 : 1 ≤ (1 + C₁) * a := one_le_mul_of_one_le_of_one_le (by linarith) ha1
  have hfa : 1 + ‖f x‖ ≤ (1 + C₁) * a := by nlinarith
  have hg' : ∀ j, j ≤ i → ‖iteratedFDerivWithin ℝ j g t (f x)‖ ≤
      C₂ * (1 + C₁) ^ N₂ * (1 + ‖x‖) ^ (N₁ * N₂) := by
    intro j hj
    calc ‖iteratedFDerivWithin ℝ j g t (f x)‖ ≤ C₂ * (1 + ‖f x‖) ^ N₂ :=
          h₂ j (hj.trans hi) (f x) (ht ⟨x, rfl⟩)
      _ ≤ C₂ * ((1 + C₁) * a) ^ N₂ := by
          gcongr
      _ = C₂ * (1 + C₁) ^ N₂ * (1 + ‖x‖) ^ (N₁ * N₂) := by
          rw [mul_pow, ha, ← pow_mul]
          ring
  have hf' : ∀ j, 1 ≤ j → j ≤ i → ‖iteratedFDeriv ℝ j f x‖ ≤ ((1 + C₁) * a) ^ j := by
    intro j hj hji
    calc ‖iteratedFDeriv ℝ j f x‖ ≤ C₁ * a := h₁ j (hji.trans hi) x
      _ ≤ (1 + C₁) * a := by nlinarith
      _ ≤ ((1 + C₁) * a) ^ j := le_self_pow₀ hD1 (by omega)
  have key := norm_iteratedFDeriv_comp_le' ht ht' hg₁ hfc (by exact_mod_cast hi) x hg' hf'
  calc ‖iteratedFDeriv ℝ i (g ∘ f) x‖
      ≤ i.factorial * (C₂ * (1 + C₁) ^ N₂ * (1 + ‖x‖) ^ (N₁ * N₂)) * ((1 + C₁) * a) ^ i := key
    _ ≤ k.factorial * (C₂ * (1 + C₁) ^ N₂ * (1 + ‖x‖) ^ (N₁ * N₂)) * ((1 + C₁) * a) ^ k := by
        gcongr
    _ = _ := by
        rw [mul_pow, ha, ← pow_mul, pow_add]
        ring

lemma TG.comp {k : ℕ} {g : F → G} {f : E → F} (hg : TG k g) (hf : TG k f) : TG k (g ∘ f) := by
  obtain ⟨hgc, C, N, hC, hb⟩ := hg
  refine TG.comp_within (t := univ) (subset_univ _) uniqueDiffOn_univ hgc.contDiffOn
    ⟨C, N, hC, fun i hi z _ => ?_⟩ hf
  rw [iteratedFDerivWithin_univ]
  exact hb i hi z

lemma TG.add {k : ℕ} {f g : E → F} (hf : TG k f) (hg : TG k g) :
    TG k (fun x => f x + g x) := by
  obtain ⟨hfc, C₁, N₁, hC₁, h₁⟩ := hf
  obtain ⟨hgc, C₂, N₂, hC₂, h₂⟩ := hg
  refine ⟨hfc.add hgc, C₁ + C₂, max N₁ N₂, by positivity, fun i hi x => ?_⟩
  have hfi : ContDiffAt ℝ i f x := (hfc.of_le (by exact_mod_cast hi)).contDiffAt
  have hgi : ContDiffAt ℝ i g x := (hgc.of_le (by exact_mod_cast hi)).contDiffAt
  rw [show (fun x => f x + g x) = f + g from rfl, iteratedFDeriv_add_apply hfi hgi]
  calc ‖iteratedFDeriv ℝ i f x + iteratedFDeriv ℝ i g x‖
      ≤ ‖iteratedFDeriv ℝ i f x‖ + ‖iteratedFDeriv ℝ i g x‖ := norm_add_le _ _
    _ ≤ C₁ * (1 + ‖x‖) ^ N₁ + C₂ * (1 + ‖x‖) ^ N₂ := add_le_add (h₁ i hi x) (h₂ i hi x)
    _ ≤ C₁ * (1 + ‖x‖) ^ max N₁ N₂ + C₂ * (1 + ‖x‖) ^ max N₁ N₂ :=
        add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_max_left x N₁ N₂) hC₁)
          (mul_le_mul_of_nonneg_left (pow_le_pow_max_right x N₁ N₂) hC₂)
    _ = _ := by ring

lemma TG.neg {k : ℕ} {f : E → F} (hf : TG k f) : TG k (fun x => -f x) := by
  obtain ⟨hfc, C, N, hC, h⟩ := hf
  refine ⟨hfc.neg, C, N, hC, fun i hi x => ?_⟩
  rw [show (fun x => -f x) = -f from rfl, iteratedFDeriv_neg_apply, norm_neg]
  exact h i hi x

lemma TG.mul {k : ℕ} {f g : E → ℝ} (hf : TG k f) (hg : TG k g) : TG k (fun x => f x * g x) := by
  obtain ⟨hfc, C₁, N₁, hC₁, h₁⟩ := hf
  obtain ⟨hgc, C₂, N₂, hC₂, h₂⟩ := hg
  refine ⟨hfc.mul hgc, 2 ^ k * (C₁ * C₂), N₁ + N₂, by positivity, fun i hi x => ?_⟩
  have key := norm_iteratedFDeriv_mul_le hfc hgc x (by exact_mod_cast hi)
  calc _ ≤ ∑ j ∈ Finset.range (i + 1), (i.choose j : ℝ) * ‖iteratedFDeriv ℝ j f x‖ *
        ‖iteratedFDeriv ℝ (i - j) g x‖ := key
    _ ≤ ∑ j ∈ Finset.range (i + 1), (i.choose j : ℝ) * (C₁ * (1 + ‖x‖) ^ N₁) *
        (C₂ * (1 + ‖x‖) ^ N₂) := by
        apply Finset.sum_le_sum
        intro j hj
        have hj' : j ≤ i := Nat.lt_succ_iff.1 (Finset.mem_range.1 hj)
        have e1 := h₁ j (hj'.trans hi) x
        have e2 := h₂ (i - j) ((Nat.sub_le i j).trans hi) x
        gcongr
    _ = 2 ^ i * (C₁ * C₂) * (1 + ‖x‖) ^ (N₁ + N₂) := by
        rw [← Finset.sum_mul, ← Finset.sum_mul]
        have : ∑ j ∈ Finset.range (i + 1), (i.choose j : ℝ) = 2 ^ i := by
          exact_mod_cast Nat.sum_range_choose i
        rw [this, pow_add]
        ring
    _ ≤ 2 ^ k * (C₁ * C₂) * (1 + ‖x‖) ^ (N₁ + N₂) := by
        gcongr
        · norm_num

lemma TG.prodMk {k : ℕ} {f : E → F} {g : E → G} (hf : TG k f) (hg : TG k g) :
    TG k (fun x => (f x, g x)) := by
  have h1 : TG k (fun x => ContinuousLinearMap.inl ℝ F G (f x)) :=
    (TG.clm k (ContinuousLinearMap.inl ℝ F G)).comp hf
  have h2 : TG k (fun x => ContinuousLinearMap.inr ℝ F G (g x)) :=
    (TG.clm k (ContinuousLinearMap.inr ℝ F G)).comp hg
  have h := h1.add h2
  convert h using 1
  funext x
  simp

/-- Inverse of a function bounded below by `δ > 0`. -/
lemma TG.inv {k : ℕ} {g : E → ℝ} {δ : ℝ} (hδ : 0 < δ) (hg : TG k g) (hgδ : ∀ x, δ ≤ g x) :
    TG k (fun x => (g x)⁻¹) := by
  have ht : range g ⊆ Ici δ := by
    rintro _ ⟨x, rfl⟩
    exact hgδ x
  have hsub : Ici δ ⊆ ({0}ᶜ : Set ℝ) := fun z hz => by
    simp only [mem_compl_iff, mem_singleton_iff]
    exact (lt_of_lt_of_le hδ hz).ne'
  have hcd : ContDiffOn ℝ k (Inv.inv : ℝ → ℝ) (Ici δ) := (contDiffOn_inv ℝ).mono hsub
  have hM : 1 ≤ max 1 δ⁻¹ := le_max_left _ _
  refine TG.comp_within (g := (Inv.inv : ℝ → ℝ)) ht (uniqueDiffOn_Ici δ) hcd
    ⟨k.factorial * (max 1 δ⁻¹) ^ (k + 1), 0, by positivity, fun i hi z hz => ?_⟩ hg
  have hz0 : 0 < z := lt_of_lt_of_le hδ hz
  rw [iteratedFDerivWithin_eq_iteratedFDeriv (uniqueDiffOn_Ici δ) (contDiffAt_inv ℝ hz0.ne') hz,
    norm_iteratedFDeriv_eq_norm_iteratedDeriv, iteratedDeriv_eq_iterate, iter_deriv_inv]
  have hzpow : z ^ (-1 - (i : ℤ)) = (z⁻¹) ^ (i + 1) := by
    rw [show (-1 - (i : ℤ)) = -((i + 1 : ℕ) : ℤ) by push_cast; ring, zpow_neg, zpow_natCast,
      inv_pow]
  rw [hzpow, pow_zero, mul_one, norm_mul, norm_mul, norm_pow, norm_neg, norm_one, one_pow,
    one_mul, Real.norm_natCast, norm_pow, Real.norm_eq_abs, abs_inv, abs_of_pos hz0]
  have h1 : z⁻¹ ≤ max 1 δ⁻¹ := (inv_anti₀ hδ hz).trans (le_max_right _ _)
  have h2 : (z⁻¹) ^ (i + 1) ≤ (max 1 δ⁻¹) ^ (k + 1) :=
    (pow_le_pow_left₀ (inv_nonneg.2 hz0.le) h1 _).trans (pow_le_pow_right₀ hM (by omega))
  have h3 : (i.factorial : ℝ) ≤ k.factorial := by exact_mod_cast Nat.factorial_le hi
  exact mul_le_mul h3 h2 (by positivity) (by positivity)

/-- Dimension one: differentiation lowers the order by one. -/
lemma TG.derivTG {k : ℕ} {f : ℝ → ℝ} (h : TG (k + 1) f) : TG k (deriv f) := by
  obtain ⟨hc, C, N, hC, hb⟩ := h
  have hc' : ContDiff ℝ ((k : WithTop ℕ∞) + 1) f := by exact_mod_cast hc
  refine ⟨(contDiff_succ_iff_deriv.1 hc').2.2, C, N, hC, fun i hi x => ?_⟩
  have := hb (i + 1) (by omega) x
  rw [norm_iteratedFDeriv_eq_norm_iteratedDeriv] at this ⊢
  rwa [iteratedDeriv_succ'] at this

/-- Dimension one: a polynomially bounded differentiable function whose derivative is `TG k`
is `TG (k + 1)`. -/
lemma TG.of_deriv {k : ℕ} {f : ℝ → ℝ} (hd : Differentiable ℝ f)
    (h0 : ∃ C : ℝ, ∃ N : ℕ, 0 ≤ C ∧ ∀ x, |f x| ≤ C * (1 + |x|) ^ N) (h : TG k (deriv f)) :
    TG (k + 1) f := by
  obtain ⟨hc, C₁, N₁, hC₁, h₁⟩ := h
  obtain ⟨C₀, N₀, hC₀, h₀⟩ := h0
  refine ⟨?_, C₀ + C₁, max N₀ N₁, by positivity, fun i hi x => ?_⟩
  · have : ContDiff ℝ ((k : WithTop ℕ∞) + 1) f := contDiff_succ_iff_deriv.2 ⟨hd, by simp, hc⟩
    exact_mod_cast this
  · rcases i with _ | i
    · rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs]
      calc |f x| ≤ C₀ * (1 + |x|) ^ N₀ := h₀ x
        _ = C₀ * (1 + ‖x‖) ^ N₀ := by rw [Real.norm_eq_abs]
        _ ≤ C₀ * (1 + ‖x‖) ^ max N₀ N₁ :=
            mul_le_mul_of_nonneg_left (pow_le_pow_max_left x N₀ N₁) hC₀
        _ ≤ (C₀ + C₁) * (1 + ‖x‖) ^ max N₀ N₁ := by
            have : 0 ≤ (1 + ‖x‖) ^ max N₀ N₁ := by positivity
            nlinarith
    · have := h₁ i (by omega) x
      rw [norm_iteratedFDeriv_eq_norm_iteratedDeriv] at this ⊢
      rw [iteratedDeriv_succ']
      calc ‖iteratedDeriv i (deriv f) x‖ ≤ C₁ * (1 + ‖x‖) ^ N₁ := this
        _ ≤ C₁ * (1 + ‖x‖) ^ max N₀ N₁ :=
            mul_le_mul_of_nonneg_left (pow_le_pow_max_right x N₀ N₁) hC₁
        _ ≤ (C₀ + C₁) * (1 + ‖x‖) ^ max N₀ N₁ := by
            have : 0 ≤ (1 + ‖x‖) ^ max N₀ N₁ := by positivity
            nlinarith

/-- A directional derivative `x ↦ Dθ(x) v` of a `TG (k + 1)` function is `TG k`. -/
lemma TG.fderiv_apply {k : ℕ} {θ : E → F} (h : TG (k + 1) θ) (v : E) :
    TG k (fun x => fderiv ℝ θ x v) := by
  obtain ⟨hc, C, N, hC, hb⟩ := h
  have hc' : ContDiff ℝ ((k : WithTop ℕ∞) + 1) θ := by exact_mod_cast hc
  have hfd : ContDiff ℝ k (fderiv ℝ θ) := hc'.fderiv_right le_rfl
  refine ⟨hfd.clm_apply contDiff_const, ‖v‖ * C, N, by positivity, fun i hi x => ?_⟩
  calc ‖iteratedFDeriv ℝ i (fun y => fderiv ℝ θ y v) x‖
      ≤ ‖v‖ * ‖iteratedFDeriv ℝ i (fderiv ℝ θ) x‖ :=
        norm_iteratedFDeriv_clm_apply_const hfd.contDiffAt (by exact_mod_cast hi)
    _ = ‖v‖ * ‖iteratedFDeriv ℝ (i + 1) θ x‖ := by rw [norm_iteratedFDeriv_fderiv]
    _ ≤ ‖v‖ * (C * (1 + ‖x‖) ^ N) := by
        gcongr
        exact hb (i + 1) (by omega) x
    _ = _ := by ring

/-- The standard normal density has temperate growth. -/
lemma hasTemperateGrowth_stdNormalPDF : stdNormalPDF.HasTemperateGrowth := by
  have hq : (fun t : ℝ => -(t * t) * (1 / 2)).HasTemperateGrowth := by fun_prop
  have hexp : (Real.exp ∘ fun t : ℝ => -(t * t) * (1 / 2)).HasTemperateGrowth := by
    refine Function.HasTemperateGrowth.comp' (t := Iic 0) ?_ (uniqueDiffOn_Iic 0)
      Real.contDiff_exp.contDiffOn ?_ hq
    · rintro _ ⟨t, rfl⟩
      simp only [mem_Iic]
      nlinarith [mul_self_nonneg t]
    · intro N
      refine ⟨0, 1, zero_le_one, fun n _ x hx => ?_⟩
      rw [iteratedFDerivWithin_eq_iteratedFDeriv (uniqueDiffOn_Iic 0) Real.contDiff_exp.contDiffAt
        hx, norm_iteratedFDeriv_eq_norm_iteratedDeriv, iteratedDeriv_eq_iterate,
        Real.iter_deriv_exp]
      simp only [Real.norm_eq_abs, Real.abs_exp, pow_zero, mul_one]
      exact Real.exp_le_one_iff.2 hx
  have heq : stdNormalPDF = fun t =>
      (Real.exp ∘ fun t : ℝ => -(t * t) * (1 / 2)) t * (Real.sqrt (2 * Real.pi))⁻¹ := by
    funext t
    simp only [stdNormalPDF, Function.comp_apply, div_eq_mul_inv]
    congr 2
    ring
  rw [heq]
  exact hexp.mul (Function.HasTemperateGrowth.const _)

end Cubature
