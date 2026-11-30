import Theory.GeneralD.Defs
import Theory.Temperate
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add

/-!
# Closure properties of the mixed classes `MixK`, `MixB`
-/

open Finset

namespace Cubature.GeneralD

variable {m : ℕ}

/-- Polynomial growth on `ℝ × ℝ^m` with a nonnegative constant. -/
def PG (G : ℝ × (Fin m → ℝ) → ℝ) : Prop :=
  ∃ C : ℝ, ∃ N : ℕ, 0 ≤ C ∧ ∀ t y, |G (t, y)| ≤ C * (1 + |t| + ‖y‖) ^ N

lemma one_le_X (t : ℝ) (y : Fin m → ℝ) : 1 ≤ 1 + |t| + ‖y‖ := by
  have := abs_nonneg t
  have := norm_nonneg y
  linarith

lemma PG.of_growth {G : ℝ × (Fin m → ℝ) → ℝ}
    (h : ∃ C : ℝ, ∃ N : ℕ, ∀ t y, |G (t, y)| ≤ C * (1 + |t| + ‖y‖) ^ N) : PG G := by
  obtain ⟨C, N, hC⟩ := h
  refine ⟨C, N, ?_, hC⟩
  have h0 := hC 0 0
  simp only [abs_zero, norm_zero, add_zero, one_pow, mul_one] at h0
  exact (abs_nonneg _).trans h0

lemma PG.growth {G : ℝ × (Fin m → ℝ) → ℝ} (h : PG G) :
    ∃ C : ℝ, ∃ N : ℕ, ∀ t y, |G (t, y)| ≤ C * (1 + |t| + ‖y‖) ^ N := by
  obtain ⟨C, N, -, hC⟩ := h
  exact ⟨C, N, hC⟩

lemma PG.add {G H : ℝ × (Fin m → ℝ) → ℝ} (hG : PG G) (hH : PG H) :
    PG (fun p => G p + H p) := by
  obtain ⟨C₁, N₁, hC₁, h₁⟩ := hG
  obtain ⟨C₂, N₂, hC₂, h₂⟩ := hH
  refine ⟨C₁ + C₂, max N₁ N₂, by positivity, fun t y => ?_⟩
  have hX := one_le_X t y
  have e1 : (1 + |t| + ‖y‖) ^ N₁ ≤ (1 + |t| + ‖y‖) ^ max N₁ N₂ :=
    pow_le_pow_right₀ hX (le_max_left _ _)
  have e2 : (1 + |t| + ‖y‖) ^ N₂ ≤ (1 + |t| + ‖y‖) ^ max N₁ N₂ :=
    pow_le_pow_right₀ hX (le_max_right _ _)
  calc |G (t, y) + H (t, y)| ≤ |G (t, y)| + |H (t, y)| := abs_add_le _ _
    _ ≤ C₁ * (1 + |t| + ‖y‖) ^ N₁ + C₂ * (1 + |t| + ‖y‖) ^ N₂ := add_le_add (h₁ t y) (h₂ t y)
    _ ≤ C₁ * (1 + |t| + ‖y‖) ^ max N₁ N₂ + C₂ * (1 + |t| + ‖y‖) ^ max N₁ N₂ :=
        add_le_add (mul_le_mul_of_nonneg_left e1 hC₁) (mul_le_mul_of_nonneg_left e2 hC₂)
    _ = (C₁ + C₂) * (1 + |t| + ‖y‖) ^ max N₁ N₂ := by ring

lemma PG.mul {G H : ℝ × (Fin m → ℝ) → ℝ} (hG : PG G) (hH : PG H) :
    PG (fun p => G p * H p) := by
  obtain ⟨C₁, N₁, hC₁, h₁⟩ := hG
  obtain ⟨C₂, N₂, hC₂, h₂⟩ := hH
  refine ⟨C₁ * C₂, N₁ + N₂, by positivity, fun t y => ?_⟩
  rw [abs_mul, pow_add]
  calc |G (t, y)| * |H (t, y)| ≤ (C₁ * (1 + |t| + ‖y‖) ^ N₁) * (C₂ * (1 + |t| + ‖y‖) ^ N₂) :=
        mul_le_mul (h₁ t y) (h₂ t y) (abs_nonneg _) ((abs_nonneg _).trans (h₁ t y))
    _ = _ := by ring

lemma PG.neg {G : ℝ × (Fin m → ℝ) → ℝ} (hG : PG G) : PG (fun p => -G p) := by
  obtain ⟨C, N, hC, h⟩ := hG
  exact ⟨C, N, hC, fun t y => by rw [abs_neg]; exact h t y⟩

lemma PG.const (c : ℝ) : PG (fun _ : ℝ × (Fin m → ℝ) => c) :=
  ⟨|c|, 0, abs_nonneg c, fun t y => by simp⟩

namespace MixK

variable {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ}

lemma continuous (h : MixK a β G) : Continuous G := by
  cases h with
  | intro hc _ _ _ _ _ => exact hc

lemma pg (h : MixK a β G) : PG G := by
  cases h with
  | intro _ hg _ _ _ _ => exact PG.of_growth hg

lemma diffT (h : MixK a β G) (ha : 0 < a) (t : ℝ) (y : Fin m → ℝ) :
    DifferentiableAt ℝ (fun s => G (s, y)) t := by
  cases h with
  | intro _ _ hd _ _ _ => exact hd ha t y

lemma mixT (h : MixK a β G) (ha : 0 < a) : MixK (a - 1) β (pdt G) := by
  cases h with
  | intro _ _ _ hm _ _ => exact hm ha

lemma diffY (h : MixK a β G) {k : Fin m} (hk : 0 < β k) (t : ℝ) (y : Fin m → ℝ) :
    DifferentiableAt ℝ (fun s => G (t, Function.update y k s)) (y k) := by
  cases h with
  | intro _ _ _ _ hd _ => exact hd k hk t y

lemma mixY (h : MixK a β G) {k : Fin m} (hk : 0 < β k) :
    MixK a (Function.update β k (β k - 1)) (pdk k G) := by
  cases h with
  | intro _ _ _ _ _ hm => exact hm k hk

end MixK

lemma sum_update_pred {β : Fin m → ℕ} {k : Fin m} (hk : 0 < β k) :
    (∑ j, Function.update β k (β k - 1) j) + 1 = ∑ j, β j := by
  rw [Finset.sum_update_of_mem (Finset.mem_univ k), ← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
  simp only [Finset.sdiff_singleton_eq_erase]
  omega

lemma update_pred_le {β β' : Fin m → ℕ} (h : β' ≤ β) (k : Fin m) :
    Function.update β' k (β' k - 1) ≤ Function.update β k (β k - 1) := by
  intro j
  by_cases hj : j = k
  · subst hj
    simp only [Function.update_self]
    have hj' : β' j ≤ β j := h j
    omega
  · simp only [Function.update_of_ne hj]
    exact h j

lemma update_pred_le_self (β : Fin m → ℕ) (k : Fin m) : Function.update β k (β k - 1) ≤ β := by
  intro j
  by_cases hj : j = k
  · subst hj
    simp
  · simp [Function.update_of_ne hj]

theorem MixK.mono {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} (h : MixK a β G) :
    ∀ {a' : ℕ} {β' : Fin m → ℕ}, a' ≤ a → β' ≤ β → MixK a' β' G := by
  induction h with
  | intro hc hg hdt hmt hdy hmy ihT ihY =>
    intro a' β' ha hβ
    refine MixK.intro hc hg (fun ha' => hdt (by omega)) (fun ha' => ihT (by omega) (by omega) hβ)
      (fun k hk => hdy k (lt_of_lt_of_le hk (hβ k))) (fun k hk => ?_)
    exact ihY k (lt_of_lt_of_le hk (hβ k)) ha (update_pred_le hβ k)

/-- Strong induction on the total order `a + ∑ β`. -/
theorem ord_induction {P : ℕ → (Fin m → ℕ) → Prop}
    (step : ∀ a β, (∀ a' β', a' + ∑ k, β' k < a + ∑ k, β k → P a' β') → P a β) :
    ∀ a β, P a β := by
  suffices h : ∀ n, ∀ a β, a + ∑ k, β k = n → P a β from fun a β => h _ a β rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro a β hn
    exact step a β fun a' β' hlt => ih _ (hn ▸ hlt) a' β' rfl

lemma ord_t_lt {a : ℕ} (β : Fin m → ℕ) (ha : 0 < a) :
    a - 1 + ∑ k, β k < a + ∑ k, β k := by omega

lemma ord_y_lt (a : ℕ) {β : Fin m → ℕ} {k : Fin m} (hk : 0 < β k) :
    a + ∑ j, Function.update β k (β k - 1) j < a + ∑ j, β j := by
  have := sum_update_pred hk
  omega

/-- Line derivative in `y_k` of a `MixK` function, as `HasDerivAt`, at a point of the line. -/
lemma MixK.hasDerivAt_y {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} (h : MixK a β G)
    {k : Fin m} (hk : 0 < β k) (t : ℝ) (y : Fin m → ℝ) (b : ℝ) :
    HasDerivAt (fun s => G (t, Function.update y k s)) (pdk k G (t, Function.update y k b)) b := by
  have h1 := (h.diffY hk t (Function.update y k b)).hasDerivAt
  simp only [Function.update_idem, Function.update_self] at h1
  simpa only [pdk, Function.update_idem, Function.update_self] using h1

lemma MixK.hasDerivAt_t {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} (h : MixK a β G)
    (ha : 0 < a) (t : ℝ) (y : Fin m → ℝ) :
    HasDerivAt (fun s => G (s, y)) (pdt G (t, y)) t :=
  (h.diffT ha t y).hasDerivAt

theorem MixK.const_aux : ∀ a β, ∀ c : ℝ, MixK a β (fun _ : ℝ × (Fin m → ℝ) => c) := by
  refine ord_induction fun a β ih c => ?_
  refine MixK.intro continuous_const (PG.const c).growth
    (fun _ t y => differentiableAt_const _) (fun ha => ?_) (fun k _ t y => differentiableAt_const _)
    (fun k hk => ?_)
  · have e : pdt (fun _ : ℝ × (Fin m → ℝ) => c) = fun _ => 0 := by
      funext p
      simp [pdt]
    rw [e]
    exact ih _ _ (ord_t_lt β ha) 0
  · have e : pdk k (fun _ : ℝ × (Fin m → ℝ) => c) = fun _ => 0 := by
      funext p
      simp [pdk]
    rw [e]
    exact ih _ _ (ord_y_lt a hk) 0

theorem MixK.const {a : ℕ} {β : Fin m → ℕ} (c : ℝ) : MixK a β (fun _ : ℝ × (Fin m → ℝ) => c) :=
  MixK.const_aux a β c

theorem MixK.add_aux : ∀ a (β : Fin m → ℕ), ∀ G H : ℝ × (Fin m → ℝ) → ℝ,
    MixK a β G → MixK a β H → MixK a β (fun p => G p + H p) := by
  refine ord_induction fun a β ih G H hG hH => ?_
  refine MixK.intro (hG.continuous.add hH.continuous) (hG.pg.add hH.pg).growth
    (fun ha t y => (hG.diffT ha t y).add (hH.diffT ha t y)) (fun ha => ?_)
    (fun k hk t y => (hG.diffY hk t y).add (hH.diffY hk t y)) (fun k hk => ?_)
  · have e : pdt (fun p => G p + H p) = fun p => pdt G p + pdt H p := by
      funext p
      simp only [pdt]
      exact deriv_add (hG.diffT ha p.1 p.2) (hH.diffT ha p.1 p.2)
    rw [e]
    exact ih _ _ (ord_t_lt β ha) _ _ (hG.mixT ha) (hH.mixT ha)
  · have e : pdk k (fun p => G p + H p) = fun p => pdk k G p + pdk k H p := by
      funext p
      simp only [pdk]
      exact deriv_add (hG.diffY hk p.1 p.2) (hH.diffY hk p.1 p.2)
    rw [e]
    exact ih _ _ (ord_y_lt a hk) _ _ (hG.mixY hk) (hH.mixY hk)

theorem MixK.add {a : ℕ} {β : Fin m → ℕ} {G H : ℝ × (Fin m → ℝ) → ℝ} (hG : MixK a β G)
    (hH : MixK a β H) : MixK a β (fun p => G p + H p) :=
  MixK.add_aux a β G H hG hH

theorem MixK.neg_aux : ∀ a (β : Fin m → ℕ), ∀ G : ℝ × (Fin m → ℝ) → ℝ,
    MixK a β G → MixK a β (fun p => -G p) := by
  refine ord_induction fun a β ih G hG => ?_
  refine MixK.intro hG.continuous.neg hG.pg.neg.growth
    (fun ha t y => (hG.diffT ha t y).neg) (fun ha => ?_)
    (fun k hk t y => (hG.diffY hk t y).neg) (fun k hk => ?_)
  · have e : pdt (fun p => -G p) = fun p => -pdt G p := by
      funext p
      simp only [pdt]
      exact deriv.neg
    rw [e]
    exact ih _ _ (ord_t_lt β ha) _ (hG.mixT ha)
  · have e : pdk k (fun p => -G p) = fun p => -pdk k G p := by
      funext p
      simp only [pdk]
      exact deriv.neg
    rw [e]
    exact ih _ _ (ord_y_lt a hk) _ (hG.mixY hk)

theorem MixK.neg {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} (hG : MixK a β G) :
    MixK a β (fun p => -G p) :=
  MixK.neg_aux a β G hG

theorem MixK.mul_aux : ∀ a (β : Fin m → ℕ), ∀ G H : ℝ × (Fin m → ℝ) → ℝ,
    MixK a β G → MixK a β H → MixK a β (fun p => G p * H p) := by
  refine ord_induction fun a β ih G H hG hH => ?_
  refine MixK.intro (hG.continuous.mul hH.continuous) (hG.pg.mul hH.pg).growth
    (fun ha t y => (hG.diffT ha t y).mul (hH.diffT ha t y)) (fun ha => ?_)
    (fun k hk t y => (hG.diffY hk t y).mul (hH.diffY hk t y)) (fun k hk => ?_)
  · have e : pdt (fun p => G p * H p) = fun p => pdt G p * H p + G p * pdt H p := by
      funext p
      simp only [pdt]
      exact deriv_mul (hG.diffT ha p.1 p.2) (hH.diffT ha p.1 p.2)
    rw [e]
    have hG' : MixK (a - 1) β G := hG.mono (by omega) le_rfl
    have hH' : MixK (a - 1) β H := hH.mono (by omega) le_rfl
    exact MixK.add (ih _ _ (ord_t_lt β ha) _ _ (hG.mixT ha) hH')
      (ih _ _ (ord_t_lt β ha) _ _ hG' (hH.mixT ha))
  · have e : pdk k (fun p => G p * H p) = fun p => pdk k G p * H p + G p * pdk k H p := by
      funext p
      simp only [pdk]
      have h := deriv_mul (hG.diffY hk p.1 p.2) (hH.diffY hk p.1 p.2)
      simp only [Function.update_eq_self] at h
      exact h
    rw [e]
    have hG' : MixK a (Function.update β k (β k - 1)) G :=
      hG.mono le_rfl (update_pred_le_self β k)
    have hH' : MixK a (Function.update β k (β k - 1)) H :=
      hH.mono le_rfl (update_pred_le_self β k)
    exact MixK.add (ih _ _ (ord_y_lt a hk) _ _ (hG.mixY hk) hH')
      (ih _ _ (ord_y_lt a hk) _ _ hG' (hH.mixY hk))

theorem MixK.mul {a : ℕ} {β : Fin m → ℕ} {G H : ℝ × (Fin m → ℝ) → ℝ} (hG : MixK a β G)
    (hH : MixK a β H) : MixK a β (fun p => G p * H p) :=
  MixK.mul_aux a β G H hG hH

/-- Inverse of a `MixK` function bounded below by `δ > 0`. -/
theorem MixK.inv_aux {δ : ℝ} (hδ : 0 < δ) : ∀ a (β : Fin m → ℕ), ∀ G : ℝ × (Fin m → ℝ) → ℝ,
    (∀ p, δ ≤ G p) → MixK a β G → MixK a β (fun p => (G p)⁻¹) := by
  refine ord_induction fun a β ih G hGδ hG => ?_
  have hne : ∀ p, G p ≠ 0 := fun p => (lt_of_lt_of_le hδ (hGδ p)).ne'
  have hpg : PG (fun p => (G p)⁻¹) := by
    refine ⟨δ⁻¹, 0, by positivity, fun t y => ?_⟩
    have hpos : 0 < G (t, y) := lt_of_lt_of_le hδ (hGδ (t, y))
    rw [abs_inv, abs_of_pos hpos, pow_zero, mul_one]
    exact inv_anti₀ hδ (hGδ (t, y))
  refine MixK.intro (hG.continuous.inv₀ hne) hpg.growth
    (fun ha t y => (hG.diffT ha t y).inv (hne _)) (fun ha => ?_)
    (fun k hk t y => (hG.diffY hk t y).inv (hne _)) (fun k hk => ?_)
  · have e : pdt (fun p => (G p)⁻¹) = fun p => -pdt G p * ((G p)⁻¹ * (G p)⁻¹) := by
      funext p
      simp only [pdt]
      rw [show (fun s => (G (s, p.2))⁻¹) = (fun s => G (s, p.2))⁻¹ from rfl,
        deriv_inv'' (hG.diffT ha p.1 p.2) (hne _)]
      field_simp
    rw [e]
    have hG' : MixK (a - 1) β G := hG.mono (by omega) le_rfl
    have hinv := ih _ _ (ord_t_lt β ha) G hGδ hG'
    exact (hG.mixT ha).neg.mul (hinv.mul hinv)
  · have e : pdk k (fun p => (G p)⁻¹) = fun p => -pdk k G p * ((G p)⁻¹ * (G p)⁻¹) := by
      funext p
      simp only [pdk]
      rw [show (fun s => (G (p.1, Function.update p.2 k s))⁻¹) =
          (fun s => G (p.1, Function.update p.2 k s))⁻¹ from rfl,
        deriv_inv'' (hG.diffY hk p.1 p.2) (by simpa using hne (p.1, p.2))]
      simp only [Function.update_eq_self]
      field_simp
    rw [e]
    have hG' : MixK a (Function.update β k (β k - 1)) G :=
      hG.mono le_rfl (update_pred_le_self β k)
    have hinv := ih _ _ (ord_y_lt a hk) G hGδ hG'
    exact (hG.mixY hk).neg.mul (hinv.mul hinv)

theorem MixK.inv {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ} {δ : ℝ} (hδ : 0 < δ)
    (hGδ : ∀ p, δ ≤ G p) (hG : MixK a β G) : MixK a β (fun p => (G p)⁻¹) :=
  MixK.inv_aux hδ a β G hGδ hG

/-- Functions of `t` alone with temperate growth. -/
theorem MixK.ofFst_aux : ∀ a (β : Fin m → ℕ), ∀ g : ℝ → ℝ, TG a g →
    MixK a β (fun p => g p.1) := by
  refine ord_induction fun a β ih g hg => ?_
  have hpg : PG (fun p : ℝ × (Fin m → ℝ) => g p.1) := by
    obtain ⟨-, C, N, hC, hb⟩ := hg
    refine ⟨C, N, hC, fun t y => ?_⟩
    have h0 := hb 0 (Nat.zero_le _) t
    rw [norm_iteratedFDeriv_zero, Real.norm_eq_abs, Real.norm_eq_abs] at h0
    calc |g t| ≤ C * (1 + |t|) ^ N := h0
      _ ≤ C * (1 + |t| + ‖y‖) ^ N := by
          have := norm_nonneg y
          have := abs_nonneg t
          exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) N) hC
  refine MixK.intro (hg.1.continuous.comp continuous_fst) hpg.growth
    (fun ha t y => (hg.1.differentiable (by simp; omega) t)) (fun ha => ?_)
    (fun k hk t y => (differentiableAt_const (g t) : DifferentiableAt ℝ (fun _ : ℝ => g t) (y k)))
    (fun k hk => ?_)
  · have e : pdt (fun p : ℝ × (Fin m → ℝ) => g p.1) = fun p => deriv g p.1 := rfl
    rw [e]
    have hg' : TG ((a - 1) + 1) g := by
      rw [show a - 1 + 1 = a by omega]
      exact hg
    exact ih _ _ (ord_t_lt β ha) _ hg'.derivTG
  · have e : pdk k (fun p : ℝ × (Fin m → ℝ) => g p.1) = fun _ => 0 := by
      funext p
      simp [pdk]
    rw [e]
    exact MixK.const 0

theorem MixK.ofFst {a : ℕ} {β : Fin m → ℕ} {g : ℝ → ℝ} (hg : TG a g) :
    MixK a β (fun p => g p.1) :=
  MixK.ofFst_aux a β g hg

theorem MixK.stdNormalPDF_fst {a : ℕ} {β : Fin m → ℕ} :
    MixK a β (fun p => stdNormalPDF p.1) :=
  MixK.ofFst (TG.of_hasTemperateGrowth hasTemperateGrowth_stdNormalPDF a)

end Cubature.GeneralD
