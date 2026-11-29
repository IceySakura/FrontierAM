import Theory.R1Setup

/-!
# R1: one-dimensional facts about `κ_m` and `ξ_m = κ_m⁻¹`  (interface; all `m ≥ 1`)
-/

namespace Cubature.R1

open Filter Topology
open scoped ContDiff

variable {m : ℕ}

/-! ### Elementary helpers -/

lemma κ_of_nonpos (m : ℕ) {t : ℝ} (ht : t ≤ 0) : κ m t = t := by
  simp [κ, max_eq_right ht]

lemma le_κ (m : ℕ) (t : ℝ) : t ≤ κ m t := by
  have : 0 ≤ (max t 0) ^ (m + 1) := pow_nonneg (le_max_right _ _) _
  simp only [κ]
  linarith

/-- `t ↦ (max t 0)^(e+2)` has derivative `(e+2) (max t 0)^(e+1)` everywhere. -/
lemma hasDerivAt_maxpow (e : ℕ) (t : ℝ) :
    HasDerivAt (fun s : ℝ => (max s 0) ^ (e + 2)) (((e : ℝ) + 2) * (max t 0) ^ (e + 1)) t := by
  rcases lt_trichotomy t 0 with h | h | h
  · have heq : (fun s : ℝ => (max s 0) ^ (e + 2)) =ᶠ[𝓝 t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds h] with s hs
      simp [max_eq_right (le_of_lt (Set.mem_Iio.mp hs))]
    have h0 : ((e : ℝ) + 2) * (max t 0) ^ (e + 1) = 0 := by simp [max_eq_right h.le]
    rw [h0]
    exact (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq heq
  · subst h
    have h0 : ((e : ℝ) + 2) * (max (0 : ℝ) 0) ^ (e + 1) = 0 := by simp
    rw [h0]
    have h1 : HasDerivWithinAt (fun s : ℝ => (max s 0) ^ (e + 2)) 0 (Set.Iic 0) 0 := by
      apply (hasDerivWithinAt_const (0 : ℝ) (Set.Iic (0 : ℝ)) (0 : ℝ)).congr
      · intro s hs
        simp [max_eq_right (show s ≤ 0 from hs)]
      · simp
    have h2 : HasDerivWithinAt (fun s : ℝ => (max s 0) ^ (e + 2)) 0 (Set.Ici 0) 0 := by
      have hp := (hasDerivAt_pow (e + 2) (0 : ℝ)).hasDerivWithinAt (s := Set.Ici (0 : ℝ))
      have hz : ((e + 2 : ℕ) : ℝ) * (0 : ℝ) ^ (e + 2 - 1) = 0 := by simp
      rw [hz] at hp
      apply hp.congr
      · intro s hs
        simp [max_eq_left (show 0 ≤ s from hs)]
      · simp
    have h3 := h1.union h2
    rw [Set.Iic_union_Ici, hasDerivWithinAt_univ] at h3
    exact h3
  · have heq : (fun s : ℝ => (max s 0) ^ (e + 2)) =ᶠ[𝓝 t] fun s => s ^ (e + 2) := by
      filter_upwards [Ioi_mem_nhds h] with s hs
      simp [max_eq_left (le_of_lt (Set.mem_Ioi.mp hs))]
    have hp := (hasDerivAt_pow (e + 2) t).congr_of_eventuallyEq heq
    rw [max_eq_left h.le]
    convert hp using 1
    push_cast
    ring_nf

/-- Shape of the iterated derivatives of `κ_m` up to order `m`: an affine function plus a nonzero
multiple of `(max t 0)^(m+1-a)`. -/
lemma iteratedDeriv_κ_formula (m : ℕ) : ∀ a, a ≤ m → ∃ α β c : ℝ, c ≠ 0 ∧
    iteratedDeriv a (κ m) = fun t => α * t + β + c * (max t 0) ^ (m + 1 - a) := by
  intro a
  induction a with
  | zero =>
    intro _
    refine ⟨1, 0, 1, one_ne_zero, ?_⟩
    rw [iteratedDeriv_zero]
    funext t
    simp [κ]
  | succ a ih =>
    intro ha
    obtain ⟨α, β, c, hc, hf⟩ := ih (Nat.le_of_succ_le ha)
    obtain ⟨e, he⟩ : ∃ e, m + 1 - a = e + 2 := ⟨m - a - 1, by omega⟩
    refine ⟨0, α, c * ((e : ℝ) + 2), mul_ne_zero hc (by positivity), ?_⟩
    rw [iteratedDeriv_succ, hf]
    funext t
    have hd : HasDerivAt (fun t => α * t + β + c * (max t 0) ^ (m + 1 - a))
        (α * 1 + c * (((e : ℝ) + 2) * (max t 0) ^ (e + 1))) t := by
      rw [he]
      exact (((hasDerivAt_id' t).const_mul α).add_const β).add
        ((hasDerivAt_maxpow e t).const_mul c)
    rw [hd.deriv]
    have h' : m + 1 - (a + 1) = e + 1 := by omega
    rw [h']
    ring

lemma iteratedDeriv_κ_differentiable' (m : ℕ) {a : ℕ} (ha : a < m) :
    Differentiable ℝ (iteratedDeriv a (κ m)) := by
  obtain ⟨α, β, c, -, h⟩ := iteratedDeriv_κ_formula m a ha.le
  obtain ⟨e, he⟩ : ∃ e, m + 1 - a = e + 2 := ⟨m - a - 1, by omega⟩
  rw [h, he]
  intro t
  exact ((((hasDerivAt_id' t).const_mul α).add_const β).add
    ((hasDerivAt_maxpow e t).const_mul c)).differentiableAt

lemma iteratedDeriv_κ_continuous' (m : ℕ) {a : ℕ} (ha : a ≤ m) :
    Continuous (iteratedDeriv a (κ m)) := by
  obtain ⟨α, β, c, -, h⟩ := iteratedDeriv_κ_formula m a ha
  rw [h]
  fun_prop

/-- If `f` is `C^(k+1)` at `x`, then its `k`-th iterated derivative is differentiable at `x`. -/
lemma differentiableAt_iteratedDeriv_of_contDiffAt {x : ℝ} :
    ∀ (k : ℕ) {f : ℝ → ℝ}, ContDiffAt ℝ (k + 1) f x → DifferentiableAt ℝ (iteratedDeriv k f) x := by
  intro k
  induction k with
  | zero =>
    intro f h
    rw [iteratedDeriv_zero]
    exact h.differentiableAt (by norm_num)
  | succ k ih =>
    intro f h
    rw [iteratedDeriv_succ']
    apply ih
    have h0 : ContDiffAt ℝ (((k : ℕ∞ω) + 1) + 1) f x := by
      have e : (((k + 1 : ℕ) : ℕ∞ω) + 1) = ((k : ℕ∞ω) + 1) + 1 := by push_cast; rfl
      rw [← e]
      exact h
    have h1 : ContDiffAt ℝ ((k : ℕ∞ω) + 1) (fderiv ℝ f) x := h0.fderiv_right_succ
    have h2 : deriv f = fun y => fderiv ℝ f y 1 := by
      funext y
      rfl
    rw [h2]
    exact h1.clm_apply contDiffAt_const

lemma not_differentiableAt_max_zero : ¬ DifferentiableAt ℝ (fun t : ℝ => max t 0) 0 := by
  intro h
  have h2 : DifferentiableAt ℝ (fun t : ℝ => 2 * max t 0 - t) 0 :=
    (h.const_mul 2).sub differentiableAt_fun_id
  apply not_differentiableAt_abs_zero
  convert h2 using 1
  funext t
  rcases le_total t 0 with ht | ht
  · rw [max_eq_right ht, abs_of_nonpos ht]
    ring
  · rw [max_eq_left ht, abs_of_nonneg ht]
    ring

/-! ### The interface -/

theorem κ_continuous (m : ℕ) : Continuous (κ m) := by
  unfold κ
  fun_prop

theorem κ_strictMono (m : ℕ) : StrictMono (κ m) := by
  have h1 : StrictMono (fun t : ℝ => t) := strictMono_id
  have h2 : Monotone (fun t : ℝ => (max t 0) ^ (m + 1)) := fun a b hab =>
    pow_le_pow_left₀ (le_max_right _ _) (max_le_max hab le_rfl) _
  exact h1.add_monotone h2

lemma κ_tendsto_atBot (m : ℕ) : Tendsto (κ m) atBot atBot := by
  have h : κ m =ᶠ[atBot] id := by
    filter_upwards [eventually_le_atBot (0 : ℝ)] with t ht
    exact κ_of_nonpos m ht
  exact tendsto_id.congr' h.symm

theorem κ_surjective (m : ℕ) : Function.Surjective (κ m) :=
  (κ_continuous m).surjective (tendsto_atTop_mono (le_κ m) tendsto_id) (κ_tendsto_atBot m)

theorem κ_ξ (m : ℕ) (s : ℝ) : κ m (ξ m s) = s :=
  Function.invFun_eq (κ_surjective m s)

theorem ξ_κ (m : ℕ) (t : ℝ) : ξ m (κ m t) = t :=
  Function.leftInverse_invFun (κ_strictMono m).injective t

theorem ξ_continuous (m : ℕ) : Continuous (ξ m) := by
  let e : ℝ ≃o ℝ := StrictMono.orderIsoOfSurjective (κ m) (κ_strictMono m) (κ_surjective m)
  have he : ∀ x, e x = κ m x := fun x => rfl
  have h : ξ m = e.symm := by
    funext s
    apply (κ_strictMono m).injective
    rw [κ_ξ, ← he, e.apply_symm_apply]
  rw [h]
  exact e.symm.continuous

/-- `t > ξ_m(s) ↔ κ_m(t) > s`. -/
theorem ξ_lt_iff (m : ℕ) (s t : ℝ) : ξ m s < t ↔ s < κ m t := by
  conv_rhs => rw [← κ_ξ m s]
  exact (κ_strictMono m).lt_iff_lt.symm

/-- `|ξ_m(s)| ≤ |s|` (because `|κ_m(t)| ≥ |t|`). -/
theorem abs_ξ_le (m : ℕ) (s : ℝ) : |ξ m s| ≤ |s| := by
  obtain ⟨t, rfl⟩ := κ_surjective m s
  rw [ξ_κ]
  rcases le_or_gt t 0 with h | h
  · rw [κ_of_nonpos m h]
  · have h1 : t ≤ κ m t := le_κ m t
    rw [abs_of_pos h, abs_of_pos (lt_of_lt_of_le h h1)]
    exact h1

theorem κ_tendsto_atTop (m : ℕ) : Tendsto (κ m) atTop atTop :=
  tendsto_atTop_mono (le_κ m) tendsto_id

theorem κ_hasDerivAt (m : ℕ) (hm : 1 ≤ m) (t : ℝ) : HasDerivAt (κ m) (1 + (m + 1) * (max t 0) ^ m) t := by
  obtain ⟨e, rfl⟩ : ∃ e, m = e + 1 := ⟨m - 1, by omega⟩
  have h := (hasDerivAt_id' t).add (hasDerivAt_maxpow e t)
  have hκ : κ (e + 1) = fun x => x + (max x 0) ^ (e + 2) := rfl
  rw [hκ]
  convert h using 1
  push_cast
  ring

theorem one_le_deriv_κ (m : ℕ) (hm : 1 ≤ m) (t : ℝ) : 1 ≤ deriv (κ m) t := by
  rw [(κ_hasDerivAt m hm t).deriv]
  have : 0 ≤ ((m : ℝ) + 1) * (max t 0) ^ m :=
    mul_nonneg (by positivity) (pow_nonneg (le_max_right _ _) _)
  linarith

theorem κ_contDiff (m : ℕ) : ContDiff ℝ m (κ m) := by
  rw [contDiff_nat_iff_iteratedDeriv]
  exact ⟨fun a ha => iteratedDeriv_κ_continuous' m ha,
    fun a ha => iteratedDeriv_κ_differentiable' m ha⟩

theorem κ_iteratedDeriv_continuous (m : ℕ) {a : ℕ} (ha : a ≤ m) : Continuous (iteratedDeriv a (κ m)) :=
  iteratedDeriv_κ_continuous' m ha

theorem κ_iteratedDeriv_differentiable (m : ℕ) (hm : 1 ≤ m) {a : ℕ} (ha : a < m) :
    Differentiable ℝ (iteratedDeriv a (κ m)) :=
  iteratedDeriv_κ_differentiable' m ha

theorem κ_iteratedDeriv_bound (m : ℕ) {a : ℕ} (ha : a ≤ m) :
    ∃ C : ℝ, ∀ t, |iteratedDeriv a (κ m) t| ≤ C * (1 + |t|) ^ (m + 1) := by
  obtain ⟨α, β, c, -, h⟩ := iteratedDeriv_κ_formula m a ha
  refine ⟨|α| + |β| + |c|, fun t => ?_⟩
  rw [h]
  set X : ℝ := (1 + |t|) ^ (m + 1) with hX
  have h1 : (1 : ℝ) ≤ 1 + |t| := by linarith [abs_nonneg t]
  have hA : |t| ≤ X := le_trans (by linarith) (le_self_pow₀ h1 (by omega))
  have hB : (1 : ℝ) ≤ X := one_le_pow₀ h1
  have hC : |(max t 0) ^ (m + 1 - a)| ≤ X := by
    rw [abs_pow]
    have hm0 : |max t 0| ≤ 1 + |t| := by
      rcases le_total t 0 with ht | ht
      · rw [max_eq_right ht, abs_zero]
        linarith [abs_nonneg t]
      · rw [max_eq_left ht]
        linarith
    calc |max t 0| ^ (m + 1 - a) ≤ (1 + |t|) ^ (m + 1 - a) :=
          pow_le_pow_left₀ (abs_nonneg _) hm0 _
      _ ≤ X := pow_le_pow_right₀ h1 (by omega)
  have e1 : |α| * |t| ≤ |α| * X := mul_le_mul_of_nonneg_left hA (abs_nonneg α)
  have e2 : |β| ≤ |β| * X := le_mul_of_one_le_right (abs_nonneg β) hB
  have e3 : |c| * |(max t 0) ^ (m + 1 - a)| ≤ |c| * X :=
    mul_le_mul_of_nonneg_left hC (abs_nonneg c)
  have t1 := abs_add_le (α * t + β) (c * (max t 0) ^ (m + 1 - a))
  have t2 := abs_add_le (α * t) β
  rw [abs_mul] at t2
  rw [abs_mul] at t1
  nlinarith

/-- `κ_m` is not `C^{m+1}` at `0` (its `m`-th derivative `(m+1)! t₊ (+1 if m = 1)` has a corner there). -/
theorem κ_not_contDiffAt (m : ℕ) (hm : 1 ≤ m) : ¬ ContDiffAt ℝ (m + 1) (κ m) 0 := by
  intro h
  have hd := differentiableAt_iteratedDeriv_of_contDiffAt m h
  obtain ⟨α, β, c, hc, hf⟩ := iteratedDeriv_κ_formula m m le_rfl
  rw [hf] at hd
  have h2 : DifferentiableAt ℝ
      (fun t => c⁻¹ * ((α * t + β + c * (max t 0) ^ (m + 1 - m)) - α * t - β)) 0 :=
    ((hd.sub (differentiableAt_fun_id.const_mul α)).sub_const β).const_mul c⁻¹
  apply not_differentiableAt_max_zero
  convert h2 using 1
  funext t
  rw [show m + 1 - m = 1 by omega, pow_one]
  field_simp
  ring

end Cubature.R1
