import Theory.Definitions
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff

namespace Cubature

open Set Filter
open scoped Topology ContDiff

theorem hasDerivAt_positivePower (m : ℕ) (hm : 2 ≤ m) (t : ℝ) :
    HasDerivAt (positivePower m) ((m : ℝ) * positivePower (m - 1) t) t := by
  have he : m - 1 ≠ 0 := by omega
  rcases lt_trichotomy t 0 with h | rfl | h
  · have hval : positivePower (m - 1) t = 0 := by
      simp [positivePower, max_eq_right h.le, he]
    rw [hval, mul_zero]
    apply (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds h] with s hs
    simp [positivePower, max_eq_right hs.le, show m ≠ 0 by omega]
  · have hp : HasDerivWithinAt (positivePower m) 0 (Ici 0) (0 : ℝ) := by
      have hh := (hasDerivAt_pow m (0 : ℝ)).hasDerivWithinAt (s := Ici (0 : ℝ))
      rw [zero_pow he, mul_zero] at hh
      exact hh.congr (fun s hs => by simp [positivePower, max_eq_left (mem_Ici.mp hs)])
        (by simp [positivePower])
    have hn : HasDerivWithinAt (positivePower m) 0 (Iic 0) (0 : ℝ) := by
      apply ((hasDerivAt_const (0 : ℝ) (0 : ℝ)).hasDerivWithinAt (s := Iic (0 : ℝ))).congr
      · intro s hs
        simp [positivePower, max_eq_right (mem_Iic.mp hs), show m ≠ 0 by omega]
      · simp [positivePower, show m ≠ 0 by omega]
    have hu := hn.union hp
    rw [Iic_union_Ici, hasDerivWithinAt_univ] at hu
    simpa [positivePower, he] using hu
  · rw [show positivePower (m - 1) t = t ^ (m - 1) by simp [positivePower, max_eq_left h.le]]
    apply (hasDerivAt_pow m t).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds h] with s hs
    simp [positivePower, max_eq_left hs.le]

theorem contDiff_positivePower_succ (n : ℕ) :
    ContDiff ℝ (n : ℕ∞ω) (positivePower (n + 1)) := by
  induction n with
  | zero =>
    apply contDiff_zero.2
    unfold positivePower
    fun_prop
  | succ n ih =>
    rw [Nat.cast_succ, contDiff_succ_iff_deriv]
    have hd (t : ℝ) := hasDerivAt_positivePower (n + 1 + 1) (by omega) t
    refine ⟨fun t => (hd t).differentiableAt, by simp, ?_⟩
    have hf : deriv (positivePower (n + 1 + 1)) =
        fun t => ((n + 1 + 1 : ℕ) : ℝ) * positivePower (n + 1) t := by
      funext t
      simpa using (hd t).deriv
    rw [hf]
    exact contDiff_const.mul ih

theorem contDiff_verticalProfile {m : ℕ} (hm : 2 ≤ m) :
    ContDiff ℝ ((m - 1 : ℕ) : ℕ∞ω) (verticalProfile m) := by
  unfold verticalProfile
  apply contDiff_id.add
  simpa only [show m - 1 + 1 = m by omega] using contDiff_positivePower_succ (m - 1)

theorem hasDerivAt_verticalProfile {m : ℕ} (hm : 2 ≤ m) (t : ℝ) :
    HasDerivAt (verticalProfile m) (1 + (m : ℝ) * positivePower (m - 1) t) t :=
  (hasDerivAt_id t).add (hasDerivAt_positivePower m hm t)

theorem one_le_verticalDerivative (m : ℕ) (t : ℝ) :
    1 ≤ 1 + (m : ℝ) * positivePower (m - 1) t := by
  unfold positivePower
  exact le_add_of_nonneg_right (by positivity)

theorem vertical_strictMono {m : ℕ} (hm : 2 ≤ m) : StrictMono (verticalProfile m) :=
  strictMono_of_deriv_pos fun t => by
    rw [(hasDerivAt_verticalProfile hm t).deriv]
    exact lt_of_lt_of_le zero_lt_one (one_le_verticalDerivative m t)

theorem vertical_surjective {m : ℕ} (hm : 2 ≤ m) : Function.Surjective (verticalProfile m) := by
  intro s
  let a := min s 0
  let b := max s 0
  have hab : a ≤ b := (min_le_right _ _).trans (le_max_right _ _)
  have ha : verticalProfile m a ≤ s := by
    have h : a ≤ 0 := min_le_right _ _
    simpa only [verticalProfile, positivePower, max_eq_right h, zero_pow (show m ≠ 0 by omega),
      add_zero] using (show a ≤ s from min_le_left _ _)
  have hb : s ≤ verticalProfile m b := by
    apply (le_max_left s (0 : ℝ)).trans
    change b ≤ b + positivePower m b
    unfold positivePower
    exact le_add_of_nonneg_right (by positivity)
  obtain ⟨t, _, ht⟩ := intermediate_value_Icc hab
    (contDiff_verticalProfile hm).continuous.continuousOn ⟨ha, hb⟩
  exact ⟨t, ht⟩

noncomputable def verticalHomeomorph {m : ℕ} (hm : 2 ≤ m) : ℝ ≃ₜ ℝ :=
  ((vertical_strictMono hm).orderIsoOfSurjective _ (vertical_surjective hm)).toHomeomorph

@[simp] theorem verticalHomeomorph_apply {m : ℕ} (hm : 2 ≤ m) (t : ℝ) :
    verticalHomeomorph hm t = verticalProfile m t := rfl

theorem inverse_contDiff {m : ℕ} (hm : 2 ≤ m) :
    ContDiff ℝ ((m - 1 : ℕ) : ℕ∞ω) ((verticalHomeomorph hm).symm : ℝ → ℝ) := by
  apply (verticalHomeomorph hm).contDiff_symm_deriv
    (f' := fun t => 1 + (m : ℝ) * positivePower (m - 1) t)
  · intro t
    exact (lt_of_lt_of_le zero_lt_one (one_le_verticalDerivative m t)).ne'
  · exact hasDerivAt_verticalProfile hm
  · exact contDiff_verticalProfile hm

theorem not_contDiff_positivePower {m : ℕ} (hm : 2 ≤ m) :
    ¬ ContDiff ℝ (m : ℕ∞ω) (positivePower m) := by
  intro h
  have hd := h.continuous_iteratedDeriv' m
  have hlo : ∀ t ∈ Iio (0 : ℝ), iteratedDeriv m (positivePower m) t = 0 := by
    intro t ht
    have hEq : positivePower m =ᶠ[𝓝 t] fun _ : ℝ => (0 : ℝ) := by
      filter_upwards [gt_mem_nhds (mem_Iio.mp ht)] with s hs
      simp [positivePower, max_eq_right hs.le, show m ≠ 0 by omega]
    rw [hEq.iteratedDeriv_eq]
    simp
  have hhi : ∀ t ∈ Ioi (0 : ℝ), iteratedDeriv m (positivePower m) t = (m.factorial : ℝ) := by
    intro t ht
    have hEq : positivePower m =ᶠ[𝓝 t] fun s => s ^ m := by
      filter_upwards [lt_mem_nhds (mem_Ioi.mp ht)] with s hs
      simp [positivePower, max_eq_left hs.le]
    rw [hEq.iteratedDeriv_eq, iteratedDeriv_pow, Nat.descFactorial_self, Nat.sub_self, pow_zero,
      mul_one]
  have hleft := (hd.continuousAt (x := (0 : ℝ))).continuousWithinAt (s := Iio (0 : ℝ))
  have hright := (hd.continuousAt (x := (0 : ℝ))).continuousWithinAt (s := Ioi (0 : ℝ))
  have hleft' : Tendsto (iteratedDeriv m (positivePower m)) (𝓝[Iio (0 : ℝ)] 0)
      (𝓝 (0 : ℝ)) :=
    tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall (fun t ht => (hlo t ht).symm))
  have hright' : Tendsto (iteratedDeriv m (positivePower m)) (𝓝[Ioi (0 : ℝ)] 0)
      (𝓝 (m.factorial : ℝ)) :=
    tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall (fun t ht => (hhi t ht).symm))
  have hz : (m.factorial : ℝ) = 0 :=
    (tendsto_nhds_unique hright' hright).trans (tendsto_nhds_unique hleft hleft')
  exact (show (0 : ℝ) < m.factorial by exact_mod_cast Nat.factorial_pos m).ne' hz

theorem not_contDiff_verticalProfile {m : ℕ} (hm : 2 ≤ m) :
    ¬ ContDiff ℝ (m : ℕ∞ω) (verticalProfile m) := by
  intro h
  apply not_contDiff_positivePower hm
  convert h.sub contDiff_id using 1
  funext t
  simp only [verticalProfile, id_eq]
  ring

theorem iteratedDeriv_positivePower {m j : ℕ} (hj : j < m) :
    iteratedDeriv j (positivePower m) =
      fun t => (m.descFactorial j : ℝ) * positivePower (m - j) t := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [iteratedDeriv_succ, ih (by omega)]
    funext t
    have hd := (hasDerivAt_positivePower (m - j) (by omega) t).const_mul
      (m.descFactorial j : ℝ)
    rw [hd.deriv, Nat.descFactorial_succ, Nat.cast_mul,
      show m - j - 1 = m - (j + 1) by omega]
    ring

theorem vertical_polynomial_bound {m : ℕ} (hm : 2 ≤ m) (j : ℕ) (hj : j < m) :
    ∃ B : ℝ, 0 < B ∧ ∀ t, |iteratedDeriv j (verticalProfile m) t| ≤ B * (1 + |t|) ^ m := by
  let A : ℝ := ((1 : ℕ).descFactorial j : ℝ)
  let B : ℝ := (m.descFactorial j : ℝ)
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hB : 0 ≤ B := by dsimp [B]; positivity
  refine ⟨A + B + 1, by linarith, fun t => ?_⟩
  have hpos : ContDiff ℝ (j : ℕ∞ω) (positivePower m) := by
    have h := contDiff_positivePower_succ (m - 1)
    rw [show m - 1 + 1 = m by omega] at h
    exact h.of_le (by exact_mod_cast (show j ≤ m - 1 by omega))
  have hlin : ContDiff ℝ (j : ℕ∞ω) (fun t : ℝ => t ^ 1) := by
    fun_prop
  rw [show verticalProfile m = fun t => t ^ 1 + positivePower m t by
      funext t; simp [verticalProfile],
    iteratedDeriv_fun_add hlin.contDiffAt hpos.contDiffAt,
    iteratedDeriv_pow, iteratedDeriv_positivePower hj]
  change |A * t ^ (1 - j) + B * positivePower (m - j) t| ≤ _
  have hpow (x : ℝ) (hx : |x| ≤ 1 + |t|) (k : ℕ) (hk : k ≤ m) :
      |x ^ k| ≤ (1 + |t|) ^ m := by
    rw [abs_pow]
    exact (pow_le_pow_left₀ (abs_nonneg _) hx _).trans
      (pow_le_pow_right₀ (by linarith [abs_nonneg t]) hk)
  have h₁ := hpow t (by linarith) (1 - j) (by omega)
  have h₂ : |positivePower (m - j) t| ≤ (1 + |t|) ^ m := by
    unfold positivePower
    apply hpow _ _ _ (by omega)
    rw [abs_of_nonneg (le_max_right t 0)]
    exact max_le (le_abs_self t |>.trans (by linarith)) (by positivity)
  calc
    _ ≤ |A * t ^ (1 - j)| + |B * positivePower (m - j) t| := abs_add_le _ _
    _ ≤ A * (1 + |t|) ^ m + B * (1 + |t|) ^ m := by
      simp only [abs_mul, abs_of_nonneg hA, abs_of_nonneg hB]
      exact add_le_add (mul_le_mul_of_nonneg_left h₁ hA) (mul_le_mul_of_nonneg_left h₂ hB)
    _ ≤ (A + B + 1) * (1 + |t|) ^ m := by
      rw [add_mul, add_mul, one_mul]
      exact le_add_of_nonneg_right (by positivity)

end Cubature
