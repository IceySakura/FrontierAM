import Theory.Profiles
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

namespace Cubature

open Set Filter MeasureTheory ProbabilityTheory
open scoped Topology ContDiff BigOperators

noncomputable def gaussianTail (s : ℝ) : ℝ :=
  ∫ t in Ioi s, gaussianPDFReal 0 1 t

theorem gaussianTail_hasDerivAt (s : ℝ) :
    HasDerivAt gaussianTail (-gaussianPDFReal 0 1 s) s := by
  let ρ := gaussianPDFReal 0 1
  have hρ : Continuous ρ := by
    unfold ρ gaussianPDFReal
    fun_prop
  have hi : Integrable ρ volume := integrable_gaussianPDFReal _ _
  have ht (x : ℝ) : gaussianTail x = gaussianTail 0 - ∫ t in (0 : ℝ)..x, ρ t := by
    unfold gaussianTail
    change (∫ t in Ioi x, ρ t) = (∫ t in Ioi 0, ρ t) - _
    linarith only [intervalIntegral.integral_interval_add_Ioi
      (a := (0 : ℝ)) (b := x) hi.integrableOn hi.integrableOn]
  rw [show gaussianTail = fun x => gaussianTail 0 - ∫ t in (0 : ℝ)..x, ρ t from funext ht]
  exact (intervalIntegral.integral_hasDerivAt_right hi.intervalIntegrable
    hρ.aestronglyMeasurable.stronglyMeasurableAtFilter hρ.continuousAt).const_sub _

theorem contDiff_gaussianTail : ContDiff ℝ ∞ gaussianTail := by
  rw [contDiff_infty_iff_deriv]
  refine ⟨fun x => (gaussianTail_hasDerivAt x).differentiableAt, ?_⟩
  rw [show deriv gaussianTail = fun x => -gaussianPDFReal 0 1 x from
    funext fun x => (gaussianTail_hasDerivAt x).deriv]
  unfold gaussianPDFReal
  fun_prop

theorem preintegrated_eq_ridge {d m : ℕ} (hm : 2 ≤ m) (y : Fin d → ℝ) :
    preintegratedJump m y = gaussianTail ((verticalHomeomorph hm).symm (∑ i, y i)) := by
  let b := (verticalHomeomorph hm).symm (∑ i, y i)
  have hb : verticalProfile m b = ∑ i, y i := (verticalHomeomorph hm).apply_symm_apply _
  have hp (x : ℝ) : 0 < jumpSurface m x y ↔ b < x := by
    unfold jumpSurface
    rw [sub_pos, ← hb]
    exact (vertical_strictMono hm).lt_iff_lt
  unfold preintegratedJump
  change (∫ t, (if 0 < jumpSurface m t y then (1 : ℝ) else 0) ∂gaussianReal 0 1) = gaussianTail b
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
  have he : (fun t => gaussianPDFReal 0 1 t • if 0 < jumpSurface m t y then (1 : ℝ) else 0) =
      (Ioi b).indicator (gaussianPDFReal 0 1) := by
    funext t
    simp [hp, Set.indicator, mem_Ioi, smul_eq_mul, mul_ite]
  rw [he, integral_indicator measurableSet_Ioi]
  rfl

noncomputable def ridgeTail {m : ℕ} (hm : 2 ≤ m) (s : ℝ) : ℝ :=
  gaussianTail ((verticalHomeomorph hm).symm s)

theorem contDiff_ridgeTail {m : ℕ} (hm : 2 ≤ m) :
    ContDiff ℝ ((m - 1 : ℕ) : ℕ∞ω) (ridgeTail hm) :=
  (contDiff_gaussianTail.of_le (by simp)).comp (inverse_contDiff hm)

theorem hasDerivAt_ridgeTail {m : ℕ} (hm : 2 ≤ m) (s : ℝ) :
    HasDerivAt (ridgeTail hm)
      (-gaussianPDFReal 0 1 ((verticalHomeomorph hm).symm s) *
        (1 + (m : ℝ) * positivePower (m - 1) ((verticalHomeomorph hm).symm s))⁻¹) s := by
  let e := verticalHomeomorph hm
  have h₀ : 1 + (m : ℝ) * positivePower (m - 1) (e.symm s) ≠ 0 :=
    (lt_of_lt_of_le zero_lt_one (one_le_verticalDerivative m (e.symm s))).ne'
  have hi := e.toOpenPartialHomeomorph.hasDerivAt_symm (by simp : s ∈ e.toOpenPartialHomeomorph.target)
    h₀ (hasDerivAt_verticalProfile hm (e.symm s))
  exact (gaussianTail_hasDerivAt (e.symm s)).comp s hi

private theorem contDiff_of_smooth_postcomposition {g v T : ℝ → ℝ} {m : ℕ}
    (hm : m ≠ 0) (hg : ContDiff ℝ (m : ℕ∞ω) g)
    (hder : ∀ s, deriv g s ≠ 0) (hv : Continuous v) (hT : ContDiff ℝ (m : ℕ∞ω) T)
    (heq : ∀ t, g (v t) = T t) : ContDiff ℝ (m : ℕ∞ω) v := by
  apply contDiff_iff_contDiffAt.mpr
  intro t
  have hg₀ := hg.contDiffAt (x := v t)
  have hd : HasDerivAt g (deriv g (v t)) (v t) :=
    ((hg.differentiable (by exact_mod_cast hm)).differentiableAt).hasDerivAt
  have hd' := hd.hasFDerivAt_equiv (hder (v t))
  have hn : (m : ℕ∞ω) ≠ 0 := by exact_mod_cast hm
  let e := hg₀.toOpenPartialHomeomorph g hd' hn
  have hs : v t ∈ e.source := hg₀.mem_toOpenPartialHomeomorph_source hd' hn
  have hi : ContDiffAt ℝ (m : ℕ∞ω) e.symm (g (v t)) :=
    hg₀.to_localInverse hd' hn
  have hcomp : ContDiffAt ℝ (m : ℕ∞ω) (e.symm ∘ T) t :=
    (heq t ▸ hi).comp t hT.contDiffAt
  apply hcomp.congr_of_eventuallyEq
  filter_upwards [hv.continuousAt (e.open_source.mem_nhds hs)] with u hu
  change v u = e.symm (T u)
  rw [← heq u]
  exact (e.left_inv hu).symm

theorem not_contDiff_ridgeTail {m : ℕ} (hm : 2 ≤ m) :
    ¬ ContDiff ℝ (m : ℕ∞ω) (ridgeTail hm) := by
  intro h
  apply not_contDiff_verticalProfile hm
  refine contDiff_of_smooth_postcomposition (by omega) h ?_
    (contDiff_verticalProfile hm).continuous (contDiff_gaussianTail.of_le (by simp))
    ?_
  · intro x
    rw [(hasDerivAt_ridgeTail hm x).deriv]
    apply mul_ne_zero
    · exact neg_ne_zero.mpr (gaussianPDFReal_pos _ _ _ (by norm_num)).ne'
    · exact inv_ne_zero (lt_of_lt_of_le zero_lt_one (one_le_verticalDerivative _ _)).ne'
  · intro t
    unfold ridgeTail
    rw [← verticalHomeomorph_apply hm, Homeomorph.symm_apply_apply]

theorem partials_sum_ridge {d : ℕ} (is : List (Fin d)) (g : ℝ → ℝ) :
    partials is (fun y => g (∑ j, y j)) = fun y => iteratedDeriv is.length g (∑ j, y j) := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    funext y
    simp only [partials, ih, Pi.add_apply, Finset.sum_add_distrib, Finset.sum_pi_single',
      Finset.mem_univ, ite_true, List.length_cons, iteratedDeriv_succ]
    conv_lhs =>
      enter [1, t]
      rw [add_comm]
    rw [deriv_comp_add_const, zero_add]

theorem no_continuous_top_partial {d m : ℕ} (hm : 2 ≤ m)
    (i : Fin d) (is : List (Fin d)) (hl : is.length + 1 = m) :
    ¬ HasContinuousLastPartial i is (preintegratedJump m) := by
  rintro ⟨G, hG, hpartial⟩
  have he : preintegratedJump m = fun y : Fin d → ℝ => ridgeTail hm (∑ j, y j) :=
    funext (preintegrated_eq_ridge hm)
  rw [he, partials_sum_ridge] at hpartial
  have hd (s : ℝ) :
      HasDerivAt (iteratedDeriv is.length (ridgeTail hm)) (G (Pi.single i s)) s := by
    have hh := hpartial (Pi.single i s)
    simp only [Pi.add_apply, Finset.sum_add_distrib, Finset.sum_pi_single', Finset.mem_univ,
      ite_true] at hh
    have hlin : HasDerivAt (fun t : ℝ => t - s) 1 s := (hasDerivAt_id s).sub_const s
    have hh' := hh.comp_of_eq s hlin (by simp)
    have hab (t : ℝ) : s + (t - s) = t := by ring
    simpa only [id_eq, sub_self, Function.comp_def, hab, mul_one] using hh'
  have hC : ContDiff ℝ 1 (iteratedDeriv is.length (ridgeTail hm)) := by
    rw [contDiff_one_iff_deriv]
    refine ⟨fun s => (hd s).differentiableAt, ?_⟩
    rw [show deriv (iteratedDeriv is.length (ridgeTail hm)) = fun s => G (Pi.single i s)
      from funext fun s => (hd s).deriv]
    apply hG.comp
    apply continuous_pi
    intro j
    by_cases hij : j = i
    · subst j
      change Continuous (fun s : ℝ => (Pi.single i s : Fin d → ℝ) i)
      simp only [Pi.single_eq_same]
      exact continuous_id
    · simpa [Pi.single_eq_of_ne hij] using (continuous_const : Continuous (fun _ : ℝ => (0 : ℝ)))
  apply not_contDiff_ridgeTail hm
  have hn : ContDiff ℝ (is.length : ℕ∞ω) (ridgeTail hm) := by
    simpa only [show m - 1 = is.length by omega] using contDiff_ridgeTail hm
  have ht := contDiff_nat_succ_iff_contDiff_one_iteratedDeriv.mpr ⟨hn, hC⟩
  simpa only [hl] using ht

end Cubature
