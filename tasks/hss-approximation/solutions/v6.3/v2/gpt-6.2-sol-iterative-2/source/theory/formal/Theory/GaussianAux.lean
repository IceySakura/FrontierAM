import Theory.Model

open scoped BigOperators ENNReal NNReal RealInnerProductSpace
open MeasureTheory ProbabilityTheory WithLp Set

namespace HSSApprox

set_option backward.isDefEq.respectTransparency false

instance probRows (s : ℕ) : IsProbabilityMeasure (gaussianRows s) := by
  unfold gaussianRows
  infer_instance

@[fun_prop] theorem measurable_dd {s : ℕ} {α : Type*} [MeasurableSpace α]
    {x y : α → Row s} (hx : Measurable x) (hy : Measurable y) :
    Measurable (fun a => dd (x a) (y a)) := by
  unfold dd
  fun_prop

theorem dd_square_nonneg {s} (v : Row s) : 0 ≤ dd v v :=
  Finset.sum_nonneg fun j _ => mul_self_nonneg (v j)

theorem gaussian_dot_law {s : ℕ} (p : Row s) :
    (gaussianRows s).map (fun x => dd x p) = gaussianReal 0 (dd p p).toNNReal := by
  let pE : EuclideanSpace ℝ (Fin s) := toLp 2 p
  let F : StrongDual ℝ (EuclideanSpace ℝ (Fin s)) := innerSL ℝ pE
  have hcomp : (fun x : Row s => dd x p) = F ∘ toLp 2 := by
    funext x
    simp [F, pE, innerSL_apply_apply, PiLp.inner_apply, dd, mul_comm]
  rw [hcomp, ← Measure.map_map F.continuous.measurable (by fun_prop), gaussianRows,
    map_pi_eq_stdGaussian, IsGaussian.map_eq_gaussianReal, integral_strongDual_stdGaussian,
    variance_dual_stdGaussian]
  congr 2
  rw [innerSL_apply_norm, EuclideanSpace.real_norm_sq_eq]
  simp [pE, dd, pow_two]

theorem gaussian_affine_dot_law {s : ℕ} (p : Row s) (a b : ℝ) :
    (gaussianRows s).map (fun x => a + b * dd x p) =
      gaussianReal a ((b ^ 2 * dd p p).toNNReal) := by
  have hcomp : (fun x : Row s => a + b * dd x p) =
      (fun x : ℝ => a + x) ∘ (fun x : ℝ => b * x) ∘ (fun x => dd x p) := rfl
  rw [hcomp, ← Measure.map_map (by fun_prop) (by fun_prop), ← Measure.map_map (by fun_prop)
    (by fun_prop), gaussian_dot_law, gaussianReal_map_const_mul, gaussianReal_map_const_add]
  simp [Real.toNNReal_mul (sq_nonneg b)]
  congr 1
  congr 1
  exact (Real.toNNReal_of_nonneg (sq_nonneg b)).symm

private theorem pdf_lower {x : ℝ} (hx : |x| ≤ 2) :
    (1 / 32 : ℝ) ≤ gaussianPDFReal 0 1 x := by
  have hx2 : x ^ 2 ≤ 4 := by
    have := sq_le_sq.mpr (show |x| ≤ |(2 : ℝ)| by simpa)
    norm_num at this
    exact this
  have hs : Real.sqrt (2 * Real.pi) ≤ 3 := by
    apply Real.sqrt_le_iff.mpr
    constructor
    · norm_num
    · linarith [Real.pi_lt_four]
  have hp : (0 : ℝ) < Real.sqrt (2 * Real.pi) := by positivity
  have hi : (1 / 3 : ℝ) ≤ (Real.sqrt (2 * Real.pi))⁻¹ := by
    rw [inv_eq_one_div, le_div_iff₀ hp]
    linarith
  have hupper : Real.exp 2 ≤ 9 := by
    rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
    nlinarith [Real.exp_one_lt_three, Real.exp_pos 1]
  have he : (1 / 9 : ℝ) ≤ Real.exp (-2) := by
    rw [Real.exp_neg, inv_eq_one_div, le_div_iff₀ (Real.exp_pos _)]
    linarith
  have he' : Real.exp (-2) ≤ Real.exp (-x ^ 2 / 2) := by
    apply Real.exp_le_exp.mpr
    linarith
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  calc
    (1 / 32 : ℝ) ≤ (1 / 3) * (1 / 9) := by norm_num
    _ ≤ _ := mul_le_mul hi (he.trans he') (by norm_num) (by positivity)

private theorem pdf_upper (a : ℝ) (v : ℝ≥0) (hv : (1 / 2 : ℝ) ≤ v) (x : ℝ) :
    gaussianPDFReal a v x ≤ 1 := by
  have hvp : (0 : ℝ) < v := by linarith
  have hbase : (1 : ℝ) ≤ Real.sqrt (2 * Real.pi * v) := by
    apply Real.le_sqrt_of_sq_le
    have h := mul_le_mul_of_nonneg_left hv (by positivity : 0 ≤ 2 * Real.pi)
    nlinarith [Real.pi_gt_three]
  have hexp : Real.exp (-(x - a) ^ 2 / (2 * v)) ≤ 1 :=
    Real.exp_le_one_iff.mpr
      (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) (by positivity))
  rw [gaussianPDFReal]
  calc
    _ ≤ (Real.sqrt (2 * Real.pi * v))⁻¹ * 1 :=
      mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 1 := by rw [mul_one, inv_le_one₀ (by linarith : 0 < Real.sqrt (2 * Real.pi * v))]; exact hbase

theorem gaussian_interval_lower (a b : ℝ) (ha : -2 ≤ a) (hb : b ≤ 2) (hab : a ≤ b) :
    ENNReal.ofReal ((b-a) / 32) ≤ gaussianReal 0 1 (Icc a b) := by
  rw [gaussianReal_apply _ (by norm_num : (1 : ℝ≥0) ≠ 0)]
  calc
    _ = ∫⁻ x in Icc a b, ENNReal.ofReal (1 / 32 : ℝ) := by
      rw [setLIntegral_const, Real.volume_Icc, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 32)]
      congr 1
      ring
    _ ≤ _ := by
      apply setLIntegral_mono' measurableSet_Icc
      intro x hx
      exact ENNReal.ofReal_le_ofReal (pdf_lower (abs_le.mpr ⟨ha.trans hx.1, hx.2.trans hb⟩))

theorem gaussian_interval_upper (a : ℝ) (v : ℝ≥0) (hv : (1 / 2 : ℝ) ≤ v)
    (b c : ℝ) :
    gaussianReal a v (Ioo b c) ≤ ENNReal.ofReal (c-b) := by
  have hv' : v ≠ 0 := by
    intro h
    norm_num [h] at hv
  rw [gaussianReal_apply _ hv']
  calc
    _ ≤ ∫⁻ x in Ioo b c, (1 : ℝ≥0∞) := by
      apply lintegral_mono
      intro x
      exact (ENNReal.ofReal_le_ofReal (pdf_upper a v hv x)).trans_eq ENNReal.ofReal_one
    _ = _ := by rw [setLIntegral_const, one_mul, Real.volume_Ioo]

theorem gaussian_small_affine {s : ℕ} (p : Row s) (hp : dd p p = 1) (a b r : ℝ)
    (hb : 1 / 2 ≤ b^2) (hr : 0 ≤ r) :
    gaussianRows s {x | |a + b * dd x p| < r} ≤ ENNReal.ofReal (2*r) := by
  have hb' : (0 : ℝ) ≤ b^2 := sq_nonneg _
  have hm : Measurable (fun x => a + b * dd x p) := by fun_prop
  have hmap := gaussian_affine_dot_law p a b
  rw [hp, mul_one] at hmap
  have hd := gaussian_interval_upper a (b^2).toNNReal
    (by simpa [Real.coe_toNNReal _ hb'] using hb) (-r) r
  rw [← hmap, Measure.map_apply hm measurableSet_Ioo] at hd
  have he : (fun x => a + b * dd x p) ⁻¹' Ioo (-r) r =
      {x | |a + b * dd x p| < r} := by
    ext x
    exact abs_lt.symm
  simpa only [he, sub_neg_eq_add, two_mul] using hd

theorem gaussian_unit_tail {s : ℕ} (p : Row s) (hp : dd p p = 1) (r : ℝ) (hr : 0 < r) :
    gaussianRows s {x | r < |dd x p|} ≤ ENNReal.ofReal (1 / r^2) := by
  let ν := gaussianReal (0 : ℝ) (1 : ℝ≥0)
  have h := meas_ge_le_variance_div_sq (μ := ν) (X := id) IsGaussian.memLp_two_id hr
  have hmean : ν[id] = 0 := integral_id_gaussianReal
  rw [hmean, variance_id_gaussianReal] at h
  have hm : Measurable (fun x => dd x p) := by fun_prop
  have hl := gaussian_dot_law p
  rw [hp, Real.toNNReal_one] at hl
  change gaussianReal 0 1 {x | r ≤ |x - 0|} ≤ _ at h
  rw [← hl, Measure.map_apply hm (measurableSet_le measurable_const (by fun_prop))] at h
  refine le_trans (measure_mono ?_) (by simpa using h)
  intro x hx
  simp only [mem_setOf_eq, mem_preimage, sub_zero] at *
  exact hx.le

theorem gaussian_dot_interval_lower {s : ℕ} (p : Row s) (hp : dd p p = 1)
    (a b : ℝ) (ha : -2 ≤ a) (hb : b ≤ 2) (hab : a ≤ b) :
    ENNReal.ofReal ((b-a) / 32) ≤ gaussianRows s {x | a ≤ dd x p ∧ dd x p ≤ b} := by
  have hf : Measurable (fun x => dd x p) := by fun_prop
  have hl := gaussian_dot_law p
  rw [hp, Real.toNNReal_one] at hl
  have h := gaussian_interval_lower a b ha hb hab
  rw [← hl, Measure.map_apply hf measurableSet_Icc] at h
  exact h

@[simp] theorem pair_zero (a b : ℝ) : pair a b 0 = a := rfl
@[simp] theorem pair_one (a b : ℝ) : pair a b 1 = b := rfl

def rotateTwo (c d : ℝ) (x : Row 2) : Row 2 :=
  pair (c*x 0 - d*x 1) (d*x 0 + c*x 1)

noncomputable def isoTwo (c d : ℝ) (hu : c^2 + d^2 = 1) :
    EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2) where
  toFun x := toLp 2 (rotateTwo c d (ofLp x))
  invFun x := toLp 2 (rotateTwo c (-d) (ofLp x))
  left_inv x := by
    apply PiLp.ext
    intro i
    change rotateTwo c (-d) (rotateTwo c d (ofLp x)) i = x i
    fin_cases i <;> simp [rotateTwo]
    · linear_combination (x 0) * hu
    · linear_combination (x 1) * hu
  right_inv x := by
    apply PiLp.ext
    intro i
    change rotateTwo c d (rotateTwo c (-d) (ofLp x)) i = x i
    fin_cases i <;> simp [rotateTwo]
    · linear_combination (x 0) * hu
    · linear_combination (x 1) * hu
  map_add' x y := by
    apply PiLp.ext
    intro i
    fin_cases i <;> simp [rotateTwo] <;> ring
  map_smul' a x := by
    apply PiLp.ext
    intro i
    fin_cases i <;> simp [rotateTwo] <;> ring
  norm_map' x := by
    have hh :
        ‖toLp 2 (rotateTwo c d (ofLp x))‖ ^ 2 = ‖x‖ ^ 2 := by
      simp only [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, ofLp_toLp,
        rotateTwo, pair_zero, pair_one]
      linear_combination ((x 0)^2 + (x 1)^2) * hu
    exact le_antisymm (le_of_sq_le_sq hh.le (norm_nonneg _))
      (le_of_sq_le_sq hh.ge (norm_nonneg _))

theorem rotateTwo_preserves (c d : ℝ) (hu : c^2 + d^2 = 1) :
    MeasurePreserving (rotateTwo c d) (gaussianRows 2) (gaussianRows 2) := by
  have hmeas : Measurable (rotateTwo c d) := by
    apply measurable_pi_iff.mpr
    intro i
    fin_cases i <;> simp [rotateTwo] <;> fun_prop
  refine ⟨hmeas, ?_⟩
  apply (MeasurableEquiv.toLp 2 (Row 2)).map_measurableEquiv_injective
  rw [MeasurableEquiv.coe_toLp, Measure.map_map (by fun_prop) hmeas]
  have hcomp : toLp 2 ∘ rotateTwo c d = isoTwo c d hu ∘ toLp 2 := rfl
  rw [hcomp, ← Measure.map_map (isoTwo c d hu).continuous.measurable (by fun_prop),
    gaussianRows, map_pi_eq_stdGaussian, stdGaussian_map]

def rotatePair {s : ℕ} (c d : ℝ) (x : Row s × Row s) : Row s × Row s :=
  (fun j => c*x.1 j - d*x.2 j, fun j => d*x.1 j + c*x.2 j)

theorem rotatePair_preserves {s : ℕ} (c d : ℝ) (hu : c^2 + d^2 = 1) :
    MeasurePreserving (rotatePair (s := s) c d)
      ((gaussianRows s).prod (gaussianRows s)) ((gaussianRows s).prod (gaussianRows s)) := by
  let ν := gaussianReal (0 : ℝ) (1 : ℝ≥0)
  let e := MeasurableEquiv.finTwoArrow (α := ℝ)
  let F := MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin s)
  have he := measurePreserving_finTwoArrow ν
  have hr : MeasurePreserving (e ∘ rotateTwo c d ∘ e.symm) (ν.prod ν) (ν.prod ν) :=
    he.comp ((rotateTwo_preserves c d hu).comp he.symm)
  have hp := measurePreserving_pi (fun _ : Fin s => ν.prod ν)
    (fun _ : Fin s => ν.prod ν) (fun _ : Fin s => hr)
  have hF := measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin s)
    (fun _ => ν) (fun _ => ν)
  have hh := hF.comp (hp.comp hF.symm)
  have heq :
      (⇑F ∘ (fun a i => (⇑e ∘ rotateTwo c d ∘ ⇑e.symm) (a i)) ∘ ⇑F.symm) =
        rotatePair (s := s) c d := rfl
  rw [heq] at hh
  exact hh

noncomputable def gaussianProbe (s : ℕ) : Measure (Probe s) :=
  Measure.pi (fun _ : Fin 2 => gaussianRows s)

instance probProbe (s : ℕ) : IsProbabilityMeasure (gaussianProbe s) := by
  constructor
  change Measure.pi (fun _ : Fin 2 => gaussianRows s) Set.univ = 1
  rw [Measure.pi_univ]
  simp

@[fun_prop] theorem measurable_rows {s : ℕ} {α : Type*} [MeasurableSpace α]
    {a b : α → Row s} (ha : Measurable a) (hb : Measurable b) :
    Measurable (fun x => rows (a x) (b x)) := by
  apply measurable_pi_iff.mpr
  intro i
  fin_cases i <;> assumption

@[fun_prop] theorem measurable_rowMul {s : ℕ} {α : Type*} [MeasurableSpace α]
    {u : α → Row 2} {X : α → Probe s} (hu : Measurable u) (hX : Measurable X) :
    Measurable (fun x => rowMul (u x) (X x)) := by
  change Measurable (fun x j => u x 0 * X x 0 j + u x 1 * X x 1 j)
  fun_prop

theorem rows_measurePreserving (s : ℕ) :
    MeasurePreserving (fun x : Row s × Row s => rows x.1 x.2)
      ((gaussianRows s).prod (gaussianRows s)) (gaussianProbe s) := by
  have h := (measurePreserving_finTwoArrow (gaussianRows s)).symm
  have heq : (⇑(MeasurableEquiv.finTwoArrow (α := Row s)).symm) =
      (fun x : Row s × Row s => rows x.1 x.2) := by
    funext x i
    fin_cases i <;> rfl
  rw [heq] at h
  exact h

theorem integral_indicator_bound {α : Type*} [MeasurableSpace α] (μ : Measure α)
    {G : Set α} (hG : MeasurableSet G) (f : α → ℝ≥0∞) (c : ℝ≥0∞)
    (hf : ∀ x ∈ G, c ≤ f x) :
    c * μ G ≤ ∫⁻ x, f x ∂μ := by
  rw [← lintegral_indicator_const hG]
  exact lintegral_mono fun x => by
    by_cases hx : x ∈ G
    · simpa [hx] using hf x hx
    · simp [hx]

theorem probability_compl_lower {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsProbabilityMeasure μ] {G : Set α} (hG : MeasurableSet G) {e : ℝ}
    (he : 0 ≤ e) (h : μ Gᶜ ≤ ENNReal.ofReal e) :
    ENNReal.ofReal (1-e) ≤ μ G := by
  have hsum := prob_add_prob_compl (μ := μ) hG
  have hsum' := congrArg ENNReal.toReal hsum
  rw [ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _), ENNReal.toReal_one] at hsum'
  have hf := ENNReal.toReal_mono ENNReal.ofReal_ne_top h
  rw [ENNReal.toReal_ofReal he] at hf
  exact (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).2 (by linarith)

theorem probability_inter_lower {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsProbabilityMeasure μ] {S T : Set α} {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hS : μ Sᶜ ≤ ENNReal.ofReal a) (hT : μ Tᶜ ≤ ENNReal.ofReal b) :
    μ (S ∩ T)ᶜ ≤ ENNReal.ofReal (a+b) := by
  rw [compl_inter, ENNReal.ofReal_add ha hb]
  exact (measure_union_le _ _).trans (add_le_add hS hT)

theorem gaussian_sq_moment :
    ∫⁻ a : ℝ, ENNReal.ofReal (a ^ 2) ∂(gaussianReal 0 1) = 1 := by
  have hvar := variance_fun_id_gaussianReal (μ := 0) (v := 1)
  have hmean : (∫ x : ℝ, x ∂(gaussianReal 0 1)) = 0 := integral_id_gaussianReal
  rw [variance_eq_integral (by fun_prop), hmean] at hvar
  simp only [sub_zero, NNReal.coe_one] at hvar
  have hint : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 1) :=
    (IsGaussian.memLp_two_id (μ := gaussianReal 0 1)).integrable_sq
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun x => sq_nonneg x),
    hvar, ENNReal.ofReal_one]

theorem gaussian_norm_moment (s : ℕ) :
    ∫⁻ x, ENNReal.ofReal (dd x x) ∂(gaussianRows s) = (s : ℝ≥0∞) := by
  have he (x : Row s) : ENNReal.ofReal (dd x x) =
      ∑ j : Fin s, ENNReal.ofReal (x j ^ 2) := by
    simp only [dd, pow_two, ENNReal.ofReal_sum_of_nonneg (fun _ _ => mul_self_nonneg _)]
  simp_rw [he]
  rw [lintegral_finsetSum _ (by intro j hj; fun_prop)]
  have hm (j : Fin s) : (gaussianRows s).map (fun x => x j) = gaussianReal 0 1 :=
    (measurePreserving_eval (fun _ : Fin s => gaussianReal 0 1) j).map_eq
  calc
    _ = ∑ _ : Fin s, (1 : ℝ≥0∞) := by
      apply Finset.sum_congr rfl
      intro j _
      let f : ℝ → ℝ≥0∞ := fun a => ENNReal.ofReal (a ^ 2)
      change ∫⁻ x, f (x j) ∂gaussianRows s = 1
      rw [← lintegral_map (show Measurable f by unfold f; fun_prop) (measurable_pi_apply j),
        hm j]
      exact gaussian_sq_moment
    _ = _ := by simp

theorem gaussian_norm_tail {s : ℕ} (hs : 0 < s) :
    gaussianRows s {x | 4 * (s : ℝ) < dd x x} ≤ ENNReal.ofReal (1 / 4 : ℝ) := by
  have hpos : (0 : ℝ) < 4 * s := by exact_mod_cast (Nat.mul_pos (by decide : 0 < 4) hs)
  have h := meas_ge_le_lintegral_div (μ := gaussianRows s)
    (f := fun x => ENNReal.ofReal (dd x x)) (by fun_prop)
    (ε := ENNReal.ofReal (4 * (s : ℝ))) (by simp [hs.ne']) ENNReal.ofReal_ne_top
  rw [gaussian_norm_moment, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_div_of_pos hpos] at h
  have he : ((s : ℝ) / (4 * s)) = 1 / 4 := by
    have hh : (s : ℝ) ≠ 0 := by exact_mod_cast hs.ne'
    field_simp
  rw [he] at h
  refine (measure_mono ?_).trans h
  intro x hx
  exact ENNReal.ofReal_le_ofReal hx.le

end HSSApprox
