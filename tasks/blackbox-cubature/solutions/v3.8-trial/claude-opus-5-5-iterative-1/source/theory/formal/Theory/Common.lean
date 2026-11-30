import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Probability.Moments.Variance
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Topology.EMetricSpace.Lipschitz

/-!
# Common lemmas for the cubature theory

Reusable, fully proved lemmas (namespace `Cubature`):

1. Bisection: `bisect`, `bisect_zero`, `bisect_succ`, `bisect_invariant`, `bisect_spec`,
   `bisect_threshold`.
2. Detection failure of independent probes: `one_sub_pow_le_exp`, `probes_all_miss`,
   `probes_all_miss_exp`.
3. Jump-size estimation from two points straddling the boundary: `jump_estimate`.
4. Threshold classification of hits: `hit_above`, `miss_below`, `threshold_classify`.
5. Defensive-mixture importance weights: `mixture_weight_nonneg`, `mixture_weight_le`,
   `weighted_second_moment_le`, `mixture_second_moment_le`.
6. Mean squared error of a sample mean: `mse_mean_le`, `mse_mean_iid_le`.
7. Two-stage MSE combination: `mse_two_stage`.
8. Gaussian tail: `gaussTail`, `gaussian_tail_lipschitz`, `gaussTail_eq_integral_gaussianPDFReal`,
   `gaussianReal_Ioi_eq_gaussTail`.
-/

open MeasureTheory ProbabilityTheory

namespace Cubature

/-! ## 1. Bisection -/

open Classical in
/-- `bisect P n (lo, hi)` runs `n` steps of bisection for the predicate `P` starting from the
bracket `(lo, hi)`: at each step the midpoint `m` becomes the new right end if `P m` holds and the
new left end otherwise. -/
noncomputable def bisect (P : ℝ → Prop) : ℕ → ℝ × ℝ → ℝ × ℝ
  | 0, b => b
  | n + 1, (lo, hi) =>
    let m := (lo + hi) / 2
    if P m then bisect P n (lo, m) else bisect P n (m, hi)

/-- Zero bisection steps leave the bracket unchanged. -/
@[simp] theorem bisect_zero (P : ℝ → Prop) (b : ℝ × ℝ) : bisect P 0 b = b := rfl

open Classical in
/-- One bisection step: keep the half of the bracket whose endpoints still disagree on `P`. -/
theorem bisect_succ (P : ℝ → Prop) (n : ℕ) (lo hi : ℝ) :
    bisect P (n + 1) (lo, hi) =
      if P ((lo + hi) / 2) then bisect P n (lo, (lo + hi) / 2)
      else bisect P n ((lo + hi) / 2, hi) := rfl

/-- Bisection invariant, stated with the projections of `bisect P n (lo, hi)`: starting from a
bracket `lo ≤ hi` with `¬ P lo` and `P hi`, after `n` steps the left end still fails `P`, the right
end still satisfies `P`, the bracket has length `(hi - lo) / 2 ^ n` and lies inside `[lo, hi]`. -/
theorem bisect_invariant {P : ℝ → Prop} (n : ℕ) {lo hi : ℝ} (hlo : ¬ P lo) (hhi : P hi)
    (hle : lo ≤ hi) :
    ¬ P (bisect P n (lo, hi)).1 ∧ P (bisect P n (lo, hi)).2 ∧
      (bisect P n (lo, hi)).2 - (bisect P n (lo, hi)).1 = (hi - lo) / 2 ^ n ∧
      lo ≤ (bisect P n (lo, hi)).1 ∧ (bisect P n (lo, hi)).2 ≤ hi := by
  induction n generalizing lo hi with
  | zero => simp [hlo, hhi]
  | succ n ih =>
    rw [bisect_succ]
    split_ifs with hm
    · obtain ⟨h1, h2, h3, h4, h5⟩ := ih hlo hm (by linarith)
      refine ⟨h1, h2, ?_, h4, by linarith⟩
      rw [h3]
      ring
    · obtain ⟨h1, h2, h3, h4, h5⟩ := ih hm hhi (by linarith)
      refine ⟨h1, h2, ?_, by linarith, h5⟩
      rw [h3]
      ring

/-- Bisection invariant: if `lo ≤ hi`, `¬ P lo` and `P hi`, then the bracket
`(a, b) = bisect P n (lo, hi)` obtained after `n` bisection steps satisfies `¬ P a` and `P b`, has
length `b - a = (hi - lo) / 2 ^ n`, and lies inside `[lo, hi]`. (No monotonicity of `P` is
needed.) -/
theorem bisect_spec {P : ℝ → Prop} (n : ℕ) {lo hi a b : ℝ} (hlo : ¬ P lo) (hhi : P hi)
    (hle : lo ≤ hi) (hab : bisect P n (lo, hi) = (a, b)) :
    ¬ P a ∧ P b ∧ b - a = (hi - lo) / 2 ^ n ∧ lo ≤ a ∧ b ≤ hi := by
  have h := bisect_invariant n hlo hhi hle
  rw [hab] at h
  exact h

/-- Bisection locates a threshold: if `P` fails strictly below `t` and holds strictly above `t`
(e.g. `P` monotone with threshold `t`), then the bracket `(a, b) = bisect P n (lo, hi)` contains
`t`, and its midpoint is within `(hi - lo) / 2 ^ (n + 1)` of `t`. -/
theorem bisect_threshold {P : ℝ → Prop} (n : ℕ) {lo hi a b t : ℝ} (hlo : ¬ P lo) (hhi : P hi)
    (hle : lo ≤ hi) (hbelow : ∀ s < t, ¬ P s) (habove : ∀ s > t, P s)
    (hab : bisect P n (lo, hi) = (a, b)) :
    a ≤ t ∧ t ≤ b ∧ |(a + b) / 2 - t| ≤ (hi - lo) / 2 ^ (n + 1) := by
  obtain ⟨h1, h2, h3, -, -⟩ := bisect_spec n hlo hhi hle hab
  have ha : a ≤ t := by
    by_contra h
    exact h1 (habove _ (lt_of_not_ge h))
  have hb : t ≤ b := by
    by_contra h
    exact hbelow _ (lt_of_not_ge h) h2
  refine ⟨ha, hb, ?_⟩
  have h4 : (hi - lo) / 2 ^ (n + 1) = (b - a) / 2 := by
    rw [h3]
    ring
  rw [h4, abs_le]
  constructor <;> linarith

/-! ## 2. Detection failure of independent probes -/

/-- `1 - p ≤ exp (-p)` raised to the `n`-th power: `(1 - p) ^ n ≤ exp (-(p n))` for `p ≤ 1`. -/
theorem one_sub_pow_le_exp {p : ℝ} (hp1 : p ≤ 1) (n : ℕ) :
    (1 - p) ^ n ≤ Real.exp (-(p * n)) := by
  have h1 : 1 - p ≤ Real.exp (-p) := by linarith [Real.add_one_le_exp (-p)]
  calc (1 - p) ^ n ≤ Real.exp (-p) ^ n := pow_le_pow_left₀ (by linarith) h1 n
    _ = Real.exp (-(p * n)) := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring

/-- If a measurable set `A` has probability at least `p` under the probability measure `μ`, then
`n` independent probes drawn from `μ` all miss `A` with probability at most `(1 - p) ^ n`. -/
theorem probes_all_miss {α : Type*} [MeasurableSpace α] (μ : Measure α) [IsProbabilityMeasure μ]
    {A : Set α} (hA : MeasurableSet A) {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hμA : ENNReal.ofReal p ≤ μ A) (n : ℕ) :
    Measure.pi (fun _ : Fin n => μ) {x | ∀ i, x i ∉ A} ≤ ENNReal.ofReal ((1 - p) ^ n) := by
  have hset : {x : Fin n → α | ∀ i, x i ∉ A} = Set.univ.pi (fun _ => Aᶜ) := by
    ext x
    simp
  rw [hset, Measure.pi_pi, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
    ENNReal.ofReal_pow (by linarith)]
  gcongr
  rw [prob_compl_eq_one_sub hA, ENNReal.ofReal_sub _ hp0, ENNReal.ofReal_one]
  exact tsub_le_tsub_left hμA 1

/-- Exponential form of `probes_all_miss`: `n` independent probes all miss a set of probability at
least `p` with probability at most `exp (-(p n))`. -/
theorem probes_all_miss_exp {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsProbabilityMeasure μ] {A : Set α} (hA : MeasurableSet A) {p : ℝ} (hp0 : 0 ≤ p)
    (hp1 : p ≤ 1) (hμA : ENNReal.ofReal p ≤ μ A) (n : ℕ) :
    Measure.pi (fun _ : Fin n => μ) {x | ∀ i, x i ∉ A} ≤ ENNReal.ofReal (Real.exp (-(p * n))) :=
  (probes_all_miss μ hA hp0 hp1 hμA n).trans
    (ENNReal.ofReal_le_ofReal (one_sub_pow_le_exp hp1 n))

/-! ## 3. Jump-size estimation -/

/-- Jump estimation: for `f = B + J · 1_A` with `B` `L`-Lipschitz, the difference of `f` across the
boundary of `A` (at `x ∈ A`, `y ∉ A`) estimates the jump `J` up to `L · dist x y`. -/
theorem jump_estimate {E : Type*} [PseudoMetricSpace E] {B f : E → ℝ} {L : NNReal} {J : ℝ}
    {A : Set E} (hB : LipschitzWith L B) (hf : ∀ z, f z = B z + A.indicator (fun _ => J) z)
    {x y : E} (hx : x ∈ A) (hy : y ∉ A) :
    |(f x - f y) - J| ≤ L * dist x y := by
  rw [hf x, hf y, Set.indicator_of_mem hx, Set.indicator_of_notMem hy]
  have h := hB.dist_le_mul x y
  rw [Real.dist_eq] at h
  calc _ = |B x - B y| := by
        congr 1
        ring
    _ ≤ _ := h

/-! ## 4. Threshold classification of hits -/

/-- A point whose background value `b` and the reference level `m` are both within `6` of `β0` is
classified as a hit (value above `m + 37`) once the jump `J ≥ 50` is added. -/
theorem hit_above {b m β0 J : ℝ} (hb : |b - β0| ≤ 6) (hm : |m - β0| ≤ 6) (hJ : 50 ≤ J) :
    m + 37 < b + J := by
  rw [abs_le] at hb hm
  linarith [hb.1, hm.2]

/-- A point whose background value `b` and the reference level `m` are both within `6` of `β0` is
classified as a miss (value below `m + 37`) when no jump is added. -/
theorem miss_below {b m β0 : ℝ} (hb : |b - β0| ≤ 6) (hm : |m - β0| ≤ 6) :
    b < m + 37 := by
  rw [abs_le] at hb hm
  linarith [hb.2, hm.1]

/-- Threshold classification: if `f = B + J · 1_A`, the background `B` stays within `6` of `β0`, the
reference level `m` is within `6` of `β0` and the jump is `J ≥ 50`, then `f x` exceeds `m + 37`
exactly when `x ∈ A`. -/
theorem threshold_classify {E : Type*} {B f : E → ℝ} {A : Set E} {β0 m J : ℝ}
    (hf : ∀ z, f z = B z + A.indicator (fun _ => J) z) (hB : ∀ z, |B z - β0| ≤ 6)
    (hm : |m - β0| ≤ 6) (hJ : 50 ≤ J) (x : E) :
    m + 37 < f x ↔ x ∈ A := by
  rw [hf x]
  by_cases hx : x ∈ A
  · simp only [Set.indicator_of_mem hx, hx, iff_true]
    exact hit_above (hB x) hm hJ
  · simp only [Set.indicator_of_notMem hx, hx, iff_false, add_zero, not_lt]
    exact (miss_below (hB x) hm).le

/-! ## 5. Defensive-mixture importance weights -/

/-- The defensive-mixture importance weight `φ / (α0 φ + (1 - α0) q)` is nonnegative. -/
theorem mixture_weight_nonneg {φ q α0 : ℝ} (hφ : 0 ≤ φ) (hq : 0 ≤ q) (hα0 : 0 ≤ α0)
    (hα1 : α0 ≤ 1) :
    0 ≤ φ / (α0 * φ + (1 - α0) * q) :=
  div_nonneg hφ (add_nonneg (mul_nonneg hα0 hφ) (mul_nonneg (by linarith) hq))

/-- The defensive-mixture importance weight `φ / (α0 φ + (1 - α0) q)` is at most `1 / α0`. -/
theorem mixture_weight_le {φ q α0 : ℝ} (hφ : 0 ≤ φ) (hq : 0 ≤ q) (hα0 : 0 < α0)
    (hα1 : α0 ≤ 1) :
    φ / (α0 * φ + (1 - α0) * q) ≤ 1 / α0 := by
  have h1 : 0 ≤ (1 - α0) * q := mul_nonneg (by linarith) hq
  apply div_le_of_le_mul₀ (add_nonneg (mul_nonneg hα0.le hφ) h1) (by positivity)
  rw [mul_add, one_div, inv_mul_cancel_left₀ hα0.ne']
  exact le_add_of_nonneg_right (mul_nonneg (inv_nonneg.2 hα0.le) h1)

/-- Importance-sampling second moment under a dominating proposal: if the sampling density `m`
satisfies `α0 φ ≤ m` pointwise (with `α0 > 0`, `φ ≥ 0`), then the second moment
`∫ (g φ / m)² m` of the importance-weighted integrand is at most `1 / α0` times `∫ g² φ`.
(Points with `m x = 0` contribute `0`, by Lean's convention `t / 0 = 0`; no measurability of `φ`,
`m`, `g` is needed.) -/
theorem weighted_second_moment_le {α : Type*} [MeasurableSpace α] (ν : Measure α)
    {φ m g : α → ℝ} {α0 : ℝ} (hφ : ∀ x, 0 ≤ φ x) (hα0 : 0 < α0) (hm : ∀ x, α0 * φ x ≤ m x)
    (hg : Integrable (fun x => g x ^ 2 * φ x) ν) :
    ∫ x, (g x * φ x / m x) ^ 2 * m x ∂ν ≤ (1 / α0) * ∫ x, g x ^ 2 * φ x ∂ν := by
  have hm0 : ∀ x, 0 ≤ m x := fun x => (mul_nonneg hα0.le (hφ x)).trans (hm x)
  rw [← integral_const_mul]
  refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => ?_) (hg.const_mul _)
    (Filter.Eventually.of_forall fun x => ?_)
  · simp only [Pi.zero_apply]
    exact mul_nonneg (sq_nonneg _) (hm0 x)
  · dsimp only
    rcases (hm0 x).eq_or_lt with h | h
    · rw [← h]
      simp only [mul_zero]
      exact mul_nonneg (by positivity) (mul_nonneg (sq_nonneg _) (hφ x))
    · have hne := h.ne'
      have hw : φ x / m x ≤ 1 / α0 := by
        apply div_le_of_le_mul₀ h.le (by positivity)
        calc φ x = 1 / α0 * (α0 * φ x) := by field_simp
          _ ≤ 1 / α0 * m x := mul_le_mul_of_nonneg_left (hm x) (by positivity)
      calc (g x * φ x / m x) ^ 2 * m x = g x ^ 2 * φ x * (φ x / m x) := by
            field_simp
        _ ≤ g x ^ 2 * φ x * (1 / α0) :=
            mul_le_mul_of_nonneg_left hw (mul_nonneg (sq_nonneg _) (hφ x))
        _ = 1 / α0 * (g x ^ 2 * φ x) := by ring

/-- Second moment of a defensive-mixture importance-sampling estimator: sampling from the mixture
density `m = α0 φ + (1 - α0) q` (with `φ, q ≥ 0`, `0 < α0 ≤ 1`), the second moment
`∫ (g φ / m)² m` of the weighted integrand is at most `1 / α0` times `∫ g² φ`. -/
theorem mixture_second_moment_le {α : Type*} [MeasurableSpace α] (ν : Measure α)
    {φ q m g : α → ℝ} {α0 : ℝ} (hφ : ∀ x, 0 ≤ φ x) (hq : ∀ x, 0 ≤ q x) (hα0 : 0 < α0)
    (hα1 : α0 ≤ 1) (hm : ∀ x, m x = α0 * φ x + (1 - α0) * q x)
    (hg : Integrable (fun x => g x ^ 2 * φ x) ν) :
    ∫ x, (g x * φ x / m x) ^ 2 * m x ∂ν ≤ (1 / α0) * ∫ x, g x ^ 2 * φ x ∂ν :=
  weighted_second_moment_le ν hφ hα0
    (fun x => (hm x).symm ▸ le_add_of_nonneg_right (mul_nonneg (by linarith) (hq x))) hg

/-! ## 6. Mean squared error of a sample mean -/

/-- Mean squared error of the sample mean of `n ≥ 1` pairwise independent square-integrable
random variables with common mean `I` and variances at most `V`: it is at most `V / n`. -/
theorem mse_mean_le {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {n : ℕ} (hn : 0 < n) {X : Fin n → Ω → ℝ} {I V : ℝ} (hX : ∀ i, MemLp (X i) 2 P)
    (hind : Pairwise fun i j => IndepFun (X i) (X j) P)
    (hmean : ∀ i, ∫ ω, X i ω ∂P = I) (hvar : ∀ i, variance (X i) P ≤ V) :
    ∫ ω, ((∑ i, X i ω) / n - I) ^ 2 ∂P ≤ V / n := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hint : ∀ i, Integrable (X i) P := fun i => (hX i).integrable one_le_two
  have hSmean : ∫ ω, (∑ i, X i ω) / n ∂P = I := by
    rw [integral_div, integral_finsetSum _ (fun i _ => hint i)]
    simp only [hmean, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hSmeas : AEMeasurable (fun ω => (∑ i, X i ω) / (n : ℝ)) P :=
    (Finset.aemeasurable_fun_sum _ fun i _ => (hX i).aemeasurable).div_const _
  have hvarS : variance (fun ω => (∑ i, X i ω) / (n : ℝ)) P
      = ((n : ℝ)⁻¹) ^ 2 * ∑ i, variance (X i) P := by
    have h : (fun ω => (∑ i, X i ω) / (n : ℝ)) = fun ω => (n : ℝ)⁻¹ * (∑ i, X i) ω := by
      ext ω
      simp [Finset.sum_apply, div_eq_inv_mul]
    rw [h, variance_const_mul,
      IndepFun.variance_sum (fun i _ => hX i) (fun i _ j _ hij => hind hij)]
  calc ∫ ω, ((∑ i, X i ω) / n - I) ^ 2 ∂P
      = variance (fun ω => (∑ i, X i ω) / (n : ℝ)) P := by
        rw [variance_eq_integral hSmeas, hSmean]
    _ = ((n : ℝ)⁻¹) ^ 2 * ∑ i, variance (X i) P := hvarS
    _ ≤ ((n : ℝ)⁻¹) ^ 2 * ∑ _i : Fin n, V := by
        gcongr with i
        exact hvar i
    _ = V / n := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-- Monte Carlo mean squared error: for `n ≥ 1` i.i.d. draws `x 0, …, x (n - 1)` from a probability
measure `μ` (the product measure `μ ^ n`), the sample mean of a square-integrable `h` with mean `I`
and variance at most `V` has mean squared error at most `V / n`. -/
theorem mse_mean_iid_le {α : Type*} [MeasurableSpace α] (μ : Measure α) [IsProbabilityMeasure μ]
    {n : ℕ} (hn : 0 < n) {h : α → ℝ} {I V : ℝ} (hh : MemLp h 2 μ) (hmean : ∫ y, h y ∂μ = I)
    (hvar : variance h μ ≤ V) :
    ∫ x, ((∑ i, h (x i)) / n - I) ^ 2 ∂(Measure.pi fun _ : Fin n => μ) ≤ V / n := by
  have hL2 : ∀ i : Fin n, MemLp (fun x : Fin n → α => h (x i)) 2 (Measure.pi fun _ => μ) :=
    fun i => hh.comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => μ) i)
  have hind : Pairwise fun i j : Fin n => IndepFun (fun x : Fin n → α => h (x i))
      (fun x : Fin n → α => h (x j)) (Measure.pi fun _ => μ) := fun i j hij =>
    (iIndepFun_pi (X := fun _ : Fin n => h) (fun _ => hh.aemeasurable)).indepFun hij
  have hmean' : ∀ i : Fin n, ∫ x, h (x i) ∂(Measure.pi fun _ : Fin n => μ) = I := fun i => by
    rw [integral_comp_eval hh.aestronglyMeasurable]
    exact hmean
  have hvar' : ∀ i : Fin n,
      variance (fun x : Fin n → α => h (x i)) (Measure.pi fun _ : Fin n => μ) ≤ V := fun i => by
    rw [(measurePreserving_eval (fun _ : Fin n => μ) i).variance_fun_comp hh.aemeasurable]
    exact hvar
  exact mse_mean_le hn hL2 hind hmean' hvar'

/-! ## 7. Two-stage MSE combination -/

/-- Splitting the mean squared error over a good event `G` and its complement: if the error `e`
contributes at most `V` on `G` (`∫_G e² ≤ V`), its conditional second moment on `Gᶜ` is at most `W`
(`∫_{Gᶜ} e² ≤ W · P Gᶜ`), and `P Gᶜ ≤ δ`, then `E[e²] ≤ V + δ W`. (No integrability assumption on
`e` is needed.) -/
theorem mse_two_stage {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {e : Ω → ℝ} {G : Set Ω}
    (hG : MeasurableSet G) {V W δ : ℝ} (hW : 0 ≤ W)
    (hgood : ∫ ω in G, e ω ^ 2 ∂P ≤ V) (hbad : ∫ ω in Gᶜ, e ω ^ 2 ∂P ≤ W * (P Gᶜ).toReal)
    (hδ : (P Gᶜ).toReal ≤ δ) :
    ∫ ω, e ω ^ 2 ∂P ≤ V + δ * W := by
  have h1 : W * (P Gᶜ).toReal ≤ δ * W := by
    rw [mul_comm W]
    exact mul_le_mul_of_nonneg_right hδ hW
  by_cases he : Integrable (fun ω => e ω ^ 2) P
  · rw [← integral_add_compl hG he]
    linarith
  · rw [integral_undef he]
    have h2 : 0 ≤ ∫ ω in G, e ω ^ 2 ∂P := integral_nonneg fun ω => sq_nonneg (e ω)
    have h3 : 0 ≤ δ * W := mul_nonneg (ENNReal.toReal_nonneg.trans hδ) hW
    linarith

/-! ## 8. Lipschitz bound for the Gaussian tail -/

/-- The standard Gaussian upper tail `Φc t = P(Z > t)`, `Z ~ N(0, 1)`. -/
noncomputable def gaussTail (t : ℝ) : ℝ :=
  ∫ s in Set.Ioi t, Real.exp (-s ^ 2 / 2) / Real.sqrt (2 * Real.pi)

/-- The standard Gaussian tail is Lipschitz with constant `1 / √(2π)` (the maximum of the
standard normal density). -/
theorem gaussian_tail_lipschitz (a b : ℝ) :
    |gaussTail a - gaussTail b| ≤ |a - b| / Real.sqrt (2 * Real.pi) := by
  have hint : Integrable (fun s : ℝ => Real.exp (-s ^ 2 / 2) / Real.sqrt (2 * Real.pi)) := by
    have := (integrable_exp_neg_mul_sq (b := 1 / 2) (by norm_num)).div_const
      (Real.sqrt (2 * Real.pi))
    convert this using 3 with s
    congr 1
    ring
  unfold gaussTail
  rw [intervalIntegral.integral_Ioi_sub_Ioi' hint.integrableOn hint.integrableOn]
  have hbound : ∀ s ∈ Set.uIoc a b,
      ‖Real.exp (-s ^ 2 / 2) / Real.sqrt (2 * Real.pi)‖ ≤ 1 / Real.sqrt (2 * Real.pi) := by
    intro s _
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    gcongr
    rw [Real.exp_le_one_iff]
    have := sq_nonneg s
    linarith
  have h := intervalIntegral.norm_integral_le_of_norm_le_const hbound
  rw [Real.norm_eq_abs] at h
  calc _ ≤ 1 / Real.sqrt (2 * Real.pi) * |b - a| := h
    _ = |a - b| / Real.sqrt (2 * Real.pi) := by
      rw [abs_sub_comm]
      ring

/-- `gaussTail t` is the integral over `(t, ∞)` of Mathlib's standard Gaussian density
`gaussianPDFReal 0 1`. -/
theorem gaussTail_eq_integral_gaussianPDFReal (t : ℝ) :
    gaussTail t = ∫ s in Set.Ioi t, gaussianPDFReal 0 1 s := by
  unfold gaussTail
  congr 1
  ext s
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  ring

/-- `gaussTail t` is the probability of `(t, ∞)` under Mathlib's standard Gaussian measure
`gaussianReal 0 1`. -/
theorem gaussianReal_Ioi_eq_gaussTail (t : ℝ) :
    gaussianReal 0 1 (Set.Ioi t) = ENNReal.ofReal (gaussTail t) := by
  rw [gaussianReal_apply_eq_integral 0 one_ne_zero, gaussTail_eq_integral_gaussianPDFReal]

end Cubature
