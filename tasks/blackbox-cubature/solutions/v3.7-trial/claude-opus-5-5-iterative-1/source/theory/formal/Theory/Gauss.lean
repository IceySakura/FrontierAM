import Theory.Defs
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# Gaussian integrability facts used in the proofs
-/

open MeasureTheory

namespace Cubature

lemma stdNormalPDF_pos (t : ℝ) : 0 < stdNormalPDF t := by
  unfold stdNormalPDF
  have : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  positivity

lemma stdNormalPDF_nonneg (t : ℝ) : 0 ≤ stdNormalPDF t := (stdNormalPDF_pos t).le

lemma contDiff_stdNormalPDF {n : WithTop ℕ∞} : ContDiff ℝ n stdNormalPDF := by
  unfold stdNormalPDF
  exact (Real.contDiff_exp.comp ((contDiff_id.pow 2).neg.div_const 2)).div_const _

lemma continuous_stdNormalPDF : Continuous stdNormalPDF :=
  (contDiff_stdNormalPDF (n := 0)).continuous

lemma integrable_abs_pow_mul_stdNormalPDF (k : ℕ) :
    Integrable (fun t => |t| ^ k * stdNormalPDF t) := by
  have hk : (-1 : ℝ) < (k : ℝ) := by
    have := k.cast_nonneg (α := ℝ)
    linarith
  have h := ((integrable_rpow_mul_exp_neg_mul_sq (b := 1 / 2) (by norm_num) hk).norm).div_const
    (Real.sqrt (2 * Real.pi))
  refine h.congr (ae_of_all _ fun t => ?_)
  simp only [stdNormalPDF, Real.norm_eq_abs, abs_mul, Real.rpow_natCast, abs_pow, Real.abs_exp]
  rw [mul_div_assoc]
  congr 3
  ring

lemma integrable_one_add_abs_pow_mul_stdNormalPDF (N : ℕ) :
    Integrable (fun t => (1 + |t|) ^ N * stdNormalPDF t) := by
  have : (fun t => (1 + |t|) ^ N * stdNormalPDF t) =
      fun t => ∑ m ∈ Finset.range (N + 1), (N.choose m : ℝ) * (|t| ^ m * stdNormalPDF t) := by
    funext t
    rw [add_comm, add_pow, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_
    ring
  rw [this]
  exact integrable_finsetSum _ fun m _ => (integrable_abs_pow_mul_stdNormalPDF m).const_mul _

/-- Local domination: `(1 + |t| + |y|)^N ≤ (1 + R)^N (1 + |t|)^N` for `|y| ≤ R`. -/
lemma one_add_abs_add_abs_pow_le (t y R : ℝ) (hy : |y| ≤ R) (N : ℕ) :
    (1 + |t| + |y|) ^ N ≤ (1 + R) ^ N * (1 + |t|) ^ N := by
  rw [← mul_pow]
  apply pow_le_pow_left₀ (by positivity)
  have h0 : 0 ≤ |y| := abs_nonneg y
  have h1 : 0 ≤ |t| := abs_nonneg t
  nlinarith

/-- A function on `ℝ × ℝ` of polynomial growth. -/
def PolyBound (g : ℝ × ℝ → ℝ) : Prop :=
  ∃ C : ℝ, ∃ N : ℕ, ∀ t y : ℝ, |g (t, y)| ≤ C * (1 + |t| + |y|) ^ N

/-- Polynomial growth gives, for `y` near `y₀`, a bound by `K (1 + |t|)^N`. -/
lemma PolyBound.local {g : ℝ × ℝ → ℝ} (hg : PolyBound g) (y₀ : ℝ) :
    ∃ K : ℝ, ∃ N : ℕ, 0 ≤ K ∧ ∀ t y : ℝ, |y - y₀| < 1 → |g (t, y)| ≤ K * (1 + |t|) ^ N := by
  obtain ⟨C, N, hC⟩ := hg
  have hC0 : 0 ≤ C := by
    have h := hC 0 0
    have : (0 : ℝ) < (1 + |(0 : ℝ)| + |(0 : ℝ)|) ^ N := by positivity
    by_contra hneg
    rw [not_le] at hneg
    have : C * (1 + |(0 : ℝ)| + |(0 : ℝ)|) ^ N < 0 := mul_neg_of_neg_of_pos hneg this
    linarith [abs_nonneg (g (0, 0))]
  refine ⟨C * (2 + |y₀|) ^ N, N, by positivity, fun t y hy => ?_⟩
  have hy' : |y| ≤ 1 + |y₀| := by
    have := abs_sub_abs_le_abs_sub y y₀
    linarith
  calc |g (t, y)| ≤ C * (1 + |t| + |y|) ^ N := hC t y
    _ ≤ C * ((1 + (1 + |y₀|)) ^ N * (1 + |t|) ^ N) :=
        mul_le_mul_of_nonneg_left (one_add_abs_add_abs_pow_le t y _ hy' N) hC0
    _ = C * (2 + |y₀|) ^ N * (1 + |t|) ^ N := by ring

lemma integrable_dom (K : ℝ) (N : ℕ) :
    Integrable (fun t => K * (1 + |t|) ^ N * stdNormalPDF t) := by
  have := (integrable_one_add_abs_pow_mul_stdNormalPDF N).const_mul K
  refine this.congr (ae_of_all _ fun t => ?_)
  simp only
  ring

end Cubature
