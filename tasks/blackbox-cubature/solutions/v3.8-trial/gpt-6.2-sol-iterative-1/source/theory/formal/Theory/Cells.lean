import Theory.Audit
import Mathlib.Probability.Moments.Variance

namespace Cubature

open MeasureTheory ProbabilityTheory
open scoped BigOperators

variable {X : Type*} [MeasurableSpace X]

private theorem cell_pair_integrable {μ : Measure X} [IsProbabilityMeasure μ]
    {f : X → ℝ} (hf : MemLp f 2 μ) :
    Integrable (fun x : X × X => (f x.1-f x.2)^2/2) (μ.prod μ) := by
  have h0 := hf.integrable (by norm_num)
  have h2 := hf.integrable_sq
  have hleft : Integrable (fun x : X × X => f x.1^2) (μ.prod μ) := h2.comp_fst μ
  have hright : Integrable (fun x : X × X => f x.2^2) (μ.prod μ) := h2.comp_snd μ
  have hmix : Integrable (fun x : X × X => f x.1*f x.2) (μ.prod μ) := h0.mul_prod h0
  have he : (fun x : X × X => (f x.1-f x.2)^2/2) =
      (fun x => (f x.1^2+f x.2^2-2*(f x.1*f x.2))/2) := by
    funext x
    ring
  rw [he]
  exact ((hleft.add hright).sub (hmix.const_mul 2)).div_const 2

private theorem cell_pair_moment {μ : Measure X} [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) :
    (∫ x : X × X, (f x.1-f x.2)^2/2 ∂μ.prod μ) = variance f μ := by
  rw [paired_dispersion f (hf.integrable (by norm_num)) hf.integrable_sq, variance_eq_sub hf]
  rfl

theorem cell_smooth_variance {μ : Measure X} [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (L : ℝ) (hL : 0 ≤ L)
    (h : ∀ x y, |f x-f y| ≤ L) :
    variance f μ ≤ L^2/2 := by
  rw [← cell_pair_moment hf]
  calc
    _ ≤ ∫ _ : X × X, L^2/2 ∂μ.prod μ := by
      apply integral_mono (cell_pair_integrable hf) (integrable_const _)
      intro z
      have hp := pow_le_pow_left₀ (abs_nonneg _) (h z.1 z.2) 2
      rw [sq_abs] at hp
      linarith
    _ = _ := by simp

/-- Conditional cell variance when a jump can affect a pair only if the
first member lies in the supplied level slab. `L` includes the cell
diameter and the smooth Lipschitz factors. -/
theorem cell_jump_variance {μ : Measure X} [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (S : Set X) (hS : MeasurableSet S)
    (L A : ℝ) (hL : 0 ≤ L) (hA : 0 ≤ A)
    (h : ∀ x y, |f x-f y| ≤ L + S.indicator (fun _ => A) x) :
    variance f μ ≤ L^2+A^2*μ.real S := by
  classical
  let cap : X → ℝ := fun x => S.indicator (fun _ => A^2) x
  have hcap : Integrable cap μ := (integrable_const (A^2)).indicator hS
  have hm (x y : X) : (f x-f y)^2/2 ≤ L^2+cap x := by
    have hi := h x y
    by_cases h' : x ∈ S
    · simp [Set.indicator_of_mem h'] at hi
      have hs := pow_le_pow_left₀ (abs_nonneg _) hi 2
      rw [sq_abs] at hs
      simp only [cap, Set.indicator_of_mem h']
      nlinarith [sq_nonneg (L-A)]
    · simp [Set.indicator_of_notMem h'] at hi
      have hs := pow_le_pow_left₀ (abs_nonneg _) hi 2
      rw [sq_abs] at hs
      simp only [cap, Set.indicator_of_notMem h',add_zero]
      nlinarith [sq_nonneg L]
  rw [← cell_pair_moment hf]
  have hg : Integrable (fun z : X × X => L^2+cap z.1) (μ.prod μ) :=
    (integrable_const (L^2)).add (hcap.comp_fst μ)
  calc
    _ ≤ ∫ z : X × X, L^2+cap z.1 ∂μ.prod μ :=
      integral_mono (cell_pair_integrable hf) hg (fun z => hm z.1 z.2)
    _ = _ := by
      rw [integral_add (integrable_const (L^2)) (hcap.comp_fst μ),
        integral_fun_fst cap, integral_const]
      simp [cap,integral_indicator hS,integral_const,measureReal_restrict_apply_univ,mul_comm]

/-- A sign change of a level across two points implies that the absolute
level at the first point is bounded by the level displacement. -/
theorem sign_change_slab (a b e : ℝ) (hd : |a-b| ≤ e)
    (hs : (a < 0 ∧ 0 ≤ b) ∨ (0 ≤ a ∧ b < 0)) :
    |a| ≤ e := by
  rcases hs with ⟨ha,hb⟩ | ⟨ha,hb⟩
  · rw [abs_of_neg ha,abs_of_nonpos (by linarith : a-b ≤ 0)] at *
    linarith
  · rw [abs_of_nonneg ha,abs_of_nonneg (by linarith : 0 ≤ a-b)] at *
    linarith

/-- Cellwise Lipschitz bound on the mean squared projected displacement;
`D` may use a different geometry from the one used to partition the cube. -/
theorem cell_projection_energy {μ : Measure X} [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (D : X → X → ℝ) (L : ℝ)
    (hD : Integrable (fun x : X × X => (D x.1 x.2)^2) (μ.prod μ))
    (h : ∀ x y, |f x-f y| ≤ L*D x y) :
    variance f μ ≤ (L^2/2)*(∫ x : X × X, (D x.1 x.2)^2 ∂μ.prod μ) := by
  rw [← cell_pair_moment hf, ← integral_const_mul]
  apply integral_mono (cell_pair_integrable hf) (hD.const_mul _)
  intro z
  have hh := pow_le_pow_left₀ (abs_nonneg _) (h z.1 z.2) 2
  rw [sq_abs,mul_pow] at hh
  linarith

/-- For independent centered coordinate differences, a projection's
mean squared displacement is the sum of its column energies. -/
theorem average_projected_displacement {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} {k d : ℕ} (A : Fin k → Fin d → ℝ)
    (delta : Fin d → Ω → ℝ) (v : Fin d → ℝ)
    (hI : ∀ j l, Integrable (fun x => delta j x * delta l x) μ)
    (h : ∀ j l, (∫ x, delta j x * delta l x ∂μ) =
      if j = l then 2*v j else 0) :
    (∫ x, (∑ i, (∑ j, A i j * delta j x)^2) ∂μ) =
      2 * ∑ j, (v j * ∑ i, (A i j)^2) := by
  classical
  have expand (i : Fin k) (x : Ω) :
      (∑ j, A i j * delta j x)^2 =
      ∑ j, ∑ l, (A i j*A i l)*(delta j x*delta l x) := by
    rw [pow_two,Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro j _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro l _
    ring
  have hrow (i : Fin k) (j : Fin d) :
      (∫ x, ∑ l, (A i j*A i l)*(delta j x*delta l x) ∂μ) =
        (A i j)^2*(2*v j) := by
    rw [integral_finsetSum _ (fun l _ => (hI j l).const_mul _)]
    simp_rw [integral_const_mul,h,mul_ite,mul_zero]
    simp [pow_two]
  have hE (i : Fin k) :
      Integrable (fun x => (∑ j, A i j * delta j x)^2) μ := by
    simp_rw [expand]
    exact integrable_finsetSum _ (fun j _ =>
      integrable_finsetSum _ (fun l _ => (hI j l).const_mul _))
  rw [integral_finsetSum _ (fun i _ => hE i)]
  have hR (i : Fin k) :
      (∫ x, (∑ j, A i j*delta j x)^2 ∂μ) = ∑ j, (A i j)^2*(2*v j) := by
    simp_rw [expand]
    rw [integral_finsetSum _ (fun j _ =>
      integrable_finsetSum _ (fun l _ => (hI j l).const_mul _))]
    simp_rw [hrow]
  simp_rw [hR]
  rw [Finset.sum_comm,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  simp_rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

end Cubature
