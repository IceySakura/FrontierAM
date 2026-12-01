import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic

/-! Finite-dimensional real semigroups and a comparison lemma. -/

namespace LanczosExp

open Matrix NormedSpace Set
open scoped BigOperators Matrix
open scoped Matrix.Norms.Operator

set_option linter.unusedSectionVars false

abbrev Mat (ι κ : Type*) := Matrix ι κ ℝ

noncomputable def sqNorm {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ := v ⬝ᵥ v

noncomputable def flow {ι : Type*} [Fintype ι] [DecidableEq ι]
    (G : Mat ι ι) (v : ι → ℝ) (s : ℝ) :
    ι → ℝ := exp (s • G) *ᵥ v

def Metzler {ι : Type*} (G : Mat ι ι) : Prop :=
  ∀ i j, i ≠ j → 0 ≤ G i j

def e {ι : Type*} [DecidableEq ι] (i : ι) : ι → ℝ := Pi.single i 1

noncomputable def shift {ι : Type*} [DecidableEq ι] (G : Mat ι ι) (α : ℝ) :
    Mat ι ι := G - α • 1

section

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

theorem sqNorm_nonneg (v : ι → ℝ) : 0 ≤ sqNorm v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

theorem sqNorm_ge (v : ι → ℝ) (i : ι) : v i ^ 2 ≤ sqNorm v := by
  simpa [sqNorm, dotProduct, pow_two] using
    (Finset.single_le_sum (f := fun j => v j * v j)
      (fun j _ => mul_self_nonneg (v j)) (Finset.mem_univ i))

@[simp] theorem flow_zero (G : Mat ι ι) (v : ι → ℝ) : flow G v 0 = v := by
  simp [flow]

@[simp] theorem e_apply_self (i : ι) : e i i = 1 := by simp [e]

@[simp] theorem e_apply_ne {i j : ι} (h : j ≠ i) : e i j = 0 := by simp [e, h]

theorem e_nonneg (i j : ι) : 0 ≤ e i j := by
  by_cases h : j = i <;> simp_all

theorem sqNorm_smul (c : ℝ) (v : ι → ℝ) : sqNorm (c • v) = c^2 * sqNorm v := by
  simp only [sqNorm, dotProduct, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  congr 1
  funext i
  ring

theorem shift_apply_ne (G : Mat ι ι) (α : ℝ) {i j : ι} (h : i ≠ j) :
    shift G α i j = G i j := by simp [shift, h]

theorem shift_apply_same (G : Mat ι ι) (α : ℝ) (i : ι) :
    shift G α i i = G i i - α := by simp [shift]

theorem Metzler.shift {G : Mat ι ι} (h : Metzler G) (α : ℝ) :
    Metzler (shift G α) := by
  intro i j hij
  rw [shift_apply_ne _ _ hij]
  exact h i j hij

private theorem pow_nonneg_entrywise {G : Mat ι ι} (h : ∀ i j, 0 ≤ G i j) (m : ℕ) :
    ∀ i j, 0 ≤ (G ^ m) i j := by
  induction m with
  | zero =>
    intro i j
    by_cases hij : i = j <;> simp [hij]
  | succ m ih =>
    intro i j
    rw [pow_succ, Matrix.mul_apply]
    exact Finset.sum_nonneg fun l _ => mul_nonneg (ih i l) (h l j)

noncomputable def entryCLM (i : ι) (j : κ) : Mat ι κ →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun M => M i j, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }

@[simp] theorem entryCLM_apply (i : ι) (j : κ) (M : Mat ι κ) :
    entryCLM i j M = M i j := rfl

theorem exp_nonneg_entrywise {G : Mat ι ι} (h : ∀ i j, 0 ≤ G i j) :
    ∀ i j, 0 ≤ exp G i j := by
  intro i j
  have he := (entryCLM i j).hasSum (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) G)
  rw [← show (∑' m, (entryCLM i j) ((↑m.factorial : ℝ)⁻¹ • G ^ m)) = exp G i j from he.tsum_eq]
  exact tsum_nonneg fun m => by
    change 0 ≤ ((↑m.factorial : ℝ)⁻¹ * (G^m) i j)
    exact mul_nonneg (by positivity) (pow_nonneg_entrywise h m i j)

theorem exp_scalar (s : ℝ) : exp (s • (1 : Mat ι ι)) = Real.exp s • 1 := by
  rw [← Matrix.diagonal_one, ← Matrix.diagonal_smul, Matrix.exp_diagonal]
  ext i j
  by_cases h : i = j <;> simp [h, Real.exp_eq_exp_ℝ]

theorem exp_shift (G : Mat ι ι) (α s : ℝ) :
    exp (s • shift G α) = Real.exp (-s*α) • exp (s • G) := by
  have h : s • shift G α = (-s*α) • 1 + s • G := by
    rw [shift, smul_sub, smul_smul, neg_mul, neg_smul, sub_eq_add_neg, add_comm]
  rw [h, Matrix.exp_add_of_commute, exp_scalar, smul_mul_assoc, one_mul]
  exact (Commute.one_left _).smul_left _

theorem flow_shift (G : Mat ι ι) (v : ι → ℝ) (α s : ℝ) :
    flow (shift G α) v s = Real.exp (-s*α) • flow G v s := by
  rw [flow, exp_shift, Matrix.smul_mulVec, flow]

theorem exp_metzler_nonneg {G : Mat ι ι} (h : Metzler G) {s : ℝ} (hs : 0 ≤ s) :
    ∀ i j, 0 ≤ exp (s • G) i j := by
  let α := ∑ i, |G i i|
  have hG : ∀ i j, 0 ≤ shift G (-α) i j := by
    intro i j
    by_cases hij : i = j
    · subst j
      rw [shift_apply_same]
      have hle : |G i i| ≤ α :=
        Finset.single_le_sum (fun j _ => abs_nonneg (G j j)) (Finset.mem_univ i)
      linarith [neg_abs_le (G i i)]
    · rw [shift_apply_ne _ _ hij]
      exact h i j hij
  have hExp := exp_nonneg_entrywise (G := s • shift G (-α))
    (fun i j => mul_nonneg hs (hG i j))
  rw [exp_shift] at hExp
  intro i j
  exact nonneg_of_mul_nonneg_right (hExp i j) (Real.exp_pos _)

theorem flow_metzler_nonneg {G : Mat ι ι} (h : Metzler G) {v : ι → ℝ}
    (hv : ∀ i, 0 ≤ v i) {s : ℝ} (hs : 0 ≤ s) (i : ι) :
    0 ≤ flow G v s i :=
  Finset.sum_nonneg fun j _ => mul_nonneg (exp_metzler_nonneg h hs i j) (hv j)

theorem exp_intertwine (G : Mat ι ι) (H : Mat κ κ) (P : Mat κ ι)
    (h : P * G = H * P) (s : ℝ) :
    P * exp (s • G) = exp (s • H) * P := by
  have hm (m : ℕ) : P * (s • G)^m = (s • H)^m * P := by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [pow_succ, ← Matrix.mul_assoc, ih, Matrix.mul_assoc, Matrix.mul_smul, h,
        ← Matrix.smul_mul, ← Matrix.mul_assoc, ← pow_succ]
  let L : Mat ι ι →L[ℝ] Mat κ ι :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => P * M, map_add' := Matrix.mul_add _, map_smul' := Matrix.mul_smul _ }
  let R : Mat κ κ →L[ℝ] Mat κ ι :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M * P, map_add' := fun A B => Matrix.add_mul A B P
        map_smul' := fun c M => Matrix.smul_mul c M P }
  have hl := L.hasSum (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (s • G))
  have hr := R.hasSum (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (s • H))
  apply hl.unique (hr.congr_fun fun m => ?_)
  dsimp [L, R]
  rw [Matrix.mul_smul, Matrix.smul_mul, hm]

theorem flow_intertwine (G : Mat ι ι) (H : Mat κ κ) (P : Mat κ ι)
    (h : P * G = H * P) (v : ι → ℝ) (s : ℝ) :
    P *ᵥ flow G v s = flow H (P *ᵥ v) s := by
  simp only [flow, Matrix.mulVec_mulVec, exp_intertwine _ _ _ h]

theorem hasDerivAt_expMat (G : Mat ι ι) (s : ℝ) :
    HasDerivAt (fun u : ℝ => exp (u • G)) (exp (s • G) * G) s :=
  hasDerivAt_exp_smul_const G s

theorem entry_deriv {F : ℝ → Mat ι κ} {F' : Mat ι κ} {s : ℝ}
    (h : HasDerivAt F F' s) (i : ι) (j : κ) :
    HasDerivAt (fun u => F u i j) (F' i j) s := by
  convert ((entryCLM i j).hasFDerivAt.comp_hasDerivAt s h) using 1 <;> rfl

theorem hasDerivAt_flow (G : Mat ι ι) (v : ι → ℝ) (s : ℝ) (i : ι) :
    HasDerivAt (fun u => flow G v u i) ((G *ᵥ flow G v s) i) s := by
  have hder := hasDerivAt_expMat G s
  have hcomm : Commute (exp (s • G)) G := ((Commute.refl G).smul_left s).exp_left
  rw [hcomm.eq] at hder
  convert HasDerivAt.fun_sum (u := Finset.univ) (fun j _ =>
    (entry_deriv hder i j).mul_const (v j)) using 1
  · rfl
  · exact (congrFun (Matrix.mulVec_mulVec v G (exp (s • G))) i)

/-- Positivity of a supersolution, proved with the backward exponential integrating factor. -/
theorem ode_nonneg (G : Mat ι ι) (hG : Metzler G)
    (x x' : ℝ → ι → ℝ) (dx : ∀ s i, HasDerivAt (fun u => x u i) (x' s i) s)
    (init : ∀ i, 0 ≤ x 0 i) {t : ℝ} (ht : 0 ≤ t)
    (rhs : ∀ s ∈ Icc 0 t, ∀ i, 0 ≤ (x' s - G *ᵥ x s) i) :
    ∀ i, 0 ≤ x t i := by
  intro i
  let y (s : ℝ) := flow G (x s) (t - s) i
  have dy (s : ℝ) : HasDerivAt y (flow G (x' s - G *ᵥ x s) (t-s) i) s := by
    have hh : HasDerivAt (fun u : ℝ => t-u) (-1) s := by
      convert (hasDerivAt_id s).const_sub t using 1 <;> rfl
    have hentry (j : ι) :=
      (entry_deriv (hasDerivAt_expMat G (t-s)) i j).comp s hh
    convert HasDerivAt.fun_sum (u := Finset.univ)
      (fun j _ => (hentry j).mul (dx s j)) using 1
    · rfl
    · simp only [flow, Matrix.mulVec_sub, Pi.sub_apply]
      rw [Matrix.mulVec_mulVec]
      simp only [Matrix.mulVec, dotProduct, Function.comp_apply, mul_neg, mul_one,
        neg_mul, Finset.sum_add_distrib, Finset.sum_neg_distrib]
      abel
  have hmono : MonotoneOn y (Icc 0 t) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    · exact fun s _ => (dy s).continuousAt.continuousWithinAt
    · exact fun s _ => (dy s).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [(dy s).deriv]
      exact flow_metzler_nonneg hG (rhs s (interior_subset hs)) (sub_nonneg.mpr
        (interior_subset (s := Icc 0 t) hs).2) i
  have h0 : 0 ≤ y 0 := by
    dsimp [y]
    exact flow_metzler_nonneg hG init (by simpa using ht) i
  have ht0 := hmono (left_mem_Icc.mpr ht) (right_mem_Icc.mpr ht) ht
  exact le_trans h0 (by simpa [y] using ht0)

end

end LanczosExp
