import Theory.Compress
import Theory.Krylov

/-! Exact functional calculus for a rank-one projection, and the lower example. -/

namespace LanczosExp

open Matrix NormedSpace Set Submodule InnerProductSpace
open scoped Matrix InnerProductSpace

set_option linter.unusedSectionVars false

section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem sqNorm_eq_euclidean (v : ι → ℝ) : sqNorm v = ‖liftVec v‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
  rfl

theorem flow_eigen (G : Mat ι ι) (v : ι → ℝ) (mu t : ℝ) (h : G *ᵥ v = mu • v) :
    flow G v t = Real.exp (t*mu) • v := by
  let P : Mat ι Unit := Matrix.of fun i _ => v i
  have hP : P * (mu • (1 : Mat Unit Unit)) = G * P := by
    rw [Matrix.mul_smul, Matrix.mul_one]
    ext i j
    exact (congrFun h i).symm
  have hp (a : ℝ) : P *ᵥ (fun _ => a) = a • v := by
    ext i
    simp [P, Matrix.mulVec_apply_eq_sum, mul_comm]
  have h₁ := flow_intertwine (mu • (1 : Mat Unit Unit)) G P hP (fun _ => (1 : ℝ)) t
  rw [hp, one_smul] at h₁
  rw [← h₁, flow, smul_smul, exp_scalar, Matrix.smul_mulVec, Matrix.one_mulVec,
    Matrix.mulVec_smul, hp, one_smul]

noncomputable def rankOne (w : ι → ℝ) : Mat ι ι := vecMulVec w w

theorem rankOne_mulVec (w v : ι → ℝ) : rankOne w *ᵥ v = (w ⬝ᵥ v) • w := by
  ext i
  simp only [rankOne, Matrix.mulVec_apply_eq_sum, Matrix.vecMulVec_apply, Pi.smul_apply,
    smul_eq_mul, dotProduct, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem rankOne_herm (w : ι → ℝ) : (rankOne w).IsHermitian := by
  ext i j
  simp [rankOne, Matrix.vecMulVec_apply, Matrix.conjTranspose_apply, star_trivial, mul_comm]

theorem rankOne_psd (w : ι → ℝ) : (rankOne w).PosSemidef := by
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (rankOne_herm w) (fun v => ?_)
  rw [rankOne_mulVec, star_trivial, dotProduct_smul, dotProduct_comm v w]
  exact mul_self_nonneg _

theorem rankOne_idem (w : ι → ℝ) (hw : sqNorm w = 1) : rankOne w * rankOne w = rankOne w := by
  apply Matrix.mulVec_injective
  funext v
  rw [← Matrix.mulVec_mulVec, rankOne_mulVec _ v, Matrix.mulVec_smul, rankOne_mulVec _ w]
  rw [show w ⬝ᵥ w = 1 from hw, one_smul]

theorem rankOne_flow (w : ι → ℝ) (hw : sqNorm w = 1) (b : ι → ℝ) (t : ℝ) :
    flow (-rankOne w) b t = b + (Real.exp (-t) - 1) • (rankOne w *ᵥ b) := by
  let u := rankOne w *ᵥ b
  let v := b - u
  have hu : (-rankOne w) *ᵥ u = (-1 : ℝ) • u := by
    rw [Matrix.neg_mulVec, neg_one_smul]
    change -(rankOne w *ᵥ rankOne w *ᵥ b) = _
    rw [Matrix.mulVec_mulVec, rankOne_idem _ hw]
  have hv : (-rankOne w) *ᵥ v = (0 : ℝ) • v := by
    dsimp [v, u]
    rw [Matrix.mulVec_sub, Matrix.neg_mulVec, Matrix.neg_mulVec, Matrix.mulVec_mulVec,
      rankOne_idem _ hw, sub_self, zero_smul]
  calc flow (-rankOne w) b t = flow (-rankOne w) (v + u) t := by simp [v]
    _ = flow (-rankOne w) v t + flow (-rankOne w) u t := by simp [flow, Matrix.mulVec_add]
    _ = _ := by
      rw [flow_eigen _ v 0 t hv, flow_eigen _ u (-1) t hu]
      simp only [mul_zero, Real.exp_zero, one_smul, mul_neg, mul_one, sub_smul, v, u]
      abel

theorem rankOne_norm (w : ι → ℝ) (hw : sqNorm w = 1) : spectralNorm (rankOne w) = 1 := by
  have hu : ‖liftVec w‖ = 1 := by
    rw [sqNorm_eq_euclidean] at hw
    nlinarith [norm_nonneg (liftVec w)]
  let T := (op (rankOne w)).toContinuousLinearMap
  have he (y : Eu ι) : T y = ⟪liftVec w, y⟫_ℝ • liftVec w := by
    change liftVec (rankOne w *ᵥ y.ofLp) = _
    simp only [rankOne_mulVec, EuclideanSpace.inner_eq_star_dotProduct,
      star_trivial, dotProduct_comm, WithLp.toLp_smul]
  change ‖T‖ = 1
  apply le_antisymm
  · apply T.opNorm_le_bound zero_le_one
    intro x
    rw [he, norm_smul, hu, mul_one, one_mul]
    simpa only [hu, one_mul, Real.norm_eq_abs] using abs_real_inner_le_norm (liftVec w) x
  · have hs := T.le_opNorm (liftVec w)
    rw [he, real_inner_self_eq_norm_sq, hu] at hs
    simpa only [one_pow, one_smul, hu, mul_one] using hs

end

noncomputable def oneColumn : Mat (Fin 2) Unit := Matrix.of fun i _ => e (0 : Fin 2) i

theorem oneColumn_isometry : oneColumnᵀ * oneColumn = 1 := by
  ext u v
  cases u
  cases v
  simp [oneColumn, Matrix.mul_apply, Fin.sum_univ_two, e]

@[simp] theorem oneColumn_mulVec (v : Unit → ℝ) :
    oneColumn *ᵥ v = v () • e (0 : Fin 2) := by
  ext i
  simp [oneColumn, Matrix.mulVec_apply_eq_sum, mul_comm]

theorem rank_lower_aux (z : ℝ) (hz : 0 < z) :
    ∃ (A : Mat (Fin 2) (Fin 2)) (V : Mat (Fin 2) Unit) (y : Fin 2 → ℝ),
      A.PosSemidef ∧ spectralNorm A = 1 ∧ Vᵀ * V = 1 ∧
      LinearMap.range (op V) = krylov A (e 0) 1 ∧ liftVec y ∈ krylov A (e 0) 1 ∧
      (let u := flow (-A) (e 0) z
       0 < sqNorm (u-y) ∧
       (∀ y' : Fin 2 → ℝ, liftVec y' ∈ krylov A (e 0) 1 →
         sqNorm (u-y) ≤ sqNorm (u-y')) ∧
       (1+z) * sqNorm (u-y) ≤ 25 * sqNorm (u - compression (-A) (e 0) V z)) := by
  let θ : ℝ := 1 / max 4 z
  have hθ : 0 < θ := one_div_pos.mpr (lt_of_lt_of_le (by norm_num : (0:ℝ)<4) (le_max_left _ _))
  have hθ' : θ ≤ 1/4 := one_div_le_one_div_of_le (by norm_num) (le_max_left _ _)
  have hsqrt1 : Real.sqrt θ ^ 2 = θ := Real.sq_sqrt hθ.le
  have hsqrt2 : Real.sqrt (1-θ) ^ 2 = 1-θ := Real.sq_sqrt (by linarith)
  let w : Fin 2 → ℝ := ![Real.sqrt θ, Real.sqrt (1-θ)]
  have hw : sqNorm w = 1 := by
    simp only [sqNorm, dotProduct, Fin.sum_univ_two]
    change Real.sqrt θ * Real.sqrt θ + Real.sqrt (1-θ)*Real.sqrt (1-θ) = 1
    rw [← pow_two, ← pow_two, hsqrt1, hsqrt2]
    ring
  let A := rankOne w
  let V := oneColumn
  let u := flow (-A) (e 0) z
  let y := u 0 • e (0 : Fin 2)
  have hV : Vᵀ * V = 1 := oneColumn_isometry
  have hK : LinearMap.range (op V) = krylov A (e 0) 1 := by
    have hi : Iio (1:ℕ) = {0} := by ext i; simp
    rw [op_range, krylov, hi, Set.image_singleton, powers_zero]
    congr 1
    ext v
    constructor
    · rintro ⟨j,rfl⟩
      cases j
      rfl
    · intro hv
      exact ⟨(), hv.symm⟩
  have hy : liftVec y ∈ krylov A (e 0) 1 := by
    rw [← hK]
    exact ⟨liftVec (fun _ => u 0), by simp [V, y]⟩
  refine ⟨A, V, y, rankOne_psd w, rankOne_norm _ hw, hV, hK, hy, ?_⟩
  change 0 < sqNorm (u-y) ∧ _ ∧ _
  have hY : u = e (0 : Fin 2) + (Real.exp (-z)-1) • (A *ᵥ e (0 : Fin 2)) :=
    rankOne_flow w hw _ z
  have hY0 : u 0 = 1 + (Real.exp (-z) - 1) * θ := by
    rw [hY]
    simp only [Pi.add_apply, e_apply_self, Pi.smul_apply, smul_eq_mul]
    change _ + _ * (A *ᵥ Pi.single 0 1) 0 = _
    rw [Matrix.mulVec_single_one]
    change 1 + (Real.exp (-z)-1) * (Real.sqrt θ * Real.sqrt θ) = _
    rw [← pow_two, hsqrt1]
  have hY1 : u 1 = (Real.exp (-z)-1) * (Real.sqrt (1-θ)*Real.sqrt θ) := by
    rw [hY]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, e_apply_ne (by decide : (1:Fin 2) ≠ 0),
      zero_add]
    change _ * (A *ᵥ Pi.single 0 1) 1 = _
    rw [Matrix.mulVec_single_one]
    rfl
  have hbest : sqNorm (u-y) = (u 1)^2 := by
    simp [sqNorm, dotProduct, Fin.sum_univ_two, y, e, pow_two]
  have he : Real.exp (-z) < 1 := Real.exp_lt_one_iff.mpr (neg_neg_of_pos hz)
  have hne : u 1 ≠ 0 := by
    rw [hY1]
    exact mul_ne_zero (sub_ne_zero.mpr he.ne) (mul_ne_zero
      (Real.sqrt_pos_of_pos (by linarith)).ne' (Real.sqrt_pos_of_pos hθ).ne')
  have hmin (v : Fin 2 → ℝ) (hv : liftVec v ∈ krylov A (e 0) 1) :
      sqNorm (u-y) ≤ sqNorm (u-v) := by
    rw [← hK] at hv
    obtain ⟨v', hv'⟩ := hv
    have hV' : V *ᵥ v'.ofLp = v := congrArg WithLp.ofLp hv'
    have hv1 : v 1 = 0 := by rw [← hV', show V = oneColumn from rfl, oneColumn_mulVec]; simp [e]
    rw [hbest]
    simpa only [Pi.sub_apply, hv1, sub_zero] using sqNorm_ge (u-v) (1 : Fin 2)
  refine ⟨hbest.symm ▸ sq_pos_of_ne_zero hne, hmin, ?_⟩
  let a := compression (-A) (e 0) V z
  have ha : liftVec a ∈ krylov A (e 0) 1 := by
    rw [← hK]
    exact ⟨liftVec (flow (Vᵀ * (-A) * V) (Vᵀ *ᵥ e 0) z), rfl⟩
  change (1+z)*sqNorm (u-y) ≤ 25*sqNorm (u-a)
  by_cases h4 : 4 ≤ z
  · have hθz : θ = 1/z := by simp [θ, max_eq_right h4]
    have hcomp : Vᵀ * (-A) * V = (-θ) • (1 : Mat Unit Unit) := by
      ext i j
      cases i
      cases j
      simp only [Matrix.mul_neg, Matrix.neg_mul, Matrix.neg_apply, Matrix.smul_apply,
        Matrix.one_apply_eq, smul_eq_mul, mul_one, neg_inj]
      simp [V, oneColumn, Matrix.mul_apply, Matrix.transpose_apply, A, rankOne,
        Matrix.vecMulVec_apply, Fin.sum_univ_two, e, w, ← pow_two, hsqrt1]
    have hvb : Vᵀ *ᵥ e 0 = fun _ => 1 := by
      ext j
      simp [V, oneColumn, Matrix.mulVec_apply_eq_sum, Fin.sum_univ_two, e]
    have ha0 : a 0 = Real.exp (-1) := by
      have hzθ : z * -θ = -1 := by rw [hθz]; field_simp
      change (V *ᵥ flow (Vᵀ * (-A) * V) (Vᵀ *ᵥ e 0) z) 0 = _
      rw [hcomp, hvb, flow, smul_smul, hzθ, exp_scalar, Matrix.smul_mulVec, Matrix.one_mulVec]
      change (oneColumn *ᵥ _) 0 = _
      rw [oneColumn_mulVec]
      simp
    have hsmall : Real.exp (-1) ≤ 1/2 := by
      rw [Real.exp_neg]
      have hh : (2:ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
      exact inv_le_comm₀ (Real.exp_pos _) (by norm_num) |>.mpr (by norm_num; exact hh)
    have hu0 : 3/4 ≤ u 0 := by nlinarith only [hY0, hθ', mul_nonneg (Real.exp_pos (-z)).le hθ.le]
    have hA0 : 1/4 ≤ u 0-a 0 := by linarith
    have hC : 1/16 ≤ sqNorm (u-a) :=
      (show (1:ℝ)/16 ≤ (u 0-a 0)^2 by nlinarith).trans (sqNorm_ge (u-a) 0)
    have hTail : sqNorm (u-y) ≤ θ := by
      rw [hbest, hY1, mul_pow, mul_pow, hsqrt1, hsqrt2]
      have hn : 0 ≤ (Real.exp (-z)-1)^2 := sq_nonneg _
      have hb : (Real.exp (-z)-1)^2 ≤ 1 := by
        nlinarith [Real.exp_pos (-z), mul_nonneg (Real.exp_pos (-z)).le (sub_nonneg.mpr he.le)]
      calc _ ≤ 1 * ((1-θ)*θ) := mul_le_mul_of_nonneg_right hb (by nlinarith)
        _ ≤ _ := by nlinarith
    calc (1+z)*sqNorm (u-y) ≤ (1+z)*θ := mul_le_mul_of_nonneg_left hTail (by positivity)
      _ ≤ 5/4 := by rw [hθz]; field_simp; linarith
      _ ≤ _ := by linarith
  · have ht : 1+z ≤ 25 := by linarith
    exact (mul_le_mul_of_nonneg_right ht (sqNorm_nonneg _)).trans
      (mul_le_mul_of_nonneg_left (hmin a ha) (by norm_num))

end LanczosExp
