import Theory.Reduce
import Theory.RankOne

namespace LanczosExp

open Matrix
open scoped Matrix

theorem exp_krylov_fixed_time {ι κ : Type*}
    [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]
    (A : Mat ι ι) (b : ι → ℝ) (k : ℕ) (t : ℝ)
    (hk : 0 < k) (ht : 0 ≤ t) (hA : A.PosSemidef)
    (V : Mat ι κ) (hV : Vᵀ * V = 1) (hVk : LinearMap.range (op V) = krylov A b k)
    (y : ι → ℝ) (hy : liftVec y ∈ krylov A b k) :
    sqNorm (flow (-A) b t - compression (-A) b V t) ≤
      (2 + 2*t*spectralNorm A) * sqNorm (flow (-A) b t - y) := by
  have hEig (j : ι) : hA.isHermitian.eigenvalues j ≤ spectralNorm A := by
    let v := hA.isHermitian.eigenvectorBasis j
    have h := (op A).toContinuousLinearMap.le_opNorm v
    change ‖liftVec (A *ᵥ v.ofLp)‖ ≤ spectralNorm A * ‖v‖ at h
    change ‖liftVec (A *ᵥ (hA.isHermitian.eigenvectorBasis j).ofLp)‖ ≤
      spectralNorm A * ‖hA.isHermitian.eigenvectorBasis j‖ at h
    rw [hA.isHermitian.mulVec_eigenvectorBasis j] at h
    have hn : ‖hA.isHermitian.eigenvectorBasis j‖ = 1 :=
      hA.isHermitian.eigenvectorBasis.orthonormal.1 j
    simp only [WithLp.toLp_smul, WithLp.toLp_ofLp, norm_smul, Real.norm_eq_abs, hn, mul_one] at h
    exact (le_abs_self _).trans h
  have hBound : (spectralNorm A • (1 : Mat ι ι) - A).PosSemidef := by
    have hh := neg_shift_psd hA.isHermitian hEig
    simpa only [shift, neg_sub] using hh
  exact fixed_time_aux A b k t (spectralNorm A) hk ht (norm_nonneg _) hA hBound V hV hVk y hy

theorem exp_krylov_uniform_lower (z : ℝ) (hz : 0 < z) :
    ∃ (A : Mat (Fin 2) (Fin 2)) (V : Mat (Fin 2) Unit) (y : Fin 2 → ℝ),
      A.PosSemidef ∧ spectralNorm A = 1 ∧ Vᵀ * V = 1 ∧
      LinearMap.range (op V) = krylov A (e 0) 1 ∧ liftVec y ∈ krylov A (e 0) 1 ∧
      (let u := flow (-A) (e 0) z
       0 < sqNorm (u-y) ∧
       (∀ y' : Fin 2 → ℝ, liftVec y' ∈ krylov A (e 0) 1 →
         sqNorm (u-y) ≤ sqNorm (u-y')) ∧
       (1+z) * sqNorm (u-y) ≤ 25 * sqNorm (u - compression (-A) (e 0) V z)) := by
  exact rank_lower_aux z hz

end LanczosExp
