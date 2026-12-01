import Theory.Definitions

namespace LanczosExp

open Matrix
open scoped Matrix

/-- `sqNorm` is the square of the Euclidean norm. The comparison holds for
every Krylov vector, hence for the best polynomial action of degree `< k`. -/
theorem exp_krylov_fixed_time {ι κ : Type*}
    [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]
    (A : Mat ι ι) (b : ι → ℝ) (k : ℕ) (t : ℝ)
    (hk : 0 < k) (ht : 0 ≤ t) (hA : A.PosSemidef)
    (V : Mat ι κ) (hV : Vᵀ * V = 1) (hVk : LinearMap.range (op V) = krylov A b k)
    (y : ι → ℝ) (hy : liftVec y ∈ krylov A b k) :
    sqNorm (flow (-A) b t - compression (-A) b V t) ≤
      (2 + 2*t*spectralNorm A) * sqNorm (flow (-A) b t - y) := by
  sorry

/-- For every `z = t ‖A‖₂ > 0`, a two-dimensional, one-step instance
gives a ratio at least `sqrt (1+z) / 5`, in squared form. -/
theorem exp_krylov_uniform_lower (z : ℝ) (hz : 0 < z) :
    ∃ (A : Mat (Fin 2) (Fin 2)) (V : Mat (Fin 2) Unit) (y : Fin 2 → ℝ),
      A.PosSemidef ∧ spectralNorm A = 1 ∧ Vᵀ * V = 1 ∧
      LinearMap.range (op V) = krylov A (e 0) 1 ∧ liftVec y ∈ krylov A (e 0) 1 ∧
      (let u := flow (-A) (e 0) z
       0 < sqNorm (u-y) ∧
       (∀ y' : Fin 2 → ℝ, liftVec y' ∈ krylov A (e 0) 1 →
         sqNorm (u-y) ≤ sqNorm (u-y')) ∧
       (1+z) * sqNorm (u-y) ≤ 25 * sqNorm (u - compression (-A) (e 0) V z)) := by
  sorry

end LanczosExp
