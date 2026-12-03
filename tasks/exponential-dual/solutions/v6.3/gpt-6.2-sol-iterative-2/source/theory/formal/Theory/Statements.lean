import Theory.SharpDefinition

open scoped Matrix

namespace LanczosExp

/-- R1, at every comparator in the same Krylov space; equivalently at its
best approximation. The signed frame is the exact orthogonal Lanczos basis,
extended past breakdown, and the statement also asserts its existence. -/
theorem same_time {n : ℕ} (A : Mat (Fin (n+1))) (b : Fin (n+1) → ℝ)
    (t : ℝ) (k : ℕ) (hA : A.PosSemidef) (ht : 0 < t) (hk : 0 < k) (hk' : k ≤ n+1) :
    (∃ U, SignedFrame A b t U) ∧
    ∀ U, SignedFrame A b t U → ∀ w ∈ krylov A b k,
      norm2 (flow A (-t) *ᵥ b - approx A U b t k) ≤
        Real.sqrt (1+3*(t*opNorm A)) * norm2 (flow A (-t) *ᵥ b - w) ∧
      norm2 (flow A (-t) *ᵥ b - approx A U b t k) ≤
        Real.sqrt (1+(k:ℝ)+t*opNorm A) * norm2 (flow A (-t) *ᵥ b - w) := by
  sorry

/-- R2, a matching uniform lower bound at k = t = 1.
The comparator is minimizing, and the denominator is positive. -/
theorem matching_lower (S : ℝ) (hS : 0 < S) :
    (twoPoint S).PosSemidef ∧ opNorm (twoPoint S) = S ∧
    ∃ b w : Fin 2 → ℝ,
      norm2 b = 1 ∧ w ∈ krylov (twoPoint S) b 1 ∧
      (∀ z ∈ krylov (twoPoint S) b 1,
        norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ≤ norm2 (flow (twoPoint S) (-1) *ᵥ b - z)) ∧
      0 < norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ∧
      (1 - Real.exp (-(1/2 : ℝ))) * Real.sqrt (1+S) * norm2 (flow (twoPoint S) (-1) *ᵥ b - w) ≤
        norm2 (flow (twoPoint S) (-1) *ᵥ b - oneStep (twoPoint S) b) := by
  sorry

end LanczosExp
