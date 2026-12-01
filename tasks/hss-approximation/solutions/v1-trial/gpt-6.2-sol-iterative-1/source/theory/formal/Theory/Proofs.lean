import Theory.Gap
import Theory.GreedyPath

namespace HSSApprox

/-- Theorem 1 of THEORY.md, with depth `L = m+1`. -/
theorem greedy_depth_obstruction (m k : ℕ) (hk : 1 ≤ k) (t : ℝ) (ht : 0 < t) (ht' : t < 1) :
    let A := state m k 0 t
    let C := competitor m k t
    HSS m k C ∧ frobSq (A - C) = (k : ℝ) ∧
      0 < (k : ℝ) * t^2 ∧
      (∀ D, HSS m k D → (k : ℝ) * t^2 ≤ frobSq (A - D)) ∧
      (∃ B, Greedy k (blocks m k) 0 (m+1) A B) ∧
      (∀ B, Greedy k (blocks m k) 0 (m+1) A B →
        frobSq (A - B) = (2 * (m : ℝ) + 1) * k * t^2) := by
  dsimp only
  have hk' : 0 < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
  have gr := greedy_suffix m k t ht ht' (m+1) 0 (by omega)
  refine ⟨competitor_hss m k t, competitor_error m k t, mul_pos hk' (pow_pos ht 2),
    optimum_floor m k t ht.le ht'.le, ⟨_, (gr (anchorMatrix m k t)).mpr rfl⟩, ?_⟩
  intro B hB
  rw [(gr B).mp hB]
  exact anchor_error m k t

end HSSApprox
