import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Data.Nat.Choose.Vandermonde
import Mathlib.Tactic.Ring

namespace Cubature

open scoped BigOperators Matrix

/-- Leading rows on any consecutive interval of Pascal columns. This yields
the third-coordinate prefix rank when the two ends of the index are fixed. -/
def pascalBlock (R : Type*) [CommRing R] (a c : ℕ) : Matrix (Fin c) (Fin c) R :=
  fun i j => ((a+(j : ℕ)).choose (i : ℕ) : ℕ)

private def pascalLower (R : Type*) [CommRing R] (a c : ℕ) : Matrix (Fin c) (Fin c) R :=
  fun i j => if (j : ℕ) ≤ (i : ℕ) then (a.choose ((i : ℕ)-(j : ℕ)) : ℕ) else 0

private def pascalUpper (R : Type*) [CommRing R] (c : ℕ) : Matrix (Fin c) (Fin c) R :=
  fun i j => ((j : ℕ).choose (i : ℕ) : ℕ)

theorem pascal_det_one (R : Type*) [CommRing R] (a c : ℕ) :
    (pascalBlock R a c).det = 1 := by
  classical
  let L := pascalLower R a c
  let U := pascalUpper R c
  have hL : L.IsLowerTriangular := by
    intro i j hij
    change (if (j : ℕ) ≤ (i : ℕ) then (a.choose ((i : ℕ)-(j : ℕ)) : R) else 0) = 0
    have ht : (i : ℕ) < (j : ℕ) := hij
    simp [not_le_of_gt ht]
  have hU : U.IsUpperTriangular := by
    intro i j hij
    change ((j : ℕ).choose (i : ℕ) : R) = 0
    have ht : (j : ℕ) < (i : ℕ) := hij
    simp [Nat.choose_eq_zero_of_lt ht]
  have hmul : pascalBlock R a c = L*U := by
    ext i j
    rw [Matrix.mul_apply]
    let f : ℕ → R := fun x =>
      (if x ≤ (i : ℕ) then (a.choose ((i : ℕ)-x) : R) else 0) *
        ((j : ℕ).choose x : R)
    change (((a+(j : ℕ)).choose (i : ℕ)) : R) = ∑ t : Fin c, f t
    rw [Fin.sum_univ_eq_sum_range]
    have hs : Finset.range ((i : ℕ)+1) ⊆ Finset.range c :=
      Finset.range_mono (Nat.succ_le_of_lt i.isLt)
    have hi : (∑ d ∈ Finset.range ((i : ℕ)+1), f d) = ∑ d ∈ Finset.range c, f d :=
      Finset.sum_subset hs (by
        intro t _ ht
        have hlt : ¬t ≤ (i : ℕ) := by simpa [Finset.mem_range, Nat.lt_succ_iff] using ht
        simp [f,hlt])
    rw [← hi, Nat.add_comm a, Nat.add_choose_eq,
      Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
    push_cast
    apply Finset.sum_congr rfl
    intro b hb
    have hbi : b ≤ (i : ℕ) := Nat.le_of_lt_succ (Finset.mem_range.mp hb)
    simp [f,hbi,mul_comm]
  rw [hmul, Matrix.det_mul, Matrix.det_of_isLowerTriangular L hL, Matrix.det_of_isUpperTriangular hU]
  simp [L,U,pascalLower,pascalUpper]

end Cubature
