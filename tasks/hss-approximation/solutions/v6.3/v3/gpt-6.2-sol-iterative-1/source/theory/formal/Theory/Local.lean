import Theory.Algebra

open scoped BigOperators Matrix

namespace HSSApprox

theorem complement_proj {a : Type*} [Fintype a] [DecidableEq a] (P : RMat a a)
    (hP : IsOrthProj P) : IsOrthProj (1-P) := by
  constructor
  · simp only [Matrix.transpose_sub, Matrix.transpose_one, hP.1]
  · simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hP.2, sub_self, sub_zero]

theorem sq_sub_le_twice {a b : Type*} [Fintype a] [Fintype b] (A B : RMat a b) :
    frobSq (A-B) ≤ 2*frobSq A+2*frobSq B := by
  calc
    _ ≤ ∑ i, ∑ j, (2*(A i j)^2+2*(B i j)^2) := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro j _
      simp only [Matrix.sub_apply]
      nlinarith [sq_nonneg (A i j + B i j)]
    _ = _ := by simp only [Finset.sum_add_distrib, ← Finset.mul_sum, frobSq]

theorem sq_add_le_twice {a b : Type*} [Fintype a] [Fintype b] (A B : RMat a b) :
    frobSq (A+B) ≤ 2*frobSq A+2*frobSq B := by
  calc
    _ ≤ ∑ i, ∑ j, (2*(A i j)^2+2*(B i j)^2) := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro j _
      simp only [Matrix.add_apply]
      nlinarith [sq_nonneg (A i j - B i j)]
    _ = _ := by simp only [Finset.sum_add_distrib, ← Finset.mul_sum, frobSq]

/-- Deterministic part of the comparison before averaging (3).
`J` is the right inverse on the comparator's row space; it
need not be an inverse on other directions. -/
theorem local_comparison {a b w : Type*} [Fintype a] [DecidableEq a] [Fintype b] [Fintype w]
    (D K : RMat a b) (S : RMat b w) (P : RMat a a) (J : RMat w b)
    (α : ℝ) (ha : 0 ≤ α) (hP : IsOrthProj P)
    (hfit : frobSq (((1-P)*D)*S) ≤ frobSq ((D-K)*S))
    (hJ : (K*S)*J = K)
    (hop : ∀ X : RMat a w, frobSq (X*J) ≤ α*frobSq X) :
    frobSq ((1-P)*D) ≤ 2*frobSq (D-K)+8*α*frobSq ((D-K)*S) := by
  let Q := 1-P
  let R := D-K
  have hp := complement_proj P hP
  have heq : (Q*K)*S = (Q*D)*S - (Q*R)*S := by
    rw [← Matrix.sub_mul, ← Matrix.mul_sub, show D-R = K by simp [R]]
  have hr : frobSq ((Q*R)*S) ≤ frobSq (R*S) := by
    rw [Matrix.mul_assoc]
    exact left_proj_contract Q hp _
  have hks : frobSq ((Q*K)*S) ≤ 4*frobSq (R*S) := by
    rw [heq]
    have h1 := sq_sub_le_twice ((Q*D)*S) ((Q*R)*S)
    change frobSq ((Q*D)*S) ≤ frobSq (R*S) at hfit
    linarith
  have hk : frobSq (Q*K) ≤ 4*α*frobSq (R*S) := by
    have h := hop ((Q*K)*S)
    rw [Matrix.mul_assoc Q K S, Matrix.mul_assoc Q (K*S) J, hJ] at h
    calc
      _ ≤ α*frobSq (Q*(K*S)) := h
      _ ≤ _ := by
        rw [← Matrix.mul_assoc]
        simpa only [mul_left_comm (4:ℝ) α, mul_assoc] using mul_le_mul_of_nonneg_left hks ha
  have hl : Q*D = Q*R+Q*K := by
    rw [← Matrix.mul_add, show R+K=D by simp [R]]
  change frobSq (Q*D) ≤ 2*frobSq R+8*α*frobSq (R*S)
  rw [hl]
  have h1 := sq_add_le_twice (Q*R) (Q*K)
  linarith [left_proj_contract Q hp R]

end HSSApprox
