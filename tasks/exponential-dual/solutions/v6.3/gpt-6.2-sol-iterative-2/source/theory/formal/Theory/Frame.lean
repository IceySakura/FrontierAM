import Theory.Transport
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection

open Matrix WithLp
open scoped Matrix

namespace LanczosExp
noncomputable section

private def firstVec (n : ℕ) : Fin (n+1) → ℝ := Pi.single 0 1

private lemma front_rotation {n : ℕ} (b : Fin (n+1) → ℝ) :
    ∃ P : Mat (Fin (n+1)), Pᵀ * P = 1 ∧ P * Pᵀ = 1 ∧
      Pᵀ *ᵥ b = norm2 b • firstVec n := by
  let e := EuclideanSpace.basisFun (Fin (n+1)) ℝ
  let x : EuclideanSpace ℝ (Fin (n+1)) := toLp 2 b
  let y : EuclideanSpace ℝ (Fin (n+1)) := norm2 b • PiLp.single 2 0 (1 : ℝ)
  have hy : ‖y‖ = ‖x‖ := by
    rw [show ‖x‖ = norm2 b from (norm2_lp b).symm]
    dsimp only [y]
    rw [norm_smul, PiLp.norm_single, norm_one, mul_one,
      Real.norm_of_nonneg (show 0 ≤ norm2 b from Real.sqrt_nonneg _)]
  let f := (ℝ ∙ (y-x))ᗮ.reflection
  let P : Mat (Fin (n+1)) := f.toMatrix e.toBasis e.toBasis
  have hp : P ∈ Matrix.unitaryGroup (Fin (n+1)) ℝ := f.toMatrix_mem_unitaryGroup e e
  have hl : Pᵀ * P = 1 := by
    simpa [Matrix.star_eq_conjTranspose] using Matrix.mem_unitaryGroup_iff'.mp hp
  have hr : P * Pᵀ = 1 := by
    simpa [Matrix.star_eq_conjTranspose] using Matrix.mem_unitaryGroup_iff.mp hp
  have hfy : f y = x := Submodule.reflection_sub hy
  have he := LinearMap.toMatrix_mulVec_repr e.toBasis e.toBasis (f : _ →ₗ[ℝ] _) y
  have hpy : P *ᵥ (norm2 b • firstVec n) = b := by
    have hrepr (v : EuclideanSpace ℝ (Fin (n+1))) :
        (e.toBasis.repr v : Fin (n+1) → ℝ) = v.ofLp := by
      funext i
      change e.repr v i = v.ofLp i
      simp [e, EuclideanSpace.basisFun_repr]
    change P *ᵥ (e.toBasis.repr y : Fin (n+1) → ℝ) =
      (e.toBasis.repr (f y) : Fin (n+1) → ℝ) at he
    rw [hfy, hrepr, hrepr] at he
    exact he
  refine ⟨P, hl, hr, ?_⟩
  calc
    Pᵀ *ᵥ b = Pᵀ *ᵥ (P *ᵥ (norm2 b • firstVec n)) := congrArg (fun v => Pᵀ *ᵥ v) hpy.symm
    _ = _ := by rw [Matrix.mulVec_mulVec, hl, Matrix.one_mulVec]

private def pad {m : ℕ} (Q : Mat (Fin m)) : Mat (Fin (m+1)) :=
  Matrix.of fun i j => Fin.cases (Fin.cases 1 (fun _ => 0) j)
    (fun a => Fin.cases 0 (fun b => Q a b) j) i

@[simp] private lemma pad00 {m : ℕ} (Q : Mat (Fin m)) : pad Q 0 0 = 1 := rfl
@[simp] private lemma pad0s {m : ℕ} (Q : Mat (Fin m)) (j : Fin m) : pad Q 0 j.succ = 0 := rfl
@[simp] private lemma pads0 {m : ℕ} (Q : Mat (Fin m)) (i : Fin m) : pad Q i.succ 0 = 0 := rfl
@[simp] private lemma padss {m : ℕ} (Q : Mat (Fin m)) (i j : Fin m) : pad Q i.succ j.succ = Q i j := rfl

private lemma pad_transpose {m : ℕ} (Q : Mat (Fin m)) : (pad Q)ᵀ = pad Qᵀ := by
  ext i j
  cases i using Fin.cases <;> cases j using Fin.cases <;> simp

private lemma pad_one (m : ℕ) : pad (1 : Mat (Fin m)) = 1 := by
  ext i j
  cases i using Fin.cases <;> cases j using Fin.cases <;> simp [Matrix.one_apply, eq_comm]

private lemma pad_mul {m : ℕ} (P Q : Mat (Fin m)) : pad P * pad Q = pad (P*Q) := by
  ext i j
  cases i using Fin.cases <;> cases j using Fin.cases <;>
    simp [Matrix.mul_apply, Fin.sum_univ_succ]

private lemma pad_front {m : ℕ} (P : Mat (Fin m)) (c : ℝ) :
    (pad P)ᵀ *ᵥ (c • firstVec m) = c • firstVec m := by
  rw [Matrix.mulVec_smul]
  congr 1
  unfold firstVec
  rw [Matrix.mulVec_single_one]
  funext i
  cases i using Fin.cases <;> simp [Matrix.col]

private lemma pad_cross {m : ℕ} (C : Mat (Fin (m+1))) (Q : Mat (Fin m)) (i : Fin m) :
    ((pad Q)ᵀ * C * pad Q) i.succ 0 = (Qᵀ *ᵥ fun j => C j.succ 0) i := by
  simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_succ]

private lemma pad_tail {m : ℕ} (C : Mat (Fin (m+1))) (Q : Mat (Fin m)) (i j : Fin m) :
    ((pad Q)ᵀ * C * pad Q) i.succ j.succ =
      (Qᵀ * C.submatrix Fin.succ Fin.succ * Q) i j := by
  simp [Matrix.mul_apply, Fin.sum_univ_succ]

lemma tridiag_with_first {n : ℕ} (G : Mat (Fin (n+1))) (v : Fin (n+1) → ℝ) (hg : G.IsSymm) :
    ∃ U : Mat (Fin (n+1)), Uᵀ * U = 1 ∧ U * Uᵀ = 1 ∧
      Uᵀ *ᵥ v = norm2 v • firstVec n ∧ Band (Uᵀ * G * U) ∧ Metzler (Uᵀ * G * U) := by
  induction n with
  | zero =>
    obtain ⟨P, hl, hr, hp⟩ := front_rotation v
    refine ⟨P, hl, hr, hp, ?_, ?_⟩
    · intro i j hij
      have e : i = j := Fin.ext (by have hi := i.isLt; have hj := j.isLt; omega)
      rw [e] at hij
      omega
    · intro i j hij
      have e : i = j := Fin.ext (by have hi := i.isLt; have hj := j.isLt; omega)
      exact (hij e).elim
  | succ m ih =>
    obtain ⟨P, hl, hr, hp⟩ := front_rotation v
    let C := Pᵀ * G * P
    have hC : C.IsSymm := by
      change (Pᵀ * G * P)ᵀ = Pᵀ * G * P
      rw [Matrix.transpose_mul, Matrix.transpose_mul, hg.eq, Matrix.transpose_transpose, Matrix.mul_assoc]
    let T := C.submatrix Fin.succ Fin.succ
    let r (i : Fin (m+1)) := C i.succ 0
    have hT : T.IsSymm := Matrix.IsSymm.ext fun i j => hC.apply i.succ j.succ
    obtain ⟨Q, ql, qr, qf, qb, qo⟩ := ih T r hT
    let U := P * pad Q
    let F := Uᵀ * G * U
    have he : F = (pad Q)ᵀ * C * pad Q := by
      simp only [F, U, C, Matrix.transpose_mul, Matrix.mul_assoc]
    have hF : F.IsSymm := by
      change (Uᵀ * G * U)ᵀ = Uᵀ * G * U
      simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hg.eq, Matrix.mul_assoc]
    have hleft : Uᵀ * U = 1 := calc
      Uᵀ * U = (pad Q)ᵀ * (Pᵀ * P) * pad Q := by
        simp only [U, Matrix.transpose_mul, Matrix.mul_assoc]
      _ = 1 := by rw [hl, Matrix.mul_one, pad_transpose, pad_mul, ql, pad_one]
    have hright : U * Uᵀ = 1 := by
      rw [show U = P * pad Q from rfl, Matrix.transpose_mul,
        ← Matrix.mul_assoc, Matrix.mul_assoc P, pad_transpose, pad_mul, qr, pad_one, Matrix.mul_one, hr]
    have hfirst : Uᵀ *ᵥ v = norm2 v • firstVec (m+1) := by
      rw [show U = P * pad Q from rfl, Matrix.transpose_mul, ← Matrix.mulVec_mulVec, hp, pad_front]
    have hlink (i : Fin (m+1)) : F i.succ 0 = (norm2 r • firstVec m) i := by
      rw [he, pad_cross C Q i]
      exact congrFun qf i
    have hlink0 (i : Fin (m+1)) (hi : i ≠ 0) : F i.succ 0 = 0 := by
      rw [hlink]
      simp [firstVec, Pi.single_eq_of_ne hi]
    have htail (i j : Fin (m+1)) : F i.succ j.succ = (Qᵀ * T * Q) i j := by
      rw [he, pad_tail C Q i j]
    refine ⟨U, hleft, hright, hfirst, ?_, ?_⟩
    · change Band F
      intro i j
      cases i using Fin.cases <;> cases j using Fin.cases
      · simp
      · rename_i j
        intro hj
        rw [← hF.apply 0 j.succ]
        apply hlink0
        intro e
        subst j
        simp at hj
      · rename_i i
        intro hi
        apply hlink0
        intro e
        subst i
        simp at hi
      · rename_i i j
        intro hij
        exact (htail i j).trans (qb i j (by simp only [Fin.val_succ] at hij; omega))
    · change Metzler F
      have hnn (i : Fin (m+1)) : 0 ≤ F i.succ 0 := by
        rw [hlink]
        by_cases e : i = 0
        · subst i
          have hn : 0 ≤ norm2 r := Real.sqrt_nonneg _
          simpa [firstVec] using hn
        · simp [firstVec, Pi.single_eq_of_ne e]
      intro i j
      cases i using Fin.cases <;> cases j using Fin.cases
      · simp
      · rename_i j
        intro _
        rw [← hF.apply 0 j.succ]
        exact hnn j
      · rename_i i
        intro _
        exact hnn i
      · rename_i i j
        intro hij
        rw [htail i j]
        exact qo i j (fun e => hij (congrArg Fin.succ e))

lemma signedFrame_exists {n : ℕ} (A : Mat (Fin (n+1))) (b : Fin (n+1) → ℝ) (t : ℝ)
    (hA : A.IsSymm) : ∃ U, SignedFrame A b t U := by
  obtain ⟨U, hl, hr, hf, hb, ho⟩ := tridiag_with_first ((-t) • A) b (hA.smul (-t))
  refine ⟨U, hl, hr, ⟨norm2 b, hf⟩, ?_, ?_⟩
  · simpa only [Matrix.mul_smul, smul_mul_assoc] using hb
  · simpa only [Matrix.mul_smul, smul_mul_assoc] using ho

end
end LanczosExp
