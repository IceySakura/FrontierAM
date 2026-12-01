/-
Complete proofs corresponding to Theory/Statements.lean.  This module does not
import the challenge module and introduces no axioms.
-/
import Mathlib

namespace HSSApprox

theorem block_nullification_identity
    {m n p s q : Type*}
    [Fintype n] [Fintype p] [Fintype s]
    (A : Matrix m n ℝ) (R : Matrix m p ℝ)
    (OmegaI : Matrix n s ℝ) (OmegaO : Matrix p s ℝ) (P : Matrix s q ℝ)
    (hP : OmegaI * P = 0) :
    (A * OmegaI + R * OmegaO) * P = R * (OmegaO * P) := by
  rw [Matrix.add_mul, Matrix.mul_assoc, Matrix.mul_assoc, hP,
    Matrix.mul_zero, zero_add]

theorem one_level_sss_bound
    (GammaR GammaC GammaD R C O : ℝ)
    (hR : R ≤ GammaR * O)
    (hC : C ≤ GammaC * O)
    (hD : 0 ≤ GammaD)
    (_hO : 0 ≤ O)
    (_hGr : 0 ≤ GammaR)
    (_hGc : 0 ≤ GammaC) :
    R + C + GammaD * (R + C) ≤
      (GammaR + GammaC) * (1 + GammaD) * O := by
  have hRC : R + C ≤ (GammaR + GammaC) * O := by
    calc
      R + C ≤ GammaR * O + GammaC * O := add_le_add hR hC
      _ = (GammaR + GammaC) * O := by ring
  have hfactor : 0 ≤ 1 + GammaD := by linarith
  calc
    R + C + GammaD * (R + C) = (R + C) * (1 + GammaD) := by ring
    _ ≤ ((GammaR + GammaC) * O) * (1 + GammaD) :=
      mul_le_mul_of_nonneg_right hRC hfactor
    _ = (GammaR + GammaC) * (1 + GammaD) * O := by ring

theorem recursive_hss_bound
    (Gamma opt : ℝ) (err : ℕ → ℝ) (_hGamma : 0 ≤ Gamma)
    (hzero : err 0 = 0)
    (_hopt : 0 ≤ opt)
    (hstep : ∀ n, err (n + 1) ≤ Gamma * opt + err n)
    (L : ℕ) :
    err L ≤ Gamma * (L : ℝ) * opt := by
  induction L with
  | zero =>
      simp [hzero]
  | succ L ih =>
      calc
        err (L + 1) ≤ Gamma * opt + err L := hstep L
        _ ≤ Gamma * opt + Gamma * (L : ℝ) * opt :=
          add_le_add_right ih _
        _ = Gamma * ((L + 1 : ℕ) : ℝ) * opt := by
          push_cast
          ring

theorem subgaussian_hss_quasi_optimal
    (err : ℕ → ℝ) (opt : ℝ)
    (hzero : err 0 = 0)
    (hopt : 0 ≤ opt)
    (hstep : ∀ n, err (n + 1) ≤ (2 ^ 20 : ℝ) * opt + err n)
    (L : ℕ) :
    err L ≤ (2 ^ 20 : ℝ) * (L : ℝ) * opt := by
  exact recursive_hss_bound (2 ^ 20 : ℝ) opt err (by norm_num)
    hzero hopt hstep L

theorem subgaussian_query_budget
    (k L : ℕ) :
    4 * (2 ^ 20 + 2) * k * L ≤ 2 ^ 25 * k * L := by
  have hconst : 4 * (2 ^ 20 + 2) ≤ 2 ^ 25 := by norm_num
  simpa [Nat.mul_assoc] using Nat.mul_le_mul_right (k * L) hconst

end HSSApprox
