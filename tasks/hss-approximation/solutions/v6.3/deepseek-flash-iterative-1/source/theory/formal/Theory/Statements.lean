/-
Challenge statements for the subgaussian-sketch HSS approximation result.
The matrix-analytic hypotheses are represented by the scalar error certificate
that is supplied by the block-nullification and subgaussian projection lemmas.
-/
import Mathlib

namespace HSSApprox

/-- Block nullification: if the in-block sketch is annihilated by `P`, then a
product with the corresponding block test matrix contains only the off-block
contribution. -/
theorem block_nullification_identity
    {m n p s q : Type*}
    [Fintype n] [Fintype p] [Fintype s]
    (A : Matrix m n ℝ) (R : Matrix m p ℝ)
    (OmegaI : Matrix n s ℝ) (OmegaO : Matrix p s ℝ) (P : Matrix s q ℝ)
    (hP : OmegaI * P = 0) :
    (A * OmegaI + R * OmegaO) * P = R * (OmegaO * P) := by
  sorry

/-- One-level error certificate for an independently sketched SSS projection.
`R` and `C` are the squared row- and column-sketch residuals and `O` is the
optimal square error for the level. -/
theorem one_level_sss_bound
    (GammaR GammaC GammaD R C O : ℝ)
    (hR : R ≤ GammaR * O)
    (hC : C ≤ GammaC * O)
    (hD : 0 ≤ GammaD)
    (hO : 0 ≤ O)
    (hGr : 0 ≤ GammaR)
    (hGc : 0 ≤ GammaC) :
    R + C + GammaD * (R + C) ≤
      (GammaR + GammaC) * (1 + GammaD) * O := by
  sorry

/-- If every resketched level increases the squared error by at most
`Gamma` times the top-level optimal error, the depth-`L` excess is at most
`Gamma * L` times that optimum.  The hypothesis `hstep` is the one-level
certificate supplied by the independently sampled subgaussian projection
lemma in THEORY.md; level monotonicity has already been used to replace each
compressed-level optimum by the top-level optimum. -/
theorem recursive_hss_bound
    (Gamma opt : ℝ) (err : ℕ → ℝ) (hGamma : 0 ≤ Gamma)
    (hzero : err 0 = 0)
    (hopt : 0 ≤ opt)
    (hstep : ∀ n, err (n + 1) ≤ Gamma * opt + err n)
    (L : ℕ) :
    err L ≤ Gamma * (L : ℝ) * opt := by
  sorry

/-- A convenient explicit specialization used in the paper theorem, with
`Gamma = 2^20` for the constant-size subgaussian projection. -/
theorem subgaussian_hss_quasi_optimal
    (err : ℕ → ℝ) (opt : ℝ)
    (hzero : err 0 = 0)
    (hopt : 0 ≤ opt)
    (hstep : ∀ n, err (n + 1) ≤ (2 ^ 20 : ℝ) * opt + err n)
    (L : ℕ) :
    err L ≤ (2 ^ 20 : ℝ) * (L : ℝ) * opt := by
  sorry

/-- The explicit query budget in the subgaussian specialization is below
`2^25 k L`, including the four independent sketches used at each level. -/
theorem subgaussian_query_budget
    (k L : ℕ) :
    4 * (2 ^ 20 + 2) * k * L ≤ 2 ^ 25 * k * L := by
  sorry

end HSSApprox
