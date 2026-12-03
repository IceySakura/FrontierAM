import Theory.Model

namespace MCO

open MeasureTheory

theorem strongConvexTransfer {d m T : ℕ} {R δ r μ η : ℝ}
    (hR : 0 ≤ R) (hR1 : R ≤ 1) (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2)
    (hη : η + μ/2 * (r*R)^2 ≤ r*δ/16)
    (hard : BallHardAt d m T R δ) :
    ¬ ∃ A : Alg d m T, SolvesSC A μ η := by
  sorry

theorem fixedCurvatureAt {d m T : ℕ} {δ : ℝ}
    (hδ : 0 < δ) (hδ8 : δ ≤ 8) (hard : BallHardAt d m T 1 δ) :
    ¬ ∃ A : Alg d m T, SolvesSC A (1/2) (δ^2/256) := by
  sorry

theorem randomStrongConvexTransfer {d m T : ℕ} {Coin : Type} [MeasurableSpace Coin]
    {ν : Measure (Tape T Coin)} {R δ r μ η : ℝ} {p : ENNReal}
    (hR : 0 ≤ R) (hR1 : R ≤ 1) (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2)
    (hη : η + μ/2 * (r*R)^2 ≤ r*δ/16)
    (hard : RandomBallHardAt d m T ν R δ p) :
    ¬ ∃ A : RandomAlg d m T Coin, RandomSolvesSC A ν μ η p := by
  sorry

theorem removeOffsetHardness {d m T : ℕ} {R δ : ℝ}
    (hard : RawBallHardAt d (m+1) (T+1) R δ) :
    BallHardAt d m T R (δ/2) := by
  sorry

end MCO
