import Theory.Definitions

open scoped BigOperators
open MeasureTheory

namespace HSSApprox

theorem mask_cancels_internal {n a : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (X label : Matrix n a ℝ) (I : Finset n)
    (c : a → ℝ) (h : ∀ j ∈ I, ∀ v, label j v = c v) (i : n) (v : a) :
    (A * modulated X label) i v - c v * (A * X) i v =
      ∑ j ∈ Finset.univ \ I, A i j * ((label j v - c v) * X j v) := by
  sorry

theorem signed_front_error {ι a b : Type*} [Fintype ι] [DecidableEq ι]
    [Fintype a] [Fintype b] (T : ι → ι → Matrix a b ℝ) :
    (∑ s : ι → Bool, ∑ i, frobSq (readDiag T s i - T i i)) =
      (Fintype.card (ι → Bool) : ℝ) *
        ∑ i, ∑ j ∈ Finset.univ.erase i, frobSq (T i j) := by
  sorry

theorem signed_front_matrix_bound {ι a b : Type*} [Fintype ι] [DecidableEq ι]
    [Fintype a] [Fintype b] (T : Matrix (ι × a) (ι × b) ℝ) :
    (∑ s : ι → Bool, ∑ i, frobSq (readDiag (viewBlock T) s i - viewBlock T i i)) ≤
      (Fintype.card (ι → Bool) : ℝ) * frobSq T := by
  sorry

theorem orthogonal_frame_energy {n a b : Type*}
    [Fintype n] [Fintype a] [Fintype b] [DecidableEq a]
    (Q : Matrix n a ℝ) (A : Matrix a b ℝ) (hQ : Q.transpose * Q = 1) :
    frobSq (Q * A) = frobSq A := by
  sorry

theorem projected_regression_split {a b c d : Type*}
    [Fintype a] [DecidableEq a] [Fintype b] [DecidableEq b]
    [Fintype c] [DecidableEq c] [Fintype d]
    (M R : Matrix a b ℝ) (P : Matrix a a ℝ) (V : Matrix b c ℝ)
    (X : Matrix b d ℝ) (J : Matrix d c ℝ)
    (hV : V.transpose * V = 1)
    (hRow : (M-R) * (V * V.transpose) = M-R)
    (hInv : V.transpose * (X * J) = 1) :
    frobSq ((1-P) * M) ≤
      2 * frobSq (((1-P) * M) * (X * J)) +
      2 * frobSq (((1-P) * R) * ((1 - V * V.transpose) * (X * J))) +
      frobSq ((1-P) * R) := by
  sorry

theorem binary_composition {L k : ℕ} (A S B : Square L k) (g : ℝ)
    (hg : 0 ≤ g)
    (hRound : ∀ C : Square L k, IsHSS C → frobSq (S - B) ≤ g * frobSq (S - C)) :
    ∀ C : Square L k, IsHSS C →
      frobSq (A - B) ≤ (2 + 4*g) * frobSq (A - S) + 4*g * frobSq (A - C) := by
  sorry

theorem checkpoint_budget (L k : ℕ) (hL : 1 ≤ L) :
    batchOne L k + batchTwo L k ≤ 1028*k*L := by
  sorry

theorem front_budget (L k : ℕ) (hL : 1 ≤ L) :
    frontBatchOne L k + frontBatchTwo L k + frontBatchThree L k ≤ 16500*k*L := by
  sorry

theorem virtual_lift_error {n w z : Type*}
    [Fintype n] [DecidableEq n] [Fintype w] [DecidableEq w] [Fintype z] [DecidableEq z]
    (P : Matrix n w ℝ) (Q : Matrix n z ℝ)
    (hP : P * P.transpose = 1) (hQ : Q * Q.transpose = 1)
    (A : Matrix n n ℝ) (B : Matrix w z ℝ) :
    frobSq (A - P * B * Q.transpose) ≤ frobSq (P.transpose * A * Q - B) := by
  sorry

theorem virtual_cut_rank {n m i j : Type*}
    [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] [Fintype i] [Fintype j]
    (A : Matrix n m ℝ) (p k : ℕ) (U : Matrix n (Fin p) ℝ) (V : Matrix m (Fin p) ℝ)
    (f : i → n) (g : j → m) (h : (A.submatrix f g).rank ≤ k) :
    ((((1-U*U.transpose)*A*(1-V*V.transpose)).submatrix f g).rank) ≤ k+2*p := by
  sorry

/-- The full randomized guarantee in Section 1. The first query count and
the second query count are encoded in the type of the oracle program. -/
theorem checkpoint_approximation (L k : ℕ) (hL : 1 ≤ L) (hk : 1 ≤ k) :
    batchOne L k + batchTwo L k ≤ 1028*k*L ∧
    ∃ (Ω : Type) (mΩ : MeasurableSpace Ω) (μ : Measure Ω),
      IsProbabilityMeasure μ ∧
      ∃ P : Ω → TwoBatch (Index L k) (batchOne L k) (batchTwo L k),
        ∀ A : Square L k, (∀ ω, IsHSS ((P ω).run A)) ∧
          Integrable (fun ω => frobSq (A - (P ω).run A)) μ ∧
          (∫ ω, frobSq (A - (P ω).run A) ∂μ) ≤ factor L k * optimalSq A := by
  sorry

/-- Section 8: the shared virtual-front pass without the optional binary fallback. -/
theorem bundled_checkpoint_approximation (L k : ℕ) (hL : 1 ≤ L) (hk : 1 ≤ k) :
    frontBatchOne L k + frontBatchTwo L k + frontBatchThree L k ≤ 16500*k*L ∧
    ∃ (Ω : Type) (mΩ : MeasurableSpace Ω) (μ : Measure Ω),
      IsProbabilityMeasure μ ∧
      ∃ P : Ω → ThreeBatch (Index L k) (frontBatchOne L k) (frontBatchTwo L k)
          (frontBatchThree L k),
        ∀ A : Square L k, (∀ ω, IsHSS ((P ω).run A)) ∧
          Integrable (fun ω => frobSq (A - (P ω).run A)) μ ∧
          (∫ ω, frobSq (A - (P ω).run A) ∂μ) ≤ frontFactor L k * optimalSq A := by
  sorry

end HSSApprox
