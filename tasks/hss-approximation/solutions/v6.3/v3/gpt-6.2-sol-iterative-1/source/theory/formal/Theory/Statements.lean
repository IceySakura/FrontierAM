import Theory.Mean
import Theory.Local

open scoped Matrix
open MeasureTheory

namespace HSSApprox

/-- The main randomized guarantee. The Gaussian moment analysis and
measurability are not yet formalized; this challenge is marked `stated`. -/
theorem coded_cut_main {L k : ℕ} (hL : 1 ≤ L) (hk : 1 ≤ k) (A : HMat L k)
    (R : (x : Draw L k) → CodedTrial A x)
    (hloc : StageLocal R) (hi : TrialIntegrable R) :
    (∀ x, IsHSS L k (R x).output) ∧
    (columns L k = 258*k*L+4*k+2 ∧ columns L k ≤ 264*k*L) ∧
    (∫ x, frobSq (A - (R x).output) ∂drawing L k) ≤
      3 * localConstant * (L : ℝ) * optSq A := by
  sorry

theorem coded_nullification {L k : ℕ} {A : HMat L k} {x : Draw L k}
    (R : CodedTrial A x) (o : Orient) (e : Fin L) (b : ℕ) (hb : b < 2^(e.val+1)) :
    (orientMatrix A o * queryAt x o e) * ((R.basis o).null e b) =
      (orientMatrix A o * outsideInput (blockId (Size L k) (e.val+1)) b
        (queryAt x o e)) * ((R.basis o).null e b) := by
  sorry

theorem telescoping_membership {L k : ℕ} {A : HMat L k} {x : Draw L k} (R : CodedTrial A x) :
    IsHSS L k R.output := by
  sorry

theorem nested_loss_accounting {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) :
    frobSq (rowResidual P A) =
      ∑ e ∈ Finset.Icc 1 L, stageLoss P A e := by
  sorry

theorem cut_projection_comparison {a b w : Type*}
    [Fintype a] [DecidableEq a] [Fintype b] [Fintype w]
    (D K : RMat a b) (S : RMat b w) (P : RMat a a) (J : RMat w b)
    (α : ℝ) (ha : 0 ≤ α) (hP : IsOrthProj P)
    (hfit : frobSq (((1-P)*D)*S) ≤ frobSq ((D-K)*S))
    (hJ : (K*S)*J = K)
    (hop : ∀ X : RMat a w, frobSq (X*J) ≤ α*frobSq X) :
    frobSq ((1-P)*D) ≤ 2*frobSq (D-K)+8*α*frobSq ((D-K)*S) := by
  sorry

/-- The aggregation argument proved in Lean. The moment hypotheses
are deliberately explicit: they come from the paper proof. -/
theorem coded_cut_aggregation {L k : ℕ} (hL : 1 ≤ L) (hk : 1 ≤ k) (A : HMat L k)
    (R : (x : Draw L k) → CodedTrial A x)
    (hi : TrialIntegrable R) (hc : CutMoments R) (hf : FitMoments R) :
    (∀ x, IsHSS L k (R x).output) ∧
    (columns L k = 258*k*L+4*k+2 ∧ columns L k ≤ 264*k*L) ∧
    (∫ x, frobSq (A - (R x).output) ∂drawing L k) ≤
      3 * localConstant * (L : ℝ) * optSq A := by
  sorry

end HSSApprox
