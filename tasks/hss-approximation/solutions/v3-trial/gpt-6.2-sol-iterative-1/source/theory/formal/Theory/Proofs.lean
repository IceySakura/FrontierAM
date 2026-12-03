import Theory.Mean
import Theory.Local

open scoped Matrix
open MeasureTheory

namespace HSSApprox

theorem coded_nullification {L k : ℕ} {A : HMat L k} {x : Draw L k}
    (R : CodedTrial A x) (o : Orient) (e : Fin L) (b : ℕ) (hb : b < 2^(e.val+1)) :
    (orientMatrix A o * queryAt x o e) * ((R.basis o).null e b) =
      (orientMatrix A o * outsideInput (blockId (Size L k) (e.val+1)) b
        (queryAt x o e)) * ((R.basis o).null e b) := by
  exact coded_cancel (blockId (Size L k) (e.val+1)) b (GAt x o e) (codeAt x o e)
    ((R.basis o).null e b) (orientMatrix A o) ((R.basis o).null_spec e b hb).1

theorem telescoping_membership {L k : ℕ} {A : HMat L k} {x : Draw L k} (R : CodedTrial A x) :
    IsHSS L k R.output := by
  exact assembled_in_class (R.basis 0).bases (R.basis 1).bases R.coupling R.localDiag

theorem nested_loss_accounting {L k : ℕ} (P : TreeProjectors L k) (A : HMat L k) :
    frobSq (rowResidual P A) =
      ∑ e ∈ Finset.Icc 1 L, stageLoss P A e := by
  exact nested_projection_identity P A

theorem cut_projection_comparison {a b w : Type*}
    [Fintype a] [DecidableEq a] [Fintype b] [Fintype w]
    (D K : RMat a b) (S : RMat b w) (P : RMat a a) (J : RMat w b)
    (α : ℝ) (ha : 0 ≤ α) (hP : IsOrthProj P)
    (hfit : frobSq (((1-P)*D)*S) ≤ frobSq ((D-K)*S))
    (hJ : (K*S)*J = K)
    (hop : ∀ X : RMat a w, frobSq (X*J) ≤ α*frobSq X) :
    frobSq ((1-P)*D) ≤ 2*frobSq (D-K)+8*α*frobSq ((D-K)*S) := by
  exact local_comparison D K S P J α ha hP hfit hJ hop

theorem coded_cut_aggregation {L k : ℕ} (hL : 1 ≤ L) (hk : 1 ≤ k) (A : HMat L k)
    (R : (x : Draw L k) → CodedTrial A x)
    (hi : TrialIntegrable R) (hc : CutMoments R) (hf : FitMoments R) :
    (∀ x, IsHSS L k (R x).output) ∧
    (columns L k = 258*k*L+4*k+2 ∧ columns L k ≤ 264*k*L) ∧
    (∫ x, frobSq (A - (R x).output) ∂drawing L k) ≤
      3 * localConstant * (L : ℝ) * optSq A := by
  exact ⟨fun x => telescoping_membership (R x), count_exact hL hk,
    expected_output_from_moments hL A R hi hc hf⟩

end HSSApprox
