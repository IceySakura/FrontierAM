import Theory.WeakMixed
import Theory.GridScale
import Theory.GridPrefix

open MeasureTheory Set
open scoped NNReal ENNReal BigOperators

namespace Cubature

/-- Class K, with the integrated coordinate placed first: a kink requires only
`max 1 (transverse order - 1)` vertical derivatives. -/
theorem gaussian_kink_mixed_sobolev {ι : Type*} [Fintype ι] [DecidableEq ι]
    {rj : ℕ} {orders : Multiset ι} {φ : ℝ × Point ι → ℝ}
    (J : RectJet rj orders φ) (hvertical : 1 ≤ rj) (hbudget : orders.card ≤ rj + 1)
    {δ : ℝ} (hδ : 0 < δ) (hmono : ∀ z, δ ≤ J.value 1 0 z)
    (p : ℝ≥0) :
    MixedClassical orders (preintegrateKink φ) ∧
      MixedSobolev orders p (preintegrateKink φ) := by
  sorry

end Cubature

namespace Cubature.Grid

/-- Cell balance removes the grid-step part of a bounded interior jump. -/
theorem jump_grid_meanSquare {ι : Type*} [Fintype ι] [DecidableEq ι]
    {S : Type*} [MeasurableSpace S] (μ : Measure S) [IsProbabilityMeasure μ]
    {N m : ℕ} (nodes : S → Fin N → Coord ι) (hN : 0 < N) (hm : 0 < m)
    {Γ M K : ℝ} (hΓ : 0 ≤ Γ) (hbal : BalancesGrid μ nodes m) (hstab : L2Stable μ nodes Γ)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) (hM : 0 ≤ M)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (ht : (uniformCube ι).real (Metric.cthickening (1/(m : ℝ)) (frontier A)) ≤ K/(m : ℝ)) :
    MemLp (sampleError nodes (A.indicator (fun x => p x-q x))) 2 μ ∧
      meanSquareError μ nodes (A.indicator (fun x => p x-q x)) ≤
        (Γ/(N : ℝ))*((4*M^2*K+2*M*(edgeVariation p+edgeVariation q))/(m : ℝ)) := by
  sorry

/-- Rate at an arbitrary budget, using the largest completed base-`b` block. -/
theorem jump_complete_block_rate {ι : Type*} [Fintype ι] [DecidableEq ι]
    {S : Type*} [MeasurableSpace S] (μ : Measure S) [IsProbabilityMeasure μ]
    {b a t budget : ℕ} (nodes : S → Fin (b^a) → Coord ι)
    (hb : 1 < b) (hd : 0 < Fintype.card ι) (ht : t ≤ a)
    (hsize : b^a ≤ budget) (hround : budget ≤ b*(b^a)) {Γ M K : ℝ}
    (hΓ : 0 ≤ Γ)
    (hbal : BalancesGrid μ nodes (blockMesh b a t (Fintype.card ι)))
    (hstab : L2Stable μ nodes Γ)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) (hM : 0 ≤ M) (hK : 0 ≤ K)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (htube : (uniformCube ι).real
      (Metric.cthickening (1/(blockMesh b a t (Fintype.card ι) : ℝ)) (frontier A)) ≤
        K/(blockMesh b a t (Fintype.card ι) : ℝ)) :
    MemLp (sampleError nodes (A.indicator (fun x => p x-q x))) 2 μ ∧
      meanSquareError μ nodes (A.indicator (fun x => p x-q x)) ≤
        (Γ*(b : ℝ)*(b : ℝ) ^ (1+((t : ℝ)+1)/(Fintype.card ι : ℝ))) *
          (4*M^2*K+2*M*(edgeVariation p+edgeVariation q)) /
            (budget : ℝ) ^ (1 + 1/(Fintype.card ι : ℝ)) := by
  sorry

/-- A geometric weighted bound for the full-prefix block aggregate, in particular in `L²`. -/
theorem jump_prefix_aggregate {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {b budget : ℝ} (hb : 1 < b) {L : ℕ} (hsize : b^L ≤ budget)
    (digits : ℕ → ℕ) (hdigit : ∀ k ≤ L, (digits k : ℝ) ≤ b-1)
    (errors : ℕ → ℕ → E) {D r : ℝ} (hD : 0 ≤ D) (hr : r < 1)
    (hs : ∀ k ≤ L, ∀ j < digits k, ‖errors k j‖ ≤ D/(b^k)^r) :
    ‖∑ k ∈ Finset.range (L+1), ∑ j ∈ Finset.range (digits k),
        (b^k/budget) • errors k j‖ ≤
      (D*(b-1)/(1-(b^(1-r))⁻¹))/budget^r := by
  sorry

end Cubature.Grid
