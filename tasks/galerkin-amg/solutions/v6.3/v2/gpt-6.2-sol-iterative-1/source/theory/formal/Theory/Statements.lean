import Theory.Definitions

namespace GalerkinAMG

open Matrix
open scoped BigOperators

noncomputable section

theorem swcddm_energy {n : ℕ} (A : Sq n) (h : A.IsSymm) (x : Vec n) :
    energy A x =
      (∑ i, ∑ j, (-A i j) * (x i - x j)^2) / 2 + ∑ i, ground A i * (x i)^2 := by
  sorry

theorem swcddm_posDef {n : ℕ} (A : Sq n) (h : IsSWCDDM A) :
    A.PosDef := by
  sorry

theorem galerkin_energy {n k : ℕ} (A : Sq n) (P : Rect n k) (x : Vec k) :
    energy (galerkin A P) x = energy A (P.mulVec x) := by
  sorry

theorem galerkin_posDef {n k : ℕ} (A : Sq n) (P : Rect n k)
    (hA : A.PosDef) (hP : Function.Injective P.mulVec) :
    (galerkin A P).PosDef := by
  sorry

theorem ssor_legal {n : ℕ} (A : Sq n) (order : Equiv.Perm (Fin n)) (ω : ℝ)
    (hA : A.PosDef) (hω : 0 < ω) (hω2 : ω < 2) :
    legalSmoother A (ssor A order ω) := by
  sorry

theorem post_adjoint {n : ℕ} (A M : Sq n) (ν : ℕ) (hA : A.IsSymm) :
    A * post A M ν = (pre A M ν)ᵀ * A := by
  sorry

theorem cycle_step_gain {n k : ℕ} (A M : Sq n) (P : Rect n k) (ν γ : ℕ)
    (Ec : Sq k) (hA : A.PosDef) (x : Vec n) :
    (A.mulVec x) ⬝ᵥ
        (((1 - stepError A M P ν γ Ec) * A⁻¹).mulVec (A.mulVec x)) =
      stepGain A M P ν (coarseOperator (galerkin A P) Ec γ) x := by
  sorry

theorem cycle_symmetric {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hA : A.PosDef) (hP : H.injectiveTransfers) : H.Z.IsSymm := by
  sorry

theorem coarse_square_spectral {n : ℕ} (A E : Sq n) (b : ℝ)
    (hA : A.PosDef) (_hb : 0 < b) (hb1 : b ≤ 1)
    (hs : ((1-E)*A⁻¹).IsSymm) (h : SpectralEquiv A ((1-E)*A⁻¹) b 1) :
    SpectralEquiv A (coarseOperator A E 2) (1-(1-b)^2) 1 := by
  sorry

theorem v_step_certificate {n k : ℕ} (A M : Sq n) (P : Rect n k)
    (ν : ℕ) (Ec : Sq k) (τ ξ b : ℝ)
    (hA : A.PosDef) (hb : 0 < b) (hb1 : b ≤ 1)
    (hc : LocalResidualWitness A M P ν τ ξ)
    (hspec : SpectralEquiv (galerkin A P) (coarseOperator (galerkin A P) Ec 1) b 1) :
    SpectralEquiv A ((1 - stepError A M P ν 1 Ec) * A⁻¹)
      (b / (τ + b * (1+ξ))) 1 := by
  sorry

theorem v_cycle_certificate {n : ℕ} {A : Sq n} (H : Hierarchy A) (b : ℝ)
    (hA : A.PosDef) (hc : H.VBound b) :
    SpectralEquiv A H.Z b 1 := by
  sorry

theorem root_work_bound {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (h : H.WorkData) : H.cycleWork ≤ 57*n := by
  sorry

theorem certified_root_envelope {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hA : IsSWCDDM A) (hr : H.RootBounds) (hw : H.WorkData) :
    H.cycleWork ≤ 57*n ∧ SpectralEquiv A H.Z (1 / (2 * (n : ℝ)^8)) 1 := by
  sorry

/-- Section 4 of THEORY.md. Quantization is not needed for the real-arithmetic
    result. `SparseRootMinors` is implied by the usual planar support assumption. -/
theorem sparse_minor_root_cycle {n : ℕ} (A : Sq n)
    (hn : 0 < n) (hA : IsSWCDDM A) (hm : SparseRootMinors A) :
    ∃ H : Hierarchy A, H.orderedRootV ∧ H.coarseSize = 1 ∧
      H.cycleWork ≤ 57 * nnz A ∧ H.Z.PosDef ∧
      SpectralEquiv A H.Z (1 / (2 * (n : ℝ)^8)) 1 := by
  sorry

theorem periodic_sparse_minor_cycle {n : ℕ} (A : Sq n)
    (hn : 0 < n) (hA : IsSWCDDM A) (hm : SparseRootMinors A) :
    ∃ H : Hierarchy A, H.orderedRootV ∧ H.coarseSize = 1 ∧
      (H.retime Phase.a).cycleWork ≤ 13000 * nnz A ∧ (H.retime Phase.a).Z.PosDef ∧
      SpectralEquiv A (H.retime Phase.a).Z (1 / (8 * (n : ℝ)^7)) 1 := by
  sorry

end
end GalerkinAMG
