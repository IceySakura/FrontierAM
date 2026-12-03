import Theory.Model

namespace GalerkinAMG

open scoped Matrix

noncomputable section

theorem swcddm_posDef {n : ℕ} {A : Mat n n} (h : IsSWCDDM A) :
    A.PosDef := by
  sorry

theorem galerkin_harmonic_posDef {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) :
    (galerkin A (harmonic A keep)).PosDef := by
  sorry

theorem forwardGS_legal {n : ℕ} {A : Mat n n} (h : A.PosDef)
    (rank : Fin n ≃ Fin n) :
    LegalSmoother A (forwardGS A rank) := by
  sorry

theorem harmonic_range_after_GS {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (rank : Fin n ≃ Fin n)
    (hf : fineIndependent A keep) (ho : coarseFirst keep rank) :
    let S : Mat n n := 1 - (forwardGS A rank)⁻¹ * A
    S = harmonic A keep * S.submatrix keep id := by
  sorry

theorem harmonic_schedule_exact {n : ℕ} {A : Mat n n} (hA : IsSWCDDM A)
    (h : Hierarchy n) (hs : HarmonicSchedule A h) :
    LegalHierarchy A h ∧ coarsest h = 1 ∧ cycle A h = A⁻¹ ∧
      (cycle A h).PosDef ∧ SpectralEquiv A (cycle A h) 1 1 := by
  sorry

theorem harmonic_galerkin_entry {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) (i j : Fin k) :
    (galerkin A (harmonic A keep)) i j =
      A (keep i) (keep j) -
        ∑ l, if l ∈ Set.range keep then 0 else A (keep i) l * A l (keep j) / A l l := by
  sorry

theorem harmonic_no_extra_fill {n k : ℕ} {A : Mat n n} (h : A.PosDef)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) (i j : Fin k)
    (h0 : A (keep i) (keep j) = 0)
    (hpath : ∀ l, l ∉ Set.range keep → A (keep i) l = 0 ∨ A l (keep j) = 0) :
    (galerkin A (harmonic A keep)) i j = 0 := by
  sorry

theorem harmonic_preserves_SWC {n k : ℕ} {A : Mat n n} (hA : IsSWCDDM A)
    (keep : Fin k ↪ Fin n) (hf : fineIndependent A keep) :
    IsSWCDDM (galerkin A (harmonic A keep)) := by
  sorry

theorem harmonic_work_of_ledger {n b : ℕ} {A : Mat n n}
    (h : Hierarchy n) (hs : HarmonicSchedule A h)
    (bags : List ℕ) (charges : List (List ℕ)) (final : List ℕ)
    (hhead : bags.headD 0 ≤ n) (hcon : Contracts bags)
    (hround : List.Forall₂ (RoundBound b) bags charges)
    (hlast : final.length ≤ b ∧ ∀ x ∈ final, x ≤ 5 * b^2)
    (hpartition : stepCharges A h = charges.flatten ++ final) :
    cycleWork A h ≤ 264*b^3*n + 5*b^3 + 1 := by
  sorry

-- The bounded-treewidth scheduling argument and sparse setup accounting are
-- given in Sections 3–4 of THEORY.md. No combinatorial axiom is used below
-- in the results listed as proved by the comparator.
theorem bounded_treewidth_exact {n b c : ℕ} (A : Mat n n)
    (hn : 0 < n) (hb : 0 < b) (hc : 0 < c) (hA : IsSWCDDM A)
    (hw : PolynomialWeights A c) (ht : HasBags A b) :
    ∃ h : Hierarchy n, HarmonicSchedule A h ∧ BoundedRows (3*b) h ∧
      LegalHierarchy A h ∧ coarsest h = 1 ∧
      cycleWork A h ≤ 264*b^3*n + 5*b^3 + 1 ∧
      cycle A h = A⁻¹ ∧ (cycle A h).PosDef ∧ SpectralEquiv A (cycle A h) 1 1 := by
  sorry

theorem bridge_blocks_linear {n c : ℕ} (A : Mat n n) (δ η : ℝ)
    (hn : 0 < n) (hc : 0 < c) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) (hη : 0 ≤ η)
    (hA : IsSWCDDM A) (hw : PolynomialWeights A c) (hb : BridgeBlockGap A δ η) :
    ∃ h : Hierarchy n, LegalHierarchy A h ∧ coarsest h = 1 ∧
      cycleWork A h ≤ 2117 * nnz A + 41 ∧ (cycle A h).PosDef ∧
      SpectralEquiv A (cycle A h) (δ / (4 * (1 + η))) 1 := by
  sorry

theorem tridiagonal_exact {n c : ℕ} (A : Mat n n)
    (hn : 0 < n) (_hc : 0 < c) (hA : IsSWCDDM A) (_hw : PolynomialWeights A c)
    (hb : TridiagonalSupport A) :
    ∃ h : Hierarchy n, HarmonicSchedule A h ∧ LegalHierarchy A h ∧ coarsest h = 1 ∧
      cycleWork A h ≤ 45*n+1 ∧ cycle A h = A⁻¹ ∧
      (cycle A h).PosDef ∧ SpectralEquiv A (cycle A h) 1 1 := by
  sorry

end

end GalerkinAMG
