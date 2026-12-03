import Theory.Definitions

open scoped BigOperators ENNReal
open MeasureTheory Matrix

namespace HSSApprox

/- The Gaussian restricted-product analysis and its composition into
   Theorem 1G are not yet checked in Lean. This declaration is `stated`. -/
theorem nonadaptive_relative (L k : ℕ) (_hL : 1 ≤ L) (_hk : 1 ≤ k)
    (op : SVDOps) (_hsvd : AdmissibleSVD op) (_hmeas : BorelSVD op)
    (A C : Mat L k) (_hc : IsHSS C) :
    (∀ ω, IsHSS (resultG op ω A)) ∧
    (∫⁻ ω, ENNReal.ofReal (frobSq (A - resultG op ω A)) ∂tapeLaw L k) ≤
      ENNReal.ofReal (4 * 1048576 * L * frobSq (A - C)) := by
  sorry

theorem batchSizeG_exact (L k : ℕ) :
    batchSizeG L k = (66 * L + 4) * k + 1 := by
  sorry

theorem hss_of_cut_factors (A : Mat L k)
    (hf : ∀ t : Node L, ∃ (U V : Matrix (Inside k t) (Fin k) ℝ)
      (C D : Matrix (Fin k) (Outside k t) ℝ),
      cut A t = U * C ∧ cut A.transpose t = V * D) :
    IsHSS A := by
  sorry

theorem local_nullification {α β γ μ ν υ : Type*}
    [Fintype α] [Fintype β] [Fintype γ] [Fintype μ] [Fintype ν]
    (A : Matrix α β ℝ) (J : Matrix α υ ℝ) (X : Matrix β ν ℝ)
    (G : Matrix β μ ℝ) (H : Matrix μ ν ℝ) (R : Matrix ν γ ℝ)
    (hz : H * R = 0) :
    (J.transpose * (A * (X + G * H))) * R = (J.transpose * (A * X)) * R := by
  sorry

theorem two_sided_projection_loss {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℝ) (P : Matrix α α ℝ) (Q : Matrix β β ℝ)
    (hP : P.transpose = P) (hPP : P * P = P) :
    frobSq (A - (P * A) * Q) ≤ frobSq (A - P * A) + frobSq (A - A * Q) := by
  sorry

theorem gaussian_regression_identity {α β ρ σ : Type*}
    [Fintype α] [Fintype β] [Fintype ρ] [Fintype σ] [DecidableEq ρ]
    (A : Matrix α β ℝ) (Z : Matrix β ρ ℝ) (Ω : Matrix β σ ℝ)
    (D : Matrix σ ρ ℝ) (hx : (Z.transpose * Ω) * D = 1) :
    (((A * Ω) * D) * Z.transpose) =
      (A * Z + (((A - (A * Z) * Z.transpose) * Ω) * D)) * Z.transpose := by
  sorry

theorem signed_block_variance {α β μ ν : Type*}
    [Fintype β] [Fintype μ] [Fintype ν] [DecidableEq β] [DecidableEq ν]
    (M : Matrix (α × μ) (β × ν) ℝ) (i : α) (j : β) :
    avgBits (fun e => frobSq (signedEstimate M i j e - blockAt M i j)) =
      ∑ v ∈ Finset.univ.erase j, frobSq (blockAt M i v) := by
  sorry

theorem displacement_response (op : SVDOps) (a b : Idx L k → ℝ)
    (A : Mat L k) (Ω : Small (n L k) (spanS k)) :
    dispEst op a b A Ω = rf op (disp a b A) Ω := by
  sorry

theorem batchSizeD_bound (k : ℕ) (hk : 1 ≤ k) :
    batchSizeD k = 8 * k + 8 ∧ batchSizeD k ≤ 16 * k := by
  sorry

/- `hcmp`: AMSEL26-T6 with exact local SVD and diagonal blocks.
   `hhmt`: Halko--Martinsson--Tropp (2011), proof of T10.5 plus Prop. 10.2,
   with a completed range frame and relaxed to factor 2 at 2k+2 columns.
   `hm` holds for the Borel implementation of the range SVD. -/
theorem robust_displacement (L k : ℕ) (hL : 1 ≤ L) (_hk : 1 ≤ k) (op : SVDOps)
    (a b : Idx L k → ℝ) (ha : ∀ i, 1 ≤ a i ∧ a i ≤ 2)
    (hb : ∀ j, 1 ≤ b j ∧ b j ≤ 2)
    (compress : Mat L k → Mat L k)
    (hcmp : ∀ M : Mat L k, IsHSS (compress M) ∧
      ∀ C : Mat L k, IsHSS C →
        frobSq (M - compress M) ≤ (2 * L : ℝ) * frobSq (M - C))
    (A C D : Mat L k) (hC : IsHSS C) (hD : (disp a b D).rank ≤ k)
    (hhmt : (disp a b D).rank ≤ k →
      (∫⁻ Ω, ENNReal.ofReal (frobSq (disp a b A - rf op (disp a b A) Ω))
              ∂iidMatrix (n L k) (spanS k)) ≤
        ENNReal.ofReal (2 * frobSq (disp a b A - disp a b D)))
    (hm : AEMeasurable
      (fun Ω => ENNReal.ofReal (frobSq (disp a b A - rf op (disp a b A) Ω)))
      (iidMatrix (n L k) (spanS k))) :
    (∀ Ω, IsHSS (dispOutput op a b compress A Ω)) ∧
    (∫⁻ Ω, ENNReal.ofReal (frobSq (A - dispOutput op a b compress A Ω))
        ∂iidMatrix (n L k) (spanS k)) ≤
      ENNReal.ofReal (8 * L * frobSq (A - C) + 80 * L * frobSq (A - D)) := by
  sorry

theorem comm_batch_bound (k : ℕ) (hk : 1 ≤ k) :
    commBatchBound k = 130*k+64 ∧ commBatchBound k ≤ 194*k := by
  sorry

theorem commutator_oracle_response (op : SVDOps) (a b : Idx L k → ℝ)
    (g : Fin (2^L) → ℝ) (A : Mat L k) (Ω : Small (n L k) (commWidth k)) :
    commEstimate op a b g A Ω = commRF op (commTruth g (disp a b A)) Ω := by
  sorry

theorem signed_physical_finish (A P : Mat L k) :
    avgBits (fun e => frobSq (A - completePhys P e (diagAnswer A e))) =
      2 * frobSq (offMask leafKey (A - P)) := by
  sorry

/- `lit` specifies the published Gaussian range estimate and standard
   Gaussian moments, see `CommLiterature`; `hcmp` is AMSEL26-T6. -/
theorem robust_commutator (L k : ℕ) (hL : 1 ≤ L) (_hk : 1 ≤ k)
    (op : SVDOps) (lit : CommLiterature L k op)
    (a b : Idx L k → ℝ) (ha : ∀ i, 1 ≤ a i ∧ a i ≤ 2) (hb : ∀ j, 1 ≤ b j ∧ b j ≤ 2)
    (compress : Mat L k → Mat L k)
    (hcmp : ∀ M : Mat L k, IsHSS (compress M) ∧
      ∀ C : Mat L k, IsHSS C →
        frobSq (M - compress M) ≤ (2 * L : ℝ) * frobSq (M - C))
    (A C D : Mat L k) (hC : IsHSS C) (hD : HasLeafFactor a b D) :
    (∀ ω e, IsHSS (commOutput op a b compress A ω e)) ∧
    (∫⁻ ω, ENNReal.ofReal (avgBits (fun e =>
      frobSq (A - commOutput op a b compress A ω e))) ∂labelLaw L k) ≤
      ENNReal.ofReal (8 * L * frobSq (A-C) + 640*L*frobSq (A-D)) := by
  sorry

end HSSApprox
