import Theory.Protocol
import Mathlib.Probability.Moments.Variance

open scoped InnerProductSpace ProbabilityTheory
open MeasureTheory ProbabilityTheory

namespace MCO

theorem encodeFPS (d p l : ℕ) :
    Nonempty (Fields d p l ≃ Bits (memory d p l)) := by
  sorry

theorem query_in_ball {d p : ℕ} {q i j : ℕ} {δ : ℝ} (hδ : 0 ≤ δ)
    (hi : i < q) (hj : j < q) {y v₁ v₂ : Vec d} (hy : ‖y‖ ≤ 1 - 2 * δ)
    (hv₁ : ‖v₁‖ ≤ 1) (hv₂ : ‖v₂‖ ≤ 1) (r₁ r₂ : Bits p) :
    ‖planarQuery q i j δ y v₁ v₂ r₁ r₂‖ ≤ 1 := by
  sorry

theorem accelerated_energy_with_constraints {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d}
    {L A α τ : ℝ} {x z u G Z : Vec d} (hH : DescentModel H P L)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ : 0 ≤ τ) (hτ' : τ ≤ 1)
    (hweight : A * τ = α) (hstep : L * τ ^ 2 * A ≤ 1 / 2)
    (hv : ⟪z - α • G - Z, u - Z⟫_ℝ ≤ 0) :
    let y := (1 - τ) • x + τ • z
    let X := (1 - τ) • x + τ • Z
    let e := G - P y
    energy H A X Z u ≤ energy H (A - α) x z u +
      α * ⟪e, u - z⟫_ℝ + α ^ 2 * ‖e‖ ^ 2 := by
  sorry

theorem accelerated_energy {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d}
    {L R A α τ : ℝ} {x z u G : Vec d} (hH : DescentModel H P L)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ : 0 ≤ τ) (hτ' : τ ≤ 1)
    (hweight : A * τ = α) (hstep : L * τ ^ 2 * A ≤ 1 / 2)
    (hR : 0 ≤ R) (hu : ‖u‖ ≤ R) :
    let y := (1 - τ) • x + τ • z
    let Z := project R (z - α • G)
    let X := (1 - τ) • x + τ • Z
    let e := G - P y
    energy H A X Z u ≤ energy H (A - α) x z u +
      α * ⟪e, u - z⟫_ℝ + α ^ 2 * ‖e‖ ^ 2 := by
  sorry

theorem energy_rounding {d : ℕ} {H : Vec d → ℝ} (hH : LipschitzWith 1 H)
    {A r : ℝ} (hA : 0 ≤ A) {X Z Xq Zq u : Vec d}
    (hx : ‖Xq-X‖ ≤ r) (hz : ‖Zq-Z‖ ≤ r)
    (hball : ‖Z-u‖ ≤ 2) (hballq : ‖Zq-u‖ ≤ 2) :
    energy H A Xq Zq u ≤ energy H A X Z u + (A+3)*r := by
  sorry

theorem finite_expected_step {Ω : Type*} [Fintype Ω] (μ : Ω → ℝ)
    (hm : ∀ ω, 0 ≤ μ ω) (hμ : ∑ ω, μ ω = 1)
    {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d} {L R A α τ r B V : ℝ}
    {x z u : Vec d} {G Xq Zq : Ω → Vec d}
    (hH : DescentModel H P L) (hLip : LipschitzWith 1 H)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ₀ : 0 ≤ τ) (hτ₁ : τ ≤ 1)
    (hweight : A*τ = α) (hstep : L*τ^2*A ≤ 1/2)
    (hR₀ : 0 ≤ R) (hR₁ : R ≤ 1) (hu : ‖u‖ ≤ R)
    (hzq : ∀ ω, ‖Zq ω‖ ≤ 1)
    (hrz : ∀ ω, ‖Zq ω - project R (z - α • G ω)‖ ≤ r)
    (hrx : ∀ ω, ‖Xq ω - ((1-τ) • x + τ • project R (z - α • G ω))‖ ≤ r)
    (hb : mean μ (fun ω => ⟪G ω - P ((1-τ) • x + τ • z), u-z⟫_ℝ) ≤ B)
    (hv : mean μ (fun ω => ‖G ω - P ((1-τ) • x + τ • z)‖^2) ≤ V) :
    mean μ (fun ω => energy H A (Xq ω) (Zq ω) u) ≤
      energy H (A-α) x z u + α*B + α^2*V + (A+3)*r := by
  sorry

theorem legal_grad_bound {d : ℕ} {F : Objective d} {x g : Vec d}
    (hg : LegalGradient F.value x g) :
    ‖g‖ ≤ 1 := by
  sorry

theorem directional_weight {d n : ℕ} (a v : Vec d) (c : ℝ) (u : Fin n → Vec d)
    (b w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) (hv : ‖v‖ ≤ 1)
    (hF : LipschitzWith 1 (HingeSum a c u b w)) :
    ∑ i, w i * |⟪u i,v⟫_ℝ| ≤ 2 := by
  sorry

theorem rounding_vector {d : ℕ} (p : ℕ) (v : Vec d) (hv : ‖v‖ ≤ 1) :
    let h : ℝ := 1 / (2 : ℝ)^p
    let w := coordVec h (packVec (p+2) h v)
    ‖w‖ ≤ ‖v‖ ∧ ‖w-v‖ ≤ Real.sqrt (d : ℝ) * h := by
  sorry

theorem chart_safe {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hs : 0 < P.s) (hds : (d : ℝ) ≤ (P.s : ℝ)^2) (hq : 0 < P.q)
    (t : ℕ) (S : Fields d P.p P.l) (hS : Inside P S) :
    ‖chart P t S‖ ≤ 1 := by
  sorry

theorem update_safe {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hR : 0 ≤ 1-2*P.δ) (t : ℕ) (S : Fields d P.p P.l) (g : Vec d)
    (c : Fresh d P t) (hS : t ≠ 0 → Inside P S) :
    Inside P (updateFields P t S g c) := by
  sorry

theorem fps_feasibility {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hR : 0 ≤ 1-2*P.δ) (hs : 0 < P.s) (hds : (d : ℝ) ≤ (P.s : ℝ)^2)
    (hq : 0 < P.q) (E : Fields d P.p P.l ≃ Bits (memory d P.p P.l))
    {F : Objective d} (O : OraclePolicy F) (C : Coins (fps P E)) :
    ‖run (fps P E) O C‖ ≤ 1 ∧
      ∀ a ∈ (simulate (fps P E) O C (horizon P)).2, ‖a.1‖ ≤ 1 := by
  sorry

theorem at_most_three_tiles {A B C : ℝ} (hA : 0 < |A|) (hB : |B| ≤ |A|)
    (j : ℕ) (S : Finset ℕ) (hS : ∀ i ∈ S, Crosses A B C j i) :
    S.card ≤ 3 := by
  sorry

theorem crossing_grid_bound {A B C : ℝ} (hA : 0 < |A|) (hB : |B| ≤ |A|)
    (q : ℕ) (S : Finset (Fin q × Fin q))
    (hS : ∀ i ∈ S, Crosses A B C i.2.val i.1.val) :
    S.card ≤ 3*q := by
  sorry

theorem one_ridge_variance {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (q : ℕ) (hq : 0 < q)
    (I : Finset (Fin q × Fin q)) (hI : I.card ≤ 3*q)
    (X : (Fin q × Fin q) → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ)
    (hind : Pairwise fun i j => X i ⟂ᵢ[μ] X j)
    (hb : ∀ i, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    (hc : ∀ i ∉ I, ∃ c : ℝ, X i =ᵐ[μ] fun _ => c) :
    variance (fun ω => (∑ i, X i ω) / (q : ℝ)^2) μ ≤ 3 / (q : ℝ)^3 := by
  sorry

/-- Full FPS theorem (stated). See THEORY.md for the proof and the
    explicit asymptotic query bound. -/
theorem fps_guarantee (d : ℕ) (hd : 3 ≤ d) (n : ℕ) :
    let eps : ℝ := 1 / (2 : ℝ)^n
    let P := choose d eps
    ∃ E : Fields d P.p P.l ≃ Bits (memory d P.p P.l),
    ∀ (F : Objective d), RidgeHinge F.value → ∀ O : OraclePolicy F,
      (∀ C : Coins (fps P E), ‖run (fps P E) O C‖ ≤ 1 ∧
        ∀ a ∈ (simulate (fps P E) O C (horizon P)).2, ‖a.1‖ ≤ 1) ∧
      failFraction (fps P E) O eps ≤ 1/12 + 9/64 := by
  sorry

end MCO
