import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace Cubature

open MeasureTheory
open scoped ENNReal

variable {X : Type*} [MeasurableSpace X]

/-- Membership labels for the amplified rare families, from a single
function value, including arbitrary backgrounds in the specified range. -/
theorem amplified_label (B : X → ℝ) (E : Set X) [DecidablePred (· ∈ E)]
    (a p : ℝ) (ha : 1 / 2 ≤ a) (hp : 0 < p) (hpu : p ≤ 1 / 100)
    (x : X) (hb : -5 ≤ B x ∧ B x ≤ 8) :
    (25 < B x + if x ∈ E then a / p else 0) ↔ x ∈ E := by
  have hamp : 50 ≤ a / p := (le_div_iff₀ hp).2 (by linarith)
  by_cases hx : x ∈ E <;> simp [hx] <;> linarith [hb.1, hb.2]

omit [MeasurableSpace X] in
/-- The initial high-value gate uses both a gap and a range check.
The latter cannot incorrectly dismiss a true amplified phase. -/
theorem amplified_gate_geometry (B : X → ℝ) (E : Set X) [DecidablePred (· ∈ E)]
    (a p β : ℝ) (ha : 1/2 ≤ a) (hp : 0 < p) (hpu : p ≤ 1/100)
    (hβ : 1 ≤ β ∧ β ≤ 2) (hB : ∀ x, |B x - β| ≤ 6) :
    (∀ x, let y := B x + (if x ∈ E then a/p else 0);
      -5 ≤ y ∧ (y ≤ 8 ∨ 45 ≤ y) ∧ ((4499/100 : ℝ) ≤ y ↔ x ∈ E)) ∧
    ∀ x z, x ∈ E → z ∈ E →
      |(B x + a/p) - (B z + a/p)| ≤ 12 := by
  have hamp : (50 : ℝ) ≤ a/p := (le_div_iff₀ hp).2 (by linarith)
  constructor
  · intro x
    dsimp
    rcases abs_le.mp (hB x) with ⟨lo,hi⟩
    have hlo : -5 ≤ B x := by linarith [hβ.1]
    have hhi : B x ≤ 8 := by linarith [hβ.2]
    by_cases hx : x ∈ E
    · simp [hx]
      constructor
      · linarith
      · exact ⟨Or.inr (by linarith), by linarith⟩
    · simp [hx,hlo,hhi]
      linarith only [hhi]
  · intro x z _ _
    rw [abs_le]
    exact ⟨by linarith [(abs_le.mp (hB x)).1,(abs_le.mp (hB z)).2],
      by linarith [(abs_le.mp (hB x)).2,(abs_le.mp (hB z)).1]⟩

/-- Independent pilot replies miss a measurable event with the exact
binomial zero-count probability, for any sampling law. -/
theorem iid_miss {μ : Measure X} [IsProbabilityMeasure μ] (m : ℕ)
    (E : Set X) (hE : MeasurableSet E) :
    (Measure.pi (fun _ : Fin m => μ)) {xs : Fin m → X | ∀ i, xs i ∉ E} =
      (1 - μ E) ^ m := by
  have hset : {xs : Fin m → X | ∀ i, xs i ∉ E} =
      Set.pi Set.univ (fun _ : Fin m => Eᶜ) := by
    ext xs
    simp [Set.mem_pi]
  rw [hset, Measure.pi_pi]
  simp [measure_compl hE (measure_ne_top μ E)]

/-- Both binary levels are present except on the two constant histories. -/
theorem iid_binary_miss_le {μ : Measure X} [IsProbabilityMeasure μ] (m : ℕ)
    (E : Set X) (hE : MeasurableSet E) :
    (Measure.pi (fun _ : Fin m => μ))
      ({xs : Fin m → X | (∀ i, xs i ∉ E) ∨ (∀ i, xs i ∈ E)}) ≤
        (1 - μ E) ^ m + (μ E) ^ m := by
  let a : Set (Fin m → X) := {xs | ∀ i, xs i ∉ E}
  let b : Set (Fin m → X) := {xs | ∀ i, xs i ∈ E}
  have hab : {xs : Fin m → X | (∀ i, xs i ∉ E) ∨ (∀ i, xs i ∈ E)} = a ∪ b := rfl
  rw [hab]
  apply (measure_union_le a b).trans
  have hb : b = Set.pi Set.univ (fun _ : Fin m => E) := by
    ext xs
    simp [b, Set.mem_pi]
  rw [iid_miss m E hE, hb, Measure.pi_pi]
  simp

end Cubature
