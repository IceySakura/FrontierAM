import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Convex.Function
import Mathlib.Tactic

open scoped InnerProductSpace

namespace MCO

noncomputable section

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev Bits (m : ℕ) := Fin (2 ^ m)

/-- Finite persistent state, with a separately sized fresh draw in each update. -/
structure FirstOrderStepper (d m T : ℕ) where
  randomBits : Fin T → ℕ
  query : Fin T → Bits m → Vec d
  update : (t : Fin T) → Bits m → ℝ → Vec d → Bits (randomBits t) → Bits m
  output : Bits m → Vec d

structure Objective (d : ℕ) where
  value : Vec d → ℝ
  convex : ConvexOn ℝ Set.univ value
  lipschitz : LipschitzWith 1 value
  minimizer : Vec d
  feasible : ‖minimizer‖ ≤ 1
  optimal : ∀ x, value minimizer ≤ value x

def LegalGradient {d : ℕ} (F : Vec d → ℝ) (x g : Vec d) : Prop :=
  ∀ y, F x + ⟪g, y - x⟫_ℝ ≤ F y

def HingeSum {d n : ℕ} (a : Vec d) (c : ℝ) (u : Fin n → Vec d)
    (b w : Fin n → ℝ) (x : Vec d) : ℝ :=
  ⟪a, x⟫_ℝ + c + ∑ i, w i * max (⟪u i, x⟫_ℝ - b i) 0

def RidgeHinge {d : ℕ} (F : Vec d → ℝ) : Prop :=
  ∃ (n : ℕ) (a : Vec d) (c : ℝ) (u : Fin n → Vec d) (b w : Fin n → ℝ),
    (∀ i, ‖u i‖ = 1) ∧ (∀ i, 0 ≤ w i) ∧ F = HingeSum a c u b w

def ObjectiveError {d : ℕ} (F : Objective d) (x : Vec d) : ℝ :=
  F.value x - F.value F.minimizer

/-- Storage prior to encoding. The signed magnitudes use unsigned aligned codes. -/
abbrev Fields (d p l : ℕ) :=
  ((Fin 2 × Fin d) → Bits p) ×
  (((Fin 2 × Fin d) → Bits (p + 2)) ×
   ((Fin d → Bits (p + 2 * l + 2)) × ((Fin 2 → Bits p) × Bool)))

def memory (d p l : ℕ) : ℕ := (5 * d + 2) * p + 2 * d * l + 6 * d + 1

def cellSample {p : ℕ} (q : ℕ) (i : ℕ) (r : Bits p) : ℝ :=
  -1 + (2 * (i : ℝ) + (2 * (r.val : ℝ) + 1) / (2 : ℝ)^p) / (q : ℝ)

def planarQuery {d p : ℕ} (q i j : ℕ) (δ : ℝ) (y v₁ v₂ : Vec d)
    (r₁ r₂ : Bits p) : Vec d :=
  y + δ • (cellSample q i r₁ • v₁ + cellSample q j r₂ • v₂)

noncomputable def project {d : ℕ} (R : ℝ) (x : Vec d) : Vec d :=
  if ‖x‖ ≤ R then x else (R / ‖x‖) • x

def DescentModel {d : ℕ} (H : Vec d → ℝ) (P : Vec d → Vec d) (L : ℝ) : Prop :=
  ∀ y v, H y + ⟪P y, v - y⟫_ℝ ≤ H v ∧
    H v ≤ H y + ⟪P y, v - y⟫_ℝ + (L / 2) * ‖v - y‖ ^ 2

noncomputable def energy {d : ℕ} (H : Vec d → ℝ) (A : ℝ) (x z u : Vec d) : ℝ :=
  A * (H x - H u) + ‖z - u‖ ^ 2 / 2

end

end MCO
