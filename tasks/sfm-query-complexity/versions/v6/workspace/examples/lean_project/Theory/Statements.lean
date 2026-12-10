/-
Challenge module (statements only). Replace or extend these starter definitions and theorem
statements from THEORY.md, leaving each theorem proof as `sorry`.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.BooleanAlgebra

namespace SFM

/-- Exact submodularity on `Finset (Fin n)`. -/
def IsSubmodular {n : ℕ} (f : Finset (Fin n) → ℝ) : Prop :=
  ∀ A B : Finset (Fin n), f (A ∪ B) + f (A ∩ B) ≤ f A + f B

/-- Base polyhedron `B(f)` (for normalized `f ∅ = 0`). -/
def InBasePolyhedron {n : ℕ} (f : Finset (Fin n) → ℝ) (y : Fin n → ℝ) : Prop :=
  (∀ S : Finset (Fin n), ∑ i ∈ S, y i ≤ f S) ∧
  (∑ i : Fin n, y i = f Finset.univ)

/-- Adaptive deterministic value-oracle decision tree of query depth `q`. -/
inductive DetQueryTree (n : ℕ) : ℕ → Type
  | output (S : Finset (Fin n)) : DetQueryTree n 0
  | query {q : ℕ} (Q : Finset (Fin n)) (next : ℝ → DetQueryTree n q) : DetQueryTree n (q + 1)

/-- Execution of a deterministic value-oracle query tree on a set function `f`. -/
def evalTree {n : ℕ} : {q : ℕ} → DetQueryTree n q → (Finset (Fin n) → ℝ) → Finset (Fin n)
  | 0, .output S, _ => S
  | _ + 1, .query Q next, f => evalTree (next (f Q)) f

/-- Exact SFM solvability in `q` deterministic value-oracle queries. -/
def SolvesSFM {n q : ℕ} (T : DetQueryTree n q) : Prop :=
  ∀ f : Finset (Fin n) → ℝ, IsSubmodular f →
    ∀ S : Finset (Fin n), f (evalTree T f) ≤ f S

/-- Starter example (replace): Edmonds weak duality `∑ i, min (y i) 0 ≤ f S` for any `y ∈ B(f)`. -/
theorem edmonds_weak_duality_example {n : ℕ} (f : Finset (Fin n) → ℝ) (y : Fin n → ℝ)
    (hy : InBasePolyhedron f y) (S : Finset (Fin n)) :
    ∑ i : Fin n, min (y i) 0 ≤ f S := by
  sorry

end SFM
