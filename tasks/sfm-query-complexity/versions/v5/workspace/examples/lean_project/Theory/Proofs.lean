/-
Solution module (statements + complete proofs, no `sorry`, no custom `axiom`,
must NOT import `Theory.Statements`).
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
  have h1 : ∑ i : Fin n, min (y i) 0 ≤ ∑ i ∈ S, min (y i) 0 := by
    have hsplit : ∑ i : Fin n, min (y i) 0 =
        (∑ i ∈ S, min (y i) 0) + ∑ i ∈ Sᶜ, min (y i) 0 := by
      rw [← Finset.sum_union disjoint_compl_right, Finset.union_compl]
    have hnonpos : ∑ i ∈ Sᶜ, min (y i) 0 ≤ 0 :=
      Finset.sum_nonpos (fun i _ => min_le_right (y i) 0)
    rw [hsplit]
    exact add_le_of_nonpos_right hnonpos
  have h2 : ∑ i ∈ S, min (y i) 0 ≤ ∑ i ∈ S, y i :=
    Finset.sum_le_sum (fun i _ => min_le_left (y i) 0)
  exact le_trans (le_trans h1 h2) (hy.1 S)

end SFM
