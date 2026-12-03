import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Combinatorics.SimpleGraph.Acyclic

namespace GalerkinAMG

open scoped Matrix
open Finset Matrix

noncomputable section

abbrev Mat (n k : ℕ) := Matrix (Fin n) (Fin k) ℝ

def edge {n : ℕ} (A : Mat n n) (i j : Fin n) : Prop :=
  i ≠ j ∧ A i j ≠ 0

def weight {n : ℕ} (A : Mat n n) (i j : Fin n) : ℝ :=
  if i = j then 0 else -(A i j)

def surplus {n : ℕ} (A : Mat n n) (i : Fin n) : ℝ :=
  A i i - ∑ j, weight A i j

def IsSWCDDM {n : ℕ} (A : Mat n n) : Prop :=
  A.IsSymm ∧
  (∀ i j, i ≠ j → A i j ≤ 0) ∧
  (∀ i, 0 ≤ surplus A i) ∧
  (∀ i, ∃ j, Relation.ReflTransGen (edge A) i j ∧ 0 < surplus A j)

def PolynomialWeights {n : ℕ} (A : Mat n n) (c : ℕ) : Prop :=
  ∀ i j, |A i j| ≤ (n : ℝ)^c ∧ ∃ z : ℤ, (n : ℝ)^c * A i j = (z : ℝ)

def HasBags {n : ℕ} (A : Mat n n) (b : ℕ) : Prop :=
  ∃ (t : ℕ) (T : SimpleGraph (Fin t)) (bag : Fin t → Finset (Fin n)),
    T.IsTree ∧ (∀ v, (bag v).card ≤ b) ∧
    (∀ i, ∃ v, i ∈ bag v) ∧
    (∀ i j, edge A i j → ∃ v, i ∈ bag v ∧ j ∈ bag v) ∧
    (∀ i, (T.induce {v | i ∈ bag v}).Connected)

def galerkin {n k : ℕ} (A : Mat n n) (P : Mat n k) : Mat k k :=
  Pᵀ * A * P

def forwardGS {n : ℕ} (A : Mat n n) (rank : Fin n ≃ Fin n) : Mat n n :=
  of fun i j => if rank j ≤ rank i then A i j else 0

def LegalSmoother {n : ℕ} (A M : Mat n n) : Prop :=
  (∃ rank : Fin n ≃ Fin n, M = forwardGS A rank) ∧ (M + Mᵀ - A).PosDef

def coarseFirst {n k : ℕ} (keep : Fin k ↪ Fin n) (rank : Fin n ≃ Fin n) : Prop :=
  ∀ i, i ∉ Set.range keep → ∀ j, rank (keep j) < rank i

def fineIndependent {n k : ℕ} (A : Mat n n) (keep : Fin k ↪ Fin n) : Prop :=
  ∀ i j, i ∉ Set.range keep → j ∉ Set.range keep → i ≠ j → A i j = 0

def harmonic {n k : ℕ} (A : Mat n n) (keep : Fin k ↪ Fin n) : Mat n k := by
  classical
  exact of fun i j =>
    if i = keep j then 1 else
    if i ∈ Set.range keep then 0 else - A i (keep j) / A i i

def nnz {n k : ℕ} (A : Mat n k) : ℕ := by
  classical
  exact (univ.filter fun ij : Fin n × Fin k => A ij.1 ij.2 ≠ 0).card

inductive Hierarchy : ℕ → Type
  | terminal (n : ℕ) : Hierarchy n
  | level {n k : ℕ} (k_pos : 0 < k) (decreases : k < n)
      (P : Mat n k) (rank : Fin n ≃ Fin n) (gamma : ℕ)
      (next : Hierarchy k) : Hierarchy n

def coarsest {n : ℕ} : Hierarchy n → ℕ
  | .terminal n => n
  | .level _ _ _ _ _ next => coarsest next

def cycleWork {n : ℕ} (A : Mat n n) (h : Hierarchy n) : ℕ :=
  match h with
  | .terminal n => n^3
  | .level _ _ P _ gamma next =>
      3 * nnz A + 2 * nnz P + gamma * cycleWork (galerkin A P) next

def cycleError {n : ℕ} (A : Mat n n) (h : Hierarchy n) : Mat n n :=
  match h with
  | .terminal _ => 0
  | .level _ _ P rank gamma next =>
      let G := forwardGS A rank
      let Ac := galerkin A P
      (1 - (Gᵀ)⁻¹ * A) *
        (1 - P * (1 - cycleError Ac next ^ gamma) * Ac⁻¹ * Pᵀ * A) *
        (1 - G⁻¹ * A)

def cycle {n : ℕ} (A : Mat n n) (h : Hierarchy n) : Mat n n :=
  (1 - cycleError A h) * A⁻¹

def SpectralEquiv {n : ℕ} (A Z : Mat n n) (a b : ℝ) : Prop :=
  ∀ x : Fin n → ℝ,
    a * (x ⬝ᵥ A.mulVec x) ≤ (A.mulVec x) ⬝ᵥ (Z.mulVec (A.mulVec x)) ∧
    (A.mulVec x) ⬝ᵥ (Z.mulVec (A.mulVec x)) ≤ b * (x ⬝ᵥ A.mulVec x)

def LegalHierarchy {n : ℕ} (A : Mat n n) (h : Hierarchy n) : Prop :=
  A.PosDef ∧ match h with
  | .terminal _ => True
  | .level _ _ P rank gamma next =>
      0 < gamma ∧ LegalSmoother A (forwardGS A rank) ∧
      LegalHierarchy (galerkin A P) next

def HarmonicSchedule {n : ℕ} (A : Mat n n) (h : Hierarchy n) : Prop :=
  match h with
  | .terminal n => n = 1
  | .level (k := k) _ _ P rank gamma next =>
      gamma = 1 ∧
      (∃ keep : Fin k ↪ Fin n,
        P = harmonic A keep ∧ fineIndependent A keep ∧ coarseFirst keep rank) ∧
      HarmonicSchedule (galerkin A P) next

def rowNnz {n k : ℕ} (P : Mat n k) (i : Fin n) : ℕ := by
  classical
  exact (univ.filter fun j : Fin k => P i j ≠ 0).card

def BoundedRows {n : ℕ} (b : ℕ) (h : Hierarchy n) : Prop :=
  match h with
  | .terminal _ => True
  | .level _ _ P _ _ next =>
      (∀ i, rowNnz P i ≤ b) ∧ BoundedRows b next

def stepCharges {n : ℕ} (A : Mat n n) (h : Hierarchy n) : List ℕ :=
  match h with
  | .terminal _ => []
  | .level _ _ P _ _ next =>
      (3 * nnz A + 2 * nnz P) :: stepCharges (galerkin A P) next

def Contracts : List ℕ → Prop
  | [] => True
  | [_] => True
  | t :: u :: rest => 6*u ≤ 5*t ∧ Contracts (u :: rest)

def RoundBound (b t : ℕ) (costs : List ℕ) : Prop :=
  costs.length ≤ b ∧ ∀ x ∈ costs, x ≤ 44 * b^2 * t

def IsBridge {n : ℕ} (A : Mat n n) (u v : Fin n) : Prop :=
  edge A u v ∧ ¬ Relation.ReflTransGen
    (fun i j => edge A i j ∧ ¬ ((i = u ∧ j = v) ∨ (i = v ∧ j = u))) u v

def BridgePartition {n k : ℕ} (A : Mat n n) (g : Fin n → Fin k) : Prop :=
  Function.Surjective g ∧
    ∀ i j, g i = g j ↔ Relation.ReflTransGen
      (fun u v => edge A u v ∧ ¬ IsBridge A u v) i j

def blockDegree {n k : ℕ} (A : Mat n n) (g : Fin n → Fin k) (i : Fin n) : ℝ :=
  ∑ j, if g j = g i then weight A i j else 0

def BridgeBlockGap {n : ℕ} (A : Mat n n) (δ η : ℝ) : Prop :=
  ∃ (k : ℕ) (g : Fin n → Fin k), BridgePartition A g ∧
    (∀ i, (∃ j, j ≠ i ∧ g i = g j) → A i i ≤ (1 + η) * blockDegree A g i) ∧
    ∀ u : Fin k, ∀ x : Fin n → ℝ, ∃ z : ℝ,
      δ * (∑ i, if g i = u then blockDegree A g i * (x i - z)^2 else 0) ≤
        (∑ i, ∑ j, if g i = u ∧ g j = u then weight A i j * (x i - x j)^2 else 0) / 2

def TridiagonalSupport {n : ℕ} (A : Mat n n) : Prop :=
  ∀ i j, A i j ≠ 0 → i.val ≤ j.val + 1 ∧ j.val ≤ i.val + 1

end

end GalerkinAMG
