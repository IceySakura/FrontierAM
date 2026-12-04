import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Tactic

namespace GalerkinAMG

open Matrix
open scoped BigOperators

noncomputable section

abbrev Sq (n : ℕ) := Matrix (Fin n) (Fin n) ℝ
abbrev Rect (n k : ℕ) := Matrix (Fin n) (Fin k) ℝ
abbrev Vec (n : ℕ) := Fin n → ℝ

def edge {n : ℕ} (A : Sq n) (i j : Fin n) : Prop :=
  i ≠ j ∧ A i j ≠ 0

def ground {n : ℕ} (A : Sq n) (i : Fin n) : ℝ := ∑ j, A i j

/-- Under off-diagonal nonpositivity the row sum is exactly the diagonal
    minus the absolute off-diagonal row sum. Strict rows have a path of length zero. -/
def IsSWCDDM {n : ℕ} (A : Sq n) : Prop :=
  A.IsSymm ∧
  (∀ i j, i ≠ j → A i j ≤ 0) ∧
  (∀ i, 0 ≤ ground A i) ∧
  (∀ i, ∃ j, Relation.ReflTransGen (edge A) i j ∧ 0 < ground A j)

def PolyBounded {n : ℕ} (A : Sq n) (c : ℕ) : Prop :=
  ∀ i j, |A i j| ≤ (n : ℝ)^c ∧ ∃ z : ℤ, (n : ℝ)^c * A i j = (z : ℝ)

def energy {n : ℕ} (A : Sq n) (x : Vec n) : ℝ :=
  x ⬝ᵥ A.mulVec x

def galerkin {n k : ℕ} (A : Sq n) (P : Rect n k) : Sq k :=
  Pᵀ * A * P

def legalSmoother {n : ℕ} (A M : Sq n) : Prop :=
  (M + Mᵀ - A).PosDef

/-- An order is a rank permutation: smaller ranks are visited first. -/
def ssor {n : ℕ} (A : Sq n) (order : Equiv.Perm (Fin n)) (ω : ℝ) : Sq n :=
  fun i j => if i = j then A i i / ω else if order j < order i then A i j else 0

def SpectralEquiv {n : ℕ} (A Z : Sq n) (a b : ℝ) : Prop :=
  ∀ x, a * energy A x ≤ (A.mulVec x) ⬝ᵥ (Z.mulVec (A.mulVec x)) ∧
    (A.mulVec x) ⬝ᵥ (Z.mulVec (A.mulVec x)) ≤ b * energy A x

def nnz {n k : ℕ} (A : Rect n k) : ℕ :=
  (Finset.univ.filter fun ij : Fin n × Fin k => A ij.1 ij.2 ≠ 0).card

def offnnz {n : ℕ} (A : Sq n) : ℕ := by
  classical
  exact (Finset.univ.filter fun ij : Fin n × Fin n => edge A ij.1 ij.2).card

def rootP {n k : ℕ} (root : Fin n → Option (Fin k)) : Rect n k :=
  fun i j => if root i = some j then 1 else 0

def connectedFibers {n k : ℕ} (A : Sq n) (root : Fin n → Option (Fin k)) : Prop :=
  ∀ i j a, root i = some a → root j = some a →
    Relation.ReflTransGen (fun u v => edge A u v ∧ root u = some a ∧ root v = some a) i j

/-- The directed count is at most six times the vertex count after any
    connected contraction and deletion. In particular this holds for planar graphs. -/
def SparseRootMinors {n : ℕ} (A : Sq n) : Prop :=
  ∀ (k : ℕ) (root : Fin n → Option (Fin k)), connectedFibers A root →
    offnnz (galerkin A (rootP root)) ≤ 6*k

def pre {n : ℕ} (A M : Sq n) (ν : ℕ) : Sq n :=
  (1 - M⁻¹ * A)^ν

def post {n : ℕ} (A M : Sq n) (ν : ℕ) : Sq n :=
  pre A (Mᵀ) ν

def coarseOperator {k : ℕ} (Ac Ec : Sq k) (γ : ℕ) : Sq k :=
  (1 - Ec^γ) * Ac⁻¹

def stepError {n k : ℕ} (A M : Sq n) (P : Rect n k) (ν γ : ℕ)
    (Ec : Sq k) : Sq n :=
  post A M ν * (1 - P * coarseOperator (galerkin A P) Ec γ * Pᵀ * A) * pre A M ν

/-- The dependent index requires the child matrix to be the exact Galerkin product. -/
inductive Hierarchy : {n : ℕ} → Sq n → Type
  | leaf {n : ℕ} {A : Sq n} : Hierarchy A
  | step {n k : ℕ} {A : Sq n} (P : Rect n k) (M : Sq n) (ν γ : ℕ) :
    Hierarchy (galerkin A P) → Hierarchy A

def Hierarchy.E {n : ℕ} {A : Sq n} : Hierarchy A → Sq n
  | .leaf => 0
  | .step P M ν γ H => stepError A M P ν γ H.E

def Hierarchy.Z {n : ℕ} {A : Sq n} (H : Hierarchy A) : Sq n :=
  (1 - H.E) * A⁻¹

def Hierarchy.cycleWork {n : ℕ} {A : Sq n} : Hierarchy A → ℕ
  | .leaf => n*n
  | .step P _ ν γ H => (2*ν+1)*nnz A + 2*nnz P + γ*H.cycleWork

def Hierarchy.coarseSize {n : ℕ} {A : Sq n} : Hierarchy A → ℕ
  | .leaf => n
  | .step _ _ _ _ H => H.coarseSize

def Hierarchy.injectiveTransfers {n : ℕ} {A : Sq n} : Hierarchy A → Prop
  | .leaf => True
  | .step P _ _ _ H => Function.Injective P.mulVec ∧ H.injectiveTransfers

def Hierarchy.orderedRootV {n : ℕ} {A : Sq n} : Hierarchy A → Prop
  | .leaf => A.PosDef
  | .step (k := k) P M ν γ H =>
    0 < k ∧ k < n ∧ ν = 1 ∧ γ = 1 ∧
    (∃ root : Fin n → Option (Fin k), P = rootP root ∧ connectedFibers A root) ∧
    Function.Injective P.mulVec ∧
    (∃ order : Equiv.Perm (Fin n), M = ssor A order 1) ∧
    legalSmoother A M ∧ H.orderedRootV

/-- Energy decrease after one symmetric correction with a supplied coarse operator. -/
def stepGain {n k : ℕ} (A M : Sq n) (P : Rect n k) (ν : ℕ)
    (D : Sq k) (x : Vec n) : ℝ :=
  let u := (pre A M ν).mulVec x
  let t := Pᵀ.mulVec (A.mulVec u)
  energy A x - energy A u + (t ⬝ᵥ D.mulVec t)

/-- The two matrix bounds used by the residual proof of (9). `ξ` is the
    additive loss constant minus one. This data does not refer to the child
    solve, a two-grid convergence rate, or the parent cycle. -/
def LocalResidualWitness {n k : ℕ} (A M : Sq n) (P : Rect n k) (ν : ℕ)
    (τ ξ : ℝ) : Prop :=
  Function.Injective P.mulVec ∧ 1 ≤ τ ∧ 0 ≤ ξ ∧
    ∃ readC : Fin k ↪ Fin n,
    ∀ x,
      let u := (pre A M ν).mulVec x
      let y := u ∘ readC
      energy A u ≤ energy A x ∧
      energy (galerkin A P) y ≤ τ * energy A u ∧
      ((A.mulVec u) ⬝ᵥ (u - P.mulVec y))^2 ≤
        ξ * (energy A x - energy A u) * energy A u

def Hierarchy.VBound {n : ℕ} {A : Sq n} (H : Hierarchy A) : ℝ → Prop :=
  match H with
  | .leaf => fun b => 0 < b ∧ b ≤ 1
  | .step P M ν γ G => fun b =>
      γ = 1 ∧ ∃ (τ ξ bc : ℝ), 0 < b ∧ 0 < bc ∧ bc ≤ 1 ∧
        b ≤ bc / (τ + bc * (1+ξ)) ∧
        LocalResidualWitness A M P ν τ ξ ∧ G.VBound bc

def Hierarchy.WorkData {n : ℕ} {A : Sq n} : Hierarchy A → Prop
  | .leaf => n ≤ 24
  | .step (k := k) P _ ν γ H =>
      ν = 1 ∧ γ = 1 ∧ 32*k ≤ 19*n ∧ nnz A ≤ 7*n ∧ nnz P ≤ n ∧ H.WorkData

def Hierarchy.depth {n : ℕ} {A : Sq n} : Hierarchy A → ℕ
  | .leaf => 0
  | .step _ _ _ _ H => H.depth + 1

/-- Local data obtained in the graph construction: the 64 is the
    relative transfer inflation, and 31 bounds the squared residual factor. -/
def Hierarchy.RootBounds {n : ℕ} {A : Sq n} : Hierarchy A → Prop
  | .leaf => n = 1
  | .step (k := k) P M ν γ H =>
      ν = 1 ∧ γ = 1 ∧ 32*k ≤ 19*n ∧
        LocalResidualWitness A M P ν 64 31 ∧ H.RootBounds

def isFine {n k : ℕ} (readC : Fin k ↪ Fin n) (i : Fin n) : Prop :=
  i ∉ Set.range readC

structure HeavyRootChoice {n k : ℕ} (A : Sq n) (r : Fin n → Option (Fin k))
    (readC : Fin k ↪ Fin n) : Prop where
  anchor : ∀ a, r (readC a) = some a
  weight : ∀ i, isFine readC i → match r i with
    | none => A i i ≤ 32 * ground A i
    | some a => A i i ≤ 32 * (-A i (readC a))

def diagEnergy {n : ℕ} (A : Sq n) (x : Vec n) : ℝ :=
  ∑ i, A i i * (x i)^2

def edgeWeight {n : ℕ} (A : Sq n) (i j : Fin n) : ℝ :=
  if i = j then 0 else -A i j

def internalWeight {n k : ℕ} (A : Sq n) (readC : Fin k ↪ Fin n) (i j : Fin n) : ℝ := by
  classical
  exact if isFine readC i ∧ isFine readC j then edgeWeight A i j else 0

inductive Phase where
  | a | b | c | d

def Phase.next : Phase → Phase
  | .a => .b | .b => .c | .c => .d | .d => .a

def Phase.repeats : Phase → ℕ
  | .a => 1 | _ => 2

def Phase.workCoeff : Phase → ℕ
  | .a => 13000 | .b => 21853 | .c => 18383 | .d => 15461

def Phase.conditionCoeff : Phase → ℝ
  | .a => 8 | .b => 19/4 | .c => 57/10 | .d => 34/5

def Phase.inverseGain (p : Phase) (n : ℕ) : ℝ :=
  p.conditionCoeff * (n : ℝ)^7 - 13/4

def Hierarchy.retime {n : ℕ} {A : Sq n} : Hierarchy A → Phase → Hierarchy A
  | .leaf, _ => .leaf
  | .step P M ν _ H, p => .step P M ν p.repeats (H.retime p.next)

end
end GalerkinAMG
