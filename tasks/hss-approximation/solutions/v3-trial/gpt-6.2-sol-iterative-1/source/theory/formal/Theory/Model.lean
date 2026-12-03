import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open scoped BigOperators Matrix

namespace HSSApprox

abbrev RMat (a b : Type*) := Matrix a b ℝ
abbrev Size (L k : ℕ) := 2 ^ (L + 1) * k

/-- Node containing a physical index, for consecutive dyadic intervals. -/
def blockId (n ell : ℕ) (i : Fin n) : ℕ := i.val / (n / 2 ^ ell)

abbrev Inside (n ell b : ℕ) := {i : Fin n // blockId n ell i = b}
abbrev Outside (n ell b : ℕ) := {i : Fin n // blockId n ell i ≠ b}

def cutRow {n : ℕ} (A : RMat (Fin n) (Fin n)) (ell b : ℕ) :
    RMat (Inside n ell b) (Outside n ell b) :=
  A.submatrix Subtype.val Subtype.val

def cutCol {n : ℕ} (A : RMat (Fin n) (Fin n)) (ell b : ℕ) :
    RMat (Outside n ell b) (Inside n ell b) :=
  A.submatrix Subtype.val Subtype.val

/-- The rank-constrained off-diagonal block rows and columns of the problem. -/
def IsHSS (L k : ℕ) (A : RMat (Fin (Size L k)) (Fin (Size L k))) : Prop :=
  ∀ ell b : ℕ, 1 ≤ ell → ell ≤ L → b < 2 ^ ell →
    (cutRow A ell b).rank ≤ k ∧ (cutCol A ell b).rank ≤ k

def frobSq {m n : Type*} [Fintype m] [Fintype n] (A : RMat m n) : ℝ :=
  ∑ i, ∑ j, (A i j) ^ 2

def frobInner {m n : Type*} [Fintype m] [Fintype n] (A B : RMat m n) : ℝ :=
  ∑ i, ∑ j, A i j * B i j

noncomputable def optSq {L k : ℕ} (A : RMat (Fin (Size L k)) (Fin (Size L k))) : ℝ :=
  sInf {x : ℝ | ∃ C : RMat (Fin (Size L k)) (Fin (Size L k)), IsHSS L k C ∧
    x = frobSq (A - C)}

def pWidth (k : ℕ) := 64*k
def tWidth (k : ℕ) := 64*k
def pathDim (L k : ℕ) := k*(L+2)
def fitWidth (L k : ℕ) := 2*pathDim L k+2
def columns (L k : ℕ) : ℕ := 2*L*(pWidth k+tWidth k)+fitWidth L k
def localConstant : ℝ := 2 + 48*32^4

def codedInput {n b p w : Type*} [Fintype p]
    (block : n → b) (G : RMat n p) (C : b → RMat p w) : RMat n w :=
  fun i j => ∑ u, G i u * C (block i) u j

def outsideInput {n b w : Type*} [DecidableEq b]
    (block : n → b) (i₀ : b) (X : RMat n w) : RMat n w :=
  fun i j => if block i = i₀ then 0 else X i j

def splitSet (n L : ℕ) (i j : Fin n) : Finset ℕ :=
  (Finset.range (L+1)).filter
    (fun h => blockId n (h+1) i ≠ blockId n (h+1) j ∨ h = L)

/-- The first depth at which a pair separates. The extra value `L+1`
represents the leaf diagonal. -/
def splitDepth (n L : ℕ) (i j : Fin n) : ℕ :=
  (splitSet n L i j).min'
      (by
        refine ⟨L, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (Nat.lt_succ_self _), ?_⟩⟩
        exact Or.inr rfl) + 1

/-- The matrices on directed sibling blocks are a disjoint partition
of the off-diagonal entries relative to the leaves. -/
def siblingPart {n : ℕ} (L h : ℕ) (A : RMat (Fin n) (Fin n)) :
    RMat (Fin n) (Fin n) :=
  fun i j => if splitDepth n L i j = h then A i j else 0

def IsOrthProj {n : Type*} [Fintype n] (P : RMat n n) : Prop :=
  Pᵀ = P ∧ P * P = P

def diagAt {n : ℕ} (ell : ℕ) (P : RMat (Fin n) (Fin n)) : Prop :=
  ∀ i j, blockId n ell i ≠ blockId n ell j → P i j = 0

/-- Deterministic data needed to specify lifted nested bases. `lift ell b`
is padded to the physical index set. Its restriction to any descendant
block is expressed using that block's basis and the product of transfers. -/
structure NestedLifts (n L k : ℕ) where
  lift : ℕ → ℕ → RMat (Fin n) (Fin k)
  link : ℕ → ℕ → ℕ → RMat (Fin k) (Fin k)
  restrict_link : ∀ h ell b (i : Fin n), 1 ≤ h → h ≤ ell → ell ≤ L →
      blockId n ell i = b →
      ∀ a, lift h (blockId n h i) i a = (lift ell b * link h ell b) i a

/-- Entry form of the telescoping assembly with only sibling
couplings at internal nodes and an unrestricted leaf diagonal. -/
def assemble {n L k : ℕ} (U V : NestedLifts n L k)
    (C : ℕ → ℕ → RMat (Fin k) (Fin k)) (D : RMat (Fin n) (Fin n)) :
    RMat (Fin n) (Fin n) :=
  fun i j =>
    let h := splitDepth n L i j
    if h ≤ L then ((U.lift h (blockId n h i) * C h (blockId n h i)) *
          (V.lift h (blockId n h j))ᵀ) i j
    else D i j

/-- Optimality condition on the left singular frame used after nullification. -/
def TopFrame {a t k : Type*} [Fintype a] [DecidableEq a] [Fintype t]
    [Fintype k] [DecidableEq k] (F : RMat a t) (U : RMat a k) : Prop :=
  Uᵀ * U = 1 ∧
  ∀ V : RMat a k, Vᵀ * V = 1 →
    frobSq ((1 - U * Uᵀ)*F) ≤ frobSq ((1 - V * Vᵀ)*F)

end HSSApprox
