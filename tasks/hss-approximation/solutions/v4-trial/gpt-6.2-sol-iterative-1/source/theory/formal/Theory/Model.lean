import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic

open scoped BigOperators Matrix

namespace HSSApprox

def n (L k : ℕ) : ℕ := 2 ^ (L + 1) * k
abbrev Ix (L k : ℕ) := Fin (n L k)
abbrev Mat (L k : ℕ) := Matrix (Ix L k) (Ix L k) ℝ

noncomputable def frobSq {a b : Type*} [Fintype a] [Fintype b] (M : Matrix a b ℝ) : ℝ :=
  ∑ i, ∑ j, (M i j)^2

def signBit {b : Type*} (s : b → Bool) (i : b) : ℝ :=
  if s i then 1 else -1

def signedRows {b c : Type*} (C : Matrix b c ℝ) (s : b → Bool) : Matrix b c ℝ :=
  fun i j => signBit s i * C i j

def owner {L k : ℕ} (ell : ℕ) (i : Ix L k) : ℕ :=
  i.val / (n L k / 2^ell)

abbrev InNode {L k : ℕ} (ell id : ℕ) := {i : Ix L k // owner ell i = id}
abbrev OutNode {L k : ℕ} (ell id : ℕ) := {i : Ix L k // owner ell i ≠ id}

def offRow {L k : ℕ} (A : Mat L k) (ell id : ℕ) :
    Matrix (InNode (L := L) (k := k) ell id) (OutNode (L := L) (k := k) ell id) ℝ :=
  A.submatrix Subtype.val Subtype.val

def offCol {L k : ℕ} (A : Mat L k) (ell id : ℕ) :
    Matrix (OutNode (L := L) (k := k) ell id) (InNode (L := L) (k := k) ell id) ℝ :=
  A.submatrix Subtype.val Subtype.val

noncomputable def IsHSS {L k : ℕ} (A : Mat L k) : Prop :=
  ∀ ell id : ℕ, 1 ≤ ell → ell ≤ L → id < 2^ell →
    (offRow A ell id).rank ≤ k ∧ (offCol A ell id).rank ≤ k

noncomputable def optimum {L k : ℕ} (A : Mat L k) : ℝ :=
  sInf {x | ∃ B : Mat L k, IsHSS B ∧ x = frobSq (A - B)}

def r (k : ℕ) : ℕ := 2*k+8
def d (L k : ℕ) : ℕ := (L+2)*k
def p (L k : ℕ) : ℕ := 2*d L k+2
def q (L k : ℕ) : ℕ := 4*r k*L+p L k

noncomputable def factor (L k : ℕ) : ℝ :=
  2 * (1 + (d L k : ℝ) / ((d L k : ℝ) + 1)) * (3072 * Real.exp 1 ^ 4 + 2) * L

/-- Levels are numbered 1 through L, represented by `j.val+1`. -/
structure Panels (L k : ℕ) where
  carrier : Bool → Fin L → Matrix (Ix L k) (Fin (r k)) ℝ
  tag : Bool → (j : Fin L) → Fin (2^(j.val+1)) → Matrix (Fin (r k)) (Fin (2*r k)) ℝ
  readout : Matrix (Ix L k) (Fin (p L k)) ℝ

abbrev PanelCoord (L k : ℕ) :=
  (Bool × Fin L × Ix L k × Fin (r k)) ⊕
  (Bool × (Σ j : Fin L, Fin (2^(j.val+1))) × Fin (r k) × Fin (2*r k)) ⊕
  (Ix L k × Fin (p L k))

def Panels.entry {L k : ℕ} (X : Panels L k) : PanelCoord L k → ℝ
  | .inl (s,j,i,a) => X.carrier s j i a
  | .inr (.inl (s,⟨j,i⟩,a,b)) => X.tag s j i a b
  | .inr (.inr (i,j)) => X.readout i j

noncomputable def Panels.input {L k : ℕ} (X : Panels L k) (s : Bool) (j : Fin L) :
    Matrix (Ix L k) (Fin (2*r k)) ℝ :=
  fun i b =>
    if h : owner (j.val+1) i < 2^(j.val+1) then
      (∑ a, X.carrier s j i a * X.tag s j ⟨owner (j.val+1) i,h⟩ a b) /
        Real.sqrt (r k : ℝ)
    else 0

abbrev Bases (L k : ℕ) := ℕ → ℕ → Matrix (Ix L k) (Fin k) ℝ

noncomputable def projector {L k : ℕ} (U : Matrix (Ix L k) (Fin k) ℝ) : Mat L k := U * Uᵀ

noncomputable def before {L k : ℕ} (U : Bases L k) (ell node : ℕ) : Mat L k :=
  if ell = L then Matrix.diagonal (fun i => if owner ell i = node then 1 else 0)
  else projector (U (ell+1) (2*node)) + projector (U (ell+1) (2*node+1))

noncomputable def admissible {L k : ℕ} (P : Mat L k)
    (U : Matrix (Ix L k) (Fin k) ℝ) : Prop :=
  Uᵀ * U = 1 ∧ P * U = U

noncomputable def mask {a b : Type*} (f : a → Prop) (g : b → Prop)
    (M : Matrix a b ℝ) : Matrix a b ℝ := by
  classical
  exact fun i j => if f i ∧ g j then M i j else 0

/-- Exact null and leading-left-frame conditions, expressed variationally. -/
noncomputable def Learned {L k : ℕ} (X : Panels L k) (Y : Fin L → Matrix (Ix L k) (Fin (2*r k)) ℝ)
    (s : Bool) (U : Bases L k) : Prop :=
  ∀ (j : Fin L) (i : Fin (2^(j.val+1))),
    ∃ (Q : Matrix (Fin (2*r k)) (Fin (r k)) ℝ),
      Qᵀ * Q = 1 ∧ X.tag s j i * Q = 0 ∧
      let P := before U (j.val+1) i.val
      let M := mask (fun a => owner (j.val+1) a = i.val) (fun _ => True) (Y j * Q)
      admissible P (U (j.val+1) i.val) ∧
      ∀ W, admissible P W →
        frobSq ((P - projector (U (j.val+1) i.val)) * M) ≤
          frobSq ((P - projector W) * M)

def sib (i : ℕ) : ℕ := if i % 2 = 0 then i+1 else i-1

/-- Coordinate injection of the leaf followed by its sibling bases, deep to shallow. -/
noncomputable def path {L k : ℕ} (V : Bases L k) (f : Fin (2^L)) :
    Matrix (Ix L k) (Fin (d L k)) ℝ :=
  fun i a =>
    if a.val < 2*k then
      if i.val = f.val * (2*k) + a.val then 1 else 0
    else
      let t := (a.val-2*k)/k
      let ell := L-t
      let node := sib (f.val/2^t)
      if h : (a.val-2*k)%k < k then V ell node i ⟨_,h⟩ else 0

abbrev Coeff {L k : ℕ} := Matrix (Ix L k) (Fin (d L k)) ℝ

noncomputable def PathFit {L k : ℕ} (H : Matrix (Ix L k) (Fin (p L k)) ℝ)
    (Y : Matrix (Ix L k) (Fin (p L k)) ℝ) (V : Bases L k) (C : Coeff (L := L) (k := k)) : Prop :=
  ∀ f : Fin (2^L),
    let R := (path V f)ᵀ * H
    let row := fun i : Ix L k => owner L i = f.val
    ∀ M : Coeff (L := L) (k := k),
      frobSq (mask row (fun _ => True) (C*R - Y)) ≤
        frobSq (mask row (fun _ => True) (M*R - Y))

noncomputable def fromPaths {L k : ℕ} (V : Bases L k) (C : Coeff (L := L) (k := k)) : Mat L k :=
  fun i j => if h : owner L i < 2^L then
    (C * (path V ⟨owner L i,h⟩)ᵀ) i j else 0

noncomputable def FixedSpace {L k : ℕ} (U V : Bases L k) (B : Mat L k) : Prop :=
  ∀ ell i : ℕ, 1 ≤ ell → ell ≤ L → i < 2^ell →
    let M := mask (fun a => owner ell a = i) (fun b => owner ell b = sib i) B
    projector (U ell i) * M * projector (V ell (sib i)) = M

/-- Relational form of the complete numerical construction, before numerical reductions. -/
noncomputable def Output {L k : ℕ} (A : Mat L k) (X : Panels L k) (B : Mat L k) : Prop :=
  ∃ (U V : Bases L k) (C : Coeff (L := L) (k := k)),
    Learned X (fun j => A * X.input false j) false U ∧
    Learned X (fun j => Aᵀ * X.input true j) true V ∧
    PathFit X.readout (A * X.readout) V C ∧
    FixedSpace U V B ∧
    ∀ D : Mat L k, FixedSpace U V D →
      frobSq (fromPaths V C - B) ≤ frobSq (fromPaths V C - D)

end HSSApprox
