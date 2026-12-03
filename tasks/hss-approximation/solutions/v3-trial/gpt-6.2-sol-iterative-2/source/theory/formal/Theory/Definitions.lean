import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Data.Nat.Sqrt
import Mathlib.Tactic

open scoped BigOperators

namespace HSSApprox

abbrev Index (L k : ℕ) := Fin (2 ^ (L + 1) * k)
abbrev Square (L k : ℕ) := Matrix (Index L k) (Index L k) ℝ

def nodeIndices (L k depth node : ℕ) : Finset (Index L k) :=
  Finset.univ.filter (fun i =>
    node * (2 ^ (L - depth + 1) * k) ≤ i.val ∧
    i.val < (node + 1) * (2 ^ (L - depth + 1) * k))

def cutRow {n : Type*} [Fintype n] [DecidableEq n]
    (I : Finset n) (A : Matrix n n ℝ) :
    Matrix {i // i ∈ I} {j // j ∉ I} ℝ :=
  A.submatrix Subtype.val Subtype.val

def cutCol {n : Type*} [Fintype n] [DecidableEq n]
    (I : Finset n) (A : Matrix n n ℝ) :
    Matrix {i // i ∉ I} {j // j ∈ I} ℝ :=
  A.submatrix Subtype.val Subtype.val

noncomputable def IsHSS {L k : ℕ} (A : Square L k) : Prop :=
  ∀ d j : ℕ, 1 ≤ d → d ≤ L → j < 2 ^ d →
    (cutRow (nodeIndices L k d j) A).rank ≤ k ∧
    (cutCol (nodeIndices L k d j) A).rank ≤ k

noncomputable def frobSq {a b : Type*} [Fintype a] [Fintype b]
    (A : Matrix a b ℝ) : ℝ :=
  ∑ i, ∑ j, (A i j)^2

noncomputable def optimalSq {L k : ℕ} (A : Square L k) : ℝ :=
  sInf {e | ∃ B : Square L k, IsHSS B ∧ e = frobSq (A - B)}

def checkpointH (L : ℕ) : ℕ := max 1 (Nat.log 2 L / 2)
def checkpointD (L : ℕ) : ℕ := max 1 (L - checkpointH L)
def checkpointM (L : ℕ) : ℕ := (checkpointD L + checkpointH L - 1) / checkpointH L
def checkpointP (L k : ℕ) : ℕ := k * checkpointH L
def checkpointS (L k : ℕ) : ℕ := 256 * checkpointP L k
def checkpointDepth (L j : ℕ) : ℕ := min (j * checkpointH L) (checkpointD L)

def checkpointR (L k : ℕ) : ℕ :=
  max (2 ^ (L - checkpointD L + 1) * k)
    ((Finset.range (checkpointM L)).sup fun j =>
      2 ^ (checkpointDepth L (j+1) - checkpointDepth L j) * checkpointP L k)

def useBinary (L k : ℕ) : Prop :=
  12 * (1 + 2^175 * L) * checkpointH L ≤
    512 * (k+1) * (checkpointH L + 2^175 * checkpointM L)

instance (L k : ℕ) : Decidable (useBinary L k) :=
  inferInstanceAs (Decidable (_ ≤ (_ : ℕ)))

def batchOne (L k : ℕ) : ℕ :=
  if useBinary L k then 1024 * k * L else 4 * checkpointS L k * checkpointM L
def batchTwo (L k : ℕ) : ℕ :=
  if useBinary L k then 2*k*L+2*k
  else 2 * checkpointP L k * checkpointM L + checkpointR L k

noncomputable def factor (L k : ℕ) : ℝ :=
  min (12 * (1 + (2 : ℝ)^175 * L))
    (512 * ((k : ℝ) + 1) * (1 + (2 : ℝ)^175 * checkpointM L / checkpointH L))

abbrev Query (n : Type*) := Bool × (n → ℝ)

structure TwoBatch (n : Type*) (q₁ q₂ : ℕ) where
  first : Fin q₁ → Query n
  second : (Fin q₁ → n → ℝ) → Fin q₂ → Query n
  finish : (Fin q₁ → n → ℝ) → (Fin q₂ → n → ℝ) → Matrix n n ℝ

noncomputable def answer {n : Type*} [Fintype n]
    (A : Matrix n n ℝ) (x : Query n) : n → ℝ :=
  if x.1 then A.transpose.mulVec x.2 else A.mulVec x.2

noncomputable def TwoBatch.run {n : Type*} [Fintype n] {q₁ q₂ : ℕ}
    (P : TwoBatch n q₁ q₂) (A : Matrix n n ℝ) : Matrix n n ℝ :=
  let y₁ := fun j => answer A (P.first j)
  P.finish y₁ (fun j => answer A (P.second y₁ j))

def frontHeight (L : ℕ) : ℕ := (L-1).sqrt+1
def frontDepth (L : ℕ) : ℕ := max 1 (L-frontHeight L)
def frontCount (L : ℕ) : ℕ := (frontDepth L+frontHeight L-1)/frontHeight L
def outerRank (L k : ℕ) : ℕ := k*frontCount L
def innerRank (L k : ℕ) : ℕ := k+2*outerRank L k
def frontBatchOne (L k : ℕ) : ℕ := 1024*outerRank L k*frontCount L
def frontBatchTwo (L k : ℕ) : ℕ :=
  2*outerRank L k*frontCount L + 1024*innerRank L k*frontHeight L
def frontBatchThree (L k : ℕ) : ℕ := (2*frontHeight L+2)*innerRank L k

noncomputable def frontFactor (L k : ℕ) : ℝ :=
  (2 : ℝ)^15 * ((k : ℝ)+1) * (1+(2 : ℝ)^175)^2 * (1+frontHeight L)

structure ThreeBatch (n : Type*) (q₁ q₂ q₃ : ℕ) where
  first : Fin q₁ → Query n
  second : (Fin q₁ → n → ℝ) → Fin q₂ → Query n
  third : (Fin q₁ → n → ℝ) → (Fin q₂ → n → ℝ) → Fin q₃ → Query n
  finish : (Fin q₁ → n → ℝ) → (Fin q₂ → n → ℝ) → (Fin q₃ → n → ℝ) → Matrix n n ℝ

noncomputable def ThreeBatch.run {n : Type*} [Fintype n] {q₁ q₂ q₃ : ℕ}
    (P : ThreeBatch n q₁ q₂ q₃) (A : Matrix n n ℝ) : Matrix n n ℝ :=
  let y₁ := fun j => answer A (P.first j)
  let y₂ := fun j => answer A (P.second y₁ j)
  P.finish y₁ y₂ (fun j => answer A (P.third y₁ y₂ j))

def modulated {n a : Type*} (X label : Matrix n a ℝ) : Matrix n a ℝ :=
  fun i j => label i j * X i j

def flip {ι : Type*} [DecidableEq ι] (i : ι) (s : ι → Bool) : ι → Bool :=
  fun j => if i = j then !s j else s j

def sign {ι : Type*} (s : ι → Bool) (j : ι) : ℝ := if s j then 1 else -1

noncomputable def readDiag {ι a b : Type*} [Fintype ι]
    (T : ι → ι → Matrix a b ℝ) (s : ι → Bool) (i : ι) : Matrix a b ℝ :=
  fun u v => sign s i * ∑ j, sign s j * T i j u v

def viewBlock {ι a b : Type*}
    (T : Matrix (ι × a) (ι × b) ℝ) (i j : ι) : Matrix a b ℝ :=
  fun u v => T (i,u) (j,v)

end HSSApprox
