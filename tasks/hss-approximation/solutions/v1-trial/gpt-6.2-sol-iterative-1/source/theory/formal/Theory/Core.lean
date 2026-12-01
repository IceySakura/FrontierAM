import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Data.Matrix.Basis
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
The greedy algorithm is described in physical coordinates, i.e. after lifting
the current compressed matrix by all previous block isometries. A local
orthogonal projector is characterized variationally by captured energy.
-/

open Finset Matrix
open scoped BigOperators

namespace HSSApprox

noncomputable section

abbrev Sites (γ : Type*) (k : ℕ) := γ × Fin k
abbrev Square (ι : Type*) := Matrix ι ι ℝ

def frobSq {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℝ) : ℝ :=
  ∑ j, ∑ i, (A i j) ^ 2

def diagonalPart {ι : Type*} (b : ι → ℕ) (A : Square ι) : Square ι :=
  Matrix.of fun i j => if b i = b j then A i j else 0

def offPart {ι : Type*} (b : ι → ℕ) (A : Square ι) : Square ι :=
  A - diagonalPart b A

def InBlock {ι : Type*} (b : ι → ℕ) (a : ℕ) := {i : ι // b i = a}
def OutsideBlock {ι : Type*} (b : ι → ℕ) (a : ℕ) := {i : ι // b i ≠ a}

instance {ι : Type*} [Fintype ι] (b : ι → ℕ) (a : ℕ) :
    Fintype (InBlock b a) := inferInstanceAs (Fintype {i : ι // b i = a})

instance {ι : Type*} [Fintype ι] (b : ι → ℕ) (a : ℕ) :
    Fintype (OutsideBlock b a) := inferInstanceAs (Fintype {i : ι // b i ≠ a})

def RankAcross {ι : Type*} [Fintype ι] (k : ℕ) (b : ι → ℕ) (A : Square ι) : Prop :=
  ∀ a : ℕ,
    (A.submatrix (Subtype.val : InBlock b a → ι) (Subtype.val : OutsideBlock b a → ι)).rank ≤ k ∧
    (A.submatrix (Subtype.val : OutsideBlock b a → ι) (Subtype.val : InBlock b a → ι)).rank ≤ k

structure LocalProjector {ι : Type*} [Fintype ι] (k : ℕ) (b : ι → ℕ)
    (P : Square ι) : Prop where
  symmetric : Pᵀ = P
  idempotent : P * P = P
  local_zero : ∀ i j, b i ≠ b j → P i j = 0
  budget : ∀ a : ℕ, ∑ i ∈ univ.filter (fun i => b i = a), P i i ≤ (k : ℝ)

def capture {ι : Type*} [Fintype ι] (A P : Square ι) : ℝ :=
  ∑ j, ∑ i, A i j * (P * A) i j

def Best {ι : Type*} [Fintype ι] (k : ℕ) (b : ι → ℕ) (A P : Square ι) : Prop :=
  LocalProjector k b P ∧ ∀ Q : Square ι, LocalProjector k b Q → capture A Q ≤ capture A P

/-- Ambient greedy relation. The SVD of the lifted block gives the same
positive singular spaces as the SVD in compressed coordinates. Thus actual
runs satisfy this relation, which permits arbitrary completions in nullspaces. -/
def Greedy {ι : Type*} [Fintype ι] (k : ℕ) (blocks : ℕ → ι → ℕ)
    (j : ℕ) : ℕ → Square ι → Square ι → Prop
  | 0, A, B => B = A
  | n+1, A, B =>
      ∃ P Q T : Square ι,
        Best k (blocks j) (offPart (blocks j) A) P ∧
        Best k (blocks j) (offPart (blocks j) A)ᵀ Q ∧
        Greedy k blocks (j+1) n (P * offPart (blocks j) A * Q) T ∧
        B = diagonalPart (blocks j) A + T

section Matching

variable {α γ : Type*} [DecidableEq α] [DecidableEq γ] {k : ℕ}

/-- Weighted matching of sites, with an identical copy on each lane. -/
def matching (k : ℕ) (s : Finset α) (f g : α → γ) (w : α → ℝ) : Square (Sites γ k) :=
  ∑ e ∈ s, ∑ a : Fin k, Matrix.single (f e, a) (g e, a) (w e)

theorem matching_col (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (hg : Function.Injective g) (e : α) (he : e ∈ s) (a : Fin k) (i : Sites γ k) :
    matching k s f g w i (g e, a) = if i = (f e, a) then w e else 0 := by
  classical
  simp only [matching, Matrix.sum_apply]
  rw [Finset.sum_eq_single e, Finset.sum_eq_single a]
  · simp [Matrix.single_apply, eq_comm]
  · intro b _ hba
    simp [Matrix.single_apply, hba]
  · simp
  · intro e' _ hne
    have h' : g e' ≠ g e := fun h => hne (hg h)
    simp [Matrix.single_apply, h']
  · exact fun h => (h he).elim

theorem matching_col_zero (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (j : Sites γ k) (hj : ∀ e ∈ s, g e ≠ j.1) (i : Sites γ k) :
    matching k s f g w i j = 0 := by
  classical
  simp only [matching, Matrix.sum_apply]
  apply Finset.sum_eq_zero
  intro e he
  apply Finset.sum_eq_zero
  intro a _
  exact Matrix.single_apply_of_col_ne _ _ (fun h => hj e he (congrArg Prod.fst h)) _

theorem matching_transpose (s : Finset α) (f g : α → γ) (w : α → ℝ) :
    (matching k s f g w)ᵀ = matching k s g f w := by
  ext i j
  simp only [Matrix.transpose_apply, matching, Matrix.sum_apply, Matrix.single_apply]
  congr 1
  ext e
  congr 1
  ext a
  simp only [and_comm]

theorem matching_disjoint (s t : Finset α) (h : Disjoint s t) (f g : α → γ) (w : α → ℝ) :
    matching k (s ∪ t) f g w = matching k s f g w + matching k t f g w := by
  exact Finset.sum_union h

theorem matching_not_supported (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (i j : Sites γ k)
    (h : ∀ e ∈ s, ¬ (f e = i.1 ∧ g e = j.1)) :
    matching k s f g w i j = 0 := by
  simp only [matching, Matrix.sum_apply]
  apply Finset.sum_eq_zero
  intro e he
  apply Finset.sum_eq_zero
  intro a _
  apply Matrix.single_apply_of_ne
  exact fun hh => h e he ⟨congrArg Prod.fst hh.1, congrArg Prod.fst hh.2⟩

variable [Fintype γ]

def laneMap (g : α → γ) (hg : Function.Injective g) (k : ℕ) :
    (α × Fin k) ↪ Sites γ k :=
  ⟨fun a => (g a.1, a.2), fun a b h =>
    Prod.ext (hg (congrArg Prod.fst h)) (congrArg (fun x : Sites γ k => x.2) h)⟩

theorem sum_on_used_columns (s : Finset α) (g : α → γ) (hg : Function.Injective g)
    (G : Sites γ k → ℝ) (h : ∀ i : Sites γ k, (∀ e ∈ s, g e ≠ i.1) → G i = 0) :
    ∑ i, G i = ∑ e ∈ s, ∑ a : Fin k, G (g e, a) := by
  classical
  calc
    ∑ i, G i = ∑ i ∈ (s.product (univ : Finset (Fin k))).map (laneMap g hg k), G i := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro i _ hi
      apply h
      intro e he heq
      apply hi
      exact Finset.mem_map.mpr ⟨(e, i.2), Finset.mem_product.mpr ⟨he, mem_univ _⟩,
        Prod.ext heq rfl⟩
    _ = _ := by
      rw [Finset.sum_map]
      exact Finset.sum_product s univ (fun (x : α × Fin k) => G (g x.1, x.2))

theorem frob_matching (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (hg : Function.Injective g) :
    frobSq (matching k s f g w) = ∑ e ∈ s, (k : ℝ) * (w e)^2 := by
  classical
  unfold frobSq
  rw [sum_on_used_columns s g hg _ (fun j h => by simp [matching_col_zero s f g w j h])]
  apply Finset.sum_congr rfl
  intro e he
  simp [matching_col s f g w hg e he, Finset.sum_ite_eq', ite_pow]

def mass (P : Square (Sites γ k)) (x : γ) : ℝ := ∑ a : Fin k, P (x,a) (x,a)

theorem capture_matching (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (hg : Function.Injective g) (P : Square (Sites γ k)) :
    capture (matching k s f g w) P = ∑ e ∈ s, w e ^ 2 * mass P (f e) := by
  classical
  unfold capture
  rw [sum_on_used_columns s g hg _ (fun j h => by simp [matching_col_zero s f g w j h])]
  apply Finset.sum_congr rfl
  intro e he
  have hcol := matching_col (k := k) s f g w hg e he
  simp only [Matrix.mul_apply, hcol, mul_ite, ite_mul, zero_mul, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]
  rw [mass, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  ring

theorem diagonal_matching_zero (b : γ → ℕ) (s : Finset α) (f g : α → γ) (w : α → ℝ)
    (h : ∀ e ∈ s, b (f e) ≠ b (g e)) :
    diagonalPart (b ∘ Prod.fst) (matching k s f g w) = 0 := by
  ext i j
  by_cases hh : b i.1 = b j.1
  · simpa [diagonalPart, hh] using
      (matching_not_supported s f g w i j (fun e he h' => h e he (by rw [h'.1, h'.2, hh])))
  · simp [diagonalPart, hh]

end Matching

end

end HSSApprox
