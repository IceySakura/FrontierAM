import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.BooleanAlgebra
import Mathlib.Data.Finset.Dedup
import Mathlib.Tactic

namespace SFM

open Finset
noncomputable section

abbrev Ground (n : ℕ) := Finset (Fin n)

def IsSubmodular {n : ℕ} (f : Finset (Fin n) → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

inductive DetQueryTree (n : ℕ) : ℕ → Type
  | output (S : Ground n) : DetQueryTree n 0
  | query {q : ℕ} (Q : Ground n) (next : ℝ → DetQueryTree n q) : DetQueryTree n (q + 1)

def evalTree {n : ℕ} : {q : ℕ} → DetQueryTree n q → (Ground n → ℝ) → Ground n
  | 0, .output S, _ => S
  | _ + 1, .query Q next, f => evalTree (next (f Q)) f

def cover {n : ℕ} : List (Ground n) → Ground n
  | [] => ∅
  | B :: L => B ∪ cover L

def envelope {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n) : ℝ :=
  (L.map (fun B => f (S ∩ B))).sum

def loss {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n) : ℝ :=
  envelope f L S - f (S ∩ cover L)

def defect {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) : ℝ :=
  loss f L univ

def collision {n : ℕ} (f : Ground n → ℝ) (A B : Ground n) : ℝ :=
  f A + f B - f (A ∪ B)

def mixed {n : ℕ} (f : Ground n → ℝ) (X A B : Ground n) : ℝ :=
  f (X ∪ A) + f (X ∪ B) - f ((X ∪ A) ∪ B) - f X

def massList {n : ℕ} (f : Ground n → ℝ) : List (Ground n) → Ground n → List ℝ
  | [], _ => []
  | A :: L, X => (L.map (mixed f X A)) ++ massList f L (X ∪ A)

def contextDefect {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (X : Ground n) : ℝ :=
  (L.map (fun B => f (X ∪ B) - f X)).sum - (f (X ∪ cover L) - f X)

def blockScan {n : ℕ} (B : Ground n) : List (Ground n) :=
  (B.powerset.erase ∅).toList

def bestIn {n : ℕ} (f : Ground n → ℝ) : List (Ground n) → Ground n → Ground n
  | [], S => S
  | Q :: L, S => bestIn f L (if f Q < f S then Q else S)

def scanTree {n q : ℕ} : (L : List (Ground n)) → ℝ → Ground n →
    (Ground n → DetQueryTree n q) → DetQueryTree n (q + L.length)
  | [], _, S, k => k S
  | Q :: L, v, S, k =>
    .query Q (fun x =>
      if x < v then scanTree L x Q k else scanTree L v S k)

def envelopeCost {n : ℕ} : List (Ground n) → ℕ
  | [] => 0
  | B :: L => envelopeCost L + (blockScan B).length

def envelopeTree {n : ℕ} : (L : List (Ground n)) → Ground n →
    DetQueryTree n (envelopeCost L)
  | [], S => .output S
  | B :: L, S => scanTree (blockScan B) 0 ∅ (fun T => envelopeTree L (S ∪ T))

def assembly {n : ℕ} (f : Ground n → ℝ) : List (Ground n) → Ground n
  | [] => ∅
  | B :: L => bestIn f (blockScan B) ∅ ∪ assembly f L

def addMinor {n : ℕ} (f : Ground n → ℝ) (S : Ground n) (A : Ground n) : ℝ :=
  f (S ∪ A) - f S

def dropMinor {n : ℕ} (f : Ground n → ℝ) (S : Ground n) (A : Ground n) : ℝ :=
  f (S \ A) - f S

def minorTree {n : ℕ} (place : Ground n → Ground n) (z : ℝ) :
    {q : ℕ} → DetQueryTree n q → DetQueryTree n q
  | 0, .output S => .output S
  | _ + 1, .query Q k => .query (place Q) (fun v => minorTree place z (k (v-z)))

def thenTree {n r : ℕ} (k : Ground n → DetQueryTree n r) :
    {q : ℕ} → DetQueryTree n q → DetQueryTree n (r+q)
  | 0, .output S => k S
  | _ + 1, .query Q next => .query Q (fun v => thenTree k (next v))

def twoSidedTree {n : ℕ} (S : Ground n) (value : ℝ) (D A : List (Ground n)) :
    DetQueryTree n ((2 + envelopeCost A) + envelopeCost D) :=
  thenTree
    (fun X => thenTree
      (fun Y => .query (S \ X) (fun x =>
        .query (S ∪ Y) (fun y => .output (if x ≤ y then S \ X else S ∪ Y))))
      (minorTree (S ∪ ·) value (envelopeTree A ∅)))
    (minorTree (S \ ·) value (envelopeTree D ∅))

def Refines {n : ℕ} (P R : List (Ground n)) : Prop :=
  ∀ B ∈ P, ∃ C ∈ R, B ⊆ C

def singletons (n : ℕ) : List (Ground n) :=
  ((univ : Ground n).toList).map (fun i => {i})

def mergeBlocks {n : ℕ} (P : List (Ground n)) (A B : Ground n) : List (Ground n) :=
  (A ∪ B) :: P.filter (fun C => decide (C ≠ A ∧ C ≠ B))

inductive PositiveMergeTrace {n : ℕ} (f : Ground n → ℝ) (P : List (Ground n)) :
    List (Ground n) → Prop
  | init : PositiveMergeTrace f P P
  | step {L} (prev : PositiveMergeTrace f P L) (X A B : Ground n)
      (ha : A ∈ L) (hb : B ∈ L) (hm : 0 < mixed f X A B) :
      PositiveMergeTrace f P (mergeBlocks L A B)

theorem disjoint_cover {n : ℕ} {A : Ground n} {L : List (Ground n)}
    (h : ∀ B ∈ L, Disjoint A B) : Disjoint A (cover L) := by
  sorry

theorem collision_mono_left {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {A A' B : Ground n} (h : A ⊆ A') (hd : Disjoint A' B) :
    collision f A B ≤ collision f A' B := by
  sorry

theorem collision_comm {n : ℕ} (f : Ground n → ℝ) (A B : Ground n) :
    collision f A B = collision f B A := by
  sorry

theorem collision_mono {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {A A' B B' : Ground n} (ha : A ⊆ A') (hb : B ⊆ B') (hd : Disjoint A' B') :
    collision f A B ≤ collision f A' B' := by
  sorry

theorem loss_cons {n : ℕ} (f : Ground n → ℝ) (B S : Ground n) (L : List (Ground n)) :
    loss f (B :: L) S =
      loss f L S + collision f (S ∩ B) (S ∩ cover L) := by
  sorry

theorem loss_mono {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {L : List (Ground n)} (hL : L.Pairwise Disjoint) {S T : Ground n} (hst : S ⊆ T) :
    loss f L S ≤ loss f L T := by
  sorry

theorem loss_empty {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0) (L : List (Ground n)) :
    loss f L ∅ = 0 := by
  sorry

theorem envelope_sandwich {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    {S : Ground n} (hs : S ⊆ cover L) :
    envelope f L S - defect f L ≤ f S ∧ f S ≤ envelope f L S := by
  sorry

theorem mixed_nonneg {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (X : Ground n) {A B : Ground n} (hab : Disjoint A B) :
    0 ≤ mixed f X A B := by
  sorry

theorem mixed_sum {n : ℕ} (f : Ground n → ℝ) (X A : Ground n) (L : List (Ground n)) :
    (L.map (mixed f X A)).sum =
      (L.map (fun B => f (X ∪ B) - f X)).sum
        - (L.map (fun B => f ((X ∪ A) ∪ B) - f (X ∪ A))).sum := by
  sorry

theorem mass_eq_context_defect {n : ℕ} (f : Ground n → ℝ)
    (L : List (Ground n)) (X : Ground n) :
    (massList f L X).sum = contextDefect f L X := by
  sorry

theorem mass_nonneg {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {L : List (Ground n)} (hL : L.Pairwise Disjoint) (X : Ground n) :
    ∀ v ∈ massList f L X, 0 ≤ v := by
  sorry

theorem mass_eq_defect {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0)
    (L : List (Ground n)) : (massList f L ∅).sum = defect f L := by
  sorry

theorem mass_positive_of_defect {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0)
    (L : List (Ground n)) (hd : 0 < defect f L) :
    ∃ v ∈ massList f L ∅, 0 < v := by
  sorry

theorem mixed_envelope_zero {n : ℕ} (f : Ground n → ℝ)
    (L : List (Ground n)) (X A B : Ground n)
    (h : ∀ C ∈ L, A ∩ C = ∅ ∨ B ∩ C = ∅) :
    mixed (envelope f L) X A B = 0 := by
  sorry

theorem separated_pair_has_no_mass {n : ℕ} {f : Ground n → ℝ}
    (hf : IsSubmodular f) (h0 : f ∅ = 0) (R : List (Ground n))
    (hR : R.Pairwise Disjoint) (hc : cover R = univ) (hz : defect f R = 0)
    (X A B : Ground n) (h : ∀ C ∈ R, A ∩ C = ∅ ∨ B ∩ C = ∅) :
    mixed f X A B = 0 := by
  sorry

theorem mem_blockScan {n : ℕ} {T B : Ground n} :
    T ∈ blockScan B ↔ T ≠ ∅ ∧ T ⊆ B := by
  sorry

theorem bestIn_le_seed {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n) :
    f (bestIn f L S) ≤ f S := by
  sorry

theorem bestIn_le_mem {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S T : Ground n)
    (ht : T ∈ L) : f (bestIn f L S) ≤ f T := by
  sorry

theorem bestIn_subset {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    {S B : Ground n} (hs : S ⊆ B) (hL : ∀ T ∈ L, T ⊆ B) :
    bestIn f L S ⊆ B := by
  sorry

theorem block_min {n : ℕ} (f : Ground n → ℝ) (B : Ground n) :
    let U := bestIn f (blockScan B) ∅
    U ⊆ B ∧ ∀ T ⊆ B, f U ≤ f T := by
  sorry

theorem eval_scanTree {n q : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n)
    (k : Ground n → DetQueryTree n q) :
    evalTree (scanTree L (f S) S k) f = evalTree (k (bestIn f L S)) f := by
  sorry

theorem eval_envelopeTree {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n)
    (h0 : f ∅ = 0) : evalTree (envelopeTree L S) f = S ∪ assembly f L := by
  sorry

theorem assembly_subset {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) :
    assembly f L ⊆ cover L := by
  sorry

theorem envelope_restrict {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    (A S : Ground n) (h : Disjoint A (cover L)) :
    envelope f L (A ∪ S) = envelope f L S := by
  sorry

theorem assembly_min_envelope {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    (hL : L.Pairwise Disjoint) (T : Ground n) :
    envelope f L (assembly f L) ≤ envelope f L T := by
  sorry

theorem envelope_cost_eq {n : ℕ} (L : List (Ground n)) :
    envelopeCost L = (L.map (fun B => 2 ^ B.card - 1)).sum := by
  sorry

theorem assembled_sfm_gap {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    {T : Ground n} (ht : T ⊆ cover L) :
    f (evalTree (envelopeTree L ∅) f) ≤ f T + defect f L := by
  sorry

theorem exact_on_zero_defect {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    (hc : cover L = univ) (hz : defect f L = 0) (T : Ground n) :
    f (evalTree (envelopeTree L ∅) f) ≤ f T := by
  sorry

theorem addMinor_submodular {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S : Ground n) : IsSubmodular (addMinor f S) := by
  sorry

theorem dropMinor_submodular {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S : Ground n) : IsSubmodular (dropMinor f S) := by
  sorry

theorem eval_minorTree {n q : ℕ} (f : Ground n → ℝ)
    (place : Ground n → Ground n) (v : ℝ) (T : DetQueryTree n q) :
    evalTree (minorTree place v T) f = evalTree T (fun S => f (place S) - v) := by
  sorry

theorem eval_thenTree {n q r : ℕ} (f : Ground n → ℝ) (T : DetQueryTree n q)
    (k : Ground n → DetQueryTree n r) :
    evalTree (thenTree k T) f = evalTree (k (evalTree T f)) f := by
  sorry

theorem eval_twoSidedTree_value {n : ℕ} (f : Ground n → ℝ) (S : Ground n)
    (D A : List (Ground n)) :
    let X := evalTree (envelopeTree D ∅) (dropMinor f S)
    let Y := evalTree (envelopeTree A ∅) (addMinor f S)
    f (evalTree (twoSidedTree S (f S) D A) f) = min (f (S \ X)) (f (S ∪ Y)) := by
  sorry

theorem two_sided_defect_progress {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S T : Ground n) (D A : List (Ground n))
    (hD : D.Pairwise Disjoint) (hA : A.Pairwise Disjoint)
    (htD : S \ T ⊆ cover D) (htA : T \ S ⊆ cover A) :
    2 * (f (evalTree (twoSidedTree S (f S) D A) f) - f T) ≤
      f S - f T + defect (dropMinor f S) D + defect (addMinor f S) A := by
  sorry

theorem mem_cover_iff {n : ℕ} (i : Fin n) (R : List (Ground n)) :
    i ∈ cover R ↔ ∃ C ∈ R, i ∈ C := by
  sorry

theorem singletons_refine {n : ℕ} {R : List (Ground n)} (hR : cover R = univ) :
    Refines (singletons n) R := by
  sorry

theorem disjoint_of_pairwise_of_ne {n : ℕ} {R : List (Ground n)}
    (hR : R.Pairwise Disjoint) {A B : Ground n} (ha : A ∈ R) (hb : B ∈ R)
    (hne : A ≠ B) : Disjoint A B := by
  sorry

theorem merge_refines_zero {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {P R : List (Ground n)} (hR : R.Pairwise Disjoint)
    (hc : cover R = univ) (hz : defect f R = 0)
    (hp : Refines P R) (X A B : Ground n) (ha : A ∈ P) (hb : B ∈ P)
    (hm : 0 < mixed f X A B) : Refines (mergeBlocks P A B) R := by
  sorry

theorem trace_refines_zero {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {P R Q : List (Ground n)} (hR : R.Pairwise Disjoint)
    (hc : cover R = univ) (hz : defect f R = 0)
    (hp : Refines P R) (ht : PositiveMergeTrace f P Q) : Refines Q R := by
  sorry

theorem coarsened_exact_and_finest {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {Q : List (Ground n)} (hQ : Q.Pairwise Disjoint)
    (hc : cover Q = univ) (hz : defect f Q = 0)
    (ht : PositiveMergeTrace f (singletons n) Q) :
    (∀ R, R.Pairwise Disjoint → cover R = univ → defect f R = 0 → Refines Q R) ∧
    (∀ T, f (evalTree (envelopeTree Q ∅) f) ≤ f T) := by
  sorry

end
end SFM
