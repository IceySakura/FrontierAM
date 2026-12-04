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
  induction L with
  | nil => simp [cover]
  | cons B L ih =>
    simp only [cover, Finset.disjoint_union_right]
    exact ⟨h B (List.mem_cons_self), ih (fun C hc => h C (List.mem_cons_of_mem _ hc))⟩

theorem collision_mono_left {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {A A' B : Ground n} (h : A ⊆ A') (hd : Disjoint A' B) :
    collision f A B ≤ collision f A' B := by
  have hi : (A ∪ B) ∩ A' = A := by
    ext x
    simp only [mem_inter, mem_union]
    constructor
    · rintro ⟨ha | hb, ha'⟩
      · exact ha
      · exact False.elim ((Finset.disjoint_left.mp hd) ha' hb)
    · exact fun ha => ⟨Or.inl ha, h ha⟩
  have hu : (A ∪ B) ∪ A' = A' ∪ B := by
    ext x
    simp only [mem_union]
    have hn : x ∈ A → x ∈ A' := fun hx => h hx
    tauto
  have hs := hf (A ∪ B) A'
  rw [hi, hu] at hs
  unfold collision
  linarith

theorem collision_comm {n : ℕ} (f : Ground n → ℝ) (A B : Ground n) :
    collision f A B = collision f B A := by
  unfold collision
  rw [Finset.union_comm A B, add_comm (f A) (f B)]

theorem collision_mono {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {A A' B B' : Ground n} (ha : A ⊆ A') (hb : B ⊆ B') (hd : Disjoint A' B') :
    collision f A B ≤ collision f A' B' := by
  have h₁ := collision_mono_left hf ha (hd.mono_right hb)
  have h₂ := collision_mono_left hf hb hd.symm
  rw [collision_comm f B A', collision_comm f B' A'] at h₂
  exact h₁.trans h₂

theorem loss_cons {n : ℕ} (f : Ground n → ℝ) (B S : Ground n) (L : List (Ground n)) :
    loss f (B :: L) S =
      loss f L S + collision f (S ∩ B) (S ∩ cover L) := by
  unfold loss envelope collision
  simp only [List.map_cons, List.sum_cons, cover, inter_union_distrib_left]
  ring

theorem loss_mono {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {L : List (Ground n)} (hL : L.Pairwise Disjoint) {S T : Ground n} (hst : S ⊆ T) :
    loss f L S ≤ loss f L T := by
  induction L with
  | nil => simp [loss, envelope, cover]
  | cons B L ih =>
    rw [List.pairwise_cons] at hL
    rw [loss_cons, loss_cons]
    refine add_le_add (ih hL.2) (collision_mono hf ?_ ?_ ?_)
    · exact Finset.inter_subset_inter hst Subset.rfl
    · exact Finset.inter_subset_inter hst Subset.rfl
    · exact (disjoint_cover hL.1).mono Finset.inter_subset_right Finset.inter_subset_right

theorem loss_empty {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0) (L : List (Ground n)) :
    loss f L ∅ = 0 := by
  induction L with
  | nil => simp [loss, envelope, h0]
  | cons B L ih => simp [loss_cons, ih, collision, h0]

theorem envelope_sandwich {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    {S : Ground n} (hs : S ⊆ cover L) :
    envelope f L S - defect f L ≤ f S ∧ f S ≤ envelope f L S := by
  have hl := loss_mono hf hL (empty_subset S)
  have hu := loss_mono hf hL (Finset.subset_univ S)
  rw [loss_empty h0] at hl
  have hit : S ∩ cover L = S := inter_eq_left.mpr hs
  unfold loss at hl
  change loss f L S ≤ defect f L at hu
  unfold loss at hu
  rw [hit] at hl hu
  constructor <;> linarith

theorem mixed_nonneg {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (X : Ground n) {A B : Ground n} (hab : Disjoint A B) :
    0 ≤ mixed f X A B := by
  have hi : (X ∪ A) ∩ (X ∪ B) = X := by
    rw [← union_inter_distrib_left, Finset.disjoint_iff_inter_eq_empty.mp hab, union_empty]
  have hu : (X ∪ A) ∪ (X ∪ B) = (X ∪ A) ∪ B := by
    ext i
    simp only [mem_union]
    tauto
  have hs := hf (X ∪ A) (X ∪ B)
  rw [hi, hu] at hs
  unfold mixed
  linarith

theorem mixed_sum {n : ℕ} (f : Ground n → ℝ) (X A : Ground n) (L : List (Ground n)) :
    (L.map (mixed f X A)).sum =
      (L.map (fun B => f (X ∪ B) - f X)).sum
        - (L.map (fun B => f ((X ∪ A) ∪ B) - f (X ∪ A))).sum := by
  induction L with
  | nil => simp
  | cons B L ih =>
    simp only [List.map_cons, List.sum_cons, ih, mixed]
    ring

theorem mass_eq_context_defect {n : ℕ} (f : Ground n → ℝ)
    (L : List (Ground n)) (X : Ground n) :
    (massList f L X).sum = contextDefect f L X := by
  induction L generalizing X with
  | nil => simp [massList, contextDefect, cover]
  | cons A L ih =>
    simp only [massList, List.sum_append, mixed_sum, ih, contextDefect, List.map_cons,
      List.sum_cons, cover, union_assoc]
    ring

theorem mass_nonneg {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    {L : List (Ground n)} (hL : L.Pairwise Disjoint) (X : Ground n) :
    ∀ v ∈ massList f L X, 0 ≤ v := by
  induction L generalizing X with
  | nil => simp [massList]
  | cons A L ih =>
    rw [List.pairwise_cons] at hL
    intro v hv
    simp only [massList, List.mem_append, List.mem_map] at hv
    rcases hv with ⟨B,hb,rfl⟩ | hv
    · exact mixed_nonneg hf X (hL.1 B hb)
    · exact ih hL.2 (X ∪ A) v hv

theorem mass_eq_defect {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0)
    (L : List (Ground n)) : (massList f L ∅).sum = defect f L := by
  rw [mass_eq_context_defect]
  simp [contextDefect, defect, loss, envelope, h0]

theorem mass_positive_of_defect {n : ℕ} {f : Ground n → ℝ} (h0 : f ∅ = 0)
    (L : List (Ground n)) (hd : 0 < defect f L) :
    ∃ v ∈ massList f L ∅, 0 < v := by
  classical
  by_contra! hh
  have h : ∀ vs : List ℝ, (∀ v ∈ vs, v ≤ 0) → vs.sum ≤ 0 := by
    intro vs
    induction vs with
    | nil => simp
    | cons v vs ih =>
      intro hv
      exact add_nonpos (hv v List.mem_cons_self)
        (ih (fun w hw => hv w (List.mem_cons_of_mem _ hw)))
  have hz := h _ hh
  rw [mass_eq_defect h0] at hz
  linarith

theorem mixed_envelope_zero {n : ℕ} (f : Ground n → ℝ)
    (L : List (Ground n)) (X A B : Ground n)
    (h : ∀ C ∈ L, A ∩ C = ∅ ∨ B ∩ C = ∅) :
    mixed (envelope f L) X A B = 0 := by
  induction L with
  | nil => simp [mixed, envelope]
  | cons C L ih =>
    have ht := ih (fun D hd => h D (List.mem_cons_of_mem _ hd))
    have hh : mixed (fun S => f (S ∩ C)) X A B = 0 := by
      rcases h C List.mem_cons_self with hA | hB
      · simp [mixed, union_inter_distrib_right, hA]
      · simp [mixed, union_inter_distrib_right, hB]
    unfold mixed at ht hh ⊢
    simp only [envelope, List.map_cons, List.sum_cons]
    unfold envelope at ht
    linarith

theorem separated_pair_has_no_mass {n : ℕ} {f : Ground n → ℝ}
    (hf : IsSubmodular f) (h0 : f ∅ = 0) (R : List (Ground n))
    (hR : R.Pairwise Disjoint) (hc : cover R = univ) (hz : defect f R = 0)
    (X A B : Ground n) (h : ∀ C ∈ R, A ∩ C = ∅ ∨ B ∩ C = ∅) :
    mixed f X A B = 0 := by
  have hEq : f = envelope f R := by
    funext T
    have hs : T ⊆ cover R := by simp [hc]
    have ⟨hl, hu⟩ := envelope_sandwich hf h0 hR hs
    rw [hz, sub_zero] at hl
    exact le_antisymm hu hl
  rw [hEq]
  exact mixed_envelope_zero f R X A B h

theorem mem_blockScan {n : ℕ} {T B : Ground n} :
    T ∈ blockScan B ↔ T ≠ ∅ ∧ T ⊆ B := by
  simp [blockScan]

theorem bestIn_le_seed {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n) :
    f (bestIn f L S) ≤ f S := by
  induction L generalizing S with
  | nil => simp [bestIn]
  | cons Q L ih =>
    rw [bestIn]
    refine (ih _).trans ?_
    split
    · exact le_of_lt (by assumption)
    · exact le_rfl

theorem bestIn_le_mem {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S T : Ground n)
    (ht : T ∈ L) : f (bestIn f L S) ≤ f T := by
  induction L generalizing S with
  | nil => simp at ht
  | cons Q L ih =>
    rw [bestIn]
    rcases List.mem_cons.mp ht with rfl | h
    · refine (bestIn_le_seed f L _).trans ?_
      split
      · exact le_rfl
      · exact le_of_not_gt (by assumption)
    · exact ih _ h

theorem bestIn_subset {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    {S B : Ground n} (hs : S ⊆ B) (hL : ∀ T ∈ L, T ⊆ B) :
    bestIn f L S ⊆ B := by
  induction L generalizing S with
  | nil => simpa [bestIn] using hs
  | cons Q L ih =>
    rw [bestIn]
    refine ih ?_ (fun T ht => hL T (List.mem_cons_of_mem _ ht))
    split
    · exact hL Q List.mem_cons_self
    · exact hs

theorem block_min {n : ℕ} (f : Ground n → ℝ) (B : Ground n) :
    let U := bestIn f (blockScan B) ∅
    U ⊆ B ∧ ∀ T ⊆ B, f U ≤ f T := by
  dsimp only
  refine ⟨bestIn_subset f _ (empty_subset B) (fun T ht => (mem_blockScan.mp ht).2), ?_⟩
  intro T ht
  by_cases hz : T = ∅
  · subst T
    exact bestIn_le_seed f _ _
  · exact bestIn_le_mem f _ _ _ (mem_blockScan.mpr ⟨hz,ht⟩)

theorem eval_scanTree {n q : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n)
    (k : Ground n → DetQueryTree n q) :
    evalTree (scanTree L (f S) S k) f = evalTree (k (bestIn f L S)) f := by
  induction L generalizing S with
  | nil => rfl
  | cons Q L ih =>
    by_cases hh : f Q < f S
    · simp [scanTree, evalTree, bestIn, hh, ih]
    · simp [scanTree, evalTree, bestIn, hh, ih]

theorem eval_envelopeTree {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) (S : Ground n)
    (h0 : f ∅ = 0) : evalTree (envelopeTree L S) f = S ∪ assembly f L := by
  induction L generalizing S with
  | nil => rw [envelopeTree, assembly, union_empty]; rfl
  | cons B L ih =>
    have hs := eval_scanTree f (blockScan B) ∅ (fun T => envelopeTree L (S ∪ T))
    rw [h0] at hs
    exact hs.trans (by rw [ih, assembly, union_assoc])

theorem assembly_subset {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n)) :
    assembly f L ⊆ cover L := by
  induction L with
  | nil => simp [assembly, cover]
  | cons B L ih =>
    exact Finset.union_subset_union (block_min f B).1 ih

theorem envelope_restrict {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    (A S : Ground n) (h : Disjoint A (cover L)) :
    envelope f L (A ∪ S) = envelope f L S := by
  induction L with
  | nil => rfl
  | cons B L ih =>
    simp only [cover, Finset.disjoint_union_right] at h
    change f ((A ∪ S) ∩ B) + envelope f L (A ∪ S) =
      f (S ∩ B) + envelope f L S
    rw [Finset.union_inter_distrib_right, Finset.disjoint_iff_inter_eq_empty.mp h.1,
      empty_union, ih h.2]

theorem assembly_min_envelope {n : ℕ} (f : Ground n → ℝ) (L : List (Ground n))
    (hL : L.Pairwise Disjoint) (T : Ground n) :
    envelope f L (assembly f L) ≤ envelope f L T := by
  induction L with
  | nil => simp [envelope]
  | cons B L ih =>
    rw [List.pairwise_cons] at hL
    have hd := disjoint_cover hL.1
    have hmin := block_min f B
    have hA := assembly_subset f L
    have hi : (bestIn f (blockScan B) ∅ ∪ assembly f L) ∩ B =
        bestIn f (blockScan B) ∅ := by
      rw [Finset.union_inter_distrib_right, Finset.inter_eq_left.mpr hmin.1,
        Finset.disjoint_iff_inter_eq_empty.mp (hd.symm.mono_left hA), union_empty]
    have hrest := envelope_restrict f L (bestIn f (blockScan B) ∅) (assembly f L)
        (hd.mono_left hmin.1)
    change f ((bestIn f (blockScan B) ∅ ∪ assembly f L) ∩ B) +
        envelope f L (bestIn f (blockScan B) ∅ ∪ assembly f L) ≤
        f (T ∩ B) + envelope f L T
    rw [hi, hrest]
    exact add_le_add (hmin.2 _ Finset.inter_subset_right) (ih hL.2)

theorem envelope_cost_eq {n : ℕ} (L : List (Ground n)) :
    envelopeCost L = (L.map (fun B => 2 ^ B.card - 1)).sum := by
  induction L with
  | nil => rfl
  | cons B L ih =>
    have hm : (∅ : Ground n) ∈ B.powerset := mem_powerset.mpr (empty_subset B)
    simp [envelopeCost, blockScan, ih, card_erase_of_mem hm, card_powerset, Nat.add_comm]

theorem assembled_sfm_gap {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    {T : Ground n} (ht : T ⊆ cover L) :
    f (evalTree (envelopeTree L ∅) f) ≤ f T + defect f L := by
  rw [eval_envelopeTree f L ∅ h0, empty_union]
  have h₁ := (envelope_sandwich hf h0 hL (assembly_subset f L)).2
  have h₂ := assembly_min_envelope f L hL T
  have h₃ := (envelope_sandwich hf h0 hL ht).1
  linarith

theorem exact_on_zero_defect {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {L : List (Ground n)} (hL : L.Pairwise Disjoint)
    (hc : cover L = univ) (hz : defect f L = 0) (T : Ground n) :
    f (evalTree (envelopeTree L ∅) f) ≤ f T := by
  have ht : T ⊆ cover L := by simp [hc]
  simpa [hz] using assembled_sfm_gap hf h0 hL ht

theorem addMinor_submodular {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S : Ground n) : IsSubmodular (addMinor f S) := by
  intro A B
  have hu : (S ∪ A) ∪ (S ∪ B) = S ∪ (A ∪ B) := by
    ext i
    simp only [mem_union]
    tauto
  have hs := hf (S ∪ A) (S ∪ B)
  rw [hu, ← union_inter_distrib_left] at hs
  unfold addMinor
  linarith

theorem dropMinor_submodular {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S : Ground n) : IsSubmodular (dropMinor f S) := by
  intro A B
  have hu : (S \ A) ∪ (S \ B) = S \ (A ∩ B) := by
    ext i
    simp only [mem_sdiff, mem_union, mem_inter]
    tauto
  have hi : (S \ A) ∩ (S \ B) = S \ (A ∪ B) := by
    ext i
    simp only [mem_sdiff, mem_union, mem_inter]
    tauto
  have hs := hf (S \ A) (S \ B)
  rw [hu, hi] at hs
  unfold dropMinor
  linarith

theorem eval_minorTree {n q : ℕ} (f : Ground n → ℝ)
    (place : Ground n → Ground n) (v : ℝ) (T : DetQueryTree n q) :
    evalTree (minorTree place v T) f = evalTree T (fun S => f (place S) - v) := by
  induction T with
  | output S => rfl
  | query Q k ih => exact ih (f (place Q) - v)

theorem eval_thenTree {n q r : ℕ} (f : Ground n → ℝ) (T : DetQueryTree n q)
    (k : Ground n → DetQueryTree n r) :
    evalTree (thenTree k T) f = evalTree (k (evalTree T f)) f := by
  induction T with
  | output S => rfl
  | query Q next ih => exact ih (f Q)

theorem eval_twoSidedTree_value {n : ℕ} (f : Ground n → ℝ) (S : Ground n)
    (D A : List (Ground n)) :
    let X := evalTree (envelopeTree D ∅) (dropMinor f S)
    let Y := evalTree (envelopeTree A ∅) (addMinor f S)
    f (evalTree (twoSidedTree S (f S) D A) f) = min (f (S \ X)) (f (S ∪ Y)) := by
  dsimp only
  unfold twoSidedTree
  rw [eval_thenTree, eval_minorTree, eval_thenTree, eval_minorTree]
  change f (if f (S \ _) ≤ f (S ∪ _) then S \ _ else S ∪ _) = _
  split
  · rw [min_eq_left (by assumption)]
    rfl
  · rw [min_eq_right (le_of_not_ge (by assumption))]
    rfl

theorem two_sided_defect_progress {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (S T : Ground n) (D A : List (Ground n))
    (hD : D.Pairwise Disjoint) (hA : A.Pairwise Disjoint)
    (htD : S \ T ⊆ cover D) (htA : T \ S ⊆ cover A) :
    2 * (f (evalTree (twoSidedTree S (f S) D A) f) - f T) ≤
      f S - f T + defect (dropMinor f S) D + defect (addMinor f S) A := by
  have h0D : dropMinor f S ∅ = 0 := by simp [dropMinor]
  have h0A : addMinor f S ∅ = 0 := by simp [addMinor]
  have hd := assembled_sfm_gap (dropMinor_submodular hf S) h0D hD htD
  have ha := assembled_sfm_gap (addMinor_submodular hf S) h0A hA htA
  have hi : S \ (S \ T) = S ∩ T := by
    ext i
    simp only [mem_sdiff, mem_inter]
    tauto
  have hu : S ∪ (T \ S) = S ∪ T := by
    ext i
    simp only [mem_sdiff, mem_union]
    tauto
  unfold dropMinor at hd
  unfold addMinor at ha
  rw [hi] at hd
  rw [hu] at ha
  have hval := eval_twoSidedTree_value f S D A
  dsimp only at hval
  have hl := min_le_left (f (S \ evalTree (envelopeTree D ∅) (dropMinor f S)))
    (f (S ∪ evalTree (envelopeTree A ∅) (addMinor f S)))
  have hr := min_le_right (f (S \ evalTree (envelopeTree D ∅) (dropMinor f S)))
    (f (S ∪ evalTree (envelopeTree A ∅) (addMinor f S)))
  change f (S \ evalTree (envelopeTree D ∅) (dropMinor f S)) - f S ≤
    f (S ∩ T) - f S + defect (dropMinor f S) D at hd
  change f (S ∪ evalTree (envelopeTree A ∅) (addMinor f S)) - f S ≤
    f (S ∪ T) - f S + defect (addMinor f S) A at ha
  linarith [hf S T]

theorem mem_cover_iff {n : ℕ} (i : Fin n) (R : List (Ground n)) :
    i ∈ cover R ↔ ∃ C ∈ R, i ∈ C := by
  induction R with
  | nil => simp [cover]
  | cons C R ih =>
    simp only [cover, mem_union, ih, List.mem_cons]
    constructor
    · rintro (hc | ⟨B, hb, hi⟩)
      · exact ⟨C, Or.inl rfl, hc⟩
      · exact ⟨B, Or.inr hb, hi⟩
    · rintro ⟨B, rfl | hb, hi⟩
      · exact Or.inl hi
      · exact Or.inr ⟨B,hb,hi⟩

theorem singletons_refine {n : ℕ} {R : List (Ground n)} (hR : cover R = univ) :
    Refines (singletons n) R := by
  intro B hB
  simp only [singletons, List.mem_map, Finset.mem_toList, mem_univ, true_and] at hB
  rcases hB with ⟨i,rfl⟩
  have hi : i ∈ cover R := by simp [hR]
  obtain ⟨C,hc,hic⟩ := (mem_cover_iff i R).mp hi
  exact ⟨C,hc,singleton_subset_iff.mpr hic⟩

theorem disjoint_of_pairwise_of_ne {n : ℕ} {R : List (Ground n)}
    (hR : R.Pairwise Disjoint) {A B : Ground n} (ha : A ∈ R) (hb : B ∈ R)
    (hne : A ≠ B) : Disjoint A B := by
  induction R with
  | nil => simp at ha
  | cons C R ih =>
    rw [List.pairwise_cons] at hR
    rcases List.mem_cons.mp ha with hA | ha'
    · rcases List.mem_cons.mp hb with hB | hb'
      · exact (hne (hA.trans hB.symm)).elim
      · rw [hA]
        exact hR.1 B hb'
    · rcases List.mem_cons.mp hb with hB | hb'
      · rw [hB]
        exact (hR.1 A ha').symm
      · exact ih hR.2 ha' hb'

theorem merge_refines_zero {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {P R : List (Ground n)} (hR : R.Pairwise Disjoint)
    (hc : cover R = univ) (hz : defect f R = 0)
    (hp : Refines P R) (X A B : Ground n) (ha : A ∈ P) (hb : B ∈ P)
    (hm : 0 < mixed f X A B) : Refines (mergeBlocks P A B) R := by
  obtain ⟨C,hC,hAC⟩ := hp A ha
  obtain ⟨D,hD,hBD⟩ := hp B hb
  have heq : C = D := by
    by_contra hne
    have hs : ∀ Z ∈ R, A ∩ Z = ∅ ∨ B ∩ Z = ∅ := by
      intro Z hZ
      by_cases hCZ : C = Z
      · subst Z
        right
        exact (Finset.disjoint_iff_inter_eq_empty.mp
          ((disjoint_of_pairwise_of_ne hR hD hC (fun hh => hne hh.symm)).mono_left hBD))
      · left
        exact (Finset.disjoint_iff_inter_eq_empty.mp
          ((disjoint_of_pairwise_of_ne hR hC hZ hCZ).mono_left hAC))
    have hm0 := separated_pair_has_no_mass hf h0 R hR hc hz X A B hs
    linarith
  intro Z hZ
  rcases List.mem_cons.mp hZ with rfl | hZ
  · exact ⟨D,hD,Finset.union_subset (heq ▸ hAC) hBD⟩
  · exact hp Z (List.mem_filter.mp hZ).1

theorem trace_refines_zero {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {P R Q : List (Ground n)} (hR : R.Pairwise Disjoint)
    (hc : cover R = univ) (hz : defect f R = 0)
    (hp : Refines P R) (ht : PositiveMergeTrace f P Q) : Refines Q R := by
  induction ht with
  | init => exact hp
  | step _ X A B ha hb hm ih => exact merge_refines_zero hf h0 hR hc hz ih X A B ha hb hm

theorem coarsened_exact_and_finest {n : ℕ} {f : Ground n → ℝ} (hf : IsSubmodular f)
    (h0 : f ∅ = 0) {Q : List (Ground n)} (hQ : Q.Pairwise Disjoint)
    (hc : cover Q = univ) (hz : defect f Q = 0)
    (ht : PositiveMergeTrace f (singletons n) Q) :
    (∀ R, R.Pairwise Disjoint → cover R = univ → defect f R = 0 → Refines Q R) ∧
    (∀ T, f (evalTree (envelopeTree Q ∅) f) ≤ f T) := by
  refine ⟨?_, exact_on_zero_defect hf h0 hQ hc hz⟩
  intro R hP hC hD
  exact trace_refines_zero hf h0 hP hC hD (singletons_refine hC) ht

end
end SFM
