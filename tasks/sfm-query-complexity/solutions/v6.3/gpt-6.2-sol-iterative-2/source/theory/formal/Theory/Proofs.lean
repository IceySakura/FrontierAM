import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.BooleanAlgebra
import Mathlib.Data.Finset.CastCard
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.List.FinRange
import Mathlib.Probability.ProbabilityMassFunction.Constructions
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace SFM

set_option linter.unusedSimpArgs false

abbrev Subsets (n : ℕ) := Finset (Fin n)
abbrev Bits (m : ℕ) := Fin m → Bool

def IsSubmodular {n : ℕ} (f : Subsets n → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

def IsMinimum {n : ℕ} (f : Subsets n → ℝ) (S : Subsets n) : Prop :=
  ∀ T, f S ≤ f T

def HasIntegerRange {n : ℕ} (R : ℝ) (f : Subsets n → ℝ) : Prop :=
  ∀ S, |f S| ≤ R ∧ ∃ k : ℤ, f S = (k : ℝ)

/-- A query carries an arbitrary continuation from exact answers. Outputs at
smaller depths can be padded with ignored queries. -/
inductive QueryTree (Ask Ans Out : Type) : ℕ → Type
  | output (x : Out) : QueryTree Ask Ans Out 0
  | query {q : ℕ} (Q : Ask) (next : Ans → QueryTree Ask Ans Out q) :
      QueryTree Ask Ans Out (q + 1)

def evalTree {Ask Ans Out : Type} : {q : ℕ} →
    QueryTree Ask Ans Out q → (Ask → Ans) → Out
  | _, .output x, _ => x
  | _, .query Q next, f => evalTree (next (f Q)) f

abbrev DetQueryTree (n q : ℕ) := QueryTree (Subsets n) ℝ (Subsets n) q
abbrev LOQueryTree (m q : ℕ) := QueryTree (Bits m) ℕ (Bits m) q

def coeff (n : ℕ) : ℝ := (n : ℝ) + 1
def radix (n : ℕ) : ℝ := 2 * coeff n

def tail {n : ℕ} (a b : Fin n) (S : Subsets n) : Subsets n :=
  (S.erase a).erase b

def gate {n : ℕ} (a b : Fin n) (D : ℝ) (g : Subsets n → ℝ)
    (S : Subsets n) : ℝ :=
  if a ∈ S then
    if b ∈ S then coeff n * D - D * (tail a b S).card else g (tail a b S)
  else
    if b ∈ S then radix n * D else coeff n * D + D * (tail a b S).card

theorem tail_mem {n : ℕ} {a b i : Fin n} {S : Subsets n} :
    i ∈ tail a b S ↔ i ≠ b ∧ i ≠ a ∧ i ∈ S := by
  simp [tail]

theorem tail_union {n : ℕ} (a b : Fin n) (X Y : Subsets n) :
    tail a b (X ∪ Y) = tail a b X ∪ tail a b Y := by
  ext i
  simp only [Finset.mem_union, tail_mem]
  tauto

theorem tail_inter {n : ℕ} (a b : Fin n) (X Y : Subsets n) :
    tail a b (X ∩ Y) = tail a b X ∩ tail a b Y := by
  ext i
  simp only [Finset.mem_inter, tail_mem]
  tauto

theorem card_fin_bound {n : ℕ} (S : Subsets n) : (S.card : ℝ) ≤ n := by
  exact_mod_cast (Finset.card_le_univ S).trans_eq (Fintype.card_fin n)

/-- Any `[0,D]`-valued function changes by at most one `D` per added item. -/
theorem bounded_increment {n : ℕ} {D : ℝ} {g : Subsets n → ℝ}
    (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) {X Y : Subsets n} (hXY : X ⊆ Y) :
    g Y - g X ≤ D * Y.card - D * X.card ∧
    g X - g Y ≤ D * Y.card - D * X.card := by
  by_cases he : X = Y
  · simp [he]
  have hD : 0 ≤ D := (hr X).1.trans (hr X).2
  have hnat : X.card + 1 ≤ Y.card := Finset.card_lt_card (lt_of_le_of_ne hXY he)
  have hreal : (X.card : ℝ) + 1 ≤ Y.card := by exact_mod_cast hnat
  have hmul := mul_le_mul_of_nonneg_left hreal hD
  rw [mul_add, mul_one] at hmul
  obtain ⟨hlX, huX⟩ := hr X
  obtain ⟨hlY, huY⟩ := hr Y
  constructor <;> linarith

/-- The four-case gate preserves submodularity. -/
theorem gate_submodular {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hg : IsSubmodular g) (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) :
    IsSubmodular (gate a b D g) := by
  intro A B
  let X := tail a b A
  let Y := tail a b B
  have hD : 0 ≤ D := (hr X).1.trans (hr X).2
  have hu : D * ((X ∪ Y).card : ℝ) + D * ((X ∩ Y).card : ℝ) =
      D * (X.card : ℝ) + D * (Y.card : ℝ) := by
    have ht : ((X ∪ Y).card : ℝ) + ((X ∩ Y).card : ℝ) = (X.card : ℝ) + (Y.card : ℝ) := by
      exact_mod_cast Finset.card_union_add_card_inter X Y
    simpa only [mul_add] using congrArg (D * ·) ht
  have hIX : D * ((X ∩ Y).card : ℝ) ≤ D * (X.card : ℝ) := by
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast Finset.card_le_card Finset.inter_subset_left) hD
  have hIY : D * ((X ∩ Y).card : ℝ) ≤ D * (Y.card : ℝ) := by
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast Finset.card_le_card Finset.inter_subset_right) hD
  have hIU : D * ((X ∩ Y).card : ℝ) ≤ D * ((X ∪ Y).card : ℝ) := by
    have ht : X ∩ Y ⊆ X ∪ Y := Finset.inter_subset_left.trans Finset.subset_union_left
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast Finset.card_le_card ht) hD
  have hX := bounded_increment hr (Finset.subset_union_left : X ⊆ X ∪ Y)
  have hY := bounded_increment hr (Finset.subset_union_right : Y ⊆ X ∪ Y)
  have hX' := bounded_increment hr (Finset.inter_subset_left : X ∩ Y ⊆ X)
  have hY' := bounded_increment hr (Finset.inter_subset_right : X ∩ Y ⊆ Y)
  have hx := (hr X).1
  have hy := (hr Y).1
  have hs := hg X Y
  dsimp only [X, Y] at hu hIX hIY hIU hX hY hX' hY' hx hy hs
  by_cases ha : a ∈ A <;> by_cases hb : b ∈ A <;>
    by_cases hc : a ∈ B <;> by_cases hd : b ∈ B <;>
    simp [gate, Finset.mem_union, Finset.mem_inter, tail_union, tail_inter, ha, hb, hc, hd, radix] <;>
    rcases hX with ⟨hX1, hX2⟩ <;> rcases hY with ⟨hY1, hY2⟩ <;>
    rcases hX' with ⟨hX3, hX4⟩ <;> rcases hY' with ⟨hY3, hY4⟩ <;>
    linarith only [hu, hIX, hIY, hIU, hX1, hX2, hY1, hY2, hX3, hX4, hY3, hY4, hx, hy, hs]

theorem gate_bounds {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) (S : Subsets n) :
    0 ≤ gate a b D g S ∧ gate a b D g S ≤ radix n * D := by
  obtain ⟨hlo, hhi⟩ := hr (tail a b S)
  have hd := hlo.trans hhi
  have h0 := mul_nonneg hd (Nat.cast_nonneg (tail a b S).card)
  have hh := mul_le_mul_of_nonneg_left (card_fin_bound (tail a b S)) hd
  have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
  have hc := mul_nonneg hd hn
  by_cases ha : a ∈ S <;> by_cases hb : b ∈ S <;>
    simp only [gate, ha, hb, ite_true, ite_false, radix, coeff] <;> constructor <;> nlinarith

theorem gate_zero {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hD : 0 < D) (S : Subsets n) :
    gate a b D g S = 0 ↔ a ∈ S ∧ b ∉ S ∧ g (tail a b S) = 0 := by
  have h0 := mul_nonneg hD.le (Nat.cast_nonneg (tail a b S).card)
  have hh := mul_le_mul_of_nonneg_left (card_fin_bound (tail a b S)) hD.le
  have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
  have hc := mul_nonneg hD.le hn
  have hl : 0 < coeff n * D - D * (tail a b S).card := by
    unfold coeff
    nlinarith
  have hu : 0 < coeff n * D + D * (tail a b S).card := by
    unfold coeff
    nlinarith
  have hm : 0 < radix n * D := by
    unfold radix coeff
    positivity
  by_cases ha : a ∈ S <;> by_cases hb : b ∈ S <;>
    simp [gate, ha, hb, ne_of_gt hl, ne_of_gt hu, ne_of_gt hm]

theorem gate_integer {n : ℕ} (a b : Fin n) (d : ℤ) {g : Subsets n → ℝ}
    (hg : ∀ S, ∃ j : ℤ, g S = (j : ℝ)) (S : Subsets n) :
    ∃ j : ℤ, gate a b (d : ℝ) g S = (j : ℝ) := by
  by_cases ha : a ∈ S <;> by_cases hb : b ∈ S
  · refine ⟨((n : ℤ) + 1) * d - d * (tail a b S).card, ?_⟩
    simp [gate, ha, hb, coeff]
  · simpa [gate, ha, hb] using hg (tail a b S)
  · refine ⟨(2 * ((n : ℤ) + 1)) * d, ?_⟩
    simp [gate, ha, hb, radix, coeff]
  · refine ⟨((n : ℤ) + 1) * d + d * (tail a b S).card, ?_⟩
    simp [gate, ha, hb, coeff]

structure Pairing (m n : ℕ) where
  elt : Fin m → Bool → Fin n
  inj : ∀ {i j b c}, elt i b = elt j c → i = j ∧ b = c

def publicPairing (m n : ℕ) (h : 2 * m ≤ n) : Pairing m n where
  elt i b := ⟨if b then m + i.val else i.val, by
    have hi := i.isLt
    split <;> omega⟩
  inj := by
    intro i j b c H
    have hi := i.isLt
    have hj := j.isLt
    have HH := congrArg Fin.val H
    cases b <;> cases c <;> simp at HH <;> try omega
    all_goals exact ⟨Fin.ext (by omega), rfl⟩

def Matches {m n : ℕ} (P : Pairing m n) (z : Bits m) (S : Subsets n) (i : Fin m) : Prop :=
  P.elt i (z i) ∈ S ∧ P.elt i (!(z i)) ∉ S

def rawValue {m n : ℕ} (P : Pairing m n) (z : Bits m) :
    List (Fin m) → Subsets n → ℝ
  | [] => fun _ => 0
  | i :: I => gate (P.elt i (z i)) (P.elt i (!(z i))) (radix n ^ I.length) (rawValue P z I)

def baseline (n t : ℕ) : ℝ :=
  if t = 0 then 0 else coeff n * radix n ^ (t - 1)

def hardValue {m n : ℕ} (P : Pairing m n) (z : Bits m) (π : Equiv.Perm (Fin m)) (S : Subsets n) :
    ℝ := rawValue P z (List.ofFn π) S - baseline n m

theorem radix_pos (n : ℕ) : 0 < radix n := by
  unfold radix coeff
  positivity

theorem raw_bounds {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    ∀ S, 0 ≤ rawValue P z I S ∧ rawValue P z I S ≤ radix n ^ I.length := by
  induction I with
  | nil => simp [rawValue]
  | cons i I ih =>
    intro S
    simpa only [rawValue, List.length_cons, pow_succ'] using gate_bounds
      (P.elt i (z i)) (P.elt i (!(z i))) ih S

theorem raw_submodular {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    IsSubmodular (rawValue P z I) := by
  induction I with
  | nil => intro A B; simp [rawValue]
  | cons i I ih => exact gate_submodular _ _ ih (raw_bounds P z I)

theorem raw_integer {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    ∀ S, ∃ j : ℤ, rawValue P z I S = (j : ℝ) := by
  induction I with
  | nil =>
    intro S
    exact ⟨0, by simp [rawValue]⟩
  | cons i I ih =>
    intro S
    let d : ℤ := (2 * ((n : ℤ) + 1)) ^ I.length
    have hd : (d : ℝ) = radix n ^ I.length := by simp [d, radix, coeff]
    rw [rawValue, ← hd]
    exact gate_integer _ _ d ih S

theorem raw_empty {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    rawValue P z I ∅ = baseline n I.length := by
  cases I <;> simp [rawValue, gate, tail, baseline]

theorem normalized_integer_submodular {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (π : Equiv.Perm (Fin m)) :
    hardValue P z π ∅ = 0 ∧ IsSubmodular (hardValue P z π) ∧
      HasIntegerRange (radix n ^ m) (hardValue P z π) := by
  let I := List.ofFn (π : Fin m → Fin m)
  have hI : I.length = m := List.length_ofFn
  have hbase : rawValue P z I ∅ = baseline n m := (raw_empty P z I).trans (by rw [hI])
  refine ⟨sub_eq_zero.mpr hbase, ?_, ?_⟩
  · intro A B
    have hh := raw_submodular P z I A B
    change rawValue P z I (A ∪ B) + rawValue P z I (A ∩ B) ≤
      rawValue P z I A + rawValue P z I B at hh
    simp only [hardValue]
    dsimp only [I] at hh
    linarith only [hh]
  · intro S
    obtain ⟨h₁, h₂⟩ := raw_bounds P z I S
    obtain ⟨h₃, h₄⟩ := raw_bounds P z I ∅
    rw [hI] at h₂ h₄
    change |rawValue P z I S - baseline n m| ≤ radix n ^ m ∧ _
    rw [← hbase]
    constructor
    · rw [abs_le]
      constructor <;> linarith
    · obtain ⟨jS, hjS⟩ := raw_integer P z I S
      obtain ⟨j0, hj0⟩ := raw_integer P z I ∅
      refine ⟨jS - j0, ?_⟩
      change rawValue P z I S - baseline n m = _
      rw [← hbase]
      simp [hjS, hj0]

theorem pair_tail_mem {m n : ℕ} (P : Pairing m n) {i j : Fin m} (hji : j ≠ i)
    (t u v : Bool) (S : Subsets n) :
    P.elt j t ∈ tail (P.elt i u) (P.elt i v) S ↔ P.elt j t ∈ S := by
  have h₁ : P.elt j t ≠ P.elt i u := fun hh => hji (P.inj hh).1
  have h₂ : P.elt j t ≠ P.elt i v := fun hh => hji (P.inj hh).1
  simp [tail_mem, h₁, h₂]

theorem raw_zero {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m))
    (hI : I.Nodup) (S : Subsets n) :
    rawValue P z I S = 0 ↔ ∀ i ∈ I, Matches P z S i := by
  induction I generalizing S with
  | nil => simp [rawValue]
  | cons i I ih =>
    have hnodup := List.nodup_cons.mp hI
    rw [rawValue, gate_zero _ _ (pow_pos (radix_pos n) _), ih hnodup.2]
    have hh : ∀ j ∈ I, Matches P z (tail (P.elt i (z i)) (P.elt i (!(z i))) S) j
        ↔ Matches P z S j := by
      intro j hj
      have hji : j ≠ i := fun hh => hnodup.1 (hh ▸ hj)
      simp only [Matches, pair_tail_mem P hji]
    simp only [List.forall_mem_cons, Matches] at *
    exact ⟨fun ⟨ha, hb, h⟩ => ⟨⟨ha, hb⟩, fun j hj => (hh j hj).mp (h j hj)⟩,
      fun ⟨⟨ha, hb⟩, h⟩ => ⟨ha, hb, fun j hj => (hh j hj).mpr (h j hj)⟩⟩

def encode {m n : ℕ} (P : Pairing m n) (z : Bits m) : Subsets n :=
  Finset.univ.image (fun i => P.elt i (z i))

def readBits {m n : ℕ} (P : Pairing m n) (S : Subsets n) : Bits m :=
  fun i => decide (P.elt i true ∈ S)

theorem encode_matches {m n : ℕ} (P : Pairing m n) (z : Bits m) (i : Fin m) :
    Matches P z (encode P z) i := by
  constructor
  · exact Finset.mem_image_of_mem _ (Finset.mem_univ i)
  · intro h
    obtain ⟨j, _, hj⟩ := Finset.mem_image.mp h
    obtain ⟨hji, hbits⟩ := P.inj hj
    subst j
    cases hs : z i <;> simp [hs] at hbits

theorem minimum_recovers {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (π : Equiv.Perm (Fin m)) (S : Subsets n) (h : IsMinimum (hardValue P z π) S) :
    readBits P S = z := by
  let I := List.ofFn (π : Fin m → Fin m)
  have hn : I.Nodup := List.nodup_ofFn.mpr π.injective
  have he := (raw_zero P z I hn (encode P z)).mpr (fun i _ => encode_matches P z i)
  have hl := h (encode P z)
  change rawValue P z I S - baseline n m ≤ rawValue P z I (encode P z) - baseline n m at hl
  have hz : rawValue P z I S = 0 := by
    have := (raw_bounds P z I S).1
    linarith
  funext i
  have hi : i ∈ I := List.mem_ofFn.mpr ⟨π.symm i, π.apply_symm_apply i⟩
  have hm := (raw_zero P z I hn S).mp hz i hi
  cases hzi : z i <;> simp_all [Matches, readBits]

/-- The two supplied bits are for the empty and the full pair respectively. -/
def complete {m n : ℕ} (P : Pairing m n) (S : Subsets n) (empty full : Bool) : Bits m :=
  fun i => if P.elt i false ∈ S then
    if P.elt i true ∈ S then full else false
  else
    if P.elt i true ∈ S then true else empty

def prefixScore {m : ℕ} (z x : Bits m) : List (Fin m) → ℕ
  | [] => 0
  | i :: I => if x i = z i then prefixScore z x I + 1 else 0

def leadingOnes {m : ℕ} (z : Bits m) (π : Equiv.Perm (Fin m)) (x : Bits m) : ℕ :=
  prefixScore z x (List.ofFn π)

def decodeValue (n t : ℕ) (card : ℝ) (p0 p1 pM : ℕ) : ℝ :=
  let p := min p0 p1
  if t ≤ p then 0 else
    let D := radix n ^ (t - (p + 1))
    if p0 = p1 then radix n * D
    else if (pM = p ↔ p0 = p) then coeff n * D + D * (card - p)
    else coeff n * D - D * (card - p - 2)

theorem decode_succ (n t : ℕ) (c : ℝ) (p0 p1 pM : ℕ) :
    decodeValue n (t + 1) (c + 1) (p0 + 1) (p1 + 1) (pM + 1) =
      decodeValue n t c p0 p1 pM := by
  have hc : c + 1 - ((min p0 p1 + 1 : ℕ) : ℝ) = c - (min p0 p1 : ℕ) := by
    push_cast
    ring
  simp [decodeValue, hc, Nat.add_sub_add_right]

theorem prefix_congr {m : ℕ} (z x y : Bits m) (I : List (Fin m))
    (hxy : ∀ i ∈ I, x i = y i) : prefixScore z x I = prefixScore z y I := by
  induction I with
  | nil => rfl
  | cons i I ih =>
    rw [prefixScore, prefixScore, hxy i List.mem_cons_self,
      ih (fun j hj => hxy j (List.mem_cons_of_mem _ hj))]

theorem prefix_tail {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (i : Fin m) (I : List (Fin m)) (hi : i ∉ I) (S : Subsets n)
    (a b empty full : Bool) :
    prefixScore z (complete P (tail (P.elt i a) (P.elt i b) S) empty full) I =
      prefixScore z (complete P S empty full) I := by
  apply prefix_congr
  intro j hj
  have hji : j ≠ i := fun eq => hi (eq ▸ hj)
  simp [complete, pair_tail_mem P hji]

theorem tail_card_empty {n : ℕ} {a b : Fin n} {S : Subsets n} (ha : a ∉ S) (hb : b ∉ S) :
    ((tail a b S).card : ℝ) = S.card := by
  simp [tail, Finset.erase_eq_of_notMem, ha, hb]

theorem tail_card_one {n : ℕ} {a b : Fin n} {S : Subsets n} (ha : a ∈ S) (hb : b ∉ S) :
    ((tail a b S).card : ℝ) + 1 = S.card := by
  have hb' : b ∉ S.erase a := fun hh => hb (Finset.mem_of_mem_erase hh)
  simp [tail, Finset.erase_eq_of_notMem hb', Finset.cast_card_erase_of_mem ha]

theorem tail_card_two {n : ℕ} {a b : Fin n} {S : Subsets n} (hab : a ≠ b)
    (ha : a ∈ S) (hb : b ∈ S) :
    ((tail a b S).card : ℝ) = (S.card : ℝ) - 2 := by
  have hb' : b ∈ S.erase a := Finset.mem_erase.mpr ⟨Ne.symm hab, hb⟩
  rw [tail, Finset.cast_card_erase_of_mem hb', Finset.cast_card_erase_of_mem ha]
  ring

/-- Exact simulation of the raw oracle, including non-singleton queries. -/
theorem decode_exact_list {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m))
    (hI : I.Nodup) (S : Subsets n) :
    decodeValue n I.length S.card
      (prefixScore z (complete P S false false) I)
      (prefixScore z (complete P S true true) I)
      (prefixScore z (complete P S false true) I) = rawValue P z I S := by
  induction I generalizing S with
  | nil => simp [decodeValue, rawValue]
  | cons i I ih =>
    obtain ⟨hi, hn⟩ := List.nodup_cons.mp hI
    have ha_ne : P.elt i false ≠ P.elt i true := fun h => by cases (P.inj h).2
    have ht {a b : Bool} (h₁ : P.elt i a ∈ S) (h₂ : P.elt i b ∉ S) :
        decodeValue n (I.length + 1) S.card
          (prefixScore z (complete P S false false) I + 1)
          (prefixScore z (complete P S true true) I + 1)
          (prefixScore z (complete P S false true) I + 1) =
          rawValue P z I (tail (P.elt i a) (P.elt i b) S) := by
      rw [← tail_card_one h₁ h₂, decode_succ]
      simpa only [prefix_tail P z i I hi] using
        ih hn (tail (P.elt i a) (P.elt i b) S)
    by_cases h0 : P.elt i false ∈ S <;> by_cases h1 : P.elt i true ∈ S <;>
      cases hz : z i
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue,
        tail_card_two ha_ne h0 h1]
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue,
        tail_card_two ha_ne.symm h1 h0]
    · simpa [rawValue, gate, h0, h1, hz, prefixScore, complete] using ht h0 h1
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue]
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue]
    · simpa [rawValue, gate, h0, h1, hz, prefixScore, complete] using ht h1 h0
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue, tail_card_empty h0 h1]
    · simp [rawValue, gate, h0, h1, hz, prefixScore, complete, decodeValue, tail_card_empty h1 h0]

theorem decode_exact {m n : ℕ} (P : Pairing m n) (z : Bits m) (π : Equiv.Perm (Fin m))
    (S : Subsets n) :
    decodeValue n m S.card
      (leadingOnes z π (complete P S false false))
      (leadingOnes z π (complete P S true true))
      (leadingOnes z π (complete P S false true)) - baseline n m = hardValue P z π S := by
  have h := decode_exact_list P z (List.ofFn π) (List.nodup_ofFn.mpr π.injective) S
  simpa only [List.length_ofFn, leadingOnes, hardValue] using
    congrArg (fun v => v - baseline n m) h

noncomputable def simulateTree {m n : ℕ} (P : Pairing m n) :
    {q : ℕ} → DetQueryTree n q → LOQueryTree m (3 * q)
  | _, .output S => .output (readBits P S)
  | _, .query S next =>
    .query (complete P S false false) fun p0 =>
      .query (complete P S true true) fun p1 =>
        .query (complete P S false true) fun pM =>
          simulateTree P (next (decodeValue n m S.card p0 p1 pM - baseline n m))

theorem eval_simulate {m n q : ℕ} (P : Pairing m n) (T : DetQueryTree n q)
    (z : Bits m) (π : Equiv.Perm (Fin m)) :
    evalTree (simulateTree P T) (leadingOnes z π) =
      readBits P (evalTree T (hardValue P z π)) := by
  induction T with
  | output S => rfl
  | query S next ih =>
    simpa only [simulateTree, evalTree, decode_exact] using ih (hardValue P z π S)

open scoped ENNReal

def RandExactSFM {n q : ℕ} (ρ : PMF (DetQueryTree n q)) (R : ℝ) : Prop :=
  ∀ f, f ∅ = 0 → IsSubmodular f → HasIntegerRange R f →
    (2 / 3 : ℝ≥0∞) ≤ ρ.toOuterMeasure {T | IsMinimum f (evalTree T f)}

def RandRecoverBits {m q : ℕ} (ρ : PMF (LOQueryTree m q)) : Prop :=
  ∀ z π, (2 / 3 : ℝ≥0∞) ≤ ρ.toOuterMeasure {T | evalTree T (leadingOnes z π) = z}

theorem randomized_simulation {m n q : ℕ} (P : Pairing m n) (ρ : PMF (DetQueryTree n q))
    (hρ : RandExactSFM ρ (radix n ^ m)) :
    RandRecoverBits (ρ.map (simulateTree P)) := by
  intro z π
  obtain ⟨hnorm, hsub, hr⟩ := normalized_integer_submodular P z π
  rw [PMF.toOuterMeasure_map_apply]
  apply (hρ (hardValue P z π) hnorm hsub hr).trans
  apply ρ.toOuterMeasure.mono
  intro T hT
  change evalTree (simulateTree P T) (leadingOnes z π) = z
  rw [eval_simulate]
  exact minimum_recovers P z π _ hT

/-- The bounded-error consequence of Afshani et al., arXiv:1812.08480v1,
Theorem 5.1. From a successful depth-`Q` bit-recovery tree, independently
restart and verify its answer with one query per attempt, then use `m`
single-bit inversions to recover the permutation. The Las Vegas cost is
at most `(3/2)*(Q+1)+m`; see equation (2) of THEORY.md. -/
def PublishedLOBound (m : ℕ) (L : ℝ) : Prop :=
  ∀ (Q : ℕ) (ρ : PMF (LOQueryTree m Q)), RandRecoverBits ρ →
    L ≤ (3 / 2 : ℝ) * ((Q : ℝ) + 1) + m

/-- Exact numerical lower bound on the announced worst-case query cap.
The only external hypothesis is the LeadingOnes bound just documented. -/
theorem randomized_query_lower_bound {n q : ℕ} (c : ℝ)
    (hLO : PublishedLOBound (n / 2) (c * (↑(n / 2) : ℝ) * Real.log (Real.log (↑(n / 2) : ℝ))))
    (ρ : PMF (DetQueryTree n q)) (hρ : RandExactSFM ρ (radix n ^ (n / 2))) :
    c * (↑(n / 2) : ℝ) * Real.log (Real.log (↑(n / 2) : ℝ)) ≤
      (3 / 2 : ℝ) * (3 * (q : ℝ) + 1) + (↑(n / 2) : ℝ) := by
  let P := publicPairing (n / 2) n (by omega)
  have h := hLO (3 * q) (ρ.map (simulateTree P)) (randomized_simulation P ρ hρ)
  simpa only [Nat.cast_mul, Nat.cast_ofNat] using h

open Filter

/-- The bound is `Ω(n log log n)` with coefficient `c/54` for sufficiently large `n`. -/
theorem randomized_query_lower_bound_asymptotic (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, PublishedLOBound m (c * (m : ℝ) * Real.log (Real.log (m : ℝ)))) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ (q : ℕ) (ρ : PMF (DetQueryTree n q)),
      RandExactSFM ρ (radix n ^ (n / 2)) →
      c / 54 * (n : ℝ) * Real.log (Real.log (n : ℝ)) ≤ (q : ℝ) := by
  have ht : Tendsto (fun j : ℕ => Real.log (Real.log (j : ℝ))) atTop atTop :=
    Real.tendsto_log_atTop.comp (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop)
  obtain ⟨L, hL⟩ := eventually_atTop.mp (ht.eventually_ge_atTop (max (Real.log 2) (4 / c)))
  refine ⟨2 * max m₀ (max L 3), ?_⟩
  intro n hn q ρ hρ
  let m := n / 2
  have hm : max m₀ (max L 3) ≤ m := by dsimp [m]; omega
  have hm₀ : m₀ ≤ m := (le_max_left _ _).trans hm
  have hmL : L ≤ m := (le_max_left _ _).trans ((le_max_right _ _).trans hm)
  have hm₃ : 3 ≤ m := (le_max_right _ _).trans ((le_max_right _ _).trans hm)
  have hn₃ : n ≤ 3 * m := by dsimp [m] at *; omega
  have hn₆ : 6 ≤ n := by dsimp [m] at hm₃; omega
  have hmR : (3 : ℝ) ≤ m := by exact_mod_cast hm₃
  have hnR : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hmLog : 0 < Real.log (m : ℝ) := Real.log_pos (by linarith)
  have hnLog : 0 < Real.log (n : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < n by omega))
  have hmPow : (n : ℝ) ≤ (m : ℝ) ^ 2 := by
    have hh : n ≤ m ^ 2 := by
      rw [pow_two]
      exact hn₃.trans (Nat.mul_le_mul_right m hm₃)
    exact_mod_cast hh
  have hlog : Real.log (n : ℝ) ≤ 2 * Real.log (m : ℝ) := by
    have hh := Real.log_le_log hnR hmPow
    simpa [Real.log_pow] using hh
  have hLM : Real.log 2 ≤ Real.log (Real.log (m : ℝ)) :=
    (le_max_left _ _).trans (hL m hmL)
  have hL₄ : 4 / c ≤ Real.log (Real.log (m : ℝ)) := (le_max_right _ _).trans (hL m hmL)
  have hLM₀ : 0 ≤ Real.log (Real.log (m : ℝ)) :=
    (Real.log_nonneg (by norm_num : (1 : ℝ) ≤ 2)).trans hLM
  have hloglog : Real.log (Real.log (n : ℝ)) ≤ 2 * Real.log (Real.log (m : ℝ)) := by
    have hh := Real.log_le_log hnLog hlog
    rw [Real.log_mul (by norm_num : (2 : ℝ) ≠ 0) (ne_of_gt hmLog)] at hh
    linarith
  have hb := randomized_query_lower_bound c (hLO m hm₀) ρ hρ
  change c * (m : ℝ) * Real.log (Real.log (m : ℝ)) ≤
    (3 / 2 : ℝ) * (3 * (q : ℝ) + 1) + (m : ℝ) at hb
  have hlarge : 4 * (m : ℝ) ≤ c * (m : ℝ) * Real.log (Real.log (m : ℝ)) := by
    have hh := mul_le_mul_of_nonneg_right ((div_le_iff₀ hc).mp hL₄)
      (Nat.cast_nonneg (α := ℝ) m)
    linarith only [hh]
  have hlast : c / 9 * (m : ℝ) * Real.log (Real.log (m : ℝ)) ≤ (q : ℝ) := by
    linarith only [hb, hlarge, hmR]
  calc
    _ ≤ (c / 54 * (n : ℝ)) * (2 * Real.log (Real.log (m : ℝ))) :=
      mul_le_mul_of_nonneg_left hloglog (by positivity)
    _ = (c / 27 * (n : ℝ)) * Real.log (Real.log (m : ℝ)) := by ring
    _ ≤ (c / 9 * (m : ℝ)) * Real.log (Real.log (m : ℝ)) := by
      have hh : (n : ℝ) ≤ 3 * (m : ℝ) := by exact_mod_cast hn₃
      have hmul := mul_le_mul_of_nonneg_left hh (by positivity : 0 ≤ c / 27)
      exact mul_le_mul_of_nonneg_right (by linarith only [hmul]) hLM₀
    _ ≤ _ := hlast

end SFM
