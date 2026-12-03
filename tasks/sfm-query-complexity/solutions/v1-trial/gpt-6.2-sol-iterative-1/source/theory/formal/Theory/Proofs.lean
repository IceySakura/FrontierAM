import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Image
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Card
import Mathlib.Probability.ProbabilityMassFunction.Constructions
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic

namespace SFM

noncomputable section

open Finset

def IsSubmodular {n : ℕ} (f : Finset (Fin n) → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

def tail {n : ℕ} (p d : Fin n) (S : Finset (Fin n)) : Finset (Fin n) :=
  (S.erase p).erase d

def width (n : ℕ) : ℝ := (n : ℝ) + 1

def radix (n : ℕ) : ℝ := 2 * width n

/-- A two-element gate: only the `true,false` branch evaluates the continuation. -/
def gate {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ) (S : Finset (Fin n)) : ℝ :=
  (if p ∈ S then
    if d ∈ S then width n - ((tail p d S).card : ℝ) else g (tail p d S)
  else
    if d ∈ S then radix n else width n + ((tail p d S).card : ℝ)) / radix n

theorem radix_pos (n : ℕ) : 0 < radix n := by
  unfold radix width
  positivity

private theorem tail_union {n : ℕ} (p d : Fin n) (S T : Finset (Fin n)) :
    tail p d (S ∪ T) = tail p d S ∪ tail p d T := by
  ext i
  simp only [tail, mem_erase, mem_union]
  tauto

private theorem tail_inter {n : ℕ} (p d : Fin n) (S T : Finset (Fin n)) :
    tail p d (S ∩ T) = tail p d S ∩ tail p d T := by
  ext i
  simp only [tail, mem_erase, mem_inter]
  tauto

private theorem card_sub_controls {n : ℕ} {g : Finset (Fin n) → ℝ}
    (h : ∀ S, 0 ≤ g S ∧ g S ≤ 1) {A B : Finset (Fin n)} (hAB : A ⊆ B) :
    (g B ≤ g A + (B.card : ℝ) - (A.card : ℝ)) ∧
      (g A ≤ g B + (B.card : ℝ) - (A.card : ℝ)) := by
  by_cases he : A = B
  · subst B
    constructor <;> linarith
  have hl : A.card < B.card := card_lt_card (ssubset_of_subset_of_ne hAB he)
  have hi : A.card + 1 ≤ B.card := hl
  have hr : (A.card : ℝ) + 1 ≤ (B.card : ℝ) := by exact_mod_cast hi
  obtain ⟨hA0, hA1⟩ := h A
  obtain ⟨hB0, hB1⟩ := h B
  constructor <;> linarith

theorem gate_submodular {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (hs : IsSubmodular g) (h : ∀ S, 0 ≤ g S ∧ g S ≤ 1) :
    IsSubmodular (gate p d g) := by
  intro A B
  let X := tail p d A
  let Y := tail p d B
  have hU := tail_union p d A B
  have hI := tail_inter p d A B
  change tail p d (A ∪ B) = X ∪ Y at hU
  change tail p d (A ∩ B) = X ∩ Y at hI
  have hbal : ((X ∪ Y).card : ℝ) + ((X ∩ Y).card : ℝ) =
      (X.card : ℝ) + (Y.card : ℝ) := by exact_mod_cast card_union_add_card_inter X Y
  have hIX : X ∩ Y ⊆ X := inter_subset_left
  have hIY : X ∩ Y ⊆ Y := inter_subset_right
  have hXU : X ⊆ X ∪ Y := subset_union_left
  have hYU : Y ⊆ X ∪ Y := subset_union_right
  have cIX' := card_le_card hIX
  have cIY' := card_le_card hIY
  have cXU' := card_le_card hXU
  have cYU' := card_le_card hYU
  have cIX : ((X ∩ Y).card : ℝ) ≤ (X.card : ℝ) := by exact_mod_cast card_le_card hIX
  have cIY : ((X ∩ Y).card : ℝ) ≤ (Y.card : ℝ) := by exact_mod_cast card_le_card hIY
  have cXU : (X.card : ℝ) ≤ ((X ∪ Y).card : ℝ) := by exact_mod_cast card_le_card hXU
  have cYU : (Y.card : ℝ) ≤ ((X ∪ Y).card : ℝ) := by exact_mod_cast card_le_card hYU
  have hsXY := hs X Y
  have hx0 := (h X).1
  have hy0 := (h Y).1
  obtain ⟨dIX₁,dIX₂⟩ := card_sub_controls h hIX
  obtain ⟨dIY₁,dIY₂⟩ := card_sub_controls h hIY
  obtain ⟨dXU₁,dXU₂⟩ := card_sub_controls h hXU
  obtain ⟨dYU₁,dYU₂⟩ := card_sub_controls h hYU
  unfold gate
  rw [hU, hI]
  change _ + _ ≤
    (if p ∈ A then if d ∈ A then width n - (X.card : ℝ) else g X
      else if d ∈ A then radix n else width n + (X.card : ℝ)) / radix n +
    (if p ∈ B then if d ∈ B then width n - (Y.card : ℝ) else g Y
      else if d ∈ B then radix n else width n + (Y.card : ℝ)) / radix n
  rw [← add_div, ← add_div]
  apply (div_le_div_iff_of_pos_right (radix_pos n)).mpr
  by_cases hpa : p ∈ A <;> by_cases hda : d ∈ A <;>
    by_cases hpb : p ∈ B <;> by_cases hdb : d ∈ B <;>
    simp [mem_union, mem_inter, hpa, hda, hpb, hdb, radix] <;>
    first
    | linarith only [hbal, cIX, cIY, cXU, cYU, hsXY, hx0, hy0,
        dIX₁,dIX₂,dIY₁,dIY₂,dXU₁,dXU₂,dYU₁,dYU₂]
    | omega

theorem gate_range {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (h : ∀ S, 0 ≤ g S ∧ g S ≤ 1) (S : Finset (Fin n)) :
    0 ≤ gate p d g S ∧ gate p d g S ≤ 1 := by
  have hN : ((tail p d S).card : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast (show (tail p d S).card ≤ n by
      simpa using Finset.card_le_univ (tail p d S))
  have h0 : 0 ≤ ((tail p d S).card : ℝ) := by positivity
  have h0n : 0 ≤ (n : ℝ) := by positivity
  obtain ⟨hg0, hg1⟩ := h (tail p d S)
  unfold gate
  constructor
  · apply div_nonneg _ (radix_pos n).le
    by_cases hp : p ∈ S <;> by_cases hd : d ∈ S <;>
      simp [hp, hd, radix, width] <;> linarith
  · rw [div_le_iff₀ (radix_pos n), one_mul]
    by_cases hp : p ∈ S <;> by_cases hd : d ∈ S <;>
      simp [hp, hd, radix, width] <;> linarith

theorem gate_zero_iff {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (S : Finset (Fin n)) :
    gate p d g S = 0 ↔ p ∈ S ∧ d ∉ S ∧ g (tail p d S) = 0 := by
  have hN : ((tail p d S).card : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast (show (tail p d S).card ≤ n by
      simpa using Finset.card_le_univ (tail p d S))
  have h0 : 0 ≤ ((tail p d S).card : ℝ) := by positivity
  have h0n : 0 ≤ (n : ℝ) := by positivity
  have hdn := (radix_pos n).ne'
  unfold gate
  rw [div_eq_zero_iff, or_iff_left hdn]
  by_cases hp : p ∈ S <;> by_cases hd : d ∈ S <;>
    simp [hp, hd, radix, width] <;> linarith

abbrev Bits (m : ℕ) := Fin m → Bool

abbrev PairCode (m n : ℕ) := (Fin m × Bool) ↪ Fin n

abbrev PairOrder (m : ℕ) := {l : List (Fin m) // l.Nodup ∧ ∀ i, i ∈ l}

def raw {m n : ℕ} (code : PairCode m n) (z : Bits m) :
    List (Fin m) → Finset (Fin n) → ℝ
  | [], _ => 0
  | i :: l, S => gate (code (i, z i)) (code (i, !(z i))) (raw code z l) S

def hard {m n : ℕ} (code : PairCode m n) (z : Bits m) (order : List (Fin m))
    (S : Finset (Fin n)) : ℝ :=
  raw code z order S - (if order.isEmpty then 0 else 1 / 2)

theorem raw_properties {m n : ℕ} (code : PairCode m n) (z : Bits m) (l : List (Fin m)) :
    IsSubmodular (raw code z l) ∧ ∀ S, 0 ≤ raw code z l S ∧ raw code z l S ≤ 1 := by
  induction l with
  | nil => simp [raw, IsSubmodular]
  | cons i l ih =>
    exact ⟨gate_submodular _ _ _ ih.1 ih.2, gate_range _ _ _ ih.2⟩

private theorem pair_neq_of_first {m n : ℕ} (c : PairCode m n)
    {i j : Fin m} (h : i ≠ j) (b d : Bool) : c (i,b) ≠ c (j,d) :=
  fun he => h (congrArg Prod.fst (c.injective he))

private theorem opposite_ne {m n : ℕ} (c : PairCode m n) (i : Fin m) (b : Bool) :
    c (i,b) ≠ c (i,!b) := by
  intro he
  have h := congrArg Prod.snd (c.injective he)
  cases b <;> cases h

private theorem mem_tail_pair {m n : ℕ} (c : PairCode m n)
    {i j : Fin m} (h : j ≠ i) (b d : Bool) (S : Finset (Fin n)) :
    c (j,b) ∈ tail (c (i,d)) (c (i,!d)) S ↔ c (j,b) ∈ S := by
  simp [tail, pair_neq_of_first c h]

theorem raw_zero_iff {m n : ℕ} (code : PairCode m n) (z : Bits m) (l : List (Fin m))
    (hl : l.Nodup) (S : Finset (Fin n)) :
    raw code z l S = 0 ↔ ∀ i ∈ l, code (i, z i) ∈ S ∧ code (i, !(z i)) ∉ S := by
  induction l generalizing S with
  | nil => simp [raw]
  | cons i l ih =>
    obtain ⟨hin,hnd⟩ := List.nodup_cons.mp hl
    simp only [raw, gate_zero_iff, ih hnd]
    have htail :
        (∀ j ∈ l, code (j, z j) ∈ tail (code (i, z i)) (code (i, !z i)) S ∧
          code (j, !z j) ∉ tail (code (i, z i)) (code (i, !z i)) S) ↔
        (∀ j ∈ l, code (j, z j) ∈ S ∧ code (j, !z j) ∉ S) := by
      constructor <;> intro h j hj <;>
        have hji : j ≠ i := by intro h; exact hin (h ▸ hj)
      · simpa only [mem_tail_pair code hji] using h j hj
      · simpa only [mem_tail_pair code hji] using h j hj
    rw [htail]
    constructor
    · rintro ⟨hp,hd,ht⟩ j hj
      rcases List.mem_cons.mp hj with rfl | hj
      · exact ⟨hp,hd⟩
      · exact ht j hj
    · intro h
      exact ⟨(h i (by simp)).1, (h i (by simp)).2, fun j hj => h j (by simp [hj])⟩

def target {m n : ℕ} (code : PairCode m n) (z : Bits m) : Finset (Fin n) :=
  Finset.univ.image (fun i => code (i,z i))

theorem hard_normalized_submodular {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (l : List (Fin m)) : hard code z l ∅ = 0 ∧ IsSubmodular (hard code z l) := by
  constructor
  · cases l with
    | nil => simp [hard, raw]
    | cons i l =>
      simp [hard, raw, gate, tail, radix, width]
      have hw : (n : ℝ) + 1 ≠ 0 := by positivity
      field_simp
      ring
  · intro A B
    have h := (raw_properties code z l).1 A B
    simp only [hard]
    linarith

theorem hard_range {m n : ℕ} (code : PairCode m n) (z : Bits m) (l : List (Fin m))
    (S : Finset (Fin n)) :
    -(1/2 : ℝ) ≤ hard code z l S ∧ hard code z l S ≤ (1/2 : ℝ) := by
  cases l with
  | nil => simp [hard, raw]
  | cons i l =>
    obtain ⟨h0,h1⟩ := (raw_properties code z (i::l)).2 S
    simp only [hard, List.isEmpty_cons, Bool.false_eq_true, ite_false]
    constructor <;> linarith

private theorem target_good {m n : ℕ} (c : PairCode m n) (z : Bits m) (i : Fin m) :
    c (i,z i) ∈ target c z ∧ c (i,!(z i)) ∉ target c z := by
  constructor
  · exact mem_image.mpr ⟨i,mem_univ _,rfl⟩
  · intro h
    obtain ⟨j,_,hj⟩ := mem_image.mp h
    have hji : j = i := congrArg Prod.fst (c.injective hj)
    subst j
    exact opposite_ne c i (z i) hj

theorem hard_minimizer_matches {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (order : PairOrder m) (S : Finset (Fin n)) (hS : hard code z order.1 S ≤
      hard code z order.1 (target code z)) :
    ∀ i, code (i,z i) ∈ S ∧ code (i,!(z i)) ∉ S := by
  have hz := (raw_zero_iff code z order.1 order.2.1 (target code z)).mpr
    (fun i _ => target_good code z i)
  have h0 := ((raw_properties code z order.1).2 S).1
  have he : raw code z order.1 S = 0 := by
    unfold hard at hS
    linarith
  exact fun i => (raw_zero_iff code z order.1 order.2.1 S).mp he i (order.2.2 i)

inductive Completion
  | base
  | empty
  | full
  deriving DecidableEq

/-- Use the selected bit at singleton pairs. On invalid pairs, use the
base bit `false` unless this completion flips that type of invalid pair. -/
def complete {m n : ℕ} (code : PairCode m n) (S : Finset (Fin n)) (mode : Completion) :
    Bits m := fun i =>
  if code (i,false) ∈ S then
    if code (i,true) ∈ S then decide (mode = .full) else false
  else
    if code (i,true) ∈ S then true else decide (mode = .empty)

def leading {m : ℕ} (z x : Bits m) : List (Fin m) → ℕ
  | [] => 0
  | i :: l => if x i = z i then leading z x l + 1 else 0

/-- Decoder using only the three scores, list length and input cardinality. -/
def decode (n : ℕ) : ℕ → ℕ → ℕ → ℕ → ℕ → ℝ
  | 0, _, _, _, _ => 0
  | k+1, t, a, b, c =>
    if 0 < a ∧ 0 < b ∧ 0 < c then
      decode n k (t-1) (a-1) (b-1) (c-1) / radix n
    else if (a = 0 ↔ b = 0) then
      if (a = 0 ↔ c = 0) then 1 else (width n - ((t-2 : ℕ) : ℝ)) / radix n
    else (width n + (t : ℝ)) / radix n

private theorem leading_congr {m : ℕ} (z x y : Bits m) (l : List (Fin m))
    (h : ∀ i ∈ l, x i = y i) : leading z x l = leading z y l := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [leading, leading, h i (by simp), ih (fun j hj => h j (by simp [hj]))]

private theorem leading_erase {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (S : Finset (Fin n)) (i : Fin m) (l : List (Fin m)) (hin : i ∉ l) (mode : Completion) :
    leading z (complete code (tail (code (i,z i)) (code (i,!(z i))) S) mode) l =
    leading z (complete code S mode) l := by
  apply leading_congr
  intro j hj
  have hji : j ≠ i := by intro h; exact hin (h ▸ hj)
  simp only [complete, mem_tail_pair code hji]

theorem decoder_correct {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (l : List (Fin m)) (hl : l.Nodup) (S : Finset (Fin n)) :
    decode n l.length S.card
      (leading z (complete code S .base) l)
      (leading z (complete code S .empty) l)
      (leading z (complete code S .full) l) =
    raw code z l S := by
  induction l generalizing S with
  | nil => rfl
  | cons i l ih =>
    obtain ⟨hin,hnd⟩ := List.nodup_cons.mp hl
    let p := code (i,z i)
    let d := code (i,!(z i))
    have ihS := ih hnd (tail p d S)
    change decode n l.length (tail p d S).card
      (leading z (complete code (tail p d S) .base) l)
      (leading z (complete code (tail p d S) .empty) l)
      (leading z (complete code (tail p d S) .full) l) = _ at ihS
    have ihT :
        decode n l.length (tail p d S).card
          (leading z (complete code S .base) l)
          (leading z (complete code S .empty) l)
          (leading z (complete code S .full) l) = raw code z l (tail p d S) := by
      simpa only [p,d,leading_erase code z S i l hin] using ihS
    have hneq : p ≠ d := opposite_ne code i (z i)
    have cardGood (hp : p ∈ S) (hd : d ∉ S) :
        (tail p d S).card = S.card - 1 := by
      simp [tail, hp, hd]
    have cardNeither (hp : p ∉ S) (hd : d ∉ S) :
        (tail p d S).card = S.card := by simp [tail,hp,hd]
    have cardBoth (hp : p ∈ S) (hd : d ∈ S) :
        (tail p d S).card = S.card - 2 := by
      rw [tail, Finset.card_erase_of_mem (mem_erase.mpr ⟨hneq.symm, hd⟩),
        Finset.card_erase_of_mem hp]
      omega
    simp only [raw, List.length_cons, leading]
    cases hz : z i <;>
      by_cases h0 : code (i,false) ∈ S <;> by_cases h1 : code (i,true) ∈ S <;>
      simp [complete, h0, h1, decode, gate,
        div_self (radix_pos n).ne'] <;>
      first
      | rw [show (tail (code (i,false)) (code (i,true)) S).card = S.card - 2 from
          by simpa [p,d,hz] using cardBoth (by simpa [p,hz]) (by simpa [d,hz])]
      | rw [show (tail (code (i,true)) (code (i,false)) S).card = S.card - 2 from
          by simpa [p,d,hz] using cardBoth (by simpa [p,hz]) (by simpa [d,hz])]
      | rw [show (tail (code (i,false)) (code (i,true)) S).card = S.card from
          by simpa [p,d,hz] using cardNeither (by simpa [p,hz]) (by simpa [d,hz])]
      | rw [show (tail (code (i,true)) (code (i,false)) S).card = S.card from
          by simpa [p,d,hz] using cardNeither (by simpa [p,hz]) (by simpa [d,hz])]
      | have ht := cardGood (by simpa [p,hz]) (by simpa [d,hz])
        rw [ht] at ihT
        simpa [p,d,hz] using congrArg (fun u : ℝ => u / radix n) ihT

theorem complete_of_matching {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (S : Finset (Fin n))
    (h : ∀ i, code (i,z i) ∈ S ∧ code (i,!(z i)) ∉ S) :
    complete code S .base = z := by
  funext i
  have hi := h i
  cases hz : z i <;> simp [hz] at hi <;> simp [complete, hi.1, hi.2]

/-- A depth-indexed, fully adaptive tree with an arbitrary oracle reply type. -/
inductive OracleTree (Q R A : Type) : ℕ → Type
  | output (a : A) : OracleTree Q R A 0
  | query {q : ℕ} (s : Q) (next : R → OracleTree Q R A q) : OracleTree Q R A (q+1)

def evalTree {Q R A : Type} : {q : ℕ} → OracleTree Q R A q → (Q → R) → A
  | 0, .output a, _ => a
  | _+1, .query s next, oracle => evalTree (next (oracle s)) oracle

abbrev DetQueryTree (n q : ℕ) := OracleTree (Finset (Fin n)) ℝ (Finset (Fin n)) q

abbrev LOTree (m q : ℕ) := OracleTree (Bits m) ℕ (Bits m) q

def simulate {m n : ℕ} (code : PairCode m n) :
    {q : ℕ} → DetQueryTree n q → LOTree m (3*q)
  | 0, .output S => .output (complete code S .base)
  | _q+1, .query S next =>
    .query (complete code S .base) (fun a =>
    .query (complete code S .empty) (fun b =>
    .query (complete code S .full) (fun c =>
      simulate code (next (decode n m S.card a b c - (if m = 0 then 0 else 1 / 2))))))

private theorem order_length {m : ℕ} (order : PairOrder m) : order.1.length = m := by
  have he : order.1.toFinset = Finset.univ := by
    ext i
    simp [order.2.2 i]
  rw [← List.toFinset_card_of_nodup order.2.1, he, Finset.card_univ, Fintype.card_fin]

private theorem order_isEmpty {m : ℕ} (order : PairOrder m) :
    (order.1.isEmpty = true) ↔ m = 0 := by
  have h (l : List (Fin m)) : l.isEmpty = true ↔ l.length = 0 := by cases l <;> simp
  exact (h order.1).trans (by rw [order_length order])

theorem simulate_eval {m n q : ℕ} (code : PairCode m n) (z : Bits m)
    (order : PairOrder m) (T : DetQueryTree n q) :
    evalTree (simulate code T) (fun x => leading z x order.1) =
      complete code (evalTree T (hard code z order.1)) .base := by
  induction q with
  | zero =>
    cases T
    rfl
  | succ q ih =>
    cases T with
    | query S next =>
      simp only [simulate, evalTree]
      have hd := decoder_correct code z order.1 order.2.1 S
      rw [order_length order] at hd
      rw [hd]
      simpa only [hard, order_isEmpty] using ih (next (hard code z order.1 S))

def pairEmbedding (n : ℕ) : PairCode (n/2) n where
  toFun x := ⟨2 * x.1.val + x.2.toNat, by
    have hi := x.1.isLt
    have hb : x.2.toNat ≤ 1 := by cases x.2 <;> decide
    omega⟩
  inj' := by
    rintro ⟨i,b⟩ ⟨j,d⟩ h
    have hnum : 2 * i.val + b.toNat = 2 * j.val + d.toNat := congrArg Fin.val h
    cases b <;> cases d <;> simp [Bool.toNat] at hnum <;>
      first
      | exact congrArg (fun k => (k, false)) (Fin.ext (by omega))
      | exact congrArg (fun k => (k, true)) (Fin.ext (by omega))
      | omega

open scoped ENNReal

def SFMWins {n q : ℕ} (T : DetQueryTree n q) (f : Finset (Fin n) → ℝ) : Prop :=
  ∀ S, f (evalTree T f) ≤ f S

def RandSolvesSFM {n q : ℕ} (μ : PMF (DetQueryTree n q)) : Prop :=
  ∀ f, f ∅ = 0 → IsSubmodular f →
    (2 : ℝ≥0∞) / 3 ≤ μ.toOuterMeasure {T | SFMWins T f}

def RandSolvesBoundedSFM {n q : ℕ} (μ : PMF (DetQueryTree n q)) : Prop :=
  ∀ f, f ∅ = 0 → IsSubmodular f → (∀ S, -(1/2 : ℝ) ≤ f S ∧ f S ≤ (1/2 : ℝ)) →
    (2 : ℝ≥0∞) / 3 ≤ μ.toOuterMeasure {T | SFMWins T f}

def RandSolvesLO {m q : ℕ} (μ : PMF (LOTree m q)) : Prop :=
  ∀ (z : Bits m) (order : PairOrder m),
    (2 : ℝ≥0∞) / 3 ≤ μ.toOuterMeasure {T | evalTree T (fun x => leading z x order.1) = z}

theorem transfer_bounded_success {m n q : ℕ} (code : PairCode m n) (μ : PMF (DetQueryTree n q))
    (hμ : RandSolvesBoundedSFM μ) : RandSolvesLO (μ.map (simulate code)) := by
  intro z order
  rw [PMF.toOuterMeasure_map_apply]
  obtain ⟨hn,hs⟩ := hard_normalized_submodular code z order.1
  apply (hμ _ hn hs (hard_range code z order.1)).trans
  apply MeasureTheory.OuterMeasure.mono
  intro T hT
  change evalTree (simulate code T) (fun x => leading z x order.1) = z
  rw [simulate_eval]
  exact complete_of_matching _ _ _ (hard_minimizer_matches _ _ _ _ (hT (target code z)))

theorem transfer_success {m n q : ℕ} (code : PairCode m n) (μ : PMF (DetQueryTree n q))
    (hμ : RandSolvesSFM μ) : RandSolvesLO (μ.map (simulate code)) :=
  transfer_bounded_success code μ (fun f h0 hs _ => hμ f h0 hs)

/-- Bounded-error string-recovery corollary of the hidden-permutation lower bound.
See THEORY.md for the reduction from recovery of the full secret and, if the
source is stated for zero error and expected queries, the verification step. -/
def LOBudgetLower (m : ℕ) (L : ℝ) : Prop :=
  ∀ r (μ : PMF (LOTree m r)), RandSolvesLO μ → L ≤ (r : ℝ)

/-- Exact finite-size transfer, including odd ground-set sizes. -/
theorem sfm_lower_bound_transfer {n q : ℕ} (L : ℝ) (hLO : LOBudgetLower (n/2) L)
    (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesSFM μ) :
    L ≤ 3 * (q : ℝ) := by
  have h := hLO (3*q) _ (transfer_success (pairEmbedding n) μ hμ)
  exact_mod_cast h

def loglog (m : ℕ) : ℝ := Real.logb 2 (Real.logb 2 (m : ℝ))

def hiddenBound (c : ℝ) (m : ℕ) : ℝ :=
  (2*c/3) * m * loglog m - (2/3) * m - 1

theorem randomized_bounded_sfm_lower_bound (c : ℝ) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    {n q : ℕ} (hn : m₀ ≤ n/2) (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesBoundedSFM μ) :
    hiddenBound c (n/2) ≤ 3 * (q : ℝ) := by
  have h := hLO (n/2) hn (3*q) _ (transfer_bounded_success (pairEmbedding n) μ hμ)
  exact_mod_cast h

/-- Equation (1). `hLO` is the consequence (2) of Afshani et al. (2013)
explained in Section 2 of THEORY.md. All other inputs and conclusions are in
the exact, unrestricted, randomized subset-value query model. -/
theorem randomized_sfm_lower_bound (c : ℝ) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    {n q : ℕ} (hn : m₀ ≤ n/2) (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesSFM μ) :
    hiddenBound c (n/2) ≤ 3 * (q : ℝ) :=
  sfm_lower_bound_transfer _ (hLO _ hn) μ hμ

open Filter

/-- In particular, the worst-case randomized query bound divided by `n`
diverges. The asymptotic model permits a different randomized tree at each size. -/
theorem randomized_sfm_superlinear (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    (q : ℕ → ℕ) (μ : ∀ n, PMF (DetQueryTree n (q n)))
    (hμ : ∀ n ≥ 2, RandSolvesSFM (μ n)) :
    Tendsto (fun n : ℕ => (q n : ℝ) / (n : ℝ)) atTop atTop := by
  have hlog : Tendsto loglog atTop atTop :=
    (Real.tendsto_logb_atTop (by norm_num : (1 : ℝ) < 2)).comp
      ((Real.tendsto_logb_atTop (by norm_num : (1 : ℝ) < 2)).comp
        (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_atTop_atTop.mpr
  intro B
  let C := max B 0
  have hBC : B ≤ C := le_max_left _ _
  have hC : 0 ≤ C := le_max_right _ _
  have hp : 0 < 2*c/3 := by linarith
  obtain ⟨k,hk⟩ := tendsto_atTop_atTop.mp hlog ((9*C+2)/(2*c/3))
  refine ⟨2 * max 1 (max m₀ k), ?_⟩
  intro n hn
  let m := n/2
  have hm1 : 1 ≤ m := by dsimp [m]; omega
  have hm0 : m₀ ≤ m := by dsimp [m]; omega
  have hkm : k ≤ m := by dsimp [m]; omega
  have hn2 : 2 ≤ n := by omega
  have hmn : n ≤ 3*m := by dsimp [m] at *; omega
  have hnR : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hmR : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm1
  have hmnR : (n : ℝ) ≤ 3 * (m : ℝ) := by exact_mod_cast hmn
  have hA : 9*C+2 ≤ (2*c/3) * loglog m := by
    have hh := (div_le_iff₀ hp).mp (hk m hkm)
    simpa only [mul_comm (loglog m) (2*c/3)] using hh
  have hmR0 : (0 : ℝ) ≤ m := by positivity
  have hAm := mul_le_mul_of_nonneg_right hA hmR0
  have hlow := randomized_sfm_lower_bound c m₀ hLO hm0 (μ n) (hμ n hn2)
  change hiddenBound c m ≤ 3 * (q n : ℝ) at hlow
  unfold hiddenBound at hlow
  have hBCn := mul_le_mul_of_nonneg_right hBC hnR.le
  have hCmn := mul_le_mul_of_nonneg_left hmnR hC
  exact (le_div_iff₀ hnR).mpr (by linarith only [hAm, hlow, hmR, hBCn, hCmn])

private theorem loglog_half {n : ℕ} (hn : 16 ≤ n) : loglog n / 2 ≤ loglog (n / 2) := by
  let m := n/2
  have hr : n ≤ 3*m := by dsimp [m]; omega
  have hm : 3 ≤ m := by dsimp [m]; omega
  have hnR : (16 : ℝ) ≤ n := by exact_mod_cast hn
  have hmR : (3 : ℝ) ≤ m := by exact_mod_cast hm
  have hrR : (n : ℝ) ≤ 3*(m : ℝ) := by exact_mod_cast hr
  have hm2 : (n : ℝ) ≤ (m : ℝ)^2 := by nlinarith
  have hb : (1 : ℝ) < 2 := by norm_num
  have ht : Real.logb 2 (n : ℝ) ≤ 2 * Real.logb 2 (m : ℝ) := by
    have h := Real.logb_le_logb_of_le hb (show (0 : ℝ) < n by linarith) hm2
    simpa only [Real.logb_pow, Nat.cast_ofNat] using h
  have hlogp : 0 < Real.logb 2 (n : ℝ) := Real.logb_pos hb (by linarith)
  have hlogm : 0 < Real.logb 2 (m : ℝ) := Real.logb_pos hb (by linarith)
  have h₁ := Real.logb_le_logb_of_le hb hlogp ht
  have hself : Real.logb 2 2 = 1 := Real.logb_self_eq_one hb
  rw [Real.logb_mul (by norm_num : (2 : ℝ) ≠ 0) hlogm.ne', hself] at h₁
  have h16 : Real.logb 2 (16 : ℝ) = 4 := by
    have hx := Real.logb_pow 2 2 4
    norm_num [hself] at hx
    exact hx
  have h4 : (4 : ℝ) ≤ Real.logb 2 (n : ℝ) := by
    simpa only [h16] using Real.logb_le_logb_of_le hb (by norm_num : (0 : ℝ) < 16) hnR
  have hlog4 : Real.logb 2 (4 : ℝ) = 2 := by
    have hx := Real.logb_pow 2 2 2
    norm_num [hself] at hx
    exact hx
  have h₂ : (2 : ℝ) ≤ Real.logb 2 (Real.logb 2 (n : ℝ)) := by
    simpa only [hlog4] using Real.logb_le_logb_of_le hb (by norm_num : (0 : ℝ) < 4) h4
  unfold loglog
  linarith

/-- The explicit asymptotic rate in THEORY.md, for the bounded real class. -/
theorem randomized_sfm_loglog (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m)) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ (q : ℕ) (μ : PMF (DetQueryTree n q)),
      RandSolvesBoundedSFM μ → (c/54) * (n : ℝ) * loglog n ≤ (q : ℝ) := by
  have hlog : Tendsto loglog atTop atTop :=
    (Real.tendsto_logb_atTop (by norm_num : (1 : ℝ) < 2)).comp
      ((Real.tendsto_logb_atTop (by norm_num : (1 : ℝ) < 2)).comp
        (tendsto_natCast_atTop_atTop (R := ℝ)))
  obtain ⟨k,hk⟩ := tendsto_atTop_atTop.mp hlog (5/c)
  refine ⟨max 16 (2 * max m₀ k), ?_⟩
  intro n hn q μ hμ
  let m := n/2
  have hn16 : 16 ≤ n := (le_max_left _ _).trans hn
  have hm0 : m₀ ≤ m := by dsimp [m]; omega
  have hkm : k ≤ m := by dsimp [m]; omega
  have hm : 1 ≤ m := by dsimp [m]; omega
  have hmr : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hmpos : (0 : ℝ) ≤ m := by positivity
  have hM : n ≤ 3*m := by dsimp [m] at *; omega
  have hMr : (n : ℝ) ≤ 3 * (m : ℝ) := by exact_mod_cast hM
  have h₁ : 5 ≤ loglog m * c := (div_le_iff₀ hc).mp (hk m hkm)
  have hpos : 0 ≤ loglog m := le_trans (by positivity) (hk m hkm)
  have hPay := mul_le_mul_of_nonneg_right h₁ hmpos
  have hQ := randomized_bounded_sfm_lower_bound c m₀ hLO hm0 μ hμ
  change hiddenBound c m ≤ 3*(q : ℝ) at hQ
  have hQ' : (c/9)*(m : ℝ)*loglog m ≤ (q : ℝ) := by
    unfold hiddenBound at hQ
    linarith only [hPay,hQ,hmr]
  calc
    (c/54)*(n : ℝ)*loglog n
        = (c/27)*(n : ℝ)*(loglog n/2) := by ring
    _ ≤ (c/27)*(n : ℝ)*loglog m :=
      mul_le_mul_of_nonneg_left (loglog_half hn16) (by positivity)
    _ ≤ (c/27)*(3*(m : ℝ))*loglog m :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hMr (by positivity)) hpos
    _ = (c/9)*(m : ℝ)*loglog m := by ring
    _ ≤ (q : ℝ) := hQ'

end

end SFM
