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
  sorry

theorem tail_union {n : ℕ} (a b : Fin n) (X Y : Subsets n) :
    tail a b (X ∪ Y) = tail a b X ∪ tail a b Y := by
  sorry

theorem tail_inter {n : ℕ} (a b : Fin n) (X Y : Subsets n) :
    tail a b (X ∩ Y) = tail a b X ∩ tail a b Y := by
  sorry

theorem card_fin_bound {n : ℕ} (S : Subsets n) : (S.card : ℝ) ≤ n := by
  sorry

/-- Any `[0,D]`-valued function changes by at most one `D` per added item. -/
theorem bounded_increment {n : ℕ} {D : ℝ} {g : Subsets n → ℝ}
    (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) {X Y : Subsets n} (hXY : X ⊆ Y) :
    g Y - g X ≤ D * Y.card - D * X.card ∧
    g X - g Y ≤ D * Y.card - D * X.card := by
  sorry

/-- The four-case gate preserves submodularity. -/
theorem gate_submodular {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hg : IsSubmodular g) (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) :
    IsSubmodular (gate a b D g) := by
  sorry

theorem gate_bounds {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hr : ∀ S, 0 ≤ g S ∧ g S ≤ D) (S : Subsets n) :
    0 ≤ gate a b D g S ∧ gate a b D g S ≤ radix n * D := by
  sorry

theorem gate_zero {n : ℕ} (a b : Fin n) {D : ℝ} {g : Subsets n → ℝ}
    (hD : 0 < D) (S : Subsets n) :
    gate a b D g S = 0 ↔ a ∈ S ∧ b ∉ S ∧ g (tail a b S) = 0 := by
  sorry

theorem gate_integer {n : ℕ} (a b : Fin n) (d : ℤ) {g : Subsets n → ℝ}
    (hg : ∀ S, ∃ j : ℤ, g S = (j : ℝ)) (S : Subsets n) :
    ∃ j : ℤ, gate a b (d : ℝ) g S = (j : ℝ) := by
  sorry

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
  sorry

theorem raw_bounds {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    ∀ S, 0 ≤ rawValue P z I S ∧ rawValue P z I S ≤ radix n ^ I.length := by
  sorry

theorem raw_submodular {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    IsSubmodular (rawValue P z I) := by
  sorry

theorem raw_integer {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    ∀ S, ∃ j : ℤ, rawValue P z I S = (j : ℝ) := by
  sorry

theorem raw_empty {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m)) :
    rawValue P z I ∅ = baseline n I.length := by
  sorry

theorem normalized_integer_submodular {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (π : Equiv.Perm (Fin m)) :
    hardValue P z π ∅ = 0 ∧ IsSubmodular (hardValue P z π) ∧
      HasIntegerRange (radix n ^ m) (hardValue P z π) := by
  sorry

theorem pair_tail_mem {m n : ℕ} (P : Pairing m n) {i j : Fin m} (hji : j ≠ i)
    (t u v : Bool) (S : Subsets n) :
    P.elt j t ∈ tail (P.elt i u) (P.elt i v) S ↔ P.elt j t ∈ S := by
  sorry

theorem raw_zero {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m))
    (hI : I.Nodup) (S : Subsets n) :
    rawValue P z I S = 0 ↔ ∀ i ∈ I, Matches P z S i := by
  sorry

def encode {m n : ℕ} (P : Pairing m n) (z : Bits m) : Subsets n :=
  Finset.univ.image (fun i => P.elt i (z i))

def readBits {m n : ℕ} (P : Pairing m n) (S : Subsets n) : Bits m :=
  fun i => decide (P.elt i true ∈ S)

theorem encode_matches {m n : ℕ} (P : Pairing m n) (z : Bits m) (i : Fin m) :
    Matches P z (encode P z) i := by
  sorry

theorem minimum_recovers {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (π : Equiv.Perm (Fin m)) (S : Subsets n) (h : IsMinimum (hardValue P z π) S) :
    readBits P S = z := by
  sorry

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
  sorry

theorem prefix_congr {m : ℕ} (z x y : Bits m) (I : List (Fin m))
    (hxy : ∀ i ∈ I, x i = y i) : prefixScore z x I = prefixScore z y I := by
  sorry

theorem prefix_tail {m n : ℕ} (P : Pairing m n) (z : Bits m)
    (i : Fin m) (I : List (Fin m)) (hi : i ∉ I) (S : Subsets n)
    (a b empty full : Bool) :
    prefixScore z (complete P (tail (P.elt i a) (P.elt i b) S) empty full) I =
      prefixScore z (complete P S empty full) I := by
  sorry

theorem tail_card_empty {n : ℕ} {a b : Fin n} {S : Subsets n} (ha : a ∉ S) (hb : b ∉ S) :
    ((tail a b S).card : ℝ) = S.card := by
  sorry

theorem tail_card_one {n : ℕ} {a b : Fin n} {S : Subsets n} (ha : a ∈ S) (hb : b ∉ S) :
    ((tail a b S).card : ℝ) + 1 = S.card := by
  sorry

theorem tail_card_two {n : ℕ} {a b : Fin n} {S : Subsets n} (hab : a ≠ b)
    (ha : a ∈ S) (hb : b ∈ S) :
    ((tail a b S).card : ℝ) = (S.card : ℝ) - 2 := by
  sorry

/-- Exact simulation of the raw oracle, including non-singleton queries. -/
theorem decode_exact_list {m n : ℕ} (P : Pairing m n) (z : Bits m) (I : List (Fin m))
    (hI : I.Nodup) (S : Subsets n) :
    decodeValue n I.length S.card
      (prefixScore z (complete P S false false) I)
      (prefixScore z (complete P S true true) I)
      (prefixScore z (complete P S false true) I) = rawValue P z I S := by
  sorry

theorem decode_exact {m n : ℕ} (P : Pairing m n) (z : Bits m) (π : Equiv.Perm (Fin m))
    (S : Subsets n) :
    decodeValue n m S.card
      (leadingOnes z π (complete P S false false))
      (leadingOnes z π (complete P S true true))
      (leadingOnes z π (complete P S false true)) - baseline n m = hardValue P z π S := by
  sorry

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
  sorry

open scoped ENNReal

def RandExactSFM {n q : ℕ} (ρ : PMF (DetQueryTree n q)) (R : ℝ) : Prop :=
  ∀ f, f ∅ = 0 → IsSubmodular f → HasIntegerRange R f →
    (2 / 3 : ℝ≥0∞) ≤ ρ.toOuterMeasure {T | IsMinimum f (evalTree T f)}

def RandRecoverBits {m q : ℕ} (ρ : PMF (LOQueryTree m q)) : Prop :=
  ∀ z π, (2 / 3 : ℝ≥0∞) ≤ ρ.toOuterMeasure {T | evalTree T (leadingOnes z π) = z}

theorem randomized_simulation {m n q : ℕ} (P : Pairing m n) (ρ : PMF (DetQueryTree n q))
    (hρ : RandExactSFM ρ (radix n ^ m)) :
    RandRecoverBits (ρ.map (simulateTree P)) := by
  sorry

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
  sorry

open Filter

/-- The bound is `Ω(n log log n)` with coefficient `c/54` for sufficiently large `n`. -/
theorem randomized_query_lower_bound_asymptotic (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, PublishedLOBound m (c * (m : ℝ) * Real.log (Real.log (m : ℝ)))) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ (q : ℕ) (ρ : PMF (DetQueryTree n q)),
      RandExactSFM ρ (radix n ^ (n / 2)) →
      c / 54 * (n : ℝ) * Real.log (Real.log (n : ℝ)) ≤ (q : ℝ) := by
  sorry

end SFM
