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
  sorry

theorem gate_submodular {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (hs : IsSubmodular g) (h : ∀ S, 0 ≤ g S ∧ g S ≤ 1) :
    IsSubmodular (gate p d g) := by
  sorry

theorem gate_range {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (h : ∀ S, 0 ≤ g S ∧ g S ≤ 1) (S : Finset (Fin n)) :
    0 ≤ gate p d g S ∧ gate p d g S ≤ 1 := by
  sorry

theorem gate_zero_iff {n : ℕ} (p d : Fin n) (g : Finset (Fin n) → ℝ)
    (S : Finset (Fin n)) :
    gate p d g S = 0 ↔ p ∈ S ∧ d ∉ S ∧ g (tail p d S) = 0 := by
  sorry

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
  sorry

theorem raw_zero_iff {m n : ℕ} (code : PairCode m n) (z : Bits m) (l : List (Fin m))
    (hl : l.Nodup) (S : Finset (Fin n)) :
    raw code z l S = 0 ↔ ∀ i ∈ l, code (i, z i) ∈ S ∧ code (i, !(z i)) ∉ S := by
  sorry

def target {m n : ℕ} (code : PairCode m n) (z : Bits m) : Finset (Fin n) :=
  Finset.univ.image (fun i => code (i,z i))

theorem hard_normalized_submodular {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (l : List (Fin m)) : hard code z l ∅ = 0 ∧ IsSubmodular (hard code z l) := by
  sorry

theorem hard_range {m n : ℕ} (code : PairCode m n) (z : Bits m) (l : List (Fin m))
    (S : Finset (Fin n)) :
    -(1/2 : ℝ) ≤ hard code z l S ∧ hard code z l S ≤ (1/2 : ℝ) := by
  sorry

theorem hard_minimizer_matches {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (order : PairOrder m) (S : Finset (Fin n)) (hS : hard code z order.1 S ≤
      hard code z order.1 (target code z)) :
    ∀ i, code (i,z i) ∈ S ∧ code (i,!(z i)) ∉ S := by
  sorry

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

theorem decoder_correct {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (l : List (Fin m)) (hl : l.Nodup) (S : Finset (Fin n)) :
    decode n l.length S.card
      (leading z (complete code S .base) l)
      (leading z (complete code S .empty) l)
      (leading z (complete code S .full) l) =
    raw code z l S := by
  sorry

theorem complete_of_matching {m n : ℕ} (code : PairCode m n) (z : Bits m)
    (S : Finset (Fin n))
    (h : ∀ i, code (i,z i) ∈ S ∧ code (i,!(z i)) ∉ S) :
    complete code S .base = z := by
  sorry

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

theorem simulate_eval {m n q : ℕ} (code : PairCode m n) (z : Bits m)
    (order : PairOrder m) (T : DetQueryTree n q) :
    evalTree (simulate code T) (fun x => leading z x order.1) =
      complete code (evalTree T (hard code z order.1)) .base := by
  sorry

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
  sorry

theorem transfer_success {m n q : ℕ} (code : PairCode m n) (μ : PMF (DetQueryTree n q))
    (hμ : RandSolvesSFM μ) : RandSolvesLO (μ.map (simulate code)) := by
  sorry

/-- Bounded-error string-recovery corollary of the hidden-permutation lower bound.
See THEORY.md for the reduction from recovery of the full secret and, if the
source is stated for zero error and expected queries, the verification step. -/
def LOBudgetLower (m : ℕ) (L : ℝ) : Prop :=
  ∀ r (μ : PMF (LOTree m r)), RandSolvesLO μ → L ≤ (r : ℝ)

/-- Exact finite-size transfer, including odd ground-set sizes. -/
theorem sfm_lower_bound_transfer {n q : ℕ} (L : ℝ) (hLO : LOBudgetLower (n/2) L)
    (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesSFM μ) :
    L ≤ 3 * (q : ℝ) := by
  sorry

def loglog (m : ℕ) : ℝ := Real.logb 2 (Real.logb 2 (m : ℝ))

def hiddenBound (c : ℝ) (m : ℕ) : ℝ :=
  (2*c/3) * m * loglog m - (2/3) * m - 1

theorem randomized_bounded_sfm_lower_bound (c : ℝ) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    {n q : ℕ} (hn : m₀ ≤ n/2) (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesBoundedSFM μ) :
    hiddenBound c (n/2) ≤ 3 * (q : ℝ) := by
  sorry

/-- Equation (1). `hLO` is the consequence (2) of Afshani et al. (2013)
explained in Section 2 of THEORY.md. All other inputs and conclusions are in
the exact, unrestricted, randomized subset-value query model. -/
theorem randomized_sfm_lower_bound (c : ℝ) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    {n q : ℕ} (hn : m₀ ≤ n/2) (μ : PMF (DetQueryTree n q)) (hμ : RandSolvesSFM μ) :
    hiddenBound c (n/2) ≤ 3 * (q : ℝ) := by
  sorry

open Filter

/-- In particular, the worst-case randomized query bound divided by `n`
diverges. The asymptotic model permits a different randomized tree at each size. -/
theorem randomized_sfm_superlinear (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m))
    (q : ℕ → ℕ) (μ : ∀ n, PMF (DetQueryTree n (q n)))
    (hμ : ∀ n ≥ 2, RandSolvesSFM (μ n)) :
    Tendsto (fun n : ℕ => (q n : ℝ) / (n : ℝ)) atTop atTop := by
  sorry

/-- The explicit asymptotic rate in THEORY.md, for the bounded real class. -/
theorem randomized_sfm_loglog (c : ℝ) (hc : 0 < c) (m₀ : ℕ)
    (hLO : ∀ m ≥ m₀, LOBudgetLower m (hiddenBound c m)) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ (q : ℕ) (μ : PMF (DetQueryTree n q)),
      RandSolvesBoundedSFM μ → (c/54) * (n : ℝ) * loglog n ≤ (q : ℝ) := by
  sorry

end

end SFM
