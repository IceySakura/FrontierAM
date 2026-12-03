import Mathlib

namespace SFM

open Finset

abbrev SetN (n : ℕ) := Finset (Fin n)

def IsSubmodular {n : ℕ} (f : SetN n → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

def InBasePolyhedron {n : ℕ} (f : SetN n → ℝ) (y : Fin n → ℝ) : Prop :=
  (∀ S, ∑ i ∈ S, y i ≤ f S) ∧ (∑ i, y i = f univ)

/-- An adaptive value-query tree with an arbitrary result type. -/
inductive DetQueryTree (n : ℕ) (α : Type)
  | output (answer : α)
  | query (S : SetN n) (next : ℝ → DetQueryTree n α)

def DetQueryTree.bind {n : ℕ} {α β : Type}
    (t : DetQueryTree n α) (g : α → DetQueryTree n β) : DetQueryTree n β :=
  match t with
  | .output z => g z
  | .query S k => .query S (fun x => (k x).bind g)

/-- Result and actual number of oracle calls along this input's path. -/
def evalTree {n : ℕ} {α : Type}
    (t : DetQueryTree n α) (f : SetN n → ℝ) : α × ℕ :=
  match t with
  | .output z => (z, 0)
  | .query S next => let (z, q) := evalTree (next (f S)) f; (z, q + 1)

def unarySum {n : ℕ} (a : Fin n → ℝ) (S : SetN n) : ℝ :=
  ∑ i ∈ S, a i

def cutSum {n : ℕ} (w : Fin n → Fin n → ℝ) (A B : SetN n) : ℝ :=
  ∑ i ∈ A, ∑ j ∈ B, w i j

/-- `a` here is the singleton-value vector, i.e. modular term plus degrees. -/
def pairEnergy {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ) (S : SetN n) : ℝ :=
  unarySum a S - cutSum w S S

/-- The external field for block `B` in context `R`, with its internal degrees removed. -/
def localField {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ)
    (B R : SetN n) (i : Fin n) : ℝ :=
  a i - 2 * (∑ j ∈ R, w i j) - ∑ j ∈ B, w i j

/-- A context-independent sufficient condition for the block rounding bound. -/
def BlockStable {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ) (B : SetN n)
    (lam : ℝ) : Prop :=
  (∀ i ∈ B, ∀ j ∈ B, i ≠ j → lam ≤ w i j) ∧
  (∀ R : SetN n, Disjoint R B → ∀ i ∈ B, ∀ j ∈ B,
    localField a w B R i - localField a w B R j ≤ lam * B.card)

theorem cutSum_comm {n : ℕ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (A B : SetN n) :
    cutSum w A B = cutSum w B A := by
  sorry
theorem cutSum_union_right {n : ℕ} (w : Fin n → Fin n → ℝ) (A B C : SetN n)
    (h : Disjoint B C) :
    cutSum w A (B ∪ C) = cutSum w A B + cutSum w A C := by
  sorry
theorem cutSum_union_left {n : ℕ} (w : Fin n → Fin n → ℝ) (A B C : SetN n)
    (h : Disjoint A B) :
    cutSum w (A ∪ B) C = cutSum w A C + cutSum w B C := by
  sorry
theorem energy_disjoint {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (A B : SetN n) (h : Disjoint A B) :
    pairEnergy a w (A ∪ B) = pairEnergy a w A + pairEnergy a w B - 2 * cutSum w A B := by
  sorry
theorem pairEnergy_submodular {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ)
    (hs : ∀ i j, w i j = w j i) (hw : ∀ i j, 0 ≤ w i j) :
    IsSubmodular (pairEnergy a w) := by
  sorry
theorem pair_recovery {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (i j : Fin n) (hij : i ≠ j) :
    (pairEnergy a w {i} + pairEnergy a w {j} - pairEnergy a w {i, j}) / 2 = w i j := by
  sorry
theorem energy_block {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (R A B : SetN n)
    (hd : Disjoint R B) (ha : A ⊆ B) :
    pairEnergy a w (R ∪ A) = pairEnergy a w R + unarySum (localField a w B R) A
      + cutSum w A (B \ A) := by
  sorry
theorem field_sum_gap {n : ℕ} (h : Fin n → ℝ) (A C : SetN n) (d : ℝ)
    (hp : ∀ i ∈ A, ∀ j ∈ C, -d ≤ h i - h j) :
    -d * (A.card : ℝ) * C.card ≤
      (C.card : ℝ) * unarySum h A - (A.card : ℝ) * unarySum h C := by
  sorry
theorem cut_bound {n : ℕ} (w : Fin n → Fin n → ℝ) (A C : SetN n) (lam : ℝ)
    (hp : ∀ i ∈ A, ∀ j ∈ C, lam ≤ w i j) :
    lam * (A.card : ℝ) * C.card ≤ cutSum w A C := by
  sorry

/-- Pushing a block to one endpoint cannot increase the energy. -/
theorem one_block_rounding {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) {B : SetN n} {lam : ℝ}
    (hb : BlockStable a w B lam) (S : SetN n) :
    pairEnergy a w (S \ B) ≤ pairEnergy a w S ∨
      pairEnergy a w (S ∪ B) ≤ pairEnergy a w S := by
  sorry

abbrev Blocks (n : ℕ) := Finset (SetN n)

def unionBlocks {n : ℕ} (P : Blocks n) : SetN n :=
  P.biUnion id

def IsBlockPartition {n : ℕ} (P : Blocks n) (U : SetN n) : Prop :=
  unionBlocks P = U ∧ (∀ B ∈ P, B.Nonempty) ∧
    ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C

def Respects {n : ℕ} (S B : SetN n) : Prop :=
  B ⊆ S ∨ Disjoint S B

theorem round_by_endpoints {n : ℕ} (f : SetN n → ℝ) (P : Blocks n)
    (hp : ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C)
    (hb : ∀ B ∈ P, ∀ S, f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S) (S : SetN n) :
    ∃ T, f T ≤ f S ∧ ∀ B ∈ P, Respects T B := by
  sorry
theorem round_partition {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (P : Blocks n)
    (hp : ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C)
    (hb : ∀ B ∈ P, ∃ lam, BlockStable a w B lam) (S : SetN n) :
    ∃ T, pairEnergy a w T ≤ pairEnergy a w S ∧ ∀ B ∈ P, Respects T B := by
  sorry
theorem rounded_union {n : ℕ} (P : Blocks n) (T : SetN n)
    (hcover : unionBlocks P = univ) (hr : ∀ B ∈ P, Respects T B) :
    ∃ Q ∈ P.powerset, unionBlocks Q = T := by
  sorry

def AnchorSeparated {n : ℕ} (w : Fin n → Fin n → ℝ) (B : SetN n) (lam : ℝ) : Prop :=
  0 < lam ∧ 2 ≤ B.card ∧
  (∀ i ∈ B, ∀ j ∈ B, i ≠ j → lam ≤ w i j ∧ w i j ≤ (3 / 2) * lam) ∧
  (∀ i ∈ B, ∀ j ∉ B, w i j ≤ lam / 4)

noncomputable def pairScore {n : ℕ} (f : SetN n → ℝ) (i j : Fin n) : ℝ :=
  (f {i} + f {j} - f {i, j}) / 2

def marginal {n : ℕ} (f : SetN n → ℝ) (S : SetN n) (i : Fin n) : ℝ :=
  f (insert i S) - f S

theorem marginal_antitone {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f)
    {S T : SetN n} (hST : S ⊆ T) {i : Fin n} (hi : i ∉ T) :
    marginal f T i ≤ marginal f S i := by
  sorry
theorem grow_upper {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f) (S A : SetN n)
    (hd : Disjoint S A) :
    f (S ∪ A) - f S ≤ unarySum (marginal f S) A := by
  sorry

def complementWithin {n : ℕ} (U : SetN n) (f : SetN n → ℝ) (S : SetN n) : ℝ :=
  f (U \ S)

theorem complementWithin_submodular {n : ℕ} {f : SetN n → ℝ}
    (hf : IsSubmodular f) (U : SetN n) : IsSubmodular (complementWithin U f) := by
  sorry
theorem remove_lower {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f) (S A : SetN n) :
    unarySum (fun i => f S - f (S.erase i)) A ≤ f S - f (S \ A) := by
  sorry

/-- Each block can be supported by its own hidden residual and internal penalty. -/
def CohesiveBlock {n : ℕ} (f : SetN n → ℝ) (B : SetN n) : Prop :=
  ∃ (r h : SetN n → ℝ) (lam : ℝ),
    IsSubmodular r ∧ (∀ S, f S = r S + h (S ∩ B)) ∧ h ∅ = 0 ∧ h B = 0 ∧
    (∀ A ⊆ B, lam * (A.card : ℝ) * (B \ A).card ≤ h A) ∧
    (∀ T : SetN n, ∀ i ∈ B, ∀ j ∈ B, i ∉ T → j ∉ T →
      r (insert i T) - r (insert j T) ≤ lam * B.card)

theorem cohesive_rounding {n : ℕ} {f : SetN n → ℝ} {B : SetN n}
    (hb : CohesiveBlock f B) (S : SetN n) :
    f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S := by
  sorry

noncomputable def halfMaxBlock {n : ℕ} (U : SetN n) (i : Fin n) (v : Fin n → ℝ) :
    SetN n :=
  let scores := insert 0 ((U.erase i).image v)
  let top := scores.max' (insert_nonempty 0 _)
  insert i ((U.erase i).filter (fun j => top / 2 < v j))

theorem halfmax_recovers {n : ℕ} {w : Fin n → Fin n → ℝ}
    {B U : SetN n} {i : Fin n} {lam : ℝ} (hi : i ∈ B) (hBU : B ⊆ U)
    (h : AnchorSeparated w B lam) {v : Fin n → ℝ}
    (hv : ∀ j ∈ U.erase i, v j = w i j) : halfMaxBlock U i v = B := by
  sorry
theorem eval_bind {n : ℕ} {α β : Type} (t : DetQueryTree n α) (g : α → DetQueryTree n β)
    (f : SetN n → ℝ) :
    evalTree (t.bind g) f =
      ((evalTree (g (evalTree t f).1) f).1,
        (evalTree t f).2 + (evalTree (g (evalTree t f).1) f).2) := by
  sorry

def gather {n : ℕ} {α : Type} [DecidableEq α] (Q : α → SetN n) :
    List α → DetQueryTree n (α → ℝ)
  | [] => .output (fun _ => 0)
  | i :: xs => .query (Q i) (fun v => (gather Q xs).bind
      (fun vf => .output (fun j => if j = i then v else vf j)))

theorem eval_gather {n : ℕ} {α : Type} [DecidableEq α] (Q : α → SetN n)
    (xs : List α) (f : SetN n → ℝ) :
    evalTree (gather Q xs) f = ((fun i => if i ∈ xs then f (Q i) else 0), xs.length) := by
  sorry

noncomputable def learnBlocks {n : ℕ} (single : Fin n → ℝ) :
    ℕ → SetN n → DetQueryTree n (Blocks n)
  | 0, _ => .output ∅
  | k + 1, U => if h : U.Nonempty then
      let i := U.min' h
      (gather (fun j => {i, j}) (U.erase i).toList).bind (fun pairs =>
        let B := halfMaxBlock U i (fun j => (single i + single j - pairs j) / 2)
        (learnBlocks single k (U \ B)).bind (fun rest => .output (insert B rest)))
    else .output ∅

theorem erase_partition {n : ℕ} {P : Blocks n} {U B : SetN n}
    (hp : IsBlockPartition P U) (hb : B ∈ P) :
    IsBlockPartition (P.erase B) (U \ B) := by
  sorry

/-- Recovered partition and path budget from the black-box pair scores. -/
theorem learnBlocks_scores_correct {n : ℕ} (obj : SetN n → ℝ)
    (k : ℕ) {U : SetN n} {P : Blocks n}
    (hp : IsBlockPartition P U) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore obj) B lam) :
    let answer := evalTree (learnBlocks (fun i => obj {i}) k U) obj
    answer.1 = P ∧ answer.2 ≤ P.card * (n - 1) := by
  sorry
theorem graph_separation_of_pairScore {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) {B : SetN n} {lam : ℝ}
    (ht : AnchorSeparated w B lam) : AnchorSeparated (pairScore (pairEnergy a w)) B lam := by
  sorry
theorem learnBlocks_correct {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (k : ℕ) {U : SetN n} {P : Blocks n}
    (hp : IsBlockPartition P U) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated w B lam) :
    let answer := evalTree (learnBlocks (fun i => pairEnergy a w {i}) k U) (pairEnergy a w)
    answer.1 = P ∧ answer.2 ≤ P.card * (n - 1) := by
  sorry

noncomputable def bestScan {n : ℕ} (best : SetN n) (val : ℝ) :
    List (SetN n) → DetQueryTree n (SetN n)
  | [] => .output best
  | S :: ls => .query S (fun v => if v < val then bestScan S v ls else bestScan best val ls)

theorem bestScan_correct {n : ℕ} (f : SetN n → ℝ) (ls : List (SetN n)) (best : SetN n) :
    let out := evalTree (bestScan best (f best) ls) f
    (out.2 = ls.length) ∧ (f out.1 ≤ f best) ∧ ∀ S ∈ ls, f out.1 ≤ f S := by
  sorry

noncomputable def anchorTree (n k : ℕ) : DetQueryTree n (SetN n) :=
  (gather (fun i => {i}) (univ : SetN n).toList).bind (fun singleton =>
    (learnBlocks singleton k univ).bind (fun P =>
       bestScan ∅ 0 (P.powerset.toList.map unionBlocks)))

theorem anchorTree_of_rounding {n : ℕ} (f : SetN n → ℝ) (hf : f ∅ = 0)
    (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore f) B lam)
    (hr : ∀ B ∈ P, ∀ S, f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S) :
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  sorry

/-- End-to-end for arbitrary higher-order cohesive submodular objectives. -/
theorem anchorTree_cohesive_correct {n : ℕ} (f : SetN n → ℝ) (_hfsub : IsSubmodular f)
    (hf : f ∅ = 0) (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore f) B lam)
    (hc : ∀ B ∈ P, CohesiveBlock f B) :
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  sorry

/-- End-to-end for the weighted-cut specialization. -/
theorem anchorTree_correct {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (hB : ∀ B ∈ P, ∃ lam, AnchorSeparated w B lam ∧ BlockStable a w B lam) :
    let f := pairEnergy a w
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  sorry

end SFM
