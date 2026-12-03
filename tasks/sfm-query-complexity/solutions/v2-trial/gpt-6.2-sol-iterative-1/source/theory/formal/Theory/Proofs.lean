import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.Sort
import Mathlib.Data.Nat.Log
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

--! common
namespace SFM

open Finset
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedSimpArgs false

abbrev Sets (n : ℕ) := Finset (Fin n)

/-- Exact submodularity on a finite ground set. -/
def IsSubmodular {n : ℕ} (f : Sets n → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

/-- An adaptive value-oracle program with arbitrary real answers and early stopping. -/
inductive OracleProgram (n : ℕ) (α : Type) : Type
  | result (x : α)
  | query (S : Sets n) (cont : ℝ → OracleProgram n α)

def OracleProgram.run {n : ℕ} {α : Type} (f : Sets n → ℝ) : OracleProgram n α → α × ℕ
  | .result x => (x, 0)
  | .query S cont =>
    let p := (cont (f S)).run f
    (p.1, p.2 + 1)

def OracleProgram.bind {n : ℕ} {α β : Type} (p : OracleProgram n α)
    (k : α → OracleProgram n β) : OracleProgram n β :=
  match p with
  | .result x => k x
  | .query S cont => .query S (fun v => (cont v).bind k)

def OracleProgram.rebase {n : ℕ} {α : Type} (p : OracleProgram n α)
    (transformSet : Sets n → Sets n) (transformValue : Sets n → ℝ → ℝ) :
    OracleProgram n α :=
  match p with
  | .result x => .result x
  | .query S cont => .query (transformSet S)
      (fun y => (cont (transformValue S y)).rebase transformSet transformValue)

def ask {n : ℕ} (S : Sets n) : OracleProgram n ℝ :=
  .query S .result

def Card {n : ℕ} (S : Sets n) : ℝ := S.card

def marginal {n : ℕ} (f : Sets n → ℝ) (A : Sets n) (i : Fin n) : ℝ :=
  f (insert i A) - f A

/-- Elementary interaction bounds on a (possibly restricted) ground set. -/
def PairBounds {n : ℕ} (f : Sets n → ℝ) (R : Sets n) (lo hi : ℝ) : Prop :=
  ∀ A i j, A ⊆ R → i ∈ R → j ∈ R → i ∉ A → j ∉ A → i ≠ j →
    lo ≤ marginal f A i - marginal f (insert j A) i ∧
    marginal f A i - marginal f (insert j A) i ≤ hi

def DriftBounds {n : ℕ} (f : Sets n → ℝ) (R : Sets n) (lo hi : ℝ) : Prop :=
  ∀ A B i, A ⊆ B → B ⊆ R → i ∈ R → i ∉ B →
    lo * Card (B \ A) ≤ marginal f A i - marginal f B i ∧
    marginal f A i - marginal f B i ≤ hi * Card (B \ A)

def penalty {n : ℕ} (f : Sets n → ℝ) (a t : ℝ) (S : Sets n) : ℝ :=
  f S + a * (Card S - t)^2

def ApproxAt {n : ℕ} (f : Sets n → ℝ) (R : Sets n) (d : ℝ) (P : Sets n) : Prop :=
  P ⊆ R ∧ ∀ A ⊆ R, f P ≤ f A + d

noncomputable def Additions {n : ℕ} (f : Sets n → ℝ) (R P : Sets n) (θ : ℝ) : Sets n :=
  open Classical in (R \ P).filter (fun i => f (insert i P) - f P ≤ θ)

noncomputable def Removals {n : ℕ} (f : Sets n → ℝ) (P : Sets n) (θ : ℝ) : Sets n :=
  open Classical in P.filter (fun i => f (P.erase i) - f P ≤ θ)

noncomputable def upperQuery {n : ℕ} (R P : Sets n) (v : ℝ) (θ : ℝ)
    (xs : List (Fin n)) : OracleProgram n (Sets n) :=
  match xs with
  | [] => .result P
  | i :: is => .query (insert i P) (fun ans =>
      (upperQuery R P v θ is).bind (fun X =>
        open Classical in .result (if ans - v ≤ θ then insert i X else X)))

noncomputable def lowerQuery {n : ℕ} (P : Sets n) (v : ℝ) (θ : ℝ)
    (xs : List (Fin n)) : OracleProgram n (Sets n) :=
  match xs with
  | [] => .result P
  | i :: is => .query (P.erase i) (fun ans =>
      (lowerQuery P v θ is).bind (fun X =>
        open Classical in .result (if ans - v ≤ θ then X.erase i else X)))

noncomputable def scanUpper {n : ℕ} (R P : Sets n) (a t θ : ℝ) :
    OracleProgram n (Sets n) :=
  ((ask P).bind (fun v => upperQuery R P v θ (R \ P).toList)).rebase
    id (fun S x => x + a * (Card S-t)^2)

noncomputable def scanLower {n : ℕ} (P : Sets n) (a t θ : ℝ) :
    OracleProgram n (Sets n) :=
  ((ask P).bind (fun v => lowerQuery P v θ P.toList)).rebase
    id (fun S x => x + a * (Card S-t)^2)

abbrev Witness (n : ℕ) := Sets n × ℝ

noncomputable def better {n : ℕ} (a b : Witness n) : Witness n :=
  open Classical in if a.2 ≤ b.2 then a else b

/-- Query `A+i` at each step, returning chain increments and the cheapest prefix. -/
noncomputable def chainQueries {n : ℕ} (A : Sets n) (v : ℝ) :
    List (Fin n) → OracleProgram n ((Fin n → ℝ) × Witness n)
  | [] => .result (fun _ => 0, (A,v))
  | i :: xs => .query (insert i A) (fun y =>
      (chainQueries (insert i A) y xs).bind (fun b =>
        .result (Function.update b.1 i (y-v), better (A,v) b.2)))

noncomputable def chainData {n : ℕ} (f : Sets n → ℝ) (A : Sets n) :
    List (Fin n) → (Fin n → ℝ) × Witness n
  | [] => (fun _ => 0, (A,f A))
  | i :: xs =>
    let b := chainData f (insert i A) xs
    (Function.update b.1 i (marginal f A i), better (A,f A) b.2)

noncomputable def scoreOrder {n : ℕ} (R : Sets n) (x : Fin n → ℝ) : List (Fin n) :=
  open Classical in R.toList.mergeSort (fun i j => decide (x j ≤ x i))

noncomputable def queryVector {n : ℕ} (mk : Fin n → Sets n) :
    List (Fin n) → OracleProgram n (Fin n → ℝ)
  | [] => .result (fun _ => 0)
  | i :: xs => .query (mk i) (fun v =>
      (queryVector mk xs).bind (fun g => .result (Function.update g i v)))

def clip (v : ℝ) : ℝ := min 1 (max 0 v)

noncomputable def project {n : ℕ} (up low v : Fin n → ℝ) (i : Fin n) : ℝ :=
  open Classical in if up i ≤ 0 then 1 else if 0 ≤ low i then 0 else clip (v i)

noncomputable def truncGradient {n : ℕ} (up low g : Fin n → ℝ) (i : Fin n) : ℝ :=
  open Classical in if up i ≤ 0 ∨ 0 ≤ low i then 0 else g i

noncomputable def indicator {n : ℕ} (S : Sets n) (i : Fin n) : ℝ :=
  if i ∈ S then 1 else 0

def distSq {n : ℕ} (R : Sets n) (x z : Fin n → ℝ) : ℝ :=
  ∑ i ∈ R, (x i - z i)^2

def InFace {n : ℕ} (R : Sets n) (up low x : Fin n → ℝ) : Prop :=
  ∀ i ∈ R, 0 ≤ x i ∧ x i ≤ 1 ∧ (up i ≤ 0 → x i = 1) ∧
    (0 < up i → 0 ≤ low i → x i = 0)

def EndpointMargins {n : ℕ} (f : Sets n → ℝ) (R : Sets n) (up low : Fin n → ℝ) : Prop :=
  ∀ i ∈ R, up i = marginal f ∅ i ∧ low i = marginal f (R.erase i) i

noncomputable def projStep {n : ℕ} (up low x g : Fin n → ℝ) (η : ℝ) : Fin n → ℝ :=
  project up low (fun i => x i - η * g i)

noncomputable def projectedQueries {n : ℕ} (R : Sets n) (h0 : ℝ) (up low : Fin n → ℝ)
    (η : ℝ) : ℕ → (Fin n → ℝ) → OracleProgram n ((Fin n → ℝ) × Witness n)
  | 0, x => .result (x, (∅, h0))
  | j+1, x =>
    (chainQueries ∅ h0 (scoreOrder R x)).bind (fun c =>
      (projectedQueries R h0 up low η j (projStep up low x c.1 η)).bind
        (fun y => .result (y.1, better c.2 y.2)))

noncomputable def approximate {n : ℕ} (R : Sets n) (η : ℝ) (T : ℕ) :
    OracleProgram n (Witness n) :=
  (ask ∅).bind (fun h0 =>
    (ask R).bind (fun hm =>
      (queryVector (fun i => {i}) R.toList).bind (fun single =>
        (queryVector (fun i => R.erase i) R.toList).bind (fun comp =>
          let up := fun i => single i - h0
          let low := fun i => hm - comp i
          let init := project up low (fun i => -low i / (up i - low i))
          (projectedQueries R h0 up low η T init).bind (fun y => .result y.2)))))

noncomputable def scanBest {n : ℕ} (w : Witness n) :
    List (Sets n) → OracleProgram n (Witness n)
  | [] => .result w
  | X :: xs => .query X (fun v => scanBest (better w (X,v)) xs)

noncomputable def solveLeaf {n : ℕ} (R : Sets n) : OracleProgram n (Witness n) :=
  (ask ∅).bind (fun v => scanBest (∅,v) (R.powerset.erase ∅).toList)

def iterationCount (K J : ℕ) : ℕ := K^2*J^4

noncomputable def radius {n : ℕ} (R : Sets n) (J : ℕ) : ℝ := Card R/J

noncomputable def centeredApprox {n : ℕ} (R : Sets n) (a : ℝ) (K J : ℕ) (t : ℝ) :
    OracleProgram n (Sets n) :=
  let H := a*K
  let r := radius R J
  let η := a*r^2 / (H^2*(Card R)^3)
  ((approximate R η (iterationCount K J)).rebase id (fun X v => v + a*(Card X-t)^2)).bind
    (fun w => .result w.1)

def approxCost (m K J : ℕ) : ℕ := 2+2*m+iterationCount K J*m

structure Pivot (n : ℕ) where
  center : ℝ
  subset : Sets n

noncomputable def searchBracket {n : ℕ} (R : Sets n) (a : ℝ) (K J : ℕ) :
    ℕ → Pivot n → Pivot n → OracleProgram n (Pivot n × Pivot n)
  | 0, l, u => .result (l,u)
  | b+1, l, u =>
    let t := (l.center+u.center)/2
    (centeredApprox R a K J t).bind fun P =>
      let p : Pivot n := ⟨t,P⟩
      if 3*P.card < R.card then searchBracket R a K J b p u
      else if 2*R.card < 3*P.card then searchBracket R a K J b l p
      else .result (p,p)

structure Branch (n : ℕ) where
  fixed : Sets n
  free : Sets n

inductive BranchPlan (n : ℕ) where
  | one (c : Branch n)
  | two (c d : Branch n)

def BranchPlan.list {n : ℕ} : BranchPlan n → List (Branch n)
  | .one c => [c]
  | .two c d => [c,d]

noncomputable def queryUpperBranch {n : ℕ} (R : Sets n) (a θ : ℝ) (p : Pivot n) :
    OracleProgram n (Branch n) :=
  (scanLower p.subset a p.center θ).bind (fun D => .result ⟨D,R\D⟩)

noncomputable def queryLowerBranch {n : ℕ} (R : Sets n) (a θ : ℝ) (p : Pivot n) :
    OracleProgram n (Branch n) :=
  (scanUpper R p.subset a p.center θ).bind (fun U => .result ⟨∅,U⟩)

noncomputable def planSplit {n : ℕ} (R : Sets n) (a : ℝ) (K J b : ℕ) :
    OracleProgram n (BranchPlan n) :=
  let θ := (5*(a*K)+2*a)*radius R J
  (centeredApprox R a K J 0).bind (fun P =>
    if R.card ≤ 3*P.card then
      (queryUpperBranch R a θ ⟨0,P⟩).bind (fun c => .result (.one c))
    else
      (centeredApprox R a K J (Card R)).bind (fun Q =>
        if 3*Q.card ≤ 2*R.card then
          (queryLowerBranch R a θ ⟨Card R,Q⟩).bind (fun c => .result (.one c))
        else
          (searchBracket R a K J b ⟨0,P⟩ ⟨Card R,Q⟩).bind fun p =>
            (queryLowerBranch R a θ p.1).bind fun c =>
              (queryUpperBranch R a θ p.2).bind fun d =>
                .result (.two c d)))

def Branch.Admissible {n : ℕ} (R : Sets n) (c : Branch n) : Prop :=
  Disjoint c.fixed c.free ∧ c.fixed ∪ c.free ⊆ R

def Branch.Covers {n : ℕ} (S : Sets n) (c : Branch n) : Prop :=
  c.fixed ⊆ S ∧ S ⊆ c.fixed ∪ c.free

noncomputable def dimSum {n : ℕ} : BranchPlan n → ℝ
  | .one c => Card c.free
  | .two c d => Card c.free + Card d.free

def splitCost (m K J b : ℕ) : ℕ := (b+2)*approxCost m K J+2*m+2

noncomputable def RestrictsMin {n : ℕ} (f : Sets n → ℝ) (R : Sets n) (p : BranchPlan n) (bump : ℝ) :
    Prop :=
  (∀ c ∈ p.list, c.Admissible R ∧ Card c.free ≤ (4/5:ℝ)*Card R) ∧
  (∀ S, ApproxAt f R 0 S → ∃ c ∈ p.list, c.Covers S) ∧ dimSum p ≤ Card R + bump

def runBranch {n : ℕ} (c : Branch n) (p : OracleProgram n (Witness n)) :
    OracleProgram n (Witness n) :=
  (p.rebase (fun X => c.fixed ∪ X) (fun _ v => v)).bind
    (fun w => .result (c.fixed ∪ w.1,w.2))

noncomputable def BranchPlan.execute {n : ℕ} (go : Branch n → OracleProgram n (Witness n)) :
    BranchPlan n → OracleProgram n (Witness n)
  | .one c => go c
  | .two c d => (go c).bind (fun w => (go d).bind (fun v => .result (better w v)))

noncomputable def splitSolve {n : ℕ} (a : ℝ) (K J b : ℕ) :
    ℕ → Sets n → OracleProgram n (Witness n)
  | 0, R => solveLeaf R
  | fuel+1, R =>
    if R.card ≤ 8 then solveLeaf R
    else (planSplit R a K J b).bind (fun plan =>
      plan.execute (fun c => runBranch c (splitSolve a K J b fuel c.free)))

noncomputable def innerWeight {n : ℕ} (R : Sets n) : ℝ :=
  if R.card ≤ 8 then 0 else Card R-2

noncomputable def growth (L : ℕ) : ℝ := 1+1/(40*(L:ℝ))

def rate (K J b : ℕ) : ℕ := (b+2)*(4+2*iterationCount K J)+4

noncomputable def resource {n : ℕ} (R : Sets n) (K J b L fuel : ℕ) : ℝ :=
  256 + (2*(rate K J b:ℝ)+64)*innerWeight R*(fuel:ℝ)*(growth L)^fuel

def levels (n : ℕ) : ℕ := Nat.log2 n + 1

def ratio (κ : ℕ) : ℕ := 4*κ^2

def granularity (n κ : ℕ) : ℕ := 128*(5*ratio κ+3)*levels n

def bisections (n κ : ℕ) : ℕ := Nat.clog 2 (granularity n κ)

def provedBudget (n κ : ℕ) : ℕ :=
  4+12*n*(levels n)*rate (ratio κ) (granularity n κ) (bisections n κ)+256*(2*n*(levels n)+1)

noncomputable def calibratedSolve (n κ : ℕ) (hn : 2 ≤ n) : OracleProgram n (Witness n) :=
  let R : Sets n := Finset.univ
  let i : Fin n := ⟨0, by omega⟩
  (ask ∅).bind fun v0 =>
    (ask R).bind fun vm =>
      (ask {i}).bind fun vi =>
        (ask (R.erase i)).bind fun vc =>
          let s := (vi-v0-vm+vc)/((n:ℝ)-1)
          let a := s/(4*(κ:ℝ))
          splitSolve a (ratio κ) (granularity n κ) (bisections n κ) (4*levels n) R
--! off

private theorem run_bind {n : ℕ} {α β : Type} (f : Sets n → ℝ)
    (p : OracleProgram n α) (k : α → OracleProgram n β) :
    (p.bind k).run f =
      (((k (p.run f).1).run f).1, ((k (p.run f).1).run f).2 + (p.run f).2) := by
  induction p with
  | result x => simp [OracleProgram.bind, OracleProgram.run]
  | query S cont ih =>
    simp only [OracleProgram.bind, OracleProgram.run, ih]
    congr 1

private theorem run_rebase {n : ℕ} {α : Type} (f : Sets n → ℝ)
    (p : OracleProgram n α) (fs : Sets n → Sets n) (fv : Sets n → ℝ → ℝ) :
    (p.rebase fs fv).run f = p.run (fun S => fv S (f (fs S))) := by
  induction p with
  | result x => rfl
  | query S cont ih => simp only [OracleProgram.rebase, OracleProgram.run, ih]

private theorem better_mem {n : ℕ} (a b : Witness n) :
    better a b = a ∨ better a b = b := by
  classical
  unfold better
  split <;> simp

private theorem better_val {n : ℕ} (a b : Witness n) :
    (better a b).2 = min a.2 b.2 := by
  classical
  unfold better
  split
  · exact (min_eq_left ‹_›).symm
  · exact (min_eq_right (le_of_not_ge ‹_›)).symm

private theorem run_chainQueries {n : ℕ} (f : Sets n → ℝ) (A : Sets n)
    (xs : List (Fin n)) :
    (chainQueries A (f A) xs).run f = (chainData f A xs, xs.length) := by
  induction xs generalizing A with
  | nil => rfl
  | cons i xs ih =>
    simp [chainQueries, OracleProgram.run, run_bind, ih, chainData, marginal]

private theorem chain_good {n : ℕ} (f : Sets n → ℝ) (A : Sets n) (xs : List (Fin n)) :
    let w := (chainData f A xs).2
    A ⊆ w.1 ∧ w.1 ⊆ A ∪ xs.toFinset ∧ w.2 = f w.1 ∧ w.2 ≤ f A := by
  induction xs generalizing A with
  | nil => simp [chainData]
  | cons j xs ih =>
    obtain ⟨h1, h2, h3, _⟩ := ih (insert j A)
    dsimp only [chainData, Prod.snd]
    refine ⟨?_, ?_, ?_, ?_⟩
    · rcases better_mem (A,f A) (chainData f (insert j A) xs).2 with he | he
      · rw [he]
      · simpa [he] using (Finset.subset_insert j A).trans h1
    · rcases better_mem (A,f A) (chainData f (insert j A) xs).2 with he | he
      · rw [he]
        exact Finset.subset_union_left
      · rw [he]
        exact h2.trans (by
          intro i hi
          simp only [Finset.mem_union, Finset.mem_insert, List.toFinset_cons] at hi ⊢
          tauto)
    · rcases better_mem (A,f A) (chainData f (insert j A) xs).2 with he | he <;> simp [he, h3]
    · rw [better_val]
      exact min_le_left _ _

private theorem sorted_order_props {n : ℕ} (R : Sets n) (x : Fin n → ℝ) :
    (scoreOrder R x).Nodup ∧ (scoreOrder R x).toFinset = R ∧
      (scoreOrder R x).length = R.card ∧
      (scoreOrder R x).Pairwise (fun i j => x j ≤ x i) := by
  classical
  have fp := List.mergeSort_perm R.toList (fun i j => decide (x j ≤ x i))
  refine ⟨fp.nodup_iff.mpr (Finset.nodup_toList R), ?_, fp.length_eq.trans (Finset.length_toList R), ?_⟩
  · ext i
    simpa only [scoreOrder, List.mem_toFinset, Finset.mem_toList] using fp.mem_iff (a := i)
  · simpa [scoreOrder] using
      (List.pairwise_mergeSort (le := fun (i j : Fin n) => decide (x j ≤ x i))
        (by intro i j k h1 h2
            exact decide_eq_true ((of_decide_eq_true h2).trans (of_decide_eq_true h1)))
        (by intro i j
            rcases le_total (x j) (x i) with h | h
            · simp [h]
            · simp [h]) R.toList)

private theorem chain_weight_lower {n : ℕ} (f : Sets n → ℝ) (A : Sets n)
    (xs : List (Fin n)) (x : Fin n → ℝ) (c : ℝ)
    (hn : xs.Nodup) (hs : xs.Pairwise (fun i j => x j ≤ x i))
    (hc : ∀ i ∈ xs, 0 ≤ x i ∧ x i ≤ c) :
    ((chainData f A xs).2.2 - f A)*c ≤
      ∑ i ∈ xs.toFinset, (chainData f A xs).1 i * x i := by
  induction xs generalizing A c with
  | nil => simp [chainData]
  | cons j xs ih =>
    obtain ⟨hx0, hxc⟩ := hc j (by simp)
    have hj : j ∉ xs := (List.nodup_cons.mp hn).1
    have hd := ih (insert j A) (x j) (List.nodup_cons.mp hn).2 (List.pairwise_cons.mp hs).2
      (fun i hi => ⟨(hc i (by simp [hi])).1, (List.pairwise_cons.mp hs).1 i hi⟩)
    let w := (chainData f (insert j A) xs).2
    let z := better (A, f A) w
    have hw : z.2 ≤ w.2 := by rw [show z = better (A,f A) w from rfl, better_val]; exact min_le_right _ _
    have hz : z.2 ≤ f A := by rw [show z = better (A,f A) w from rfl, better_val]; exact min_le_left _ _
    have h1 := mul_le_mul_of_nonneg_right (sub_le_sub_right hw (f A)) hx0
    have h2 := mul_le_mul_of_nonpos_left hxc (sub_nonpos.mpr hz)
    simp only [chainData, Prod.fst, Prod.snd, List.toFinset_cons]
    rw [Finset.sum_insert (by simpa using hj), Function.update_self]
    have he : ∑ i ∈ xs.toFinset,
        Function.update (chainData f (insert j A) xs).1 j (marginal f A j) i * x i =
          ∑ i ∈ xs.toFinset, (chainData f (insert j A) xs).1 i * x i := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [Function.update_of_ne (fun h => hj (by simpa [h] using hi))]
    rw [he]
    unfold marginal
    change (w.2 - f (insert j A)) * x j ≤ _ at hd
    change (z.2 - f A) * c ≤ _
    linarith

private theorem chain_base_upper {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo hi : ℝ}
    (h : DriftBounds f R lo hi) (hlo : 0 ≤ lo) (A S : Sets n) (xs : List (Fin n))
    (hn : xs.Nodup) (hd : Disjoint A xs.toFinset) (hR : A ∪ xs.toFinset ⊆ R)
    (hS : S ⊆ xs.toFinset) :
    ∑ i ∈ S, (chainData f A xs).1 i ≤ f (A ∪ S) - f A := by
  classical
  induction xs generalizing A S with
  | nil =>
    have he : S = ∅ := Finset.subset_empty.mp (by simpa using hS)
    simp [he, chainData]
  | cons j xs ih =>
    have hj : j ∉ xs.toFinset := by simpa using (List.nodup_cons.mp hn).1
    have hjA : j ∉ A := fun hm => Finset.disjoint_left.mp hd hm (by simp)
    have hsub : S.erase j ⊆ xs.toFinset := by
      intro i hi
      have hin := hS (Finset.mem_of_mem_erase hi)
      simpa [Finset.ne_of_mem_erase hi] using hin
    have hd' : Disjoint (insert j A) xs.toFinset := by
      rw [Finset.disjoint_left]
      intro i hi hix
      rcases Finset.mem_insert.mp hi with he | hm
      · exact hj (he ▸ hix)
      · exact Finset.disjoint_left.mp hd hm (by simp [hix])
    have he : insert j A ∪ xs.toFinset = A ∪ (j :: xs).toFinset := by
      ext i
      simp only [Finset.mem_union, Finset.mem_insert, List.toFinset_cons]
      tauto
    have hr' : insert j A ∪ xs.toFinset ⊆ R := he ▸ hR
    have ht := ih (insert j A) (S.erase j) (List.nodup_cons.mp hn).2 hd' hr' hsub
    let g := (chainData f (insert j A) xs).1
    have hg : ∑ i ∈ S.erase j, Function.update g j (marginal f A j) i =
        ∑ i ∈ S.erase j, g i := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
    change ∑ i ∈ S, Function.update g j (marginal f A j) i ≤ f (A ∪ S) - f A
    by_cases hjs : j ∈ S
    · have hr'' : insert j A ∪ S.erase j = A ∪ S := by
        ext i
        by_cases eq : i = j
        · subst i; simp [hjs]
        · simp [eq]
      rw [← Finset.sum_erase_add _ _ hjs, Function.update_self, hg]
      rw [hr''] at ht
      unfold marginal
      linarith
    · rw [Finset.erase_eq_of_notMem hjs] at hg ht
      rw [hg]
      have hiR : j ∈ R := hR (by simp)
      have hbR : A ∪ S ⊆ R := (Finset.union_subset_union (fun _ hi => hi) hS).trans hR
      have hdrop := (h A (A ∪ S) j Finset.subset_union_left hbR hiR (by simp [hjA, hjs])).1
      have hnon : 0 ≤ lo * Card ((A ∪ S) \ A) := by unfold Card; positivity
      have hr'' : insert j A ∪ S = insert j (A ∪ S) := by ext i; simp <;> tauto
      rw [hr''] at ht
      unfold marginal at hdrop
      linarith

private theorem chain_marginal {n : ℕ} (f : Sets n → ℝ) (A : Sets n)
    (xs : List (Fin n)) (hn : xs.Nodup) (hd : Disjoint A xs.toFinset) :
    ∀ i ∈ xs, ∃ Q, Q ⊆ A ∪ xs.toFinset ∧ i ∉ Q ∧ (chainData f A xs).1 i = marginal f Q i := by
  induction xs generalizing A with
  | nil => simp
  | cons j xs ih =>
    intro i hi
    have he : insert j A ∪ xs.toFinset = A ∪ (j :: xs).toFinset := by
      ext x
      simp only [Finset.mem_union, Finset.mem_insert, List.toFinset_cons]
      tauto
    rcases List.mem_cons.mp hi with rfl | ht
    · refine ⟨A, Finset.subset_union_left, ?_, by simp [chainData]⟩
      exact fun hc => Finset.disjoint_left.mp hd hc (by simp)
    · have hne : i ≠ j := fun hc => (List.nodup_cons.mp hn).1 (hc ▸ ht)
      have hd' : Disjoint (insert j A) xs.toFinset := by
        rw [Finset.disjoint_left]
        intro k hk hk'
        rcases Finset.mem_insert.mp hk with rfl | hm
        · exact (List.nodup_cons.mp hn).1 (by simpa using hk')
        · exact Finset.disjoint_left.mp hd hm (by simp [hk'])
      obtain ⟨Q, hQ, hni, hQ'⟩ := ih (insert j A) (List.nodup_cons.mp hn).2 hd' i ht
      exact ⟨Q, he ▸ hQ, hni, by simpa [chainData, Function.update_of_ne hne] using hQ'⟩

private theorem run_upperQuery {n : ℕ} (f : Sets n → ℝ) (R P : Sets n) (θ : ℝ)
    (xs : List (Fin n)) :
    let W := open Classical in xs.toFinset.filter (fun i => f (insert i P) - f P ≤ θ)
    (upperQuery R P (f P) θ xs).run f = (P ∪ W, xs.length) := by
  classical
  induction xs with
  | nil => simp [upperQuery, OracleProgram.run]
  | cons i is ih =>
    dsimp only [upperQuery, OracleProgram.run]
    rw [run_bind, ih]
    simp only [Prod.fst, Prod.snd, List.length_cons]
    by_cases hh : f (insert i P) - f P ≤ θ
    · simp only [OracleProgram.run, hh, ite_true, List.toFinset_cons, Finset.filter_insert,
        Nat.zero_add]
      congr 1
      ext j
      simp <;> tauto
    · simp only [OracleProgram.run, hh, ite_false, List.toFinset_cons, Finset.filter_insert,
        Nat.zero_add]

private theorem run_lowerQuery {n : ℕ} (f : Sets n → ℝ) (P : Sets n) (θ : ℝ)
    (xs : List (Fin n)) :
    let W := open Classical in xs.toFinset.filter (fun i => f (P.erase i) - f P ≤ θ)
    (lowerQuery P (f P) θ xs).run f = (P \ W, xs.length) := by
  classical
  induction xs with
  | nil => simp [lowerQuery, OracleProgram.run]
  | cons i is ih =>
    dsimp only [lowerQuery, OracleProgram.run]
    rw [run_bind, ih]
    simp only [Prod.fst, Prod.snd, List.length_cons]
    by_cases hh : f (P.erase i) - f P ≤ θ
    · simp only [OracleProgram.run, hh, ite_true, List.toFinset_cons, Finset.filter_insert,
        Nat.zero_add]
      congr 1
      ext j
      simp
      tauto
    · simp only [OracleProgram.run, hh, ite_false, List.toFinset_cons, Finset.filter_insert,
        Nat.zero_add]

private theorem card_mono' {n : ℕ} {A B : Sets n} (h : A ⊆ B) :
    Card A ≤ Card B := by
  unfold Card
  exact_mod_cast Finset.card_le_card h

private theorem card_diff_add {n : ℕ} {A B : Sets n} (h : A ⊆ B) :
    Card (B \ A) + Card A = Card B := by
  unfold Card
  exact_mod_cast Finset.card_sdiff_add_card_eq_card h

private theorem card_insert' {n : ℕ} {A : Sets n} {i : Fin n} (hi : i ∉ A) :
    Card (insert i A) = Card A + 1 := by
  simp [Card, Finset.card_insert_of_notMem hi]

private theorem card_nonneg' {n : ℕ} (A : Sets n) : 0 ≤ Card A := by
  unfold Card
  positivity

private theorem run_queryVector {n : ℕ} (f : Sets n → ℝ) (mk : Fin n → Sets n)
    (xs : List (Fin n)) :
    let p := (queryVector mk xs).run f
    p.2 = xs.length ∧ ∀ i ∈ xs, p.1 i = f (mk i) := by
  induction xs with
  | nil => simp [queryVector, OracleProgram.run]
  | cons j xs ih =>
    simp only [queryVector, OracleProgram.run, run_bind, Nat.zero_add, List.length_cons]
    refine ⟨congrArg (·+1) ih.1, ?_⟩
    intro i hi
    by_cases he : i = j
    · subst i; simp
    · rw [Function.update_of_ne he]
      exact ih.2 i ((List.mem_cons.mp hi).resolve_left he)

private theorem is_face_project {n : ℕ} (R : Sets n) (up low v : Fin n → ℝ) :
    InFace R up low (project up low v) := by
  intro i _
  by_cases hu : up i ≤ 0
  · simp [project, hu, not_lt_of_ge hu]
  · by_cases hl : 0 ≤ low i
    · simp [project, hu, hl]
    · simp [project, hu, hl, clip]

private theorem clip_distance (v z : ℝ) (hz : 0 ≤ z ∧ z ≤ 1) :
    (clip v - z)^2 ≤ (v-z)^2 := by
  rcases le_or_gt v 0 with hv | hv
  · rw [clip, max_eq_left hv, min_eq_right (by norm_num)]
    have h := mul_nonneg (sub_nonneg.mpr hv) (show 0 ≤ z+z-v by linarith [hz.1])
    nlinarith
  · rw [clip, max_eq_right hv.le]
    rcases le_or_gt v 1 with h1 | h1
    · rw [min_eq_right h1]
    · rw [min_eq_left h1.le]
      have h := mul_nonneg (sub_nonneg.mpr h1.le) (show 0 ≤ (v-z)+(1-z) by linarith [hz.2])
      nlinarith

private theorem dist_init {n : ℕ} {R : Sets n} {up low x z : Fin n → ℝ}
    (hx : InFace R up low x) (hz : InFace R up low z) : distSq R x z ≤ Card R := by
  calc
    _ ≤ ∑ _i ∈ R, (1:ℝ) := by
      apply Finset.sum_le_sum
      intro i hi
      have h1 : -1 ≤ x i - z i := by linarith [(hx i hi).1, (hz i hi).2.1]
      have h2 : x i - z i ≤ 1 := by linarith [(hx i hi).2.1, (hz i hi).1]
      nlinarith [mul_nonneg (show 0 ≤ 1+(x i-z i) by linarith)
        (show 0 ≤ 1-(x i-z i) by linarith)]
    _ = Card R := by simp [Card]

private theorem project_distance {n : ℕ} {R : Sets n} {up low x z : Fin n → ℝ}
    (hx : InFace R up low x) (hz : InFace R up low z) (g : Fin n → ℝ) (η : ℝ) :
    let d := truncGradient up low g
    distSq R (projStep up low x g η) z ≤
      distSq R x z - 2*η*(∑ i ∈ R, g i * (x i - z i)) + η^2*(∑ i ∈ R, (d i)^2) := by
  dsimp only
  calc
    _ ≤ ∑ i ∈ R, ((x i-z i)^2 - 2*η*(g i*(x i-z i))+
          η^2*((truncGradient up low g i)^2)) := by
      apply Finset.sum_le_sum
      intro i hi
      by_cases hu : up i ≤ 0
      · simp [projStep, project, truncGradient, hu, (hx i hi).2.2.1 hu, (hz i hi).2.2.1 hu]
      · by_cases hl : 0 ≤ low i
        · have hp := lt_of_not_ge hu
          simp [projStep, project, truncGradient, hu, hl, (hx i hi).2.2.2 hp hl,
            (hz i hi).2.2.2 hp hl]
        · simp only [projStep, project, truncGradient, hu, hl, or_self, ite_false]
          have h := clip_distance (x i - η*g i) (z i) ⟨(hz i hi).1, (hz i hi).2.1⟩
          convert h using 1 <;> ring
    _ = _ := by simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, distSq]

private theorem dr_monotone {n : ℕ} {f : Sets n → ℝ} {R A B : Sets n}
    {lo H : ℝ} {i : Fin n} (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo)
    (hAB : A ⊆ B) (hBR : B ⊆ R) (hi : i ∈ R) (hn : i ∉ B) :
    marginal f B i ≤ marginal f A i := by
  have h := (dr A B i hAB hBR hi hn).1
  linarith [mul_nonneg hlo (card_nonneg' (B \ A))]

private theorem append_forced {n : ℕ} {f : Sets n → ℝ} {R A W : Sets n} {lo H : ℝ}
    (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo) (hA : A ⊆ R) (hW : W ⊆ R)
    (hw : ∀ i ∈ W, marginal f ∅ i ≤ 0) : f (A ∪ W) ≤ f A := by
  induction W using Finset.induction_on with
  | empty => simp
  | @insert j W hj ih =>
    have hW' : W ⊆ R := (Finset.subset_insert j W).trans hW
    have hJ : j ∈ R := hW (by simp)
    have hp := hw j (by simp)
    have hh := ih hW' (fun i hi => hw i (by simp [hi]))
    rw [show A ∪ insert j W = insert j (A ∪ W) by ext i; simp <;> tauto]
    by_cases hu : j ∈ A ∪ W
    · simpa [Finset.insert_eq_of_mem hu] using hh
    · have hg := dr_monotone dr hlo (Finset.empty_subset _) (Finset.union_subset hA hW') hJ hu
      unfold marginal at hg hp
      linarith

private theorem erase_forced {n : ℕ} {f : Sets n → ℝ} {R A W : Sets n} {lo H : ℝ}
    (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo) (hA : A ⊆ R) (hW : W ⊆ R)
    (hw : ∀ i ∈ W, 0 ≤ marginal f (R.erase i) i) : f (A \ W) ≤ f A := by
  induction W using Finset.induction_on with
  | empty => simp
  | @insert j W hj ih =>
    have hW' : W ⊆ R := (Finset.subset_insert j W).trans hW
    have hJ : j ∈ R := hW (by simp)
    have hp := hw j (by simp)
    have hh := ih hW' (fun i hi => hw i (by simp [hi]))
    rw [show A \ insert j W = (A \ W).erase j by ext i; simp <;> tauto]
    by_cases hu : j ∈ A \ W
    · have hsize : (A \ W).erase j ⊆ R.erase j := by
        intro i hi
        obtain ⟨hn,hm⟩ := Finset.mem_erase.mp hi
        exact Finset.mem_erase.mpr ⟨hn, hA (Finset.mem_sdiff.mp hm).1⟩
      have hg := dr_monotone dr hlo hsize (Finset.erase_subset _ _) hJ (Finset.notMem_erase _ _)
      unfold marginal at hg hp
      rw [Finset.insert_erase hu] at hg
      linarith
    · simpa [Finset.erase_eq_of_notMem hu] using hh

private theorem finite_min {n : ℕ} (f : Sets n → ℝ) (R : Sets n) :
    ∃ S, ApproxAt f R 0 S := by
  classical
  obtain ⟨S, hS, hs⟩ := Finset.exists_min_image R.powerset f ⟨∅, by simp⟩
  exact ⟨S, Finset.mem_powerset.mp hS, fun A ha => by simpa using hs A (Finset.mem_powerset.mpr ha)⟩

private theorem face_min {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo H : ℝ}
    {up low : Fin n → ℝ} (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo)
    (he : EndpointMargins f R up low) :
    ∃ S, ApproxAt f R 0 S ∧ InFace R up low (indicator S) := by
  classical
  let W := R.filter (fun i => up i ≤ 0)
  let Z := R.filter (fun i => 0 < up i ∧ 0 ≤ low i)
  obtain ⟨S, hS⟩ := finite_min f R
  have hWR : W ⊆ R := Finset.filter_subset _ _
  have hZR : Z ⊆ R := Finset.filter_subset _ _
  have hA := Finset.union_subset hS.1 hWR
  have he1 := append_forced dr hlo hS.1 hWR
    (fun i hi => (he i (hWR hi)).1 ▸ (Finset.mem_filter.mp hi).2)
  have he2 := erase_forced dr hlo hA hZR
    (fun i hi => (he i (hZR hi)).2 ▸ (Finset.mem_filter.mp hi).2.2)
  refine ⟨(S ∪ W) \ Z, ⟨Finset.sdiff_subset.trans hA, ?_⟩, ?_⟩
  · exact fun A hAr => he2.trans (he1.trans (hS.2 A hAr))
  · intro i hi
    by_cases hmem : i ∈ (S ∪ W) \ Z
    · simp only [indicator, hmem, ite_true, zero_le_one, le_refl, true_and, implies_true]
      intro hp hl
      exact ((Finset.mem_sdiff.mp hmem).2
        (Finset.mem_filter.mpr ⟨hi, hp, hl⟩)).elim
    · simp only [indicator, hmem, ite_false, le_refl, zero_le_one, true_and, implies_true, and_true]
      intro hp
      have h1 : i ∈ S ∪ W := Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨hi, hp⟩)
      have h2 : i ∉ Z := fun hh => not_lt_of_ge hp (Finset.mem_filter.mp hh).2.1
      exact (hmem (Finset.mem_sdiff.mpr ⟨h1,h2⟩)).elim

private theorem chain_inner {n : ℕ} {f : Sets n → ℝ} {R S : Sets n} {lo H : ℝ}
    (dr : DriftBounds f R lo H) (hl : 0 ≤ lo) (hS : S ⊆ R) (x : Fin n → ℝ)
    (hx : ∀ i ∈ R, 0 ≤ x i ∧ x i ≤ 1) :
    let g := (chainData f ∅ (scoreOrder R x)).1
    let w := (chainData f ∅ (scoreOrder R x)).2
    w.2 - f S ≤ ∑ i ∈ R, g i * (x i - indicator S i) := by
  let xs := scoreOrder R x
  let g := (chainData f ∅ xs).1
  let w := (chainData f ∅ xs).2
  have ⟨hn, hs, _, ho⟩ := sorted_order_props R x
  change xs.toFinset = R at hs
  have hc : ∀ i ∈ xs, 0 ≤ x i ∧ x i ≤ 1 := by
    intro i hi
    exact hx i (hs ▸ List.mem_toFinset.mpr hi)
  have h1 := chain_weight_lower f ∅ xs x 1 hn ho hc
  have h2 := chain_base_upper dr hl ∅ S xs hn (by simp) (by simpa [hs]) (by simpa [hs])
  change (w.2 - f ∅)*1 ≤ ∑ i ∈ xs.toFinset, g i * x i at h1
  rw [hs, mul_one] at h1
  change ∑ i ∈ S, g i ≤ f (∅ ∪ S) - f ∅ at h2
  rw [Finset.empty_union] at h2
  have hs2 : ∑ i ∈ R, g i * indicator S i = ∑ i ∈ S, g i := by
    rw [← Finset.sum_subset hS (fun i _ hi => by simp [indicator, hi])]
    apply Finset.sum_congr rfl
    intro i hi
    simp [indicator, hi]
  change w.2 - f S ≤ ∑ i ∈ R, g i * (x i - indicator S i)
  simp only [mul_sub, Finset.sum_sub_distrib, hs2]
  linarith

private theorem chain_square_bound {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo H : ℝ}
    {up low : Fin n → ℝ} (dr : DriftBounds f R lo H)
    (hl : 0 ≤ lo) (hH : 0 ≤ H) (he : EndpointMargins f R up low)
    (x : Fin n → ℝ) :
    let g := (chainData f ∅ (scoreOrder R x)).1
    ∑ i ∈ R, (truncGradient up low g i)^2 ≤ H^2*(Card R)^3 := by
  let xs := scoreOrder R x
  let g := (chainData f ∅ xs).1
  have ⟨hn, hs, _, _⟩ := sorted_order_props R x
  change xs.toFinset = R at hs
  have hc : 0 ≤ H * Card R := mul_nonneg hH (card_nonneg' R)
  change ∑ i ∈ R, (truncGradient up low g i)^2 ≤ H^2*(Card R)^3
  calc
    _ ≤ ∑ _i ∈ R, (H * Card R)^2 := by
      apply Finset.sum_le_sum
      intro i hi
      by_cases hf : up i ≤ 0 ∨ 0 ≤ low i
      · simpa [truncGradient, hf] using sq_nonneg (H * Card R)
      · push_neg at hf
        have ix : i ∈ xs := List.mem_toFinset.mp (hs.symm ▸ hi)
        obtain ⟨Q, hQ, hiQ, hg⟩ := chain_marginal f ∅ xs hn (by simp) i ix
        change g i = marginal f Q i at hg
        have hQR : Q ⊆ R := by simpa [hs] using hQ
        have hQE : Q ⊆ R.erase i := by
          intro j hj
          exact Finset.mem_erase.mpr ⟨fun h' => hiQ (h' ▸ hj), hQR hj⟩
        have hE := Finset.erase_subset i R
        have hiE := Finset.notMem_erase i R
        have h1 := dr_monotone dr hl (Finset.empty_subset Q) hQR hi hiQ
        have h2 := dr_monotone dr hl hQE hE hi hiE
        have h3 := (dr ∅ (R.erase i) i (Finset.empty_subset _) hE hi hiE).2
        have h4 := mul_le_mul_of_nonneg_left
          (card_mono' (Finset.sdiff_subset.trans hE : R.erase i \ ∅ ⊆ R)) hH
        rw [← (he i hi).1] at h1 h3
        rw [← (he i hi).2] at h2 h3
        have hb : -H*Card R ≤ g i ∧ g i ≤ H*Card R := by rw [hg]; constructor <;> linarith
        have hb' : ¬ (up i ≤ 0 ∨ 0 ≤ low i) := by push_neg; exact hf
        simp only [truncGradient, if_neg hb']
        nlinarith [mul_nonneg (show 0 ≤ H*Card R + g i by linarith [hb.1])
          (show 0 ≤ H*Card R - g i by linarith [hb.2])]
    _ = _ := by simp only [Finset.sum_const, nsmul_eq_mul, Card]; ring

private theorem projected_decrease {n : ℕ} {f : Sets n → ℝ} {R S : Sets n}
    {lo H η d : ℝ} {up low x : Fin n → ℝ}
    (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo) (hH : 0 ≤ H)
    (he : EndpointMargins f R up low)
    (hη : 0 < η) (hstep : η * (H^2*(Card R)^3) ≤ d)
    (hS : S ⊆ R) (hz : InFace R up low (indicator S))
    (hx : InFace R up low x) :
    let g := (chainData f ∅ (scoreOrder R x)).1
    let w := (chainData f ∅ (scoreOrder R x)).2
    f S + d < w.2 →
      distSq R (projStep up low x g η) (indicator S) + η*d < distSq R x (indicator S) := by
  dsimp only
  intro hb
  let g := (chainData f ∅ (scoreOrder R x)).1
  let z := indicator S
  have hd := project_distance hx hz g η
  have h1 := chain_inner dr hlo hS x (fun i hi => ⟨(hx i hi).1, (hx i hi).2.1⟩)
  change (chainData f ∅ (scoreOrder R x)).2.2 - f S ≤ ∑ i ∈ R, g i*(x i-z i) at h1
  have hg := chain_square_bound dr hlo hH he x
  change ∑ i ∈ R, (truncGradient up low g i)^2 ≤ H^2*(Card R)^3 at hg
  have ha := mul_lt_mul_of_pos_left
    (show d < ∑ i ∈ R, g i*(x i-z i) by linarith) (show 0 < 2*η by positivity)
  have hc := mul_le_mul_of_nonneg_left hg (sq_nonneg η)
  have hh := mul_le_mul_of_nonneg_left hstep hη.le
  dsimp only at hd
  calc
    distSq R (projStep up low x g η) z + η*d ≤
        distSq R x z - 2*η*(∑ i ∈ R, g i * (x i - z i)) +
            η^2*(∑ i ∈ R, (truncGradient up low g i)^2) + η*d := by linarith only [hd]
    _ < distSq R x z := by linarith only [ha, hc, hh]

private theorem projectedQueries_spec {n : ℕ} {f : Sets n → ℝ} {R S : Sets n}
    {lo H η d : ℝ} {up low : Fin n → ℝ}
    (dr : DriftBounds f R lo H) (hlo : 0 ≤ lo) (hH : 0 ≤ H)
    (he : EndpointMargins f R up low)
    (hη : 0 < η) (hstep : η * (H^2*(Card R)^3) ≤ d)
    (hS : S ⊆ R) (hz : InFace R up low (indicator S))
    (T : ℕ) (x : Fin n → ℝ) (hx : InFace R up low x) :
    let res := (projectedQueries R (f ∅) up low η T x).run f
    let w := res.1.2
    w.1 ⊆ R ∧ w.2 = f w.1 ∧ res.2 = T*R.card ∧
      (f S + d < w.2 →
        (distSq R res.1.1 (indicator S) + (T:ℝ)*η*d ≤ distSq R x (indicator S)) ∧
        (0 < T → distSq R res.1.1 (indicator S) + (T:ℝ)*η*d < distSq R x (indicator S))) := by
  induction T generalizing x with
  | zero => simp [projectedQueries, OracleProgram.run]
  | succ T ih =>
    let g := (chainData f ∅ (scoreOrder R x)).1
    let w := (chainData f ∅ (scoreOrder R x)).2
    let y := projStep up low x g η
    let tail := (projectedQueries R (f ∅) up low η T y).run f
    have hp : InFace R up low y := is_face_project _ _ _ _
    obtain ⟨ht1,ht2,ht3,ht4⟩ := ih y hp
    have ⟨_,heS,heL,_⟩ := sorted_order_props R x
    have hW := chain_good f ∅ (scoreOrder R x)
    simp only [Finset.empty_union, heS] at hW
    simp only [projectedQueries, run_bind, run_chainQueries, OracleProgram.run, Nat.zero_add,
      Prod.fst, Prod.snd, heL]
    change (better w tail.1.2).1 ⊆ R ∧ (better w tail.1.2).2 = f (better w tail.1.2).1 ∧
      tail.2 + R.card = (T+1)*R.card ∧ _
    have hl : (better w tail.1.2).1 ⊆ R ∧ (better w tail.1.2).2 = f (better w tail.1.2).1 := by
      rcases better_mem w tail.1.2 with h | h
      · rw [h]; exact ⟨hW.2.1, hW.2.2.1⟩
      · rw [h]; exact ⟨ht1,ht2⟩
    refine ⟨hl.1, hl.2, ?_, ?_⟩
    · simp [tail, ht3, Nat.add_mul]
    · intro hbad
      rw [better_val] at hbad
      have hbw := hbad.trans_le (min_le_left _ _)
      have hbt := hbad.trans_le (min_le_right _ _)
      have hdec := projected_decrease dr hlo hH he hη hstep hS hz hx hbw
      have htail := (ht4 hbt).1
      change distSq R y (indicator S) + η*d < distSq R x (indicator S) at hdec
      change distSq R tail.1.1 (indicator S) + (T:ℝ)*η*d ≤ distSq R y (indicator S) at htail
      have total : distSq R tail.1.1 (indicator S) + ((T+1:ℕ):ℝ)*η*d <
          distSq R x (indicator S) := by
        push_cast
        linarith
      exact ⟨total.le, fun _ => total⟩

--! claim
/-- The deterministic projected-prefix program approximates any set function with bounded
    nonnegative marginal drops, without a bound on its modular part. -/
theorem approximation_queries {n : ℕ} {f : Sets n → ℝ} {R : Sets n}
    {lo H η d : ℝ} (T : ℕ) (dr : DriftBounds f R lo H)
    (hlo : 0 ≤ lo) (hH : 0 ≤ H) (hη : 0 < η) (hT : 0 < T)
    (hstep : η * (H^2*(Card R)^3) ≤ d)
    (hsteps : Card R ≤ (T:ℝ)*η*d) :
    let out := (approximate R η T).run f
    ApproxAt f R d out.1.1 ∧ out.1.2 = f out.1.1 ∧ out.2 = 2+2*R.card+T*R.card := by
--! admitted
  let single := (queryVector (fun i => {i}) R.toList).run f
  let comp := (queryVector (fun i => R.erase i) R.toList).run f
  let up := fun i => single.1 i - f ∅
  let low := fun i => f R - comp.1 i
  let x := project up low (fun i => -low i / (up i - low i))
  have h1 := run_queryVector f (fun i => {i}) R.toList
  have h2 := run_queryVector f (fun i => R.erase i) R.toList
  have he : EndpointMargins f R up low := by
    intro i hi
    have ht := Finset.mem_toList.mpr hi
    unfold marginal up low single comp
    rw [h1.2 i ht, h2.2 i ht, Finset.insert_erase hi]
    simp
  obtain ⟨S, hS, hz⟩ := face_min dr hlo he
  have hx : InFace R up low x := is_face_project _ _ _ _
  let run := (projectedQueries R (f ∅) up low η T x).run f
  obtain ⟨hd,hv,hq,hs⟩ := projectedQueries_spec dr hlo hH he hη hstep hS.1 hz T x hx
  have gap : run.1.2.2 ≤ f S + d := by
    by_contra! he'
    have distlt := (hs he').2 hT
    have hmax := dist_init hx hz
    have h0 : 0 ≤ distSq R run.1.1 (indicator S) := by unfold distSq; positivity
    change distSq R run.1.1 (indicator S) + (T:ℝ)*η*d < distSq R x (indicator S) at distlt
    linarith
  simp only [approximate, run_bind, ask, OracleProgram.run, Nat.zero_add, Prod.fst, Prod.snd]
  change ApproxAt f R d run.1.2.1 ∧ run.1.2.2 = f run.1.2.1 ∧
    run.2 + comp.2 + single.2 + 1 + 1 = 2 + 2*R.card + T*R.card
  refine ⟨⟨hd, ?_⟩, hv, ?_⟩
  · intro A hA
    rw [← hv]
    linarith [hS.2 A hA]
  · have s1 : single.2 = R.card := h1.1.trans (Finset.length_toList R)
    have s2 : comp.2 = R.card := h2.1.trans (Finset.length_toList R)
    have s3 : run.2 = T*R.card := hq
    omega

private theorem scanBest_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n}
    (w : Witness n) (xs : List (Sets n)) (hR : w.1 ⊆ R)
    (hv : w.2 = f w.1) (hs : ∀ S ∈ xs, S ⊆ R) :
    let out := (scanBest w xs).run f
    out.1.1 ⊆ R ∧ out.1.2 = f out.1.1 ∧ out.1.2 ≤ w.2 ∧
      (∀ S ∈ xs, out.1.2 ≤ f S) ∧ out.2 = xs.length := by
  induction xs generalizing w with
  | nil => simp [scanBest, OracleProgram.run, hR, hv]
  | cons X xs ih =>
    let w' := better w (X,f X)
    have hh : w'.1 ⊆ R ∧ w'.2 = f w'.1 := by
      rcases better_mem w (X,f X) with h | h
      · change w' = w at h
        rw [h]; exact ⟨hR,hv⟩
      · change w' = (X,f X) at h
        rw [h]; exact ⟨hs X (by simp),rfl⟩
    obtain ⟨h1,h2,h3,h4,h5⟩ := ih w' hh.1 hh.2 (fun S h => hs S (by simp [h]))
    simp only [scanBest, OracleProgram.run]
    refine ⟨h1,h2,?_,?_,by rw [h5, List.length_cons]⟩
    · exact h3.trans (better_val w (X,f X) ▸ min_le_left _ _)
    · intro S h
      rcases List.mem_cons.mp h with rfl | h
      · exact h3.trans (better_val w (S,f S) ▸ min_le_right _ _)
      · exact h4 S h

private theorem solveLeaf_spec {n : ℕ} (f : Sets n → ℝ) (R : Sets n) :
    let out := (solveLeaf R).run f
    ApproxAt f R 0 out.1.1 ∧ out.1.2 = f out.1.1 ∧ out.2 = 2^R.card := by
  classical
  let xs := (R.powerset.erase ∅).toList
  have hr : ∀ S ∈ xs, S ⊆ R := fun S h =>
    Finset.mem_powerset.mp (Finset.mem_of_mem_erase (Finset.mem_toList.mp h))
  obtain ⟨h1,h2,h3,h4,h5⟩ :=
    scanBest_spec (f := f) (∅,f ∅) xs (Finset.empty_subset R) rfl hr
  simp only [solveLeaf, run_bind, ask, OracleProgram.run, Prod.fst, Prod.snd]
  change ApproxAt f R 0 ((scanBest (∅,f ∅) xs).run f).1.1 ∧
    ((scanBest (∅,f ∅) xs).run f).1.2 = _ ∧ ((scanBest (∅,f ∅) xs).run f).2 + 1 = _
  refine ⟨⟨h1, ?_⟩, h2, ?_⟩
  · intro A hA
    rw [← h2, add_zero]
    by_cases he : A = ∅
    · exact he ▸ h3
    · exact h4 A (Finset.mem_toList.mpr (Finset.mem_erase.mpr ⟨he, Finset.mem_powerset.mpr hA⟩))
  · rw [h5, Finset.length_toList]
    calc
      _ = R.powerset.card := Finset.card_erase_add_one (by simp)
      _ = _ := Finset.card_powerset R

private theorem drift_of_pairs {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo hi : ℝ}
    (h : PairBounds f R lo hi) : DriftBounds f R lo hi := by
  intro A B i hAB hBR hiR hiB
  have aux (W : Sets n) (hWR : W ⊆ R) (hd : Disjoint W A) (hiW : i ∉ W) :
      lo * Card W ≤ marginal f A i - marginal f (A ∪ W) i ∧
      marginal f A i - marginal f (A ∪ W) i ≤ hi * Card W := by
    induction W using Finset.induction_on with
    | empty => simp [Card]
    | @insert j W hj ih =>
      have hjR : j ∈ R := hWR (by simp)
      have hjA : j ∉ A := fun hj' => Finset.disjoint_left.mp hd (by simp) hj'
      have hij : i ≠ j := fun he => hiW (by simp [he])
      have hW : W ⊆ R := fun x hx => hWR (by simp [hx])
      have hdW : Disjoint W A := hd.mono_left (Finset.subset_insert _ _)
      have hiWA : i ∉ A ∪ W := by
        rw [Finset.mem_union, not_or]
        exact ⟨fun hc => hiB (hAB hc), fun hc => hiW (by simp [hc])⟩
      have hjWA : j ∉ A ∪ W := by simp [hjA, hj]
      have hstep := h (A ∪ W) i j (Finset.union_subset (hAB.trans hBR) hW) hiR hjR hiWA hjWA hij
      have hold := ih hW hdW (fun h' => hiW (by simp [h']))
      rw [card_insert' hj]
      rw [show A ∪ insert j W = insert j (A ∪ W) by ext k; simp <;> tauto]
      constructor <;> linarith [hstep.1, hstep.2, hold.1, hold.2]
  have he : A ∪ (B \ A) = B := by
    ext j
    simp only [Finset.mem_union, Finset.mem_sdiff]
    constructor
    · rintro (hj | hj)
      · exact hAB hj
      · exact hj.1
    · intro hj
      by_cases ha : j ∈ A
      · exact Or.inl ha
      · exact Or.inr ⟨hj, ha⟩
  simpa only [he] using aux (B \ A) (Finset.sdiff_subset.trans hBR) Finset.sdiff_disjoint
    (fun hi => hiB (Finset.mem_sdiff.mp hi).1)

private theorem penalty_pair {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {a H t : ℝ}
    (ha : 0 ≤ a) (h : PairBounds f R (4*a) H) : PairBounds (penalty f a t) R (2*a) H := by
  intro A i j hA hi hj hiA hjA hij
  have hb := h A i j hA hi hj hiA hjA hij
  have hiB : i ∉ insert j A := by simp [hij, hiA]
  have he : marginal (penalty f a t) A i - marginal (penalty f a t) (insert j A) i =
      marginal f A i - marginal f (insert j A) i - 2*a := by
    simp only [penalty, marginal, card_insert' hiA, card_insert' hiB, card_insert' hjA]
    ring
  rw [he]
  constructor <;> linarith [hb.1, hb.2]

private theorem drift_uncrossing {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo hi : ℝ}
    (h : DriftBounds f R lo hi) {P S : Sets n} (hP : P ⊆ R) (hS : S ⊆ R) :
    lo * Card (S \ P) * Card (P \ S) ≤
      f P + f S - f (P ∪ S) - f (P ∩ S) := by
  let A := P ∩ S
  have hAP : A ⊆ P := Finset.inter_subset_left
  have noA {x : Fin n} (hx : x ∉ P) : x ∉ A := fun hh => hx (hAP hh)
  have aux (W : Sets n) (hW : W ⊆ S \ P) :
      lo * Card W * Card (P \ S) ≤ f (A ∪ W) - f A - (f (P ∪ W) - f P) := by
    induction W using Finset.induction_on with
    | empty => simp [Card]
    | @insert j W hj ih =>
      have hW' : W ⊆ S \ P := (Finset.subset_insert j W).trans hW
      have hjs := Finset.mem_sdiff.mp (hW (by simp : j ∈ insert j W))
      have hjP : j ∉ P ∪ W := by simp [hjs.2, hj]
      have hdiff : (P ∪ W) \ (A ∪ W) = P \ S := by
        ext x
        have hno : x ∈ W → x ∉ P := fun hx => (Finset.mem_sdiff.mp (hW' hx)).2
        simp only [A, Finset.mem_sdiff, Finset.mem_union, Finset.mem_inter]
        tauto
      have hd := (h (A ∪ W) (P ∪ W) j
        (Finset.union_subset_union hAP (fun _ hx => hx))
        (Finset.union_subset hP (hW'.trans (Finset.sdiff_subset.trans hS)))
        (hS hjs.1) hjP).1
      rw [hdiff] at hd
      rw [card_insert' hj]
      rw [show A ∪ insert j W = insert j (A ∪ W) by ext x; simp <;> tauto,
        show P ∪ insert j W = insert j (P ∪ W) by ext x; simp <;> tauto]
      unfold marginal at hd
      linarith [ih hW']
  have h1 : A ∪ (S \ P) = S := by
    ext x
    simp [A] <;> tauto
  have h2 : P ∪ (S \ P) = P ∪ S := by
    ext x
    simp <;> tauto
  have hh := aux (S \ P) (fun _ hx => hx)
  rw [h1, h2] at hh
  linarith

private theorem penalty_marginal_shift {n : ℕ} {f : Sets n → ℝ} {a t k : ℝ}
    {A : Sets n} {i : Fin n} (hi : i ∉ A) :
    marginal (penalty f a t) A i =
      marginal (penalty f a k) A i + 2*a*(k-t) := by
  simp only [marginal, penalty, card_insert' hi]
  ring

private theorem add_subset {n : ℕ} {f : Sets n → ℝ} {R P S : Sets n} {a H t r : ℝ}
    (ha : 0 < a) (hH : 0 ≤ H) (hr : 0 < r) (po : PairBounds f R (4*a) H)
    (ap : ApproxAt (penalty f a t) R (a*r^2) P)
    (op : ApproxAt f R 0 S) (hsize : Card S ≤ t+r) :
    S ⊆ P ∪ Additions (penalty f a t) R P ((5*H+2*a)*r) := by
  let h := penalty f a t
  let k := Card S
  let p := Card P
  let x := Card (S \ P)
  let y := Card (P \ S)
  have hh := drift_of_pairs (penalty_pair ha.le (t := t) po)
  have hop (A : Sets n) (hA : A ⊆ R) : penalty f a k S ≤ penalty f a k A := by
    have hs := op.2 A hA
    have hpos := mul_nonneg ha.le (sq_nonneg (Card A - k))
    simp only [penalty, show Card S = k from rfl, sub_self, zero_pow (by decide : 2 ≠ 0),
      mul_zero, add_zero]
    linarith
  have hsq : (p-t)^2 ≤ (k-t)^2+r^2 := by
    apply le_of_mul_le_mul_left _ ha
    have h1 := ap.2 S op.1
    have h2 := op.2 P ap.1
    simp only [penalty, show Card S = k from rfl, show Card P = p from rfl] at h1
    linarith
  have hcard1 : Card (P ∩ S) + x = k := by
    dsimp [x, k, Card]
    rw [Finset.inter_comm P S]
    exact_mod_cast Finset.card_inter_add_card_sdiff S P
  have hcard2 : Card (P ∩ S) + y = p := by
    dsimp [y, p, Card]
    exact_mod_cast Finset.card_inter_add_card_sdiff P S
  have hcross : 2*a*x*y ≤ h P + h S - h (P ∪ S) - h (P ∩ S) :=
    drift_uncrossing hh ap.1 op.1
  have hmix : 2*x*(y+t-k) ≤ r^2 := by
    have ha1 := ap.2 (P ∪ S) (Finset.union_subset ap.1 op.1)
    have ha2 := hop (P ∩ S) (Finset.inter_subset_right.trans op.1)
    have shift : penalty f a k S - h S -
        (penalty f a k (P ∩ S) - h (P ∩ S)) = 2*a*(t-k)*x := by
      simp only [h, penalty, show Card S = k from rfl]
      rw [show Card (P ∩ S) = k-x by linarith]
      ring
    apply le_of_mul_le_mul_left _ ha
    change h P ≤ h (P ∪ S) + a*r^2 at ha1
    calc
      a * (2*x*(y+t-k)) = 2*a*x*y + 2*a*(t-k)*x := by ring
      _ ≤ a*r^2 := by linarith
  have hp : k ≤ p+3*r := by
    have hb : |p-t| ≤ |k-t| + r := by
      by_contra! he
      have hhpos : 0 < |p-t| + (|k-t| + r) := by
        linarith [abs_nonneg (p-t), abs_nonneg (k-t)]
      have hhproduct := mul_pos (sub_pos.mpr he) hhpos
      nlinarith [sq_abs (p-t), sq_abs (k-t), mul_nonneg (abs_nonneg (k-t)) hr.le]
    have hlow := neg_abs_le (p-t)
    change k ≤ t+r at hsize
    rcases le_total k t with hk | hk
    · rw [abs_of_nonpos (sub_nonpos.mpr hk)] at hb
      linarith
    · rw [abs_of_nonneg (sub_nonneg.mpr hk)] at hb
      linarith
  have hx : x ≤ 5*r := by
    by_contra! hb
    have hy : r < y+t-k := by linarith
    have hpro : r*r < (y+t-k)*x :=
      mul_lt_mul'' hy (show r < x by linarith) hr.le hr.le
    nlinarith
  intro i hiS
  by_cases hiP : i ∈ P
  · exact Finset.mem_union_left _ hiP
  · let A := S.erase i
    have hAi : i ∉ A := Finset.notMem_erase _ _
    have hAPi : i ∉ P ∪ A := by simp [hiP, hAi]
    have hAR := Finset.erase_subset i S |>.trans op.1
    have hPR := Finset.union_subset ap.1 hAR
    have hd1 := (hh P (P ∪ A) i Finset.subset_union_left hPR (op.1 hiS) hAPi).2
    have hd2 := (hh A (P ∪ A) i Finset.subset_union_right hPR (op.1 hiS) hAPi).1
    have hsmall : Card ((P ∪ A) \ P) ≤ x := by
      apply card_mono'
      intro j hj
      simp only [Finset.mem_sdiff, Finset.mem_union] at hj ⊢
      exact ⟨Finset.mem_of_mem_erase (hj.1.resolve_left hj.2), hj.2⟩
    have hlast : marginal (penalty f a k) A i ≤ 0 := by
      have hl := hop A hAR
      unfold marginal
      rw [Finset.insert_erase hiS]
      linarith
    have hd3 : H * Card ((P ∪ A) \ P) ≤ H * (5*r) :=
      mul_le_mul_of_nonneg_left (hsmall.trans hx) hH
    have hd4 : 0 ≤ 2*a * Card ((P ∪ A) \ A) := by
      have hh := card_nonneg' ((P ∪ A) \ A)
      positivity
    have hd5 : 2*a*(k-t) ≤ 2*a*r := by
      have h : k-t ≤ r := by linarith
      linarith [mul_le_mul_of_nonneg_left h (show 0 ≤ 2*a by positivity)]
    have hsh := penalty_marginal_shift (f := f) (a := a) (t := t) (k := k) hAi
    apply Finset.mem_union_right
    unfold Additions
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_sdiff.mpr ⟨op.1 hiS, hiP⟩, ?_⟩
    change marginal (penalty f a t) P i ≤ (5*H+2*a)*r
    linarith [show (5*H+2*a)*r = H*(5*r) + 2*a*r by ring]

private theorem add_width_aux {n : ℕ} {g : Sets n → ℝ} {R P W : Sets n}
    {a H θ : ℝ} (hd : DriftBounds g R (2*a) H) (hP : P ⊆ R)
    (hW : W ⊆ R \ P) (hθ : ∀ i ∈ W, marginal g P i ≤ θ) :
    g (P ∪ W) - g P ≤ θ * Card W - a * Card W * (Card W - 1) := by
  induction W using Finset.induction_on with
  | empty => simp [Card]
  | @insert i W hi ih =>
    have hWi : W ⊆ R \ P := (Finset.subset_insert i W).trans hW
    have hiR := Finset.mem_sdiff.mp (hW (by simp : i ∈ insert i W))
    have hWP : (P ∪ W) \ P = W := by
      ext j
      have hno : j ∈ W → j ∉ P := fun hj => (Finset.mem_sdiff.mp (hWi hj)).2
      simp only [Finset.mem_sdiff, Finset.mem_union]
      tauto
    have hdr := (hd P (P ∪ W) i Finset.subset_union_left
      (Finset.union_subset hP (hWi.trans Finset.sdiff_subset)) hiR.1 (by simp [hi, hiR.2])).1
    rw [hWP] at hdr
    have hrest := ih hWi (fun j hj => hθ j (by simp [hj]))
    have hthis := hθ i (by simp)
    rw [card_insert' hi, show P ∪ insert i W = insert i (P ∪ W) by ext x; simp <;> tauto]
    unfold marginal at hdr hthis
    linarith only [hrest, hthis, hdr]

private theorem add_width {n : ℕ} {f : Sets n → ℝ} {R P : Sets n}
    {a H t r : ℝ} (ha : 0 < a) (hH : 0 ≤ H) (hr : 0 < r)
    (hb : PairBounds f R (4*a) H) (ap : ApproxAt (penalty f a t) R (a*r^2) P) :
    Card (Additions (penalty f a t) R P ((5*H+2*a)*r)) ≤ (5*H/a+3)*r+1 := by
  let g := penalty f a t
  let θ := (5*H+2*a)*r
  let W := Additions g R P θ
  let w := Card W
  have hW : W ⊆ R \ P := Finset.filter_subset _ _
  have hθ : ∀ i ∈ W, marginal g P i ≤ θ := fun i hi => (Finset.mem_filter.mp hi).2
  have ha1 := add_width_aux (drift_of_pairs (penalty_pair ha.le (t := t) hb)) ap.1 hW hθ
  have ha2 := ap.2 (P ∪ W) (Finset.union_subset ap.1 (hW.trans Finset.sdiff_subset))
  change g (P ∪ W) - g P ≤ θ*w - a*w*(w-1) at ha1
  change g P ≤ g (P ∪ W) + a*r^2 at ha2
  have hb1 : w*(w-1-θ/a) ≤ r^2 := by
    apply le_of_mul_le_mul_left _ ha
    calc
      a * (w*(w-1-θ/a)) = a*w*(w-1)-θ*w := by field_simp <;> ring
      _ ≤ a * r^2 := by linarith
  have hh : θ/a+r = (5*H/a+3)*r := by dsimp [θ]; field_simp <;> ring
  by_contra! hbad
  change (5*H/a+3)*r+1 < w at hbad
  have hta : 0 ≤ θ/a := by dsimp [θ]; positivity
  have h1 : r < w := by linarith
  have h2 : r < w-1-θ/a := by linarith
  nlinarith only [hb1, mul_lt_mul'' h1 h2 hr.le hr.le]

private theorem complement_pairs {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {lo H : ℝ}
    (hb : PairBounds f R lo H) : PairBounds (fun A => f (R \ A)) R lo H := by
  intro A i j _ hi hj hiA hjA hij
  let Q := R \ insert i (insert j A)
  have hq : Q ⊆ R := Finset.sdiff_subset
  have hni : i ∉ Q := by simp [Q]
  have hnj : j ∉ Q := by simp [Q]
  have ha1 : R \ A = insert i (insert j Q) := by
    ext k
    simp only [Q, Finset.mem_sdiff, Finset.mem_insert]
    by_cases hki : k = i
    · subst k; simp [hi, hiA]
    · by_cases hkj : k = j
      · subst k; simp [hj, hjA, hki]
      · simp [hki, hkj]
  have ha2 : R \ insert i A = insert j Q := by
    ext k
    simp only [Q, Finset.mem_sdiff, Finset.mem_insert]
    by_cases hki : k = i
    · subst k; simp [hij]
    · by_cases hkj : k = j
      · subst k; simp [hj, hjA, hki]
      · simp [hki, hkj]
  have ha3 : R \ insert j A = insert i Q := by
    ext k
    simp only [Q, Finset.mem_sdiff, Finset.mem_insert]
    by_cases hki : k = i
    · subst k; simp [hi, hiA, hij]
    · by_cases hkj : k = j
      · subst k; simp [hki]
      · simp [hki, hkj]
  have hn := hb Q i j hq hi hj hni hnj hij
  unfold marginal at hn ⊢
  simp only [ha1, ha2, ha3, show R \ insert i (insert j A) = Q from rfl]
  constructor <;> linarith [hn.1, hn.2]

private theorem complement_penalty {n : ℕ} {f : Sets n → ℝ} {R X : Sets n} {a t : ℝ}
    (hX : X ⊆ R) : penalty (fun A => f (R \ A)) a (Card R-t) X = penalty f a t (R \ X) := by
  have h := card_diff_add hX
  unfold penalty
  rw [show Card (R \ X) = Card R - Card X by linarith]
  ring

private theorem complement_complement {n : ℕ} {R X : Sets n} (hX : X ⊆ R) :
    R \ (R \ X) = X := by
  ext i
  simp only [Finset.mem_sdiff]
  exact ⟨fun h => by by_contra! hl; exact h.2 ⟨h.1, hl⟩,
    fun h => ⟨hX h, fun hh => hh.2 h⟩⟩

private theorem complement_insert {n : ℕ} {R P : Sets n} (hP : P ⊆ R) (i : Fin n) :
    R \ insert i (R \ P) = P.erase i := by
  ext j
  simp only [Finset.mem_sdiff, Finset.mem_insert, Finset.mem_erase]
  constructor
  · rintro ⟨hR, hn⟩
    refine ⟨fun hj => hn (Or.inl hj), ?_⟩
    by_contra! hj
    exact hn (Or.inr ⟨hR, hj⟩)
  · rintro ⟨hn, hP'⟩
    exact ⟨hP hP', fun h => h.elim hn (fun h => h.2 hP')⟩

private theorem complement_approx {n : ℕ} {f : Sets n → ℝ} {R P : Sets n} {a t d : ℝ}
    (ap : ApproxAt (penalty f a t) R d P) :
    ApproxAt (penalty (fun A => f (R \ A)) a (Card R-t)) R d (R \ P) := by
  refine ⟨Finset.sdiff_subset, fun X hX => ?_⟩
  rw [complement_penalty Finset.sdiff_subset, complement_penalty hX, complement_complement ap.1]
  exact ap.2 _ Finset.sdiff_subset

private theorem complement_min {n : ℕ} {f : Sets n → ℝ} {R S : Sets n}
    (op : ApproxAt f R 0 S) : ApproxAt (fun A => f (R \ A)) R 0 (R \ S) := by
  refine ⟨Finset.sdiff_subset, fun X _ => ?_⟩
  dsimp
  rw [complement_complement op.1]
  exact op.2 _ Finset.sdiff_subset

private theorem complement_toggles {n : ℕ} {f : Sets n → ℝ} {R P : Sets n} {a t θ : ℝ}
    (hP : P ⊆ R) :
    Additions (penalty (fun A => f (R \ A)) a (Card R-t)) R (R \ P) θ =
      Removals (penalty f a t) P θ := by
  classical
  unfold Additions Removals
  rw [complement_complement hP]
  ext i
  simp only [Finset.mem_filter]
  by_cases hi : i ∈ P
  · simp only [hi, true_and]
    have h1 : insert i (R \ P) ⊆ R := Finset.insert_subset (hP hi) Finset.sdiff_subset
    rw [complement_penalty h1, complement_insert hP, complement_penalty Finset.sdiff_subset,
      complement_complement hP]
  · simp [hi]

--! claim
/-- The inclusion and width guarantee of one approximate split. -/
theorem split_restriction {n : ℕ} {f : Sets n → ℝ} {R P : Sets n} {a H t r : ℝ}
    (ha : 0 < a) (hH : 0 ≤ H) (hr : 0 < r)
    (bd : PairBounds f R (4*a) H)
    (ap : ApproxAt (penalty f a t) R (a*r^2) P) :
    let g := penalty f a t
    let θ := (5*H+2*a)*r
    let U := P ∪ Additions g R P θ
    let D := P \ Removals g P θ
    (∀ S, ApproxAt f R 0 S → (Card S ≤ t+r → S ⊆ U) ∧ (t-r ≤ Card S → D ⊆ S)) ∧
    Card (Additions g R P θ) ≤ (5*H/a+3)*r+1 ∧
    Card (Removals g P θ) ≤ (5*H/a+3)*r+1 := by
--! admitted
  dsimp
  have hb := complement_pairs bd
  have ah := complement_approx ap
  have he := complement_toggles (f := f) (a := a) (t := t) (θ := (5*H+2*a)*r) ap.1
  refine ⟨fun S op => ⟨add_subset ha hH hr bd ap op, ?_⟩, add_width ha hH hr bd ap, ?_⟩
  · intro hsize i hi
    have hcs : Card (R \ S) ≤ Card R - t + r := by
      have hcard := card_diff_add op.1
      linarith
    have ret := add_subset ha hH hr hb ah (complement_min op) hcs
    rw [he] at ret
    rcases Finset.mem_sdiff.mp hi with ⟨hiP, hiN⟩
    by_contra! hiS
    have hg : i ∈ R \ S := Finset.mem_sdiff.mpr ⟨ap.1 hiP, hiS⟩
    rcases Finset.mem_union.mp (ret hg) with hel | her
    · exact (Finset.mem_sdiff.mp hel).2 hiP
    · exact hiN her
  · rw [← he]
    exact add_width ha hH hr hb ah

--! claim
/-- The restrictions use exactly one base query and one query for each tested toggle. -/
theorem split_query_cost {n : ℕ} (f : Sets n → ℝ) (R P : Sets n) (a t θ : ℝ) :
    (scanUpper R P a t θ).run f =
        (P ∪ Additions (penalty f a t) R P θ, (R \ P).card + 1) ∧
    (scanLower P a t θ).run f =
        (P \ Removals (penalty f a t) P θ, P.card + 1) := by
--! admitted
  constructor
  · unfold scanUpper
    rw [run_rebase]
    change ((ask P).bind _).run (penalty f a t) = _
    rw [run_bind]
    simp only [ask, OracleProgram.run, id, Prod.fst, Prod.snd]
    rw [run_upperQuery]
    simp [Additions]
  · unfold scanLower
    rw [run_rebase]
    change ((ask P).bind _).run (penalty f a t) = _
    rw [run_bind]
    simp only [ask, OracleProgram.run, id, Prod.fst, Prod.snd]
    rw [run_lowerQuery]
    simp [Removals]

private theorem radius_pos {n : ℕ} {R : Sets n} {J : ℕ} (hR : 0 < R.card) (hJ : 0 < J) :
    0 < radius R J := by
  unfold radius Card
  positivity

private theorem reformulated_approx {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {a : ℝ}
    {K J : ℕ} (ha : 0 < a) (hR : 0 < R.card) (hK : 0 < K) (hJ : 0 < J)
    (hb : PairBounds f R (4*a) (a*K)) (t : ℝ) :
    let out := (centeredApprox R a K J t).run f
    ApproxAt (penalty f a t) R (a*(radius R J)^2) out.1 ∧ out.2 = approxCost R.card K J := by
  let m := Card R
  let H := a*(K:ℝ)
  let r := radius R J
  let d := a*r^2
  let η := d/(H^2*m^3)
  have hmp : 0 < m := by unfold m Card; positivity
  have hHp : 0 < H := by unfold H; positivity
  have hjp : 0 < (J:ℝ) := by positivity
  have hkp : 0 < (K:ℝ) := by positivity
  have hrp : 0 < r := radius_pos hR hJ
  have hη : 0 < η := by unfold η d; positivity
  have hs : η*(H^2*m^3) ≤ d := by unfold η; field_simp <;> rfl
  have ht' : 0 < iterationCount K J := by unfold iterationCount; positivity
  have ht : m ≤ ((iterationCount K J:ℕ):ℝ)*η*d := by
    suffices e : ((iterationCount K J:ℕ):ℝ)*η*d = m by rw [e]
    dsimp [η,d,H,r,radius,iterationCount]
    push_cast
    change (K:ℝ)^2*(J:ℝ)^4 * (a*(m/(J:ℝ))^2/((a*(K:ℝ))^2*m^3)) *
      (a*(m/(J:ℝ))^2) = m
    field_simp [ne_of_gt ha, ne_of_gt hjp, ne_of_gt hkp, ne_of_gt hmp] <;> ring
  have hpa := approximation_queries (f := penalty f a t) (R := R) (η := η) (d := d)
    (iterationCount K J) (drift_of_pairs (penalty_pair ha.le (t := t) hb))
    (show 0 ≤ 2*a by positivity) hHp.le hη ht' hs ht
  unfold centeredApprox
  simp only [run_bind, run_rebase, OracleProgram.run, Nat.zero_add, id]
  exact ⟨hpa.1,hpa.2.2⟩

private theorem searchBracket_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {a : ℝ}
    {K J : ℕ} (ha : 0 < a) (hR : 0 < R.card) (hK : 0 < K) (hJ : 0 < J)
    (hb : PairBounds f R (4*a) (a*K)) (b : ℕ) (l u : Pivot n)
    (hL : ApproxAt (penalty f a l.center) R (a*(radius R J)^2) l.subset)
    (hU : ApproxAt (penalty f a u.center) R (a*(radius R J)^2) u.subset)
    (hl : 3*l.subset.card < R.card) (hu : 2*R.card < 3*u.subset.card)
    (hh : l.center ≤ u.center) (hw : u.center-l.center ≤ radius R J * 2^b) :
    let ret := (searchBracket R a K J b l u).run f
    let p := ret.1.1
    let q := ret.1.2
    ApproxAt (penalty f a p.center) R (a*(radius R J)^2) p.subset ∧
    ApproxAt (penalty f a q.center) R (a*(radius R J)^2) q.subset ∧
    3*p.subset.card ≤ 2*R.card ∧ R.card ≤ 3*q.subset.card ∧
    p.subset.card ≤ q.subset.card ∧ q.center-p.center ≤ radius R J ∧
    ret.2 ≤ b * approxCost R.card K J := by
  induction b generalizing l u with
  | zero =>
    simp only [searchBracket, OracleProgram.run, pow_zero, mul_one, Nat.zero_mul] at hw ⊢
    exact ⟨hL,hU,by omega,by omega,by omega,hw,by omega⟩
  | succ b ih =>
    let t := (l.center+u.center)/2
    let P := ((centeredApprox R a K J t).run f).1
    let p : Pivot n := ⟨t,P⟩
    have hp := reformulated_approx ha hR hK hJ hb t
    have ht1 : l.center ≤ t := by dsimp [t]; linarith
    have ht2 : t ≤ u.center := by dsimp [t]; linarith
    have ht3 : t-l.center ≤ radius R J * 2^b := by
      rw [pow_succ] at hw
      dsimp only [t]
      linarith
    have ht4 : u.center-t ≤ radius R J * 2^b := by
      rw [pow_succ] at hw
      dsimp only [t]
      linarith
    simp only [searchBracket, run_bind]
    change let v := (if 3*P.card < R.card then searchBracket R a K J b p u
        else if 2*R.card < 3*P.card then searchBracket R a K J b l p
        else .result (p,p)).run f
      ApproxAt (penalty f a v.1.1.center) R (a*(radius R J)^2) v.1.1.subset ∧
      ApproxAt (penalty f a v.1.2.center) R (a*(radius R J)^2) v.1.2.subset ∧
      3*v.1.1.subset.card ≤ 2*R.card ∧ R.card ≤ 3*v.1.2.subset.card ∧
      v.1.1.subset.card ≤ v.1.2.subset.card ∧ v.1.2.center-v.1.1.center ≤ radius R J ∧
      v.2 + ((centeredApprox R a K J t).run f).2 ≤ (b+1)*approxCost R.card K J
    rw [hp.2]
    dsimp only
    by_cases h1 : 3*P.card < R.card
    · rw [if_pos h1]
      obtain ⟨a1,a2,a3,a4,a5,a6,a7⟩ := ih p u hp.1 hU h1 hu ht2 ht4
      exact ⟨a1,a2,a3,a4,a5,a6,by simpa [Nat.add_mul] using Nat.add_le_add_right a7 (approxCost R.card K J)⟩
    · rw [if_neg h1]
      by_cases h2 : 2*R.card < 3*P.card
      · rw [if_pos h2]
        obtain ⟨a1,a2,a3,a4,a5,a6,a7⟩ := ih l p hL hp.1 hl h2 ht1 ht3
        exact ⟨a1,a2,a3,a4,a5,a6,by simpa [Nat.add_mul] using Nat.add_le_add_right a7 (approxCost R.card K J)⟩
      · rw [if_neg h2]
        simp only [OracleProgram.run, Prod.fst, Prod.snd, p, sub_self, Nat.zero_add]
        exact ⟨hp.1,hp.1,by omega,by omega,le_rfl,(radius_pos hR hJ).le,
          by rw [Nat.add_mul]; simp⟩

private theorem lower_branch_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n}
    {a H r : ℝ} (ha : 0 < a) (hH : 0 ≤ H) (hr : 0 < r)
    (bd : PairBounds f R (4*a) H) (p : Pivot n)
    (hp : ApproxAt (penalty f a p.center) R (a*r^2) p.subset) :
    let out := (queryLowerBranch R a ((5*H+2*a)*r) p).run f
    let c := out.1
    c.Admissible R ∧
    (∀ S, ApproxAt f R 0 S → Card S ≤ p.center+r → c.Covers S) ∧
    Card c.free ≤ Card p.subset + (5*H/a+3)*r+1 ∧ out.2 ≤ R.card+1 := by
  let θ := (5*H+2*a)*r
  let W := Additions (penalty f a p.center) R p.subset θ
  have hsc : (scanUpper R p.subset a p.center ((5*H+2*a)*r)).run f =
      (p.subset ∪ W, (R \ p.subset).card + 1) :=
    (split_query_cost f R p.subset a p.center θ).1
  have hbd := split_restriction ha hH hr bd hp
  have hW : W ⊆ R \ p.subset := Finset.filter_subset _ _
  simp only [queryLowerBranch, run_bind, OracleProgram.run, hsc, Nat.zero_add, Prod.fst, Prod.snd]
  change (Branch.mk ∅ (p.subset ∪ W)).Admissible R ∧ _ ∧ _ ∧ _
  refine ⟨⟨by simp, by simpa using Finset.union_subset hp.1 (hW.trans Finset.sdiff_subset)⟩,
    ?_, ?_, ?_⟩
  · intro S hs hsize
    refine ⟨Finset.empty_subset _, ?_⟩
    simpa using (hbd.1 S hs).1 hsize
  · have hh : Card (p.subset ∪ W) = Card p.subset + Card W := by
      unfold Card
      exact_mod_cast Finset.card_union_of_disjoint
        ((Finset.sdiff_disjoint : Disjoint (R \ p.subset) p.subset).mono_left hW).symm
    change Card (p.subset ∪ W) ≤ _
    rw [hh]
    linarith [hbd.2.1]
  · exact Nat.add_le_add_right (Finset.card_le_card Finset.sdiff_subset) 1

private theorem upper_branch_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n}
    {a H r : ℝ} (ha : 0 < a) (hH : 0 ≤ H) (hr : 0 < r)
    (bd : PairBounds f R (4*a) H) (p : Pivot n)
    (hp : ApproxAt (penalty f a p.center) R (a*r^2) p.subset) :
    let out := (queryUpperBranch R a ((5*H+2*a)*r) p).run f
    let c := out.1
    c.Admissible R ∧
    (∀ S, ApproxAt f R 0 S → p.center-r ≤ Card S → c.Covers S) ∧
    Card c.free ≤ Card R - Card p.subset + (5*H/a+3)*r+1 ∧ out.2 ≤ R.card+1 := by
  let θ := (5*H+2*a)*r
  let W := Removals (penalty f a p.center) p.subset θ
  let D := p.subset \ W
  have hsc : (scanLower p.subset a p.center ((5*H+2*a)*r)).run f = (D,p.subset.card+1) :=
    (split_query_cost f R p.subset a p.center θ).2
  have hbd := split_restriction ha hH hr bd hp
  have hW : W ⊆ p.subset := Finset.filter_subset _ _
  have hD : D ⊆ R := Finset.sdiff_subset.trans hp.1
  have hd : D ∪ (R \ D) = R := by
    rw [Finset.union_comm]
    exact Finset.sdiff_union_of_subset hD
  simp only [queryUpperBranch, run_bind, OracleProgram.run, hsc, Nat.zero_add, Prod.fst, Prod.snd]
  change (Branch.mk D (R \ D)).Admissible R ∧ _ ∧ _ ∧ _
  refine ⟨⟨Finset.sdiff_disjoint.symm, by rw [hd]⟩, ?_, ?_, ?_⟩
  · intro S hs hsize
    exact ⟨(hbd.1 S hs).2 hsize, by simpa only [hd] using hs.1⟩
  · change Card (R \ D) ≤ _
    linarith [card_diff_add hD, card_diff_add hW, hbd.2.2]
  · exact Nat.add_le_add_right (Finset.card_le_card hp.1) 1

private theorem one_plan_good {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {c : Branch n}
    {bump : ℝ} (hb : 0 ≤ bump) (ha : c.Admissible R) (hs : Card c.free ≤ (4/5:ℝ)*Card R)
    (hc : ∀ S, ApproxAt f R 0 S → c.Covers S) : RestrictsMin f R (.one c) bump := by
  unfold RestrictsMin
  refine ⟨?_, ?_, ?_⟩
  · intro d hd
    have he : d = c := by simpa [BranchPlan.list] using hd
    rw [he]; exact ⟨ha,hs⟩
  · intro S hS; exact ⟨c,by simp [BranchPlan.list],hc S hS⟩
  · change Card c.free ≤ Card R + bump
    linarith [card_nonneg' R]

private theorem two_plan_good {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {c d : Branch n}
    {bump : ℝ} (hc : c.Admissible R) (hd : d.Admissible R)
    (h1 : Card c.free ≤ (4/5:ℝ)*Card R) (h2 : Card d.free ≤ (4/5:ℝ)*Card R)
    (hs : ∀ S, ApproxAt f R 0 S → c.Covers S ∨ d.Covers S)
    (h : Card c.free + Card d.free ≤ Card R + bump) :
    RestrictsMin f R (.two c d) bump := by
  unfold RestrictsMin
  refine ⟨?_, ?_, h⟩
  · intro q hq
    rcases (show q = c ∨ q = d by simpa [BranchPlan.list] using hq) with rfl | rfl
    · exact ⟨hc,h1⟩
    · exact ⟨hd,h2⟩
  · intro S hS
    rcases hs S hS with hS | hS
    · exact ⟨c,by simp [BranchPlan.list],hS⟩
    · exact ⟨d,by simp [BranchPlan.list],hS⟩

private theorem overlap_identity {n : ℕ} (R : Sets n) {K J L : ℕ} (hL : 0 < L)
    (hJ : J = 128*(5*K+3)*L) :
    (5*(K:ℝ)+3)*radius R J = Card R/(128*(L:ℝ)) := by
  have hL' : 0 < (L:ℝ) := by positivity
  have hK' : 0 < 5*(K:ℝ)+3 := by positivity
  have he : (J:ℝ) = 128*(5*(K:ℝ)+3)*(L:ℝ) := by exact_mod_cast hJ
  rw [radius, he]
  field_simp [ne_of_gt hL', ne_of_gt hK']

private theorem shrink_bound (m l : ℝ) (hm : 9 ≤ m) (hl : 1 ≤ l) :
    2*m/3 + m/(128*l)+1 ≤ (4/5:ℝ)*m := by
  have h0 : 0 < 128*l := by positivity
  have hp : m/(128*l) ≤ m/128 := (div_le_iff₀ h0).mpr (by
    have hn := mul_nonneg (show 0 ≤ m by linarith) (show 0 ≤ l-1 by linarith)
    nlinarith)
  linarith

private theorem planSplit_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {a : ℝ}
    {K J L b : ℕ} (ha : 0 < a) (hK : 0 < K) (hL : 0 < L)
    (hj : J = 128*(5*K+3)*L) (hbit : J ≤ 2^b)
    (hm : 8 < R.card) (bd : PairBounds f R (4*a) (a*K)) :
    let ret := (planSplit R a K J b).run f
    RestrictsMin f R ret.1 (2*(Card R/(128*(L:ℝ))+1)) ∧ ret.2 ≤ splitCost R.card K J b := by
  let m := Card R
  let H := a*(K:ℝ)
  let r := radius R J
  let δ := m/(128*(L:ℝ))+1
  let θ := (5*H+2*a)*r
  let A := approxCost R.card K J
  have hm' : 0 < R.card := by omega
  have hm9 : 9 ≤ m := by unfold m Card; exact_mod_cast (show 9 ≤ R.card by omega)
  have hL1 : 1 ≤ (L:ℝ) := by exact_mod_cast hL
  have hJ : 0 < J := by rw [hj]; positivity
  have hJr : 0 < (J:ℝ) := by positivity
  have hH : 0 ≤ H := by unfold H; positivity
  have hr : 0 < r := radius_pos hm' hJ
  have hδ : 0 ≤ δ := by unfold δ m Card; positivity
  have hs : 2*m/3+δ ≤ (4/5:ℝ)*m := by
    dsimp only [δ]
    linarith [shrink_bound m (L:ℝ) hm9 hL1]
  have hc : (5*H/a+3)*r+1 = δ := by
    have hEq : 5*H/a = 5*(K:ℝ) := by unfold H; field_simp
    rw [hEq, overlap_identity R hL hj]
  have hlr : m-0 ≤ r*(2:ℝ)^b := by
    have hw : (J:ℝ) ≤ (2:ℝ)^b := by exact_mod_cast hbit
    have h₁ : r*(J:ℝ) = m := by dsimp [r,radius,m]; field_simp
    rw [sub_zero,← h₁]
    exact mul_le_mul_of_nonneg_left hw hr.le
  let P := ((centeredApprox R a K J 0).run f).1
  let Q := ((centeredApprox R a K J m).run f).1
  have hP := reformulated_approx ha hm' hK hJ bd 0
  have hQ := reformulated_approx ha hm' hK hJ bd m
  simp only [planSplit, run_bind, hP.2]
  by_cases hpSize : R.card ≤ 3*P.card
  · have hpp : R.card ≤ 3*((centeredApprox R a K J 0).run f).1.card := hpSize
    simp only [hpp, ite_true, run_bind, OracleProgram.run, Nat.zero_add]
    have h₁ : m ≤ 3*Card P := by unfold m Card; exact_mod_cast hpSize
    have hh := upper_branch_spec ha hH hr bd (⟨0,P⟩ : Pivot n) hP.1
    refine ⟨one_plan_good (by positivity) hh.1 ?_ ?_, ?_⟩
    · linarith [hh.2.2.1]
    · intro S hS
      apply hh.2.1 S hS
      simpa using (show -r ≤ Card S by linarith [card_nonneg' S])
    · have hn := hh.2.2.2
      change ((queryUpperBranch R a ((5*H+2*a)*r) (⟨0,P⟩ : Pivot n)).run f).2 + A ≤
        (b+2)*A+2*R.card+2
      rw [Nat.add_mul]
      omega
  · have hpLt : 3*P.card < R.card := by omega
    have hpp : ¬ R.card ≤ 3*((centeredApprox R a K J 0).run f).1.card := hpSize
    have hqq : ((centeredApprox R a K J (Card R)).run f).2 = A := hQ.2
    simp only [hpp, ite_false, run_bind, hqq]
    by_cases hqSize : 3*Q.card ≤ 2*R.card
    · have hqn : 3*((centeredApprox R a K J (Card R)).run f).1.card ≤ 2*R.card := hqSize
      simp only [hqn, ite_true, run_bind, OracleProgram.run, Nat.zero_add]
      have h₁ : 3*Card Q ≤ 2*m := by unfold m Card; exact_mod_cast hqSize
      have hh := lower_branch_spec ha hH hr bd (⟨m,Q⟩ : Pivot n) hQ.1
      refine ⟨one_plan_good (by positivity) hh.1 ?_ ?_, ?_⟩
      · linarith [hh.2.2.1]
      · intro S hS
        apply hh.2.1 S hS
        exact (card_mono' hS.1).trans (by linarith)
      · have hn := hh.2.2.2
        change ((queryLowerBranch R a ((5*H+2*a)*r) (⟨m,Q⟩ : Pivot n)).run f).2 + A + A ≤
          (b+2)*A+2*R.card+2
        rw [Nat.add_mul]
        omega
    · have hqn : ¬ 3*((centeredApprox R a K J (Card R)).run f).1.card ≤ 2*R.card := hqSize
      simp only [hqn, ite_false, run_bind, OracleProgram.run, Nat.zero_add]
      let ret := (searchBracket R a K J b (⟨0,P⟩ : Pivot n) (⟨m,Q⟩ : Pivot n)).run f
      let p := ret.1.1
      let q := ret.1.2
      have hqLt : 2*R.card < 3*Q.card := by omega
      obtain ⟨h1,h2,h3,h4,h5,h6,h7⟩ :=
        searchBracket_spec ha hm' hK hJ bd b (⟨0,P⟩ : Pivot n) (⟨m,Q⟩ : Pivot n)
          hP.1 hQ.1 hpLt hqLt (card_nonneg' R) hlr
      have hc1 := lower_branch_spec ha hH hr bd p h1
      have hc2 := upper_branch_spec ha hH hr bd q h2
      have hpc : 3*Card p.subset ≤ 2*m := by unfold m Card; exact_mod_cast h3
      have hqc : m ≤ 3*Card q.subset := by unfold m Card; exact_mod_cast h4
      have hpq : Card p.subset ≤ Card q.subset := by unfold Card; exact_mod_cast h5
      refine ⟨two_plan_good hc1.1 hc2.1 ?_ ?_ ?_ ?_, ?_⟩
      · linarith [hc1.2.2.1]
      · linarith [hc2.2.2.1]
      · intro S hS
        by_cases hz : Card S ≤ q.center
        · left
          apply hc1.2.1 S hS
          change q.center-p.center ≤ r at h6
          linarith
        · right
          apply hc2.2.1 S hS
          linarith
      · linarith [hc1.2.2.1, hc2.2.2.1]
      · have hm1 := hc1.2.2.2
        have hm2 := hc2.2.2.2
        change ret.2 ≤ b*A at h7
        change ((queryUpperBranch R a ((5*H+2*a)*r) q).run f).2 +
          ((queryLowerBranch R a ((5*H+2*a)*r) p).run f).2 +
          ret.2 + A + A ≤ (b+2)*A+2*R.card+2
        rw [Nat.add_mul]
        omega

private theorem shifted_pairs {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {c : Branch n} {lo hi : ℝ}
    (hc : c.Admissible R) (h : PairBounds f R lo hi) :
    PairBounds (fun A => f (c.fixed ∪ A)) c.free lo hi := by
  intro A i j hA hi hj hiA hjA hne
  have hiF : i ∉ c.fixed := fun hp => Finset.disjoint_left.mp hc.1 hp hi
  have hjF : j ∉ c.fixed := fun hp => Finset.disjoint_left.mp hc.1 hp hj
  have hsub : c.fixed ∪ A ⊆ R := (Finset.union_subset_union (fun _ h => h) hA).trans hc.2
  have h₁ : ∀ x X, c.fixed ∪ insert x X = insert x (c.fixed ∪ X) := by
    intro x X
    ext y
    simp <;> tauto
  have hb := h (c.fixed ∪ A) i j (hsub) (hc.2 (Finset.mem_union_right _ hi))
    (hc.2 (Finset.mem_union_right _ hj)) (by simp [hiF,hiA]) (by simp [hjF,hjA]) hne
  simpa only [marginal,h₁] using hb

private theorem runBranch_compat {n : ℕ} (f : Sets n → ℝ) (c : Branch n)
    (p : OracleProgram n (Witness n)) :
    let out := p.run (fun X => f (c.fixed ∪ X))
    (runBranch c p).run f = ((c.fixed ∪ out.1.1,out.1.2),out.2) := by
  simp only [runBranch, run_bind, run_rebase, OracleProgram.run, Nat.zero_add]

private theorem branch_witness {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {c : Branch n} {w : Witness n}
    (hc : c.Admissible R)
    (hm : ApproxAt (fun X => f (c.fixed ∪ X)) c.free 0 w.1)
    (hv : w.2 = f (c.fixed ∪ w.1)) :
    c.fixed ∪ w.1 ⊆ R ∧ w.2 = f (c.fixed ∪ w.1) ∧
      (∀ S, c.Covers S → w.2 ≤ f S) := by
  refine ⟨(Finset.union_subset_union (fun _ h => h) hm.1).trans hc.2, hv, ?_⟩
  intro S hs
  have hg : S \ c.fixed ⊆ c.free := by
    intro i hi
    obtain ⟨hS,hiF⟩ := Finset.mem_sdiff.mp hi
    exact (Finset.mem_union.mp (hs.2 hS)).resolve_left hiF
  have he : c.fixed ∪ (S \ c.fixed) = S := by
    rw [Finset.union_comm]
    exact Finset.sdiff_union_of_subset hs.1
  simpa [hv,he] using hm.2 (S \ c.fixed) hg

private theorem weight_nonneg {n : ℕ} (R : Sets n) : 0 ≤ innerWeight R := by
  unfold innerWeight
  split
  · exact le_rfl
  · have h : 2 ≤ Card R := by unfold Card; exact_mod_cast (show 2 ≤ R.card by omega)
    linarith

private theorem grown_at_least_one (L : ℕ) : 1 ≤ growth L := by
  unfold growth
  exact le_add_of_nonneg_right (by positivity)

private theorem child_charge {n : ℕ} {R U : Sets n} (hm : 8 < R.card)
    (hs : Card U ≤ (4/5:ℝ)*Card R) :
    innerWeight U ≤ innerWeight R := by
  by_cases hu : U.card ≤ 8
  · simpa [innerWeight,hu] using weight_nonneg R
  · simp only [innerWeight, hu, not_le_of_gt hm, ite_false]
    linarith [card_nonneg' R]

private theorem two_charge {n : ℕ} {R U V : Sets n} {L : ℕ}
    (hL : 0 < L) (hm : 8 < R.card)
    (hs : Card U ≤ (4/5:ℝ)*Card R) (ht : Card V ≤ (4/5:ℝ)*Card R)
    (hd : Card U + Card V ≤ Card R + 2*(Card R/(128*(L:ℝ))+1)) :
    innerWeight U + innerWeight V ≤ growth L * innerWeight R := by
  have hg := mul_le_mul_of_nonneg_right (grown_at_least_one L) (weight_nonneg R)
  rw [one_mul] at hg
  by_cases hu : U.card ≤ 8
  · simp only [innerWeight, hu, ite_true, zero_add]
    exact (child_charge hm ht).trans hg
  by_cases hv : V.card ≤ 8
  · simp only [innerWeight, hv, ite_true, add_zero]
    exact (child_charge hm hs).trans hg
  have hm' : 9 ≤ Card R := by unfold Card; exact_mod_cast (show 9 ≤ R.card by omega)
  have hL' : 0 < (L:ℝ) := by positivity
  have cmp : 2*(Card R/(128*(L:ℝ))) ≤ (Card R-2) / (40*(L:ℝ)) := by
    have h0 : 2*Card R/128 ≤ (Card R-2)/40 := by linarith
    have hh := div_le_div_of_nonneg_right h0 hL'.le
    convert hh using 1 <;> field_simp <;> ring
  simp only [innerWeight, hu,hv,not_le_of_gt hm,ite_false,growth]
  have hEq : (1+1/(40*(L:ℝ)))*(Card R-2) =
      Card R-2+(Card R-2)/(40*(L:ℝ)) := by ring
  rw [hEq]
  linarith

private theorem rate_bound {m K J b : ℕ} (hm : 0 < m) :
    splitCost m K J b ≤ rate K J b*m := by
  rw [show rate K J b*m = (b+2)*((4+2*iterationCount K J)*m)+4*m by unfold rate; ring]
  unfold splitCost
  rw [show (b+2)*approxCost m K J + 2*m+2 =
    (b+2)*approxCost m K J + (2*m+2) by omega]
  apply Nat.add_le_add _ (by omega)
  apply Nat.mul_le_mul_left
  unfold approxCost
  rw [show (4+2*iterationCount K J)*m = 4*m+2*(iterationCount K J*m) by ring]
  omega

private theorem rollout (L fuel : ℕ) (A m W q : ℝ)
    (hA : 0 ≤ A) (hW : 0 ≤ W)
    (hCore : 256+q ≤ A*W)
    (h : m ≤ 512+q+A*(fuel:ℝ)*(growth L)^fuel*(growth L*W)) :
    m ≤ 256+A*W*((fuel+1:ℕ):ℝ)*(growth L)^(fuel+1) := by
  have g1 : 1 ≤ growth L := grown_at_least_one L
  have gk : 1 ≤ (growth L)^(fuel+1) := one_le_pow₀ g1
  have hrec : A*W ≤ A*W*(growth L)^(fuel+1) := le_mul_of_one_le_right (mul_nonneg hA hW) gk
  calc
    m ≤ 512+q+A*(fuel:ℝ)*(growth L)^fuel*(growth L*W) := h
    _ ≤ 256+A*W*(growth L)^(fuel+1) + A*(fuel:ℝ)*(growth L)^fuel*(growth L*W) := by linarith
    _ = _ := by push_cast; rw [pow_succ]; ring

private theorem small_leaf_bound {n : ℕ} (R : Sets n) (hr : R.card ≤ 8) :
    ((2^R.card : ℕ):ℝ) ≤ 256 := by
  have h : (2:ℕ)^R.card ≤ 2^8 := Nat.pow_le_pow_right (by decide) hr
  norm_num at h
  exact_mod_cast h

private theorem splitSolve_spec {n : ℕ} {f : Sets n → ℝ} {R : Sets n} {a : ℝ}
    {K J L b : ℕ} (ha : 0 < a) (hK : 0 < K) (hL : 0 < L)
    (hj : J = 128*(5*K+3)*L) (hbit : J ≤ 2^b)
    (fuel : ℕ) (bd : PairBounds f R (4*a) (a*K))
    (hf : Card R*(4/5:ℝ)^fuel ≤ 8) :
    let out := (splitSolve a K J b fuel R).run f
    ApproxAt f R 0 out.1.1 ∧ out.1.2 = f out.1.1 ∧ (out.2:ℝ) ≤ resource R K J b L fuel := by
  induction fuel generalizing R f with
  | zero =>
    have hR' : Card R ≤ 8 := by simpa using hf
    have hR : R.card ≤ 8 := by unfold Card at hR'; exact_mod_cast hR'
    have hl := solveLeaf_spec f R
    simp only [splitSolve, resource, innerWeight, hR, ite_true, mul_zero, zero_mul, add_zero]
    exact ⟨hl.1,hl.2.1,by rw [hl.2.2]; exact small_leaf_bound R hR⟩
  | succ fuel ih =>
    by_cases hR : R.card ≤ 8
    · have hl := solveLeaf_spec f R
      simp only [splitSolve, hR, ite_true, resource, innerWeight, mul_zero, zero_mul, add_zero]
      exact ⟨hl.1,hl.2.1,by rw [hl.2.2]; exact small_leaf_bound R hR⟩
    · have hm : 8 < R.card := lt_of_not_ge hR
      have hmp : 0 < R.card := by omega
      let ret := (planSplit R a K J b).run f
      let go := fun c : Branch n => runBranch c (splitSolve a K J b fuel c.free)
      let A := 2*(rate K J b:ℝ)+64
      let C := (rate K J b:ℝ)
      let W := innerWeight R
      let gL := growth L
      let M := A*(fuel:ℝ)*gL^fuel
      have hA : 0 ≤ A := by dsimp [A]; positivity
      have hC : 0 ≤ C := by dsimp [C]; positivity
      have hg : 1 ≤ gL := grown_at_least_one L
      have hM : 0 ≤ M := by dsimp [M]; positivity
      have hp := planSplit_spec ha hK hL hj hbit hm bd
      have hqc : (ret.2:ℝ) ≤ C*Card R := by
        have hh : ret.2 ≤ rate K J b * R.card := hp.2.trans (rate_bound hmp)
        unfold C Card
        exact_mod_cast hh
      have h9 : 9 ≤ Card R := by unfold Card; exact_mod_cast (show 9 ≤ R.card by omega)
      have hCore : 256+C*Card R ≤ A*W := by
        dsimp [A,C,W]
        rw [innerWeight,if_neg hR]
        nlinarith [mul_nonneg hC (show 0 ≤ Card R-4 by linarith)]
      have hgo (c : Branch n) (hc : c.Admissible R) (hs : Card c.free ≤ (4/5:ℝ)*Card R) :
          let z := (go c).run f
          z.1.1 ⊆ R ∧ z.1.2 = f z.1.1 ∧ (∀ S, c.Covers S → z.1.2 ≤ f S) ∧
            (z.2:ℝ) ≤ 256+M*innerWeight c.free := by
        have hb : Card c.free*(4/5:ℝ)^fuel ≤ 8 := by
          calc
            _ ≤ (4/5:ℝ)*Card R*(4/5:ℝ)^fuel :=
              mul_le_mul_of_nonneg_right hs (by positivity)
            _ = Card R*(4/5:ℝ)^(fuel+1) := by rw [pow_succ]; ring
            _ ≤ _ := hf
        have he := ih (shifted_pairs hc bd) hb
        unfold go
        rw [runBranch_compat]
        have hw := branch_witness hc he.1 he.2.1
        refine ⟨hw.1,hw.2.1,hw.2.2,?_⟩
        have hecost := he.2.2
        unfold resource at hecost
        dsimp [M, A, gL]
        linarith only [hecost]
      obtain ⟨S,hS⟩ := finite_min f R
      have hplan : RestrictsMin f R ret.1 (2*(Card R/(128*(L:ℝ))+1)) := hp.1
      simp only [splitSolve, hR, ite_false, run_bind]
      change let z := (ret.1.execute go).run f
        ApproxAt f R 0 z.1.1 ∧ z.1.2 = f z.1.1 ∧
          ((z.2+ret.2:ℕ):ℝ) ≤ resource R K J b L (fuel+1)
      cases hc : ret.1 with
      | one c =>
        rw [hc] at hplan
        obtain ⟨hC1,hC2⟩ := hplan.1 c (by simp [BranchPlan.list])
        obtain ⟨hw1,hw2,hw3,hw4⟩ := hgo c hC1 hC2
        obtain ⟨p,hp1,hp2⟩ := hplan.2.1 S hS
        have hp3 : p = c := by simpa [BranchPlan.list] using hp1
        have hbest := hw3 S (hp3 ▸ hp2)
        simp only [BranchPlan.execute]
        refine ⟨⟨hw1,?_⟩,hw2,?_⟩
        · intro U hu
          rw [← hw2]
          exact hbest.trans (hS.2 U hu)
        · unfold resource
          apply rollout L fuel A _ W (C*Card R) hA (weight_nonneg R) hCore
          have hbound : innerWeight c.free ≤ gL * W :=
            (child_charge hm hC2).trans
            (by simpa using mul_le_mul_of_nonneg_right hg (weight_nonneg R))
          have hb := mul_le_mul_of_nonneg_left hbound hM
          push_cast
          linarith only [hw4, hqc, hb]
      | two c d =>
        rw [hc] at hplan
        obtain ⟨hC1,hC2⟩ := hplan.1 c (by simp [BranchPlan.list])
        obtain ⟨hD1,hD2⟩ := hplan.1 d (by simp [BranchPlan.list])
        let wc := ((go c).run f).1
        let wd := ((go d).run f).1
        obtain ⟨hw1,hw2,hw3,hw4⟩ := hgo c hC1 hC2
        obtain ⟨hz1,hz2,hz3,hz4⟩ := hgo d hD1 hD2
        obtain ⟨p,hp1,hp2⟩ := hplan.2.1 S hS
        have hx : (better wc wd).1 ⊆ R ∧ (better wc wd).2 = f (better wc wd).1 := by
          rcases better_mem wc wd with hh | hh
          · rw [hh]; exact ⟨hw1,hw2⟩
          · rw [hh]; exact ⟨hz1,hz2⟩
        have hy : (better wc wd).2 ≤ f S := by
          rw [better_val]
          rcases (show p = c ∨ p = d by simpa [BranchPlan.list] using hp1) with rfl | rfl
          · exact (min_le_left _ _).trans (hw3 S hp2)
          · exact (min_le_right _ _).trans (hz3 S hp2)
        simp only [BranchPlan.execute, run_bind, OracleProgram.run, Nat.zero_add, Prod.fst, Prod.snd]
        refine ⟨⟨hx.1,?_⟩,hx.2,?_⟩
        · intro U hu
          rw [← hx.2]
          exact hy.trans (hS.2 U hu)
        · unfold resource
          apply rollout L fuel A _ W (C*Card R) hA (weight_nonneg R) hCore
          have hbound := two_charge hL hm hC2 hD2 hplan.2.2
          have hb := mul_le_mul_of_nonneg_left hbound hM
          push_cast
          linarith only [hw4, hz4, hqc, hb]

private theorem calibration {n κ : ℕ} (hn : 2 ≤ n) (hk : 1 ≤ κ) (f : Sets n → ℝ)
    {d : ℝ} (hd : 0 < d) (hb : PairBounds f Finset.univ d ((κ:ℝ)*d)) (i : Fin n) :
    let s := (f {i}-f ∅-f Finset.univ+f (Finset.univ.erase i))/((n:ℝ)-1)
    let a := s/(4*(κ:ℝ))
    0 < a ∧ PairBounds f Finset.univ (4*a) (a*ratio κ) := by
  let U : Sets n := Finset.univ
  let s := (f {i}-f ∅-f U+f (U.erase i))/((n:ℝ)-1)
  let a := s/(4*(κ:ℝ))
  have hn' : (2:ℝ) ≤ n := by exact_mod_cast hn
  have hm : 0 < (n:ℝ)-1 := by linarith
  have hκ : 0 < (κ:ℝ) := by exact_mod_cast hk
  have hc : Card (U.erase i \ ∅) = (n:ℝ)-1 := by
    have ht : (U.erase i).card = n-1 := by
      rw [Finset.card_erase_of_mem (show i ∈ U by simp [U])]
      simp [U]
    simp only [Finset.sdiff_empty, Card, ht]
    rw [Nat.cast_sub (by omega : 1 ≤ n), Nat.cast_one]
  have hΔ := drift_of_pairs hb ∅ (U.erase i) i (Finset.empty_subset _) (Finset.erase_subset _ _)
    (Finset.mem_univ _) (Finset.notMem_erase _ _)
  rw [hc] at hΔ
  unfold marginal at hΔ
  have hI : i ∈ U := Finset.mem_univ _
  rw [Finset.insert_erase hI] at hΔ
  simp only [Finset.insert_empty] at hΔ
  have hl : d ≤ s := by
    apply (le_div_iff₀ hm).2
    linarith only [hΔ.1]
  have hu : s ≤ (κ:ℝ)*d := by
    apply (div_le_iff₀ hm).2
    linarith [hΔ.2]
  have hpa : 0 < a := div_pos (hd.trans_le hl) (by positivity)
  have h1 : 4*a ≤ d := by
    dsimp only [a]
    rw [show 4*(s/(4*(κ:ℝ))) = s/(κ:ℝ) by ring]
    exact (div_le_iff₀ hκ).2 (by simpa [mul_comm] using hu)
  have h2 : (κ:ℝ)*d ≤ a*(ratio κ:ℝ) := by
    have he : a*(ratio κ:ℝ) = (κ:ℝ)*s := by
      unfold ratio a
      push_cast
      field_simp [ne_of_gt hκ]
    rw [he]
    exact mul_le_mul_of_nonneg_left hl hκ.le
  refine ⟨hpa, ?_⟩
  intro A j k hA hj hk' hnj hnk hne
  have hp := hb A j k hA hj hk' hnj hnk hne
  exact ⟨h1.trans hp.1,hp.2.trans h2⟩

private theorem growth_power_bound {L : ℕ} (hL : 0 < L) :
    (growth L)^(4*L) ≤ (10/9:ℝ) := by
  let s : ℝ := 1/(40*(L:ℝ))
  have hs : 0 ≤ s := by unfold s; positivity
  have aux (t : ℕ) : (1+s)^t * (1-(t:ℝ)*s) ≤ 1 := by
    induction t with
    | zero => simp
    | succ t ih =>
      have h0 : 0 ≤ (1+s)^t * ((t:ℝ)+1)*s^2 := by positivity
      calc
        _ = (1+s)^t * (1-(t:ℝ)*s) - (1+s)^t*((t:ℝ)+1)*s^2 := by
          rw [pow_succ]; push_cast; ring
        _ ≤ 1 := by linarith
  have h := aux (4*L)
  have hr : (1:ℝ)-((4*L:ℕ):ℝ)*s = 9/10 := by
    dsimp [s]
    push_cast
    have hp : 0 < (L:ℝ) := by positivity
    field_simp [ne_of_gt hp]
    <;> ring
  rw [hr] at h
  change (1+s)^(4*L) ≤ (10/9:ℝ)
  linarith

private theorem initial_width (n : ℕ) :
    Card (Finset.univ : Sets n)*(4/5:ℝ)^(4*levels n) ≤ 8 := by
  let L := levels n
  have ht : n < (2:ℕ)^L := by
    simpa [L,levels,Nat.log2_eq_log_two] using Nat.lt_pow_succ_log_self (by decide : 1 < 2) n
  have hr : (n:ℝ) ≤ (2:ℝ)^L := by exact_mod_cast ht.le
  have hs : ((4/5:ℝ)^4)^L ≤ ((1/2:ℝ))^L := by
    gcongr <;> norm_num
  have hval : (n:ℝ)*((1/2:ℝ)^L) ≤ 1 := by
    have hh := mul_le_mul_of_nonneg_right hr (by positivity : 0 ≤ (1/2:ℝ)^L)
    rw [← mul_pow] at hh
    norm_num at hh
    exact hh
  have he : Card (Finset.univ : Sets n) = (n:ℝ) := by simp [Card]
  rw [he,pow_mul]
  exact (mul_le_mul_of_nonneg_left hs (by positivity)).trans (hval.trans (by norm_num))

--! claim
/-- Exact SFM with uniformly bounded positive elementary interaction ratio.
    The program receives n, κ, and only the values at its queried subsets. -/
theorem cardinality_split_exact (n κ : ℕ) (hn : 2 ≤ n) (hk : 1 ≤ κ)
    (f : Sets n → ℝ) (promise : ∃ d : ℝ, 0 < d ∧ PairBounds f Finset.univ d ((κ:ℝ)*d)) :
    let out := (calibratedSolve n κ hn).run f
    IsSubmodular f ∧ (∀ S, f out.1.1 ≤ f S) ∧ out.1.2 = f out.1.1 ∧
    out.2 ≤ provedBudget n κ := by
--! admitted
  obtain ⟨d,hd,hp⟩ := promise
  let U : Sets n := Finset.univ
  let i : Fin n := ⟨0, by omega⟩
  let s := (f {i}-f ∅-f U+f (U.erase i))/((n:ℝ)-1)
  let a := s/(4*(κ:ℝ))
  let L := levels n
  let K := ratio κ
  let J := granularity n κ
  let b := bisections n κ
  let C := (rate K J b:ℝ)
  let ret := (splitSolve a K J b (4*L) U).run f
  have ⟨ha, hcal⟩ := calibration hn hk f hd hp i
  have hK : 0 < K := by unfold K ratio; positivity
  have hL : 0 < L := by unfold L levels; omega
  have hj : J = 128*(5*K+3)*L := rfl
  have hbit : J ≤ (2:ℕ)^b := Nat.le_pow_clog (by decide) J
  have hg := splitSolve_spec ha hK hL hj hbit (4*L) hcal (initial_width n)
  simp only [calibratedSolve, run_bind, ask, OracleProgram.run, Prod.fst, Prod.snd]
  change IsSubmodular f ∧ (∀ S, f ret.1.1 ≤ f S) ∧ ret.1.2 = f ret.1.1 ∧
    ret.2+1+1+1+1 ≤ provedBudget n κ
  refine ⟨?_, ?_, hg.2.1, ?_⟩
  · intro A B
    have h := drift_uncrossing (drift_of_pairs hp) (Finset.subset_univ A) (Finset.subset_univ B)
    have h0 : 0 ≤ d*Card (B \ A)*Card (A \ B) :=
      mul_nonneg (mul_nonneg hd.le (card_nonneg' _)) (card_nonneg' _)
    linarith
  · intro S
    simpa using hg.1.2 S (Finset.subset_univ S)
  · have hRes : (ret.2:ℝ) ≤ resource U K J b L (4*L) := hg.2.2
    have hw0 : 0 ≤ innerWeight U := weight_nonneg _
    have hM : Card U = (n:ℝ) := by simp [U,Card]
    have hw : innerWeight U ≤ (n:ℝ) := by
      unfold innerWeight
      split <;> linarith [show 0 ≤ (n:ℝ) by positivity]
    have hc : 0 ≤ C := by dsimp [C]; positivity
    have hl : 0 ≤ (L:ℝ) := by positivity
    have hgp := growth_power_bound hL
    have hgp0 : 0 ≤ (growth L)^(4*L) :=
      pow_nonneg (zero_le_one.trans (grown_at_least_one L)) _
    have h1 : resource U K J b L (4*L) ≤
        256+(2*C+64)*(n:ℝ)*(4*(L:ℝ))*(10/9:ℝ) := by
      unfold resource
      push_cast
      gcongr
    have h2 : 256+(2*C+64)*(n:ℝ)*(4*(L:ℝ))*(10/9:ℝ) ≤
        12*(n:ℝ)*(L:ℝ)*C + 256*(2*(n:ℝ)*(L:ℝ)+1) := by
      nlinarith only [mul_nonneg (show 0 ≤ (n:ℝ)*(L:ℝ) by positivity) hc,
        show 0 ≤ (n:ℝ)*(L:ℝ) by positivity]
    have h3 : (ret.2:ℝ) ≤ 12*(n:ℝ)*(L:ℝ)*C + 256*(2*(n:ℝ)*(L:ℝ)+1) :=
      hRes.trans (h1.trans h2)
    have h4 : ret.2 ≤ 12*n*L*rate K J b + 256*(2*n*L+1) := by
      unfold C at h3
      exact_mod_cast h3
    change ret.2+1+1+1+1 ≤ 4+12*n*L*rate K J b+256*(2*n*L+1)
    omega

--! common
end SFM
--! off
