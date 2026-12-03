import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.Sort
import Mathlib.Data.Nat.Log
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic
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
/-- The deterministic projected-prefix program approximates any set function with bounded
    nonnegative marginal drops, without a bound on its modular part. -/
theorem approximation_queries {n : ℕ} {f : Sets n → ℝ} {R : Sets n}
    {lo H η d : ℝ} (T : ℕ) (dr : DriftBounds f R lo H)
    (hlo : 0 ≤ lo) (hH : 0 ≤ H) (hη : 0 < η) (hT : 0 < T)
    (hstep : η * (H^2*(Card R)^3) ≤ d)
    (hsteps : Card R ≤ (T:ℝ)*η*d) :
    let out := (approximate R η T).run f
    ApproxAt f R d out.1.1 ∧ out.1.2 = f out.1.1 ∧ out.2 = 2+2*R.card+T*R.card := by
  sorry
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
  sorry
/-- The restrictions use exactly one base query and one query for each tested toggle. -/
theorem split_query_cost {n : ℕ} (f : Sets n → ℝ) (R P : Sets n) (a t θ : ℝ) :
    (scanUpper R P a t θ).run f =
        (P ∪ Additions (penalty f a t) R P θ, (R \ P).card + 1) ∧
    (scanLower P a t θ).run f =
        (P \ Removals (penalty f a t) P θ, P.card + 1) := by
  sorry
/-- Exact SFM with uniformly bounded positive elementary interaction ratio.
    The program receives n, κ, and only the values at its queried subsets. -/
theorem cardinality_split_exact (n κ : ℕ) (hn : 2 ≤ n) (hk : 1 ≤ κ)
    (f : Sets n → ℝ) (promise : ∃ d : ℝ, 0 < d ∧ PairBounds f Finset.univ d ((κ:ℝ)*d)) :
    let out := (calibratedSolve n κ hn).run f
    IsSubmodular f ∧ (∀ S, f out.1.1 ≤ f S) ∧ out.1.2 = f out.1.1 ∧
    out.2 ≤ provedBudget n κ := by
  sorry
end SFM
