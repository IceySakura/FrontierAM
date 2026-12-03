import Mathlib

namespace MCO

open Set
open scoped InnerProductSpace

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev Bits (m : ℕ) := Fin m → Bool

def ball (d : ℕ) (r : ℝ) : Set (Vec d) := {x | ‖x‖ ≤ r}

def Supports {d : ℕ} (D : Set (Vec d)) (f : Vec d → ℝ) (x g : Vec d) : Prop :=
  ∀ y ∈ D, f x + ⟪g, y - x⟫_ℝ ≤ f y

def LPOn {d : ℕ} (D : Set (Vec d)) (f : Vec d → ℝ) : Prop :=
  ∀ x ∈ D, ∀ y ∈ D, |f x - f y| ≤ ‖x - y‖

structure Alg (d m T : ℕ) where
  query : Fin T → Bits m → Vec d
  update : Fin T → Bits m → ℝ → Vec d → Bits m
  out : Bits m → Vec d

def Alg.run {d m T : ℕ} (A : Alg d m T) (f : Vec d → ℝ) (g : Vec d → Vec d) :
    ℕ → Bits m
  | 0 => fun _ => false
  | t+1 =>
    if h : t < T then
      let s := A.run f g t
      let x := A.query ⟨t,h⟩ s
      A.update ⟨t,h⟩ s (f x) (g x)
    else A.run f g t

def Alg.solve {d m T : ℕ} (A : Alg d m T) (f : Vec d → ℝ) (g : Vec d → Vec d) :
    Vec d := A.out (A.run f g T)

def BoundedAlg {d m T : ℕ} (A : Alg d m T) : Prop :=
  (∀ t s, A.query t s ∈ ball d 1) ∧ ∀ s, A.out s ∈ ball d 1

def BallOracle {d : ℕ} (f : Vec d → ℝ) (g : Vec d → Vec d) : Prop :=
  ConvexOn ℝ (ball d 1) f ∧ LPOn (ball d 1) f ∧ |f 0| ≤ 1 ∧
    ∀ x ∈ ball d 1, ‖g x‖ ≤ 1 ∧ Supports (ball d 1) f x (g x)

def RawBallOracle {d : ℕ} (f : Vec d → ℝ) (g : Vec d → Vec d) : Prop :=
  ConvexOn ℝ (ball d 1) f ∧ LPOn (ball d 1) f ∧
    ∀ x ∈ ball d 1, ‖g x‖ ≤ 1 ∧ Supports (ball d 1) f x (g x)

def GlobalSC {d : ℕ} (μ : ℝ) (F : Vec d → ℝ) : Prop :=
  ConvexOn ℝ univ F ∧ LPOn univ F ∧
    ConvexOn ℝ (ball d 1) (fun x => F x - μ/2 * ‖x‖^2) ∧
    ∃ z ∈ ball d 1, ∀ x, F z ≤ F x

def SolvesSC {d m T : ℕ} (A : Alg d m T) (μ η : ℝ) : Prop :=
  ∀ (F : Vec d → ℝ) (G : Vec d → Vec d), GlobalSC μ F →
    (∀ x, Supports univ F x (G x)) → ∀ z, F (A.solve F G) ≤ F z + η

/-- A hard oracle may supply a good comparison point in a smaller ball.
The point need not be a minimizer. -/
def BallHardAt (d m T : ℕ) (R δ : ℝ) : Prop :=
  ∀ A : Alg d m T, BoundedAlg A →
    ∃ f g z, BallOracle f g ∧ z ∈ ball d R ∧ f z + δ < f (A.solve f g)

def RawBallHardAt (d m T : ℕ) (R δ : ℝ) : Prop :=
  ∀ A : Alg d m T, BoundedAlg A →
    ∃ f g z, RawBallOracle f g ∧ z ∈ ball d R ∧ f z + δ < f (A.solve f g)

noncomputable section

def scale {d : ℕ} (r : ℝ) (x : Vec d) : ℝ := max r ‖x‖

def clip {d : ℕ} (r : ℝ) (x : Vec d) : Vec d := (scale r x)⁻¹ • x

def normal {d : ℕ} (r : ℝ) (x : Vec d) : Vec d :=
  if ‖x‖ ≤ r then 0 else clip r x

def huber {d : ℕ} (x : Vec d) : ℝ :=
  if ‖x‖ ≤ 1 then ‖x‖^2 / 2 else ‖x‖ - 1/2

def perspectiveReply {d : ℕ} (r μ : ℝ) (x : Vec d) (v : ℝ) (g : Vec d) :
    ℝ × Vec d :=
  ((scale r x * (v+4) - 4*r)/16 + μ * huber x,
    (1/16 : ℝ) • (g + (v+4-⟪g, clip r x⟫_ℝ) • normal r x) + μ • clip 1 x)

def liftVal {d : ℕ} (r μ : ℝ) (f : Vec d → ℝ) (x : Vec d) : ℝ :=
  (perspectiveReply r μ x (f (clip r x)) 0).1

def liftGrad {d : ℕ} (r μ : ℝ) (f : Vec d → ℝ) (g : Vec d → Vec d) (x : Vec d) : Vec d :=
  (perspectiveReply r μ x (f (clip r x)) (g (clip r x))).2

def simulate {d m T : ℕ} (A : Alg d m T) (r μ : ℝ) : Alg d m T where
  query t s := clip r (A.query t s)
  update t s v g :=
    let b := perspectiveReply r μ (A.query t s) v g
    A.update t s b.1 b.2
  out s := clip r (A.out s)

/-- Steps see their own coin input, not the tape. The transfer applies in
particular when the law of the tape is a product law. -/
structure RandomAlg (d m T : ℕ) (Coin : Type) where
  query : Fin T → Bits m → Coin → Vec d
  update : Fin T → Bits m → Coin → ℝ → Vec d → Bits m
  out : Bits m → Coin → Vec d

abbrev Tape (T : ℕ) (Coin : Type) := (Fin T → Coin) × Coin

def freeze {d m T : ℕ} {Coin : Type}
    (A : RandomAlg d m T Coin) (ω : Tape T Coin) : Alg d m T where
  query t s := A.query t s (ω.1 t)
  update t s v g := A.update t s (ω.1 t) v g
  out s := A.out s ω.2

def simulateRandom {d m T : ℕ} {Coin : Type}
    (A : RandomAlg d m T Coin) (r μ : ℝ) : RandomAlg d m T Coin where
  query t s c := clip r (A.query t s c)
  update t s c v g :=
    let b := perspectiveReply r μ (A.query t s c) v g
    A.update t s c b.1 b.2
  out s c := clip r (A.out s c)

open MeasureTheory

def RandomBallHardAt {Coin : Type} [MeasurableSpace Coin] (d m T : ℕ)
    (ν : Measure (Tape T Coin)) (R δ : ℝ) (p : ENNReal) : Prop :=
  ∀ A : RandomAlg d m T Coin, (∀ ω, BoundedAlg (freeze A ω)) →
    ∃ f g z, BallOracle f g ∧ z ∈ ball d R ∧
      p < ν {ω | f z + δ < f ((freeze A ω).solve f g)}

def RandomSolvesSC {d m T : ℕ} {Coin : Type} [MeasurableSpace Coin]
    (A : RandomAlg d m T Coin) (ν : Measure (Tape T Coin))
    (μ η : ℝ) (p : ENNReal) : Prop :=
  ∀ (F : Vec d → ℝ) (G : Vec d → Vec d), GlobalSC μ F →
    (∀ x, Supports univ F x (G x)) →
    ∀ z, ν {ω | F z + η < F ((freeze A ω).solve F G)} ≤ p

def gridPhase (v : ℝ) : Bool := decide (⌊(v+2)/4⌋ % 2 = 1)

def gridOffset (b : Bool) : ℝ := if b then 4 else 0

def gridAnchor (b : Bool) (u : ℝ) : ℝ :=
  8 * (⌊(u - gridOffset b + 4)/8⌋ : ℤ) + gridOffset b

def normalizedValue {d : ℕ} (f : Vec d → ℝ) (x : Vec d) : ℝ :=
  (f x - gridAnchor (gridPhase (f 0)) (f 0))/2

def normalizedGrad {d : ℕ} (g : Vec d → Vec d) (x : Vec d) : Vec d :=
  (1/2 : ℝ) • g x

def normalizeAlg {d m T : ℕ} (A : Alg d m T) : Alg d (m+1) (T+1) where
  query t s := Fin.cases 0 (fun i => A.query i (Fin.tail s)) t
  update t s v g :=
    Fin.cases (Fin.cons (gridPhase v) (fun _ => false))
      (fun i =>
        let b := s 0
        Fin.cons b (A.update i (Fin.tail s) ((v - gridAnchor b v)/2) ((1/2 : ℝ) • g))) t
  out s := A.out (Fin.tail s)

end

end MCO
