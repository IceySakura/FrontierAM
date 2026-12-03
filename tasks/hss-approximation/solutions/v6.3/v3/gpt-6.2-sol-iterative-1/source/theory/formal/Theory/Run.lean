import Theory.Fit
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Probability.Distributions.Gaussian.Real

open scoped BigOperators Matrix
open MeasureTheory

namespace HSSApprox

abbrev Orient := Fin 2
abbrev Physical (L k : ℕ) := Fin (Size L k)
abbrev Width (k : ℕ) := Fin (pWidth k + tWidth k)
abbrev ProbeIndex (L k : ℕ) := Orient × Fin L × Physical L k × Fin (pWidth k)
abbrev CodeIndex (L k : ℕ) :=
  Orient × (Σ e : Fin L, Fin (2^(e.val+1)) × Fin (pWidth k) × Width k)
abbrev FitIndex (L k : ℕ) := Physical L k × Fin (fitWidth L k)
abbrev Draw (L k : ℕ) :=
  (ProbeIndex L k ⊕ CodeIndex L k ⊕ FitIndex L k) → ℝ

/-- The joint law is the finite product of standard real Gaussian measures. -/
noncomputable def drawing (L k : ℕ) : Measure (Draw L k) :=
  Measure.pi (fun _ => ProbabilityTheory.gaussianReal 0 1)

instance draw_probability (L k : ℕ) : IsProbabilityMeasure (drawing L k) := by
  unfold drawing
  infer_instance

def GAt {L k : ℕ} (x : Draw L k) (o : Orient) (e : Fin L) :
    RMat (Physical L k) (Fin (pWidth k)) :=
  fun i a => x (Sum.inl (o,e,i,a))

def codeAt {L k : ℕ} (x : Draw L k) (o : Orient) (e : Fin L) (b : ℕ) :
    RMat (Fin (pWidth k)) (Width k) :=
  fun i j => if hb : b < 2^(e.val+1) then x (Sum.inr (Sum.inl (o, ⟨e,⟨b,hb⟩,i,j⟩))) else 0

def fitTest {L k : ℕ} (x : Draw L k) : RMat (Physical L k) (Fin (fitWidth L k)) :=
  fun i j => x (Sum.inr (Sum.inr (i,j)))

def orientMatrix {L k : ℕ} (A : HMat L k) (o : Orient) : HMat L k :=
  if o = 0 then A else Aᵀ

/-- All columns of this matrix are fixed before any answer arrives. -/
def queryAt {L k : ℕ} (x : Draw L k) (o : Orient) (e : Fin L) :
    RMat (Physical L k) (Width k) :=
  codedInput (blockId (Size L k) (e.val+1)) (GAt x o e) (codeAt x o e)

def childFrame {L k : ℕ} (U : NestedLifts (Size L k) L k) (h b : ℕ) :
    RMat (Physical L k) (Fin (2*k)) :=
  fun i a =>
    if h = L then
      if i.val = b*(2*k) + a.val then 1 else 0
    else
      if ha : a.val < k then U.lift (h+1) (2*b) i ⟨a.val, ha⟩
      else U.lift (h+1) (2*b+1) i ⟨a.val-k, by have := a.isLt; omega⟩

def fitFrame {L k : ℕ} (V : NestedLifts (Size L k) L k) (leaf : ℕ) :
    RMat (Physical L k) (Fin (pathDim L k)) :=
  fun i a =>
    if a.val < 2*k then
      if i.val = leaf*(2*k) + a.val then 1 else 0
    else if hk : 0 < k then
      let lev := (a.val-2*k)/k+1
      let block := leaf / 2^(L-lev)
      V.lift lev (block ^^^ 1) i ⟨(a.val-2*k)%k, Nat.mod_lt _ hk⟩
    else 0

def MoorePenrose {a b : Type*} [Fintype a] [Fintype b]
    (G : RMat a b) (R : RMat b a) : Prop :=
  G*R*G = G ∧ R*G*R = R ∧ (G*R)ᵀ = G*R ∧ (R*G)ᵀ = R*G

structure BasisRun {L k : ℕ} (A : HMat L k) (x : Draw L k) (o : Orient) where
  bases : NestedLifts (Size L k) L k
  proj : TreeProjectors L k
  null : Fin L → ℕ → RMat (Width k) (Fin (tWidth k))
  transfer : Fin L → ℕ → RMat (Fin (2*k)) (Fin k)
  null_spec : ∀ e b, b < 2^(e.val+1) →
    codeAt x o e b * null e b = 0 ∧ (null e b)ᵀ * null e b = 1
  choose_frame : ∀ e b, b < 2^(e.val+1) →
    TopFrame
      ((childFrame bases (e.val+1) b)ᵀ *
        ((orientMatrix A o * queryAt x o e) * null e b)) (transfer e b)
  lift_spec : ∀ e b, b < 2^(e.val+1) →
    bases.lift (e.val+1) b = childFrame bases (e.val+1) b * transfer e b
  project_spec : ∀ e : Fin L, proj.P (e.val+1) =
    ∑ b ∈ Finset.range (2^(e.val+1)), bases.lift (e.val+1) b * (bases.lift (e.val+1) b)ᵀ

def fitDesign {L k : ℕ} (V : NestedLifts (Size L k) L k) (x : Draw L k) (b : ℕ) :
    RMat (Fin (pathDim L k)) (Fin (fitWidth L k)) :=
  (fitFrame V b)ᵀ * fitTest x

def fitRows {L k : ℕ} (A : HMat L k) (V : NestedLifts (Size L k) L k) (x : Draw L k)
    (pinv : ℕ → RMat (Fin (fitWidth L k)) (Fin (pathDim L k))) : HMat L k :=
  fun i j =>
    let b := blockId (Size L k) L i
    ((A * fitTest x) * pinv b * (fitFrame V b)ᵀ) i j

structure CodedTrial {L k : ℕ} (A : HMat L k) (x : Draw L k) where
  basis : (o : Orient) → BasisRun A x o
  pinv : ℕ → RMat (Fin (fitWidth L k)) (Fin (pathDim L k))
  pinv_spec : ∀ b, b < 2^L → MoorePenrose (fitDesign (basis 1).bases x b) (pinv b)
  coupling : ℕ → ℕ → RMat (Fin k) (Fin k)
  localDiag : HMat L k
  assemble_spec : assemble (basis 0).bases (basis 1).bases coupling localDiag =
    rowProjection (basis 0).proj (fitRows A (basis 1).bases x pinv)

def CodedTrial.output {L k : ℕ} {A : HMat L k} {x : Draw L k}
    (R : CodedTrial A x) : HMat L k :=
  assemble (R.basis 0).bases (R.basis 1).bases R.coupling R.localDiag

def CodedTrial.prefit {L k : ℕ} {A : HMat L k} {x : Draw L k}
    (R : CodedTrial A x) : HMat L k :=
  fitRows A (R.basis 1).bases x R.pinv

/-- Ties in nullspace/SVD choices are broken using only their own
inputs. In particular the trees do not access the terminal sketch. -/
def StageLocal {L k : ℕ} {A : HMat L k} (R : (x : Draw L k) → CodedTrial A x) : Prop :=
  (∀ x y o e b, codeAt x o e b = codeAt y o e b →
    ((R x).basis o).null e b = ((R y).basis o).null e b) ∧
  (∀ x y o (e : Fin L),
    (∀ j : Fin L, e.val ≤ j.val → GAt x o j = GAt y o j ∧ codeAt x o j = codeAt y o j) →
    ∀ b, ((R x).basis o).transfer e b = ((R y).basis o).transfer e b ∧
      ((R x).basis o).bases.lift (e.val+1) b = ((R y).basis o).bases.lift (e.val+1) b)

end HSSApprox
