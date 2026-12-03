import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Data.Fintype.Pi
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Constructions.Pi

/-! Dyadic cut ranks and the query/answer maps of Algorithm G. -/

open scoped BigOperators ENNReal
open MeasureTheory ProbabilityTheory Matrix

namespace HSSApprox

abbrev Idx (L k : ℕ) := Fin (2 ^ (L + 1) * k)
abbrev Mat (L k : ℕ) := Matrix (Idx L k) (Idx L k) ℝ
abbrev Node (L : ℕ) := Σ h : Fin L, Fin (2 ^ (h.val + 1))

def width (k : ℕ) (h : Fin L) : ℕ := 2 ^ (L - h.val) * k
def leftEnd (k : ℕ) (t : Node L) : ℕ := t.2.val * width k t.1
def member (t : Node L) (i : Idx L k) : Prop :=
  leftEnd k t ≤ i.val ∧ i.val < leftEnd k t + width k t.1

instance (t : Node L) (i : Idx L k) : Decidable (member t i) := by
  unfold member
  infer_instance

abbrev Inside (k : ℕ) (t : Node L) := {i : Idx L k // member t i}
abbrev Outside (k : ℕ) (t : Node L) := {i : Idx L k // ¬ member t i}

def cut (A : Mat L k) (t : Node L) : Matrix (Inside k t) (Outside k t) ℝ :=
  A.submatrix Subtype.val Subtype.val

noncomputable def IsHSS (A : Mat L k) : Prop :=
  ∀ t : Node L, (cut A t).rank ≤ k ∧ (cut A.transpose t).rank ≤ k

def frobSq {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℝ) : ℝ :=
  ∑ i, ∑ j, (A i j) ^ 2

def sibling (t : Node L) : Node L :=
  ⟨t.1, ⟨(2 * (t.2.val / 2) + (1 - t.2.val % 2)) % (2 ^ (t.1.val + 1)),
    Nat.mod_lt _ (Nat.pow_pos (by decide))⟩⟩

def child (t : Node L) (b : Bool) : Option (Node L) :=
  if h : t.1.val + 1 < L then
    some ⟨⟨t.1.val + 1, h⟩,
      ⟨(2 * t.2.val + b.toNat) % (2 ^ (t.1.val + 1 + 1)),
        Nat.mod_lt _ (Nat.pow_pos (by decide))⟩⟩
  else none

def nodeAt (h : Fin L) (i : Idx L k) : Node L :=
  ⟨h, ⟨(i.val / width k h) % (2 ^ (h.val + 1)),
    Nat.mod_lt _ (Nat.pow_pos (by decide))⟩⟩

abbrev p (k : ℕ) := 16 * k
abbrev d (L k : ℕ) := (L + 2) * k
abbrev s (L k : ℕ) := 2 * d L k + 1
abbrev n (L k : ℕ) := 2 ^ (L + 1) * k

abbrev Small := fun m n : ℕ => Matrix (Fin m) (Fin n) ℝ

/- SVD-based operations that are primitives of the numerical model.
`top` is used only when `r ≤ m`, and `ker` only on p-by-2p matrices. -/
structure SVDOps where
  top : (m n r : ℕ) → Small m n → Small m r
  ker : (p : ℕ) → Small p (2 * p) → Small (2 * p) p
  pinv : (m n : ℕ) → Small m n → Small n m

def Orthonormal {ι κ : Type*} [Fintype ι] [DecidableEq κ]
    (Q : Matrix ι κ ℝ) : Prop := Q.transpose * Q = 1

def AdmissibleSVD (svd : SVDOps) : Prop :=
  (∀ m n r (_h : r ≤ m) (A : Small m n),
      Orthonormal (svd.top m n r A) ∧
      ∀ Q : Small m r, Orthonormal Q →
        frobSq (A - (svd.top m n r A * (svd.top m n r A).transpose) * A) ≤
        frobSq (A - (Q * Q.transpose) * A)) ∧
  (∀ p (H : Small p (2 * p)), Orthonormal (svd.ker p H) ∧ H * svd.ker p H = 0) ∧
  (∀ m n (A : Small m n), let P := svd.pinv m n A
    (A * P) * A = A ∧ (P * A) * P = P ∧
      (A * P).transpose = A * P ∧ (P * A).transpose = P * A)

def BorelSVD (svd : SVDOps) : Prop :=
  (∀ m n r, Measurable (svd.top m n r)) ∧
  (∀ p, Measurable (svd.ker p)) ∧ (∀ m n, Measurable (svd.pinv m n))

abbrev SideTape (L k : ℕ) :=
  (Node L → Small (n L k) (p k)) × (Node L → Small (p k) (2 * p k))
abbrev Tape (L k : ℕ) := SideTape L k × SideTape L k × Small (n L k) (s L k)

noncomputable def iidMatrix (m n : ℕ) : Measure (Small m n) :=
  Measure.pi (fun _ : Fin m => Measure.pi (fun _ : Fin n => gaussianReal 0 1))

noncomputable def sideLaw (L k : ℕ) : Measure (SideTape L k) :=
  (Measure.pi (fun _ : Node L => iidMatrix (n L k) (p k))).prod
    (Measure.pi (fun _ : Node L => iidMatrix (p k) (2 * p k)))

noncomputable def tapeLaw (L k : ℕ) : Measure (Tape L k) :=
  (sideLaw L k).prod ((sideLaw L k).prod (iidMatrix (n L k) (s L k)))

def basisQuery (ω : SideTape L k) (h : Fin L) : Small (n L k) (2 * p k) :=
  fun i j => ((ω.1 (nodeAt h i)) * (ω.2 (nodeAt h i))) i j

abbrev Frames (L k : ℕ) := Node L → Small (n L k) k

noncomputable def leafFrame (t : Node L) : Small (n L k) (2 * k) :=
  fun i a => if i.val = leftEnd k t + a.val then 1 else 0

noncomputable def inFrame (F : Frames L k) (t : Node L) : Small (n L k) (2 * k) :=
  match child t false, child t true with
  | some t₁, some t₂ =>
      fun i a => if h : a.val < k then F t₁ i ⟨a.val, h⟩
        else F t₂ i ⟨a.val - k, by omega⟩
  | _, _ => leafFrame t

noncomputable def frameStep (op : SVDOps) (ω : SideTape L k)
    (Y : Fin L → Small (n L k) (2 * p k)) (lev : ℕ) (F : Frames L k) : Frames L k :=
  fun t => if t.1.val = lev then
    let J := inFrame F t
    let R := op.ker (p k) (ω.2 t)
    let sample := (J.transpose * Y t.1) * R
    J * op.top (2 * k) (p k) k sample
  else F t

noncomputable def buildFrames (op : SVDOps) (ω : SideTape L k)
    (Y : Fin L → Small (n L k) (2 * p k)) : Frames L k :=
  (List.range L).foldr (frameStep op ω Y) (fun _ => 0)

noncomputable def rowTemplate (F : Frames L k) (t : Node L) :
    Small (n L k) (d L k) :=
  fun i a =>
    if h : a.val / k < L then
      if hk : 0 < k then
        let l : Fin L := ⟨a.val / k, h⟩
        let start : Idx L k := ⟨leftEnd k t % n L k,
          Nat.mod_lt _ (Nat.mul_pos (Nat.pow_pos (by decide)) hk)⟩
        F (sibling (nodeAt l start)) i
          ⟨a.val % k, Nat.mod_lt _ hk⟩
      else 0
    else if i.val = leftEnd k t + (a.val - L * k) then 1 else 0

noncomputable def rowRegression (op : SVDOps) (V : Frames L k)
    (Ω Y : Small (n L k) (s L k)) : Mat L k :=
  fun i j =>
    if h : 0 < L then
      let t := nodeAt ⟨L - 1, by omega⟩ i
      let Z := rowTemplate V t
      ((Y * op.pinv (d L k) (s L k) (Z.transpose * Ω)) * Z.transpose) i j
    else 0

noncomputable def leafMask (A : Mat L k) : Mat L k :=
  fun i j => if i.val / (2*k) = j.val / (2*k) then A i j else 0

noncomputable def projectModel (U V : Frames L k) (A : Mat L k) : Mat L k :=
  leafMask A + ∑ t : Node L,
    let u := U t
    let v := V (sibling t)
    (u * ((u.transpose * A) * v)) * v.transpose

/- All arguments in `receiveG` are computed from the tape and the three
   arrays of oracle answers.  In particular it has no argument `A`. -/
noncomputable def receiveG (op : SVDOps) (ω : Tape L k)
    (Y Z : Fin L → Small (n L k) (2 * p k)) (S : Small (n L k) (s L k)) : Mat L k :=
  let U := buildFrames op ω.1 Y
  let V := buildFrames op ω.2.1 Z
  projectModel U V (rowRegression op V ω.2.2 S)

noncomputable def resultG (op : SVDOps) (ω : Tape L k) (A : Mat L k) : Mat L k :=
  receiveG op ω (fun h => A * basisQuery ω.1 h)
    (fun h => A.transpose * basisQuery ω.2.1 h) (A * ω.2.2)

def batchSizeG (L k : ℕ) : ℕ :=
  2 * Fintype.card (Fin L) * Fintype.card (Fin (2 * p k)) +
    Fintype.card (Fin (s L k))

def frobDot {ι κ : Type*} [Fintype ι] [Fintype κ] (A B : Matrix ι κ ℝ) : ℝ :=
  ∑ i, ∑ j, A i j * B i j

def bitsign (b : Bool) : ℝ := if b then -1 else 1

def signedTest {β ν : Type*} [DecidableEq ν] (e : β → Bool) :
    Matrix (β × ν) ν ℝ :=
  fun i j => if i.2 = j then bitsign (e i.1) else 0

def blockAt {α β μ ν : Type*} (M : Matrix (α × μ) (β × ν) ℝ) (i : α) (j : β) :
    Matrix μ ν ℝ := M.submatrix (fun x => (i, x)) (fun x => (j, x))

def signedEstimate {α β μ ν : Type*} [Fintype β] [Fintype ν] [DecidableEq ν]
    (M : Matrix (α × μ) (β × ν) ℝ) (i : α) (j : β) (e : β → Bool) : Matrix μ ν ℝ :=
  fun a b => bitsign (e j) * (M * signedTest e : Matrix (α × μ) ν ℝ) (i, a) b

noncomputable def avgBits {β : Type*} [Fintype β] [DecidableEq β] (f : (β → Bool) → ℝ) : ℝ :=
  (∑ e, f e) / Fintype.card (β → Bool)

def disp {ι κ : Type*} (a : ι → ℝ) (b : κ → ℝ) (A : Matrix ι κ ℝ) :
    Matrix ι κ ℝ := fun i j => (a i + b j) * A i j

noncomputable def undisp {ι κ : Type*} (a : ι → ℝ) (b : κ → ℝ)
    (A : Matrix ι κ ℝ) : Matrix ι κ ℝ := fun i j => A i j / (a i + b j)

abbrev spanS (k : ℕ) := 2 * k + 2

def batchSizeD (k : ℕ) := 4 * Fintype.card (Fin (spanS k))

def forwardDisp {ι κ σ : Type*} [Fintype κ] [Fintype ι] [DecidableEq ι] [DecidableEq κ]
    (a : ι → ℝ) (b : κ → ℝ) (A : Matrix ι κ ℝ) (Ω : Matrix κ σ ℝ) :
    Matrix ι σ ℝ :=
  Matrix.diagonal a * (A * Ω) + A * (Matrix.diagonal b * Ω)

def rf (op : SVDOps) (T : Small m nc) (Ω : Small nc q) : Small m nc :=
  let Q := op.top m q q (T * Ω)
  Q * (T.transpose * Q).transpose

def dispEst (op : SVDOps) (a b : Idx L k → ℝ) (A : Mat L k)
    (Ω : Small (n L k) (spanS k)) : Mat L k :=
  let Q := op.top (n L k) (spanS k) (spanS k) (forwardDisp a b A Ω)
  Q * (forwardDisp b a A.transpose Q).transpose

noncomputable def dispOutput (op : SVDOps) (a b : Idx L k → ℝ)
    (compress : Mat L k → Mat L k) (A : Mat L k) (Ω : Small (n L k) (spanS k)) :
    Mat L k :=
  compress (undisp a b (dispEst op a b A Ω))

/- The pointwise four-label reconstruction in Theorem 3. -/
def mag4 (w : Fin 4 → ℝ) : ℝ := ∑ l, (w l)^2

def otherMag (w : Fin 4 → ℝ) (l : Fin 4) : ℝ :=
  ∑ j ∈ Finset.univ.erase l, (w j)^2

noncomputable def mergeEntry (w v : Fin 4 → ℝ) : ℝ :=
  (∑ l, w l * v l) / mag4 w

def commErr {α : Type*} (T : Matrix α α ℝ)
    (w : Fin 4 → α → α → ℝ) (M : Fin 4 → Matrix α α ℝ) (l : Fin 4) :
    Matrix α α ℝ :=
  fun i j => M l i j - w l i j * T i j

noncomputable def mergeOff {α β : Type*} [DecidableEq β] (leaf : α → β)
    (w : Fin 4 → α → α → ℝ) (M : Fin 4 → Matrix α α ℝ) :
    Matrix α α ℝ :=
  fun i j => if leaf i = leaf j then 0
    else mergeEntry (fun l => w l i j) (fun l => M l i j)

def offMask {α β : Type*} [DecidableEq β] (leaf : α → β) (A : Matrix α α ℝ) :
    Matrix α α ℝ := fun i j => if leaf i = leaf j then 0 else A i j

abbrev commWidth (k : ℕ) := 4 * k + 2

def commBatchBound (k : ℕ) := 32 * Fintype.card (Fin (commWidth k)) + 2 * k

def diagonalFinish {β ν : Type*} [Fintype β] [Fintype ν] [DecidableEq β] [DecidableEq ν]
    (M : Matrix (β × ν) (β × ν) ℝ) (Y : Matrix (β × ν) ν ℝ) (e : β → Bool) :
    Matrix (β × ν) (β × ν) ℝ :=
  fun u v => M u v + if u.1 = v.1 then
    bitsign (e u.1) * (Y - M * signedTest e : Matrix (β × ν) ν ℝ) u v.2
  else 0

abbrev LeafCoord (L k : ℕ) := Fin (2^L) × Fin (2*k)

def leafCoord (L k : ℕ) : LeafCoord L k ≃ Idx L k :=
  finProdFinEquiv.trans (finCongr (by rw [pow_succ]; ring))

def leafKey (i : Idx L k) : Fin (2^L) := ((leafCoord L k).symm i).1

def labelDelta (g : Fin (2^L) → ℝ) :
    Idx L k → Idx L k → ℝ := fun i j => g (leafKey i) - g (leafKey j)

def commTruth (g : Fin (2^L) → ℝ) (T : Mat L k) : Mat L k :=
  fun i j => labelDelta (k := k) g i j * T i j

def labelDiag (g : Fin (2^L) → ℝ) : Mat L k :=
  diagonal (fun (i : Idx L k) => g (leafKey i))

def commForward (a b : Idx L k → ℝ) (g : Fin (2^L) → ℝ)
    (A : Mat L k) (Ω : Small (n L k) q) : Small (n L k) q :=
  labelDiag g * forwardDisp a b A Ω - forwardDisp a b A (labelDiag g * Ω)

abbrev commFrameWidth (L k : ℕ) := min (n L k) (commWidth k)

def commRF (op : SVDOps) (T : Mat L k) (Ω : Small (n L k) (commWidth k)) :
    Mat L k :=
  let Q := op.top (n L k) (commWidth k) (commFrameWidth L k) (T * Ω)
  Q * (T.transpose * Q).transpose

def commEstimate (op : SVDOps) (a b : Idx L k → ℝ)
    (g : Fin (2^L) → ℝ) (A : Mat L k) (Ω : Small (n L k) (commWidth k)) : Mat L k :=
  let Q := op.top (n L k) (commWidth k) (commFrameWidth L k) (commForward a b g A Ω)
  Q * (-(commForward b a g A.transpose Q)).transpose

abbrev LabelStage (L k : ℕ) :=
  (Fin (2^L) → ℝ) × Small (n L k) (commWidth k)
abbrev LabelTape (L k : ℕ) := Fin 4 → LabelStage L k

noncomputable def gaussianLabels (L : ℕ) : Measure (Fin (2^L) → ℝ) :=
  Measure.pi (fun _ : Fin (2^L) => gaussianReal 0 1)

noncomputable def stageLaw (L k : ℕ) : Measure (LabelStage L k) :=
  (gaussianLabels L).prod (iidMatrix (n L k) (commWidth k))

noncomputable def labelLaw (L k : ℕ) : Measure (LabelTape L k) :=
  Measure.pi (fun _ : Fin 4 => stageLaw L k)

def tapeDelta (ω : LabelTape L k) : Fin 4 → Idx L k → Idx L k → ℝ :=
  fun l => labelDelta (ω l).1

def tapeEstimate (op : SVDOps) (a b : Idx L k → ℝ) (A : Mat L k)
    (ω : LabelTape L k) : Fin 4 → Mat L k :=
  fun l => commEstimate op a b (ω l).1 A (ω l).2

def leafReindex (A : Mat L k) : Matrix (LeafCoord L k) (LeafCoord L k) ℝ :=
  A.submatrix (leafCoord L k) (leafCoord L k)

def physReindex (A : Matrix (LeafCoord L k) (LeafCoord L k) ℝ) : Mat L k :=
  A.submatrix (leafCoord L k).symm (leafCoord L k).symm

def diagAnswer (A : Mat L k) (e : Fin (2^L) → Bool) :
    Matrix (LeafCoord L k) (Fin (2*k)) ℝ :=
  leafReindex A * signedTest e

def completePhys (P : Mat L k) (e : Fin (2^L) → Bool)
    (Y : Matrix (LeafCoord L k) (Fin (2*k)) ℝ) : Mat L k :=
  physReindex (diagonalFinish (leafReindex P) Y e)

noncomputable def commProxy (op : SVDOps) (a b : Idx L k → ℝ) (A : Mat L k)
    (ω : LabelTape L k) : Mat L k :=
  undisp a b (mergeOff leafKey (tapeDelta ω) (tapeEstimate op a b A ω))

noncomputable def commOutput (op : SVDOps) (a b : Idx L k → ℝ)
    (compress : Mat L k → Mat L k) (A : Mat L k) (ω : LabelTape L k)
    (e : Fin (2^L) → Bool) : Mat L k :=
  compress (completePhys (commProxy op a b A ω) e (diagAnswer A e))

/- Published numerical-linear-algebra and Gaussian facts used below.
   The range bound is the proof of HMT (2011), T10.5, at target 2k
   (completed frames can only improve it).
   Inverse squared length is the 1-by-3 instance of HMT Prop. 10.2:
   the three label differences are independent N(0,2) variables.
   Their a.s. nondegeneracy is the full-row-rank Gaussian property.
   The second moment of one difference is at most 2 (zero within a leaf),
   by the standard Gaussian variance identity. `rangeBorel` records
   measurability of the deterministic SVD frame choice. -/
structure CommLiterature (L k : ℕ) (op : SVDOps) : Prop where
  rangeBorel : Measurable (fun z : Mat L k × Small (n L k) (commWidth k) =>
    commRF op z.1 z.2)
  rangeBound : ∀ T C : Mat L k, C.rank ≤ 2*k →
    (∫⁻ Ω, ENNReal.ofReal (frobSq (commRF op T Ω - T)) ∂iidMatrix (n L k) (commWidth k)) ≤
      ENNReal.ofReal (2 * frobSq (T-C))
  positive : ∀ i j : Idx L k, leafKey i ≠ leafKey j →
    ∀ᵐ ω ∂labelLaw L k, ∀ l, 0 < otherMag (fun r => tapeDelta ω r i j) l
  inverseBound : ∀ i j : Idx L k, leafKey i ≠ leafKey j → ∀ l,
    (∫⁻ ω, ENNReal.ofReal ((otherMag (fun r => tapeDelta ω r i j) l)⁻¹)
      ∂labelLaw L k) ≤ 1/2
  secondMoment : ∀ i j : Idx L k,
    (∫⁻ g, ENNReal.ofReal ((labelDelta g i j)^2) ∂gaussianLabels L) ≤ 2

def HasLeafFactor (a b : Idx L k → ℝ) (D : Mat L k) : Prop :=
  ∃ (U : Small (n L k) k) (V : Small k (n L k)) (H : Mat L k),
    disp a b D = U * V + H ∧ (∀ i j, leafKey i ≠ leafKey j → H i j = 0)

end HSSApprox
