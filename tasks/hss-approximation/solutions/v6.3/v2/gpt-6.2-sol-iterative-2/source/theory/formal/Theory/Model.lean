import Mathlib

open scoped BigOperators Matrix ENNReal
open MeasureTheory ProbabilityTheory Classical

namespace HSSApprox

abbrev Index (L k : ℕ) := Fin (2 ^ (L + 1) * k)
abbrev Square (L k : ℕ) := Matrix (Index L k) (Index L k) ℝ

noncomputable def frobSq {ι κ : Type*} [Fintype ι] [Fintype κ]
    (A : Matrix ι κ ℝ) : ℝ :=
  ∑ i, ∑ j, (A i j) ^ 2

def dyadic (L k l j : ℕ) : Set (Index L k) :=
  {i | j * (2 ^ (L + 1 - l) * k) ≤ i.val ∧ i.val < (j + 1) * (2 ^ (L + 1 - l) * k)}

noncomputable def hss {L k : ℕ} (A : Square L k) : Prop :=
  ∀ (l j : ℕ), 1 ≤ l → l ≤ L → j < 2 ^ l →
    let I : Set (Index L k) := dyadic L k l j
    (A.submatrix (fun i : I => i.val) (fun i : {t : Index L k // t ∉ I} => i.val)).rank ≤ k ∧
    (A.submatrix (fun i : {t : Index L k // t ∉ I} => i.val) (fun i : I => i.val)).rank ≤ k

noncomputable def optSq {L k : ℕ} (A : Square L k) : ℝ :=
  sInf {e : ℝ | ∃ B : Square L k, hss B ∧ e = frobSq (A - B)}

def coord {n : ℕ} (j : ℕ) (i : Fin n) : ℝ := if i.val = j then 1 else 0

noncomputable def input (L : ℕ) (η : ℝ) : Square L 1 :=
  Matrix.vecMulVec (coord 0) (coord 2) + η • Matrix.vecMulVec (coord 1) (coord 3)

abbrev Row (s : ℕ) := Fin s → ℝ
abbrev Probe (s : ℕ) := Matrix (Fin 2) (Fin s) ℝ
abbrev Small := Matrix (Fin 2) (Fin 2) ℝ

def dd {s : ℕ} (a b : Row s) : ℝ := ∑ i, a i * b i

def rows {s : ℕ} (a b : Row s) : Probe s := fun i j => if i = 0 then a j else b j

def pair (a b : ℝ) : Row 2 := fun i => if i = 0 then a else b

def colMul {s : ℕ} (X : Probe s) (p : Row s) : Row 2 := fun i => dd (X i) p

def rowMul {s : ℕ} (u : Row 2) (X : Probe s) : Row s :=
  fun j => u 0 * X 0 j + u 1 * X 1 j

noncomputable def basis (x : Row 2) : Row 2 :=
  if x 1 = 0 then coord 0 else fun i => x i / Real.sqrt (dd x x)

noncomputable def mp {s : ℕ} (X : Probe s) : Matrix (Fin s) (Fin 2) ℝ :=
  let G := X * X.transpose
  if G.det ≠ 0 then X.transpose * G⁻¹
  else (frobSq X)⁻¹ • X.transpose

structure InNode (s : ℕ) where
  omega : Probe s
  psi : Probe s
  y : Probe s
  z : Probe s

structure OutNode (s : ℕ) where
  omega : Row s
  psi : Row s
  y : Row s
  z : Row s
  u : Row 2
  v : Row 2
  diagonal : Small

noncomputable def eliminate {s : ℕ} (select : Probe s → Row s) (X : InNode s) :
    OutNode s :=
  let u := basis (colMul X.y (select X.omega))
  let v := basis (colMul X.z (select X.psi))
  let P := Matrix.vecMulVec u u
  let Q := Matrix.vecMulVec v v
  let D := (1 - P) * X.y * mp X.omega +
    P * ((1 - Q) * X.z * mp X.psi).transpose
  ⟨rowMul v X.omega, rowMul u X.psi, rowMul u (X.y - D * X.omega),
    rowMul v (X.z - D.transpose * X.psi), u, v, D⟩

def stack {s : ℕ} (X Y : OutNode s) : InNode s :=
  ⟨rows X.omega Y.omega, rows X.psi Y.psi, rows X.y Y.y, rows X.z Y.z⟩

/-- The only nonzero fine response blocks on the input `input L η`. -/
def leafInputs {s : ℕ} (η : ℝ) (XI XJ WI WJ : Probe s) : InNode s × InNode s :=
  (⟨XI, WI, rows (XJ 0) (fun j => η * XJ 1 j), 0⟩,
   ⟨XJ, WJ, 0, rows (WI 0) (fun j => η * WI 1 j)⟩)

noncomputable def packet {s : ℕ} (select : Probe s → Row s)
    (η : ℝ) (XI XJ WI WJ : Probe s) : OutNode s :=
  let leaves := leafInputs η XI XJ WI WJ
  eliminate select (stack (eliminate select leaves.1) (eliminate select leaves.2))

def goodForward {s} (select : Probe s → Row s) (η : ℝ) (XI XJ WI WJ : Probe s) : Prop :=
  let leaves := leafInputs η XI XJ WI WJ
  let P := stack (eliminate select leaves.1) (eliminate select leaves.2)
  1/8 ≤ |dd (XJ 0) (select XI)| ∧ 1/8 ≤ |dd (XJ 0) (select P.omega)| ∧
    |dd (XJ 1) (select XI)| ≤ 4 ∧ |dd (XJ 1) (select P.omega)| ≤ 4

def unitNull {s : ℕ} (select : Probe s → Row s) : Prop :=
  ∀ X, dd (select X) (select X) = 1 ∧ colMul X (select X) = 0

noncomputable def reject {s : ℕ} (h y : Row s) : Row s :=
  fun i => y i - dd y h / dd h h * h i

noncomputable def crossCoeff {s : ℕ} (h y g : Row s) : ℝ :=
  let d := reject h y
  let b := reject h g
  dd d b / dd b b

abbrev Half (L : ℕ) := Fin (2 ^ L)

/-- In the right half all the normalized QR packet lifts select coordinate zero. -/
noncomputable def falseBlock (L : ℕ) {s : ℕ} (select : Probe s → Row s)
    (η : ℝ) (XI XJ WI WJ : Probe s) (g : Row s) : Matrix (Half L) (Half L) ℝ :=
  let leaves := leafInputs η XI XJ WI WJ
  let I := eliminate select leaves.1
  let J := eliminate select leaves.2
  let P := eliminate select (stack I J)
  let lift : Half L → ℝ := fun i =>
    (P.u 0 * I.u 0) * coord 0 i + (P.u 0 * I.u 1) * coord 1 i +
    (P.u 1 * J.u 0) * coord 2 i + (P.u 1 * J.u 1) * coord 3 i
  crossCoeff P.omega P.y g • Matrix.vecMulVec lift (coord 0)

noncomputable def gaussianRows (s : ℕ) : Measure (Row s) :=
  Measure.pi (fun _ : Fin s => gaussianReal 0 1)

/-- The eight independent sketch rows of the two active leaves, and the
independent forward test row transmitted by the zero right half. -/
noncomputable def farRisk (L s : ℕ) (select : Probe s → Row s) (η : ℝ) : ℝ≥0∞ :=
  let μ := gaussianRows s
  let ν : Measure (Probe s) := Measure.pi (fun _ : Fin 2 => μ)
  ∫⁻ WJ, ∫⁻ WI, ∫⁻ XI, ∫⁻ XJ, ∫⁻ g,
    ENNReal.ofReal (frobSq (falseBlock L select η XI XJ WI WJ g)) ∂μ ∂ν ∂ν ∂ν ∂ν

noncomputable def familyEta (L s : ℕ) : ℝ :=
  (2^32 * (s : ℝ)^2 * ((L : ℝ) + 1)^2)⁻¹

end HSSApprox
