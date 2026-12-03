import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.CStarAlgebra.Matrix

open scoped Matrix

namespace LanczosExp

abbrev Mat (ι : Type*) := Matrix ι ι ℝ

noncomputable def flow {ι : Type*} [Fintype ι] [DecidableEq ι]
    (B : Mat ι) (s : ℝ) : Mat ι :=
  NormedSpace.exp (s • B)

def nn {ι : Type*} (B : Mat ι) : Prop := ∀ i j, 0 ≤ B i j

def nsd {ι : Type*} [Fintype ι] (B : Mat ι) : Prop :=
  ∀ v : ι → ℝ, dotProduct v (B *ᵥ v) ≤ 0

def Metzler {ι : Type*} (B : Mat ι) : Prop := ∀ i j, i ≠ j → 0 ≤ B i j

def Band {n : ℕ} (B : Mat (Fin n)) : Prop :=
  ∀ i j, (i.val + 1 < j.val ∨ j.val + 1 < i.val) → B i j = 0

/-- Keep a principal block, padded with zero entries. -/
def restrict {ι : Type*} (B : Mat ι) (H : ι → Prop) [DecidablePred H] : Mat ι :=
  Matrix.of fun i j => if H i ∧ H j then B i j else 0

def head {n : ℕ} (B : Mat (Fin n)) (k : ℕ) : Mat (Fin n) :=
  restrict B (fun i => i.val < k)

def trailing {n : ℕ} (B : Mat (Fin n)) (k : ℕ) : Mat (Fin n) :=
  restrict B (fun i => k ≤ i.val)

noncomputable def sqNorm {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ :=
  ∑ i, (v i)^2

noncomputable def norm2 {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ :=
  Real.sqrt (sqNorm v)

/-- Euclidean operator norm. -/
noncomputable def opNorm {ι : Type*} [Fintype ι] [DecidableEq ι] (A : Mat ι) : ℝ :=
  ‖Matrix.toEuclideanCLM (n := ι) (𝕜 := ℝ) A‖

def krylov {n : ℕ} (A : Mat (Fin n)) (b : Fin n → ℝ) (k : ℕ) :
    Submodule ℝ (Fin n → ℝ) :=
  Submodule.span ℝ {v | ∃ j < k, v = (A ^ j) *ᵥ b}

/-- The expression with a zero-padded compression in a signed Lanczos basis.
The first basis vector is parallel to `b`. The leading coordinates span the
Krylov space until breakdown; after breakdown the rest is decoupled. -/
noncomputable def approx {n : ℕ} (A U : Mat (Fin n)) (b : Fin n → ℝ)
    (t : ℝ) (k : ℕ) : Fin n → ℝ :=
  U *ᵥ (flow (head ((-t) • (Uᵀ * A * U)) k) 1 *ᵥ (Uᵀ *ᵥ b))

/-- Exact signed Lanczos coordinates. The construction is independent of `k`.
Zeros in the subdiagonal allow termination on an invariant subspace. -/
structure SignedFrame {n : ℕ} (A : Mat (Fin (n+1))) (b : Fin (n+1) → ℝ)
    (t : ℝ) (U : Mat (Fin (n+1))) : Prop where
  left : Uᵀ * U = 1
  right : U * Uᵀ = 1
  first : ∃ c : ℝ, Uᵀ *ᵥ b = c • Pi.single 0 (1 : ℝ)
  band : Band ((-t) • (Uᵀ * A * U))
  off : Metzler ((-t) • (Uᵀ * A * U))

end LanczosExp
