import Theory.Basic

namespace LanczosExp

open Matrix Set
open scoped Matrix

abbrev Eu (ι : Type*) := EuclideanSpace ℝ ι
abbrev liftVec {ι : Type*} (v : ι → ℝ) : Eu ι := WithLp.toLp 2 v
abbrev op {ι κ : Type*} [Fintype κ] [DecidableEq κ] (M : Mat ι κ) : Eu κ →ₗ[ℝ] Eu ι :=
  Matrix.toLpLin 2 2 M

/-- The matrix norm induced by the Euclidean norms on the input and output. -/
noncomputable def spectralNorm {ι κ : Type*}
    [Fintype ι] [Fintype κ] [DecidableEq κ] (M : Mat ι κ) : ℝ :=
  ‖(op M).toContinuousLinearMap‖

/-- The powers in the ambient Euclidean space, with exponent starting at zero. -/
noncomputable def powers {ι : Type*} [Fintype ι] [DecidableEq ι] (G : Mat ι ι) (b : ι → ℝ) :
    ℕ → Eu ι := fun j => ((op G)^j) (liftVec b)

/-- The span of the first `k` powers, allowing linear dependence or a zero start. -/
noncomputable def krylov {ι : Type*} [Fintype ι] [DecidableEq ι]
    (G : Mat ι ι) (b : ι → ℝ) (k : ℕ) :
    Submodule ℝ (Eu ι) :=
  Submodule.span ℝ (powers G b '' Iio k)

/-- Lanczos-FA for the matrix exponential of a generator `G`, using any orthonormal basis
matrix `V` for the Krylov space. For the task, `G = -A`. -/
noncomputable def compression {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]
    (G : Mat ι ι) (b : ι → ℝ) (V : Mat ι κ) (t : ℝ) : ι → ℝ :=
  V *ᵥ flow (Vᵀ * G * V) (Vᵀ *ᵥ b) t

end LanczosExp
