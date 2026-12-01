/-
Challenge module (statements only; every proof is `sorry`).

Formal counterpart of THEORY.md: "The greedy HSS approximation algorithm has worst-case ratio
exactly linear in the depth".  Conventions: `dim L k = 2^(L+1) k`; level-`ℓ` nodes are the
contiguous index blocks of size `2^(L+1-ℓ) k` (level `L` = leaves of size `2k`, level `L+1` =
half-leaves of size `k`); matrices are `Fin (dim L k) × Fin (dim L k)` real matrices.
-/
import Mathlib

namespace HSSApprox

open Matrix

/-- Matrix size `N = 2^(L+1) k`. -/
def dim (L k : ℕ) : ℕ := 2 ^ (L + 1) * k

/-- Square real `N × N` matrices. -/
abbrev Mat (L k : ℕ) := Matrix (Fin (dim L k)) (Fin (dim L k)) ℝ

/-- `x` lies in the `i`-th node of level `ℓ` (block of size `2^(L+1-ℓ) k`). -/
def inNode (L k ℓ i : ℕ) (x : Fin (dim L k)) : Prop := x.val / (2 ^ (L + 1 - ℓ) * k) = i

instance (L k ℓ i : ℕ) : DecidablePred (inNode L k ℓ i) := fun x => by
  unfold inNode; infer_instance

/-- HSS block row of node `(ℓ, i)`: rows inside the node, columns outside. -/
def blockRow (L k ℓ i : ℕ) (B : Mat L k) :
    Matrix {x // inNode L k ℓ i x} {y // ¬ inNode L k ℓ i y} ℝ :=
  B.submatrix Subtype.val Subtype.val

/-- HSS block column of node `(ℓ, i)`: rows outside the node, columns inside. -/
def blockCol (L k ℓ i : ℕ) (B : Mat L k) :
    Matrix {y // ¬ inNode L k ℓ i y} {x // inNode L k ℓ i x} ℝ :=
  B.submatrix Subtype.val Subtype.val

/-- The class `HSS(L,k)` (THEORY.md §1.1): every off-diagonal block row and block column of every
non-root node has rank at most `k`. -/
def IsHSS (L k : ℕ) (B : Mat L k) : Prop :=
  ∀ ℓ i : ℕ, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ →
    (blockRow L k ℓ i B).rank ≤ k ∧ (blockCol L k ℓ i B).rank ≤ k

/-- Squared Frobenius norm. -/
def frob2 {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) : ℝ :=
  ∑ i, ∑ j, M i j ^ 2

/-- Kronecker lift `F ⊗ I_k`: entry `(X, Y)` is `F (X / k) (Y / k)` if `X ≡ Y (mod k)`, else `0`. -/
def kron (L k : ℕ) (F : ℕ → ℕ → ℝ) : Mat L k :=
  fun X Y => if X.val % k = Y.val % k then F (X.val / k) (Y.val / k) else 0

/-! ### The hard instance (THEORY.md §3.1, `ε = 1`, `s = 1 - δ`) at the `k = 1` level, on `ℕ` indices -/

/-- `p = 3·2^(L-1)`: first index of `ρ₂`; `{p, p+1}` is a leaf. -/
def pIdx (L : ℕ) : ℕ := 3 * 2 ^ (L - 1)

/-- `c = √s e₁ + Σ_{ℓ=2}^{L} √(s/|σ_ℓ|) 1_{σ_ℓ}`; on `σ_ℓ = [2^(L+1-ℓ), 2^(L+2-ℓ))` one has `|σ_ℓ| = 2^(log₂ x)`. -/
noncomputable def cvec (L : ℕ) (s : ℝ) (x : ℕ) : ℝ :=
  if x = 1 then Real.sqrt s else if 2 ≤ x ∧ x < 2 ^ L then Real.sqrt (s / 2 ^ Nat.log 2 x) else 0

/-- `h = √s e_{H+1} + Σ_{ℓ=3}^{L} √(s/|ρ_ℓ|) 1_{ρ_ℓ}`, `H = 2^L`, `ρ_ℓ = H + [2^(L+1-ℓ), 2^(L+2-ℓ))`. -/
noncomputable def hvec (L : ℕ) (s : ℝ) (x : ℕ) : ℝ :=
  if x = 2 ^ L + 1 then Real.sqrt s
  else if 2 ^ L + 2 ≤ x ∧ x < pIdx L then Real.sqrt (s / 2 ^ Nat.log 2 (x - 2 ^ L)) else 0

/-- `C₁ = c fᵀ + g hᵀ` with `f = e_p`, `g = e_{p+1}`. -/
noncomputable def hardC1 (L : ℕ) (s : ℝ) (x y : ℕ) : ℝ :=
  cvec L s x * (if y = pIdx L then 1 else 0) + (if x = pIdx L + 1 then 1 else 0) * hvec L s y

/-- `A₁ = C₁ + r eᵀ` with `r = e₀`, `e = e_H` (`ε = 1`). -/
noncomputable def hardA1 (L : ℕ) (s : ℝ) (x y : ℕ) : ℝ :=
  hardC1 L s x y + (if x = 0 then 1 else 0) * (if y = 2 ^ L then 1 else 0)

/-- The hard instance `A = A₁ ⊗ I_k` and its HSS certificate `C = C₁ ⊗ I_k`. -/
noncomputable def hardA (L k : ℕ) (δ : ℝ) : Mat L k := kron L k (hardA1 L (1 - δ))
noncomputable def hardC (L k : ℕ) (δ : ℝ) : Mat L k := kron L k (hardC1 L (1 - δ))

/-! ### A faithful encoding of an admissible run of Algorithm 1 (THEORY.md §1.2, Lemma 1.9)

A run is described by its *nested* bases `Û_{ℓ,i}`, `V̂_{ℓ,i}` embedded in `ℝ^N` (`N × k` matrices
with orthonormal columns supported on node `(ℓ,i)`).  Choosing `U_i^{(ℓ)}` as a top-`k` left
singular subspace of the compressed block row `r_i(A^{(ℓ+1)})` is equivalent to `Û_{ℓ,i}`
minimizing `‖R - W Wᵀ R‖_F` over orthonormal `W` in the span of the children's nested bases, where
`R` is the embedded compressed block row (children's projector · masked block row · level-`(ℓ+1)`
column projector).  The output of the run is
`B = Σ_leaves A_ττ + Σ_{ℓ} Σ_{siblings (I,J)} Û_I Û_Iᵀ A_IJ V̂_J V̂_Jᵀ`. -/

/-- Entries with row in node `(ℓ,i)` and column in node `(ℓ,j)`; all other entries zeroed. -/
def blockMask (L k ℓ i j : ℕ) (M : Mat L k) : Mat L k :=
  fun x y => if inNode L k ℓ i x ∧ inNode L k ℓ j y then M x y else 0

/-- Entries with row in node `(ℓ,i)` and column outside it (the embedded block row). -/
def rowMask (L k ℓ i : ℕ) (M : Mat L k) : Mat L k :=
  fun x y => if inNode L k ℓ i x ∧ ¬ inNode L k ℓ i y then M x y else 0

/-- Entries with row outside node `(ℓ,i)` and column inside it (the embedded block column). -/
def colMask (L k ℓ i : ℕ) (M : Mat L k) : Mat L k :=
  fun x y => if ¬ inNode L k ℓ i x ∧ inNode L k ℓ i y then M x y else 0

/-- Coordinate projector onto node `(ℓ,i)`. -/
def coordProj (L k ℓ i : ℕ) : Mat L k :=
  Matrix.diagonal fun x => if inNode L k ℓ i x then 1 else 0

/-- Projector onto the span of the children's nested bases of node `(ℓ,i)` (for a leaf: the leaf
coordinates). -/
def childProj (L k : ℕ) (W : ℕ → ℕ → Matrix (Fin (dim L k)) (Fin k) ℝ) (ℓ i : ℕ) : Mat L k :=
  if ℓ = L then coordProj L k L i
  else W (ℓ + 1) (2 * i) * (W (ℓ + 1) (2 * i))ᵀ + W (ℓ + 1) (2 * i + 1) * (W (ℓ + 1) (2 * i + 1))ᵀ

/-- Projector `Σ_j Ŵ_{ℓ,j} Ŵ_{ℓ,j}ᵀ` onto all nested bases of level `ℓ` (identity at level `L+1`). -/
def levelProj (L k : ℕ) (W : ℕ → ℕ → Matrix (Fin (dim L k)) (Fin k) ℝ) (ℓ : ℕ) : Mat L k :=
  if ℓ = L + 1 then 1 else ∑ j ∈ Finset.range (2 ^ ℓ), W ℓ j * (W ℓ j)ᵀ

/-- An admissible run of Algorithm 1 (explicit greedy, exact truncated SVD, arbitrary tie-breaking). -/
structure GreedyRun (L k : ℕ) (A : Mat L k) where
  U : ℕ → ℕ → Matrix (Fin (dim L k)) (Fin k) ℝ
  V : ℕ → ℕ → Matrix (Fin (dim L k)) (Fin k) ℝ
  U_orth : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ → (U ℓ i)ᵀ * U ℓ i = 1
  V_orth : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ → (V ℓ i)ᵀ * V ℓ i = 1
  U_nested : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ → childProj L k U ℓ i * U ℓ i = U ℓ i
  V_nested : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ → childProj L k V ℓ i * V ℓ i = V ℓ i
  /-- `U_i^{(ℓ)}` spans a top-`k` left singular subspace of the compressed block row. -/
  U_greedy : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ →
    ∀ W : Matrix (Fin (dim L k)) (Fin k) ℝ, Wᵀ * W = 1 → childProj L k U ℓ i * W = W →
      frob2 (childProj L k U ℓ i * rowMask L k ℓ i A * levelProj L k V (ℓ + 1)
          - U ℓ i * (U ℓ i)ᵀ * (childProj L k U ℓ i * rowMask L k ℓ i A * levelProj L k V (ℓ + 1)))
        ≤ frob2 (childProj L k U ℓ i * rowMask L k ℓ i A * levelProj L k V (ℓ + 1)
          - W * Wᵀ * (childProj L k U ℓ i * rowMask L k ℓ i A * levelProj L k V (ℓ + 1)))
  /-- `V_i^{(ℓ)}` spans a top-`k` right singular subspace of the compressed block column. -/
  V_greedy : ∀ ℓ i, 1 ≤ ℓ → ℓ ≤ L → i < 2 ^ ℓ →
    ∀ W : Matrix (Fin (dim L k)) (Fin k) ℝ, Wᵀ * W = 1 → childProj L k V ℓ i * W = W →
      frob2 (levelProj L k U (ℓ + 1) * colMask L k ℓ i A * childProj L k V ℓ i
          - (levelProj L k U (ℓ + 1) * colMask L k ℓ i A * childProj L k V ℓ i) * (V ℓ i * (V ℓ i)ᵀ))
        ≤ frob2 (levelProj L k U (ℓ + 1) * colMask L k ℓ i A * childProj L k V ℓ i
          - (levelProj L k U (ℓ + 1) * colMask L k ℓ i A * childProj L k V ℓ i) * (W * Wᵀ))

/-- Output of a run: leaf diagonal blocks of `A` plus the projected sibling blocks of all levels. -/
def GreedyRun.output {L k : ℕ} {A : Mat L k} (run : GreedyRun L k A) : Mat L k :=
  (∑ i ∈ Finset.range (2 ^ L), blockMask L k L i i A) +
    ∑ ℓ ∈ Finset.Icc 1 L, ∑ i ∈ Finset.range (2 ^ ℓ),
      (run.U ℓ i * (run.U ℓ i)ᵀ) * blockMask L k ℓ i (i ^^^ 1) A * (run.V ℓ (i ^^^ 1) * (run.V ℓ (i ^^^ 1))ᵀ)

/-! ### Main theorem (THEORY.md, Theorem 1(2), with `ε = 1`, `s = 1 - δ`) — status `stated` -/

/-- **Theorem 1(2)** for the explicit instance `A = hardA L k δ = A₁ ⊗ I_k` of THEORY.md §3.1
(`ε = 1`, `s = 1 - δ`): (i) `E_{L,k}(A) ≥ k·min(L(1-δ), 1)`; (ii) every admissible run of Algorithm 1
has error at least `(2L-1)(1-δ)k`.  Together with `hard_certificate_isHSS` / `hard_certificate_err`
(`E_{L,k}(A) ≤ k`, machine-checked) this gives `‖A - B‖² ≥ (2L-1)(1-δ)·E_{L,k}(A) > 0`. -/
theorem greedy_lower_bound (L k : ℕ) (hL : 2 ≤ L) (hk : 1 ≤ k) (δ : ℝ) (hδ : 0 < δ) (hδ1 : δ < 1) :
    (∀ C : Mat L k, IsHSS L k C → (k : ℝ) * min ((L : ℝ) * (1 - δ)) 1 ≤ frob2 (hardA L k δ - C)) ∧
      ∀ run : GreedyRun L k (hardA L k δ),
        (2 * (L : ℝ) - 1) * (1 - δ) * k ≤ frob2 (hardA L k δ - run.output) := by
  sorry

/-! ### Key lemmas (machine-checked in `Proofs.lean`) -/

/-- Certificate (THEORY.md §3.2, upper half): `C = C₁ ⊗ I_k` lies in `HSS(L,k)`. -/
theorem hard_certificate_isHSS (L k : ℕ) (hL : 2 ≤ L) (hk : 1 ≤ k) (δ : ℝ) :
    IsHSS L k (hardC L k δ) := by
  sorry

/-- Certificate error (THEORY.md §3.2): `‖A - C‖_F² = k` (`= k ε` with `ε = 1`), hence `E_{L,k}(A) ≤ k`. -/
theorem hard_certificate_err (L k : ℕ) (hk : 1 ≤ k) (δ : ℝ) :
    frob2 (hardA L k δ - hardC L k δ) = k := by
  sorry


/-- Every matrix of rank at most `k` belongs to `HSS(L,k)` (used for `C = C₁ ⊗ I_k`-type certificates). -/
theorem isHSS_of_rank_le (L k : ℕ) (B : Mat L k) (h : B.rank ≤ k) : IsHSS L k B := by
  sorry

/-- Two-row selection step (THEORY.md Lemma 1.8(a), `k = 1`, §3.3(i)/(ii)): for two orthogonal rows
`x, y` with `‖y‖² < ‖x‖²` and a unit vector `u = (u₁, u₂)`, the residual
`‖x‖² + ‖y‖² - ‖u₁ x + u₂ y‖²` of projecting the `2 × m` matrix `[x; y]` on `u` is at least `‖y‖²`,
with equality only if `u₂ = 0` (so the greedy keeps the first row and loses exactly `‖y‖²`). -/
theorem two_row_selection {m : Type*} [Fintype m] (x y : m → ℝ) (hxy : ∑ j, x j * y j = 0)
    (hlt : ∑ j, y j ^ 2 < ∑ j, x j ^ 2) (u₁ u₂ : ℝ) (hu : u₁ ^ 2 + u₂ ^ 2 = 1) :
    ∑ j, y j ^ 2 ≤ ∑ j, x j ^ 2 + ∑ j, y j ^ 2 - ∑ j, (u₁ * x j + u₂ * y j) ^ 2 ∧
      (∑ j, x j ^ 2 + ∑ j, y j ^ 2 - ∑ j, (u₁ * x j + u₂ * y j) ^ 2 = ∑ j, y j ^ 2 → u₂ = 0) := by
  sorry

/-- Tie case of the selection step (THEORY.md Lemma 1.8(a) with `a = b`, used in Theorem 1(3)):
if the two orthogonal rows have equal energy, every unit vector `u` captures exactly `‖x‖²`. -/
theorem two_row_tie {m : Type*} [Fintype m] (x y : m → ℝ) (hxy : ∑ j, x j * y j = 0)
    (heq : ∑ j, y j ^ 2 = ∑ j, x j ^ 2) (u₁ u₂ : ℝ) (hu : u₁ ^ 2 + u₂ ^ 2 = 1) :
    ∑ j, (u₁ * x j + u₂ * y j) ^ 2 = ∑ j, x j ^ 2 := by
  sorry

/-- Block Pythagoras (THEORY.md (1.1)): for symmetric idempotent `P`, `Q`,
`‖M - P M Q‖_F² ≥ ‖(I - P) M‖_F²`. -/
theorem frob2_sub_proj_ge {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : Matrix m n ℝ) (P : Matrix m m ℝ) (Q : Matrix n n ℝ)
    (hP : Pᵀ = P) (hP2 : P * P = P) :
    frob2 ((1 - P) * M) ≤ frob2 (M - P * M * Q) := by
  sorry

/-- Column version of the block Pythagoras inequality: `‖M - P M Q‖_F² ≥ ‖M (I - Q)‖_F²`. -/
theorem frob2_sub_proj_ge_col {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : Matrix m n ℝ) (P : Matrix m m ℝ) (Q : Matrix n n ℝ)
    (hQ : Qᵀ = Q) (hQ2 : Q * Q = Q) :
    frob2 (M * (1 - Q)) ≤ frob2 (M - P * M * Q) := by
  sorry

/-- Loss bookkeeping (THEORY.md §3.4): row losses at levels `1..L` and column losses at levels `2..L`,
each equal to `k s` with `s = (1-δ) ε`, add up to `(2L-1)(1-δ) k ε`, which dominates
`(2L-1)(1-δ)·E` whenever `E ≤ k ε`. -/
theorem loss_bookkeeping (L k : ℕ) (hL : 1 ≤ L) (δ ε E : ℝ) (hδ1 : δ ≤ 1) (hE : E ≤ k * ε) :
    (∑ _ℓ ∈ Finset.Icc 1 L, (k : ℝ) * ((1 - δ) * ε)) + (∑ _ℓ ∈ Finset.Icc 2 L, (k : ℝ) * ((1 - δ) * ε))
        = (2 * (L : ℝ) - 1) * (1 - δ) * (k * ε) ∧
      (2 * (L : ℝ) - 1) * (1 - δ) * E ≤ (2 * (L : ℝ) - 1) * (1 - δ) * (k * ε) := by
  sorry

end HSSApprox
