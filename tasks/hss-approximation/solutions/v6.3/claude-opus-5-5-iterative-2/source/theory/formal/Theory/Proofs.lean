/-
Solution module: the definitions and statements of `Theory/Statements.lean`, repeated verbatim,
with complete proofs (no `sorry`, no new axioms; does not import `Theory.Statements`).
The main theorem `greedy_lower_bound` is only *stated* (status `stated` in manifest.json); its
natural-language proof is THEORY.md §3.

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

/-! ### Auxiliary facts -/

lemma frob2_nonneg {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) : 0 ≤ frob2 A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma frob2_add {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    frob2 (A + B) = frob2 A + frob2 B + 2 * ∑ i, ∑ j, A i j * B i j := by
  unfold frob2
  simp only [Matrix.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma inner_eq_trace_transpose_mul {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    ∑ i, ∑ j, A i j * B i j = (Aᵀ * B).trace := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

lemma inner_eq_trace_mul_transpose {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    ∑ i, ∑ j, A i j * B i j = (A * Bᵀ).trace := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]

/-! ### Key lemmas -/

theorem isHSS_of_rank_le (L k : ℕ) (B : Mat L k) (h : B.rank ≤ k) : IsHSS L k B := by
  intro ℓ i _ _ _
  exact ⟨(Matrix.rank_submatrix_le B Subtype.val Subtype.val).trans h,
    (Matrix.rank_submatrix_le B Subtype.val Subtype.val).trans h⟩

theorem two_row_selection {m : Type*} [Fintype m] (x y : m → ℝ) (hxy : ∑ j, x j * y j = 0)
    (hlt : ∑ j, y j ^ 2 < ∑ j, x j ^ 2) (u₁ u₂ : ℝ) (hu : u₁ ^ 2 + u₂ ^ 2 = 1) :
    ∑ j, y j ^ 2 ≤ ∑ j, x j ^ 2 + ∑ j, y j ^ 2 - ∑ j, (u₁ * x j + u₂ * y j) ^ 2 ∧
      (∑ j, x j ^ 2 + ∑ j, y j ^ 2 - ∑ j, (u₁ * x j + u₂ * y j) ^ 2 = ∑ j, y j ^ 2 → u₂ = 0) := by
  have hexp : ∑ j, (u₁ * x j + u₂ * y j) ^ 2
      = u₁ ^ 2 * ∑ j, x j ^ 2 + 2 * u₁ * u₂ * ∑ j, x j * y j + u₂ ^ 2 * ∑ j, y j ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hexp, hxy]
  have hu1 : u₁ ^ 2 = 1 - u₂ ^ 2 := by linarith
  rw [hu1]
  refine ⟨?_, fun h => ?_⟩
  · nlinarith [mul_nonneg (sq_nonneg u₂) (sub_nonneg.mpr hlt.le)]
  · have h2 : u₂ ^ 2 * (∑ j, x j ^ 2 - ∑ j, y j ^ 2) = 0 := by linarith
    have hXY : ∑ j, x j ^ 2 - ∑ j, y j ^ 2 ≠ 0 := by linarith
    have h3 : u₂ ^ 2 = 0 := (mul_eq_zero.mp h2).resolve_right hXY
    exact pow_eq_zero_iff two_ne_zero |>.mp h3

theorem two_row_tie {m : Type*} [Fintype m] (x y : m → ℝ) (hxy : ∑ j, x j * y j = 0)
    (heq : ∑ j, y j ^ 2 = ∑ j, x j ^ 2) (u₁ u₂ : ℝ) (hu : u₁ ^ 2 + u₂ ^ 2 = 1) :
    ∑ j, (u₁ * x j + u₂ * y j) ^ 2 = ∑ j, x j ^ 2 := by
  have hexp : ∑ j, (u₁ * x j + u₂ * y j) ^ 2
      = u₁ ^ 2 * ∑ j, x j ^ 2 + 2 * u₁ * u₂ * ∑ j, x j * y j + u₂ ^ 2 * ∑ j, y j ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hexp, hxy, heq]
  linear_combination (∑ j, x j ^ 2) * hu

theorem frob2_sub_proj_ge {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : Matrix m n ℝ) (P : Matrix m m ℝ) (Q : Matrix n n ℝ)
    (hP : Pᵀ = P) (hP2 : P * P = P) :
    frob2 ((1 - P) * M) ≤ frob2 (M - P * M * Q) := by
  have hsplit : M - P * M * Q = (1 - P) * M + P * M * (1 - Q) := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
    abel
  have hPP : (1 - P) * P = 0 := by rw [Matrix.sub_mul, Matrix.one_mul, hP2, sub_self]
  have hcross : ((1 - P) * M)ᵀ * (P * M * (1 - Q)) = 0 := by
    rw [Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one, hP]
    calc Mᵀ * (1 - P) * (P * M * (1 - Q)) = Mᵀ * ((1 - P) * P) * M * (1 - Q) := by
          simp only [Matrix.mul_assoc]
      _ = 0 := by rw [hPP]; simp
  rw [hsplit, frob2_add, inner_eq_trace_transpose_mul, hcross, Matrix.trace_zero]
  have := frob2_nonneg (P * M * (1 - Q))
  linarith

theorem frob2_sub_proj_ge_col {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : Matrix m n ℝ) (P : Matrix m m ℝ) (Q : Matrix n n ℝ)
    (hQ : Qᵀ = Q) (hQ2 : Q * Q = Q) :
    frob2 (M * (1 - Q)) ≤ frob2 (M - P * M * Q) := by
  have hsplit : M - P * M * Q = M * (1 - Q) + (1 - P) * M * Q := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
    abel
  have hQQ : (1 - Q) * Q = 0 := by rw [Matrix.sub_mul, Matrix.one_mul, hQ2, sub_self]
  have hcross : M * (1 - Q) * ((1 - P) * M * Q)ᵀ = 0 := by
    rw [Matrix.transpose_mul, hQ]
    calc M * (1 - Q) * (Q * ((1 - P) * M)ᵀ) = M * ((1 - Q) * Q) * ((1 - P) * M)ᵀ := by
          simp only [Matrix.mul_assoc]
      _ = 0 := by rw [hQQ]; simp
  rw [hsplit, frob2_add, inner_eq_trace_mul_transpose, hcross, Matrix.trace_zero]
  have := frob2_nonneg ((1 - P) * M * Q)
  linarith

theorem loss_bookkeeping (L k : ℕ) (hL : 1 ≤ L) (δ ε E : ℝ) (hδ1 : δ ≤ 1) (hE : E ≤ k * ε) :
    (∑ _ℓ ∈ Finset.Icc 1 L, (k : ℝ) * ((1 - δ) * ε)) + (∑ _ℓ ∈ Finset.Icc 2 L, (k : ℝ) * ((1 - δ) * ε))
        = (2 * (L : ℝ) - 1) * (1 - δ) * (k * ε) ∧
      (2 * (L : ℝ) - 1) * (1 - δ) * E ≤ (2 * (L : ℝ) - 1) * (1 - δ) * (k * ε) := by
  refine ⟨?_, ?_⟩
  · simp only [Finset.sum_const, Nat.card_Icc, nsmul_eq_mul]
    have h1 : ((L + 1 - 1 : ℕ) : ℝ) = L := by simp
    have h2 : ((L + 1 - 2 : ℕ) : ℝ) = (L : ℝ) - 1 := by
      rw [show L + 1 - 2 = L - 1 by omega, Nat.cast_sub hL, Nat.cast_one]
    rw [h1, h2]
    ring
  · have hL' : (1 : ℝ) ≤ L := by exact_mod_cast hL
    have hc : 0 ≤ (2 * (L : ℝ) - 1) * (1 - δ) := by
      apply mul_nonneg <;> linarith
    exact mul_le_mul_of_nonneg_left hE hc

/-! ### The hard instance: node arithmetic and certificate -/

/-- Rank-`k` factorization helper: `(fun X Y => [X%k = Y%k] u(X/k) v(Y/k))` restricted to any
row/column subsets has rank at most `k`. -/
lemma rank_kron_outer_le {L k : ℕ} (hk : 0 < k) {ρ γ : Type*} [Fintype ρ] [Fintype γ]
    (r : ρ → Fin (dim L k)) (c : γ → Fin (dim L k)) (u v : ℕ → ℝ) :
    (Matrix.of fun (a : ρ) (b : γ) =>
        if (r a).val % k = (c b).val % k then u ((r a).val / k) * v ((c b).val / k) else 0).rank ≤ k := by
  have hfac : (Matrix.of fun (a : ρ) (b : γ) =>
        if (r a).val % k = (c b).val % k then u ((r a).val / k) * v ((c b).val / k) else 0)
      = (Matrix.of fun (a : ρ) (t : Fin k) => if (r a).val % k = t.val then u ((r a).val / k) else 0) *
        (Matrix.of fun (t : Fin k) (b : γ) => if t.val = (c b).val % k then v ((c b).val / k) else 0) := by
    ext a b
    simp only [Matrix.of_apply, Matrix.mul_apply]
    rw [Finset.sum_eq_single (⟨(c b).val % k, Nat.mod_lt _ hk⟩ : Fin k)]
    · by_cases h : (r a).val % k = (c b).val % k <;> simp [h]
    · intro t _ ht
      have : t.val ≠ (c b).val % k := fun h' => ht (Fin.ext h')
      simp [this]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [hfac]
  calc _ ≤ (Matrix.of fun (a : ρ) (t : Fin k) => if (r a).val % k = t.val then u ((r a).val / k) else 0).rank :=
        Matrix.rank_mul_le_left _ _
    _ ≤ Fintype.card (Fin k) := Matrix.rank_le_card_width _
    _ = k := Fintype.card_fin k



lemma inNode_iff {L k ℓ i : ℕ} (X : Fin (dim L k)) :
    inNode L k ℓ i X ↔ X.val / k / 2 ^ (L + 1 - ℓ) = i := by
  unfold inNode
  rw [Nat.div_div_eq_div_mul, mul_comm]

/-- Nodes of level `ℓ ≥ 1` never meet both halves: if `z ≥ 2^L` shares the node of `x`, then `x ≥ 2^L`. -/
lemma ge_half_of_same_node {L ℓ x z : ℕ} (hℓ : 1 ≤ ℓ) (hℓL : ℓ ≤ L)
    (hz : 2 ^ L ≤ z) (h : x / 2 ^ (L + 1 - ℓ) = z / 2 ^ (L + 1 - ℓ)) : 2 ^ L ≤ x := by
  have hpow : 2 ^ L = 2 ^ (ℓ - 1) * 2 ^ (L + 1 - ℓ) := by
    rw [← pow_add]; congr 1; omega
  have hpos : 0 < 2 ^ (L + 1 - ℓ) := by positivity
  have h1 : 2 ^ (ℓ - 1) ≤ z / 2 ^ (L + 1 - ℓ) := by
    rw [Nat.le_div_iff_mul_le hpos]; rw [hpow] at hz; exact hz
  rw [← h] at h1
  have h2 : 2 ^ (ℓ - 1) * 2 ^ (L + 1 - ℓ) ≤ x := by
    have := (Nat.le_div_iff_mul_le hpos).mp h1; exact this
  rw [hpow]; exact h2

/-- `p` and `p + 1` lie in the same node at every level `1 ≤ ℓ ≤ L` (they form a leaf). -/
lemma p_succ_same_node {L ℓ : ℕ} (hL : 2 ≤ L) (hℓL : ℓ ≤ L) :
    (pIdx L + 1) / 2 ^ (L + 1 - ℓ) = pIdx L / 2 ^ (L + 1 - ℓ) := by
  have hsplit : 2 ^ (L + 1 - ℓ) = 2 * 2 ^ (L - ℓ) := by
    rw [← pow_succ']; congr 1; omega
  have hev : pIdx L = 2 * (3 * 2 ^ (L - 2)) := by
    unfold pIdx
    have : 2 ^ (L - 1) = 2 * 2 ^ (L - 2) := by rw [← pow_succ']; congr 1; omega
    rw [this]; ring
  rw [hsplit, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, hev]
  congr 1
  omega

lemma pIdx_ge (L : ℕ) (hL : 2 ≤ L) : 2 ^ L ≤ pIdx L := by
  unfold pIdx
  have : 2 ^ L = 2 * 2 ^ (L - 1) := by rw [← pow_succ']; congr 1; omega
  omega

lemma cvec_zero_of_ge {L : ℕ} {s : ℝ} {x : ℕ} (hL : 2 ≤ L) (hx : 2 ^ L ≤ x) : cvec L s x = 0 := by
  unfold cvec
  have h1 : x ≠ 1 := by
    have : 4 ≤ 2 ^ L := by
      calc 4 = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ L := Nat.pow_le_pow_right (by norm_num) hL
    omega
  simp [h1, show ¬ (x < 2 ^ L) by omega]


/-! ### The certificate -/

theorem hard_certificate_isHSS (L k : ℕ) (hL : 2 ≤ L) (hk : 1 ≤ k) (δ : ℝ) :
    IsHSS L k (hardC L k δ) := by
  intro ℓ i hℓ hℓL _
  have hk0 : 0 < k := hk
  have hpg : 2 ^ L ≤ pIdx L + 1 := by have := pIdx_ge L hL; omega
  constructor
  · by_cases hP : (pIdx L + 1) / 2 ^ (L + 1 - ℓ) = i
    · have key : blockRow L k ℓ i (hardC L k δ) = Matrix.of fun (a : {x // inNode L k ℓ i x})
          (b : {y // ¬ inNode L k ℓ i y}) =>
          if (a.val).val % k = (b.val).val % k then
            (fun x : ℕ => if x = pIdx L + 1 then (1 : ℝ) else 0) ((a.val).val / k) *
              hvec L (1 - δ) ((b.val).val / k) else 0 := by
        ext a b
        have ha := (inNode_iff a.val).mp a.property
        have hc : cvec L (1 - δ) ((a.val).val / k) = 0 :=
          cvec_zero_of_ge hL (ge_half_of_same_node hℓ hℓL hpg (by rw [ha, hP]))
        simp only [blockRow, Matrix.submatrix_apply, Matrix.of_apply, hardC, kron, hardC1, hc,
          zero_mul, zero_add]
      rw [key]
      exact rank_kron_outer_le (L := L) hk0 (Subtype.val : {x // inNode L k ℓ i x} → Fin (dim L k))
        (Subtype.val : {y // ¬ inNode L k ℓ i y} → Fin (dim L k))
        (fun x : ℕ => if x = pIdx L + 1 then (1 : ℝ) else 0) (hvec L (1 - δ))
    · have key : blockRow L k ℓ i (hardC L k δ) = Matrix.of fun (a : {x // inNode L k ℓ i x})
          (b : {y // ¬ inNode L k ℓ i y}) =>
          if (a.val).val % k = (b.val).val % k then
            cvec L (1 - δ) ((a.val).val / k) *
              (fun y : ℕ => if y = pIdx L then (1 : ℝ) else 0) ((b.val).val / k) else 0 := by
        ext a b
        have ha := (inNode_iff a.val).mp a.property
        have hg : (a.val).val / k ≠ pIdx L + 1 := by
          intro h; apply hP; rw [← h]; exact ha
        simp only [blockRow, Matrix.submatrix_apply, Matrix.of_apply, hardC, kron, hardC1, hg,
          ite_false, zero_mul, add_zero]
      rw [key]
      exact rank_kron_outer_le (L := L) hk0 (Subtype.val : {x // inNode L k ℓ i x} → Fin (dim L k))
        (Subtype.val : {y // ¬ inNode L k ℓ i y} → Fin (dim L k))
        (cvec L (1 - δ)) (fun y : ℕ => if y = pIdx L then (1 : ℝ) else 0)
  · by_cases hP : pIdx L / 2 ^ (L + 1 - ℓ) = i
    · have key : blockCol L k ℓ i (hardC L k δ) = Matrix.of fun (a : {y // ¬ inNode L k ℓ i y})
          (b : {x // inNode L k ℓ i x}) =>
          if (a.val).val % k = (b.val).val % k then
            cvec L (1 - δ) ((a.val).val / k) *
              (fun y : ℕ => if y = pIdx L then (1 : ℝ) else 0) ((b.val).val / k) else 0 := by
        ext a b
        have ha : ¬ ((a.val).val / k / 2 ^ (L + 1 - ℓ) = i) :=
          fun h => a.property ((inNode_iff a.val).mpr h)
        have hg : (a.val).val / k ≠ pIdx L + 1 := by
          intro h; apply ha; rw [h, p_succ_same_node hL hℓL, hP]
        simp only [blockCol, Matrix.submatrix_apply, Matrix.of_apply, hardC, kron, hardC1, hg,
          ite_false, zero_mul, add_zero]
      rw [key]
      exact rank_kron_outer_le (L := L) hk0 (Subtype.val : {y // ¬ inNode L k ℓ i y} → Fin (dim L k))
        (Subtype.val : {x // inNode L k ℓ i x} → Fin (dim L k))
        (cvec L (1 - δ)) (fun y : ℕ => if y = pIdx L then (1 : ℝ) else 0)
    · have key : blockCol L k ℓ i (hardC L k δ) = Matrix.of fun (a : {y // ¬ inNode L k ℓ i y})
          (b : {x // inNode L k ℓ i x}) =>
          if (a.val).val % k = (b.val).val % k then
            (fun x : ℕ => if x = pIdx L + 1 then (1 : ℝ) else 0) ((a.val).val / k) *
              hvec L (1 - δ) ((b.val).val / k) else 0 := by
        ext a b
        have hb := (inNode_iff b.val).mp b.property
        have hf : (b.val).val / k ≠ pIdx L := by
          intro h; apply hP; rw [← h]; exact hb
        simp only [blockCol, Matrix.submatrix_apply, Matrix.of_apply, hardC, kron, hardC1, hf,
          ite_false, mul_zero, zero_add]
      rw [key]
      exact rank_kron_outer_le (L := L) hk0 (Subtype.val : {y // ¬ inNode L k ℓ i y} → Fin (dim L k))
        (Subtype.val : {x // inNode L k ℓ i x} → Fin (dim L k))
        (fun x : ℕ => if x = pIdx L + 1 then (1 : ℝ) else 0) (hvec L (1 - δ))


lemma hard_diff_entry (L k : ℕ) (hk : 1 ≤ k) (δ : ℝ) (X Y : Fin (dim L k)) :
    (hardA L k δ - hardC L k δ) X Y = if Y.val = 2 ^ L * k + X.val ∧ X.val < k then 1 else 0 := by
  have hk0 : 0 < k := hk
  simp only [Matrix.sub_apply, hardA, hardC, kron, hardA1]
  by_cases hm : X.val % k = Y.val % k
  · simp only [hm, ite_true, add_sub_cancel_left]
    by_cases hc : Y.val = 2 ^ L * k + X.val ∧ X.val < k
    · obtain ⟨hY, hX⟩ := hc
      have h1 : X.val / k = 0 := Nat.div_eq_of_lt hX
      have h2 : Y.val / k = 2 ^ L := by
        rw [hY, mul_comm (2 ^ L) k, Nat.mul_add_div hk0, Nat.div_eq_of_lt hX, add_zero]
      rw [if_pos (And.intro hY hX)]
      simp [h1, h2]
    · rw [if_neg hc]
      by_cases h1 : X.val / k = 0
      · by_cases h2 : Y.val / k = 2 ^ L
        · exfalso; apply hc
          have hX : X.val < k := by
            rcases Nat.lt_or_ge X.val k with h | h
            · exact h
            · exfalso; have := Nat.div_pos h hk0; omega
          refine ⟨?_, hX⟩
          have hd := Nat.div_add_mod Y.val k
          rw [h2, ← hm, Nat.mod_eq_of_lt hX] at hd
          rw [← hd]; ring
        · simp [h1, h2]
      · simp [h1]
  · have : ¬ (Y.val = 2 ^ L * k + X.val ∧ X.val < k) := by
      rintro ⟨hY, hX⟩; apply hm
      rw [hY, mul_comm (2 ^ L) k, Nat.mul_add_mod]
    rw [if_neg hm, if_neg hm, sub_zero, if_neg this]

theorem hard_certificate_err (L k : ℕ) (hk : 1 ≤ k) (δ : ℝ) :
    frob2 (hardA L k δ - hardC L k δ) = k := by
  unfold frob2
  simp_rw [hard_diff_entry L k hk δ]
  have hsq : ∀ (P : Prop) [Decidable P], ((if P then (1 : ℝ) else 0) ^ 2) = if P then 1 else 0 := by
    intro P _; split_ifs <;> norm_num
  simp_rw [hsq]
  have hinner : ∀ X : Fin (dim L k),
      (∑ Y : Fin (dim L k), if Y.val = 2 ^ L * k + X.val ∧ X.val < k then (1 : ℝ) else 0)
        = if X.val < k then 1 else 0 := by
    intro X
    by_cases hX : X.val < k
    · have hlt : 2 ^ L * k + X.val < dim L k := by
        show 2 ^ L * k + X.val < 2 ^ (L + 1) * k
        have e1 : 2 ^ (L + 1) * k = 2 ^ L * k + 2 ^ L * k := by ring
        have e2 : k ≤ 2 ^ L * k := Nat.le_mul_of_pos_left k (by positivity)
        omega
      rw [if_pos hX]
      rw [Finset.sum_eq_single (⟨2 ^ L * k + X.val, hlt⟩ : Fin (dim L k))]
      · simp [hX]
      · intro Y _ hY
        have : Y.val ≠ 2 ^ L * k + X.val := fun h => hY (Fin.ext h)
        simp [this]
      · intro h; exact absurd (Finset.mem_univ _) h
    · rw [if_neg hX]
      apply Finset.sum_eq_zero
      intro Y _
      simp [hX]
  simp_rw [hinner]
  have hk_le : k ≤ dim L k := by
    show k ≤ 2 ^ (L + 1) * k
    exact Nat.le_mul_of_pos_left k (by positivity)
  rw [Fin.sum_univ_eq_sum_range (fun x => if x < k then (1 : ℝ) else 0) (dim L k)]
  rw [← Finset.sum_range_add_sum_Ico _ hk_le]
  have h1 : ∑ x ∈ Finset.range k, (if x < k then (1 : ℝ) else 0) = k := by
    rw [Finset.sum_congr rfl (fun x hx => if_pos (Finset.mem_range.mp hx))]
    simp
  have h2 : ∑ x ∈ Finset.Ico k (dim L k), (if x < k then (1 : ℝ) else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    have := (Finset.mem_Ico.mp hx).1
    rw [if_neg (by omega)]
  rw [h1, h2, add_zero]

end HSSApprox
