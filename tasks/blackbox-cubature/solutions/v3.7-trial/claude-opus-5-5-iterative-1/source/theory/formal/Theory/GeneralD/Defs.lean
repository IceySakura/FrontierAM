import Theory.Defs

/-!
# Definitions for the general-dimension case

Variables: `t ∈ ℝ` (preintegration / vertical variable) and `y ∈ ℝ^m` (`y : Fin m → ℝ`,
`m = d - 1` transverse variables, with the sup norm `‖y‖ = max_k |y_k|`).

* `pdt G`, `pdk k G`: classical partial derivatives `∂_t G`, `∂_{y_k} G` of `G : ℝ × ℝ^m → ℝ`
  (one-variable derivatives along coordinate lines).
* `pdy k F`: classical partial derivative `∂_{y_k} F` of `F : ℝ^m → ℝ`.
* `MixK a β G`: all classical mixed partial derivatives of `G` with at most `a` derivatives in `t`
  and at most `β k` derivatives in `y_k` (taken in any order) exist everywhere, are continuous and
  have polynomial growth (`|·| ≤ C (1 + |t| + ‖y‖)^N`). This is the class `K` of mixed smoothness
  `(a, β)` with polynomially bounded partial derivatives.
* `MixB β F`: the same for `F : ℝ^m → ℝ` (mixed orders `≤ β`, growth `≤ C (1 + ‖y‖)^N`).
* `preintKinkD φ y = ∫ max(φ(t, y), 0) ρ(t) dt`.
* `iterPartial L F`: the iterated partial derivative `∂_{y_{L_n}} ⋯ ∂_{y_{L_1}} F`
  (first differentiate in `y_{L_1}`, then `y_{L_2}`, ...).
-/

namespace Cubature.GeneralD

variable {m : ℕ}

/-- Partial derivative `∂_t G` of `G : ℝ × ℝ^m → ℝ`. -/
noncomputable def pdt (G : ℝ × (Fin m → ℝ) → ℝ) : ℝ × (Fin m → ℝ) → ℝ :=
  fun p => deriv (fun s => G (s, p.2)) p.1

/-- Partial derivative `∂_{y_k} G` of `G : ℝ × ℝ^m → ℝ`. -/
noncomputable def pdk (k : Fin m) (G : ℝ × (Fin m → ℝ) → ℝ) : ℝ × (Fin m → ℝ) → ℝ :=
  fun p => deriv (fun s => G (p.1, Function.update p.2 k s)) (p.2 k)

/-- Partial derivative `∂_{y_k} F` of `F : ℝ^m → ℝ`. -/
noncomputable def pdy (k : Fin m) (F : (Fin m → ℝ) → ℝ) : (Fin m → ℝ) → ℝ :=
  fun y => deriv (fun s => F (Function.update y k s)) (y k)

/-- **Class `K` of mixed smoothness `(a, β)`** for `G : ℝ × ℝ^m → ℝ`: `G` is continuous and of
polynomial growth; if `a > 0`, `G` is differentiable in `t` everywhere and `∂_t G` is in the class
`(a - 1, β)`; for every `k` with `β k > 0`, `G` is differentiable in `y_k` everywhere and `∂_{y_k} G`
is in the class `(a, β - e_k)`. Equivalently: all classical mixed partial derivatives with at most
`a` derivatives in `t` and at most `β k` derivatives in `y_k`, in any order, exist everywhere, are
continuous and polynomially bounded. -/
inductive MixK : ℕ → (Fin m → ℕ) → (ℝ × (Fin m → ℝ) → ℝ) → Prop
  | intro {a : ℕ} {β : Fin m → ℕ} {G : ℝ × (Fin m → ℝ) → ℝ}
      (cont : Continuous G)
      (growth : ∃ C : ℝ, ∃ N : ℕ, ∀ t y, |G (t, y)| ≤ C * (1 + |t| + ‖y‖) ^ N)
      (diff_t : 0 < a → ∀ t y, DifferentiableAt ℝ (fun s => G (s, y)) t)
      (mix_t : 0 < a → MixK (a - 1) β (pdt G))
      (diff_y : ∀ k, 0 < β k → ∀ t y,
        DifferentiableAt ℝ (fun s => G (t, Function.update y k s)) (y k))
      (mix_y : ∀ k, 0 < β k → MixK a (Function.update β k (β k - 1)) (pdk k G)) :
      MixK a β G

/-- **Mixed smoothness `β` with polynomially bounded partial derivatives** for `F : ℝ^m → ℝ`:
`F` is continuous and of polynomial growth, and for every `k` with `β k > 0`, `F` is
differentiable in `y_k` everywhere and `∂_{y_k} F` has mixed smoothness `β - e_k`. Equivalently:
all classical mixed partial derivatives `∂^γ F`, `γ ≤ β` (in any order), exist everywhere, are
continuous and polynomially bounded. -/
inductive MixB : (Fin m → ℕ) → ((Fin m → ℝ) → ℝ) → Prop
  | intro {β : Fin m → ℕ} {F : (Fin m → ℝ) → ℝ}
      (cont : Continuous F)
      (growth : ∃ C : ℝ, ∃ N : ℕ, ∀ y, |F y| ≤ C * (1 + ‖y‖) ^ N)
      (diff_y : ∀ k, 0 < β k → ∀ y, DifferentiableAt ℝ (fun s => F (Function.update y k s)) (y k))
      (mix_y : ∀ k, 0 < β k → MixB (Function.update β k (β k - 1)) (pdy k F)) :
      MixB β F

/-- Preintegrated kink in dimension `d = m + 1`: `P(y) = ∫ max(φ(t, y), 0) ρ(t) dt`. -/
noncomputable def preintKinkD (φ : ℝ × (Fin m → ℝ) → ℝ) (y : Fin m → ℝ) : ℝ :=
  ∫ t, max (φ (t, y)) 0 * stdNormalPDF t

/-- Iterated partial derivative: `iterPartial [k₁, …, kₙ] F = ∂_{y_{kₙ}} ⋯ ∂_{y_{k₁}} F`. -/
noncomputable def iterPartial : List (Fin m) → ((Fin m → ℝ) → ℝ) → ((Fin m → ℝ) → ℝ)
  | [], F => F
  | k :: L, F => iterPartial L (pdy k F)

end Cubature.GeneralD
