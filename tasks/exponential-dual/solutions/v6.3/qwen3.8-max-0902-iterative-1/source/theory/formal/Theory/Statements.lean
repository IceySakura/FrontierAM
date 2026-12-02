import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Statement layer

Formal statements of the results claimed in `THEORY.md`, each with the proof `sorry`.
`Theory/Proofs.lean` repeats every statement verbatim with a complete proof.

Reading guide — what the symbols mean (details and citations in `Theory/Proofs.lean` and in
`THEORY.md` §1–§3):

* `n`, `lam : Fin n → ℝ`, `w : Fin n → ℝ` are the spectral data of the pair `(A,b)`:
  `A = U diag(lam) Uᵀ` with `0 ≤ lam i` (`A` symmetric positive semidefinite, possibly singular)
  and `w i = (uᵢᵀb)²/‖b‖²` the atoms of the spectral measure `μ_b`. Hence for any Borel `g`,
  `‖g(A)b‖₂² / ‖b‖² = Σ i, w i * g (lam i) ^ 2`, which is why everything below is stated as sums.
* `t > 0` and `f i = Real.exp (-t * lam i)` is `f(x) = e^{-tx}` evaluated on the spectrum.
* `p : Fin n → ℝ` holds the values at `lam i` of the polynomial `p_m ∈ Π_{m-1}` that interpolates
  `f` at the Ritz values `θ_1 < … < θ_m` of the `m`-step Lanczos process for `(A,b)`. By Saad's
  identity `lan_m(f) = p_m(A)b`, so `Σ i, w i * (f i - p i)^2` is `‖e^{-tA}b - lan_m(f)‖₂²/‖b‖²`.
* `ω : Fin n → ℝ` holds `ω_m(lam i)` for the monic polynomial `ω_m(x) = Π_j (x - θ_j)`, which is
  the degree-`m` orthogonal polynomial of `μ_b`; `hω` says `‖ω_m‖_{L²(μ_b)} > 0`, i.e.
  `dim K_m(A,b) = m`.
* `σ : Fin n → ℝ` holds `σ_m(lam i) = |f[θ_1,…,θ_m,lam i]|`, the absolute divided difference, so
  that Hermite's formula reads `f - p_m = σ_m · ω_m` (hypothesis `hHermite`). For `f(x)=e^{-tx}`
  the Hermite–Genocchi formula gives `σ_m(x) = t^m ∫_{Δ_m} e^{-t(Σ_j α_j θ_j + α_{m+1} x)} dα > 0`
  of constant sign and monotone decreasing in `x`, whence the bounds `a ≤ σ i ≤ b`;
  `R_m := b/a` is the oscillation ratio of `THEORY.md`.
* `E ≥ 0` stands for `E_{m-1}(f)/‖b‖ = min_{deg q < m} ‖f(A)b - q(A)b‖₂/‖b‖`, the best
  approximation error from the same Krylov space `K_m(A,b)`. Hypothesis `hE` is the duality bound of
  Lemma 2.3 of `THEORY.md`: since `ω_m ⊥ Π_{m-1}` in `L²(μ_b)`,
  `E · ‖ω_m‖_{L²(μ_b)} ≥ |⟨f,ω_m⟩| = ∫ σ_m ω_m² dμ_b`.

Under those hypotheses, `lanczos_exp_near_optimal` is Theorem 3.1 of `THEORY.md`:

```
  ‖e^{-tA}b - lan_m‖₂ ≤ ½(√R_m + 1/√R_m) · min_{deg q < m} ‖e^{-tA}b - q(A)b‖₂
```

— a comparison with the best approximation **from the same Krylov space**, at the **single time
`s = t`** (no `max_{0≤s≤t}`) and with **no degree discount** (`deg q < m`, not `< m-2`), which is
the affirmative answer to the question left open in Druskin–Greenbaum–Knizhnerman,
*Using nonorthogonal Lanczos vectors in the computation of matrix functions*,
SIAM J. Sci. Comput. 19(1) (1998) 38–54, eq. (45).
-/

namespace LanczosExp

open Finset Real

theorem kantorovich_sum (n : ℕ) (ν σ : Fin n → ℝ) (a b : ℝ)
    (hν : ∀ i, 0 ≤ ν i) (ha : 0 < a) (hab : a ≤ b)
    (hσ : ∀ i, a ≤ σ i ∧ σ i ≤ b) :
    (∑ i, ν i * σ i ^ 2) * (∑ i, ν i) ≤
      ((a + b) ^ 2 / (4 * a * b)) * (∑ i, ν i * σ i) ^ 2 := by
  sorry

theorem half_sqrt_ratio_eq (a b : ℝ) (ha : 0 < a) (hab : a ≤ b) :
    Real.sqrt ((a + b) ^ 2 / (4 * a * b)) =
      (1 / 2) * (Real.sqrt (b / a) + Real.sqrt (a / b)) := by
  sorry

private theorem E_nonneg_of_duality (n : ℕ) (w σ ω : Fin n → ℝ) (E : ℝ)
    (hw : ∀ i, 0 ≤ w i) (a : ℝ) (ha : 0 < a) (hσ : ∀ i, a ≤ σ i)
    (hω : 0 < ∑ i, w i * ω i ^ 2)
    (hE : E * Real.sqrt (∑ i, w i * ω i ^ 2) ≥ ∑ i, w i * σ i * ω i ^ 2) : 0 ≤ E := by
  sorry

theorem lanczos_exp_near_optimal_sq
    (n : ℕ) (lam w p σ ω : Fin n → ℝ) (t E a b : ℝ)
    (hlam : ∀ i, 0 ≤ lam i) (hw : ∀ i, 0 ≤ w i) (ht : 0 < t)
    (ha : 0 < a) (hab : a ≤ b)
    (hσ : ∀ i, a ≤ σ i ∧ σ i ≤ b)
    (hHermite : ∀ i, Real.exp (-t * lam i) - p i = σ i * ω i)
    (hω : 0 < ∑ i, w i * ω i ^ 2)
    (hE : E * Real.sqrt (∑ i, w i * ω i ^ 2) ≥ ∑ i, w i * σ i * ω i ^ 2) :
    ∑ i, w i * (Real.exp (-t * lam i) - p i) ^ 2 ≤
      ((a + b) ^ 2 / (4 * a * b)) * E ^ 2 := by
  sorry

theorem lanczos_exp_near_optimal
    (n : ℕ) (lam w p σ ω : Fin n → ℝ) (t E a b : ℝ)
    (hlam : ∀ i, 0 ≤ lam i) (hw : ∀ i, 0 ≤ w i) (ht : 0 < t)
    (ha : 0 < a) (hab : a ≤ b)
    (hσ : ∀ i, a ≤ σ i ∧ σ i ≤ b)
    (hHermite : ∀ i, Real.exp (-t * lam i) - p i = σ i * ω i)
    (hω : 0 < ∑ i, w i * ω i ^ 2)
    (hE : E * Real.sqrt (∑ i, w i * ω i ^ 2) ≥ ∑ i, w i * σ i * ω i ^ 2) :
    Real.sqrt (∑ i, w i * (Real.exp (-t * lam i) - p i) ^ 2) ≤
      (1 / 2) * (Real.sqrt (b / a) + Real.sqrt (a / b)) * E := by
  sorry

end LanczosExp
