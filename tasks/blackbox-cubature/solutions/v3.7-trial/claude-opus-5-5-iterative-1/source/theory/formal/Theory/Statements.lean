import Theory.Defs
import Theory.GeneralD.Defs
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs

/-!
# Statement layer

Formal statements (each proved by `sorry` here; `Theory/Proofs.lean` repeats them verbatim with
complete proofs). The definitions `stdNormalPDF` (standard normal density
`ρ(t) = exp(-t²/2)/√(2π)`) and `preintKink` (`preintKink φ y = ∫ max(φ(t, y), 0) ρ(t) dt`) are in
`Theory/Defs.lean`.

Conventions: `φ : ℝ × ℝ → ℝ`, the first coordinate `t` is the preintegration ("vertical") variable,
the second coordinate `y` is the transverse variable. Partial derivatives are written with Mathlib's
one-variable `deriv` / `iteratedDeriv` along the coordinate lines:
`∂₁φ(t, y) = deriv (fun t' => φ (t', y)) t`, `∂₂^b φ(t, y) = iteratedDeriv b (fun y' => φ (t, y')) y`.
-/

namespace Cubature

/-- **First derivative of the preintegrated kink (d = 2).** If `φ` is continuous, strictly
increasing in `t` with `∂₁φ ≥ δ > 0`, differentiable in `y` with continuous `∂₂φ`, and `φ`, `∂₂φ`
have polynomial growth, then `P(y) = ∫ max(φ(t, y), 0) ρ(t) dt` is differentiable with
`P'(y) = ∫_{ {t | φ(t, y) > 0} } ∂₂φ(t, y) ρ(t) dt` (no boundary term). -/
theorem kink_preint_hasDerivAt (φ : ℝ × ℝ → ℝ) (δ : ℝ) (hδ : 0 < δ) (hφ : Continuous φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : Continuous fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ t y : ℝ,
      |φ (t, y)| ≤ C * (1 + |t| + |y|) ^ N ∧
      |deriv (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N)
    (y : ℝ) :
    HasDerivAt (preintKink φ)
      (∫ t in {t : ℝ | 0 < φ (t, y)}, deriv (fun y' => φ (t, y')) y * stdNormalPDF t) y := by
  sorry

/-- **Boundary case `r₁ = r₂ - 1` of the preintegration smoothing theorem, d = 2.**
Let `n ≥ 1` (`n` plays the role of the transverse smoothness `r₂`). Assume
* `φ ∈ C^{n-1}(ℝ²)` (for `n = 1`: `φ` continuous);
* `φ` is differentiable in `y` and `∂₂φ ∈ C^{n-1}(ℝ²)`;
* `∂₁φ ≥ δ > 0` everywhere (monotone in the preintegration variable `t`);
* polynomial growth: `|∂₂^b φ(t, y)| ≤ C (1 + |t| + |y|)^N` for all `b ≤ n`.
Then the preintegrated kink `P(y) = ∫ max(φ(t, y), 0) ρ(t) dt` is `C^n` on `ℝ`. -/
theorem kink_preint_contDiff_boundary (φ : ℝ × ℝ → ℝ) (n : ℕ) (hn : 1 ≤ n) (δ : ℝ) (hδ : 0 < δ)
    (hφ : ContDiff ℝ (n - 1 : ℕ) φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : ContDiff ℝ (n - 1 : ℕ) fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
      |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N) :
    ContDiff ℝ n (preintKink φ) := by
  sorry

/-- **Weighted Sobolev regularity of the preintegrated kink (d = 2, boundary case).**
Under the hypotheses of `kink_preint_contDiff_boundary` and, in addition, polynomial growth of all
partial derivatives of `φ` of total order `≤ n - 1` (`‖D^i φ(x)‖ ≤ C (1 + ‖x‖)^N`, `i ≤ n - 1`, where
`D^i φ = iteratedFDeriv ℝ i φ` is the `i`-th Fréchet derivative, whose operator norm dominates every
partial derivative of order `i`, and `‖x‖ = max(|t|, |y|)` is the norm of `ℝ × ℝ`),
the preintegrated kink `P(y) = ∫ max(φ(t, y), 0) ρ(t) dt` is `C^n`, all its derivatives of order
`≤ n` have polynomial growth, and `∫ |P^{(k)}(y)|^p ρ(y) dy < ∞` for every `k ≤ n` and
`1 ≤ p < ∞` (so `P` lies in the Gaussian-weighted Sobolev spaces `W^{n,p}_ρ`). -/
theorem kink_preint_weightedSobolev (φ : ℝ × ℝ → ℝ) (n : ℕ) (hn : 1 ≤ n) (δ : ℝ) (hδ : 0 < δ)
    (hφ : ContDiff ℝ (n - 1 : ℕ) φ)
    (hφ₁ : ∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
      δ ≤ deriv (fun t' => φ (t', y)) t)
    (hφ₂_diff : ∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y)
    (hφ₂ : ContDiff ℝ (n - 1 : ℕ) fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2)
    (hgrowth : ∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
      |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N)
    (hgrowth_all : ∃ C : ℝ, ∃ N : ℕ, ∀ i ≤ n - 1, ∀ x : ℝ × ℝ,
      ‖iteratedFDeriv ℝ i φ x‖ ≤ C * (1 + ‖x‖) ^ N) :
    ContDiff ℝ n (preintKink φ) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ k ≤ n, ∀ y : ℝ,
        |iteratedDeriv k (preintKink φ) y| ≤ C * (1 + |y|) ^ N) ∧
      ∀ k ≤ n, ∀ p : ℝ, 1 ≤ p →
        MeasureTheory.Integrable
          (fun y => |iteratedDeriv k (preintKink φ) y| ^ p * stdNormalPDF y) := by
  sorry

/-- **Non-vacuity of the hypotheses.** For every `n`, the function `φ(t, y) = t + sin y` satisfies
all hypotheses of `kink_preint_contDiff_boundary` and `kink_preint_weightedSobolev` (with `δ = 1`). -/
theorem kink_hypotheses_example (n : ℕ) :
    let φ : ℝ × ℝ → ℝ := fun p => p.1 + Real.sin p.2
    ContDiff ℝ (n - 1 : ℕ) φ ∧
      (∀ t y : ℝ, DifferentiableAt ℝ (fun t' => φ (t', y)) t ∧
        1 ≤ deriv (fun t' => φ (t', y)) t) ∧
      (∀ t y : ℝ, DifferentiableAt ℝ (fun y' => φ (t, y')) y) ∧
      ContDiff ℝ (n - 1 : ℕ) (fun p : ℝ × ℝ => deriv (fun y' => φ (p.1, y')) p.2) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ b ≤ n, ∀ t y : ℝ,
        |iteratedDeriv b (fun y' => φ (t, y')) y| ≤ C * (1 + |t| + |y|) ^ N) ∧
      (∃ C : ℝ, ∃ N : ℕ, ∀ i ≤ n - 1, ∀ x : ℝ × ℝ,
        ‖iteratedFDeriv ℝ i φ x‖ ≤ C * (1 + ‖x‖) ^ N) := by
  sorry

/-- **General dimension `d = m + 1`, mixed smoothness (Target F, classical and weighted Sobolev
part, boundary case `r_t = R - 1` included).** Here `t` is the preintegration variable and
`y ∈ ℝ^m` (`y : Fin m → ℝ`) are the transverse variables, with mixed orders `r_t` (in `t`) and
`r = (r_k)` (in the `y_k`), `R = ∑ r_k`. Assume
* `GeneralD.MixK r_t r φ` (class `K`): all classical mixed partial derivatives of `φ` with at most
  `r_t` derivatives in `t` and at most `r k` derivatives in `y_k` (in any order) exist everywhere,
  are continuous, and have polynomial growth `≤ C (1 + |t| + ‖y‖)^N`;
* `∂_t φ ≥ δ > 0`;
* `r_t ≥ max(1, R - 1)`.
Then the preintegrated kink `P(y) = ∫ max(φ(t, y), 0) ρ(t) dt` satisfies `GeneralD.MixB r P`: all
classical mixed partial derivatives `∂^γ P`, `γ ≤ r` (in any order), exist everywhere, are
continuous and polynomially bounded; and every iterated partial derivative
`∂_{y_{k_n}} ⋯ ∂_{y_{k_1}} P` with at most `r k` derivatives in each `y_k` lies in `L^p` of the
product Gaussian measure `∏_k ρ(y_k) dy` for every `1 ≤ p < ∞`. -/
theorem kink_preint_mixed_general (m : ℕ) (rt : ℕ) (r : Fin m → ℕ)
    (φ : ℝ × (Fin m → ℝ) → ℝ) (δ : ℝ) (hδ : 0 < δ) (hK : GeneralD.MixK rt r φ)
    (hrt : 1 ≤ rt) (hR : ∑ k, r k ≤ rt + 1)
    (hφt : ∀ (t : ℝ) (y : Fin m → ℝ), δ ≤ deriv (fun s => φ (s, y)) t) :
    GeneralD.MixB r (GeneralD.preintKinkD φ) ∧
      ∀ L : List (Fin m), (∀ k, L.count k ≤ r k) → ∀ p : ℝ, 1 ≤ p →
        MeasureTheory.Integrable (fun y : Fin m → ℝ =>
          |GeneralD.iterPartial L (GeneralD.preintKinkD φ) y| ^ p * ∏ k, stdNormalPDF (y k)) := by
  sorry

/-- **Non-vacuity of the general-dimension hypotheses.** For all `m`, `r_t` and `r`, the function
`φ(t, y) = t + ∑_k sin y_k` belongs to the class `GeneralD.MixK r_t r` and satisfies
`∂_t φ = 1 ≥ 1` (so `kink_preint_mixed_general` applies with `δ = 1` whenever
`r_t ≥ max(1, ∑ r_k - 1)`). -/
theorem kink_hypotheses_example_general (m rt : ℕ) (r : Fin m → ℕ) :
    GeneralD.MixK rt r (fun p : ℝ × (Fin m → ℝ) => p.1 + ∑ k, Real.sin (p.2 k)) ∧
      ∀ (t : ℝ) (y : Fin m → ℝ), 1 ≤ deriv (fun s : ℝ => s + ∑ k, Real.sin (y k)) t := by
  sorry

end Cubature
