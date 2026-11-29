import Theory.R1Hyp
import Theory.R1Conclusion

/-!
# Proofs

Every statement of `Theory/Statements.lean`, with the same name and type, and a complete proof (no `sorry`, no new
axioms). Helper modules: `Theory/R1Setup.lean` (the counterexample), `Theory/R1Kappa.lean` (one-dimensional facts),
`Theory/R1Hyp.lean` (the hypotheses of GKLS Theorem 3 hold), `Theory/R1Conclusion.lean` (its conclusion fails).
`Theory.Statements` is not imported.
-/

namespace Cubature

open MeasureTheory Filter Topology ProbabilityTheory

/-- **R1 — the condition `r_j ≥ ∑_{k≠j} r_k` of GKLS Theorem 3 cannot be weakened.**

Let `d = n + 1`, `j ∈ {1,…,d}`, `p ∈ [1, ∞)`, and let `r ∈ ℕ^d` be any multi-index with `1 ≤ r_j < ∑_{k ≠ j} r_k`
(i.e. violating the hypothesis `r_j ≥ ∑_{k≠j} r_k ≥ 1` of GKLS Theorem 3, and nothing else). Take for `ρ` the standard
Gaussian density and for the weights `ζ_i = ρ` (`i = 0, 1, 2, …`; this satisfies the conditions of GKLS §5.1:
`ρ = ζ_0 ≤ ζ_1 ≤ ⋯`, all continuous and integrable). Then there are `θ`, `φ` satisfying every other hypothesis of
GKLS Theorem 3:
* `θ, φ ∈ W^r_{d,p,ζ,mix} ∩ C^r_mix(ℝ^d)`;
* `D_j φ > 0` everywhere and `φ(x) → ∞` as `x_j → ∞` for every `x_{-j}`;
* the zero set is the graph of an implicit function `ψ` over all of `ℝ^{d-1}` (so `U_j = ℝ^{d-1}`), condition (h1)
  holds, and condition (h2) holds for every function `h` of the form (h) — for all `a, b, c` and all multi-indices
  `γ⁽ⁱ⁾ ≤ r`, `η ≤ r` (a superset of the family that GKLS Theorem 3 requires) and every `α ≤ r` with `α_j = 0`;

but the preintegrated function `P_j f`, `f = θ · ind(φ)`, is **not** in `C^{r_{-j}}_mix(ℝ^{d-1})`, so the
conclusion `P_j f ∈ W^{r_{-j}}_{d-1,p,ζ} ∩ C^{r_{-j}}_mix(ℝ^{d-1})` of GKLS Theorem 3 fails. More strongly, for every
list of coordinates `l` of length `> r_j` (any multi-index of order `> r_j`, in any order of differentiation) the
iterated classical partial derivatives of `P_j f` along `l` do not all exist with continuous intermediate
derivatives. -/
theorem gkls_mixed_condition_sharp {n : ℕ} (j : Fin (n + 1)) (r : Fin (n + 1) → ℕ)
    (hrj : 1 ≤ r j) (hviol : r j < ∑ k : Fin n, r (j.succAbove k)) (p : ℝ) (hp : 1 ≤ p) :
    ∃ θ φ : (Fin (n + 1) → ℝ) → ℝ, ∃ ψ : (Fin n → ℝ) → ℝ,
      -- θ, φ ∈ W^r_{d,p,ζ,mix} ∩ C^r_mix(ℝ^d), with ζ_i = ρ = standard Gaussian density for all i
      WMixCMix r p (fun _ => gaussianPDFReal 0 1) θ ∧
      WMixCMix r p (fun _ => gaussianPDFReal 0 1) φ ∧
      -- (D_j φ)(x) > 0 for all x
      (∀ x, LineDifferentiableAt ℝ φ x (Pi.single j 1) ∧ 0 < partialDeriv j φ x) ∧
      -- φ(x) → ∞ as x_j → ∞, for every x_{-j}
      (∀ y, Tendsto (fun t => φ (Fin.insertNth j t y)) atTop atTop) ∧
      -- ψ is the implicit function: φ(x_j, y) = 0 iff x_j = ψ(y); in particular U_j = ℝ^{d-1}
      (∀ y t, φ (Fin.insertNth j t y) = 0 ↔ t = ψ y) ∧
      -- condition (h1)
      (∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ),
        ∀ y₀ ∈ frontier (zeroSetProjection j φ) ∩ (zeroSetProjection j φ)ᶜ,
          Tendsto (gklsH j θ φ (gaussianPDFReal 0 1) ψ η γ b c)
            (𝓝[zeroSetProjection j φ] y₀) (𝓝 0)) ∧
      -- condition (h2)
      (∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ) (α : Fin n → ℕ),
        multiIndex η ≤ r → (∀ g ∈ γ, multiIndex g ≤ r) → α ≤ (fun k => r (j.succAbove k)) →
          IntegrableOn
            (fun y => |gklsH j θ φ (gaussianPDFReal 0 1) ψ η γ b c y| ^ p *
              productWeight (fun _ => gaussianPDFReal 0 1) α y)
            (zeroSetProjection j φ)) ∧
      -- the conclusion of GKLS Theorem 3 fails: P_j f ∉ C^{r_{-j}}_mix(ℝ^{d-1}) ...
      ¬ CMix (fun k => r (j.succAbove k))
          (preint j (gaussianPDFReal 0 1) (fun x => θ x * ind (φ x))) ∧
      -- ... and no classical derivative of P_j f of order > r_j, in any order, exists with continuous
      -- intermediate derivatives
      (∀ l : List (Fin n), r j < l.length →
        ¬ (PartialsExist l (preint j (gaussianPDFReal 0 1) (fun x => θ x * ind (φ x))) ∧
            ∀ l' : List (Fin n), l' <:+ l →
              Continuous (iterPartial l' (preint j (gaussianPDFReal 0 1) (fun x => θ x * ind (φ x)))))) := by
  exact ⟨R1.θ n, R1.φ n (r j) j, R1.ψimp n (r j),
    R1.hyp_θ_WMixCMix r p hp, R1.hyp_φ_WMixCMix j r rfl hrj p hp, R1.hyp_Djφ_pos j hrj,
    R1.hyp_tendsto j, R1.hyp_implicit j, R1.hyp_h1 j, R1.hyp_h2 j r rfl hrj p hp,
    R1.not_CMix_preint n (r j) hrj j _ hviol, R1.no_high_partials_preint n (r j) hrj j⟩

end Cubature
