import Mathlib

/-!
# Shared definitions for the statements of `THEORY.md`

The objects of Griewank, Kuo, Leövey, Sloan, *High dimensional integration of kinks and jumps — smoothing by
preintegration*, J. Comput. Appl. Math. 344 (2018) 259–274 (arXiv:1712.00920), Section 5:

* classical partial derivatives `D_i g` and iterated (mixed) partial derivatives `D^α g`;
* the space `C^r_mix(ℝⁿ)` of functions whose classical derivatives `D^α g`, `α ≤ r`, are continuous everywhere;
* the weighted Sobolev space of dominating mixed smoothness `W^r_{n,p,ζ,mix}` with the product weights
  `ζ_{n,α}(x) = ∏_k ζ_{α_k}(x_k)` (for functions in `C^r_mix` the weak derivatives are the classical ones, so
  `W^r_{n,p,ζ,mix} ∩ C^r_mix` is: in `C^r_mix` and `∫ |D^α g|^p ζ_{n,α} < ∞` for every `α ≤ r`);
* the preintegration operator `(P_j f)(y) = ∫ f(x_j = t, x_{-j} = y) ρ(t) dt`;
* the functions `h` of the GKLS conditions (h)–(h2).

Points of `ℝⁿ` are functions `Fin n → ℝ` (with the product Lebesgue measure `volume`). A point of `ℝ^{d}`,
`d = n + 1`, is written `x = (x_j, x_{-j})` via `Fin.insertNth j x_j x_{-j}`.
-/

namespace Cubature

open MeasureTheory

variable {n : ℕ}

/-- Classical partial derivative `(D_i g)(x) = d/dt g(x + t e_i)|_{t=0}` (Mathlib's `lineDeriv` in the direction
of the unit vector `e_i = Pi.single i 1`; it takes the junk value `0` where the derivative does not exist, which is
why existence is recorded separately in `PartialsExist`). -/
noncomputable def partialDeriv (i : Fin n) (g : (Fin n → ℝ) → ℝ) : (Fin n → ℝ) → ℝ :=
  fun x => lineDeriv ℝ g x (Pi.single i 1)

/-- Iterated classical partial derivative along a list of coordinates:
`iterPartial [i₁, i₂, …, i_k] g = D_{i₁} (D_{i₂} ( ⋯ (D_{i_k} g)))`
(the last coordinate of the list is differentiated first). -/
noncomputable def iterPartial : List (Fin n) → ((Fin n → ℝ) → ℝ) → (Fin n → ℝ) → ℝ
  | [], g => g
  | i :: l, g => partialDeriv i (iterPartial l g)

/-- Every partial derivative taken in `iterPartial l g` exists (as a classical derivative) at every point. -/
def PartialsExist : List (Fin n) → ((Fin n → ℝ) → ℝ) → Prop
  | [], _ => True
  | i :: l, g => PartialsExist l g ∧ ∀ x, LineDifferentiableAt ℝ (iterPartial l g) x (Pi.single i 1)

/-- The multi-index `α` of a list of coordinates (`α_i` = number of occurrences of `i`), so that
`iterPartial l g` is the classical derivative `D^α g`, taken in the order given by `l`. -/
def multiIndex (l : List (Fin n)) : Fin n → ℕ := fun i => l.count i

/-- `C^r_mix(ℝⁿ)` (GKLS 2018, §5.1): every classical derivative `D^α g` with `α ≤ r` (componentwise) exists at
every point and is continuous. It is required here for every order in which the partial derivatives can be taken. -/
def CMix (r : Fin n → ℕ) (g : (Fin n → ℝ) → ℝ) : Prop :=
  ∀ l : List (Fin n), multiIndex l ≤ r → PartialsExist l g ∧ Continuous (iterPartial l g)

/-- The product weight `ζ_{n,α}(x) = ∏_k ζ_{α_k}(x_k)` of GKLS 2018, §5.1. -/
def productWeight (ζ : ℕ → ℝ → ℝ) (α : Fin n → ℕ) (x : Fin n → ℝ) : ℝ :=
  ∏ k, ζ (α k) (x k)

/-- `W^r_{n,p,ζ,mix} ∩ C^r_mix(ℝⁿ)` (GKLS 2018, §5.1): `g ∈ C^r_mix` and `D^α g ∈ L_{p, ζ_{n,α}}`, i.e.
`∫ |D^α g(x)|^p ζ_{n,α}(x) dx < ∞`, for every multi-index `α ≤ r`. -/
def WMixCMix (r : Fin n → ℕ) (p : ℝ) (ζ : ℕ → ℝ → ℝ) (g : (Fin n → ℝ) → ℝ) : Prop :=
  CMix r g ∧ ∀ l : List (Fin n), multiIndex l ≤ r →
    Integrable (fun x => |iterPartial l g x| ^ p * productWeight ζ (multiIndex l) x)

/-- The indicator of GKLS 2018, §2: `ind(u) = 1` if `u > 0` and `0` otherwise. -/
noncomputable def ind (u : ℝ) : ℝ := if 0 < u then 1 else 0

/-- Preintegration with respect to `x_j` (GKLS 2018, §2):
`(P_j f)(y) = ∫_ℝ f(x_j = t, x_{-j} = y) ρ(t) dt` for `y ∈ ℝ^{d-1}`. -/
noncomputable def preint (j : Fin (n + 1)) (ρ : ℝ → ℝ) (f : (Fin (n + 1) → ℝ) → ℝ) : (Fin n → ℝ) → ℝ :=
  fun y => ∫ t, f (Fin.insertNth j t y) * ρ t

/-- The set `U_j = {y ∈ ℝ^{d-1} : φ(x_j, y) = 0 for some x_j ∈ ℝ}` of GKLS 2018, Theorem 2. -/
def zeroSetProjection (j : Fin (n + 1)) (φ : (Fin (n + 1) → ℝ) → ℝ) : Set (Fin n → ℝ) :=
  {y | ∃ t, φ (Fin.insertNth j t y) = 0}

/-- The functions `h` of condition (h) of GKLS 2018, Theorem 2, for `y ∈ U_j`, where `ψ` is the implicit function
(`φ(ψ(y), y) = 0`), `η` is the multi-index of `D^η θ`, the list `γ = [γ⁽¹⁾, …, γ⁽ᵃ⁾]` gives the `a` factors
`D^{γ⁽ⁱ⁾} φ`, and `b`, `c` are the exponent of `D_j φ` and the order of the derivative of `ρ`:
`h(y) = D^η θ(ψ(y), y) · ∏ᵢ D^{γ⁽ⁱ⁾} φ(ψ(y), y) / (D_j φ(ψ(y), y))^b · ρ^{(c)}(ψ(y))`. -/
noncomputable def gklsH (j : Fin (n + 1)) (θ φ : (Fin (n + 1) → ℝ) → ℝ) (ρ : ℝ → ℝ)
    (ψ : (Fin n → ℝ) → ℝ) (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ)
    (y : Fin n → ℝ) : ℝ :=
  iterPartial η θ (Fin.insertNth j (ψ y) y) *
      (γ.map fun g => iterPartial g φ (Fin.insertNth j (ψ y) y)).prod /
      (partialDeriv j φ (Fin.insertNth j (ψ y) y)) ^ b *
    iteratedDeriv c ρ (ψ y)

end Cubature
