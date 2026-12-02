import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Proofs

Every statement of `Theory/Statements.lean`, with the same name and type, and a complete proof
(no `sorry`, no new axioms). `Theory.Statements` is not imported.

The mathematical content is `THEORY.md`, §2–§3:

* `kantorovich_sum` is the integral Kantorovich inequality in the discrete form in which it is
  used, proved from scratch by the identity
  `(a+b)²S² - 4ab((a+b)S - abT)T = ((a+b)S - 2abT)²`.
* `lanczos_exp_near_optimal_sq` / `lanczos_exp_near_optimal` are Theorem 3.1 of `THEORY.md`:
  the Lanczos-FA approximation of `e^{-tA}b` is compared with the best approximation from the
  *same* Krylov space `K_m(A,b)`, at the single time `t` and with the same degree class
  (`deg p < m`), the constant being `½(√R+1/√R)` where `R = max σ_m / min σ_m` and
  `σ_m(x) = |e^{-t·}[θ_1,…,θ_m,x]|` is the divided difference of the exponential at the Ritz
  values `θ_j` of the `m`-step Lanczos process and the point `x`.

The model of `L²(μ_b)` is the explicit finite one used throughout `THEORY.md`: `A` is replaced by
its spectral data, i.e. by eigenvalues `lam : Fin n → ℝ` and weights `w : Fin n → ℝ` with
`0 ≤ w i`, `Σ w = 1`, so that `‖g(A)b‖₂² = Σ i, w i * g (lam i) ^ 2`.

Three structural facts about the Lanczos process are *not* in Mathlib and therefore enter as
explicit hypotheses, exactly as the delivery rules allow; their sources:

* `hHermite` — Lemma 2.1 + Lemma 2.2 of `THEORY.md`: `lan_m(f) = p_m(A)b` where `p_m ∈ Π_{m-1}`
  interpolates `f` at the Ritz values, and `f - p_m = σ_m · ω_m` (Hermite's interpolation error
  formula; `ω_m = Π_j (x - θ_j)` monic). Source: Saad, SIAM J. Numer. Anal. 29 (1992), §2;
  G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., §3.3 (Hermite–Genocchi).
* `hω` — `‖ω_m‖_{L²(μ)} > 0`, i.e. `dim K_m(A,b) = m`.
* `hE` — Lemma 2.3 of `THEORY.md`: `ω_m` is the monic orthogonal polynomial of `μ_b` of degree `m`
  (its zeros are the Ritz values: Golub–Meurant, *Matrices, Moments and Quadrature*, Ch. 3), so it
  is `L²(μ_b)`-orthogonal to `Π_{m-1}`, and Cauchy–Schwarz gives
  `E_{m-1}(f) · ‖ω_m‖_{L²(μ)} ≥ ∫ σ_m ω_m² dμ` (the sign of `σ_m` is constant by Hermite–Genocchi
  applied to `f^{(m)}(x) = (-t)^m e^{-tx}`).
-/

namespace LanczosExp

open Finset Real

/-- **R1** — the Kantorovich inequality for a finite positive measure.
This is the only analytic input beyond Cauchy–Schwarz in the proof of Theorem 3.1 of `THEORY.md`. -/
theorem kantorovich_sum (n : ℕ) (ν σ : Fin n → ℝ) (a b : ℝ)
    (hν : ∀ i, 0 ≤ ν i) (ha : 0 < a) (hab : a ≤ b)
    (hσ : ∀ i, a ≤ σ i ∧ σ i ≤ b) :
    (∑ i, ν i * σ i ^ 2) * (∑ i, ν i) ≤
      ((a + b) ^ 2 / (4 * a * b)) * (∑ i, ν i * σ i) ^ 2 := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hab4 : 0 < 4 * a * b := by positivity
  set S := ∑ i, ν i * σ i with hSdef
  set T := ∑ i, ν i with hTdef
  have hT0 : 0 ≤ T := sum_nonneg fun i _ => hν i
  have hS0 : 0 ≤ S :=
    sum_nonneg fun i _ => mul_nonneg (hν i) (le_trans ha.le (hσ i).1)
  -- pointwise: (σ-a)(b-σ) ≥ 0  ⟹  σ² ≤ (a+b)σ - ab
  have h1 : ∀ i, ν i * σ i ^ 2 ≤ ν i * ((a + b) * σ i - a * b) := by
    intro i
    have hpos : 0 ≤ (σ i - a) * (b - σ i) :=
      mul_nonneg (sub_nonneg.mpr (hσ i).1) (sub_nonneg.mpr (hσ i).2)
    nlinarith [hν i]
  have h2 : ∑ i, ν i * σ i ^ 2 ≤ (a + b) * S - a * b * T :=
    calc ∑ i, ν i * σ i ^ 2 ≤ ∑ i, ν i * ((a + b) * σ i - a * b) :=
        sum_le_sum fun i _ => h1 i
      _ = ∑ i, ((a + b) * (ν i * σ i) - a * b * ν i) := by
        refine sum_congr rfl fun i _ => ?_
        ring
      _ = (a + b) * S - a * b * T := by
        simp only [hSdef, hTdef, mul_sum, sum_sub_distrib]
  have ident : (a + b) ^ 2 * S ^ 2 - 4 * a * b * (((a + b) * S - a * b * T) * T)
      = ((a + b) * S - 2 * a * b * T) ^ 2 := by ring
  have h3 : 4 * a * b * (((a + b) * S - a * b * T) * T) ≤ (a + b) ^ 2 * S ^ 2 := by
    have hsq : 0 ≤ ((a + b) * S - 2 * a * b * T) ^ 2 := sq_nonneg _
    linarith [ident]
  have h4 : ((a + b) * S - a * b * T) * T ≤ ((a + b) ^ 2 / (4 * a * b)) * S ^ 2 := by
    have h5 : ((a + b) * S - a * b * T) * T * (4 * a * b)
        = 4 * a * b * (((a + b) * S - a * b * T) * T) := by ring
    have h6 : ((a + b) ^ 2 / (4 * a * b)) * S ^ 2 * (4 * a * b) = (a + b) ^ 2 * S ^ 2 := by
      field_simp
    nlinarith [h3, h5, h6]
  have h5 : (∑ i, ν i * σ i ^ 2) * T ≤ ((a + b) * S - a * b * T) * T := by
    nlinarith [h2, hT0]
  exact le_trans h5 h4

/-- The scalar constant `½(√(b/a)+√(a/b))` of Theorem 3.1(7) equals `√((a+b)²/(4ab))`. -/
theorem half_sqrt_ratio_eq (a b : ℝ) (ha : 0 < a) (hab : a ≤ b) :
    Real.sqrt ((a + b) ^ 2 / (4 * a * b)) =
      (1 / 2) * (Real.sqrt (b / a) + Real.sqrt (a / b)) := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hba : 0 < b / a := div_pos hb ha
  have hab' : 0 < a / b := div_pos ha hb
  have s1 : Real.sqrt (b / a) ^ 2 = b / a := Real.sq_sqrt hba.le
  have s2 : Real.sqrt (a / b) ^ 2 = a / b := Real.sq_sqrt hab'.le
  have s3 : Real.sqrt (b / a) * Real.sqrt (a / b) = 1 := by
    have hsq : (Real.sqrt (b / a) * Real.sqrt (a / b)) ^ 2 = 1 := by
      rw [mul_pow, s1, s2]
      field_simp
    have hpos : 0 ≤ Real.sqrt (b / a) * Real.sqrt (a / b) :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    nlinarith
  have key : (a + b) ^ 2 / (4 * a * b) = ((1 / 2) * (Real.sqrt (b / a) + Real.sqrt (a / b))) ^ 2 := by
    rw [mul_pow]
    have h1 : (Real.sqrt (b / a) + Real.sqrt (a / b)) ^ 2 = b / a + 2 + a / b := by
      rw [add_sq, s1, s2]
      nlinarith [s3]
    rw [h1]
    field_simp
    ring
  rw [key, Real.sqrt_sq (by positivity)]


/-- Auxiliary: the duality hypothesis forces `E ≥ 0`. -/
private theorem E_nonneg_of_duality (n : ℕ) (w σ ω : Fin n → ℝ) (E : ℝ)
    (hw : ∀ i, 0 ≤ w i) (a : ℝ) (ha : 0 < a) (hσ : ∀ i, a ≤ σ i)
    (hω : 0 < ∑ i, w i * ω i ^ 2)
    (hE : E * Real.sqrt (∑ i, w i * ω i ^ 2) ≥ ∑ i, w i * σ i * ω i ^ 2) : 0 ≤ E := by
  have hν : ∀ i, 0 ≤ w i * ω i ^ 2 := fun i => mul_nonneg (hw i) (sq_nonneg _)
  have hS0 : 0 ≤ ∑ i : Fin n, w i * σ i * ω i ^ 2 := by
    have h : ∑ i : Fin n, (w i * ω i ^ 2) * σ i = ∑ i : Fin n, w i * σ i * ω i ^ 2 := by
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [← h]
    exact sum_nonneg fun i _ => mul_nonneg (hν i) (le_trans ha.le (hσ i))
  by_contra hneg
  have h1 : E < 0 := by linarith
  have h2 : 0 < Real.sqrt (∑ i : Fin n, w i * ω i ^ 2) := Real.sqrt_pos.mpr hω
  have h3 : E * Real.sqrt (∑ i : Fin n, w i * ω i ^ 2) < 0 := mul_neg_of_neg_of_pos h1 h2
  linarith

/-- **R2** — Theorem 3.1 of `THEORY.md`, squared form.

`w` are the masses of the spectral measure `μ_b`, `lam` the eigenvalues of `A`,
`f i = exp (-t * lam i)`, `p` the values at `lam i` of the degree-`(m-1)` polynomial that
interpolates `f` at the Ritz values (so `Σ i, w i * (f i - p i)^2` is
`‖e^{-tA}b - lan_m‖₂²/‖b‖²`), `σ` the absolute divided difference
`|e^{-t·}[θ_1,…,θ_m,x]|` and `ω` the monic polynomial `Π_j(x-θ_j)`, all restricted to `supp μ_b`.
`E` is `E_{m-1}(e^{-t·})/‖b‖`, the best-approximation error from the same Krylov space.
`a ≤ σ ≤ b` encodes `R_m = b/a`. -/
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
  set T := ∑ i : Fin n, w i * ω i ^ 2 with hTdef
  set S := ∑ i : Fin n, w i * σ i * ω i ^ 2 with hSdef
  set L := ∑ i : Fin n, w i * (Real.exp (-t * lam i) - p i) ^ 2 with hLdef
  set K := (a + b) ^ 2 / (4 * a * b) with hKdef
  have hν : ∀ i, 0 ≤ w i * ω i ^ 2 := fun i => mul_nonneg (hw i) (sq_nonneg _)
  have hT0 : 0 ≤ T := sum_nonneg fun i _ => hν i
  have hS0 : 0 ≤ S := by
    have h : ∑ i : Fin n, (w i * ω i ^ 2) * σ i = S := by
      rw [hSdef]
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [← h]
    exact sum_nonneg fun i _ => mul_nonneg (hν i) (le_trans ha.le (hσ i).1)
  -- the measure ν = ω² μ, the two sums it produces, and Kantorovich
  have hL' : ∑ i : Fin n, (w i * ω i ^ 2) * σ i ^ 2 = L := by
    rw [hLdef]
    refine sum_congr rfl fun i _ => ?_
    rw [hHermite i]
    ring
  have hS' : ∑ i : Fin n, (w i * ω i ^ 2) * σ i = S := by
    rw [hSdef]
    refine sum_congr rfl fun i _ => ?_
    ring
  have hT' : ∑ i : Fin n, (w i * ω i ^ 2) = T := hTdef
  have hKant : L * T ≤ K * S ^ 2 := by
    have := kantorovich_sum n (fun i => w i * ω i ^ 2) σ a b hν ha hab hσ
    simpa only [hL', hS', hT', hKdef] using this
  -- E ≥ 0 and S² ≤ E²·T from the duality hypothesis
  have hbb : 0 < b := lt_of_lt_of_le ha hab
  have hE0 : 0 ≤ E := E_nonneg_of_duality n w σ ω E hw a ha (fun i => (hσ i).1) hω hE
  have hsqrtsq : Real.sqrt T * Real.sqrt T = T := Real.mul_self_sqrt hT0
  have hE2 : S ^ 2 ≤ E ^ 2 * T := by
    nlinarith [hE, hE0, Real.sqrt_nonneg T, hsqrtsq]
  have hK0 : 0 ≤ K := by
    rw [hKdef]
    positivity
  have h : T * (L - K * E ^ 2) ≤ 0 := by nlinarith [hKant, hE2, hT0, hK0]
  exact sub_nonpos.mp (nonpos_of_mul_nonpos_right h hω)

/-- **R3** — Theorem 3.1 of `THEORY.md`, in the norm form in which it is stated there:

```
  ‖e^{-tA}b - lan_m‖₂ ≤ ½(√R_m + 1/√R_m) · min_{deg p < m} ‖e^{-tA}b - p(A)b‖₂ ,
```

with `R_m = b/a = max σ_m / min σ_m`. No maximum over `s ∈ [0,t]` and no degree discount appear:
this is the affirmative answer to the question left open by Druskin–Greenbaum–Knizhnerman
(SIAM J. Sci. Comput. 19 (1998), eq. (45)) at the price of the instance constant `R_m`. -/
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
  have hsq := lanczos_exp_near_optimal_sq n lam w p σ ω t E a b hlam hw ht ha hab hσ
    hHermite hω hE
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hK0 : 0 ≤ (a + b) ^ 2 / (4 * a * b) := by positivity
  have hE0 : 0 ≤ E := E_nonneg_of_duality n w σ ω E hw a ha (fun i => (hσ i).1) hω hE
  have hstep : Real.sqrt (((a + b) ^ 2 / (4 * a * b)) * E ^ 2)
      = Real.sqrt ((a + b) ^ 2 / (4 * a * b)) * E := by
    rw [Real.sqrt_mul hK0, Real.sqrt_sq_eq_abs, abs_of_nonneg hE0]
  calc Real.sqrt (∑ i, w i * (Real.exp (-t * lam i) - p i) ^ 2)
      ≤ Real.sqrt (((a + b) ^ 2 / (4 * a * b)) * E ^ 2) := Real.sqrt_le_sqrt hsq
    _ = Real.sqrt ((a + b) ^ 2 / (4 * a * b)) * E := hstep
    _ = (1 / 2) * (Real.sqrt (b / a) + Real.sqrt (a / b)) * E := by
        rw [half_sqrt_ratio_eq a b ha hab]

end LanczosExp
