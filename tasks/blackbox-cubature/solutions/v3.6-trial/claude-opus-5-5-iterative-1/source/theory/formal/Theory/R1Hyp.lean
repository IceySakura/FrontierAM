import Theory.R1Kappa

/-!
# R1: the hypotheses of GKLS Theorem 3 for the counterexample

For `θ ≡ 1`, `φ(x) = κ_m(x_j) - ∑_{k ≠ j} x_k` and `ψ(y) = ξ_m(∑_k y_k)` (see `Theory/R1Setup.lean`), with
`m = r_j ≥ 1`, `p ≥ 1`, the standard Gaussian density `ρ` and weights `ζ_i = ρ`, we prove every hypothesis of
`Cubature.gkls_mixed_condition_sharp` (the conjuncts before the conclusion part):

* `hyp_θ_WMixCMix`, `hyp_φ_WMixCMix`: `θ, φ ∈ W^r_{d,p,ζ,mix} ∩ C^r_mix`;
* `hyp_Djφ_pos`: `D_j φ > 0`;
* `hyp_tendsto`: `φ(x_j, y) → ∞` as `x_j → ∞`;
* `hyp_implicit`: `φ(x_j, y) = 0 ↔ x_j = ψ(y)`;
* `hyp_h1`: condition (h1) (vacuous, since `U_j = ℝ^{d-1}`);
* `hyp_h2`: condition (h2).

Method. Every iterated partial derivative of `φ` with at most `m` derivatives in `x_j` has the form
`x ↦ f(x_j) + c ∑_{k≠j} x_k` with `f` one of `κ_m^{(a)}` (`a ≤ m`) or a constant (`iterPartial_φ`). Such functions,
the derivatives `ρ^{(c)} = (Hermite polynomial) × Gaussian`, and the functions `h` of condition (h) are all bounded by
`C exp(a ∑_k |x_k|)` (`ExpBdd`), and `|F|^p ∏_k ρ(x_k)` is integrable for every continuous such `F`
(`integrable_of_expBdd`), because `exp(s|t|) ρ(t) ≤ e^{s²/2} (ρ(t - s) + ρ(t + s))`.

The helper lemmas live in the namespace `Cubature.R1.Hyp`; the final results are `Cubature.R1.hyp_*`.
-/

namespace Cubature.R1.Hyp

open MeasureTheory Filter Topology ProbabilityTheory

variable {n : ℕ}

/-! ### Functions of the shape `x ↦ f (x j) + c * ∑ k, x (j.succAbove k)` -/

/-- `Gf j f c x = f (x j) + c * ∑_{k ≠ j} x_k`. -/
noncomputable def Gf (j : Fin (n + 1)) (f : ℝ → ℝ) (c : ℝ) : (Fin (n + 1) → ℝ) → ℝ :=
  fun x => f (x j) + c * ∑ k : Fin n, x (j.succAbove k)

lemma Gf_line (j : Fin (n + 1)) (f : ℝ → ℝ) (c : ℝ) (x v : Fin (n + 1) → ℝ) (t : ℝ) :
    Gf j f c (x + t • v) =
      f (x j + t * v j) + c * (∑ k, x (j.succAbove k) + t * ∑ k, v (j.succAbove k)) := by
  simp [Gf, Finset.sum_add_distrib, Finset.mul_sum]

lemma hasLineDerivAt_Gf (j : Fin (n + 1)) {f : ℝ → ℝ} {f' : ℝ} (c : ℝ) (x v : Fin (n + 1) → ℝ)
    (hf : HasDerivAt f f' (x j)) :
    HasLineDerivAt ℝ (Gf j f c) (f' * v j + c * ∑ k, v (j.succAbove k)) x v := by
  unfold HasLineDerivAt
  simp_rw [Gf_line]
  have h1 : HasDerivAt (fun t : ℝ => x j + t * v j) (v j) 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const (v j)).const_add (x j)
  have h2 : HasDerivAt (fun t : ℝ => f (x j + t * v j)) (f' * v j) 0 := by
    have hf' : HasDerivAt f f' (x j + 0 * v j) := by simpa using hf
    exact hf'.comp (0:ℝ) h1
  have h3 : HasDerivAt (fun t : ℝ => c * (∑ k, x (j.succAbove k) + t * ∑ k, v (j.succAbove k)))
      (c * ∑ k, v (j.succAbove k)) 0 := by
    simpa using (((hasDerivAt_id (0:ℝ)).mul_const (∑ k, v (j.succAbove k))).const_add
      (∑ k, x (j.succAbove k))).const_mul c
  exact h2.add h3

lemma hasLineDerivAt_Gf_of_zero (j : Fin (n + 1)) (f : ℝ → ℝ) (c : ℝ) (x v : Fin (n + 1) → ℝ)
    (hv : v j = 0) :
    HasLineDerivAt ℝ (Gf j f c) (c * ∑ k, v (j.succAbove k)) x v := by
  unfold HasLineDerivAt
  have heq : (fun t : ℝ => Gf j f c (x + t • v)) =
      fun t => f (x j) + c * (∑ k, x (j.succAbove k) + t * ∑ k, v (j.succAbove k)) := by
    funext t
    rw [Gf_line, hv, mul_zero, add_zero]
  rw [heq]
  have h3 : HasDerivAt (fun t : ℝ => c * (∑ k, x (j.succAbove k) + t * ∑ k, v (j.succAbove k)))
      (c * ∑ k, v (j.succAbove k)) 0 := by
    simpa using (((hasDerivAt_id (0:ℝ)).mul_const (∑ k, v (j.succAbove k))).const_add
      (∑ k, x (j.succAbove k))).const_mul c
  have h4 := (hasDerivAt_const (0:ℝ) (f (x j))).add h3
  rw [zero_add] at h4
  exact h4

lemma single_self_sum (j : Fin (n + 1)) :
    ∑ k : Fin n, (Pi.single j (1:ℝ) : Fin (n + 1) → ℝ) (j.succAbove k) = 0 := by
  refine Finset.sum_eq_zero fun k _ => ?_
  exact Pi.single_eq_of_ne (Fin.succAbove_ne j k) _

lemma single_ne_sum (j : Fin (n + 1)) {i : Fin (n + 1)} (hi : i ≠ j) :
    ∑ k : Fin n, (Pi.single i (1:ℝ) : Fin (n + 1) → ℝ) (j.succAbove k) = 1 := by
  have h := Fin.sum_univ_succAbove (fun l => (Pi.single i (1:ℝ) : Fin (n + 1) → ℝ) l) j
  rw [Pi.single_eq_of_ne (Ne.symm hi), zero_add] at h
  rw [← h]
  simp

lemma partialDeriv_Gf_self (j : Fin (n + 1)) {f : ℝ → ℝ} (c : ℝ) (x : Fin (n + 1) → ℝ)
    (hf : DifferentiableAt ℝ f (x j)) :
    LineDifferentiableAt ℝ (Gf j f c) x (Pi.single j 1) ∧
      partialDeriv j (Gf j f c) x = deriv f (x j) := by
  have h := hasLineDerivAt_Gf j c x (Pi.single j 1) hf.hasDerivAt
  rw [Pi.single_eq_same, single_self_sum, mul_one, mul_zero, add_zero] at h
  exact ⟨h.lineDifferentiableAt, h.lineDeriv⟩

lemma partialDeriv_Gf_ne (j : Fin (n + 1)) (f : ℝ → ℝ) (c : ℝ) {i : Fin (n + 1)} (hi : i ≠ j)
    (x : Fin (n + 1) → ℝ) :
    LineDifferentiableAt ℝ (Gf j f c) x (Pi.single i 1) ∧ partialDeriv i (Gf j f c) x = c := by
  have h := hasLineDerivAt_Gf_of_zero j f c x (Pi.single i 1) (Pi.single_eq_of_ne (Ne.symm hi) _)
  rw [single_ne_sum j hi, mul_one] at h
  exact ⟨h.lineDifferentiableAt, h.lineDeriv⟩

lemma φ_eq_Gf (n m : ℕ) (j : Fin (n + 1)) : φ n m j = Gf j (κ m) (-1) := by
  funext x
  simp [φ, Gf, sub_eq_add_neg]

/-- Classification of the iterated partial derivatives of `φ` of order `≤ m` in `x_j`. -/
lemma iterPartial_φ {m : ℕ} (hm : 1 ≤ m) (j : Fin (n + 1)) :
    ∀ l : List (Fin (n + 1)), l.count j ≤ m →
      PartialsExist l (φ n m j) ∧ ∃ f c, iterPartial l (φ n m j) = Gf j f c ∧
        (f = iteratedDeriv (l.count j) (κ m) ∨ ∃ b : ℝ, f = fun _ => b) := by
  intro l
  induction l with
  | nil =>
    intro _
    refine ⟨trivial, κ m, -1, φ_eq_Gf n m j, Or.inl ?_⟩
    simp
  | cons i l ih =>
    intro hl
    have hl' : l.count j ≤ m := le_trans List.count_le_count_cons hl
    obtain ⟨hP, f, c, hF, hf⟩ := ih hl'
    by_cases hij : i = j
    · subst hij
      have hcount : (i :: l).count i = l.count i + 1 := List.count_cons_self
      have hlt : l.count i < m := by omega
      have hdiff : Differentiable ℝ f := by
        rcases hf with hf | ⟨b, hb⟩
        · rw [hf]; exact κ_iteratedDeriv_differentiable m hm hlt
        · rw [hb]; exact differentiable_const b
      refine ⟨⟨hP, fun x => ?_⟩, deriv f, 0, ?_, ?_⟩
      · rw [hF]; exact (partialDeriv_Gf_self i c x (hdiff _)).1
      · funext x
        show partialDeriv i (iterPartial l (φ n m i)) x = _
        rw [hF, (partialDeriv_Gf_self i c x (hdiff _)).2]
        simp [Gf]
      · rcases hf with hf | ⟨b, hb⟩
        · left; rw [hf, hcount, iteratedDeriv_succ]
        · right; refine ⟨0, ?_⟩; rw [hb]; funext t; simp
    · refine ⟨⟨hP, fun x => ?_⟩, fun _ => c, 0, ?_, Or.inr ⟨c, rfl⟩⟩
      · rw [hF]; exact (partialDeriv_Gf_ne j f c hij x).1
      · funext x
        show partialDeriv i (iterPartial l (φ n m j)) x = _
        rw [hF, (partialDeriv_Gf_ne j f c hij x).2]
        simp [Gf]

/-- The iterated partial derivatives of `θ ≡ 1` are constants. -/
lemma iterPartial_θ (l : List (Fin (n + 1))) :
    PartialsExist l (θ n) ∧ ∃ b : ℝ, iterPartial l (θ n) = fun _ => b := by
  induction l with
  | nil => exact ⟨trivial, 1, rfl⟩
  | cons i l ih =>
    obtain ⟨hP, b, hb⟩ := ih
    have hc : ∀ x, HasLineDerivAt ℝ (fun _ : Fin (n + 1) → ℝ => b) 0 x (Pi.single i 1) :=
      fun x => hasDerivAt_const (0:ℝ) b
    refine ⟨⟨hP, fun x => ?_⟩, 0, ?_⟩
    · rw [hb]; exact (hc x).lineDifferentiableAt
    · funext x
      show partialDeriv i (iterPartial l (θ n)) x = 0
      rw [hb]; exact (hc x).lineDeriv


/-! ### Exponential bounds and integrability against the Gaussian product weight -/

/-- `F` is bounded by `C * exp (a * ∑ k, |x k|)`. -/
def ExpBdd {N : ℕ} (F : (Fin N → ℝ) → ℝ) : Prop :=
  ∃ C a : ℝ, 0 ≤ C ∧ 0 ≤ a ∧ ∀ x, |F x| ≤ C * Real.exp (a * ∑ k, |x k|)

/-- One-dimensional version: `|f t| ≤ C * exp (a * |t|)`. -/
def ExpBdd1 (f : ℝ → ℝ) : Prop :=
  ∃ C a : ℝ, 0 ≤ C ∧ 0 ≤ a ∧ ∀ t, |f t| ≤ C * Real.exp (a * |t|)

lemma sum_abs_nonneg {N : ℕ} (x : Fin N → ℝ) : 0 ≤ ∑ k, |x k| :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma abs_le_sum_abs {N : ℕ} (x : Fin N → ℝ) (i : Fin N) : |x i| ≤ ∑ k, |x k| :=
  Finset.single_le_sum (f := fun k => |x k|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)

lemma le_exp_self' (s : ℝ) : s ≤ Real.exp s := by linarith [Real.add_one_le_exp s]

lemma ExpBdd.const {N : ℕ} (b : ℝ) : ExpBdd (fun _ : Fin N → ℝ => b) :=
  ⟨|b|, 0, abs_nonneg _, le_rfl, fun x => by simp⟩

lemma ExpBdd.mul {N : ℕ} {F G : (Fin N → ℝ) → ℝ} (hF : ExpBdd F) (hG : ExpBdd G) :
    ExpBdd (fun x => F x * G x) := by
  obtain ⟨C₁, a₁, hC₁, ha₁, h₁⟩ := hF
  obtain ⟨C₂, a₂, hC₂, ha₂, h₂⟩ := hG
  refine ⟨C₁ * C₂, a₁ + a₂, mul_nonneg hC₁ hC₂, add_nonneg ha₁ ha₂, fun x => ?_⟩
  rw [abs_mul, add_mul, Real.exp_add]
  calc |F x| * |G x| ≤ (C₁ * Real.exp (a₁ * ∑ k, |x k|)) * (C₂ * Real.exp (a₂ * ∑ k, |x k|)) :=
        mul_le_mul (h₁ x) (h₂ x) (abs_nonneg _) (mul_nonneg hC₁ (Real.exp_pos _).le)
    _ = _ := by ring

lemma ExpBdd.list_prod {N : ℕ} {ι : Type*} (F : ι → (Fin N → ℝ) → ℝ) :
    ∀ γ : List ι, (∀ g ∈ γ, ExpBdd (F g)) → ExpBdd (fun x => (γ.map fun g => F g x).prod)
  | [], _ => by simpa using ExpBdd.const (N := N) 1
  | g :: γ, h => by
    simp only [List.map_cons, List.prod_cons]
    exact (h g List.mem_cons_self).mul
      (ExpBdd.list_prod F γ fun g' hg' => h g' (List.mem_cons_of_mem _ hg'))

lemma ExpBdd.div_pow {N : ℕ} {F D : (Fin N → ℝ) → ℝ} (hF : ExpBdd F) (hD : ∀ x, 1 ≤ D x)
    (b : ℕ) : ExpBdd (fun x => F x / D x ^ b) := by
  obtain ⟨C, a, hC, ha, h⟩ := hF
  refine ⟨C, a, hC, ha, fun x => ?_⟩
  have hDb : 1 ≤ D x ^ b := one_le_pow₀ (hD x)
  rw [abs_div, abs_of_pos (lt_of_lt_of_le one_pos hDb)]
  exact (div_le_self (abs_nonneg _) hDb).trans (h x)

lemma expBdd1_const (b : ℝ) : ExpBdd1 (fun _ => b) :=
  ⟨|b|, 0, abs_nonneg _, le_rfl, fun t => by simp⟩

lemma expBdd1_κ_iteratedDeriv {m a : ℕ} (ha : a ≤ m) : ExpBdd1 (iteratedDeriv a (κ m)) := by
  obtain ⟨C, hC⟩ := κ_iteratedDeriv_bound m ha
  have hC0 : 0 ≤ C := by
    have h0 := hC 0
    simp only [abs_zero, add_zero, one_pow, mul_one] at h0
    exact (abs_nonneg _).trans h0
  refine ⟨C, ((m + 1 : ℕ) : ℝ), hC0, by positivity, fun t => (hC t).trans ?_⟩
  refine mul_le_mul_of_nonneg_left ?_ hC0
  rw [Real.exp_nat_mul]
  exact pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp |t|]) _

lemma Gf_expBdd (j : Fin (n + 1)) {f : ℝ → ℝ} (hf : ExpBdd1 f) (c : ℝ) : ExpBdd (Gf j f c) := by
  obtain ⟨C, a, hC, ha, h⟩ := hf
  refine ⟨C + |c|, a + 1, add_nonneg hC (abs_nonneg _), by linarith, fun x => ?_⟩
  have hS0 : 0 ≤ ∑ k, |x k| := sum_abs_nonneg x
  have hj := abs_le_sum_abs x j
  have h1 : |f (x j)| ≤ C * Real.exp ((a + 1) * ∑ k, |x k|) := by
    refine (h (x j)).trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hC)
    nlinarith
  have h2 : |∑ k : Fin n, x (j.succAbove k)| ≤ ∑ k, |x k| := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    have := Fin.sum_univ_succAbove (fun i => |x i|) j
    have : 0 ≤ |x j| := abs_nonneg _
    linarith
  have h3 : ∑ k, |x k| ≤ Real.exp ((a + 1) * ∑ k, |x k|) := by
    refine (le_exp_self' _).trans (Real.exp_le_exp.2 ?_)
    nlinarith
  calc |Gf j f c x| ≤ |f (x j)| + |c| * |∑ k : Fin n, x (j.succAbove k)| := by
        unfold Gf; rw [← abs_mul]; exact abs_add_le _ _
    _ ≤ C * Real.exp ((a + 1) * ∑ k, |x k|) + |c| * Real.exp ((a + 1) * ∑ k, |x k|) := by
        gcongr
        exact h2.trans h3
    _ = (C + |c|) * Real.exp ((a + 1) * ∑ k, |x k|) := by ring

lemma ρ_continuous : Continuous ρ := by
  simp only [ρ, gaussianPDFReal_def]
  fun_prop

lemma exp_mul_ρ (u t : ℝ) :
    Real.exp (u * t) * ρ t = Real.exp (u ^ 2 / 2) * gaussianPDFReal u 1 t := by
  simp only [ρ, gaussianPDFReal]
  rw [mul_left_comm, ← Real.exp_add, mul_left_comm (Real.exp (u ^ 2 / 2)), ← Real.exp_add]
  congr 2
  push_cast
  ring

lemma integrable_exp_abs_mul_ρ (s : ℝ) : Integrable (fun t => Real.exp (s * |t|) * ρ t) := by
  have hint : Integrable (fun t => Real.exp (s ^ 2 / 2) * gaussianPDFReal s 1 t +
      Real.exp ((-s) ^ 2 / 2) * gaussianPDFReal (-s) 1 t) :=
    ((integrable_gaussianPDFReal s 1).const_mul _).add
      ((integrable_gaussianPDFReal (-s) 1).const_mul _)
  refine hint.mono' ?_ (ae_of_all _ fun t => ?_)
  · exact ((by fun_prop : Continuous fun t : ℝ => Real.exp (s * |t|)).mul
      ρ_continuous).aestronglyMeasurable
  · rw [← exp_mul_ρ, ← exp_mul_ρ, Real.norm_eq_abs,
      abs_of_nonneg (mul_nonneg (Real.exp_pos _).le (gaussianPDFReal_nonneg _ _ _)), ← add_mul]
    refine mul_le_mul_of_nonneg_right ?_ (gaussianPDFReal_nonneg _ _ _)
    rcases le_total 0 t with ht | ht
    · rw [abs_of_nonneg ht]; linarith [Real.exp_pos (-s * t)]
    · rw [abs_of_nonpos ht]
      have : s * -t = -s * t := by ring
      rw [this]; linarith [Real.exp_pos (s * t)]

lemma integrable_prod_exp_ρ {N : ℕ} (s : ℝ) :
    Integrable (fun x : Fin N → ℝ => ∏ k, (Real.exp (s * |x k|) * ρ (x k))) :=
  Integrable.fintype_prod (f := fun (_ : Fin N) (t : ℝ) => Real.exp (s * |t|) * ρ t)
    (fun _ => integrable_exp_abs_mul_ρ s)

lemma integrable_of_expBdd {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hFc : Continuous F) (hF : ExpBdd F)
    {p : ℝ} (hp : 0 ≤ p) : Integrable (fun x => |F x| ^ p * ∏ k, ρ (x k)) := by
  obtain ⟨C, a, hC, ha, h⟩ := hF
  refine ((integrable_prod_exp_ρ (N := N) (p * a)).const_mul (C ^ p)).mono' ?_
    (ae_of_all _ fun x => ?_)
  · exact ((hFc.abs.rpow_const fun _ => Or.inr hp).mul
      (continuous_finsetProd _ fun k _ => ρ_continuous.comp (continuous_apply k))).aestronglyMeasurable
  · have hρ : 0 ≤ ∏ k, ρ (x k) := Finset.prod_nonneg fun k _ => gaussianPDFReal_nonneg _ _ _
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (Real.rpow_nonneg (abs_nonneg _) _) hρ)]
    have h1 : |F x| ^ p ≤ (C * Real.exp (a * ∑ k, |x k|)) ^ p :=
      Real.rpow_le_rpow (abs_nonneg _) (h x) hp
    have h2 : (C * Real.exp (a * ∑ k, |x k|)) ^ p = C ^ p * ∏ k, Real.exp (p * a * |x k|) := by
      rw [Real.mul_rpow hC (Real.exp_pos _).le, ← Real.exp_mul, ← Real.exp_sum]
      congr 2
      rw [Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun k _ => by ring
    calc |F x| ^ p * ∏ k, ρ (x k) ≤ (C * Real.exp (a * ∑ k, |x k|)) ^ p * ∏ k, ρ (x k) :=
          mul_le_mul_of_nonneg_right h1 hρ
      _ = C ^ p * ∏ k, (Real.exp (p * a * |x k|) * ρ (x k)) := by
          rw [h2, Finset.prod_mul_distrib, mul_assoc]


/-! ### Derivatives of the Gaussian density -/

lemma ρ_eq : ρ = fun t => (√(2 * Real.pi))⁻¹ * Real.exp (-(t ^ 2 / 2)) := by
  funext t
  simp only [ρ, gaussianPDFReal]
  push_cast
  ring_nf

lemma iterate_deriv_const_mul (K : ℝ) :
    ∀ (c : ℕ) (g : ℝ → ℝ), deriv^[c] (fun t => K * g t) = fun t => K * deriv^[c] g t
  | 0, _ => rfl
  | c + 1, g => by
    rw [Function.iterate_succ_apply, Function.iterate_succ_apply, deriv_const_mul_field']
    exact iterate_deriv_const_mul K c (deriv g)

lemma iteratedDeriv_ρ (c : ℕ) :
    iteratedDeriv c ρ = fun t => (√(2 * Real.pi))⁻¹ *
      ((-1 : ℝ) ^ c * Polynomial.aeval t (Polynomial.hermite c) * Real.exp (-(t ^ 2 / 2))) := by
  rw [iteratedDeriv_eq_iterate, ρ_eq, iterate_deriv_const_mul]
  funext t
  rw [Polynomial.deriv_gaussian_eq_hermite_mul_gaussian]

lemma continuous_iteratedDeriv_ρ (c : ℕ) : Continuous (iteratedDeriv c ρ) := by
  rw [iteratedDeriv_ρ]
  have := (Polynomial.hermite c).continuous_aeval (A := ℝ)
  fun_prop

lemma poly_expBound (P : Polynomial ℤ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ t : ℝ, |Polynomial.aeval t P| ≤ C * Real.exp (P.natDegree * |t|) := by
  refine ⟨∑ i ∈ Finset.range (P.natDegree + 1), |(P.coeff i : ℝ)|,
    Finset.sum_nonneg fun _ _ => abs_nonneg _, fun t => ?_⟩
  rw [Polynomial.aeval_eq_sum_range, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [zsmul_eq_mul, abs_mul, abs_pow]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have hi' : i ≤ P.natDegree := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
  calc |t| ^ i ≤ Real.exp |t| ^ i := pow_le_pow_left₀ (abs_nonneg _) (le_exp_self' _) _
    _ = Real.exp (i * |t|) := (Real.exp_nat_mul _ _).symm
    _ ≤ Real.exp (P.natDegree * |t|) :=
        Real.exp_le_exp.2 (mul_le_mul_of_nonneg_right (by exact_mod_cast hi') (abs_nonneg _))

lemma expBdd1_iteratedDeriv_ρ (c : ℕ) : ExpBdd1 (iteratedDeriv c ρ) := by
  obtain ⟨C, hC, h⟩ := poly_expBound (Polynomial.hermite c)
  refine ⟨(√(2 * Real.pi))⁻¹ * C, (Polynomial.hermite c).natDegree, mul_nonneg (by positivity) hC,
    by positivity, fun t => ?_⟩
  rw [iteratedDeriv_ρ]
  simp only [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, Real.abs_exp]
  rw [abs_of_pos (by positivity : (0:ℝ) < (√(2 * Real.pi))⁻¹), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  calc |Polynomial.aeval t (Polynomial.hermite c)| * Real.exp (-(t ^ 2 / 2))
      ≤ |Polynomial.aeval t (Polynomial.hermite c)| * 1 :=
        mul_le_mul_of_nonneg_left (Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg t]))
          (abs_nonneg _)
    _ ≤ _ := by rw [mul_one]; exact h t

/-! ### Basic facts about `φ` and `ψimp` -/

lemma φ_insertNth (n m : ℕ) (j : Fin (n + 1)) (t : ℝ) (y : Fin n → ℝ) :
    φ n m j (Fin.insertNth j t y) = κ m t - ∑ k, y k := by
  simp [φ, Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove]

lemma ψimp_continuous (n m : ℕ) : Continuous (ψimp n m) :=
  (ξ_continuous m).comp (continuous_finsetSum _ fun k _ => continuous_apply k)

lemma abs_ψimp_le (m : ℕ) (y : Fin n → ℝ) : |ψimp n m y| ≤ ∑ k, |y k| :=
  (abs_ξ_le m _).trans (Finset.abs_sum_le_sum_abs _ _)

lemma sum_abs_insertNth (j : Fin (n + 1)) (t : ℝ) (y : Fin n → ℝ) :
    ∑ i, |(Fin.insertNth j t y : Fin (n + 1) → ℝ) i| = |t| + ∑ k, |y k| := by
  rw [Fin.sum_univ_succAbove _ j]
  simp [Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove]

lemma ExpBdd.comp_insertNth {m : ℕ} (j : Fin (n + 1)) {F : (Fin (n + 1) → ℝ) → ℝ}
    (hF : ExpBdd F) : ExpBdd (fun y : Fin n → ℝ => F (Fin.insertNth j (ψimp n m y) y)) := by
  obtain ⟨C, a, hC, ha, h⟩ := hF
  refine ⟨C, 2 * a, hC, by linarith, fun y => (h _).trans ?_⟩
  rw [sum_abs_insertNth]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hC
  have := abs_ψimp_le m y
  nlinarith

lemma expBdd_iteratedDeriv_ρ_ψimp (m c : ℕ) :
    ExpBdd (fun y : Fin n → ℝ => iteratedDeriv c ρ (ψimp n m y)) := by
  obtain ⟨C, a, hC, ha, h⟩ := expBdd1_iteratedDeriv_ρ c
  refine ⟨C, a, hC, ha, fun y => (h _).trans ?_⟩
  exact mul_le_mul_of_nonneg_left
    (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (abs_ψimp_le m y) ha)) hC

lemma iterPartial_φ_props {m : ℕ} (hm : 1 ≤ m) (j : Fin (n + 1)) (l : List (Fin (n + 1)))
    (hl : l.count j ≤ m) :
    PartialsExist l (φ n m j) ∧ Continuous (iterPartial l (φ n m j)) ∧
      ExpBdd (iterPartial l (φ n m j)) := by
  obtain ⟨hP, f, c, hF, hf⟩ := iterPartial_φ hm j l hl
  have hfc : Continuous f ∧ ExpBdd1 f := by
    rcases hf with hf | ⟨b, hb⟩
    · rw [hf]; exact ⟨κ_iteratedDeriv_continuous m hl, expBdd1_κ_iteratedDeriv hl⟩
    · rw [hb]; exact ⟨continuous_const, expBdd1_const b⟩
  refine ⟨hP, ?_, ?_⟩
  · rw [hF]
    exact (hfc.1.comp (continuous_apply j)).add
      (continuous_const.mul (continuous_finsetSum _ fun k _ => continuous_apply _))
  · rw [hF]; exact Gf_expBdd j hfc.2 c

lemma partialDeriv_φ (m : ℕ) (hm : 1 ≤ m) (j : Fin (n + 1)) (x : Fin (n + 1) → ℝ) :
    LineDifferentiableAt ℝ (φ n m j) x (Pi.single j 1) ∧
      partialDeriv j (φ n m j) x = deriv (κ m) (x j) := by
  rw [φ_eq_Gf]
  exact partialDeriv_Gf_self j (-1) x (κ_hasDerivAt m hm (x j)).differentiableAt

lemma zeroSetProjection_φ (n m : ℕ) (j : Fin (n + 1)) :
    zeroSetProjection j (φ n m j) = Set.univ := by
  refine Set.eq_univ_of_forall fun y => ⟨ψimp n m y, ?_⟩
  rw [φ_insertNth, ψimp, κ_ξ, sub_self]

end Cubature.R1.Hyp

namespace Cubature.R1

open MeasureTheory Filter Topology ProbabilityTheory Cubature.R1.Hyp

/-! ### The hypotheses of GKLS Theorem 3 for the counterexample -/

/-- `θ ≡ 1 ∈ W^r_{d,p,ζ,mix} ∩ C^r_mix`. -/
theorem hyp_θ_WMixCMix {n : ℕ} (r : Fin (n + 1) → ℕ) (p : ℝ) (hp : 1 ≤ p) :
    WMixCMix r p (fun _ => gaussianPDFReal 0 1) (θ n) := by
  refine ⟨fun l _ => ?_, fun l _ => ?_⟩
  · obtain ⟨hP, b, hb⟩ := iterPartial_θ (n := n) l
    exact ⟨hP, hb ▸ continuous_const⟩
  · obtain ⟨-, b, hb⟩ := iterPartial_θ (n := n) l
    rw [hb]
    exact integrable_of_expBdd continuous_const (ExpBdd.const b) (by linarith)

/-- `φ ∈ W^r_{d,p,ζ,mix} ∩ C^r_mix` when `r_j = m ≥ 1`. -/
theorem hyp_φ_WMixCMix {n m : ℕ} (j : Fin (n + 1)) (r : Fin (n + 1) → ℕ) (hm : r j = m)
    (hm1 : 1 ≤ m) (p : ℝ) (hp : 1 ≤ p) :
    WMixCMix r p (fun _ => gaussianPDFReal 0 1) (φ n m j) := by
  have hcount : ∀ l : List (Fin (n + 1)), multiIndex l ≤ r → l.count j ≤ m := by
    intro l hl
    have := hl j
    rw [hm] at this
    exact this
  refine ⟨fun l hl => ?_, fun l hl => ?_⟩
  · obtain ⟨hP, hc, -⟩ := iterPartial_φ_props hm1 j l (hcount l hl)
    exact ⟨hP, hc⟩
  · obtain ⟨-, hc, hb⟩ := iterPartial_φ_props hm1 j l (hcount l hl)
    exact integrable_of_expBdd hc hb (by linarith)

/-- `D_j φ > 0` everywhere. -/
theorem hyp_Djφ_pos {n m : ℕ} (j : Fin (n + 1)) (hm1 : 1 ≤ m) :
    ∀ x, LineDifferentiableAt ℝ (φ n m j) x (Pi.single j 1) ∧ 0 < partialDeriv j (φ n m j) x := by
  intro x
  obtain ⟨h1, h2⟩ := partialDeriv_φ m hm1 j x
  refine ⟨h1, ?_⟩
  rw [h2]
  exact lt_of_lt_of_le one_pos (one_le_deriv_κ m hm1 (x j))

/-- `φ(x) → ∞` as `x_j → ∞`. -/
theorem hyp_tendsto {n m : ℕ} (j : Fin (n + 1)) :
    ∀ y, Tendsto (fun t => φ n m j (Fin.insertNth j t y)) atTop atTop := by
  intro y
  simp_rw [φ_insertNth, sub_eq_add_neg]
  exact tendsto_atTop_add_const_right _ _ (κ_tendsto_atTop m)

/-- `ψimp` is the implicit function of `φ`. -/
theorem hyp_implicit {n m : ℕ} (j : Fin (n + 1)) :
    ∀ y t, φ n m j (Fin.insertNth j t y) = 0 ↔ t = ψimp n m y := by
  intro y t
  rw [φ_insertNth, sub_eq_zero, ψimp]
  constructor
  · intro h; rw [← h, ξ_κ]
  · intro h; rw [h, κ_ξ]

/-- Condition (h1) holds vacuously (`U_j = ℝ^{d-1}`). -/
theorem hyp_h1 {n m : ℕ} (j : Fin (n + 1)) :
    ∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ),
      ∀ y₀ ∈ frontier (zeroSetProjection j (φ n m j)) ∩ (zeroSetProjection j (φ n m j))ᶜ,
        Tendsto (gklsH j (θ n) (φ n m j) (gaussianPDFReal 0 1) (ψimp n m) η γ b c)
          (𝓝[zeroSetProjection j (φ n m j)] y₀) (𝓝 0) := by
  intro η γ b c y₀ hy₀
  exfalso
  have h := hy₀.2
  rw [zeroSetProjection_φ] at h
  exact h (Set.mem_univ _)

/-- Condition (h2). -/
theorem hyp_h2 {n m : ℕ} (j : Fin (n + 1)) (r : Fin (n + 1) → ℕ) (hm : r j = m) (hm1 : 1 ≤ m)
    (p : ℝ) (hp : 1 ≤ p) :
    ∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ) (α : Fin n → ℕ),
      multiIndex η ≤ r → (∀ g ∈ γ, multiIndex g ≤ r) → α ≤ (fun k => r (j.succAbove k)) →
        IntegrableOn
          (fun y => |gklsH j (θ n) (φ n m j) (gaussianPDFReal 0 1) (ψimp n m) η γ b c y| ^ p *
            productWeight (fun _ => gaussianPDFReal 0 1) α y)
          (zeroSetProjection j (φ n m j)) := by
  intro η γ b c α _ hγ _
  rw [zeroSetProjection_φ, integrableOn_univ]
  have hX : Continuous fun y : Fin n → ℝ => (Fin.insertNth j (ψimp n m y) y : Fin (n + 1) → ℝ) :=
    Continuous.finInsertNth (A := fun _ => ℝ) j (g := fun y => y) (ψimp_continuous n m) continuous_id'
  obtain ⟨-, bη, hbη⟩ := iterPartial_θ (n := n) η
  have hcount : ∀ g ∈ γ, g.count j ≤ m := by
    intro g hg
    have := hγ g hg j
    rw [hm] at this
    exact this
  have hD : Continuous (partialDeriv j (φ n m j)) :=
    (iterPartial_φ_props hm1 j [j] (by simp; omega)).2.1
  have hDge : ∀ x, 1 ≤ partialDeriv j (φ n m j) x := fun x => by
    rw [(partialDeriv_φ m hm1 j x).2]
    exact one_le_deriv_κ m hm1 (x j)
  have hcont : Continuous (gklsH j (θ n) (φ n m j) (gaussianPDFReal 0 1) (ψimp n m) η γ b c) := by
    unfold gklsH
    refine Continuous.mul (Continuous.div ?_ ?_ ?_) ?_
    · refine Continuous.mul ?_ ?_
      · rw [hbη]; exact continuous_const
      · exact continuous_list_prod γ fun g hg =>
          (iterPartial_φ_props hm1 j g (hcount g hg)).2.1.comp hX
    · exact (hD.comp hX).pow b
    · intro y
      exact pow_ne_zero _ (by linarith [hDge (Fin.insertNth j (ψimp n m y) y)])
    · exact (continuous_iteratedDeriv_ρ c).comp (ψimp_continuous n m)
  have hbdd : ExpBdd (gklsH j (θ n) (φ n m j) (gaussianPDFReal 0 1) (ψimp n m) η γ b c) := by
    unfold gklsH
    refine ExpBdd.mul (ExpBdd.div_pow (ExpBdd.mul ?_ ?_) (fun y => hDge _) b) ?_
    · rw [hbη]; exact ExpBdd.const bη
    · exact ExpBdd.list_prod _ γ fun g hg =>
        ExpBdd.comp_insertNth j (iterPartial_φ_props hm1 j g (hcount g hg)).2.2
    · exact expBdd_iteratedDeriv_ρ_ψimp m c
  exact integrable_of_expBdd hcont hbdd (by linarith)

end Cubature.R1

namespace Cubature

open MeasureTheory Filter Topology ProbabilityTheory

/-- Plug test: the first seven conjuncts of `gkls_mixed_condition_sharp`. -/
example {n : ℕ} (j : Fin (n + 1)) (r : Fin (n + 1) → ℕ)
    (hrj : 1 ≤ r j) (_hviol : r j < ∑ k : Fin n, r (j.succAbove k)) (p : ℝ) (hp : 1 ≤ p) :
    ∃ θ φ : (Fin (n + 1) → ℝ) → ℝ, ∃ ψ : (Fin n → ℝ) → ℝ,
      WMixCMix r p (fun _ => gaussianPDFReal 0 1) θ ∧
      WMixCMix r p (fun _ => gaussianPDFReal 0 1) φ ∧
      (∀ x, LineDifferentiableAt ℝ φ x (Pi.single j 1) ∧ 0 < partialDeriv j φ x) ∧
      (∀ y, Tendsto (fun t => φ (Fin.insertNth j t y)) atTop atTop) ∧
      (∀ y t, φ (Fin.insertNth j t y) = 0 ↔ t = ψ y) ∧
      (∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ),
        ∀ y₀ ∈ frontier (zeroSetProjection j φ) ∩ (zeroSetProjection j φ)ᶜ,
          Tendsto (gklsH j θ φ (gaussianPDFReal 0 1) ψ η γ b c)
            (𝓝[zeroSetProjection j φ] y₀) (𝓝 0)) ∧
      (∀ (η : List (Fin (n + 1))) (γ : List (List (Fin (n + 1)))) (b c : ℕ) (α : Fin n → ℕ),
        multiIndex η ≤ r → (∀ g ∈ γ, multiIndex g ≤ r) → α ≤ (fun k => r (j.succAbove k)) →
          IntegrableOn
            (fun y => |gklsH j θ φ (gaussianPDFReal 0 1) ψ η γ b c y| ^ p *
              productWeight (fun _ => gaussianPDFReal 0 1) α y)
            (zeroSetProjection j φ)) :=
  ⟨R1.θ n, R1.φ n (r j) j, R1.ψimp n (r j),
    R1.hyp_θ_WMixCMix r p hp, R1.hyp_φ_WMixCMix j r rfl hrj p hp, R1.hyp_Djφ_pos j hrj,
    R1.hyp_tendsto j, R1.hyp_implicit j, R1.hyp_h1 j, R1.hyp_h2 j r rfl hrj p hp⟩

end Cubature
