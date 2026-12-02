import Theory.Definitions
import Theory.Energy
import Theory.ExponentialBridge
import Theory.PositiveTail

noncomputable section
open scoped BigOperators

namespace LanczosExp

private theorem sector_bound (P K Z R E B : ℝ)
    (hP : 0 < P) (hZ : 0 ≤ Z) (hE : 0 ≤ E)
    (hsector : R ≤ K * B - P * Z) (hcs : B ^ 2 ≤ E * Z) :
    4 * P * R ≤ K ^ 2 * E := by
  by_cases hzero : Z = 0
  · have hB : B = 0 := by nlinarith [sq_nonneg B]
    have hR : R ≤ 0 := by simpa [hzero, hB] using hsector
    exact (mul_nonpos_of_nonneg_of_nonpos (by positivity : 0 ≤ 4 * P) hR).trans
      (mul_nonneg (sq_nonneg K) hE)
  · have hZpos : 0 < Z := lt_of_le_of_ne hZ (Ne.symm hzero)
    have h1 := mul_le_mul_of_nonneg_left hsector
      (by positivity : 0 ≤ 4 * P * Z)
    have h2 : 4 * P * Z * (K * B - P * Z) ≤ K ^ 2 * B ^ 2 := by
      nlinarith [sq_nonneg (K * B - 2 * P * Z)]
    have h3 := mul_le_mul_of_nonneg_left hcs (sq_nonneg K)
    have h4 : (4 * P * R) * Z ≤ (K ^ 2 * E) * Z := by
      nlinarith [h1.trans h2, h3]
    exact le_of_mul_le_mul_right h4 hZpos

theorem bounded_multiplier_quasioptimal
    {ι : Type*} [Fintype ι] (q z r e : ι → ℝ) (m M : ℝ)
    (hm : 0 < m) (hM : m ≤ M)
    (hq : ∀ i, m ≤ q i ∧ q i ≤ M)
    (hr : ∀ i, r i = q i * z i)
    (horth : ∑ i, (r i - e i) * z i = 0) :
    4 * m * M * sqNorm r ≤ (m + M) ^ 2 * sqNorm e := by
  have hBe : (∑ i, r i * z i) = ∑ i, e i * z i := by
    have hh : (∑ i, r i * z i) - (∑ i, e i * z i) = 0 := by
      simpa only [sub_mul, Finset.sum_sub_distrib] using horth
    linarith
  have hsector : sqNorm r ≤
      (m + M) * (∑ i, r i * z i) - m * M * sqNorm z := by
    have hterm : ∀ i, (r i) ^ 2 ≤
        (m + M) * (r i * z i) - m * M * (z i) ^ 2 := by
      intro i
      have hi : (q i) ^ 2 ≤ (m + M) * q i - m * M := by
        nlinarith [mul_nonneg (sub_nonneg.mpr (hq i).1)
          (sub_nonneg.mpr (hq i).2)]
      have hh := mul_le_mul_of_nonneg_right hi (sq_nonneg (z i))
      rw [hr i]
      nlinarith
    have hs := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hterm i)
    simpa only [sqNorm, Finset.sum_sub_distrib, ← Finset.mul_sum,
      mul_assoc] using hs
  have hcs : (∑ i, r i * z i) ^ 2 ≤ sqNorm e * sqNorm z := by
    rw [hBe]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ e z
  have hs := sector_bound (m * M) (m + M) (sqNorm z) (sqNorm r)
    (sqNorm e) (∑ i, r i * z i)
    (mul_pos hm (lt_of_lt_of_le hm hM))
    (Finset.sum_nonneg (fun i _ => sq_nonneg (z i)))
    (Finset.sum_nonneg (fun i _ => sq_nonneg (e i))) hsector hcs
  nlinarith [hs]

theorem exponential_same_time
    {ι : Type*} [Fintype ι] (k : ℕ) (t a b : ℝ)
    (lam rhs : ι → ℝ) (pi p : Polynomial ℝ)
    (ht : 0 < t) (hab : a ≤ b)
    (hp : p.degree < (k : WithBot ℕ))
    (hpi : OrthogonalPolynomial k lam rhs pi)
    (hrem : ExpInterpolationRemainder k t a b lam pi p) :
    ∀ v : Polynomial ℝ, v.degree < (k : WithBot ℕ) →
      sqNorm (spectralError t lam rhs p) ≤
        factorSq t a b * sqNorm (spectralError t lam rhs v) := by
  intro v hv
  choose xi hxi hre using hrem
  let q : ι → ℝ := fun i => Real.exp (-t * xi i)
  let z : ι → ℝ := fun i => ((-t) ^ k / (k.factorial : ℝ)) *
    (pi.eval (lam i) * rhs i)
  have hq : ∀ i, Real.exp (-t * b) ≤ q i ∧ q i ≤ Real.exp (-t * a) := by
    intro i
    constructor
    · apply Real.exp_le_exp.mpr
      nlinarith [(hxi i).2]
    · apply Real.exp_le_exp.mpr
      nlinarith [(hxi i).1]
  have hr : ∀ i, spectralError t lam rhs p i = q i * z i := by
    intro i
    dsimp [spectralError, q, z]
    rw [hre i]
    ring
  have hdeg : (v - p).degree < (k : WithBot ℕ) :=
    lt_of_le_of_lt (Polynomial.degree_sub_le v p) (max_lt hv hp)
  have ho := hpi (v - p) hdeg
  have horth : ∑ i, (spectralError t lam rhs p i -
      spectralError t lam rhs v i) * z i = 0 := by
    calc
      _ = ((-t) ^ k / (k.factorial : ℝ)) *
          ∑ i, (pi.eval (lam i) * rhs i) *
            ((v - p).eval (lam i) * rhs i) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        simp only [spectralError, Polynomial.eval_sub, z]
        ring
      _ = 0 := by rw [ho, mul_zero]
  have hM : Real.exp (-t * b) ≤ Real.exp (-t * a) :=
    Real.exp_le_exp.mpr (by nlinarith)
  have hmain := bounded_multiplier_quasioptimal q z
    (spectralError t lam rhs p) (spectralError t lam rhs v)
    (Real.exp (-t * b)) (Real.exp (-t * a))
    (Real.exp_pos _) hM hq hr horth
  have hd : 0 < 4 * Real.exp (-t * a) * Real.exp (-t * b) := by positivity
  dsimp [factorSq]
  rw [div_mul_eq_mul_div]
  apply (le_div_iff₀ hd).mpr
  nlinarith [hmain]

theorem exponential_polynomial_width
    {ι : Type*} [Fintype ι] (k : ℕ) (t a b D : ℝ)
    (lam rhs : ι → ℝ) (pi p : Polynomial ℝ)
    (ht : 0 < t) (hab : a ≤ b)
    (hp : p.degree < (k : WithBot ℕ))
    (hpi : OrthogonalPolynomial k lam rhs pi)
    (hrem : ExpInterpolationRemainder k t a b lam pi p)
    (hD : 1 ≤ D)
    (hwidth : Real.exp (-t * a) ≤ D * Real.exp (-t * b)) :
    ∀ v : Polynomial ℝ, v.degree < (k : WithBot ℕ) →
      sqNorm (spectralError t lam rhs p) ≤
        ((D + 1) ^ 2 / (4 * D)) * sqNorm (spectralError t lam rhs v) := by
  intro v hv
  have hmain := exponential_same_time k t a b lam rhs pi p ht hab hp hpi hrem v hv
  have hlo : Real.exp (-t * b) ≤ Real.exp (-t * a) :=
    Real.exp_le_exp.mpr (by nlinarith)
  have ha := Real.exp_pos (-t * a)
  have hb := Real.exp_pos (-t * b)
  have hDpos : 0 < D := by linarith
  have hfactor : factorSq t a b ≤ (D + 1) ^ 2 / (4 * D) := by
    dsimp [factorSq]
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    have hprod := mul_nonneg
      (sub_nonneg.mpr hwidth)
      (by nlinarith : 0 ≤ D * Real.exp (-t * a) - Real.exp (-t * b))
    nlinarith [hprod]
  exact hmain.trans (mul_le_mul_of_nonneg_right hfactor
    (Finset.sum_nonneg (fun i _ => sq_nonneg (spectralError t lam rhs v i))))

theorem galerkin_energy_quasioptimal
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M)
    (hbest : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - D.P (D.u s)‖ ≤ M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤ (1 + D.rho * D.T / 2) * M ^ 2 := by
  exact galerkin_bound_core D M hM hbest

theorem galerkin_energy_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M) (w : ℝ → H)
    (hw : ∀ s ∈ Set.Icc 0 D.T, D.P (w s) = w s)
    (herr : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - w s‖ ≤ M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤ (1 + D.rho * D.T / 2) * M ^ 2 := by
  apply galerkin_bound_core D M hM
  intro s hs
  exact (projection_best D (D.u s) (w s) (hw s hs)).trans (herr s hs)

theorem two_point_lower_bound (eta : ℝ) (heta : 2 ≤ eta) :
    eta * (1 - Real.exp (-1)) ^ 2 *
        (((1 - 1 / eta) / eta) * (1 - Real.exp (-eta)) ^ 2) ≤
      (1 - 1 / eta) * (1 - Real.exp (-1)) ^ 2 +
        (1 / eta) * (Real.exp (-eta) - Real.exp (-1)) ^ 2 := by
  have he : 0 < eta := by linarith
  have hi : 0 ≤ 1 - 1 / eta := by
    have hh : 1 / eta ≤ 1 := (div_le_one he).mpr (by linarith)
    linarith
  have hexp : 0 ≤ Real.exp (-eta) := (Real.exp_pos _).le
  have hexp1 : Real.exp (-eta) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hs : (1 - Real.exp (-eta)) ^ 2 ≤ 1 := by nlinarith
  have hm := mul_le_mul_of_nonneg_left hs
    (mul_nonneg hi (sq_nonneg (1 - Real.exp (-1))))
  have hrest : 0 ≤ (1 / eta) * (Real.exp (-eta) - Real.exp (-1)) ^ 2 := by
    positivity
  have hid : eta * (1 - Real.exp (-1)) ^ 2 *
      (((1 - 1 / eta) / eta) * (1 - Real.exp (-eta)) ^ 2) =
      ((1 - 1 / eta) * (1 - Real.exp (-1)) ^ 2) *
        (1 - Real.exp (-eta)) ^ 2 := by
    field_simp [ne_of_gt he]
  rw [hid]
  linarith

theorem galerkin_scaled_source_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) (M : ℝ) (hM : 0 ≤ M)
    (hbest : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - D.P (D.u s)‖ ≤ s * M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      D.T ^ 2 * (1 + D.rho * D.T / 2) * M ^ 2 := by
  have h := galerkin_bound_core D (D.T * M) (mul_nonneg D.time_nonneg hM) (by
    intro s hs
    exact (hbest s hs).trans (mul_le_mul_of_nonneg_right hs.2 hM))
  nlinarith [h]

theorem exponential_krylov_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (k : ℕ) (A P : H →L[ℝ] H) (b : H) (T M : ℝ)
    (hT : 0 ≤ T) (hM : 0 ≤ M)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x)
    (hPrange : ∀ x, P x ∈ krylovSpace k A b)
    (hPfix : ∀ x ∈ krylovSpace k A b, P x = x)
    (w : ℝ → H)
    (hw : ∀ s ∈ Set.Icc 0 T, w s ∈ krylovSpace k A b)
    (herr : ∀ s ∈ Set.Icc 0 T, ‖expAction A s b - w s‖ ≤ M) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      (1 + ‖A‖ * T / 2) * M ^ 2 := by
  exact exponential_krylov_bound_core k A P b T M hT hM hAs hAp hPs hPi hPrange hPfix
    w hw herr

theorem lanczos_time_max_bound
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (k : ℕ) (A P : H →L[ℝ] H) (b : H) (T : ℝ)
    (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x)
    (hPrange : ∀ x, P x ∈ krylovSpace k A b)
    (hPfix : ∀ x ∈ krylovSpace k A b, P x = x) :
    ‖expAction A T b - projectedExpAction A P T b‖ ≤
      Real.sqrt (1 + ‖A‖ * T / 2) * maxBestError A P b T := by
  exact lanczos_time_max_bound_core k A P b T hT hAs hAp hPs hPi hPrange hPfix

theorem early_time_same_time
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H) (k : ℕ)
    (hk : 0 < k) (hcut : D.rho * D.T ≤ (k : ℝ))
    (W : PositiveWalkTail D k ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  exact positive_walk_same_time_core D k hk hcut W

theorem primitive_tail_same_time
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H)
    (W : PositivePrimitiveTail D ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  exact positive_primitive_same_time_core D W

theorem two_point_phi_lower_bound (eta : ℝ) (heta : 2 ≤ eta) :
    eta * Real.exp (-1) ^ 2 *
        (((1 - 1 / eta) / eta) *
          (1 - (1 - Real.exp (-eta)) / eta) ^ 2) ≤
      (1 - 1 / eta) * Real.exp (-1) ^ 2 +
        (1 / eta) *
          ((1 - Real.exp (-eta)) / eta - (1 - Real.exp (-1))) ^ 2 := by
  have he : 0 < eta := by linarith
  have hi : 0 ≤ 1 - 1 / eta := by
    have hh : 1 / eta ≤ 1 := (div_le_one he).mpr (by linarith)
    linarith
  have hexp1 : Real.exp (-eta) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hq0 : 0 ≤ (1 - Real.exp (-eta)) / eta :=
    div_nonneg (sub_nonneg.mpr hexp1) he.le
  have hq1 : (1 - Real.exp (-eta)) / eta ≤ 1 :=
    (div_le_one he).mpr (by nlinarith [Real.exp_pos (-eta)])
  have hs : (1 - (1 - Real.exp (-eta)) / eta) ^ 2 ≤ 1 := by nlinarith
  have hm := mul_le_mul_of_nonneg_left hs
    (mul_nonneg hi (sq_nonneg (Real.exp (-1))))
  have hrest : 0 ≤ (1 / eta) *
      ((1 - Real.exp (-eta)) / eta - (1 - Real.exp (-1))) ^ 2 := by positivity
  have hid : eta * Real.exp (-1) ^ 2 *
      (((1 - 1 / eta) / eta) *
        (1 - (1 - Real.exp (-eta)) / eta) ^ 2) =
      ((1 - 1 / eta) * Real.exp (-1) ^ 2) *
        (1 - (1 - Real.exp (-eta)) / eta) ^ 2 := by
    field_simp [ne_of_gt he]
  rw [hid]
  linarith

theorem galerkin_energy_integral
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (D : GalerkinEvolution H) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 +
        D.rho / 2 * ∫ s in (0 : ℝ)..D.T, ‖D.u s - D.P (D.u s)‖ ^ 2 := by
  exact galerkin_integral_core D

theorem exponential_integral_comparison
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    (A P : H →L[ℝ] H) (b : H) (T : ℝ) (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      ‖expAction A T b - P (expAction A T b)‖ ^ 2 +
        ‖A‖ / 2 * ∫ s in (0 : ℝ)..T, ‖expAction A s b - P (expAction A s b)‖ ^ 2 := by
  exact exponential_integral_core A P b T hT hAs hAp hPs hPi

end LanczosExp
