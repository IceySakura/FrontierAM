import Theory.Energy

noncomputable section

namespace LanczosExp

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

theorem expAction_hasDerivAt (A : H →L[ℝ] H) (b : H) (s : ℝ) :
    HasDerivAt (fun t => expAction A t b) (-A (expAction A s b)) s := by
  have h := (hasDerivAt_exp_smul_const' (-A) s).clm_apply
    (hasDerivAt_const s b)
  simpa [expAction, ContinuousLinearMap.mul_def] using h

theorem projectedExpAction_hasDerivAt (A P : H →L[ℝ] H) (b : H) (s : ℝ)
    (hPid : ∀ x, P (P x) = P x) :
    HasDerivAt (fun t => projectedExpAction A P t b)
      (-P (A (projectedExpAction A P s b))) s := by
  have h := (P.hasFDerivAt).comp_hasDerivAt s
    (expAction_hasDerivAt (P * A * P) (P b) s)
  simpa [projectedExpAction, Function.comp_def, ContinuousLinearMap.mul_def,
    hPid] using h

def exponentialGalerkinEvolution (A P : H →L[ℝ] H) (b : H) (T : ℝ)
    (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x) : GalerkinEvolution H where
  A := A
  P := P
  rho := ‖A‖
  T := T
  rho_nonneg := norm_nonneg _
  time_nonneg := hT
  A_self := hAs
  A_pos := hAp
  A_upper := by
    intro x
    calc
      inner ℝ x (A x) ≤ ‖x‖ * ‖A x‖ := real_inner_le_norm _ _
      _ ≤ ‖x‖ * (‖A‖ * ‖x‖) :=
        mul_le_mul_of_nonneg_left (A.le_opNorm x) (norm_nonneg _)
      _ = ‖A‖ * ‖x‖ ^ 2 := by ring
  P_self := hPs
  P_idem := hPi
  u := fun s => expAction A s b
  uk := fun s => projectedExpAction A P s b
  forcing := fun _ => 0
  u_deriv := by
    intro s _
    simpa using expAction_hasDerivAt A b s
  uk_deriv := by
    intro s _
    simpa using projectedExpAction_hasDerivAt A P b s hPi
  uk_in_range := by
    intro s _
    simp [projectedExpAction, hPi]
  initial := by
    simp [projectedExpAction, expAction, NormedSpace.exp_zero, hPi]

theorem exponential_krylov_bound_core
    (k : ℕ) (A P : H →L[ℝ] H) (b : H) (T M : ℝ)
    (hT : 0 ≤ T) (hM : 0 ≤ M)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x)
    (_hPrange : ∀ x, P x ∈ krylovSpace k A b)
    (hPfix : ∀ x ∈ krylovSpace k A b, P x = x)
    (w : ℝ → H)
    (hw : ∀ s ∈ Set.Icc 0 T, w s ∈ krylovSpace k A b)
    (herr : ∀ s ∈ Set.Icc 0 T, ‖expAction A s b - w s‖ ≤ M) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      (1 + ‖A‖ * T / 2) * M ^ 2 := by
  let D := exponentialGalerkinEvolution A P b T hT hAs hAp hPs hPi
  have h := galerkin_bound_core D M hM (by
    intro s hs
    exact (projection_best D (expAction A s b) (w s) (hPfix _ (hw s hs))).trans
      (herr s hs))
  exact h

theorem lanczos_time_max_bound_core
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
  let f : ℝ → ℝ := fun s => ‖expAction A s b - P (expAction A s b)‖
  have hu : Continuous (fun s => expAction A s b) :=
    (show Differentiable ℝ (fun s => expAction A s b) from
      fun s => (expAction_hasDerivAt A b s).differentiableAt).continuous
  have hf : Continuous f := (hu.sub (P.continuous.comp hu)).norm
  have hb : BddAbove (f '' Set.Icc 0 T) :=
    (isCompact_Icc.image hf).bddAbove
  have hbest : ∀ s ∈ Set.Icc 0 T, f s ≤ maxBestError A P b T := by
    intro s hs
    exact le_csSup hb (Set.mem_image_of_mem f hs)
  have hM : 0 ≤ maxBestError A P b T :=
    (norm_nonneg _).trans (hbest 0 ⟨le_rfl, hT⟩)
  have h := exponential_krylov_bound_core k A P b T (maxBestError A P b T)
    hT hM hAs hAp hPs hPi hPrange hPfix
    (fun s => P (expAction A s b))
    (by intro s _; exact hPrange _) hbest
  have hC : 0 ≤ 1 + ‖A‖ * T / 2 := by positivity
  apply (sq_le_sq₀ (norm_nonneg _)
    (mul_nonneg (Real.sqrt_nonneg _) hM)).mp
  simpa only [mul_pow, Real.sq_sqrt hC] using h

theorem exponential_integral_core
    (A P : H →L[ℝ] H) (b : H) (T : ℝ) (hT : 0 ≤ T)
    (hAs : ∀ x y, inner ℝ (A x) y = inner ℝ x (A y))
    (hAp : ∀ x, 0 ≤ inner ℝ x (A x))
    (hPs : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))
    (hPi : ∀ x, P (P x) = P x) :
    ‖expAction A T b - projectedExpAction A P T b‖ ^ 2 ≤
      ‖expAction A T b - P (expAction A T b)‖ ^ 2 +
        ‖A‖ / 2 * ∫ s in (0 : ℝ)..T, ‖expAction A s b - P (expAction A s b)‖ ^ 2 := by
  exact galerkin_integral_core (exponentialGalerkinEvolution A P b T hT hAs hAp hPs hPi)

end LanczosExp
