import Theory.Definitions

noncomputable section
open scoped BigOperators

namespace LanczosExp

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

theorem projection_best (D : GalerkinEvolution H) (x v : H)
    (hv : D.P v = v) : ‖x - D.P x‖ ≤ ‖x - v‖ := by
  have hp : D.P (x - D.P x) = 0 := by simp [D.P_idem]
  have hv' : D.P (D.P x - v) = D.P x - v := by simp [D.P_idem, hv]
  have ho : inner ℝ (x - D.P x) (D.P x - v) = 0 := by
    calc
      _ = inner ℝ (x - D.P x) (D.P (D.P x - v)) := by rw [hv']
      _ = inner ℝ (D.P (x - D.P x)) (D.P x - v) := (D.P_self _ _).symm
      _ = 0 := by rw [hp, inner_zero_left]
  have hn := norm_add_sq_real (x - D.P x) (D.P x - v)
  have heq : (x - D.P x) + (D.P x - v) = x - v := by abel
  rw [heq, ho] at hn
  nlinarith [sq_nonneg ‖D.P x - v‖, norm_nonneg (x - D.P x),
    norm_nonneg (x - v)]

theorem galerkin_bound_core (D : GalerkinEvolution H) (M : ℝ)
    (hM : 0 ≤ M)
    (hbest : ∀ s ∈ Set.Icc 0 D.T, ‖D.u s - D.P (D.u s)‖ ≤ M) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤ (1 + D.rho * D.T / 2) * M ^ 2 := by
  let d : ℝ → H := fun s => D.P (D.u s) - D.uk s
  let z : ℝ → H := fun s => D.u s - D.P (D.u s)
  let F : ℝ → ℝ := fun s => ‖d s‖ ^ 2
  let fp : ℝ → ℝ := fun s =>
    -2 * inner ℝ (d s) (D.A (d s)) - 2 * inner ℝ (d s) (D.A (z s))
  have hdecomp : ∀ s, D.u s - D.uk s = d s + z s := by
    intro s
    dsimp [d, z]
    abel
  have hdP : ∀ s ∈ Set.Icc 0 D.T, D.P (d s) = d s := by
    intro s hs
    simp [d, D.P_idem, D.uk_in_range s hs]
  have hzP : ∀ s, D.P (z s) = 0 := by
    intro s
    simp [z, D.P_idem]
  have horth : ∀ s ∈ Set.Icc 0 D.T, inner ℝ (d s) (z s) = 0 := by
    intro s hs
    calc
      _ = inner ℝ (D.P (d s)) (z s) := by rw [hdP s hs]
      _ = inner ℝ (d s) (D.P (z s)) := D.P_self _ _
      _ = 0 := by rw [hzP, inner_zero_right]
  have hFderiv : ∀ s ∈ Set.Icc 0 D.T, HasDerivAt F (fp s) s := by
    intro s hs
    have hd := ((D.P.hasFDerivAt).comp_hasDerivAt s (D.u_deriv s hs)).sub
      (D.uk_deriv s hs)
    have hdd : D.P (-D.A (D.u s) + D.forcing s) -
        (-D.P (D.A (D.uk s)) + D.P (D.forcing s)) =
        -D.P (D.A (d s + z s)) := by
      rw [← hdecomp]
      simp only [map_add, map_neg, map_sub]
      abel
    have hh := hd.norm_sq
    change HasDerivAt F
      (2 * inner ℝ (d s)
        (D.P (-D.A (D.u s) + D.forcing s) -
          (-D.P (D.A (D.uk s)) + D.P (D.forcing s)))) s at hh
    rw [hdd, inner_neg_right, ← D.P_self, hdP s hs] at hh
    convert hh using 1
    simp only [map_add, inner_add_right, fp]
    ring
  have hfp : ∀ s ∈ Set.Icc 0 D.T, fp s ≤ D.rho / 2 * M ^ 2 := by
    intro s hs
    have hpos := D.A_pos (d s + (1 / 2 : ℝ) • z s)
    have hsym : inner ℝ (z s) (D.A (d s)) = inner ℝ (d s) (D.A (z s)) := by
      rw [real_inner_comm (D.A (d s)) (z s), D.A_self]
    simp only [map_add, map_smul, inner_add_left, inner_add_right,
      inner_smul_left, inner_smul_right, conj_trivial] at hpos
    rw [hsym] at hpos
    have hz : ‖z s‖ ^ 2 ≤ M ^ 2 := by
      have hh := hbest s hs
      change ‖z s‖ ≤ M at hh
      nlinarith [norm_nonneg (z s)]
    have ha := D.A_upper (z s)
    have hr := mul_le_mul_of_nonneg_left hz D.rho_nonneg
    dsimp [fp]
    nlinarith [hpos, ha, hr]
  have hcont : ContinuousOn F (Set.Icc 0 D.T) :=
    fun s hs => (hFderiv s hs).continuousAt.continuousWithinAt
  have hdiff : DifferentiableOn ℝ F (interior (Set.Icc 0 D.T)) :=
    fun s hs => (hFderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
  have hle : ∀ s ∈ interior (Set.Icc 0 D.T), deriv F s ≤ D.rho / 2 * M ^ 2 := by
    intro s hs
    rw [(hFderiv s (interior_subset hs)).deriv]
    exact hfp s (interior_subset hs)
  have htime := (convex_Icc (0 : ℝ) D.T).image_sub_le_mul_sub_of_deriv_le
    hcont hdiff hle 0 ⟨le_rfl, D.time_nonneg⟩ D.T
    ⟨D.time_nonneg, le_rfl⟩ D.time_nonneg
  have hzero : F 0 = 0 := by simp [F, d, D.initial]
  have hpy : ‖D.u D.T - D.uk D.T‖ ^ 2 = F D.T + ‖z D.T‖ ^ 2 := by
    rw [hdecomp, norm_add_sq_real, horth D.T ⟨D.time_nonneg, le_rfl⟩]
    simp [F]
  have hlast := hbest D.T ⟨D.time_nonneg, le_rfl⟩
  change ‖z D.T‖ ≤ M at hlast
  rw [hzero] at htime
  rw [hpy]
  nlinarith [norm_nonneg (z D.T)]

theorem galerkin_integral_core (D : GalerkinEvolution H) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 +
        D.rho / 2 * ∫ s in (0 : ℝ)..D.T, ‖D.u s - D.P (D.u s)‖ ^ 2 := by
  let d : ℝ → H := fun s => D.P (D.u s) - D.uk s
  let z : ℝ → H := fun s => D.u s - D.P (D.u s)
  let F : ℝ → ℝ := fun s => ‖d s‖ ^ 2
  let fp : ℝ → ℝ := fun s =>
    -2 * inner ℝ (d s) (D.A (d s)) - 2 * inner ℝ (d s) (D.A (z s))
  have hdecomp : ∀ s, D.u s - D.uk s = d s + z s := by
    intro s
    dsimp [d, z]
    abel
  have hdP : ∀ s ∈ Set.Icc 0 D.T, D.P (d s) = d s := by
    intro s hs
    simp [d, D.P_idem, D.uk_in_range s hs]
  have hzP : ∀ s, D.P (z s) = 0 := by intro s; simp [z, D.P_idem]
  have horth : ∀ s ∈ Set.Icc 0 D.T, inner ℝ (d s) (z s) = 0 := by
    intro s hs
    calc
      _ = inner ℝ (D.P (d s)) (z s) := by rw [hdP s hs]
      _ = inner ℝ (d s) (D.P (z s)) := D.P_self _ _
      _ = 0 := by rw [hzP, inner_zero_right]
  have hFderiv : ∀ s ∈ Set.Icc 0 D.T, HasDerivAt F (fp s) s := by
    intro s hs
    have hd := ((D.P.hasFDerivAt).comp_hasDerivAt s (D.u_deriv s hs)).sub
      (D.uk_deriv s hs)
    have hdd : D.P (-D.A (D.u s) + D.forcing s) -
        (-D.P (D.A (D.uk s)) + D.P (D.forcing s)) =
        -D.P (D.A (d s + z s)) := by
      rw [← hdecomp]
      simp only [map_add, map_neg, map_sub]
      abel
    have hh := hd.norm_sq
    change HasDerivAt F
      (2 * inner ℝ (d s)
        (D.P (-D.A (D.u s) + D.forcing s) -
          (-D.P (D.A (D.uk s)) + D.P (D.forcing s)))) s at hh
    rw [hdd, inner_neg_right, ← D.P_self, hdP s hs] at hh
    convert hh using 1
    simp only [map_add, inner_add_right, fp]
    ring
  have hfp : ∀ s ∈ Set.Icc 0 D.T, fp s ≤ D.rho / 2 * ‖z s‖ ^ 2 := by
    intro s _
    have hpos := D.A_pos (d s + (1 / 2 : ℝ) • z s)
    have hsym : inner ℝ (z s) (D.A (d s)) = inner ℝ (d s) (D.A (z s)) := by
      rw [real_inner_comm (D.A (d s)) (z s), D.A_self]
    simp only [map_add, map_smul, inner_add_left, inner_add_right,
      inner_smul_left, inner_smul_right, conj_trivial] at hpos
    rw [hsym] at hpos
    have ha := D.A_upper (z s)
    dsimp [fp]
    nlinarith
  have hu : ContinuousOn D.u (Set.Icc 0 D.T) :=
    fun s hs => (D.u_deriv s hs).continuousAt.continuousWithinAt
  have hv : ContinuousOn D.uk (Set.Icc 0 D.T) :=
    fun s hs => (D.uk_deriv s hs).continuousAt.continuousWithinAt
  have hdcont : ContinuousOn d (Set.Icc 0 D.T) :=
    (D.P.continuous.comp_continuousOn hu).sub hv
  have hzcont : ContinuousOn z (Set.Icc 0 D.T) :=
    hu.sub (D.P.continuous.comp_continuousOn hu)
  have hfc : ContinuousOn F (Set.Icc 0 D.T) := hdcont.norm.pow 2
  have hfpc : ContinuousOn fp (Set.Icc 0 D.T) :=
    ((hdcont.inner (𝕜 := ℝ) (D.A.continuous.comp_continuousOn hdcont)).const_mul (-2)).sub
      ((hdcont.inner (𝕜 := ℝ) (D.A.continuous.comp_continuousOn hzcont)).const_mul 2)
  have hpc : ContinuousOn (fun s => D.rho / 2 * ‖z s‖ ^ 2) (Set.Icc 0 D.T) :=
    (hzcont.norm.pow 2).const_mul (D.rho / 2)
  have hfi : IntervalIntegrable fp MeasureTheory.volume 0 D.T :=
    ContinuousOn.intervalIntegrable_of_Icc D.time_nonneg hfpc
  have hpi : IntervalIntegrable (fun s => D.rho / 2 * ‖z s‖ ^ 2)
      MeasureTheory.volume 0 D.T :=
    ContinuousOn.intervalIntegrable_of_Icc D.time_nonneg hpc
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    D.time_nonneg hfc (fun s hs => hFderiv s ⟨hs.1.le, hs.2.le⟩) hfi
  have hle := intervalIntegral.integral_mono_on D.time_nonneg hfi hpi hfp
  rw [intervalIntegral.integral_const_mul, hftc] at hle
  have hzero : F 0 = 0 := by simp [F, d, D.initial]
  have hpy : ‖D.u D.T - D.uk D.T‖ ^ 2 = F D.T + ‖z D.T‖ ^ 2 := by
    rw [hdecomp, norm_add_sq_real, horth D.T ⟨D.time_nonneg, le_rfl⟩]
    simp [F]
  change ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
    ‖z D.T‖ ^ 2 + D.rho / 2 * ∫ s in (0 : ℝ)..D.T, ‖z s‖ ^ 2
  rw [hpy]
  rw [hzero] at hle
  linarith

end LanczosExp
