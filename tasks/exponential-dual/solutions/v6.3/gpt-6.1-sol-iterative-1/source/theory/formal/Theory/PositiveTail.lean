import Theory.Energy

noncomputable section
open scoped BigOperators

namespace LanczosExp

private theorem exp_pow_le (j : ℕ) (rho s T : ℝ) (hrho : 0 ≤ rho)
    (hs : 0 ≤ s) (hsT : s ≤ T) (hcut : rho * T ≤ (j : ℝ) + 1) :
    Real.exp (-rho * s) * s ^ (j + 1) ≤
      Real.exp (-rho * T) * T ^ (j + 1) := by
  let g : ℝ → ℝ := fun x => Real.exp (-rho * x) * x ^ (j + 1)
  let gp : ℝ → ℝ := fun x =>
    Real.exp (-rho * x) * x ^ j * ((j : ℝ) + 1 - rho * x)
  have hd : ∀ x, HasDerivAt g (gp x) x := by
    intro x
    have hh := (((hasDerivAt_id x).const_mul (-rho)).exp).mul
      ((hasDerivAt_id x).pow (j + 1))
    convert hh using 1
    · funext y
      simp only [g, Pi.mul_apply, Pi.pow_apply, id_eq]
    · simp only [gp, Pi.pow_apply, id_eq, Nat.add_sub_cancel,
        Nat.cast_add, Nat.cast_one, mul_one]
      rw [pow_succ]
      ring
  have hc : Continuous g :=
    (show Differentiable ℝ g from fun x => (hd x).differentiableAt).continuous
  have hm : MonotoneOn g (Set.Icc 0 T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) T) hc.continuousOn
    · intro x _
      exact (hd x).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx' : x ∈ Set.Icc 0 T := interior_subset hx
      have hlast : 0 ≤ (j : ℝ) + 1 - rho * x := by
        have hh := mul_le_mul_of_nonneg_left hx'.2 hrho
        linarith
      rw [(hd x).deriv]
      exact mul_nonneg
        (mul_nonneg (Real.exp_pos _).le (pow_nonneg hx'.1 j)) hlast
  exact hm ⟨hs, hsT⟩ ⟨hs.trans hsT, le_rfl⟩ hsT

theorem positive_walk_same_time_core
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H) (k : ℕ)
    (hk : 0 < k) (hcut : D.rho * D.T ≤ (k : ℝ))
    (W : PositiveWalkTail D k ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  let f : ι → ℝ → ℝ := fun i s =>
    ∑' m, W.coeff i m * Real.exp (-D.rho * s) * s ^ m
  have hn : ∀ i s, s ∈ Set.Icc 0 D.T → 0 ≤ f i s := by
    intro i s hs
    apply tsum_nonneg
    intro m
    exact mul_nonneg
      (mul_nonneg (W.coeff_nonneg i m) (Real.exp_pos _).le) (pow_nonneg hs.1 m)
  have hterm : ∀ i s, s ∈ Set.Icc 0 D.T → ∀ m,
      W.coeff i m * Real.exp (-D.rho * s) * s ^ m ≤
        W.coeff i m * Real.exp (-D.rho * D.T) * D.T ^ m := by
    intro i s hs m
    by_cases hsmall : m < k
    · simp [W.low_zero i m hsmall]
    · have hkm : k ≤ m := by omega
      have hm : m ≠ 0 := by omega
      obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm
      have hcast : (k : ℝ) ≤ (j : ℝ) + 1 := by exact_mod_cast hkm
      have h := exp_pow_le j D.rho s D.T D.rho_nonneg hs.1 hs.2 (hcut.trans hcast)
      simpa only [Nat.succ_eq_add_one, mul_assoc] using
        mul_le_mul_of_nonneg_left h (W.coeff_nonneg i (j + 1))
  have hcomp : ∀ i s, s ∈ Set.Icc 0 D.T → f i s ≤ f i D.T := by
    intro i s hs
    exact (W.summable i s hs).tsum_le_tsum (hterm i s hs)
      (W.summable i D.T ⟨D.time_nonneg, le_rfl⟩)
  apply galerkin_bound_core D ‖D.u D.T - D.P (D.u D.T)‖ (norm_nonneg _)
  intro s hs
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [W.norm_identity s hs, W.norm_identity D.T ⟨D.time_nonneg, le_rfl⟩]
  apply Finset.sum_le_sum
  intro i _
  exact (sq_le_sq₀ (hn i s hs) (hn i D.T ⟨D.time_nonneg, le_rfl⟩)).mpr
    (hcomp i s hs)

theorem positive_primitive_same_time_core
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {ι : Type*} [Fintype ι] (D : GalerkinEvolution H)
    (W : PositivePrimitiveTail D ι) :
    ‖D.u D.T - D.uk D.T‖ ^ 2 ≤
      (1 + D.rho * D.T / 2) * ‖D.u D.T - D.P (D.u D.T)‖ ^ 2 := by
  let f : ι → ℝ → ℝ := fun i s => ∫ r in (0 : ℝ)..s, W.integrand i r
  have hn : ∀ i s, s ∈ Set.Icc 0 D.T → 0 ≤ f i s := by
    intro i s hs
    exact intervalIntegral.integral_nonneg hs.1 (fun r hr =>
      W.nonneg i r ⟨hr.1, hr.2.trans hs.2⟩)
  have hm : ∀ i s, s ∈ Set.Icc 0 D.T → f i s ≤ f i D.T := by
    intro i s hs
    have hsum := intervalIntegral.integral_add_adjacent_intervals (μ := MeasureTheory.volume)
      ((W.continuous i).intervalIntegrable 0 s)
      ((W.continuous i).intervalIntegrable s D.T)
    have hnonneg := intervalIntegral.integral_nonneg (μ := MeasureTheory.volume) hs.2 (fun r hr =>
      W.nonneg i r ⟨hs.1.trans hr.1, hr.2⟩)
    dsimp [f]
    linarith
  apply galerkin_bound_core D ‖D.u D.T - D.P (D.u D.T)‖ (norm_nonneg _)
  intro s hs
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [W.norm_identity s hs, W.norm_identity D.T ⟨D.time_nonneg, le_rfl⟩]
  apply Finset.sum_le_sum
  intro i _
  exact (sq_le_sq₀ (hn i s hs) (hn i D.T ⟨D.time_nonneg, le_rfl⟩)).mpr
    (hm i s hs)

end LanczosExp
