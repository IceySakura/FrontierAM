import Theory.R1Kappa

/-!
# R1: the conclusion part

For the counterexample `θ ≡ 1`, `φ(x) = κ_m(x_j) - ∑_{k ≠ j} x_k` we show
`P_j f (y) = Φbar (ξ_m (∑_k y_k))` with `Φbar u = ∫_u^∞ ρ`. Since `Φbar` is a smooth diffeomorphism
onto its image and `ξ_m = κ_m⁻¹` with `κ_m ∉ C^{m+1}` at `0`, the one-dimensional profile
`G = Φbar ∘ ξ_m` is not `C^{m+1}`, so `P_j f` has no classical derivatives of order `> m` with
continuous intermediate derivatives; in particular `P_j f ∉ C^{r'}_mix` whenever `∑ r' > m`.
-/

namespace Cubature.R1

open MeasureTheory Filter Topology ProbabilityTheory
open scoped ContDiff

/-! The helper lemmas live in the sub-namespace `Cubature.R1.Concl` (to avoid name clashes with
other `R1*` modules); the two final results are in `Cubature.R1`. -/
namespace Concl

/-! ### The Gaussian tail `Φbar u = ∫_u^∞ ρ` -/

/-- The Gaussian tail function `Φbar u = ∫_{(u, ∞)} ρ`. -/
noncomputable def Φbar (u : ℝ) : ℝ := ∫ t in Set.Ioi u, ρ t

lemma ρ_continuous : Continuous ρ := by
  unfold ρ gaussianPDFReal
  fun_prop

lemma ρ_contDiff (k : ℕ∞) : ContDiff ℝ k ρ := by
  unfold ρ gaussianPDFReal
  fun_prop

lemma ρ_pos (t : ℝ) : 0 < ρ t := gaussianPDFReal_pos 0 1 t one_ne_zero

lemma Φbar_eq (u : ℝ) : Φbar u = Φbar 0 - ∫ t in (0 : ℝ)..u, ρ t := by
  have hi : ∀ a : ℝ, IntegrableOn ρ (Set.Ioi a) := fun a =>
    (integrable_gaussianPDFReal 0 1).integrableOn
  rw [← intervalIntegral.integral_Ioi_sub_Ioi' (hi 0) (hi u)]
  simp [Φbar]

lemma hasDerivAt_Φbar (u : ℝ) : HasDerivAt Φbar (-ρ u) u := by
  have h := ((ρ_continuous.integral_hasStrictDerivAt 0 u).hasDerivAt).const_sub (Φbar 0)
  have he : Φbar = fun u => Φbar 0 - ∫ t in (0 : ℝ)..u, ρ t := funext Φbar_eq
  rw [he]
  exact h

lemma deriv_Φbar : deriv Φbar = fun u => -ρ u := funext fun u => (hasDerivAt_Φbar u).deriv

lemma Φbar_contDiff : ContDiff ℝ ∞ Φbar := by
  rw [contDiff_infty_iff_deriv]
  refine ⟨fun u => (hasDerivAt_Φbar u).differentiableAt, ?_⟩
  rw [deriv_Φbar]
  exact (ρ_contDiff ⊤).neg

/-! ### The preintegrated function -/

lemma preint_eq (n m : ℕ) (j : Fin (n + 1)) :
    preint j (gaussianPDFReal 0 1) (fun x => θ n x * ind (φ n m j x)) =
      fun y => Φbar (ξ m (∑ k, y k)) := by
  funext y
  simp only [preint, θ, φ, Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove, one_mul, Φbar]
  rw [← integral_indicator measurableSet_Ioi]
  congr 1
  funext t
  simp only [Set.indicator, Set.mem_Ioi, ind, ξ_lt_iff, sub_pos]
  split_ifs <;> simp

/-! ### Functions of the coordinate sum -/

variable {n : ℕ}

lemma sum_smul_single (i : Fin n) (s : ℝ) :
    ∑ k, (s • (Pi.single i (1 : ℝ) : Fin n → ℝ)) k = s := by
  rw [Finset.sum_eq_single i]
  · simp
  · intro b _ hb
    simp [hb]
  · intro h
    exact absurd (Finset.mem_univ i) h

lemma sum_add_smul_single (y : Fin n → ℝ) (i : Fin n) (t : ℝ) :
    ∑ k, (y + t • (Pi.single i (1 : ℝ) : Fin n → ℝ)) k = (∑ k, y k) + t := by
  simp only [Pi.add_apply]
  rw [Finset.sum_add_distrib, sum_smul_single]

lemma partialDeriv_comp_sum (H : ℝ → ℝ) (i : Fin n) :
    partialDeriv i (fun y => H (∑ k, y k)) = fun y => deriv H (∑ k, y k) := by
  funext y
  simp only [partialDeriv, lineDeriv]
  have h : (fun t : ℝ => H (∑ k, (y + t • (Pi.single i (1 : ℝ) : Fin n → ℝ)) k)) =
      fun t => H ((∑ k, y k) + t) := by
    funext t
    rw [sum_add_smul_single]
  rw [h, deriv_comp_const_add, add_zero]

lemma lineDifferentiableAt_comp_sum (H : ℝ → ℝ) (i : Fin n) (y : Fin n → ℝ) :
    LineDifferentiableAt ℝ (fun y => H (∑ k, y k)) y (Pi.single i 1) ↔
      DifferentiableAt ℝ H (∑ k, y k) := by
  simp only [LineDifferentiableAt]
  have h : (fun t : ℝ => H (∑ k, (y + t • (Pi.single i (1 : ℝ) : Fin n → ℝ)) k)) =
      fun t => H ((∑ k, y k) + t) := by
    funext t
    rw [sum_add_smul_single]
  rw [h, differentiableAt_comp_add_left, add_zero]

lemma iterPartial_comp_sum (H : ℝ → ℝ) : ∀ l : List (Fin n),
    iterPartial l (fun y => H (∑ k, y k)) = fun y => iteratedDeriv l.length H (∑ k, y k)
  | [] => by simp [iterPartial]
  | i :: l => by
    rw [iterPartial, iterPartial_comp_sum H l, partialDeriv_comp_sum, List.length_cons,
      iteratedDeriv_succ]

lemma differentiable_of_partialsExist (H : ℝ → ℝ) : ∀ l : List (Fin n),
    PartialsExist l (fun y => H (∑ k, y k)) → ∀ k < l.length, Differentiable ℝ (iteratedDeriv k H)
  | [], _ => by simp
  | i :: l, h => by
    obtain ⟨h1, h2⟩ := h
    intro k hk
    rw [List.length_cons] at hk
    rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | hk
    · exact differentiable_of_partialsExist H l h1 k hk
    · subst hk
      intro s
      have h3 := h2 (s • Pi.single i 1)
      rw [iterPartial_comp_sum, lineDifferentiableAt_comp_sum, sum_smul_single] at h3
      exact h3

lemma continuous_of_comp_sum (F : ℝ → ℝ) (i₀ : Fin n)
    (h : Continuous fun y : Fin n → ℝ => F (∑ k, y k)) : Continuous F := by
  have he : F = (fun y : Fin n → ℝ => F (∑ k, y k)) ∘
      fun s : ℝ => s • (Pi.single i₀ (1 : ℝ) : Fin n → ℝ) := by
    funext s
    simp only [Function.comp, sum_smul_single]
  rw [he]
  exact h.comp (continuous_id.smul continuous_const)

lemma continuous_of_suffix (H : ℝ → ℝ) (l : List (Fin n)) (i₀ : Fin n)
    (h : ∀ l' : List (Fin n), l' <:+ l → Continuous (iterPartial l' (fun y => H (∑ k, y k)))) :
    ∀ k ≤ l.length, Continuous (iteratedDeriv k H) := by
  intro k hk
  have hs : l.drop (l.length - k) <:+ l := List.drop_suffix _ _
  have hlen : (l.drop (l.length - k)).length = k := by
    rw [List.length_drop]
    omega
  have hc := h _ hs
  rw [iterPartial_comp_sum, hlen] at hc
  exact continuous_of_comp_sum _ i₀ hc

/-- From classical partial derivatives of `H ∘ (∑)` along a list of length `> m` (with continuous
intermediate derivatives) we get `H ∈ C^{m+1}`. -/
lemma contDiff_of_partials {m : ℕ} (H : ℝ → ℝ) (l : List (Fin n)) (hl : m < l.length)
    (hP : PartialsExist l (fun y => H (∑ k, y k)))
    (hC : ∀ l' : List (Fin n), l' <:+ l → Continuous (iterPartial l' (fun y => H (∑ k, y k)))) :
    ContDiff ℝ (m + 1) H := by
  obtain ⟨i₀, -⟩ := List.exists_mem_of_length_pos (show 0 < l.length by omega)
  have h1 := differentiable_of_partialsExist H l hP
  have h2 := continuous_of_suffix H l i₀ hC
  have h3 : ContDiff ℝ ((m + 1 : ℕ) : ℕ∞ω) H := by
    rw [contDiff_nat_iff_iteratedDeriv]
    exact ⟨fun k hk => h2 k (by omega), fun k hk => h1 k (by omega)⟩
  exact_mod_cast h3

/-! ### The profile `G = Φbar ∘ ξ_m` is not `C^{m+1}` -/

lemma κ_zero (m : ℕ) : κ m 0 = 0 := by simp [κ]

lemma ξ_zero (m : ℕ) : ξ m 0 = 0 := by
  have h := ξ_κ m 0
  rwa [κ_zero] at h

/-- `G = Φbar ∘ ξ_m` is not `C^{m+1}`: otherwise, `G'(0) = -ρ(0) ≠ 0` and the local inverse `L` of
`G` near `0` would be `C^{m+1}`, hence so would be `κ_m = L ∘ Φbar` near `0`. -/
lemma not_contDiff_Φbar_ξ {m : ℕ} (hm : 1 ≤ m) : ¬ ContDiff ℝ (m + 1) (fun s => Φbar (ξ m s)) := by
  intro hG
  have hG0 : ContDiffAt ℝ (m + 1) (fun s => Φbar (ξ m s)) 0 := hG.contDiffAt
  have hn : ((m : ℕ∞ω) + 1) ≠ 0 := by simp
  have hGd : DifferentiableAt ℝ (fun s => Φbar (ξ m s)) 0 := hG0.differentiableAt hn
  -- `κ_m'(0) = 1`
  have hκd : HasDerivAt (κ m) 1 0 := by
    have h := κ_hasDerivAt m hm 0
    have hm0 : m ≠ 0 := by omega
    simpa [hm0] using h
  -- chain rule: `Φbar = G ∘ κ_m`, so `-ρ 0 = G'(0) * 1`
  have hGκ : (fun s => Φbar (ξ m s)) ∘ κ m = Φbar := by
    funext t
    simp [ξ_κ]
  have hcomp : HasDerivAt ((fun s => Φbar (ξ m s)) ∘ κ m)
      (deriv (fun s => Φbar (ξ m s)) 0 * 1) 0 := by
    have h : HasDerivAt (fun s => Φbar (ξ m s)) (deriv (fun s => Φbar (ξ m s)) 0) (κ m 0) := by
      rw [κ_zero]
      exact hGd.hasDerivAt
    exact h.comp 0 hκd
  rw [hGκ] at hcomp
  have hc : deriv (fun s => Φbar (ξ m s)) 0 = -ρ 0 := by
    have h := hcomp.unique (hasDerivAt_Φbar 0)
    simpa using h
  have hc0 : deriv (fun s => Φbar (ξ m s)) 0 ≠ 0 := by
    rw [hc]
    exact neg_ne_zero.mpr (ρ_pos 0).ne'
  -- local inverse of `G` at `0`
  have hf' := hGd.hasDerivAt.hasFDerivAt_equiv hc0
  have hL : ContDiffAt ℝ (m + 1) (hG0.localInverse hf' hn) ((fun s => Φbar (ξ m s)) 0) :=
    hG0.to_localInverse hf' hn
  have hleft : ∀ᶠ y in 𝓝 0, hG0.localInverse hf' hn ((fun s => Φbar (ξ m s)) y) = y :=
    (hG0.hasStrictFDerivAt' hf' hn).eventually_left_inverse
  have hG00 : (fun s => Φbar (ξ m s)) 0 = Φbar 0 := by simp [ξ_zero]
  rw [hG00] at hL
  -- `κ_m = L ∘ Φbar` near `0`
  have hκc : Tendsto (κ m) (𝓝 0) (𝓝 0) := by
    have h := (κ_continuous m).tendsto 0
    rwa [κ_zero] at h
  have hev : κ m =ᶠ[𝓝 0] (hG0.localInverse hf' hn) ∘ Φbar := by
    filter_upwards [hκc.eventually hleft] with t ht
    simp only [Function.comp, ξ_κ] at ht ⊢
    exact ht.symm
  have hΦ : ContDiffAt ℝ (m + 1) Φbar 0 := by
    have h : ContDiff ℝ ((m + 1 : ℕ) : ℕ∞ω) Φbar := contDiff_infty.1 Φbar_contDiff (m + 1)
    exact_mod_cast h.contDiffAt
  exact κ_not_contDiffAt m hm ((hL.comp 0 hΦ).congr_of_eventuallyEq hev)

/-- A list containing each coordinate `k` exactly `r k` times. -/
lemma exists_list_count (r : Fin n → ℕ) :
    ∃ L : List (Fin n), (∀ i, L.count i = r i) ∧ L.length = ∑ k, r k := by
  refine ⟨(List.finRange n).flatMap (fun k => List.replicate (r k) k), ?_, ?_⟩
  · intro i
    rw [List.count_flatMap]
    have h : (List.count i ∘ fun k => List.replicate (r k) k) =
        fun k => if k = i then r k else 0 := by
      funext k
      simp only [Function.comp, List.count_replicate, beq_iff_eq]
    rw [h, ← Fin.sum_univ_def]
    simp
  · rw [List.length_flatMap, Fin.sum_univ_def]
    simp

end Concl

open Concl

/-! ### The conclusion conjuncts -/

/-- No classical derivative of `P_j f` of order `> m`, in any order of differentiation, exists with
continuous intermediate derivatives. -/
theorem no_high_partials_preint (n m : ℕ) (hm : 1 ≤ m) (j : Fin (n + 1)) :
    ∀ l : List (Fin n), m < l.length →
      ¬ (PartialsExist l (preint j (gaussianPDFReal 0 1) (fun x => θ n x * ind (φ n m j x))) ∧
          ∀ l' : List (Fin n), l' <:+ l →
            Continuous (iterPartial l'
              (preint j (gaussianPDFReal 0 1) (fun x => θ n x * ind (φ n m j x))))) := by
  intro l hl h
  obtain ⟨hP, hC⟩ := h
  rw [preint_eq] at hP hC
  exact not_contDiff_Φbar_ξ hm (contDiff_of_partials (fun s => Φbar (ξ m s)) l hl hP hC)

/-- `P_j f ∉ C^{r'}_mix(ℝ^{d-1})` as soon as `∑ r' > m`. -/
theorem not_CMix_preint (n m : ℕ) (hm : 1 ≤ m) (j : Fin (n + 1)) (r' : Fin n → ℕ)
    (hr : m < ∑ k, r' k) :
    ¬ CMix r' (preint j (gaussianPDFReal 0 1) (fun x => θ n x * ind (φ n m j x))) := by
  intro hC
  obtain ⟨L, hcount, hlen⟩ := exists_list_count r'
  apply no_high_partials_preint n m hm j L (by omega)
  refine ⟨(hC L ?_).1, fun l' hl' => (hC l' ?_).2⟩
  · intro i
    simp only [multiIndex, hcount, le_refl]
  · intro i
    exact (hl'.sublist.count_le i).trans (hcount i).le

end Cubature.R1
