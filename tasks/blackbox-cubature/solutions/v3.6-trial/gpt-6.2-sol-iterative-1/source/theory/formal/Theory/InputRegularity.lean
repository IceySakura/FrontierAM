import Theory.Profiles
import Mathlib.MeasureTheory.Function.LpSpace.Basic

namespace Cubature

open MeasureTheory ProbabilityTheory Filter
open scoped Topology ContDiff BigOperators ENNReal

variable {d : ℕ}

private noncomputable def verticalJet (m : ℕ) (is : List (Option (Fin d)))
    (x : Option (Fin d) → ℝ) : ℝ :=
  if is.count none = is.length then iteratedDeriv is.length (verticalProfile m) (x none) else 0

private noncomputable def affineJet : List (Option (Fin d)) → (Option (Fin d) → ℝ) → ℝ
  | [], x => ∑ i : Fin d, x (some i)
  | [none], _ => 0
  | [some _], _ => 1
  | _ :: _ :: _, _ => 0

private theorem verticalJet_hasDeriv {m : ℕ} (hm : 2 ≤ m)
    (j : Option (Fin d)) (is : List (Option (Fin d))) (h : (j :: is).count none < m)
    (x : Option (Fin d) → ℝ) :
    HasDerivAt (fun t : ℝ => verticalJet m is (x + Pi.single j t))
      (verticalJet m (j :: is) x) 0 := by
  by_cases he : is.count none = is.length
  · cases j with
    | none =>
      have hc : is.length < m - 1 := by
        simp only [List.count_cons_self, he] at h
        omega
      have hd := (contDiff_nat_iff_iteratedDeriv.mp (contDiff_verticalProfile hm)).2 _ hc (x none)
      have hd' := hd.hasDerivAt.comp_of_eq 0
        ((hasDerivAt_id (0 : ℝ)).const_add (x none)) (by simp)
      simpa [verticalJet, he, Pi.add_apply, Pi.single_eq_same, iteratedDeriv_succ, Function.comp_def]
        using hd'
    | some i =>
      have hne : (some i :: is).count (none : Option (Fin d)) ≠ is.length + 1 := by
        simpa [List.count_cons, he] using (Nat.ne_of_lt (Nat.lt_succ_self is.length))
      have hh := hasDerivAt_const (0 : ℝ) (iteratedDeriv is.length (verticalProfile m) (x none))
      simpa [verticalJet, he, hne, Pi.add_apply, Pi.single_eq_of_ne (by simp : none ≠ some i)]
        using hh
  · have hle : is.count none ≤ is.length := List.count_le_length
    have hn : (j :: is).count none ≠ is.length + 1 := by
      cases j with
      | none => simpa [List.count_cons_self]
      | some i =>
        simpa [List.count_cons] using (Nat.ne_of_lt (Nat.lt_succ_of_le hle))
    simpa [verticalJet, he, hn] using (hasDerivAt_const (0 : ℝ) (0 : ℝ))

private theorem affineJet_hasDeriv
    (j : Option (Fin d)) (is : List (Option (Fin d))) (x : Option (Fin d) → ℝ) :
    HasDerivAt (fun t : ℝ => affineJet is (x + Pi.single j t)) (affineJet (j :: is) x) 0 := by
  cases is with
  | nil =>
    cases j with
    | none =>
      have he (i : Fin d) (t : ℝ) : (Pi.single none t : Option (Fin d) → ℝ) (some i) = 0 :=
        Pi.single_eq_of_ne (by simp) _
      simpa [affineJet, Pi.add_apply, he]
        using (hasDerivAt_const (0 : ℝ) (∑ i : Fin d, x (some i)))
    | some i =>
      have hsum (t : ℝ) : ∑ k : Fin d, (Pi.single (some i) t : Option (Fin d) → ℝ) (some k) = t := by
        classical
        rw [Finset.sum_eq_single i]
        · simp
        · intro k _ h
          exact Pi.single_eq_of_ne (by simpa using h) _
        · simp
      simpa [affineJet, Pi.add_apply, Finset.sum_add_distrib, hsum]
        using ((hasDerivAt_id (0 : ℝ)).const_add (∑ k : Fin d, x (some k)))
  | cons i is =>
    cases is with
    | nil =>
      cases i <;> simp [affineJet, hasDerivAt_const]
    | cons k is => simp [affineJet, hasDerivAt_const]

private theorem partials_fullSurface {m : ℕ} (hm : 2 ≤ m) (is : List (Option (Fin d)))
    (h : is.count none < m) :
    partials is (fullSurface m) = fun x => verticalJet m is x - affineJet is x := by
  induction is with
  | nil =>
    funext x
    simp [partials, fullSurface, jumpSurface, verticalJet, affineJet]
  | cons j is ih =>
    have ht : is.count none < m := (List.count_le_count_cons (a := none) (b := j)).trans_lt h
    rw [partials, ih ht]
    funext x
    exact ((verticalJet_hasDeriv hm j is h x).sub (affineJet_hasDeriv j is x)).deriv

private theorem gaussianPoly_memLp {m : ℕ} (hm : m ≠ 0) {p : ℝ≥0∞} (hp : p ≠ ⊤) :
    MemLp (fun t : ℝ => (1 + |t|) ^ m) p (gaussianReal 0 1) := by
  let q : ℝ≥0∞ := m
  have hq : q ≠ 0 := by simpa [q] using hm
  have hqt : q ≠ ⊤ := by simp [q]
  have hi : MemLp (fun t : ℝ => 1 + |t|) (p * q) (gaussianReal 0 1) := by
    have h := memLp_id_gaussianReal' (μ := (0 : ℝ)) (v := 1) (p * q)
      (ENNReal.mul_ne_top hp hqt)
    simpa [Real.norm_eq_abs, Pi.add_def] using (memLp_const (1 : ℝ)).add h.norm
  have hh := hi.norm_rpow_div q
  rw [div_eq_mul_inv, mul_assoc, ENNReal.mul_inv_cancel hq hqt, mul_one] at hh
  have hAbs (t : ℝ) : abs (1 + |t|) = 1 + |t| := abs_of_nonneg (by positivity)
  simpa [q, Real.norm_eq_abs, hAbs, Real.rpow_natCast] using hh

private theorem verticalDerivative_memLp {m : ℕ} (hm : 2 ≤ m) {j : ℕ} (hj : j < m)
    {p : ℝ≥0∞} (hp : p ≠ ⊤) :
    MemLp (iteratedDeriv j (verticalProfile m)) p (gaussianReal 0 1) := by
  obtain ⟨B, hB, hb⟩ := vertical_polynomial_bound hm j hj
  have hP := (gaussianPoly_memLp (show m ≠ 0 by omega) hp).const_mul B
  have hc := (contDiff_verticalProfile hm).continuous_iteratedDeriv j
    (by exact_mod_cast (show j ≤ m - 1 by omega))
  refine hP.mono' hc.aestronglyMeasurable (Eventually.of_forall fun t => ?_)
  simpa only [Real.norm_eq_abs] using hb t

private theorem jets_continuous {m : ℕ} (hm : 2 ≤ m) (is : List (Option (Fin d)))
    (h : is.count none < m) :
    Continuous (fun x => verticalJet m is x - affineJet is x) := by
  apply Continuous.sub
  · change Continuous (fun x : Option (Fin d) → ℝ =>
      if is.count none = is.length then iteratedDeriv is.length (verticalProfile m) (x none) else 0)
    by_cases he : is.count none = is.length
    · simp only [verticalJet, he, ite_true]
      have hc := (contDiff_verticalProfile hm).continuous_iteratedDeriv is.length
        (by exact_mod_cast (show is.length ≤ m - 1 by omega))
      exact hc.comp (continuous_apply _)
    · simpa [verticalJet, he] using (continuous_const : Continuous (fun _ : Option (Fin d) → ℝ => (0 : ℝ)))
  · change Continuous (fun x : Option (Fin d) → ℝ => affineJet is x)
    cases is with
    | nil => unfold affineJet; fun_prop
    | cons a as =>
      cases as with
      | nil => cases a <;> simp [affineJet, continuous_const]
      | cons b bs => simp [affineJet, continuous_const]

private theorem jets_memLp {m : ℕ} (hm : 2 ≤ m) (is : List (Option (Fin d)))
    (h : is.count none < m) (p : ℝ≥0∞) (hp : p ≠ ⊤) :
    MemLp (fun x => verticalJet m is x - affineJet is x) p (gaussianProduct (Option (Fin d))) := by
  unfold gaussianProduct
  have v : MemLp (verticalJet m is) p (Measure.pi (fun _ : Option (Fin d) => gaussianReal 0 1)) := by
    change MemLp (fun x : Option (Fin d) → ℝ =>
      if is.count none = is.length then iteratedDeriv is.length (verticalProfile m) (x none) else 0) p _
    by_cases he : is.count none = is.length
    · simp only [verticalJet, he, ite_true]
      exact (verticalDerivative_memLp hm (he ▸ h) hp).comp_measurePreserving
        (measurePreserving_eval _ none)
    · simpa [he] using (memLp_const (0 : ℝ) :
        MemLp (fun _ : Option (Fin d) → ℝ => (0 : ℝ)) p (Measure.pi (fun _ => gaussianReal 0 1)))
  have a : MemLp (affineJet is) p (Measure.pi (fun _ : Option (Fin d) => gaussianReal 0 1)) := by
    change MemLp (fun x : Option (Fin d) → ℝ => affineJet is x) p _
    cases is with
    | nil =>
      unfold affineJet
      apply memLp_finsetSum
      intro i _
      exact (memLp_id_gaussianReal' p hp).comp_measurePreserving (measurePreserving_eval _ (some i))
    | cons i is =>
      cases is with
      | nil => cases i <;> simp [affineJet, memLp_const]
      | cons j is => simp [affineJet, memLp_const]
  exact v.sub a

theorem input_derivatives_continuous_memLp {m : ℕ} (hm : 2 ≤ m)
    (is : List (Option (Fin d))) (h : is.count none < m) :
    Continuous (partials is (fullSurface m)) ∧
      ∀ (p : ℝ≥0∞), p ≠ ⊤ →
        MemLp (partials is (fullSurface m)) p (gaussianProduct (Option (Fin d))) := by
  rw [partials_fullSurface hm is h]
  exact ⟨jets_continuous hm is h, jets_memLp hm is h⟩

theorem input_hasContinuousLastPartial {m : ℕ} (hm : 2 ≤ m) (j : Option (Fin d))
    (is : List (Option (Fin d))) (h : (j :: is).count none < m) :
    HasContinuousLastPartial j is (fullSurface m) := by
  have ht : is.count none < m := (List.count_le_count_cons (a := none) (b := j)).trans_lt h
  refine ⟨fun x => verticalJet m (j :: is) x - affineJet (j :: is) x,
    jets_continuous hm (j :: is) h, fun x => ?_⟩
  rw [partials_fullSurface hm is ht]
  exact (verticalJet_hasDeriv hm j is h x).sub (affineJet_hasDeriv j is x)

end Cubature
