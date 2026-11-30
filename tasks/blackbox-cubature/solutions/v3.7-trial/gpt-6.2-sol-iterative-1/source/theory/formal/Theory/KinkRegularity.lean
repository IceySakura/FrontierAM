import Theory.GaussianTail
import Mathlib.Analysis.Calculus.Deriv.Polynomial

open MeasureTheory ProbabilityTheory Set
open scoped Polynomial NNReal
set_option maxHeartbeats 800000

namespace Cubature

section Density

private theorem density_deriv (t : ℝ) :
    HasDerivAt density (-t * density t) t := by
  let c : ℝ := 1 / Real.sqrt (2 * Real.pi)
  have he : density = fun y => c * Real.exp (-(y^2)/2) := by
    funext y
    simp [c, density, gaussianPDFReal]
  have h : HasDerivAt (fun y : ℝ => -(y^2)/2) (-t) t := by
    convert (((hasDerivAt_id t).pow 2).neg.div_const 2) using 1 <;> simp [id] <;> ring
  rw [he]
  convert h.exp.const_mul c using 1 <;> ring

private theorem density_growth : CPoly density := by
  refine ⟨density_cont, 1 / Real.sqrt (2 * Real.pi), by positivity, 0, fun t => ?_⟩
  have hp : 0 ≤ 1 / Real.sqrt (2 * Real.pi) := by positivity
  have he : Real.exp (-(t ^ 2) / 2) ≤ 1 := Real.exp_le_one_iff.mpr
    (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg t)) (by norm_num))
  simp only [density, gaussianPDFReal, sub_zero, NNReal.coe_one, mul_one, pow_zero, Real.norm_eq_abs]
  simp only [one_div] at hp ⊢
  rw [abs_of_nonneg (mul_nonneg hp (Real.exp_pos (-(t^2)/2)).le)]
  exact mul_le_of_le_one_right hp he

private theorem polynomial_growth (p : ℝ[X]) : PolyGrowth p.eval := by
  refine Polynomial.induction_on' p ?_ ?_
  · intro f g hf hg
    simpa only [Polynomial.eval_add] using hf.add hg
  · intro n a
    have h : PolyGrowth (fun t : ℝ => t^n) := by
      induction n with
      | zero => simpa using PolyGrowth.const (E := ℝ) 1
      | succ n ih => simpa [pow_succ] using ih.mul PolyGrowth.id
    simpa only [Polynomial.eval_monomial] using (PolyGrowth.const a).mul h

private noncomputable def gaussianPolynomial : ℕ → ℝ[X]
  | 0 => 1
  | n+1 => (gaussianPolynomial n).derivative - Polynomial.X * gaussianPolynomial n

private noncomputable def rhoDerivative (n : ℕ) (t : ℝ) : ℝ :=
  (gaussianPolynomial n).eval t * density t

private theorem rhoDerivative_cpoly (n : ℕ) : CPoly (rhoDerivative n) :=
  (show CPoly (gaussianPolynomial n).eval from
    ⟨(gaussianPolynomial n).continuous, polynomial_growth _⟩).mul density_growth

private theorem rhoDerivative_deriv (n : ℕ) (t : ℝ) :
    HasDerivAt (rhoDerivative n) (rhoDerivative (n+1) t) t := by
  have he : rhoDerivative (n+1) t =
      (gaussianPolynomial n).derivative.eval t * density t +
        (gaussianPolynomial n).eval t * (-t * density t) := by
    simp [rhoDerivative, gaussianPolynomial]
    ring
  rw [he]
  exact ((gaussianPolynomial n).hasDerivAt t).fun_mul (density_deriv t)

end Density

section Rectangular

variable {ι : Type*} [Fintype ι] [DecidableEq ι]
  {q : ℕ} {cap : Multiset ι} {φ : ℝ × Point ι → ℝ}

omit [Fintype ι] [DecidableEq ι] in
private theorem left_budget {b c : Multiset ι} (h : b+c ≤ cap) : b ≤ cap :=
  (le_self_add).trans h

omit [Fintype ι] [DecidableEq ι] in
private theorem budget_shift {b c : Multiset ι} {i : ι} (h : b + (i ::ₘ c) ≤ cap) :
    (i ::ₘ b) + c ≤ cap := by
  simpa only [Multiset.add_cons, Multiset.cons_add] using h

theorem RectJet.trace (J : RectJet q cap φ) {u : Point ι → ℝ} {k : ℕ}
    {a : ℕ} {b c : Multiset ι} (hu : MixedReg k c u)
    (hv : a+k ≤ q) (hb : b+c ≤ cap) :
    MixedReg k c (fun x => J.value a b (u x,x)) := by
  induction k generalizing a b c with
  | zero =>
    exact (J.continuous_growth a b (by omega) (left_budget hb)).comp_graph hu.cpoly
  | succ k ih =>
    refine ⟨(J.continuous_growth a b (by omega) (left_budget hb)).comp_graph hu.cpoly,
      fun i v h => ?_⟩
    obtain ⟨w, dw, rw⟩ := hu.2 i v h
    have hav : a+1 ≤ q := by omega
    have h₀ : b+v ≤ cap := (add_le_add_right (rest_le h) b).trans hb
    have h₁ : (i ::ₘ b)+v ≤ cap := budget_shift ((add_le_add_right h b).trans hb)
    have hi : i ::ₘ b ≤ cap := left_budget h₁
    have hu' := hu.mono (Nat.le_succ k) (rest_le h)
    refine ⟨_, along_graph (J.vertical a b hav (left_budget h₀))
      (J.horizontal a b i (by omega) hi)
      (J.continuous_growth (a+1) b hav (left_budget h₀)).1
      (J.continuous_growth a (i ::ₘ b) (by omega) hi).1 dw, ?_⟩
    exact (ih hu' (by omega) h₁).add ((ih hu' (by omega) h₀).mul rw)

private theorem cpoly_fst {g : ℝ → ℝ} (hg : CPoly g) :
    CPoly (fun p : ℝ × Point ι => g p.1) := by
  refine ⟨hg.1.comp continuous_fst, hg.2.comp ⟨1, zero_le_one, 1, fun p => ?_⟩⟩
  simpa only [one_mul, pow_one] using (norm_fst_le p).trans (le_add_of_nonneg_left zero_le_one)

theorem density_trace {u : Point ι → ℝ} {k : ℕ} {c : Multiset ι}
    (hu : MixedReg k c u) (a : ℕ) :
    MixedReg k c (fun x => rhoDerivative a (u x)) := by
  induction k generalizing c a with
  | zero =>
    have h : CPoly (fun p : ℝ × Point ι => rhoDerivative a p.1) := cpoly_fst (rhoDerivative_cpoly a)
    exact h.comp_graph hu.cpoly
  | succ k ih =>
    have h : CPoly (fun p : ℝ × Point ι => rhoDerivative a p.1) := cpoly_fst (rhoDerivative_cpoly a)
    refine ⟨h.comp_graph hu.cpoly, fun i b h => ?_⟩
    obtain ⟨v, dv, rv⟩ := hu.2 i b h
    refine ⟨fun x => rhoDerivative (a+1) (u x) * v x, fun x => ?_,
      (ih (hu.mono (Nat.le_succ k) (rest_le h)) (a+1)).mul rv⟩
    have hh := (rhoDerivative_deriv a (u x)).comp_of_eq (0 : ℝ) (dv x) (by simp)
    simpa [HasLineDerivAt, Function.comp_def] using hh

theorem RectJet.root_reg (J : RectJet q cap φ) (hv : 1 ≤ q) {δ : ℝ}
    (hδ : 0 < δ) (hl : ∀ p, δ ≤ J.value 1 0 p)
    {u : Point ι → ℝ} (hu : CPoly u) (hz : ∀ x, φ (u x,x) = 0)
    (hm : ∀ x, StrictMono (fun t => φ (t,x))) {k : ℕ} {c : Multiset ι}
    (hk : k ≤ q) (hc : c ≤ cap) :
    MixedReg k c u := by
  induction k generalizing c with
  | zero => exact hu
  | succ k ih =>
    refine ⟨hu, fun i b h => ?_⟩
    have h₀ : b ≤ cap := (rest_le h).trans hc
    have h₁ : i ::ₘ b ≤ cap := h.trans hc
    have hi : i ::ₘ (0 : Multiset ι) ≤ cap :=
      (Multiset.cons_le_cons i (show (0 : Multiset ι) ≤ b from zero_le)).trans h₁
    have vert := J.vertical 0 0 hv zero_le
    have horiz := J.horizontal 0 0 i (Nat.zero_le _) hi
    rw [J.at_zero] at vert horiz
    let a := fun x => J.value 1 0 (u x,x)
    let g := fun x => J.value 0 (i ::ₘ 0) (u x,x)
    have hd := root_partial vert horiz (J.continuous_growth 1 0 hv zero_le).1
      (J.continuous_growth 0 (i ::ₘ 0) (Nat.zero_le _) hi).1 hz hm
      (fun p => ne_of_gt (hδ.trans_le (hl p)))
    have ih₁ := ih (Nat.le_trans (Nat.le_succ k) hk) h₀
    have ra : MixedReg k b a := J.trace ih₁ (by omega) (by simpa using h₀)
    have rg : MixedReg k b g := J.trace ih₁ (by omega) (by simpa using h₁)
    exact ⟨_, hd, rg.neg.mul (ra.inv_lower hδ fun x => hl (u x,x))⟩

/-- Generic (not necessarily vanishing) moving tail. The root must supply derivatives through
`k`; the moving integrand needs only `k-1` vertical derivatives. -/
theorem RectJet.tail_reg (J : RectJet q cap φ) {u : Point ι → ℝ}
    (R : ∀ k c, k ≤ q → c ≤ cap → MixedReg k c u)
    {k : ℕ} {a c : Multiset ι} (hk : k ≤ q) (hc : a+c ≤ cap) :
    MixedReg k c (fun x => gaussianTail (J.value 0 a) (u x,x)) := by
  induction k generalizing a c with
  | zero =>
    exact (gaussianTail_cpoly (J.continuous_growth 0 a (Nat.zero_le _) (left_budget hc))).comp_graph
      (R 0 c hk (le_add_self.trans hc)).cpoly
  | succ k ih =>
    have ha : a ≤ cap := left_budget hc
    have hc₀ : c ≤ cap := (le_add_self).trans hc
    have F := J.continuous_growth 0 a (Nat.zero_le _) ha
    have U := (R (k+1) c hk hc₀).cpoly
    have T := (gaussianTail_cpoly F).comp_graph U
    refine ⟨T, fun i b h => ?_⟩
    have hb : b ≤ cap := (rest_le h).trans hc₀
    have hi : (i ::ₘ a) + b ≤ cap := budget_shift ((add_le_add_right h a).trans hc)
    have hab : a+b ≤ cap := (add_le_add_right (rest_le h) a).trans hc
    obtain ⟨v, dv, rv⟩ := (R (k+1) c hk hc₀).2 i b h
    have Gi := J.continuous_growth 0 (i ::ₘ a) (Nat.zero_le _) (left_budget hi)
    have H := moving_tail F Gi (J.horizontal 0 a i (Nat.zero_le _) (left_budget hi)) dv
    refine ⟨_, H, ?_⟩
    have U' := R k b (by omega) hb
    have rho : MixedReg k b (fun x => density (u x)) := by
      simpa [rhoDerivative, gaussianPolynomial] using density_trace U' 0
    have thr := J.trace U' (a := 0) (by omega) hab
    exact (ih (by omega) hi).add ((rho.mul thr).neg.mul rv)

noncomputable def preintegrateKink (φ : ℝ × Point ι → ℝ) (x : Point ι) : ℝ :=
  ∫ t : ℝ, max (φ (t,x)) 0 ∂normal1

theorem kink_reg (J : RectJet q cap φ) (hv : 1 ≤ q) (hc : cap.card ≤ q+1)
    {δ : ℝ} (hδ : 0 < δ) (hl : ∀ p, δ ≤ J.value 1 0 p) :
    MixedReg cap.card cap (preintegrateKink φ) := by
  have V := J.vertical 0 0 hv zero_le
  have F := J.continuous_growth 0 0 (Nat.zero_le _) zero_le
  rw [J.at_zero] at V F
  obtain ⟨u, hu, hz, hm⟩ := root_data hδ F V hl
  have R : ∀ k c, k ≤ q → c ≤ cap → MixedReg k c u :=
    fun _ _ => J.root_reg hv hδ hl hu hz hm
  have eqT : preintegrateKink φ = fun x => gaussianTail φ (u x,x) := by
    funext x
    rw [preintegrateKink, gaussianTail, ← integral_indicator measurableSet_Ioi]
    apply integral_congr_ae
    exact Filter.Eventually.of_forall fun t => by
      change max (φ (t,x)) 0 = (Ioi (u x)).indicator (fun t => φ (t,x)) t
      by_cases ht : t ∈ Ioi (u x)
      · have hp : φ (u x,x) < φ (t,x) := hm x (show u x < t from ht)
        rw [hz x] at hp
        rw [indicator_of_mem ht, max_eq_left hp.le]
      · have hp : φ (t,x) ≤ φ (u x,x) :=
          (hm x).monotone (le_of_not_gt (show ¬ u x < t from ht))
        rw [hz x] at hp
        rw [indicator_of_notMem ht, max_eq_right hp]
  rw [eqT]
  have C := (gaussianTail_cpoly F).comp_graph hu
  cases hcard : cap.card with
  | zero => exact C
  | succ k =>
    refine ⟨C, fun i b h => ?_⟩
    have hi : i ::ₘ (0 : Multiset ι) ≤ cap :=
      (Multiset.cons_le_cons i (show (0 : Multiset ι) ≤ b from zero_le)).trans h
    obtain ⟨v, dv, _⟩ := (R 1 cap hv le_rfl).2 i b h
    have horiz := J.horizontal 0 0 i (Nat.zero_le _) hi
    rw [J.at_zero] at horiz
    have H := moving_tail F (J.continuous_growth 0 (i ::ₘ 0) (Nat.zero_le _) hi) horiz dv
    refine ⟨fun x => gaussianTail (J.value 0 (i ::ₘ 0)) (u x,x), ?_, ?_⟩
    · simpa only [hz, mul_zero, neg_zero, zero_mul, add_zero] using H
    · apply J.tail_reg R (by omega)
      simpa using h

end Rectangular

end Cubature
