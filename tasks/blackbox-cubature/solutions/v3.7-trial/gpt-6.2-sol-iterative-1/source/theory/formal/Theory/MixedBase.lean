import Mathlib.Analysis.Calculus.FDeriv.Partial
import Mathlib.Analysis.Calculus.LineDeriv.IntegrationByParts
import Mathlib.Algebra.Order.Monoid.Multiset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open Filter MeasureTheory Set
open scoped Topology

namespace Cubature

abbrev Point (ι : Type*) := ι → ℝ

def PolyGrowth {E : Type*} [Norm E] (f : E → ℝ) : Prop :=
  ∃ C : ℝ, 0 ≤ C ∧ ∃ n : ℕ, ∀ x, ‖f x‖ ≤ C * (1 + ‖x‖) ^ n

def CPoly {E : Type*} [TopologicalSpace E] [Norm E] (f : E → ℝ) : Prop :=
  Continuous f ∧ PolyGrowth f

section Growth

variable {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F]
  {f g : E → ℝ}

theorem PolyGrowth.const (c : ℝ) : PolyGrowth (fun _ : E => c) :=
  ⟨‖c‖, norm_nonneg _, 0, fun x => by simp⟩

theorem PolyGrowth.id : PolyGrowth (id : ℝ → ℝ) :=
  ⟨1, by norm_num, 1, fun x => by simp⟩

theorem PolyGrowth.neg (hf : PolyGrowth f) : PolyGrowth (fun x => -f x) := by
  simpa only [PolyGrowth, norm_neg] using hf

theorem PolyGrowth.add (hf : PolyGrowth f) (hg : PolyGrowth g) :
    PolyGrowth (fun x => f x + g x) := by
  obtain ⟨C, hC, n, hf⟩ := hf
  obtain ⟨D, hD, m, hg⟩ := hg
  refine ⟨C + D, add_nonneg hC hD, n + m, fun x => ?_⟩
  have hx : 1 ≤ 1 + ‖x‖ := by linarith [norm_nonneg x]
  calc
    ‖f x + g x‖ ≤ ‖f x‖ + ‖g x‖ := norm_add_le _ _
    _ ≤ C * (1 + ‖x‖)^n + D * (1 + ‖x‖)^m := add_le_add (hf x) (hg x)
    _ ≤ C * (1 + ‖x‖)^(n+m) + D * (1 + ‖x‖)^(n+m) := by
      gcongr <;> omega
    _ = _ := by ring

theorem PolyGrowth.mul (hf : PolyGrowth f) (hg : PolyGrowth g) :
    PolyGrowth (fun x => f x * g x) := by
  obtain ⟨C, hC, n, hf⟩ := hf
  obtain ⟨D, hD, m, hg⟩ := hg
  refine ⟨C * D, mul_nonneg hC hD, n + m, fun x => ?_⟩
  rw [norm_mul, pow_add]
  calc
    ‖f x‖ * ‖g x‖ ≤ (C * (1 + ‖x‖)^n) * (D * (1 + ‖x‖)^m) :=
      mul_le_mul (hf x) (hg x) (norm_nonneg _) (by positivity)
    _ = _ := by ring

theorem PolyGrowth.comp {f : F → ℝ} {u : E → F} (hf : PolyGrowth f)
    (hu : ∃ C : ℝ, 0 ≤ C ∧ ∃ n : ℕ, ∀ x, ‖u x‖ ≤ C * (1 + ‖x‖) ^ n) :
    PolyGrowth (f ∘ u) := by
  obtain ⟨C, hC, n, hf⟩ := hf
  obtain ⟨D, hD, m, hu⟩ := hu
  refine ⟨C * (1 + D)^n, by positivity, m*n, fun x => ?_⟩
  have hd : 1 ≤ (1 + ‖x‖)^m := one_le_pow₀ (by linarith [norm_nonneg x])
  have h : 1 + ‖u x‖ ≤ (1 + D) * (1 + ‖x‖)^m := by
    rw [add_mul, one_mul]
    exact add_le_add hd (hu x)
  calc
    ‖f (u x)‖ ≤ C * (1 + ‖u x‖)^n := hf _
    _ ≤ C * ((1 + D) * (1 + ‖x‖)^m)^n := by gcongr
    _ = _ := by rw [mul_pow, pow_mul]; ring

theorem CPoly.comp_graph {f : ℝ × E → ℝ} {u : E → ℝ}
    (hf : CPoly f) (hu : CPoly u) : CPoly (fun x => f (u x, x)) := by
  refine ⟨hf.1.comp (hu.1.prodMk continuous_id), hf.2.comp ?_⟩
  obtain ⟨D, hD, m, hu⟩ := hu.2
  refine ⟨D+1, by positivity, m+1, fun x => ?_⟩
  have h₁ : 1 ≤ 1 + ‖x‖ := by linarith [norm_nonneg x]
  have h₂ : 1 ≤ (1 + ‖x‖)^m := one_le_pow₀ h₁
  rw [Prod.norm_def]
  refine max_le ?_ ?_
  · exact (hu x).trans (by gcongr <;> linarith)
  · rw [pow_succ, ← mul_assoc]
    have h₃ : 1 ≤ (D+1) * (1+‖x‖)^m := one_le_mul_of_one_le_of_one_le (by linarith) h₂
    nlinarith [mul_le_mul_of_nonneg_right h₃ (norm_nonneg x)]

theorem CPoly.add (hf : CPoly f) (hg : CPoly g) : CPoly (fun x => f x + g x) :=
  ⟨hf.1.add hg.1, hf.2.add hg.2⟩

theorem CPoly.neg (hf : CPoly f) : CPoly (fun x => -f x) := ⟨hf.1.neg, hf.2.neg⟩

theorem CPoly.mul (hf : CPoly f) (hg : CPoly g) : CPoly (fun x => f x * g x) :=
  ⟨hf.1.mul hg.1, hf.2.mul hg.2⟩

theorem CPoly.inv_lower (hf : CPoly f) {δ : ℝ} (hδ : 0 < δ) (h : ∀ x, δ ≤ f x) :
    CPoly (fun x => (f x)⁻¹) := by
  refine ⟨hf.1.inv₀ (fun x => ne_of_gt (hδ.trans_le (h x))), δ⁻¹,
    inv_nonneg.mpr hδ.le, 0, fun x => ?_⟩
  simpa [Real.norm_eq_abs, abs_of_pos (hδ.trans_le (h x))] using
    inv_anti₀ hδ (h x)

end Growth

section Mixed

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def axis (i : ι) : Point ι := Pi.single i 1

def PartialAlong (i : ι) (f f' : Point ι → ℝ) : Prop :=
  ∀ x, HasLineDerivAt ℝ f (f' x) x (axis i)

def MixedReg (k : ℕ) (cap : Multiset ι) (f : Point ι → ℝ) : Prop :=
  match k with
  | 0 => CPoly f
  | k+1 => CPoly f ∧ ∀ i b, i ::ₘ b ≤ cap →
      ∃ g, PartialAlong i f g ∧ MixedReg k b g

theorem MixedReg.cpoly {k : ℕ} {cap : Multiset ι} {f : Point ι → ℝ}
    (h : MixedReg k cap f) : CPoly f := by
  cases k with
  | zero => exact h
  | succ k => exact h.1

omit [Fintype ι] [DecidableEq ι] in
theorem rest_le {i : ι} {b cap : Multiset ι} (h : i ::ₘ b ≤ cap) : b ≤ cap :=
  (Multiset.le_cons_self b i).trans h

theorem MixedReg.mono {k k' : ℕ} {cap cap' : Multiset ι} {f : Point ι → ℝ}
    (h : MixedReg k cap f) (hk : k' ≤ k) (hc : cap' ≤ cap) : MixedReg k' cap' f := by
  induction k generalizing k' cap cap' f with
  | zero => simpa [Nat.eq_zero_of_le_zero hk, MixedReg] using h
  | succ k ih =>
    cases k' with
    | zero => exact h.cpoly
    | succ k' =>
      refine ⟨h.cpoly, fun i b hib => ?_⟩
      obtain ⟨g, hd, hg⟩ := h.2 i b (hib.trans hc)
      exact ⟨g, hd, ih hg (Nat.le_of_succ_le_succ hk) le_rfl⟩

theorem MixedReg.add {k : ℕ} {cap : Multiset ι} {f g : Point ι → ℝ}
    (hf : MixedReg k cap f) (hg : MixedReg k cap g) :
    MixedReg k cap (fun x => f x + g x) := by
  induction k generalizing cap f g with
  | zero => exact hf.cpoly.add hg.cpoly
  | succ k ih =>
    refine ⟨hf.cpoly.add hg.cpoly, fun i b h => ?_⟩
    obtain ⟨u, du, hu⟩ := hf.2 i b h
    obtain ⟨v, dv, hv⟩ := hg.2 i b h
    exact ⟨fun x => u x + v x, fun x => (du x).add (dv x), ih hu hv⟩

theorem MixedReg.neg {k : ℕ} {cap : Multiset ι} {f : Point ι → ℝ}
    (hf : MixedReg k cap f) : MixedReg k cap (fun x => -f x) := by
  induction k generalizing cap f with
  | zero => exact hf.cpoly.neg
  | succ k ih =>
    refine ⟨hf.cpoly.neg, fun i b h => ?_⟩
    obtain ⟨u, du, hu⟩ := hf.2 i b h
    exact ⟨fun x => -u x, fun x => (du x).neg, ih hu⟩

theorem MixedReg.mul {k : ℕ} {cap : Multiset ι} {f g : Point ι → ℝ}
    (hf : MixedReg k cap f) (hg : MixedReg k cap g) :
    MixedReg k cap (fun x => f x * g x) := by
  induction k generalizing cap f g with
  | zero => exact hf.cpoly.mul hg.cpoly
  | succ k ih =>
    refine ⟨hf.cpoly.mul hg.cpoly, fun i b h => ?_⟩
    obtain ⟨u, du, hu⟩ := hf.2 i b h
    obtain ⟨v, dv, hv⟩ := hg.2 i b h
    have lf := hf.mono (Nat.le_succ k) (rest_le h)
    have lg := hg.mono (Nat.le_succ k) (rest_le h)
    refine ⟨fun x => u x * g x + f x * v x, fun x => ?_, (ih hu lg).add (ih lf hv)⟩
    simpa only [HasLineDerivAt, zero_smul, add_zero] using (du x).fun_mul (dv x)

theorem MixedReg.inv_lower {k : ℕ} {cap : Multiset ι} {f : Point ι → ℝ}
    (hf : MixedReg k cap f) {δ : ℝ} (hδ : 0 < δ) (hl : ∀ x, δ ≤ f x) :
    MixedReg k cap (fun x => (f x)⁻¹) := by
  induction k generalizing cap f with
  | zero => exact hf.cpoly.inv_lower hδ hl
  | succ k ih =>
    refine ⟨hf.cpoly.inv_lower hδ hl, fun i b h => ?_⟩
    obtain ⟨u, du, hu⟩ := hf.2 i b h
    have hv := ih (hf.mono (Nat.le_succ k) (rest_le h)) hl
    refine ⟨fun x => -(u x) * (f x)⁻¹ * (f x)⁻¹, fun x => ?_, (hu.neg.mul hv).mul hv⟩
    have hn : f (x + (0 : ℝ) • axis i) ≠ 0 := by
      simpa using ne_of_gt (hδ.trans_le (hl x))
    have h₁ := (du x).fun_inv hn
    change HasDerivAt _ (-(u x) * (f x)⁻¹ * (f x)⁻¹) 0
    simpa only [zero_smul, add_zero, div_eq_mul_inv, pow_two, mul_inv, mul_assoc] using h₁

structure RectJet (q : ℕ) (cap : Multiset ι) (φ : ℝ × Point ι → ℝ) where
  value : ℕ → Multiset ι → (ℝ × Point ι → ℝ)
  at_zero : value 0 0 = φ
  continuous_growth : ∀ a b, a ≤ q → b ≤ cap → CPoly (value a b)
  vertical : ∀ a b, a + 1 ≤ q → b ≤ cap → ∀ t x,
    HasDerivAt (fun u => value a b (u, x)) (value (a+1) b (t, x)) t
  horizontal : ∀ a b i, a ≤ q → i ::ₘ b ≤ cap → ∀ t,
    PartialAlong i (fun x => value a b (t, x)) (fun x => value a (i ::ₘ b) (t, x))

end Mixed

end Cubature
