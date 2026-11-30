import Theory.KinkRegularity

open MeasureTheory
open scoped NNReal ContDiff

namespace Cubature

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable def coordinatePartial (i : ι) (f : Point ι → ℝ) : Point ι → ℝ :=
  fun x => lineDeriv ℝ f x (axis i)

/-- The list specifies the order in which partials are taken, head first. -/
noncomputable def mixedPartial : List ι → (Point ι → ℝ) → (Point ι → ℝ)
  | [], f => f
  | i :: is, f => mixedPartial is (coordinatePartial i f)

/-- All intermediate classical partials exist and are continuous. -/
def ClassicalChain : List ι → (Point ι → ℝ) → Prop
  | [], f => Continuous f
  | i :: is, f =>
    Continuous f ∧ PartialAlong i f (coordinatePartial i f) ∧
      ClassicalChain is (coordinatePartial i f)

def MixedClassical (orders : Multiset ι) (f : Point ι → ℝ) : Prop :=
  ∀ is : List ι, (is : Multiset ι) ≤ orders → ClassicalChain is f

/-- Weighted Sobolev membership for the pure product Gaussian weights.
The derivatives are tested against ordinary Lebesgue measure, not Gaussian measure. -/
def MixedSobolev (orders : Multiset ι) (p : ℝ≥0) (f : Point ι → ℝ) : Prop :=
  ∀ is : List ι, (is : Multiset ι) ≤ orders →
    ∃ g : Point ι → ℝ, MemLp g p (normalProduct ι) ∧
      ∀ w : Point ι → ℝ, ContDiff ℝ ∞ w → HasCompactSupport w →
        (∫ x, g x * w x) = (-1 : ℝ)^is.length *
          ∫ x, f x * mixedPartial is.reverse w x

private theorem partial_eq {i : ι} {f g : Point ι → ℝ}
    (hd : PartialAlong i f g) : coordinatePartial i f = g :=
  funext fun x => (hd x).lineDeriv

private theorem mixedPartial_append (l r : List ι) (f : Point ι → ℝ) :
    mixedPartial (l ++ r) f = mixedPartial r (mixedPartial l f) := by
  induction l generalizing f with
  | nil => rfl
  | cons i l ih => exact ih _

private theorem partial_smooth_compact {w : Point ι → ℝ} (i : ι)
    (hw : ContDiff ℝ ∞ w) (hc : HasCompactSupport w) :
    ContDiff ℝ ∞ (coordinatePartial i w) ∧ HasCompactSupport (coordinatePartial i w) := by
  have eq : coordinatePartial i w = fun x => fderiv ℝ w x (axis i) :=
    funext fun x => (hw.differentiable (by simp) x).lineDeriv_eq_fderiv
  rw [eq]
  exact ⟨(hw.contDiff_fderiv_apply (by simp)).comp (contDiff_id.prodMk contDiff_const),
    hc.fderiv_apply ℝ (axis i)⟩

private theorem mixedPartial_smooth_compact (l : List ι) {w : Point ι → ℝ}
    (hw : ContDiff ℝ ∞ w) (hc : HasCompactSupport w) :
    ContDiff ℝ ∞ (mixedPartial l w) ∧ HasCompactSupport (mixedPartial l w) := by
  induction l generalizing w with
  | nil => exact ⟨hw, hc⟩
  | cons i l ih =>
    have h := partial_smooth_compact i hw hc
    exact ih h.1 h.2

private theorem weak_one {i : ι} {f g w : Point ι → ℝ}
    (hf : Continuous f) (hg : Continuous g) (hd : PartialAlong i f g)
    (hw : ContDiff ℝ ∞ w) (hc : HasCompactSupport w) :
    (∫ x, g x * w x) = -(∫ x, f x * coordinatePartial i w x) := by
  have hw' := partial_smooth_compact i hw hc
  have prim :=
    integral_bilinear_hasLineDerivAt_right_eq_neg_left_of_integrable
      (μ := volume) (v := axis i) (B := ContinuousLinearMap.mul ℝ ℝ)
      (f := f) (f' := g) (g := w) (g' := coordinatePartial i w)
      ((hg.mul hw.continuous).integrable_of_hasCompactSupport hc.mul_left)
      ((hf.mul hw'.1.continuous).integrable_of_hasCompactSupport hw'.2.mul_left)
      ((hf.mul hw.continuous).integrable_of_hasCompactSupport hc.mul_left)
      (fun x _ => hd x)
      (fun x _ => (hw.differentiable (by simp) x).lineDifferentiableAt.hasLineDerivAt)
  exact neg_eq_iff_eq_neg.mp prim.symm

theorem mixedReg_consequences (l : List ι) {k : ℕ} {cap : Multiset ι} {f : Point ι → ℝ}
    (hr : MixedReg k cap f) (hk : l.length ≤ k) (hc : (l : Multiset ι) ≤ cap) :
    ClassicalChain l f ∧ CPoly (mixedPartial l f) ∧
      ∀ w : Point ι → ℝ, ContDiff ℝ ∞ w → HasCompactSupport w →
        (∫ x, mixedPartial l f x * w x) = (-1 : ℝ)^l.length *
          ∫ x, f x * mixedPartial l.reverse w x := by
  induction l generalizing k cap f with
  | nil => exact ⟨hr.cpoly.1, hr.cpoly, fun _ _ _ => by simp [mixedPartial]⟩
  | cons i l ih =>
    cases k with
    | zero => simp at hk
    | succ k =>
      obtain ⟨g, hg, rg⟩ := hr.2 i (l : Multiset ι) hc
      have eq := partial_eq hg
      obtain ⟨cl, cpg, wk⟩ := ih rg (Nat.le_of_succ_le_succ hk) le_rfl
      have hcl : ClassicalChain (i::l) f := by
        change Continuous f ∧ PartialAlong i f (coordinatePartial i f) ∧
          ClassicalChain l (coordinatePartial i f)
        rw [eq]
        exact ⟨hr.cpoly.1, hg, cl⟩
      refine ⟨hcl, ?_, fun w hw hs => ?_⟩
      · simpa [mixedPartial, eq] using cpg
      · have htest := mixedPartial_smooth_compact l.reverse hw hs
        have h1 := weak_one hr.cpoly.1 rg.cpoly.1 hg htest.1 htest.2
        rw [mixedPartial, eq, List.reverse_cons, mixedPartial_append]
        simp only [List.length_cons, mixedPartial, pow_succ]
        rw [wk w hw hs, h1]
        ring

theorem mixed_full {cap : Multiset ι} {f : Point ι → ℝ}
    (h : MixedReg cap.card cap f) (p : ℝ≥0) :
    MixedClassical cap f ∧ MixedSobolev cap p f := by
  constructor
  · intro l hl
    exact (mixedReg_consequences l h (Multiset.card_le_card hl) hl).1
  · intro l hl
    obtain ⟨_, hp, hw⟩ := mixedReg_consequences l h (Multiset.card_le_card hl) hl
    exact ⟨mixedPartial l f, cpoly_memLp_normal hp p, hw⟩

end Cubature
