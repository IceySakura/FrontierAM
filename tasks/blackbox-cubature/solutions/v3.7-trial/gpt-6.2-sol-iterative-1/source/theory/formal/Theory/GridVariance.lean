import Theory.GridVariation

open Filter MeasureTheory Set
open scoped ENNReal BigOperators

namespace Cubature.Grid

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable def cellStep (m : ℕ) (coeff : (ι → Fin m) → ℝ) (x : Coord ι) : ℝ :=
  ∑ j : ι → Fin m, (cell j).indicator (fun _ => coeff j) x

noncomputable def sampleMean {S : Type*} {N : ℕ}
    (nodes : S → Fin N → Coord ι) (f : Coord ι → ℝ) (s : S) : ℝ :=
  (∑ j : Fin N, f (nodes s j)) / (N : ℝ)

noncomputable def sampleError {S : Type*} {N : ℕ}
    (nodes : S → Fin N → Coord ι) (f : Coord ι → ℝ) (s : S) : ℝ :=
  sampleMean nodes f s - ∫ x, f x ∂uniformCube ι

noncomputable def meanSquareError {S : Type*} [MeasurableSpace S] {N : ℕ}
    (μ : Measure S) (nodes : S → Fin N → Coord ι) (f : Coord ι → ℝ) : ℝ :=
  ∫ s, (sampleError nodes f s)^2 ∂μ

/-- The equal-weight rule integrates every step function on this grid exactly, almost surely. -/
def BalancesGrid {S : Type*} [MeasurableSpace S] {N : ℕ}
    (μ : Measure S) (nodes : S → Fin N → Coord ι) (m : ℕ) : Prop :=
  ∀ c : (ι → Fin m) → ℝ, ∀ᵐ s ∂μ, sampleError nodes (cellStep m c) s = 0

/-- The plain Monte Carlo scale of the squared-error bound, with gain factor `Γ`. -/
def L2Stable {S : Type*} [MeasurableSpace S] {N : ℕ}
    (μ : Measure S) (nodes : S → Fin N → Coord ι) (Γ : ℝ) : Prop :=
  ∀ f : Coord ι → ℝ, MemLp f 2 (uniformCube ι) →
    MemLp (sampleError nodes f) 2 μ ∧
      meanSquareError μ nodes f ≤ (Γ/(N : ℝ)) * ∫ x, (f x)^2 ∂uniformCube ι

theorem cellStep_value {m : ℕ} (c : (ι → Fin m) → ℝ) (j : ι → Fin m)
    {x : Coord ι} (hx : x ∈ cell j) : cellStep m c x = c j := by
  classical
  unfold cellStep
  rw [Finset.sum_eq_single j]
  · rw [indicator_of_mem hx]
  · intro i _ hij
    exact indicator_of_notMem (fun hy => (disjoint_left.mp (cells_disjoint hij)) hy hx) _
  · simp

theorem cellStep_memLp {m : ℕ} (c : (ι → Fin m) → ℝ) :
    MemLp (cellStep m c) 2 (uniformCube ι) := by
  letI := uniformCube_prob (ι := ι)
  unfold cellStep
  exact memLp_finsetSum _ (fun j _ => (memLp_const (c j)).indicator
    (cell_measurable j).nullMeasurableSet)

noncomputable def coordBudget (m : ℕ) (h : Coord ι → ℝ) (x : Coord ι) : ℝ :=
  ∑ i : ι, lineBudget m h i (x i)

theorem coordBudget_nonneg {m : ℕ} {h : Coord ι → ℝ}
    (H : MonotoneOn h (closedCube ι)) (x : Coord ι) : 0 ≤ coordBudget m h x :=
  Finset.sum_nonneg fun i _ => lineBudget_nonneg H i (x i)

theorem coordBudget_integrable {m : ℕ} (h : Coord ι → ℝ) :
    Integrable (coordBudget m h) (uniformCube ι) := by
  unfold coordBudget
  exact integrable_finsetSum _ (fun i _ => budget_lift_integrable h i)

theorem integral_coordBudget {m : ℕ} (hm : 0 < m) (h : Coord ι → ℝ) :
    (∫ x, coordBudget m h x ∂uniformCube ι) = edgeVariation h / (m : ℝ) := by
  unfold coordBudget edgeVariation
  rw [integral_finsetSum _ (fun i _ => budget_lift_integrable h i), Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => integral_budget_lift hm h i

theorem cell_inc_le {m : ℕ} {h : Coord ι → ℝ} (H : UpperFaceDominates h)
    (j : ι → Fin m) {x : Coord ι} (hx : x ∈ cell j) :
    h (highCorner j) - h (lowCorner j) ≤ coordBudget m h x := by
  have hh := upper_face_bound H (half_subset_closed (cell_subset_cube j (low_in_cell j)))
    (hi_in_closed j) (fun i => (lower_lt_upper (j i)).le)
  refine hh.trans_eq ?_
  unfold coordBudget
  exact Finset.sum_congr rfl fun i _ => (lineBudget_on i (j i) (mem_cell.mp hx i)).symm

private theorem bounded_indicator {A : Set (Coord ι)} {g : Coord ι → ℝ} {M : ℝ}
    (hA : MeasurableSet A) (hg : AEStronglyMeasurable g (uniformCube ι))
    (hM : 0 ≤ M) (hbound : ∀ x ∈ closedCube ι, |g x| ≤ M) :
    MemLp (A.indicator g) 2 (uniformCube ι) := by
  letI := uniformCube_prob (ι := ι)
  refine (memLp_const M).mono (hg.indicator hA) ?_
  filter_upwards [uniform_ae_cube (ι := ι)] with x hx
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hM]
  by_cases h : x ∈ A
  · simpa [indicator_of_mem h] using hbound x (half_subset_closed hx)
  · simpa [indicator_of_notMem h] using hM

private theorem cell_square_le {m : ℕ} {A : Set (Coord ι)} {p q : Coord ι → ℝ}
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q)
    {M : ℝ} (hM : 0 ≤ M) (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (j : ι → Fin m) {x : Coord ι} (hx : x ∈ cell j) :
    ((A.indicator (fun x => p x-q x) x)
      - A.indicator (fun x => p x-q x) (lowCorner j))^2 ≤
      (Metric.cthickening (1/(m : ℝ)) (frontier A)).indicator (fun _ => 4*M^2) x +
      2*M*(coordBudget m p x+coordBudget m q x) := by
  let T := Metric.cthickening (1/(m : ℝ)) (frontier A)
  let f := A.indicator (fun x => p x-q x)
  have hc : x ∈ closedCube ι := half_subset_closed (cell_subset_cube j hx)
  have hl : lowCorner j ∈ closedCube ι := half_subset_closed (cell_subset_cube j (low_in_cell j))
  have hh : highCorner j ∈ closedCube ι := hi_in_closed j
  have hfx (y : Coord ι) (hy : y ∈ closedCube ι) : |f y| ≤ M := by
    by_cases hm : y ∈ A
    · simpa [f, indicator_of_mem hm] using hbound y hy
    · simpa [f, indicator_of_notMem hm] using hM
  have hab : |f x-f (lowCorner j)| ≤ 2*M := by
    calc
      _ ≤ |f x|+|f (lowCorner j)| := by
        simpa [abs_neg] using abs_sub_le (f x) 0 (f (lowCorner j))
      _ ≤ _ := by linarith [hfx x hc,hfx (lowCorner j) hl]
  have hD : 0 ≤ coordBudget m p x+coordBudget m q x :=
    add_nonneg (coordBudget_nonneg hp x) (coordBudget_nonneg hq x)
  change (f x-f (lowCorner j))^2 ≤ T.indicator (fun _ => 4*M^2) x +
    2*M*(coordBudget m p x+coordBudget m q x)
  rw [← sq_abs]
  by_cases hT : x ∈ T
  · rw [indicator_of_mem hT]
    have H := mul_le_mul hab hab (abs_nonneg _) (by positivity)
    nlinarith [mul_nonneg hM hD]
  · rw [indicator_of_notMem hT, zero_add]
    have hconst : (cell j ⊆ A) ∨ Disjoint (cell j) A :=
      not_not.mp (fun h => hT (mixed_cell_in_tube j A h hx))
    have hR : |f x-f (lowCorner j)| ≤ coordBudget m p x+coordBudget m q x := by
      rcases hconst with hy | hdis
      · have hlo : lowCorner j ≤ x := fun i => (mem_cell.mp hx i).1
        have hhi : x ≤ highCorner j := fun i => (mem_cell.mp hx i).2.le
        have hpo := hp hl hc hlo
        have hqo := hq hl hc hlo
        have hpi := hp hc hh hhi
        have hqi := hq hc hh hhi
        have hpB := cell_inc_le hp' j hx
        have hqB := cell_inc_le hq' j hx
        dsimp only [f]
        rw [indicator_of_mem (hy hx), indicator_of_mem (hy (low_in_cell j)), abs_le]
        constructor <;> linarith
      · have hx₀ : x ∉ A := (disjoint_left.mp hdis hx)
        have hl₀ : lowCorner j ∉ A := (disjoint_left.mp hdis (low_in_cell j))
        simpa [f, indicator_of_notMem hx₀, indicator_of_notMem hl₀] using hD
    rw [pow_two]
    exact (mul_le_mul hab hR (abs_nonneg _) (by positivity))

theorem grid_projection_bound {m : ℕ} (hm : 0 < m)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) {M K : ℝ} (hM : 0 ≤ M)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (ht : (uniformCube ι).real (Metric.cthickening (1/(m : ℝ)) (frontier A)) ≤ K/(m : ℝ)) :
    let f := A.indicator (fun x => p x-q x)
    let st := cellStep m (fun j => f (lowCorner j))
    (∫ x, (f x-st x)^2 ∂uniformCube ι) ≤
      (4*M^2*K+2*M*(edgeVariation p+edgeVariation q))/(m : ℝ) := by
  letI := uniformCube_prob (ι := ι)
  let f := A.indicator (fun x => p x-q x)
  let st := cellStep m (fun j => f (lowCorner j))
  let T := Metric.cthickening (1/(m : ℝ)) (frontier A)
  change (∫ x, (f x-st x)^2 ∂uniformCube ι) ≤ _
  have hf := bounded_indicator hA hg hM hbound
  have hs := cellStep_memLp (m := m) (fun j => f (lowCorner j))
  have hi : Integrable (fun x => (f x-st x)^2) (uniformCube ι) := (hf.sub hs).integrable_sq
  have htMeas : MeasurableSet T := Metric.isClosed_cthickening.measurableSet
  have hTint : Integrable (T.indicator (fun _ => 4*M^2)) (uniformCube ι) :=
    (integrable_const _).indicator htMeas
  have hCp := coordBudget_integrable (m := m) p
  have hCq := coordBudget_integrable (m := m) q
  have hCint : Integrable (fun x => coordBudget m p x+coordBudget m q x)
      (uniformCube ι) := hCp.add hCq
  have hKint : Integrable (fun x => 2*M*(coordBudget m p x+coordBudget m q x))
      (uniformCube ι) := hCint.const_mul _
  have hle : ∀ᵐ x ∂uniformCube ι, (f x-st x)^2 ≤
      T.indicator (fun _ => 4*M^2) x + 2*M*(coordBudget m p x+coordBudget m q x) := by
    filter_upwards [uniform_ae_cube (ι := ι)] with x hx
    have hxu : x ∈ ⋃ j : ι → Fin m, cell j := by
      rw [cells_cover (ι := ι) hm]
      exact hx
    obtain ⟨j,hj⟩ := mem_iUnion.mp hxu
    have he : st x = f (lowCorner j) := cellStep_value _ j hj
    rw [he]
    exact cell_square_le hp hq hp' hq' hM hbound j hj
  calc
    _ ≤ ∫ x, T.indicator (fun _ => 4*M^2) x +
        2*M*(coordBudget m p x+coordBudget m q x) ∂uniformCube ι :=
      integral_mono_ae hi (hTint.add hKint) hle
    _ = 4*M^2*(uniformCube ι).real T +
        2*M*((edgeVariation p+edgeVariation q)/(m : ℝ)) := by
      rw [integral_add hTint hKint, integral_const_mul (2*M),
        integral_add hCp hCq,
        integral_coordBudget hm p, integral_coordBudget hm q, ← add_div,
        integral_indicator_const _ htMeas]
      simp [smul_eq_mul, mul_comm]
    _ ≤ _ := by
      have hmul := mul_le_mul_of_nonneg_left ht (show 0 ≤ 4*M^2 by positivity)
      calc
        _ ≤ 4*M^2*(K/(m : ℝ)) + 2*M*((edgeVariation p+edgeVariation q)/(m : ℝ)) :=
          add_le_add_left hmul _
        _ = _ := by ring

theorem stable_balanced_grid_bound {S : Type*} [MeasurableSpace S] (μ : Measure S)
    {N m : ℕ} (nodes : S → Fin N → Coord ι) (hm : 0 < m) {Γ M K : ℝ}
    (hΓ : 0 ≤ Γ) (hbal : BalancesGrid μ nodes m) (hstab : L2Stable μ nodes Γ)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) (hM : 0 ≤ M)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (ht : (uniformCube ι).real (Metric.cthickening (1/(m : ℝ)) (frontier A)) ≤ K/(m : ℝ)) :
    MemLp (sampleError nodes (A.indicator (fun x => p x-q x))) 2 μ ∧
      meanSquareError μ nodes (A.indicator (fun x => p x-q x)) ≤
        (Γ/(N : ℝ))*((4*M^2*K+2*M*(edgeVariation p+edgeVariation q))/(m : ℝ)) := by
  letI := uniformCube_prob (ι := ι)
  let f := A.indicator (fun x => p x-q x)
  let coeff : (ι → Fin m) → ℝ := fun j => f (lowCorner j)
  let st := cellStep m coeff
  let res := fun x => f x-st x
  have hf : MemLp f 2 (uniformCube ι) := bounded_indicator hA hg hM hbound
  have hs : MemLp st 2 (uniformCube ι) := cellStep_memLp coeff
  have hr : MemLp res 2 (uniformCube ι) := hf.sub hs
  have he : sampleError nodes res =ᵐ[μ] sampleError nodes f := by
    filter_upwards [hbal coeff] with x hx
    have hh : sampleError nodes res x = sampleError nodes f x - sampleError nodes st x := by
      unfold sampleError sampleMean res
      rw [Finset.sum_sub_distrib, sub_div, integral_sub (hf.integrable (by norm_num))
        (hs.integrable (by norm_num))]
      ring
    rw [hh, show sampleError nodes st x = 0 from hx, sub_zero]
  refine ⟨?_, ?_⟩
  · exact (memLp_congr_ae he).mp (hstab res hr).1
  · calc
      _ = meanSquareError μ nodes res := integral_congr_ae (he.symm.mono fun _ h => by rw [h])
      _ ≤ (Γ/(N : ℝ))*∫ x, (res x)^2 ∂uniformCube ι := (hstab res hr).2
      _ ≤ _ := mul_le_mul_of_nonneg_left (grid_projection_bound hm hA hg hp hq hp' hq' hM
        hbound ht) (by positivity)

end Cubature.Grid
