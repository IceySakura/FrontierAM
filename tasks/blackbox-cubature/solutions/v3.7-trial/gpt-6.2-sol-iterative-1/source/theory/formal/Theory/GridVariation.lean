import Theory.GridGeometry
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Function.L2Space

open MeasureTheory Set
open scoped BigOperators

namespace Cubature.Grid

section UpperFaces

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def face (i : ι) (a : ℝ) : Coord ι := Function.update 1 i a

def UpperFaceDominates (h : Coord ι → ℝ) : Prop :=
  ∀ i x, x ∈ closedCube ι → ∀ a b : ℝ,
    0 ≤ a → a ≤ b → b ≤ 1 →
    h (Function.update x i b) - h (Function.update x i a) ≤ h (face i b) - h (face i a)

noncomputable def edgeVariation (h : Coord ι → ℝ) : ℝ :=
  ∑ i : ι, (h 1 - h (face i 0))

theorem face_in_closed {i : ι} {a : ℝ} (ha : 0 ≤ a) (hb : a ≤ 1) :
    face i a ∈ closedCube ι := by
  refine ⟨fun j => ?_, fun j => ?_⟩
  · by_cases he : j = i
    · subst j; simpa [face] using ha
    · simp [face, Function.update_of_ne he]
  · by_cases he : j = i
    · subst j; simpa [face] using hb
    · simp [face, Function.update_of_ne he]

theorem face_mono {i : ι} {a b : ℝ} (h : a ≤ b) :
    face i a ≤ face i b := by
  intro j
  by_cases he : j=i
  · subst j; simpa [face] using h
  · simp [face, Function.update_of_ne he]

theorem face_one (i : ι) : face i 1 = 1 := by
  funext j
  by_cases h : j = i
  · subst j; simp [face]
  · simp [face, Function.update_of_ne h]

theorem upper_face_bound {h : Coord ι → ℝ} {x y : Coord ι}
    (hh : UpperFaceDominates h) (hx : x ∈ closedCube ι) (hy : y ∈ closedCube ι)
    (hxy : x ≤ y) :
    h y - h x ≤ ∑ i : ι, (h (face i (y i)) - h (face i (x i))) := by
  let blend : Finset ι → Coord ι := fun s i => if i ∈ s then y i else x i
  have hb (s : Finset ι) : blend s ∈ closedCube ι := by
    refine ⟨fun i => ?_, fun i => ?_⟩
    · by_cases hi : i ∈ s
      · simpa [blend, hi] using hy.1 i
      · simpa [blend, hi] using hx.1 i
    · by_cases hi : i ∈ s
      · simpa [blend, hi] using hy.2 i
      · simpa [blend, hi] using hx.2 i
  have main (S : Finset ι) : h (blend S) - h x ≤
      ∑ i ∈ S, (h (face i (y i)) - h (face i (x i))) := by
    induction S using Finset.induction_on with
    | empty =>
      have he : blend ∅ = x := by funext i; simp [blend]
      simp [he]
    | insert i S hi ih =>
      have h0 : Function.update (blend S) i (x i) = blend S := by
        funext j
        by_cases hij : j=i
        · subst j; simp [blend, hi]
        · simp [Function.update_of_ne hij]
      have h1 : Function.update (blend S) i (y i) = blend (insert i S) := by
        funext j
        by_cases hij : j=i
        · subst j; simp [blend]
        · simp [blend, Function.update_of_ne hij, hij, Finset.mem_insert]
      have ds := hh i (blend S) (hb S) (x i) (y i) (hx.1 i) (hxy i) (hy.2 i)
      rw [h0,h1] at ds
      rw [Finset.sum_insert hi]
      linarith
  have he : blend Finset.univ = y := by funext i; simp [blend]
  simpa only [he] using main Finset.univ

end UpperFaces

section Steps

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

noncomputable def lineBudget (m : ℕ) (h : Coord ι → ℝ) (i : ι) (x : ℝ) : ℝ :=
  ∑ j : Fin m, (Ico (lower j) (upper j)).indicator
    (fun _ => h (face i (upper j)) - h (face i (lower j))) x

theorem lineBudget_on {h : Coord ι → ℝ} (i : ι) (j : Fin m) {u : ℝ}
    (hx : u ∈ Ico (lower j) (upper j)) :
    lineBudget m h i u = h (face i (upper j)) - h (face i (lower j)) := by
  unfold lineBudget
  rw [Finset.sum_eq_single j]
  · rw [indicator_of_mem hx]
  · intro k _ hk
    exact indicator_of_notMem (fun hy => hk (line_grid_unique hy hx)) _
  · simp

theorem lineBudget_nonneg {h : Coord ι → ℝ} (hh : MonotoneOn h (closedCube ι))
    (i : ι) (x : ℝ) : 0 ≤ lineBudget m h i x := by
  unfold lineBudget
  apply Finset.sum_nonneg
  intro j _
  have hj := (lower_lt_upper j).le
  have hin := face_in_closed (i := i) (lower_nonneg j) (hj.trans (upper_le_one j))
  have hou := face_in_closed (i := i) ((lower_nonneg j).trans hj) (upper_le_one j)
  exact indicator_nonneg (fun _ _ => sub_nonneg.mpr (hh hin hou (face_mono hj))) x

theorem lineBudget_integrable (h : Coord ι → ℝ) (i : ι) :
    Integrable (lineBudget m h i) uniformLine := by
  letI := uniformLine_prob
  unfold lineBudget
  exact integrable_finsetSum _ (fun j _ => (integrable_const _).indicator measurableSet_Ico)

theorem integral_lineBudget (hm : 0 < m) (h : Coord ι → ℝ) (i : ι) :
    (∫ x, lineBudget m h i x ∂uniformLine) = (h 1 - h (face i 0))/(m : ℝ) := by
  letI := uniformLine_prob
  unfold lineBudget
  rw [integral_finsetSum _ (fun _ _ => (integrable_const _).indicator measurableSet_Ico)]
  simp only [integral_indicator measurableSet_Ico, setIntegral_const, smul_eq_mul, line_cell_mass]
  rw [← Finset.mul_sum]
  have htel : (∑ j : Fin m, (h (face i (upper j)) - h (face i (lower j)))) =
      h 1 - h (face i 0) := by
    let P : ℕ → ℝ := fun j => h (face i ((j : ℝ)/(m : ℝ)))
    have H (j : Fin m) :
        h (face i (upper j)) - h (face i (lower j)) = P (j.val+1) - P j.val := by
      simp [upper, lower, P, Nat.cast_add]
    rw [Finset.sum_congr rfl (fun j _ => H j), Finset.sum_fin_eq_sum_range]
    have he :
        (∑ j ∈ Finset.range m, if h : j < m then P ((⟨j, h⟩ : Fin m).val+1) -
          P ((⟨j, h⟩ : Fin m).val) else 0) = ∑ j ∈ Finset.range m, (P (j+1)-P j) := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [dif_pos (Finset.mem_range.mp hj)]
    rw [he,Finset.sum_range_sub]
    have hmR : (m : ℝ) ≠ 0 := by positivity
    simp [P, hmR, face_one]
  rw [htel]
  ring

theorem budget_lift_integrable (h : Coord ι → ℝ) (i : ι) :
    Integrable (fun x : Coord ι => lineBudget m h i (x i)) (uniformCube ι) := by
  letI := uniformLine_prob
  rw [cube_eq_pi]
  have hw := measurePreserving_eval (fun _ : ι => uniformLine) i
  have hi : Integrable (lineBudget m h i) (Measure.map (Function.eval i)
      (Measure.pi (fun _ : ι => uniformLine))) := by
    rw [hw.map_eq]
    exact lineBudget_integrable h i
  simpa only [Function.comp_def, Function.eval] using hi.comp_measurable hw.measurable

theorem integral_budget_lift (hm : 0 < m) (h : Coord ι → ℝ) (i : ι) :
    (∫ x : Coord ι, lineBudget m h i (x i) ∂uniformCube ι) =
      (h 1 - h (face i 0))/(m : ℝ) := by
  letI := uniformLine_prob
  rw [cube_eq_pi]
  have hw := measurePreserving_eval (fun _ : ι => uniformLine) i
  have hi : AEStronglyMeasurable (lineBudget m h i) (Measure.map (Function.eval i)
      (Measure.pi (fun _ : ι => uniformLine))) := by
    rw [hw.map_eq]
    exact (lineBudget_integrable h i).aestronglyMeasurable
  calc
    _ = ∫ u, lineBudget m h i u ∂Measure.map (Function.eval i)
        (Measure.pi (fun _ : ι => uniformLine)) := (integral_map hw.measurable.aemeasurable hi).symm
    _ = ∫ u, lineBudget m h i u ∂uniformLine := by rw [hw.map_eq]
    _ = _ := integral_lineBudget hm h i

end Steps

end Cubature.Grid
