import Mathlib.Analysis.Convex.Basic
import Mathlib.Analysis.Normed.Group.Constructions
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Topology.MetricSpace.Thickening
import Mathlib.Topology.Connected.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

open Filter MeasureTheory Set
open scoped ENNReal Topology

namespace Cubature.Grid

abbrev Coord (ι : Type*) := ι → ℝ

def halfCube (ι : Type*) : Set (Coord ι) := univ.pi fun _ => Ico 0 1

def closedCube (ι : Type*) : Set (Coord ι) := Icc 0 1

noncomputable def uniformLine : Measure ℝ := volume.restrict (Ico 0 1)

noncomputable def uniformCube (ι : Type*) [Fintype ι] : Measure (Coord ι) :=
  volume.restrict (halfCube ι)

noncomputable def lower {m : ℕ} (j : Fin m) : ℝ := (j.val : ℝ) / (m : ℝ)
noncomputable def upper {m : ℕ} (j : Fin m) : ℝ := ((j.val : ℝ)+1) / (m : ℝ)

noncomputable def cell {ι : Type*} {m : ℕ} (j : ι → Fin m) : Set (Coord ι) :=
  univ.pi fun i => Ico (lower (j i)) (upper (j i))

noncomputable def lowCorner {ι : Type*} {m : ℕ} (j : ι → Fin m) : Coord ι :=
  fun i => lower (j i)

noncomputable def highCorner {ι : Type*} {m : ℕ} (j : ι → Fin m) : Coord ι :=
  fun i => upper (j i)

section Geometry

variable {ι : Type*} [Fintype ι] {m : ℕ}

theorem halfCube_measurable : MeasurableSet (halfCube ι) :=
  MeasurableSet.univ_pi fun _ => measurableSet_Ico

theorem cell_measurable (j : ι → Fin m) : MeasurableSet (cell j) :=
  MeasurableSet.univ_pi fun _ => measurableSet_Ico

theorem mem_halfCube {x : Coord ι} : x ∈ halfCube ι ↔ ∀ i, 0 ≤ x i ∧ x i < 1 := by
  simp [halfCube, Set.mem_pi, mem_Ico]

theorem mem_cell {j : ι → Fin m} {x : Coord ι} :
    x ∈ cell j ↔ ∀ i, lower (j i) ≤ x i ∧ x i < upper (j i) := by
  simp [cell, Set.mem_pi, mem_Ico]

theorem lower_nonneg (j : Fin m) : 0 ≤ lower j := by
  unfold lower
  positivity

theorem upper_le_one (j : Fin m) : upper j ≤ 1 := by
  have hm : (0 : ℝ) < m := by exact_mod_cast (Nat.zero_lt_of_lt j.isLt)
  rw [upper, div_le_one hm]
  exact_mod_cast Nat.succ_le_of_lt j.isLt

theorem upper_sub_lower (j : Fin m) : upper j - lower j = 1 / (m : ℝ) := by
  rw [upper, lower, ← sub_div]
  congr 1
  ring

theorem lower_lt_upper (j : Fin m) : lower j < upper j := by
  have h : (0 : ℝ) < m := by exact_mod_cast (Nat.zero_lt_of_lt j.isLt)
  exact sub_pos.mp ((upper_sub_lower j).symm ▸ div_pos zero_lt_one h)

theorem low_in_cell (j : ι → Fin m) : lowCorner j ∈ cell j :=
  mem_cell.mpr fun i => ⟨le_rfl, lower_lt_upper (j i)⟩

theorem cell_subset_cube (j : ι → Fin m) : cell j ⊆ halfCube ι :=
  fun _ hx => mem_halfCube.mpr fun i =>
    ⟨(lower_nonneg (j i)).trans ((mem_cell.mp hx i).1),
      ((mem_cell.mp hx i).2).trans_le (upper_le_one (j i))⟩

theorem half_subset_closed : halfCube ι ⊆ closedCube ι :=
  fun _ hx => ⟨fun i => (mem_halfCube.mp hx i).1, fun i => (mem_halfCube.mp hx i).2.le⟩

theorem hi_in_closed (j : ι → Fin m) : highCorner j ∈ closedCube ι :=
  ⟨fun i => (lower_nonneg (j i)).trans (lower_lt_upper (j i)).le, fun i => upper_le_one (j i)⟩

theorem line_grid_unique {i j : Fin m} {x : ℝ}
    (h : x ∈ Ico (lower i) (upper i)) (h' : x ∈ Ico (lower j) (upper j)) : i = j := by
  have hm : (0 : ℝ) < m := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
  rcases lt_trichotomy i j with hij | hij | hij
  · have hk : upper i ≤ lower j := by
      apply div_le_div_of_nonneg_right _ hm.le
      exact_mod_cast Nat.succ_le_of_lt hij
    exact False.elim ((h.2.trans_le hk).not_ge h'.1)
  · exact hij
  · have hk : upper j ≤ lower i := by
      apply div_le_div_of_nonneg_right _ hm.le
      exact_mod_cast Nat.succ_le_of_lt hij
    exact False.elim ((h'.2.trans_le hk).not_ge h.1)

theorem cells_disjoint : Pairwise (fun j k : ι → Fin m => Disjoint (cell j) (cell k)) := by
  intro j k hjk
  refine disjoint_left.mpr fun x hj hk => hjk (funext fun i => ?_)
  exact line_grid_unique (mem_cell.mp hj i) (mem_cell.mp hk i)

theorem line_grid_exists (hm : 0 < m) {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    ∃ j : Fin m, x ∈ Ico (lower j) (upper j) := by
  have hmr : (0 : ℝ) < m := by exact_mod_cast hm
  have hx' : (0 : ℝ) ≤ ↑m * x := mul_nonneg hmr.le hx.1
  have hx'' : (m : ℝ) * x < (m : ℝ) := by nlinarith [hx.2]
  let j : Fin m := ⟨⌊(m : ℝ) * x⌋₊, (Nat.floor_lt hx').mpr hx''⟩
  refine ⟨j, ?_, ?_⟩
  · change lower j ≤ x
    rw [lower, div_le_iff₀ hmr, mul_comm]
    exact Nat.floor_le hx'
  · change x < upper j
    rw [upper, lt_div_iff₀ hmr, mul_comm]
    exact Nat.lt_floor_add_one _

theorem cells_cover (hm : 0 < m) : (⋃ j : ι → Fin m, cell j) = halfCube ι := by
  ext x
  constructor
  · intro hx
    rcases mem_iUnion.mp hx with ⟨j,hj⟩
    exact cell_subset_cube j hj
  · intro hx
    choose j hj using fun i => line_grid_exists hm (mem_halfCube.mp hx i)
    exact mem_iUnion.mpr ⟨j, mem_cell.mpr hj⟩

theorem cube_eq_pi : uniformCube ι = Measure.pi (fun _ : ι => uniformLine) := by
  rw [uniformCube, halfCube, volume_pi, Measure.restrict_pi_pi]
  rfl

theorem uniformLine_prob : IsProbabilityMeasure uniformLine := by
  constructor
  simp [uniformLine, Real.volume_Ico]

theorem uniformCube_prob : IsProbabilityMeasure (uniformCube ι) := by
  constructor
  simp [uniformCube, halfCube, volume_pi_pi, Real.volume_Ico]

theorem uniform_ae_cube : ∀ᵐ x ∂uniformCube ι, x ∈ halfCube ι :=
  ae_restrict_mem halfCube_measurable

theorem line_cell_mass (j : Fin m) :
    uniformLine.real (Ico (lower j) (upper j)) = 1 / (m : ℝ) := by
  have sub : Ico (lower j) (upper j) ⊆ Ico (0 : ℝ) 1 := fun _ hx =>
    ⟨(lower_nonneg j).trans hx.1, hx.2.trans_le (upper_le_one j)⟩
  unfold Measure.real uniformLine
  rw [Measure.restrict_apply measurableSet_Ico, inter_eq_self_of_subset_left sub,
    Real.volume_Ico, upper_sub_lower, ENNReal.toReal_ofReal (by positivity)]

theorem grid_crosses_frontier (j : ι → Fin m) (A : Set (Coord ι))
    (hmix : ¬ ((cell j ⊆ A) ∨ Disjoint (cell j) A)) :
    ∃ z ∈ cell j, z ∈ frontier A := by
  by_contra! h
  have hcon : Convex ℝ (cell j) :=
    convex_pi (fun i _ => convex_Ico _ _)
  have hh : cell j ⊆ interior A ∪ interior Aᶜ := by
    intro x hx
    by_cases hA : x ∈ A
    · refine Or.inl ?_
      by_contra hn
      exact h x hx ⟨subset_closure hA, hn⟩
    · refine Or.inr ?_
      by_contra hn
      have hh₁ : x ∈ frontier Aᶜ := ⟨subset_closure hA, hn⟩
      exact h x hx (frontier_compl A ▸ hh₁)
  have hd : Disjoint (interior A) (interior Aᶜ) :=
    disjoint_left.mpr fun _ hx hy => (interior_subset hy) (interior_subset hx)
  have hh' := IsPreconnected.subset_or_subset isOpen_interior isOpen_interior hd hh hcon.isPreconnected
  exact hmix (hh'.imp (fun ha => ha.trans interior_subset)
    (fun ha => disjoint_left.mpr fun _ hx hy =>
      (show _ ∉ A from interior_subset (ha hx)) hy))

theorem cell_diameter (j : ι → Fin m) {x y : Coord ι} (hx : x ∈ cell j) (hy : y ∈ cell j) :
    dist x y ≤ 1 / (m : ℝ) := by
  apply (dist_pi_le_iff (by positivity)).mpr
  intro i
  rw [Real.dist_eq, ← upper_sub_lower (j i), abs_le]
  obtain ⟨a,b⟩ := mem_cell.mp hx i
  obtain ⟨c,d⟩ := mem_cell.mp hy i
  constructor <;> linarith

theorem mixed_cell_in_tube (j : ι → Fin m) (A : Set (Coord ι))
    (hmix : ¬ ((cell j ⊆ A) ∨ Disjoint (cell j) A)) :
    cell j ⊆ Metric.cthickening (1 / (m : ℝ)) (frontier A) := by
  obtain ⟨z,hz,hA⟩ := grid_crosses_frontier j A hmix
  exact fun x hx => Metric.mem_cthickening_of_dist_le _ _ _ _ hA (cell_diameter j hx hz)

end Geometry

end Cubature.Grid
