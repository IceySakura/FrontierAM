import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Power
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace Cubature

/-- Number of coincident ordered pairs per point in a binary zero-defect
net after fixing `depth` prefix digits in total. The count includes the
diagonal pairs. -/
noncomputable def prefixPairs (m depth : ℕ) : ℝ :=
  2 ^ (m - depth)

/-- Haar gain in one group, for a nonconstant Haar tensor with `active`
nonconstant coordinates and sum `depth` of their levels. -/
noncomputable def localGain (m active depth : ℕ) : ℝ :=
  match active with
  | 1 => 2 * prefixPairs m (depth + 1) - prefixPairs m depth
  | 2 => 4 * prefixPairs m (depth + 2) - 4 * prefixPairs m (depth + 1) +
      prefixPairs m depth
  | 3 => 8 * prefixPairs m (depth + 3) - 12 * prefixPairs m (depth + 2) +
      6 * prefixPairs m (depth + 1) - prefixPairs m depth
  | _ => 0

private theorem prefixPairs_succ {m l : ℕ} (hl : l < m) :
    prefixPairs m l = 2 * prefixPairs m (l + 1) := by
  unfold prefixPairs
  rw [show m - l = m - (l + 1) + 1 by omega, pow_succ]
  ring

private theorem prefixPairs_one {m l : ℕ} (hl : m ≤ l) :
    prefixPairs m l = 1 := by
  simp [prefixPairs, Nat.sub_eq_zero_of_le hl]

theorem localGain_values (m s l : ℕ) (h : 1 ≤ s ∧ s ≤ 3) :
    localGain m s l ∈ ({0, 1, 2, 4} : Finset ℝ) := by
  classical
  rcases h with ⟨h1, h3⟩
  have hcases : m ≤ l ∨ m = l + 1 ∨ m = l + 2 ∨ l + 3 ≤ m := by omega
  rcases hcases with hm | hm | hm | hm
  · have h0 := prefixPairs_one hm
    have ha := prefixPairs_one (m := m) (l := l + 1) (by omega)
    have hb := prefixPairs_one (m := m) (l := l + 2) (by omega)
    have hc := prefixPairs_one (m := m) (l := l + 3) (by omega)
    interval_cases s <;> norm_num [localGain, h0, ha, hb, hc]
  · have h0 := prefixPairs_succ (m := m) (l := l) (by omega)
    have ha := prefixPairs_one (m := m) (l := l + 1) (by omega)
    have hb := prefixPairs_one (m := m) (l := l + 2) (by omega)
    have hc := prefixPairs_one (m := m) (l := l + 3) (by omega)
    interval_cases s <;> norm_num [localGain, h0, ha, hb, hc]
  · have h0 := prefixPairs_succ (m := m) (l := l) (by omega)
    have ha := prefixPairs_succ (m := m) (l := l + 1) (by omega)
    have hb := prefixPairs_one (m := m) (l := l + 2) (by omega)
    have hc := prefixPairs_one (m := m) (l := l + 3) (by omega)
    simp only [Nat.add_assoc] at ha
    interval_cases s <;> norm_num [localGain, h0, ha, hb, hc]
  · have h0 := prefixPairs_succ (m := m) (l := l) (by omega)
    have ha := prefixPairs_succ (m := m) (l := l + 1) (by omega)
    have hb := prefixPairs_succ (m := m) (l := l + 2) (by omega)
    simp only [Nat.add_assoc] at ha hb
    interval_cases s <;>
      simp only [localGain, h0, ha, hb, Finset.mem_insert, Finset.mem_singleton] <;>
      left <;> ring

theorem localGain_bounds (m s l : ℕ) (h : 1 ≤ s ∧ s ≤ 3) :
    0 ≤ localGain m s l ∧ localGain m s l ≤ 4 := by
  classical
  have hg := localGain_values m s l h
  simp only [Finset.mem_insert, Finset.mem_singleton] at hg
  rcases hg with hg | hg | hg | hg <;> rw [hg] <;> norm_num

/-- The full gain is obtained from products of the off-diagonal pair
correlations of the active groups. `S` omits the constant groups. -/
noncomputable def tensorGain {J : Type*} (n : ℝ) (S : Finset J)
    (g : J → ℝ) : ℝ :=
  1 + (n - 1) * ∏ j ∈ S, ((g j - 1) / (n - 1))

private theorem product_abs_le_first {J : Type*} (S : Finset J)
    (b : J → ℝ) {j : J} (hj : j ∈ S)
    (h : ∀ i ∈ S, |b i| ≤ 1) :
    |∏ i ∈ S, b i| ≤ |b j| := by
  classical
  rw [← Finset.mul_prod_erase _ _ hj, abs_mul, Finset.abs_prod]
  have hprod (A : Finset J) (ha : A ⊆ S) : ∏ i ∈ A, |b i| ≤ 1 := by
    induction A using Finset.induction_on with
    | empty => simp
    | insert i A hi ih =>
      rw [Finset.prod_insert hi]
      have hA : A ⊆ S := fun a hmem => ha (Finset.mem_insert_of_mem hmem)
      have his : i ∈ S := ha (Finset.mem_insert_self _ _)
      calc
        _ ≤ |b i| * 1 := mul_le_mul_of_nonneg_left (ih hA) (abs_nonneg _)
        _ ≤ _ := by simpa using h i his
  calc
    _ ≤ |b j| * 1 := mul_le_mul_of_nonneg_left
      (hprod _ (fun _ x => Finset.mem_of_mem_erase x)) (abs_nonneg _)
    _ = _ := mul_one _

theorem tensorGain_le_four {J : Type*} {n : ℝ} (hn : 4 ≤ n) (S : Finset J)
    (hS : S.Nonempty) (g : J → ℝ) (hg : ∀ j ∈ S, 0 ≤ g j ∧ g j ≤ 4) :
    tensorGain n S g ≤ 4 := by
  obtain ⟨j, hj⟩ := hS
  have hden : 0 < n - 1 := by linarith
  have haux (i : J) (hi : i ∈ S) : |(g i - 1) / (n - 1)| ≤ 3 / (n - 1) := by
    rw [abs_div, abs_of_pos hden]
    apply div_le_div_of_nonneg_right _ hden.le
    rw [abs_le]
    have hgi := hg i hi
    constructor <;> linarith
  have hsmall : (3 : ℝ) / (n - 1) ≤ 1 := (div_le_one hden).2 (by linarith)
  have hprod := product_abs_le_first S (fun i => (g i - 1) / (n - 1)) hj
    (fun i hi => (haux i hi).trans hsmall)
  have hupper := (le_abs_self _).trans (hprod.trans (haux j hj))
  unfold tensorGain
  calc
    _ ≤ 1 + (n - 1) * (3 / (n - 1)) :=
      add_le_add_right (mul_le_mul_of_nonneg_left hupper hden.le) _
    _ = 4 := by field_simp; ring

theorem tensorGain_le_interaction {J : Type*} {n : ℝ} (hn : 4 ≤ n) (S : Finset J)
    (hS : 2 ≤ S.card) (g : J → ℝ) (hg : ∀ j ∈ S, 0 ≤ g j ∧ g j ≤ 4) :
    tensorGain n S g ≤ 1 + 9 / (n - 1) := by
  classical
  obtain ⟨j, hj⟩ : S.Nonempty := Finset.card_pos.mp (by omega)
  have hc : 0 < (S.erase j).card := by rw [Finset.card_erase_of_mem hj]; omega
  obtain ⟨i, hi⟩ := Finset.card_pos.mp hc
  have hden : 0 < n - 1 := by linarith
  let b := fun i => (g i - 1) / (n - 1)
  have haux (a : J) (ha : a ∈ S) : |b a| ≤ 3 / (n - 1) := by
    dsimp [b]
    rw [abs_div, abs_of_pos hden]
    apply div_le_div_of_nonneg_right _ hden.le
    rw [abs_le]
    have hga := hg a ha
    constructor <;> linarith
  have hsmall : (3 : ℝ) / (n - 1) ≤ 1 := (div_le_one hden).2 (by linarith)
  have hprod := product_abs_le_first (S.erase j) b hi
    (fun a ha => (haux a (Finset.mem_of_mem_erase ha)).trans hsmall)
  have hsq : |∏ a ∈ S, b a| ≤ (3 / (n - 1)) ^ 2 := by
    rw [← Finset.mul_prod_erase _ _ hj, abs_mul, pow_two]
    apply mul_le_mul (haux j hj) (hprod.trans (haux i (Finset.mem_of_mem_erase hi)))
      (abs_nonneg _) (by positivity)
  unfold tensorGain
  change 1 + (n - 1) * (∏ a ∈ S, b a) ≤ _
  calc
    _ ≤ 1 + (n - 1) * (3 / (n - 1)) ^ 2 :=
      add_le_add_right (mul_le_mul_of_nonneg_left ((le_abs_self _).trans hsq) hden.le) _
    _ = _ := by field_simp; ring

end Cubature
