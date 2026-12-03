import Mathlib

namespace SFM

open Finset

abbrev SetN (n : ℕ) := Finset (Fin n)

def IsSubmodular {n : ℕ} (f : SetN n → ℝ) : Prop :=
  ∀ A B, f (A ∪ B) + f (A ∩ B) ≤ f A + f B

def InBasePolyhedron {n : ℕ} (f : SetN n → ℝ) (y : Fin n → ℝ) : Prop :=
  (∀ S, ∑ i ∈ S, y i ≤ f S) ∧ (∑ i, y i = f univ)

/-- An adaptive value-query tree with an arbitrary result type. -/
inductive DetQueryTree (n : ℕ) (α : Type)
  | output (answer : α)
  | query (S : SetN n) (next : ℝ → DetQueryTree n α)

def DetQueryTree.bind {n : ℕ} {α β : Type}
    (t : DetQueryTree n α) (g : α → DetQueryTree n β) : DetQueryTree n β :=
  match t with
  | .output z => g z
  | .query S k => .query S (fun x => (k x).bind g)

/-- Result and actual number of oracle calls along this input's path. -/
def evalTree {n : ℕ} {α : Type}
    (t : DetQueryTree n α) (f : SetN n → ℝ) : α × ℕ :=
  match t with
  | .output z => (z, 0)
  | .query S next => let (z, q) := evalTree (next (f S)) f; (z, q + 1)

def unarySum {n : ℕ} (a : Fin n → ℝ) (S : SetN n) : ℝ :=
  ∑ i ∈ S, a i

def cutSum {n : ℕ} (w : Fin n → Fin n → ℝ) (A B : SetN n) : ℝ :=
  ∑ i ∈ A, ∑ j ∈ B, w i j

/-- `a` here is the singleton-value vector, i.e. modular term plus degrees. -/
def pairEnergy {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ) (S : SetN n) : ℝ :=
  unarySum a S - cutSum w S S

/-- The external field for block `B` in context `R`, with its internal degrees removed. -/
def localField {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ)
    (B R : SetN n) (i : Fin n) : ℝ :=
  a i - 2 * (∑ j ∈ R, w i j) - ∑ j ∈ B, w i j

/-- A context-independent sufficient condition for the block rounding bound. -/
def BlockStable {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ) (B : SetN n)
    (lam : ℝ) : Prop :=
  (∀ i ∈ B, ∀ j ∈ B, i ≠ j → lam ≤ w i j) ∧
  (∀ R : SetN n, Disjoint R B → ∀ i ∈ B, ∀ j ∈ B,
    localField a w B R i - localField a w B R j ≤ lam * B.card)

theorem cutSum_comm {n : ℕ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (A B : SetN n) :
    cutSum w A B = cutSum w B A := by
  unfold cutSum
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => hs i j

theorem cutSum_union_right {n : ℕ} (w : Fin n → Fin n → ℝ) (A B C : SetN n)
    (h : Disjoint B C) :
    cutSum w A (B ∪ C) = cutSum w A B + cutSum w A C := by
  unfold cutSum
  simp_rw [sum_union h, sum_add_distrib]

theorem cutSum_union_left {n : ℕ} (w : Fin n → Fin n → ℝ) (A B C : SetN n)
    (h : Disjoint A B) :
    cutSum w (A ∪ B) C = cutSum w A C + cutSum w B C := by
  unfold cutSum
  rw [sum_union h]

theorem energy_disjoint {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (A B : SetN n) (h : Disjoint A B) :
    pairEnergy a w (A ∪ B) = pairEnergy a w A + pairEnergy a w B - 2 * cutSum w A B := by
  unfold pairEnergy unarySum
  rw [sum_union h, cutSum_union_left w A B (A ∪ B) h,
    cutSum_union_right w A A B h, cutSum_union_right w B A B h, cutSum_comm hs B A]
  ring

theorem pairEnergy_submodular {n : ℕ} (a : Fin n → ℝ) (w : Fin n → Fin n → ℝ)
    (hs : ∀ i j, w i j = w j i) (hw : ∀ i j, 0 ≤ w i j) :
    IsSubmodular (pairEnergy a w) := by
  intro S T
  let I := S ∩ T
  let X := S \ T
  let Y := T \ S
  have hX : I ∪ X = S := by
    ext i
    by_cases ht : i ∈ T <;> simp [I, X, ht]
  have hY : I ∪ Y = T := by
    ext i
    by_cases ht : i ∈ S <;> simp [I, Y, ht]
  have hAll : (I ∪ X) ∪ Y = S ∪ T := by
    rw [hX]
    ext i
    by_cases ht : i ∈ S <;> simp [Y, ht]
  have dX : Disjoint I X := by
    rw [disjoint_left]
    intro i hi hx
    exact (mem_sdiff.mp hx).2 (mem_inter.mp hi).2
  have dY : Disjoint I Y := by
    rw [disjoint_left]
    intro i hi hy
    exact (mem_sdiff.mp hy).2 (mem_inter.mp hi).1
  have dS : Disjoint (I ∪ X) Y := by
    rw [hX]
    exact disjoint_sdiff
  have ex := energy_disjoint (a := a) hs I X dX
  have ey := energy_disjoint (a := a) hs I Y dY
  have eall := energy_disjoint (a := a) hs (I ∪ X) Y dS
  rw [cutSum_union_left w I X Y dX, hAll, hX] at eall
  rw [hX] at ex
  rw [hY] at ey
  have nn : 0 ≤ cutSum w X Y := by
    exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hw i j
  change pairEnergy a w (S ∪ T) + pairEnergy a w I ≤ pairEnergy a w S + pairEnergy a w T
  linarith only [ex, ey, eall, nn]

theorem pair_recovery {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (i j : Fin n) (hij : i ≠ j) :
    (pairEnergy a w {i} + pairEnergy a w {j} - pairEnergy a w {i, j}) / 2 = w i j := by
  have d : Disjoint ({i} : SetN n) {j} := by simpa
  have h := energy_disjoint (a := a) hs ({i} : SetN n) {j} d
  simp [cutSum] at h
  linarith

theorem energy_block {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (R A B : SetN n)
    (hd : Disjoint R B) (ha : A ⊆ B) :
    pairEnergy a w (R ∪ A) = pairEnergy a w R + unarySum (localField a w B R) A
      + cutSum w A (B \ A) := by
  have hd' : Disjoint R A := disjoint_of_subset_right ha hd
  have hsplit : A ∪ (B \ A) = B := union_sdiff_of_subset ha
  have hc : cutSum w A B = cutSum w A A + cutSum w A (B \ A) := by
    calc
      _ = cutSum w A (A ∪ (B \ A)) := congrArg (cutSum w A) hsplit.symm
      _ = _ := cutSum_union_right w A A (B \ A) disjoint_sdiff
  have hu : unarySum (localField a w B R) A =
      unarySum a A - 2 * cutSum w A R - cutSum w A B := by
    simp [unarySum, localField, cutSum, sum_sub_distrib, Finset.mul_sum]
  rw [energy_disjoint hs R A hd', cutSum_comm hs R A, hu, hc]
  simp only [pairEnergy]
  ring

theorem field_sum_gap {n : ℕ} (h : Fin n → ℝ) (A C : SetN n) (d : ℝ)
    (hp : ∀ i ∈ A, ∀ j ∈ C, -d ≤ h i - h j) :
    -d * (A.card : ℝ) * C.card ≤
      (C.card : ℝ) * unarySum h A - (A.card : ℝ) * unarySum h C := by
  have hz := Finset.sum_le_sum (s := A) fun i hi =>
    Finset.sum_le_sum (s := C) fun j hj => hp i hi j hj
  have hswap : (∑ i ∈ A, ∑ j ∈ C, h j) = (∑ j ∈ C, ∑ _i ∈ A, h j) := Finset.sum_comm
  simp only [sum_sub_distrib, hswap, sum_const, nsmul_eq_mul, ← Finset.mul_sum] at hz
  unfold unarySum
  convert hz using 1
  ring

theorem cut_bound {n : ℕ} (w : Fin n → Fin n → ℝ) (A C : SetN n) (lam : ℝ)
    (hp : ∀ i ∈ A, ∀ j ∈ C, lam ≤ w i j) :
    lam * (A.card : ℝ) * C.card ≤ cutSum w A C := by
  have hz := Finset.sum_le_sum (s := A) fun i hi =>
    Finset.sum_le_sum (s := C) fun j hj => hp i hi j hj
  simp only [sum_const, nsmul_eq_mul] at hz
  unfold cutSum
  convert hz using 1
  ring

/-- Pushing a block to one endpoint cannot increase the energy. -/
theorem one_block_rounding {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) {B : SetN n} {lam : ℝ}
    (hb : BlockStable a w B lam) (S : SetN n) :
    pairEnergy a w (S \ B) ≤ pairEnergy a w S ∨
      pairEnergy a w (S ∪ B) ≤ pairEnergy a w S := by
  classical
  let A := S ∩ B
  let C := B \ A
  let R := S \ B
  let h := localField a w B R
  have ha : A ⊆ B := inter_subset_right
  have hc : C ⊆ B := sdiff_subset
  have hd : Disjoint R B := disjoint_sdiff.symm
  have hac : Disjoint A C := disjoint_sdiff
  have hb' : A ∪ C = B := union_sdiff_of_subset ha
  have hS : R ∪ A = S := by
    ext x
    by_cases hx : x ∈ B <;> simp [R, A, hx]
  have hT : R ∪ B = S ∪ B := by
    ext x
    by_cases hx : x ∈ B <;> simp [R, hx]
  have hv := energy_block (a := a) hs R A B hd ha
  have ht := energy_block (a := a) hs R B B hd (Subset.refl B)
  rw [hS] at hv
  change pairEnergy a w S = pairEnergy a w R + unarySum h A + cutSum w A C at hv
  rw [hT] at ht
  have hzero : cutSum w B (B \ B) = 0 := by simp [cutSum]
  rw [hzero, add_zero] at ht
  change pairEnergy a w (S ∪ B) = pairEnergy a w R + unarySum h B at ht
  have hB : unarySum h B = unarySum h A + unarySum h C := by
    rw [← hb']
    exact sum_union hac
  have hcard : (B.card : ℝ) = (A.card : ℝ) + C.card := by
    rw [← hb', card_union_of_disjoint hac, Nat.cast_add]
  have hu := field_sum_gap h A C (lam * B.card) (by
    intro i hi j hj
    have hi' := hb.2 R hd j (hc hj) i (ha hi)
    change h j - h i ≤ lam * B.card at hi'
    linarith)
  have hw := cut_bound w A C lam (by
    intro i hi j hj
    refine hb.1 i (ha hi) j (hc hj) ?_
    intro eq
    subst j
    exact (Finset.disjoint_left.mp hac hi hj))
  have hw' := mul_le_mul_of_nonneg_left hw (Nat.cast_nonneg (α := ℝ) B.card)
  have hineq : (C.card : ℝ) * pairEnergy a w R +
      (A.card : ℝ) * pairEnergy a w (S ∪ B) ≤ (B.card : ℝ) * pairEnergy a w S := by
    rw [hv, ht, hB, hcard]
    rw [hcard] at hu hw'
    nlinarith only [hu, hw']
  by_contra! hf
  rcases B.eq_empty_or_nonempty with h0 | h0
  · apply (lt_irrefl (pairEnergy a w S))
    simpa [R, h0] using hf.1
  have hpos : 0 < (B.card : ℝ) := by exact_mod_cast (card_pos.mpr h0)
  have h1 := mul_le_mul_of_nonneg_left hf.1.le (Nat.cast_nonneg (α := ℝ) C.card)
  have h2 := mul_le_mul_of_nonneg_left hf.2.le (Nat.cast_nonneg (α := ℝ) A.card)
  by_cases hz : A.card = 0
  · have hz' : (A.card : ℝ) = 0 := by simp [hz]
    have hp : 0 < (C.card : ℝ) := by linarith
    have hlt := mul_lt_mul_of_pos_left hf.1 hp
    rw [hcard, hz'] at hineq
    simp only [zero_mul, add_zero, zero_add] at hineq
    exact (not_lt_of_ge hineq hlt)
  · have hp : 0 < (A.card : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hz)
    have hlt := mul_lt_mul_of_pos_left hf.2 hp
    change (C.card : ℝ) * pairEnergy a w S ≤ (C.card : ℝ) * pairEnergy a w R at h1
    rw [hcard, add_mul] at hineq
    linarith only [hineq, h1, hlt]

abbrev Blocks (n : ℕ) := Finset (SetN n)

def unionBlocks {n : ℕ} (P : Blocks n) : SetN n :=
  P.biUnion id

def IsBlockPartition {n : ℕ} (P : Blocks n) (U : SetN n) : Prop :=
  unionBlocks P = U ∧ (∀ B ∈ P, B.Nonempty) ∧
    ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C

def Respects {n : ℕ} (S B : SetN n) : Prop :=
  B ⊆ S ∨ Disjoint S B

theorem round_by_endpoints {n : ℕ} (f : SetN n → ℝ) (P : Blocks n)
    (hp : ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C)
    (hb : ∀ B ∈ P, ∀ S, f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S) (S : SetN n) :
    ∃ T, f T ≤ f S ∧ ∀ B ∈ P, Respects T B := by
  classical
  induction P using Finset.induction_on with
  | empty => exact ⟨S, le_rfl, by simp⟩
  | @insert B P notin ih =>
    have hp' : ∀ C ∈ P, ∀ D ∈ P, C ≠ D → Disjoint C D :=
      fun C hc D hd ne => hp C (mem_insert_of_mem hc) D (mem_insert_of_mem hd) ne
    obtain ⟨T, ht, hr⟩ := ih hp' (fun C hc => hb C (mem_insert_of_mem hc))
    have hd : ∀ C ∈ P, Disjoint C B := by
      intro C hc
      exact hp C (mem_insert_of_mem hc) B (mem_insert_self B P)
        (by rintro rfl; contradiction)
    rcases hb B (mem_insert_self B P) T with h | h
    · refine ⟨T \ B, h.trans ht, ?_⟩
      intro C hc
      rcases mem_insert.mp hc with rfl | hc
      · exact Or.inr disjoint_sdiff.symm
      · rcases hr C hc with hh | hh
        · exact Or.inl (fun i hi => mem_sdiff.mpr ⟨hh hi, disjoint_left.mp (hd C hc) hi⟩)
        · exact Or.inr (disjoint_of_subset_left sdiff_subset hh)
    · refine ⟨T ∪ B, h.trans ht, ?_⟩
      intro C hc
      rcases mem_insert.mp hc with rfl | hc
      · exact Or.inl subset_union_right
      · rcases hr C hc with hh | hh
        · exact Or.inl (hh.trans subset_union_left)
        · exact Or.inr (disjoint_union_left.mpr ⟨hh, (hd C hc).symm⟩)

theorem round_partition {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (P : Blocks n)
    (hp : ∀ B ∈ P, ∀ C ∈ P, B ≠ C → Disjoint B C)
    (hb : ∀ B ∈ P, ∃ lam, BlockStable a w B lam) (S : SetN n) :
    ∃ T, pairEnergy a w T ≤ pairEnergy a w S ∧ ∀ B ∈ P, Respects T B := by
  apply round_by_endpoints _ P hp _ S
  intro B hB T
  obtain ⟨lam, hlam⟩ := hb B hB
  exact one_block_rounding hs hlam T

theorem rounded_union {n : ℕ} (P : Blocks n) (T : SetN n)
    (hcover : unionBlocks P = univ) (hr : ∀ B ∈ P, Respects T B) :
    ∃ Q ∈ P.powerset, unionBlocks Q = T := by
  classical
  let Q := P.filter (fun B => B ⊆ T)
  refine ⟨Q, mem_powerset.mpr (filter_subset _ _), ?_⟩
  ext i
  have hi : i ∈ unionBlocks P := by rw [hcover]; exact mem_univ i
  change (i ∈ P.biUnion id) at hi
  obtain ⟨B, hB, hiB⟩ := mem_biUnion.mp hi
  change (i ∈ Q.biUnion id ↔ i ∈ T)
  constructor
  · intro h
    obtain ⟨C, hC, hiC⟩ := mem_biUnion.mp h
    exact (mem_filter.mp hC).2 hiC
  · intro hiT
    rcases hr B hB with hBT | hd
    · exact mem_biUnion.mpr ⟨B, mem_filter.mpr ⟨hB, hBT⟩, hiB⟩
    · exact (disjoint_left.mp hd hiT hiB).elim

def AnchorSeparated {n : ℕ} (w : Fin n → Fin n → ℝ) (B : SetN n) (lam : ℝ) : Prop :=
  0 < lam ∧ 2 ≤ B.card ∧
  (∀ i ∈ B, ∀ j ∈ B, i ≠ j → lam ≤ w i j ∧ w i j ≤ (3 / 2) * lam) ∧
  (∀ i ∈ B, ∀ j ∉ B, w i j ≤ lam / 4)

noncomputable def pairScore {n : ℕ} (f : SetN n → ℝ) (i j : Fin n) : ℝ :=
  (f {i} + f {j} - f {i, j}) / 2

def marginal {n : ℕ} (f : SetN n → ℝ) (S : SetN n) (i : Fin n) : ℝ :=
  f (insert i S) - f S

theorem marginal_antitone {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f)
    {S T : SetN n} (hST : S ⊆ T) {i : Fin n} (hi : i ∉ T) :
    marginal f T i ≤ marginal f S i := by
  have h₁ : insert i S ∪ T = insert i T := by
    rw [insert_union, union_eq_right.mpr hST]
  have h₂ : insert i S ∩ T = S := by
    ext j
    by_cases hj : j = i
    · subst j
      have hni : i ∉ S := fun h => hi (hST h)
      simp [hi, hni]
    · simp [hj]
      exact fun h => hST h
  have h := hf (insert i S) T
  rw [h₁, h₂] at h
  unfold marginal
  linarith

theorem grow_upper {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f) (S A : SetN n)
    (hd : Disjoint S A) :
    f (S ∪ A) - f S ≤ unarySum (marginal f S) A := by
  classical
  induction A using Finset.induction_on with
  | empty => simp [unarySum]
  | @insert i A hn ih =>
    have hr := disjoint_insert_right.mp hd
    have hu : i ∉ S ∪ A := by simp [hr.1, hn]
    have hm := marginal_antitone hf (subset_union_left : S ⊆ S ∪ A) hu
    have hrest := ih hr.2
    unfold unarySum
    rw [union_insert, sum_insert hn]
    change f (insert i (S ∪ A)) - f (S ∪ A) ≤ marginal f S i at hm
    change f (S ∪ A) - f S ≤ ∑ i ∈ A, marginal f S i at hrest
    linarith

def complementWithin {n : ℕ} (U : SetN n) (f : SetN n → ℝ) (S : SetN n) : ℝ :=
  f (U \ S)

theorem complementWithin_submodular {n : ℕ} {f : SetN n → ℝ}
    (hf : IsSubmodular f) (U : SetN n) : IsSubmodular (complementWithin U f) := by
  intro A B
  unfold complementWithin
  have h : U \ (A ∩ B) = (U \ A) ∪ (U \ B) := by
    ext i
    simp only [mem_sdiff, mem_inter, mem_union]
    tauto
  rw [sdiff_union_distrib, h, add_comm]
  exact hf (U \ A) (U \ B)

theorem remove_lower {n : ℕ} {f : SetN n → ℝ} (hf : IsSubmodular f) (S A : SetN n) :
    unarySum (fun i => f S - f (S.erase i)) A ≤ f S - f (S \ A) := by
  have hl := grow_upper (complementWithin_submodular hf S) ∅ A (by simp)
  simp only [empty_union, complementWithin, sdiff_empty, unarySum, marginal,
    insert_empty_eq, sdiff_singleton_eq_erase] at hl
  simp only [unarySum, sum_sub_distrib] at *
  linarith

/-- Each block can be supported by its own hidden residual and internal penalty. -/
def CohesiveBlock {n : ℕ} (f : SetN n → ℝ) (B : SetN n) : Prop :=
  ∃ (r h : SetN n → ℝ) (lam : ℝ),
    IsSubmodular r ∧ (∀ S, f S = r S + h (S ∩ B)) ∧ h ∅ = 0 ∧ h B = 0 ∧
    (∀ A ⊆ B, lam * (A.card : ℝ) * (B \ A).card ≤ h A) ∧
    (∀ T : SetN n, ∀ i ∈ B, ∀ j ∈ B, i ∉ T → j ∉ T →
      r (insert i T) - r (insert j T) ≤ lam * B.card)

theorem cohesive_rounding {n : ℕ} {f : SetN n → ℝ} {B : SetN n}
    (hb : CohesiveBlock f B) (S : SetN n) :
    f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S := by
  classical
  obtain ⟨r, h, lam, hr, hdec, he, hbzero, hc, hg⟩ := hb
  let A := S ∩ B
  let C := B \ A
  let R := S \ B
  have hA : A ⊆ B := inter_subset_right
  have hAS : A ⊆ S := inter_subset_left
  have hC : C ⊆ B := sdiff_subset
  have hAC : A ∪ C = B := union_sdiff_of_subset hA
  have hd : Disjoint S C := by
    rw [disjoint_left]
    intro i hi hic
    exact (mem_sdiff.mp hic).2 (mem_inter.mpr ⟨hi, hC hic⟩)
  have hC' : S ∪ C = S ∪ B := by
    ext i
    by_cases hs : i ∈ S <;> simp [C, A, hs]
  have hR' : S \ A = R := by
    ext i
    by_cases hs : i ∈ S <;> simp [R, A, hs]
  have valueR : f R = r R := by
    have hi : R ∩ B = ∅ := disjoint_iff_inter_eq_empty.mp disjoint_sdiff.symm
    rw [hdec R, hi, he, add_zero]
  have valueU : f (S ∪ B) = r (S ∪ B) := by
    rw [hdec (S ∪ B), inter_eq_right.mpr subset_union_right, hbzero, add_zero]
  have valueS : f S = r S + h A := hdec S
  have hcard : (B.card : ℝ) = (A.card : ℝ) + C.card := by
    rw [← hAC, card_union_of_disjoint disjoint_sdiff, Nat.cast_add]
  let score : Fin n → ℝ := fun i =>
    if i ∈ S then r S - r (S.erase i) else marginal r S i
  have hp := field_sum_gap score A C (lam * B.card) (by
    intro j hj i hi
    have hjs : j ∈ S := hAS hj
    have his : i ∉ S := fun his => disjoint_left.mp hd his hi
    have hm := marginal_antitone hr (erase_subset j S) his
    have hs := hg (S.erase j) i (hC hi) j (hA hj)
      (fun hi' => his (mem_of_mem_erase hi')) (notMem_erase j S)
    rw [insert_erase hjs] at hs
    simp only [score, ite_eq_left hjs, ite_eq_right his]
    unfold marginal at *
    linarith)
  have hu := grow_upper hr S C hd
  have hl := remove_lower hr S A
  rw [hC'] at hu
  rw [hR'] at hl
  have eA : unarySum score A = unarySum (fun j => r S - r (S.erase j)) A := by
    apply sum_congr rfl
    intro j hj
    simp [score, hAS hj]
  have eC : unarySum score C = unarySum (marginal r S) C := by
    apply sum_congr rfl
    intro i hi
    have hni : i ∉ S := fun ht => disjoint_left.mp hd ht hi
    simp [score, hni]
  rw [eA, eC] at hp
  have hu' := mul_le_mul_of_nonneg_left hu (Nat.cast_nonneg (α := ℝ) A.card)
  have hl' := mul_le_mul_of_nonneg_left hl (Nat.cast_nonneg (α := ℝ) C.card)
  have hcost := mul_le_mul_of_nonneg_left (hc A hA) (Nat.cast_nonneg (α := ℝ) B.card)
  have bound : (C.card : ℝ) * f R + (A.card : ℝ) * f (S ∪ B)
      ≤ (B.card : ℝ) * f S := by
    rw [valueR, valueU, valueS, hcard]
    rw [hcard] at hp hcost
    nlinarith only [hu', hl', hp, hcost]
  by_contra! hbad
  rcases B.eq_empty_or_nonempty with hB | hB
  · exact (lt_irrefl (f S)) (by simpa [R, hB] using hbad.1)
  · have hpos : 0 < (B.card : ℝ) := by exact_mod_cast (card_pos.mpr hB)
    by_cases ha : A.card = 0
    · have haz : (A.card : ℝ) = 0 := by simp [ha]
      have hpc : 0 < (C.card : ℝ) := by linarith
      have hbad' : f S < f R := hbad.1
      have hc' := mul_lt_mul_of_pos_left hbad' hpc
      rw [hcard, haz] at bound
      simp only [zero_mul, add_zero, zero_add] at bound
      exact (not_lt_of_ge bound hc')
    · have hpa : 0 < (A.card : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero ha)
      have hh : f S ≤ f R := hbad.1.le
      have h₁ := mul_le_mul_of_nonneg_left hh (Nat.cast_nonneg (α := ℝ) C.card)
      have h₂ := mul_lt_mul_of_pos_left hbad.2 hpa
      rw [hcard, add_mul] at bound
      linarith only [bound, h₁, h₂]

noncomputable def halfMaxBlock {n : ℕ} (U : SetN n) (i : Fin n) (v : Fin n → ℝ) :
    SetN n :=
  let scores := insert 0 ((U.erase i).image v)
  let top := scores.max' (insert_nonempty 0 _)
  insert i ((U.erase i).filter (fun j => top / 2 < v j))

theorem halfmax_recovers {n : ℕ} {w : Fin n → Fin n → ℝ}
    {B U : SetN n} {i : Fin n} {lam : ℝ} (hi : i ∈ B) (hBU : B ⊆ U)
    (h : AnchorSeparated w B lam) {v : Fin n → ℝ}
    (hv : ∀ j ∈ U.erase i, v j = w i j) : halfMaxBlock U i v = B := by
  classical
  unfold halfMaxBlock
  let xs := insert 0 ((U.erase i).image v)
  let top := xs.max' (insert_nonempty 0 _)
  obtain ⟨p, hp, q, hq, hpq⟩ := Finset.one_lt_card.mp h.2.1
  obtain ⟨j, hj, hne⟩ : ∃ j ∈ B, j ≠ i := by
    by_cases hp' : p = i
    · exact ⟨q, hq, by simpa [hp'] using hpq.symm⟩
    · exact ⟨p, hp, hp'⟩
  have hj' := mem_erase.mpr ⟨hne, hBU hj⟩
  have hlow : lam ≤ top := by
    have hmem : v j ∈ xs := mem_insert_of_mem (mem_image_of_mem v hj')
    exact (h.2.2.1 i hi j hj hne.symm).1.trans ((hv j hj').symm ▸ le_max' xs (v j) hmem)
  have hhigh : top ≤ (3 / 2) * lam := by
    apply max'_le
    intro r hr
    rcases mem_insert.mp hr with rfl | hr
    · linarith [h.1]
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hr
    rw [hv j hj]
    by_cases hb : j ∈ B
    · exact (h.2.2.1 i hi j hb (mem_erase.mp hj).1.symm).2
    · linarith [h.2.2.2 i hi j hb, h.1]
  change insert i ((U.erase i).filter (fun j => top / 2 < v j)) = B
  ext j
  simp only [mem_insert, mem_filter, mem_erase]
  by_cases heq : j = i
  · simp [heq, hi]
  have hv' : j ∈ U → v j = w i j := fun hU => hv j (mem_erase.mpr ⟨heq, hU⟩)
  simp only [heq, Ne, not_false_eq_true, true_and, false_or]
  constructor
  · rintro ⟨hjU, ht⟩
    by_contra hb
    rw [hv' hjU] at ht
    linarith [h.2.2.2 i hi j hb, h.1]
  · intro hb
    refine ⟨hBU hb, ?_⟩
    rw [hv' (hBU hb)]
    linarith [(h.2.2.1 i hi j hb (Ne.symm heq)).1, h.1]

theorem eval_bind {n : ℕ} {α β : Type} (t : DetQueryTree n α) (g : α → DetQueryTree n β)
    (f : SetN n → ℝ) :
    evalTree (t.bind g) f =
      ((evalTree (g (evalTree t f).1) f).1,
        (evalTree t f).2 + (evalTree (g (evalTree t f).1) f).2) := by
  induction t with
  | output z => simp [DetQueryTree.bind, evalTree]
  | query S next ih =>
    simp only [DetQueryTree.bind, evalTree, ih, Prod.mk.injEq, true_and]
    omega

def gather {n : ℕ} {α : Type} [DecidableEq α] (Q : α → SetN n) :
    List α → DetQueryTree n (α → ℝ)
  | [] => .output (fun _ => 0)
  | i :: xs => .query (Q i) (fun v => (gather Q xs).bind
      (fun vf => .output (fun j => if j = i then v else vf j)))

theorem eval_gather {n : ℕ} {α : Type} [DecidableEq α] (Q : α → SetN n)
    (xs : List α) (f : SetN n → ℝ) :
    evalTree (gather Q xs) f = ((fun i => if i ∈ xs then f (Q i) else 0), xs.length) := by
  induction xs with
  | nil => simp [gather, evalTree]
  | cons x xs ih =>
    simp only [gather, evalTree, eval_bind, ih, add_zero, List.length_cons]
    congr
    funext i
    by_cases hi : i = x <;> simp [hi]

noncomputable def learnBlocks {n : ℕ} (single : Fin n → ℝ) :
    ℕ → SetN n → DetQueryTree n (Blocks n)
  | 0, _ => .output ∅
  | k + 1, U => if h : U.Nonempty then
      let i := U.min' h
      (gather (fun j => {i, j}) (U.erase i).toList).bind (fun pairs =>
        let B := halfMaxBlock U i (fun j => (single i + single j - pairs j) / 2)
        (learnBlocks single k (U \ B)).bind (fun rest => .output (insert B rest)))
    else .output ∅

theorem erase_partition {n : ℕ} {P : Blocks n} {U B : SetN n}
    (hp : IsBlockPartition P U) (hb : B ∈ P) :
    IsBlockPartition (P.erase B) (U \ B) := by
  refine ⟨?_, ?_, ?_⟩
  · ext i
    change i ∈ (P.erase B).biUnion id ↔ i ∈ U \ B
    constructor
    · intro hi
      obtain ⟨C, hc, hiC⟩ := mem_biUnion.mp hi
      obtain ⟨hne, hc⟩ := mem_erase.mp hc
      have hu : i ∈ unionBlocks P := mem_biUnion.mpr ⟨C, hc, hiC⟩
      exact mem_sdiff.mpr ⟨hp.1 ▸ hu, disjoint_left.mp (hp.2.2 C hc B hb hne) hiC⟩
    · intro hi
      obtain ⟨hiU, hin⟩ := mem_sdiff.mp hi
      have hu : i ∈ unionBlocks P := hp.1.symm ▸ hiU
      obtain ⟨C, hc, hiC⟩ := mem_biUnion.mp hu
      exact mem_biUnion.mpr ⟨C, mem_erase.mpr ⟨by rintro rfl; contradiction, hc⟩, hiC⟩
  · exact fun C hc => hp.2.1 C (mem_of_mem_erase hc)
  · exact fun C hc D hd ne => hp.2.2 C (mem_of_mem_erase hc) D (mem_of_mem_erase hd) ne

/-- Recovered partition and path budget from the black-box pair scores. -/
theorem learnBlocks_scores_correct {n : ℕ} (obj : SetN n → ℝ)
    (k : ℕ) {U : SetN n} {P : Blocks n}
    (hp : IsBlockPartition P U) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore obj) B lam) :
    let answer := evalTree (learnBlocks (fun i => obj {i}) k U) obj
    answer.1 = P ∧ answer.2 ≤ P.card * (n - 1) := by
  classical
  induction k generalizing U P with
  | zero =>
    have e : P = ∅ := Finset.card_eq_zero.mp (by omega)
    simp [learnBlocks, evalTree, e]
  | succ k ih =>
    by_cases hU : U.Nonempty
    · let i := U.min' hU
      have hi : i ∈ U := min'_mem U hU
      have hi' : i ∈ unionBlocks P := hp.1.symm ▸ hi
      obtain ⟨B, hBP, hiB⟩ := mem_biUnion.mp hi'
      have hsub : B ⊆ U := fun j hj => hp.1 ▸ mem_biUnion.mpr ⟨B, hBP, hj⟩
      obtain ⟨lam, hB⟩ := ha B hBP
      have hcap := card_erase_of_mem hBP
      have hind := ih (erase_partition hp hBP) (by omega)
        (fun C hc => ha C (mem_of_mem_erase hc))
      let fv := fun j => if j ∈ (U.erase i).toList then obj {i, j} else 0
      have hadd : halfMaxBlock U i (fun j => (obj {i} + obj {j} - fv j) / 2) = B := by
        apply halfmax_recovers hiB hsub hB
        intro j hj
        have hj' : j ∈ (U.erase i).toList := mem_toList.mpr hj
        simp only [fv, ite_eq_left hj', pairScore]
      simp only [learnBlocks, dite_eq_left hU, eval_bind, eval_gather]
      change (insert (halfMaxBlock U i (fun j => (obj {i} + obj {j} - fv j) / 2))
        (evalTree (learnBlocks (fun i => obj {i}) k
          (U \ halfMaxBlock U i (fun j => (obj {i} + obj {j} - fv j) / 2))) obj).1 = P) ∧ _
      rw [hadd, hind.1, insert_erase hBP]
      refine ⟨rfl, ?_⟩
      simp only [evalTree, add_zero, length_toList]
      change (U.erase i).card + (evalTree (learnBlocks (fun i => obj {i}) k (U \ B)) obj).2
        ≤ P.card * (n - 1)
      have hN : U.card ≤ n := by
        simpa using card_le_univ U
      have hrow : (U.erase i).card ≤ n - 1 := by
        rw [card_erase_of_mem hi]
        omega
      have hsum := Nat.add_le_add hrow hind.2
      have hfull : (P.erase B).card + 1 = P.card := by
        have := card_pos.mpr (show P.Nonempty from ⟨B, hBP⟩)
        omega
      calc
        _ ≤ (n - 1) + (P.erase B).card * (n - 1) := hsum
        _ = _ := by rw [← hfull, Nat.add_mul, Nat.one_mul, Nat.add_comm]
    · have hU' : U = ∅ := not_nonempty_iff_eq_empty.mp hU
      have hP : P = ∅ := by
        apply eq_empty_iff_forall_notMem.mpr
        intro B hBP
        obtain ⟨i, hi⟩ := hp.2.1 B hBP
        have hiU : i ∈ unionBlocks P := mem_biUnion.mpr ⟨B, hBP, hi⟩
        rw [hp.1, hU'] at hiU
        simp at hiU
      simp [learnBlocks, hU, evalTree, hP]

theorem graph_separation_of_pairScore {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) {B : SetN n} {lam : ℝ}
    (ht : AnchorSeparated w B lam) : AnchorSeparated (pairScore (pairEnergy a w)) B lam := by
  refine ⟨ht.1, ht.2.1, ?_, ?_⟩
  · intro i hi j hj hn
    rw [pairScore, pair_recovery hs i j hn]
    exact ht.2.2.1 i hi j hj hn
  · intro i hi j hj
    have hh : i ≠ j := fun e => hj (e ▸ hi)
    rw [pairScore, pair_recovery hs i j hh]
    exact ht.2.2.2 i hi j hj

theorem learnBlocks_correct {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (k : ℕ) {U : SetN n} {P : Blocks n}
    (hp : IsBlockPartition P U) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated w B lam) :
    let answer := evalTree (learnBlocks (fun i => pairEnergy a w {i}) k U) (pairEnergy a w)
    answer.1 = P ∧ answer.2 ≤ P.card * (n - 1) := by
  apply learnBlocks_scores_correct _ k hp hk
  intro B hB
  obtain ⟨lam, hl⟩ := ha B hB
  exact ⟨lam, graph_separation_of_pairScore hs hl⟩

noncomputable def bestScan {n : ℕ} (best : SetN n) (val : ℝ) :
    List (SetN n) → DetQueryTree n (SetN n)
  | [] => .output best
  | S :: ls => .query S (fun v => if v < val then bestScan S v ls else bestScan best val ls)

theorem bestScan_correct {n : ℕ} (f : SetN n → ℝ) (ls : List (SetN n)) (best : SetN n) :
    let out := evalTree (bestScan best (f best) ls) f
    (out.2 = ls.length) ∧ (f out.1 ≤ f best) ∧ ∀ S ∈ ls, f out.1 ≤ f S := by
  induction ls generalizing best with
  | nil => simp [bestScan, evalTree]
  | cons S ls ih =>
    by_cases h : f S < f best
    · simp only [bestScan, evalTree, ite_eq_left h, List.length_cons, List.mem_cons]
      refine ⟨congrArg (fun x => x + 1) (ih S).1, (ih S).2.1.trans h.le, ?_⟩
      rintro T (eq | ht)
      · rw [eq]
        exact (ih S).2.1
      · exact (ih S).2.2 T ht
    · simp only [bestScan, evalTree, ite_eq_right h, List.length_cons, List.mem_cons]
      refine ⟨congrArg (fun x => x + 1) (ih best).1, (ih best).2.1, ?_⟩
      rintro T (rfl | ht)
      · exact (ih best).2.1.trans (le_of_not_gt h)
      · exact (ih best).2.2 T ht

noncomputable def anchorTree (n k : ℕ) : DetQueryTree n (SetN n) :=
  (gather (fun i => {i}) (univ : SetN n).toList).bind (fun singleton =>
    (learnBlocks singleton k univ).bind (fun P =>
       bestScan ∅ 0 (P.powerset.toList.map unionBlocks)))

theorem anchorTree_of_rounding {n : ℕ} (f : SetN n → ℝ) (hf : f ∅ = 0)
    (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore f) B lam)
    (hr : ∀ B ∈ P, ∀ S, f (S \ B) ≤ f S ∨ f (S ∪ B) ≤ f S) :
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  classical
  have hl := learnBlocks_scores_correct f k hp hk ha
  let C := P.powerset.toList.map unionBlocks
  have hscan := bestScan_correct f C ∅
  rw [hf] at hscan
  have hlen : C.length = 2 ^ P.card := by simp [C]
  simp only [anchorTree, eval_bind, eval_gather, length_toList, card_univ, Fintype.card_fin,
    mem_toList, mem_univ, ite_true]
  rw [hl.1]
  refine ⟨?_, ?_⟩
  · intro S
    obtain ⟨T, hT, hTr⟩ := round_by_endpoints f P hp.2.2 hr S
    obtain ⟨Q, hQ, rfl⟩ := rounded_union P T hp.1 hTr
    exact (hscan.2.2 _ (List.mem_map.mpr ⟨Q, mem_toList.mpr hQ, rfl⟩)).trans hT
  · have hn := hl.2
    have hm := hscan.1.trans hlen
    change n + ((evalTree (learnBlocks (fun i => f {i}) k univ) f).2 +
      (evalTree (bestScan ∅ 0 C) f).2) ≤ n + P.card * (n - 1) + 2 ^ P.card
    simpa only [Nat.add_assoc] using Nat.add_le_add_left (Nat.add_le_add hn hm.le) n

/-- End-to-end for arbitrary higher-order cohesive submodular objectives. -/
theorem anchorTree_cohesive_correct {n : ℕ} (f : SetN n → ℝ) (_hfsub : IsSubmodular f)
    (hf : f ∅ = 0) (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (ha : ∀ B ∈ P, ∃ lam, AnchorSeparated (pairScore f) B lam)
    (hc : ∀ B ∈ P, CohesiveBlock f B) :
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  exact anchorTree_of_rounding f hf k hp hk ha (fun B hB => cohesive_rounding (hc B hB))

/-- End-to-end for the weighted-cut specialization. -/
theorem anchorTree_correct {n : ℕ} {a : Fin n → ℝ} {w : Fin n → Fin n → ℝ}
    (hs : ∀ i j, w i j = w j i) (k : ℕ) {P : Blocks n}
    (hp : IsBlockPartition P univ) (hk : P.card ≤ k)
    (hB : ∀ B ∈ P, ∃ lam, AnchorSeparated w B lam ∧ BlockStable a w B lam) :
    let f := pairEnergy a w
    let out := evalTree (anchorTree n k) f
    (∀ S, f out.1 ≤ f S) ∧ out.2 ≤ n + P.card * (n - 1) + 2 ^ P.card := by
  have hf : pairEnergy a w ∅ = 0 := by simp [pairEnergy, unarySum, cutSum]
  apply anchorTree_of_rounding _ hf k hp hk
  · intro B hBP
    obtain ⟨lam, hl, _⟩ := hB B hBP
    exact ⟨lam, graph_separation_of_pairScore hs hl⟩
  · intro B hBP S
    obtain ⟨lam, _, hstable⟩ := hB B hBP
    exact one_block_rounding hs hstable S

end SFM
