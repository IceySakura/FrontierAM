import Theory.Core

open Finset Matrix

namespace HSSApprox

noncomputable section

-- The depth is m+1. Address each consecutive k-lane group by a site.
abbrev Group (m : ℕ) := Fin (2 ^ (m+2))
abbrev Edge (m : ℕ) := Unit ⊕ Fin (2*m+1)
abbrev Index (m k : ℕ) := Sites (Group m) k

def half (m : ℕ) : ℕ := 2 ^ (m+1)
def anchor {m : ℕ} : Edge m := Sum.inl ()

lemma two_pow_strict {a b : ℕ} (h : a < b) : (2 : ℕ)^a < 2^b :=
  Nat.pow_lt_pow_right (by decide) h

lemma two_pow_mono {a b : ℕ} (h : a ≤ b) : (2 : ℕ)^a ≤ 2^b :=
  Nat.pow_le_pow_right (by decide) h

lemma pow_factor {a b : ℕ} (h : b ≤ a) : (2 : ℕ)^a = 2^b * 2^(a-b) := by
  rw [← pow_add]
  congr 1
  omega

lemma div_pow_low {a d : ℕ} (h : a < d) : (2 : ℕ)^a / 2^d = 0 :=
  Nat.div_eq_of_lt (two_pow_strict h)

lemma div_pow_high {a d : ℕ} (h : d ≤ a) : (2 : ℕ)^a / 2^d = 2^(a-d) :=
  Nat.div_eq_of_eq_mul_left (by positivity) (by rw [mul_comm]; exact pow_factor h)

lemma pow_blocks_strict {j a b : ℕ} (hj : j ≤ a) (hab : a < b) :
    (2 : ℕ)^a / 2^(j+1) < 2^b / 2^(j+1) := by
  by_cases h : a < j+1
  · rw [div_pow_low h, div_pow_high (by omega : j+1 ≤ b)]
    positivity
  · rw [div_pow_high (by omega : j+1 ≤ a), div_pow_high (by omega : j+1 ≤ b)]
    exact two_pow_strict (by omega)

lemma pow_blocks_zero_iff {j a : ℕ} (hj : j ≤ a) :
    (2 : ℕ)^a / 2^(j+1) = 0 ↔ a = j := by
  by_cases h : a = j
  · simp [h, div_pow_low (Nat.lt_succ_self j)]
  · have hh := pow_blocks_strict (j := j) (a := j) (b := a) le_rfl (by omega)
    rw [div_pow_low (Nat.lt_succ_self j)] at hh
    omega

def address (m p : ℕ) : ℕ :=
  if p ≤ m then 2^p else half m + 2^(2*m+1-p)

lemma address_lt_dim {m p : ℕ} (h : p ≤ 2*m+1) : address m p < 2^(m+2) := by
  have he : (2 : ℕ)^(m+2) = half m + half m := by
    simp [half, pow_succ', two_mul]
  by_cases hp : p ≤ m
  · have hlt : (2:ℕ)^p < half m := two_pow_strict (by omega)
    rw [address, if_pos hp, he]
    omega
  · have hlt : (2:ℕ)^(2*m+1-p) < half m := two_pow_strict (by omega)
    rw [address, if_neg hp, he]
    omega

def vertex (m : ℕ) (p : Fin (2*m+2)) : Group m :=
  ⟨address m p, address_lt_dim (by have := p.isLt; omega)⟩

def halfSite (m : ℕ) : Group m :=
  ⟨half m, two_pow_strict (by omega)⟩

def head {m : ℕ} (e : Fin (2*m+1)) : Group m :=
  vertex m ⟨e.val, by have := e.isLt; omega⟩

def next {m : ℕ} (e : Fin (2*m+1)) : Group m :=
  vertex m ⟨e.val+1, by have := e.isLt; omega⟩

def src {m : ℕ} : Edge m → Group m
  | .inl _ => 0
  | .inr e => head e

def dst {m : ℕ} : Edge m → Group m
  | .inl _ => halfSite m
  | .inr e => next e

def siteBlock {m : ℕ} (j : ℕ) (a : Group m) : ℕ := a.val / 2^(j+1)

def blocks (m k : ℕ) (j : ℕ) : Index m k → ℕ := siteBlock j ∘ Prod.fst

def HSS (m k : ℕ) (A : Square (Index m k)) : Prop :=
  ∀ j ≤ m, RankAcross k (blocks m k j) A

def pathEdges (m : ℕ) : Finset (Edge m) :=
  univ.map ⟨Sum.inr, Sum.inr_injective⟩

def timeOf {m : ℕ} : Edge m → ℕ
  | .inl _ => m+1
  | .inr e => if e.val ≤ m then e.val else 2*m-e.val

def live (m j : ℕ) : Finset (Edge m) :=
  univ.filter (fun e => j ≤ timeOf e)

def weights {m : ℕ} (t : ℝ) : Edge m → ℝ
  | .inl _ => 1
  | .inr _ => t

def state (m k j : ℕ) (t : ℝ) : Square (Index m k) :=
  matching k (live m j) src dst (weights t)

def competitor (m k : ℕ) (t : ℝ) : Square (Index m k) :=
  matching k (pathEdges m) src dst (weights t)

def anchorMatrix (m k : ℕ) (t : ℝ) : Square (Index m k) :=
  matching k {anchor} src dst (weights t)

lemma mem_live {m j : ℕ} {e : Edge m} : e ∈ live m j ↔ j ≤ timeOf e :=
  (Finset.mem_filter (s := Finset.univ) (p := fun e : Edge m => j ≤ timeOf e)).trans
    (and_iff_right (Finset.mem_univ e))

lemma live_anchor {m j : ℕ} (h : j ≤ m+1) : anchor ∈ live m j := by
  exact mem_live.mpr h

lemma live_path {m j : ℕ} (hj : j ≤ m+1) (e : Fin (2*m+1)) :
    Sum.inr e ∈ live m j ↔ j ≤ e.val ∧ e.val + j ≤ 2*m := by
  have hbound := e.isLt
  rw [mem_live]
  change (j ≤ if e.val ≤ m then e.val else 2*m-e.val) ↔ _
  split <;> omega

lemma live_next_subset (m j : ℕ) : live m (j+1) ⊆ live m j := by
  intro e he
  simp only [mem_live] at he ⊢
  omega

lemma live_start (m : ℕ) : live m 0 = {anchor} ∪ pathEdges m := by
  ext e
  cases e with
  | inl u => cases u; simp [anchor, mem_live, pathEdges]
  | inr a => simp [anchor, mem_live, pathEdges]

lemma live_end (m : ℕ) : live m (m+1) = {anchor} := by
  ext e
  cases e with
  | inl u => cases u; simp [anchor, mem_live, timeOf]
  | inr x =>
    rw [live_path (by omega)]
    simp only [anchor, mem_singleton, reduceCtorEq, iff_false]
    omega

lemma half_mul {m j : ℕ} (hj : j ≤ m) : half m = 2^(j+1) * 2^(m-j) := by
  rw [half, ← pow_add]
  congr 1
  omega

lemma block_half_val {m j : ℕ} (hj : j ≤ m) :
    (half m) / 2^(j+1) = 2^(m-j) :=
  Nat.div_eq_of_eq_mul_left (by positivity) (by rw [mul_comm]; exact half_mul hj)

lemma shift_block {m j x : ℕ} (hj : j ≤ m) :
    (half m + x) / 2^(j+1) = half m / 2^(j+1) + x / 2^(j+1) := by
  have he := half_mul hj
  rw [block_half_val hj, he, add_comm, Nat.add_mul_div_left _ _ (by positivity)]
  exact Nat.add_comm _ _

lemma block_lt_half {m j x : ℕ} (hj : j ≤ m) :
    x / 2^(j+1) < half m / 2^(j+1) ↔ x < half m := by
  rw [block_half_val hj, Nat.div_lt_iff_lt_mul (by positivity), mul_comm, ← half_mul hj]

lemma address_left {m p : ℕ} (hp : p ≤ m) : address m p < half m := by
  rw [address, if_pos hp, half]
  exact two_pow_strict (by omega)

lemma address_right {m p : ℕ} (hp : m < p) : half m ≤ address m p := by
  simp [address, if_neg (by omega : ¬p ≤ m)]

lemma address_pos (m p : ℕ) : 0 < address m p := by
  unfold address
  split <;> positivity

lemma address_ne_half (m p : ℕ) : address m p ≠ half m := by
  by_cases hp : p ≤ m
  · exact (address_left hp).ne
  · rw [address, if_neg hp]
    have h : 0 < (2:ℕ)^(2*m+1-p) := by positivity
    omega

lemma node_side {m j p : ℕ} (hj : j ≤ m) :
    address m p / 2^(j+1) < half m / 2^(j+1) ↔ p ≤ m := by
  rw [block_lt_half hj]
  constructor
  · intro h
    by_contra! hp
    exact (not_lt_of_ge (address_right hp)) h
  · exact address_left

lemma address_node_interval {m j a b c : ℕ} (hj : j ≤ m) (hab : a ≤ b) (hbc : b ≤ c)
    (he : address m a / 2^(j+1) = address m c / 2^(j+1)) :
    address m b / 2^(j+1) = address m a / 2^(j+1) := by
  by_cases h : a ≤ m
  · have hc : c ≤ m := (node_side hj).mp (he ▸ (node_side hj).mpr h)
    have hb : b ≤ m := hbc.trans hc
    simp only [address, if_pos h, if_pos hc, if_pos hb] at he ⊢
    have l := Nat.div_le_div_right (c := (2:ℕ)^(j+1)) (two_pow_mono hab)
    have r := Nat.div_le_div_right (c := (2:ℕ)^(j+1)) (two_pow_mono hbc)
    omega
  · have hb : ¬ b ≤ m := by omega
    have hc : ¬ c ≤ m := by omega
    simp only [address, if_neg h, if_neg hb, if_neg hc, shift_block hj] at he ⊢
    have l := Nat.div_le_div_right (c := (2:ℕ)^(j+1))
      (two_pow_mono (a := 2*m+1-b) (b := 2*m+1-a) (by omega))
    have r := Nat.div_le_div_right (c := (2:ℕ)^(j+1))
      (two_pow_mono (a := 2*m+1-c) (b := 2*m+1-b) (by omega))
    omega

lemma live_node_injective {m j p q : ℕ} (hj : j ≤ m)
    (hp : j ≤ p ∧ p+j ≤ 2*m+1) (hq : j ≤ q ∧ q+j ≤ 2*m+1)
    (he : address m p / 2^(j+1) = address m q / 2^(j+1)) : p = q := by
  have hside : p ≤ m ↔ q ≤ m := by
    rw [← node_side (p := p) hj, ← node_side (p := q) hj, he]
  by_cases h : p ≤ m
  · have hh := hside.mp h
    simp only [address, if_pos h, if_pos hh] at he
    by_contra hne
    rcases lt_or_gt_of_ne hne with hl | hl
    · exact (pow_blocks_strict hp.1 hl).ne he
    · exact (pow_blocks_strict hq.1 hl).ne he.symm
  · have hh : ¬q ≤ m := fun z => h (hside.mpr z)
    simp only [address, if_neg h, if_neg hh, shift_block hj] at he
    have hp' : j ≤ 2*m+1-p := by omega
    have hq' : j ≤ 2*m+1-q := by omega
    by_contra hne
    rcases lt_or_gt_of_ne hne with hl | hl
    · have hlt : 2*m+1-q < 2*m+1-p := by omega
      have hn := pow_blocks_strict hq' hlt
      omega
    · have hlt : 2*m+1-p < 2*m+1-q := by omega
      have hn := pow_blocks_strict hp' hlt
      omega

lemma vertex_injective (m : ℕ) : Function.Injective (vertex m) := by
  intro p q he
  apply Fin.ext
  have hp := p.isLt
  have hq := q.isLt
  have hh := congrArg (siteBlock (m := m) 0) he
  exact live_node_injective (j := 0) (by omega) (by omega) (by omega) hh

lemma src_injective (m : ℕ) : Function.Injective (src (m := m)) := by
  intro e f he
  cases e with
  | inl u =>
    cases f with
    | inl v => cases u; cases v; rfl
    | inr q =>
      have hz : 0 = address m q.val := congrArg Fin.val he
      have hp := address_pos m q.val
      omega
  | inr p =>
    cases f with
    | inl u =>
      have hz : address m p.val = 0 := congrArg Fin.val he
      have hp := address_pos m p.val
      omega
    | inr q =>
      congr 1
      exact Fin.ext (congrArg (fun q : Fin (2*m+2) => q.val) (vertex_injective m he))

lemma dst_injective (m : ℕ) : Function.Injective (dst (m := m)) := by
  intro e f he
  cases e with
  | inl u =>
    cases f with
    | inl v => cases u; cases v; rfl
    | inr q => exact (address_ne_half m (q.val+1) (congrArg Fin.val he).symm).elim
  | inr p =>
    cases f with
    | inl u => exact (address_ne_half m (p.val+1) (congrArg Fin.val he)).elim
    | inr q =>
      congr 1
      have heq : p.val+1 = q.val+1 := congrArg Fin.val (vertex_injective m he)
      exact Fin.ext (by omega)

lemma leftmost_live {m j p : ℕ} (hj : j ≤ m) (hp : j ≤ p) :
    address m p / 2^(j+1) = 0 ↔ p = j := by
  by_cases hs : p ≤ m
  · simpa only [address, ite_eq_left hs] using pow_blocks_zero_iff hp
  · have hn := mt (node_side hj (p := p)).mp hs
    have hpos : 0 < half m / 2^(j+1) := by rw [block_half_val hj]; positivity
    have hne : address m p / 2^(j+1) ≠ 0 := by omega
    have hpj : p ≠ j := by omega
    simp [hne, hpj]

lemma rightmost_live {m j p : ℕ} (hj : j ≤ m) (hp : p+j ≤ 2*m+1) :
    address m p / 2^(j+1) = half m / 2^(j+1) ↔ p+j = 2*m+1 := by
  by_cases hs : p ≤ m
  · have hn := ((node_side hj (p := p)).mpr hs).ne
    have hne : p+j ≠ 2*m+1 := by omega
    simp [hn, hne]
  · rw [address, ite_eq_right hs, shift_block hj]
    rw [Nat.add_eq_left, pow_blocks_zero_iff (by omega : j ≤ 2*m+1-p)]
    omega

def rowLose {m j : ℕ} (hj : j ≤ m) : Edge m :=
  Sum.inr ⟨j, by omega⟩

def colLose {m j : ℕ} (hj : j ≤ m) : Edge m :=
  Sum.inr ⟨2*m-j, by omega⟩

def rowKeep {m j : ℕ} (hj : j ≤ m) : Finset (Edge m) := (live m j).erase (rowLose hj)
def colKeep {m j : ℕ} (hj : j ≤ m) : Finset (Edge m) := (live m j).erase (colLose hj)

lemma anchor_blocks {m j : ℕ} (hj : j ≤ m) :
    siteBlock j (src (anchor (m := m))) = 0 ∧
    siteBlock j (dst (anchor (m := m))) = half m / 2^(j+1) := by
  unfold anchor src dst siteBlock
  simp [halfSite]

lemma row_competition {m j : ℕ} (hj : j ≤ m) (e : Fin (2*m+1))
    (he : Sum.inr e ∈ live m j) :
    siteBlock j (src (Sum.inr e : Edge m)) = siteBlock j (src (anchor (m := m))) ↔
    Sum.inr e = rowLose hj := by
  rw [(anchor_blocks hj).1]
  change address m e.val / 2^(j+1) = 0 ↔ _
  rw [leftmost_live hj ((live_path (by omega) e).mp he).1]
  simp [rowLose, Fin.ext_iff]

lemma col_competition {m j : ℕ} (hj : j ≤ m) (e : Fin (2*m+1))
    (he : Sum.inr e ∈ live m j) :
    siteBlock j (dst (Sum.inr e : Edge m)) = siteBlock j (dst (anchor (m := m))) ↔
    Sum.inr e = colLose hj := by
  rw [(anchor_blocks hj).2]
  change address m (e.val+1) / 2^(j+1) = half m / 2^(j+1) ↔ _
  have hr := ((live_path (by omega) e).mp he).2
  rw [rightmost_live hj (by omega)]
  simp only [colLose, Sum.inr.injEq, Fin.ext_iff]
  omega

lemma rowLose_live {m j : ℕ} (hj : j ≤ m) : rowLose hj ∈ live m j := by
  unfold rowLose
  apply (live_path (by omega) _).mpr
  dsimp
  omega

lemma colLose_live {m j : ℕ} (hj : j ≤ m) : colLose hj ∈ live m j := by
  unfold colLose
  apply (live_path (by omega) _).mpr
  dsimp
  omega

lemma rowKeep_uniq {m j : ℕ} (hj : j ≤ m) :
    ∀ e ∈ rowKeep hj, ∀ f ∈ rowKeep hj,
      siteBlock j (src e) = siteBlock j (src f) → e = f := by
  intro e he f hf h
  have ⟨heL, heM⟩ := Finset.mem_erase.mp he
  have ⟨hfL, hfM⟩ := Finset.mem_erase.mp hf
  cases e with
  | inl e =>
    cases e
    cases f with
    | inl f => cases f; rfl
    | inr f => exact (hfL ((row_competition hj f hfM).mp h.symm)).elim
  | inr e =>
    cases f with
    | inl f =>
      cases f
      exact (heL ((row_competition hj e heM).mp h)).elim
    | inr f =>
      have he' := (live_path (by omega) e).mp heM
      have hf' := (live_path (by omega) f).mp hfM
      exact congrArg Sum.inr (Fin.ext (live_node_injective hj
        ⟨he'.1, by omega⟩ ⟨hf'.1, by omega⟩ h))

lemma colKeep_uniq {m j : ℕ} (hj : j ≤ m) :
    ∀ e ∈ colKeep hj, ∀ f ∈ colKeep hj,
      siteBlock j (dst e) = siteBlock j (dst f) → e = f := by
  intro e he f hf h
  have ⟨heL, heM⟩ := Finset.mem_erase.mp he
  have ⟨hfL, hfM⟩ := Finset.mem_erase.mp hf
  cases e with
  | inl e =>
    cases e
    cases f with
    | inl f => cases f; rfl
    | inr f => exact (hfL ((col_competition hj f hfM).mp h.symm)).elim
  | inr e =>
    cases f with
    | inl f =>
      cases f
      exact (heL ((col_competition hj e heM).mp h)).elim
    | inr f =>
      have he' := (live_path (by omega) e).mp heM
      have hf' := (live_path (by omega) f).mp hfM
      have hh : e.val+1 = f.val+1 :=
        live_node_injective hj ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ h
      exact congrArg Sum.inr (Fin.ext (by omega))

lemma keep_intersection {m j : ℕ} (hj : j ≤ m) :
    rowKeep hj ∩ colKeep hj = live m (j+1) := by
  ext e
  simp only [mem_inter, rowKeep, colKeep, mem_erase]
  cases e with
  | inl u =>
    cases u
    simp [rowLose, colLose, mem_live, timeOf, show j ≤ m+1 by omega,
      show j+1 ≤ m+1 by omega]
  | inr e =>
    have he := e.isLt
    have hr : (Sum.inr e : Edge m) ≠ rowLose hj ↔ e.val ≠ j := by
      simp [rowLose, Fin.ext_iff]
    have hc : (Sum.inr e : Edge m) ≠ colLose hj ↔ e.val ≠ 2*m-j := by
      simp [colLose, Fin.ext_iff]
    simp only [live_path (show j ≤ m+1 by omega) e,
      live_path (show j+1 ≤ m+1 by omega) e, hr, hc]
    omega

lemma live_across {m j : ℕ} (hj : j ≤ m) (e : Edge m) (he : e ∈ live m j) :
    siteBlock j (src e) ≠ siteBlock j (dst e) := by
  cases e with
  | inl u =>
    cases u
    change siteBlock j (src (anchor (m := m))) ≠ siteBlock j (dst (anchor (m := m)))
    rw [(anchor_blocks hj).1, (anchor_blocks hj).2, block_half_val hj]
    positivity
  | inr e =>
    have hp := (live_path (by omega) e).mp he
    intro eq
    have h : e.val = e.val+1 :=
      live_node_injective hj ⟨hp.1, by omega⟩ ⟨by omega, by omega⟩ eq
    omega

end

end HSSApprox
