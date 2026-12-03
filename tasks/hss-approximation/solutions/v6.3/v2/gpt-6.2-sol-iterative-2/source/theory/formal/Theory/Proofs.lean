import Theory.GaussianAux

open scoped BigOperators Matrix ENNReal NNReal
open MeasureTheory ProbabilityTheory Classical Set

namespace HSSApprox
set_option backward.isDefEq.respectTransparency false

private theorem dd_two (x y : Row 2) : dd x y = x 0 * y 0 + x 1 * y 1 := by
  simp [dd, Fin.sum_univ_two]

private theorem dd_comm {s} (x y : Row s) : dd x y = dd y x := by
  unfold dd
  simp_rw [mul_comm]

private theorem dd_nonneg {s} (x : Row s) : 0 ≤ dd x x := by
  apply Finset.sum_nonneg
  exact fun i _ => mul_self_nonneg (x i)

private theorem dd_pos {s} (x : Row s) {i : Fin s} (h : x i ≠ 0) : 0 < dd x x := by
  apply lt_of_lt_of_le (b := x i * x i)
  · exact mul_self_pos.mpr h
  · exact Finset.single_le_sum (fun j _ => mul_self_nonneg (x j)) (Finset.mem_univ i)

private theorem coord_zero : (coord 0 : Row 2) = pair 1 0 := by
  ext i
  fin_cases i <;> rfl

@[simp] private theorem rows_zero {s} (a b : Row s) : rows a b 0 = a := rfl

@[simp] private theorem rows_one {s} (a b : Row s) : rows a b 1 = b := rfl

private theorem colMul_rows {s} (a b p : Row s) :
    colMul (rows a b) p = pair (dd a p) (dd b p) := by
  ext i
  fin_cases i <;> simp [colMul, rows, pair]

private theorem dd_scale {s} (c : ℝ) (a b : Row s) :
    dd (fun i => c * a i) b = c * dd a b := by
  simp only [dd, Finset.mul_sum, mul_assoc]

theorem basis_unit (x : Row 2) : dd (basis x) (basis x) = 1 := by
  by_cases hx : x 1 = 0
  · simp [basis, hx, coord_zero, dd_two, pair]
  · have hp := dd_pos x hx
    have hs := Real.sq_sqrt hp.le
    have hn : Real.sqrt (dd x x) ≠ 0 := (Real.sqrt_pos.2 hp).ne'
    let r := Real.sqrt (dd x x)
    have he : dd x x = x 0 ^ 2 + x 1 ^ 2 := by rw [dd_two]; ring
    simp only [basis, ite_eq_right hx]
    change dd (fun i => x i / r) (fun i => x i / r) = 1
    rw [dd_two]
    have hr : r ^ 2 = x 0 ^ 2 + x 1 ^ 2 := hs.trans he
    field_simp [show r ≠ 0 from hn]
    nlinarith only [hr]

private theorem rowMul_matrix {s} (u : Row 2) (X : Probe s) :
    rowMul u X = Matrix.vecMul u X := by
  ext i
  simp [rowMul, Matrix.vecMul, dotProduct, Fin.sum_univ_two]

private theorem colMul_matrix {s} (X : Probe s) (p : Row s) :
    colMul X p = X *ᵥ p := rfl

private theorem dd_matrix {s} (a b : Row s) : dd a b = a ⬝ᵥ b := rfl

theorem eliminate_null_response {s} (select : Probe s → Row s) (hselect : unitNull select)
    (X : InNode s) :
    dd (eliminate select X).omega (select X.omega) = 0 ∧
    dd (eliminate select X).y (select X.omega) =
      dd (eliminate select X).u (colMul X.y (select X.omega)) := by
  have hn := (hselect X.omega).2
  rw [colMul_matrix] at hn
  constructor
  · unfold eliminate
    dsimp
    rw [dd_matrix, rowMul_matrix, ← Matrix.dotProduct_mulVec, hn, dotProduct_zero]
  · unfold eliminate
    dsimp
    rw [rowMul_matrix, dd_matrix, ← Matrix.dotProduct_mulVec, Matrix.sub_mulVec,
      ← Matrix.mulVec_mulVec, hn, Matrix.mulVec_zero, sub_zero, ← colMul_matrix, ← dd_matrix]

theorem eliminate_zero_transpose {s} (select : Probe s → Row s)
    (X : InNode s) (hz : X.z = 0) :
    (eliminate select X).v = coord 0 ∧
    (eliminate select X).y = rowMul (eliminate select X).u X.y := by
  have hnorm := basis_unit (colMul X.y (select X.omega))
  unfold eliminate
  dsimp
  rw [hz]
  constructor
  · simp [colMul, dd, basis]
  · have hproj :
        (basis (colMul X.y (select X.omega))) ᵥ*
          (1 - Matrix.vecMulVec (basis (colMul X.y (select X.omega)))
            (basis (colMul X.y (select X.omega)))) = 0 := by
      rw [Matrix.vecMul_sub, Matrix.vecMul_one, Matrix.vecMul_vecMulVec, ← dd_matrix,
        hnorm, one_smul, sub_self]
    simp only [rowMul_matrix, Matrix.vecMul_sub, ← Matrix.vecMul_vecMul, hproj,
      Matrix.zero_vecMul, sub_zero, Matrix.mul_zero, Matrix.zero_mul, Matrix.transpose_zero, add_zero]

private theorem one_sub_axis_rows {s} (r : Row s) :
    (1 - Matrix.vecMulVec (coord 0) (coord 0)) * rows r 0 = (0 : Probe s) := by
  apply Matrix.ext
  intro i j
  rw [Matrix.mul_apply, Fin.sum_univ_two]
  fin_cases i <;>
    simp [Matrix.one_apply, Matrix.vecMulVec_apply, coord]

theorem eliminate_axial {s} (select : Probe s → Row s) (X : InNode s)
    (hy : X.y = rows (X.y 0) 0) (hz : X.z = rows (X.z 0) 0) :
    (eliminate select X).u = coord 0 ∧ (eliminate select X).v = coord 0 ∧
    (eliminate select X).diagonal = 0 ∧
    (eliminate select X).omega = X.omega 0 ∧ (eliminate select X).psi = X.psi 0 ∧
    (eliminate select X).y = X.y 0 ∧ (eliminate select X).z = X.z 0 := by
  have hb (Y : Probe s) (hY : Y = rows (Y 0) 0) (p : Row s) :
      basis (colMul Y p) = coord 0 := by
    simp only [basis]
    rw [if_pos]
    conv_lhs => rw [hY]
    simp [colMul, rows, dd]
  have hu := hb _ hy (select X.omega)
  have hv := hb _ hz (select X.psi)
  have ha (Y : Probe s) (hY : Y = rows (Y 0) 0) :
      (1 - Matrix.vecMulVec (coord 0) (coord 0)) * Y = (0 : Probe s) := by
    conv_lhs => rw [hY]
    exact one_sub_axis_rows _
  unfold eliminate
  dsimp
  rw [hu, hv, ha _ hy, ha _ hz]
  have hfirst (Y : Probe s) : rowMul (coord 0) Y = Y 0 := by
    funext j
    simp [rowMul, coord]
  simp [hfirst]

private theorem error_two (η a b c d : ℝ) (hη : 0 ≤ η) (hη₁ : η ≤ 1)
    (hd : a * d - b * c = 0) :
    η ^ 2 ≤ (1 - a) ^ 2 + b ^ 2 + (c ^ 2 + (η - d) ^ 2) := by
  have hηsq : η ^ 2 ≤ 1 := by nlinarith [sq_nonneg η]
  by_cases h : a = 0 ∧ b = 0
  · rcases h with ⟨rfl, rfl⟩
    nlinarith [sq_nonneg c, sq_nonneg (η - d)]
  · have hp : 0 < a ^ 2 + b ^ 2 := by
      rcases not_and_or.mp h with ha | hb
      · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero ha) (sq_nonneg b)
      · exact add_pos_of_nonneg_of_pos (sq_nonneg a) (sq_pos_of_ne_zero hb)
    have hrow : (-c) * (-b) + (η - d) * a = η * a := by linarith
    have hrow' : (1 - a) * (-b) + (-b) * a = -b := by ring
    have hcs := sq_nonneg ((1 - a) * a - (-b) * (-b))
    have hcs' := sq_nonneg ((-c) * a - (η - d) * (-b))
    have hr :
        ((-b) ^ 2 + (η * a) ^ 2) ≤
          ((1 - a) ^ 2 + b ^ 2 + (c ^ 2 + (η - d) ^ 2)) * (a ^ 2 + b ^ 2) := by
      rw [← hrow', ← hrow]
      nlinarith only [hcs, hcs']
    apply le_of_mul_le_mul_right _ hp
    calc
      η ^ 2 * (a ^ 2 + b ^ 2) ≤ (-b) ^ 2 + (η * a) ^ 2 := by
        nlinarith only [mul_nonneg (sub_nonneg.mpr hηsq) (sq_nonneg b)]
      _ ≤ _ := hr

private theorem sum_restrict {α β : Type*} [Fintype α] [Fintype β]
    (u : α → β) (e : β → ℝ) (hu : Function.Injective u) (he : ∀ i, 0 ≤ e i) :
    (∑ i : α, e (u i)) ≤ ∑ j : β, e j := by
  classical
  rw [← Finset.sum_image (f := e) (g := u) hu.injOn]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ => he j)

private theorem maps_le_frob {ι κ ι' κ' : Type*}
    [Fintype ι] [Fintype κ] [Fintype ι'] [Fintype κ']
    (A : Matrix ι κ ℝ) (f : ι' → ι) (g : κ' → κ)
    (hf : Function.Injective f) (hg : Function.Injective g) :
    frobSq (A.submatrix f g) ≤ frobSq A := by
  unfold frobSq
  calc
    (∑ i : ι', ∑ j : κ', (A (f i) (g j)) ^ 2) ≤
        ∑ i : ι', ∑ j : κ, (A (f i) j) ^ 2 := by
      apply Finset.sum_le_sum
      intro i _
      exact sum_restrict g (fun j => A (f i) j ^ 2) hg (fun j => sq_nonneg _)
    _ ≤ _ := sum_restrict f (fun i => ∑ j, A i j ^ 2) hf
      (fun i => Finset.sum_nonneg (fun j _ => sq_nonneg _))

private theorem rank_base (L : ℕ) : hss (input L 0) := by
  intro l j _ _ _
  simp only [input, zero_smul, add_zero]
  exact ⟨Matrix.rank_vecMulVec_le _ _, Matrix.rank_vecMulVec_le _ _⟩

private theorem norm_coord {n : ℕ} {j : ℕ} (hj : j < n) :
    dd (coord j : Row n) (coord j) = 1 := by
  simp only [dd, coord]
  let f : Fin n := ⟨j, hj⟩
  have heq (i : Fin n) : i.val = j ↔ i = f := by
    rw [Fin.ext_iff]
  simp [heq]

private theorem vecMulVec_frob {n m : ℕ} (x : Row n) (y : Row m) (a : ℝ) :
    frobSq (a • Matrix.vecMulVec x y) = a^2 * dd x x * dd y y := by
  unfold frobSq dd
  simp only [Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, mul_pow,
    ← Finset.mul_sum, ← Finset.sum_mul]
  -- Gather the factors that do not depend on the summed index.
  simp only [Finset.mul_sum, Finset.sum_mul]
  congr 1
  ext i
  congr 1
  ext j
  ring

theorem opt_input (L : ℕ) (hL : 2 ≤ L) (η : ℝ) (hη : 0 ≤ η) (hη₁ : η ≤ 1) :
    optSq (input L η) = η ^ 2 := by
  classical
  have size : 4 ≤ 2 ^ (L + 1) * 1 := by
    simpa using (Nat.pow_le_pow_right (n := 2) (by decide) (show 2 ≤ L + 1 by omega))
  have herr : frobSq (input L η - input L 0) = η ^ 2 := by
    have hd : input L η - input L 0 =
        η • Matrix.vecMulVec (coord 1 : Index L 1 → ℝ) (coord 3) := by
      simp [input]
    rw [hd, vecMulVec_frob, norm_coord (by omega), norm_coord (by omega)]
    ring
  have hmem : η ^ 2 ∈ {e : ℝ | ∃ B : Square L 1, hss B ∧ e = frobSq (input L η - B)} :=
    ⟨input L 0, rank_base L, herr.symm⟩
  have hlo : ∀ B : Square L 1, hss B → η ^ 2 ≤ frobSq (input L η - B) := by
    intro B hB
    let f : Fin 2 → Index L 1 := fun i => ⟨i, by have := i.isLt; omega⟩
    let g : Fin 2 → Index L 1 := fun i => ⟨i + 2, by have := i.isLt; omega⟩
    have hf : Function.Injective f := by
      intro i j h
      exact Fin.ext (congrArg (fun x : Index L 1 => x.val) h)
    have hg : Function.Injective g := by
      intro i j h
      have := congrArg Fin.val h
      apply Fin.ext
      change i.val + 2 = j.val + 2 at this
      omega
    let I := dyadic L 1 L 0
    have hj : 0 < 2 ^ L := pow_pos (by decide) _
    have hS := (hB L 0 (by omega) le_rfl hj).1
    change ((B.submatrix (fun i : I => i.val) (fun j : {t : Index L 1 // t ∉ I} => j.val)).rank ≤ 1) at hS
    have hfI (i : Fin 2) : f i ∈ I := by
      have hk : L + 1 - L = 1 := by omega
      have hi : i.val ≤ 1 := by have := i.isLt; omega
      simp [I, f, dyadic, hk, hi]
    have hgI (i : Fin 2) : g i ∉ I := by
      have hk : L + 1 - L = 1 := by omega
      simp [I, g, dyadic, hk]
    have hr : (B.submatrix f g).rank ≤ 1 :=
      (Matrix.rank_submatrix_le
        (B.submatrix (fun i : I => i.val) (fun j : {t : Index L 1 // t ∉ I} => j.val))
        (fun i => ⟨f i, hfI i⟩) (fun i => ⟨g i, hgI i⟩)).trans hS
    have hd : (B.submatrix f g).det = 0 := by
      by_contra hn
      rw [Matrix.rank_of_det_ne_zero hn, Fintype.card_fin] at hr
      omega
    rw [Matrix.det_fin_two] at hd
    have hsmall := error_two η (B (f 0) (g 0)) (B (f 0) (g 1))
      (B (f 1) (g 0)) (B (f 1) (g 1)) hη hη₁ hd
    apply le_trans _ (maps_le_frob (input L η - B) f g hf hg)
    simpa [frobSq, Fin.sum_univ_two, input, coord, f, g, sub_eq_add_neg, Matrix.submatrix_apply,
      Matrix.vecMulVec] using hsmall
  have hb : BddBelow {e : ℝ | ∃ B : Square L 1, hss B ∧ e = frobSq (input L η - B)} := by
    refine ⟨η ^ 2, ?_⟩
    rintro _ ⟨B, hB, rfl⟩
    exact hlo B hB
  apply le_antisymm (csInf_le hb hmem) (le_csInf ⟨_, hmem⟩ ?_)
  rintro _ ⟨B, hB, rfl⟩
  exact hlo B hB

private theorem dd_sub {s} (a b z : Row s) :
    dd (fun i => a i - b i) z = dd a z - dd b z := by
  simp only [dd, sub_mul, Finset.sum_sub_distrib]

private theorem dd_add {s} (a b z : Row s) :
    dd (fun i => a i + b i) z = dd a z + dd b z := by
  simp only [dd, add_mul, Finset.sum_add_distrib]

private theorem dd_add_r {s} (z a b : Row s) :
    dd z (fun i => a i + b i) = dd z a + dd z b := by
  rw [dd_comm, dd_add, dd_comm a, dd_comm b]

private theorem dd_scale_r {s} (c : ℝ) (z a : Row s) :
    dd z (fun i => c * a i) = c * dd z a := by
  rw [dd_comm, dd_scale, dd_comm a]

private theorem dd_rowMul {s} (u : Row 2) (X : Probe s) (p : Row s) :
    dd (rowMul u X) p = u 0 * dd (X 0) p + u 1 * dd (X 1) p := by
  change dd (fun j => u 0 * X 0 j + u 1 * X 1 j) p = _
  exact (dd_add (fun j => u 0 * X 0 j) (fun j => u 1 * X 1 j) p).trans
    (congrArg₂ (· + ·) (dd_scale _ (X 0) p) (dd_scale _ (X 1) p))

private theorem basis_large_first (x : Row 2) (h : |x 1| ≤ |x 0|) :
    1 / 2 ≤ |basis x 0| := by
  by_cases hx : x 1 = 0
  · simp [basis, hx, coord]
    norm_num
  · have hp := dd_pos x hx
    have hs : Real.sqrt (dd x x) ^ 2 = x 0 ^ 2 + x 1 ^ 2 := by
      rw [Real.sq_sqrt hp.le, dd_two]
      ring
    have hh := sq_le_sq.mpr (show |x 1| ≤ |x 0| from h)
    have hn : 0 < Real.sqrt (dd x x) := Real.sqrt_pos.2 hp
    have hbound : Real.sqrt (dd x x) ≤ 2 * |x 0| := by
      rw [← abs_of_nonneg hn.le, ← abs_of_nonneg (show (0 : ℝ) ≤ 2 * |x 0| by positivity)]
      apply sq_le_sq.mp
      rw [mul_pow, sq_abs]
      nlinarith only [hs, hh, sq_nonneg (x 0)]
    rw [basis, ite_eq_right hx, abs_div, abs_of_nonneg hn.le, le_div_iff₀ hn]
    linarith

private theorem basis_second_le (x : Row 2) : |basis x 1| ≤ 1 := by
  have h := basis_unit x
  rw [dd_two] at h
  apply abs_le_of_sq_le_sq _ (by norm_num)
  nlinarith only [h, sq_nonneg (basis x 0)]

private theorem basis_dot_large (x : Row 2) : |x 0| ≤ |dd (basis x) x| := by
  by_cases hx : x 1 = 0
  · simp [basis, hx, dd_two, coord]
  · have hp := dd_pos x hx
    have hn := Real.sqrt_pos.2 hp
    let r := Real.sqrt (dd x x)
    have hr : r ^ 2 = dd x x := Real.sq_sqrt hp.le
    have he : dd (basis x) x = r := by
      rw [basis, ite_eq_right hx, dd_two]
      change x 0 / r * x 0 + x 1 / r * x 1 = r
      field_simp [show r ≠ 0 from hn.ne']
      rw [dd_two] at hr
      nlinarith only [hr]
    rw [he, abs_of_nonneg hn.le]
    apply le_of_sq_le_sq _ hn.le
    rw [sq_abs, hr, dd_two]
    nlinarith only [sq_nonneg (x 1)]

theorem packet_discrepancy {s} (select : Probe s → Row s) (hn : unitNull select)
    (η : ℝ) (hη : 0 ≤ η) (hη₁ : η ≤ 1/128)
    (XI XJ WI WJ : Probe s) (hg : goodForward select η XI XJ WI WJ) :
    let P := packet select η XI XJ WI WJ
    ∃ p : Row s, dd p p = 1 ∧ dd P.omega p = 0 ∧ 1 / 32 ≤ |dd P.y p| := by
  let leaves := leafInputs η XI XJ WI WJ
  let I := eliminate select leaves.1
  let J := eliminate select leaves.2
  let X := stack I J
  let p := select X.omega
  change ∃ p, dd p p = 1 ∧ dd (eliminate select X).omega p = 0 ∧
    1 / 32 ≤ |dd (eliminate select X).y p|
  change (1/8 ≤ |dd (XJ 0) (select XI)| ∧ 1/8 ≤ |dd (XJ 0) p| ∧
    |dd (XJ 1) (select XI)| ≤ 4 ∧ |dd (XJ 1) p| ≤ 4) at hg
  obtain ⟨haI, haP, hbI, hbP⟩ := hg
  have hI := eliminate_zero_transpose select leaves.1 rfl
  have hu : 1 / 2 ≤ |I.u 0| := by
    apply basis_large_first
    change |dd (rows (XJ 0) (fun i => η * XJ 1 i) 1) (select XI)| ≤
      |dd (rows (XJ 0) (fun i => η * XJ 1 i) 0) (select XI)|
    rw [rows_zero, rows_one, dd_scale, abs_mul, abs_of_nonneg hη]
    nlinarith [mul_le_mul_of_nonneg_left hbI hη]
  have hsecond : |I.u 1| ≤ 1 := basis_second_le _
  have hy : 1 / 32 ≤ |colMul X.y p 0| := by
    change 1 / 32 ≤ |dd (rows I.y J.y 0) p|
    rw [rows_zero, hI.2, dd_rowMul]
    change 1 / 32 ≤ |I.u 0 * dd (rows (XJ 0) (fun i => η * XJ 1 i) 0) p +
      I.u 1 * dd (rows (XJ 0) (fun i => η * XJ 1 i) 1) p|
    rw [rows_zero, rows_one, dd_scale]
    have hloa : 1 / 16 ≤ |I.u 0 * dd (XJ 0) p| := by
      rw [abs_mul]
      calc
        (1/16 : ℝ) = (1/2) * (1/8) := by norm_num
        _ ≤ _ := mul_le_mul hu haP (by norm_num) (abs_nonneg _)
    have hhib : |I.u 1 * (η * dd (XJ 1) p)| ≤ 1 / 32 := by
      rw [abs_mul, abs_mul, abs_of_nonneg hη]
      calc
        _ ≤ 1 * ((1/128) * 4) := mul_le_mul hsecond
          (mul_le_mul hη₁ hbP (abs_nonneg _) (by norm_num)) (by positivity) (by norm_num)
        _ = _ := by norm_num
    have htri := abs_add_le (I.u 0 * dd (XJ 0) p + I.u 1 * (η * dd (XJ 1) p))
      (-(I.u 1 * (η * dd (XJ 1) p)))
    rw [add_neg_cancel_right, abs_neg] at htri
    linarith
  have hp := eliminate_null_response select hn X
  refine ⟨p, (hn X.omega).1, hp.1, ?_⟩
  rw [hp.2]
  exact hy.trans (basis_dot_large _)

theorem falseBlock_norm (L : ℕ) (hL : 2 ≤ L) {s} (select : Probe s → Row s)
    (η : ℝ) (XI XJ WI WJ : Probe s) (g : Row s) :
    let P := packet select η XI XJ WI WJ
    frobSq (falseBlock L select η XI XJ WI WJ g) = (crossCoeff P.omega P.y g) ^ 2 := by
  have hsize : 4 ≤ 2 ^ L := Nat.pow_le_pow_right (n := 2) (by decide) hL
  simp only [falseBlock, packet]
  rw [vecMulVec_frob, norm_coord (by omega)]
  let I := eliminate select (leafInputs η XI XJ WI WJ).1
  let J := eliminate select (leafInputs η XI XJ WI WJ).2
  let P := eliminate select (stack I J)
  let u : Row (2 ^ L) := fun i =>
    P.u 0 * I.u 0 * coord 0 i + P.u 0 * I.u 1 * coord 1 i +
      P.u 1 * J.u 0 * coord 2 i + P.u 1 * J.u 1 * coord 3 i
  change crossCoeff P.omega P.y g ^ 2 * dd u u * 1 = _
  have hI : dd I.u I.u = 1 := basis_unit _
  have hJ : dd J.u J.u = 1 := basis_unit _
  have hP : dd P.u P.u = 1 := basis_unit _
  rw [dd_two] at hI hJ hP
  have hc {a b : ℕ} (hab : a ≠ b) :
      dd (coord a : Row (2 ^ L)) (coord b) = 0 := by
    simp only [dd, coord]
    apply Finset.sum_eq_zero
    intro i _
    by_cases he : i.val = a
    · simp [he, hab]
    · simp [he]
  have hu : dd u u = 1 := by
    unfold u
    simp only [dd_add, dd_scale, dd_add_r, dd_scale_r]
    simp (disch := omega) only [hc, norm_coord, mul_one, mul_zero, add_zero, zero_add]
    linear_combination (P.u 0)^2 * hI + (P.u 1)^2 * hJ + hP
  rw [hu, mul_one, mul_one]

private theorem dd_reject_apply {s} (h y g : Row s) :
    dd (reject h y) g = dd y g - dd y h / dd h h * dd h g := by
  unfold reject
  rw [dd_sub, dd_scale]

private theorem zero_of_dd_zero {s} (h : Row s) (hz : dd h h = 0) : h = 0 :=
  dotProduct_self_eq_zero.mp hz

private theorem reject_perp {s} (h y : Row s) : dd (reject h y) h = 0 := by
  rw [dd_reject_apply]
  by_cases hh : dd h h = 0
  · have ht : h = 0 := zero_of_dd_zero _ hh
    subst h
    simp [dd]
  · field_simp
    ring

private theorem reject_le {s} (h y : Row s) :
    dd (reject h y) (reject h y) ≤ dd y y := by
  let a := dd y h / dd h h
  have he (i : Fin s) : y i = reject h y i + a * h i := by
    unfold reject a
    ring
  have hn := dd_nonneg h
  let z : Row s := fun i => reject h y i + a * h i
  have hz : y = z := funext he
  calc
    dd (reject h y) (reject h y) ≤ dd (reject h y) (reject h y) + a*a*dd h h :=
      le_add_of_nonneg_right (mul_nonneg (mul_self_nonneg _) hn)
    _ = dd z z := by
      unfold z
      simp [dd_add, dd_add_r, dd_scale, dd_scale_r, reject_perp, dd_comm h (reject h y),
        mul_assoc]
    _ = dd y y := congrArg₂ dd hz.symm hz.symm

private theorem reject_inner {s} (h y g : Row s) :
    dd (reject h y) (reject h g) = dd g (reject h y) := by
  have hz : dd h (reject h y) = 0 := (dd_comm _ _).trans (reject_perp h y)
  rw [dd_comm, dd_reject_apply, hz, mul_zero, sub_zero]

private theorem dd_cauchy {s} (x y : Row s) : dd x y ^ 2 ≤ dd x x * dd y y := by
  simpa only [dd, pow_two] using
    (Finset.sum_mul_sq_le_sq_mul_sq (R := ℝ) Finset.univ x y)

theorem root_risk_lower {s : ℕ} (hs : 0 < s) (h y p : Row s)
    (hp : dd p p = 1) (hhp : dd h p = 0) (hyp : 1/32 ≤ |dd y p|) :
    ENNReal.ofReal (1 / (2^20 * (s : ℝ)^2)) ≤
      ∫⁻ g, ENNReal.ofReal ((crossCoeff h y g) ^ 2) ∂(gaussianRows s) := by
  let d := reject h y
  have hd : dd d p = dd y p := by
    rw [dd_reject_apply, hhp, mul_zero, sub_zero]
  have hcs := dd_cauchy d p
  rw [hp, mul_one, hd] at hcs
  have hdp : (1/32 : ℝ)^2 ≤ dd d d := by
    have ht := sq_le_sq.mpr (show |(1/32 : ℝ)| ≤ |dd y p| by simpa using hyp)
    exact ht.trans hcs
  let l := Real.sqrt (dd d d)
  have hl : 0 < l := Real.sqrt_pos.2 (by nlinarith)
  have hls : l ^ 2 = dd d d := Real.sq_sqrt (dd_nonneg d)
  have hlb : 1/32 ≤ l := le_of_sq_le_sq (hls ▸ hdp) hl.le
  let q : Row s := fun i => l⁻¹ * d i
  have hq' : dd q q = l⁻¹ * (l⁻¹ * dd d d) := by unfold q; rw [dd_scale, dd_scale_r]
  have hq : dd q q = 1 := by
    rw [hq', ← hls]
    field_simp
  let S : Set (Row s) := {g | (1/4 : ℝ) ≤ |dd g q|}
  let T : Set (Row s) := {g | dd g g ≤ 4 * s}
  have hS : MeasurableSet S := measurableSet_le measurable_const (by fun_prop)
  have hT : MeasurableSet T := measurableSet_le (by fun_prop) measurable_const
  have hsmall : gaussianRows s Sᶜ ≤ ENNReal.ofReal (1/2 : ℝ) := by
    have hm := gaussian_small_affine q hq 0 1 (1/4) (by norm_num) (by norm_num)
    have he : Sᶜ = {x : Row s | |dd x q| < 1/4} := by
      ext x
      change ¬ ((1/4 : ℝ) ≤ |dd x q|) ↔ _
      exact not_le
    rw [he]
    convert hm using 1 <;> norm_num
  have htail : gaussianRows s Tᶜ ≤ ENNReal.ofReal (1/4 : ℝ) := by
    have he : Tᶜ = {x : Row s | 4 * s < dd x x} := by
      ext x
      change ¬(dd x x ≤ 4*s) ↔ _
      exact not_le
    rw [he]
    exact gaussian_norm_tail hs
  have hm := probability_compl_lower (gaussianRows s) (hS.inter hT)
    (by norm_num : (0 : ℝ) ≤ (1/2) + 1/4)
    (probability_inter_lower (gaussianRows s) (by norm_num) (by norm_num) hsmall htail)
  have hm' : ENNReal.ofReal (1/4 : ℝ) ≤ gaussianRows s (S ∩ T) := by
    convert hm using 1 <;> norm_num
  let scale : ℝ := (512 * (s : ℝ))⁻¹
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hscale : 0 < scale := by dsimp [scale]; positivity
  have hcoef : ∀ g ∈ S ∩ T, scale ≤ |crossCoeff h y g| := by
    rintro g ⟨hgS, hgT⟩
    change (1/4 : ℝ) ≤ |dd g q| at hgS
    change dd g g ≤ 4 * s at hgT
    let b := reject h g
    have hn : dd g d = l * dd g q := by
      rw [show dd g q = l⁻¹ * dd g d from dd_scale_r _ _ _]
      field_simp
    have harg : 1/128 ≤ |dd d b| := by
      rw [reject_inner, hn, abs_mul, abs_of_nonneg hl.le]
      calc
        (1/128 : ℝ) = (1/32) * (1/4) := by norm_num
        _ ≤ _ := mul_le_mul hlb hgS (by norm_num) hl.le
    have hb : 0 < dd b b := by
      by_contra! hz
      have he := le_antisymm hz (dd_nonneg b)
      have hz' : b = 0 := zero_of_dd_zero b he
      norm_num [hz', dd] at harg
    have hden := (reject_le h g).trans hgT
    change scale ≤ |dd d b / dd b b|
    rw [abs_div, abs_of_nonneg hb.le, le_div_iff₀ hb]
    apply le_trans (mul_le_mul_of_nonneg_left hden hscale.le)
    unfold scale
    field_simp
    linarith
  have hbound : ENNReal.ofReal (scale ^ 2) * gaussianRows s (S ∩ T) ≤
      ∫⁻ g, ENNReal.ofReal ((crossCoeff h y g) ^ 2) ∂(gaussianRows s) :=
    integral_indicator_bound _ (hS.inter hT) _ _ (fun g hg => by
      apply ENNReal.ofReal_le_ofReal
      exact sq_le_sq.mpr ((abs_of_nonneg hscale.le).symm ▸ hcoef g hg))
  have hprod : ENNReal.ofReal (scale ^ 2) * ENNReal.ofReal (1/4 : ℝ) ≤
      ENNReal.ofReal (scale ^ 2) * gaussianRows s (S ∩ T) := by gcongr
  apply le_trans _ (hprod.trans hbound)
  rw [← ENNReal.ofReal_mul (sq_nonneg _)]
  apply ENNReal.ofReal_le_ofReal
  unfold scale
  field_simp
  norm_num

private theorem basis_large_second_sq (a b : ℝ) (hb : b ≠ 0) (hle : |a| ≤ |b|) :
    1/2 ≤ (basis (pair a b) 1) ^ 2 := by
  have hd : dd (pair a b) (pair a b) = a ^ 2 + b ^ 2 := by
    rw [dd_two, pair_zero, pair_one]
    ring
  have hp : 0 < a ^ 2 + b ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero hb)
  unfold basis
  rw [pair_one, ite_eq_right hb, div_pow, hd, Real.sq_sqrt hp.le, le_div_iff₀ hp]
  rw [pair_one]
  nlinarith only [sq_le_sq.mpr hle]

private def colEvent {s : ℕ} (select : Probe s → Row s) (η : ℝ) (WJ : Probe s) :
    Set (Probe s) :=
  {WI | |dd (WI 0) (select WJ)| ≤ η ∧
        1 ≤ dd (WI 1) (select WJ) ∧ dd (WI 1) (select WJ) ≤ 2}

private theorem colEvent_measurable {s : ℕ} (select : Probe s → Row s) (η : ℝ)
    (WJ : Probe s) : MeasurableSet (colEvent select η WJ) := by
  have h0 : Measurable (fun WI : Probe s => |dd (WI 0) (select WJ)|) := by fun_prop
  have h1 : Measurable (fun WI : Probe s => dd (WI 1) (select WJ)) := by fun_prop
  exact (measurableSet_le h0 measurable_const).inter
    ((measurableSet_le measurable_const h1).inter (measurableSet_le h1 measurable_const))

private theorem colEvent_mass {s : ℕ} (select : Probe s → Row s) (hn : unitNull select)
    (η : ℝ) (hη : 0 < η) (hη₁ : η ≤ 1/128) (WJ : Probe s) :
    ENNReal.ofReal (η/512) ≤ gaussianProbe s (colEvent select η WJ) := by
  let μ := gaussianRows s
  let p := select WJ
  let R : Set (Row s) := {x | -η ≤ dd x p ∧ dd x p ≤ η}
  let S : Set (Row s) := {x | 1 ≤ dd x p ∧ dd x p ≤ 2}
  have hR : ENNReal.ofReal (η/16) ≤ μ R := by
    have H := gaussian_dot_interval_lower p (hn WJ).1 (-η) η (by linarith)
      (by linarith) (by linarith)
    rw [show (η - -η)/32 = η/16 by ring] at H
    exact H
  have hS : ENNReal.ofReal (1/32 : ℝ) ≤ μ S := by
    have H := gaussian_dot_interval_lower p (hn WJ).1 1 2 (by norm_num)
      (by norm_num) (by norm_num)
    convert H using 1 <;> norm_num
  have hpre : (fun x : Row s × Row s => rows x.1 x.2) ⁻¹' colEvent select η WJ = R ×ˢ S := by
    ext x
    change |dd x.1 p| ≤ η ∧ (1 ≤ dd x.2 p ∧ dd x.2 p ≤ 2) ↔ _
    exact and_congr abs_le Iff.rfl
  rw [← (rows_measurePreserving s).measure_preimage (colEvent_measurable select η WJ).nullMeasurableSet, hpre,
    Measure.prod_prod]
  have h := mul_le_mul' hR hS
  rw [← ENNReal.ofReal_mul (by positivity : (0 : ℝ) ≤ η / 16)] at h
  rw [show η / 16 * (1/32 : ℝ) = η/512 by ring] at h
  exact h

private def forwardSet {s : ℕ} (select : Probe s → Row s) (XI : Probe s) (v : Row 2) :
    Set (Probe s) :=
  {XJ |
    let p0 := select XI
    let p1 := select (rows (XI 0) (rowMul v XJ))
    1/8 ≤ |dd (XJ 0) p0| ∧ 1/8 ≤ |dd (XJ 0) p1| ∧
      |dd (XJ 1) p0| ≤ 4 ∧ |dd (XJ 1) p1| ≤ 4}

private theorem forwardSet_measurable {s : ℕ} (select : Probe s → Row s) (hm : Measurable select)
    (XI : Probe s) (v : Row 2) : MeasurableSet (forwardSet select XI v) := by
  have h0 : Measurable (fun XJ : Probe s => select (rows (XI 0) (rowMul v XJ))) := by
    exact hm.comp (by fun_prop)
  have ha (i : Fin 2) : Measurable (fun XJ : Probe s => |dd (XJ i) (select XI)|) := by fun_prop
  have hb (i : Fin 2) :
      Measurable (fun XJ : Probe s => |dd (XJ i) (select (rows (XI 0) (rowMul v XJ)))|) := by
    fun_prop
  exact (measurableSet_le measurable_const (ha 0)).inter
    ((measurableSet_le measurable_const (hb 0)).inter
      ((measurableSet_le (ha 1) measurable_const).inter
        (measurableSet_le (hb 1) measurable_const)))

private theorem rotRows_retains {s : ℕ} (v : Row 2) (hv : dd v v = 1) (w t : Row s) :
    rowMul v (rows (fun j => v 0 * w j - v 1 * t j) (fun j => v 1 * w j + v 0 * t j)) = w := by
  funext j
  change v 0 * ((v 0 * w j) - v 1 * t j) +
    v 1 * ((v 1 * w j) + v 0 * t j) = w j
  rw [dd_two] at hv
  linear_combination (w j) * hv

private theorem good_forward_Z {s : ℕ} (select : Probe s → Row s) (hn : unitNull select)
    (XI : Probe s) (v : Row 2) (hv : dd v v = 1) (hv1 : 1/2 ≤ v 1 ^ 2) (w : Row s)
    (hw : |dd w (select XI)| ≤ 2) :
    ENNReal.ofReal (3/16 : ℝ) ≤ gaussianRows s
      {t | rows (fun j => v 0 * w j - v 1 * t j) (fun j => v 1 * w j + v 0 * t j)
        ∈ forwardSet select XI v} := by
  let μ := gaussianRows s
  let p0 := select XI
  let p1 := select (rows (XI 0) w)
  have hp0 : dd p0 p0 = 1 := (hn XI).1
  have hp1 : dd p1 p1 = 1 := (hn _).1
  have hw1 : dd w p1 = 0 := by
    have H := (hn (rows (XI 0) w)).2
    rw [colMul_rows] at H
    exact congrFun H 1
  have hv0 : |v 0| ≤ 1 := by
    rw [dd_two] at hv
    apply abs_le_of_sq_le_sq _ (by norm_num)
    nlinarith only [hv, sq_nonneg (v 1)]
  have hv1' : |v 1| ≤ 1 := by
    rw [dd_two] at hv
    apply abs_le_of_sq_le_sq _ (by norm_num)
    nlinarith only [hv, sq_nonneg (v 0)]
  let B (p : Row s) : Set (Row s) :=
    {t | (1/8 : ℝ) ≤ |v 0 * dd w p + (-v 1) * dd t p|}
  let C (p : Row s) (r : ℝ) : Set (Row s) := {t | |dd t p| ≤ r}
  have hmB (p : Row s) : MeasurableSet (B p) :=
    measurableSet_le measurable_const (by fun_prop)
  have hmC (p : Row s) (r : ℝ) : MeasurableSet (C p r) :=
    measurableSet_le (by fun_prop) measurable_const
  have hB (p : Row s) (hp : dd p p = 1) : μ (B p)ᶜ ≤ ENNReal.ofReal (1/4 : ℝ) := by
    have hEq : (B p)ᶜ = {x | |v 0 * dd w p + (-v 1) * dd x p| < 1/8} := by
      ext x
      change (¬ (1/8 : ℝ) ≤ _) ↔ _
      exact not_le
    rw [hEq]
    have H := gaussian_small_affine p hp (v 0 * dd w p) (-v 1) (1/8)
      (by simpa using hv1) (by norm_num)
    convert H using 1 <;> norm_num
  have hC (p : Row s) (hp : dd p p = 1) (r : ℝ) (hr : 0 < r) :
      μ (C p r)ᶜ ≤ ENNReal.ofReal (1 / r ^ 2) := by
    have heq : (C p r)ᶜ = {x | r < |dd x p|} := by
      ext x
      change ¬ (|dd x p| ≤ r) ↔ _
      exact not_le
    rw [heq]
    exact gaussian_unit_tail p hp r hr
  have hC0 := hC p0 hp0 2 (by norm_num)
  have hC1 := hC p1 hp1 4 (by norm_num)
  norm_num at hC0 hC1
  let S := (B p0 ∩ B p1) ∩ (C p0 2 ∩ C p1 4)
  have hS : MeasurableSet S := ((hmB p0).inter (hmB p1)).inter
    ((hmC p0 2).inter (hmC p1 4))
  have hb := probability_inter_lower μ (by norm_num) (by norm_num) (hB p0 hp0) (hB p1 hp1)
  have hc := probability_inter_lower μ (by norm_num) (by norm_num) hC0 hC1
  have hbad := probability_inter_lower μ (by norm_num) (by norm_num) hb hc
  have hm := probability_compl_lower μ hS (by norm_num) hbad
  have hm' : ENNReal.ofReal (3/16 : ℝ) ≤ μ S := by
    convert hm using 1 <;> norm_num
  apply hm'.trans (measure_mono ?_)
  rintro t ⟨⟨htB0, htB1⟩, ⟨htC0, htC1⟩⟩
  change |dd t p0| ≤ 2 at htC0
  change |dd t p1| ≤ 4 at htC1
  let a : Row s := fun j => v 0 * w j - v 1 * t j
  let b : Row s := fun j => v 1 * w j + v 0 * t j
  change rows a b ∈ forwardSet select XI v
  unfold forwardSet
  simp only [Set.mem_ofPred_eq, rows_zero, rows_one]
  rw [show rowMul v (rows a b) = w from rotRows_retains v hv w t]
  change 1/8 ≤ |dd a p0| ∧ 1/8 ≤ |dd a p1| ∧ |dd b p0| ≤ 4 ∧ |dd b p1| ≤ 4
  have hAp (p : Row s) : dd a p = v 0 * dd w p + (-v 1) * dd t p := by
    unfold a
    rw [dd_sub, dd_scale, dd_scale]
    ring
  have hBp (p : Row s) : dd b p = v 1 * dd w p + v 0 * dd t p := by
    unfold b
    rw [dd_add, dd_scale, dd_scale]
  refine ⟨by rw [hAp]; exact htB0, by rw [hAp]; exact htB1, ?_, ?_⟩
  · rw [hBp]
    apply (abs_add_le _ _).trans
    rw [abs_mul, abs_mul]
    have h1 := mul_le_mul hv1' hw (abs_nonneg _) (by norm_num)
    have h2 := mul_le_mul hv0 htC0 (abs_nonneg _) (by norm_num)
    linarith
  · rw [hBp, hw1, mul_zero, zero_add, abs_mul]
    exact (mul_le_mul hv0 htC1 (abs_nonneg _) (by norm_num)).trans (by norm_num)

private theorem forwardSet_mass {s : ℕ} (select : Probe s → Row s) (hn : unitNull select)
    (hm : Measurable select) (XI : Probe s) (v : Row 2) (hv : dd v v = 1)
    (hv1 : 1/2 ≤ v 1 ^ 2) :
    ENNReal.ofReal (1/8 : ℝ) ≤ gaussianProbe s (forwardSet select XI v) := by
  let μ := gaussianRows s
  let T := forwardSet select XI v
  have hT : MeasurableSet T := forwardSet_measurable select hm XI v
  rw [dd_two] at hv
  have hv' : v 0 ^ 2 + v 1 ^ 2 = 1 := by nlinarith
  let M := (rows_measurePreserving s).comp (rotatePair_preserves (s := s) (v 0) (v 1) hv')
  let E := (fun q : Row s × Row s => rows q.1 q.2) ∘ rotatePair (s := s) (v 0) (v 1)
  have hE : MeasurePreserving E (μ.prod μ) (gaussianProbe s) := M
  change _ ≤ gaussianProbe s T
  rw [← hE.measure_preimage hT.nullMeasurableSet,
    ← one_mul ((μ.prod μ) (E ⁻¹' T)),
    ← lintegral_indicator_const (hT.preimage hE.measurable) 1]
  rw [lintegral_prod _ ((measurable_const.indicator (hT.preimage hE.measurable)).aemeasurable)]
  let G : Set (Row s) := {w | |dd w (select XI)| ≤ 2}
  have hG : MeasurableSet G := measurableSet_le (by fun_prop) measurable_const
  have hc : Gᶜ = {w | 2 < |dd w (select XI)|} := by
    ext w
    change ¬ (|dd w (select XI)| ≤ 2) ↔ _
    exact not_le
  have hGc : μ Gᶜ ≤ ENNReal.ofReal (1/4 : ℝ) := by
    rw [hc]
    convert gaussian_unit_tail (select XI) (hn XI).1 2 (by norm_num) using 1 <;> norm_num
  have hGq : ENNReal.ofReal (3/4 : ℝ) ≤ μ G := by
    convert probability_compl_lower μ hG (by norm_num : (0 : ℝ) ≤ 1/4) hGc using 1 <;> norm_num
  have hIntegral (w : Row s) (hw : w ∈ G) :
      ENNReal.ofReal (3/16 : ℝ) ≤ ∫⁻ t, (E ⁻¹' T).indicator (fun _ => 1) (w,t) ∂μ := by
    let Q : Set (Row s) := {t | E (w,t) ∈ T}
    have hQ : MeasurableSet Q := hT.preimage (hE.measurable.comp (by fun_prop))
    have hEq : (fun t => (E ⁻¹' T).indicator (fun _ => (1 : ℝ≥0∞)) (w,t)) =
        Q.indicator (fun _ => (1 : ℝ≥0∞)) := by
      funext t
      rfl
    rw [hEq, lintegral_indicator_const hQ, one_mul]
    exact good_forward_Z select hn XI v (by rw [dd_two]; exact hv) hv1 w hw
  have h := integral_indicator_bound μ hG _ _ hIntegral
  have hprod : ENNReal.ofReal (3/16 : ℝ) * ENNReal.ofReal (3/4 : ℝ) ≤
      ENNReal.ofReal (3/16 : ℝ) * μ G := by gcongr
  apply le_trans _ (hprod.trans h)
  rw [← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 3/16)]
  exact ENNReal.ofReal_le_ofReal (by norm_num)

private theorem column_sample_basis {s} (select : Probe s → Row s) (η : ℝ)
    (XI XJ WI WJ : Probe s) :
    let v := (eliminate select (leafInputs η XI XJ WI WJ).2).v
    v = basis (pair (dd (WI 0) (select WJ)) (η * dd (WI 1) (select WJ))) := by
  change basis (colMul (rows (WI 0) (fun j => η * WI 1 j)) (select WJ)) = _
  rw [colMul_rows, dd_scale]

private theorem forwardSet_is_good {s} (select : Probe s → Row s) (η : ℝ)
    (XI XJ WI WJ : Probe s) (v : Row 2)
    (hv : (eliminate select (leafInputs η XI XJ WI WJ).2).v = v)
    (h : XJ ∈ forwardSet select XI v) : goodForward select η XI XJ WI WJ := by
  let I := eliminate select (leafInputs η XI XJ WI WJ).1
  let J := eliminate select (leafInputs η XI XJ WI WJ).2
  have hI : I.v = coord 0 := (eliminate_zero_transpose select _ rfl).1
  have hIω : I.omega = XI 0 := by
    change rowMul I.v XI = XI 0
    rw [hI]
    funext j
    simp [rowMul, coord]
  have hJω : J.omega = rowMul v XJ := by
    change rowMul J.v XJ = rowMul v XJ
    rw [show J.v = v from hv]
  have hO : (stack I J).omega = rows (XI 0) (rowMul v XJ) := by
    change rows I.omega J.omega = _
    rw [hIω, hJω]
  change 1/8 ≤ |dd (XJ 0) (select XI)| ∧
    1/8 ≤ |dd (XJ 0) (select (stack I J).omega)| ∧
    |dd (XJ 1) (select XI)| ≤ 4 ∧ |dd (XJ 1) (select (stack I J).omega)| ≤ 4
  rw [hO]
  exact h

theorem reuse_far_risk (L s : ℕ) (hL : 2 ≤ L) (hs : 3 ≤ s)
    (select : Probe s → Row s) (hn : unitNull select) (hm : Measurable select)
    (η : ℝ) (hη : 0 < η) (hη₁ : η ≤ 1/128) :
    optSq (input L η) = η ^ 2 ∧
    ENNReal.ofReal (η / (2^32 * (s : ℝ)^2)) ≤ farRisk L s select η := by
  refine ⟨opt_input L hL η hη.le (by linarith), ?_⟩
  let μ := gaussianRows s
  let ν := gaussianProbe s
  let c : ℝ≥0∞ := ENNReal.ofReal (1 / (2^20 * (s : ℝ)^2))
  let f (WJ WI XI XJ : Probe s) : ℝ≥0∞ :=
    ∫⁻ g, ENNReal.ofReal (frobSq (falseBlock L select η XI XJ WI WJ g)) ∂μ
  have hroot (WJ WI XI XJ : Probe s) (hg : goodForward select η XI XJ WI WJ) :
      c ≤ f WJ WI XI XJ := by
    obtain ⟨p, hp, hh, hy⟩ := packet_discrepancy select hn η hη.le hη₁ XI XJ WI WJ hg
    unfold f
    simp only [falseBlock_norm L hL]
    exact root_risk_lower (by omega) _ _ p hp hh hy
  let c' := c * ENNReal.ofReal (1/8 : ℝ)
  have hforward (WJ WI XI : Probe s) (hC : WI ∈ colEvent select η WJ) :
      c' ≤ ∫⁻ XJ, f WJ WI XI XJ ∂ν := by
    let v := basis (pair (dd (WI 0) (select WJ)) (η * dd (WI 1) (select WJ)))
    have hV := column_sample_basis select η XI
    have hv : dd v v = 1 := basis_unit _
    obtain ⟨h0, h1, h2⟩ := hC
    have hpos : 0 < η * dd (WI 1) (select WJ) := mul_pos hη (by linarith)
    have hv1 : 1/2 ≤ v 1 ^ 2 := by
      apply basis_large_second_sq _ _ hpos.ne'
      rw [abs_of_nonneg hpos.le]
      exact h0.trans (by nlinarith [mul_nonneg hη.le (sub_nonneg.mpr h1)])
    have hM := forwardSet_mass select hn hm XI v hv hv1
    have hI := integral_indicator_bound ν (forwardSet_measurable select hm XI v)
      (f WJ WI XI) c (fun XJ hG => hroot _ _ _ _ 
        (forwardSet_is_good select η XI XJ WI WJ v (hV XJ WI WJ) hG))
    exact (show c * ENNReal.ofReal (1/8 : ℝ) ≤ c * ν (forwardSet select XI v)
      by gcongr).trans hI
  have hXi (WJ WI : Probe s) (hC : WI ∈ colEvent select η WJ) :
      c' ≤ ∫⁻ XI, ∫⁻ XJ, f WJ WI XI XJ ∂ν ∂ν := by
    simpa only [lintegral_const, measure_univ, mul_one] using
      (lintegral_mono (μ := ν) (fun XI => hforward WJ WI XI hC))
  have hWi (WJ : Probe s) :
      c' * ENNReal.ofReal (η/512) ≤
        ∫⁻ WI, ∫⁻ XI, ∫⁻ XJ, f WJ WI XI XJ ∂ν ∂ν ∂ν := by
    have hM := colEvent_mass select hn η hη hη₁ WJ
    have hI := integral_indicator_bound ν (colEvent_measurable select η WJ) _ c' (hXi WJ)
    exact (show c' * ENNReal.ofReal (η/512) ≤ c' * ν (colEvent select η WJ)
      by gcongr).trans hI
  have hWj : c' * ENNReal.ofReal (η/512) ≤ farRisk L s select η := by
    change _ ≤ ∫⁻ WJ, ∫⁻ WI, ∫⁻ XI, ∫⁻ XJ, f WJ WI XI XJ ∂ν ∂ν ∂ν ∂ν
    simpa only [lintegral_const, measure_univ, mul_one] using
      (lintegral_mono (μ := ν) hWi)
  apply le_trans _ hWj
  unfold c' c
  rw [← ENNReal.ofReal_mul (by positivity : (0 : ℝ) ≤ 1 / (2^20 * (s : ℝ)^2)),
    ← ENNReal.ofReal_mul (by positivity : (0 : ℝ) ≤ (1 / (2^20 * (s : ℝ)^2)) * (1/8))]
  apply ENNReal.ofReal_le_ofReal
  have hz : (s : ℝ) ≠ 0 := by exact_mod_cast (show s ≠ 0 by omega)
  field_simp
  norm_num

theorem depth_family (L s : ℕ) (hL : 2 ≤ L) (hs : 3 ≤ s)
    (select : Probe s → Row s) (hn : unitNull select) (hm : Measurable select) :
    let η := familyEta L s
    0 < optSq (input L η) ∧
    ENNReal.ofReal (((L : ℝ) + 1)^2 * optSq (input L η)) ≤ farRisk L s select η := by
  let η := familyEta L s
  have hs' : (0 : ℝ) < s := by exact_mod_cast (show 0 < s by omega)
  have hη : 0 < η := by unfold η familyEta; positivity
  have hs1 : (1 : ℝ) ≤ s := by exact_mod_cast (show 1 ≤ s by omega)
  have hd : (128 : ℝ) ≤ 2^32 * (s : ℝ)^2 * ((L : ℝ) + 1)^2 := by
    calc
      (128 : ℝ) ≤ 2^32 * 1 * 1 := by norm_num
      _ ≤ _ := by
        gcongr
        · nlinarith only [hs1, sq_nonneg ((s : ℝ) - 1)]
        · nlinarith [show 0 ≤ (L : ℝ) by positivity]
  have he : η ≤ 1/128 := by
    unfold η familyEta
    rw [inv_eq_one_div]
    exact one_div_le_one_div_of_le (by norm_num) hd
  obtain ⟨hopt, hrisk⟩ := reuse_far_risk L s hL hs select hn hm η hη he
  refine ⟨by rw [hopt]; positivity, ?_⟩
  rw [hopt]
  apply le_trans _ hrisk
  apply ENNReal.ofReal_le_ofReal
  unfold η familyEta
  field_simp
  norm_num

theorem root_coeff_matches {s : ℕ} (h y g : Row s)
    (hh : dd h h ≠ 0) (hd : dd h h * dd g g - (dd h g)^2 ≠ 0) :
    (rows y 0 * mp (rows h g)) 0 1 = crossCoeff h y g := by
  let X := rows h g
  let Y := rows y 0
  have hG (i j : Fin 2) : (X * X.transpose) i j = dd (X i) (X j) := rfl
  have hYX (i j : Fin 2) : (Y * X.transpose) i j = dd (Y i) (X j) := rfl
  have hdet : (X * X.transpose).det = dd h h * dd g g - (dd h g)^2 := by
    rw [Matrix.det_fin_two]
    simp [hG, X, dd_comm g h, pow_two]
  have hhG : (X * X.transpose).det ≠ 0 := hdet ▸ hd
  change (Y * mp X) 0 1 = _
  unfold mp
  dsimp only
  rw [ite_eq_left hhG, ← Matrix.mul_assoc, Matrix.inv_def]
  rw [Matrix.mul_apply, Fin.sum_univ_two]
  simp only [Matrix.smul_apply, smul_eq_mul, hYX, hdet, Matrix.adjugate_fin_two,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, Matrix.of_apply,
    hG, Y, X, rows_zero, rows_one, Ring.inverse_eq_inv]
  have hb : dd h (reject h g) = 0 := (dd_comm _ _).trans (reject_perp h g)
  have he : dd (reject h g) (reject h g) =
      dd g g - (dd h g)^2 / dd h h := by
    nth_rw 1 [dd_reject_apply]
    rw [hb, mul_zero, sub_zero, dd_comm g, dd_reject_apply, dd_comm g h]
    ring
  unfold crossCoeff
  dsimp only
  rw [reject_inner h y g, he, dd_comm g (reject h y), dd_reject_apply h y g]
  field_simp
  <;> ring

end HSSApprox
