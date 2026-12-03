import Theory.Definitions

open scoped BigOperators
open MeasureTheory

namespace HSSApprox

theorem mask_cancels_internal {n a : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (X label : Matrix n a ℝ) (I : Finset n)
    (c : a → ℝ) (h : ∀ j ∈ I, ∀ v, label j v = c v) (i : n) (v : a) :
    (A * modulated X label) i v - c v * (A * X) i v =
      ∑ j ∈ Finset.univ \ I, A i j * ((label j v - c v) * X j v) := by
  classical
  let f := fun j => A i j * ((label j v - c v) * X j v)
  have hzero : ∑ j ∈ I, f j = 0 :=
    Finset.sum_eq_zero (fun j hj => by simp [f, h j hj v])
  have hsplit := Finset.sum_sdiff (f := f) (Finset.subset_univ I)
  rw [hzero, add_zero] at hsplit
  rw [Matrix.mul_apply, Matrix.mul_apply, Finset.mul_sum, ← Finset.sum_sub_distrib]
  change _ = ∑ j ∈ Finset.univ \ I, f j
  rw [hsplit]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  unfold f modulated
  ring

private theorem flip_involution {ι : Type*} [DecidableEq ι] (i : ι) :
    Function.Involutive (flip i) := by
  intro s
  funext j
  by_cases h : i = j <;> simp [flip, h]

private theorem sign_sq {ι : Type*} (s : ι → Bool) (i : ι) :
    sign s i ^ 2 = 1 := by
  cases hs : s i <;> norm_num [sign, hs]

private theorem sign_pair {ι : Type*} [Fintype ι] [DecidableEq ι] (i j : ι) :
    ∑ s : ι → Bool, sign s i * sign s j =
      if i = j then (Fintype.card (ι → Bool) : ℝ) else 0 := by
  classical
  by_cases hij : i = j
  · subst j
    simp [← pow_two, sign_sq]
  · rw [ite_eq_right hij]
    let e : (ι → Bool) ≃ (ι → Bool) :=
      ⟨flip i, flip i, flip_involution i, flip_involution i⟩
    have hh (s : ι → Bool) :
        sign (e s) i * sign (e s) j = -(sign s i * sign s j) := by
      change sign (flip i s) i * sign (flip i s) j = _
      cases hs : s i <;> cases ht : s j <;> norm_num [sign, flip, hij, hs, ht]
    have hh' := Equiv.sum_comp e (fun s => sign s i * sign s j)
    change (∑ s : ι → Bool, sign (e s) i * sign (e s) j) = _ at hh'
    simp only [hh, Finset.sum_neg_distrib] at hh'
    linarith

private theorem scalar_sign_energy {ι : Type*} [Fintype ι] [DecidableEq ι]
    (f : ι → ℝ) :
    (∑ s : ι → Bool, (∑ j, sign s j * f j)^2) =
      (Fintype.card (ι → Bool) : ℝ) * ∑ j, (f j)^2 := by
  classical
  calc
    _ = ∑ s : ι → Bool, ∑ j, ∑ l, (sign s j * sign s l) * (f j * f l) := by
      refine Finset.sum_congr rfl (fun s _ => ?_)
      rw [pow_two, Finset.sum_mul_sum]
      exact Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun l _ => by ring))
    _ = ∑ j, ∑ l, (∑ s : ι → Bool, sign s j * sign s l) * (f j * f l) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl (fun l _ => by rw [Finset.sum_mul])
    _ = _ := by
      simp_rw [sign_pair, ite_mul, zero_mul]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [Finset.sum_ite_eq]
      simp [pow_two]

private theorem readDiag_err {ι a b : Type*} [Fintype ι] [DecidableEq ι]
    (T : ι → ι → Matrix a b ℝ) (s : ι → Bool) (i : ι) (u : a) (v : b) :
    ((readDiag T s i - T i i) u v)^2 =
      (∑ j, sign s j * (if j = i then 0 else T i j u v))^2 := by
  classical
  let f := fun j => sign s j * (if j = i then 0 else T i j u v)
  let g := fun j => sign s j * T i j u v
  have fg : (∑ j, f j) = ∑ j ∈ Finset.univ.erase i, g j := by
    have he := Finset.sum_erase_add Finset.univ f (Finset.mem_univ i)
    have hf : f i = 0 := by simp [f]
    rw [hf, add_zero] at he
    rw [← he]
    refine Finset.sum_congr rfl (fun j hj => ?_)
    simp [f, g, (Finset.mem_erase.mp hj).1]
  have he := (Finset.sum_erase_add Finset.univ g (Finset.mem_univ i)).symm
  change (sign s i * (∑ j, g j) - T i i u v)^2 = (∑ j, f j)^2
  rw [he, fg, mul_add, ← mul_assoc, ← pow_two, sign_sq, one_mul,
    add_sub_cancel_right, mul_pow, sign_sq, one_mul]

theorem signed_front_error {ι a b : Type*} [Fintype ι] [DecidableEq ι]
    [Fintype a] [Fintype b] (T : ι → ι → Matrix a b ℝ) :
    (∑ s : ι → Bool, ∑ i, frobSq (readDiag T s i - T i i)) =
      (Fintype.card (ι → Bool) : ℝ) *
        ∑ i, ∑ j ∈ Finset.univ.erase i, frobSq (T i j) := by
  classical
  simp only [frobSq, readDiag_err]
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.univ.erase i)]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun u _ => ?_)
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.univ.erase i)]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun v _ => ?_)
  rw [scalar_sign_energy]
  congr 1
  have h := Finset.sum_erase_add Finset.univ
    (fun j => (if j = i then 0 else T i j u v)^2) (Finset.mem_univ i)
  simp only [ite_true, zero_pow (by decide : 2 ≠ 0), add_zero] at h
  rw [← h]
  refine Finset.sum_congr rfl (fun j hj => ?_)
  simp [(Finset.mem_erase.mp hj).1]

private theorem frob_nonnegative {a b : Type*} [Fintype a] [Fintype b]
    (T : Matrix a b ℝ) : 0 ≤ frobSq T :=
  Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))

theorem signed_front_matrix_bound {ι a b : Type*} [Fintype ι] [DecidableEq ι]
    [Fintype a] [Fintype b] (T : Matrix (ι × a) (ι × b) ℝ) :
    (∑ s : ι → Bool, ∑ i, frobSq (readDiag (viewBlock T) s i - viewBlock T i i)) ≤
      (Fintype.card (ι → Bool) : ℝ) * frobSq T := by
  rw [signed_front_error]
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  calc
    _ ≤ ∑ i, ∑ j, frobSq (viewBlock T i j) :=
      Finset.sum_le_sum (fun i _ => Finset.sum_le_sum_of_subset_of_nonneg
        (Finset.erase_subset _ _) (fun j _ _ => frob_nonnegative (viewBlock T i j)))
    _ = frobSq T := by
      simp only [frobSq, viewBlock, Fintype.sum_prod_type]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      exact Finset.sum_comm

private theorem frob_trace {a b : Type*} [Fintype a] [Fintype b]
    (A : Matrix a b ℝ) : frobSq A = (A.transpose * A).trace := by
  simp only [frobSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, pow_two]
  exact Finset.sum_comm

theorem orthogonal_frame_energy {n a b : Type*}
    [Fintype n] [Fintype a] [Fintype b] [DecidableEq a]
    (Q : Matrix n a ℝ) (A : Matrix a b ℝ) (hQ : Q.transpose * Q = 1) :
    frobSq (Q * A) = frobSq A := by
  rw [frob_trace, frob_trace, Matrix.transpose_mul, Matrix.mul_assoc,
    ← Matrix.mul_assoc Q.transpose Q A, hQ, Matrix.one_mul]

private theorem frob_sq_add_le {a b : Type*} [Fintype a] [Fintype b]
    (A B : Matrix a b ℝ) : frobSq (A+B) ≤ 2*frobSq A+2*frobSq B := by
  simp only [frobSq, Matrix.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => by
    nlinarith [sq_nonneg (A i j - B i j)]))

private theorem frob_sub_swap {a b : Type*} [Fintype a] [Fintype b]
    (A B : Matrix a b ℝ) : frobSq (A-B) = frobSq (B-A) := by
  unfold frobSq
  exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by
    simp only [Matrix.sub_apply]
    ring))

private theorem frob_transpose {a b : Type*} [Fintype a] [Fintype b]
    (T : Matrix a b ℝ) : frobSq T.transpose = frobSq T := by
  simp only [frobSq, Matrix.transpose_apply]
  exact Finset.sum_comm

private theorem frob_sq_sub_le {a b : Type*} [Fintype a] [Fintype b]
    (A B : Matrix a b ℝ) : frobSq (A-B) ≤ 2*frobSq A+2*frobSq B := by
  simp only [frobSq, Matrix.sub_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => by
    nlinarith [sq_nonneg (A i j + B i j)]))

private theorem complement_split {a b c : Type*} [Fintype a]
    [Fintype b] [DecidableEq b] [Fintype c] [DecidableEq c]
    (F : Matrix a b ℝ) (V : Matrix b c ℝ) (hV : V.transpose * V = 1) :
    frobSq F = frobSq (F * V) + frobSq (F * (1 - V * V.transpose)) := by
  let P : Matrix b b ℝ := V * V.transpose
  let C : Matrix b b ℝ := 1 - P
  have hP : P * P = P := by
    simp only [P, Matrix.mul_assoc, ← Matrix.mul_assoc V.transpose V V.transpose, hV,
      Matrix.one_mul]
  have hCt : C.transpose = C := by
    simp [C,P,Matrix.transpose_sub,Matrix.transpose_mul]
  have hCC : C*C = C := by
    calc
      C*C = (1-P)*1 - (1-P)*P := by simp [C, Matrix.mul_sub]
      _ = _ := by simp [C,sub_mul,hP]
  have hsum : P + C*C.transpose = 1 := by rw [hCt,hCC]; simp [C]
  have hf (G : Matrix a b ℝ) : frobSq G = (G * G.transpose).trace := by
    rw [← frob_transpose G, frob_trace, Matrix.transpose_transpose]
  have hg (G : Matrix a c ℝ) : frobSq G = (G * G.transpose).trace := by
    rw [← frob_transpose G, frob_trace, Matrix.transpose_transpose]
  change frobSq F = frobSq (F * V) + frobSq (F * C)
  rw [hf, hg, hf, ← Matrix.trace_add]
  congr 1
  calc
    F * F.transpose = F * (P+C*C.transpose) * F.transpose := by simp [hsum]
    _ = _ := by
      simp only [P,Matrix.mul_add,Matrix.add_mul,Matrix.transpose_mul,Matrix.mul_assoc]

theorem projected_regression_split {a b c d : Type*}
    [Fintype a] [DecidableEq a] [Fintype b] [DecidableEq b]
    [Fintype c] [DecidableEq c] [Fintype d]
    (M R : Matrix a b ℝ) (P : Matrix a a ℝ) (V : Matrix b c ℝ)
    (X : Matrix b d ℝ) (J : Matrix d c ℝ)
    (hV : V.transpose * V = 1)
    (hRow : (M-R) * (V * V.transpose) = M-R)
    (hInv : V.transpose * (X * J) = 1) :
    frobSq ((1-P) * M) ≤
      2 * frobSq (((1-P) * M) * (X * J)) +
      2 * frobSq (((1-P) * R) * ((1 - V * V.transpose) * (X * J))) +
      frobSq ((1-P) * R) := by
  let F := (1-P) * M
  let E := (1-P) * R
  let C := 1 - V * V.transpose
  let Z := X * J
  have hMC : M * C = R * C := by
    have h : (M-R) * C = 0 := by simp [C, Matrix.mul_sub, hRow]
    rw [Matrix.sub_mul, sub_eq_zero] at h
    exact h
  have hFC : F * C = E * C := by simp only [F,E,Matrix.mul_assoc,hMC]
  have hCZ : C * Z = Z - V := by
    simp [C,Z,Matrix.sub_mul,Matrix.mul_assoc,hInv]
  have hFZ : F * V = F * Z - E * (C * Z) := by
    rw [← Matrix.mul_assoc E C Z, ← hFC, Matrix.mul_assoc F C Z, hCZ, Matrix.mul_sub]
    abel
  change frobSq F ≤ 2 * frobSq (F * Z) + 2 * frobSq (E * (C * Z)) + frobSq E
  have h1 := complement_split F V hV
  have h2 := complement_split E V hV
  change frobSq F = frobSq (F * V) + frobSq (F * C) at h1
  change frobSq E = frobSq (E * V) + frobSq (E * C) at h2
  rw [hFZ,hFC] at h1
  linarith [frob_sq_sub_le (F * Z) (E * (C * Z)), frob_nonnegative (E*V)]

theorem binary_composition {L k : ℕ} (A S B : Square L k) (g : ℝ)
    (hg : 0 ≤ g)
    (hRound : ∀ C : Square L k, IsHSS C → frobSq (S - B) ≤ g * frobSq (S - C)) :
    ∀ C : Square L k, IsHSS C →
      frobSq (A - B) ≤ (2 + 4*g) * frobSq (A - S) + 4*g * frobSq (A - C) := by
  intro C hC
  have h₁ := frob_sq_add_le (A-S) (S-B)
  have h₂ := frob_sq_add_le (S-A) (A-C)
  rw [sub_add_sub_cancel] at h₁ h₂
  rw [frob_sub_swap S A] at h₂
  have h₃ := mul_le_mul_of_nonneg_left h₂ hg
  linarith [hRound C hC]

private theorem below_pow_two (v : ℕ) : v ≤ 2^v := by
  induction v with
  | zero => decide
  | succ v hv =>
    rw [Nat.pow_succ]
    have hp : 0 < 2^v := Nat.pow_pos (by decide)
    omega

private theorem depth_below {L : ℕ} (hL : 2 ≤ L) :
    checkpointD L = L - checkpointH L := by
  have hs : checkpointH L < L := by
    have := Nat.log_le_self 2 L
    unfold checkpointH
    omega
  unfold checkpointD
  exact Nat.max_eq_right (by omega)

private theorem count_of_checkpoints {L : ℕ} (hL : 1 ≤ L) :
    checkpointH L * checkpointM L ≤ L := by
  by_cases h : L = 1
  · subst L
    decide
  · unfold checkpointM
    have hH : checkpointH L ≤ L := by
      have := Nat.log_le_self 2 L
      unfold checkpointH
      omega
    rw [depth_below (by omega : 2 ≤ L), Nat.mul_comm]
    calc
      _ ≤ L - checkpointH L + checkpointH L - 1 := Nat.div_mul_le_self _ _
      _ ≤ L := by omega

private theorem consecutive_depth_gap (L j : ℕ) :
    checkpointDepth L (j+1) - checkpointDepth L j ≤ checkpointH L := by
  unfold checkpointDepth
  simp only [Nat.add_mul, one_mul]
  omega

private theorem width_of_checkpoints {L : ℕ} (hL : 1 ≤ L) :
    2^(L-checkpointD L+1) ≤ 2*L ∧ 2^checkpointH L * checkpointH L ≤ 2*L := by
  by_cases hlo : L < 4
  · interval_cases L <;> decide
  have hlog : 2 ≤ Nat.log 2 L := Nat.le_log_of_pow_le (by decide) (by omega)
  have hH : checkpointH L = Nat.log 2 L/2 := by
    unfold checkpointH
    exact Nat.max_eq_right (by omega)
  have hpow : 2^(checkpointH L + checkpointH L) ≤ L :=
    (Nat.pow_le_pow_right (by decide) (by rw [hH]; omega)).trans
      (Nat.pow_log_le_self 2 (by omega))
  have hp : 2^checkpointH L ≤ L :=
    (Nat.pow_le_pow_right (by decide) (Nat.le_add_right ..)).trans hpow
  have hh : checkpointH L ≤ L := (below_pow_two _).trans hp
  constructor
  · rw [depth_below (by omega : 2 ≤ L),
      show L-(L-checkpointH L)+1 = checkpointH L+1 by omega, pow_succ]
    omega
  · have := Nat.mul_le_mul_left (2^checkpointH L) (below_pow_two (checkpointH L))
    rw [pow_add] at hpow
    omega

theorem checkpoint_budget (L k : ℕ) (hL : 1 ≤ L) :
    batchOne L k + batchTwo L k ≤ 1028*k*L := by
  unfold batchOne batchTwo
  split_ifs with hb
  · have hk := Nat.mul_le_mul_left k hL
    nlinarith
  have hwidth := width_of_checkpoints hL
  have hr : checkpointR L k ≤ 2*k*L := by
    unfold checkpointR
    apply max_le
    · simpa [mul_assoc, mul_comm, mul_left_comm] using Nat.mul_le_mul_right k hwidth.1
    · apply Finset.sup_le
      intro j _
      calc
        _ ≤ 2^checkpointH L * checkpointP L k :=
          Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (consecutive_depth_gap L j))
        _ ≤ 2*k*L := by
          simpa [checkpointP, mul_assoc, mul_comm, mul_left_comm] using
            Nat.mul_le_mul_right k hwidth.2
  have hm := Nat.mul_le_mul_left (1026*k) (count_of_checkpoints hL)
  calc
    _ = (1026*k) * (checkpointH L * checkpointM L) + checkpointR L k := by
      unfold checkpointS checkpointP
      ring
    _ ≤ 1026*k*L + 2*k*L := add_le_add hm hr
    _ = _ := by ring

theorem front_budget (L k : ℕ) (hL : 1 ≤ L) :
    frontBatchOne L k + frontBatchTwo L k + frontBatchThree L k ≤ 16500*k*L := by
  let a := frontHeight L
  let m := frontCount L
  have ha : 1 ≤ a := by simp [a,frontHeight]
  have hasmall : a*a ≤ 4*L := by
    have hs := Nat.sqrt_le (L-1)
    have ht := Nat.sqrt_le_self (L-1)
    have hx : L-1 ≤ L := by omega
    change ((L-1).sqrt+1)*((L-1).sqrt+1) ≤ 4*L
    nlinarith
  have habig : L ≤ a*a := by
    have hs := Nat.succ_le_succ_sqrt (L-1)
    change L ≤ ((L-1).sqrt+1)*((L-1).sqrt+1)
    omega
  have hm : m ≤ a := by
    have hD : frontDepth L ≤ L := by unfold frontDepth; omega
    change (frontDepth L+a-1)/a ≤ a
    apply Nat.lt_succ_iff.mp
    apply (Nat.div_lt_iff_lt_mul (by omega : 0 < a)).mpr
    rw [Nat.succ_eq_add_one, Nat.add_mul, Nat.one_mul]
    omega
  have hp : outerRank L k * m ≤ 4*k*L := by
    change (k*m)*m ≤ _
    have h1 := Nat.mul_le_mul hm hm
    have h2 := Nat.mul_le_mul_left k (h1.trans hasmall)
    nlinarith
  have hK : innerRank L k ≤ 3*k*a := by
    change k+2*(k*m) ≤ _
    have h1 := Nat.mul_le_mul_left k hm
    have h2 := Nat.mul_le_mul_left k ha
    nlinarith
  have hKa : innerRank L k * a ≤ 12*k*L := by
    have h1 := Nat.mul_le_mul_right a hK
    have h2 := Nat.mul_le_mul_left (3*k) hasmall
    nlinarith
  have hKalone : innerRank L k ≤ 12*k*L := by
    have h := Nat.mul_le_mul_left (innerRank L k) ha
    rw [Nat.mul_one] at h
    exact h.trans hKa
  calc
    _ = 1026*(outerRank L k*m)+1026*(innerRank L k*a)+2*innerRank L k := by
      unfold frontBatchOne frontBatchTwo frontBatchThree a m
      ring
    _ ≤ 16500*k*L := by nlinarith

theorem virtual_lift_error {n w z : Type*}
    [Fintype n] [DecidableEq n] [Fintype w] [DecidableEq w] [Fintype z] [DecidableEq z]
    (P : Matrix n w ℝ) (Q : Matrix n z ℝ)
    (hP : P * P.transpose = 1) (hQ : Q * Q.transpose = 1)
    (A : Matrix n n ℝ) (B : Matrix w z ℝ) :
    frobSq (A - P * B * Q.transpose) ≤ frobSq (P.transpose * A * Q - B) := by
  have hleft (X : Matrix w z ℝ) : frobSq (P*X) ≤ frobSq X := by
    have hs := complement_split X.transpose P.transpose (by simpa using hP)
    rw [frob_transpose X, ← Matrix.transpose_mul, frob_transpose (P*X)] at hs
    linarith [frob_nonnegative (X.transpose * (1-P.transpose*P.transpose.transpose))]
  have hright (X : Matrix n z ℝ) : frobSq (X*Q.transpose) ≤ frobSq X := by
    have hs := complement_split X Q.transpose (by simpa using hQ)
    linarith [frob_nonnegative (X * (1-Q.transpose*Q.transpose.transpose))]
  have hf : P * (P.transpose*A*Q) * Q.transpose = A := by
    calc
      _ = (P*P.transpose)*A*(Q*Q.transpose) := by simp only [Matrix.mul_assoc]
      _ = _ := by simp [hP,hQ]
  have h : P*(P.transpose*A*Q-B)*Q.transpose = A-P*B*Q.transpose := by
    rw [Matrix.mul_sub, Matrix.sub_mul, hf]
  rw [← h]
  exact (hright _).trans (hleft _)

private theorem rank_sub_bound {i j : Type*} [Fintype i] [Fintype j]
    (A B : Matrix i j ℝ) : (A-B).rank ≤ A.rank+B.rank := by
  let S := LinearMap.range A.mulVecLin
  let T := LinearMap.range B.mulVecLin
  have h : LinearMap.range ((A-B).mulVecLin) ≤ S ⊔ T := by
    rintro _ ⟨x,rfl⟩
    have hA : A.mulVecLin x ∈ S := ⟨x,rfl⟩
    have hB : B.mulVecLin x ∈ T := ⟨x,rfl⟩
    simpa only [Matrix.mulVecLin_apply, Matrix.sub_mulVec] using
      (S ⊔ T).sub_mem (Submodule.mem_sup_left hA) (Submodule.mem_sup_right hB)
  exact (Submodule.finrank_mono h).trans (Submodule.finrank_add_le_finrank_add_finrank S T)

theorem virtual_cut_rank {n m i j : Type*}
    [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] [Fintype i] [Fintype j]
    (A : Matrix n m ℝ) (p k : ℕ) (U : Matrix n (Fin p) ℝ) (V : Matrix m (Fin p) ℝ)
    (f : i → n) (g : j → m) (h : (A.submatrix f g).rank ≤ k) :
    ((((1-U*U.transpose)*A*(1-V*V.transpose)).submatrix f g).rank) ≤ k+2*p := by
  let X := U * (U.transpose * A)
  let Y := (((1-U*U.transpose)*A)*V)*V.transpose
  have hEq : ((1-U*U.transpose)*A*(1-V*V.transpose)).submatrix f g =
      A.submatrix f g-X.submatrix f g-Y.submatrix f g := by
    simp only [X,Y,Matrix.mul_sub,Matrix.sub_mul,Matrix.mul_one,Matrix.one_mul,
      Matrix.mul_assoc,Matrix.submatrix_sub]
    rfl
  have hX : (X.submatrix f g).rank ≤ p := by
    refine (Matrix.rank_submatrix_le X f g).trans ?_
    simpa using (Matrix.rank_mul_le_left U _).trans (Matrix.rank_le_card_width U)
  have hY : (Y.submatrix f g).rank ≤ p := by
    refine (Matrix.rank_submatrix_le Y f g).trans ?_
    have hy := Matrix.rank_le_card_height V.transpose
    simpa using (Matrix.rank_mul_le_right (((1-U*U.transpose)*A)*V) V.transpose).trans hy
  rw [hEq]
  have h₁ := rank_sub_bound (A.submatrix f g) (X.submatrix f g)
  have h₂ := rank_sub_bound (A.submatrix f g-X.submatrix f g) (Y.submatrix f g)
  omega

end HSSApprox
