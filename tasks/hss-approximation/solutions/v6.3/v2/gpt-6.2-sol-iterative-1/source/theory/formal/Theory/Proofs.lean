import Theory.Definitions
import Mathlib.Tactic
import Mathlib.Probability.Independence.Integration
import Mathlib.Data.Matrix.ColumnRowPartitioned

open scoped BigOperators ENNReal
open MeasureTheory Matrix ProbabilityTheory

namespace HSSApprox

theorem batchSizeG_exact (L k : ℕ) :
    batchSizeG L k = (66 * L + 4) * k + 1 := by
  simp only [batchSizeG, Fintype.card_fin, p, d, s]
  ring

theorem hss_of_cut_factors (A : Mat L k)
    (hf : ∀ t : Node L, ∃ (U V : Matrix (Inside k t) (Fin k) ℝ)
      (C D : Matrix (Fin k) (Outside k t) ℝ),
      cut A t = U * C ∧ cut A.transpose t = V * D) :
    IsHSS A := by
  intro t
  obtain ⟨U, V, C, D, hU, hV⟩ := hf t
  constructor
  · rw [hU]
    exact (Matrix.rank_mul_le_left U C).trans (by simpa using U.rank_le_card_width)
  · rw [hV]
    exact (Matrix.rank_mul_le_left V D).trans (by simpa using V.rank_le_card_width)

theorem local_nullification {α β γ μ ν υ : Type*}
    [Fintype α] [Fintype β] [Fintype γ] [Fintype μ] [Fintype ν]
    (A : Matrix α β ℝ) (J : Matrix α υ ℝ) (X : Matrix β ν ℝ)
    (G : Matrix β μ ℝ) (H : Matrix μ ν ℝ) (R : Matrix ν γ ℝ)
    (hz : H * R = 0) :
    (J.transpose * (A * (X + G * H))) * R = (J.transpose * (A * X)) * R := by
  simp only [Matrix.mul_add, Matrix.add_mul]
  have hterm : (J.transpose * (A * (G * H))) * R = 0 := by
    simp only [Matrix.mul_assoc, hz, Matrix.mul_zero]
  rw [hterm, add_zero]

private theorem frobTrace {α β : Type*} [Fintype α] [Fintype β]
    (A B : Matrix α β ℝ) : frobDot A B = Matrix.trace (A.transpose * B) := by
  unfold frobDot Matrix.trace
  rw [Finset.sum_comm]
  simp [Matrix.mul_apply]

private theorem frob_add {α β : Type*} [Fintype α] [Fintype β]
    (A B : Matrix α β ℝ) :
    frobSq (A + B) = frobSq A + frobSq B + 2 * frobDot A B := by
  calc
    _ = ∑ i, ∑ j, ((A i j)^2 + (B i j)^2 + 2 * (A i j * B i j)) := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [Matrix.add_apply]
      ring
    _ = _ := by simp only [frobSq, frobDot, Finset.sum_add_distrib, Finset.mul_sum]

theorem frob_pythagoras {α β : Type*} [Fintype α] [Fintype β]
    (A B : Matrix α β ℝ) (h : A.transpose * B = 0) :
    frobSq (A + B) = frobSq A + frobSq B := by
  rw [frob_add, frobTrace, h, Matrix.trace_zero, mul_zero, add_zero]

private theorem frob_nonneg {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℝ) : 0 ≤ frobSq A := by
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

private theorem orth_left {α β γ : Type*} [Fintype α] [Fintype β]
    (P : Matrix α α ℝ) (A : Matrix α β ℝ) (B : Matrix α γ ℝ)
    (hP : P.transpose = P) (hPP : P * P = P) :
    (A - P * A).transpose * (P * B) = 0 := by
  simp only [Matrix.transpose_sub, Matrix.transpose_mul, hP, Matrix.sub_mul,
    Matrix.mul_assoc, ← Matrix.mul_assoc P P B, hPP, sub_self]

theorem left_projection_contraction {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℝ) (P : Matrix α α ℝ)
    (hP : P.transpose = P) (hPP : P * P = P) :
    frobSq (P * A) ≤ frobSq A := by
  have h := frob_pythagoras (A - P * A) (P * A) (orth_left P A A hP hPP)
  rw [sub_add_cancel] at h
  linarith [frob_nonneg (A - P * A)]

theorem two_sided_projection_loss {α β : Type*} [Fintype α] [Fintype β]
    (A : Matrix α β ℝ) (P : Matrix α α ℝ) (Q : Matrix β β ℝ)
    (hP : P.transpose = P) (hPP : P * P = P) :
    frobSq (A - (P * A) * Q) ≤ frobSq (A - P * A) + frobSq (A - A * Q) := by
  have h := frob_pythagoras (A - P * A) (P * (A - A * Q))
    (orth_left P A (A - A * Q) hP hPP)
  have hsum : A - P * A + P * (A - A * Q) = A - (P * A) * Q := by
    rw [Matrix.mul_sub, ← Matrix.mul_assoc]
    abel
  rw [← hsum, h]
  exact add_le_add_right (left_projection_contraction (A - A * Q) P hP hPP) _

theorem gaussian_regression_identity {α β ρ σ : Type*}
    [Fintype α] [Fintype β] [Fintype ρ] [Fintype σ] [DecidableEq ρ]
    (A : Matrix α β ℝ) (Z : Matrix β ρ ℝ) (Ω : Matrix β σ ℝ)
    (D : Matrix σ ρ ℝ) (hx : (Z.transpose * Ω) * D = 1) :
    (((A * Ω) * D) * Z.transpose) =
      (A * Z + (((A - (A * Z) * Z.transpose) * Ω) * D)) * Z.transpose := by
  congr 1
  simp only [Matrix.sub_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Z.transpose Ω D, hx, Matrix.mul_one]
  abel

private theorem bitsign_sq (b : Bool) : bitsign b ^ 2 = 1 := by
  cases b <;> norm_num [bitsign]

private theorem bitsign_not (b : Bool) : bitsign (!b) = -bitsign b := by
  cases b <;> norm_num [bitsign]

private def bitFlip {β : Type*} [DecidableEq β] (i : β) : (β → Bool) ≃ (β → Bool) := by
  let f : (β → Bool) → (β → Bool) := fun e => Function.update e i (!e i)
  have hff : Function.Involutive f := by
    intro e
    funext j
    by_cases h : j = i
    · subst j
      simp [f]
    · simp [f, Function.update_of_ne h]
  exact ⟨f, f, hff, hff⟩

theorem sign_second_moment {β : Type*} [Fintype β] [DecidableEq β] (i j : β) :
    avgBits (fun e => bitsign (e i) * bitsign (e j)) = if i = j then 1 else 0 := by
  by_cases h : i = j
  · subst j
    simp [avgBits, ← pow_two, bitsign_sq]
  · have hr := (bitFlip i).sum_comp (fun e => bitsign (e i) * bitsign (e j))
    have hterm (e : β → Bool) :
        bitsign ((bitFlip i) e i) * bitsign ((bitFlip i) e j) =
          -(bitsign (e i) * bitsign (e j)) := by
      change bitsign (Function.update e i (!e i) i) *
        bitsign (Function.update e i (!e i) j) = _
      simp [Function.update_of_ne (Ne.symm h), bitsign_not]
    simp only [hterm, Finset.sum_neg_distrib] at hr
    have hz : (∑ e : β → Bool, bitsign (e i) * bitsign (e j)) = 0 := by linarith
    simp [h, avgBits, hz]

theorem signed_matvec_entry {α β μ ν : Type*} [Fintype β] [Fintype ν] [DecidableEq ν]
    (M : Matrix (α × μ) (β × ν) ℝ) (i : α) (j : β) (e : β → Bool) (a : μ) (b : ν) :
    signedEstimate M i j e a b =
      bitsign (e j) * ∑ u : β, bitsign (e u) * blockAt M i u a b := by
  simp only [signedEstimate, Matrix.mul_apply, Fintype.sum_prod_type, signedTest, blockAt,
    Matrix.submatrix_apply, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    mul_comm (bitsign (e _))]

private theorem bits_avg_sum {β γ : Type*} [Fintype β] [DecidableEq β] [Fintype γ]
    (f : (β → Bool) → γ → ℝ) :
    avgBits (fun e => ∑ j, f e j) = ∑ j, avgBits (fun e => f e j) := by
  unfold avgBits
  rw [Finset.sum_comm, Finset.sum_div]

private theorem bits_avg_scale {β : Type*} [Fintype β] [DecidableEq β]
    (c : ℝ) (f : (β → Bool) → ℝ) :
    avgBits (fun e => c * f e) = c * avgBits f := by
  simp only [avgBits, Finset.mul_sum, Finset.sum_div, ← mul_div_assoc]

private theorem sign_linear_variance {β : Type*} [Fintype β] [DecidableEq β]
    (c : β → ℝ) :
    avgBits (fun e => (∑ j : β, c j * bitsign (e j))^2) = ∑ j, (c j)^2 := by
  have point (e : β → Bool) :
      (∑ j : β, c j * bitsign (e j))^2 =
        ∑ i : β, ∑ j : β, (c i * c j) * (bitsign (e i) * bitsign (e j)) := by
    rw [pow_two, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp_rw [point, bits_avg_sum, bits_avg_scale, sign_second_moment]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [pow_two, mul_ite]

private theorem guarded_sum {β : Type*} [Fintype β] [DecidableEq β]
    (j : β) (f : β → ℝ) :
    (∑ v : β, if v = j then 0 else f v) = ∑ v ∈ Finset.univ.erase j, f v := by
  have hs : Finset.univ.filter (fun v : β => ¬ v = j) = Finset.univ.erase j := by
    ext v
    simp
  rw [← hs, Finset.sum_filter]
  simp only [ite_not]

theorem signed_block_variance {α β μ ν : Type*}
    [Fintype β] [Fintype μ] [Fintype ν] [DecidableEq β] [DecidableEq ν]
    (M : Matrix (α × μ) (β × ν) ℝ) (i : α) (j : β) :
    avgBits (fun e => frobSq (signedEstimate M i j e - blockAt M i j)) =
      ∑ v ∈ Finset.univ.erase j, frobSq (blockAt M i v) := by
  have hpt (a : μ) (b : ν) (e : β → Bool) :
      ((signedEstimate M i j e - blockAt M i j) a b)^2 =
      (∑ v : β, (if v = j then 0 else blockAt M i v a b) * bitsign (e v))^2 := by
    rw [Matrix.sub_apply, signed_matvec_entry]
    let f := fun v : β => bitsign (e v) * blockAt M i v a b
    have hf : (∑ v : β, f v) = (∑ v ∈ Finset.univ.erase j, f v) + f j := by
      rw [Finset.sum_erase_add _ _ (Finset.mem_univ j)]
    have hg :
        (∑ v : β, (if v = j then 0 else blockAt M i v a b) * bitsign (e v)) =
        ∑ v ∈ Finset.univ.erase j, f v := by
      rw [← guarded_sum j f]
      exact Finset.sum_congr rfl fun v _ => by
        by_cases h : v = j <;> simp [f, h, mul_comm]
    change (bitsign (e j) * (∑ v, f v) - blockAt M i j a b)^2 = _
    rw [hf, hg, mul_add]
    have he : bitsign (e j) * f j = blockAt M i j a b := by
      change bitsign (e j) * (bitsign (e j) * blockAt M i j a b) = _
      rw [← mul_assoc, ← pow_two, bitsign_sq, one_mul]
    rw [he, add_sub_cancel_right, mul_pow, bitsign_sq, one_mul]
  simp_rw [frobSq, bits_avg_sum, hpt, sign_linear_variance]
  trans ∑ a : μ, ∑ b : ν, ∑ v ∈ Finset.univ.erase j, (blockAt M i v a b)^2
  · refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    simpa only [ite_pow, zero_pow (by decide : (2 : ℕ) ≠ 0)] using
      (guarded_sum j (fun v => (blockAt M i v a b)^2))
  · calc
      _ = ∑ a : μ, ∑ v ∈ Finset.univ.erase j, ∑ b : ν, (blockAt M i v a b)^2 :=
        Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
      _ = _ := Finset.sum_comm

theorem forward_displacement {ι κ σ : Type*}
    [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]
    (a : ι → ℝ) (b : κ → ℝ) (A : Matrix ι κ ℝ) (Ω : Matrix κ σ ℝ) :
    forwardDisp a b A Ω = disp a b A * Ω := by
  ext i j
  simp only [forwardDisp, Matrix.add_apply, Matrix.diagonal_mul]
  rw [Matrix.mul_apply (M := A) (N := Ω),
    Matrix.mul_apply (M := A) (N := Matrix.diagonal b * Ω),
    Matrix.mul_apply (M := disp a b A) (N := Ω)]
  simp only [Matrix.diagonal_mul]
  change a i * (∑ l, A i l * Ω l j) + (∑ l, A i l * (b l * Ω l j)) =
    ∑ l, (a i + b l) * A i l * Ω l j
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

theorem displacement_response (op : SVDOps) (a b : Idx L k → ℝ)
    (A : Mat L k) (Ω : Small (n L k) (spanS k)) :
    dispEst op a b A Ω = rf op (disp a b A) Ω := by
  have ht : disp b a A.transpose = (disp a b A).transpose := by
    ext i j
    exact congrArg (fun x : ℝ => x * A j i) (add_comm _ _)
  simp [dispEst, rf, forward_displacement, ht]

theorem batchSizeD_bound (k : ℕ) (hk : 1 ≤ k) :
    batchSizeD k = 8 * k + 8 ∧ batchSizeD k ≤ 16 * k := by
  simp only [batchSizeD, spanS, Fintype.card_fin]
  omega

private theorem frob_triangle_sq {α β : Type*} [Fintype α] [Fintype β]
    (X Y : Matrix α β ℝ) :
    frobSq (X + Y) ≤ 2 * frobSq X + 2 * frobSq Y := by
  simp only [frobSq, Matrix.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  nlinarith [sq_nonneg (X i j - Y i j)]

private theorem frob_displacement_bounds {ι κ : Type*} [Fintype ι] [Fintype κ]
    (a : ι → ℝ) (b : κ → ℝ) (ha : ∀ i, 1 ≤ a i ∧ a i ≤ 2)
    (hb : ∀ j, 1 ≤ b j ∧ b j ≤ 2) (A M T : Matrix ι κ ℝ) :
    frobSq (disp a b A - disp a b M) ≤ 16 * frobSq (A - M) ∧
    frobSq (A - undisp a b T) ≤ (1/4 : ℝ) * frobSq (disp a b A - T) := by
  constructor
  · simp only [frobSq, disp, Matrix.sub_apply, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    have hhi : a i + b j ≤ 4 := by linarith [(ha i).2, (hb j).2]
    have hlo : 0 ≤ a i + b j := by linarith [(ha i).1, (hb j).1]
    have hh : (a i + b j)^2 ≤ 16 := by nlinarith
    have hm := mul_le_mul_of_nonneg_right hh (sq_nonneg (A i j - M i j))
    convert hm using 1 <;> ring
  · simp only [frobSq, disp, undisp, Matrix.sub_apply, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    let c : ℝ := a i + b j
    have hc : 2 ≤ c := by dsimp [c]; linarith [(ha i).1, (hb j).1]
    have hp : 0 < c := by linarith
    change (A i j - T i j / c)^2 ≤ 1/4 * (c * A i j - T i j)^2
    rw [sub_div' (ne_of_gt hp), div_pow]
    rw [div_le_iff₀ (sq_pos_of_pos hp)]
    have hc2 : 4 ≤ c^2 := by nlinarith
    have hl := mul_le_mul_of_nonneg_left hc2 (sq_nonneg (c * A i j - T i j))
    nlinarith only [hl]

private instance iidMatrix_prob (m n : ℕ) : IsProbabilityMeasure (iidMatrix m n) := by
  change IsProbabilityMeasure (Measure.pi (fun _ : Fin m =>
    Measure.pi (fun _ : Fin n => ProbabilityTheory.gaussianReal 0 1)))
  infer_instance

/- The HMT hypothesis is the squared-error Gaussian range-finder bound
   (Halko--Martinsson--Tropp 2011, proof of T10.5 and Prop. 10.2),
   relaxed to factor 2 at 2k+2 columns. The explicit compression hypothesis
   is Amsel et al. 2026, T6, with exact SVDs/diagonal blocks. -/
theorem robust_displacement (L k : ℕ) (hL : 1 ≤ L) (_hk : 1 ≤ k) (op : SVDOps)
    (a b : Idx L k → ℝ) (ha : ∀ i, 1 ≤ a i ∧ a i ≤ 2)
    (hb : ∀ j, 1 ≤ b j ∧ b j ≤ 2)
    (compress : Mat L k → Mat L k)
    (hcmp : ∀ M : Mat L k, IsHSS (compress M) ∧
      ∀ C : Mat L k, IsHSS C →
        frobSq (M - compress M) ≤ (2 * L : ℝ) * frobSq (M - C))
    (A C D : Mat L k) (hC : IsHSS C) (hD : (disp a b D).rank ≤ k)
    (hhmt : (disp a b D).rank ≤ k →
      (∫⁻ Ω, ENNReal.ofReal (frobSq (disp a b A - rf op (disp a b A) Ω))
              ∂iidMatrix (n L k) (spanS k)) ≤
        ENNReal.ofReal (2 * frobSq (disp a b A - disp a b D)))
    (hm : AEMeasurable
      (fun Ω => ENNReal.ofReal (frobSq (disp a b A - rf op (disp a b A) Ω)))
      (iidMatrix (n L k) (spanS k))) :
    (∀ Ω, IsHSS (dispOutput op a b compress A Ω)) ∧
    (∫⁻ Ω, ENNReal.ofReal (frobSq (A - dispOutput op a b compress A Ω))
        ∂iidMatrix (n L k) (spanS k)) ≤
      ENNReal.ofReal (8 * L * frobSq (A - C) + 80 * L * frobSq (A - D)) := by
  constructor
  · intro Ω
    exact (hcmp _).1
  let ell : ℝ := L
  have hell : 1 ≤ ell := by
    dsimp [ell]
    exact_mod_cast hL
  let T := disp a b A
  let E := fun Ω : Small (n L k) (spanS k) => frobSq (T - rf op T Ω)
  have hpoint (Ω : Small (n L k) (spanS k)) :
      frobSq (A - dispOutput op a b compress A Ω) ≤
        8 * ell * frobSq (A - C) + (5/2) * ell * E Ω := by
    let P := undisp a b (rf op T Ω)
    have heq : dispOutput op a b compress A Ω = compress P := by
      simp [dispOutput, P, T, displacement_response]
    have h1 := frob_triangle_sq (A - P) (P - compress P)
    have h2 := frob_triangle_sq (P - A) (A - C)
    have h3 := (hcmp P).2 C hC
    have h4 : frobSq (A - P) ≤ (1/4) * E Ω :=
      (frob_displacement_bounds a b ha hb A D (rf op T Ω)).2
    have h5 : frobSq (P - A) = frobSq (A - P) := by
      unfold frobSq
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      simp only [Matrix.sub_apply]
      ring
    have e1 : A - P + (P - compress P) = A - compress P := by abel
    have e2 : P - A + (A - C) = P - C := by abel
    rw [e1] at h1
    rw [e2, h5] at h2
    change frobSq (P - compress P) ≤ (2 * ell) * frobSq (P - C) at h3
    rw [heq]
    calc
      _ ≤ 8 * ell * frobSq (A - C) + (2+8*ell) * frobSq (A - P) := by
        nlinarith [mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * ell)]
      _ ≤ _ := by
        have e := frob_nonneg (T - rf op T Ω)
        change 0 ≤ E Ω at e
        have e4 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 2 + 8*ell)
        nlinarith [mul_nonneg (sub_nonneg.mpr hell) e]
  have hD1 := (frob_displacement_bounds a b ha hb A D (disp a b A)).1
  have hTail : (∫⁻ Ω, ENNReal.ofReal (E Ω) ∂iidMatrix (n L k) (spanS k)) ≤
        ENNReal.ofReal (32 * frobSq (A - D)) := by
    refine (hhmt hD).trans (ENNReal.ofReal_le_ofReal ?_)
    linarith
  have hn (Ω : Small (n L k) (spanS k)) : 0 ≤ E Ω := frob_nonneg _
  have hCpos : 0 ≤ 8 * ell * frobSq (A - C) := by
    exact mul_nonneg (by positivity) (frob_nonneg _)
  have hcoef : 0 ≤ (5/2 : ℝ) * ell := by positivity
  have hEpos (Ω : Small (n L k) (spanS k)) : 0 ≤ (5/2 : ℝ) * ell * E Ω :=
    mul_nonneg hcoef (hn Ω)
  apply le_trans (lintegral_mono (fun Ω => ENNReal.ofReal_le_ofReal (hpoint Ω)))
  simp_rw [ENNReal.ofReal_add hCpos (hEpos _), ENNReal.ofReal_mul hcoef]
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_const_mul'' _ hm]
  have hw : ENNReal.ofReal ((5/2 : ℝ) * ell) *
        (∫⁻ Ω, ENNReal.ofReal (E Ω) ∂iidMatrix (n L k) (spanS k)) ≤
        ENNReal.ofReal ((5/2 : ℝ) * ell) * ENNReal.ofReal (32 * frobSq (A - D)) := by
    gcongr
  refine (add_le_add_right hw _).trans ?_
  have hposD : 0 ≤ (5/2 : ℝ) * ell * (32 * frobSq (A - D)) :=
    mul_nonneg hcoef (mul_nonneg (by norm_num) (frob_nonneg _))
  rw [← ENNReal.ofReal_mul hcoef, ← ENNReal.ofReal_add hCpos hposD]
  apply ENNReal.ofReal_le_ofReal
  dsimp [ell]
  ring_nf
  exact le_rfl

theorem comm_batch_bound (k : ℕ) (hk : 1 ≤ k) :
    commBatchBound k = 130*k+64 ∧ commBatchBound k ≤ 194*k := by
  simp only [commBatchBound, commWidth, Fintype.card_fin]
  omega

private theorem mag4_eq (w : Fin 4 → ℝ) (l : Fin 4) :
    mag4 w = otherMag w l + (w l)^2 := by
  exact (Finset.sum_erase_add _ _ (Finset.mem_univ l)).symm

theorem merge_four_pointwise (w v : Fin 4 → ℝ) (truth : ℝ)
    (h : ∀ l, 0 < otherMag w l) :
    (mergeEntry w v - truth)^2 ≤
      ∑ l, ((v l - w l * truth)^2) / otherMag w l := by
  have hp : 0 < mag4 w := by
    rw [mag4_eq w 0]
    linarith [h 0, sq_nonneg (w 0)]
  have he :
      mergeEntry w v - truth =
      (∑ l, w l * (v l - w l * truth)) / mag4 w := by
    unfold mergeEntry
    rw [div_sub' (ne_of_gt hp)]
    congr 1
    unfold mag4
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [he, div_pow]
  calc
    _ ≤ (∑ l, (v l - w l * truth)^2) / mag4 w := by
      apply (div_le_iff₀ (sq_pos_of_pos hp)).2
      have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ w
        (fun l => v l - w l * truth)
      have eq : (∑ l, (v l - w l * truth)^2) / mag4 w * (mag4 w)^2 =
               mag4 w * ∑ l, (v l - w l * truth)^2 := by
        rw [pow_two (mag4 w), ← mul_assoc, div_mul_cancel₀ _ (ne_of_gt hp), mul_comm]
      rw [eq]
      exact hc
    _ ≤ _ := by
      rw [Finset.sum_div]
      refine Finset.sum_le_sum fun l _ => ?_
      have hl : otherMag w l ≤ mag4 w := by
        rw [mag4_eq w l]
        linarith [sq_nonneg (w l)]
      exact div_le_div_of_nonneg_left (sq_nonneg _) (h l) hl

open scoped ProbabilityTheory in
theorem merge_four_expected {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (w v : Ω → Fin 4 → ℝ) (truth : ℝ)
    (hw : ∀ l, Measurable (fun ω => w ω l))
    (hv : ∀ l, Measurable (fun ω => v ω l))
    (hpos : ∀ᵐ ω ∂μ, ∀ l, 0 < otherMag (w ω) l)
    (hindep : ∀ l, IndepFun
      (fun ω => ENNReal.ofReal ((v ω l - w ω l * truth)^2))
      (fun ω => ENNReal.ofReal ((otherMag (w ω) l)⁻¹)) μ)
    (hinv : ∀ l, (∫⁻ ω, ENNReal.ofReal ((otherMag (w ω) l)⁻¹) ∂μ) ≤ 1/2) :
    (∫⁻ ω, ENNReal.ofReal ((mergeEntry (w ω) (v ω) - truth)^2) ∂μ) ≤
      (1/2 : ℝ≥0∞) * ∑ l, ∫⁻ ω, ENNReal.ofReal ((v ω l - w ω l * truth)^2) ∂μ := by
  let F := fun l (ω : Ω) => ENNReal.ofReal ((v ω l - w ω l * truth)^2)
  let G := fun l (ω : Ω) => ENNReal.ofReal ((otherMag (w ω) l)⁻¹)
  have hf (l) : Measurable (F l) := by dsimp [F]; fun_prop
  have hg (l) : Measurable (G l) := by
    dsimp [G, otherMag]
    fun_prop
  have hpt : ∀ᵐ ω ∂μ, ENNReal.ofReal ((mergeEntry (w ω) (v ω) - truth)^2) ≤
      ∑ l, F l ω * G l ω := by
    filter_upwards [hpos] with ω hω
    apply (ENNReal.ofReal_le_ofReal (merge_four_pointwise _ _ _ hω)).trans
    have hr (l : Fin 4) :
        ENNReal.ofReal ((v ω l - w ω l * truth)^2 / otherMag (w ω) l) =
        F l ω * G l ω := by
      simp only [F, G, div_eq_mul_inv, ENNReal.ofReal_mul (sq_nonneg _)]
    rw [ENNReal.ofReal_sum_of_nonneg]
    · exact le_of_eq (Finset.sum_congr rfl fun l _ => hr l)
    · exact fun l _ => div_nonneg (sq_nonneg _) (hω l).le
  apply (lintegral_mono_ae hpt).trans
  rw [lintegral_finsetSum Finset.univ (f := fun l => fun ω => F l ω * G l ω)
        (fun l _ => (hf l).mul (hg l))]
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun l _ => ?_
  rw [lintegral_mul_eq_lintegral_mul_lintegral_of_indepFun'' (hf l).aemeasurable
         (hg l).aemeasurable (hindep l), mul_comm]
  gcongr
  exact hinv l

private theorem lintegral_frobSq {Ω α β : Type*} [MeasurableSpace Ω]
    [Fintype α] [Fintype β] (μ : Measure Ω)
    (A : Ω → Matrix α β ℝ) (ha : ∀ i j, Measurable (fun ω => A ω i j)) :
    (∫⁻ ω, ENNReal.ofReal (frobSq (A ω)) ∂μ) =
      ∑ i, ∑ j, ∫⁻ ω, ENNReal.ofReal ((A ω i j)^2) ∂μ := by
  let E := fun (i : α) (j : β) (ω : Ω) => ENNReal.ofReal ((A ω i j)^2)
  have hm (i j) : Measurable (E i j) := by
    dsimp [E]
    fun_prop
  have h (ω : Ω) : ENNReal.ofReal (frobSq (A ω)) = ∑ i, ∑ j, E i j ω := by
    unfold frobSq
    rw [ENNReal.ofReal_sum_of_nonneg]
    · refine Finset.sum_congr rfl fun i _ => ?_
      rw [ENNReal.ofReal_sum_of_nonneg (fun j _ => sq_nonneg (A ω i j))]
    · exact fun i _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  simp_rw [h]
  rw [lintegral_finsetSum Finset.univ (f := fun i ω => ∑ j, E i j ω) (fun i _ => by
    exact Finset.measurable_sum _ (fun j _ => hm i j))]
  exact Finset.sum_congr rfl (fun i _ =>
    lintegral_finsetSum Finset.univ (fun j _ => hm i j))

theorem merge_four_frobSq {Ω α β : Type*} [MeasurableSpace Ω] [Fintype α]
    [DecidableEq β] (μ : Measure Ω) (leaf : α → β) (T : Matrix α α ℝ)
    (w : Ω → Fin 4 → α → α → ℝ) (M : Ω → Fin 4 → Matrix α α ℝ)
    (hw : ∀ l i j, Measurable (fun ω => w ω l i j))
    (hm : ∀ l i j, Measurable (fun ω => M ω l i j))
    (hpos : ∀ i j, leaf i ≠ leaf j → ∀ᵐ ω ∂μ, ∀ l,
      0 < otherMag (fun r => w ω r i j) l)
    (hindep : ∀ i j, leaf i ≠ leaf j → ∀ l, IndepFun
      (fun ω => ENNReal.ofReal ((commErr T (w ω) (M ω) l i j)^2))
      (fun ω => ENNReal.ofReal ((otherMag (fun r => w ω r i j) l)⁻¹)) μ)
    (hinv : ∀ i j, leaf i ≠ leaf j → ∀ l,
      (∫⁻ ω, ENNReal.ofReal ((otherMag (fun r => w ω r i j) l)⁻¹) ∂μ) ≤ 1/2) :
    (∫⁻ ω, ENNReal.ofReal (frobSq (mergeOff leaf (w ω) (M ω) - offMask leaf T)) ∂μ) ≤
      (1/2 : ℝ≥0∞) * ∑ l, ∫⁻ ω,
        ENNReal.ofReal (frobSq (commErr T (w ω) (M ω) l)) ∂μ := by
  let E := fun l i j => ∫⁻ ω, ENNReal.ofReal ((commErr T (w ω) (M ω) l i j)^2) ∂μ
  have mea (i j) :
      Measurable (fun ω => (mergeOff leaf (w ω) (M ω) - offMask leaf T) i j) := by
    by_cases h : leaf i = leaf j
    · simp only [Matrix.sub_apply, mergeOff, offMask, h, ite_true, sub_self]
      exact measurable_const
    · simp only [Matrix.sub_apply, mergeOff, offMask, h, ite_false, mergeEntry, mag4]
      fun_prop
  have mer (l : Fin 4) (i j) : Measurable (fun ω => commErr T (w ω) (M ω) l i j) := by
    unfold commErr
    fun_prop
  rw [lintegral_frobSq μ _ mea]
  simp_rw [lintegral_frobSq μ _ (mer _)]
  change (∑ i : α, ∑ j : α, ∫⁻ ω, ENNReal.ofReal
    (((mergeOff leaf (w ω) (M ω) - offMask leaf T) i j)^2) ∂μ) ≤
      (1/2 : ℝ≥0∞) * ∑ l, ∑ i, ∑ j, E l i j
  have hs : (∑ l, ∑ i, ∑ j, E l i j) = ∑ i, ∑ j, ∑ l, E l i j := by
    calc
      _ = ∑ i, ∑ l, ∑ j, E l i j := Finset.sum_comm
      _ = _ := Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
  rw [hs]
  simp_rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  by_cases h : leaf i = leaf j
  · simp [mergeOff, offMask, h]
  · simpa [mergeOff, offMask, h, commErr, E, Finset.mul_sum] using
      (merge_four_expected μ (fun ω l => w ω l i j) (fun ω l => M ω l i j)
        (T i j) (fun l => hw l i j) (fun l => hm l i j)
        (hpos i j h) (hindep i j h) (hinv i j h))

private theorem frobSq_blocks {β ν : Type*} [Fintype β] [Fintype ν]
    (A : Matrix (β × ν) (β × ν) ℝ) :
    frobSq A = ∑ i, ∑ j, frobSq (blockAt A i j) := by
  simp only [frobSq, Fintype.sum_prod_type, blockAt, Matrix.submatrix_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_comm

private theorem bits_avg_const {β : Type*} [Fintype β] [DecidableEq β] (x : ℝ) :
    avgBits (fun _ : β → Bool => x) = x := by
  have hc : (Fintype.card (β → Bool) : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  simp [avgBits, hc]

theorem signed_diagonal_finish {β ν : Type*}
    [Fintype β] [Fintype ν] [DecidableEq β] [DecidableEq ν]
    (A M : Matrix (β × ν) (β × ν) ℝ) :
    avgBits (fun e => frobSq (A - diagonalFinish M (A * signedTest e) e)) =
      2 * frobSq (offMask Prod.fst (A - M)) := by
  let R := A - M
  have hb (e : β → Bool) (i j : β) :
      blockAt (A - diagonalFinish M (A * signedTest e) e) i j =
        if i = j then blockAt R i i - signedEstimate R i i e else blockAt R i j := by
    ext a b
    by_cases h : i = j
    · subst j
      simp only [ite_true, blockAt, diagonalFinish, Matrix.submatrix_apply, Matrix.sub_apply,
        signedEstimate, R]
      rw [Matrix.sub_mul, Matrix.sub_apply]
      ring
    · simp [h, blockAt, diagonalFinish, R]
  have hn (C D : Matrix ν ν ℝ) : frobSq (C - D) = frobSq (D - C) := by
    unfold frobSq
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    simp only [Matrix.sub_apply]
    ring
  have ho (i j : β) :
      frobSq (blockAt (offMask Prod.fst R) i j) =
        if i = j then 0 else frobSq (blockAt R i j) := by
    by_cases h : i = j <;> simp [h, frobSq, blockAt, offMask]
  change avgBits (fun e => frobSq (A - diagonalFinish M (A * signedTest e) e)) =
    2 * frobSq (offMask Prod.fst R)
  rw [frobSq_blocks (offMask Prod.fst R)]
  simp_rw [ho]
  simp_rw [frobSq_blocks, bits_avg_sum, hb]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  let g := fun j => frobSq (blockAt R i j)
  have hi (j : β) :
      avgBits (fun e => frobSq
          (if i = j then blockAt R i i - signedEstimate R i i e else blockAt R i j)) =
      if j = i then ∑ v ∈ Finset.univ.erase i, g v else g j := by
    by_cases h : j = i
    · subst j
      simp only [ite_true, hn (blockAt R i i), signed_block_variance, g]
    · simp [h, Ne.symm h, bits_avg_const, g]
  simp_rw [hi]
  have hs : ∀ j : β,
      (if j = i then ∑ v ∈ Finset.univ.erase i, g v else g j) =
      (if j = i then ∑ v ∈ Finset.univ.erase i, g v else 0) +
        (if j = i then 0 else g j) := by
    intro j
    split <;> simp_all
  simp_rw [hs, Finset.sum_add_distrib, guarded_sum]
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hfix : (∑ j : β, if i = j then 0 else g j) =
      ∑ j ∈ Finset.univ.erase i, g j := by
    rw [← guarded_sum i g]
    exact Finset.sum_congr rfl fun j _ => by
      by_cases h : i = j <;> simp [h, eq_comm]
  change _ = 2 * ∑ j : β, if i = j then 0 else g j
  rw [hfix]
  ring

private theorem comm_truth_eq (g : Fin (2^L) → ℝ) (T : Mat L k) :
    commTruth g T = labelDiag g * T - T * labelDiag g := by
  ext i j
  simp only [commTruth, labelDelta, labelDiag, Matrix.sub_apply,
    Matrix.diagonal_mul, Matrix.mul_diagonal]
  ring

theorem commutator_oracle_response (op : SVDOps) (a b : Idx L k → ℝ)
    (g : Fin (2^L) → ℝ) (A : Mat L k) (Ω : Small (n L k) (commWidth k)) :
    commEstimate op a b g A Ω = commRF op (commTruth g (disp a b A)) Ω := by
  have fw {q : ℕ} (X : Small (n L k) q) (c d : Idx L k → ℝ) (B : Mat L k) :
      commForward c d g B X = commTruth g (disp c d B) * X := by
    simp only [commForward, forward_displacement, comm_truth_eq, Matrix.sub_mul, Matrix.mul_assoc]
  have bw : commTruth g (disp b a A.transpose) = -(commTruth g (disp a b A)).transpose := by
    ext i j
    simp only [commTruth, labelDelta, disp, Matrix.transpose_apply, Matrix.neg_apply]
    ring
  simp only [commEstimate, commRF, fw, bw, Matrix.neg_mul, neg_neg]

theorem commutator_rank_from_factor (g : Fin (2^L) → ℝ)
    (U : Small (n L k) k) (V : Small k (n L k)) (H : Mat L k)
    (hz : ∀ i j, leafKey i ≠ leafKey j → H i j = 0) :
    (commTruth g (U * V + H)).rank ≤ 2*k := by
  have hH : commTruth g H = 0 := by
    ext i j
    by_cases h : leafKey i = leafKey j
    · simp [commTruth, labelDelta, h]
    · simp [commTruth, hz i j h]
  have hU : commTruth g (U * V + H) = commTruth g (U * V) := by
    ext i j
    have ht := congrFun (congrFun hH i) j
    simp only [commTruth, Matrix.zero_apply] at ht
    simp only [commTruth, Matrix.add_apply, mul_add, ht, add_zero]
  rw [hU, comm_truth_eq]
  let X := Matrix.fromCols (labelDiag g * U) U
  let Y := Matrix.fromRows V (-(V * labelDiag g))
  have eq : labelDiag g * (U * V) - (U * V) * labelDiag g = X * Y := by
    simp [X, Y, Matrix.fromCols_mul_fromRows, Matrix.mul_assoc, sub_eq_add_neg]
  rw [eq]
  exact (Matrix.rank_mul_le_left X Y).trans (by
    simpa [Fintype.card_sum, two_mul] using X.rank_le_card_width)

private theorem frobSq_reindex {α β : Type*} [Fintype α] [Fintype β]
    (e : β ≃ α) (M : Matrix α α ℝ) : frobSq (M.submatrix e e) = frobSq M := by
  simp only [frobSq, Matrix.submatrix_apply]
  calc
    _ = ∑ i : β, ∑ j : α, (M (e i) j)^2 :=
      Finset.sum_congr rfl (fun i _ => e.sum_comp (fun j => (M (e i) j)^2))
    _ = _ := e.sum_comp (fun i => ∑ j, (M i j)^2)

theorem signed_physical_finish (A P : Mat L k) :
    avgBits (fun e => frobSq (A - completePhys P e (diagAnswer A e))) =
      2 * frobSq (offMask leafKey (A - P)) := by
  have he (e : Fin (2^L) → Bool) :
      frobSq (A - completePhys P e (diagAnswer A e)) =
        frobSq (leafReindex A - diagonalFinish (leafReindex P) (diagAnswer A e) e) := by
    rw [← frobSq_reindex (leafCoord L k) (A - completePhys P e _)]
    congr 1
    ext i j
    simp [leafReindex, completePhys, physReindex]
  have ho : frobSq (offMask leafKey (A - P)) =
          frobSq (offMask Prod.fst (leafReindex A - leafReindex P)) := by
    rw [← frobSq_reindex (leafCoord L k) (offMask leafKey (A - P))]
    congr 1
    ext i j
    simp [leafReindex, offMask, leafKey]
  simp_rw [he, ho, diagAnswer]
  exact signed_diagonal_finish (leafReindex A) (leafReindex P)

private theorem avgBits_mono {β : Type*} [Fintype β] [DecidableEq β]
    {f g : (β → Bool) → ℝ} (h : ∀ e, f e ≤ g e) : avgBits f ≤ avgBits g := by
  unfold avgBits
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun e _ => h e) (by positivity)

private theorem avgBits_affine {β : Type*} [Fintype β] [DecidableEq β]
    (c d : ℝ) (f : (β → Bool) → ℝ) :
    avgBits (fun e => c + d * f e) = c + d * avgBits f := by
  have ha := bits_avg_const (β := β) c
  have hb := bits_avg_scale d f
  unfold avgBits at ha hb ⊢
  rw [Finset.sum_add_distrib, add_div, ha, hb]

private theorem recompress_pointwise (L k : ℕ) (comp : Mat L k → Mat L k)
    (A C P : Mat L k)
    (hC : frobSq (P - comp P) ≤ (2*L : ℝ)*frobSq (P-C)) :
    frobSq (A-comp P) ≤ 8*L*frobSq (A-C) + (2+8*L)*frobSq (A-P) := by
  have h1 := frob_triangle_sq (A-P) (P-comp P)
  have h2 := frob_triangle_sq (P-A) (A-C)
  have e1 : A-P+(P-comp P) = A-comp P := by abel
  have e2 : P-A+(A-C) = P-C := by abel
  have e3 : frobSq (P-A) = frobSq (A-P) := by
    unfold frobSq
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      simp only [Matrix.sub_apply]
      ring
  rw [e1] at h1
  rw [e2, e3] at h2
  nlinarith [mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2*(L:ℝ))]

private theorem lintegral_affine_bound {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (f g : Ω → ℝ)
    (c d z : ℝ) (hc : 0 ≤ c) (hd : 0 ≤ d) (hz : 0 ≤ z)
    (ng : ∀ ω, 0 ≤ g ω) (mg : AEMeasurable (fun ω => ENNReal.ofReal (g ω)) μ)
    (hp : ∀ ω, f ω ≤ c + d * g ω)
    (hi : (∫⁻ ω, ENNReal.ofReal (g ω) ∂μ) ≤ ENNReal.ofReal z) :
    (∫⁻ ω, ENNReal.ofReal (f ω) ∂μ) ≤ ENNReal.ofReal (c+d*z) := by
  apply (lintegral_mono (fun ω => ENNReal.ofReal_le_ofReal (hp ω))).trans
  simp_rw [ENNReal.ofReal_add hc (mul_nonneg hd (ng _)), ENNReal.ofReal_mul hd]
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_const_mul'' _ mg, ENNReal.ofReal_add hc (mul_nonneg hd hz), ENNReal.ofReal_mul hd]
  gcongr

private instance stageLaw_prob (L k : ℕ) : IsProbabilityMeasure (stageLaw L k) := by
  unfold stageLaw gaussianLabels
  infer_instance

private instance labelLaw_prob (L k : ℕ) : IsProbabilityMeasure (labelLaw L k) := by
  unfold labelLaw
  infer_instance

theorem scalar_leaveout_independent {S : Type*} [MeasurableSpace S] (μ : Measure S)
    [IsProbabilityMeasure μ] (delta err : S → ℝ)
    (md : Measurable delta) (me : Measurable err) (l : Fin 4) :
    IndepFun (fun ω : Fin 4 → S => ENNReal.ofReal ((err (ω l))^2))
      (fun ω : Fin 4 → S => ENNReal.ofReal ((otherMag (fun r => delta (ω r)) l)⁻¹))
      (Measure.pi (fun _ => μ)) := by
  let F : ℝ×ℝ → ℝ≥0∞ := fun x => ENNReal.ofReal x.2
  let G : ℝ×ℝ → ℝ≥0∞ := fun x => ENNReal.ofReal x.1⁻¹
  let X := fun (a : S) => ((delta a)^2, (err a)^2)
  have hx : Measurable X := by dsimp [X]; fun_prop
  let R := fun (r : Fin 4) (ω : Fin 4 → S) => X (ω r)
  have hi : iIndepFun R (Measure.pi (fun _ => μ)) :=
    iIndepFun_pi (X := fun _ => X) (fun _ => hx.aemeasurable)
  have hR : ∀ r, Measurable (R r) := by
    intro r
    exact hx.comp (measurable_pi_apply r)
  have h := hi.indepFun_finsetSum_of_notMem hR (i := l) (s := Finset.univ.erase l)
    (Finset.notMem_erase l _)
  have h' := h.symm.comp (show Measurable F by dsimp [F]; fun_prop)
    (show Measurable G by dsimp [G]; fun_prop)
  simpa [F, G, R, X, Function.comp_def, otherMag, Finset.sum_apply, Prod.fst_sum] using h'

private theorem label_entry_meas (i j : Idx L k) :
    Measurable (fun g : Fin (2^L) → ℝ => labelDelta g i j) :=
  (measurable_pi_apply (leafKey i)).sub (measurable_pi_apply (leafKey j))

set_option maxHeartbeats 1200000 in
private theorem stage_matrix_meas (op : SVDOps) (lit : CommLiterature L k op)
    (a b : Idx L k → ℝ) (A : Mat L k) :
    Measurable (fun z : LabelStage L k => commEstimate op a b z.1 A z.2) := by
  simp only [commutator_oracle_response]
  have hf : Measurable (fun z : LabelStage L k => commTruth z.1 (disp a b A)) := by
    apply Measurable.of_eval_matrix
    intro i j
    change Measurable (fun z : LabelStage L k => labelDelta z.1 i j * disp a b A i j)
    exact ((label_entry_meas i j).comp
      (show Measurable (fun z : LabelStage L k => z.1) from measurable_fst)).mul measurable_const
  exact lit.rangeBorel.comp (hf.prodMk measurable_snd)

private theorem comm_label_square (op : SVDOps) (lit : CommLiterature L k op)
    (X : Mat L k) :
    (∫⁻ g, ENNReal.ofReal (frobSq (commTruth g X)) ∂gaussianLabels L) ≤
      ENNReal.ofReal (2 * frobSq X) := by
  rw [lintegral_frobSq]
  · have hrs : ENNReal.ofReal (2 * frobSq X) =
        ∑ i, ∑ j, (2 : ℝ≥0∞) * ENNReal.ofReal ((X i j)^2) := by
      simp only [frobSq, Finset.mul_sum]
      rw [ENNReal.ofReal_sum_of_nonneg]
      · refine Finset.sum_congr rfl fun i _ => ?_
        rw [ENNReal.ofReal_sum_of_nonneg]
        · exact Finset.sum_congr rfl fun _ _ => by
            rw [ENNReal.ofReal_mul (by norm_num : (0:ℝ) ≤ 2)]
            norm_num
        · intro j _
          positivity
      · intro i _
        exact Finset.sum_nonneg fun j _ => by positivity
    rw [hrs]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    simp only [commTruth, mul_pow, ENNReal.ofReal_mul (sq_nonneg _)]
    rw [lintegral_mul_const _ ((label_entry_meas i j).pow_const 2).ennreal_ofReal]
    gcongr
    exact lit.secondMoment i j
  · intro i j
    exact (label_entry_meas i j).mul measurable_const

private theorem comm_stage_error (op : SVDOps) (lit : CommLiterature L k op)
    (a b : Idx L k → ℝ) (A D : Mat L k) (hD : HasLeafFactor a b D) (l : Fin 4) :
    (∫⁻ ω, ENNReal.ofReal
      (frobSq (commErr (disp a b A) (tapeDelta ω) (tapeEstimate op a b A ω) l))
      ∂labelLaw L k) ≤
        ENNReal.ofReal (4 * frobSq (disp a b A - disp a b D)) := by
  let E := disp a b A - disp a b D
  let f := fun z : LabelStage L k => ENNReal.ofReal
    (frobSq (commEstimate op a b z.1 A z.2 - commTruth z.1 (disp a b A)))
  have mf : Measurable f := by
    have hM := stage_matrix_meas op lit a b A
    unfold f frobSq
    simp only [Matrix.sub_apply, commTruth]
    have hd (i j : Idx L k) := (label_entry_meas i j).comp
      (show Measurable (fun z : LabelStage L k => z.1) from measurable_fst)
    have he (i j : Idx L k) : Measurable (fun z : LabelStage L k =>
      commEstimate op a b z.1 A z.2 i j) := hM.eval_matrix
    fun_prop
  have hp : MeasurePreserving (fun ω : LabelTape L k => ω l)
      (labelLaw L k) (stageLaw L k) := measurePreserving_eval (fun _ : Fin 4 => stageLaw L k) l
  change (∫⁻ ω, f (ω l) ∂labelLaw L k) ≤ _
  rw [hp.lintegral_comp mf]
  change (∫⁻ z, f z ∂(gaussianLabels L).prod (iidMatrix (n L k) (commWidth k))) ≤ _
  rw [lintegral_prod f mf.aemeasurable]
  have he (g : Fin (2^L) → ℝ) :
      (∫⁻ q, f (g,q) ∂iidMatrix (n L k) (commWidth k)) ≤
        ENNReal.ofReal (2 * frobSq (commTruth g E)) := by
    have hr : (commTruth g (disp a b D)).rank ≤ 2*k := by
      obtain ⟨U,V,H,h,hzero⟩ := hD
      rw [h]
      exact commutator_rank_from_factor g U V H hzero
    have eq : commTruth g E = commTruth g (disp a b A) - commTruth g (disp a b D) := by
      ext i j
      simp [E, commTruth, mul_sub]
    simpa [f, commutator_oracle_response, eq] using
      (lit.rangeBound (commTruth g (disp a b A)) (commTruth g (disp a b D)) hr)
  refine (lintegral_mono he).trans ?_
  simp only [ENNReal.ofReal_mul (by norm_num : (0:ℝ) ≤ 2)]
  rw [lintegral_const_mul _ (by
    unfold frobSq
    simp only [commTruth]
    have hd (i j : Idx L k) := label_entry_meas i j
    fun_prop)]
  have hx := comm_label_square op lit E
  refine (mul_le_mul_right hx _).trans ?_
  rw [← ENNReal.ofReal_mul (by norm_num : (0:ℝ) ≤ 2)]
  norm_num [E, ← mul_assoc]

set_option maxHeartbeats 1200000 in
theorem robust_commutator (L k : ℕ) (hL : 1 ≤ L) (_hk : 1 ≤ k)
    (op : SVDOps) (lit : CommLiterature L k op)
    (a b : Idx L k → ℝ) (ha : ∀ i, 1 ≤ a i ∧ a i ≤ 2) (hb : ∀ j, 1 ≤ b j ∧ b j ≤ 2)
    (compress : Mat L k → Mat L k)
    (hcmp : ∀ M : Mat L k, IsHSS (compress M) ∧
      ∀ C : Mat L k, IsHSS C →
        frobSq (M - compress M) ≤ (2 * L : ℝ) * frobSq (M - C))
    (A C D : Mat L k) (hC : IsHSS C) (hD : HasLeafFactor a b D) :
    (∀ ω e, IsHSS (commOutput op a b compress A ω e)) ∧
    (∫⁻ ω, ENNReal.ofReal (avgBits (fun e =>
      frobSq (A - commOutput op a b compress A ω e))) ∂labelLaw L k) ≤
      ENNReal.ofReal (8 * L * frobSq (A-C) + 640*L*frobSq (A-D)) := by
  constructor
  · intro ω e
    exact (hcmp _).1
  let T := disp a b A
  let w := fun ω : LabelTape L k => tapeDelta ω
  let M := fun ω : LabelTape L k => tapeEstimate op a b A ω
  let V := fun ω => mergeOff leafKey (w ω) (M ω)
  let sqE := fun ω => frobSq (V ω - offMask leafKey T)
  have hwm (l : Fin 4) (i j : Idx L k) : Measurable (fun ω => w ω l i j) :=
    ((label_entry_meas i j).comp measurable_fst).comp (measurable_pi_apply l)
  have hM (l : Fin 4) (i j : Idx L k) : Measurable (fun ω => M ω l i j) :=
    (stage_matrix_meas op lit a b A).eval_matrix.comp (measurable_pi_apply l)
  have hi (i j : Idx L k) (l) : IndepFun
      (fun ω => ENNReal.ofReal ((commErr T (w ω) (M ω) l i j)^2))
      (fun ω => ENNReal.ofReal ((otherMag (fun r => w ω r i j) l)⁻¹)) (labelLaw L k) := by
    exact scalar_leaveout_independent (stageLaw L k)
      (fun z => labelDelta z.1 i j)
      (fun z => commEstimate op a b z.1 A z.2 i j - labelDelta z.1 i j * T i j)
      ((label_entry_meas i j).comp measurable_fst)
      ((stage_matrix_meas op lit a b A).eval_matrix.sub
        (((label_entry_meas i j).comp measurable_fst).mul measurable_const)) l
  have hmerge := merge_four_frobSq (labelLaw L k) leafKey T w M hwm hM lit.positive
    (fun i j _ => hi i j) lit.inverseBound
  have htail : (∫⁻ ω, ENNReal.ofReal (sqE ω) ∂labelLaw L k) ≤
        ENNReal.ofReal (128 * frobSq (A-D)) := by
    have hbound (l : Fin 4) :
        (∫⁻ ω, ENNReal.ofReal (frobSq (commErr T (w ω) (M ω) l)) ∂labelLaw L k) ≤
          ENNReal.ofReal (64 * frobSq (A-D)) := by
      refine (comm_stage_error op lit a b A D hD l).trans (ENNReal.ofReal_le_ofReal ?_)
      linarith [(frob_displacement_bounds a b ha hb A D T).1]
    refine hmerge.trans ?_
    calc
      _ ≤ (1/2 : ℝ≥0∞) * ∑ _l : Fin 4, ENNReal.ofReal (64 * frobSq (A-D)) := by
        gcongr with l
        exact hbound l
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        have h2 : (1/2 : ℝ≥0∞) * ((4 : ℕ) : ℝ≥0∞) = 2 := by
          rw [show ((4 : ℕ) : ℝ≥0∞) = 2 * 2 by norm_num, ← mul_assoc,
            ENNReal.div_mul_cancel (by norm_num : (2 : ℝ≥0∞) ≠ 0) (by simp)]
          exact one_mul _
        rw [← mul_assoc, h2]
        norm_num [ENNReal.ofReal_mul, ← mul_assoc]
  have hme : AEMeasurable (fun ω => ENNReal.ofReal (sqE ω)) (labelLaw L k) := by
    have he (i j : Idx L k) : Measurable (fun ω => (V ω - offMask leafKey T) i j) := by
      by_cases h : leafKey i = leafKey j
      · simp only [V, mergeOff, offMask, Matrix.sub_apply, h, ite_true, sub_self]
        exact measurable_const
      · simp only [V, mergeOff, offMask, Matrix.sub_apply, h, ite_false, mergeEntry, mag4]
        fun_prop
    apply Measurable.aemeasurable
    apply Measurable.ennreal_ofReal
    exact Finset.measurable_sum _ (fun i _ => Finset.measurable_sum _ (fun j _ => (he i j).pow_const 2))
  have hpoint (ω : LabelTape L k) :
      avgBits (fun e => frobSq (A - commOutput op a b compress A ω e)) ≤
        8*L*frobSq (A-C) + (5*L : ℝ) * sqE ω := by
    let P := commProxy op a b A ω
    have hoff : frobSq (offMask leafKey (A-P)) ≤ (1/4) * sqE ω := by
      have hP : offMask leafKey (A-P) = offMask leafKey A - undisp a b (V ω) := by
        ext i j
        by_cases h : leafKey i = leafKey j <;>
          simp [offMask, P, commProxy, V, undisp, mergeOff, h, w, M]
      have hdisp : disp a b (offMask leafKey A) = offMask leafKey T := by
        ext i j
        by_cases h : leafKey i = leafKey j <;> simp [offMask, disp, T, h]
      rw [hP]
      have hp := (frob_displacement_bounds a b ha hb (offMask leafKey A) D (V ω)).2
      rw [hdisp] at hp
      have he : frobSq (offMask leafKey T - V ω) = sqE ω := by
        unfold sqE frobSq
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
          simp only [Matrix.sub_apply]
          ring
      simpa [he] using hp
    have he (e) :
        frobSq (A - commOutput op a b compress A ω e) ≤
          8*L*frobSq (A-C) + (2+8*L)*frobSq (A-completePhys P e (diagAnswer A e)) :=
      recompress_pointwise L k compress A C _ ((hcmp _).2 C hC)
    refine (avgBits_mono he).trans ?_
    rw [avgBits_affine, signed_physical_finish]
    have hL' : (1:ℝ) ≤ L := by exact_mod_cast hL
    have hsq : 0 ≤ sqE ω := frob_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hoff (by positivity : 0 ≤ (2+8*L : ℝ)*2),
      mul_nonneg (sub_nonneg.mpr hL') hsq]
  have h := lintegral_affine_bound (labelLaw L k) _ sqE
    (8*L*frobSq (A-C)) (5*L) (128*frobSq (A-D))
    (mul_nonneg (by positivity) (frob_nonneg _)) (by positivity)
    (mul_nonneg (by norm_num) (frob_nonneg _)) (fun _ => frob_nonneg _) hme hpoint htail
  convert h using 2
  ring

end HSSApprox
