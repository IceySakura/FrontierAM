import Theory.Protocol
import Mathlib.Probability.Moments.Variance

open scoped InnerProductSpace ProbabilityTheory
open MeasureTheory ProbabilityTheory

namespace MCO

theorem encodeFPS (d p l : ℕ) :
    Nonempty (Fields d p l ≃ Bits (memory d p l)) := by
  apply Fintype.card_eq.mp
  rw [show Fintype.card (Bits (memory d p l)) = 2 ^ memory d p l
    from Fintype.card_fin _]
  have hc : Fintype.card Bool = (2 : ℕ) ^ 1 := rfl
  simp only [Fields, Bits, Fintype.card_prod, Fintype.card_fun, hc, Fintype.card_fin,
    ← pow_mul, ← pow_add, memory]
  congr 1
  ring

private theorem abs_cellSample {p q i : ℕ} (hi : i < q) (r : Bits p) :
    |cellSample q i r| ≤ 1 := by
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have hq : (0 : ℝ) < q := by exact_mod_cast Nat.zero_lt_of_lt hi
  have hir : (i : ℝ) + 1 ≤ (q : ℝ) := by exact_mod_cast hi
  have hr : (r.val : ℝ) + 1 ≤ (2 : ℝ) ^ p := by
    exact_mod_cast r.isLt
  have up : (2 * (r.val : ℝ) + 1) / (2 : ℝ)^p ≤ 2 := by
    rw [div_le_iff₀ hp]; linarith
  have nonneg : 0 ≤ 2 * (i : ℝ) + (2 * (r.val : ℝ) + 1) / (2 : ℝ)^p := by
    positivity
  apply abs_le.mpr
  unfold cellSample
  constructor
  · have := div_nonneg nonneg hq.le
    linarith
  · have L : (2 * (i : ℝ) + (2 * (r.val : ℝ) + 1) / (2 : ℝ)^p) / (q : ℝ) ≤ 2 := by
      rw [div_le_iff₀ hq]; linarith
    linarith

theorem query_in_ball {d p : ℕ} {q i j : ℕ} {δ : ℝ} (hδ : 0 ≤ δ)
    (hi : i < q) (hj : j < q) {y v₁ v₂ : Vec d} (hy : ‖y‖ ≤ 1 - 2 * δ)
    (hv₁ : ‖v₁‖ ≤ 1) (hv₂ : ‖v₂‖ ≤ 1) (r₁ r₂ : Bits p) :
    ‖planarQuery q i j δ y v₁ v₂ r₁ r₂‖ ≤ 1 := by
  have h₁ := abs_cellSample hi r₁
  have h₂ := abs_cellSample hj r₂
  have h (a : ℝ) (v : Vec d) (ha : |a| ≤ 1) (hv : ‖v‖ ≤ 1) :
      ‖a • v‖ ≤ 1 := by
    rw [norm_smul, Real.norm_eq_abs]
    simpa using mul_le_mul ha hv (norm_nonneg _) zero_le_one
  unfold planarQuery
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hδ]
  have hn := (norm_add_le (cellSample q i r₁ • v₁) (cellSample q j r₂ • v₂)).trans
    (add_le_add (h _ _ h₁ hv₁) (h _ _ h₂ hv₂))
  linarith [mul_le_mul_of_nonneg_left hn hδ]

private theorem proj_var {d : ℕ} {R : ℝ} (w u : Vec d) (hR : 0 ≤ R)
    (hu : ‖u‖ ≤ R) : ⟪w - project R w, u - project R w⟫_ℝ ≤ 0 := by
  by_cases h : ‖w‖ ≤ R
  · simp [project, h]
  unfold project; rw [if_neg h]
  have hn : 0 < ‖w‖ := hR.trans_lt (lt_of_not_ge h)
  have hc : 0 ≤ 1 - R / ‖w‖ := by
    rw [sub_nonneg, div_le_iff₀ hn]
    linarith
  rw [show w - (R / ‖w‖) • w = (1 - R / ‖w‖) • w by rw [sub_smul, one_smul]]
  rw [real_inner_smul_left, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  apply mul_nonpos_of_nonneg_of_nonpos hc
  have hb := (real_inner_le_norm w u).trans (mul_le_mul_of_nonneg_left hu hn.le)
  have he : R / ‖w‖ * ‖w‖ ^ 2 = ‖w‖ * R := by field_simp
  linarith

private theorem prox_ineq {d : ℕ} {α : ℝ} {z G u Z : Vec d}
    (hv : ⟪z - α • G - Z, u - Z⟫_ℝ ≤ 0) :
    α * ⟪G, Z - u⟫_ℝ ≤ (‖z - u‖ ^ 2 - ‖Z - u‖ ^ 2 - ‖Z - z‖ ^ 2) / 2 := by
  rw [show z - α • G - Z = (z - Z) - α • G by abel,
    inner_sub_left, real_inner_smul_left,
    show u - Z = -(Z - u) by abel, inner_neg_right, inner_neg_right] at hv
  have hn := norm_add_sq_real (z - Z) (Z - u)
  rw [show (z - Z) + (Z - u) = z - u by abel, norm_sub_rev z Z] at hn
  linarith

theorem accelerated_energy_with_constraints {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d}
    {L A α τ : ℝ} {x z u G Z : Vec d} (hH : DescentModel H P L)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ : 0 ≤ τ) (hτ' : τ ≤ 1)
    (hweight : A * τ = α) (hstep : L * τ ^ 2 * A ≤ 1 / 2)
    (hv : ⟪z - α • G - Z, u - Z⟫_ℝ ≤ 0) :
    let y := (1 - τ) • x + τ • z
    let X := (1 - τ) • x + τ • Z
    let e := G - P y
    energy H A X Z u ≤ energy H (A - α) x z u +
      α * ⟪e, u - z⟫_ℝ + α ^ 2 * ‖e‖ ^ 2 := by
  intro y X e
  have hp := prox_ineq hv
  have hac : 0 ≤ A - α := by rw [← hweight]; nlinarith
  have hl₁ := mul_le_mul_of_nonneg_left (hH y x).1 hac
  have hl₂ := mul_le_mul_of_nonneg_left (hH y u).1 hα
  have ih : (A - α) • (x - y) + α • (u - y) = α • (u - z) := by
    dsimp [y]
    rw [← hweight]
    module
  have hii : (A - α) * ⟪P y, x - y⟫_ℝ + α * ⟪P y, u - y⟫_ℝ =
      α * ⟪P y, u - z⟫_ℝ := by
    rw [← real_inner_smul_right, ← real_inner_smul_right, ← inner_add_right, ih,
      real_inner_smul_right]
  have hl : A * H y + α * ⟪P y, u - z⟫_ℝ ≤ (A - α) * H x + α * H u := by
    linarith
  have hv : X - y = τ • (Z - z) := by
    dsimp [X, y]
    module
  have hs := mul_le_mul_of_nonneg_left (hH y X).2 hA.le
  rw [hv, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_nonneg hτ] at hs
  have hf : A * (H y + τ * ⟪P y, Z - z⟫_ℝ +
      L / 2 * (τ * ‖Z - z‖) ^ 2) =
      A * H y + α * ⟪P y, Z - z⟫_ℝ + (L * τ ^ 2 * A) * ‖Z - z‖ ^ 2 / 2 := by
    rw [← hweight]
    ring
  rw [hf] at hs
  have hquad := mul_le_mul_of_nonneg_right hstep (sq_nonneg ‖Z - z‖)
  have hd : α * ⟪P y, Z - z⟫_ℝ - α * ⟪P y, u - z⟫_ℝ =
      α * ⟪P y, Z - u⟫_ℝ := by
    rw [← mul_sub, ← inner_sub_right]
    congr 2
    abel
  have he : α * ⟪P y, Z - u⟫_ℝ =
      α * ⟪G, Z - u⟫_ℝ + α * ⟪e, u - z⟫_ℝ + α * ⟪e, z - Z⟫_ℝ := by
    rw [add_assoc, ← mul_add, ← inner_add_right,
      show (u - z) + (z - Z) = u - Z by abel,
      show u - Z = -(Z - u) by abel, inner_neg_right]
    dsimp [e]
    rw [inner_sub_left]
    ring
  have hC := mul_le_mul_of_nonneg_left (real_inner_le_norm e (z - Z)) hα
  rw [norm_sub_rev z Z] at hC
  have hY : α * (‖e‖ * ‖Z - z‖) - ‖Z - z‖ ^ 2 / 4 ≤ α ^ 2 * ‖e‖ ^ 2 := by
    nlinarith [sq_nonneg (‖Z - z‖ / 2 - α * ‖e‖)]
  unfold energy
  linarith

theorem accelerated_energy {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d}
    {L R A α τ : ℝ} {x z u G : Vec d} (hH : DescentModel H P L)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ : 0 ≤ τ) (hτ' : τ ≤ 1)
    (hweight : A * τ = α) (hstep : L * τ ^ 2 * A ≤ 1 / 2)
    (hR : 0 ≤ R) (hu : ‖u‖ ≤ R) :
    let y := (1 - τ) • x + τ • z
    let Z := project R (z - α • G)
    let X := (1 - τ) • x + τ • Z
    let e := G - P y
    energy H A X Z u ≤ energy H (A - α) x z u +
      α * ⟪e, u - z⟫_ℝ + α ^ 2 * ‖e‖ ^ 2 := by
  exact accelerated_energy_with_constraints hH hA hα hτ hτ' hweight hstep
    (proj_var (z - α • G) u hR hu)

theorem energy_rounding {d : ℕ} {H : Vec d → ℝ} (hH : LipschitzWith 1 H)
    {A r : ℝ} (hA : 0 ≤ A) {X Z Xq Zq u : Vec d}
    (hx : ‖Xq-X‖ ≤ r) (hz : ‖Zq-Z‖ ≤ r)
    (hball : ‖Z-u‖ ≤ 2) (hballq : ‖Zq-u‖ ≤ 2) :
    energy H A Xq Zq u ≤ energy H A X Z u + (A+3)*r := by
  have hr := (norm_nonneg _).trans hx
  have hHx := hH.dist_le_mul Xq X
  rw [Real.dist_eq, dist_eq_norm] at hHx
  simp only [NNReal.coe_one, one_mul] at hHx
  have hh : H Xq - H X ≤ r := (le_abs_self _).trans (hHx.trans hx)
  have hf := mul_le_mul_of_nonneg_left hh hA
  have h1 := norm_add_le (Zq - Z) (Z - u)
  rw [show (Zq-Z)+(Z-u) = Zq-u by abel] at h1
  have hprod := mul_le_mul_of_nonneg_right (show ‖Zq-u‖ - ‖Z-u‖ ≤ r by linarith)
    (add_nonneg (norm_nonneg (Zq-u)) (norm_nonneg (Z-u)))
  have hprod' := mul_le_mul_of_nonneg_left (add_le_add hballq hball) hr
  unfold energy
  nlinarith

theorem legal_grad_bound {d : ℕ} {F : Objective d} {x g : Vec d}
    (hg : LegalGradient F.value x g) :
    ‖g‖ ≤ 1 := by
  have hlow := hg (x+g)
  rw [show (x+g)-x = g by abel, real_inner_self_eq_norm_sq] at hlow
  have hhigh := F.lipschitz.dist_le_mul (x+g) x
  rw [Real.dist_eq, dist_eq_norm, show (x+g)-x = g by abel] at hhigh
  simp only [NNReal.coe_one, one_mul] at hhigh
  have hsq : ‖g‖^2 ≤ ‖g‖ := by linarith [le_abs_self (F.value (x+g) - F.value x)]
  by_contra! hc
  have hcontra := mul_lt_mul_of_pos_right hc (by positivity : 0 < ‖g‖)
  nlinarith

private theorem opposite_hinges (x b : ℝ) :
    |x|-|b| ≤ max (x-b) 0 + max (-x-b) 0 - 2 * max (-b) 0 := by
  have hx : |x| - b ≤ max (x-b) 0 + max (-x-b) 0 := by
    by_cases h : 0 ≤ x
    · rw [abs_of_nonneg h]
      linarith [le_max_left (x-b) 0, le_max_right (-x-b) 0]
    · rw [abs_of_neg (lt_of_not_ge h)]
      linarith [le_max_right (x-b) 0, le_max_left (-x-b) 0]
  by_cases hb : 0 ≤ b
  · rw [abs_of_nonneg hb, max_eq_right (by linarith : -b ≤ 0)]
    linarith
  · rw [abs_of_neg (lt_of_not_ge hb), max_eq_left (by linarith : 0 ≤ -b)]
    linarith

theorem directional_weight {d n : ℕ} (a v : Vec d) (c : ℝ) (u : Fin n → Vec d)
    (b w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) (hv : ‖v‖ ≤ 1)
    (hF : LipschitzWith 1 (HingeSum a c u b w)) :
    ∑ i, w i * |⟪u i,v⟫_ℝ| ≤ 2 := by
  let F := HingeSum a c u b w
  let A := ∑ i, w i * |⟪u i,v⟫_ℝ|
  let B := ∑ i, w i * |b i|
  have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (abs_nonneg _)
  change A ≤ 2
  by_contra! ha
  let R := (B+1)/(A-2)
  have hR : 0 < R := div_pos (by linarith) (by linarith)
  let z := R • v
  have hz : ‖z‖ ≤ R := by
    dsimp [z]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hR]
    simpa using mul_le_mul_of_nonneg_left hv hR.le
  have hlip (x : Vec d) (hx : ‖x‖ ≤ R) : F x - F 0 ≤ R := by
    have hl := hF.dist_le_mul x 0
    simp only [Real.dist_eq, dist_zero_right, NNReal.coe_one, one_mul] at hl
    exact (le_abs_self _).trans (hl.trans hx)
  have hup : F z + F (-z) - 2 * F 0 ≤ 2 * R :=
    by linarith [hlip z hz, hlip (-z) (by simpa using hz)]
  have hsum1 (i : Fin n) :
      w i * (R * |⟪u i,v⟫_ℝ| - |b i|) ≤
        w i * (max (⟪u i,z⟫_ℝ - b i) 0 + max (⟪u i,-z⟫_ℝ - b i) 0 -
          2 * max (-b i) 0) := by
    apply mul_le_mul_of_nonneg_left _ (hw i)
    rw [inner_neg_right]
    have h := opposite_hinges ⟪u i,z⟫_ℝ (b i)
    have he : |⟪u i,z⟫_ℝ| = R * |⟪u i,v⟫_ℝ| := by
      dsimp [z]
      rw [real_inner_smul_right,abs_mul,abs_of_pos hR]
    rwa [he] at h
  have h₁ := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hsum1 i)
  have hleft : (∑ i, w i * (R * |⟪u i,v⟫_ℝ| - |b i|)) = R * A - B := by
    simp only [A,B,Finset.mul_sum,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hright : (∑ i, w i * (max (⟪u i,z⟫_ℝ - b i) 0 +
        max (⟪u i,-z⟫_ℝ - b i) 0 - 2 * max (-b i) 0)) = F z + F (-z) - 2 * F 0 := by
    simp only [F,HingeSum,inner_neg_right,inner_zero_right,zero_sub,zero_add]
    have h :
        (∑ i, w i * (max (⟪u i,z⟫_ℝ - b i) 0 + max (-⟪u i,z⟫_ℝ - b i) 0 - 2*max (-b i) 0)) =
        (∑ i, w i * max (⟪u i,z⟫_ℝ - b i) 0) + (∑ i, w i * max (-⟪u i,z⟫_ℝ - b i) 0) -
        2 * (∑ i, w i * max (-b i) 0) := by
      simp only [Finset.mul_sum,← Finset.sum_add_distrib,← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    linarith
  rw [hleft,hright] at h₁
  have hmain : R*(A-2) ≤ B := by linarith
  have hr : R*(A-2) = B+1 := by
    dsimp [R]
    exact div_mul_cancel₀ _ (by linarith)
  linarith

private theorem signed_pack {n : ℕ} {i : ℤ}
    (hl : 0 ≤ i + (((2 : ℕ)^(n-1) : ℕ) : ℤ))
    (hu : i + (((2 : ℕ)^(n-1) : ℕ) : ℤ) < (((2 : ℕ)^n : ℕ) : ℤ)) :
    signed (packSigned n i) = i := by
  let j := i + (((2 : ℕ)^(n-1) : ℕ) : ℤ)
  have hnat : (j.toNat : ℤ) = j := Int.toNat_of_nonneg hl
  have hh : j.toNat < (2 : ℕ)^n := by
    exact_mod_cast (show (j.toNat : ℤ) < (((2:ℕ)^n : ℕ) : ℤ) by simpa only [hnat] using hu)
  change ((j.toNat % 2^n : ℕ) : ℤ) - _ = i
  rw [Nat.mod_eq_of_lt hh, hnat]
  dsimp [j]
  abel

private theorem trunc_bounds (x : ℝ) :
    |(trunc x : ℝ)| ≤ |x| ∧ |(trunc x : ℝ)-x| ≤ 1 := by
  by_cases hx : 0 ≤ x
  · have hh := Int.floor_le x
    have hl := Int.lt_floor_add_one x
    have hn : 0 ≤ (⌊x⌋ : ℝ) := by exact_mod_cast (Int.floor_nonneg.mpr hx)
    simp only [trunc, if_pos hx, abs_of_nonneg hx, abs_of_nonneg hn]
    exact ⟨hh, abs_le.mpr ⟨by linarith, by linarith⟩⟩
  · have hx' : x ≤ 0 := (lt_of_not_ge hx).le
    have hh := Int.le_ceil x
    have hl : ((⌈x⌉ : ℤ) : ℝ)-1 < x := Int.le_ceil_iff.mp (le_refl ⌈x⌉)
    have hn : (⌈x⌉ : ℝ) ≤ 0 := by exact_mod_cast (Int.ceil_nonpos.mpr hx')
    simp only [trunc, if_neg hx, abs_of_nonpos hx', abs_of_nonpos hn]
    exact ⟨by linarith, abs_le.mpr ⟨by linarith, by linarith⟩⟩

theorem rounding_vector {d : ℕ} (p : ℕ) (v : Vec d) (hv : ‖v‖ ≤ 1) :
    let h : ℝ := 1 / (2 : ℝ)^p
    let w := coordVec h (packVec (p+2) h v)
    ‖w‖ ≤ ‖v‖ ∧ ‖w-v‖ ≤ Real.sqrt (d : ℝ) * h := by
  intro h w
  have hp : (0 : ℝ) < (2 : ℝ)^p := by positivity
  have hh : 0 < h := by dsimp [h]; positivity
  have hs (i : Fin d) : w i = h * ((trunc (v i / h) : ℤ) : ℝ) := by
    let e := trunc (v i / h)
    have habs : |(e : ℝ)| ≤ (2 : ℝ)^p := by
      have hc := (PiLp.norm_apply_le v i).trans hv
      rw [Real.norm_eq_abs] at hc
      have hm := (trunc_bounds (v i / h)).1
      change |(e : ℝ)| ≤ |v i / h| at hm
      rw [abs_div, abs_of_pos hh] at hm
      have hm' := (le_div_iff₀ hh).mp hm
      have he : (2 : ℝ)^p * h = 1 := by dsimp [h]; field_simp
      exact (le_of_mul_le_mul_right (show |(e : ℝ)| * h ≤ (2 : ℝ)^p * h by linarith)
        hh)
    have ha : (((2 : ℕ)^((p+2)-1) : ℕ) : ℝ) = 2 * (2 : ℝ)^p := by
      push_cast
      rw [pow_succ, mul_comm]
    have hb : (((2 : ℕ)^(p+2) : ℕ) : ℝ) = 4 * (2 : ℝ)^p := by
      push_cast
      rw [pow_add]
      ring
    have hL : 0 ≤ e + (((2 : ℕ)^((p+2)-1) : ℕ) : ℤ) := by
      exact_mod_cast (show (0 : ℝ) ≤ (e : ℝ) + (((2 : ℕ)^((p+2)-1) : ℕ) : ℝ) by
        rw [ha]
        linarith [(abs_le.mp habs).1])
    have hU : e + (((2 : ℕ)^((p+2)-1) : ℕ) : ℤ) < (((2 : ℕ)^(p+2) : ℕ) : ℤ) := by
      exact_mod_cast (show (e : ℝ) + (((2 : ℕ)^((p+2)-1) : ℕ) : ℝ) < (((2 : ℕ)^(p+2) : ℕ) : ℝ) by
        rw [ha,hb]
        linarith [(abs_le.mp habs).2])
    change h * (signed (packSigned (p+2) e) : ℝ) = h * (e : ℝ)
    rw [signed_pack hL hU]
  have hcoord (i : Fin d) : ‖w i‖ ≤ ‖v i‖ ∧ ‖(w-v) i‖ ≤ h := by
    have hdiv : h * (v i/h) = v i := by field_simp
    have hA := (trunc_bounds (v i / h)).1
    have hB := (trunc_bounds (v i / h)).2
    simp only [PiLp.sub_apply, Real.norm_eq_abs]
    rw [hs, abs_mul, abs_of_pos hh]
    constructor
    · rw [abs_div,abs_of_pos hh] at hA
      have hmul := mul_le_mul_of_nonneg_left hA hh.le
      rwa [mul_div_cancel₀ _ hh.ne'] at hmul
    · rw [show h * (trunc (v i / h) : ℝ) - v i =
          h * ((trunc (v i / h) : ℝ) - v i / h) by rw [mul_sub, hdiv],
          abs_mul, abs_of_pos hh]
      simpa only [mul_one] using mul_le_mul_of_nonneg_left hB hh.le
  constructor
  · simp only [PiLp.norm_eq_of_L2]
    refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => ?_)
    exact pow_le_pow_left₀ (norm_nonneg _) (hcoord i).1 2
  · rw [PiLp.norm_eq_of_L2, ← Real.sqrt_sq hh.le, ← Real.sqrt_mul (Nat.cast_nonneg _)]
    refine Real.sqrt_le_sqrt ?_
    calc
      _ ≤ ∑ _i : Fin d, h^2 :=
        Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hcoord i).2 2
      _ = _ := by simp

private theorem combo_bound {d : ℕ} {x z : Vec d} {R a : ℝ} (ha : 0 ≤ a) (ha' : a ≤ 1)
    (hx : ‖x‖ ≤ R) (hz : ‖z‖ ≤ R) :
    ‖(1-a) • x + a • z‖ ≤ R := by
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_nonneg (sub_nonneg.mpr ha'), abs_of_nonneg ha]
  have h₁ := mul_le_mul_of_nonneg_left hx (sub_nonneg.mpr ha')
  have h₂ := mul_le_mul_of_nonneg_left hz ha
  linarith

private theorem tau_bounds (P : Parameters) (t : ℕ) :
    0 ≤ tau (batchIndex P t) ∧ tau (batchIndex P t) ≤ 1 := by
  have h : (1 : ℝ) ≤ (batchIndex P t : ℝ) := by
    exact_mod_cast (show 1 ≤ batchIndex P t by
      change 0+1 ≤ (t-1)/(P.q^2)+1
      exact Nat.succ_le_succ (Nat.zero_le _))
  unfold tau
  constructor
  · positivity
  · rw [div_le_iff₀ (by positivity)]
    linarith

private theorem frame_bound {d : ℕ} (P : Parameters)
    (hs : 0 < P.s) (hds : (d : ℝ) ≤ (P.s : ℝ)^2)
    (a : Fin 2 × Fin d → Bits P.p) (j : Fin 2) : ‖frame P a j‖ ≤ 1 := by
  have hp : (0 : ℝ) < P.s := by exact_mod_cast hs
  -- Sum the coordinate bounds before taking the square root.
  have hi (i : Fin d) : ‖frame P a j i‖ ^ 2 ≤ (1 / (P.s : ℝ))^2 := by
    change |mid (a (j,i)) / (P.s : ℝ)|^2 ≤ (1 / (P.s : ℝ))^2
    rw [abs_div, abs_of_pos hp]
    exact pow_le_pow_left₀ (by positivity)
      (div_le_div_of_nonneg_right (abs_cellSample (by decide : 0 < 1) (a (j,i))) hp.le) _
  rw [PiLp.norm_eq_of_L2]
  apply Real.sqrt_le_iff.mpr
  refine ⟨by norm_num, ?_⟩
  calc
    _ ≤ ∑ _i : Fin d, (1 / (P.s : ℝ))^2 := Finset.sum_le_sum fun i _ => hi i
    _ = (d : ℝ) / (P.s : ℝ)^2 := by simp; ring
    _ ≤ 1^2 := by
      rw [div_le_iff₀ (by positivity)]
      simpa using hds

theorem chart_safe {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hs : 0 < P.s) (hds : (d : ℝ) ≤ (P.s : ℝ)^2) (hq : 0 < P.q)
    (t : ℕ) (S : Fields d P.p P.l) (hS : Inside P S) :
    ‖chart P t S‖ ≤ 1 := by
  by_cases ht : t=0
  · simp [chart,ht]
  rw [chart, if_neg ht]
  dsimp only
  have hp := tau_bounds P t
  have hb := Nat.mod_lt (t-1) (show 0 < P.q^2 by positivity)
  apply query_in_ball hδ
  · apply (Nat.div_lt_iff_lt_mul hq).mpr
    simpa [pow_two] using hb
  · exact Nat.mod_lt _ hq
  · exact combo_bound hp.1 hp.2 (hS 0) (hS 1)
  · exact frame_bound P hs hds _ _
  · exact frame_bound P hs hds _ _

private theorem project_bound {d : ℕ} (R : ℝ) (x : Vec d) (hR : 0 ≤ R) :
    ‖project R x‖ ≤ R := by
  by_cases hx : ‖x‖ ≤ R
  · simpa [project,hx]
  have hnorm : 0 < ‖x‖ := hR.trans_lt (lt_of_not_ge hx)
  rw [project,if_neg hx,norm_smul,Real.norm_eq_abs,
    abs_of_nonneg (div_nonneg hR hnorm.le),div_mul_cancel₀ _ hnorm.ne']

private theorem decoded_zero {d p : ℕ} (h : ℝ) :
    coordVec h (fun _ : Fin d => packSigned (p+2) 0) = 0 := by
  ext i
  have ha : (0 : ℤ) + (((2 : ℕ)^((p+2)-1) : ℕ) : ℤ) <
      (((2 : ℕ)^(p+2) : ℕ) : ℤ) := by
    have hh : (0 : ℤ) < 2^p := by positivity
    push_cast
    simp only [zero_add]
    change (2 : ℤ)^(p+1) < (2 : ℤ)^(p+2)
    rw [show (2 : ℤ)^(p+1)=2^p*2 by rw [pow_succ],
        show (2 : ℤ)^(p+2)=2^p*4 by rw [pow_add]; norm_num]
    linarith
  change h * (signed (packSigned (p+2) 0) : ℝ) = 0
  rw [signed_pack (by positivity) ha,Int.cast_zero,mul_zero]

theorem update_safe {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hR : 0 ≤ 1-2*P.δ) (t : ℕ) (S : Fields d P.p P.l) (g : Vec d)
    (c : Fresh d P t) (hS : t ≠ 0 → Inside P S) :
    Inside P (updateFields P t S g c) := by
  by_cases ht : t=0
  · intro j
    rw [updateFields,if_pos ht]
    change ‖coordVec (gridStep P) (fun _ : Fin d => packSigned (P.p+2) 0)‖ ≤ _
    rwa [decoded_zero,norm_zero]
  have hprev := hS ht
  rw [updateFields,if_neg ht]
  split_ifs with h
  · intro j
    let z := coordVec (gridStep P) (fun i => S.2.1 (1,i))
    let x := coordVec (gridStep P) (fun i => S.2.1 (0,i))
    let k := batchIndex P t
    let G : Vec d := WithLp.toLp 2 (fun i => gridStep P *
      ((signed (S.2.2.1 i) + trunc (g i / gridStep P) : ℤ) : ℝ) / (P.q : ℝ)^2)
    let Z := project (1-2*P.δ) (z - ((k:ℝ)/(4*P.L)) • G)
    let X := (1-tau k) • x + (tau k) • Z
    let v := if j = 0 then X else Z
    change ‖coordVec (gridStep P) (packVec (P.p+2) (gridStep P) v)‖ ≤ _
    have hZ : ‖Z‖ ≤ 1-2*P.δ := project_bound _ (z - ((k:ℝ)/(4*P.L)) • G) hR
    have hτ := tau_bounds P t
    have hX : ‖X‖ ≤ 1-2*P.δ :=
      combo_bound hτ.1 hτ.2 (hprev 0) hZ
    have hv : ‖v‖ ≤ 1-2*P.δ := by
      dsimp only [v]; split_ifs <;> assumption
    have hv' : ‖v‖ ≤ 1 := hv.trans (by linarith)
    exact (rounding_vector P.p v hv').1.trans hv
  · exact hprev

theorem finite_expected_step {Ω : Type*} [Fintype Ω] (μ : Ω → ℝ)
    (hm : ∀ ω, 0 ≤ μ ω) (hμ : ∑ ω, μ ω = 1)
    {d : ℕ} {H : Vec d → ℝ} {P : Vec d → Vec d} {L R A α τ r B V : ℝ}
    {x z u : Vec d} {G Xq Zq : Ω → Vec d}
    (hH : DescentModel H P L) (hLip : LipschitzWith 1 H)
    (hA : 0 < A) (hα : 0 ≤ α) (hτ₀ : 0 ≤ τ) (hτ₁ : τ ≤ 1)
    (hweight : A*τ = α) (hstep : L*τ^2*A ≤ 1/2)
    (hR₀ : 0 ≤ R) (hR₁ : R ≤ 1) (hu : ‖u‖ ≤ R)
    (hzq : ∀ ω, ‖Zq ω‖ ≤ 1)
    (hrz : ∀ ω, ‖Zq ω - project R (z - α • G ω)‖ ≤ r)
    (hrx : ∀ ω, ‖Xq ω - ((1-τ) • x + τ • project R (z - α • G ω))‖ ≤ r)
    (hb : mean μ (fun ω => ⟪G ω - P ((1-τ) • x + τ • z), u-z⟫_ℝ) ≤ B)
    (hv : mean μ (fun ω => ‖G ω - P ((1-τ) • x + τ • z)‖^2) ≤ V) :
    mean μ (fun ω => energy H A (Xq ω) (Zq ω) u) ≤
      energy H (A-α) x z u + α*B + α^2*V + (A+3)*r := by
  let y := (1-τ) • x + τ • z
  let e := fun ω => G ω-P y
  let S := energy H (A-α) x z u
  have hh (v : Vec d) (h : ‖v‖ ≤ 1) : ‖v-u‖ ≤ 2 := by
    have := norm_sub_le v u
    linarith
  have hf (ω : Ω) : energy H A (Xq ω) (Zq ω) u ≤
      S + α*⟪e ω,u-z⟫_ℝ + α^2*‖e ω‖^2 + (A+3)*r := by
    have h₁ := accelerated_energy hH hA hα hτ₀ hτ₁ hweight hstep hR₀ hu
      (x := x) (z := z) (G := G ω)
    dsimp only at h₁
    have hz := (project_bound R (z - α • G ω) hR₀).trans hR₁
    have h₂ := energy_rounding hLip hA.le (hrx ω) (hrz ω) (hh _ hz) (hh _ (hzq ω))
    dsimp [e,y,S]
    linarith
  have hsum := Finset.sum_le_sum (s := (Finset.univ : Finset Ω))
    (fun ω _ => mul_le_mul_of_nonneg_left (hf ω) (hm ω))
  change mean μ (fun ω => energy H A (Xq ω) (Zq ω) u) ≤ S + α*B + α^2*V + (A+3)*r
  calc
    _ ≤ ∑ ω, μ ω * (S + α*⟪e ω,u-z⟫_ℝ + α^2*‖e ω‖^2 + (A+3)*r) := hsum
    _ = S + α*mean μ (fun ω => ⟪e ω,u-z⟫_ℝ) +
        α^2*mean μ (fun ω => ‖e ω‖^2) + (A+3)*r := by
      simp only [mean, Finset.mul_sum]
      have hh' (c : ℝ) : ∑ ω, μ ω*c = c := by rw [← Finset.sum_mul, hμ, one_mul]
      calc
        _ = (∑ ω, μ ω*S) + (∑ ω, α*(μ ω*⟪e ω,u-z⟫_ℝ)) +
            (∑ ω, α^2*(μ ω*‖e ω‖^2)) + (∑ ω, μ ω*((A+3)*r)) := by
          simp only [← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro ω _
          ring
        _ = _ := by rw [hh',hh']
    _ ≤ _ := by linarith [mul_le_mul_of_nonneg_left hb hα,
        mul_le_mul_of_nonneg_left hv (sq_nonneg α)]

theorem fps_feasibility {d : ℕ} (P : Parameters) (hδ : 0 ≤ P.δ)
    (hR : 0 ≤ 1-2*P.δ) (hs : 0 < P.s) (hds : (d : ℝ) ≤ (P.s : ℝ)^2)
    (hq : 0 < P.q) (E : Fields d P.p P.l ≃ Bits (memory d P.p P.l))
    {F : Objective d} (O : OraclePolicy F) (C : Coins (fps P E)) :
    ‖run (fps P E) O C‖ ≤ 1 ∧
      ∀ a ∈ (simulate (fps P E) O C (horizon P)).2, ‖a.1‖ ≤ 1 := by
  have main : ∀ n ≤ horizon P,
      (n ≠ 0 → Inside P (E.symm (simulate (fps P E) O C n).1)) ∧
      (∀ a ∈ (simulate (fps P E) O C n).2, ‖a.1‖ ≤ 1) := by
    intro n
    induction n with
    | zero =>
        intro _
        simp [simulate]
    | succ n ih =>
        intro h
        have hn : n < horizon P := Nat.lt_of_succ_le h
        have hp := ih (Nat.le_of_lt hn)
        let μ := (simulate (fps P E) O C n).1
        let L := (simulate (fps P E) O C n).2
        let t : Fin (horizon P) := ⟨n,hn⟩
        let q := chart P n (E.symm μ)
        have hq' : ‖q‖ ≤ 1 := by
          by_cases h0 : n = 0
          · simp [q, chart, h0]
          · exact chart_safe P hδ hs hds hq n (E.symm μ) (hp.1 h0)
        have hr :
            simulate (fps P E) O C (n+1) =
              (E (updateFields P n (E.symm μ) (O.grad L q) (C t)),
                (q,F.value q,O.grad L q)::L) := by
          simp only [simulate, hn, dite_true, fps]
          rfl
        rw [hr]
        constructor
        · intro _
          simp only [Equiv.symm_apply_apply]
          exact update_safe P hδ hR n (E.symm μ) (O.grad L q) (C t) hp.1
        · intro a ha
          rcases List.mem_cons.mp ha with hh | hh
          · simpa [hh] using hq'
          · exact hp.2 a hh
  have hT : horizon P ≠ 0 := by unfold horizon; omega
  have ht := main (horizon P) le_rfl
  refine ⟨?_, ht.2⟩
  exact ((ht.1 hT) 0).trans (by linarith)

theorem at_most_three_tiles {A B C : ℝ} (hA : 0 < |A|) (hB : |B| ≤ |A|)
    (j : ℕ) (S : Finset ℕ) (hS : ∀ i ∈ S, Crosses A B C j i) :
    S.card ≤ 3 := by
  by_cases h : S.Nonempty
  · let i₀ := S.min' h
    have hm := S.min'_mem h
    have hsub : S ⊆ Finset.Icc i₀ (i₀+2) := by
      intro i hi
      have hmin : i₀ ≤ i := S.min'_le i hi
      obtain ⟨u,v,hu0,hu1,hv0,hv1,he⟩ := hS i hi
      obtain ⟨u₀,v₀,hu₀0,hu₀1,hv₀0,hv₀1,he₀⟩ := hS i₀ hm
      have hdv : |v - v₀| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
      have heq : A * (u-u₀) = B * (v₀-v) := by linarith
      have haux := congrArg abs heq
      rw [abs_mul, abs_mul, abs_sub_comm v₀ v] at haux
      have hab : |u-u₀| ≤ 1 := by
        have := mul_le_mul_of_nonneg_left hdv (abs_nonneg B)
        by_contra! hh
        have := mul_lt_mul_of_pos_left hh hA
        linarith
      have huu := (abs_le.mp hab).2
      have hup : (i : ℝ) ≤ (i₀ : ℝ) + 2 := by linarith
      have hupi : i ≤ i₀+2 := by exact_mod_cast hup
      exact Finset.mem_Icc.mpr ⟨hmin,hupi⟩
    have hc := Finset.card_le_card hsub
    rw [Nat.card_Icc] at hc
    omega
  · rw [Finset.not_nonempty_iff_eq_empty.mp h]
    simp

theorem crossing_grid_bound {A B C : ℝ} (hA : 0 < |A|) (hB : |B| ≤ |A|)
    (q : ℕ) (S : Finset (Fin q × Fin q))
    (hS : ∀ i ∈ S, Crosses A B C i.2.val i.1.val) :
    S.card ≤ 3*q := by
  classical
  let row (j : Fin q) := S.filter (fun a => a.2 = j)
  have hrow (j : Fin q) : (row j).card ≤ 3 := by
    let ind := fun a : Fin q × Fin q => a.1.val
    have hinj : Set.InjOn ind (row j) := by
      intro i hi k hk hik
      have h₁ := Finset.mem_filter.mp hi
      have h₂ := Finset.mem_filter.mp hk
      exact Prod.ext (Fin.ext hik) (h₁.2.trans h₂.2.symm)
    rw [← Finset.card_image_of_injOn hinj]
    apply at_most_three_tiles hA hB j.val
    intro i hi
    obtain ⟨k, hk, hki⟩ := Finset.mem_image.mp hi
    have hp := Finset.mem_filter.mp hk
    rw [← hki, ← hp.2]
    exact hS k hp.1
  calc
    S.card = ∑ j : Fin q, (row j).card :=
      Finset.card_eq_sum_card_fiberwise (f := Prod.snd) (fun _ _ => Finset.mem_univ _)
    _ ≤ ∑ _j : Fin q, (3 : ℕ) := Finset.sum_le_sum fun j _ => hrow j
    _ = 3*q := by simp [Nat.mul_comm]

theorem one_ridge_variance {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (q : ℕ) (hq : 0 < q)
    (I : Finset (Fin q × Fin q)) (hI : I.card ≤ 3*q)
    (X : (Fin q × Fin q) → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ)
    (hind : Pairwise fun i j => X i ⟂ᵢ[μ] X j)
    (hb : ∀ i, ∀ᵐ ω ∂μ, X i ω ∈ Set.Icc (0 : ℝ) 1)
    (hc : ∀ i ∉ I, ∃ c : ℝ, X i =ᵐ[μ] fun _ => c) :
    variance (fun ω => (∑ i, X i ω) / (q : ℝ)^2) μ ≤ 3 / (q : ℝ)^3 := by
  classical
  have hs : variance (∑ i, X i) μ = ∑ i, variance (X i) μ :=
    IndepFun.variance_sum (fun i _ => hX i) (fun _ _ _ _ hij => hind hij)
  have hterm (i : Fin q × Fin q) : variance (X i) μ ≤ 1 := by
    have h := variance_le_sq_of_bounded (hb i) (hX i).aemeasurable
    norm_num at h
    linarith
  have hsum : (∑ i, variance (X i) μ) ≤ 3*(q : ℝ) := by
    calc
      _ = ∑ i ∈ I, variance (X i) μ := by
        symm
        refine Finset.sum_subset (Finset.subset_univ I) ?_
        intro i _ hnot
        obtain ⟨c, hconst⟩ := hc i hnot
        rw [variance_congr hconst]
        simp [variance, evariance]
      _ ≤ ∑ _i ∈ I, (1 : ℝ) := Finset.sum_le_sum (fun i _ => hterm i)
      _ = (I.card : ℝ) := by simp
      _ ≤ 3*(q : ℝ) := by exact_mod_cast hI
  have hmean :
      (fun ω => (∑ i, X i ω) / (q : ℝ)^2) =
        (fun ω => ((q : ℝ)^2)⁻¹ * (∑ i, X i) ω) := by
    funext ω
    simp [div_eq_mul_inv, mul_comm, Finset.sum_apply]
  rw [hmean, variance_const_mul, hs]
  calc
    _ ≤ (((q : ℝ)^2)⁻¹)^2 * (3*(q : ℝ)) :=
      mul_le_mul_of_nonneg_left hsum (sq_nonneg _)
    _ = 3 / (q : ℝ)^3 := by
      have hqn : (q : ℝ) ≠ 0 := by positivity
      field_simp

end MCO
