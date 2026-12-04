import Theory.Definitions

namespace GalerkinAMG

open Matrix
open scoped BigOperators

noncomputable section

theorem swcddm_energy {n : ℕ} (A : Sq n) (h : A.IsSymm) (x : Vec n) :
    energy A x =
      (∑ i, ∑ j, (-A i j) * (x i - x j)^2) / 2 + ∑ i, ground A i * (x i)^2 := by
  have he : energy A x = ∑ i, ∑ j, A i j * x i * x j := by
    unfold energy Matrix.mulVec dotProduct
    simp only [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hf : (∑ i, ∑ j, A i j * (x j)^2) = ∑ i, ∑ j, A i j * (x i)^2 := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [h.apply i j]
  have hg : (∑ i, ground A i * (x i)^2) = ∑ i, ∑ j, A i j * (x i)^2 := by
    simp only [ground, Finset.sum_mul]
  have hs : (∑ i, ∑ j, (-A i j) * (x i - x j)^2) =
      ∑ i, ∑ j, (2 * (A i j * x i * x j) - A i j * (x i)^2 - A i j * (x j)^2) := by
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [he, hg, hs]
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hf]
  ring

theorem swcddm_posDef {n : ℕ} (A : Sq n) (h : IsSWCDDM A) :
    A.PosDef := by
  classical
  rcases h with ⟨hs, hoff, hg, hp⟩
  refine Matrix.PosDef.of_dotProduct_mulVec_pos (Matrix.isHermitian_iff_isSymm.mpr hs) ?_
  intro x hx
  have hxform : star x ⬝ᵥ A.mulVec x = energy A x := by
    simp only [energy, star_trivial]
  rw [hxform, swcddm_energy A hs]
  have hw (i j : Fin n) : 0 ≤ (-A i j) * (x i - x j)^2 := by
    by_cases hij : i = j
    · subst j
      simp
    · exact mul_nonneg (neg_nonneg.mpr (hoff i j hij)) (sq_nonneg _)
  have hgx (i : Fin n) : 0 ≤ ground A i * (x i)^2 :=
    mul_nonneg (hg i) (sq_nonneg _)
  have h1 : 0 ≤ ∑ i, ∑ j, (-A i j) * (x i - x j)^2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hw i j
  have h2 : 0 ≤ ∑ i, ground A i * (x i)^2 :=
    Finset.sum_nonneg fun i _ => hgx i
  by_contra! hf
  have hz1 : (∑ i, ∑ j, (-A i j) * (x i - x j)^2) = 0 := by linarith
  have hz2 : (∑ i, ground A i * (x i)^2) = 0 := by linarith
  have hdiff (i j : Fin n) (hij : edge A i j) : x i = x j := by
    have hh : (-A i j) * (x i - x j)^2 = 0 := by
      apply le_antisymm _ (hw i j)
      calc
        _ ≤ ∑ y, (-A i y) * (x i - x y)^2 :=
          Finset.single_le_sum (fun k _ => hw i k) (Finset.mem_univ j)
        _ ≤ ∑ z, ∑ y, (-A z y) * (x z - x y)^2 :=
          Finset.single_le_sum
            (fun l _ => Finset.sum_nonneg fun k _ => hw l k) (Finset.mem_univ i)
        _ = 0 := hz1
    have : (x i - x j)^2 = 0 := (mul_eq_zero.mp hh).resolve_left (neg_ne_zero.mpr hij.2)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp this)
  have hpin (j : Fin n) (hj : 0 < ground A j) : x j = 0 := by
    have hh : ground A j * (x j)^2 = 0 := by
      apply le_antisymm _ (hgx j)
      calc
        _ ≤ ∑ i, ground A i * (x i)^2 :=
          Finset.single_le_sum (fun i _ => hgx i) (Finset.mem_univ j)
        _ = 0 := hz2
    exact sq_eq_zero_iff.mp ((mul_eq_zero.mp hh).resolve_left (ne_of_gt hj))
  apply hx
  funext i
  obtain ⟨j, hj, hg'⟩ := hp i
  have hpath : x i = x j := by
    clear hf hz1 hz2 hg' hp
    induction hj with
    | refl => rfl
    | tail _ hed ih => exact ih.trans (hdiff _ _ hed)
  exact hpath.trans (hpin j hg')

theorem galerkin_energy {n k : ℕ} (A : Sq n) (P : Rect n k) (x : Vec k) :
    energy (galerkin A P) x = energy A (P.mulVec x) := by
  simp only [energy, galerkin, ← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec]
  exact dotProduct_comm _ _

theorem galerkin_posDef {n k : ℕ} (A : Sq n) (P : Rect n k)
    (hA : A.PosDef) (hP : Function.Injective P.mulVec) :
    (galerkin A P).PosDef := by
  rw [galerkin, ← Matrix.conjTranspose_eq_transpose_of_trivial]
  exact hA.conjTranspose_mul_mul_same hP

theorem ssor_legal {n : ℕ} (A : Sq n) (order : Equiv.Perm (Fin n)) (ω : ℝ)
    (hA : A.PosDef) (hω : 0 < ω) (hω2 : ω < 2) :
    legalSmoother A (ssor A order ω) := by
  have hs : A.IsSymm := hA.isHermitian.isSymm
  have hd : ssor A order ω + (ssor A order ω)ᵀ - A =
      diagonal (fun i => (2/ω-1) * A i i) := by
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.transpose_apply, ssor]
    by_cases hij : i = j
    · subst j
      simp only [ite_true, Matrix.diagonal_apply_eq]
      ring
    · have hji := Ne.symm hij
      have hne : order i ≠ order j := fun h => hij (order.injective h)
      have hAij : A j i = A i j := hs.apply i j
      rcases lt_or_gt_of_ne hne with hlt | hlt
      · simp [hij, hji, hlt, not_lt_of_ge hlt.le, hAij]
      · simp [hij, hji, hlt, not_lt_of_ge hlt.le]
  rw [legalSmoother, hd, Matrix.posDef_diagonal_iff]
  intro i
  exact mul_pos (sub_pos.mpr ((lt_div_iff₀ hω).mpr (by simpa using hω2))) hA.diag_pos

theorem post_adjoint {n : ℕ} (A M : Sq n) (ν : ℕ) (hA : A.IsSymm) :
    A * post A M ν = (pre A M ν)ᵀ * A := by
  have hs : Aᵀ = A := hA
  have hb : A * (1 - (Mᵀ)⁻¹ * A) = (1 - M⁻¹ * A)ᵀ * A := by
    simp only [Matrix.mul_sub, Matrix.mul_one, Matrix.transpose_sub, Matrix.transpose_one,
      Matrix.transpose_mul, Matrix.transpose_nonsing_inv, hs, Matrix.sub_mul,
      Matrix.one_mul, Matrix.mul_assoc]
  induction ν with
  | zero => simp [pre, post]
  | succ ν ih =>
    let C := 1 - M⁻¹ * A
    let D := 1 - (Mᵀ)⁻¹ * A
    change A * D ^ (ν+1) = (C ^ (ν+1))ᵀ * A
    change A * D ^ ν = (C ^ ν)ᵀ * A at ih
    calc
      A * D ^ (ν+1) = (A * D ^ ν) * D := by rw [pow_succ, Matrix.mul_assoc]
      _ = (C ^ ν)ᵀ * (A * D) := by rw [ih, Matrix.mul_assoc]
      _ = (C ^ (ν+1))ᵀ * A := by
        rw [pow_succ', Matrix.transpose_mul, Matrix.mul_assoc]
        congr 1

theorem cycle_step_gain {n k : ℕ} (A M : Sq n) (P : Rect n k) (ν γ : ℕ)
    (Ec : Sq k) (hA : A.PosDef) (x : Vec n) :
    (A.mulVec x) ⬝ᵥ
        (((1 - stepError A M P ν γ Ec) * A⁻¹).mulVec (A.mulVec x)) =
      stepGain A M P ν (coarseOperator (galerkin A P) Ec γ) x := by
  have ha : A.IsSymm := hA.isHermitian.isSymm
  have hinv : A⁻¹ * A = 1 := A.nonsing_inv_mul ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit)
  let S := pre A M ν
  let B := post A M ν
  let D := coarseOperator (galerkin A P) Ec γ
  let G : Sq n := 1 - P * D * Pᵀ * A
  have hb : A * B = Sᵀ * A := post_adjoint A M ν ha
  have hs : Aᵀ = A := ha
  change (A.mulVec x) ⬝ᵥ (((1 - B*G*S)*A⁻¹).mulVec (A.mulVec x)) =
    energy A x - energy A (S.mulVec x) +
      (Pᵀ.mulVec (A.mulVec (S.mulVec x))) ⬝ᵥ (D.mulVec (Pᵀ.mulVec (A.mulVec (S.mulVec x))))
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hinv, Matrix.mul_one]
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub, dotProduct_comm (A.mulVec x) x]
  have ht : A.mulVec ((B * G * S).mulVec x) = Sᵀ.mulVec (A.mulVec (G.mulVec (S.mulVec x))) := by
    simp only [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hb]
  have hmove (u v : Vec n) : A.mulVec u ⬝ᵥ v = u ⬝ᵥ A.mulVec v := by
    calc
      A.mulVec u ⬝ᵥ v = v ⬝ᵥ A.mulVec u := dotProduct_comm _ _
      _ = v ⬝ᵥ Aᵀ.mulVec u := by rw [hs]
      _ = u ⬝ᵥ A.mulVec v := Matrix.dotProduct_transpose_mulVec A v u
  rw [hmove x ((B*G*S).mulVec x), ht, Matrix.dotProduct_transpose_mulVec]
  rw [dotProduct_comm (A.mulVec (G.mulVec (S.mulVec x))) (S.mulVec x)]
  let u := S.mulVec x
  change x ⬝ᵥ A.mulVec x - u ⬝ᵥ A.mulVec (G.mulVec u) =
    energy A x - energy A u + Pᵀ.mulVec (A.mulVec u) ⬝ᵥ (D.mulVec (Pᵀ.mulVec (A.mulVec u)))
  simp only [G, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub, dotProduct_sub,
    ← Matrix.mulVec_mulVec, energy]
  let v := D.mulVec (Pᵀ.mulVec (A.mulVec u))
  have hz : u ⬝ᵥ A.mulVec (P.mulVec v) = Pᵀ.mulVec (A.mulVec u) ⬝ᵥ v := by
    rw [← hmove u (P.mulVec v), ← Matrix.dotProduct_transpose_mulVec P, dotProduct_comm]
  change x ⬝ᵥ A.mulVec x - (u ⬝ᵥ A.mulVec u - u ⬝ᵥ A.mulVec (P.mulVec v)) =
    x ⬝ᵥ A.mulVec x - u ⬝ᵥ A.mulVec u + Pᵀ.mulVec (A.mulVec u) ⬝ᵥ v
  rw [hz]
  ring

private lemma adjoint_power {n : ℕ} (A E : Sq n) (h : A*E = Eᵀ*A) (γ : ℕ) :
    A*E^γ = (E^γ)ᵀ*A := by
  induction γ with
  | zero => simp
  | succ j ih =>
    calc
      A*E^(j+1) = (A*E^j)*E := by rw [pow_succ,Matrix.mul_assoc]
      _ = (E^j)ᵀ*(A*E) := by rw [ih,Matrix.mul_assoc]
      _ = (E^(j+1))ᵀ*A := by rw [h,pow_succ' E,Matrix.transpose_mul,Matrix.mul_assoc]

private lemma adjoint_gives_symmetric {n : ℕ} (A E : Sq n) (hA : A.PosDef)
    (hE : A*E = Eᵀ*A) : ((1-E)*A⁻¹).IsSymm := by
  have hs : Aᵀ=A := hA.isHermitian.isSymm
  have hdet := (Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit
  have hswap : A⁻¹*Eᵀ=E*A⁻¹ := by
    calc
      _ = A⁻¹*(Eᵀ*A)*A⁻¹ := by
        simp only [Matrix.mul_assoc,A.mul_nonsing_inv hdet,Matrix.mul_one]
      _ = _ := by
        simp only [← hE,← Matrix.mul_assoc,A.nonsing_inv_mul hdet,Matrix.one_mul]
  change ((1-E)*A⁻¹)ᵀ=(1-E)*A⁻¹
  simp only [Matrix.transpose_mul,Matrix.transpose_sub,Matrix.transpose_one,
    Matrix.transpose_nonsing_inv,hs,Matrix.mul_sub,Matrix.sub_mul,Matrix.mul_one,Matrix.one_mul,hswap]

theorem cycle_symmetric {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hA : A.PosDef) (hP : H.injectiveTransfers) : H.Z.IsSymm := by
  induction H with
  | @leaf n A =>
    simpa only [Hierarchy.Z,Hierarchy.E,sub_zero,Matrix.one_mul] using hA.inv.isHermitian.isSymm
  | @step n k A P M ν γ sub ih =>
    obtain ⟨hp,ht⟩ := hP
    let Ac := galerkin A P
    let Ec := sub.E
    have hac : Ac.PosDef := galerkin_posDef A P hA hp
    have hacs : Acᵀ=Ac := hac.isHermitian.isSymm
    have hsub : sub.Zᵀ=sub.Z := ih hac ht
    have hd : IsUnit Ac.det := (Matrix.isUnit_iff_isUnit_det Ac).mp hac.isUnit
    have hEc : Ec = 1-sub.Z*Ac := by
      have he : sub.Z*Ac=1-Ec := by
        change ((1-Ec)*Ac⁻¹)*Ac = _
        rw [Matrix.mul_assoc,Ac.nonsing_inv_mul hd,Matrix.mul_one]
      rw [he]
      abel
    have hacadj : Ac*Ec=Ecᵀ*Ac := by
      rw [hEc]
      simp only [Matrix.mul_sub,Matrix.sub_mul,Matrix.mul_one, Matrix.one_mul,
        Matrix.transpose_sub,Matrix.transpose_one,Matrix.transpose_mul,hacs,hsub,Matrix.mul_assoc]
    let D := coarseOperator Ac Ec γ
    have hDs : Dᵀ=D := adjoint_gives_symmetric Ac (Ec^γ) hac (adjoint_power Ac Ec hacadj γ)
    let G : Sq n := 1-P*D*Pᵀ*A
    let S := pre A M ν
    have has : Aᵀ=A := hA.isHermitian.isSymm
    have hG : (A*G)ᵀ=A*G := by
      simp only [G,Matrix.mul_sub,Matrix.mul_one,Matrix.transpose_sub,Matrix.transpose_mul,
        Matrix.transpose_transpose,has,hDs,Matrix.mul_assoc]
    have hE : A*stepError A M P ν γ Ec = Sᵀ*(A*G)*S := by
      change A*(post A M ν*G*S) = _
      simp only [← Matrix.mul_assoc,post_adjoint A M ν hA.isHermitian.isSymm,S]
    have hEs : A*stepError A M P ν γ Ec = (stepError A M P ν γ Ec)ᵀ*A := by
      have he : (A*stepError A M P ν γ Ec)ᵀ=A*stepError A M P ν γ Ec := by
        rw [hE]
        calc
          _ = Sᵀ*(A*G)ᵀ*S := by
            simp only [Matrix.transpose_mul,Matrix.transpose_transpose,Matrix.mul_assoc]
          _ = _ := by rw [hG]
      calc
        _ = (A*stepError A M P ν γ Ec)ᵀ := he.symm
        _ = _ := by simp only [Matrix.transpose_mul,has]
    exact adjoint_gives_symmetric A _ hA hEs

private lemma spectral_posDef {n : ℕ} {A Z : Sq n} {a b : ℝ}
    (hA : A.PosDef) (hs : Z.IsSymm) (ha : 0 < a) (h : SpectralEquiv A Z a b) :
    Z.PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos (Matrix.isHermitian_iff_isSymm.mpr hs) ?_
  intro y hy
  let x := A⁻¹.mulVec y
  have hxy : A.mulVec x = y := by
    simp only [x,Matrix.mulVec_mulVec,A.mul_nonsing_inv ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit),
      Matrix.one_mulVec]
  have hx : x ≠ 0 := fun hh => hy (by simpa only [hh,Matrix.mulVec_zero] using hxy.symm)
  have he : 0 < energy A x := by
    simpa only [energy,star_trivial] using hA.dotProduct_mulVec_pos hx
  have hb := (h x).1
  rw [hxy] at hb
  simpa only [star_trivial] using (mul_pos ha he).trans_le hb

private lemma move_mulVec {n : ℕ} {A : Sq n} (hA : A.IsSymm) (u v : Vec n) :
    A.mulVec u ⬝ᵥ v = u ⬝ᵥ A.mulVec v := by
  have ht : Aᵀ = A := hA
  calc
    _ = v ⬝ᵥ A.mulVec u := dotProduct_comm _ _
    _ = v ⬝ᵥ Aᵀ.mulVec u := by rw [ht]
    _ = _ := Matrix.dotProduct_transpose_mulVec A v u

private lemma psd_pair_bound {n : ℕ} (Q : Sq n) (hQ : Q.PosSemidef) (x y : Vec n) :
    (x ⬝ᵥ Q.mulVec y)^2 ≤ energy Q x * energy Q y := by
  let a := energy Q y
  let b := x ⬝ᵥ Q.mulVec y
  have ha : 0 ≤ a := by
    simpa only [a,energy,star_trivial] using hQ.dotProduct_mulVec_nonneg y
  change b^2 ≤ energy Q x*a
  rcases ha.eq_or_lt with hz | hp
  · have hz' : star y ⬝ᵥ Q.mulVec y = 0 := by
      simpa only [star_trivial] using (show (y ⬝ᵥ Q.mulVec y) = 0 from hz.symm)
    have hy : Q.mulVec y=0 := hQ.dotProduct_mulVec_zero_iff.mp hz'
    simp [b,hy,← hz]
  · let z : Vec n := a • x - b • y
    have hc : y ⬝ᵥ Q.mulVec x=b := by
      rw [← move_mulVec hQ.isHermitian.isSymm y x, dotProduct_comm]
    have henergy : energy Q z = a*(energy Q x*a-b^2) := by
      unfold z
      simp only [energy,Matrix.mulVec_sub,Matrix.mulVec_smul,dotProduct_sub,sub_dotProduct,
        dotProduct_smul,smul_dotProduct,smul_eq_mul,hc]
      change a*(a*energy Q x-b*b)-b*(a*b-b*a)=a*(energy Q x*a-b^2)
      ring
    have hnon : 0 ≤ energy Q z := by
      simpa only [energy,star_trivial] using hQ.dotProduct_mulVec_nonneg z
    rw [henergy] at hnon
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hnon hp)

private lemma gain_from_error {n : ℕ} (A E : Sq n) (hA : A.PosDef) (x : Vec n) :
    A.mulVec x ⬝ᵥ (((1-E)*A⁻¹).mulVec (A.mulVec x)) =
      energy A x - energy (A*E) x := by
  have hi := A.nonsing_inv_mul ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit)
  rw [Matrix.mulVec_mulVec,Matrix.mul_assoc,hi,Matrix.mul_one,
    Matrix.sub_mulVec,Matrix.one_mulVec,dotProduct_sub,dotProduct_comm (A.mulVec x) x]
  rw [move_mulVec hA.isHermitian.isSymm x (E.mulVec x),Matrix.mulVec_mulVec]
  rfl

theorem coarse_square_spectral {n : ℕ} (A E : Sq n) (b : ℝ)
    (hA : A.PosDef) (_hb : 0 < b) (hb1 : b ≤ 1)
    (hs : ((1-E)*A⁻¹).IsSymm) (h : SpectralEquiv A ((1-E)*A⁻¹) b 1) :
    SpectralEquiv A (coarseOperator A E 2) (1-(1-b)^2) 1 := by
  let B := (1-E)*A⁻¹
  let Q := A*E
  have hB : Bᵀ=B := hs
  have hAs : Aᵀ=A := hA.isHermitian.isSymm
  have hbA : B*A=1-E := by
    simp only [B,Matrix.mul_assoc,A.nonsing_inv_mul ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit),
      Matrix.mul_one]
  have hE : E=1-B*A := by rw [hbA]; abel
  have hAE : A*E=Eᵀ*A := by
    rw [hE]
    simp only [Matrix.mul_sub,Matrix.sub_mul,Matrix.mul_one, Matrix.one_mul,
      Matrix.transpose_sub,Matrix.transpose_one,Matrix.transpose_mul,hAs,hB,Matrix.mul_assoc]
  have hq (x : Vec n) : 0 ≤ energy Q x ∧ energy Q x ≤ (1-b)*energy A x := by
    have hd := h x
    rw [gain_from_error A E hA x,one_mul] at hd
    change 0 ≤ energy (A*E) x ∧ energy (A*E) x ≤ (1-b)*energy A x
    constructor <;> linarith only [hd.1,hd.2]
  have hQ : Q.PosSemidef := by
    have hqs : Q.IsSymm := by
      change (A*E)ᵀ = A*E
      rw [Matrix.transpose_mul,hAs,← hAE]
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
      (Matrix.isHermitian_iff_isSymm.mpr hqs) ?_
    intro x
    simpa only [star_trivial,energy] using (hq x).1
  intro x
  unfold coarseOperator
  rw [gain_from_error A (E^2) hA x,one_mul]
  let u := E.mulVec x
  have hf : energy (A*E^2) x = energy A u := by
    rw [pow_two,← Matrix.mul_assoc,hAE]
    simp only [energy,← Matrix.mulVec_mulVec,Matrix.dotProduct_transpose_mulVec,u]
    exact dotProduct_comm _ _
  have hbil : x ⬝ᵥ Q.mulVec u = energy A u := by
    change x ⬝ᵥ (A*E).mulVec (E.mulVec x) = _
    rw [hAE,← Matrix.mulVec_mulVec,Matrix.dotProduct_transpose_mulVec]
    exact dotProduct_comm _ _
  have hpos : 0 ≤ energy A u := by
    simpa only [energy,star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg u
  have hx0 : 0 ≤ energy A x := by
    simpa only [energy,star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg x
  have hlimit : energy A u ≤ (1-b)^2*energy A x := by
    rcases hpos.eq_or_lt with hzero | hu
    · rw [← hzero]
      exact mul_nonneg (sq_nonneg _) hx0
    · have hc := psd_pair_bound Q hQ x u
      rw [hbil] at hc
      have ht := mul_le_mul (hq x).2 (hq u).2 (hq u).1 (mul_nonneg (sub_nonneg.mpr hb1) hx0)
      have hbnd := hc.trans ht
      apply le_of_mul_le_mul_right _ hu
      nlinarith only [hbnd]
  rw [hf]
  constructor <;> linarith only [hlimit,hpos]

private lemma transpose_pair {n k : ℕ} (P : Rect n k) (a : Vec n) (b : Vec k) :
    a ⬝ᵥ P.mulVec b = Pᵀ.mulVec a ⬝ᵥ b := by
  rw [dotProduct_comm (Pᵀ.mulVec a) b, Matrix.dotProduct_transpose_mulVec]

private lemma norm_average_bound (X R D ee ff τ ξ b : ℝ)
    (hX : 0 ≤ X) (hR : 0 ≤ R) (hD : 0 ≤ D)
    (hτ : 1 ≤ τ) (hξ : 0 ≤ ξ) (hb : 0 < b)
    (hXF : X = ee + ff)
    (he : ee^2 ≤ τ*R*X) (hf : ff^2 ≤ ξ*D*X) :
    X ≤ (τ/b+ξ) * (b*R+D) := by
  have ht0 : 0 ≤ τ := by linarith
  let a := Real.sqrt (τ*R)
  let c := Real.sqrt (ξ*D)
  let w := Real.sqrt X
  have ha : a^2 = τ*R := Real.sq_sqrt (mul_nonneg ht0 hR)
  have hc : c^2 = ξ*D := Real.sq_sqrt (mul_nonneg hξ hD)
  have hw : w^2 = X := Real.sq_sqrt hX
  have ha0 : 0 ≤ a := Real.sqrt_nonneg _
  have hc0 : 0 ≤ c := Real.sqrt_nonneg _
  have hw0 : 0 ≤ w := Real.sqrt_nonneg _
  have he' : ee ≤ a*w := by
    apply le_of_sq_le_sq _ (mul_nonneg ha0 hw0)
    simpa only [mul_pow, ha, hw] using he
  have hf' : ff ≤ c*w := by
    apply le_of_sq_le_sq _ (mul_nonneg hc0 hw0)
    simpa only [mul_pow, hc, hw] using hf
  have hlin : w ≤ a+c := by
    rcases hw0.eq_or_lt with hz | hp
    · rw [← hz]
      positivity
    · apply le_of_mul_le_mul_right _ hp
      rw [add_mul, ← sq, hw]
      exact hXF ▸ add_le_add he' hf'
  have hsq : X ≤ (a+c)^2 := by
    rw [← hw]
    exact pow_le_pow_left₀ hw0 hlin 2
  apply hsq.trans
  let p := Real.sqrt (τ/b)
  let q := Real.sqrt ξ
  let r := Real.sqrt (b*R)
  let s := Real.sqrt D
  have hp : p^2 = τ/b := Real.sq_sqrt (div_nonneg ht0 hb.le)
  have hq : q^2 = ξ := Real.sq_sqrt hξ
  have hr : r^2 = b*R := Real.sq_sqrt (mul_nonneg hb.le hR)
  have hs : s^2 = D := Real.sq_sqrt hD
  have heq : a = p*r := by
    apply le_antisymm
    · apply le_of_sq_le_sq _ (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      rw [mul_pow,ha,hp,hr,div_mul_eq_mul_div,mul_comm b R, ← mul_assoc, mul_div_cancel_right₀ _ hb.ne']
    · apply le_of_sq_le_sq _ ha0
      rw [mul_pow,ha,hp,hr,div_mul_eq_mul_div,mul_comm b R, ← mul_assoc, mul_div_cancel_right₀ _ hb.ne']
  have hceq : c = q*s := by
    apply le_antisymm
    · apply le_of_sq_le_sq _ (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      rw [mul_pow,hc,hq,hs]
    · apply le_of_sq_le_sq _ hc0
      rw [mul_pow,hc,hq,hs]
  rw [heq, hceq, ← hp, ← hq, ← hr, ← hs]
  nlinarith only [sq_nonneg (p*s-q*r)]

private lemma residual_inverse_le {n k : ℕ} (A : Sq n) (P : Rect n k)
    (hA : A.PosDef) (hAc : (galerkin A P).PosDef) (u : Vec n) :
    energy (galerkin A P)⁻¹ (Pᵀ.mulVec (A.mulVec u)) ≤ energy A u := by
  let Ac := galerkin A P
  let r := Pᵀ.mulVec (A.mulVec u)
  let y := Ac⁻¹.mulVec r
  have hiy : Ac.mulVec y = r := by
    simp only [y, Matrix.mulVec_mulVec,
      Ac.mul_nonsing_inv ((Matrix.isUnit_iff_isUnit_det Ac).mp hAc.isUnit), Matrix.one_mulVec]
  have hR : energy A (P.mulVec y) = energy Ac⁻¹ r := by
    rw [← galerkin_energy]
    change y ⬝ᵥ Ac.mulVec y = r ⬝ᵥ y
    rw [hiy, dotProduct_comm]
  have hbil : P.mulVec y ⬝ᵥ A.mulVec u = energy Ac⁻¹ r := by
    rw [dotProduct_comm, transpose_pair]
    rfl
  have hnon : 0 ≤ energy Ac⁻¹ r := by
    simpa only [energy, star_trivial] using hAc.inv.posSemidef.dotProduct_mulVec_nonneg r
  have hb := hA.star_dotProduct_mulVec_mul_le (P.mulVec y) u
  simp only [star_trivial] at hb
  change (P.mulVec y ⬝ᵥ A.mulVec u) * (P.mulVec y ⬝ᵥ A.mulVec u) ≤
    energy A (P.mulVec y) * energy A u at hb
  rw [hbil,hR] at hb
  rcases hnon.eq_or_lt with hz | hp
  · rw [← hz]
    simpa only [energy, star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg u
  · exact le_of_mul_le_mul_left hb hp

private lemma powered_step_certificate {n k : ℕ} (A M : Sq n) (P : Rect n k)
    (ν γ : ℕ) (Ec : Sq k) (τ ξ b : ℝ)
    (hA : A.PosDef) (hb : 0 < b)
    (hc : LocalResidualWitness A M P ν τ ξ)
    (hspec : SpectralEquiv (galerkin A P) (coarseOperator (galerkin A P) Ec γ) b 1) :
    SpectralEquiv A ((1 - stepError A M P ν γ Ec) * A⁻¹)
      (b / (τ + b * (1+ξ))) 1 := by
  rcases hc with ⟨hP,hτ,hξ,f,hf⟩
  let Ac := galerkin A P
  let D := coarseOperator Ac Ec γ
  have hAc : Ac.PosDef := galerkin_posDef A P hA hP
  intro x
  rw [cycle_step_gain A M P ν γ Ec hA]
  let u := (pre A M ν).mulVec x
  let y := u ∘ f
  let r := Pᵀ.mulVec (A.mulVec u)
  let l := energy A x - energy A u
  let R := energy Ac⁻¹ r
  let d := r ⬝ᵥ D.mulVec r
  have hy' : Ac.mulVec (Ac⁻¹.mulVec r) = r := by
    rw [Matrix.mulVec_mulVec,
      Ac.mul_nonsing_inv ((Matrix.isUnit_iff_isUnit_det Ac).mp hAc.isUnit), Matrix.one_mulVec]
  have hy'' : energy Ac (Ac⁻¹.mulVec r) = R := by
    unfold energy
    rw [hy', dotProduct_comm]
    rfl
  have hspec' := hspec (Ac⁻¹.mulVec r)
  change b*energy Ac (Ac⁻¹.mulVec r) ≤ _ ∧ _ ≤ 1*energy Ac (Ac⁻¹.mulVec r) at hspec'
  rw [hy', hy'', one_mul] at hspec'
  have hd : b*R ≤ d ∧ d ≤ R := hspec'
  have hR : 0 ≤ R := by
    simpa only [R, energy, star_trivial] using hAc.inv.posSemidef.dotProduct_mulVec_nonneg r
  have hu : 0 ≤ energy A u := by
    simpa only [energy, star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg u
  obtain ⟨hl0, hty, hz⟩ := hf x
  have hl : 0 ≤ l := sub_nonneg.mpr hl0
  have hle : R ≤ energy A u := residual_inverse_le A P hA hAc u
  let ee := r ⬝ᵥ y
  let ff := (A.mulVec u) ⬝ᵥ (u - P.mulVec y)
  have heq : energy A u = ee + ff := by
    unfold ee ff
    rw [dotProduct_sub, transpose_pair P (A.mulVec u) y, dotProduct_comm (A.mulVec u) u]
    change u ⬝ᵥ A.mulVec u = (r ⬝ᵥ y) + (u ⬝ᵥ A.mulVec u - (r ⬝ᵥ y))
    ring
  have hco : ee ^ 2 ≤ τ*R * energy A u := by
    have hcauchy := hAc.star_dotProduct_mulVec_mul_le (Ac⁻¹.mulVec r) y
    simp only [star_trivial] at hcauchy
    change (Ac⁻¹.mulVec r ⬝ᵥ Ac.mulVec y) * (Ac⁻¹.mulVec r ⬝ᵥ Ac.mulVec y) ≤
      energy Ac (Ac⁻¹.mulVec r) * energy Ac y at hcauchy
    have hbil : Ac⁻¹.mulVec r ⬝ᵥ Ac.mulVec y = ee := by
      rw [← move_mulVec hAc.isHermitian.isSymm, hy']
    rw [hbil, hy'', ← sq] at hcauchy
    exact hcauchy.trans (by
      have h := mul_le_mul_of_nonneg_left hty hR
      change R * energy Ac y ≤ τ * R * energy A u
      nlinarith only [h])
  have hsum := norm_average_bound (energy A u) R l ee ff τ ξ b hu hR hl hτ hξ hb heq hco hz
  change b / (τ + b * (1+ξ)) * energy A x ≤ l+d ∧ l+d ≤ 1*energy A x
  constructor
  · have ht : 0 < τ + b * (1+ξ) := by
      have : 0 ≤ b*(1+ξ) := mul_nonneg hb.le (by linarith)
      linarith
    have hp : 0 ≤ τ/b+ξ := by positivity
    have hsum' : energy A x ≤ (τ/b+ξ+1)*(l+d) := by
      have h1 := mul_le_mul_of_nonneg_left (add_le_add hd.1 (le_refl l)) hp
      have h2 := add_le_add hsum (le_refl l)
      have h3 : 0 ≤ d := (mul_nonneg hb.le hR).trans hd.1
      change energy A x ≤ _
      dsimp [l] at *
      linarith only [h1,h2,h3]
    have hscale : (b / (τ + b * (1+ξ))) * (τ/b+ξ+1) = 1 := by
      field_simp [ht.ne', hb.ne']
      <;> ring
    have hh := mul_le_mul_of_nonneg_left hsum' (div_nonneg hb.le ht.le)
    rwa [← mul_assoc, hscale, one_mul] at hh
  · rw [one_mul]
    change energy A x - energy A u + d ≤ energy A x
    linarith only [hd.2,hle]

theorem v_step_certificate {n k : ℕ} (A M : Sq n) (P : Rect n k)
    (ν : ℕ) (Ec : Sq k) (τ ξ b : ℝ)
    (hA : A.PosDef) (hb : 0 < b) (_hb1 : b ≤ 1)
    (hc : LocalResidualWitness A M P ν τ ξ)
    (hspec : SpectralEquiv (galerkin A P) (coarseOperator (galerkin A P) Ec 1) b 1) :
    SpectralEquiv A ((1 - stepError A M P ν 1 Ec) * A⁻¹)
      (b / (τ + b * (1+ξ))) 1 :=
  powered_step_certificate A M P ν 1 Ec τ ξ b hA hb hc hspec

theorem v_cycle_certificate {n : ℕ} {A : Sq n} (H : Hierarchy A) (b : ℝ)
    (hA : A.PosDef) (hc : H.VBound b) :
    SpectralEquiv A H.Z b 1 := by
  induction H generalizing b with
  | @leaf n A =>
    intro x
    simp only [Hierarchy.Z, Hierarchy.E, sub_zero, Matrix.one_mul] 
    have hi : A⁻¹ * A = 1 := A.nonsing_inv_mul ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit)
    have hq : 0 ≤ energy A x := by
      simpa only [energy, star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg x
    have hb : b ≤ 1 := hc.2
    rw [Matrix.mulVec_mulVec, hi, Matrix.one_mulVec, dotProduct_comm (A.mulVec x) x]
    change b * energy A x ≤ energy A x ∧ energy A x ≤ 1 * energy A x
    exact ⟨(mul_le_mul_of_nonneg_right hb hq).trans_eq (one_mul _), (one_mul _).ge⟩
  | @step n k A P M ν γ sub ih =>
    obtain ⟨rfl, τ, ξ, bc, _, hbc, hbc1, hb, hloc, hsub⟩ := hc
    have hAc := galerkin_posDef A P hA hloc.1
    have hs := ih bc hAc hsub
    have hs' : SpectralEquiv (galerkin A P) (coarseOperator (galerkin A P) sub.E 1) bc 1 := by
      simpa only [coarseOperator, pow_one, Hierarchy.Z] using hs
    have h := v_step_certificate A M P ν sub.E τ ξ bc hA hbc hbc1 hloc hs'
    intro x
    have hq : 0 ≤ energy A x := by
      simpa only [energy, star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg x
    exact ⟨(mul_le_mul_of_nonneg_right hb hq).trans (h x).1, (h x).2⟩

theorem root_work_bound {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (h : H.WorkData) : H.cycleWork ≤ 57*n := by
  induction H with
  | @leaf n A =>
    change n*n ≤ 57*n
    exact Nat.mul_le_mul_right n (le_trans h (by decide))
  | @step n k A P M ν γ sub ih =>
    obtain ⟨rfl,rfl,hk,hm,hp,hs⟩ := h
    have hw := ih hs
    change 3*nnz A + 2*nnz P + 1*sub.cycleWork ≤ 57*n
    omega

private lemma root_depth_bound {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hr : H.RootBounds) : (64 : ℝ)^H.depth ≤ (n : ℝ)^8 := by
  induction H with
  | @leaf n A =>
    change n = 1 at hr
    subst n
    simp [Hierarchy.depth]
  | @step n k A P M ν γ sub ih =>
    obtain ⟨_,_,hk,_,hs⟩ := hr
    have hkn : (k : ℝ) ≤ (19/32 : ℝ) * n := by
      have hc : 32*(k : ℝ) ≤ 19*(n : ℝ) := by exact_mod_cast hk
      linarith
    have hp := pow_le_pow_left₀ (Nat.cast_nonneg k) hkn 8
    have ht : (64 : ℝ)*(19/32 : ℝ)^8 ≤ 1 := by norm_num
    change (64 : ℝ)^(sub.depth+1) ≤ (n : ℝ)^8
    rw [pow_succ, mul_comm ((64 : ℝ)^sub.depth)]
    calc
      _ ≤ 64 * (k : ℝ)^8 := mul_le_mul_of_nonneg_left (ih hs) (by norm_num)
      _ ≤ 64 * ((19/32 : ℝ)*(n : ℝ))^8 := mul_le_mul_of_nonneg_left hp (by norm_num)
      _ ≤ _ := by
        rw [mul_pow, ← mul_assoc]
        exact (mul_le_mul_of_nonneg_right ht (by positivity)).trans_eq (one_mul _)

private lemma root_propagate {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hr : H.RootBounds) :
    H.VBound (1 / (2*(64 : ℝ)^H.depth - 1)) := by
  induction H with
  | @leaf n A =>
    norm_num [Hierarchy.VBound, Hierarchy.depth]
  | @step n k A P M ν γ sub ih =>
    obtain ⟨rfl,rfl,_,hl,hs⟩ := hr
    let B : ℝ := 2*(64 : ℝ)^sub.depth - 1
    have hB : 1 ≤ B := by
      have hp : 1 ≤ (64 : ℝ)^sub.depth := one_le_pow₀ (by norm_num)
      dsimp [B]
      linarith
    have hb : 0 < B := by linarith
    have hrec : (1/B:ℝ) / (64 + (1/B)* (1+31)) = 1/(64*B+32) := by
      have hs : 0 < 64+(1/B)*(1+31) := by positivity
      have ht : 0 < 64*B+32 := by positivity
      field_simp [hb.ne', hs.ne', ht.ne'] <;> ring
    have hbig : 64*B+32 ≤ 2*(64 : ℝ)^(sub.depth+1)-1 := by
      rw [pow_succ]
      dsimp [B]
      nlinarith
    have hden : 0 < 64*B+32 := by positivity
    change 1 = 1 ∧ ∃ (τ ξ bc : ℝ),
      0 < 1 / (2*(64 : ℝ)^(sub.depth+1)-1) ∧ 0 < bc ∧ bc ≤ 1 ∧
      1 / (2*(64 : ℝ)^(sub.depth+1)-1) ≤ bc / (τ + bc*(1+ξ)) ∧
      LocalResidualWitness A M P 1 τ ξ ∧ sub.VBound bc
    refine ⟨rfl,64,31,1/B,one_div_pos.mpr (hden.trans_le hbig),one_div_pos.mpr hb,
      (div_le_one hb).mpr hB, ?_,hl,ih hs⟩
    rw [hrec]
    exact one_div_le_one_div_of_le hden hbig

theorem certified_root_envelope {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hA : IsSWCDDM A) (hr : H.RootBounds) (hw : H.WorkData) :
    H.cycleWork ≤ 57*n ∧ SpectralEquiv A H.Z (1 / (2 * (n : ℝ)^8)) 1 := by
  refine ⟨root_work_bound H hw, ?_⟩
  have ha := swcddm_posDef A hA
  have hh := v_cycle_certificate H _ ha (root_propagate H hr)
  have hp : 1 ≤ (64 : ℝ)^H.depth := one_le_pow₀ (by norm_num)
  have hd : 0 < 2 * (64 : ℝ)^H.depth - 1 := by linarith
  have hb := root_depth_bound H hr
  have hle : 2 * (64 : ℝ)^H.depth - 1 ≤ 2 * (n : ℝ)^8 := by linarith
  have hdiv := one_div_le_one_div_of_le hd hle
  intro x
  have hq : 0 ≤ energy A x := by
    simpa only [energy, star_trivial] using ha.posSemidef.dotProduct_mulVec_nonneg x
  exact ⟨(mul_le_mul_of_nonneg_right hdiv hq).trans (hh x).1,(hh x).2⟩

theorem root_mulVec {n k : ℕ} (r : Fin n → Option (Fin k)) (x : Vec k) (i : Fin n) :
    (rootP r).mulVec x i = (r i).elim 0 x := by
  classical
  cases he : r i with
  | none => simp [Matrix.mulVec, dotProduct, rootP, he]
  | some a =>
    simp [Matrix.mulVec, dotProduct, rootP, he]

theorem root_galerkin_entry {n k : ℕ} (A : Sq n) (r : Fin n → Option (Fin k))
    (a b : Fin k) :
    galerkin A (rootP r) a b =
      ∑ i, ∑ j, if r i = some a ∧ r j = some b then A i j else 0 := by
  classical
  simp only [galerkin, Matrix.mul_apply, Matrix.transpose_apply, rootP, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl fun j _ => ?_)
  by_cases hi : r i = some a <;> by_cases hj : r j = some b <;> simp [hi,hj]

theorem sddm_posDef_implies_chain {n : ℕ} (A : Sq n)
    (hA : A.PosDef) (ho : ∀ i j, i ≠ j → A i j ≤ 0) (hg : ∀ i, 0 ≤ ground A i) :
    IsSWCDDM A := by
  classical
  have hs : A.IsSymm := hA.isHermitian.isSymm
  refine ⟨hs,ho,hg,?_⟩
  intro i
  by_contra! h
  let reach : Fin n → Prop := Relation.ReflTransGen (edge A) i
  let x : Vec n := fun j => if reach j then 1 else 0
  have hx : x ≠ 0 := by
    intro he
    have hi : reach i := .refl
    have hx1 := congrFun he i
    norm_num [x,hi] at hx1
  have hsym (u v : Fin n) (hh : edge A u v) : edge A v u := by
    refine ⟨hh.1.symm, ?_⟩
    rw [hs.apply u v]
    exact hh.2
  have hedge (u v : Fin n) : (-A u v) * (x u - x v)^2 = 0 := by
    by_cases hUV : edge A u v
    · have hh : reach u ↔ reach v :=
        ⟨fun H => H.tail hUV, fun H => H.tail (hsym _ _ hUV)⟩
      simp [x,hh]
    · by_cases he : u = v
      · simp [he]
      · have ha : A u v = 0 := by
          by_contra! hz
          exact hUV ⟨he,hz⟩
        simp [ha]
  have hground (j : Fin n) : ground A j * (x j)^2 = 0 := by
    by_cases hr : reach j
    · have hzero : ground A j = 0 := le_antisymm (h j hr) (hg j)
      simp [hzero]
    · simp [x,hr]
  have hzero : energy A x = 0 := by
    simp only [swcddm_energy A hs, hedge, hground, Finset.sum_const_zero, zero_div, zero_add]
  have hpos : 0 < energy A x := by
    simpa only [energy, star_trivial] using hA.dotProduct_mulVec_pos hx
  exact hpos.ne' hzero

theorem root_preserves_swcddm {n k : ℕ} (A : Sq n) (r : Fin n → Option (Fin k))
    (hA : IsSWCDDM A) (hr : ∀ a : Fin k, ∃ i, r i = some a) :
    IsSWCDDM (galerkin A (rootP r)) := by
  have hP : Function.Injective (rootP r).mulVec := by
    intro x y hxy
    funext a
    obtain ⟨i,hi⟩ := hr a
    have hxi := congrFun hxy i
    simpa only [root_mulVec, hi, Option.elim_some] using hxi
  have hp := galerkin_posDef A (rootP r) (swcddm_posDef A hA) hP
  refine sddm_posDef_implies_chain _ hp ?_ ?_
  · intro a b hab
    rw [root_galerkin_entry]
    apply Finset.sum_nonpos
    intro i _
    apply Finset.sum_nonpos
    intro j _
    by_cases hij : r i = some a ∧ r j = some b
    · rw [if_pos hij]
      apply hA.2.1
      intro he
      subst j
      exact hab (Option.some.inj (hij.1.symm.trans hij.2))
    · simp [hij]
  · intro a
    let P := rootP r
    let v := P.mulVec (1 : Vec k)
    have hgi (i : Fin n) (hi : r i = some a) : 0 ≤ A.mulVec v i := by
      apply (hA.2.2.1 i).trans
      unfold ground Matrix.mulVec dotProduct
      apply Finset.sum_le_sum
      intro j _
      cases hj : r j with
      | some b => simp [v, P, root_mulVec, hj]
      | none =>
        have hne : i ≠ j := by
          intro he
          subst j
          simp [hi] at hj
        simpa [v, P, root_mulVec, hj] using hA.2.1 i j hne
    calc
      0 ≤ (Pᵀ.mulVec (A.mulVec v)) a := by
        simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, P, rootP]
        apply Finset.sum_nonneg
        intro i _
        by_cases hi : r i = some a
        · simp only [if_pos hi, one_mul]
          exact hgi i hi
        · simp [hi]
      _ = ground (galerkin A P) a := by
        change (Pᵀ.mulVec (A.mulVec (P.mulVec (1 : Vec k)))) a = _
        rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
        simp only [ground, galerkin, Matrix.mulVec, dotProduct, Pi.one_apply, mul_one]

theorem root_product {n k l : ℕ} (r : Fin n → Option (Fin k)) (s : Fin k → Option (Fin l)) :
    rootP r * rootP s = rootP (fun i => (r i).bind s) := by
  classical
  ext i j
  have he := root_mulVec r (fun a => rootP s a j) i
  rw [Matrix.mul_apply]
  change (rootP r).mulVec (fun a => rootP s a j) i = _
  rw [he]
  cases h : r i <;> simp [rootP,h]

private lemma root_edge_lift {n k : ℕ} (A : Sq n) (r : Fin n → Option (Fin k))
    {p q : Fin k} (h : edge (galerkin A (rootP r)) p q) :
    ∃ i j, r i = some p ∧ r j = some q ∧ edge A i j := by
  classical
  by_contra! hh
  apply h.2
  rw [root_galerkin_entry]
  apply Finset.sum_eq_zero
  intro i _
  apply Finset.sum_eq_zero
  intro j _
  by_cases hk : r i = some p ∧ r j = some q
  · have hij : i ≠ j := by
      intro he
      subst j
      exact h.1 (Option.some.inj (hk.1.symm.trans hk.2))
    have hz : A i j = 0 := by
      by_contra! hne
      exact hh i j hk.1 hk.2 ⟨hij,hne⟩
    simp [hz]
  · simp [hk]

theorem root_minor_closed {n k : ℕ} (A : Sq n) (r : Fin n → Option (Fin k))
    (hA : SparseRootMinors A) (hr : connectedFibers A r) :
    SparseRootMinors (galerkin A (rootP r)) := by
  intro l s hs
  let t : Fin n → Option (Fin l) := fun i => (r i).bind s
  have ht : connectedFibers A t := by
    intro i j a hi hj
    have hi' := Option.bind_eq_some_iff.mp hi
    have hj' := Option.bind_eq_some_iff.mp hj
    obtain ⟨p, hip, hpa⟩ := hi'
    obtain ⟨q, hjq, hqa⟩ := hj'
    let R : Fin n → Fin n → Prop :=
      fun u v => edge A u v ∧ t u = some a ∧ t v = some a
    have liftFiber {b : Fin k} (hb : s b = some a) {x y : Fin n}
        (hx : r x = some b) (hy : r y = some b) : Relation.ReflTransGen R x y := by
      refine Relation.ReflTransGen.mono (p := R) (fun u v hv => ?_) x y (hr x y b hx hy)
      exact ⟨hv.1,by simp [t,hv.2.1,hb],by simp [t,hv.2.2,hb]⟩
    have liftPath {p q : Fin k}
        (pp : Relation.ReflTransGen
          (fun u v => edge (galerkin A (rootP r)) u v ∧ s u = some a ∧ s v = some a) p q) :
        ∀ {x y : Fin n}, r x = some p → r y = some q → s q = some a →
          Relation.ReflTransGen R x y := by
      induction pp with
      | refl =>
        intro x y hx hy ha
        exact liftFiber ha hx hy
      | tail _ he ih =>
        intro x y hx hy _
        obtain ⟨u,v,hu,hv,huv⟩ := root_edge_lift A r he.1
        have hxu := ih hx hu he.2.1
        have huv' : R u v :=
          ⟨huv,by simp [t,hu,he.2.1],by simp [t,hv,he.2.2]⟩
        exact (hxu.tail huv').trans (liftFiber he.2.2 hv hy)
    exact liftPath (hs p q a hpa hqa) hip hjq hqa
  have hprod : rootP r * rootP s = rootP t := root_product r s
  have hAc : galerkin (galerkin A (rootP r)) (rootP s) = galerkin A (rootP t) := by
    rw [← hprod]
    simp only [galerkin, Matrix.transpose_mul, Matrix.mul_assoc]
  rw [hAc]
  exact hA l t ht

theorem root_diagonal_error_bound {n k : ℕ} (A : Sq n)
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n)
    (hA : IsSWCDDM A) (hr : HeavyRootChoice A r readC) (x : Vec n) :
    diagEnergy A (x - (rootP r).mulVec (x ∘ readC)) ≤ 32 * energy A x := by
  classical
  let cost : Fin n → Fin n → ℝ := fun i j => (-A i j) * (x i - x j)^2
  let active : Fin n → Fin n → Prop := fun i j =>
    isFine readC i ∧ ∃ a, r i = some a ∧ j = readC a
  let taken : Fin n → Fin n → ℝ := fun i j => if active i j then cost i j else 0
  have hpos (i j : Fin n) : 0 ≤ cost i j := by
    by_cases h : i = j
    · simp [cost,h]
    · exact mul_nonneg (neg_nonneg.mpr (hA.2.1 i j h)) (sq_nonneg _)
  have hsym (i j : Fin n) : cost i j = cost j i := by
    dsimp [cost]
    rw [hA.1.apply i j]
    ring
  have hsum : (∑ i, ∑ j, taken i j) ≤ (∑ i, ∑ j, cost i j)/2 := by
    have h0 : ∀ i j, taken i j + taken j i ≤ cost i j := by
      intro i j
      by_cases hij : active i j <;> by_cases hji : active j i
      · obtain ⟨a,_,ha⟩ := hij.2
        exact False.elim (hji.1 ⟨a,ha.symm⟩)
      · simp [taken,hij,hji]
      · simp [taken,hij,hji,hsym j i]
      · simpa [taken,hij,hji] using hpos i j
    have hb := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) =>
      Finset.sum_le_sum (fun j (_ : j ∈ Finset.univ) => h0 i j))
    simp only [Finset.sum_add_distrib] at hb
    have hf : (∑ i, ∑ j, taken j i) = ∑ i, ∑ j, taken i j := Finset.sum_comm
    rw [hf] at hb
    linarith
  let p := (rootP r).mulVec (x ∘ readC)
  have hp (i : Fin n) : A i i * (x i - p i)^2 ≤
      32 * ((∑ j, taken i j) + ground A i * (x i)^2) := by
    have ht (j : Fin n) : 0 ≤ taken i j := by
      dsimp [taken]
      split
      · exact hpos i j
      · rfl
    have hg : 0 ≤ ground A i * (x i)^2 := mul_nonneg (hA.2.2.1 i) (sq_nonneg _)
    by_cases hi : isFine readC i
    · have hw := hr.weight i hi
      cases h : r i with
      | none =>
        have hpl : p i = 0 := by simp [p,root_mulVec,h]
        rw [hpl, sub_zero]
        rw [h] at hw
        have hb := mul_le_mul_of_nonneg_right hw (sq_nonneg (x i))
        have hs : 0 ≤ ∑ j, taken i j := Finset.sum_nonneg fun j _ => ht j
        nlinarith only [hb,hs]
      | some a =>
        have hpl : p i = x (readC a) := by simp [p,root_mulVec,h]
        rw [hpl]
        rw [h] at hw
        have hb : A i i * (x i - x (readC a))^2 ≤ 32 * cost i (readC a) := by
          have hm := mul_le_mul_of_nonneg_right hw (sq_nonneg (x i - x (readC a)))
          dsimp [cost]
          nlinarith only [hm]
        have hac : active i (readC a) := ⟨hi,a,h,rfl⟩
        have hs : cost i (readC a) ≤ ∑ j, taken i j := by
          simpa only [taken,ite_eq_left hac] using
            (Finset.single_le_sum (fun j _ => ht j) (Finset.mem_univ (readC a)))
        linarith
    · have hco : i ∈ Set.range readC := not_not.mp hi
      obtain ⟨a,ha⟩ := hco
      subst i
      rw [show p (readC a) = x (readC a) by simp [p,root_mulVec,hr.anchor a]]
      have hnon : 0 ≤ (∑ j, taken (readC a) j) + ground A (readC a) * (x (readC a))^2 :=
        add_nonneg (Finset.sum_nonneg fun j _ => ht j) hg
      simpa using mul_nonneg (show (0 : ℝ) ≤ 32 by norm_num) hnon
  have hf := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hp i)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hf
  rw [swcddm_energy A hA.1]
  change (∑ i, A i i * (x i - p i)^2) ≤
    32 * ((∑ i, ∑ j, cost i j)/2 + ∑ i, ground A i * (x i)^2)
  simpa only [Finset.mul_sum, Finset.sum_add_distrib] using
    hf.trans (mul_le_mul_of_nonneg_left (add_le_add_left hsum _) (by norm_num))

private lemma weight_nonneg {n : ℕ} {A : Sq n} (hA : IsSWCDDM A) (i j : Fin n) :
    0 ≤ edgeWeight A i j := by
  by_cases hij : i = j
  · simp [edgeWeight,hij]
  · simp only [edgeWeight,ite_eq_right hij,neg_nonneg]
    exact hA.2.1 i j hij

private lemma weight_row {n : ℕ} (A : Sq n) (i : Fin n) :
    (∑ j, edgeWeight A i j) + ground A i = A i i := by
  unfold ground
  rw [← Finset.sum_add_distrib]
  have ht : (∑ j, (edgeWeight A i j + A i j)) =
      ∑ j, if i=j then A i i else 0 := by
    apply Finset.sum_congr rfl
    intro j _
    by_cases hij : i = j
    · simp [hij,edgeWeight]
    · simp [edgeWeight,hij]
  rw [ht]
  simp [eq_comm]

private lemma int_weight_nonneg {n k : ℕ} {A : Sq n} (hA : IsSWCDDM A)
    (readC : Fin k ↪ Fin n) (i j : Fin n) : 0 ≤ internalWeight A readC i j := by
  unfold internalWeight
  split
  · exact weight_nonneg hA i j
  · rfl

private lemma internal_symm {n k : ℕ} {A : Sq n} (hA : IsSWCDDM A)
    (readC : Fin k ↪ Fin n) (i j : Fin n) :
    internalWeight A readC i j = internalWeight A readC j i := by
  by_cases hij : i=j
  · subst j; rfl
  · by_cases hi : isFine readC i <;> by_cases hj : isFine readC j <;>
      simp [internalWeight, edgeWeight, hA.1.apply i j, hi, hj, hij, Ne.symm hij]

private lemma internal_row_bound {n k : ℕ} {A : Sq n} (hA : IsSWCDDM A)
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n)
    (hr : HeavyRootChoice A r readC) (i : Fin n) :
    (∑ j, internalWeight A readC i j) ≤ (31/32 : ℝ)*A i i := by
  have hd : 0 ≤ A i i := (swcddm_posDef A hA).diag_pos.le
  have hi : ∀ j, internalWeight A readC i j ≤ edgeWeight A i j := by
    intro j
    unfold internalWeight
    split
    · rfl
    · exact weight_nonneg hA i j
  have he := weight_row A i
  by_cases hF : isFine readC i
  · have hw := hr.weight i hF
    cases h : r i with
    | none =>
      rw [h] at hw
      change A i i ≤ 32 * ground A i at hw
      have hh : (∑ j, internalWeight A readC i j) ≤ ∑ j, edgeWeight A i j :=
        Finset.sum_le_sum fun j _ => hi j
      linarith
    | some a =>
      rw [h] at hw
      change A i i ≤ 32 * (-A i (readC a)) at hw
      have haa : ¬ isFine readC (readC a) := fun hh => hh ⟨a,rfl⟩
      have hne : i ≠ readC a := fun hh => hF ⟨a,hh.symm⟩
      have hh : (∑ j, internalWeight A readC i j) + edgeWeight A i (readC a) ≤
          ∑ j, edgeWeight A i j := by
        have hz : ∑ j, (if j=readC a then edgeWeight A i (readC a) else 0) =
            edgeWeight A i (readC a) := by simp
        rw [← hz, ← Finset.sum_add_distrib]
        apply Finset.sum_le_sum
        intro j _
        by_cases hj : j=readC a
        · subst j
          simp [internalWeight,haa]
        · simpa only [ite_eq_right hj,add_zero] using hi j
      have hgg := hA.2.2.1 i
      rw [show edgeWeight A i (readC a) = -A i (readC a) by simp [edgeWeight,hne]] at hh
      linarith
  · simp only [internalWeight,hF,false_and,ite_false,Finset.sum_const_zero]
    positivity

theorem root_fine_energy_bound {n k : ℕ} (A : Sq n)
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n)
    (hA : IsSWCDDM A) (hr : HeavyRootChoice A r readC) (z : Vec n)
    (hz : ∀ a, z (readC a) = 0) :
    energy A z ≤ (63/32 : ℝ) * diagEnergy A z := by
  classical
  let w := internalWeight A readC
  have hsplit : energy A z =
      diagEnergy A z + ∑ i, ∑ j, -w i j * z i * z j := by
    unfold energy Matrix.mulVec dotProduct diagEnergy
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    have hd : A i i * z i^2 = ∑ j, if i=j then A i i * z i^2 else 0 := by
      simp [eq_comm]
    rw [hd, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    by_cases hij : i=j
    · subst j
      simp [w,internalWeight,edgeWeight,pow_two,mul_comm]
      ring
    · by_cases hi : isFine readC i <;> by_cases hj : isFine readC j
      · simp only [w,internalWeight,hi,hj,and_self,ite_true,edgeWeight,ite_eq_right hij,
          neg_neg,zero_add]
        ring
      · obtain ⟨a,ha⟩ := not_not.mp hj
        have h0 : z j=0 := ha ▸ hz a
        simp [h0,hij]
      · obtain ⟨a,ha⟩ := not_not.mp hi
        have h0 : z i=0 := ha ▸ hz a
        simp [h0,hij]
      · obtain ⟨a,ha⟩ := not_not.mp hi
        have h0 : z i=0 := ha ▸ hz a
        simp [h0,hij]
  have hq : (∑ i, ∑ j, -w i j*z i*z j) ≤ ∑ i, ∑ j, w i j*((z i)^2+(z j)^2)/2 := by
    apply Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    have h := mul_nonneg (int_weight_nonneg hA readC i j) (sq_nonneg (z i + z j))
    nlinarith only [show 0 ≤ w i j * (z i + z j)^2 from h]
  have hflip : (∑ i, ∑ j, w i j * (z j)^2) = ∑ i, ∑ j, w i j*(z i)^2 := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl fun j _ => by
      change internalWeight A readC j i * (z i)^2 = internalWeight A readC i j * (z i)^2
      rw [internal_symm hA readC j i])
  have hup : (∑ i, ∑ j, w i j*((z i)^2+(z j)^2)/2) ≤ (31/32 : ℝ)*diagEnergy A z := by
    simp only [mul_add,add_div,Finset.sum_add_distrib,← Finset.sum_div, hflip]
    have hf : (∑ i, ∑ j, w i j*(z i)^2) ≤ (31/32 : ℝ)*diagEnergy A z := by
      simp only [← Finset.sum_mul, diagEnergy, Finset.mul_sum]
      apply Finset.sum_le_sum
      intro i _
      exact (mul_le_mul_of_nonneg_right (internal_row_bound hA r readC hr i) (sq_nonneg _)).trans_eq
        (mul_assoc _ _ _)
    linarith only [hf]
  rw [hsplit]
  linarith only [hq.trans hup]

private lemma energy_add_ortho {n : ℕ} {A : Sq n} (hA : A.IsSymm)
    (x y : Vec n) (h : A.mulVec x ⬝ᵥ y = 0) :
    energy A (x+y) = energy A x + energy A y := by
  have h' : x ⬝ᵥ A.mulVec y = 0 := by rw [← move_mulVec hA, h]
  have h'' : y ⬝ᵥ A.mulVec x = 0 := by rw [dotProduct_comm, h]
  simp only [energy, Matrix.mulVec_add, add_dotProduct, dotProduct_add, h', h'', zero_add, add_zero]

private lemma energy_nonneg_of_pos {n : ℕ} {A : Sq n} (hA : A.PosDef) (x : Vec n) :
    0 ≤ energy A x := by
  simpa only [energy, star_trivial] using hA.posSemidef.dotProduct_mulVec_nonneg x

private lemma energy_pos_of_pos {n : ℕ} {A : Sq n} (hA : A.PosDef) {x : Vec n} (hx : x ≠ 0) :
    0 < energy A x := by
  simpa only [energy, star_trivial] using hA.dotProduct_mulVec_pos hx

private lemma onFine_orthogonal {n k : ℕ} (A : Sq n) (readC : Fin k ↪ Fin n)
    {x z : Vec n} (hx : ∀ i, isFine readC i → A.mulVec x i = 0)
    (hz : ∀ a, z (readC a) = 0) :
    A.mulVec x ⬝ᵥ z = 0 := by
  classical
  unfold dotProduct
  apply Finset.sum_eq_zero
  intro i _
  by_cases hi : isFine readC i
  · simp [hx i hi]
  · obtain ⟨j,hj⟩ := not_not.mp hi
    subst i
    simp [hz j]

private lemma harmonic_extension_exists {n k : ℕ} (A : Sq n) (readC : Fin k ↪ Fin n)
    (hA : A.PosDef) (x : Vec n) :
    ∃ h : Vec n, (∀ a, h (readC a) = x (readC a)) ∧
      (∀ i, isFine readC i → A.mulVec h i = 0) ∧ energy A h ≤ energy A x := by
  classical
  let d : Vec n := fun i => if isFine readC i then 1 else 0
  let Q : Sq n := Matrix.diagonal d
  let T : Sq n := 1-Q
  have hQs : Qᵀ=Q := Matrix.diagonal_transpose d
  have hQi : Q*Q=Q := by
    unfold Q
    rw [Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    simp only [d]
    split <;> simp
  have hTs : Tᵀ=T := by simp [T,Matrix.transpose_sub,hQs]
  have hQT : Q*T=0 := by simp [T,Matrix.mul_sub,hQi]
  have hTQ : T*Q=0 := by simp [T,Matrix.sub_mul,hQi]
  have hW : Q+T=1 := by dsimp [T]; abel
  let V := galerkin A Q + galerkin (1 : Sq n) T
  have hVsym : V.IsSymm := by
    have hAs : Aᵀ = A := hA.isHermitian.isSymm
    change Vᵀ = V
    simp only [V,galerkin,Matrix.transpose_add,Matrix.transpose_mul,Matrix.transpose_transpose,
      hAs,Matrix.transpose_one,Matrix.mul_assoc]
  have hVe (v : Vec n) : energy V v = energy A (Q.mulVec v) + energy (1 : Sq n) (T.mulVec v) := by
    simp only [V, energy, Matrix.add_mulVec, dotProduct_add]
    exact congrArg₂ (·+·) (galerkin_energy A Q v) (galerkin_energy (1 : Sq n) T v)
  have hV : V.PosDef := by
    refine Matrix.PosDef.of_dotProduct_mulVec_pos (Matrix.isHermitian_iff_isSymm.mpr hVsym) ?_
    intro v hv
    simp only [star_trivial]
    change 0 < energy V v
    rw [hVe]
    by_cases hq : Q.mulVec v=0
    · have ht : T.mulVec v≠0 := by
        intro he
        apply hv
        simpa only [Matrix.add_mulVec, Matrix.one_mulVec, hq, he, zero_add] using
          congrArg (fun W : Sq n => W.mulVec v) hW.symm
      exact add_pos_of_nonneg_of_pos (energy_nonneg_of_pos hA _) (energy_pos_of_pos Matrix.PosDef.one ht)
    · exact add_pos_of_pos_of_nonneg (energy_pos_of_pos hA hq)
        (energy_nonneg_of_pos Matrix.PosDef.one _)
  let v := V⁻¹.mulVec (Q.mulVec (A.mulVec x))
  let h := x-Q.mulVec v
  have hv : V.mulVec v=Q.mulVec (A.mulVec x) := by
    rw [show v = V⁻¹.mulVec (Q.mulVec (A.mulVec x)) by rfl, Matrix.mulVec_mulVec,
      V.mul_nonsing_inv ((Matrix.isUnit_iff_isUnit_det V).mp hV.isUnit), Matrix.one_mulVec]
  have hQV : Q*V = Q*A*Q := by
    simp only [V,galerkin,Matrix.mul_add,hQs,hTs,Matrix.mul_one, ← Matrix.mul_assoc,hQi,hQT,
      Matrix.zero_mul,add_zero]
  have hvq := congrArg Q.mulVec hv
  simp only [Matrix.mulVec_mulVec,hQV,← Matrix.mul_assoc,hQi] at hvq
  have hQAh : Q.mulVec (A.mulVec h)=0 := by
    simp only [h,Matrix.mulVec_sub,Matrix.mulVec_mulVec,← Matrix.mul_assoc,hvq,sub_self]
  have hC (a : Fin k) : Q.mulVec v (readC a)=0 := by
    have ha : ¬ isFine readC (readC a) := fun hh => hh ⟨a,rfl⟩
    simp [Q,d,Matrix.mulVec_diagonal,ha]
  have hco (a : Fin k) : h (readC a)=x (readC a) := by simp [h,hC]
  have hf (i : Fin n) (hi : isFine readC i) : A.mulVec h i=0 := by
    have hh := congrFun hQAh i
    simpa [Q,d,Matrix.mulVec_diagonal,hi] using hh
  refine ⟨h,hco,hf,?_⟩
  have he : x=h+Q.mulVec v := by dsimp [h]; abel
  calc
    energy A h ≤ energy A h + energy A (Q.mulVec v) := by
      linarith only [energy_nonneg_of_pos hA (Q.mulVec v)]
    _ = energy A x := by
      rw [energy_add_ortho hA.isHermitian.isSymm h (Q.mulVec v) (onFine_orthogonal A readC hf hC) |>.symm]
      rw [← he]

theorem root_coarse_energy_bound {n k : ℕ} (A : Sq n)
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n)
    (hA : IsSWCDDM A) (hr : HeavyRootChoice A r readC) (x : Vec n) :
    energy (galerkin A (rootP r)) (x ∘ readC) ≤ 64 * energy A x := by
  obtain ⟨h,hc,hf,hg⟩ := harmonic_extension_exists A readC (swcddm_posDef A hA) x
  have he : x ∘ readC = h ∘ readC := funext (fun a => (hc a).symm)
  let p := (rootP r).mulVec (h ∘ readC)
  let e := p-h
  have hC (a : Fin k) : e (readC a) = 0 := by
    simp [e,p,root_mulVec,hr.anchor a]
  have hd : diagEnergy A e ≤ 32 * energy A h := by
    have hne : e=-(h-p) := by dsimp [e]; abel
    rw [hne]
    simpa only [diagEnergy, Pi.neg_apply, neg_sq] using root_diagonal_error_bound A r readC hA hr h
  have hFE := root_fine_energy_bound A r readC hA hr e hC
  have hp : p=h+e := by dsimp [e]; abel
  have hEq : energy A p = energy A h+energy A e := by
    rw [hp,energy_add_ortho hA.1 h e (onFine_orthogonal A readC hf hC)]
  rw [he, galerkin_energy]
  change energy A p ≤ 64*energy A x
  linarith only [hEq,hFE,hd,hg]

private lemma ssor_one_diag {n : ℕ} (A : Sq n) (p : Equiv.Perm (Fin n))
    (ha : A.IsSymm) :
    ssor A p 1 + (ssor A p 1)ᵀ - A = diagonal (fun i => A i i) := by
  ext i j
  by_cases h : i=j
  · subst j
    simp [ssor, two_mul]
  · have hp : p i ≠ p j := fun hh => h (p.injective hh)
    have hji := Ne.symm h
    rcases lt_or_gt_of_ne hp with ht | ht
    · simp [ssor,h,hji,ht,not_lt_of_ge ht.le,ha.apply i j]
    · simp [ssor,h,hji,ht,not_lt_of_ge ht.le]

private lemma triangular_correction {n : ℕ} (A : Sq n) (p : Equiv.Perm (Fin n))
    (ha : A.PosDef) (x : Vec n) :
    let M := ssor A p 1
    let δ := M⁻¹.mulVec (A.mulVec x)
    let u := (pre A M 1).mulVec x
    energy A x - energy A u = diagEnergy A δ ∧ A.mulVec u = (M-A).mulVec δ := by
  let M := ssor A p 1
  let D := diagonal (fun i => A i i)
  have hD : M + Mᵀ - A = D := ssor_one_diag A p ha.isHermitian.isSymm
  have hM : (M + Mᵀ).PosDef := by
    have he : M + Mᵀ = A+D := by rw [← hD]; abel
    rw [he]
    exact ha.add (Matrix.PosDef.diagonal fun i => ha.diag_pos)
  have hker (v : Vec n) (hv : M.mulVec v = 0) : v=0 := by
    by_contra! hne
    have hp := energy_pos_of_pos hM hne
    have hzero : energy (M+Mᵀ) v = 0 := by
      simp only [energy,Matrix.add_mulVec,dotProduct_add,Matrix.dotProduct_transpose_mulVec,hv,
        dotProduct_zero,zero_add]
    exact hp.ne' hzero
  have hinj : Function.Injective M.mulVec := by
    intro v z he
    apply sub_eq_zero.mp
    apply hker
    simp only [Matrix.mulVec_sub,he,sub_self]
  have hdet := (Matrix.isUnit_iff_isUnit_det M).mp (Matrix.mulVec_injective_iff_isUnit.mp hinj)
  let δ := M⁻¹.mulVec (A.mulVec x)
  let u := (pre A M 1).mulVec x
  have hr : M.mulVec δ = A.mulVec x := by
    simp only [δ,Matrix.mulVec_mulVec,← Matrix.mul_assoc,M.mul_nonsing_inv hdet,Matrix.one_mul]
  have hu : u=x-δ := by
    simp only [u,pre,pow_one,Matrix.sub_mulVec,Matrix.one_mulVec, ← Matrix.mulVec_mulVec,δ]
  change energy A x - energy A u = diagEnergy A δ ∧ A.mulVec u = (M-A).mulVec δ
  constructor
  · have hd : diagEnergy A δ = energy D δ := by
      simp only [diagEnergy,energy,D,dotProduct,Matrix.mulVec_diagonal,Pi.mul_apply]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hu,hd,← hD]
    simp only [energy, Matrix.mulVec_sub, Matrix.sub_mulVec, Matrix.add_mulVec,
      dotProduct_sub,sub_dotProduct,dotProduct_add,
      Matrix.dotProduct_transpose_mulVec,hr]
    rw [← move_mulVec ha.isHermitian.isSymm x δ, dotProduct_comm (A.mulVec x) δ]
    ring
  · rw [hu,Matrix.mulVec_sub,Matrix.sub_mulVec,hr]

private lemma diag_energy_nonneg {n : ℕ} {A : Sq n} (ha : A.PosDef) (x : Vec n) :
    0 ≤ diagEnergy A x :=
  Finset.sum_nonneg fun i _ => mul_nonneg ha.diag_pos.le (sq_nonneg _)

private lemma oriented_flow_squared {n k : ℕ} {A : Sq n}
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n) (p : Equiv.Perm (Fin n))
    (hA : IsSWCDDM A) (hr : HeavyRootChoice A r readC) (e δ : Vec n) :
    (∑ i, ∑ j, (if p i < p j then internalWeight A readC i j else 0) * e i * δ j)^2 ≤
      (31/32 : ℝ)^2 * diagEnergy A e * diagEnergy A δ := by
  let W : Fin n → Fin n → ℝ := fun i j => if p i<p j then internalWeight A readC i j else 0
  have hW (i j : Fin n) : 0 ≤ W i j := by
    dsimp [W]
    split
    · exact int_weight_nonneg hA readC i j
    · rfl
  have hlt (i j : Fin n) : W i j ≤ internalWeight A readC i j := by
    dsimp [W]
    split
    · rfl
    · exact int_weight_nonneg hA readC i j
  have hrow (i : Fin n) : (∑ j, W i j) ≤ (31/32 : ℝ)*A i i :=
    (Finset.sum_le_sum fun j _ => hlt i j).trans (internal_row_bound hA r readC hr i)
  have hcol (j : Fin n) : (∑ i, W i j) ≤ (31/32 : ℝ)*A j j :=
    (Finset.sum_le_sum fun i _ => (hlt i j).trans_eq (internal_symm hA readC i j)).trans
      (internal_row_bound hA r readC hr j)
  have hrb (z : Vec n) : (∑ i, ∑ j, W i j * (z i)^2) ≤
      (31/32 : ℝ) * diagEnergy A z := by
    simp only [← Finset.sum_mul,diagEnergy,Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    exact (mul_le_mul_of_nonneg_right (hrow i) (sq_nonneg _)).trans_eq (mul_assoc _ _ _)
  have hcb (z : Vec n) : (∑ i, ∑ j, W i j * (z j)^2) ≤
      (31/32 : ℝ) * diagEnergy A z := by
    rw [Finset.sum_comm]
    simp only [← Finset.sum_mul,diagEnergy,Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    exact (mul_le_mul_of_nonneg_right (hcol j) (sq_nonneg _)).trans_eq (mul_assoc _ _ _)
  have hC := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul
    (Finset.univ : Finset (Fin n × Fin n))
    (r := fun ij => W ij.1 ij.2 * e ij.1 * δ ij.2)
    (f := fun ij => W ij.1 ij.2 * (e ij.1)^2)
    (g := fun ij => W ij.1 ij.2 * (δ ij.2)^2)
    (fun ij _ => mul_nonneg (hW _ _) (sq_nonneg _))
    (fun ij _ => mul_nonneg (hW _ _) (sq_nonneg _))
    (fun ij _ => by ring_nf; rfl)
  simp only [Fintype.sum_prod_type] at hC
  change (∑ i, ∑ j, W i j * e i * δ j)^2 ≤ _
  refine hC.trans ?_
  have h := mul_le_mul (hrb e) (hcb δ)
    (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_nonneg (hW i j) (sq_nonneg _))
    (mul_nonneg (by norm_num) (diag_energy_nonneg (swcddm_posDef A hA) e))
  refine h.trans_eq ?_
  ring

theorem root_local_certificate {n k : ℕ} (A : Sq n)
    (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n) (p : Equiv.Perm (Fin n))
    (hA : IsSWCDDM A) (hr : HeavyRootChoice A r readC)
    (hp : ∀ a i, isFine readC i → p (readC a) < p i) :
    LocalResidualWitness A (ssor A p 1) (rootP r) 1 64 31 := by
  classical
  have hApos := swcddm_posDef A hA
  have inj : Function.Injective (rootP r).mulVec := by
    intro x y hy
    funext a
    simpa only [root_mulVec,hr.anchor a,Option.elim_some] using congrFun hy (readC a)
  refine ⟨inj,by norm_num,by norm_num,readC,?_⟩
  intro x
  let M := ssor A p 1
  let δ := M⁻¹.mulVec (A.mulVec x)
  let u := (pre A M 1).mulVec x
  let e := u - (rootP r).mulVec (u ∘ readC)
  have hC (a : Fin k) : e (readC a)=0 := by simp [e,root_mulVec,hr.anchor]
  obtain ⟨hL,hR⟩ := triangular_correction A p hApos x
  change energy A x - energy A u = diagEnergy A δ at hL
  change A.mulVec u = (M-A).mulVec δ at hR
  change energy A u ≤ energy A x ∧
      energy (galerkin A (rootP r)) (u ∘ readC) ≤ 64*energy A u ∧
      (A.mulVec u ⬝ᵥ e)^2 ≤ 31*(energy A x-energy A u)*energy A u
  refine ⟨sub_nonneg.mp (hL ▸ diag_energy_nonneg hApos δ),
    root_coarse_energy_bound A r readC hA hr u,?_⟩
  let W : Fin n → Fin n → ℝ := fun i j => if p i<p j then internalWeight A readC i j else 0
  have hW (i j : Fin n) (hi : isFine readC i) : (M-A) i j = W i j := by
    simp only [Matrix.sub_apply, M, ssor, W]
    by_cases hij : i=j
    · subst j
      simp
    · by_cases hF : isFine readC j
      · have hn : p i ≠ p j := fun h => hij (p.injective h)
        rcases lt_or_gt_of_ne hn with ht | ht
        · simp [hij,hi,hF,ht,not_lt_of_ge ht.le,internalWeight,edgeWeight]
        · simp [hij,hi,hF,ht,not_lt_of_ge ht.le,internalWeight,edgeWeight]
      · obtain ⟨a,ha⟩ := not_not.mp hF
        have ht : p j < p i := ha ▸ hp a i hi
        simp [hij,ht,not_lt_of_ge ht.le]
  have hf : A.mulVec u ⬝ᵥ e = ∑ i, ∑ j, W i j * e i * δ j := by
    rw [hR]
    simp only [Matrix.mulVec,dotProduct,Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    by_cases hi : isFine readC i
    · rw [hW i j hi]
      ring
    · obtain ⟨a,ha⟩ := not_not.mp hi
      have hz : e i=0 := ha ▸ hC a
      simp [hz]
  rw [hf,hL]
  have hd := diag_energy_nonneg hApos δ
  have he := root_diagonal_error_bound A r readC hA hr u
  have hE := energy_nonneg_of_pos hApos u
  calc
    _ ≤ (31/32 : ℝ)^2 * diagEnergy A e * diagEnergy A δ :=
      oriented_flow_squared r readC p hA hr e δ
    _ ≤ (31/32 : ℝ)^2 * (32 * energy A u) * diagEnergy A δ :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left he (sq_nonneg _)) hd
    _ ≤ _ := by
      have h := mul_nonneg hd hE
      nlinarith only [h]

private noncomputable def aboveRank {n : ℕ} {K : Type} [LinearOrder K]
    (key : Fin n → K) (i : Fin n) : ℕ := by
  classical
  exact (Finset.univ.filter fun j => key i < key j).card

private lemma aboveRank_lt {n : ℕ} {K : Type} [LinearOrder K]
    {key : Fin n → K} {i j : Fin n} (h : key i < key j) :
    aboveRank key j < aboveRank key i := by
  classical
  unfold aboveRank
  apply Finset.card_lt_card
  rw [Finset.ssubset_iff_subset_ne]
  constructor
  · intro x hx
    simp only [Finset.mem_filter,Finset.mem_univ,true_and] at hx ⊢
    exact h.trans hx
  · intro he
    have hj : j ∈ (Finset.univ.filter fun x => key i < key x) := by simp [h]
    rw [← he] at hj
    simpa using hj

private noncomputable def rootColor {n : ℕ} {K : Type} [LinearOrder K]
    (key : Fin n → K) (low : Fin n → Prop) (out : Fin n → Option (Fin n))
    (hup : ∀ i j, low i → low j → out i=some j → out j≠some i → key i < key j)
    (i : Fin n) : Bool := by
  classical
  exact match ho : out i with
    | none => false
    | some j =>
      if h : low i ∧ low j then
        if hm : out j = some i then decide (i < j)
        else !(rootColor key low out hup j)
      else false
termination_by aboveRank key i
decreasing_by
  exact aboveRank_lt (hup i j h.1 h.2 ho hm)

private lemma rootColor_ne {n : ℕ} {K : Type} [LinearOrder K]
    (key : Fin n → K) (low : Fin n → Prop) (out : Fin n → Option (Fin n))
    (hup : ∀ i j, low i → low j → out i=some j → out j≠some i → key i < key j)
    {i j : Fin n} (hi : low i) (hj : low j) (hij : i ≠ j) (he : out i = some j) :
    rootColor key low out hup i ≠ rootColor key low out hup j := by
  classical
  have hcol : rootColor key low out hup i =
      if out j = some i then decide (i < j) else !(rootColor key low out hup j) := by
    rw [rootColor]
    split
    · simp_all
    · rename_i a ha
      have hEq : a = j := by aesop
      subst a
      simp [hi,hj]
  by_cases hm : out j = some i
  · have hcol' : rootColor key low out hup j = decide (j < i) := by
      rw [rootColor]
      split
      · simp_all
      · rename_i a ha
        have hEq : a = i := by aesop
        subst a
        simp [he,hi,hj]
    rw [hcol,hcol',ite_eq_left hm]
    rcases lt_or_gt_of_ne hij with ha|ha <;> simp [ha,not_lt_of_ge ha.le]
  · rw [hcol,ite_eq_right hm]
    cases rootColor key low out hup j <;> decide

private noncomputable def rowDegree {n : ℕ} (A : Sq n) (i : Fin n) : ℕ := by
  classical
  exact (Finset.univ.filter fun j => edge A i j).card

private lemma degree_sum {n : ℕ} (A : Sq n) :
    offnnz A = ∑ i, rowDegree A i := by
  classical
  simp only [offnnz,rowDegree,Finset.card_filter,Fintype.sum_prod_type]

private lemma sparse_degree_sum {n : ℕ} {A : Sq n} (hm : SparseRootMinors A) :
    (∑ i, rowDegree A i) ≤ 6*n := by
  let r : Fin n → Option (Fin n) := some
  have hr : connectedFibers A r := by
    intro i j a hi hj
    have he : i=j := (Option.some.inj hi).trans (Option.some.inj hj).symm
    subst j
    exact Relation.ReflTransGen.refl
  have hI : rootP r = 1 := by
    ext i j
    simp [r,rootP,Matrix.one_apply]
  have hd := hm n r hr
  rwa [hI,galerkin,Matrix.transpose_one,Matrix.one_mul,Matrix.mul_one,degree_sum] at hd

private lemma count_nnz_root {n k : ℕ} (r : Fin n → Option (Fin k)) :
    nnz (rootP r) ≤ n := by
  classical
  unfold nnz
  simp only [Finset.card_filter,Fintype.sum_prod_type]
  have hrow (i : Fin n) : (∑ j, if rootP r i j ≠ 0 then 1 else 0) ≤ 1 := by
    cases h : r i with
    | none => simp [rootP,h]
    | some a =>
      have he : (∑ j : Fin k, if rootP r i j ≠ 0 then 1 else 0) =
          ∑ j : Fin k, if j=a then (1:ℕ) else 0 := by
        apply Finset.sum_congr rfl
        intro j _
        by_cases ha : j=a
        · simp [rootP,h,ha]
        · simp [rootP,h,ha,Ne.symm ha]
      rw [he]
      simp
  have h := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hrow i)
  simpa using h

private lemma count_nnz_sparse {n : ℕ} (A : Sq n) (hm : SparseRootMinors A) :
    nnz A ≤ 7*n := by
  classical
  have hcomp : (Finset.univ.filter fun ij : Fin n × Fin n => A ij.1 ij.2 ≠ 0) ⊆
      (Finset.univ.filter fun ij : Fin n × Fin n => edge A ij.1 ij.2) ∪
      (Finset.univ.image fun i : Fin n => (i,i)) := by
    intro ij hj
    rcases ij with ⟨i,j⟩
    simp only [Finset.mem_filter,Finset.mem_univ,true_and] at hj
    by_cases he : i=j
    · subst j
      exact Finset.mem_union_right _ (Finset.mem_image.mpr ⟨i,Finset.mem_univ _,rfl⟩)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,he,hj⟩)
  have hb := (Finset.card_le_card hcomp).trans (Finset.card_union_le _ _)
  have hdiag : (Finset.univ.image fun i : Fin n => (i,i)).card ≤ n := by
    simpa using Finset.card_image_le (s := (Finset.univ : Finset (Fin n))) (f := fun i => (i,i))
  have hsum := sparse_degree_sum hm
  rw [← degree_sum A] at hsum
  change nnz A ≤ 7*n
  change nnz A ≤ offnnz A + _ at hb
  omega

private lemma nnz_ge_n {n : ℕ} {A : Sq n} (ha : A.PosDef) : n ≤ nnz A := by
  classical
  have hp : (Finset.univ.image fun i : Fin n => (i,i)).card = n := by
    rw [Finset.card_image_of_injective]
    · simp
    · intro i j h
      exact congrArg Prod.fst h
  calc
    n = (Finset.univ.image fun i : Fin n => (i,i)).card := hp.symm
    _ ≤ nnz A := by
      apply Finset.card_le_card
      intro a hm
      obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hm
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,ha.diag_pos.ne'⟩

private def destinationWeight {n : ℕ} (A : Sq n) (i : Fin n) (j : Option (Fin n)) : ℝ :=
  j.elim (ground A i) (edgeWeight A i)

private def destinationIndex {n : ℕ} (j : Option (Fin n)) : ℕ :=
  j.elim n Fin.val

private lemma destinationIndex_inj {n : ℕ} :
    Function.Injective (@destinationIndex n) := by
  intro i j h
  cases i with
  | none =>
    cases j with
    | none => rfl
    | some j =>
      change n = j.val at h
      omega
  | some i =>
    cases j with
    | none =>
      change i.val = n at h
      omega
    | some j => exact congrArg some (Fin.ext h)

private def chosenScore {n : ℕ} (A : Sq n) (i : Fin n)
    (j : Option (Fin n)) : ℝ ×ₗ ℕ :=
  toLex (destinationWeight A i j, i.val + destinationIndex j)

private lemma chosenScore_inj {n : ℕ} (A : Sq n) (i : Fin n) :
    Function.Injective (chosenScore A i) := by
  intro j k h
  have h' := congrArg (fun p : ℝ ×ₗ ℕ => (ofLex p).2) h
  change i.val + destinationIndex j = i.val + destinationIndex k at h'
  exact destinationIndex_inj (Nat.add_left_cancel h')

private lemma chosenScore_symm {n : ℕ} (A : Sq n) (hA : IsSWCDDM A) (i j : Fin n) :
    chosenScore A i (some j) = chosenScore A j (some i) := by
  by_cases he : i=j
  · subst j; rfl
  · simp [chosenScore,destinationWeight,destinationIndex,edgeWeight,he,Ne.symm he,
      hA.1.apply i j,Nat.add_comm]

private lemma max_weight_low {n : ℕ} (A : Sq n) (hA : IsSWCDDM A) (i : Fin n)
    (out : Option (Fin n))
    (hm : ∀ j, chosenScore A i j ≤ chosenScore A i out)
    (hd : rowDegree A i ≤ 31) :
    A i i ≤ 32 * destinationWeight A i out := by
  classical
  let w := destinationWeight A i out
  have hmw (j : Option (Fin n)) : destinationWeight A i j ≤ w :=
    Prod.Lex.monotone_fst_ofLex (hm j)
  have hw : 0 ≤ w := (hA.2.2.1 i).trans (hmw none)
  let S := Finset.univ.filter (fun j => edge A i j)
  have hsum : (∑ j ∈ S, edgeWeight A i j) = ∑ j, edgeWeight A i j := by
    simp only [S,Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : edge A i j
    · simp [hj]
    · have hzero : edgeWeight A i j = 0 := by
        by_cases hne : i = j
        · simp [edgeWeight,hne]
        · have hval : A i j = 0 := by
            by_contra! hval
            exact hj ⟨hne,hval⟩
          simp [edgeWeight,hval]
      simp [hj,hzero]
  have hbound : (∑ j, edgeWeight A i j) ≤ (rowDegree A i : ℝ)*w := by
    rw [← hsum]
    calc
      _ ≤ ∑ _j ∈ S, w := Finset.sum_le_sum (fun j _ => hmw (some j))
      _ = _ := by simp [S,rowDegree,nsmul_eq_mul]
  have hdeg : (rowDegree A i : ℝ) ≤ 31 := by exact_mod_cast hd
  have hg : ground A i ≤ w := hmw none
  have hR := weight_row A i
  have hbw := mul_le_mul_of_nonneg_right hdeg hw
  change A i i ≤ 32*w
  linarith

private lemma heaviest_color_partition {n : ℕ} (A : Sq n) (hA : IsSWCDDM A) :
    ∃ (out : Fin n → Option (Fin n)) (color : Fin n → Bool),
      (∀ i, rowDegree A i ≤ 31 → A i i ≤ 32 * destinationWeight A i (out i)) ∧
      (∀ i j, rowDegree A i ≤ 31 → rowDegree A j ≤ 31 →
        out i = some j → color i ≠ color j) := by
  classical
  have hmax (i : Fin n) : ∃ out : Option (Fin n), ∀ j,
      chosenScore A i j ≤ chosenScore A i out := by
    obtain ⟨j,_,hj⟩ := Finset.exists_max_image
      (Finset.univ : Finset (Option (Fin n))) (chosenScore A i) ⟨none,Finset.mem_univ _⟩
    exact ⟨j,fun a => hj a (Finset.mem_univ _)⟩
  choose out h using hmax
  let key := fun i => chosenScore A i (out i)
  let low := fun i => rowDegree A i ≤ 31
  have hup : ∀ i j, low i → low j → out i = some j → out j ≠ some i → key i < key j := by
    intro i j _ _ hi hj
    have hne : chosenScore A j (some i) ≠ chosenScore A j (out j) :=
      fun he => hj ((chosenScore_inj A j he).symm)
    change chosenScore A i (out i) < chosenScore A j (out j)
    rw [hi,chosenScore_symm A hA i j]
    exact lt_of_le_of_ne (h j (some i)) hne
  let color := rootColor key low out hup
  have hw (i : Fin n) (hi : low i) : A i i ≤ 32*destinationWeight A i (out i) :=
    max_weight_low A hA i (out i) (h i) hi
  refine ⟨out,color,hw,?_⟩
  intro i j hi hj he
  have hne : i ≠ j := by
    intro hei
    subst j
    have hh := hw i hi
    rw [he] at hh
    have hdiag : 0 < A i i := (swcddm_posDef A hA).diag_pos
    simp [destinationWeight,edgeWeight] at hh
    linarith
  exact rootColor_ne key low out hup hi hj hne he

private lemma big_fine_set {n : ℕ} (A : Sq n) (hA : IsSWCDDM A)
    (hm : SparseRootMinors A) (hn : 1 < n) :
    ∃ (F : Finset (Fin n)) (out : Fin n → Option (Fin n)),
      F.card < n ∧ 13*n ≤ 32*F.card ∧
      (∀ i ∈ F, A i i ≤ 32 * destinationWeight A i (out i)) ∧
      (∀ i ∈ F, ∀ j, out i = some j → j ∉ F) := by
  classical
  obtain ⟨out,col,hw,hcol⟩ := heaviest_color_partition A hA
  let B := (Finset.univ : Finset (Fin n)).filter (fun i => rowDegree A i ≤ 31)
  let H := (Finset.univ : Finset (Fin n)).filter (fun i => ¬ rowDegree A i ≤ 31)
  have hBH : B.card+H.card=n := by
    simpa only [B,H,Finset.card_univ,Fintype.card_fin] using
      (Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin n)))
        (p := fun i => rowDegree A i ≤ 31))
  have hH : 32*H.card ≤ 6*n := by
    have h32 : (∑ _i ∈ H, (32:ℕ)) ≤ ∑ i ∈ H, rowDegree A i := by
      apply Finset.sum_le_sum
      intro i hi
      have hni : ¬ rowDegree A i ≤ 31 := (Finset.mem_filter.mp hi).2
      omega
    have hsum : (∑ i ∈ H, rowDegree A i) ≤ ∑ i, rowDegree A i :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => Nat.zero_le _)
    have hh := (h32.trans hsum).trans (sparse_degree_sum hm)
    simpa [mul_comm] using hh
  let B₁ := B.filter (fun i => col i = true)
  let B₀ := B.filter (fun i => ¬ col i = true)
  have hbc : B₁.card+B₀.card=B.card :=
    Finset.card_filter_add_card_filter_not (s := B) (p := fun i => col i = true)
  obtain ⟨F₀,hF₀,hFs,hchoose⟩ : ∃ F₀ : Finset (Fin n),
      2*F₀.card ≥ B.card ∧ F₀ ⊆ B ∧ ∃ c : Bool, ∀ i ∈ F₀, col i = c := by
    by_cases h : B₀.card ≤ B₁.card
    · exact ⟨B₁,by omega,Finset.filter_subset _ _,true,fun i hi => (Finset.mem_filter.mp hi).2⟩
    · refine ⟨B₀,by omega,Finset.filter_subset _ _,false,?_⟩
      intro i hi
      have h' := (Finset.mem_filter.mp hi).2
      cases he : col i <;> simp_all
  have hsize : 13*n ≤ 32*F₀.card := by omega
  have hB (i : Fin n) (hi : i ∈ F₀) : rowDegree A i ≤ 31 := (Finset.mem_filter.mp (hFs hi)).2
  obtain ⟨c,hc⟩ := hchoose
  have hdep (i : Fin n) (hi : i ∈ F₀) (j : Fin n) (he : out i = some j) : j ∉ F₀ :=
    fun hj => hcol i j (hB i hi) (hB j hj) he ((hc i hi).trans (hc j hj).symm)
  suffices hs : ∃ F : Finset (Fin n), F ⊆ F₀ ∧ F.card < n ∧ 13*n ≤ 32*F.card by
    obtain ⟨F,hsub,hlt,hbig⟩ := hs
    exact ⟨F,out,hlt,hbig,fun i hi => hw i (hB i (hsub hi)),
      fun i hi j hij hj => hdep i (hsub hi) j hij (hsub hj)⟩
  by_cases h : F₀.card < n
  · exact ⟨F₀,Finset.Subset.refl _,h,hsize⟩
  · have hcard : F₀.card = n := by
      have hh : F₀.card ≤ n := by simpa using Finset.card_le_univ F₀
      omega
    have hF : F₀ = Finset.univ := F₀.eq_univ_of_card (by simpa using hcard)
    let i0 : Fin n := ⟨0,by omega⟩
    have hi0 : i0 ∈ F₀ := by simp [hF]
    have herr : (F₀.erase i0).card = n-1 := by
      rw [Finset.card_erase_of_mem hi0,hcard]
    exact ⟨F₀.erase i0,Finset.erase_subset _ _,by omega,by omega⟩

private lemma heavy_connected {n k : ℕ} {A : Sq n} (hA : IsSWCDDM A)
    {r : Fin n → Option (Fin k)} {readC : Fin k ↪ Fin n}
    (hr : HeavyRootChoice A r readC) :
    connectedFibers A r := by
  intro i j a hi hj
  let R : Fin n → Fin n → Prop :=
    fun u v => edge A u v ∧ r u = some a ∧ r v = some a
  have hpath (u : Fin n) (hu : r u = some a) :
      Relation.ReflTransGen R u (readC a) ∧ Relation.ReflTransGen R (readC a) u := by
    by_cases hf : isFine readC u
    · have hn : u ≠ readC a := fun h => hf ⟨a,h.symm⟩
      have hw := hr.weight u hf
      rw [hu] at hw
      change A u u ≤ 32 * (-A u (readC a)) at hw
      have hnz : A u (readC a) ≠ 0 := by
        have hd : 0 < A u u := (swcddm_posDef A hA).diag_pos
        intro hd0
        rw [hd0] at hw
        linarith
      have htr : A (readC a) u ≠ 0 := by rwa [hA.1.apply u (readC a)]
      exact ⟨Relation.ReflTransGen.single ⟨⟨hn,hnz⟩,hu,hr.anchor a⟩,
        Relation.ReflTransGen.single ⟨⟨hn.symm,htr⟩,hr.anchor a,hu⟩⟩
    · obtain ⟨b,hb⟩ := not_not.mp hf
      have ha : b=a := Option.some.inj ((hr.anchor b).symm.trans (hb ▸ hu))
      subst b
      subst u
      exact ⟨Relation.ReflTransGen.refl,Relation.ReflTransGen.refl⟩
  exact (hpath i hi).1.trans (hpath j hj).2

private lemma heaviest_root_step {n : ℕ} (A : Sq n) (hA : IsSWCDDM A)
    (hm : SparseRootMinors A) (hn : 1 < n) :
    ∃ (k : ℕ) (r : Fin n → Option (Fin k)) (readC : Fin k ↪ Fin n)
      (p : Equiv.Perm (Fin n)),
      0 < k ∧ k < n ∧ 32*k ≤ 19*n ∧ HeavyRootChoice A r readC ∧
        (∀ a i, isFine readC i → p (readC a) < p i) := by
  classical
  obtain ⟨F,out,hFlt,hFbig,hwt,houtside⟩ := big_fine_set A hA hm hn
  let C := (Finset.univ : Finset (Fin n)) \ F
  let k := C.card
  have hk : k + F.card = n := by
    dsimp [k,C]
    simpa only [Finset.card_univ,Fintype.card_fin] using
      (Finset.card_sdiff_add_card_eq_card (Finset.subset_univ F))
  have hcF (i : Fin n) : i ∈ C ↔ i ∉ F := by simp [C]
  have hCoutside {i j : Fin n} (hi : i ∉ C) (he : out i = some j) : j ∈ C :=
    (hcF j).mpr (houtside i (not_not.mp (fun hf => hi ((hcF i).mpr hf))) j he)
  let eC : (↥C) ≃ Fin k := Fintype.equivFinOfCardEq (by simp [k])
  let readC : Fin k ↪ Fin n :=
    eC.symm.toEmbedding.trans ⟨Subtype.val, Subtype.val_injective⟩
  have cover (i : Fin n) : i ∈ Set.range readC ↔ i ∈ C := by
    constructor
    · rintro ⟨a,ha⟩
      change (eC.symm a).val=i at ha
      rw [← ha]
      exact (eC.symm a).property
    · intro hi
      refine ⟨eC ⟨i,hi⟩,?_⟩
      change (eC.symm (eC ⟨i,hi⟩)).val = i
      simp
  let get : Fin n → Option (Fin k) := fun i =>
    if hi : i ∈ C then some (eC ⟨i,hi⟩) else none
  let r : Fin n → Option (Fin k) := fun i =>
    if i ∈ C then get i else (out i).bind get
  have hmem (a : Fin k) : readC a ∈ C := (eC.symm a).property
  have hget (v : ↥C) : get v.val = some (eC v) := by simp [get,v.property]
  have hanchor (a : Fin k) : r (readC a) = some a := by
    rw [show r (readC a) = get (readC a) by simp [r,hmem]]
    change get (eC.symm a).val = some a
    rw [hget,eC.apply_symm_apply]
  have hrc : HeavyRootChoice A r readC := by
    refine ⟨hanchor,?_⟩
    intro i hi
    have hni : i ∉ C := fun h => hi ((cover i).mpr h)
    have hfi : i ∈ F := by
      by_contra! hh
      exact hni ((hcF i).mpr hh)
    have hw := hwt i hfi
    cases ho : out i with
    | none =>
      rw [ho] at hw
      simpa [r,hni,ho,destinationWeight] using hw
    | some v =>
      have hvc : v ∈ C := hCoutside hni ho
      have hc : r i = some (eC ⟨v,hvc⟩) := by simp [r,get,hni,ho,hvc]
      rw [hc]
      have hCv : readC (eC ⟨v,hvc⟩) = v := by
        change (eC.symm (eC ⟨v,hvc⟩)).val = v
        simp
      change A i i ≤ 32 * (-A i (readC (eC ⟨v,hvc⟩)))
      rw [hCv]
      have hne : i ≠ v := fun he => hni (he ▸ hvc)
      simpa [ho,destinationWeight,edgeWeight,hne] using hw
  let l := Fintype.card {i : Fin n // i ∉ C}
  let eF : {i : Fin n // i ∉ C} ≃ Fin l := Fintype.equivFin _
  have hcard : k+l=n := by
    have hh := Fintype.card_congr (Equiv.sumCompl (fun i : Fin n => i ∈ C))
    simpa [l,k] using hh
  let p : Equiv.Perm (Fin n) := (Equiv.sumCompl (fun i : Fin n => i ∈ C)).symm.trans
    ((Equiv.sumCongr eC eF).trans (finSumFinEquiv.trans (finCongr hcard)))
  have hpC (a : Fin k) : (p (readC a)).val = a.val := by
    have hh := Equiv.sumCompl_symm_apply_of_pos (p := fun i : Fin n => i ∈ C) (hmem a)
    simp [p,hh, readC, eC.apply_symm_apply]
  have hpF (i : Fin n) (hi : i ∉ C) : k ≤ (p i).val := by
    have hh := Equiv.sumCompl_symm_apply_of_neg (p := fun i : Fin n => i ∈ C) hi
    simp [p,hh]
  refine ⟨k,r,readC,p,by omega,by omega,by omega,hrc,?_⟩
  intro a i hi
  have hni : i ∉ C := fun hh => hi ((cover i).mpr hh)
  change (p (readC a)).val < (p i).val
  rw [hpC]
  exact a.isLt.trans_le (hpF i hni)

private lemma construct_root_hierarchy (n : ℕ) :
    ∀ (A : Sq n), 0 < n → IsSWCDDM A → SparseRootMinors A →
      ∃ H : Hierarchy A, H.orderedRootV ∧ H.coarseSize = 1 ∧ H.RootBounds ∧ H.WorkData := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro A hn ha hm
    by_cases hone : n = 1
    · subst n
      exact ⟨Hierarchy.leaf,swcddm_posDef A ha,rfl,rfl,by change (1:ℕ) ≤ 24; decide⟩
    · have hgt : 1 < n := by omega
      obtain ⟨k,r,rc,p,hk,hkn,hsize,hchoice,horder⟩ := heaviest_root_step A ha hm hgt
      let P := rootP r
      let M := ssor A p 1
      have hcover (a : Fin k) : ∃ i, r i = some a := ⟨rc a,hchoice.anchor a⟩
      have hcon : connectedFibers A r := heavy_connected ha hchoice
      obtain ⟨sub,hs,hbottom,hr,hw⟩ := ih k hkn (galerkin A P) hk
        (root_preserves_swcddm A r ha hcover) (root_minor_closed A r hm hcon)
      have hcert := root_local_certificate A r rc p ha hchoice horder
      have hl : legalSmoother A M := ssor_legal A p 1 (swcddm_posDef A ha) (by norm_num) (by norm_num)
      refine ⟨Hierarchy.step P M 1 1 sub,?_,hbottom,?_,?_⟩
      · exact ⟨hk,hkn,rfl,rfl,⟨r,rfl,hcon⟩,hcert.1,⟨p,rfl⟩,hl,hs⟩
      · exact ⟨rfl,rfl,hsize,hcert,hr⟩
      · exact ⟨rfl,rfl,hsize,count_nnz_sparse A hm,count_nnz_root r,hw⟩

private lemma ordered_injective {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (h : H.orderedRootV) : H.injectiveTransfers := by
  induction H with
  | leaf => trivial
  | @step n k A P M ν γ sub ih =>
    obtain ⟨_,_,_,_,_,hp,_,_,hc⟩ := h
    exact ⟨hp,ih hc⟩

theorem sparse_minor_root_cycle {n : ℕ} (A : Sq n)
    (hn : 0 < n) (hA : IsSWCDDM A) (hm : SparseRootMinors A) :
    ∃ H : Hierarchy A, H.orderedRootV ∧ H.coarseSize = 1 ∧
      H.cycleWork ≤ 57 * nnz A ∧ H.Z.PosDef ∧
      SpectralEquiv A H.Z (1 / (2 * (n : ℝ)^8)) 1 := by
  obtain ⟨H,hh,hbottom,hr,hw⟩ := construct_root_hierarchy n A hn hA hm
  obtain ⟨hwork,hgain⟩ := certified_root_envelope H hA hr hw
  have hp := swcddm_posDef A hA
  have hs := cycle_symmetric H hp (ordered_injective H hh)
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  exact ⟨H,hh,hbottom,hwork.trans (Nat.mul_le_mul_left 57 (nnz_ge_n hp)),
    spectral_posDef hp hs (by positivity) hgain,hgain⟩

private lemma retime_injective {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (h : H.injectiveTransfers) (p : Phase) : (H.retime p).injectiveTransfers := by
  induction H generalizing p with
  | leaf => trivial
  | @step n k A P M ν γ sub ih => exact ⟨h.1,ih h.2 p.next⟩

private lemma periodic_work {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hw : H.WorkData) (p : Phase) : (H.retime p).cycleWork ≤ p.workCoeff*n := by
  induction H generalizing p with
  | @leaf n A =>
    change n*n ≤ p.workCoeff*n
    have h : n ≤ 24 := hw
    exact Nat.mul_le_mul_right n (h.trans (by cases p <;> decide))
  | @step n k A P M ν γ sub ih =>
    obtain ⟨rfl,rfl,hk,hA,hP,hw⟩ := hw
    have hs := ih hw p.next
    have hg : p.repeats*(sub.retime p.next).cycleWork ≤ p.repeats*(p.next.workCoeff*k) :=
      Nat.mul_le_mul_left p.repeats hs
    change 3*nnz A+2*nnz P+p.repeats*(sub.retime p.next).cycleWork ≤ p.workCoeff*n
    cases p <;> simp only [Phase.repeats,Phase.next,Phase.workCoeff] at hg ⊢ <;> omega

private lemma root_nonzero {n : ℕ} {A : Sq n} (H : Hierarchy A) (h : H.RootBounds) :
    0 < n := by
  induction H with
  | @leaf n A =>
    change n = 1 at h
    omega
  | @step n k A P M ν γ sub ih =>
    obtain ⟨_,_,hs,_,hc⟩ := h
    have hn := ih hc
    omega

private lemma inverse_gain_lower (p : Phase) {n : ℕ} (hn : 0 < n) :
    1 ≤ p.inverseGain n := by
  have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have h2 : 1 ≤ (n : ℝ)^7 := one_le_pow₀ h1
  have hlo : (19/4 : ℝ) ≤ p.conditionCoeff := by cases p <;> norm_num [Phase.conditionCoeff]
  have hp : 0 ≤ p.conditionCoeff := by linarith
  have h3 := mul_le_mul_of_nonneg_left h2 hp
  unfold Phase.inverseGain
  linarith

private lemma periodic_condition_growth (p : Phase) {n k : ℕ} (hk : 32*k ≤ 19*n) :
    (64 / (p.repeats : ℝ)) * p.next.inverseGain k + 96 ≤ p.inverseGain n := by
  have hkn : (k : ℝ) ≤ (19/32 : ℝ)*(n : ℝ) := by
    have h : (32:ℝ)*(k:ℝ) ≤ 19*(n:ℝ) := by exact_mod_cast hk
    linarith
  have hpow := pow_le_pow_left₀ (Nat.cast_nonneg k) hkn 7
  rw [mul_pow] at hpow
  let c := (64 / (p.repeats : ℝ)) * p.next.conditionCoeff
  have hc : 0 ≤ c := by cases p <;> norm_num [c,Phase.repeats,Phase.next,Phase.conditionCoeff]
  have h' := mul_le_mul_of_nonneg_left hpow hc
  have h2 : c*(19/32 : ℝ)^7 ≤ p.conditionCoeff := by
    cases p <;> norm_num [c,Phase.repeats,Phase.next,Phase.conditionCoeff]
  have h3 := mul_le_mul_of_nonneg_right h2 (show 0 ≤ (n : ℝ)^7 by positivity)
  have h4 : 96 + 13/4 ≤ (64 / (p.repeats : ℝ))*(13/4) := by
    cases p <;> norm_num [Phase.repeats]
  unfold Phase.inverseGain
  dsimp [c] at h' h3
  nlinarith only [h',h3,h4]

private lemma eta_budget (p : Phase) (K : ℝ) (hk : 1 ≤ K) :
    let η := 1-(1-1/K)^p.repeats
    0 < η ∧ 64/η+32 ≤ (64/(p.repeats : ℝ))*K+96 := by
  have hK : 0 < K := by linarith
  cases p <;> simp only [Phase.repeats,Nat.cast_one,Nat.cast_ofNat]
  case a =>
    change 0 < 1-(1-1/K)^1 ∧ 64/(1-(1-1/K)^1)+32 ≤ (64:ℝ)/1*K+96
    have he : 1-(1-1/K)^1 = 1/K := by ring
    rw [he]
    constructor
    · positivity
    · rw [div_div_eq_mul_div,div_one]
      linarith
  all_goals
    change 0 < 1-(1-1/K)^2 ∧ 64/(1-(1-1/K)^2)+32 ≤ (64:ℝ)/2*K+96
    have hden : 0 < 2*K-1 := by linarith
    have he : 1-(1-1/K)^2=(2*K-1)/K^2 := by
      field_simp
      <;> ring
    rw [he]
    constructor
    · positivity
    · rw [div_div_eq_mul_div]
      have hh : 64*K^2/(2*K-1) ≤ 32*K+64 :=
        (div_le_iff₀ hden).mpr (by nlinarith only [hk])
      linarith only [hh]

private lemma periodic_spectral {n : ℕ} {A : Sq n} (H : Hierarchy A)
    (hA : A.PosDef) (hr : H.RootBounds) (p : Phase) :
    SpectralEquiv A (H.retime p).Z (1/p.inverseGain n) 1 := by
  have hkn := root_nonzero H hr
  induction H generalizing p with
  | @leaf n A =>
    change n=1 at hr
    have hb := inverse_gain_lower p hkn
    have hb1 : 1/p.inverseGain n ≤ 1 := (div_le_one (by linarith)).mpr hb
    intro x
    have hh := gain_from_error A (0 : Sq n) hA x
    change (1/p.inverseGain n)*energy A x ≤
      A.mulVec x ⬝ᵥ (((1-(0:Sq n))*A⁻¹).mulVec (A.mulVec x)) ∧
      (A.mulVec x ⬝ᵥ (((1-(0:Sq n))*A⁻¹).mulVec (A.mulVec x))) ≤ 1*energy A x
    rw [hh,one_mul,Matrix.mul_zero]
    simp only [energy,Matrix.zero_mulVec,dotProduct_zero,sub_zero]
    change (1/p.inverseGain n)*energy A x ≤ energy A x ∧ energy A x ≤ energy A x
    exact ⟨(mul_le_mul_of_nonneg_right hb1 (energy_nonneg_of_pos hA x)).trans_eq (one_mul _),
      le_refl _⟩
  | @step n k A P M ν γ sub ih =>
    obtain ⟨rfl,rfl,hshrink,hcert,hsub⟩ := hr
    let Ac := galerkin A P
    let K := p.next.inverseGain k
    let B := sub.retime p.next
    let η : ℝ := 1-(1-1/K)^p.repeats
    have hchildn := root_nonzero sub hsub
    have hK : 1 ≤ K := inverse_gain_lower p.next hchildn
    have hc := galerkin_posDef A P hA hcert.1
    have hs : SpectralEquiv Ac B.Z (1/K) 1 := ih hc hsub p.next hchildn
    have hinjAll {t : ℕ} {S : Sq t} (G : Hierarchy S) (hG : G.RootBounds) :
        G.injectiveTransfers := by
      induction G with
      | leaf => trivial
      | @step n k A P M ν γ sub ih =>
        exact ⟨hG.2.2.2.1.1,ih hG.2.2.2.2⟩
    have hBinj : sub.injectiveTransfers := hinjAll sub hsub
    have hBs : B.Z.IsSymm := cycle_symmetric B hc (retime_injective sub hBinj p.next)
    have hb : 0 < 1/K := by positivity
    have hb1 : 1/K ≤ 1 := (div_le_one (by linarith)).mpr hK
    have hg : SpectralEquiv Ac (coarseOperator Ac B.E p.repeats) η 1 := by
      cases p
      case a => simpa [η,Phase.repeats,coarseOperator,Hierarchy.Z] using hs
      all_goals
        exact coarse_square_spectral Ac B.E (1/K) hc hb hb1 hBs hs
    obtain ⟨hη,hcost⟩ := eta_budget p K hK
    change 0 < η at hη
    have hf := powered_step_certificate A M P 1 p.repeats B.E 64 31 η hA hη hcert hg
    have hupper : 64/η+32 ≤ p.inverseGain n :=
      hcost.trans (periodic_condition_growth p hshrink)
    have hl : 1/p.inverseGain n ≤ η/(64+η*(1+31)) := by
      have hd : 0 < 64/η+32 := by positivity
      have ht : η/(64+η*(1+31))=1/(64/η+32) := by
        have hd' : 0 < 64+η*(1+31) := by positivity
        field_simp [hη.ne',hd.ne',hd'.ne']
        <;> ring_nf
        <;> simp [hη.ne']
      rw [ht]
      exact one_div_le_one_div_of_le hd hupper
    intro x
    exact ⟨(mul_le_mul_of_nonneg_right hl (energy_nonneg_of_pos hA x)).trans (hf x).1, (hf x).2⟩

theorem periodic_sparse_minor_cycle {n : ℕ} (A : Sq n)
    (hn : 0 < n) (hA : IsSWCDDM A) (hm : SparseRootMinors A) :
    ∃ H : Hierarchy A, H.orderedRootV ∧ H.coarseSize = 1 ∧
      (H.retime Phase.a).cycleWork ≤ 13000 * nnz A ∧ (H.retime Phase.a).Z.PosDef ∧
      SpectralEquiv A (H.retime Phase.a).Z (1 / (8 * (n : ℝ)^7)) 1 := by
  obtain ⟨H,hh,hbottom,hr,hw⟩ := construct_root_hierarchy n A hn hA hm
  have hA' := swcddm_posDef A hA
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hS := periodic_spectral H hA' hr Phase.a
  have hW := periodic_work H hw Phase.a
  have hInv := inverse_gain_lower Phase.a hn
  have ha : 1/(8*(n:ℝ)^7) ≤ 1/Phase.a.inverseGain n :=
    one_div_le_one_div_of_le (by linarith) (by dsimp [Phase.inverseGain,Phase.conditionCoeff]; linarith)
  have hSpectral : SpectralEquiv A (H.retime Phase.a).Z (1/(8*(n:ℝ)^7)) 1 := by
    intro x
    exact ⟨(mul_le_mul_of_nonneg_right ha (energy_nonneg_of_pos hA' x)).trans (hS x).1, (hS x).2⟩
  have hsym := cycle_symmetric _ hA' (retime_injective H (ordered_injective H hh) Phase.a)
  exact ⟨H,hh,hbottom,hW.trans (Nat.mul_le_mul_left 13000 (nnz_ge_n hA')),
    spectral_posDef hA' hsym (by positivity) hSpectral,hSpectral⟩

end
end GalerkinAMG
