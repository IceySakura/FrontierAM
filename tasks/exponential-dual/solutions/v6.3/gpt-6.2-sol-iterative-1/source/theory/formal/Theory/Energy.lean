import Theory.Chain

/-! A final-time energy estimate for a Jacobi leading block. -/

namespace LanczosExp

open Matrix Set
open scoped Matrix

set_option linter.unusedSectionVars false

section

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

def left (v : ι → ℝ) : ι ⊕ κ → ℝ := Sum.elim v 0

def head (v : ι ⊕ κ → ℝ) : ι → ℝ := v ∘ Sum.inl
def tail (v : ι ⊕ κ → ℝ) : κ → ℝ := v ∘ Sum.inr

@[simp] theorem left_inl (v : ι → ℝ) (i : ι) : left (κ := κ) v (Sum.inl i) = v i := rfl
@[simp] theorem left_inr (v : ι → ℝ) (j : κ) : left v (Sum.inr j) = 0 := rfl
@[simp] theorem head_apply (v : ι ⊕ κ → ℝ) (i : ι) : head v i = v (Sum.inl i) := rfl
@[simp] theorem tail_apply (v : ι ⊕ κ → ℝ) (j : κ) : tail v j = v (Sum.inr j) := rfl

theorem split_square (v : ι ⊕ κ → ℝ) (x : ι → ℝ) :
    sqNorm (v - left x) = sqNorm (head v - x) + sqNorm (tail v) := by
  have h : v - left x = Sum.elim (head v - x) (tail v) := by
    ext (i | j) <;> simp
  rw [h, sqNorm, sumElim_dotProduct_sumElim, ← sqNorm, ← sqNorm]

noncomputable def join (β : ℝ) (i : ι) (j : κ) : Mat ι κ :=
  β • vecMulVec (e i) (e j)

@[simp] theorem join_mulVec (β : ℝ) (i : ι) (j : κ) (v : κ → ℝ) :
    join β i j *ᵥ v = (β * v j) • e i := by
  rw [join, Matrix.smul_mulVec, Matrix.vecMulVec_mulVec]
  simp [e, smul_smul]

@[simp] theorem join_transpose (β : ℝ) (i : ι) (j : κ) :
    (join β i j)ᵀ = join β j i := by
  ext p q
  simp [join, Matrix.vecMulVec_apply, mul_comm (e i q)]

noncomputable def chainBlock (K : Mat ι ι) (F : Mat κ κ) (ℓ : ι) (j : κ) (β : ℝ) :
    Mat (ι ⊕ κ) (ι ⊕ κ) :=
  fromBlocks K (join β ℓ j) (join β j ℓ) F

theorem chainBlock_metzler {K : Mat ι ι} {F : Mat κ κ} (hK : Metzler K)
    (hF : Metzler F) (ℓ : ι) (j : κ) {β : ℝ} (hβ : 0 ≤ β) :
    Metzler (chainBlock K F ℓ j β) := by
  rintro (i | i) (l | l) h
  · exact hK i l (fun hh => h (congrArg Sum.inl hh))
  · exact mul_nonneg hβ (mul_nonneg (e_nonneg _ _) (e_nonneg _ _))
  · exact mul_nonneg hβ (mul_nonneg (e_nonneg _ _) (e_nonneg _ _))
  · exact hF i l (fun hh => h (congrArg Sum.inr hh))

theorem shift_chainBlock (K : Mat ι ι) (F : Mat κ κ) (ℓ : ι) (j : κ) (β α : ℝ) :
    shift (chainBlock K F ℓ j β) α = chainBlock (shift K α) (shift F α) ℓ j β := by
  ext (i | i) (l | l) <;> simp [shift, chainBlock, Matrix.one_apply]

theorem derivative_sqNorm (r r' : ℝ → ι → ℝ)
    (dr : ∀ s i, HasDerivAt (fun u => r u i) (r' s i) s) (s : ℝ) :
    HasDerivAt (fun u => sqNorm (r u)) (2 * (r s ⬝ᵥ r' s)) s := by
  convert HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => (dr s i).mul (dr s i)) using 1
  · rfl
  · simp only [dotProduct, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring

theorem energy_compare (r r' : ℝ → ι → ℝ) (f f' : ℝ → ℝ)
    (dr : ∀ s i, HasDerivAt (fun u => r u i) (r' s i) s)
    (df : ∀ s, HasDerivAt f (f' s) s) (hr0 : r 0 = 0) (hf0 : f 0 = 0)
    {ρ t : ℝ} (hρ : 0 ≤ ρ) (ht : 0 ≤ t)
    (hf : ∀ s ∈ Icc 0 t, 0 ≤ f s ∧ f s ≤ f t)
    (henergy : ∀ s ∈ Icc 0 t, r s ⬝ᵥ r' s ≤ f s * f' s + ρ * f s ^ 2) :
    sqNorm (r t) ≤ (1 + 2*ρ*t) * f t ^ 2 := by
  let E (s : ℝ) := sqNorm (r s) - f s ^ 2 - (2*ρ * f t^2)*s
  have dE (s : ℝ) : HasDerivAt E
      (2 * (r s ⬝ᵥ r' s) - 2 * f s * f' s - 2*ρ * f t^2) s := by
    convert ((derivative_sqNorm r r' dr s).sub ((df s).pow 2)).sub
      ((hasDerivAt_id s).const_mul (2*ρ * f t^2)) using 1
    · rfl
    · ring
  have hmono : AntitoneOn E (Icc 0 t) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
    · exact fun s _ => (dE s).continuousAt.continuousWithinAt
    · exact fun s _ => (dE s).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [(dE s).deriv]
      have hS := interior_subset hs
      have hh : ρ * f s^2 ≤ ρ * f t^2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hf s hS).1 (hf s hS).2 2) hρ
      linarith [henergy s hS]
  have h := hmono (left_mem_Icc.mpr ht) (right_mem_Icc.mpr ht) ht
  have h0 : E 0 = 0 := by simp [E, hr0, hf0, sqNorm]
  rw [h0] at h
  dsimp [E] at h
  linarith

theorem tail_monotone_of_forcing (G : Mat ι ι) (hG : Metzler G)
    (w w' : ℝ → ι → ℝ) (dw : ∀ s i, HasDerivAt (fun u => w u i) (w' s i) s)
    (h0 : w 0 = 0) (d : ι → ℝ) (hd : ∀ i, 0 ≤ d i)
    (v : ℝ → ℝ) (hv : ∀ s ≥ 0, 0 ≤ v s) (hmono : MonotoneOn v (Ici 0))
    (he : ∀ s, w' s = G *ᵥ w s + v s • d) :
    (∀ s ≥ 0, ∀ i, 0 ≤ w s i) ∧ ∀ i, MonotoneOn (fun s => w s i) (Ici 0) := by
  have hnon (s : ℝ) (hs : 0 ≤ s) : ∀ i, 0 ≤ w s i :=
    ode_nonneg G hG w w' dw (by simp [h0]) hs (fun u hu i => by
      rw [he, add_sub_cancel_left]
      exact mul_nonneg (hv u hu.1) (hd i))
  refine ⟨hnon, fun i s hs t ht hst => ?_⟩
  let a := t - s
  have ha : 0 ≤ a := sub_nonneg.mpr hst
  let y (u : ℝ) := w (u+a) - w u
  let y' (u : ℝ) := w' (u+a) - w' u
  have dy (u : ℝ) (i : ι) : HasDerivAt (fun x => y x i) (y' u i) u := by
    convert (((dw (u+a) i).comp u ((hasDerivAt_id u).add_const a)).sub (dw u i)) using 1
    · rfl
    · simp [y']
  have hY := ode_nonneg G hG y y' dy (fun i => by simpa [y, h0] using hnon a ha i)
    (show 0 ≤ s from hs) (fun u hu i => by
      have hm : v u ≤ v (u+a) := hmono hu.1 (add_nonneg hu.1 ha) (le_add_of_nonneg_right ha)
      dsimp [y, y']
      rw [Matrix.mulVec_sub, he, he]
      simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      calc 0 ≤ (v (u+a) - v u) * d i := mul_nonneg (sub_nonneg.mpr hm) (hd i)
        _ = _ := by ring)
  have hh : s+a = t := by dsimp [a]; ring
  exact sub_nonneg.mp (by simpa [y, hh] using hY i)

end

/-- The energy estimate before undoing the top Ritz shift. -/
private theorem shifted_energy {m : ℕ} {κ : Type*} [Fintype κ] [DecidableEq κ]
    (K : Mat (Fin (m+1)) (Fin (m+1))) (F : Mat κ κ) (j : κ) (β α ρ : ℝ)
    (hK : Jacobi K) (hF : Metzler F) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hα : α ≤ 0)
    (hdiag : -ρ ≤ F j j) (q : Fin (m+1) → ℝ) (hq : ∀ i, 0 < q i)
    (he : shift K α *ᵥ q = 0) (t : ℝ) (ht : 0 ≤ t) :
    let K' := shift K α
    let G' := chainBlock K' (shift F α) (Fin.last m) j β
    let U := flow G' (left (e 0)) t
    sqNorm (U - left (flow K' (e 0) t)) ≤ (2 + 2*ρ*t) * sqNorm (tail U) := by
  let ℓ := Fin.last m
  let K' := shift K α
  let F' := shift F α
  let G' := chainBlock K' F' ℓ j β
  let v := flow K' (e 0)
  let U := flow G' (left (e 0))
  let w (s : ℝ) := U s - left (v s)
  let r (s : ℝ) := head (w s)
  let f (s : ℝ) := tail (U s) j
  have hfact : K' = -(inc q)ᵀ * diagonal (weight K q) * inc q := inc_factor hK q hq he
  have hneg (a : Fin (m+1) → ℝ) : a ⬝ᵥ K' *ᵥ a ≤ 0 := by
    rw [hfact]
    simp only [← Matrix.mulVec_mulVec, Matrix.neg_mulVec, dotProduct_neg, neg_nonpos,
      Matrix.dotProduct_transpose_mulVec]
    simp only [dotProduct, Matrix.mulVec_diagonal]
    exact Finset.sum_nonneg (fun i _ => by
      rw [mul_assoc, ← pow_two]
      exact mul_nonneg (mul_nonneg (mul_nonneg (hK.edge i).le (hq _).le) (hq _).le) (sq_nonneg _))
  have hK' : Metzler K' := hK.metzler.shift α
  have hF' : Metzler F' := hF.shift α
  have hG' : Metzler G' := chainBlock_metzler hK' hF' ℓ j hβ
  have h0 : w 0 = 0 := by simp [w, U, v]
  have hf0 : f 0 = 0 := by simp [f, U]
  have hhead (s : ℝ) :
      head (G' *ᵥ U s) = K' *ᵥ head (U s) + (β * f s) • e ℓ := by
    ext i
    simp [G', chainBlock, Matrix.fromBlocks_mulVec, head, tail, f]
  have htail (s : ℝ) :
      tail (G' *ᵥ U s) = (β * head (U s) ℓ) • e j + F' *ᵥ tail (U s) := by
    ext i
    simp [G', chainBlock, Matrix.fromBlocks_mulVec, head, tail]
  let d : Fin (m+1) ⊕ κ → ℝ := Sum.elim 0 (e j)
  have hdw (s : ℝ) (i : Fin (m+1) ⊕ κ) :
      HasDerivAt (fun z => w z i) ((G' *ᵥ w s + (β * v s ℓ) • d) i) s := by
    cases i with
    | inl i =>
      have hh := (hasDerivAt_flow G' (left (e 0)) s (Sum.inl i)).sub
        (hasDerivAt_flow K' (e 0) s i)
      have eq : (G' *ᵥ U s) (Sum.inl i) - (K' *ᵥ v s) i =
          (G' *ᵥ w s + (β * v s ℓ) • d) (Sum.inl i) := by
        simp [w, G', chainBlock, Matrix.mulVec_sub, Matrix.fromBlocks_mulVec, left, Function.comp_def, d]
      rw [← eq]
      exact hh
    | inr i =>
      have hh := (hasDerivAt_flow G' (left (e 0)) s (Sum.inr i)).sub
        (hasDerivAt_const s (0 : ℝ))
      have eq : (G' *ᵥ U s) (Sum.inr i) - 0 =
          (G' *ᵥ w s + (β * v s ℓ) • d) (Sum.inr i) := by
        simp [w, G', chainBlock, Matrix.mulVec_sub, Matrix.fromBlocks_mulVec, left,
          Function.comp_def, d, show (fun _ : κ => (0:ℝ)) = 0 from rfl]
      rw [← eq]
      exact hh
  have hpos := tail_monotone_of_forcing G' hG' w
    (fun s => G' *ᵥ w s + (β * v s ℓ) • d)
    (fun s i => hdw s i) h0 d (by rintro (i | i); exacts [le_rfl, e_nonneg _ _])
    (fun s => β * v s ℓ)
    (fun s hs => mul_nonneg hβ (flow_metzler_nonneg hK' (e_nonneg _) hs ℓ))
    (fun a ha b hb hab => mul_le_mul_of_nonneg_left
      (hK.shifted_corner q hq he ha hb hab) hβ) (fun _ => rfl)
  have hf (s : ℝ) (hs : 0 ≤ s) : 0 ≤ f s := by simpa [f, w] using hpos.1 s hs (Sum.inr j)
  have hmonof : MonotoneOn f (Ici 0) := by simpa [f, w] using hpos.2 (Sum.inr j)
  let r' (s : ℝ) := K' *ᵥ r s + (β * f s) • e ℓ
  let f' (s : ℝ) := tail (G' *ᵥ U s) j
  have dr (s : ℝ) (i : Fin (m+1)) :
      HasDerivAt (fun a => r a i) (r' s i) s := by
    have h := (hasDerivAt_flow G' (left (e 0)) s (Sum.inl i)).sub
      (hasDerivAt_flow K' (e 0) s i)
    have hh : r' s i = (G' *ᵥ U s) (Sum.inl i) - (K' *ᵥ v s) i := by
      change r' s i = head (G' *ᵥ U s) i - (K' *ᵥ v s) i
      rw [hhead]
      simp only [r', r, w, head, Function.comp_def, Pi.sub_apply, Pi.add_apply, left_inl]
      have heq : (fun a : Fin (m+1) => U s (Sum.inl a) - v s a) = head (U s) - v s := rfl
      rw [heq, Matrix.mulVec_sub, Pi.sub_apply]
      simp only [head, Function.comp_def]
      abel
    rw [hh]
    exact h
  have df (s : ℝ) : HasDerivAt f (f' s) s :=
    hasDerivAt_flow G' (left (e 0)) s (Sum.inr j)
  have hf' (s : ℝ) (hs : 0 ≤ s) : -ρ * f s + β * r s ℓ ≤ f' s := by
    have hFdiag : -ρ ≤ F' j j := by
      change -ρ ≤ shift F α j j
      rw [shift_apply_same]
      linarith
    have hUpos (p : κ) : 0 ≤ tail (U s) p :=
      flow_metzler_nonneg hG' (by rintro (i | i); exacts [e_nonneg _ _, le_rfl]) hs (Sum.inr p)
    have hsum : F' j j * f s ≤ (F' *ᵥ tail (U s)) j := by
      rw [Matrix.mulVec_apply_eq_sum]
      rw [← Finset.sum_erase_add Finset.univ (fun p => F' j p * tail (U s) p) (Finset.mem_univ j)]
      apply le_add_of_nonneg_left
      exact Finset.sum_nonneg fun p hp => mul_nonneg
        (hF' j p (Finset.ne_of_mem_erase hp).symm) (hUpos p)
    have hge : r s ℓ ≤ head (U s) ℓ := by
      change U s (Sum.inl ℓ) - v s ℓ ≤ U s (Sum.inl ℓ)
      linarith [flow_metzler_nonneg hK' (e_nonneg (0 : Fin (m+1))) hs ℓ]
    have h1 := mul_le_mul_of_nonneg_right hFdiag (hf s hs)
    have h2 := mul_le_mul_of_nonneg_left hge hβ
    simp only [f', htail, Pi.add_apply, Pi.smul_apply, e_apply_self, smul_eq_mul, mul_one]
    linarith
  have hr0 : r 0 = 0 := by simp [r, h0, head]
  have hE := energy_compare r r' f f' dr df hr0 hf0 hρ ht
    (fun s hs => ⟨hf s hs.1, hmonof hs.1 ht hs.2⟩) (fun s hs => by
      have hh := mul_le_mul_of_nonneg_left (hf' s hs.1) (hf s hs.1)
      simp only [r', dotProduct_add, dotProduct_smul, e, dotProduct_single, mul_one, smul_eq_mul]
      nlinarith only [hneg (r s), hh])
  have hT := sqNorm_ge (tail (U t)) j
  have hC : 0 ≤ 1 + 2*ρ*t := by positivity
  have hh := hE.trans (mul_le_mul_of_nonneg_left hT hC)
  change sqNorm (U t - left (v t)) ≤ _
  rw [split_square]
  change sqNorm (r t) + _ ≤ _
  linarith

/-- The Jacobi form of the bound, with a single edge across the Krylov cut. -/
theorem chain_bound {m : ℕ} {κ : Type*} [Fintype κ] [DecidableEq κ]
    (K : Mat (Fin (m+1)) (Fin (m+1))) (F : Mat κ κ) (j : κ) (β ρ t : ℝ)
    (hK : Jacobi K) (hneg : (-K).PosSemidef) (hF : Metzler F)
    (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hdiag : -ρ ≤ F j j) (ht : 0 ≤ t) :
    let G := chainBlock K F (Fin.last m) j β
    let U := flow G (left (e 0)) t
    sqNorm (U - left (flow K (e 0) t)) ≤ (2 + 2*ρ*t) * sqNorm (tail U) := by
  obtain ⟨α, q, hα, hq, he⟩ := hK.pos_eigen hneg
  have h := shifted_energy K F j β α ρ hK hF hβ hρ hα hdiag q hq he t ht
  dsimp only at h
  rw [← shift_chainBlock, flow_shift, flow_shift] at h
  let a := Real.exp (-t*α)
  let u := flow (chainBlock K F (Fin.last m) j β) (left (e 0)) t
  let v := flow K (e 0) t
  change sqNorm (a • u - left (a • v)) ≤ (2 + 2*ρ*t) * sqNorm (tail (a • u)) at h
  have hscale : a • u - left (a • v) = a • (u - left v) := by
    ext (i | j) <;> simp [mul_sub]
  rw [hscale, show tail (a • u) = a • tail u from rfl, sqNorm_smul, sqNorm_smul] at h
  rw [mul_left_comm (2 + 2*ρ*t)] at h
  exact le_of_mul_le_mul_left h (sq_pos_of_pos (Real.exp_pos _))

end LanczosExp
