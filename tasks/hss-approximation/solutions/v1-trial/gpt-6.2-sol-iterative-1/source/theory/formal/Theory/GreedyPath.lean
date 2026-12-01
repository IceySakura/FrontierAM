import Theory.Geometry
import Theory.Projectors

open Finset Matrix

namespace HSSApprox

noncomputable section

lemma state_no_diag {m k j : ℕ} (hj : j ≤ m) (t : ℝ) :
    diagonalPart (blocks m k j) (state m k j t) = 0 :=
  diagonal_matching_zero (siteBlock j) (live m j) src dst (weights t) (live_across hj)

lemma keep_column_action {α γ : Type*} [DecidableEq α] [DecidableEq γ] {k : ℕ}
    {s : Finset α} {e₀ : α} {f : α → γ} (P : Square (Sites γ k))
    (hkeep : ∀ e ∈ s.erase e₀, ∀ a : Fin k, ∀ i,
      P i (f e,a) = if (f e,a) = i then 1 else 0)
    (hlose : ∀ a : Fin k, ∀ i, P i (f e₀,a) = 0) :
    ∀ e ∈ s, ∀ a : Fin k, ∀ i,
      P i (f e,a) = if e ∈ s.erase e₀ ∧ (f e,a) = i then 1 else 0 := by
  intro e he a i
  by_cases hn : e = e₀
  · subst e
    simpa using hlose a i
  · simpa [mem_erase, hn, he] using hkeep e (mem_erase.mpr ⟨hn, he⟩) a i

theorem path_stage (m k j : ℕ) (hj : j ≤ m) (t : ℝ) (ht : 0 < t) (ht' : t < 1) :
    let b := blocks m k j
    let A := state m k j t
    (∃ P Q, Best k b A P ∧ Best k b Aᵀ Q) ∧
      (∀ P Q, Best k b A P → Best k b Aᵀ Q → P * A * Q = state m k (j+1) t) := by
  dsimp only
  have hw (e : Edge m) : 0 < (weights t e)^2 := by
    cases e <;> simp [weights, pow_pos ht]
  have hgap : t^2 < 1 := by nlinarith [mul_pos ht (sub_pos.mpr ht')]
  have ha := live_anchor (m := m) (j := j) (by omega)
  have haR : anchor ∈ rowKeep hj := mem_erase.mpr ⟨by simp [anchor, rowLose], ha⟩
  have haC : anchor ∈ colKeep hj := mem_erase.mpr ⟨by simp [anchor, colLose], ha⟩
  have hinsR : insert (rowLose hj) (rowKeep hj) = live m j :=
    Finset.insert_erase (rowLose_live hj)
  have hinsC : insert (colLose hj) (colKeep hj) = live m j :=
    Finset.insert_erase (colLose_live hj)
  have hR := best_matching (k := k) (b := siteBlock j) (rowKeep hj) anchor (rowLose hj)
      src dst (weights t) (src_injective m) (dst_injective m)
      haR (by simp [rowKeep]) ((row_competition hj _ (rowLose_live hj)).mpr rfl).symm
      (rowKeep_uniq hj) (fun e _ => hw e) (by simpa [anchor, rowLose, weights] using hgap)
  have hC := best_matching (k := k) (b := siteBlock j) (colKeep hj) anchor (colLose hj)
      dst src (weights t) (dst_injective m) (src_injective m)
      haC (by simp [colKeep]) ((col_competition hj _ (colLose_live hj)).mpr rfl).symm
      (colKeep_uniq hj) (fun e _ => hw e) (by simpa [anchor, colLose, weights] using hgap)
  rw [hinsR] at hR
  rw [hinsC] at hC
  have htA : (state m k j t)ᵀ = matching k (live m j) dst src (weights t) :=
    matching_transpose _ _ _ _
  refine ⟨⟨pick k ((rowKeep hj).image src), pick k ((colKeep hj).image dst), hR.1, ?_⟩, ?_⟩
  · rw [htA]
    exact hC.1
  · intro P Q hP hQ
    rw [htA] at hQ
    have hP' := hR.2 P hP
    have hQ' := hC.2 Q hQ
    have hPL := keep_column_action P hP'.1 hP'.2
    have hQL := keep_column_action Q hQ'.1 hQ'.2
    have hLeft : P * state m k j t = matching k (rowKeep hj) src dst (weights t) :=
      mul_matching_left (live m j) (rowKeep hj) src dst (weights t) P
        (Finset.erase_subset _ _) hPL
    calc
      P * state m k j t * Q = matching k (rowKeep hj) src dst (weights t) * Q :=
        congrArg (fun C : Square (Index m k) => C * Q) hLeft
      _ = matching k (rowKeep hj ∩ colKeep hj) src dst (weights t) := by
        refine mul_matching_right (rowKeep hj) (rowKeep hj ∩ colKeep hj) src dst
          (weights t) Q hQ.1.symmetric Finset.inter_subset_left ?_
        intro e he a i
        have h₁ := (Finset.mem_erase.mp he).2
        simpa [colKeep, mem_inter, he] using hQL e h₁ a i
      _ = state m k (j+1) t :=
        congrArg (fun s => matching k s src dst (weights t)) (keep_intersection hj)

theorem greedy_suffix (m k : ℕ) (t : ℝ) (ht : 0 < t) (ht' : t < 1)
    (n j : ℕ) (hj : j+n = m+1) (B : Square (Index m k)) :
    Greedy k (blocks m k) j n (state m k j t) B ↔ B = anchorMatrix m k t := by
  induction n generalizing j B with
  | zero =>
    have h : j = m+1 := by omega
    subst j
    rw [Greedy, state, live_end, anchorMatrix]
  | succ n ih =>
    have hh : j ≤ m := by omega
    have he : j+1+n = m+1 := by omega
    have hd := state_no_diag (k := k) hh t
    have ho : offPart (blocks m k j) (state m k j t) = state m k j t := by
      simp [offPart, hd]
    simp only [Greedy, ho, hd, zero_add]
    have hAA := path_stage m k j hh t ht ht'
    constructor
    · rintro ⟨P, Q, T, hP, hQ, hT, hb⟩
      rw [hAA.2 P Q hP hQ] at hT
      exact hb.trans ((ih (j+1) he T).mp hT)
    · intro hB
      obtain ⟨P,Q,hP,hQ⟩ := hAA.1
      refine ⟨P,Q,B,hP,hQ,?_,rfl⟩
      rw [hAA.2 P Q hP hQ]
      exact (ih (j+1) he B).mpr hB

end

end HSSApprox
