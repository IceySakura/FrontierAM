import Theory.GridVariance
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open MeasureTheory Set
open scoped ENNReal BigOperators

namespace Cubature.Grid

theorem completeBlock_mesh {b d t a : ℕ} (hb : 1 < b) (hd : 0 < d) (ht : t ≤ a) :
    ((b^a : ℕ) : ℝ) ^ (1 / (d : ℝ)) ≤
      (b : ℝ) ^ (1 + (t : ℝ) / (d : ℝ)) * ((b^((a - t)/d) : ℕ) : ℝ) := by
  let k := (a-t)/d
  have hk : (a-t) % d + d*k = a-t := Nat.mod_add_div (a-t) d
  have hNat : a ≤ (k+1)*d+t := by
    calc
      a = (a-t)+t := (Nat.sub_add_cancel ht).symm
      _ = (a-t)%d + d*k+t := by rw [hk]
      _ ≤ (k+1)*d+t := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm k d]
        have hlt := Nat.mod_lt (a-t) hd
        omega
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hbR : (1 : ℝ) ≤ b := by exact_mod_cast hb.le
  have hbp : (0 : ℝ) < b := by linarith
  have hr : (a : ℝ) ≤ ((k : ℝ)+1)*(d : ℝ)+(t : ℝ) := by exact_mod_cast hNat
  have he : (a : ℝ)*(1/(d : ℝ)) ≤ (1+(t : ℝ)/(d : ℝ))+(k : ℝ) := by
    rw [mul_one_div]
    apply (div_le_iff₀ hdR).mpr
    rw [add_mul, add_mul, div_mul_cancel₀ _ hdR.ne']
    linarith
  change ((b^a : ℕ) : ℝ) ^ (1 / (d : ℝ)) ≤ _ * ((b^k : ℕ) : ℝ)
  rw [Nat.cast_pow, Nat.cast_pow, ← Real.rpow_natCast_mul hbp.le,
    ← Real.rpow_natCast (b : ℝ) k, ← Real.rpow_add hbp]
  exact Real.rpow_le_rpow_of_exponent_le hbR he

section Rate

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem edgeVariation_nonneg {p : Coord ι → ℝ} (hp : MonotoneOn p (closedCube ι)) :
    0 ≤ edgeVariation p := by
  unfold edgeVariation
  apply Finset.sum_nonneg
  intro i _
  have h0 : face i 0 ∈ closedCube ι := face_in_closed le_rfl zero_le_one
  have h1 : face i 1 ∈ closedCube ι := face_in_closed zero_le_one le_rfl
  simpa [face_one] using sub_nonneg.mpr (hp h0 h1 (face_mono zero_le_one))

theorem stable_balanced_budget_rate {S : Type*} [MeasurableSpace S]
    (μ : Measure S) {N m budget : ℕ} (nodes : S → Fin N → Coord ι)
    (hN : 0 < N) (hm : 0 < m) (hbudget : N ≤ budget)
    {Γ M K countFactor meshFactor : ℝ}
    (hcount : (budget : ℝ) ≤ countFactor*(N : ℝ))
    (hmesh : (budget : ℝ) ^ (1/(Fintype.card ι : ℝ)) ≤ meshFactor*(m : ℝ))
    (hΓ : 0 ≤ Γ) (hbal : BalancesGrid μ nodes m) (hstab : L2Stable μ nodes Γ)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) (hM : 0 ≤ M) (hK : 0 ≤ K)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (ht : (uniformCube ι).real (Metric.cthickening (1/(m : ℝ)) (frontier A)) ≤ K/(m : ℝ)) :
    MemLp (sampleError nodes (A.indicator (fun x => p x-q x))) 2 μ ∧
      meanSquareError μ nodes (A.indicator (fun x => p x-q x)) ≤
        (Γ*countFactor*meshFactor)*(4*M^2*K+2*M*(edgeVariation p+edgeVariation q)) /
          (budget : ℝ) ^ (1 + 1/(Fintype.card ι : ℝ)) := by
  obtain ⟨hi,hv⟩ := stable_balanced_grid_bound μ nodes hm hΓ hbal hstab hA hg hp hq hp' hq'
    hM hbound ht
  refine ⟨hi,hv.trans ?_⟩
  have hBR : (0 : ℝ) < budget := by exact_mod_cast hN.trans_le hbudget
  let u := (budget : ℝ) ^ (1+1/(Fintype.card ι : ℝ))
  have hu : 0 < u := Real.rpow_pos_of_pos hBR _
  have hs : u ≤ (countFactor*meshFactor)*((N : ℝ) * (m : ℝ)) := by
    dsimp [u]
    rw [Real.rpow_add hBR, Real.rpow_one]
    have hh := mul_le_mul hcount hmesh (Real.rpow_nonneg hBR.le _)
      (hBR.le.trans hcount)
    convert hh using 1 <;> ring
  let C := 4*M^2*K+2*M*(edgeVariation p+edgeVariation q)
  have hn : 0 ≤ Γ*C := by
    dsimp [C]
    have ep := edgeVariation_nonneg hp
    have eq := edgeVariation_nonneg hq
    positivity
  have hnm : 0 < (N : ℝ)*(m : ℝ) := by positivity
  calc
    (Γ/(N : ℝ))*(C/(m : ℝ)) = (Γ*C)/((N : ℝ)*(m : ℝ)) := by ring
    _ ≤ (Γ*C)*(countFactor*meshFactor)/u := by
      rw [div_le_div_iff₀ hnm hu]
      calc
        _ ≤ (Γ*C)*((countFactor*meshFactor)*((N : ℝ)*(m : ℝ))) :=
          mul_le_mul_of_nonneg_left hs hn
        _ = _ := by ring
    _ = _ := by dsimp [u,C]; ring

def blockMesh (b a t d : ℕ) : ℕ := b^((a-t)/d)

theorem complete_block_budget_bound {S : Type*} [MeasurableSpace S] (μ : Measure S)
    {b a t budget : ℕ} (nodes : S → Fin (b^a) → Coord ι)
    (hb : 1 < b) (hd : 0 < Fintype.card ι) (ht : t ≤ a)
    (hsize : b^a ≤ budget) (hround : budget ≤ b*(b^a)) {Γ M K : ℝ}
    (hΓ : 0 ≤ Γ)
    (hbal : BalancesGrid μ nodes (blockMesh b a t (Fintype.card ι)))
    (hstab : L2Stable μ nodes Γ)
    {A : Set (Coord ι)} (hA : MeasurableSet A) {p q : Coord ι → ℝ}
    (hg : AEStronglyMeasurable (fun x => p x-q x) (uniformCube ι))
    (hp : MonotoneOn p (closedCube ι)) (hq : MonotoneOn q (closedCube ι))
    (hp' : UpperFaceDominates p) (hq' : UpperFaceDominates q) (hM : 0 ≤ M) (hK : 0 ≤ K)
    (hbound : ∀ x ∈ closedCube ι, |p x-q x| ≤ M)
    (htube : (uniformCube ι).real
      (Metric.cthickening (1/(blockMesh b a t (Fintype.card ι) : ℝ)) (frontier A)) ≤
        K/(blockMesh b a t (Fintype.card ι) : ℝ)) :
    MemLp (sampleError nodes (A.indicator (fun x => p x-q x))) 2 μ ∧
      meanSquareError μ nodes (A.indicator (fun x => p x-q x)) ≤
        (Γ*(b : ℝ)*(b : ℝ) ^ (1+((t : ℝ)+1)/(Fintype.card ι : ℝ))) *
          (4*M^2*K+2*M*(edgeVariation p+edgeVariation q)) /
            (budget : ℝ) ^ (1 + 1/(Fintype.card ι : ℝ)) := by
  have hpos : 0 < b := by omega
  have hNr : 0 < b^a := pow_pos hpos _
  have hBm : 0 < blockMesh b a t (Fintype.card ι) := pow_pos hpos _
  have hbr : (0 : ℝ) < b := by exact_mod_cast hpos
  have hct : (budget : ℝ) ≤ (b : ℝ)*((b^a : ℕ) : ℝ) := by exact_mod_cast hround
  let d := (Fintype.card ι : ℝ)
  have hdR : 0 < d := by dsimp [d]; exact_mod_cast hd
  have hmesh : (budget : ℝ)^ (1/d) ≤
      (b : ℝ) ^ (1+((t : ℝ)+1)/d) * (blockMesh b a t (Fintype.card ι) : ℝ) := by
    calc
      _ ≤ ((b : ℝ) * ((b^a : ℕ) : ℝ)) ^ (1/d) :=
        Real.rpow_le_rpow (by positivity) hct (by positivity)
      _ = (b : ℝ)^(1/d) * (((b^a : ℕ) : ℝ)^(1/d)) :=
        Real.mul_rpow hbr.le (by positivity)
      _ ≤ (b : ℝ)^(1/d) * ((b : ℝ)^(1+(t : ℝ)/d) *
          (blockMesh b a t (Fintype.card ι) : ℝ)) :=
        mul_le_mul_of_nonneg_left (completeBlock_mesh hb hd ht) (by positivity)
      _ = _ := by
        rw [← mul_assoc, ← Real.rpow_add hbr]
        congr 2
        rw [add_div]
        ring
  exact stable_balanced_budget_rate μ nodes hNr hBm hsize hct hmesh hΓ hbal hstab
    hA hg hp hq hp' hq' hM hK hbound htube

end Rate

end Cubature.Grid
