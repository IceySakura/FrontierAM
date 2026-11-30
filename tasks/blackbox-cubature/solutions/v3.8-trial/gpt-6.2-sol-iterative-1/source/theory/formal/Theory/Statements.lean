import Theory.Certified
import Theory.Residual
import Theory.Selection
import Theory.Truncation
import Theory.Factory
import Theory.Pascal
import Theory.Cells
import Theory.Coverage
import Theory.Collisions

namespace Cubature

open MeasureTheory ProbabilityTheory
open scoped ENNReal BigOperators

theorem r1_final {Ω : Type*} [MeasurableSpace Ω] {m : ℕ}
    {μ : Measure Ω} [IsProbabilityMeasure μ] (hm : 2 ≤ m)
    (y : Fin m → Ω → ℝ) (hMeas : ∀ j, Measurable (y j))
    (hi : ∀ j, Integrable (y j) μ) (hs : ∀ j, Integrable (fun x => (y j x)^2) μ)
    (T floor target truncated : ℝ) (hf : 0 ≤ floor)
    (hZ : (∫ x, blockMean y x ∂μ) = truncated)
    (hS : Integrable (fun x => (blockMean y x-truncated)^2) μ)
    (W : HaarLaw μ m (withinVariance μ y) (fun x => blockMean y x-truncated)) :
    ((∫ w, (auditedAnswer y T floor w-target)^2 ∂μ.prod μ) ≤
      auditBudget m (withinVariance μ y) floor target truncated) ∧
    ∀ t : ℝ, 0 < t →
      (μ.prod μ).real {w | t ≤ |auditedAnswer y T floor w-target|} ≤
        auditBudget m (withinVariance μ y) floor target truncated / t^2 ∧
      (μ.prod μ).real {w | auditedAnswer y T floor w = T ∧ t ≤ |T-target|} ≤
        auditBudget m (withinVariance μ y) floor target truncated / t^2 := by
  sorry

theorem r1_tail {X : Type*} [MeasurableSpace X] {μ : Measure X} [IsProbabilityMeasure μ]
    (S : Set X) (hS : MeasurableSet S) (f : X → ℝ)
    (hf : Integrable f μ) (hF : Integrable (fun x => (f x-(∫ a, f a ∂μ))^2) μ)
    (hpos : 0 < μ.real S) (hlt : μ.real S < 1) :
    (((∫ x in S, f x ∂μ) / μ.real S) - (∫ x, f x ∂μ))^2 ≤
      ((1-μ.real S) / μ.real S) * (∫ x, (f x-(∫ a, f a ∂μ))^2 ∂μ) := by
  sorry

theorem r1_paired_calibration {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] (f q : X → ℝ)
    (hf : MemLp f 2 μ) (hr : MemLp (fun x => f x-q x) 2 μ)
    (hD : MemLp (fun x : X × X => pairedLoss f q x.1 x.2) 2 (μ.prod μ))
    (Q : ℝ) (hQ : 0 ≤ Q) (hq : ∀ a b, |q a-q b| ≤ Q) :
    ((∫ x : X × X, pairedLoss f q x.1 x.2 ∂μ.prod μ) =
      variance (fun x => f x-q x) μ - variance f μ) ∧
    variance (fun x : X × X => pairedLoss f q x.1 x.2) (μ.prod μ) ≤
      Q^4/2 + 4*Q^2*variance f μ := by
  sorry

theorem r1_selection_probability {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] {m : ℕ} (hm : 0 < m) (D : X → ℝ)
    (hD : MemLp D 2 μ) (v₀ v₁ t M : ℝ) (ht : 0 < t)
    (hmean : (∫ x, D x ∂μ) = v₁-v₀)
    (hvar : variance D μ ≤ M) :
    (Measure.pi (fun _ : Fin m => μ)).real
        {x : Fin m → X |
          t ≤ varianceChoice v₀ v₁ ((∑ i, D (x i))/(m : ℝ))-min v₀ v₁} ≤ M/((m : ℝ)*t^2) := by
  sorry

theorem r1_pascal_block (R : Type*) [CommRing R] (a c : ℕ) :
    (pascalBlock R a c).det = 1 := by
  sorry

theorem r1_prefix_pairs {P C : Type*} [Fintype P] [DecidableEq C]
    (code : P → C) (b : ℕ)
    (h : ∀ i : P, (Finset.univ.filter (fun j => code j = code i)).card = b) :
    (∑ i : P, ∑ j : P, if code j = code i then (1 : ℝ) else 0) =
      (Fintype.card P : ℝ) * (b : ℝ) := by
  sorry

theorem r1_three_gain {I : Type*} [Fintype I]
    (m l : ℕ) (n : ℝ) (hn : n ≠ 0)
    (a₀ a₁ b₀ b₁ c₀ c₁ : I → ℝ)
    (h000 : (∑ i, a₀ i*b₀ i*c₀ i) / n = prefixPairs m l)
    (h100 : (∑ i, a₁ i*b₀ i*c₀ i) / n = prefixPairs m (l+1))
    (h010 : (∑ i, a₀ i*b₁ i*c₀ i) / n = prefixPairs m (l+1))
    (h001 : (∑ i, a₀ i*b₀ i*c₁ i) / n = prefixPairs m (l+1))
    (h110 : (∑ i, a₁ i*b₁ i*c₀ i) / n = prefixPairs m (l+2))
    (h101 : (∑ i, a₁ i*b₀ i*c₁ i) / n = prefixPairs m (l+2))
    (h011 : (∑ i, a₀ i*b₁ i*c₁ i) / n = prefixPairs m (l+2))
    (h111 : (∑ i, a₁ i*b₁ i*c₁ i) / n = prefixPairs m (l+3)) :
    (∑ i, (2*a₁ i-a₀ i)*(2*b₁ i-b₀ i)*(2*c₁ i-c₀ i)) / n =
      localGain m 3 l := by
  sorry

theorem r1_smooth_cells {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (L : ℝ) (hL : 0 ≤ L)
    (h : ∀ x y, |f x-f y| ≤ L) :
    variance f μ ≤ L^2/2 := by
  sorry

theorem r1_jump_cells {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (S : Set X) (hS : MeasurableSet S)
    (L A : ℝ) (hL : 0 ≤ L) (hA : 0 ≤ A)
    (h : ∀ x y, |f x-f y| ≤ L + S.indicator (fun _ => A) x) :
    variance f μ ≤ L^2+A^2*μ.real S := by
  sorry

theorem r1_observable_radius {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ]
    (T floor target truncated n v W scale t e : ℝ)
    (hn : 0 < n) (hv : 0 ≤ v) (hscale : 0 < scale) (ht : 0 < t) (he : 0 < e)
    {m : ℕ} (hm : 2 ≤ m) (center spread : Ω → ℝ)
    (hfloor : 0 ≤ floor) (hspread : ∀ x, 0 ≤ spread x)
    (hc₂ : Integrable (fun x => (center x-truncated)^2) μ)
    (hs₂ : Integrable (fun x => (spread x-v)^2) μ)
    (hc : (∫ x, (center x-truncated)^2 ∂μ) ≤ 4*v/n)
    (H : HaarLaw μ m W (fun x => spread x-v)) :
    μ.real {x |
      auditRadius n floor (spread x) + |truncated-target| +
        scale * Real.sqrt (spread x+t+e) <
      |projectAnswer T (center x) (auditRadius n floor (spread x))-target|} ≤
      4/(n*scale^2) + (4*W)/((m : ℝ)*t^2) := by
  sorry

theorem r1_projection_cell {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] {f : X → ℝ}
    (hf : MemLp f 2 μ) (D : X → X → ℝ) (L : ℝ)
    (hD : Integrable (fun x : X × X => (D x.1 x.2)^2) (μ.prod μ))
    (h : ∀ x y, |f x-f y| ≤ L*D x y) :
    variance f μ ≤ (L^2/2)*(∫ x : X × X, (D x.1 x.2)^2 ∂μ.prod μ) := by
  sorry

theorem r1_projection_trace {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} {k d : ℕ} (A : Fin k → Fin d → ℝ)
    (delta : Fin d → Ω → ℝ) (v : Fin d → ℝ)
    (hI : ∀ j l, Integrable (fun x => delta j x * delta l x) μ)
    (h : ∀ j l, (∫ x, delta j x * delta l x ∂μ) =
      if j = l then 2*v j else 0) :
    (∫ x, (∑ i, (∑ j, A i j * delta j x)^2) ∂μ) =
      2 * ∑ j, (v j * ∑ i, (A i j)^2) := by
  sorry

theorem r2_amplified_route {X : Type*} [MeasurableSpace X]
    {μ : Measure X} [IsProbabilityMeasure μ] (m : ℕ)
    (E : Set X) [DecidablePred (· ∈ E)] (hE : MeasurableSet E) (B : X → ℝ)
    (a p : ℝ) (ha : 1/2 ≤ a) (hp : 0 < p) (hpu : p ≤ 1/100)
    (hB : ∀ x, -5 ≤ B x ∧ B x ≤ 8) :
    (Measure.pi (fun _ : Fin m => μ))
      {v : Fin m → X | ∀ i, B (v i)+(if v i ∈ E then a/p else 0) ≤ 25} =
        (1-μ E)^m := by
  sorry

theorem r2_gate {X : Type*} (B : X → ℝ) (E : Set X) [DecidablePred (· ∈ E)]
    (a p β : ℝ) (ha : 1/2 ≤ a) (hp : 0 < p) (hpu : p ≤ 1/100)
    (hβ : 1 ≤ β ∧ β ≤ 2) (hB : ∀ x, |B x - β| ≤ 6) :
    (∀ x, let y := B x + (if x ∈ E then a/p else 0);
      -5 ≤ y ∧ (y ≤ 8 ∨ 45 ≤ y) ∧ ((4499/100 : ℝ) ≤ y ↔ x ∈ E)) ∧
    ∀ x z, x ∈ E → z ∈ E →
      |(B x + a/p) - (B z + a/p)| ≤ 12 := by
  sorry

theorem r2_amplified_bracket {Z : Type*} [PseudoMetricSpace Z]
    (B : Z → ℝ) (hB : ∀ x y, |B x-B y| ≤ 4*dist x y)
    (xIn xOut : Z) (A : ℝ) :
    |(B xIn + A - B xOut)-A| ≤ 4 * dist xIn xOut := by
  sorry

theorem r3_binary_route {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] (m : ℕ) (E : Set X) (hE : MeasurableSet E) :
    (Measure.pi (fun _ : Fin m => μ))
      ({xs : Fin m → X | (∀ i, xs i ∉ E) ∨ (∀ i, xs i ∈ E)}) ≤
        (1 - μ E) ^ m + (μ E) ^ m := by
  sorry

theorem r3_line_expectation {X : Type*} [MeasurableSpace X] {μ : Measure X}
    {J : Set X} (hJ : MeasurableSet J) {f g : X → ℝ}
    (hf : Integrable f μ) (hg : Integrable g μ)
    {w₀ w₁ : ℝ} (h₀ : w₀ ≠ 0) (h₁ : w₁ ≠ 0) :
    (∫ x, g x ∂μ) + w₀ * ((∫ x in J, f x-g x ∂μ)/w₀) +
      w₁ * ((∫ x in Jᶜ, f x-g x ∂μ)/w₁) = (∫ x, f x ∂μ) := by
  sorry

theorem r3_line_variance {X : Type*} [MeasurableSpace X] {μ : Measure X}
    [IsProbabilityMeasure μ] (inner outer : X → ℝ) (A b constant : ℝ)
    (hi : MemLp inner 2 μ) (ho : MemLp outer 2 μ)
    (h_indep : IndepFun inner outer μ) (hmi : Measurable inner) (hmo : Measurable outer)
    (hbin : ∀ᵐ x ∂μ, 0 ≤ inner x ∧ inner x ≤ 1)
    (hdisc : ∀ᵐ x ∂μ, outer x = 0 ∨ outer x = 1 ∨ outer x = -1) :
    variance (fun x => A * (constant + b*inner x+(1-b)*outer x)) μ ≤
      A^2 * (b^2/4+(1-b)^2*(μ.real {x | outer x ≠ 0})) := by
  sorry

end Cubature
