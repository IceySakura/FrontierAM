import Theory.Common

/-!
# Proofs

Every statement of `Theory/Statements.lean`, repeated with the same name and type, with a complete proof.
The reusable lemmas come from `Theory/Common.lean`; `Theory.Statements` is not imported.
-/

open MeasureTheory ProbabilityTheory

namespace Cubature

/-- Helper: a bracket of width `(hi - lo) / 2 ^ nb` (with `lo ≤ hi`) is mapped by a 1-Lipschitz path
to two points at distance at most `(hi - lo) / 2 ^ nb`. -/
theorem dist_le_of_bisect_gap {α : Type*} [PseudoMetricSpace α] {c : ℝ → α} (hc : LipschitzWith 1 c)
    {a b lo hi : ℝ} {nb : ℕ} (hlohi : 0 ≤ hi - lo) (h3 : b - a = (hi - lo) / 2 ^ nb) :
    dist (c b) (c a) ≤ (hi - lo) / 2 ^ nb := by
  have hba : 0 ≤ b - a := by
    rw [h3]
    positivity
  calc dist (c b) (c a) ≤ ((1 : NNReal) : ℝ) * dist b a := hc.dist_le_mul b a
    _ = (hi - lo) / 2 ^ nb := by rw [NNReal.coe_one, one_mul, Real.dist_eq, abs_of_nonneg hba, h3]

/-- Pointwise inequality used to combine three error components: `(x+y+z)² ≤ 3(x²+y²+z²)`. -/
theorem sq_add3_le (x y z : ℝ) : (x + y + z) ^ 2 ≤ 3 * (x ^ 2 + y ^ 2 + z ^ 2) := by
  nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (x - z)]

/-- Helper: on a probability space, if `∫ eB² ≤ VB`, `∫ eA² ≤ VA` and `|r| ≤ ε` pointwise, then
`∫ (eB + J eA + r)² ≤ 3 (VB + J² VA + ε²)`. -/
theorem integral_sq_add3_le {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {eB eA r : Ω → ℝ} {J VB VA ε : ℝ} (heB : MemLp eB 2 P) (heA : MemLp eA 2 P)
    (hVB : ∫ ω, eB ω ^ 2 ∂P ≤ VB) (hVA : ∫ ω, eA ω ^ 2 ∂P ≤ VA) (hr : ∀ ω, |r ω| ≤ ε) :
    ∫ ω, (eB ω + J * eA ω + r ω) ^ 2 ∂P ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2) := by
  have hpt : ∀ ω, (eB ω + J * eA ω + r ω) ^ 2
      ≤ 3 * (eB ω ^ 2 + J ^ 2 * eA ω ^ 2 + ε ^ 2) := by
    intro ω
    have h1 := sq_add3_le (eB ω) (J * eA ω) (r ω)
    have h2 : r ω ^ 2 ≤ ε ^ 2 := sq_le_sq' (abs_le.1 (hr ω)).1 (abs_le.1 (hr ω)).2
    calc (eB ω + J * eA ω + r ω) ^ 2 ≤ 3 * (eB ω ^ 2 + (J * eA ω) ^ 2 + r ω ^ 2) := h1
      _ ≤ 3 * (eB ω ^ 2 + J ^ 2 * eA ω ^ 2 + ε ^ 2) := by
        rw [mul_pow]
        gcongr
  have hiB := heB.integrable_sq
  have hiA := heA.integrable_sq
  have hi1 : Integrable (fun ω => eB ω ^ 2 + J ^ 2 * eA ω ^ 2) P := hiB.add (hiA.const_mul _)
  have hi2 : Integrable (fun ω => 3 * (eB ω ^ 2 + J ^ 2 * eA ω ^ 2 + ε ^ 2)) P :=
    (hi1.add (integrable_const _)).const_mul _
  calc ∫ ω, (eB ω + J * eA ω + r ω) ^ 2 ∂P
      ≤ ∫ ω, 3 * (eB ω ^ 2 + J ^ 2 * eA ω ^ 2 + ε ^ 2) ∂P :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => sq_nonneg _) hi2
          (Filter.Eventually.of_forall hpt)
    _ = 3 * (∫ ω, eB ω ^ 2 ∂P + J ^ 2 * ∫ ω, eA ω ^ 2 ∂P + ε ^ 2) := by
        rw [integral_const_mul, integral_add hi1 (integrable_const _),
          integral_add hiB (hiA.const_mul _), integral_const_mul, integral_const]
        simp
    _ ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2) := by
        gcongr

/-- **R1 (identification, all rare-jump classes; also used by R2–R4).**
For `f = B + J·1_A` with `|B - β0| ≤ 6`, `B` 4-Lipschitz and `J ≥ 50` (these are the background
class `𝔅_d` and the jump sizes `a/p ≥ 50` of H3t, C1t, C5), and `p ≤ γ(A)`:
(i) `n` independent probes from `γ` all miss `A` with probability at most `exp(-p n)`;
(ii) for every reference level `m` with `|m - β0| ≤ 6` (e.g. the probe median when fewer than half the
probes hit), the threshold rule `f x > m + 37` is exactly the membership `x ∈ A`;
(iii) the jump estimate `f x - f y` from a pair `x ∈ A`, `y ∉ A` has error at most `4 · dist x y`;
(iv) after `nb` bisection steps for the predicate `· ∈ A` on a bracket `[lo, hi]` along a segment
`s ↦ c s` that is 1-Lipschitz in `s`, the final pair `(c a, c b)` straddles the boundary and gives a jump
estimate with error at most `4 (hi - lo) / 2^nb`. -/
theorem R1_identification {α : Type*} [MeasurableSpace α] [PseudoMetricSpace α]
    (γ : Measure α) [IsProbabilityMeasure γ]
    (B : α → ℝ) (A : Set α) (hA : MeasurableSet A) (β0 J p : ℝ)
    (hB : ∀ z, |B z - β0| ≤ 6) (hLip : LipschitzWith 4 B) (hJ : 50 ≤ J)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hpA : ENNReal.ofReal p ≤ γ A) :
    let f : α → ℝ := fun z => B z + A.indicator (fun _ => J) z
    (∀ n : ℕ, Measure.pi (fun _ : Fin n => γ) {x | ∀ i, x i ∉ A}
        ≤ ENNReal.ofReal (Real.exp (-(p * n)))) ∧
    (∀ m : ℝ, |m - β0| ≤ 6 → ∀ x, (m + 37 < f x ↔ x ∈ A)) ∧
    (∀ x y, x ∈ A → y ∉ A → |(f x - f y) - J| ≤ 4 * dist x y) ∧
    (∀ (c : ℝ → α) (nb : ℕ) (lo hi : ℝ), LipschitzWith 1 c → lo ≤ hi →
        c lo ∉ A → c hi ∈ A →
        c (bisect (fun s => c s ∈ A) nb (lo, hi)).2 ∈ A ∧
        c (bisect (fun s => c s ∈ A) nb (lo, hi)).1 ∉ A ∧
        |(f (c (bisect (fun s => c s ∈ A) nb (lo, hi)).2)
            - f (c (bisect (fun s => c s ∈ A) nb (lo, hi)).1)) - J|
          ≤ 4 * ((hi - lo) / 2 ^ nb)) := by
  intro f
  have hf : ∀ z, f z = B z + A.indicator (fun _ => J) z := fun _ => rfl
  refine ⟨fun n => probes_all_miss_exp γ hA hp0 hp1 hpA n,
    fun m hm x => threshold_classify hf hB hm hJ x, fun x y hx hy => ?_, ?_⟩
  · have h := jump_estimate hLip hf hx hy
    simpa using h
  · intro c nb lo hi hc hle hlo hhi
    obtain ⟨h1, h2, h3, -, -⟩ := bisect_invariant (P := fun s => c s ∈ A) nb hlo hhi hle
    set a := (bisect (fun s => c s ∈ A) nb (lo, hi)).1 with ha
    set b := (bisect (fun s => c s ∈ A) nb (lo, hi)).2 with hb
    refine ⟨h2, h1, ?_⟩
    have hj := jump_estimate hLip hf h2 h1
    have hd : dist (c b) (c a) ≤ (hi - lo) / 2 ^ nb :=
      dist_le_of_bisect_gap hc (sub_nonneg.2 hle) h3
    calc _ ≤ ((4 : NNReal) : ℝ) * dist (c b) (c a) := hj
      _ ≤ 4 * ((hi - lo) / 2 ^ nb) := by
        rw [NNReal.coe_ofNat]
        exact mul_le_mul_of_nonneg_left hd (by norm_num)

/-- **R2 (rare-jump branch with the B–J split and a defensive mixture; families H3t, C1t).**
Let `φ` be the density of `γ` and `q ≥ 0` the fitted proposal density with respect to a base measure `ν`,
`m = α0 φ + (1-α0) q` the mixture density (`0 < α0 ≤ 1`), and `p = ∫_A φ dν`. Then:
(i) the importance weight `φ/m` is at most `1/α0`;
(ii) the weighted indicator `Y = 1_A φ/m` has second moment `∫ Y² m dν ≤ p/α0`;
(iii) the mean of `n` independent replicates of a square-integrable `h` with mean `p` and variance at
most `p/α0 - p²` (the case `h = Y` under the mixture law `μ`) has mean squared error at most
`(p/α0 - p²)/n`;
(iv) combination: on a probability space, if the background error `eB` and the probability error `eA`
satisfy `∫ eB² ≤ VB`, `∫ eA² ≤ VA` and the remainder `r = (Ĵ - J)·P̂` satisfies `|r| ≤ ε`, then the
error `eB + J eA + r` of `Î = Ê_B + Ĵ P̂` has mean squared error at most `3 (VB + J² VA + ε²)`;
(v) with detection failure on an event of probability at most `δ` on which the fallback has conditional
mean squared error at most `W`, the overall mean squared error is at most `3 (VB + J² VA + ε²) + δ W`. -/
theorem R2_rare_split {β : Type*} [MeasurableSpace β] (ν : Measure β)
    (φ q : β → ℝ) (A : Set β) (α0 p : ℝ)
    (hφ : ∀ x, 0 ≤ φ x) (hq : ∀ x, 0 ≤ q x) (hα0 : 0 < α0) (hα1 : α0 ≤ 1)
    (hint : Integrable (fun x => (A.indicator (fun _ => (1 : ℝ)) x) ^ 2 * φ x) ν)
    (hp : ∫ x, (A.indicator (fun _ => (1 : ℝ)) x) ^ 2 * φ x ∂ν = p) :
    (∀ x, φ x / (α0 * φ x + (1 - α0) * q x) ≤ 1 / α0) ∧
    (∫ x, (A.indicator (fun _ => (1 : ℝ)) x * φ x / (α0 * φ x + (1 - α0) * q x)) ^ 2
        * (α0 * φ x + (1 - α0) * q x) ∂ν ≤ p / α0) ∧
    (∀ (μ : Measure β) [IsProbabilityMeasure μ] (h : β → ℝ) (n : ℕ), 0 < n →
        MemLp h 2 μ → ∫ y, h y ∂μ = p → variance h μ ≤ p / α0 - p ^ 2 →
        ∫ x, ((∑ i, h (x i)) / n - p) ^ 2 ∂(Measure.pi fun _ : Fin n => μ) ≤ (p / α0 - p ^ 2) / n) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
        (eB eA r : Ω → ℝ) (J VB VA ε : ℝ),
        MemLp eB 2 P → MemLp eA 2 P → MemLp r 2 P →
        ∫ ω, eB ω ^ 2 ∂P ≤ VB → ∫ ω, eA ω ^ 2 ∂P ≤ VA → (∀ ω, |r ω| ≤ ε) →
        ∫ ω, (eB ω + J * eA ω + r ω) ^ 2 ∂P ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2)) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (e : Ω → ℝ) (G : Set Ω) (V W δ : ℝ),
        MeasurableSet G → 0 ≤ W → ∫ ω in G, e ω ^ 2 ∂P ≤ V →
        ∫ ω in Gᶜ, e ω ^ 2 ∂P ≤ W * (P Gᶜ).toReal → (P Gᶜ).toReal ≤ δ →
        ∫ ω, e ω ^ 2 ∂P ≤ V + δ * W) := by
  refine ⟨fun x => mixture_weight_le (hφ x) (hq x) hα0 hα1, ?_, ?_, ?_, ?_⟩
  · have h := mixture_second_moment_le ν hφ hq hα0 hα1
      (m := fun x => α0 * φ x + (1 - α0) * q x) (g := A.indicator (fun _ => (1 : ℝ)))
      (fun _ => rfl) hint
    rw [hp] at h
    calc _ ≤ 1 / α0 * p := h
      _ = p / α0 := by ring
  · intro μ _ h n hn hh hmean hvar
    exact mse_mean_iid_le μ hn hh hmean hvar
  · intro Ω _ P _ eB eA r J VB VA ε heB heA _ hVB hVA hr
    exact integral_sq_add3_le heB heA hVB hVA hr
  · intro Ω _ P e G V W δ hG hW hgood hbad hδ
    exact mse_two_stage hG hW hgood hbad hδ

/-- **R3 (open rare set, pre-integration along `θ̂`; family C5).**
(i) Monotonicity criterion: for a graph set `A = {x : x₁ > h(v)}` written along a line as
`t ↦ x₁(t) - h(v(t))`, if the line direction has `θ₁ ≥ κ |θ_v|` with `κ > L` where `L` is a Lipschitz
constant of `h` (`L = 7` in the class C5), then `t ↦ x₁(t) - h(v(t))` is strictly increasing, so each line
meets `A` in a half-line `(t*, ∞)`;
(ii) for such a line the exact line integral of `J·1_A` is `J·Φc(t*)` (`Φc = gaussTail`) and the
bisection value `â` with `|â - t*| ≤ w / 2^(nb+1)` gives an error at most `J w / (2^(nb+1) √(2π))`;
(iii) the mean over `L` independent lines of a square-integrable line function `g` with mean `P(A)`
and variance at most `V` has mean squared error at most `V / L`. -/
theorem R3_open_set_preintegration {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]
    (h : V → ℝ) (Lh : NNReal) (hh : LipschitzWith Lh h)
    (x1 θ1 : ℝ) (v θv : V) (hθ : (Lh : ℝ) * ‖θv‖ < θ1) :
    StrictMono (fun t : ℝ => (x1 + t * θ1) - h (v + t • θv)) ∧
    (∀ (J tstar ahat w : ℝ) (nb : ℕ), 0 ≤ J → |ahat - tstar| ≤ w / 2 ^ (nb + 1) →
        |J * gaussTail ahat - J * gaussTail tstar| ≤ J * (w / 2 ^ (nb + 1)) / Real.sqrt (2 * Real.pi)) ∧
    (∀ {γ' : Type*} [MeasurableSpace γ'] (μ : Measure γ') [IsProbabilityMeasure μ]
        (g : γ' → ℝ) (I V : ℝ) (L : ℕ), 0 < L → MemLp g 2 μ → ∫ y, g y ∂μ = I → variance g μ ≤ V →
        ∫ x, ((∑ i, g (x i)) / L - I) ^ 2 ∂(Measure.pi fun _ : Fin L => μ) ≤ V / L) := by
  refine ⟨?_, ?_, ?_⟩
  · intro s t hst
    show (x1 + s * θ1) - h (v + s • θv) < (x1 + t * θ1) - h (v + t • θv)
    have hts : 0 < t - s := sub_pos.2 hst
    have hlip := hh.dist_le_mul (v + t • θv) (v + s • θv)
    have hnorm : dist (v + t • θv) (v + s • θv) = (t - s) * ‖θv‖ := by
      rw [dist_eq_norm, add_sub_add_left_eq_sub, ← sub_smul, norm_smul, Real.norm_eq_abs,
        abs_of_pos hts]
    rw [hnorm, Real.dist_eq] at hlip
    have h1 : h (v + t • θv) - h (v + s • θv) ≤ Lh * ((t - s) * ‖θv‖) :=
      (le_abs_self _).trans hlip
    have h2 : (Lh : ℝ) * ((t - s) * ‖θv‖) < (t - s) * θ1 := by
      calc (Lh : ℝ) * ((t - s) * ‖θv‖) = (t - s) * (Lh * ‖θv‖) := by ring
        _ < (t - s) * θ1 := mul_lt_mul_of_pos_left hθ hts
    have h3 : (t - s) * θ1 = t * θ1 - s * θ1 := by ring
    linarith
  · intro J tstar ahat w nb hJ hw
    rw [← mul_sub, abs_mul, abs_of_nonneg hJ]
    calc J * |gaussTail ahat - gaussTail tstar|
        ≤ J * (|ahat - tstar| / Real.sqrt (2 * Real.pi)) :=
          mul_le_mul_of_nonneg_left (gaussian_tail_lipschitz ahat tstar) hJ
      _ ≤ J * (w / 2 ^ (nb + 1) / Real.sqrt (2 * Real.pi)) := by
          gcongr
      _ = J * (w / 2 ^ (nb + 1)) / Real.sqrt (2 * Real.pi) := by ring
  · intro γ' _ μ _ g I V L hL hg hmean hvar
    exact mse_mean_iid_le μ hL hg hmean hvar

/-- **R4 (default branch and robustness; families H3, C1, C2, C3, C4, C6).**
(i) The option trigger never fires on the synthetic classes: if the probe law gives zero mass to the zero
set `{f = 0}`, then `n` independent probes contain an exact zero with probability `0`;
(ii) the jump test rejects continuous integrands: if `f` is `L`-Lipschitz and the bisection runs on a
1-Lipschitz path `c` for the predicate `thr < f (c s)` from a bracket `[lo, hi]` with `f (c lo) ≤ thr < f (c hi)`,
the measured jump `f (c b) - f (c a)` after `nb` steps is at most `L (hi - lo) / 2^nb` (below the acceptance
level 30 of the program whenever `L (hi - lo) < 30 · 2^nb`), so branch R is never selected for C2, C3, C4, C6;
(iii) the split estimator of branch R is unbiased for every integrand: for any threshold `t` and jump value
`Ĵ` fixed by stage 1, `E[f - Ĵ·1{f > t}] + Ĵ·P(f > t) = E[f]`;
(iv) the main phase of branch D is unbiased without any independence between its points: if each of the
`n` points `X i` has law `γ` (true for every point of a scrambled Sobol' net mapped by `Φ⁻¹` and rotated by
an orthogonal matrix chosen from earlier, independent queries), the average of `f (X i)` has mean `∫ f dγ`. -/
theorem R4_default_robust {α : Type*} [MeasurableSpace α] [PseudoMetricSpace α]
    (γ : Measure α) [IsProbabilityMeasure γ]
    (f : α → ℝ) (hf : Measurable f) (hzero : γ {x | f x = 0} = 0) :
    (∀ n : ℕ, Measure.pi (fun _ : Fin n => γ) {x | ∃ i, f (x i) = 0} = 0) ∧
    (∀ (L : NNReal) (c : ℝ → α) (thr lo hi : ℝ) (nb : ℕ), LipschitzWith L f → LipschitzWith 1 c →
        lo ≤ hi → ¬ (thr < f (c lo)) → thr < f (c hi) →
        |f (c (bisect (fun s => thr < f (c s)) nb (lo, hi)).2)
            - f (c (bisect (fun s => thr < f (c s)) nb (lo, hi)).1)| ≤ L * ((hi - lo) / 2 ^ nb)) ∧
    (∀ (t Jh : ℝ), Integrable f γ →
        ∫ x, (f x - Jh * {y | t < f y}.indicator (fun _ => (1 : ℝ)) x) ∂γ
          + Jh * (γ {y | t < f y}).toReal = ∫ x, f x ∂γ) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (n : ℕ) (X : Fin n → Ω → α),
        0 < n → (∀ i, Measurable (X i)) → (∀ i, Measure.map (X i) P = γ) → Integrable f γ →
        ∫ ω, (∑ i, f (X i ω)) / n ∂P = ∫ x, f x ∂γ) := by
  refine ⟨fun n => ?_, ?_, ?_, ?_⟩
  · have hset : {x : Fin n → α | ∃ i, f (x i) = 0} = ⋃ i, Function.eval i ⁻¹' {y | f y = 0} := by
      ext x
      simp
    rw [hset]
    exact measure_iUnion_null fun i => Measure.pi_eval_preimage_null _ hzero
  · intro L c thr lo hi nb hfL hc hle hlo hhi
    obtain ⟨-, -, h3, -, -⟩ := bisect_invariant (P := fun s => thr < f (c s)) nb hlo hhi hle
    set a := (bisect (fun s => thr < f (c s)) nb (lo, hi)).1 with ha
    set b := (bisect (fun s => thr < f (c s)) nb (lo, hi)).2 with hb
    have hd : dist (c b) (c a) ≤ (hi - lo) / 2 ^ nb :=
      dist_le_of_bisect_gap hc (sub_nonneg.2 hle) h3
    calc |f (c b) - f (c a)| = dist (f (c b)) (f (c a)) := (Real.dist_eq _ _).symm
      _ ≤ L * dist (c b) (c a) := hfL.dist_le_mul _ _
      _ ≤ L * ((hi - lo) / 2 ^ nb) := mul_le_mul_of_nonneg_left hd L.coe_nonneg
  · intro t Jh hfi
    have hS : MeasurableSet {y | t < f y} := measurableSet_lt measurable_const hf
    have hind : Integrable (fun x => Jh * {y | t < f y}.indicator (fun _ => (1 : ℝ)) x) γ :=
      ((integrable_const (1 : ℝ)).indicator hS).const_mul Jh
    rw [integral_sub hfi hind, integral_const_mul, integral_indicator_const _ hS]
    simp [measureReal_def]
  · intro Ω _ P _ n X hn hX hmap hfi
    have hn' : (n : ℝ) ≠ 0 := by positivity
    have hcomp : ∀ i, Integrable (fun ω => f (X i ω)) P := fun i => by
      have h := hfi
      rw [← hmap i] at h
      exact h.comp_measurable (hX i)
    have heach : ∀ i, ∫ ω, f (X i ω) ∂P = ∫ x, f x ∂γ := fun i => by
      rw [← hmap i, integral_map (hX i).aemeasurable hf.aestronglyMeasurable]
    rw [integral_div, integral_finsetSum _ (fun i _ => hcomp i)]
    simp only [heach, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

/-- **R5 (digital payoff: exact line integral after bisection; family lv_digital).**
Assumption (M): along the line the payoff is `0` below a threshold `t*` and equal to the constant `c > 0`
above it (monotone support). Then (i) after `nb` bisection steps from a bracket `[lo, hi]` with a zero at
`lo` and a positive value at `hi`, the midpoint `â` satisfies `|â - t*| ≤ (hi - lo)/2^(nb+1)`;
(ii) the computed line value `c·Φc(â)` differs from the exact line integral `c·Φc(t*)` by at most
`c (hi - lo) / (2^(nb+1) √(2π))`;
(iii) for `L` independent lines, if the computed line values are `g + b` with `|b| ≤ β` and `g` has mean
`I` and variance at most `V`, the mean squared error of the average is at most `2 V / L + 2 β²`. -/
theorem R5_digital_lines (P : ℝ → Prop) (tstar lo hi c : ℝ) (nb : ℕ) (hc : 0 ≤ c)
    (hbelow : ∀ s < tstar, ¬ P s) (habove : ∀ s > tstar, P s)
    (hle : lo ≤ hi) (hlo : ¬ P lo) (hhi : P hi) :
    |((bisect P nb (lo, hi)).1 + (bisect P nb (lo, hi)).2) / 2 - tstar| ≤ (hi - lo) / 2 ^ (nb + 1) ∧
    |c * gaussTail (((bisect P nb (lo, hi)).1 + (bisect P nb (lo, hi)).2) / 2) - c * gaussTail tstar|
      ≤ c * ((hi - lo) / 2 ^ (nb + 1)) / Real.sqrt (2 * Real.pi) ∧
    (∀ {γ' : Type*} [MeasurableSpace γ'] (μ : Measure γ') [IsProbabilityMeasure μ]
        (g b : γ' → ℝ) (I V β : ℝ) (L : ℕ), 0 < L → MemLp g 2 μ → Measurable b → (∀ y, |b y| ≤ β) →
        ∫ y, g y ∂μ = I → variance g μ ≤ V →
        ∫ x, ((∑ i, (g (x i) + b (x i))) / L - I) ^ 2 ∂(Measure.pi fun _ : Fin L => μ)
          ≤ 2 * V / L + 2 * β ^ 2) := by
  have hthr := bisect_threshold nb hlo hhi hle hbelow habove rfl
  refine ⟨hthr.2.2, ?_, ?_⟩
  · rw [← mul_sub, abs_mul, abs_of_nonneg hc]
    calc c * |gaussTail (((bisect P nb (lo, hi)).1 + (bisect P nb (lo, hi)).2) / 2)
          - gaussTail tstar|
        ≤ c * (|((bisect P nb (lo, hi)).1 + (bisect P nb (lo, hi)).2) / 2 - tstar|
          / Real.sqrt (2 * Real.pi)) :=
          mul_le_mul_of_nonneg_left (gaussian_tail_lipschitz _ _) hc
      _ ≤ c * ((hi - lo) / 2 ^ (nb + 1) / Real.sqrt (2 * Real.pi)) := by
          gcongr
          exact hthr.2.2
      _ = c * ((hi - lo) / 2 ^ (nb + 1)) / Real.sqrt (2 * Real.pi) := by ring
  · intro γ' _ μ _ g b I V β L hL hg _ hbβ hmean hvar
    have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
    have hgi : ∀ i : Fin L, MemLp (fun x : Fin L → γ' => g (x i)) 2
        (Measure.pi fun _ : Fin L => μ) := fun i =>
      hg.comp_measurePreserving (measurePreserving_eval (fun _ : Fin L => μ) i)
    have hsum : MemLp (fun x : Fin L → γ' => ∑ i, g (x i)) 2 (Measure.pi fun _ : Fin L => μ) :=
      memLp_finsetSum _ (fun i _ => hgi i)
    have hG : MemLp (fun x : Fin L → γ' => (∑ i, g (x i)) / L - I) 2
        (Measure.pi fun _ : Fin L => μ) := by
      have h := (hsum.mul_const ((L : ℝ)⁻¹)).sub (memLp_const I)
      convert h using 1
      ext x
      simp [div_eq_mul_inv]
    have hpt : ∀ x : Fin L → γ', ((∑ i, (g (x i) + b (x i))) / L - I) ^ 2
        ≤ 2 * ((∑ i, g (x i)) / L - I) ^ 2 + 2 * β ^ 2 := by
      intro x
      have hsplit : (∑ i, (g (x i) + b (x i))) / L - I
          = ((∑ i, g (x i)) / L - I) + (∑ i, b (x i)) / L := by
        rw [Finset.sum_add_distrib]
        ring
      have hbsum : |(∑ i, b (x i)) / L| ≤ β := by
        rw [abs_div, Nat.abs_cast, div_le_iff₀ hLpos]
        calc |∑ i, b (x i)| ≤ ∑ i, |b (x i)| := Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ _i : Fin L, β := Finset.sum_le_sum fun i _ => hbβ (x i)
          _ = β * L := by simp [mul_comm]
      have hw2 : ((∑ i, b (x i)) / L) ^ 2 ≤ β ^ 2 :=
        sq_le_sq' (abs_le.1 hbsum).1 (abs_le.1 hbsum).2
      rw [hsplit]
      set u := (∑ i, g (x i)) / (L : ℝ) - I
      set w := (∑ i, b (x i)) / (L : ℝ)
      nlinarith [sq_nonneg (u - w)]
    have hint : Integrable (fun x : Fin L → γ' => 2 * ((∑ i, g (x i)) / L - I) ^ 2 + 2 * β ^ 2)
        (Measure.pi fun _ : Fin L => μ) :=
      (hG.integrable_sq.const_mul 2).add (integrable_const _)
    calc ∫ x, ((∑ i, (g (x i) + b (x i))) / L - I) ^ 2 ∂(Measure.pi fun _ : Fin L => μ)
        ≤ ∫ x, (2 * ((∑ i, g (x i)) / L - I) ^ 2 + 2 * β ^ 2) ∂(Measure.pi fun _ : Fin L => μ) :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => sq_nonneg _) hint
            (Filter.Eventually.of_forall hpt)
      _ = 2 * ∫ x, ((∑ i, g (x i)) / L - I) ^ 2 ∂(Measure.pi fun _ : Fin L => μ) + 2 * β ^ 2 := by
          rw [integral_add (hG.integrable_sq.const_mul 2) (integrable_const _), integral_const_mul,
            integral_const]
          simp
      _ ≤ 2 * (V / L) + 2 * β ^ 2 := by
          gcongr
          exact mse_mean_iid_le μ hL hg hmean hvar
      _ = 2 * V / L + 2 * β ^ 2 := by ring

/-- **R6 (call payoff: kink localization error is second order; family lv_call).**
If the line payoff `g` vanishes at the kink `t*` and grows at most linearly, `|g t| ≤ κ |t - t*|` between
the computed kink `â` and `t*`, then integrating from `â` instead of `t*` changes the line integral by at
most `κ |â - t*|² / √(2π)`; with `|â - t*| ≤ (hi - lo)/2^(nb+1)` after `nb` bisection steps this is at most
`κ ((hi - lo)/2^(nb+1))² / √(2π)`. -/
theorem R6_call_kink (g : ℝ → ℝ) (κ tstar ahat w : ℝ) (hκ : 0 ≤ κ)
    (hg : ∀ t ∈ Set.uIcc tstar ahat, |g t| ≤ κ * |t - tstar|) (hw : |ahat - tstar| ≤ w) :
    |∫ t in tstar..ahat, g t * (Real.exp (-t ^ 2 / 2) / Real.sqrt (2 * Real.pi))|
      ≤ κ * w ^ 2 / Real.sqrt (2 * Real.pi) := by
  have hw0 : 0 ≤ w := (abs_nonneg _).trans hw
  have hs : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  have hC : 0 ≤ κ * w / Real.sqrt (2 * Real.pi) := div_nonneg (mul_nonneg hκ hw0) hs.le
  have hbound : ∀ t ∈ Set.uIoc tstar ahat,
      ‖g t * (Real.exp (-t ^ 2 / 2) / Real.sqrt (2 * Real.pi))‖
        ≤ κ * w / Real.sqrt (2 * Real.pi) := by
    intro t ht
    have ht' : t ∈ Set.uIcc tstar ahat := Set.uIoc_subset_uIcc ht
    have h1 : |g t| ≤ κ * w := by
      calc |g t| ≤ κ * |t - tstar| := hg t ht'
        _ ≤ κ * |ahat - tstar| := mul_le_mul_of_nonneg_left (Set.abs_sub_left_of_mem_uIcc ht') hκ
        _ ≤ κ * w := mul_le_mul_of_nonneg_left hw hκ
    have h2 : Real.exp (-t ^ 2 / 2) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      nlinarith [sq_nonneg t]
    have h3 : 0 ≤ Real.exp (-t ^ 2 / 2) / Real.sqrt (2 * Real.pi) := by positivity
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg h3]
    calc |g t| * (Real.exp (-t ^ 2 / 2) / Real.sqrt (2 * Real.pi))
        ≤ (κ * w) * (1 / Real.sqrt (2 * Real.pi)) := by
          apply mul_le_mul h1 _ h3 (mul_nonneg hκ hw0)
          gcongr
      _ = κ * w / Real.sqrt (2 * Real.pi) := by ring
  have h := intervalIntegral.norm_integral_le_of_norm_le_const hbound
  rw [Real.norm_eq_abs] at h
  calc _ ≤ κ * w / Real.sqrt (2 * Real.pi) * |ahat - tstar| := h
    _ ≤ κ * w / Real.sqrt (2 * Real.pi) * w := mul_le_mul_of_nonneg_left hw hC
    _ = κ * w ^ 2 / Real.sqrt (2 * Real.pi) := by ring

/-- **R6 (call payoff: kink test selecting the RQMC branch; family lv_call).**
If along a pilot line the payoff `g` vanishes up to the kink `t*`, is positive after it and grows at most
linearly, `|g s| ≤ κ (s - t*)` for `s ≥ t*`, then after `nb` bisection steps for `0 < g` from a bracket
`[lo, hi]` with `g lo ≤ 0 < g hi`, the value at the upper end of the final bracket is at most
`κ (hi - lo) / 2^nb`. Hence the program's jump test (value larger than `0.05 ×` the payoff one grid step
above the transition) never fires on a kink line when `κ (hi - lo) / 2^nb ≤ 0.05 × g(hi)`, and the call is
routed to the RQMC branch, whose average is unbiased by `R4_default_robust` (iv). -/
theorem R6_kink_test (g : ℝ → ℝ) (κ tstar lo hi : ℝ) (nb : ℕ) (hκ : 0 ≤ κ)
    (hzero : ∀ s ≤ tstar, g s = 0) (hpos : ∀ s > tstar, 0 < g s)
    (hslope : ∀ s ≥ tstar, |g s| ≤ κ * (s - tstar))
    (hle : lo ≤ hi) (hlo : ¬ (0 < g lo)) (hhi : 0 < g hi) :
    |g (bisect (fun s => 0 < g s) nb (lo, hi)).2| ≤ κ * ((hi - lo) / 2 ^ nb) := by
  have hbelow : ∀ s < tstar, ¬ (0 < g s) := by
    intro s hs
    rw [hzero s hs.le]
    exact lt_irrefl 0
  have habove : ∀ s > tstar, 0 < g s := hpos
  have hthr := bisect_threshold (P := fun s => 0 < g s) (lo := lo) (hi := hi) nb hlo hhi hle hbelow habove (rfl :
    bisect (fun s => 0 < g s) nb (lo, hi) =
      ((bisect (fun s => 0 < g s) nb (lo, hi)).1, (bisect (fun s => 0 < g s) nb (lo, hi)).2))
  have hinv := bisect_invariant (P := fun s => 0 < g s) (lo := lo) (hi := hi) nb hlo hhi hle
  obtain ⟨ha, hb, _⟩ := hthr
  obtain ⟨_, _, hw, _, _⟩ := hinv
  have h1 := hslope _ hb
  calc |g (bisect (fun s => 0 < g s) nb (lo, hi)).2|
      ≤ κ * ((bisect (fun s => 0 < g s) nb (lo, hi)).2 - tstar) := h1
    _ ≤ κ * ((bisect (fun s => 0 < g s) nb (lo, hi)).2 - (bisect (fun s => 0 < g s) nb (lo, hi)).1) := by
        apply mul_le_mul_of_nonneg_left _ hκ
        linarith
    _ = κ * ((hi - lo) / 2 ^ nb) := by rw [hw]

/-- **R2 end to end (families H3t, C1t).** One run of the program on `f = B + J·1_A` is modelled on a
probability space `(Ω, P)`: `X : Ω → (Fin n → α)` is the sample of `n` independent standard-normal probes
(its law is `γ^⊗n`), and `G` is the event that branch R runs with exact classification; by R1 it contains the
event that some probe hits `A`. On `G` the error of the final estimate is `e = eB + J·eA + r` (background
error, probability error and jump-estimate remainder of R2) with `∫ eB² ≤ VB`, `∫ eA² ≤ VA` and `|r| ≤ ε`; on
`Gᶜ` (branch D) the mean squared error is at most `W` times `P(Gᶜ)`. Then the mean squared error of the final
estimate is at most `3 (VB + J² VA + ε²) + exp(-p n) W`, where `p ≤ γ(A)`. -/
theorem R2_end_to_end {α Ω : Type*} [MeasurableSpace α] [MeasurableSpace Ω]
    (γ : Measure α) [IsProbabilityMeasure γ] (P : Measure Ω) [IsProbabilityMeasure P]
    (A : Set α) (hA : MeasurableSet A) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hpA : ENNReal.ofReal p ≤ γ A)
    (n : ℕ) (X : Ω → (Fin n → α)) (hX : Measurable X)
    (hlaw : Measure.map X P = Measure.pi (fun _ : Fin n => γ))
    (G : Set Ω) (hGm : MeasurableSet G) (hG : X ⁻¹' {x | ∃ i, x i ∈ A} ⊆ G)
    (e eB eA r : Ω → ℝ) (J VB VA ε W : ℝ) (hW : 0 ≤ W)
    (heB : MemLp eB 2 P) (heA : MemLp eA 2 P) (hrm : MemLp r 2 P)
    (hVB : ∫ ω, eB ω ^ 2 ∂P ≤ VB) (hVA : ∫ ω, eA ω ^ 2 ∂P ≤ VA) (hε : ∀ ω, |r ω| ≤ ε)
    (hsplit : ∀ ω ∈ G, e ω = eB ω + J * eA ω + r ω)
    (hfallback : ∫ ω in Gᶜ, e ω ^ 2 ∂P ≤ W * (P Gᶜ).toReal)
    (he : Integrable (fun ω => e ω ^ 2) P) :
    ∫ ω, e ω ^ 2 ∂P ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2) + Real.exp (-(p * n)) * W := by
  -- the integrability hypothesis `he` is not needed (`mse_two_stage` does not require it)
  have _ := he
  -- (1) the fallback event `Gᶜ` forces all probes to miss `A`, so `P Gᶜ ≤ exp (-(p n))`
  have hmiss : Gᶜ ⊆ X ⁻¹' {x | ∀ i, x i ∉ A} := by
    intro ω hω i hi
    exact hω (hG (show ∃ j, X ω j ∈ A from ⟨i, hi⟩))
  have hδ : (P Gᶜ).toReal ≤ Real.exp (-(p * n)) := by
    apply ENNReal.toReal_le_of_le_ofReal (Real.exp_pos _).le
    calc P Gᶜ ≤ P (X ⁻¹' {x | ∀ i, x i ∉ A}) := measure_mono hmiss
      _ ≤ Measure.map X P {x | ∀ i, x i ∉ A} := Measure.le_map_apply hX.aemeasurable _
      _ = Measure.pi (fun _ : Fin n => γ) {x | ∀ i, x i ∉ A} := by rw [hlaw]
      _ ≤ ENNReal.ofReal (Real.exp (-(p * n))) := probes_all_miss_exp γ hA hp0 hp1 hpA n
  -- (2) on `G` the error is `eB + J eA + r`, whose mean square is at most `3 (VB + J² VA + ε²)`
  have hsum : MemLp (fun ω => eB ω + J * eA ω + r ω) 2 P := (heB.add (heA.const_mul J)).add hrm
  have hgood : ∫ ω in G, e ω ^ 2 ∂P ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2) := by
    calc ∫ ω in G, e ω ^ 2 ∂P = ∫ ω in G, (eB ω + J * eA ω + r ω) ^ 2 ∂P :=
          setIntegral_congr_fun hGm fun ω hω => by simp only [hsplit ω hω]
      _ ≤ ∫ ω, (eB ω + J * eA ω + r ω) ^ 2 ∂P :=
          setIntegral_le_integral hsum.integrable_sq
            (Filter.Eventually.of_forall fun ω => sq_nonneg _)
      _ ≤ 3 * (VB + J ^ 2 * VA + ε ^ 2) := integral_sq_add3_le heB heA hVB hVA hε
  -- (3) combine the two stages
  exact mse_two_stage hGm hW hgood hfallback hδ

end Cubature
