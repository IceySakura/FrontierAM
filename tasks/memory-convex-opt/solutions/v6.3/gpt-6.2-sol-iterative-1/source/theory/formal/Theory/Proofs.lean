import Theory.Model

namespace MCO

open Set MeasureTheory
open scoped InnerProductSpace

private lemma convex_from_support {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (h : ∀ x, Supports univ f x (g x)) : ConvexOn ℝ univ f := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  set z := a • x + b • y
  have hx := h z x (mem_univ x)
  have hy := h z y (mem_univ y)
  have hz : a * ⟪g z, x-z⟫_ℝ + b * ⟪g z, y-z⟫_ℝ = 0 := by
    rw [← real_inner_smul_right, ← real_inner_smul_right, ← inner_add_right]
    have zz : a • (x-z) + b • (y-z) = 0 := by
      rw [smul_sub, smul_sub]
      calc
        a • x - a • z + (b • y - b • z)
            = (a • x + b • y) - (a • z + b • z) := by abel
        _ = z - (a+b) • z := by rw [add_smul]
        _ = 0 := by rw [hab, one_smul, sub_self]
    rw [zz, inner_zero_right]
  change f z ≤ a * f x + b * f y
  have := add_le_add (mul_le_mul_of_nonneg_left hx ha) (mul_le_mul_of_nonneg_left hy hb)
  have hsum : (a+b)*f z = f z := by rw [hab, one_mul]
  linarith only [this, hsum, hz, mul_add a (f z) ⟪g z, x-z⟫_ℝ,
    mul_add b (f z) ⟪g z, y-z⟫_ℝ, add_mul a b (f z)]

private lemma lip_from_support {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (h : ∀ x, Supports univ f x (g x)) (hg : ∀ x, ‖g x‖ ≤ 1) : LPOn univ f := by
  intro x _ y _
  rw [abs_le]
  have hp (u v : Vec d) : f u - f v ≤ ‖u-v‖ := by
    have hi := real_inner_le_norm (g u) (u-v)
    have hneg : ⟪g u, u-v⟫_ℝ = -⟪g u, v-u⟫_ℝ := by
      rw [← inner_neg_right, neg_sub]
    rw [hneg] at hi
    have hbound : ‖g u‖ * ‖u-v‖ ≤ ‖u-v‖ := by
      simpa using mul_le_mul_of_nonneg_right (hg u) (norm_nonneg (u-v))
    linarith [h u v (mem_univ v)]
  exact ⟨by have hh := hp y x; rw [norm_sub_rev] at hh; linarith, hp x y⟩

private lemma scale_pos {d : ℕ} {r : ℝ} (hr : 0 < r) (x : Vec d) :
    0 < scale r x := lt_of_lt_of_le hr (le_max_left _ _)

private lemma norm_clip {d : ℕ} {r : ℝ} (hr : 0 < r) (x : Vec d) :
    ‖clip r x‖ = ‖x‖ / scale r x := by
  rw [clip, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (scale_pos hr x)),
    div_eq_inv_mul]

private lemma clip_mem {d : ℕ} {r : ℝ} (hr : 0 < r) (x : Vec d) :
    clip r x ∈ ball d 1 := by
  change ‖clip r x‖ ≤ 1
  rw [norm_clip hr]
  exact (div_le_one (scale_pos hr x)).2 (le_max_right _ _)

private lemma scale_clip {d : ℕ} {r : ℝ} (hr : 0 < r) (x : Vec d) :
    scale r x • clip r x = x := by
  rw [clip, smul_smul, mul_inv_cancel₀ (scale_pos hr x).ne', one_smul]

private lemma scale_norm {d : ℕ} {r : ℝ} (x : Vec d) (h : r ≤ ‖x‖) :
    scale r x = ‖x‖ := max_eq_right h

private lemma scale_flat {d : ℕ} {r : ℝ} (x : Vec d) (h : ‖x‖ ≤ r) :
    scale r x = r := max_eq_left h

private lemma clip_eq_self {d : ℕ} {x : Vec d} (h : ‖x‖ ≤ 1) : clip 1 x = x := by
  simp [clip, scale_flat x h]

private lemma normal_norm {d : ℕ} {r : ℝ} (hr : 0 < r) (x : Vec d) :
    ‖normal r x‖ ≤ 1 := by
  unfold normal
  split
  · simp
  · exact clip_mem hr x

private lemma scale_support {d : ℕ} {r : ℝ} (hr : 0 < r) (x z : Vec d) :
    ⟪normal r x, z-x⟫_ℝ ≤ scale r z - scale r x := by
  by_cases h : ‖x‖ ≤ r
  · have hw : r ≤ scale r z := le_max_left _ _
    simpa [normal, h, scale_flat x h] using (sub_nonneg.mpr hw)
  · have hxr : r ≤ ‖x‖ := le_of_not_ge h
    have hs : 0 < ‖x‖ := lt_of_lt_of_le hr hxr
    have hn : ‖clip r x‖ = 1 := by rw [norm_clip hr, scale_norm x hxr, div_self hs.ne']
    have hi : ⟪clip r x, x⟫_ℝ = ‖x‖ := by
      calc
        ⟪clip r x, x⟫_ℝ = ⟪clip r x, scale r x • clip r x⟫_ℝ := by
          rw [scale_clip hr]
        _ = ‖x‖ := by rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hn,
            scale_norm x hxr]; ring
    have hz := real_inner_le_norm (clip r x) z
    simp only [hn, one_mul] at hz
    rw [normal, if_neg h, inner_sub_right, hi, scale_norm x hxr]
    exact sub_le_sub_right (hz.trans (le_max_right _ _)) _

private lemma huber_eq_dot {d : ℕ} (x : Vec d) :
    huber x = ⟪clip 1 x, x⟫_ℝ - ‖clip 1 x‖^2/2 := by
  by_cases h : ‖x‖ ≤ 1
  · rw [huber, if_pos h, clip_eq_self h, real_inner_self_eq_norm_sq]
    ring
  · have h' : 1 ≤ ‖x‖ := le_of_not_ge h
    have hp : ‖x‖ ≠ 0 := by linarith
    have hn : ‖clip 1 x‖ = 1 := by rw [norm_clip (by norm_num), scale_norm x h', div_self hp]
    rw [huber, if_neg h, hn]
    have hh : ⟪clip 1 x, x⟫_ℝ = ‖x‖ := by
      calc
        ⟪clip 1 x, x⟫_ℝ = ⟪clip 1 x, scale 1 x • clip 1 x⟫_ℝ := by
          rw [scale_clip (by norm_num : (0:ℝ)<1)]
        _ = ‖x‖ := by rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hn,
            scale_norm x h']; ring
    rw [hh]
    norm_num

private lemma huber_support {d : ℕ} (x : Vec d) : Supports univ huber x (clip 1 x) := by
  intro z _
  rw [huber_eq_dot x, huber_eq_dot z, inner_sub_right]
  set u := clip 1 x
  set v := clip 1 z
  have hs : scale 1 z • v = z := scale_clip (by norm_num) z
  have hbound : 0 ≤ ⟪v-u, z-v⟫_ℝ := by
    by_cases hz : ‖z‖ ≤ 1
    · have hv : v = z := clip_eq_self hz
      simp [hv]
    · have hz' : 1 ≤ ‖z‖ := le_of_not_ge hz
      have hzp : ‖z‖ ≠ 0 := by linarith
      have hv : ‖v‖ = 1 := by
        rw [show v = clip 1 z by rfl, norm_clip (by norm_num), scale_norm z hz', div_self hzp]
      have hu : ‖u‖ ≤ 1 := clip_mem (by norm_num) x
      have hdot : ⟪u,v⟫_ℝ ≤ 1 := by
        have h := real_inner_le_norm u v
        rw [hv, mul_one] at h
        exact h.trans hu
      have hl : 0 ≤ (scale 1 z - 1) := sub_nonneg.mpr (le_max_left _ _)
      have he : (scale 1 z - 1) • v = z-v := by rw [sub_smul, hs, one_smul]
      rw [← he, real_inner_smul_right, inner_sub_left, real_inner_self_eq_norm_sq, hv]
      exact mul_nonneg hl (by linarith)
  have hn : 0 ≤ ‖v-u‖^2 := sq_nonneg _
  rw [← real_inner_self_eq_norm_sq (v-u), inner_sub_right,
    inner_sub_left, inner_sub_left, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
    real_inner_comm u v] at hn
  rw [inner_sub_right, inner_sub_left, inner_sub_left, real_inner_self_eq_norm_sq] at hbound
  linarith only [hn, hbound]

private lemma huber_mono {d : ℕ} {x z : Vec d} (h : ‖x‖ ≤ ‖z‖) : huber x ≤ huber z := by
  unfold huber
  have hx := norm_nonneg x
  have hz := norm_nonneg z
  split_ifs with h1 h2 h2
  · nlinarith [mul_nonneg (sub_nonneg.mpr h) (add_nonneg hx hz)]
  · nlinarith [mul_nonneg hx (sub_nonneg.mpr h1)]
  · exfalso; linarith
  · linarith

private lemma oracle_val_bound {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : BallOracle f g) {y : Vec d} (hy : y ∈ ball d 1) : |f y| ≤ 2 := by
  have h0 : (0 : Vec d) ∈ ball d 1 := by change ‖(0:Vec d)‖ ≤ 1; simp
  have hi := hf.2.1 y hy 0 h0
  rw [sub_zero] at hi
  have hz := hf.2.2.1
  change ‖y‖ ≤ 1 at hy
  rw [abs_le] at hi hz ⊢
  constructor <;> linarith [hi.1, hi.2, hz.1, hz.2]

private lemma intercept_bound {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : BallOracle f g) {y : Vec d} (hy : y ∈ ball d 1) :
    1 ≤ f y + 4 - ⟪g y,y⟫_ℝ ∧ f y + 4 - ⟪g y,y⟫_ℝ ≤ 7 := by
  have hn := (hf.2.2.2 y hy).1
  have hh := oracle_val_bound hf hy
  have hi : |⟪g y,y⟫_ℝ| ≤ 1 := by
    calc
      _ ≤ ‖g y‖ * ‖y‖ := abs_real_inner_le_norm _ _
      _ ≤ 1 := by nlinarith [mul_le_mul_of_nonneg_right hn (norm_nonneg y), show ‖y‖ ≤ 1 from hy]
  rw [abs_le] at hi hh
  constructor <;> linarith [hi.1, hi.2, hh.1, hh.2]

private lemma persp_support {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : BallOracle f g) {r : ℝ} (hr : 0 < r) (x z : Vec d) :
    scale r x * (f (clip r x) + 4) +
        ⟪g (clip r x) + (f (clip r x) + 4 - ⟪g (clip r x), clip r x⟫_ℝ) • normal r x,
          z-x⟫_ℝ ≤ scale r z * (f (clip r z)+4) := by
  set y := clip r x
  set w := clip r z
  set c := f y + 4 - ⟪g y,y⟫_ℝ
  have hy := clip_mem hr x
  have hw := clip_mem hr z
  have h := (hf.2.2.2 y hy).2 w hw
  have hc : 0 ≤ c := le_trans (by norm_num) (show 1 ≤ c from (intercept_bound hf hy).1)
  have hs := mul_le_mul_of_nonneg_left (scale_support hr x z) hc
  have hx : scale r x * ⟪g y,y⟫_ℝ = ⟪g y,x⟫_ℝ := by
    rw [← real_inner_smul_right, show scale r x • y = x from scale_clip hr x]
  have hz : scale r z * ⟪g y,w⟫_ℝ = ⟪g y,z⟫_ℝ := by
    rw [← real_inner_smul_right, show scale r z • w = z from scale_clip hr z]
  rw [inner_sub_right] at h
  have hl := mul_le_mul_of_nonneg_left h (scale_pos hr z).le
  rw [inner_add_left, real_inner_smul_left, inner_sub_right]
  change scale r x * (f y+4) + (⟪g y,z⟫_ℝ - ⟪g y,x⟫_ℝ +
     c * ⟪normal r x,z-x⟫_ℝ) ≤ scale r z * (f w+4)
  dsimp only [c] at hs ⊢
  linear_combination hl + hs + hx - hz

private lemma support_lift {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : BallOracle f g) {r μ : ℝ} (hr : 0 < r) (hμ : 0 ≤ μ) (x : Vec d) :
    Supports univ (liftVal r μ f) x (liftGrad r μ f g x) := by
  intro z hz
  have hp := persp_support hf hr x z
  have hq := huber_support x z hz
  unfold liftVal liftGrad perspectiveReply
  simp only [inner_add_left, real_inner_smul_left] at hp ⊢
  nlinarith only [hp, mul_le_mul_of_nonneg_left hq hμ]

private lemma lift_norm {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : BallOracle f g) {r μ : ℝ} (hr : 0 < r) (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2) (x : Vec d) :
    ‖liftGrad r μ f g x‖ ≤ 1 := by
  set y := clip r x
  set c := f y+4-⟪g y,y⟫_ℝ
  have hc := intercept_bound hf (clip_mem hr x)
  have hg := (hf.2.2.2 y (clip_mem hr x)).1
  have hn := normal_norm hr x
  have hq : ‖clip 1 x‖ ≤ 1 := clip_mem (by norm_num) x
  have hcn : 0 ≤ c := by
    have h : 1 ≤ c := hc.1
    linarith
  have hle : c ≤ 7 := hc.2
  calc
    _ ≤ ‖(1/16 : ℝ) • (g y + c • normal r x)‖ + ‖μ • clip 1 x‖ := norm_add_le _ _
    _ = (1/16 : ℝ) * ‖g y + c • normal r x‖ + μ * ‖clip 1 x‖ := by
      simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg hμ,
        abs_of_nonneg (show (0:ℝ) ≤ 1/16 by norm_num)]
    _ ≤ (1/16 : ℝ) * (‖g y‖ + c * ‖normal r x‖) + μ := by
      have h1 := norm_add_le (g y) (c • normal r x)
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hcn] at h1
      nlinarith [mul_le_mul_of_nonneg_left hq hμ]
    _ ≤ 1 := by nlinarith [mul_le_mul_of_nonneg_left hn hcn]

private lemma scaled_norm {d : ℕ} {r : ℝ} (hr : 0 ≤ r) (x : Vec d) :
    ‖r • x‖ = r * ‖x‖ := by simp [norm_smul, Real.norm_eq_abs, abs_of_nonneg hr]

private lemma clip_scaled {d : ℕ} {r : ℝ} (hr : 0 < r) {x : Vec d} (hx : ‖x‖ ≤ 1) :
    clip r (r • x) = x := by
  have h : ‖r • x‖ ≤ r := by rw [scaled_norm hr.le]; nlinarith
  rw [clip, scale_flat _ h, smul_smul, inv_mul_cancel₀ hr.ne', one_smul]

private lemma lift_inside {d : ℕ} {r μ : ℝ} (hr : 0 < r) (hr1 : r ≤ 1) (f : Vec d → ℝ)
    {x : Vec d} (hx : ‖x‖ ≤ 1) :
    liftVal r μ f (r • x) = r * f x/16 + μ/2 * (r*‖x‖)^2 := by
  have hs : ‖r • x‖ ≤ r := by rw [scaled_norm hr.le]; nlinarith
  have ht : ‖r • x‖ ≤ 1 := hs.trans hr1
  have hq : huber (r • x) = (r * ‖x‖)^2/2 := by
    rw [huber, ite_eq_left ht, scaled_norm hr.le]
  simp only [liftVal, perspectiveReply, clip_scaled hr hx, scale_flat _ hs, hq]
  ring

private lemma lift_lower {d : ℕ} {r μ : ℝ} (hr : 0 < r)
    {f : Vec d → ℝ} {g : Vec d → Vec d} (hf : BallOracle f g) (x : Vec d) :
    r * f (clip r x)/16 + μ * huber x ≤ liftVal r μ f x := by
  have h1 := (abs_le.mp (oracle_val_bound hf (clip_mem hr x))).1
  have h2 : 0 ≤ scale r x - r := sub_nonneg.mpr (le_max_left _ _)
  have h3 : 0 ≤ f (clip r x)+4 := by linarith
  change r * f (clip r x)/16 + μ * huber x ≤
     (scale r x * (f (clip r x)+4)-4*r)/16 + μ * huber x
  nlinarith [mul_nonneg h2 h3]

private lemma lift_class {d : ℕ} {r μ : ℝ} (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2) {f : Vec d → ℝ} {g : Vec d → Vec d} (hf : BallOracle f g) :
    GlobalSC μ (liftVal r μ f) := by
  have hc := convex_from_support (support_lift hf hr hμ)
  have hL := lip_from_support (support_lift hf hr hμ) (lift_norm hf hr hμ hμ2)
  have hBase := convex_from_support (support_lift hf hr (le_refl 0))
  have hcS : ConvexOn ℝ (ball d 1) (fun x => liftVal r μ f x - μ/2 * ‖x‖^2) := by
    apply (hBase.subset (subset_univ _) ?_).congr
    · intro x hx
      change ‖x‖ ≤ 1 at hx
      simp only [liftVal, perspectiveReply, zero_mul, add_zero, huber, if_pos hx]
      ring
    · have hb : ball d 1 = Metric.closedBall 0 1 := by ext x; simp [ball, dist_zero_right]
      rw [hb]
      exact convex_closedBall _ _
  refine ⟨hc, hL, hcS, ?_⟩
  have hcont : Continuous (liftVal r μ f) := by
    apply LipschitzWith.continuous (K := 1)
    intro x y
    rw [edist_dist, edist_dist, ENNReal.coe_one, one_mul]
    exact ENNReal.ofReal_le_ofReal (by simpa [Real.dist_eq, dist_eq_norm] using hL x trivial y trivial)
  have hn : (Metric.closedBall (0:Vec d) r).Nonempty := ⟨0, Metric.mem_closedBall_self hr.le⟩
  obtain ⟨z, hz, hm⟩ := (isCompact_closedBall (0:Vec d) r).exists_isMinOn hn hcont.continuousOn
  rw [Metric.mem_closedBall, dist_zero_right] at hz
  refine ⟨z, hz.trans hr1, ?_⟩
  intro x
  have hw : ‖clip r x‖ ≤ 1 := clip_mem hr x
  have hx' : ‖r • clip r x‖ ≤ r := by rw [scaled_norm hr.le]; nlinarith
  have hxN : ‖r • clip r x‖ ≤ ‖x‖ := by
    rw [scaled_norm hr.le, norm_clip hr]
    have ht : r ≤ scale r x := le_max_left _ _
    have hn := norm_nonneg x
    rw [← mul_div_assoc, div_le_iff₀ (scale_pos hr x)]
    simpa only [mul_comm ‖x‖] using mul_le_mul_of_nonneg_right ht hn
  have hm' : liftVal r μ f z ≤ liftVal r μ f (r • clip r x) :=
    hm (by simpa [Metric.mem_closedBall, dist_zero_right] using hx')
  have hq : μ * huber (r • clip r x) ≤ μ * huber x :=
    mul_le_mul_of_nonneg_left (huber_mono hxN) hμ
  have hin := lift_inside (μ := μ) hr hr1 f hw
  have hhub : huber (r • clip r x) = (r * ‖clip r x‖)^2 / 2 := by
    rw [huber, ite_eq_left (hx'.trans hr1), scaled_norm hr.le]
  rw [hhub] at hq
  rw [hin] at hm'
  nlinarith only [hm', hq, lift_lower (μ := μ) hr hf x]

private lemma simulate_eq {d m T : ℕ} (A : Alg d m T) (r μ : ℝ)
    (f : Vec d → ℝ) (g : Vec d → Vec d) (t : ℕ) :
    (simulate A r μ).run f g t = A.run (liftVal r μ f) (liftGrad r μ f g) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    by_cases h : t < T
    · simp only [Alg.run, dif_pos h, ih]
      rfl
    · simp only [Alg.run, dif_neg h, ih]

private lemma one_path {d m T : ℕ} (A : Alg d m T)
    {R δ r μ η : ℝ} (hR : 0 ≤ R) (hR1 : R ≤ 1) (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hη : η + μ/2 * (r*R)^2 ≤ r*δ/16)
    {f : Vec d → ℝ} {g : Vec d → Vec d} (hf : BallOracle f g)
    {z : Vec d} (hz : z ∈ ball d R) (hh : f z + δ < f ((simulate A r μ).solve f g)) :
    liftVal r μ f (r • z) + η < liftVal r μ f (A.solve (liftVal r μ f) (liftGrad r μ f g)) := by
  set x := A.solve (liftVal r μ f) (liftGrad r μ f g)
  have hout : (simulate A r μ).solve f g = clip r x := by
    unfold Alg.solve x
    rw [simulate_eq]
    rfl
  change ‖z‖ ≤ R at hz
  have hzh : ‖z‖ ≤ 1 := hz.trans hR1
  rw [lift_inside hr hr1 f hzh]
  have hHub : 0 ≤ huber x := by
    unfold huber
    split <;> nlinarith [sq_nonneg ‖x‖]
  have hcomp : μ/2*(r*‖z‖)^2 ≤ μ/2*(r*R)^2 := by
    have hsq : (r*‖z‖)^2 ≤ (r*R)^2 := by
      have h := mul_le_mul_of_nonneg_left hz hr.le
      have hz0 := mul_nonneg hr.le (norm_nonneg z)
      have hR0 := mul_nonneg hr.le hR
      nlinarith [mul_nonneg (sub_nonneg.mpr h) (add_nonneg hz0 hR0)]
    exact mul_le_mul_of_nonneg_left hsq (by positivity)
  rw [hout] at hh
  have hb := lift_lower (μ := μ) hr hf x
  have hp := mul_lt_mul_of_pos_left hh hr
  nlinarith only [hη, hcomp, hb, hp, mul_nonneg hμ hHub]

theorem strongConvexTransfer {d m T : ℕ} {R δ r μ η : ℝ}
    (hR : 0 ≤ R) (hR1 : R ≤ 1) (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2)
    (hη : η + μ/2 * (r*R)^2 ≤ r*δ/16)
    (hard : BallHardAt d m T R δ) :
    ¬ ∃ A : Alg d m T, SolvesSC A μ η := by
  rintro ⟨A,hA⟩
  have hB : BoundedAlg (simulate A r μ) :=
    ⟨fun t s => clip_mem hr _, fun s => clip_mem hr _⟩
  obtain ⟨f,g,z,hf,hz,hh⟩ := hard (simulate A r μ) hB
  exact (not_lt_of_ge (hA _ _ (lift_class hr hr1 hμ hμ2 hf) (support_lift hf hr hμ) (r • z)))
    (one_path A hR hR1 hr hr1 hμ hη hf hz hh)

theorem fixedCurvatureAt {d m T : ℕ} {δ : ℝ}
    (hδ : 0 < δ) (hδ8 : δ ≤ 8) (hard : BallHardAt d m T 1 δ) :
    ¬ ∃ A : Alg d m T, SolvesSC A (1/2) (δ^2/256) := by
  refine strongConvexTransfer (r := δ/8) (by norm_num) (by norm_num) (by positivity)
    (by linarith) (by norm_num) (by norm_num) ?_ hard
  ring_nf
  exact le_rfl

theorem randomStrongConvexTransfer {d m T : ℕ} {Coin : Type} [MeasurableSpace Coin]
    {ν : Measure (Tape T Coin)} {R δ r μ η : ℝ} {p : ENNReal}
    (hR : 0 ≤ R) (hR1 : R ≤ 1) (hr : 0 < r) (hr1 : r ≤ 1)
    (hμ : 0 ≤ μ) (hμ2 : μ ≤ 1/2)
    (hη : η + μ/2 * (r*R)^2 ≤ r*δ/16)
    (hard : RandomBallHardAt d m T ν R δ p) :
    ¬ ∃ A : RandomAlg d m T Coin, RandomSolvesSC A ν μ η p := by
  rintro ⟨A,hA⟩
  have hB (ω : Tape T Coin) : BoundedAlg (freeze (simulateRandom A r μ) ω) :=
    ⟨fun t s => clip_mem hr _, fun s => clip_mem hr _⟩
  obtain ⟨f,g,z,hf,hz,hh⟩ := hard (simulateRandom A r μ) hB
  have hm :
      {ω | f z + δ < f ((freeze (simulateRandom A r μ) ω).solve f g)} ⊆
      {ω | liftVal r μ f (r • z) + η <
        liftVal r μ f ((freeze A ω).solve (liftVal r μ f) (liftGrad r μ f g))} := by
    intro ω hω
    exact one_path (freeze A ω) hR hR1 hr hr1 hμ hη hf hz hω
  have hu := hA _ _ (lift_class hr hr1 hμ hμ2 hf) (support_lift hf hr hμ) (r • z)
  exact (not_lt_of_ge ((measure_mono hm).trans hu)) hh

private lemma stable_grid (v u : ℝ) (h : |u-v| ≤ 1) :
    |v-gridAnchor (gridPhase v) v| ≤ 2 ∧
    gridAnchor (gridPhase v) u = gridAnchor (gridPhase v) v := by
  let n : ℤ := ⌊(v+2)/4⌋
  let j : ℤ := n / 2
  have hn0 : (n : ℝ) ≤ (v+2)/4 := Int.floor_le _
  have hn1 : (v+2)/4 < (n : ℝ)+1 := Int.lt_floor_add_one _
  have hs : (4:ℝ) * (n:ℝ) = 8 * (j:ℝ) + gridOffset (gridPhase v) := by
    have hmod := Int.emod_nonneg n (by norm_num : (2:ℤ) ≠ 0)
    have hmod2 := Int.emod_lt_of_pos n (by norm_num : (0:ℤ) < 2)
    have hd : 2*j+n%2 = n := Int.mul_ediv_add_emod n 2
    rcases (show n%2=0 ∨ n%2=1 by omega) with h0|h1
    · have hp : gridPhase v = false := by
        change decide (n%2 = 1) = false
        simp [h0]
      have he : 2*j = n := by omega
      have he' : 2*(j:ℝ) = (n:ℝ) := by exact_mod_cast he
      rw [hp,gridOffset]
      simp
      linarith
    · have hp : gridPhase v = true := by
        change decide (n%2 = 1) = true
        simp [h1]
      have he : 2*j+1 = n := by omega
      have he' : 2*(j:ℝ)+1 = (n:ℝ) := by exact_mod_cast he
      rw [hp,gridOffset]
      simp
      linarith
  have hf (x : ℝ) (hx : |x-v| ≤ 1) :
      gridAnchor (gridPhase v) x = 4*(n:ℝ) := by
    have h1 : ⌊(x-gridOffset (gridPhase v)+4)/8⌋ = j := by
      rw [Int.floor_eq_iff]
      rw [abs_le] at hx
      exact ⟨by linarith [hx.1], by linarith [hx.2]⟩
    unfold gridAnchor
    rw [h1, hs]
  have hv := hf v (by simp)
  rw [hv, hf u h]
  exact ⟨abs_le.mpr ⟨by linarith, by linarith⟩, rfl⟩

private lemma raw_to_normal {d : ℕ} {f : Vec d → ℝ} {g : Vec d → Vec d}
    (hf : RawBallOracle f g) : BallOracle (normalizedValue f) (normalizedGrad g) := by
  let c := gridAnchor (gridPhase (f 0)) (f 0)
  refine ⟨⟨hf.1.1, ?_⟩, ?_, ?_, ?_⟩
  · intro x hx y hy a b ha hb hab
    have hh := hf.1.2 hx hy ha hb hab
    change f (a • x + b • y) ≤ a * f x + b * f y at hh
    change (f (a • x + b • y)-c)/2 ≤ a*((f x-c)/2) + b*((f y-c)/2)
    have he : a*c+b*c=c := by rw [← add_mul,hab,one_mul]
    nlinarith only [hh,he]
  · intro x hx y hy
    change |(f x-c)/2-(f y-c)/2| ≤ ‖x-y‖
    have he : (f x-c)/2-(f y-c)/2 = (f x-f y)/2 := by ring
    rw [he,abs_div,abs_of_pos (by norm_num : (0:ℝ)<2)]
    linarith [hf.2.1 x hx y hy, norm_nonneg (x-y)]
  · change |(f 0-c)/2| ≤ 1
    rw [abs_div,abs_of_pos (by norm_num : (0:ℝ)<2)]
    linarith [(stable_grid (f 0) (f 0) (by simp)).1]
  · intro x hx
    obtain ⟨hg,hs⟩ := hf.2.2 x hx
    refine ⟨?_,?_⟩
    · rw [normalizedGrad,scaled_norm (by norm_num : (0:ℝ) ≤ 1/2)]
      linarith
    · intro y hy
      change (f x-c)/2 + ⟪(1/2 : ℝ) • g x,y-x⟫_ℝ ≤ (f y-c)/2
      rw [real_inner_smul_left]
      linarith [hs y hy]

private lemma normalize_run {d m T : ℕ} (A : Alg d m T) (hA : BoundedAlg A)
    {f : Vec d → ℝ} {g : Vec d → Vec d} (hf : RawBallOracle f g) (t : ℕ) :
    (normalizeAlg A).run f g (t+1) =
      Fin.cons (gridPhase (f 0)) (A.run (normalizedValue f) (normalizedGrad g) t) := by
  induction t with
  | zero =>
    simp [Alg.run, normalizeAlg]
  | succ t ih =>
    by_cases h : t<T
    · have h' : t+1<T+1 := Nat.succ_lt_succ h
      rw [Alg.run,dite_eq_left h',ih]
      simp only [Alg.run, dite_eq_left h]
      let i : Fin T := ⟨t,h⟩
      let s := A.run (normalizedValue f) (normalizedGrad g) t
      have h0 : (0:Vec d) ∈ ball d 1 := by change ‖(0:Vec d)‖≤1; simp
      have hx := hA.1 i s
      have he : |f (A.query i s)-f 0|≤1 := by
        have ht := hf.2.1 (A.query i s) hx 0 h0
        rw [sub_zero] at ht
        exact ht.trans hx
      have hs := (stable_grid (f 0) (f (A.query i s)) he).2
      change (normalizeAlg A).update i.succ
        (Fin.cons (gridPhase (f 0)) s)
        (f ((normalizeAlg A).query i.succ (Fin.cons (gridPhase (f 0)) s)))
        (g ((normalizeAlg A).query i.succ (Fin.cons (gridPhase (f 0)) s))) = _
      simp only [normalizeAlg, Fin.cases_succ,Fin.tail_cons,Fin.cons_zero,hs,
        normalizedValue,normalizedGrad]
      rfl
    · have h' : ¬ t+1<T+1 := by omega
      rw [Alg.run,dite_eq_right h',ih,Alg.run,dite_eq_right h]

theorem removeOffsetHardness {d m T : ℕ} {R δ : ℝ}
    (hard : RawBallHardAt d (m+1) (T+1) R δ) :
    BallHardAt d m T R (δ/2) := by
  intro A hA
  have hB : BoundedAlg (normalizeAlg A) := by
    refine ⟨?_, fun s => hA.2 _⟩
    intro t s
    induction t using Fin.cases with
    | zero => change ‖(0:Vec d)‖≤1; simp
    | succ i => simpa [normalizeAlg] using hA.1 i (Fin.tail s)
  obtain ⟨f,g,z,hf,hz,hh⟩ := hard (normalizeAlg A) hB
  refine ⟨normalizedValue f,normalizedGrad g,z,raw_to_normal hf,hz,?_⟩
  have he : (normalizeAlg A).solve f g = A.solve (normalizedValue f) (normalizedGrad g) := by
    unfold Alg.solve
    rw [normalize_run A hA hf T]
    simp [normalizeAlg]
  rw [he] at hh
  change (f z - _)/2 + δ/2 < (f (A.solve (normalizedValue f) (normalizedGrad g)) - _)/2
  linarith only [hh]

end MCO
