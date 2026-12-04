import Theory.Model

open scoped InnerProductSpace

namespace MCO

noncomputable section

structure Parameters where
  s : ℕ
  δ : ℝ
  L : ℝ
  K : ℕ
  q : ℕ
  p : ℕ
  l : ℕ

def choose (d : ℕ) (eps : ℝ) : Parameters :=
  let s := ⌈Real.sqrt (d : ℝ)⌉₊
  let δ := eps / 32
  let L := 48 * (s : ℝ)^3 / δ
  let K := ⌈32 * Real.sqrt (L / eps)⌉₊
  let q := ⌈(2^15 * (s : ℝ)^2 * (K : ℝ) / (L * eps)) ^ ((1 : ℝ)/3)⌉₊
  let p := ⌈Real.log (2^14 * (s : ℝ) * ((K : ℝ)+1) * (L+1) / eps) / Real.log 2⌉₊
  let l := ⌈Real.log (q : ℝ) / Real.log 2⌉₊
  ⟨s, δ, L, K, q, p, l⟩

def horizon (P : Parameters) : ℕ := 1 + P.K * P.q^2

def gridStep (P : Parameters) : ℝ := 1 / (2 : ℝ)^P.p

private theorem pow_pos (w : ℕ) : 0 < (2 : ℕ)^w := by positivity

def mid {p : ℕ} (a : Bits p) : ℝ := cellSample 1 0 a

def signed {w : ℕ} (a : Bits w) : ℤ :=
  (a.val : ℤ) - ((2 : ℕ)^(w-1) : ℕ)

def packSigned (w : ℕ) (i : ℤ) : Bits w :=
  ⟨(i + ((2 : ℕ)^(w-1) : ℕ)).toNat % (2 ^ w), Nat.mod_lt _ (pow_pos w)⟩

def trunc (x : ℝ) : ℤ := if 0 ≤ x then ⌊x⌋ else ⌈x⌉

def frame {d : ℕ} (P : Parameters) (a : Fin 2 × Fin d → Bits P.p)
    (j : Fin 2) : Vec d :=
  WithLp.toLp 2 (fun i => mid (a (j,i)) / (P.s : ℝ))

def coordVec {d w : ℕ} (scale : ℝ) (a : Fin d → Bits w) : Vec d :=
  WithLp.toLp 2 (fun i => scale * (signed (a i) : ℝ))

def packVec {d : ℕ} (w : ℕ) (h : ℝ) (v : Vec d) : Fin d → Bits w :=
  fun i => packSigned w (trunc (v i / h))

def Inside {d : ℕ} (P : Parameters) (S : Fields d P.p P.l) : Prop :=
  ∀ j : Fin 2, ‖coordVec (gridStep P) (fun i => S.2.1 (j,i))‖ ≤ 1-2*P.δ

def batchIndex (P : Parameters) (t : ℕ) : ℕ := (t-1)/(P.q^2)+1
def tau (k : ℕ) : ℝ := 2 / ((k : ℝ)+1)

def chart {d : ℕ} (P : Parameters) (t : ℕ) (S : Fields d P.p P.l) : Vec d :=
  if t = 0 then 0 else
  let h := gridStep P
  let x := coordVec h (fun i => S.2.1 (0,i))
  let z := coordVec h (fun i => S.2.1 (1,i))
  let a := tau (batchIndex P t)
  let y := (1-a) • x + a • z
  let tile := (t-1) % (P.q^2)
  planarQuery P.q (tile/P.q) (tile%P.q) P.δ y (frame P S.1 0) (frame P S.1 1)
    (S.2.2.2.1 0) (S.2.2.2.1 1)

abbrev Fresh (d : ℕ) (P : Parameters) (t : ℕ) :=
  Bits (if t = 0 then 2*d*P.p+2*P.p else 2*P.p)

def readAddress {d : ℕ} {P : Parameters} {t : ℕ} (c : Fresh d P t) (j : ℕ) : Bits P.p :=
  ⟨(c.val / (2^P.p)^j) % (2 ^ P.p), Nat.mod_lt _ (pow_pos P.p)⟩

def updateFields {d : ℕ} (P : Parameters) (t : ℕ) (S : Fields d P.p P.l)
    (g : Vec d) (c : Fresh d P t) : Fields d P.p P.l :=
  if t = 0 then
    (fun (j,i) => readAddress c (j.val*d+i.val),
      (fun _ => packSigned _ 0), (fun _ => packSigned _ 0),
      (fun j => readAddress c (j.val+2*d)), true)
  else
    let h := gridStep P
    let old := S.2.2.1
    let acc := fun i => signed (old i) + trunc (g i / h)
    let jig := fun (j : Fin 2) => readAddress c j.val
    if t % (P.q^2) = 0 then
      let k := batchIndex P t
      let x := coordVec h (fun i => S.2.1 (0,i))
      let z := coordVec h (fun i => S.2.1 (1,i))
      let mean : Vec d := WithLp.toLp 2 (fun i => h * (acc i : ℝ) / (P.q : ℝ)^2)
      let Z := project (1-2*P.δ) (z - ((k:ℝ)/(4*P.L)) • mean)
      let X := (1-tau k) • x + (tau k) • Z
      (S.1, (fun (j,i) => packVec _ h (if j = 0 then X else Z) i),
        (fun _ => packSigned _ 0), jig, true)
    else
      (S.1, S.2.1, (fun i => packSigned _ (acc i)), jig, true)

/-- Compile any exact serialization of the fields into the `m`-bit model. -/
def fps {d : ℕ} (P : Parameters) (E : Fields d P.p P.l ≃ Bits (memory d P.p P.l)) :
    FirstOrderStepper d (memory d P.p P.l) (horizon P) where
  randomBits t := if t.val = 0 then 2*d*P.p+2*P.p else 2*P.p
  query t μ := chart P t.val (E.symm μ)
  update t μ _ g c := E (updateFields P t.val (E.symm μ) g c)
  output μ := coordVec (gridStep P) (fun i => (E.symm μ).2.1 (0,i))

abbrev Trace (d : ℕ) := List (Vec d × ℝ × Vec d)

structure OraclePolicy {d : ℕ} (F : Objective d) where
  grad : Trace d → Vec d → Vec d
  legal : ∀ L x, LegalGradient F.value x (grad L x)

variable {d m T : ℕ}

abbrev Coins (S : FirstOrderStepper d m T) := (t : Fin T) → Bits (S.randomBits t)

def simulate (S : FirstOrderStepper d m T) {F : Objective d}
    (O : OraclePolicy F) (C : Coins S) :
    (k : ℕ) → Bits m × Trace d
  | 0 => (⟨0, pow_pos m⟩, [])
  | k+1 =>
    let (μ,L) := simulate S O C k
    if hk : k < T then
      let t : Fin T := ⟨k,hk⟩
      let x := S.query t μ
      let f := F.value x
      let g := O.grad L x
      (S.update t μ f g (C t), (x,f,g) :: L)
    else (μ, L)

def run (S : FirstOrderStepper d m T) {F : Objective d} (O : OraclePolicy F)
    (C : Coins S) : Vec d := S.output (simulate S O C T).1

def failFraction (S : FirstOrderStepper d m T) {F : Objective d} (O : OraclePolicy F)
    (eps : ℝ) : ℝ := by
  classical
  exact ((Finset.univ.filter (fun C : Coins S => eps < ObjectiveError F (run S O C))).card : ℝ) /
    (Fintype.card (Coins S) : ℝ)

def Crosses (A B C : ℝ) (j i : ℕ) : Prop :=
  ∃ u v : ℝ, (i : ℝ) ≤ u ∧ u ≤ (i : ℝ)+1 ∧
    (j : ℝ) ≤ v ∧ v ≤ (j : ℝ)+1 ∧ A*u+B*v = C

def mean {Ω : Type*} [Fintype Ω] (μ : Ω → ℝ) (F : Ω → ℝ) : ℝ :=
  ∑ ω, μ ω * F ω

end
end MCO
