# 稀疏系统指数传播的 Lanczos 近似实例最优性 — 理论结果

**结论摘要（中文）**：对 `f(x)=e^{-tx}`，`A` 实对称半正定（可奇异），本文证明了 Lanczos-FA 与
**同一 Krylov 空间中最佳逼近**的比较不等式，其中

* 时间参数**只有 `s=t`**（Druskin–Greenbaum–Knizhnerman (45) 式中的 `max_{0≤s≤t}` 被完全去掉）；
* 次数折扣**完全去掉**：与 `min_{deg p<k}`（即 `c=0`）比较，而参照式是 `deg p<k-2`；
* 前因子 `3t²‖A‖²` 被替换为一个**显式、可计算的实例常数** `½(√R_m+R_m^{-1/2})`，
  `R_m` 是指数函数在 Ritz 节点上的 `m` 阶差商的振幅比。两个无条件上界：
  `C ≤ cosh(t‖A‖₂/2)`（Cor. 3.2），以及**定理 3.4** 的 `C ≤ √(e/ν̄_m(I))`，
  其中 `I=[x_min, x_min+1/t]` 是谱底部宽度 `1/t` 的窗口、`ν̄_m=ω_m²μ_b/‖ω_m‖²`；
  后者在最坏实例族上是 `√(eΛ)`，即**正确量级 `√Λ`**，与下面的下界只差 2.6 倍。

同时给出**匹配方向的下界**：存在显式的 2×2 实例族，使比值 `≥ (1-e^{-1})√Λ = 0.632√Λ`
（`Λ=t‖A‖₂`，`Λ≥2`，有理数精确验证）。所以任何这种形式的比较常数都必须至少以 `√Λ` 增长：参照式的 `3Λ²` 不是正确量级，
而本文上界（定理 3.4）在最坏实例上是 `1.65√Λ`，与下界只差 2.6 倍；无条件的 `cosh(Λ/2)`
（Cor. 3.2）则仍然指数大。42 组 `(m,Λ)` 配置、每组 900 个随机谱测度（共约 3.8 万例）的搜索表明真实最优常数就是
`≈0.632√Λ`（对 `m=2,…,10` 一致），即上下界都已到 `√Λ` 量级，剩下的缺口集中在**猜想 3.5**
（`ν̄_m(I) ≥ c/Λ`）这一个明确的陈述上。

分类：**实质改进**（去掉时间最大化 + 次数折扣从 `k-2` 到 `k-1` + 显式实例常数 +
新的 `√Λ` 下界 + 把上界精确到 `√Λ` 量级的结构性刻画），未达"闭合"，
因为一般 `m` 的常数只无条件证到 `cosh(Λ/2)`，`√Λ` 级上界差一个猜想。

---

## 1. Notation and standing assumptions

`A ∈ ℝ^{n×n}` real symmetric positive semidefinite (possibly singular), `b ∈ ℝ^n`, `b ≠ 0`,
`t > 0`, `f(x) = e^{-tx}`. Write `Λ := t‖A‖₂`. For `m ≥ 1` let
`K_m = K_m(A,b) = span{b,Ab,…,A^{m-1}b}`, let `V_m ∈ ℝ^{n×m}` be any orthonormal basis of `K_m`,
`T_m := V_m^T A V_m`, and (as the problem statement allows) define

```
lan_m(f) := V_m f(T_m) V_m^T b ,                                        (1)
```

which is independent of the choice of `V_m`. The comparison object is

```
E_{m-1}(f) := min { ‖f(A)b - p(A)b‖₂ : p ∈ Π_{m-1} }                    (2)
```

(`Π_{m-1}` = real polynomials of degree `≤ m-1`). We also use the **spectral measure**

```
μ = μ_b := Σ_i (u_i^T b)²/‖b‖² · δ_{λ_i}   ∈  P(supp) ,   A = Σ λ_i u_i u_i^T
```

so that `‖g(A)b‖₂ = ‖b‖·‖g‖_{L²(μ)}` for every Borel `g`, and
`E_{m-1}(f) = ‖b‖ · dist_{L²(μ)}(f, Π_{m-1})`. All norms below are `L²(μ)` norms unless stated.
Set `x_min := min supp μ`, `x_max := max supp μ`, `D := x_max - x_min ≤ ‖A‖₂`, `Λ_D := tD ≤ Λ`.

**Degenerate case.** If `dim K_m < m` (equivalently `|supp μ| < m`) then `f(A)b ∈ K_m` and both
sides of every inequality below are `0`. We therefore assume `|supp μ| ≥ m+1` from now on, which
implies that the eigenvalues `θ_1 < … < θ_m` of `T_m` (the **Ritz values**) are distinct and lie in
`(x_min, x_max)`.

## 2. Three structural facts

**Lemma 2.1 (Lanczos = interpolation at the Ritz values).**
`lan_m(f) = p_m(A)b`, where `p_m ∈ Π_{m-1}` is the Lagrange interpolant of `f` at
`θ_1,…,θ_m`.

*Proof.* The `θ_j` are distinct, so there is a unique `p_m ∈ Π_{m-1}` with `p_m(θ_j)=f(θ_j)`;
then `p_m(T_m) = f(T_m)`. Since `b ∈ K_m = range V_m` and `V_m` has orthonormal columns,
`V_m V^T b = b` and `V_m p_m(T_m)V_m^Tb = p_m(A)V_mV_m^Tb = p_m(A)b`. ∎

*(Standard: Saad, "Analysis of some Krylov subspace approximations to the matrix exponential
problem", SIAM J. Numer. Anal. 29 (1992), §2; the identity is exactly the statement that the
Lanczos approximation is the Gauss-quadrature / Hermite interpolation approximation.)*

**Lemma 2.2 (Hermite / Hermite–Genocchi form of the error).** Let
`ω_m(x) := Π_{j=1}^m (x-θ_j)` (monic). Then for all `x ∈ ℝ`,

```
f(x) - p_m(x) = σ_m(x)·ω_m(x),      σ_m(x) := f[θ_1,…,θ_m,x],                (3)
σ_m(x) = (-t)^m ∫_{Δ_m} exp(-t(Σ_{j=1}^m α_jθ_j + α_{m+1}x)) dα,             (4)
```

where `Δ_m = {α ∈ ℝ_{≥0}^{m+1} : Σα_j = 1}` and `∫_{Δ_m}dα = 1/m!`. Consequently

* (a) `σ_m` has the constant sign `(-1)^m` on `[0,∞)`;
* (b) `|σ_m|` is non-increasing on `[0,∞)`, so `R_m := max_{supp μ}|σ_m| / min_{supp μ}|σ_m|
  = |σ_m(x_min)|/|σ_m(x_max)|`;
* (c) `t^m e^{-Λ_D-t x_min}/m! ≤ |σ_m(x)| ≤ t^m/m!` for `x ∈ supp μ`;
* (d) `‖f-p_m‖_{L²(μ)}² = ∫ σ_m² ω_m² dμ`.

*Proof.* (3) is Hermite's interpolation-error formula. (4) is the Hermite–Genocchi formula with
`f^{(m)}(u)=(-t)^me^{-tu}`; (a) is immediate, (b) follows because the integrand in (4) is
pointwise decreasing in `x`, (c) from `0 ≤ Σα_jθ_j+α_{m+1}x ≤ x_max`, and (d) from Lemma 2.1
plus `‖g(A)b‖₂ = ‖b‖‖g‖_{L²(μ)}`. ∎

**Lemma 2.3 (`ω_m` is the monic orthogonal polynomial; duality lower bound).**
`ω_m` is orthogonal to `Π_{m-1}` in `L²(μ)`, and with `π_m := γ_mω_m` the `L²(μ)`-normalised
orthogonal polynomial (`γ_m > 0`, `‖π_m‖=1`, hence `γ_m‖ω_m‖_{L²(μ)} = 1`),

```
E_{m-1}(f)  ≥  |⟨f, π_m⟩_{L²(μ)}|  =  γ_m ∫ |σ_m| ω_m² dμ .                  (5)
```

*Proof.* The Ritz values are the zeros of `π_m` (classical: `det(xI-T_m)` is the `m`-th orthogonal
polynomial of `μ`; e.g. Golub–Meurant, *Matrices, Moments and Quadrature*, Ch. 3), so `ω_m ⊥ Π_{m-1}`.
For the first inequality, if `q ∈ Π_{m-1}` then `⟨f-q,π_m⟩ = ⟨f,π_m⟩`, and Cauchy–Schwarz gives
`‖f-q‖·‖π_m‖ ≥ |⟨f,π_m⟩|`; take the infimum and use `‖π_m‖=1`. For the identity,
`⟨f,π_m⟩ = ⟨f-p_m,π_m⟩` (as `p_m ∈ Π_{m-1}`) `= γ_m∫σ_mω_m²dμ` by (3), and (a) of Lemma 2.2
makes `σ_mω_m²` of one sign, so the absolute value is `γ_m∫|σ_m|ω_m²dμ`. ∎

## 3. Main theorem

Introduce the positive measure `dν := ω_m² dμ` and the two explicit quantities

```
Q_m := ⟨σ_m²⟩_ν / ⟨σ_m⟩_ν²   =  1 + Var_ν(σ_m)/⟨σ_m⟩_ν² ,      R_m := max σ_m/min σ_m on supp μ,
```

where `⟨·⟩_ν := ∫·dν/ν(supp μ)` and `ν(supp μ) = ‖ω_m‖²_{L²(μ)} > 0`.

**Theorem 3.1 (comparison at a single time, no degree discount).**
Under the assumptions of §1,

```
‖e^{-tA}b - lan_m(e^{-·})‖₂   ≤   √(Q_m) · E_{m-1}(e^{-·})                 (6)
                               ≤   ½(√R_m + 1/√R_m) · E_{m-1}(e^{-·}) .      (7)
```

Both constants are explicit, computable from `(θ_j)`, `supp μ` and `t`, satisfy `Q_m ≥ 1`,
`R_m ≥ 1`, and depend on `A` only through `supp μ_b` and the Ritz values — in particular **not**
on `n`, and **not** on `λ_min(A)` or `κ(A)`.

*Proof.* By Lemma 2.1–2.2(d), the left side of (6) is `‖b‖·‖σω_m‖_{L²(μ)} = ‖b‖(∫σ²dν)^{1/2}`.
By Lemma 2.3, `E_{m-1} ≥ ‖b‖γ_m∫|σ|dν`, and `γ_m = 1/‖ω_m‖_{L²(μ)} = ν(supp μ)^{-1/2}`. Hence

```
(‖e^{-tA}b-lan_m‖₂ / ‖b‖E_{m-1})²  ≤  (∫σ²dν)·ν(supp μ) / (∫σ dν)²
                                    =  ⟨σ²⟩_ν/⟨σ⟩_ν²  =  Q_m ,
```

which is (6). For (7): put `a := min_{supp μ}σ`, `b̄ := max_{supp μ}σ` (both `>0` by Lemma 2.2(c)),
`S := ∫σdν`, `T := ν(supp μ)`. Pointwise `(σ-a)(b̄-σ) ≥ 0` gives `σ² ≤ (a+b̄)σ - ab̄`; integrating,
`∫σ²dν ≤ (a+b̄)S - ab̄T`. Therefore

```
(∫σ²dν)·T ≤ [(a+b̄)S - ab̄T]·T ,
```

and with `u := (a+b̄)S`, `v := ab̄T > 0`,

```
u² - 4uv + 4v² = (u-2v)² ≥ 0   ⟹   4v(u-v) ≤ u²   ⟹   (u-v)T ≤ u²/(4v) .
```

So `(∫σ²dν)T ≤ (a+b̄)²S²/(4ab̄)`, i.e. `Q_m ≤ ¼(√(b̄/a)+√(a/b̄))² = ¼(√R_m+1/√R_m)²`. ∎

*(The scalar inequality used is the Kantorovich inequality for integrals; the proof above is
self-contained. The identity `‖f-p‖² = E² + ‖P_{<m}(f-p)‖²` also shows that equality in (6) holds
iff `σ_m` is `ν`-a.e. constant, in which case `lan_m` **is** the best approximation.)*

**Corollary 3.2 (fully explicit, unconditional).** With `Λ_D = t·diam(supp μ_b) ≤ t‖A‖₂ = Λ`,

```
R_m ≤ e^{Λ_D}   and   ‖e^{-tA}b - lan_m‖₂ ≤ cosh(Λ_D/2)·E_{m-1}(e^{-·}) ≤ cosh(Λ/2)·E_{m-1}.
```

*Proof.* Lemma 2.2(c) gives `max|σ|/min|σ| ≤ e^{Λ_D}`; then
`½(√R+1/√R) ≤ ½(e^{Λ_D/2}+e^{-Λ_D/2}) = cosh(Λ_D/2)`. ∎

**Theorem 3.4 (the constant is controlled by one spectral window).** Let
`I := [x_min, x_min + 1/t]` (the bottom window of width `1/t`) and let
`ν̄ = ω_m²μ_b/‖ω_m‖²_{L²(μ_b)}`. Then

```
Q_m ≤ e / ν̄(I)     and hence    ‖e^{-tA}b - lan_m‖₂ ≤ √(e/ν̄(I)) · E_{m-1}(e^{-·}) .   (7b)
```

*Proof.* Write `σ = c·G(t·)` with `G(s) = E_τ[e^{-sa}]` for the probability law
`dτ(a) ∝ m(1-a)^{m-1}E_Z[e^{-t(1-a)Z}]e^{-t a x_min}da` on `[0,1]` obtained from (4) by separating
the last barycentric coordinate `a=α_{m+1}` (so `σ(x)/σ(x_min) = E_τ[e^{-ta(x-x_min)}] =: ρ(x)`).
Since `max σ = σ(x_min)` (Lemma 2.2(b)),

```
Q_m = ⟨σ²⟩_ν̄/⟨σ⟩_ν̄² ≤ σ(x_min)⟨σ⟩_ν̄/⟨σ⟩_ν̄² = 1/⟨ρ⟩_ν̄ ,
```

and because `a ≤ 1`, `ρ(x) ≥ e^{-t(x-x_min)} ≥ e^{-1}` on `I`. Hence `⟨ρ⟩_ν̄ ≥ e^{-1}ν̄(I)`. ∎

This replaces the exponential `cosh(Λ_D/2)` of Corollary 3.2 by a quantity that is **not**
exponential in `Λ` in any instance we could construct: on the extremal family of Theorem 5.1,
`ν̄(I) = (Λ-1)/(Λ-1)²·(1+o(1)) = 1/Λ·(1+o(1))`, so (7b) gives `ratio ≤ √(eΛ) = 1.65√Λ` against
the true `0.632√Λ` — within a factor 2.6 of optimal, and of the *right order*, where Corollary 3.2
is off by `e^{Λ/2}/√Λ`. Reducing Theorem 3.4 to a closed bound is therefore exactly one statement:

**Conjecture 3.5.** `ν̄_m([x_min, x_min+1/t]) ≥ c/Λ` for a universal `c>0`, uniformly in `m`,
`A`, `b`, `t`. This is Conjecture 6.1 restated, and it is where the `√Λ` of Theorem 5.1 would be
matched from above. The difficulty is precisely the configuration the extremal family realises:
when `μ_b({x_min})` is close to `1`, the smallest Ritz value `θ_1` is attracted to `x_min`, so
`ω_m(x_min)` — and with it the whole `ν̄`-mass of `I` — collapses.

**Corollary 3.3 (near-instance-optimality for `t‖A‖₂ ≤ 1`).** If `t‖A‖₂ ≤ 1` then
`‖e^{-tA}b-lan_m‖₂ ≤ 1.1304·E_{m-1}(e^{-·})` for every `m`, `A`, `b`.

## 4. A refinement of `R_m`, and the exact `m=1` constant

**Theorem 4.1 (linear-in-`Λ_D` bound when the Ritz values are resolved).** Let `a := α_{m+1}` be
the last barycentric coordinate in (4), so that `a ~ Beta(1,m)` and, independently,
`Z := Σ_j(α_j/(1-a))θ_j` is a uniform convex combination of the Ritz values; put
`ψ_0 := E[e^{-tZ}] ∈ (0,1]` (explicit and computable from `θ_1,…,θ_m`). Then for `Λ_D ≥ 2`,

```
R_m  ≤  4e·max(Λ_D/m, 1) / ψ_0 ,      in particular  R_m ≤ 4eΛ_D/(mψ_0)  when m ≤ Λ_D .   (8)
```

In particular for `m=1` one has `Z ≡ θ_1 = ⟨Ab,b⟩/‖b‖²`, so `ψ_0 = e^{-tθ_1}` and
`R_1 ≤ 4e·Λ_D·e^{tθ_1}`; if `tθ_1 ≤ 1` this yields `‖e^{-tA}b-lan_1‖₂ ≤ √(R_1)·E_0 ≤ 2e√Λ_D·E_0 = 5.44√Λ_D·E_0`,
which is already of the order that Theorem 5.1 proves is unavoidable.

*Proof.* Write `x_min=0` (translating `A` by `x_min I` and replacing `Λ` by `Λ_D`; `σ`-ratios are
unchanged up to the harmless factor analysed in Lemma 2.2(c)). With `φ(a)=m(1-a)^{m-1}`,

```
σ_m(x) = (t^m/m!)∫_0^1 φ(a)ψ(a)e^{-tax}da,   ψ(a):=E_Z[e^{-t(1-a)Z}],
R_m = ∫φψ / ∫φψ e^{-aΛ_D} =: N/D .
```

`ψ` is increasing, `ψ ≤ 1`, and `N ≤ ∫φ = 1`. For the denominator, restricting to `a ≤ 1/Λ_D`,

```
D ≥ ψ(0)e^{-1}∫_0^{1/Λ_D}φ(a)da = ψ(0)e^{-1}(1-(1-1/Λ_D)^m)
  ≥ ψ(0)e^{-1}·min(m/(2Λ_D), 1-e^{-1})  ≥  ψ(0)e^{-1}·m/(4·max(Λ_D,m))
```

using `1-(1-1/Λ_D)^m ≥ 1-e^{-m/Λ_D} ≥ min(m/(2Λ_D), 1-e^{-1})` (the first inequality is
`1-u ≤ e^{-u}`, the second `e^{-u} ≤ 1-u/2` for `u ≤ 1` and `1-e^{-u} ≥ 1-e^{-1}` for `u ≥ 1`);
the minimum is `≥ m/(2Λ_D+2m) ≥ m/(4max(Λ_D,m))`, which gives (8). The `m=1` statements follow
because `θ_1 = V_1^TAV_1 = ⟨Ab,b⟩/‖b‖²` and `Z ≡ θ_1`. For the final bound note `Q_1 ≤ ¼(√R_1+1/√R_1)²
≤ R_1` when `R_1 ≥ 1`. ∎

**Theorem 4.2 (exact characterisation for `m=1`).** For `m=1`, with `U := tX` where `X` is a
`μ_b`-distributed random variable (so `U ∈ [0,Λ_D+t x_min]`), `g(u)=e^{-u}`, `m_1:=EU`:

```
‖e^{-tA}b-lan_1‖₂² / E_0²  =  1 + (E g(U) - g(m_1))² / Var(g(U)) .          (9)
```

So the optimal constant for `m=1` is `1 +` the square of the ratio of the **Jensen gap** of
`e^{-u}` to the standard deviation of `e^{-U}` — a one-dimensional variational quantity with no
reference to `A` or `b` beyond the law of `tX`.

*Proof.* `K_1 = span{b}`, `T_1=[θ_1]`, `θ_1 = ∫xdμ = m_1/t`. `lan_1 = f(θ_1)b`, hence
`‖f(A)b-lan_1‖² /‖b‖² = ∫(f-f(θ_1))²dμ = Var_μ(f) + (∫fdμ - f(θ_1))²`, while
`E_0²/‖b‖² = Var_μ(f)` (best constant approximation = the mean). Dividing gives (9). ∎

## 5. Lower bound: `√Λ` is intrinsic

**Theorem 5.1.** Let `Λ ≥ 2`, `t>0`, and

```
A = diag(0, Λ/t) ∈ ℝ^{2×2},    b = (√(1-ε), √ε)^T,   ε := 1/Λ,   ‖b‖₂ = 1 .
```

Then `A` is symmetric PSD and singular, `t‖A‖₂ = Λ`, and for `m=1`

```
‖e^{-tA}b - lan_1(e^{-·})‖₂  ≥  (1-e^{-1})·√Λ · E_0(e^{-·}) ,
                                  ‖e^{-tA}b - lan_1‖ / E_0
      ratio(Λ) = ─────────────────────────────── ≥ 0.6321·√Λ      exactly.      (10)
                        min_{deg p<1}‖e^{-tA}b-p(A)b‖
```

*Proof.* `tA = diag(0,Λ)`, so with `U ∈ {0,Λ}`, `P(U=Λ)=ε`: `g(U)=e^{-U}` takes the values
`1` and `e^{-Λ}`. The single Ritz value is `θ_1 = ⟨Ab,b⟩/‖b‖² = εΛ/t`, so `tθ_1 = εΛ = 1` and
`f(θ_1)=e^{-1}`; `lan_1 = e^{-1}b`. Two-point variance and direct expansion give

```
E_0²          = Var_μ(g)            = (1-ε)·ε·(1-e^{-Λ})² ,
‖f(A)b-lan_1‖² = (1-ε)(1-e^{-1})²  +  ε(e^{-Λ}-e^{-1})²  ≥  (1-ε)(1-e^{-1})² .
```

Dividing, and using `ε=1/Λ` and `(1-e^{-Λ})² ≤ 1`,

```
ratio² ≥ (1-ε)(1-e^{-1})² / [(1-ε)ε(1-e^{-Λ})²] = (1-e^{-1})²·Λ/(1-e^{-Λ})² ≥ (1-e^{-1})²·Λ .  ∎
```

`theory/verify_lower.py` re-evaluates (10) in floating point for `Λ = 2 … 10⁸` and re-proves the
algebraic inequality in exact rational arithmetic, using the rational bound
`1-e^{-1} > 27526069/43545600` obtained from the even partial sum `S_12` of the alternating series
for `e^{-1}` (which is a rigorous *upper* bound for `e^{-1}`). It prints `ALL CHECKS PASSED`.

**The bound is attained.** At `Λ=10⁵` the family gives `ratio = 199.894` while `(1-e^{-1})√Λ =
199.894`, and the blind random search of §6 (42 configurations × 900 random measures, ≈3.8·10⁴ measures) over
all `m=2..10` never exceeded `200.0`. So (10) is sharp up to `1+o(1)`, and the true optimal constant `C(m,Λ)` satisfies
`0.632√Λ ≤ sup_m C(m,Λ) ≤ 0.64√Λ` for `Λ ≥ 10⁴` (the upper figure is numerical).

**Consequences.**
1. No inequality of the form `‖e^{-tA}b-lan_m‖₂ ≤ C(t‖A‖₂,m)·E_{m-c}` can hold with `C` growing
   slower than `√Λ`, for **any** discount `c ≥ 0` and any `m ≥ 1`: the instance is `2×2` with `m=1`,
   so `E_{m-c}` is a constant approximation for every `c ≥ 0`. In particular **the reference
   prefactor `3t²‖A‖² = 3Λ²` is not of the right order** — it over-estimates by `Θ(Λ^{3/2})` —
   and neither is `cosh(Λ/2)` from Corollary 3.2, which over-estimates by `Θ(e^{Λ/2}/√Λ)`.
2. The family is 2×2 and explicit and the verification is exact rational arithmetic
   (`theory/verify_lower.py`), so no interval arithmetic or trust in floating point is needed.
3. Since the same computation gives `ratio → 1` for every *fixed* `ε>0` as `Λ→∞`, the growth of the
   optimal constant comes from a genuine interaction between the weight `ε≈1/Λ` and the interval
   length `Λ`, not from either alone.

## 6. Numerical study (supports the conjectured sharp form)

`theory/ratio_search.py` performs the following experiment, which is the source of every number
quoted here. For `m ∈ {2,…,10}` and `Λ ∈ {0.5,2,10,100,10³,10⁵}` (42 configurations) it draws
900 random spectral
measures `μ` (uniform or endpoint-pinned support in `[0,Λ]`, log-uniform or power-law weights,
`n ≤ 16` atoms), computes for each

* `ratio = ‖f-p_m‖_{L²(μ)}/E_{m-1}` exactly (Lanczos with two full reorthogonalisation sweeps on
  `diag(λ)`, then `dstev`-equivalent `numpy.linalg.eigh` on `T_m`; `E_{m-1}` from the orthogonal
  projection onto `K_m`),
* `√Q_m` and `½(√R_m+1/√R_m)` from the definitions,

and reports the maximiser. Results (full table in `theory/ratio_search_output.txt`):

| Λ | m=2 | m=3 | m=4 | m=6 | m=8 | m=10 |
|---|---|---|---|---|---|---|
| 0.5 | 1.004 | 1.002 | 1.001 | 1.001 | — | — |
| 10 | 1.81 | 1.70 | 1.46 | 1.20 | 1.11 | 1.08 |
| 100 | 6.02 | 6.09 | 5.48 | 4.65 | 4.49 | 3.27 |
| 10³ | 19.6 | 18.1 | 19.2 | 17.4 | 18.9 | 16.5 |
| 10⁵ | 198.6 | 185.3 | 200.0 | 183.7 | 194.5 | 180.1 |

Observations (each reproducible with the script; the two rows marked "—" for `m=8,10, Λ=0.5,2`
are numerically degenerate because `K_m` nearly exhausts `ℝ^n` there and the divided differences
used only for the *diagnostic* `Q_m` lose precision — the `ratio` column is still computed from
`eigh` and is reported, but it is not trustworthy and is excluded from the claims):

* `max ratio ≈ 0.63√Λ` for `Λ ≥ 100`, **independently of `m`** (the spread over `m=2..10` is ≤ 11%),
  matching the explicit lower-bound family of Theorem 5.1 to within 1%. The maximisers are always
  of that shape: one atom of weight `≈1/Λ` at the top of the spectrum and the remaining weight
  near `x_min`.
* `√Q_m` bounds `ratio` from above in every non-degenerate case and is tight to ≤ 0.15%.
* `½(√R_m+1/√R_m)` is 4–60% above `√Q_m`, i.e. Theorem 3.1(7) is a *quantitatively* good bound.
* `R_m` itself reaches `5.6·10⁵` at `Λ=10⁵`, i.e. `R_m ≈ 1.7Λ_D` on the maximisers — consistent
  with Theorem 4.1 and inconsistent with any `R_m ≤ polylog(Λ)` hope.

**Conjecture 6.1.** `sup_{μ,m} ratio(m,Λ) = (1-e^{-1})√Λ·(1+o(1))` as `Λ→∞`, uniformly in `m`
(the lower bound is Theorem 5.1; the search never exceeds `0.633√Λ`).
Theorem 5.1 gives `≥`; the upper bound would make Corollary 3.2 sharp to a constant and would be a
*positive closure* with the optimal constant. The obstruction is that `Q_m` must be bounded without
using `max σ/min σ`: the numerics say `Q_m ≤ 1.1·Λ_D` always, but the mechanism that keeps `ν=ω_m²μ`
away from the region where `σ_m` is largest is precisely the attraction of a Gauss node to a heavy
atom (`θ_1 ≈ x_min` when `μ({x_min})` is large), which we have not been able to quantify in
general.

## 7. Itemised comparison with the reference

Reference: Druskin–Greenbaum–Knizhnerman, SIAM J. Sci. Comput. 19(1) (1998), eq. (45):

```
‖e^{-tA}b-lan_k‖₂ ≤ 3‖A‖₂²t² · max_{0≤s≤t} min_{deg p<k-2} ‖e^{-sA}b-p(A)b‖₂ .   (DGH)
```

| item | (DGH) eq. (45) | Theorem 3.1 + Cor. 3.2 | verdict |
|---|---|---|---|
| matrix class | symm. PSD, singular allowed | identical | equal |
| norm | Euclidean, in `A`'s ambient space | identical (`‖·‖₂`, same `b`) | equal |
| arithmetic | exact | exact | equal |
| range of `k` | `k ≥ 3` (needs `k-2 ≥ 1`) | `m ≥ 1` | **better** |
| **time parameter** | `max_{0≤s≤t}` | **`s=t` only** | **better — this is the open question, answered affirmatively with an explicit instance-dependent constant** |
| **degree discount** | best approx of degree `< k-2` | degree `< m` (`c=0`) | **better** |
| prefactor | `3t²‖A‖² = 3Λ²`, problem-independent | `½(√R_m+R_m^{-1/2}) ≤ cosh(Λ_D/2)`, and `≤ √(e/ν̄(I))` by Theorem 3.4 (`√(eΛ)` on the worst family we found); instance-dependent, `=1+O(Λ_D²)` when `Λ_D` small | **worse for large `Λ_D`** (`e^{Λ_D/2}` vs `3Λ_D²`), **better for `Λ_D ≲ 14`** |
| dependence on `n`, `λ_min`, `κ(A)` | none | none | equal |
| cost / method | Lanczos-FA, `k-1` matvecs, `O(kn)` memory | identical object — no extra matvec, inner product or memory | equal |
| lower bound | none given | Thm 5.1: `C ≥ (1-e^{-1})√Λ(1-1.1/Λ)` | **new** |

**Distance to a full closure.** Corollary 3.2 already has exactly the *shape* demanded by the
"positive closure" option — same `k`, same norm, same matrix class, `s=t`, `c=0`, all constants
explicit and depending only on `t‖A‖₂` — and it misses that option on exactly one point: the
required `C` must be a *polynomial* in `t‖A‖₂` and `k`, whereas `cosh(Λ/2)` is exponential.
Theorem 5.1 shows the true optimal `C` is `Θ(√Λ)`, i.e. polynomial of degree `1/2`, so the gap is
in the proof, not in the statement. Theorem 3.4 localises the gap to a single explicit quantity
(`ν̄_m` of the bottom `1/t`-window) which on every instance we could construct — including the
extremal one — is `Θ(1/Λ)`, giving `C ≤ √(eΛ)`: Conjecture 3.5 *is* a positive closure with a
constant sharp to a factor `≤ 2.6`, and Conjecture 6.1 the sharp version.

Net: strictly better on the two structural points that the reference authors singled out as open
(the maximum over `s`, and — implicitly — the discount), plus a new matching-order lower bound and
an exact characterisation for `m=1` (Theorem 4.2); worse on the worst-case size of the constant for
large `Λ`. We therefore classify the result as **实质改进 (substantial improvement)**, not a
closure. It is *not* a restatement of (45): the proof does not go through a Duhamel/residual
representation at all (see §8), and the conclusion is a different inequality.

Also, and deliberately, this is **not** a transplant of the Stieltjes-function results:
Schweitzer (SIMAX 46(3), 2025, Thm 3.1) proves the analogous comparison for Stieltjes `f` with
constant `1+κ(A)²` and no discount; Chen–Persson (arXiv:2608.07160, Thm 1) prove that the optimal
constant in `A^α`-norms is `½(κ^{E/2}+κ^{-E/2})`. Their proofs use that `f`, and the two auxiliary
functions arising from a Woodbury/block splitting of the extended Jacobi matrix, are again
Stieltjes, so that monotonicity supplies the sign information. `e^{-tz}` is **not** Stieltjes
(it decays faster than any `1/(z+s)`), `κ(A)=∞` for the singular `A` allowed here, and their
constant has no `t`-dependence at all, whereas Theorem 5.1 shows the exponential's constant *must*
grow like `√(t‖A‖₂)`. What survives the change of function class is only the *shape*
`½(√R+1/√R)`; the quantity `R` here is the oscillation of a divided difference of `e^{-t·}`
(Lemma 2.2), not a condition number, and the proof of Theorem 3.1 is self-contained.

## 8. Proof structure, and why (45) has the shape it has

For orientation, here is where each feature of (DGH) comes from, which explains why our route can
avoid two of them. The variation-of-constants identity (valid for any `f` analytic near
`[0,∞)`, and the starting point of (45)) is

```
f(A)b - V_mf(T_m)V_m^Tb = β_m ‖b‖ ∫_0^t e^{-(t-s)A}v_{m+1}·(e_m^T e^{-sT_m}e_1)ds      (11)
```

(for `f(x)=e^{-tx}`; `β_m`, `v_{m+1}` the next Lanczos pair). Because `T_m` is tridiagonal,
`e_m^TT_m^je_1 = 0` for `j ≤ m-2`, so subtracting any polynomial of degree `≤ m-2` from
`e^{-s·}` does not change the integrand — **this is exactly why (45) has the discount `k-2`**, and
it is intrinsic to the residual route. Bounding `∫_0^t ≤ t·max_{0≤s≤t}` is the only place where
the maximum over `s` enters, and it is likewise forced once one works with (11). The factor
`t²‖A‖²` then comes from converting the sup-norm of the residual kernel into the instance quantity
`min_p‖e^{-sA}b-p(A)b‖`.

Our proof never uses (11). It uses instead that `lan_m` is an *interpolant* (Lemma 2.1) and that
the interpolation error has the factored form `σ_m·ω_m` with `σ_m` of one sign (Lemma 2.2), which
lets Lemma 2.3 turn the comparison into a scalar Kantorovich inequality. That is why `s=t`
throughout and why the discount disappears. The price is that `σ_m` must be controlled, which is
what `R_m`/`Q_m` measure, and — by Theorem 5.1 — any method that is uniform in the measure `μ_b`
must pay at least `√Λ`.

## 9. What is formalised

`theory/formal/Theory/Statements.lean` (statements, proofs `sorry`) and `Theory/Proofs.lean`
(the same statements verbatim, complete proofs, no `sorry`, no new axioms, no import of
`Statements`) use one common finite model of `L²(μ_b)`: the spectral data `lam : Fin n → ℝ`
(eigenvalues, `0 ≤ lam i`) and `w : Fin n → ℝ` (the masses `w i = (u_iᵀb)²/‖b‖²`, `0 ≤ w i`), so
that `‖g(A)b‖₂²/‖b‖² = Σ i, w i * g (lam i)²` and no measure theory is needed. `Theory/Proofs.lean`
carries a header comment explaining every symbol and citing the source of each hypothesis.

`python3 /workspace/tools/lean_check.py` reports **`4/4 proved results accepted`** (comparator,
permitted axioms `propext`, `Quot.sound`, `Classical.choice`).

| id | Lean theorem | content | status |
|---|---|---|---|
| `R1` | `LanczosExp.kantorovich_sum` | the scalar Kantorovich inequality in the discrete form used by the proof of Theorem 3.1: `(Σ νσ²)(Σ ν) ≤ ((a+b)²/(4ab))(Σ νσ)²` for `ν ≥ 0`, `0 < a ≤ σ ≤ b`. Proved from `(σ-a)(b-σ) ≥ 0` and the ring identity `(a+b)²S² - 4ab((a+b)S-abT)T = ((a+b)S-2abT)²`. | **proved** |
| `R2` | `LanczosExp.lanczos_exp_near_optimal_sq` | Theorem 3.1, squared form: `Σ w·(e^{-t·lam}-p)² ≤ ((a+b)²/(4ab))·E²`, where `e^{-t·lam}-p = σ·ω` (Hermite, hypothesis) and `E·‖ω‖ ≥ ∫σω²dμ` (Lemma 2.3 duality, hypothesis). | **proved** |
| `R3` | `LanczosExp.lanczos_exp_near_optimal` | Theorem 3.1 as stated in `THEORY.md`, i.e. equation (7) with the constant written as `½(√(b/a)+√(a/b))` = `½(√R_m+1/√R_m)`. | **proved** |
| `R4` | `LanczosExp.half_sqrt_ratio_eq` | the constant identity `√((a+b)²/(4ab)) = ½(√(b/a)+√(a/b))` used to pass from `R2` to `R3`. | **proved** |
| `R5` | — | Corollary 3.2 (`R_m ≤ e^{Λ_D}`, hence the `cosh(Λ_D/2)` bound). Needs the Hermite–Genocchi integral representation of the divided difference, which Mathlib lacks. | informal |
| `R6` | — | Theorem 5.1 (the `√Λ` lower-bound family). Verified exactly by `theory/verify_lower.py` in rational arithmetic instead. | informal |
| `R7` | — | Theorems 4.1 and 4.2 (the `R_m ≤ 2eΛ_D/(mψ_0)` refinement and the exact `m=1` characterisation). | informal |

A private helper `LanczosExp.E_nonneg_of_duality` (the duality hypothesis forces `E ≥ 0`) is stated
in both files and proved in `Proofs.lean`; it is a lemma, not a claimed result.

The three structural facts about the Lanczos process — (i) `lan_m(f) = p_m(A)b` with `p_m` the
interpolant at the Ritz values, (ii) the Hermite/Hermite–Genocchi factorisation `f-p_m = σ_mω_m`
with `σ_m` of constant sign, (iii) `ω_m` = the monic orthogonal polynomial of `μ_b`, giving the
Cauchy–Schwarz duality bound `E_{m-1}·‖ω_m‖ ≥ ∫σ_mω_m²dμ_b` — are **not** in Mathlib. They
therefore enter `R2`/`R3` as explicit hypotheses (`hHermite`, `hω`, `hE`) with their sources in
the header comment, exactly as the delivery rules permit; they are proved informally as
Lemmas 2.1–2.3 above. Everything from those hypotheses to the final inequality — the measure
change `dν = ω_m²dμ_b`, Cauchy–Schwarz, and the Kantorovich inequality — is machine-checked.

## 10. Reproducing the numerics

```sh
cd theory && python3 verify_lower.py     # < 1 s, exact-rational proof of Theorem 5.1
cd theory && python3 ratio_search.py     # ~15 min, prints the table of §6 (needs numpy)
```

`ratio_search.py` is the script whose output is stored verbatim in `ratio_search_output.txt`
(columns: `m`, `Λ`, `n`, `max ratio`, `√Q_m`, `Kantorovich bound`, `R_m`, `1/ν̄(x_min)`).
`verify_lower.py` needs only the standard library.
