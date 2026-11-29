# Theory document — black-box Gaussian cubature of piecewise smooth functions

## 0. Target, anchor, and what is claimed

**Selected target: E** (conditions under which preintegration preserves dominating mixed smoothness), registered
anchor **A-GKLS**.

**Anchor (quoted from the source, checked against arXiv:1712.00920, LaTeX source of the accepted version; published as
A. Griewank, F. Y. Kuo, H. Leövey, I. H. Sloan, *High dimensional integration of kinks and jumps — smoothing by
preintegration*, J. Comput. Appl. Math. 344 (2018) 259–274).** Notation of the paper (§2, §5): $\rho$ is a continuous,
strictly positive probability density on $\mathbb R$, $\rho_d(x)=\prod_k\rho(x_k)$,
$f(x)=\theta(x)\,\mathrm{ind}(\phi(x))$ with $\mathrm{ind}(u)=1$ for $u>0$ and $0$ otherwise,
$(P_jf)(x_{-j})=\int_{\mathbb R}f(x_j,x_{-j})\rho(x_j)\,dx_j$. Weights $\zeta_{d,\alpha}(x)=\prod_k\zeta_{\alpha_k}(x_k)$
with continuous integrable $\zeta_i$ and $\rho=\zeta_0\le\zeta_1\le\cdots$ (GKLS §5.1);
$\mathcal W^{r}_{d,p,\zeta,\mathrm{mix}}=\{g: D^\alpha g\in L_{p,\zeta_{d,\alpha}}\ \forall\alpha\le r\}$ (weak derivatives),
$\mathcal C^{r}_{\mathrm{mix}}(\mathbb R^d)$ = functions whose classical derivatives $D^\alpha g$, $\alpha\le r$, are continuous
everywhere.

* **GKLS Theorem 2 (isotropic).** $d\ge2$, $r\ge1$, $p\in[1,\infty)$, $\rho\in C^{r-1}$;
  $\theta,\phi\in\mathcal W^r_{d,p,\zeta}\cap C^r(\mathbb R^d)$; $D_j\phi>0$ on $\mathbb R^d$ and $\phi(x)\to\infty$ as
  $x_j\to\infty$ for every $x_{-j}$; with $U_j=\{y:\phi(x_j,y)=0$ for some $x_j\}$ and the implicit function $\psi$
  ($\phi(\psi(y),y)=0$), every function
  $$h(y)=\frac{(D^\eta\theta)(\psi(y),y)\prod_{i=1}^a(D^{\gamma^{(i)}}\phi)(\psi(y),y)}{[(D_j\phi)(\psi(y),y)]^b}\,\rho^{(c)}(\psi(y))\qquad(h)$$
  with $1\le a,b\le2r-1$, $1\le|\gamma^{(i)}|\le r$, $0\le|\eta|,c\le r-1$, $1\le|\gamma^{(i)}|+|\eta|+c\le r$ satisfies
  (h1) $h(y)\to0$ as $y$ approaches a boundary point of $U_j$ lying in $U_j^+=\mathbb R^{d-1}\setminus U_j$ and
  (h2) $\int_{U_j}|h|^p\zeta_{d-1,\alpha_{-j}}<\infty$ for all $|\alpha|\le r$ with $\alpha_j=0$.
  Conclusion: $P_jf\in\mathcal W^r_{d-1,p,\zeta}\cap C^r(\mathbb R^{d-1})$.
* **GKLS Theorem 3 (dominating mixed smoothness) — the anchor.** Same setting, with a multi-index
  $r=(r_1,\dots,r_d)$ satisfying
  $$r_j\ \ge\ \sum_{k\ne j}r_k\ \ge\ 1,\qquad(\star)$$
  $\theta,\phi\in\mathcal W^{r}_{d,p,\zeta,\mathrm{mix}}\cap\mathcal C^{r}_{\mathrm{mix}}(\mathbb R^d)$, and (h)–(h2) restricted to
  $\gamma^{(i)}\le r$, $\eta<r$, $\alpha\le r$. Conclusion:
  $P_jf\in\mathcal W^{r_{-j}}_{d-1,p,\zeta}\cap\mathcal C^{r_{-j}}_{\mathrm{mix}}(\mathbb R^{d-1})$.
  The paper's proof remark (after Theorem 3) explains that $(\star)$ "is needed because, for any multi-index
  $\alpha\le r$ with $\alpha_j=0$, … the expression for $D^\alpha P_jf$ includes some terms that depend on
  $D_j^{|\alpha|}\phi$ and some terms that depend on $D_j^{|\alpha|-1}\theta$"; necessity is not proved, and (per the
  task statement, searched to 2026-11) no work relaxing $(\star)$ is known.

**What we prove (R1, formalized in Lean, `Cubature.gkls_mixed_condition_sharp`).** Condition $(\star)$ is *sharp*:
for every $d\ge2$, every $j$, every $p\in[1,\infty)$ and **every** multi-index $r$ with $1\le r_j<\sum_{k\ne j}r_k$, there
are $\theta,\phi$ that satisfy all the other hypotheses of GKLS Theorem 3 (with the standard Gaussian $\rho$ and
$\zeta_i=\rho$, and with (h2) verified for a superset of the required family of $h$), but
$P_jf\notin\mathcal C^{r_{-j}}_{\mathrm{mix}}(\mathbb R^{d-1})$; in fact no classical partial derivative of $P_jf$ of
total order $>r_j$ exists everywhere with continuous lower-order derivatives, in any order of differentiation.
Together with GKLS Theorem 3 this gives an exact characterization (for $r_j\ge1$ and $\sum_{k\ne j}r_k\ge1$):
*the conclusion of Theorem 3 holds for all $(\theta,\phi)$ satisfying its other hypotheses if and only if
$r_j\ge\sum_{k\ne j}r_k$.* Relation to the anchor: an optimality
result for a registered result ("a registered result cannot be improved / an assumption cannot be weakened"), see §3.

Everything else in this document (the algorithm description, remarks R2–R4) is documented but not formalized; only R1
is claimed for scoring.

---

## 1. Algorithm (what `solution.py` does)

Budget $N=2^{14}$ point evaluations, $Z\sim N(0,I_d)$. All QMC point sets are scrambled Sobol' points (SciPy
`qmc.Sobol`, scrambled, seeded from the instance seed) mapped coordinatewise by $\Phi^{-1}$ (uniforms clipped to
$[10^{-15},1-10^{-15}]$); a "net of size $2^m$ in basis $B$" means $z_i=Bx_i$ with $x_i$ the first $2^m$ such points
($B$ orthogonal, columns in decreasing importance). Every query is checked against the remaining budget and clipped to
$|z_i|\le40$ (never active in practice).

1. **Exploration.** $n_0=1024$ points $Z_0$ (net, identity basis), values $f_0$. Free moment estimates (Stein's
   identities): $g_1=\frac1{n_0}\sum f(z_i)z_i\approx E[\nabla f]$ and
   $H=\frac1{n_0}\sum (f(z_i)-\bar f)z_iz_i^\top\approx E[\nabla^2 f]$.
2. **Early rare-jump test** (if $<20\%$ of the values are exactly $0$). A rare jump is declared if at least $2$ and at most
   $5\%$ of the values form a tight cluster far above the bulk (threshold $\tau$ midway between the bulk maximum and the cluster
   minimum; cluster spread $<25\%$ of its height above the median; gap $>10\times$ the bulk range). With $\ge3$ such
   hits go to step 6 (basis: eigenvectors of $H^2/\mathrm{tr}H^2+g_1g_1^\top/|g_1|^2$).
3. **Gradient covariance and Poincaré test.** Forward differences ($h=10^{-5}$, base values reused) at
   $n_g=\max(8,\min(48,\lfloor1100/(d+1)\rfloor))$ exploration points (points with $f\ne0$ if $f$ has many zeros):
   $C=\frac1{n_g}\sum\nabla f\nabla f^\top$. For locally Lipschitz $f$ the Gaussian Poincaré inequality gives
   $\mathrm{Var}f\le E|\nabla f|^2=\mathrm{tr}C$; the ratio $\pi=\widehat{\mathrm{Var}}f/\mathrm{tr}C>1.5$ is used as the
   signal "jumps present". Basis: eigenvectors of $C$ if no jumps; otherwise eigenvectors of
   $M=\alpha\,C/\mathrm{tr}C+(1-\alpha)\tfrac12\big(H^2/\mathrm{tr}H^2+g_1g_1^\top/|g_1|^2\big)$, $\alpha=\min(1,1/\pi)$ (the share
   of the variance a smooth part can carry).
4. **Pre-integration mode** for piecewise-constant non-negative payoffs ($\ge20\%$ zeros, $f\ge0$, and more than half
   of the finite-difference gradients exactly zero; e.g. digital options). Direction $u=g_1/|g_1|$ (Stein: for a jump
   surface $E[\nabla f]$ is the averaged jump normal). Outer basis of $u^\perp$: eigenvectors of $PDP$,
   $P=I-uu^\top$, $D=\frac1{512}\sum_i (f(z_i+0.25v_i)-f(z_i))^2v_iv_i^\top$ ($v_i$ uniform on the sphere; a large step
   sees the jumps). For a line $y+tu$, $y\perp u$: the set $\{f\ne0\}$ is located on a grid made of 11 points on $[-7.5,7.5]$
   plus a step-$0.3$ grid over the range of $u\cdot z$ of the nonzero exploration points ($\pm1$),
   each boundary by batched bisection on "$f\ne0$" (to $2\cdot10^{-3}$, continued to $2\cdot10^{-5}$ when the value at
   the boundary does not vanish, i.e. at a jump); on each run $[a,b]$ two nodes of the Gauss rule of the truncated
   Gaussian weight decide whether $f$ is constant there (then $\int_a^bf\varphi=f\cdot(\Phi(b)-\Phi(a))$ exactly),
   otherwise a 16-node truncated-Gaussian Gauss rule (discretized Stieltjes + Golub–Welsch) is used. A 48-line pilot
   (outer net in basis $B$) learns the run structure; the mode is abandoned for step 5 if lines with support are
   fewer than half the fraction of nonzero values (support thinner than the grid), if jump boundaries occur on top
   of non-constant runs, or if the pilot estimate differs from the exploration mean by more than 3 combined standard
   errors; if the final estimate differs from the exploration mean by more than 5 standard errors of the latter, the
   exploration mean is returned instead. If every pilot line has one half-line run, later lines use a predicted bracket
   $\hat a(y)\pm\max(5\hat\sigma,0.02)$ (least squares on the first 6 outer coordinates; two evaluations verify the
   bracket, failures fall back to the grid). Line batches are nets sized to the remaining budget, combined with
   weights $n^2$.
5. **RQMC mode** (everything else, including options with kinks or barriers). If jumps are signalled, a first net of
   2048 points is evaluated and the rare test repeated on all $N(0,I)$ points; then the remaining budget is spent on
   power-of-two nets and every $N(0,I)$ point (exploration, first net, final nets) gets the same weight (for
   discontinuous integrands they are about equally informative). Otherwise (smooth/kink case) all the remaining budget
   (about $16384-1024-n_gd$ points) is one scrambled Sobol' sequence in the GPCA basis, and the estimate is its mean
   (on kink surrogates this beat "more gradients + one $2^{13}$-point net" by 0.1–0.2 decades).
6. **Rare-jump mode.** $f=[f-c\,\mathbb 1\{f\ge\tau\}]+c\,\mathbb 1_R$, $R=\{f\ge\tau\}$, $c$ = cluster height above
   the median. (i) Cross-entropy stage: 1024 points from $N(\mu,I)$, $\mu$ = hit centroid. (ii) With the
   balance-heuristic weights $w(z)=\varphi_d(z)/\sum_j\frac{n_j}{N}q_j(z)$ over the components $N(0,I)$, $N(\mu,I)$, the
   weighted mean $m_c$ and covariance $\Sigma_c$ of the hits estimate the conditional law of $Z$ given $R$. Directions
   with conditional variance $\ge0.6$ are treated as free (for a region that is a cylinder over a subspace they have
   variance $1$ and zero conditional mean), so $m_c$ is projected on the span of the others; $u=m_c/|m_c|$. The
   eigenvectors of $\Sigma_c$ restricted to $u^\perp$ (shrunk towards $I$ when few hits), smallest variance first, give
   the outer coordinates. (iii) Line masses $M(y)=\sum_{\text{runs}}\Phi(t_2)-\Phi(t_1)$ of $R$ on $y+tu$: probe grid of
   step 0.25 over the hit range of $t$, 12 bisection steps per end, runs reaching the last probe extended to $t=8$;
   lines without a grid hit get one more probe at the predicted chord midpoint (an affine function of $y$ fitted on a
   pilot — exact for quadric regions, whose parallel chords have their midpoints on a hyperplane). A 64-line pilot
   ($y\sim N(0,I_{d-1})$ in the ordered coordinates) estimates the relative variance $V_L$ and the cost $c_L$ per line;
   $V_P$ is the smaller of the per-point relative variances of the indicator estimator under the current mixture and
   under the mean-shift proposal alone (from the cross-entropy batch). *Line mode* if $V_Lc_L<8V_P$ (the factor accounts
   for the much larger RQMC gain on the low-dimensional outer integrand of the lines) and not more than $90\%$ of the
   pilot lines hit $R$ (if almost every line hits, $R$ is half-space-like and mean-shift sampling is near-optimal):
   about $85\%$ of the remaining budget goes to a net of lines and the rest to $N(0,I)$ points for the first part;
   estimate $\overline{f-c\mathbb 1_R}+c\,\overline{M(y)}$; the line estimate of $c\,P(R)$ is cross-checked against the
   balance-heuristic point estimate from all point samples (unbiased, with an empirical standard error) and replaced
   by it if they differ by more than 3 standard errors (guard against parts of $R$ missed by the probes). Otherwise
   *point mode*: if the per-point relative variance of the indicator under the mean-shift
   proposal (estimated on the cross-entropy batch) is below $1/4$ of that of plain sampling, $(1-p)/p$, $80\%$ of the remaining budget comes from $N(m_c,I)$ (net in the basis,
   shifted) and the rest from $N(0,I)$; the first part is averaged over the $N(0,I)$ points and $c\,P(R)$ is the
   balance-heuristic estimate $\frac cN\sum_i\mathbb 1_R(z_i)/\sum_j\frac{n_j}{N}\frac{q_j(z_i)}{\varphi_d(z_i)}$ over all
   points. Otherwise the remaining budget goes to $N(0,I)$ nets and $E[f]$ is the balance-heuristic estimate over all
   points. (On 50 surrogate runs with tail ellipses/paraboloids, $p\approx0.3\%$, this choice logic gave mean
   $\log_{10}$ error $-2.27$ versus $-1.97$ for the conservative variant of test 4.)
7. **Robustness.** A failing phase raises; the driver then spends whatever budget is left on an RQMC net and combines it
   with the best estimate so far; the output is always finite. Run time 1–4 s per instance (limit 30 s).

**Estimators are unbiased** up to the bisection and Gauss-rule errors in steps 4 and 6: scrambled nets are unbiased,
the balance-heuristic estimators are unbiased for deterministic component sizes (one component is $N(0,I)$, so the
mixture density is positive everywhere), and the line masses of step 6 are exact up to the bisection tolerance.

---

## 2. Results and proofs

### R1 — the mixed-smoothness condition of GKLS Theorem 3 is sharp (Lean: `Cubature.gkls_mixed_condition_sharp`)

**Definitions used in the formal statement** (`Theory/Defs.lean`). Points of $\mathbb R^n$ are `Fin n → ℝ` with the
product Lebesgue measure. $D_ig(x)=\frac{d}{dt}g(x+te_i)|_{t=0}$ (classical partial derivative, Mathlib `lineDeriv`);
for a list $l=[i_1,\dots,i_k]$, `iterPartial l g` $=D_{i_1}\cdots D_{i_k}g$ and `PartialsExist l g` says every one of these
partial derivatives exists at every point; `multiIndex l` is the multi-index $\alpha$ of $l$. `CMix r g`
($=\mathcal C^r_{\mathrm{mix}}$): for **every** list $l$ with `multiIndex l` $\le r$, the derivatives exist everywhere and
`iterPartial l g` is continuous (all orders of differentiation). `WMixCMix r p ζ g`
($=\mathcal W^r_{n,p,\zeta,\mathrm{mix}}\cap\mathcal C^r_{\mathrm{mix}}$): `CMix r g` and
$\int|D^\alpha g|^p\zeta_{n,\alpha}<\infty$ for every $\alpha\le r$ — for a function in $\mathcal C^r_{\mathrm{mix}}$ the weak
derivatives $D^\alpha g$, $\alpha\le r$, are the classical ones (integration by parts coordinate by coordinate), so
this is exactly the intersection of the two GKLS spaces. `preint j ρ f` $=P_jf$, with $x=(x_j,x_{-j})$ encoded by
`Fin.insertNth j x_j x_{-j}`; `zeroSetProjection j φ` $=U_j$; `gklsH` is the function $h$ of (h), with
$\gamma=[\gamma^{(1)},\dots,\gamma^{(a)}]$ a list of lists.

**Theorem R1.** Let $d=n+1\ge2$, $j\in\{1,\dots,d\}$, $p\in[1,\infty)$, and let $r\in\mathbb N^d$ satisfy
$1\le r_j<\sum_{k\ne j}r_k$. Let $\rho$ be the standard Gaussian density and $\zeta_i=\rho$ for all $i$. Then there exist
$\theta,\phi:\mathbb R^d\to\mathbb R$ and $\psi:\mathbb R^{d-1}\to\mathbb R$ such that

1. $\theta,\phi\in\mathcal W^r_{d,p,\zeta,\mathrm{mix}}\cap\mathcal C^r_{\mathrm{mix}}(\mathbb R^d)$;
2. $D_j\phi$ exists and is $>0$ everywhere, and $\phi(x_j,y)\to\infty$ as $x_j\to\infty$ for every $y$;
3. $\phi(x_j,y)=0\iff x_j=\psi(y)$ (so $U_j=\mathbb R^{d-1}$ and $\psi$ is the implicit function);
4. (h1) holds for every $h$ of the form (h) (all $\eta,\gamma,b,c$);
5. (h2) holds for every $h$ of the form (h) with arbitrary $a,b,c\in\mathbb N$, $\gamma^{(i)}\le r$, $\eta\le r$, and every
   $\alpha\le r$ with $\alpha_j=0$ (a superset of the family required by Theorem 3);
6. $P_jf\notin\mathcal C^{r_{-j}}_{\mathrm{mix}}(\mathbb R^{d-1})$ for $f=\theta\,\mathrm{ind}(\phi)$; and
7. for every list $l$ of coordinates of length $>r_j$, the iterated partial derivatives of $P_jf$ along $l$ do not all
   exist with all intermediate derivatives (along suffixes of $l$) continuous.

Since 1–5 are all hypotheses of GKLS Theorem 3 except $(\star)$, and 6 contradicts its conclusion, $(\star)$ cannot be
replaced by any weaker condition on $r$ (for $r_j\ge1$).

**Proof.** Put $m=r_j\ge1$, $s(y)=\sum_{k\ne j}y_k$,
$$\kappa(t)=t+(t_+)^{m+1},\qquad \theta\equiv1,\qquad \phi(x)=\kappa(x_j)-s(x_{-j}).$$

*(a) One-dimensional facts.* For $k\ge2$, $(t_+)^k$ is differentiable with derivative $k(t_+)^{k-1}$; hence for
$0\le a\le m$, $\kappa^{(a)}(t)=\alpha_at+\beta_a+c_a(t_+)^{m+1-a}$ with $c_a=(m+1)!/(m+1-a)!\ne0$. So
$\kappa\in C^m(\mathbb R)$, $\kappa'(t)=1+(m+1)(t_+)^m\ge1$, $|\kappa^{(a)}(t)|\le C(1+|t|)^{m+1}$, $\kappa$ is a strictly
increasing bijection of $\mathbb R$ ($\kappa(t)=t$ for $t\le0$, $\kappa(t)\ge t$), and with $\xi=\kappa^{-1}$ we have
$|\xi(s)|\le|s|$ and $\xi(s)<t\iff s<\kappa(t)$. Finally $\kappa^{(m)}(t)=\beta_m+(m+1)!\,t_+$ ($\beta_1=1$, $\beta_m=0$ for $m\ge2$) is not
differentiable at $0$, so $\kappa$ is not $C^{m+1}$ on any neighbourhood of $0$
(if it were, $\kappa^{(m)}$ would be differentiable at $0$).

*(b) Partial derivatives of $\theta,\phi$ (items 1, 2).* All partial derivatives of $\theta$ vanish. For $\phi$, along
the direction $e_i$: if $i=j$, $t\mapsto\phi(x+te_j)=\kappa(x_j+t)-s$; if $i\ne j$,
$t\mapsto\phi(x+te_i)=\kappa(x_j)-s-t$. By induction over the list $l$ (any order), for $l$ with at most $m$
occurrences of $j$: $D^l\phi=\phi$ if $l=[\,]$; $=\kappa^{(a)}(x_j)$ if $l$ consists of $a\ge1$ copies of $j$;
$=-1$ if $l=[k]$, $k\ne j$; $=0$ otherwise — and every partial derivative along the way exists. All of these are
continuous, so $\theta,\phi\in\mathcal C^r_{\mathrm{mix}}$ (every $l$ with multi-index $\le r$ has at most $r_j=m$ copies of
$j$). Every such derivative is bounded by $C e^{a\sum_k|x_k|}$, and
$e^{a|t|}\rho(t)\le e^{a^2/2}(\rho(t-a)+\rho(t+a))$ is integrable, so by Fubini/Tonelli for products
$\int|D^l\phi|^p\prod_k\rho(x_k)\,dx<\infty$ (same for $\theta$): item 1. $D_j\phi=\kappa'(x_j)\ge1>0$ and
$\phi(x_j,y)=\kappa(x_j)-s(y)\to\infty$: item 2.

*(c) Implicit function, (h1), (h2) (items 3–5).* $\phi(x_j,y)=0\iff\kappa(x_j)=s(y)\iff x_j=\psi(y):=\xi(s(y))$, so
$U_j=\mathbb R^{d-1}$, whose frontier is empty: (h1) is vacuous. For (h2), at the point $(\psi(y),y)$: $D^\eta\theta\in\{0,1\}$;
each factor $D^{\gamma}\phi$ is $0$ ($\gamma=[\,]$, since $\phi$ vanishes on its zero set), $\kappa^{(a)}(\xi)$, $-1$ or
$0$; $D_j\phi=\kappa'(\xi)\ge1$; and $\rho^{(c)}(\xi)=(-1)^c\mathrm{He}_c(\xi)\rho(\xi)$ (Hermite polynomial). Hence
$|h(y)|\le C(1+|\xi|)^Ne^{-\xi^2/2}\cdot$const is bounded, and $h$ is continuous (or at least measurable), so
$\int|h|^p\prod_k\rho(y_k)\,dy<\infty$ for every $a,b,c,\gamma,\eta,\alpha$.

*(d) The preintegrated function (items 6, 7).* For $y\in\mathbb R^{d-1}$,
$$P_jf(y)=\int_{\mathbb R}\mathrm{ind}(\kappa(t)-s(y))\rho(t)\,dt=\int_{\xi(s(y))}^\infty\rho=G(s(y)),\qquad
G:=\bar\Phi\circ\xi,\ \ \bar\Phi(u)=\int_u^\infty\rho .$$
For any $H:\mathbb R\to\mathbb R$, $(H\circ s)(y+te_i)=H(s(y)+t)$ ($i$ is a coordinate of $\mathbb R^{d-1}$, all enter
$s$ with coefficient 1), so $D_i(H\circ s)=H'\circ s$, and $D_i(H\circ s)$ exists at $y$ iff $H$ is differentiable at
$s(y)$. By induction, along any list $l$ of length $k$, $D^l(H\circ s)=H^{(k)}\circ s$ and the partial derivatives exist
everywhere iff $H,H',\dots,H^{(k-1)}$ are differentiable on $\mathbb R$ ($s$ is onto). Suppose item 7 fails for some $l$
of length $>m$; restricting to the suffix of length $m+1$, $G^{(i)}$ is differentiable for $i\le m$ and
$G^{(i)}\circ s$ continuous for $i\le m+1$; since $s$ has the continuous right inverse $\sigma\mapsto\sigma e_1$,
$G^{(i)}$ is continuous, i.e. $G\in C^{m+1}(\mathbb R)$. Now $G\circ\kappa=\bar\Phi\circ\xi\circ\kappa=\bar\Phi$, so by the
chain rule at $0$ ($\kappa(0)=0$, $\kappa'(0)=1$) $G'(0)=\bar\Phi'(0)=-\rho(0)\ne0$. By the $C^{m+1}$ inverse function
theorem $G$ has a local inverse $L$, $C^{m+1}$ near $G(0)$, with $L(G(v))=v$ for $v$ near $0$; as $\kappa$ is
continuous with $\kappa(0)=0$, $\kappa=L\circ G\circ\kappa=L\circ\bar\Phi$ near $0$, and $\bar\Phi\in C^\infty$, so $\kappa$
is $C^{m+1}$ near $0$ — contradicting (a). This proves item 7. For item 6, since
$\sum_{k\ne j}r_k\ge m+1$, the list $l$ containing each coordinate $k$ of $\mathbb R^{d-1}$ exactly $r_{-j,k}$ times has
multi-index $r_{-j}$ and length $\ge m+1$; if $P_jf\in\mathcal C^{r_{-j}}_{\mathrm{mix}}$, all its suffixes (multi-index
$\le r_{-j}$) have existing, continuous iterated derivatives, contradicting item 7. $\square$

**Formalization.** `Theory/Statements.lean` (statement), `Theory/Proofs.lean` (same statement; proof assembles
`Theory/R1Hyp.lean`: items 1–5, `Theory/R1Conclusion.lean`: items 6–7, `Theory/R1Kappa.lean`: part (a),
`Theory/R1Setup.lean`: the counterexample). Mathlib ingredients: `lineDeriv`, `gaussianPDFReal`,
`Polynomial.deriv_gaussian_eq_hermite_mul_gaussian`, `Integrable.fintype_prod`, `ContDiffAt.to_localInverse`,
`contDiff_of_differentiable_iteratedDeriv`. Checked with `lake comparator` (kernel, identical statements, axioms
`propext`, `Quot.sound`, `Classical.choice` only).

**Corollary (QMC regime, informal consequence of R1).** QMC/sparse-grid error bounds for the preintegrated integrand
need $P_jf$ in a space of dominating mixed smoothness of order one in all $d-1$ remaining variables, i.e.
$r_{-j}=(1,\dots,1)$. Via GKLS Theorem 3 this requires $r_j\ge d-1$ derivatives of $\theta,\phi$ in the preintegration
variable, and by R1 (with $r_{-j}=(1,\dots,1)$, $r_j=d-2$) this cannot be reduced: there are $\theta,\phi$ with
$d-2$ continuous derivatives in $x_j$ (and all mixed ones) for which $P_jf\notin\mathcal C^{(1,\dots,1)}_{\mathrm{mix}}$.
The required one-dimensional smoothness grows linearly with the dimension.

### R2 — remark (not formalized): the kink version
With $\theta=\phi$ (kinks, $f=\max(\phi,0)$) and the same $\phi$, a direct computation gives
$\frac{d}{ds}P_jf=-\bar\Phi(\xi(s))=-G(s)$ (with $P_jf$ written as a function of $s=s(y)$), so
$P_jf\in C^{m+1}\setminus C^{m+2}$ along $s$: for kinks the loss caused by limited smoothness in $x_j$ is one order
smaller than for jumps. (Computation only; we make no claim about the conditions of the kink theorems of
Griebel–Kuo–Sloan, Math. Comp. 82 (2013) and 86 (2017).)

### R3 — remark (not formalized): Poincaré test for discontinuities
For $Z\sim N(0,I_d)$ and $f$ locally Lipschitz with $E|\nabla f|^2<\infty$, $\mathrm{Var}f(Z)\le E|\nabla f(Z)|^2$
(Gaussian Poincaré inequality; H. Chernoff, Ann. Probab. 9 (1981) 533–535, extended to $\mathbb R^d$ by
tensorization). A jump of height $J$ across a surface $S$ makes the distributional gradient singular:
finite differences with step $h\to0$ see only the absolutely continuous part, so $\mathrm{tr}\,C$ can be far below
$\mathrm{Var}f$; the program uses $\widehat{\mathrm{Var}}/\widehat{\mathrm{tr}\,C}>1.5$ as a (heuristic, sampled) signal.

### R4 — remark (not formalized): unbiasedness
The scrambled-net estimators (Owen's scrambling makes each point uniformly distributed: A. B. Owen 1995, 1997), the
balance-heuristic estimator of step 6 (E. Veach, L. Guibas, SIGGRAPH 1995) (deterministic counts $n_j$,
$\sum_j n_jq_j/N>0$ everywhere because one component is $N(0,I)$) and the line estimator of step 6 (outer points from a
scrambled net mapped to $N(0,I_{d-1})$) are unbiased up to the bisection tolerances: an end point known to within
$\delta$ changes a line mass by at most $\varphi_{\max}\delta$ ($\delta=0.25\cdot2^{-12}\approx6\cdot10^{-5}$ in step 6,
$2\cdot10^{-5}$ at jumps in step 4); the Gauss rule of step 4 is exact on constant runs.

---

## 3. Comparison with known human results

| Result | Closest human results (source, theorem) | Class | Why |
|---|---|---|---|
| R1 | GKLS 2018 (J. Comput. Appl. Math. 344, arXiv:1712.00920), **Theorem 3** (anchor A-GKLS) | **stronger (optimality)** | GKLS prove *sufficiency* of $r_j\ge\sum_{k\ne j}r_k\ge1$; R1 proves that for every $r$ with $1\le r_j<\sum_{k\ne j}r_k$ the conclusion fails for some $(\theta,\phi)$ satisfying every other hypothesis (Gaussian $\rho$, admissible weights, all $p$). This is a rigorous proof that the registered assumption cannot be weakened, which the authors left open (proof remark after Theorem 3). |
| R1 | GKLS 2018, Theorem 2 (isotropic) | complementary | No loss in the isotropic scale ($P_jf\in C^{r}$ when $\theta,\phi\in C^r$); our example is consistent ($P_jf\in C^{m}$, $\phi\in C^m$). R1 shows the loss appears only in the mixed scale. |
| R1 | Griebel–Kuo–Sloan, Math. Comp. 82 (2013) and Note, Math. Comp. 86 (2017), Thm 1 (kinks, monotone case) | incomparable | Those concern $\max(\phi,0)$; R2 indicates the analogous obstruction is shifted by one order for kinks. |
| R1 | Gilbert–Kuo–Sloan, arXiv:2112.11621, Theorem 1 (anchor A-GKS) | incomparable | GKS show loss of smoothness when **monotonicity** fails (square-root singularity); R1 shows loss of *mixed* smoothness even when monotonicity holds ($D_j\phi\ge1$ everywhere) and everything is globally well posed ($U_j=\mathbb R^{d-1}$), caused only by limited smoothness in the preintegration variable. |

Classification of R1 against the anchor: in "assumptions × conclusion", R1 is a counterexample/optimality statement for
exactly the hypotheses of GKLS Theorem 3 (and even stronger hypotheses: (h2) for a superset of the $h$-family, $C^r_{\mathrm{mix}}$
in every order of differentiation), with a stronger conclusion than needed (no derivative of order $>r_j$ in any order).
The value: Target E of the task ("构造反例，证明这个条件不能再弱"); it also quantifies the price of preintegration for
QMC (corollary above).

Literature check (arXiv API, queries `preintegration AND smoothness`, `preintegration AND mixed`,
`pre-integration AND quasi-Monte Carlo`, `"smoothing by preintegration"`, run during this session): besides the anchor
papers, the closest result is **Gilbert, Kuo, Sloan, *Analysis of preintegration followed by quasi-Monte Carlo
integration for distribution functions and densities*, arXiv:2112.10308 (v5)**. Its Assumption 1 requires
$\phi\in\mathcal H^{(\nu_0,\nu)}_{d+1}\cap C^{(\nu_0,\nu)}$ with $\nu_0=|\nu|+1$ derivatives in the preintegration
variable, and its Theorem 3 concludes $P_0\,\mathrm{ind}(t-\phi)\in\mathcal H^\nu_d\cap C^\nu(\mathbb R^d)$; the authors
remark after the proof that $\nu_0=|\nu|$ would suffice for Theorem 3. This is the same type of condition as $(\star)$
(smoothness in the preintegration variable at least the total mixed order of the others). Our example gives
$P_0\,\mathrm{ind}(t-\phi)=1-P_0\,\mathrm{ind}(\phi-t)\notin C^\nu$ whenever $\nu_0<|\nu|$ (shift $\kappa$ by $t$), so it
indicates that $\nu_0\ge|\nu|$ cannot be lowered there either; we have **not** verified (or formalized) their
Assumption 2 (a family of $h$-type conditions similar to GKLS (h2)) for the example, so this is a remark only. Other
hits (Liu–Owen arXiv:2202.02682; Liu arXiv:2212.13232; Gilbert–Kuo–Sloan arXiv:2112.11621; density-estimation papers
arXiv:2402.11807, 2510.22493; arXiv:2604.03122; arXiv:2103.16075 on first-order mixed spaces) do not address
necessity of $(\star)$. No result proving necessity of $(\star)$ was found.

---

## 4. Connection with the experiments

* **Which hidden families satisfy the assumptions of R1 / GKLS.** All hidden instances have analytic pieces ($r=\infty$),
  so the smoothness obstruction of R1 does not occur there; the relevant GKLS hypothesis is monotonicity. Option payoffs
  are monotone (up to discretization effects) along the "level" direction (raising all Brownian increments), which the
  program finds as the top GPCA eigenvector or, for piecewise-constant payoffs, as the Stein direction $E[\nabla f]$:
  the support of $f$ along such lines is a half-line (call, digital, down-and-out) or an interval (double knock-out).
  The program uses exact preintegration (step 4) only for piecewise-constant payoffs (digital), where the line
  integral $c\,(\Phi(b)-\Phi(a))$ is exact up to the bisection tolerance. For payoffs with kinks we measured that option
  payoffs along lines have sharp local-volatility bends: per-line Gauss rules with 8–24 nodes have $0.1$–$0.4\%$ rms
  relative error (call sample, 12 lines against a 768-node composite reference), which, with the few hundred lines the
  budget allows, is not better than RQMC on $f$ itself; these families therefore use RQMC in the GPCA basis. Closed
  jump surfaces (H3, H3t, C1, C1t) and saddle kinks violate monotonicity in every direction (GKS); there the program
  relies on RQMC in a jump-aware basis (step 3) or, for rare tail regions, on exact line masses
  $\Phi(t_2)-\Phi(t_1)$ of the region (step 6).
* **Measured errors.** Public feedback set (34 instances, one run each, final algorithm = test 8; score 55.8 on the
  100-point scale, reference 50): category scores C1 62.3, C1t 62.2, C2 52.0, C3 42.1, C4 45.7, C5 — (geometric-mean
  error ratio to the reference 1.17; "—" is printed when plain Monte Carlo beats the reference on a category and our
  gain there is negative), C6 73.1, H1 27.5, H2 59.9, H3 42.1, H3t 53.6, call 51.0, digital 71.8, double knock-out 59.4,
  down-and-out 57.8. Earlier variants scored 57.0, 55.1, 57.5, 56.2, 54.5, 55.1, 55.8; individual family scores move
  by up to $\pm30$ points between variants that differ only in their random streams, i.e. single-run errors scatter by
  about one decade, so only large effects are visible. On the 22 samples, typical single-run $\log_{10}$ relative
  errors: smooth/kink families $-3$ to $-5.7$, closed jumps $-2.9$ to $-4.4$, rare tail jumps $-1.4$ to $-3.3$, options
  $-0.9$ (double knock-out) to $-2.7$. For the rare-jump line mode, an experiment on a surrogate tail ellipse (exact
  value by quadrature) confirms the mechanism of step 6: with the correct ordering of the outer coordinates the
  line-mass integral reaches relative errors $3\cdot10^{-4}$, $5\cdot10^{-5}$, $10^{-5}$ with 256, 1024, 4096 lines,
  versus $\sim10^{-2}$ with an arbitrary ordering — the outer integrand depends essentially on one coordinate; in the
  full pipeline the estimated direction $u$ leaks by $\approx0.1$ out of the region's subspace (sampling noise of
  the hit covariance), which limits the rare part to $\sim10^{-3}$–$10^{-2}$.
* **What R1 predicts for preintegration + QMC in general.** For QMC theory on the preintegrated integrand one needs
  $P_jf$ with first-order mixed smoothness in all $d-1$ variables; GKLS Theorem 3 guarantees this when $\theta,\phi$ have
  $d-1$ derivatives in the preintegration variable, and R1 shows that $d-2$ do not suffice in general (for $d\ge3$). Our instances are analytic, so this
  is satisfied; the binding constraints in practice were monotonicity (which fails for closed surfaces) and the cost of
  accurate one-dimensional integration.
