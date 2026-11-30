# Theory document: Gaussian cubature of piecewise smooth functions

This document has two parts. Part I (Sections 0–4) is the theory, formalized in Lean. It solves **Target F (kink
case, vertical-order condition) on the registered class K in every dimension $d\ge2$**, with the full GKLS
conclusion: the classical mixed-smoothness part and the Gaussian-weighted mixed Sobolev part, for all $j$,
$\boldsymbol r$ and $p\in[1,\infty)$. This includes the boundary case $r_j=\sum_{k\ne j}r_k-1$, which the task lists
as open. Together with the registered counterexamples K-K, it characterizes the kink case on K exactly. Part II
(Section 5) describes the submitted program exactly and relates it to the theory and to measurements.

Formalization: `theory/formal/Theory/Statements.lean` (statements) and `theory/formal/Theory/Proofs.lean`
(proofs).

- The $d=2$ modules are `Gauss`, `Kink`, `Root`, `Jump`, `Main`, `Temperate`, `Sobolev`, `Example`.
- The general-$d$ modules are `GeneralD/Defs`, `Mix`, `Comp`, `Root`, `Jump`, `Main`, `Sobolev`, `Example`.

`python3 /workspace/tools/lean_check.py` reports `LEAN-CHECK: 6/6 proved results accepted`. The only axioms used
are `propext`, `Quot.sound` and `Classical.choice`.

| No. | Statement (short) | Lean name | Status | Relation to human results |
| --- | --- | --- | --- | --- |
| **R6** | **all $d\ge2$, class K, $r_j\ge\max(1,\sum_{k\ne j}r_k-1)$ ⟹ $P_jf\in\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}\cap\mathcal W^{\boldsymbol r_{-j}}_{d-1,p,\rho,\mathrm{mix}}$ for all $p\in[1,\infty)$, with polynomially bounded mixed derivatives (full conclusion, boundary case included)** | `Cubature.kink_preint_mixed_general` | proved | **stronger than A-GKLS Thm 3 on the registered subclass K, all parameters; with K-K an exact characterization** |
| R7 | the hypotheses of R6 are satisfiable for all $d,\boldsymbol r$ ($\varphi=t+\sum_k\sin y_k$) | `Cubature.kink_hypotheses_example_general` | proved | sanity check |
| R1 | $d=2$ kink, $D_1\varphi\ge\delta$: $P'(y)=\int_{\{\varphi(\cdot,y)>0\}}\partial_2\varphi\,\rho$ (no boundary term) | `Cubature.kink_preint_hasDerivAt` | proved | equal (known formula, GKS17/GKLS) |
| R2 | $d=2$: $P_1f\in C^{r_2}(\mathbb R)$ under (A1)–(A4), which are weaker than K with $r_1\ge\max(1,r_2-1)$ | `Cubature.kink_preint_contDiff_boundary` | proved | special case of R6 (isotropic hypotheses, slightly more general than K) |
| R3 | $d=2$: R2 plus polynomial growth of $P^{(k)}$ and $P\in\mathcal W^{r_2}_{1,p,\rho}$ for all $p$ | `Cubature.kink_preint_weightedSobolev` | proved | special case of R6 |
| R4 | the hypotheses of R2/R3 are satisfiable | `Cubature.kink_hypotheses_example` | proved | sanity check |
| R5 | exactness of the program's decompositions (rare-region split, band conditioning) | — | informal | standard (equal) |

---

## 0. Selected target and the registered anchors

**Target F (task statement).** For the kink $f=\max(\phi,0)$, prove that the conclusion of GKLS Theorem 3 holds
when $r_j\ge\max\big(1,\sum_{k\ne j}r_k-1\big)$. The task grades the extent of such a proof:

- in GKLS's full generality: tier I;
- on class K for all $d\ge2$, $j$, $\boldsymbol r$, $p$: tier II;
- on class K for $d=2$ (one transverse variable) with the full conclusion, or the classical part for all $d$:
  tier III.

**Our claim (tier II):** on class K we prove the full conclusion for every $d\ge2$, every $j$, every
$\boldsymbol r$ with $r_j\ge\max(1,\sum_{k\ne j}r_k-1)$, and every $p\in[1,\infty)$ (R6). Our condition is strictly
weaker than GKLS's $r_j\ge\sum_{k\ne j}r_k$, and the conclusion is the same, in fact slightly stronger: all mixed
derivatives are polynomially bounded and exist in every order of differentiation.

- The formal statement puts the vertical variable first. Every $j$ is covered after relabelling the coordinates.
- The case $\sum_{k\ne j}r_k=0$ is trivial and lies outside GKLS's range.
- The $d=2$ results R2/R3 (with slightly different, isotropic hypotheses) were proved first and are kept as
  independent formal theorems.

### 0.1 Anchor A-GKLS (checked against the source)

The anchor is A. Griewank, F. Y. Kuo, H. Leövey, I. H. Sloan, *High dimensional integration of kinks and jumps —
smoothing by preintegration*, J. Comput. Appl. Math. 344 (2018) 259–274, arXiv:1712.00920. The mixed theorem is
"Theorem 3" in the journal numbering, environment `thm:main2` in the arXiv source.

*Setting.* $D^{\boldsymbol\alpha}=\prod_k D_k^{\alpha_k}$ are weak derivatives. The weights are
$\zeta_{d,\boldsymbol\alpha}(\boldsymbol x)=\prod_k\zeta_{\alpha_k}(x_k)$ with continuous integrable
$\rho=\zeta_0\le\zeta_1\le\cdots$. The mixed space is
$\mathcal W^{\boldsymbol r}_{d,p,\boldsymbol\zeta,\mathrm{mix}}=\{g: D^{\boldsymbol\alpha}g\in
L_{p,\zeta_{d,\boldsymbol\alpha}}\ \forall\boldsymbol\alpha\le\boldsymbol r\}$. The space
$\mathcal C^{\boldsymbol r}_{\mathrm{mix}}$ consists of the functions whose classical derivatives
$D^{\boldsymbol\alpha}g$, $\boldsymbol\alpha\le\boldsymbol r$, are continuous everywhere.

*Theorem 3 (mixed smoothness).* Let $d\ge2$, $p\in[1,\infty)$, $j\in\{1,\dots,d\}$, let $\rho\in C^{r-1}$ be a
strictly positive density, and let $f=\theta\cdot\mathrm{ind}(\phi)$ with
$\theta,\phi\in\mathcal W^{\boldsymbol r}_{d,p,\boldsymbol\zeta,\mathrm{mix}}\cap\mathcal C^{\boldsymbol r}_{\mathrm{mix}}$.
Assume:

- $D_j\phi>0$ everywhere;
- $\phi\to\infty$ as $x_j\to\infty$;
- the decay/integrability conditions (19)–(21) on the functions $h$ built from $\psi$ and the derivatives of
  $\theta,\phi$, restricted to $\boldsymbol\gamma^{(i)}\le\boldsymbol r$, $\boldsymbol\eta<\boldsymbol r$,
  $\boldsymbol\alpha\le\boldsymbol r$;
- $r_j\ \ge\ \sum_{k\ne j}r_k\ \ge 1$.

Then $P_jf\in\mathcal W^{\boldsymbol r_{-j}}_{d-1,p,\boldsymbol\zeta,\mathrm{mix}}\cap\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}$.
The kink $\max(\phi,0)$ is the special case $\theta=\phi$ with the same conditions; GKLS remark after their
Theorem 2 that this is not sharp for $\theta=\phi$. In the proof sketch the authors explain that the requirement
$r_j\ge\sum_{k\ne j}r_k$ arises because $D^{\boldsymbol\alpha}P_jf$ contains $D_j^{|\boldsymbol\alpha|}\phi$.

*Restricted to K, $d=2$, $j=1$:* GKLS give $P_1f\in\mathcal W^{r_2}_{1,p,\rho}\cap C^{r_2}(\mathbb R)$ when
$r_1\ge r_2\ge1$.

### 0.2 Class K (task statement)

The weights are $\zeta_i=\rho$ (standard normal density), and $\phi\in\mathcal C^{\boldsymbol r}_{\mathrm{mix}}(\mathbb R^d)$.
There is $\delta>0$ with $D_j\phi\ge\delta$ everywhere, and there are $C,N$ with
$|D^{\boldsymbol\gamma}\phi(\boldsymbol x)|\le C(1+|\boldsymbol x|)^N$ for every $\boldsymbol\gamma\le\boldsymbol r$.

### 0.3 Other registered anchors used here

- **A-GKS17**: M. Griebel, F. Y. Kuo, I. H. Sloan, Math. Comp. 86 (2017) 1847–1854, Theorem 1. It treats the kink
  $\max(\phi,0)$ with $\phi\in\mathcal W^r_{d,p,\rho_d}\cap C^\infty$, $D_j\phi$ of one sign, plus boundary and
  integrability conditions, and concludes $P_jf\in\mathcal W^r_{d-1,p,\rho_{d-1}}$ (isotropic). Its proof uses the
  formula $D_kP_jf=\int_{\psi}^\infty D_k\phi\,\rho$.
- **K-K** (verified, unpublished; registered): for the kink, for every $d\ge2$, $j$ and $1\le r_j\le\sum_{k\ne j}r_k-2$
  there is $\phi\in$ K with $P_jf\notin\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}$. The case
  $r_j=\sum_{k\ne j}r_k-1$ is listed as open.
- **K-J** (verified, unpublished; registered): for jumps, $r_j\ge\sum_{k\ne j}r_k$ is necessary for the classical part.

### 0.4 Relation of our results to the anchors (summary)

On K, R6 gives the GKLS Theorem-3 conclusion for kinks under $r_j\ge\max(1,\sum_{k\ne j}r_k-1)$ instead of
$r_j\ge\sum_{k\ne j}r_k$, for all $d,j,\boldsymbol r,p$. The parameter set newly covered is the boundary case
$r_j=\sum_{k\ne j}r_k-1$ (with $r_j\ge1$). It is covered neither by GKLS nor by GKS17 (which needs $C^\infty$ and is
isotropic), and K-K leaves it open. Together with K-K (failure in K for $1\le r_j\le\sum_{k\ne j}r_k-2$), this gives
the **exact characterization** of the kink case on K: for $r_j\ge1$,

> $P_j\max(\phi,0)\in\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}$ for all $\phi\in$ K $\iff$ $r_j\ge\sum_{k\ne j}r_k-1$.

The result is dominated by no known result we found (Section 3).

---

## 1. Notation and hypotheses (as formalized)

- $\rho(t)=e^{-t^2/2}/\sqrt{2\pi}$ (`stdNormalPDF`).
- $\varphi:\mathbb R\times\mathbb R\to\mathbb R$, $(t,y)\mapsto\varphi(t,y)$; $t$ is the vertical (preintegration)
  variable, $y$ the transverse one.
- $P(y)=\int_{\mathbb R}\max(\varphi(t,y),0)\rho(t)\,dt$ (`preintKink φ y`).
- $\partial_1,\partial_2$ are the partial derivatives along coordinate lines, and
  $\partial_2^b\varphi(t,y)=\frac{d^b}{dy^b}\varphi(t,y)$ (`iteratedDeriv b (fun y' => φ (t, y')) y`).
- $D^i\varphi$ is the $i$-th Fréchet derivative (`iteratedFDeriv`), with $\|x\|=\max(|t|,|y|)$ on $\mathbb R^2$.

Fix $n\ge1$; it plays the role of $r_2$. The hypotheses are:

- **(A1)** $\varphi\in C^{n-1}(\mathbb R^2)$ (for $n=1$: continuous).
- **(A2)** For every $t$, $y\mapsto\varphi(t,y)$ is differentiable, and $\partial_2\varphi\in C^{n-1}(\mathbb R^2)$.
- **(A3)** For every $(t,y)$, $t\mapsto\varphi(t,y)$ is differentiable and $\partial_1\varphi(t,y)\ge\delta>0$.
- **(A4)** $|\partial_2^b\varphi(t,y)|\le C(1+|t|+|y|)^N$ for $0\le b\le n$.
- **(A5)** (only for R3) $\|D^i\varphi(x)\|\le C(1+\|x\|)^N$ for $0\le i\le n-1$.

**Lemma 1.1 (K ⟹ hypotheses).** Let $d=2$, $j=1$, $\boldsymbol r=(r_1,r_2)$ with $r_2=n\ge1$ and
$r_1\ge\max(1,n-1)$. Then every $\varphi\in$ K satisfies (A1)–(A5).

*Proof.* K provides continuous classical partials $D_1^aD_2^b\varphi$ for $a\le r_1$, $b\le r_2$. By Schwarz's theorem
in Peano's form (continuity of the mixed partials), the partials of a given multi-order exist in every order of
differentiation and coincide.

- (A1): every partial of total order $m\le n-1$ has $a\le n-1\le r_1$ and $b\le n-1<r_2$, so it exists and is
  continuous. A function with continuous partial derivatives of all orders $\le m$ is $C^m$.
- (A2): $\partial_2\varphi$ has the partials $D_1^aD_2^{b+1}\varphi$ with $a+b\le n-1$, hence $a\le r_1$ and
  $b+1\le r_2$.
- (A3): this is $D_1\varphi\ge\delta$, which holds since $r_1\ge1$.
- (A4): this is the growth bound for $\boldsymbol\gamma=(0,b)$, $b\le r_2$.
- (A5): $\|D^i\varphi\|$ is bounded by a constant times the maximum of the order-$i$ partials, and those have
  $\boldsymbol\gamma\le\boldsymbol r$. ∎

The formal theorems therefore assume less than K. In particular they never use the top mixed derivative
$D_1^{r_1}D_2^{r_2}\varphi$ that the mixed space contains.

---

## 2. Results and proofs

The proofs below follow the Lean proofs step by step. The lemma names refer to `theory/formal/Theory/*.lean`.

### Lemma 2.1 (Gaussian domination; `Gauss.lean`)

$\int(1+|t|)^N\rho(t)\,dt<\infty$ for every $N$. If $|y-y_0|<1$, then $(1+|t|+|y|)^N\le(2+|y_0|)^N(1+|t|)^N$. So
(A4) gives, locally in $y$, an integrable majorant $K(1+|t|)^N\rho(t)$ that does not depend on $y$.

### Lemma 2.2 (the kink location; `Root.lean`)

Assume (A3) and continuity of $\varphi$.

1. *Uniform monotonicity.* By the mean value theorem, $\varphi(t_2,y)-\varphi(t_1,y)\ge\delta(t_2-t_1)$ for
   $t_1\le t_2$.
2. *The root.* By the intermediate value theorem on $[-|\varphi(0,y)|/\delta,\ |\varphi(0,y)|/\delta]$ there is a
   unique $\psi(y)$ with $\varphi(\psi(y),y)=0$. It satisfies $|\psi(y)|\le|\varphi(0,y)|/\delta$, and
   $\{t:\varphi(t,y)>0\}=(\psi(y),\infty)$.
3. *Continuity.* Since $\varphi(\psi(y),y)=0=\varphi(\psi(y_0),y_0)$, item 1 gives
   $\delta|\psi(y)-\psi(y_0)|\le|\varphi(\psi(y_0),y)-\varphi(\psi(y_0),y_0)|\to0$.
4. *Smoothness.* If $\varphi\in C^k$ with $k\ge1$, then $\psi\in C^k$ and
   $\psi'(y)=-\partial_2\varphi/\partial_1\varphi$ at $(\psi(y),y)$. To see this, apply the bivariate implicit
   function theorem (Mathlib `implicitFunctionOfBivariate`, using $\partial_1\varphi\ne0$). Its local solution
   coincides with $\psi$ near $y_0$ by local uniqueness and the continuity from item 3. Differentiating
   $\varphi(\psi(y),y)\equiv0$ gives the formula for $\psi'$, and bootstrapping in $k$ gives $\psi\in C^k$.

### R1 — first derivative without boundary term (`Cubature.kink_preint_hasDerivAt`)

**Theorem.** Assume:

- $\varphi$ is continuous and satisfies (A3);
- $y\mapsto\varphi(t,y)$ is differentiable and $\partial_2\varphi$ is continuous on $\mathbb R^2$;
- $|\varphi|,|\partial_2\varphi|\le C(1+|t|+|y|)^N$.

Then $P$ is differentiable at every $y$, with
$$P'(y)=\int_{\{t:\varphi(t,y)>0\}}\partial_2\varphi(t,y)\rho(t)\,dt .$$

*Proof.* Let $F(y,t)=\max(\varphi(t,y),0)\rho(t)$.

- *Lipschitz bound.* For $|y-y_0|<1$, the inequality $|\max(a,0)-\max(b,0)|\le|a-b|$, the mean value theorem in
  $y$ and Lemma 2.1 give $|F(y,t)-F(y',t)|\le K(1+|t|)^N\rho(t)|y-y'|$. The Lipschitz constant is integrable in $t$.
- *Pointwise derivative.* If $\varphi(t,y_0)\ne0$, then near $y_0$ the function $F(\cdot,t)$ equals
  $\varphi(t,\cdot)\rho(t)$ or $0$. So it is differentiable at $y_0$ with derivative
  $\mathbf 1\{\varphi(t,y_0)>0\}\partial_2\varphi(t,y_0)\rho(t)$.
- *Exceptional set.* By Lemma 2.2, $\{t:\varphi(t,y_0)=0\}=\{\psi(y_0)\}$ is a null set.

The Lipschitz form of differentiation under the integral sign (Mathlib
`hasDerivAt_integral_of_dominated_loc_of_lip`) gives the claim. There is no boundary term, because the integrand
vanishes continuously at the kink. ∎

### Tail integrals (`Jump.lean`)

For continuous $\theta$ with polynomial growth, let $T[\theta](s,y)=\int_s^\infty\theta(t,y)\rho(t)\,dt$.

- $T[\theta]$ is jointly continuous. This is dominated convergence: for every $t\ne s_0$ the integrand converges.
- $\partial_sT[\theta](s,y)=-\theta(s,y)\rho(s)$, by the fundamental theorem of calculus.
- If $\partial_2\theta$ is continuous with polynomial growth, then $\partial_yT[\theta]=T[\partial_2\theta]$, by
  dominated differentiation.

Both partial derivatives are continuous, so $T[\theta]$ is strictly differentiable (Mathlib
`hasStrictFDerivAt_uncurry_coprod`). The chain rule along $y\mapsto(\psi(y),y)$ then gives, for $\psi\in C^1$,
$$\frac{d}{dy}T[\theta](\psi(y),y)=-\theta(\psi(y),y)\rho(\psi(y))\psi'(y)+T[\partial_2\theta](\psi(y),y).\tag{2.1}$$
This is the jump-type preintegral: $J[\theta](y):=\int_{\{\varphi(\cdot,y)>0\}}\theta\rho=T[\theta](\psi(y),y)$.

### Lemma 2.3 (jump lemma; `contDiff_tailInt_comp`)

For $m\ge0$, assume:

- $\theta\in C^{m+1}(\mathbb R^2)$;
- $\psi\in C^{m+1}(\mathbb R)$;
- $\partial_2^b\theta$ has polynomial growth for $b\le m+1$.

Then $y\mapsto T[\theta](\psi(y),y)$ is in $C^{m+1}$.

*Proof.* The proof is by induction on $m$, using (2.1).

- *The boundary term* $\theta(\psi,y)\rho(\psi)\psi'$ is $C^m$: $\theta\in C^{m+1}$ is composed with a $C^{m+1}$ map,
  $\rho$ is smooth, and $\psi'\in C^m$.
- *The integral term, $m=0$:* $T[\partial_2\theta](\psi(y),y)$ is continuous by joint continuity.
- *The integral term, $m\ge1$:* apply the induction hypothesis to $\partial_2\theta\in C^m$ and $\psi\in C^m$. The
  growth of $\partial_2^b(\partial_2\theta)$ for $b\le m$ is assumed.

So the derivative is $C^m$, which is the claim. ∎

The point of the count is that each transverse derivative costs one vertical derivative only through $\psi$.
Starting from $\theta=\partial_2\varphi$ (R2 below), the vertical regularity needed is that of $\psi$, i.e. of
$\varphi$: $C^{n-1}$, not $C^n$.

### R2 — boundary case, classical part (`Cubature.kink_preint_contDiff_boundary`)

**Theorem.** Under (A1)–(A4), $P\in C^n(\mathbb R)$.

*Proof.* By R1 and Lemma 2.2, $P'(y)=T[\partial_2\varphi](\psi(y),y)$.

- *$n=1$:* $P'$ is continuous by the joint continuity of $T$ and the continuity of $\psi$, so $P\in C^1$.
- *$n=m+2\ge2$:* take $\theta=\partial_2\varphi$. Then $\theta\in C^{m+1}$ by (A2), and $\psi\in C^{n-1}=C^{m+1}$ by
  (A1) and Lemma 2.2. The growth of $\partial_2^b\theta=\partial_2^{b+1}\varphi$ for $b\le m+1$ is (A4), since
  $b+1\le n$. Lemma 2.3 gives $P'\in C^{n-1}$, so $P\in C^n$. ∎

**Corollary (Target F, classical part, $d=2$).** Let $\phi\in$ K with $d=2$, $j=1$, $r_2\ge1$ and
$r_1\ge\max(1,r_2-1)$. Then $P_1\max(\phi,0)\in C^{r_2}(\mathbb R)=\mathcal C^{\boldsymbol r_{-1}}_{\mathrm{mix}}(\mathbb R)$.
This follows from Lemma 1.1 and R2.

### R3 — full conclusion with the weighted Sobolev part (`Cubature.kink_preint_weightedSobolev`)

**Theorem.** Under (A1)–(A5) the following hold:

- $P\in C^n$;
- there are $C',N'$ with $|P^{(k)}(y)|\le C'(1+|y|)^{N'}$ for all $k\le n$ and $y$;
- for all $k\le n$ and $p\in[1,\infty)$, the function $|P^{(k)}|^p\rho$ is integrable.

*Proof (`Temperate.lean`, `Sobolev.lean`).* Define the class $TG_k$: $f\in C^k$ and
$\|D^if(x)\|\le C(1+\|x\|)^N$ for $i\le k$.

1. *Closure of $TG_k$.* It is closed under sums, products, negation, pairing and directional derivatives. It is
   also closed under composition $g\circ f$, by Mathlib's Faà di Bruno bound, even when $g$ is controlled only on a
   set containing the range of $f$. This covers $x\mapsto1/x$ on $[\delta,\infty)$ (range of $\partial_1\varphi$)
   and $\exp$ on $(-\infty,0]$ (for $\rho$).
2. *Integration in one variable.* If $f'\in TG_k$ and $f$ has polynomial growth, then $f\in TG_{k+1}$. Also,
   $\rho$ has temperate growth.
3. *The root.* $|\psi(y)|\le|\varphi(0,y)|/\delta$ and
   $\psi'=\big(-\partial_2\varphi\cdot(\partial_1\varphi)^{-1}\big)(\psi(y),y)$. With (A5) and item 1 this gives,
   inductively, $\psi\in TG_{n-1}$.
4. *Jump lemma with bounds.* Redoing Lemma 2.3 with quantitative bounds (the boundary term is in $TG$ by item 1,
   and the tail integral is bounded through Lemma 2.1) gives $P\in TG_n$. This is the polynomial growth of every
   $P^{(k)}$, $k\le n$.
5. *Integrability.* $|P^{(k)}|^p\rho\le C'^p(1+|y|)^{N'\lceil p\rceil}\rho$, which is integrable. ∎

Since $P\in C^n$, its weak derivatives are the classical ones. The last claim is therefore exactly
$P\in\mathcal W^{n}_{1,p,\boldsymbol\zeta}$ with all $\zeta_i=\rho$, i.e. the class-K weights.

**Corollary (Target F, full conclusion, $d=2$).** For $\phi\in$ K, $d=2$, $j\in\{1,2\}$, $r_{-j}\ge1$,
$r_j\ge\max(1,r_{-j}-1)$ and $p\in[1,\infty)$:
$$P_j\max(\phi,0)\in\mathcal W^{\boldsymbol r_{-j}}_{1,p,\boldsymbol\zeta,\mathrm{mix}}\cap\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}(\mathbb R).$$
This follows from Lemma 1.1 and R3, with $j=2$ obtained by swapping coordinates. Combined with K-K, the condition
is sharp in $d=2$.

### R4 — non-vacuity (`Cubature.kink_hypotheses_example`)

For every $n$, $\varphi(t,y)=t+\sin y$ satisfies (A1)–(A5) with $\delta=1$. So the hypotheses of R2 and R3 are not
contradictory. This function is in K for every $\boldsymbol r$.

### R6 — general dimension, mixed smoothness, full conclusion (`Cubature.kink_preint_mixed_general`)

**Setting (`Theory/GeneralD/Defs.lean`).**

- Transverse variables $y\in\mathbb R^m$, $m=d-1\ge1$ (`Fin m → ℝ`, sup norm), and a vertical variable $t$.
- Partial derivatives are taken along coordinate lines: $\partial_t$ (`pdt`), $\partial_{y_k}$ (`pdk`, `pdy`).
- **$\mathrm{MixK}(a,\boldsymbol\beta)$** (inductive definition). $G$ is continuous with $|G|\le C(1+|t|+\|y\|)^N$.
  If $a>0$, $G$ is differentiable in $t$ and $\partial_tG\in\mathrm{MixK}(a-1,\boldsymbol\beta)$. If $\beta_k>0$,
  $G$ is differentiable in $y_k$ and $\partial_{y_k}G\in\mathrm{MixK}(a,\boldsymbol\beta-e_k)$. Unfolded, this says:
  every classical mixed partial with at most $a$ derivatives in $t$ and $\beta_k$ in $y_k$, in any order of
  differentiation, exists everywhere, is continuous and is polynomially bounded.
- **$\mathrm{MixB}(\boldsymbol\beta)$** is the same notion for functions of $y$ alone.
- $P=$ `preintKinkD φ`, and `iterPartial L` is the iterated partial along the list $L$.

**Lemma 1.2 (K ⟹ MixK).** Let $\phi\in$ K with orders $(r_t,\boldsymbol r)$. Then $\phi\in\mathrm{MixK}(r_t,\boldsymbol r)$
and $\partial_t\phi\ge\delta$.

*Proof.* K requires the classical derivatives $D^{\boldsymbol\gamma}\phi$, $\boldsymbol\gamma\le(r_t,\boldsymbol r)$, to
exist, to be continuous, and to be polynomially bounded. By the classical theorem on the symmetry of mixed partials
(Schwarz, in Peano's form, applied inductively), continuity of the mixed partials of a given multi-order implies
that the partials in every order of differentiation exist and coincide. This step is classical and is not
formalized; the formal statement assumes the all-orders form directly. ∎

**Theorem (R6).** Assume:

- $\phi\in\mathrm{MixK}(r_t,\boldsymbol r)$;
- $\partial_t\phi\ge\delta>0$;
- $r_t\ge1$ and $R:=\sum_kr_k\le r_t+1$.

Then $P(y)=\int\max(\phi(t,y),0)\rho(t)\,dt$ satisfies $P\in\mathrm{MixB}(\boldsymbol r)$. Moreover, for every list $L$
with at most $r_k$ occurrences of each $k$, and every $p\ge1$,
$$\int_{\mathbb R^m}\Big|\partial_{y_L}P(y)\Big|^p\prod_k\rho(y_k)\,dy<\infty .$$
In GKLS notation (weights $\zeta_i=\rho$), this is
$P\in\mathcal C^{\boldsymbol r}_{\mathrm{mix}}(\mathbb R^m)\cap\mathcal W^{\boldsymbol r}_{m,p,\boldsymbol\zeta,\mathrm{mix}}$.

*Proof (mirrors the Lean files `GeneralD/*.lean`).* Throughout, $|\boldsymbol\beta|=\sum_k\beta_k$.

**G1 (closure; `Mix.lean`).** $\mathrm{MixK}$ and $\mathrm{MixB}$ are closed under the following operations:

- lowering the orders;
- constants, sums, differences and products;
- $G\mapsto1/G$ when $G\ge\delta>0$.

Moreover, functions of $t$ alone with temperate growth, such as $\rho$, lie in every class. The proofs are by
strong induction on $a+|\boldsymbol\beta|$, using the product and quotient rules along coordinate lines.

**G2 (composition; `Comp.lean`).** Assume $G\in\mathrm{MixK}(a,\boldsymbol\beta)$ with $a\ge|\boldsymbol\beta|$, and
$\psi\in\mathrm{MixB}(\boldsymbol\beta)$. Then $y\mapsto G(\psi(y),y)\in\mathrm{MixB}(\boldsymbol\beta)$.

- *Chain rule.* Along a coordinate line,
  $\partial_k[G(\psi,y)]=\partial_tG(\psi,y)\,\partial_k\psi+\partial_kG(\psi,y)$. This comes from a two-variable
  chain rule built from continuous partials (`hasStrictFDerivAt_uncurry_coprod`).
- *Induction on $|\boldsymbol\beta|$.* $\partial_tG\in\mathrm{MixK}(a-1,\boldsymbol\beta)$ with
  $a-1\ge|\boldsymbol\beta-e_k|$; $\partial_k\psi\in\mathrm{MixB}(\boldsymbol\beta-e_k)$; and
  $\partial_kG\in\mathrm{MixK}(a,\boldsymbol\beta-e_k)$. G1 then closes the argument.

**G3 (kink location; `Root.lean`).** The root $\psi(y)$ of $\phi(\cdot,y)$ satisfies:

- *Existence and bounds.* It exists, is unique and is continuous, with $|\psi(y)|\le|\phi(0,y)|/\delta$
  (Lemma 2.2, coordinatewise).
- *Derivative.* Along each coordinate line, $\partial_k\psi=-\partial_k\phi/\partial_t\phi$ at $(\psi(y),y)$. This is
  the bivariate implicit function theorem with continuous partials, applied with the other coordinates frozen.
- *Regularity.* $\psi\in\mathrm{MixB}(\boldsymbol\beta)$ for every $\boldsymbol\beta\le\boldsymbol r$ with
  $|\boldsymbol\beta|\le r_t$. By induction:
  $\partial_k\psi=\big(-\partial_k\phi\cdot(\partial_t\phi)^{-1}\big)(\psi(y),y)$, and the function in brackets lies in
  $\mathrm{MixK}(r_t-1,\boldsymbol r-e_k)$ by G1 (using $\partial_t\phi\ge\delta$). G2 applies since
  $r_t-1\ge|\boldsymbol\beta|-1$. **This is the only place where the vertical order is consumed:** $\psi$ needs
  $|\boldsymbol\beta|\le r_t$.

**G4 (jump lemma; `Jump.lean`).** Let $J[\theta](y)=\int_{t>\psi(y)}\theta(t,y)\rho(t)\,dt$. If
$\theta\in\mathrm{MixK}(A,\boldsymbol\beta)$ with $|\boldsymbol\beta|\le A+1$ and $\psi\in\mathrm{MixB}(\boldsymbol\beta)$,
then $J[\theta]\in\mathrm{MixB}(\boldsymbol\beta)$.

- *Base properties.* $J[\theta]$ is continuous and polynomially bounded, by dominated convergence and Lemma 2.1.
- *Derivative.* Along each line, $\partial_kJ[\theta]=-\theta(\psi,y)\rho(\psi)\partial_k\psi+J[\partial_k\theta]$. This
  is the moving-limit rule (2.1) of the $d=2$ case, with the other coordinates frozen.
- *Induction.* The boundary term lies in $\mathrm{MixB}(\boldsymbol\beta-e_k)$ by G2 (which needs
  $A\ge|\boldsymbol\beta|-1$) and G1. The term $J[\partial_k\theta]$ is handled by the induction hypothesis, since
  $\partial_k\theta\in\mathrm{MixK}(A,\boldsymbol\beta-e_k)$.

**Main step (`Main.lean`).**

- $P$ is continuous and polynomially bounded.
- For each $k$ with $r_k>0$, $\partial_kP=J[\partial_k\phi]$ with no boundary term, because $\phi(\psi(y),y)=0$. This
  is the $d=2$ lemma R1 applied along lines.
- Apply G4 with $\theta=\partial_k\phi\in\mathrm{MixK}(r_t,\boldsymbol r-e_k)$, so $A=r_t$ and
  $|\boldsymbol\beta|=R-1\le r_t+1$, and with $\psi\in\mathrm{MixB}(\boldsymbol r-e_k)$. The latter holds by G3 since
  $|\boldsymbol r-e_k|=R-1\le r_t$, **which is exactly the hypothesis $r_t\ge R-1$**.
- Hence $\partial_kP\in\mathrm{MixB}(\boldsymbol r-e_k)$ for all $k$, i.e. $P\in\mathrm{MixB}(\boldsymbol r)$.

**Sobolev part (`Sobolev.lean`).** By induction on $L$, every $\partial_{y_L}P$ is continuous with
$|\partial_{y_L}P(y)|\le C(1+\|y\|)^N$. Since $1+\|y\|\le\prod_k(1+|y_k|)$, the integrand is bounded by
$C^p\prod_k(1+|y_k|)^{Np}\rho(y_k)$, a product of integrable functions (`Integrable.fintype_prod`). ∎

*Why the kink gains one vertical order over the jump.* For a jump $\theta\,\mathrm{ind}(\phi)$, already
$\partial_kP$ carries the boundary term $-\theta\rho\,\partial_k\psi$. Then $D^{\boldsymbol r}P$ needs
$\psi\in\mathrm{MixB}(\boldsymbol r)$, i.e. $r_t\ge R$; this is GKLS's condition, sharp by K-J. For the kink the
first boundary term vanishes, so only $\psi\in\mathrm{MixB}(\boldsymbol r-e_k)$ is needed: $r_t\ge R-1$, sharp by K-K.

### R7 — non-vacuity in general dimension (`Cubature.kink_hypotheses_example_general`)

For all $m,r_t,\boldsymbol r$, the function $\phi(t,y)=t+\sum_k\sin y_k$ lies in $\mathrm{MixK}(r_t,\boldsymbol r)$ and
$\partial_t\phi=1$. Any function with temperate growth lies in every class, since $\partial_t$ and $\partial_{y_k}$
are directional Fréchet derivatives.

### R5 (informal) — exactness of the program's decompositions

These are elementary identities used by the program (Section 5). They are not formalized and no novelty is
claimed.

**(a) Rare-region split.** Let $R$ be a measurable set and $c_0$ a constant. Then
$$I(f)=\mathbb E\big[f\mathbf 1_{R^c}+c_0\mathbf 1_R\big]+\mathbb E\big[(f-c_0)\mathbf 1_R\big].$$
Any unbiased estimators of the two terms give an unbiased estimator of $I$. In the program, $R$ is the set where
$f$ deviates from the bulk by a large plateau-shaped amount.

**(b) Band conditioning.** If $f=0$ outside $\{lo<v\cdot z<hi\}$, write $z=tv+B x$. Then
$$I=\big(\Phi(hi)-\Phi(lo)\big)\,\mathbb E\big[f(Tv+BX)\big],\qquad T\sim N(0,1)\mid_{[lo,hi]},\ X\sim N(0,I_{d-1})$$
holds exactly, and any mass outside the band is estimated separately.

**(c) Defensive mixture.** If the proposal is $q=\alpha q_1+(1-\alpha)q_2$ with $q_2=N(c,\kappa S)$, then the
balance-heuristic weights are bounded by $\varphi_d/((1-\alpha)q_2)$. That bound is finite on $R$ whenever $R$ is
bounded or $\kappa S\succeq I$ in the unconstrained directions.

---

## 3. Comparison with human results

### R6 versus A-GKLS Theorem 3 (θ = φ): strictly stronger on the registered subclass K, all parameters

| | GKLS Thm 3 restricted to K | Ours (R6) |
| --- | --- | --- |
| Dimension, index, $p$ | all $d\ge2$, $j$, $p\in[1,\infty)$ | all $d\ge2$, $j$, $p\in[1,\infty)$ |
| Vertical-order condition | $r_j\ge\sum_{k\ne j}r_k\ge1$ | $r_j\ge\max\big(1,\sum_{k\ne j}r_k-1\big)$ |
| Hypotheses on $\phi$ | $\phi\in\mathcal W^{\boldsymbol r}_{d,p,\boldsymbol\zeta,\mathrm{mix}}\cap\mathcal C^{\boldsymbol r}_{\mathrm{mix}}$, $D_j\phi>0$, (19)–(21) | class K (implies GKLS's hypotheses for kinks; K is the registered subclass) |
| Conclusion | $P_jf\in\mathcal W^{\boldsymbol r_{-j}}_{d-1,p,\boldsymbol\zeta,\mathrm{mix}}\cap\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}$ | the same (weights $\zeta_i=\rho$), plus polynomial bounds on all mixed derivatives |

On K we have the same conclusion under a strictly weaker condition, for all parameters. The newly covered set is
the boundary case $r_j=\sum_{k\ne j}r_k-1$ with $r_j\ge1$, which K-K lists as open. This is a strict improvement
on the registered subclass covering all its parameters, i.e. tier II. It is not tier I, because GKLS's general
weights $\zeta_i$ and their conditions (19)–(21) are not treated.

### R6 versus K-K (and K-J): complementary, giving an exact characterization on K

K-K constructs, for every $d\ge2$, $j$ and $1\le r_j\le\sum_{k\ne j}r_k-2$, a $\phi\in$ K with
$P_j\max(\phi,0)\notin\mathcal C^{\boldsymbol r_{-j}}_{\mathrm{mix}}$. R6 proves the conclusion in all remaining
cases with $r_j\ge1$. The kink case on K is therefore characterized exactly by $r_j\ge\sum_{k\ne j}r_k-1$. For
jumps, K-J shows $r_j\ge\sum_{k\ne j}r_k$ is necessary. The proof of R6 explains the gap of exactly one vertical
order between the two cases (end of R6). We do not restate or reprove K-K or K-J.

### R6 versus A-GKS17 Theorem 1 (isotropic, $C^\infty$): incomparable, stronger on K

GKS17 assume $\phi\in C^\infty$ with isotropic Sobolev regularity and $D_j\phi$ of one sign, together with boundary
and integrability conditions. R6 needs only finite mixed smoothness, at the boundary order, but uses uniform
monotonicity and polynomial growth (class K). Neither result implies the other in general. On K, R6 is stronger.

### R2, R3 (d = 2) and R1

R2 and R3 are the $d=2$ special case of R6 under slightly different isotropic hypotheses (A1)–(A5). These are
implied by K (Lemma 1.1) and use, for example, no $D_1^{r_1}D_2^{r_2}\phi$. They were formalized first and remain
independent theorems. R1 is the known formula $D_kP_jf(\boldsymbol y)=\int_{\psi(\boldsymbol y)}^\infty D_k\phi\,\rho$
(no boundary term; GKS17, GKLS Section 5.2, also quoted in the task statement), formalized for $d=2$: equal.

### Literature search

On 2026-11-29 we searched as follows:

- the arXiv API for `all:preintegration AND all:kink` and `all:preintegration`, the latter giving the 60 most recent
  hits, most of which are about inertial navigation;
- OpenAlex for all 34 works citing GKLS (OpenAlex W2775261437, doi:10.1016/j.cam.2018.04.009).

The analysis papers among them are:

- Gilbert–Kuo–Sloan, *Analysis of preintegration followed by QMC for distribution functions and densities*, SINUM
  2023 (doi:10.1137/21m146658x);
- Gilbert–Kuo–Sloan–Srikumar, *Theory and construction of QMC rules for (Asian) option pricing and density
  estimation* (arXiv:2212.11493);
- Gilbert–Kuo–Sloan, *Preintegration is not smoothing when monotonicity fails* (arXiv:2112.11621);
- Liu–Owen, *Preintegration via active subspace* (SINUM 2023), and Liu 2024 (constrained active subspaces);
- Bayer–Ben Hammouda–Tempone (numerical smoothing);
- He 2019 (conditional QMC);
- the 2024–2026 density-estimation and multilevel papers.

None of these states a kink-smoothing theorem with finite vertical order in the regime
$r_j=\sum_{k\ne j}r_k-1$. They concern smooth or $C^\infty$ defining functions, jump or density integrands,
non-monotone $\phi$, or the choice of direction. We found no stronger human result to compare against, so the
registered anchors stand.

### Open questions (appendix §6)

Our results concern regularity after preintegration: open problem 1, for the monotone case with finite smoothness.
They settle the boundary case of Target F on class K in all dimensions. They do not address P1–P5.

---

## 4. Relevance of the theory to the hidden families

The theorem concerns preintegration of a monotone kink along a known direction, a natural generalization allowed by
the task ("已知非光滑面时的预积分理论").

- **C3** (kink on a curved graph surface in a 3-dim subspace, monotone along an unknown direction $n$). In
  coordinates $(t,y)$ with $t$ along $n$, $\phi=t-g(y)$ with $g$ a random-Fourier-feature function. Then
  $D_t\phi=1$, and all derivatives are bounded, so this is in K for every $\boldsymbol r$, and R6 applies in
  the full dimension. For such analytic $\phi$, GKLS already applies because $r=\infty$.
- **lv_call** (local volatility). $\phi=S_T-K$ is increasing along the level direction, but $D_t\phi\to0$ as
  $t\to-\infty$, so the uniform bound $D_t\phi\ge\delta$ of K fails. GKLS's weaker monotonicity condition holds.
- **H2, H1** (saddle and intersecting kinks). These are not monotone along a fixed direction, so they lie outside
  both GKLS and our results. Gilbert–Kuo–Sloan show square-root singularities in that case.

The value of finite vertical order is for kinks whose defining function is only finitely smooth in the
preintegration variable. The hidden instances are analytic ($r=\infty$), so they do not exercise the boundary case.
We say so explicitly: the theory does not predict the program's errors. Section 5.3 reports the measurements.

---

## 5. The submitted program (exact algorithm)

The program is `run.sh` → `solution.py` → `cubature.solve`, using NumPy and SciPy only. Every randomized component
is seeded from the instance seed, and the budget is $N=2^{14}$ point queries.

### 5.1 Steps

1. **Gradient sample.**
   - Draw $n_g=\min(64,\max(16,\lfloor1536/(d+1)\rfloor))$ i.i.d. points $Z_g\sim N(0,I_d)$ and query $f$ there.
   - If at least 20% of the values are exactly 0 (option payoffs), query 512 more random points and keep, as
     gradient points, the first $n_g$ points with $f\ne0$.
   - Compute forward-difference gradients with step $10^{-5}$ ($d$ queries each). Discard gradients whose norm
     exceeds 2000 times the median norm, since these are differences across a jump (genuine gradients on narrow ridges can be 20–80 times the median and are kept).
   - Let $V$ be the eigenvectors of $\sum gg^\top$ in decreasing order (gradient PCA, as in Xiao–Wang 2019).
2. **First block.** Take 4096 points of one scrambled Sobol' sequence (SciPy, linear matrix scramble + digital
   shift), map them by $z=V\Phi^{-1}(u)$, and query.
3. **Rare-jump detection** on the values of steps 1–2. Let $s$ be the 10–90% inter-quantile range. Candidates are
   values deviating from the median by more than $50s$; there must be fewer than 5% of them. The detection is
   accepted only if two conditions hold:
   - the gap between the candidates and the rest is at least half the plateau level;
   - the candidates' spread is at most 20% of the level.

   This rejects continuous heavy tails such as exponential growth.
4. **Zero-heavy integrands** (more than 25% zero values, no rare jump).
   - Take $v$ as the top eigenvector of the normalized gradients, or the Stein direction $\mathbb E[(f-\bar f)Z]$ if
     all gradients vanish.
   - Form the band $[lo,hi]$: the range of $z\cdot v$ over the nonzero values of block 1, widened by
     $0.3+0.15\,$span, with an end set to $\pm\infty$ if the nonzero values reach beyond $\pm2.5$.
   - If the band mass $\Phi(hi)-\Phi(lo)\le0.65$, the rest of the budget is spent on band-conditioned RQMC
     (R5(b)): the first Sobol' coordinate is inverted into the truncated normal law on the band, and the remaining
     coordinates give $Bx$ in the gradient-ordered complement of $v$. Mass outside the band is estimated from
     block 1.
5. **Vanishing gradients** (jump-only payoffs such as digitals). The rest of the budget uses a fresh scrambled
   Sobol' sequence in the basis whose first axis is the Stein direction. The estimate pools both parts.
6. **Generic case.** Extend the same Sobol' sequence to 8192 points (still a net) and re-run detection. If nothing
   is detected, continue the same sequence until the budget is used. The estimate is the mean over the first
   $N-n_g(d+1)$ points of one scrambled sequence; this beat independent power-of-two blocks in our replicated
   tests.
7. **Rare jump present (R5(a)).** The estimate is $\hat I=\hat A+\hat B$.
   - $\hat A$ is the mean of $f\mathbf 1_{R^c}+c_0\mathbf 1_R$ over the main points, where $c_0$ is the median value
     outside $R$. Its residual discontinuity is only $|f_{\rm out}-c_0|$.
   - For $\hat B=\mathbb E[(f-c_0)\mathbf 1_R]$, start with one cross-entropy importance-sampling stage (1024
     points). Its proposal is the Gaussian fitted to the hits, with covariance shrunk toward an isotropic matrix by
     the factor $n_h/(n_h+d)$ and eigenvalues inflated ×1.25.
   - On those samples, run a SAVE-type analysis: the generalized eigenvalues of Cov(inside) against Cov(all). In
     directions on which membership does not depend the ratio is ≈ 1.
   - **Lines.** Line preintegration of the indicator along $u_1$ is used if three conditions hold:
     - at least $\max(60,5d)$ inside points;
     - a clear gap among the leading ratios: for 2–3 constrained directions, ratio < 0.5 and gap > 1.6; for a
       single direction, ratio < 0.3 and gap > 2.5;
     - after the first batch, at least 10% of the lines hit $R$.

     Here $u_1$ is the mean direction projected onto the constrained subspace, and the outer coordinates are the
     remaining constrained directions first. On each line:
     - locate the runs of $R$ on a grid of spacing 0.12, then bisect each run end 16 times;
     - the line value is the normal mass of the runs, plus a 5-node truncated-normal Gauss rule for $f-c_0$ on each
       run.

     The outer RQMC uses two batches (128 lines, then the rest), combined with weights $\propto n^2$.
   - **Mixture IS.** Otherwise, if the pilot's effective sample size is at least $\max(10,d/2)$, use
     deterministic-mixture importance sampling. It mixes the main RQMC sample (law $\varphi$, fraction $a$) with
     $2^{\lfloor\log_2\text{rest}\rfloor}$ new points from the refitted proposal $q$. Every point gets the
     balance-heuristic weight $\varphi/(a\varphi+(1-a)q)\le1/a$. If the effective sample size of the new points
     is below $\max(30,d)$, the plain main-sample estimate of $\mathbb E[(f-c_0)\mathbf 1_R]$ is used instead.
   - **Fallback.** Otherwise the decomposition is abandoned, and the rest of the budget continues the main scrambled
     sequence (plain unbiased RQMC).

     On a replicated synthetic testbed (tail ellipsoids in 2–3-dim subspaces, $d=8\dots64$, 12 functions × 4
     seeds) this gives a mean $\log_{10}$ RMS relative error of −1.98, against −1.60 for plain RQMC. It is never
     worse than plain RQMC, and the fallback is taken for $d=64$.
8. **Safety.**
   - Every query is clipped to $|z_i|\le39.9$, and non-finite values are zeroed.
   - Loops stop 9 s before the 30 s limit.
   - Any exception returns the best current estimate.
   - No error bound is reported; it is optional and not scored.

### 5.2 Guarantees

The estimator of step 6 is unbiased (scrambled Sobol'). Those of steps 4, 5 and 7 are unbiased up to two
approximations: the bisection error in the line values, which is $O(2^{-16}\cdot0.12)$ per run end, and missed
runs shorter than the grid spacing. We prove no rates for the program. The RQMC literature (He–Wang 2015) gives
$O(n^{-1/2-1/(4d-2)+\epsilon})$ for the discontinuous cases.

### 5.3 Measurements

The tables below are single runs per instance, so they are noisy.

**Public feedback set, test 8** (score 58.6 / 100; reference = 50; earlier tests scored 54.7–57.9):

| Category | Score |
| --- | --- |
| lv_digital | 88.5 |
| lv_dko_call | 73.0 |
| H2 | 72.0 |
| C4 | 71.3 |
| C1t | 67.0 |
| H3t | 62.5 |
| lv_do_call | 61.3 |
| C1 | 57.2 |
| C6 | 53.4 |
| C2 | 51.8 |
| lv_call | 50.5 |
| C5 | relative error 1.06 × reference (score not shown in the report) |
| H1 | 27.9 |
| C3 | 18.1 |
| H3 (closed jumps) | 0.0 |

The three lowest categories run the plain gradient-PCA path, which is the reference's algorithm. Replicated
experiments on these families (FD step, gradient budget, block structure, basis) found no change that helps. The
deficits look like ordinary RQMC randomness on 2–4 instances, apart from H3, which is consistently about
0.3–0.7 orders below the reference.

**Sample instances, log10 gain over the reference:** rare-jump families up to +1.7 (H3t-d8-k2 −4.05 vs −2.32;
C5 −2.52 vs −0.85); the gradient-PCA path is within about ±1 of the reference elsewhere.

The program uses preintegration only for rare regions, where the outer integral is effectively low-dimensional.
For options and kinks we measured that line preintegration with 128–512 lines loses to 16k-point RQMC, because a
full-dimensional smooth term leaves the outer integrand high-dimensional. The theory of Sections 1–4 is therefore a
contribution to the problem's preintegration theory, not an analysis of the submitted estimator.
