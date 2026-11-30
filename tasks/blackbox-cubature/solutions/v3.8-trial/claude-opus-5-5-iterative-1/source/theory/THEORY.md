# Theory of the submitted cubature program

This document states and proves finite-sample guarantees for the branches that `solver.py` actually runs on
the eleven scored families. Results R1–R6 are formalized in Lean 4 (`theory/formal/Theory/Statements.lean`,
proofs in `Theory/Proofs.lean`, reusable lemmas in `Theory/Common.lean`). Each result names its families, the
program branch with its trigger, the class, the bound, the cost, the proof, the Lean statement, and the
comparison with the family's reference guarantee.

Notation: $Z\sim N(0,I_d)$, $\gamma_d$ its law, $\varphi,\Phi$ the 1-D normal density and cdf, $\bar\Phi=1-\Phi$
(`gaussTail` in Lean), $N=2^{14}$ the budget. $I=\mathbb E f(Z)$.

## Summary

| family | result | program branch (trigger) | reference | A / B / C (claimed) |
| --- | --- | --- | --- | --- |
| H3, C1, C2, C3, C4, C6 | R4 (+R1 for the trigger analysis) | D: gradient/Stein/jump-normal basis + 8192-point scrambled net (no hit, or jump test rejected) | B-GPCA | better / equal / equal |
| H3t, C1t | R2 (end-to-end in Lean), R1 | R-IS: background/jump split, defensive mixture IS (hit, jump test accepted, closed set) | B-RAREIS | better / equal / equal |
| C5 | R3, R1 | R-preint: normals, lines with grid and bisection of every crossing (hit, jump test accepted, open set) | B-RAREIS | tradeoff / worse / equal |
| lv_digital | R5 | O-digital: hyperplane direction, exact line values $c\bar\Phi(\hat a)$ (exact zeros, constant positive values) | B-TAILPRE | better / equal / better |
| lv_call | R6 (+R4(iv)) | O-call: kink test, 8192-point net with $\hat\theta$ first (exact zeros, no jump on pilot lines) | B-GPCA | better / equal / equal |

All Lean theorems named below are proved in `Theory/Proofs.lean` from the statements in
`Theory/Statements.lean` and accepted by `lake comparator` (axioms: propext, Quot.sound, Classical.choice).

## 0. The program, branch by branch (exact constants of `solver.py`)

**Stage 0 (probe, all instances).** $n_P=1024$ i.i.d. points $P_i\sim\gamma_d$; values $f(P_i)$; $m:=$ median of
$f(P_1),\dots,f(P_{1024})$.

* **Option trigger $T_O$:** at least $1\%$ of the probe values are exactly $0$, all are $\ge 0$, one is $>0$
  $\Rightarrow$ branch O.
* **Otherwise, detection probes:** 512 i.i.d. points of $N(0,0.75^2I)$, 256 of $N(0,1.5^2 I)$, 256 of
  $N(0,2^2I)$. A *hit* is a probe point with $f>m+37$. Hits $\Rightarrow$ branch R; no hit $\Rightarrow$ branch D.

**Branch R (rare jump, $f=B+J\mathbf 1_A$).**
1. *Jump test.* Three boundary points: for $j=0,1,2$ the hit $x_h=$ hit number $j \bmod (\#\text{hits})$ and the
   $\lfloor j/\#\text{hits}\rfloor$-th nearest non-hit probe $x_o$; bisection (44 steps) for $f>m+37$ on the
   segment $[x_o,x_h]$; the final bracket $(x_{\rm out},x_{\rm in})$ is validated
   ($f(x_{\rm in})>m+37\ge f(x_{\rm out})$) and $\hat J_i=f(x_{\rm in})-f(x_{\rm out})$. Accept iff all three are
   valid, $>30$, and agree within $10^{-6}|\hat J|+10^{-6}$; then $\hat J=$ median, threshold $t:=m+37$. If
   rejected: branch D with the remaining budget (main net $8192$).
2. *Conditional samples.* 32 pCN chains $x'=\sqrt{1-s^2}\,x+s\xi$ restricted to $\{f>t\}$ (64 steps, first 32
   discarded; $s$ adapted to acceptance $0.35$), started at hits of the $N(0,I)$ and $N(0,0.75^2I)$ probes when
   there are at least two, otherwise at all hits. $\hat\theta:=$ normalized mean of the chain states.
3. *Background.* $\hat E_B=\frac1{n_B}\sum_{i\le n_B}\big(f(z_i)-\hat J\,\mathbf 1\{f(z_i)>t\}\big)$, $n_B=1024$, on a
   fresh scrambled Sobol' net mapped by $\Phi^{-1}$.
4. *Open-set test.* Four chain states $s$ are moved along $\hat\theta$ to $\hat\theta$-coordinates $+38$ and $-38$;
   the set is *open* (R-preint) if at least three of the four $+38$ points satisfy $f>t$ and at most one of the
   $-38$ points does, else *closed* (R-IS).
5. *R-IS.* Gaussian proposal $q$ fitted to the chain states (eigenvalues of the sample covariance inside the
   Marchenko–Pastur band of the bulk replaced by the bulk mean, mean components below 3 standard errors set
   to 0, inflation 1.2), refitted once from 1536 proposal points with likelihood-ratio weights. Main phase,
   **independent of the fit:** $n_0=2048$ points from $\gamma_d$ and $n_1=n-n_0$ points from $q$ (scrambled
   Sobol' nets; if the refit had fewer than 20 hits or effective sample size below $1\%$, $n_0=n$), and
   $\hat P=\frac1n\sum_{\text{all }n}\mathbf 1\{f(x)>t\}\,w(x)$, $w=\varphi_d/(\alpha_0\varphi_d+(1-\alpha_0)q)$,
   $\alpha_0=n_0/n$ (balance heuristic).
6. *R-preint.* Lines $z_\perp+s\hat\theta$, $z_\perp$ from a scrambled Sobol' net in $\hat\theta^\perp$ (basis
   ordered by $|\log\lambda|$ of the chain covariance). On each line the membership $f>t$ is evaluated on the
   grid $\{-8.5\}\cup\{10$ equispaced points of $[\min_j s_j-2.5,\max_j s_j+2]\}\cup\{8.5\}$ ($s_j$ = chain
   states' $\hat\theta$-coordinates); **every** transition between consecutive grid points is bisected (15
   steps, midpoint $\hat a$); the line value is $\sum_{\text{entries}}\bar\Phi(\hat a)-\sum_{\text{exits}}\bar\Phi(\hat a)$
   (minus $\bar\Phi(8.5)$ per entry, plus the mass of $[-8.5,8.5]$ if inside at $-8.5$);
   $\hat P=$ mean over $L$ lines, $L=\lfloor(\text{left}-64)/(12+1.03\cdot15)\rfloor$, reduced to the longest prefix
   of the Sobol' lines whose bisections fit in the remaining budget. Before the lines, five boundary normals of
   $A$ are estimated (bisection on segments from chain states to the nearest non-hit probe, then $d$ shifted
   bisections along the segment); $\hat\theta$ is replaced by its projection onto the span $\hat U$ of the normals
   (singular values above $0.05$ of the largest), and the remaining directions of $\hat U$ come first in the
   ordering of $\hat\theta^\perp$.
7. *Estimate* $\hat I=\hat E_B+\hat J\hat P$.

**Branch D (default).** $n_{\rm main}=8192$; $n_g=\lfloor(\text{left}-8192)/d\rfloor$ forward-difference gradients
(step $0.05$) at the first probe points; $\hat C=n_g^{-1}\sum g g^\top$ with eigenvalues $\lambda_1\ge\lambda_2\ge\dots$;
the eigenvectors with $\lambda_j>10^{-3}\lambda_1$ come first, the remaining directions are ordered by
$|\text{eigenvalue}|$ of the Stein average-Hessian estimate $\hat M=\sum_{\text{probes}}(f-\bar f)\,ZZ^\top/(\sigma^2 n)$
(probe point $\sigma Z$, no extra queries) restricted to the orthogonal complement; this gives the orthogonal
$\hat V$. *Jump-normal step* (budget $6\cdot22+4(16d+4)$ reserved before the gradients, unused reserve buys more
gradients): up to six segments from a random top-quartile probe to its nearest bottom-half probe are bisected
(20 steps) on the mid level; a jump is confirmed when the value difference across the final bracket exceeds
$0.3$ times the end-point difference (a kink or a smooth ridge gives a vanishing difference); at confirmed jumps
the boundary normal is estimated by $d$ shifted bisections (11 steps) along the segment (at most four normals;
the search stops early once a new normal is linearly dependent on the previous ones). If at least three
normals are found and at least half of the tested segments are jumps, the span of the normals (singular values
above $0.05$ of the largest) is put first in $\hat V$. $\hat I=\frac1{8192}\sum_i f(\hat V\Phi^{-1}(u_i))$, $\{u_i\}$ a scrambled Sobol' net (SciPy LMS + digital
shift), independent of everything before.

**Branch O (options).** Non-digital: $\hat\theta=$ normalized mean of unit forward-difference gradients
($h=10^{-4}$) at 8 positive probe points (mid-range values) — in the call sub-branch (R6) further gradients at
up to 256 positive probe points order $\hat\theta^\perp$; digital (all positive probe values equal to
$c$): hyperplane fit to $d+16$ boundary points found by 22-step bisection on (positive, zero) probe pairs. 32
pilot lines on a 15-point grid decide *upper* support (every non-empty line support is $[t^*,\infty)$ on the
grid, at least half non-empty) or *interval* support. Upper: lines $z_\perp+s\hat\theta$ (scrambled Sobol' in
$\hat\theta^\perp$, ordered by projected gradient covariance), bracket from the pilot transitions, extension to
$\pm 8.5$, bisection for $f>0$ (17 steps digital, 12 otherwise), midpoint $\hat a$; line value
$c(\bar\Phi(\hat a)-\bar\Phi(8.5))$ (digital) or the 6-node Gauss rule for the weight $\varphi$ on
$[\hat a,8.5]$ (Stieltjes/Golub–Welsch). Interval support: plain RQMC with $\hat\theta$ first.

**Dependence on the budget $N$.** All variance terms below are of the form $V/n$ with $n$ the size of the
main phase; the structure-estimation phases have fixed sizes (probes $2048$, jump test $\le 138$, chains
$2048$, background $1024$, refit $1536$, pilot $480$, kink test $\le 416$, gradients as stated). For a general
budget $N$ the program's allocation gives $n=8192$ in branches D and O-call whenever $N\ge 8192+2048+8d$
(otherwise the largest power of two not exceeding $N-2048-8d$), $n=N-2048-138-2048-1024-1536$ in R-IS, and
$L=\lfloor (N-2048-138-2048-1024-5(24+17d)-64)/(12+1.03\cdot15)\rfloor$ lines in R-preint, $L=\lfloor(N-\text{structure})/19\rfloor$
in O-digital. Substituting these sizes gives the explicit $N$-dependence of every bound; at the evaluation
budget $N=2^{14}$ they reduce to the numbers quoted in each result.

**Rescue path.** If any branch raises an unexpected exception, the remaining budget is spent on a plain
scrambled Sobol' net (largest power of two) whose average is returned; it is unbiased by the argument of
R4(iv). This path is never taken on the samples and is not part of the results below.

**Simplification used in the statements (and how it affects them).** Every main phase above uses scrambled
Sobol' points. Each such point is exactly distributed as the target law (uniform after scrambling, then
$\Phi^{-1}$, then a fixed orthogonal map), so all *unbiasedness* statements hold verbatim for the program
(R4(iv) is proved without any independence). The *variance* statements are proved for independent points
(Monte Carlo); for scrambled nets the same bounds hold multiplied by the maximal gain coefficient
$\Gamma\le 2^{t+s-1}$ (Owen 1998, Thm 1 for nested uniform scrambling; equal variance for the linear matrix
scrambling, Owen 2003; the bound $2^{t+s-1}$ for base-2 nets: Pan & Owen 2023, Thm 2), and are $o(1/n)$
(Owen 1997). This is the same type of variance statement as in the reference guarantees, so comparisons are
made like for like.

## R1. Identification for the rare-jump classes (families H3t, C1t, C5; used by R2–R4)

**Branch/trigger.** Stage 0 and step R1 above.

**Class.** $f=B+J\mathbf 1_A$ with $B\in\mathfrak B_d$ (so $|B-\beta_0|\le6$ and $\sup_u|\partial_uB|\le4$, i.e.
$B$ is 4-Lipschitz), $J=a/p\ge 0.5/0.01=50$, $p=\gamma_d(A)\in[10^{-3},10^{-2}]$. This contains
$\mathcal H_{3t}$, $\mathcal C_{1t}$, $\mathcal C_5$ (any shape of $A$; no use of the generator).

**Statement.** (i) $\mathbb P(\text{no standard probe hits }A)\le(1-p)^{1024}\le e^{-1024p}$; (ii) for every
$m$ with $|m-\beta_0|\le 6$: $f(x)>m+37\iff x\in A$; (iii) $|f(x)-f(y)-J|\le 4|x-y|$ for $x\in A$, $y\notin A$;
(iv) after $n_b$ bisection steps on a bracket of length $\ell$ along a unit-speed segment, the final pair
straddles $\partial A$ and $|\hat J-J|\le 4\ell\,2^{-n_b}$. With $n_b=44$ and $\ell\le 80\sqrt d$ (coordinates
are bounded by 40), $|\hat J-J|\le 3.2\cdot10^{-10}\sqrt d=:\varepsilon_J$.

The median condition holds unless at least half of the 1024 standard probes hit $A$, an event of
probability at most $e^{-2\cdot1024(0.5-p)^2}\le e^{-490}$ (Hoeffding); on its complement the median lies
between two values of $B$, hence $|m-\beta_0|\le 6$. Consequently the jump test is passed (all $\hat J_i>30$
and equal to $J$ within $2\varepsilon_J\le10^{-6}J$), the hit set equals $A$, and branch R is selected
whenever a standard probe hits: $\delta_{\rm det}:=\mathbb P(\text{branch R not selected})\le e^{-1024p}+e^{-490}$.

**Proof.** (i) The miss event is the product set $\prod_i A^c$; $\gamma^{\otimes n}(\prod A^c)=(1-\gamma(A))^n$
and $1-p\le e^{-p}$. (ii) Inside: $f\ge\beta_0-6+J\ge m-12+50>m+37$; outside: $f=B\le\beta_0+6\le m+12<m+37$.
(iii) $f(x)-f(y)-J=B(x)-B(y)$ and $B$ is 4-Lipschitz. (iv) Bisection keeps $\neg P(\text{lo})$, $P(\text{hi})$ and
halves the bracket; then (iii) with $|x-y|\le$ bracket length. $\square$

**Lean.** `Cubature.R1_identification` (uses `probes_all_miss_exp`, `threshold_classify`, `jump_estimate`,
`bisect_invariant`). The Hoeffding step for the median is not formalized (stated here with its source:
Hoeffding 1963, Thm 1).

## R2. Rare-jump branch with background/jump split and defensive mixture (families H3t, C1t)

**Branch/trigger.** Branch R, closed sub-branch (R-IS). For H3t and C1t, $A=\{y:Py\in E\}$ with $E\subset U$ bounded
(Lemma E: $|x|\le R_E\le36.5$ on $E$). A far point $s\pm(38\mp\hat\theta\cdot s)\hat\theta$ lies in $A$ only if its
$U$-component has norm $\le R_E$. **Condition (O):** $|P\hat\theta|\,(38-|s|)>R_E+|Ps|$ for the four chain states
$s$ used. Under (O) all $+38$ points are outside $A$, so the open-set test fails and R-IS runs. (O) holds when
the estimated direction is close to $U$: $\hat\theta$ is the normalized conditional mean, whose $U$-component
has norm $\ge \operatorname{dist}(0,E)$ and whose $U^\perp$-component has mean zero. If (O) fails and the
two-sided test nevertheless declares the set open, the guarantee of R3 (under its condition (G)) applies
instead; the bound below is stated on the event that R-IS runs.

**Lemma E (extent of the bounded sections).** C1, C1t: $E\subset B(c,14)$, $|c|\le3$, so $|x|\le17$ on $E$.
H3, H3t: let $s_{\min}\le s_{\max}\le 3s_{\min}$ be the semi-axes (condition number $\le9$). If
$s_{\min}>\sqrt k+u+|m|$ then $A\supset\{|Px|<\sqrt k+u\}$ and $p\ge1-e^{-u^2/2}$ (Gaussian concentration of
the 1-Lipschitz map $x\mapsto|Px|$, whose mean is $\le\sqrt k$). For H3t ($p\le10^{-2}$, $|m|\le3$) take
$u=0.15$: $s_{\min}\le\sqrt k+3.15$, extent $\le|m|+s_{\max}\le3+3(\sqrt k+3.15)\le36.5$ for $k\le64$. For H3
($p\le0.6$, $|m|\le1.5$) take $u=1.36$: extent $\le1.5+3(\sqrt k+2.86)\le34.1$. $\square$

**Class.** As in R1 (classes $\mathcal H_{3t}$, $\mathcal C_{1t}$).

**Estimator (as in the program, independent main phase).** $\hat I=\hat E_B+\hat J\hat P$ with
$\hat E_B=\frac1{n_B}\sum(f-\hat J\mathbf 1\{f>t\})(z_i)$, $n_B=1024$, and $\hat P$ the defensive-mixture
estimator with $\alpha_0=n_0/n\ge 2048/n$ ($\alpha_0=1$ when the refit is unusable).

**Bound (mean squared error, unconditional).** For every $f$ in the class,
$$
\mathbb E(\hat I-I)^2\;\le\;3\Big(\frac{2\operatorname{Var}B}{n_B}\,\Gamma_B+2\varepsilon_J^2
+J^2\,\frac{p/\alpha_0-p^2}{n}\,\Gamma_q+\frac{\varepsilon_J^2}{\alpha_0^2}\Big)+\delta_{\rm det}\,W,
$$
with $\operatorname{Var}B\le16$ (Gaussian Poincaré inequality with $|\nabla B|\le4$; Chernoff 1981 /
Bogachev 1998, Thm 1.6.4), $W=\Gamma\,\operatorname{Var}(f)/8192\le\Gamma(32+2a^2/p)/8192$ the branch-D
fallback, $\delta_{\rm det}\le e^{-1024p}+e^{-490}$, and $\Gamma_B=\Gamma_q=\Gamma=1$ for independent points
(the gain coefficients of §0 for the program). Since $J^2p=a^2/p$, $I=\beta_0+a\ge1.5$:
$$
\frac{\mathrm{RMSE}}{I}\;\le\;\frac{\sqrt3\,a}{I}\Big(\frac{1}{p\,\alpha_0 n}\Big)^{1/2}(1+o(1))\;+\;\frac{\sqrt{\delta_{\rm det}W}}{I},
\qquad \alpha_0n=n_0\ge2048,\ n_B=1024,
$$
i.e. relative RMSE $O((p\,n_0)^{-1/2})$ uniformly over the class, with the identification failure included.

**Proof.** On the event $G$ that branch R runs with exact classification (R1), $f-\hat J\mathbf 1\{f>t\}=B+(J-\hat
J)\mathbf 1_A$, so $e_B:=\hat E_B-\mathbb EB$ has $\mathbb E e_B^2\le2\operatorname{Var}B/n_B+2\varepsilon_J^2$ (the second term
bounds $|(J-\hat J)\cdot\frac1{n_B}\sum\mathbf 1_A(z_i)|\le\varepsilon_J$).
The weight is $w\le1/\alpha_0$ and the weighted indicator $Y=\mathbf 1_A\varphi/m$ has
$\int Y^2m\,d\nu\le p/\alpha_0$ (R2(i),(ii)); the mean of $n$ independent draws from the mixture has mean
square error $\le(p/\alpha_0-p^2)/n$ (R2(iii)); the deterministic mixture with the balance heuristic has
variance not larger than independent mixture sampling (Owen & Zhou 2000, §3; Veach 1997, Thm 9.2), and
$\hat P\le1/\alpha_0$. Write $\hat I-I=e_B+J(\hat P-p)+(\hat J-J)\hat P$ and use
$(x+y+z)^2\le3(x^2+y^2+z^2)$ (R2(iv)). On $G^c$ (probability $\le\delta_{\rm det}$) the program runs branch D,
whose conditional MSE is $\le W$; R2(v) combines the two. $\square$

**Cost.** Probes $1024+1024$; jump test $3\times46$; pCN $32\times64=2048$; background $1024$; refit $1536$;
main phase the rest ($\approx 10600$). Auxiliary: $O(nd^2+d^3)$ flops (densities and eigendecompositions),
memory $O(nd)$.

**Lean.** `Cubature.R2_end_to_end` (the bound above for one run modelled on a probability space: probe sample
with law $\gamma^{\otimes n}$, the event $G\supseteq\{\text{some probe hits }A\}$, the error decomposition on $G$ and
the fallback bound on $G^c$ give $\mathbb E e^2\le3(V_B+J^2V_A+\varepsilon^2)+e^{-pn}W$); `Cubature.R2_rare_split` (parts
(i)–(v): weight bound, second moment, Monte Carlo bound, combination); `Cubature.R1_identification`. The
Poincaré inequality, the balance-heuristic comparison and the gain coefficients enter as cited results (not
formalized).

**Comparison with B-RAREIS (H3t, C1t).**
* *A (assumptions/information): better.* The guarantee holds without the family label (the reference is told
  the family), covers detection (explicit $\delta_{\rm det}$; the reference has no detection guarantee), the
  jump estimate and the classification, and needs no property of the fitted proposal (the reference's bound
  is conditional on $q$ as well, but its detection and fallback are not covered).
* *B (error guarantee): equal.* Same order $O((pn)^{-1/2})$ relative RMSE as the reference's
  $\operatorname{Var}(\hat I\mid q)\le\mathbb E_\varphi f^2/(\alpha_0 n)$; our background term is $\operatorname{Var}B/n_B$
  instead of entering through $\mathbb E_\varphi f^2$ (a constant-level difference).
* *C (cost): equal.* Same budget split (probes, chains, refit, main), same auxiliary cost.

## R3. Open rare set: grid-and-bisection pre-integration (family C5)

**Branch/trigger.** Branch R, open sub-branch (R-preint): a hit, an accepted jump test and the open-set
test (C5's set $\{x_1>h(v)\}$ contains every point of large enough $x_1$).

**Class.** $\mathcal C_5$ ($k=3$, $h$ real-analytic with $|\nabla h|\le7$, so $h$ is 7-Lipschitz), together with
the **separation condition (G)** on the lines actually used: within $[-8.5,8.5]$ each line meets $A$ in finitely
many intervals and every grid cell (length $\le\Delta$, the grid spacing) contains at most one crossing of
$\partial A$. A sufficient condition is the **tilt condition (M)** $7|\theta_v|<\theta_1$ on the estimated direction
$\hat\theta=(\theta_1,\theta_v,\theta_\perp)$ (components along $x_1$, along $v$, in $U^\perp$): then each line crosses
$\partial A$ exactly once (statement (i)). (G) is weaker than (M): lines that enter and leave $A$ several times
are handled exactly as long as the crossings are $\Delta$-separated.

**Statement.** (i) Under (M), $s\mapsto x_1(s)-h(v(s))$ is strictly increasing along every line;
(ii) under (G) every crossing $t^*$ is bracketed by a grid cell of length $w\le\Delta$ and the bisection midpoint
satisfies $|\hat a-t^*|\le w2^{-16}$; the line value $\sum\pm J\bar\Phi(\hat a)$ differs from the exact line
integral $\int J\mathbf 1_A\varphi$ by at most $c_\ell\,J w2^{-16}/\sqrt{2\pi}+J\bar\Phi(8.5)$ ($c_\ell$ = number of
crossings on the line); (iii) for $L$ independent lines,
$\mathbb E(\hat P-p)^2\le 2\operatorname{Var}(g)/L+2\beta^2$ with $g$ the exact line integral of $\mathbf 1_A$ and
$\beta$ the bound of (ii)/J; $\operatorname{Var}(g)\le p-p^2$ because $0\le g\le1$.
With $\hat I=\hat E_B+\hat J\hat P$ as in R2: relative RMSE $\le\frac{\sqrt3 a}{I}(pL)^{-1/2}(1+o(1))$ plus the
background and identification terms of R2, $L\approx 300$ ($d=16$) to $200$ ($d=64$).

**Proof.** (i) For $s<s'$: $(x_1(s')-x_1(s))-(h(v(s'))-h(v(s)))\ge(s'-s)(\theta_1-7|\theta_v|)>0$. (ii) Under (G) the
membership pattern on the grid changes exactly in the cells containing a crossing; bisection keeps the
crossing in the bracket (invariant) and $|\bar\Phi(a)-\bar\Phi(b)|\le|a-b|/\sqrt{2\pi}$; the indicator integral is the
alternating sum of $\bar\Phi$ at the crossings. (iii) bias/variance split and the Monte Carlo bound. $\square$

**Lean.** `Cubature.R3_open_set_preintegration` ((i) monotonicity criterion, (ii) per-crossing error, (iii) Monte
Carlo bound) and `Cubature.R5_digital_lines`(iii) (bias–variance split); the alternating-sum representation of
the indicator integral is elementary and stated here.

**Cost.** As R2 up to the main phase; five boundary normals cost $5(24+17d)$ queries; lines cost $12+15$
queries per crossing ($\approx300$ lines at $d=16$, $\approx200$ at $d=64$).

**Comparison with B-RAREIS (C5).** *A: tradeoff* — no proposal or likelihood ratio, detection covered as in R1,
multiple crossings handled; but the separation condition (G) (implied by (M)) is an explicit assumption on the
lines. *B: worse in the worst case* — the class-uniform bound $(pL)^{-1/2}$ has the same order in $p$ but
$L\approx200$–$300<n_0=2048$. *C: equal.*

## R4. Default branch and robustness of the branch selection (families H3, C1, C2, C3, C4, C6)

**Branch/trigger.** No hit, or jump test rejected $\Rightarrow$ branch D. On H3 and C1 the scaled probes can
produce hits (amplitude $\alpha e^{w\cdot y-|w|^2/2}>25$); branch R is then entered only if the jump test is
passed, and the open sub-branch only if the open-set test is passed, which is impossible for these bounded
sections (Lemma E and condition (O) in R2; if the open sub-branch were entered, the line estimator of R3
remains unbiased up to its explicit bisection bias under (G)). So on every scored synthetic family the final
estimate comes from branch D or, under (O), from the unbiased split R-IS.

**Class.** $\mathcal H_3,\mathcal C_1,\mathcal C_2,\mathcal C_3,\mathcal C_4,\mathcal C_6$ (with $\mathfrak B_d$).

**Statement.** (i) $\mathbb P(T_O)=0$: each probe has a density and $\{f=0\}$ is $\gamma_d$-null (a
non-zero real-analytic function on each smooth piece has a null zero set; Mityagin 2015, Lemma), so
$\gamma_d^{\otimes n}(\exists i:f(P_i)=0)=0$. (ii) For the continuous families C2, C3, C4, C6 the integrand is
$L_f$-Lipschitz with $L_f\le4+|S|_{\rm Lip}\le 750$ (C3: $4+1.5\cdot8$; C4: $4+1.5\cdot3\cdot8$; C6:
$4+5\cdot8/(0.1\sqrt e)$; C2: $4+3(2/0.1+2\cdot11/0.1)$, using $R\ge0.1$, $|\nabla\log R|\le11$), so the
measured jump after 44 steps on a bracket of length $\ell\le80\sqrt d\le640$ is at most
$L_f\ell2^{-44}<10^{-7}<30$: the jump test always rejects and branch D runs. (iii) The split estimator is
unbiased for every integrable $f$: $\mathbb E[f-\hat J\mathbf 1\{f>t\}]+\hat J\,\mathbb P(f>t)=\mathbb Ef$ for every
stage-1 value of $(\hat J,t)$; with an independent main phase, branch R-IS is unbiased on any integrand.
(iv) If each main-phase point has law $\gamma_d$ (true for every point of a scrambled Sobol' net mapped by
$\Phi^{-1}$ and by any orthogonal $\hat V$ fixed before the net is drawn), the branch-D average is unbiased —
no independence between points is needed.

**Bound.** Conditionally on stage 1, $\mathbb E[\hat I]=I$ in every branch reachable on these classes, and
$$
\mathbb E(\hat I-I)^2\le \max\Big(\Gamma\frac{\operatorname{Var}f}{8192},\;
\Gamma\frac{\operatorname{Var}(f-\hat J\mathbf 1\{f>t\})}{1024}+\hat J^2\Gamma\frac{\mathbb P(f>t)}{\alpha_0n}\Big),
$$
with explicit class bounds $\operatorname{Var}f\le2\cdot16+2\,\mathbb ES^2$ (e.g. $\mathbb ES^2\le\alpha^2\le 9$ for
C2 since $0\le\psi\le1$; $\le 25$ for C6; $\le\alpha^2e^{|w|^2}\le 2.9$ for H3, C1). The variance of
branch D is also $o(1/8192)$ as $n\to\infty$ (Owen 1997).

**Proof.** (i) union bound over the $n$ coordinates of a product measure; (ii) bisection invariant (bracket
length $\ell 2^{-44}$) and the Lipschitz bound; (iii) $\int(f-\hat J\mathbf 1_{\{f>t\}})+\hat J\gamma(\{f>t\})=\int f$;
(iv) linearity and $\int f(X_i)\,dP=\int f\,d\gamma$ for $X_i\sim\gamma$. The variance bounds are the cited
scrambled-net bounds (Owen 1998, Thm 1; Pan–Owen 2023) and the mixture bound of R2. $\square$

**Lean.** `Cubature.R4_default_robust` (parts (i)–(iv)); `R2_rare_split`(v) for the two-branch combination.

**Cost.** Probes 2048, jump-normal step and gradients together at most $16384-2048-8192=6144$ queries, main
8192. Auxiliary
$O(n_gd^2+d^3+8192d)$, memory $O(d^2+8192d)$.

**Comparison with B-GPCA (H3, C1, C2, C3, C4, C6).** *A: better* — the guarantee holds without the family
label and covers the identification step (option trigger, rare-set detection, jump test) with explicit
(zero) failure probabilities on these classes, while keeping the reference's guarantee type.
*B: equal* — same main phase (8192-point scrambled Sobol' net in a gradient eigenbasis): unbiased, $o(1/n)$,
$\Gamma\sigma^2/n$. *C: equal* — structure estimation $\le 8192$ queries in both, same auxiliary cost.

## R5. Digital payoff: exact line integrals (family lv_digital)

**Branch/trigger.** Branch O with all positive probe values equal ($c$), upper support on the pilot lines.

**Class.** $\mathcal L_{\rm dig}$ with the monotonicity assumption **(M_O)**: along every line in direction
$\hat\theta$ the set $\{S_T>K\}$ is a half-line. As required by the family profile this is a stated
assumption; it holds when $x_m$ is increasing along $\hat\theta$ on the whole line (observed on all sampled
paths along $(1,\dots,1)/\sqrt m$ and the gradient direction, but not provable for all paths).

**Statement.** (i) After 17 bisection steps from a bracket of length $w$, $|\hat a-t^*|\le w2^{-18}$; (ii) the
computed line value $c\bar\Phi(\hat a)$ differs from the exact line integral $c\bar\Phi(t^*)$ by at most
$cw2^{-18}/\sqrt{2\pi}$ — there is no quadrature error because the payoff is the constant $c$ on the
support, and $c$ is read off exactly from the probe values; (iii) for $L$ independent lines,
$\mathbb E(\hat I-I)^2\le 2\operatorname{Var}(c\bar\Phi(t^*(Z_\perp)))/L+2\beta^2$,
$\beta=cw2^{-18}/\sqrt{2\pi}+c\bar\Phi(8.5)$; also the option trigger fires whenever one probe is positive and
at least 11 are zero (probability $\ge1-(1-q_+)^{1024}-\mathbb P(\mathrm{Bin}(1024,1-q_+)<11)$ with
$q_+=\mathbb P(S_T>K)$).

**Proof.** Bisection invariant; Lipschitz bound of $\bar\Phi$; bias–variance split with
$(u+v)^2\le2u^2+2v^2$ and the Monte Carlo bound. $\square$

**Lean.** `Cubature.R5_digital_lines`.

**Cost.** Direction $(d+16)\times22$ queries ($\le1760$), pilot $480$, lines $2+17=19$ queries each
($\approx 700$ lines). Auxiliary $O(Ld)$, memory $O(Ld)$.

**Comparison with B-TAILPRE (lv_digital).** *A: better* — the same monotone-support assumption as the
reference's exact-line-integral statement, but no family label: the option trigger, the digital test (all
positive probe values equal) and the payoff constant $c$ are identified from the probes, and the identification
failure probability is explicit (statement (iii)). *B: equal* — same guarantee type (conditionally
unbiased up to a deterministic bias), our bias has no quadrature term and a location error $w2^{-18}$
instead of $2^{-14}$ probe spacings (constants only). *C: better* — direction estimation $\le 1760$ queries
versus $4600$–$5200$, and 19 queries per line versus 38 per line with a jump.

## R6. Call payoff: kink test and RQMC along the estimated direction (family lv_call)

**Branch/trigger.** Branch O, non-digital, upper support, and the *kink test* finds no jump: for every pilot
line with a transition, 12 bisection steps for $f>0$ inside the grid cell of the transition, then the value
$g(b)$ at the upper end of the final bracket is compared with $g(b+0.5)$; a jump is declared if
$g(b)>0.05\,g(b+0.5)$. No jump on any pilot line $\Rightarrow$ main phase: 8192-point scrambled
Sobol' net mapped by $\Phi^{-1}$ in the orthonormal basis $(\hat\theta,W)$ ($W$ ordered by the projected
gradient covariance), $\hat I=\frac1{8192}\sum f(\cdot)$. (A jump on some line, as for barrier payoffs, keeps
pre-integration; that sub-branch is not used for the call class under the assumption below.)

**Class.** $\mathcal L_{\rm call}$, and for the identification statement the line regularity **(K)**: along each
pilot line the payoff is $0$ up to the kink $t^*$, positive after it, and $|g(s)|\le\kappa(s-t^*)$ for
$s\ge t^*$ with $\kappa\,w\,2^{-12}\le0.05\,g(b+0.5)$ ($w=1$ is the grid step). (K) holds whenever $S_T$ is
increasing along the line with slope at most $\kappa$ near the strike, the setting of the family profile.

**Statement.** (i) Under (K), the value at the upper end of the final bracket is at most $\kappa w2^{-12}$
(`R6_kink_test`), so the kink test never fires and the RQMC branch runs; (ii) whatever basis is used, each
main-phase point has law $\gamma_d$, so $\mathbb E\hat I=I$ (R4(iv)); (iii) $\operatorname{Var}\hat I\le\Gamma\sigma^2(f)/8192$
and $o(1/8192)$ (Owen 1997, 1998; Pan–Owen 2023), with $\sigma^2(f)\le\mathbb E f^2<\infty$; (iv) the option
trigger fails only if the probe has no positive value or fewer than 11 zeros (probability at most
$(1-q_+)^{1024}+\mathbb P(\mathrm{Bin}(1024,1-q_+)<11)$, $q_+=\mathbb P(S_T>K)$); synthetic families never trigger it
(R4(i)).

**Proof.** (i) Bisection keeps the threshold inside the final bracket of width $w2^{-12}$; the upper end $b$ is
$\ge t^*$, hence $|g(b)|\le\kappa(b-t^*)\le\kappa w2^{-12}$. (ii) linearity, $X_i\sim\gamma_d$. (iii) cited. $\square$

**Lean.** `Cubature.R6_kink_test`, `Cubature.R4_default_robust` (iv) and (i); `Cubature.R6_call_kink` (the
second-order localization bound, used for the barrier sub-branch).

**Cost.** Probe 1024, gradients $8d\le512$, pilot $32\times15=480$, kink test $\le32\times14$, main 8192; the
guarantee above is attained once these $\le 10700$ queries are spent; the rest of the budget buys further
gradients at positive probe points (at most 256), which only change the ordering of $\hat\theta^\perp$, as the
reference's leftover gradients only change its basis. Auxiliary $O(8192d+n_gd^2+d^3)$, memory $O(8192d)$.

**Comparison with B-GPCA (lv_call).** *A: better* — the guarantee needs no family label and covers the
identification (option trigger, kink test) with explicit conditions; *B: equal* — same guarantee type
(unbiased, $\Gamma\sigma^2/8192$, $o(1/n)$) for the same main-phase size; *C: equal* — both use the whole budget,
the guaranteed part of ours needs at most $10700$ queries.

## References (versions and theorem numbers used)

* A. B. Owen, *Scrambled net variance for integrals of smooth functions*, Ann. Statist. 25 (1997) — $o(1/n)$.
* A. B. Owen, *Scrambling Sobol' and Niederreiter–Xing points*, J. Complexity 14 (1998), Thm 1 (gain bound).
* A. B. Owen, *Variance with alternative scramblings of digital nets*, ACM TOMACS 13 (2003) (LMS variance).
* Z. Pan, A. B. Owen, *The nonzero gain coefficients of Sobol's sequences are always powers of two*,
  J. Complexity 75 (2023), Thm 2 ($\Gamma\le2^{t+s-1}$).
* A. B. Owen, Y. Zhou, *Safe and effective importance sampling*, JASA 95 (2000), §3 (defensive mixtures,
  balance heuristic).
* E. Veach, PhD thesis, Stanford (1997), Thm 9.2 (balance heuristic variance).
* W. Hoeffding, *Probability inequalities for sums of bounded random variables*, JASA 58 (1963), Thm 1.
* H. Chernoff, *A note on an inequality involving the normal distribution*, Ann. Probab. 9 (1981);
  V. I. Bogachev, *Gaussian Measures*, AMS (1998), Thm 1.6.4 (Gaussian Poincaré inequality).
* B. Mityagin, *The zero set of a real analytic function*, arXiv:1512.07276 (2015) (null zero sets).
* P. J. Davis, P. Rabinowitz, *Methods of Numerical Integration*, 2nd ed., Academic Press (1984), §2.7.
* S. K. Au, J. L. Beck (1999); Y. Xiao, X. Wang (2019); S. Liu, A. B. Owen (2023): the reference methods.
