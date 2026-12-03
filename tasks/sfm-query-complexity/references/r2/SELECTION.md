# sfm-query-complexity v3: r2 Strong Human Reference Pre-Registration & Selection Record

**Pre-registration timestamp**: `2026-12-03 18:01 CST (UTC+8)` — **written strictly before any sweep, benchmark run, or evaluation on any instance.**  
*(Do not edit any section above `## Sweep Results & Selection` once evaluation begins; append all evaluation results, selection verdict, and official driver validation numbers as a new final section.)*

---

## 1. Scope, Data, and Governance

- **Task**: `sfm-query-complexity` (`v3`), black-box value-oracle submodular function minimization (SFM) with critical balance $f(\emptyset) = f(V) = 0$, $f^* < 0$, zero trivially eliminable variables (`elim_count == 0`), hidden ground-set permutation, $n \in \{160, 192, 200, 240, 288, 320, 384\}$, and strictly subquadratic budgets `tight` ($Q = 6n$) and `moderate` ($Q = 12n$).
- **Data (60 public instances only)**:
  - `tasks/sfm-query-complexity/versions/v3/data/samples/instances.json` (12 instances: 6 families $\times$ 2 regimes $\times$ 1)
  - `tasks/sfm-query-complexity/versions/v3/data/public/instances.json` (48 instances: 6 families $\times$ 2 regimes $\times$ 4)
  - Total: **60 instances** (5 per family $\times$ regime cell across `graph_cut`, `hypergraph_cut`, `coverage_fl`, `logdet_dpp`, `smooth_concave`, `cgjs_layered`).
  - Hidden test data (`data/private/`), `var/stores/`, and AI submissions (`tasks/*/solutions/`) are **strictly excluded and never accessed**.
- **Published Human Literature Only**: Every candidate configuration implements published human SFM algorithms with explicit citations below.
- **Deterministic Evaluation Seed**: Every candidate uses the deterministic protocol seed `101 + n * 17` (matching `r1/strong`; `anchor_r1_weak` uses `101 + n * 17 + budget * 3` matching `r1/weak`) so the in-process sweep matches the frozen protocol solver bit-for-bit.

---

## 2. Metric, Hard Constraints, and Selection Rule

- **Per-instance error**: Smoothed-log normalized suboptimality gap with $\tau = 10^{-3}$ and cap $1.0$:
  \[
  g_i(\hat{S}_i) = \max\!\left(0,\; \frac{f_i(\hat{S}_i) - f_i^*}{-f_i^*}\right), \qquad
  e_i = \frac{\log_{10}\!\bigl(1 + \min(g_i(\hat{S}_i), 1.0) / \tau\bigr)}{\log_{10}(1 + 1/\tau)} \in [0, 1].
  \]
  Any failure (exception, crash, timeout, over-budget query, invalid subset, non-finite value) receives $e_i = 1.0$.
- **Aggregate objective ($E_{60}$, lower is better)**: Equal-weight nested mean — arithmetic mean of $e_i$ within each (family $\times$ regime) cell, equal-weight mean of (`tight`, `moderate`) per family, then equal-weight mean across the 6 families.
- **Hard constraints (eligibility)**:
  1. **0 failures** across all 60 instances (strict `used_queries <= budget`, exact bitmask query accounting where every uncached oracle query counts).
  2. **Per-instance wall time $\le 15.0\text{ s}$** single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) on all 60 instances (leaving wide headroom below the 24.0 s validation threshold and 30.0 s task limit).
  3. **Self-contained implementation**: Python standard library + NumPy only, speaking the stdin/stdout JSON-lines protocol (`eval_bits` / `result`).
- **Fixed selection rule**:
  - Select the eligible candidate configuration with the **lowest $E_{60}$**.
  - **Tie-breaker**: Any eligible candidates within $10^{-4}$ of the best $E_{60}$ are broken in favor of the **simpler / faster** configuration (fewer algorithmic stages/hyperparameters, then lower max per-instance wall time).
  - `T1_01_r1_strong` (exact `r1/strong`) is included as an eligible candidate so `r2/strong` can never be weaker than `r1/strong`.
  - `anchor_r1_weak` (exact `r1/weak`) is evaluated once as the 0-point anchor and is not eligible for selection.
- **Deadline policy**: Tiers 1–5 are evaluated strictly in order (complete a tier before starting the next). At **19:50 CST**, finish the tier currently in progress and stop sweeping; any tiers not yet started are abandoned.

---

## 3. Pre-Registered Candidate Grid (30 Concrete Configurations in 5 Tiers + 1 Weak Anchor)

### Comparison Anchor (not eligible for selection)
- **`anchor_r1_weak`**: Exact `r1/weak` (`Weak-RandLocal`: $1n$ multi-density random probes $p \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$ + random-restart 1-opt local search).

### Shared Building Blocks (All Published Literature)
- **Cached Batched Edmonds Greedy Oracle** (Edmonds 1970; Bach *FTML* 2013): caches every evaluated subset by LSB-first packed bitmask (zero cost on prefix hits), batches all uncached prefixes into a single `eval_bits` call, checks `need <= remaining() - reserve` before submitting so polish reserve is strictly preserved.
- **Exact QR/SVD Wolfe Simplex QP & IRLS Separable Master** (Wolfe *Math. Program.* 1976; Fujishige 1980; Bach *FTML* 2013 Prop. 8.2): solves $\min_{w \in \Delta_K} \frac{1}{2}\|D^{-1/2} B w\|_2^2$ via finite-termination Wolfe active-set QR (SVD fallback), and solves strictly convex separable duals $\Psi(x) = \sum_i \psi_i(x_i)$ concave in $x_i^2$ (LogCosh / Entropic Bundle, Pseudo-Huber, smoothed $\ell_p$) via monotonic Majorization-Minimization / IRLS calling the exact weighted Wolfe QP to Frank–Wolfe gap $\le 10^{-9}$.
- **Exact Edmonds Duality-Gap Safe Screening** (Edmonds 1970; Fujishige 1980; Bach *FTML* 2013): for current base $x \in B(f)$ and incumbent $f_{\text{best}}$, gap $g = f_{\text{best}} - \sum_i \min(x_i, 0)$; whenever $x_i < -g$ (resp. $x_i > g$), $i \in S^*$ (resp. $i \notin S^*$) is guaranteed, allowing exact contraction/deletion if triggered.
- **Coarse-to-Fine Level-Set Rounding Sweep** (Fujishige 1980; Chakrabarty–Jain–Kothari *NIPS* 2014; Bach 2013): on the final continuous dual/primal iterate $x$, evaluates prefixes around the zero-crossing $k_0 = |\{i : x_i < 0\}|$ ($k_0 \pm \{0, 1, 2, 4, 8, 16\}$) plus 16 evenly spaced quantiles in $[0.10n, 0.90n]$, then refines locally around the best prefix ($\pm 6$ steps and midpoints), total $\le 40$ uncached queries.
- **Incumbent-Anchored Cumulative Block Sweep** (Fujishige 1980 / Lovász contraction-restriction rounding): from current incumbent $S$ and vector $x$, tests cumulative additions $S \cup \{u_1, \dots, u_k\}$ ($u$ sorted ascending by $x$ in $V \setminus S$) and cumulative removals $S \setminus \{v_1, \dots, v_k\}$ ($v$ sorted descending by $x$ in $S$) for $k \in \{2, 3, 4, 6, 8, 12, 16, 24\}$ ($\le 16$ queries, single batch), enabling cohesive hyperedge/cluster flips blocked to 1-opt.
- **MNP-Guided Boundary-First 1-opt Polish (`guided_1opt`)**: cached sequential 1-opt sorting coordinates by signed linear discrepancy `flip_score[i] = -x[i] if cur[i] else x[i]` ascending (disagreements with $\operatorname{sign}(x)$ first, then smallest $|x_i|$ boundary elements, confident elements last), repeating until local optimality or budget exhaustion.
- **Alternating Majorization-Minimization (`MMin-I/II`)** (Iyer, Jegelka & Bilmes *ICML* 2013): MMin-I (grow) adds $A = \{j \notin X : f(X \cup \{j\}) < f(X)\}$ simultaneously; MMin-II (shrink) removes $R = \{j \in X : f(X \setminus \{j\}) < f(X)\}$ simultaneously; each step is guaranteed non-increasing by submodular supergradient majorization.

---

### Tier 1 — Baseline & MNP Rounding / Polish / Full-History Foundations (6 configs)
Literature: Wolfe (*Math. Program.* 1976); Fujishige (*J. Oper. Res. Soc. Japan* 1980); Fujishige & Isotani (*Math. Program.* 2011); Chakrabarty, Jain & Kothari (*NIPS* 2014); Lacoste-Julien & Jaggi (*ICML* 2015); Bach (*FTML* 2013, Ch. 10).

| ID | Method & Exact Parameters |
| --- | --- |
| `T1_01_r1_strong` | Exact `r1/strong`: QR-stabilized Fujishige–Wolfe MNP (`init='rand'`), single `{x<0}` check, random-order 1-opt, `reserve = 1.0n`. |
| `T1_02_mnp_sweep_g1opt_r10` | Standard QR-MNP + final coarse-to-fine level-set sweep (`<=40` q) + `guided_1opt`, `reserve = 1.0n`. |
| `T1_03_mnp_sweep_blk_g1opt_r10` | Standard QR-MNP + level-set sweep + incumbent block sweep (`<=16` q) + `guided_1opt`, `reserve = 1.0n`. |
| `T1_04_mnp_fcfw_l2_r10` | Full-History Fully-Corrective FW on $\frac{1}{2}\|x\|_2^2$ (no permanent vertex drops + exact safe screening) + level-set & block sweep + `guided_1opt`, `reserve = 1.0n`. |
| `T1_05_mnp_fcfw_l2_r18` | Same as `T1_04_mnp_fcfw_l2_r10` with `reserve = 1.8n` (trades 1 full chain for deeper polish). |
| `T1_06_mnp_fcfw_l2_r00` | Same as `T1_04_mnp_fcfw_l2_r10` with `reserve = 0.0` (maximum full chains: 6 on tight, 12 on moderate; leftover queries on `{x<0}` / sweep / polish). |

---

### Tier 2 — Scale-Normalized / Weighted MNP & Smoothed-$\ell_1$ / Entropic Dual FCFW (8 configs)
Literature: Fujishige (1980); Nagano (*Math. Program.* 2007); Nesterov (*Math. Program.* 2005); Lemaréchal (1978); Kiwiel (*Math. Program.* 1990); Bach (*FTML* 2013, Prop. 8.2 & Sec. 10.3–10.4); Lacoste-Julien & Jaggi (*ICML* 2015).  
All Tier 2 configs use full-history FCFW over $B(f)$, scale-invariant parameters derived solely from observed bases (spread $s_i = \max(\max_k b_{k,i} - \min_k b_{k,i},\; 0.1\,\mathrm{med}_j(\mathrm{span}_j))$ activated from iteration $\ge 2$, and scale $\sigma_0 = \mathrm{med}_i(|b_{0,i}|)$), final level-set & block sweep, and `guided_1opt` with `reserve = 1.0n`.

| ID | Method & Exact Parameters |
| --- | --- |
| `T2_01_wmnp_lin` | Linear-Scale-Weighted MNP: $\min_{x \in B(f)} \frac{1}{2}\sum_i x_i^2 / d_i$ with $d_i = s_i$ (matches linear units of $f$), LMO `argsort(x / d)`. |
| `T2_02_wmnp_sqrt` | Sqrt-Scale-Weighted MNP: $d_i = \sqrt{s_i}$, LMO `argsort(x / d)`. |
| `T2_03_wmnp_var` | Variance-Scale-Weighted MNP: $d_i = s_i^2$, LMO `argsort(x / d)`. |
| `T2_04_logcosh_g05` | Entropic Proximal Bundle / LogCosh Smoothed-$\ell_1$ FCFW: $\min \sum_i \mu \log\cosh(x_i / (2\mu))$, $\mu = 0.5\,\sigma_0$ (exact dual of KL-regularized cutting plane on $[0,1]^n$). |
| `T2_05_logcosh_g15` | Entropic Proximal Bundle / LogCosh FCFW with $\mu = 1.5\,\sigma_0$. |
| `T2_06_logcosh_coord` | Coordinate-Scaled Entropic Dual FCFW: $\min \sum_i \mu_i \log\cosh(x_i / (2\mu_i))$ with $\mu_i = 0.5\,s_i$, LMO `argsort(x / mu)`. |
| `T2_07_phuber_anneal` | Annealed Pseudo-Huber Smoothed-$\ell_1$ FCFW: $\min \sum_i \sqrt{x_i^2 + \mu_t^2}$ with continuation $\mu_t = 2.0\,\sigma_0 \cdot 0.7^{t-1}$ toward exact Edmonds $\ell_1$ dual. |
| `T2_08_lp14_fcfw` | Separable $\ell_p$-Norm FCFW ($p = 1.4$): $\min \frac{1}{p}\sum_i (x_i^2 + \epsilon^2)^{p/2}$ with $\epsilon = 10^{-2}\,\sigma_0$. |

---

### Tier 3 — Contraction-Restriction (Zoom-In) & Divide-and-Conquer Decomposition (6 configs)
Literature: Fujishige (1980); Groenevelt (*Math. Oper. Res.* 1991); Nagano (*Math. Program.* 2007); Fujishige & Isotani (2011); Bach (*FTML* 2013, Prop. 10.5).  
In Two-Stage Zoom-In, Stage 1 runs full-space FCFW on $V$ for `s1_frac` of `budget - reserve`, then contracts the most negative coordinates of $\{x_i < 0\}$ into $L$ and deletes the most positive coordinates of $\{x_i \ge 0\}$ into $R$ (proportional to sign counts, keeping $\ge 15\%$ of each sign class active) to leave an active band $M$ of size `active_frac * n`. Stage 2 runs FCFW on the exact submodular minor $f_L^M(T) = f(L \cup T) - f(L)$ warm-ordered by Stage-1 $x|_M$, followed by level-set sweep on $M$, full-space incumbent block sweep, and full-space `guided_1opt` on all $n$ coordinates.

| ID | Method & Exact Parameters |
| --- | --- |
| `T3_01_zoom_l2_s50_m50` | Two-Stage Zoom-In FCFW-$\ell_2$: `s1_frac = 0.50`, `active_frac = 0.50`, `reserve = 1.0n`. |
| `T3_02_zoom_l2_s60_m45` | Two-Stage Zoom-In FCFW-$\ell_2$: `s1_frac = 0.60`, `active_frac = 0.45`, `reserve = 1.0n`. |
| `T3_03_zoom_l2_s50_m50_r065` | Two-Stage Zoom-In FCFW-$\ell_2$: `s1_frac = 0.50`, `active_frac = 0.50`, `reserve = 0.65n` (fits an extra Zoom-In chain). |
| `T3_04_zoom_logcosh` | Two-Stage Zoom-In Entropic/LogCosh FCFW ($\gamma = 0.5$): `s1_frac = 0.50`, `active_frac = 0.50`, `reserve = 1.0n`. |
| `T3_05_zoom_wmnp` | Two-Stage Zoom-In Linear-Scale-Weighted MNP ($d_i = s_i$): `s1_frac = 0.50`, `active_frac = 0.50`, `reserve = 1.0n`. |
| `T3_06_decomp_dnc` | Two-Block Divide-and-Conquer Decomposition MNP (Groenevelt 1991; Bach 2013 Prop. 10.5): Stage 1 FCFW-$\ell_2$ (`s1_frac = 0.55`), splits at $A = \text{best\_mask}$, alternates restriction $f|_A$ and contraction $f_A$ MNP chains (testing $T_1 \subseteq A$, $T_2 \supseteq A$, and $T_1 \cup (T_2 \setminus A)$), then full-space `guided_1opt` (`reserve = 1.0n`). |

---

### Tier 4 — Alternative Published SFM Families: Frank–Wolfe (PFW/AFW), Lovász Subgradient / Dual Averaging, and MMin-I/II Hybrids (7 configs)
Literature: Wolfe (1970); Lovász (1983); Beck & Teboulle (*ORL* 2003); Nesterov (*Math. Program.* 2009); Jegelka, Lin & Bilmes (*NIPS* 2011); Iyer, Jegelka & Bilmes (*ICML* 2013); Lacoste-Julien & Jaggi (*ICML* 2015); Chakrabarty, Lee, Sidford & Wong (*STOC* 2017).

| ID | Method & Exact Parameters |
| --- | --- |
| `T4_01_pfw_l2` | Pairwise Frank–Wolfe (PFW) on $\frac{1}{2}\|x\|_2^2$ over $B(f)$ (exact line search on active vertex pair) + level-set & block sweep + `guided_1opt`, `reserve = 1.0n`. |
| `T4_02_afw_l2` | Away-Step Frank–Wolfe (AFW) on $\frac{1}{2}\|x\|_2^2$ over $B(f)$ (exact line search comparing FW vs away gap) + level-set & block sweep + `guided_1opt`, `reserve = 1.0n`. |
| `T4_03_lovasz_psg` | Lovász Projected Subgradient on $[0,1]^n$ with Polyak averaging $\bar{y}_t$ (CLSW17): normalized step $\eta_t = 0.8 / \sqrt{t+1}$ from $y_0 = \frac{1}{2}\mathbf{1}$, unclipped tie-breaking, final level-set & block sweep on $\bar{y}$ + `guided_1opt`, `reserve = 1.0n`. |
| `T4_04_lovasz_da` | Lovász Entropic Dual Averaging on $[0,1]^n$ (Nesterov 2009): $y_t = \sigma(-1.5\,\sum_{k<t} \tilde{b}_k / \sqrt{t})$ where $\tilde{b}_k = b_k / \mathrm{RMS}(b_k)$ (zero clipping ties) + level-set & block sweep + `guided_1opt`, `reserve = 1.0n`. |
| `T4_05_mmin_alt` | Standalone Alternating MMin-I/II (Iyer–Jegelka–Bilmes *ICML* 2013): starts from best prefix of 1 random Edmonds chain, alternates simultaneous MMin-I (grow) and MMin-II (shrink) to local minimum, restarts from fresh random Edmonds chain / probe if budget remains, finishes with 1-opt. |
| `T4_06_mmin_warm_mnp` | MMin-Warm-Started FCFW-$\ell_2$ Hybrid (IJB13 + JLB11): 1 random chain $\to$ 1 round MMin-I/II on best prefix $X_0$ $\to$ marginal-ordered base consistent with $X_1$ $\to$ FCFW-$\ell_2$ + level-set & block sweep + `guided_1opt`, `reserve = 1.0n`. |
| `T4_07_mnp_mmin_polish` | FCFW-$\ell_2$ + MMin-I/II Simultaneous Polish Hybrid (Wolfe 1976 + IJB13): FCFW-$\ell_2$ + level-set & block sweep $\to$ alternating MMin-I/II batch majorization polish + residual `guided_1opt`, `reserve = 1.2n`. |

---

### Tier 5 — Progressive Multi-Stage Hybrids & Marginal-Biased Initialization (3 configs)
Literature: Fujishige (1980); Groenevelt (1991); Nagano (2007); Fujishige & Isotani (2011); Jegelka, Lin & Bilmes (2011); Iyer, Jegelka & Bilmes (2013); Bach (*FTML* 2013).

| ID | Method & Exact Parameters |
| --- | --- |
| `T5_01_prog_zoom_logcosh` | Progressive 3-Stage Zoom-In Entropic/LogCosh FCFW ($\gamma = 0.5$): Stage 1 full $V$ (`45%`), Stage 2 active band $m_1 \approx 0.55n$ (`30%`), Stage 3 fine active band $m_2 \approx 0.30n$ (`25%`), then level-set & block sweep + full-space `guided_1opt`, `reserve = 0.8n`. |
| `T5_02_prog_zoom_wmnp_mmin` | Two-Stage Zoom-In Linear-Scale-Weighted MNP ($d_i = s_i$, `s1_frac = 0.45`, `active_frac = 0.50`) + level-set & block sweep + MMin-I/II simultaneous polish + residual `guided_1opt`, `reserve = 1.0n`. |
| `T5_03_mnp_marg_init` | Singleton/Co-Singleton Marginal-Initialized Weighted MNP (Fujishige–Isotani 2011; JLB11): evaluates all $n$ singletons $f(\{i\})$ and $n$ co-singletons $f(V \setminus \{i\})$ (all $2n$ cached), initializes first chain by midpoint order $f(\{i\}) + (f(V) - f(V \setminus \{i\}))$ and sets exact spread weights $d_i = f(\{i\}) - (f(V) - f(V \setminus \{i\}))$ in Weighted MNP + sweep + `guided_1opt`, `reserve = 0.8n`. |

---

## Author amendment (task author, 2026-12-03 18:59 CST — before any implementation or evaluation)

The implementer's session was aborted at 18:52 CST by an external interruption, after writing this pre-registration and before writing any code. No configuration has been implemented or evaluated and nobody has seen any result on the 60 instances. The deadline in §2 is moved from 19:50 CST to **20:45 CST** (finish the tier in progress, then stop; tiers not started are abandoned). Everything else — data, metric, hard constraints, selection rule, tiers and configurations — is unchanged.

---

## Sweep Results & Selection (`2026-12-03 19:18 CST`)

All 5 pre-registered tiers (30 eligible published human configurations + 1 `anchor_r1_weak` anchor = 31 total configs) completed well before the 20:45 CST deadline on the exact 60 public instances (`samples` 12 + `public` 48) inside a single-threaded grade lease (2 workers), with **0 failures** across all 31 configs and `max_wall_s <= 3.64 s` ($\ll 15.0\text{ s}$). Per-config JSON artifacts are saved in `var/r2-validate/sfm/<config_id>.json` and aggregated in `var/r2-validate/sfm/summary.json`.

### Implementation Note
During Tier 5 execution, `T5_01_prog_zoom_logcosh` stalled in Stage 3 (`m_2 ≈ 0.30n`) because an already-cached minor ordering (`need == 0` queries) returned a base already in `conv(B)` whose IRLS FW gap lay between the inner IRLS tolerance (`1e-9`) and outer `1e-12` check. Adding a duplicate-base termination check (`min_j ||B[:,j] - q||_inf <= 1e-10 * max(1, ||q||_inf)`), aligning IRLS outer tolerance to `1e-8`, and capping 0-query iterations resolved the loop; Tier 5 then completed in 23 s with 0 failures. Official container validation confirmed `0.0` per-case error difference on the selected `l2` winner `T3_02_zoom_l2_s60_m45`.

### Full 60-Instance Public Sweep Table

| Tier | Config ID | E60 | Samples (12) | Public (48) | Tight (6n) | Mod (12n) | graph_cut | hypergraph_cut | coverage_fl | logdet_dpp | smooth_concave | cgjs_layered | Fail | Max Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | `anchor_r1_weak` | 0.6969 | 0.7597 | 0.6812 | 0.8401 | 0.5536 | 0.738 | 0.861 | 0.700 | 0.429 | 0.872 | 0.580 | 0 | 1.16 |
| T1 | `T1_01_r1_strong` | 0.3754 | 0.4801 | 0.3492 | 0.5422 | 0.2086 | 0.506 | 0.546 | 0.262 | 0.176 | 0.421 | 0.341 | 0 | 0.63 |
| T1 | `T1_02_mnp_sweep_g1opt_r10` | 0.3265 | 0.4002 | 0.3081 | 0.4905 | 0.1626 | 0.390 | 0.483 | 0.251 | 0.197 | 0.355 | 0.282 | 0 | 0.56 |
| T1 | `T1_03_mnp_sweep_blk_g1opt_r10` | 0.3284 | 0.3948 | 0.3118 | 0.4916 | 0.1652 | 0.344 | 0.521 | 0.275 | 0.197 | 0.355 | 0.279 | 0 | 0.64 |
| T1 | `T1_04_mnp_fcfw_l2_r10` | 0.3284 | 0.3948 | 0.3118 | 0.4916 | 0.1652 | 0.344 | 0.521 | 0.275 | 0.197 | 0.355 | 0.279 | 0 | 0.76 |
| T1 | `T1_05_mnp_fcfw_l2_r18` | 0.3306 | 0.3444 | 0.3272 | 0.5288 | 0.1324 | 0.331 | 0.485 | 0.380 | 0.105 | 0.427 | 0.256 | 0 | 0.64 |
| T1 | `T1_06_mnp_fcfw_l2_r00` | 0.5879 | 0.6195 | 0.5800 | 0.8039 | 0.3719 | 0.650 | 0.593 | 0.425 | 0.653 | 0.630 | 0.577 | 0 | 0.63 |
| T2 | `T2_01_wmnp_lin` | 0.4068 | 0.4090 | 0.4062 | 0.5711 | 0.2425 | 0.432 | 0.612 | 0.292 | 0.224 | 0.525 | 0.355 | 0 | 0.69 |
| T2 | `T2_02_wmnp_sqrt` | 0.3388 | 0.3321 | 0.3404 | 0.4676 | 0.2099 | 0.424 | 0.514 | 0.199 | 0.159 | 0.431 | 0.306 | 0 | 0.62 |
| T2 | `T2_03_wmnp_var` | 0.5613 | 0.5714 | 0.5588 | 0.7205 | 0.4021 | 0.486 | 0.722 | 0.393 | 0.609 | 0.738 | 0.420 | 0 | 0.63 |
| T2 | `T2_04_logcosh_g05` | 0.3576 | 0.4377 | 0.3376 | 0.5061 | 0.2091 | 0.354 | 0.524 | 0.283 | 0.217 | 0.397 | 0.370 | 0 | 0.73 |
| T2 | `T2_05_logcosh_g15` | 0.3600 | 0.3495 | 0.3626 | 0.5045 | 0.2154 | 0.435 | 0.549 | 0.362 | 0.223 | 0.252 | 0.339 | 0 | 0.63 |
| T2 | `T2_06_logcosh_coord` | 0.3641 | 0.3828 | 0.3594 | 0.5009 | 0.2272 | 0.359 | 0.594 | 0.231 | 0.250 | 0.400 | 0.350 | 0 | 0.65 |
| T2 | `T2_07_phuber_anneal` | 0.3902 | 0.3465 | 0.4012 | 0.5677 | 0.2127 | 0.376 | 0.551 | 0.292 | 0.226 | 0.512 | 0.384 | 0 | 0.71 |
| T2 | `T2_08_lp14_fcfw` | 0.3541 | 0.3248 | 0.3614 | 0.4900 | 0.2182 | 0.392 | 0.542 | 0.280 | 0.129 | 0.415 | 0.366 | 0 | 1.03 |
| T3 | `T3_01_zoom_l2_s50_m50` | 0.4344 | 0.3671 | 0.4513 | 0.6795 | 0.1893 | 0.424 | 0.732 | 0.500 | 0.111 | 0.580 | 0.260 | 0 | 0.74 |
| T3 | **`T3_02_zoom_l2_s60_m45`** | **0.3209** | **0.4034** | **0.3003** | **0.4772** | **0.1646** | **0.324** | **0.643** | **0.301** | **0.078** | **0.291** | **0.289** | **0** | **0.91** |
| T3 | `T3_03_zoom_l2_s50_m50_r065` | 0.5931 | 0.5051 | 0.6152 | 0.8229 | 0.3634 | 0.599 | 0.745 | 0.582 | 0.632 | 0.664 | 0.337 | 0 | 0.72 |
| T3 | `T3_04_zoom_logcosh` | 0.4415 | 0.3725 | 0.4588 | 0.6830 | 0.2000 | 0.453 | 0.754 | 0.473 | 0.111 | 0.514 | 0.344 | 0 | 0.99 |
| T3 | `T3_05_zoom_wmnp` | 0.3300 | 0.3236 | 0.3316 | 0.4619 | 0.1981 | 0.302 | 0.694 | 0.165 | 0.177 | 0.349 | 0.293 | 0 | 0.65 |
| T3 | `T3_06_decomp_dnc` | 0.4798 | 0.4682 | 0.4827 | 0.7227 | 0.2370 | 0.412 | 0.575 | 0.522 | 0.274 | 0.632 | 0.464 | 0 | 0.66 |
| T4 | `T4_01_pfw_l2` | 0.3857 | 0.3760 | 0.3881 | 0.5830 | 0.1883 | 0.407 | 0.670 | 0.423 | 0.197 | 0.258 | 0.360 | 0 | 0.67 |
| T4 | `T4_02_afw_l2` | 0.3683 | 0.3684 | 0.3682 | 0.5131 | 0.2234 | 0.468 | 0.657 | 0.412 | 0.157 | 0.126 | 0.389 | 0 | 0.63 |
| T4 | `T4_03_lovasz_psg` | 0.4735 | 0.5381 | 0.4573 | 0.5685 | 0.3786 | 0.516 | 0.855 | 0.387 | 0.129 | 0.338 | 0.616 | 0 | 0.69 |
| T4 | `T4_04_lovasz_da` | 0.3916 | 0.3215 | 0.4091 | 0.5737 | 0.2095 | 0.337 | 0.759 | 0.336 | 0.141 | 0.464 | 0.313 | 0 | 0.56 |
| T4 | `T4_05_mmin_alt` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.66 |
| T4 | `T4_06_mmin_warm_mnp` | 0.4879 | 0.5930 | 0.4616 | 0.6988 | 0.2769 | 0.463 | 0.565 | 0.517 | 0.419 | 0.539 | 0.424 | 0 | 0.63 |
| T4 | `T4_07_mnp_mmin_polish` | 0.3644 | 0.3749 | 0.3618 | 0.5582 | 0.1706 | 0.354 | 0.547 | 0.398 | 0.123 | 0.428 | 0.337 | 0 | 0.47 |
| T5 | `T5_01_prog_zoom_logcosh` | 0.5251 | 0.4586 | 0.5418 | 0.8163 | 0.2340 | 0.497 | 0.749 | 0.482 | 0.458 | 0.642 | 0.323 | 0 | 3.64 |
| T5 | `T5_02_prog_zoom_wmnp_mmin` | 0.4164 | 0.3648 | 0.4293 | 0.4779 | 0.3549 | 0.465 | 0.769 | 0.236 | 0.206 | 0.346 | 0.476 | 0 | 0.61 |
| T5 | `T5_03_mnp_marg_init` | 0.4112 | 0.4444 | 0.4029 | 0.6106 | 0.2117 | 0.308 | 0.450 | 0.467 | 0.227 | 0.588 | 0.428 | 0 | 0.64 |

### Anchors & Selected Winner
- **Weak anchor (`anchor_r1_weak`)**: $E_{60} = 0.6969$ (`samples` $0.7597$, `public` $0.6812$, `tight` $0.8401$, `moderate` $0.5536$, 0 failures, max wall `1.16 s`).
- **Prior strong reference (`T1_01_r1_strong`)**: $E_{60} = 0.3754$ (`samples` $0.4801$, `public` $0.3492$, `tight` $0.5422$, `moderate` $0.2086$, 0 failures, max wall `0.63 s`).
- **Selected Winner (strictly by pre-registered rule)**: **`T3_02_zoom_l2_s60_m45`** — Two-Stage Contraction-Restriction (Zoom-In) Full-History FCFW-$\ell_2$ MNP (`s1_frac = 0.60`, `active_frac = 0.45`, `reserve = 1.0n`) + minor level-set rounding sweep + full-space incumbent block sweep + full-space MNP-guided boundary-first 1-opt polish.
  - $E_{60} = \mathbf{0.320896}$ (strictly #1 among all 30 eligible configs; margin $+0.005634$ over #2 `T1_02_mnp_sweep_g1opt_r10` at `0.326530`, well outside the `1e-4` tie-breaker threshold).
  - Improves over `r1/strong` by $-0.0545$ ($14.5\%$ relative reduction in raw error), improving both `tight` ($0.5422 \to 0.4772$) and `moderate` ($0.2086 \to 0.1646$) regimes.
  - Frozen as self-contained stdlib+NumPy submission in `tasks/sfm-query-complexity/references/r2/strong/{solve.py,run.sh,README.md}`.

### Official Container Driver Validation (`arena/operator_drivers/sfm_query_complexity.py`, image `sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`)
- **`samples` (12 instances, `var/r2-validate/sfm/driver-samples/summary.json`)**:
  - `status`: `ok`, `failures`: `0`, `max_wall_s`: `0.876 s` ($\le 24.0\text{ s}$)
  - `raw_error`: `0.403352` (exact `0.0` discrepancy vs sweep `0.403352`)
- **`public` (48 instances, `var/r2-validate/sfm/driver-public/summary.json`)**:
  - `status`: `ok`, `failures`: `0`, `max_wall_s`: `1.109 s` ($\le 24.0\text{ s}$)
  - `raw_error`: `0.300282` (exact `0.0` discrepancy vs sweep `0.300282`)
- **Per-case discrepancy across all 60 instances**: `max_abs_err_diff = 0.0` (bit-for-bit exact match between in-process sweep and containerized JSON-lines protocol execution).


---

## Author note on the public anchors (2026-12-03 20:00 CST)

The selection above was made on the 12 samples and the first public draw (base seed 1244881085). Because the winner was chosen on those same instances, its public-set error was optimistically biased (first-draw public 0.3003 vs private 0.3921), which would have made the public feedback about 10 points lower than the final private score. Before the v3 trial started, the 48-case public set was redrawn with a fresh seed (1391600414; same families, sizes, regimes and parameters), and the public anchors are computed on the new draw. The frozen r2 reference and this selection record are unchanged.
