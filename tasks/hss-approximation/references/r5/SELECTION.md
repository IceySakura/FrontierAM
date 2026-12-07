# HSS v5 — Yesypenko strong-reference candidate (r5), 2026-12-07

Preregistration: sections 0–3 were written before implementing or timing a solver or running any case. The selection population, grid, schedule and tie rule are fixed here. Append results in §4; do not change the v5 anchor, consult submissions for tuning, or use private data.

## 0. What is being tested?

Anna Yesypenko, *Quasi-Optimal Randomized Recovery of H² Matrices*, arXiv:2610.04574v1 (3 October 2026). Source: the [locally supplied PDF](../../frontier/p_2610.04574.pdf), SHA-256 `c8aab1b293ff78217b3db4c8c74866f7f3bd31611dc70397954e158b8d15e2c6`; also [extracted text](../../frontier/YES26.txt). The dossier's HTML labels Algorithms 2 and 3 / Corollary 7 correspond to **B.2, B.3 and 4.4 in the printed PDF**. [The frontier comparison](../../frontier/FRONTIER.md) concerns proved error at certified query counts. This experiment asks a different question: does the method produce the smallest measured error at the *v5 budgets*?

### Transcription (real case; all page references are printed PDF pages)

* **One-level B.2** (p. 27, lines 1–18; §2.2 pp. 5–7, (2.3)–(2.6)). Input: boxes, compressed subset, neighbor lists, ranks, oversampling \(p\ge2\), tests and forward/adjoint samples of width \(s\ge\max_\tau(n_\tau+k_\tau+p)\), where \(n_\tau\) is the sum of incoming neighbor dimensions. For each compressed box, stack the test rows of the box and its neighbors as \(G_\Omega\) and choose \(k_\tau+p\) orthonormal null vectors using only that matrix; do the same for \(G_\Psi\). The leading \(k_\tau\) left singular vectors of \(Y_\tau K_\Omega,Z_\tau K_\Psi\) give \(U_S,V_S\). Complete each with \(U_R,V_R\) to orthogonal \(U,V\); uncompressed boxes use identities with empty \(R\). Rotate the rows of \((Y,\Psi)\) by \(U^\top\), and \((Z,\Omega)\) by \(V^\top\). In the new coordinates extract all own/near columns of \(\widetilde C_{R,:}=\widehat Y_R\widehat G_\Omega^\dagger\) and own/near rows of \(\widetilde C_{:,R}^\top=\widehat Z_R\widehat G_\Psi^\dagger\). **The forward estimate wins on overlapping RR**, not their average. Store transforms and these coefficients; SS is not fitted. In weak admissibility there are no other neighbors or uncompressed boxes. In task coordinates store \(D_\tau=U\,[0,\widetilde C_{SR};\widetilde C_{RS},\widetilde C_{RR}]\,V^\top\), not the full diagonal fit.
* **Resketched B.3** (p. 28, lines 1–10; §3.2 p. 9 (3.1), §3.3 p. 10 (3.7), (3.9); §4.1 pp. 11–12 (4.1)). For each level \(L,\ldots,\ell_0\), independently draw Gaussian \(\widehat\Omega,\widehat\Psi\) in its incoming coordinates. Lift via the nested source/target maps \(\mathcal V,\mathcal U\), multiply by \(A,A^\top\), project via \(\mathcal U^\top,\mathcal V^\top\). Thus the samples are of \(\mathcal U^\top A\mathcal V\) **without subtracting earlier estimated details**. Run B.2 on all current boxes and store transforms and retained detail coefficients. After the last level read \(D^0=\mathcal U_{S_1}^\top(A\mathcal V_{S_1})\) with \(2k\) forward columns. Return this block and all level factors.
* **Weak Corollary 4.4** (p. 15; (4.5) pp. 13–14, (4.8)–(4.10) pp. 14–15). Binary tree, \(\ell_0=1\), self-only neighbors, \(L=O(\log(N/k))\), uniform rank \(k\), leaves of size at most \(2k\). Then \(\mathbb E\|A-\widetilde A\|_F\le\sqrt{2L}\,\alpha_{k,p}\sqrt{1+2k/(k+p-1)}\,\mathrm{OPT}\), where OPT is the best weak-class **norm** error and (A.1), p. 22 gives \(\alpha_{k,p}^2=1+(\sqrt{p\min\{e^2(k+p)/(p^2-1),k/(p-1)\}}+\sqrt{k/(p-1)})^2\). The end of Appendix A.3, p. 24 proves the squared bound before Jensen. Each task box has \(2k\) incoming coordinates: \(s=3k+p\), \(Ls+2k\) forward and \(Ls\) transpose queries, hence \(2Ls+2k\) total. This is not a bound in terms of the benchmark's computable lower bound LB.
* **Carried B.4** (p. 28, lines 1–15; §4.2 pp. 12–13, (4.2)–(4.4); width (4.6) p. 14). Draw one Gaussian pair at the leaf level. After each B.2 apply \(\widehat Y_S\gets\widehat Y_S-\widetilde C_{SR}\widehat\Omega_R,\ \widehat Z_S\gets\widehat Z_S-\widetilde C_{RS}^\top\widehat\Psi_R\); stack surviving child tests and samples. Estimate the terminal block by \(\widehat Y_{S_1}\widehat\Omega_{S_1}^\dagger\) (forward only). Here \(s_\mathrm{carried}=\max(2k+p,3k+p)=3k+p\) per side. Remark 4.1 (p. 13) checks local row rank; the general relative-error theorem does **not** apply to carried sketches.

## 1. Instances and measurement

Same 12 `samples` and 48 `public` manifests, exact matrix generator, stored lower bounds, regimes and task HSS output checks as [r3](../r3/SELECTION.md). Five cases per family × regime. See [problem §4](../../versions/v5/workspace/task/problem.md) for all parameters and hidden transforms. Sources: SuiteSparse SPD PDE/FEM interface Schur complements; Matérn/rational-quadratic Gaussian-process kernels; Nyström oscillatory boundary integrals; finite-difference convection–diffusion exponentials; fractional elliptic operators; and the perturbed Amsel T12 coupling construction. Use both directions even for symmetric families. Candidate sees only \(N,L,k,Q\) and oracle products. Only those two manifests and the public matrices they identify may be opened.

## 2. Paper choices, fixed budget reduction and controls

**Only one swept parameter: target oversampling \(p\).** In fixed tie order: `2`, `10`, `4k`, `5k`, `8k`, `40`, `80`, `160`. The lower endpoint \(2\) is specified in §2.2.1 / Theorem 4.3; Fig. 5.2 p. 17 literally uses 10, 40, 160 (at \(k=20\)); Fig. 5.3 p. 18 uses 40 and 80 for weak carried tests; §5.1/Fig. 5.1 p. 16 uses \(4k\), §5.2 pp. 18–19 uses \(5k\), §5.3 pp. 20–21 uses \(8k\). Transfer the published **p choices**, not the quadtree/octree's width constants or the tested operator/rank pairs, to the task's binary formula \(s=3k+p\). No invented rank expansion, recompression, alternate block pattern, regularization, symmetry detector, extra validation queries or global refit. Use every one of the \(s-2k=k+p\) null directions at the actual width. All runs use float64. No seeds, widths, solver tolerances or placement policies are tuning axes.

For **each** target, measure three separate protocols; do not select across them:

1. **`reduced` — selection run, B.3 with a single fixed r3-style budget adaptation.** Always reserve \(2k\) for B.3's exact root. Let \(h=\lfloor(Q-2k)/2\rfloor,\ t=3k+p,\ R=\min(L,\max(1,\lfloor h/t\rfloor)),\ s=\min(t,\lfloor h/R\rfloor)\). New banks at \(L-\lfloor jL/R\rfloor,\ j=0,\ldots,R-1\); between them use exactly B.4's transport, not fresh probes. Actual \(p'=s-3k\) must be at least 2. Spend \(2Rs+2k\); do not arbitrarily widen banks with spare columns. At adequate budget this is literal B.3. **Fixed partial refresh placement is a task adaptation taken from r3, not a policy published or proved by Yesypenko.** All public tight/moderate cases violate even the minimum full count, so no budgeted row inherits Corollary 4.4. In particular a one-bank result with an exact root is *not* literal B.4.
2. **`full` — literal B.3, diagnostic only.** Provide a separate counting oracle with ceiling \(2Lt+2k\), use \(s=t,\ R=L\), and retain the original task-budget seed. Score its error on the identical matrices. Record actual columns and task-budget excess; **not eligible** for \(W\) or an official program score.
3. **`carried` — literal B.4, matched-budget challenger, not B.3.** \(s=\min(t,\lfloor Q/2\rfloor)\), actual \(p'=s-3k\ge2\). Use one bank and the forward-only sketched root. This is the paper's separate, theorem-free method with the oversampling knob capped; report it even if stronger than the selection winner.

Seed for all protocols: r3's `20261207 + 17*N + 13*k + Q` (Q always means original task budget), with `+100003*j` only for the post-selection stability check. Check the numerical row rank for local extraction and the B.4 root; fail rather than add unregistered rescue queries. Single-thread BLAS (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` = 1).

## 3. Hard constraints, decision and reproducibility

* Same in-process harness convention as r3: finite legal HSS factors, counted queries within the designated ceiling, no failures on all 60, longest solve ≤15.0 s. Exceptions, over-budget or nonfinite outputs get \(e_i=3\); record the failure reason. Report solver wall sums and maxima separately from matrix construction / dense grading. Test the frozen command separately over the real JSON-lines interface, including runtime against the task's 5 s floor; console I/O is not part of r3's in-process timing.
* \(e_i=\min(\log_{10}\max(\|A_i-B_i\|_F^2/\mathrm{LB}_i,1),3)\). \(E_{60}\): mean within (family,regime), equal mean of two regimes, equal mean over six families (r3 ordering and `np.mean`). Report both splits, tiers and all family × tier cells. Include **all** configurations, including ties and disqualified rows.
* Select smallest eligible `reduced` \(E_{60}\); among rows less than \(10^{-4}\) above the minimum use the printed p order. `full` and `carried` never feed the winner or a per-case best-of. Freeze this candidate even if worse than r3. Re-run every case via `strong/run.sh`; compare individual errors, query counts and aggregate by **exact** binary64 equality, not printed decimals or a tolerance. Three seeds for the frozen selection are informational, never reselection.
* Re-measure frozen r3 / r1 weak on this host and report their historical public figures separately. For the strongest-implementation criterion, losing to **one** legitimate matched-budget comparator suffices for FAIL. Beating r3 alone is not proof of PASS: also check literal carried and the available prior r2 implementation at matched budgets. Do not compare the dossier's private Packet HSS number directly with a public \(E_{60}\). If no challenger wins and Packet is unavailable on these same cases, report the broader criterion as undetermined. Do not recalibrate or promote any anchor here.
* For an exploratory program-only score on these 60, \(U,W\) are the local weak/r3 remeasurements: 0 if \(E\ge U\), \(50(U-E)/(U-W)\) if \(W\le E<U\), else \(100-50E/W\), invalid submissions 0 and infrastructure failure unmeasured. No private, theory or combined score.

## 4. Public results (2026-12-07)

**Criterion 5: FAIL — do not replace W.** The preregistered winner was `reduced_160`, \(E_{60}=0.7838578844\) (lower is better). It lost to [frozen r3](../r3/SELECTION.md) at \(0.7603209698\), a gap of \(+0.0235369146\) in mean clipped log excess, not in squared Frobenius error. The runner-up was `reduced_80` at \(0.7888864927\); no tie rule was used. All 8 reduced candidates were eligible.

**What actually ran.** Despite target \(p=160\), every winning case redraws **only at the leaf level**. In the tight tier \(s=20,24,32\) for \(k=4,6,8\) respectively, with \(p'=8,6,8\). In moderate, \((L,k;s,p')=(6,4;56,44),(6,6;84,66),(6,8;112,88),(7,4;66,54),(7,8;132,108),(8,4;76,64)\). In every case \(s\) columns go to each direction plus \(2k\) forward for the exact root; total equals the task budget. All other levels use the carried update. By contrast the low-\(p\) candidates did refresh: `reduced_2` used 4 or 5 fresh levels on moderate, `reduced_10` used 2 or 3, and `reduced_4k` used 2 throughout moderate. No candidate silently cuts a null basis or changes the output rank.

**Independent practicality check.** The archived Packet HSS command was available; it was run unmodified, on the **same 60 public matrices** behind the same budgets (not a comparison to its private score). \(E_{60}=0.4250022651\); tight \(0.5827233077\), moderate \(0.2672812225\); 0 failures, maximum 1.967 s. Its `solve.py` SHA-256 is `52f3f23a492f42171452ff45beac94b2a4a1fa9d8d2180317f7d1405c001c3e8`. This is a comparator only; no Packet implementation or parameter enters r5. It saw only its own read-only submission inside the stock offline v5 image.

**What the full schedule buys.** Literal B.3 at its *minimum* certified width (\(p=2\)) scored \(E_{60}=0.9890968993\) using 176–380 queries; satisfying the theorem does not itself imply lower measured error. At the selected target \(p=160\), full B.3 gave \(0.3402073779\), a reduction of \(0.4436505065\) from the in-budget run. It cost 2,072–2,760 columns, **9.26–57.5× the task budget, more than \(N\) on every case**. None of the eight full schedules fit even one task instance. No score or anchor eligibility is assigned to these diagnostics.

**The paper's strongest in-budget variant is not the corollary's algorithm.** Literal B.4 `carried_160` reached \(E_{60}=0.7074153171\), beating both reduced B.3 and r3. B.4 spends the root's columns on wider two-sided sketches and estimates SS from the surviving **forward** sketch. The two changes were not separately ablated. It is not eligible as a Corollary 4.4 implementation, and even as a program-only candidate it lost to Packet HSS. The frozen reduced B.3 lost to r3 on tight (1.10785 versus 1.02672), but beat it on moderate (0.45986 versus 0.49392).

**Public-only score interpretation.** Re-running both legacy commands gave \(U=1.8282208071\) (r1 weak) and \(W=0.7603209698\) (r3), agreeing with r3 §4 to the displayed precision. In the mapping of §3, the reduced candidate's \(E=0.7838578844\) gives \(50(U-E)/(U-W)=48.90/100\); the carried control's \(E=0.7074153171\) gives \(100-50E/W=53.48/100\); Packet's \(E=0.4250022651\) gives 72.05/100. These are exploratory **program** scores on 60 public cases (r1 0, r3 50), not v5 official totals. The installed v5 references are unchanged.

**Environment and provenance.** The public oracle manifests' literal SHA-256 hashes were checked, not just their seeds. The default host NumPy did not reproduce all matrices. Using Python 3.11.6, NumPy 2.2.6, SciPy 1.17.1 and one BLAS thread reproduced **60/60** digests; `sweep.py` aborts on a mismatch. All reported measurements used those host oracle bytes. The frozen solver was also exercised in the stock task image `frontieram-blackbox-cubature:amd64-v3` (`sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`, solver-side NumPy 2.1.3, SciPy 1.17.1); all 60 passed, maximum 1.677 s below the 5 s floor. [Case records](task_image_public.json). The preregistered bytes above §4 hash to `548360f6a43a46bba9831621fb91b1e0140546bef677e1764ddd47ac7ea664a9`.

**Reproducibility and timing.** The full sweep (two single-threaded workers, including legacy comparisons and seed checks) took 494.54 s. Across the 1,440 grid runs (8 targets × 3 protocols × 60), all outputs were valid under their respective oracle limits; the largest in-process case took 2.476 s. Frozen selection seeds 0, 1, 2 gave [0.7838578844, 0.7805903324, 0.7814033130] (mean 0.7819505099, population SD 0.0013889546). Every stock-image JSONL output reproduced **all factor bytes** (SHA-256), both directional counts, the squared errors and the clipped case metrics; aggregate \(E_{60}\) was the same binary64 `0x1.9155d21492f9bp-1`. The r3 rerun differed from its archived full-precision aggregate by \(4.21\times10^{-13}\); we do **not** call that bit equality.

The legacy multi-paper `r2/strong` measured \(E_{60}=0.4588220471\) under the r3 sweep's 15 s gate; its 9.002 s maximum is **not** a v5 runtime pass. With the 5 s threshold (all measured r3 cases below 3.025 s), four r2 cases exceed time, so charging \(e_i=3\) on those cases gives \(E_{60}=0.6378246652\). The Packet counterexample to criterion 5 does not depend on either r2 timing convention.

**What is and is not verified.** Verified from the supplied v1 PDF: source formulas, both recovery algorithms, weak-admissibility assumptions, width, query counts and origin of each grid value. Verified by independent dense nullspace/pseudoinverse and exact-HSS synthetic tests: extraction including RR precedence, transport, nonsymmetric projections, exact root and counts. We found no published global guarantee for the mixed or carried schedules, nor a published policy specifying our *fixed placement* of partial refreshes. The paper's own strong-geometry test operators, author code and its original Figure 5 error numbers were not reproduced; these are v5 measurements. No private instance or official score was measured, and the negative conclusion is for this preregistered implementation/grid, not an impossibility theorem about all future implementations.

**How to repeat.** In this directory on x86-64, use an isolated Python 3.11 environment with `numpy==2.2.6 scipy==1.17.1`. Run `python -m unittest -v test_recovery`, then `python sweep.py --workers 2`, then `python sweep.py --verify`. The standalone solver is [`strong/`](strong/README.md). [Complete sweep log](sweep_results_public.json) includes actual levels, widths, target/effective \(p\), both query counts, solver walls and digests for every case; the [frozen replay](replay_public.json) and [independent Packet log](packet_public.json) are separate. The optional `--packet-container NAME` / `--frozen-container NAME` runners use an existing task container with only the corresponding solver directory mounted read-only at `/solver`. `python render_tables.py` prints the following tables from the logs.

### Every run: splits, budgets, actual spend and timing

`full` has its own enlarged oracle ceiling; `>Q` counts violations of the *task* ceiling, not failures of that diagnostic. Wall is the sum and maximum of case wall times, in seconds; reference/challenger commands include JSONL startup and I/O, whereas grid rows use r3's in-process convention.

| Protocol / p | E60 | samples12 | public48 | tight | moderate | queries min–max | >Q | fail | wall sum / max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reduced_2` | 1.35739568 | 1.328002 | 1.364744 | 1.647751 | 1.067041 | 36–276 | 0 | 0 | 7.59 / 0.368 |
| `reduced_10` | 0.95556562 | 0.919517 | 0.964578 | 1.107851 | 0.803280 | 48–220 | 0 | 0 | 8.63 / 0.460 |
| `reduced_4k` | 0.86842885 | 0.789794 | 0.888088 | 1.107851 | 0.629006 | 48–240 | 0 | 0 | 8.67 / 0.456 |
| `reduced_5k` | 0.86687435 | 0.803840 | 0.882633 | 1.107851 | 0.625897 | 48–272 | 0 | 0 | 9.83 / 0.559 |
| `reduced_8k` | 0.82065235 | 0.739256 | 0.841001 | 1.107851 | 0.533453 | 48–192 | 0 | 0 | 8.04 / 0.345 |
| `reduced_40` | 0.84019922 | 0.803840 | 0.849289 | 1.107851 | 0.572547 | 48–272 | 0 | 0 | 8.51 / 0.633 |
| `reduced_80` | 0.78888649 | 0.721290 | 0.805786 | 1.107851 | 0.469922 | 48–224 | 0 | 0 | 7.44 / 0.332 |
| `reduced_160` | 0.78385788 | 0.715706 | 0.800896 | 1.107851 | 0.459864 | 48–280 | 0 | 0 | 10.24 / 0.598 |
| `full_2` | 0.98909690 | 1.008291 | 0.984298 | 0.990820 | 0.987374 | 176–380 | 60 | 0 | 10.82 / 0.767 |
| `full_10` | 0.68630631 | 0.702344 | 0.682297 | 0.677691 | 0.694921 | 272–492 | 60 | 0 | 14.21 / 0.817 |
| `full_4k` | 0.53730562 | 0.537334 | 0.537299 | 0.539963 | 0.534648 | 344–800 | 60 | 0 | 14.14 / 0.656 |
| `full_5k` | 0.50058863 | 0.499869 | 0.500769 | 0.502965 | 0.498213 | 392–912 | 60 | 0 | 18.67 / 1.069 |
| `full_8k` | 0.43904200 | 0.437008 | 0.439551 | 0.442688 | 0.435396 | 536–1248 | 60 | 0 | 20.26 / 1.231 |
| `full_40` | 0.45476298 | 0.454861 | 0.454738 | 0.451268 | 0.458257 | 632–912 | 60 | 0 | 17.84 / 1.087 |
| `full_80` | 0.38253756 | 0.378299 | 0.383597 | 0.383281 | 0.381794 | 1112–1480 | 60 | 0 | 25.90 / 1.541 |
| `full_160` | 0.34020738 | 0.337341 | 0.340924 | 0.340558 | 0.339857 | 2072–2760 | 60 | 0 | 37.97 / 2.476 |
| `carried_2` | 1.87452937 | 1.859191 | 1.878364 | 1.871409 | 1.877650 | 28–52 | 0 | 0 | 6.89 / 0.331 |
| `carried_10` | 1.10979290 | 1.083183 | 1.116445 | 1.088012 | 1.131573 | 44–68 | 0 | 0 | 8.00 / 0.571 |
| `carried_4k` | 0.85020779 | 0.815333 | 0.858927 | 0.948680 | 0.751736 | 48–112 | 0 | 0 | 10.62 / 0.479 |
| `carried_5k` | 0.81675488 | 0.790077 | 0.823424 | 0.948680 | 0.684830 | 48–128 | 0 | 0 | 11.57 / 0.758 |
| `carried_8k` | 0.75206838 | 0.717106 | 0.760809 | 0.948680 | 0.555457 | 48–176 | 0 | 0 | 9.27 / 0.498 |
| `carried_40` | 0.77828359 | 0.790077 | 0.775335 | 0.948680 | 0.607887 | 48–128 | 0 | 0 | 8.32 / 0.331 |
| `carried_80` | 0.71484418 | 0.697181 | 0.719260 | 0.948680 | 0.481008 | 48–208 | 0 | 0 | 8.51 / 0.534 |
| `carried_160` | 0.70741532 | 0.686287 | 0.712698 | 0.948680 | 0.466151 | 48–280 | 0 | 0 | 9.17 / 0.697 |
| `r1` | 1.82822081 | 1.897341 | 1.810941 | 1.834151 | 1.822291 | 24–48 | 0 | 0 | 24.14 / 0.681 |
| `r3` | 0.76032097 | 0.646173 | 0.788858 | 1.026725 | 0.493917 | 48–280 | 0 | 0 | 60.05 / 3.025 |
| `r2` | 0.45882205 | 0.413892 | 0.470055 | 0.601153 | 0.316491 | 48–280 | 0 | 0 | 159.30 / 9.002 |
| `packet` | 0.42500227 | 0.373507 | 0.437876 | 0.582723 | 0.267281 | 48–280 | 0 | 0 | 47.91 / 1.966 |

### Every family × regime cell

Each cell is **tight / moderate**, five cases per side. The family mean is their arithmetic mean; unrounded means are in the JSON records.

| Protocol / p | Schur | Matérn | BIE | convection–diffusion | fractional Laplacian | coupled |
|---|---:|---:|---:|---:|---:|---:|
| `reduced_2` | 1.5140 / 0.8758 | 1.8035 / 1.2346 | 1.2580 / 1.1098 | 1.7070 / 1.1688 | 1.9546 / 1.1321 | 1.6494 / 0.8812 |
| `reduced_10` | 1.0579 / 0.6755 | 1.1221 / 0.8990 | 0.9325 / 0.8386 | 1.1659 / 0.8721 | 1.2774 / 0.8282 | 1.0914 / 0.7063 |
| `reduced_4k` | 1.0579 / 0.5377 | 1.1221 / 0.6952 | 0.9325 / 0.6248 | 1.1659 / 0.6762 | 1.2774 / 0.6664 | 1.0914 / 0.5738 |
| `reduced_5k` | 1.0579 / 0.5640 | 1.1221 / 0.6890 | 0.9325 / 0.5839 | 1.1659 / 0.6921 | 1.2774 / 0.6543 | 1.0914 / 0.5720 |
| `reduced_8k` | 1.0579 / 0.4910 | 1.1221 / 0.5727 | 0.9325 / 0.4954 | 1.1659 / 0.5913 | 1.2774 / 0.5758 | 1.0914 / 0.4745 |
| `reduced_40` | 1.0579 / 0.5370 | 1.1221 / 0.6083 | 0.9325 / 0.5354 | 1.1659 / 0.6625 | 1.2774 / 0.5819 | 1.0914 / 0.5101 |
| `reduced_80` | 1.0579 / 0.4309 | 1.1221 / 0.5205 | 0.9325 / 0.4355 | 1.1659 / 0.5331 | 1.2774 / 0.4996 | 1.0914 / 0.3999 |
| `reduced_160` | 1.0579 / 0.4156 | 1.1221 / 0.5060 | 0.9325 / 0.4226 | 1.1659 / 0.5218 | 1.2774 / 0.4907 | 1.0914 / 0.4024 |
| `full_2` | 0.8593 / 0.8153 | 1.1953 / 1.1503 | 0.9801 / 1.0058 | 0.9688 / 1.0620 | 1.0805 / 1.0479 | 0.8608 / 0.8429 |
| `full_10` | 0.5943 / 0.5968 | 0.7657 / 0.7634 | 0.6711 / 0.6875 | 0.6957 / 0.7800 | 0.7261 / 0.7270 | 0.6133 / 0.6148 |
| `full_4k` | 0.4825 / 0.4358 | 0.5989 / 0.6055 | 0.5288 / 0.5241 | 0.5868 / 0.5912 | 0.5737 / 0.5641 | 0.4691 / 0.4871 |
| `full_5k` | 0.4549 / 0.4046 | 0.5598 / 0.5710 | 0.4803 / 0.4878 | 0.5472 / 0.5535 | 0.5313 / 0.5287 | 0.4443 / 0.4437 |
| `full_8k` | 0.3985 / 0.3503 | 0.4921 / 0.5051 | 0.4165 / 0.4175 | 0.4829 / 0.4832 | 0.4644 / 0.4652 | 0.4018 / 0.3911 |
| `full_40` | 0.4028 / 0.3843 | 0.5104 / 0.5187 | 0.4202 / 0.4355 | 0.4941 / 0.5282 | 0.4763 / 0.4764 | 0.4038 / 0.4065 |
| `full_80` | 0.3463 / 0.3134 | 0.4391 / 0.4439 | 0.3395 / 0.3503 | 0.4251 / 0.4498 | 0.4025 / 0.4073 | 0.3472 / 0.3260 |
| `full_160` | 0.3093 / 0.2683 | 0.3942 / 0.4134 | 0.2946 / 0.3005 | 0.3844 / 0.4010 | 0.3624 / 0.3607 | 0.2985 / 0.2950 |
| `carried_2` | 1.7186 / 1.7536 | 2.0264 / 2.0237 | 1.5348 / 1.4605 | 1.9458 / 1.9565 | 2.1490 / 2.1639 | 1.8538 / 1.9077 |
| `carried_10` | 1.0170 / 1.1118 | 1.1218 / 1.1305 | 0.9435 / 0.9584 | 1.1497 / 1.2830 | 1.2404 / 1.2163 | 1.0556 / 1.0894 |
| `carried_4k` | 0.9237 / 0.7070 | 0.9521 / 0.7800 | 0.8451 / 0.6824 | 1.0180 / 0.8210 | 1.0273 / 0.8158 | 0.9258 / 0.7042 |
| `carried_5k` | 0.9237 / 0.6346 | 0.9521 / 0.7274 | 0.8451 / 0.6324 | 1.0180 / 0.7688 | 1.0273 / 0.7279 | 0.9258 / 0.6178 |
| `carried_8k` | 0.9237 / 0.5063 | 0.9521 / 0.6034 | 0.8451 / 0.5216 | 1.0180 / 0.6096 | 1.0273 / 0.5880 | 0.9258 / 0.5039 |
| `carried_40` | 0.9237 / 0.5802 | 0.9521 / 0.6298 | 0.8451 / 0.5710 | 1.0180 / 0.7064 | 1.0273 / 0.6117 | 0.9258 / 0.5481 |
| `carried_80` | 0.9237 / 0.4366 | 0.9521 / 0.5382 | 0.8451 / 0.4467 | 1.0180 / 0.5404 | 1.0273 / 0.5034 | 0.9258 / 0.4208 |
| `carried_160` | 0.9237 / 0.4141 | 0.9521 / 0.5219 | 0.8451 / 0.4362 | 1.0180 / 0.5162 | 1.0273 / 0.4891 | 0.9258 / 0.4194 |
| `r1` | 1.4890 / 1.2267 | 2.2663 / 2.1662 | 2.2831 / 2.3353 | 1.5545 / 1.8585 | 2.0751 / 2.0142 | 1.3369 / 1.3328 |
| `r3` | 1.0699 / 0.4802 | 0.9634 / 0.5542 | 0.7836 / 0.4879 | 1.2503 / 0.5285 | 1.3225 / 0.5573 | 0.7707 / 0.3554 |
| `r2` | 0.4002 / 0.2425 | 0.4494 / 0.3811 | 0.7363 / 0.2951 | 0.9693 / 0.3759 | 0.4471 / 0.3157 | 0.6047 / 0.2888 |
| `packet` | 0.3743 / 0.2269 | 0.4259 / 0.3645 | 0.7498 / 0.2726 | 0.9879 / 0.3373 | 0.4201 / 0.2941 | 0.5384 / 0.1083 |
