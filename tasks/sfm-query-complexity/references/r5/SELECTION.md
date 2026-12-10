# EN26-det candidate for SFM v4: public preregistration (2026-12-07)

Sections 0–3 are written before executing any candidate or comparator on the 60 cases. Sections 0–3 are not updated in light of outcomes; measurements and deviations belong in §4. This experiment does not recalibrate v4 or alter r4.

## 0. Question and reference paper

Can the deterministic `EXACT` algorithm of Ene and Nguyen, [arXiv:2610.25403v2](https://arxiv.org/abs/2610.25403v2), also be the measured program anchor? Exactness and the deterministic query bound are Proposition 25, §8 pp. 41–42, Theorem 14 p. 25, and §9 pp. 42–43. The statement labelled Theorem 1 on p. 2 and §10 are **randomized**. Exact real arithmetic is assumed. The frontier compares the integer exact endpoint of archival CJK14 with EN26; it does not claim that EN26 has a better early-incumbent guarantee.

`Q_n` in eq. (10) is an upper bound on **separation calls**, not a prescribed number of steps or a value-query budget; `n² log₂ n` is only a scale. At `n=160`, the latter is about 187,441, but `log10 δ ≈ −646.20`, `Q_n ≈ 1.0294e15` and `(n−1)Q_n ≈ 1.64e17` are the actual published bound and its possible greedy-query contribution, before calibration and arc extraction. These are upper bounds, not predictions of time to termination.

## 1. Data and controls

Only the two fixed lists `versions/v4/data/{samples,public}/instances.json`, 12 + 48; no private data, submissions, regenerated seeds or split-specific tuning. Families are the literature-derived DIMACS long/wide GENRMF cuts, Iyer–Jegelka–Bilmes concave-over-modular and clustered concave functions, Krause/Bach/Kulesza–Taskar log-determinants, and CGJS layered construction. Hidden permutations, class-preserving balanced modular shifts, two strata (6n, 12n), and certified optima are unchanged; see v4 `workspace/task/problem.md` and `references/r4/SELECTION.md` §1. The solver sees only n, the budget and black-box values; identity, optimum and family are evaluator-only. Compare the archived ALS20, frozen r4/CJK14 and r1/weak results on these same 60; rerun both frozen executables on this machine for the score mapping and baseline comparison.

## 2. Candidate grid (one configuration)

`EN26_det_published`: §§4–9 as written. §5.2 p. 17 fixes `λ=2⁻¹⁰`, `γ=2⁻²⁸`, `τ=λ√γ/16=2⁻²⁸`, `K=2¹⁰⁰`, `δ=(K(n+1))⁻²⁰`. Compare width in the log domain rather than rounding δ to binary64 zero. §7 Algorithms 1–3 fix their own constants. No published alternative values, accuracy target, tunable phase count, or alternative starting center were found for this deterministic version. No artificial grid, rounding, 1-opt, speculative queries, alternative step sizes, relaxed stopping certificates, or substitution of the §10 randomized solver. Use ascending original representative as a fixed tie convention among admissible choices (descendants first within ties); no tuned seed. Count both initialization endpoint queries. Cache exact subset keys, process queries in order, and slide all proper chain values at the **last** incumbent before differencing.

Scored reduction: run until §8 returns or the available fresh value evaluations run out, including the affordable prefix of an interrupted chain. Return the best set actually evaluated, the paper's `Xout` (§4.1 pp. 8–9). Log which happened. No theorem promises a gap for this interruption; binary64 is not exact real arithmetic. Compare statuses, witnesses, query counts and errors per case; record separation/row/arc statistics.

Separate, **non-selection** diagnostic: give the same solver unlimited value queries and no iteration cap on all 60, without changing constants or consulting the known optimum inside the algorithm. Resource limit for this measurement: 60 single-thread process-CPU seconds per case (checked at algorithm boundaries). Record query count, completed steps, actual termination vs resource censoring, independently graded incumbent, and the number attaining zero measured error. This gives it sufficient **query budget** for the full schedule; do not describe an interrupted run as a measured completed schedule. Report a completed-schedule aggregate only if the runs really terminate. The task's time limit does not apply to this diagnostic. Provide an unlimited-time mode for independent continuation/reproduction.

## 3. Hard constraints and decision

* One BLAS thread; self-contained stdlib + NumPy JSON-lines `eval_bits`/`result` artifact. Legal subsets, no over-budget queries, zero failures on all 60. Use r4's ≤15 s per case selection ceiling and check the stricter v4 `max(5s, 1.5 × t_ref)` per-case limit. Report observed wall times, failures and raw error; timeout is not a successful budget stop.
* Use the official smoothed-log gap with τ_score=0.001 and equal-weight family × regime aggregation (`E60`, smaller is better). Report by split, family, tier, and their intersections. Over-quarter failures forces program zero; otherwise with local rerun weak `U` and CJK14 `W`, public-60 comparison score `0` for `E≥U`, `50(U−E)/(U−W)` for `W≤E<U`, else `100−50E/W`. This is a public comparison, not a private or theory/total score.
* Choose the minimum-E feasible EN26 configuration (singleton grid), freeze its self-contained source as **candidate**, and require independent JSON-protocol replay to match all case errors exactly. Promotion additionally requires strictly beating weak overall and on ≥4/6 families **and** beating frozen CJK14 and the best archived ALS20 overall. A materially different rerun vs archival baseline must be reported, not silently replaced. If EN26 loses, retain r4 as measured comparator, do not claim a joint frontier/empirical anchor. No second sweep.

## 4. Measurements and decision

The complete text above (including the trailing newline) had SHA-256 `81fa1a630ae7cdda1afebdda69616b6107a61f63cde672af7545ec8c116da6a9` before appending results. No public instances changed: all 60 regenerated oracle fingerprints matched their public manifests. Python 3.11.6, NumPy 2.4.6, single-threaded BLAS. Files: `sweep_results_public.json` (in-process), `replay_public.json` (independent JSON-lines subprocess per instance), `controls_public.json` (fresh frozen executables), `unlimited_query_public.json` (unscored diagnostic). JSON files include all witnesses, counts, errors and wall times.

### 4.1 Scored budget: reject EN26 as W

| Implementation | E60 | 12 samples | 48 public | Tight 6n | Moderate 12n | Failures | Max wall s | Public-60 program /100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EN26_det_published, direct | 0.7919782462 | 0.805745 | 0.788537 | 0.874501 | 0.709456 | 0/60 | 1.090 | 0 |
| Frozen r4/CJK14, local wire | 0.4495906098 | 0.445660 | 0.450573 | 0.763546 | 0.135635 | 0/60 | 0.869 | 50 |
| Frozen r1/weak, local wire | 0.7257799879 | 0.681929 | 0.736743 | 0.826538 | 0.625022 | 0/60 | 2.035 | 0 |
| Best r4 ALS20, archived | 0.9221119480 | 0.913195 | 0.924341 | 0.928318 | 0.915906 | 0/60 | 0.838 | 0 |

Final **program** mapping on these 60 only: with `U=0.7257799878910848`, `W=0.44959060984099036`, zero if `E≥U`, otherwise `50(U−E)/(U−W)` down to `W`, else `100−50E/W`; see §3 for failure rule. EN26 minus CJK14 = **+0.342388** error; minus weak = **+0.066198**. Program 0 is due to the weak-anchor cutoff, not missing measurements. No theory/overall/private score was calculated.

| Family | EN26 6n | EN26 12n | EN26 mean | r4/CJK14 mean | r1/weak mean | ALS20 mean |
|---|---:|---:|---:|---:|---:|---:|
| GENRMF long | 0.940035 | 0.922156 | 0.931096 | 0.488402 | 0.896479 | 0.998975 |
| GENRMF wide | 0.810209 | 0.577466 | 0.693837 | 0.368024 | 0.748332 | 0.905529 |
| Concave-over-modular | 0.791492 | 0.696705 | 0.744098 | 0.437775 | 0.578252 | 0.634040 |
| Clustered concave | 0.952644 | 0.696813 | 0.824728 | 0.394635 | 0.792498 | 0.998052 |
| Logdet DPP | 0.953806 | 0.642896 | 0.798351 | 0.483031 | 0.781566 | 0.999800 |
| CGJS layered | 0.798820 | 0.720699 | 0.759759 | 0.525676 | 0.557554 | 0.996276 |

**Criterion 5: no.** EN26 beats weak in 1/6 families (GENRMF wide), CJK14 in 0/6. Per case EN26 beats CJK14 in 1/60, weak in 22/60, ALS20 in 50/60, without ties. EN26 beats the best ALS20 overall but is neither eligible relative to weak nor measured strongest. No change to existing v4 calibration; the frozen EN26 candidate originally at `r5/strong` is archived unchanged in [`r5/en26`](en26/README.md). This negative result does not refute the exact-real theorem or change the literature frontier.

All 60 executions used exactly their published task allowance; all returned on the boundary of an incomplete chain, none certified termination and none attained zero measured error. Tight: all 30 completed exactly 5 wide steps. Moderate: 28 completed 11, 2 completed 12. Each completed wide step used one Newton correction; no arc, SCC, or thin event in either tier. This describes the observed paths, not a worst-case lower bound.

### 4.2 Freeze verification

Independent fresh host subprocesses running `strong/run.sh` over stdin/stdout returned identical 60/60 subsets, charged queries, `f_hat`, per-instance errors and aggregate `E60` (`0x1.957e2c35261f1p-1` in binary64, max absolute error difference **0**). All processes fit the 5 s task floor as well as the pre-registered 15 s ceiling. Both frozen control reruns matched their archived **per-case** errors with max absolute difference 0. CJK14 and weak sums of case wall: 24.11 s and 49.66 s respectively; direct EN26 sum: 13.33 s, elapsed: 14.83 s. Subprocess verification was native, not a claim about a new Docker/private calibration.

The final protocol replay took 35.12 s elapsed, 33.87 summed case-seconds, max 1.545 s. The binary64 scored runs are reproducible; an additional direct replay after exposing the optional high-precision audit produced the same query counts, witnesses, errors, step counts and Newton counts on every case.

### 4.3 Full-schedule interpretation and numerical audit

The high-budget diagnostic turns **off** the EO cap. It does not insert a value-quality stopping test, perform unrelated postprocessing, or change any EN26 constant. Monitoring wall/CPU usage is separate from task-budget evaluation. A global minimizer is the exact-real theorem's prediction at normal termination; it is not an observational substitute for a missing terminal result.

[Full-schedule resource calculation](FULL_SCHEDULE.md): the original-range exact-real equations imply at least 6.13 million stored wide rows before the first thin event on any of these size tiers. All original singleton margins are strictly positive (minimum individually checked margin `0.0511478706365856`), ruling out an earlier zero-greedy exit. At n=160 the permanent dense normals alone already need 7.31 GiB vs the benchmark's 4 GiB; no claim that those are all *fresh value queries*. The full-size wide/thin, arc and contraction chain cannot simply be verified by turning up the EO budget in the task environment.

The text extractor lost overbars in §7; the source PDF distinguishes `x̄` and `τ̄`. See the corrected EXACT entry in `frontier/FRONTIER.md` and the step/page checklist in `strong/README.md`. The scored path uses the original binary64 source-equivalent computations, not exact reals. Separately, a standard-library Decimal audit backend was added to exercise the *actual* exponent range of δ without underflowing γδ²; it is not another grid point, did not supply any measured incumbent, and is not claimed to have completed a full-size instance. Fixtures test literal dense versus optimized gradient/Hessian, budget and slide order, two kinds of arc extraction, SCC reaggregation, a projection, a tiny-body thin certificate, and normal termination on constant functions.

**Measured unlimited-query checkpoint:** incumbent `E60 = 0.1524952153`, an absolute improvement of **0.6394830309** over the `6n/12n` result. **33/60** attained zero official error, but **0/60** terminated normally; all 60 were CPU-censored, with no numerical/protocol failures and no thin events. This row is off-budget, not eligible for a program score, and **not a completed-schedule E60**. The official scorer clips negative gaps to 0; “zero measured error” is not a new independent optimality proof.

| Family | Uncapped-query incumbent mean | Zero measured error / 10 |
|---|---:|---:|
| GENRMF long | 0.065540 | 7 |
| GENRMF wide | 0.255669 | 3 |
| Concave-over-modular | 0.103385 | 7 |
| Clustered concave | 0.108067 | 8 |
| Logdet DPP | 0.327995 | 1 |
| CGJS layered | 0.054316 | 7 |

Samples `0.039451`, public `0.180756`; by original case tier (both now uncapped), tight `0.162345`, moderate `0.142646`. The solver made **15,349,152** fresh queries in total: **147,456–297,344** per case (49–245× task allowance). It took **588–1,589** wide steps per case. The six-worker experiment took 746.03 s elapsed, 3,602.11 summed process-CPU seconds, 61.27–97.01 s wall per individual run. Because the checkpoint is CPU-based, these statistics are measurements of this run, not bitwise-reproducible query horizons. `python3 -B audit.py --full --save-summary` verifies the raw logs and writes `full_summary.json`.

**Not verified:** an `E60` measured at actual §8 termination on these 60 instances, a reached thin/arc/SCC branch on a full-size case, or exact-real correctness of either finite-precision backend. A large enough *query* budget was supplied, but time-censored incumbent measurements cannot establish those facts. The 60-case task-budget result and criterion-5 rejection do not depend on them. No private data were accessed or recalibrated.
