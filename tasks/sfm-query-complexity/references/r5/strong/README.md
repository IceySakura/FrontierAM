# SFM v5 strong reference: fully corrective Fujishige–Wolfe

`./run.sh` is a standalone Python 3 + NumPy JSON-lines executable. The
algorithm is from the v5 frontier's `CJK2` / `WOLFE` lineage:
[Chakrabarty, Jain & Kothari, *Provable Submodular Minimization using Wolfe's
Algorithm*, author revision](https://deeparnab.github.io/PUBS/CJK2.pdf),
Algorithm 1 and Theorem 5, with the full-history correction of
[Lacoste-Julien & Jaggi, *On the Global Linear Convergence of Frank-Wolfe
Optimization Variants*, NeurIPS 2015](https://arxiv.org/abs/1511.05932),
Algorithms 3–5. The previous `r5` EN26 experiment is preserved in
[`../en26`](../en26/README.md).

## What runs

1. Price an Edmonds greedy chain, then repeat greedy pricing and fully
   corrective minimum-norm solves over the collected bases. A positive
   diagonal metric rescales the observed coordinate magnitudes. Within a
   correction, a rank-revealing least-squares solve on **differences** of
   active vertices avoids squaring the condition number with a Gram matrix.
   Wolfe's minor cycles move to the affine minimizer or hit a simplex face;
   the full vertex history is available for re-entry.
2. Carry a small fraction of the preceding Wolfe direction into the weak-sign
   band selection. Run **the same** fully corrective solver on the exact
   contraction/restriction minor around that band. This is the base-polytope
   face construction in [Bach, 2013](https://arxiv.org/abs/1111.6453),
   Proposition 4.7. The band is a budgeted working set, not a claim that the
   fixed labels belong to a global optimum.
3. Keep the best evaluated prefix and test additional threshold blocks and
   neighboring sets. Before these additional evaluations, screen with the
   full-space affine lower envelope \(\max_j q_j(S)\le f(S)\),
   since each priced \(q_j\) is a true Edmonds base. The minor direction
   affects the proposal ordering but is never used as a global lower bound.

For a fixed positive diagonal \(D\), the sign threshold of an exact minimizer
of \(x^\top D x/2\) on \(B_f\) is still a minimizer of \(f\): it is the negative
level set of the exposing direction \(Dx\), so its inequality is tight and
attains the Edmonds lower bound. The implementation uses changing observed
diagonals, a budget-limited minor, and possibly a truncated prefix sweep; it
does **not** claim the unmodified CJK2 iteration bound for that schedule.

## Public tuning

Only the 12 samples and 48 public cases inherited from v4 were used. Early
controls included whole-space Euclidean and diagonal Wolfe, antithetic initial
atoms, Huber corrections, analytic-center/Kelley cutting planes, projected
subgradient, ordered-partition splits, and one-sided semidifferential descent.
The best whole-space analytic-center run was \(E=0.41793\); reserved
semidifferential recovery reached \(0.34103\); the older `r2` Wolfe-zoom
executable reached \(0.27377\) in the official driver. The new screened zoom
first reached \(0.23448\), then \(0.18894\) by reserving more queries for
rounding. Ranking the block thresholds by the affine model and tuning the
diagonal reached \(0.16631\); blending the previous Wolfe direction improved
the choice of the reduced working set. The last local sweep tested 13
neighbors of the frozen configuration; six tied it and none improved it.

On the frozen settings, replacing the narrow minor with a full-width solve
raised \(E\) to \(0.39738\). Removing both diagonal weights raised it to
\(0.25554\); reducing the rounding reserve to \(n\) raised it to \(0.17613\);
turning off the previous-direction blend raised it to \(0.15674\); and
keeping only the single-flip finisher raised it to \(0.13457\). These
are separate ablations on the tuning set, not additive effects.

Selected knobs, shared by every family and both budgets:

- Whole-space allowance about \(0.60(B-n)\), with a deterministic initial
  permutation seeded by `101 + 17*n` (the archived `r2` seed rule).
  Global fractions `0.51–0.78` and working bands `0.30–0.60` of \(n\)
  were swept; the selected band is `0.45`.
- Diagonal exponents `0–2` in the global solve and `0–0.8` on the minor,
  with max, RMS, and span scale estimates and floor factors `0.04–0.30`.
  The selected exponents are `0.631` and `0.45`, using maximum observed
  absolute marginal with a floor of `0.15` times the positive median.
- Prior-direction weights `0–0.5`, with the direction scales matched by
  median absolute magnitude. Selected weight `0.186`.
- Rounding reserves `0.55n–2n`, block trial fractions `0–0.35`,
  both evenly spaced and lower-model-ranked blocks, and pair shortlist
  fractions `0–0.18`. Selected reserve `1.45n`, lower-model-ranked blocks
  at `0.13`, one-flip sweeps, and same-side pair shortlists at `0.10`.

## Public results

The raw metric is \(E\), the equal-weight mean over family and budget cells
of \(e_i=\log(1+1000\,g_i)/\log(1001)\) with normalized gap
\(g_i=(f_i(\widehat S)-f_i^\star)/(-f_i^\star)\) clipped to \([0,1]\);
failures take \(e_i=1\). The frozen public error is **\(E=0.10640832\)**.
The same-machine reruns on the **same 60 cases** gave weak \(U=0.72577999\)
and old `r4` strong \(W=0.44959061\); the new error is **76.33% lower**.
The v5 mapping for this below-\(W\) result is \(100-50E/W\), or
**88.17 / 100** versus the old public reference's **50 / 100**. The replacement
defines 50 on a suite once rerun there. The previously recorded **private**
\(W=0.43231074\) is a separate measurement; no new private calibration
or v5 reference-path change was made.

Family means (tight / moderate):

- `cgjs_layered`: **0.10589** (0.11750 / 0.09428)
- `clustered_concave`: **0.00000** (0.00000 / 0.00000)
- `concave_over_modular`: **0.14242** (0.24079 / 0.04405)
- `genrmf_long`: **0.17674** (0.30926 / 0.04422)
- `genrmf_wide`: **0.19568** (0.39136 / 0.00000)
- `logdet_dpp`: **0.01772** (0.03543 / 0.00000)

Samples: \(E=0.04327\); public 48: \(E=0.12219\). Tight: \(E=0.18239\);
moderate: \(E=0.03043\). Zero measured error in 43 of 60 cases.
The offline driver reported **0 failures**, at most **1.47 s** wall per
case, and exactly matched the direct run's query counts, returned objective
values, and per-case errors. See [the recorded public benchmark](../public_benchmark.json).

## Measurement and legality

The solver uses only `n`, `budget`, published endpoint values, and replies
to its `eval_bits` batches. It does not use `id`, family, file access, hidden
parameters, private data, or ground truth. All fresh masks, including
rounding probes, debit the same ledger before sending. Exact duplicate
masks are served from the in-process cache; an incomplete chain can update
the witness but never supplies a partial base vector. The grader alone
uses the recorded public optimum when scoring.

The direct sweep is `python3 -B tune_anchor.py --workers 6 --out /tmp/sfm-r5-direct.json`
from `references/r5`;
`--grid` accepts a JSON object of named parameter overrides. It calls the
same solver as the wire executable. From the repository root, an independent
offline replay through the actual operator driver is:

```bash
for split in samples public; do
  FRONTIERAM_SFM_VERSION=v5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 -B arena/operator_drivers/sfm_query_complexity.py \
      "tasks/sfm-query-complexity/versions/v4/data/$split/instances.json" \
      tasks/sfm-query-complexity/references/r5/strong "/tmp/sfm-r5-final-$split" \
      --image frontieram-blackbox-cubature:amd64-v3 --cpuset 1 \
      --cgroup-parent system.slice --case-limit 5
done
```

For the same-host controls, use the same command with `r1/weak`, `r2/strong`,
and `r4/strong` and replace `final` in the output path by `weak`, `r2`, and
`r4`, respectively. `python3 -B compare_public.py --prefix /tmp/sfm-r5 --direct
/tmp/sfm-r5-direct.json --out public_benchmark.json` checks the replay and
aggregates the four runs.

`python3 -B -m unittest -v test_anchor test_en26` from `references/r5` checks
wire behavior, packing, duplicate accounting, tiny budgets, ignored metadata,
greedy-base feasibility, a small brute-force optimum, and the archived EN26
numerical fixtures. The 5 s cap is the v5 per-case floor;
the re-run old reference on these same cases did not trigger a larger cap.
