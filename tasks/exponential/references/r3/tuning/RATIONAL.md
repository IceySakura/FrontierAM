# Rational Krylov public tuning

The self-contained member is `../rational/` (build with `./build.sh`, execute
`./run.sh` in the exponential evaluation image). Source only; the screening
helper builds in a disposable tmpfs. `../rational/SELECTION.md` is the
pre-registered protocol. The public-screen harness and any reports in this
directory are not part of the executable.

## Public observations (2026-12-16, same host)

### Decision: include `rational` as an additional panel member

The final no-argument build passed the strict margin and the r2 timing gate.
Standard public run `suite-exponential-v3-20261216T084342Z-a4e64b`,
`job-20261216T084342Z-8deaf4`; [per-case timings](evals/rational-r3.json).
The public seal ran each case **once**; r2 times are the evaluator's stored
same-host public measurements, not an interleaved rerun.

* **43/43 valid**, 343 checks, maximum scaled error `0.007781986801604459`
  (`syn_geometric_p7_k16`, request 3), peak cgroup memory 73,154,560 bytes.
  The standard helper finds 9 wins including one control, panel ratio
  `0.7738045660762`.
* **8/41 scored cases improve**, each by more than 10%. The geometric mean
  of `min(1,T_rational/T_r2-best)` is `0.7694265258961037` (23.06% lower
  per-case best times in this geometric-mean diagnostic). This is **not**
  a 23% improvement for the member run alone, nor a task score.
* Six major wins come from one stiff geometric operator. In p4/p7/p10 order,
  one-shot seconds: `0.2448 / 0.2954 / 0.3424` vs r2 `0.8502 / 1.1040 /
  1.9250`; reuse seconds: `1.4073 / 1.8993 / 2.5634` vs `9.9093 / 16.2208 /
  18.7026`. In particular p7 reuse uses 11.71% of the r2 winner's time.
  The other two are short p10 one-shots (HB bcsstk17: 0.03252 vs
  0.03751 s, signed: 0.07971 vs 0.10024 s). Those two are more
  noise-sensitive, and use the infinite-pole path.

Keep the current r2 members. The evidence for adding this member is the
large finite-pole gains and full public margin, not a claim of improvement
on all operators. The member reads only the stream and does not use any
labels or stored timing tables.

### Final configuration: full margin check

Use `../rational/run.sh` **without flags**. Direct pole `-12` on `A=tL`,
automatic CHOLMOD form, infinite pole for `eta<=128`. Require all three
symbolic limits: 64 times the number of entries in the shifted triangle,
32 million entries, and 24 billion for the sum of squared column counts.
If any limit is exceeded, use PCG with `d=64` and a true relative residual
target `max(2e-15,1e-4*rtol)`. Start checking at dimension 4 and compare
projections two dimensions apart, stopping at one difference below
`0.01*(atol+rtol*||y||inf)`. No optional direct refinement, extra projection
or post-selection of different solutions.

* **72/72 public cases, all 552 requests**, including all 8 controls, met
  the strict `<0.1` threshold. Worst scaled error `0.009399116783473894`
  (`syn_geometric_b_p4_k16`, request 13). Local `wait4` peak RSS
  257,224,704 bytes, summed session wall time 80.657 s. These are local
  checks in the public image, not the standard timing measurements.
* `syn_diffusion3d_p7_k16`: `0.103886 → 0.003766` peak error, `48.389 →
  13.989` s. For p10 reuse: `0.094992 → 0.002931`, `69.159 → 16.615` s.
  The change is a measured configuration change (symbolic limits, shift,
  stopping and stride together), not a claim that tightening the outer
  threshold alone corrects inner errors.
* The final fill policy uses Cholesky on every **nondiagonal** public input
  with `eta>128`; diagonal inputs use scalar spectral evaluation. The PCG
  guard is for larger predicted fill; its earlier stress results are not a
  guarantee for new inputs. No private testing was performed.

### Rejected initial timing

`suite-exponential-v3-20261216T082130Z-fc360c`,
`job-20261216T082130Z-bdd0e6`, [per-case observations](evals/rational-initial.json).
The shared dev lease was initially unavailable, so this was the predeclared
initial configuration timed before the short screen, with the original defaults.

* 43/43 valid, 343 request checks. Worst scaled error
  `0.00853525489292622` (`syn_geometric_p7_k16`, request 3). Peak memory
  75,038,720 bytes in the standard public timing.
* 8/43 faster than r2 including controls, panel ratio `0.787096366719776`.
  Excluding controls: **7/41**, panel ratio **`0.7880873953072489`**.
  Six scored wins exceed 10%. The seventh (signed p10 one-shot, ratio
  0.9680) is noise-sensitive and is not evidence for inclusion on its own.
* The six substantial wins are all on **one** public operator, not six
  independent structure families. In p4/p7/p10 order, one-shot timings in
  seconds: `0.3232 / 0.3431 / 0.3914` vs `0.8502 / 1.1040 / 1.9250`;
  reuse: `1.4075 / 2.0099 / 2.6282` vs `9.9093 / 16.2208 / 18.7026`.
  The stored r2 winner in all six is `lanczos-phi`.

### Parameter screen

One single-threaded shared dev lease, same image ID as the public timing.
Use all 8 controls and all 12 large one-shots at `eta>128` (20 cases, 35
requests). The four runs are interleaved per input, each a fresh process.
Wall sums here are for screening, not substitutes for the panel comparison.

1. Initial defaults: 20/20, max `0.00894757`, 14.680 s. Direct `d=10`, iterative
   `d=64`; the tightest maximum error of the four.
2. Direct 6, iterative 100, looser inner solves: 19/20, max `0.14562327`
   (`syn_diffusion3d_p7_k1`), 13.486 s. Reject despite the shorter time.
3. Direct 12 with refinement, iterative 160: 20/20, max `0.02844451`,
   14.861 s. In particular the p10 one-shot with `eta=30000` took 0.3956 s
   vs 0.2743 s for the first setting in this screen. Do not promote.
4. Simplicial, direct 8, iterative 64: 19/20, max `0.13318678`
   (`syn_diffusion2d_b_p10_k1`), 13.867 s. Reject.

These are comparisons of complete settings, not attribution to a single knob.
All four cleared the ordinary protocol on these inputs; the diagnostic script
returns a nonzero exit for the two **tenfold margin** violations.

The old stiff inner-solve problem is avoided on the `eta=100000` one-shots
by actual symbolic fill, not recognition of the input. Here the predicted
1,622,357 entries (3.62 times the stored triangle) and 114,188,145 work proxy
permit direct solves. The first setting gave p4/p7/p10 errors
`0.004729 / 0.001016 / 0.004766`. Conversely the 3D operator requires
16,990,134 predicted entries, fill 58.37 and a 20.47 billion work proxy:
the initial rule selects residual-checked PCG.

**Full verification rejects setting 1** despite its 43/43 timing. 71/72
met the margin. In `syn_diffusion3d_p7_k16` request 4 the maximum was
`0.1038858651700275`; the tight-tolerance counterpart also had a marginal
`0.0949918258864979`. The first pass took 190.256 s in summed session wall
time, including 48.389 s and 69.159 s on those two reuse cases.

### Extended fill screen

The [selection addendum](../rational/SELECTION.md) was recorded before this
second screen. With the same 64x, 32-million-entry limits but a 24-billion
work limit, the large-fill solves can also use direct Cholesky. All three
configurations passed the 12 large stiff one-shots. In screen order:

* `d=10`, stride 3, `.01`, automatic: sum 11.288 s, peak error 0.004729.
* `d=10`, stride 3, `.005`, simplicial: 11.765 s, peak error 0.004710.
* `d=12`, stride 2, `.01`, automatic: 11.013 s, peak error 0.004654.
  This setting went forward to the full check. The largest measured RSS
  in this screen for this setting was 257,224,704 bytes. The single
  p7 3D request cost 2.555 s vs 3.786 s for initial PCG; the measured
  scaled error was 0.000686 vs 0.008948.

## Reproduction from the repository root

Run one command at a time. The screening wrapper invokes `with_lease.py`
itself. Do not put the standard evaluator inside another lease.

```sh
r3=tasks/exponential/references/r3
# Fast audit of this particular completed run (no repeat timing):
sh "$r3/tuning/rational_public.sh" report rational-r3
initial='--shift 10 --stride 3 --stop .02 --fill 32 --entries 16e6 --flops 4e9'
# Exit 1 expected for the grid because settings 2 and 4 fail the margin.
sh "$r3/tuning/rational_public.sh" screen --trace \
  --config="$initial" \
  --config='--shift 6 --stride 2 --stop 0.04 --fill 16 --entries 8e6 --flops 1e9 --iterative-shift 100 --inner 1e-3 --floor 1e-14' \
  --config='--shift 12 --stride 2 --stop 0.08 --fill 64 --entries 32e6 --flops 12e9 --iterative-shift 160 --inner 1e-4 --refine' \
  --config='--shift 8 --stride 2 --stop 0.04 --simplicial --entries 32e6 --fill 64 --flops 12e9'
# Optional rejected 72-case check: add --config="$initial" to the all command.
sh "$r3/tuning/rational_public.sh" direct --trace \
  --config='--shift 10 --stride 3 --stop .01' \
  --config='--shift 10 --stride 3 --stop .005 --simplicial' \
  --config='--shift 12 --stride 2 --stop .01'
sh "$r3/tuning/rational_public.sh" all --trace

PYTHONPATH=. FRONTIERAM_RUNTIME="$PWD/.runtime-recal" PYTHONDONTWRITEBYTECODE=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
nice -n 19 .venv-harbor/bin/python -u scripts/analyze/exp-r3-eval.py \
  "$r3/rational" rational-reproduction "$r3/tuning/evals"
sh "$r3/tuning/rational_public.sh" report rational-reproduction
```

The public evaluator freezes `../rational/` as one independent human-method
member. It uses a non-priority shared grade lease and supplies per-case r2
times from the public tables. **Protocol correction:** `repeat_count=1` in
the standard 43-case public run, not the three fresh processes assumed in
the registration from the formal v3 statement. Use this public evaluator
as delivered; the times are single observations, not three-run medians.
The runner's inherited `mean_case_score` and
`ratio` fields are **not** r2 comparisons. Use `ratio_r2`, `faster_than_r2`,
`panel_gain_r2` and the separate request-level margin audit. The displayed
panel ratio is `exp(mean(log(min(1, T / T_r2-best))))`, so smaller is better.
No official task score is inferred from a stored table or a local screening
time. Fresh official scoring would require fresh reference measurements,
`100/(1+T/T_ref)` per valid scored case, zero for a failed case, the nested
equal-weight means and the control gate.

## Numerical interpretation

For a finite pole `-d`, prepare `I + tL/d` just once. With `Q` its inverse,
`u=t*b1` and `p=Q(b0+u/d)`, we have `p-b0=Q(u-A*b0)/d`. Thus setting
`h(Q)=d*Q^-1*phi1(-A)` gives the same constant-source ODE solution
`p + (h(Q)-I)(p-b0)`; the scalar correction is
`(z-exp(-d*(1-z)/z))/(1-z)`. Evaluating it about `p` avoids subtracting a
large `b0` at the strongly damped end. At the zero eigenvalue of `L`,
`h(1)-1=d-1`, so the result is exactly `b0+t*b1` in exact arithmetic.
No inverse of `L` is taken. This is the same restricted-denominator matrix
function, with one shifted RHS and one projected action per request.

The symbolic test uses actual elimination column counts rather than the
number of input edges as a proxy for fill. The iterative inner solver checks
the original shifted system in extended precision before accepting recursive
CG convergence. The outer projection test is an estimator, not a certified
uniform error bound: the tenfold margin must be measured on *every* request.
