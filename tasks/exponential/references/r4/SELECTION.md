# Preregistration: one-pass vector-coefficient Chebyshev action

2026-12-16, before implementing, compiling or timing the candidate. Inputs
used for study design: the v3 statement, the public manifest and filenames,
the human r2/r3 sources and public evaluation interfaces. No private data,
scored model runs, generator formulas or case-specific solver rules.

## Published basis and engineering changes

* C. W. Clenshaw, “A note on the summation of Chebyshev series”, *Math.
  Tables Aids Comput.* **9** (1955), 118–120. Matrix-polynomial
  evaluation follows by linearity: **add the two weighted vectors at every
  step**, instead of evaluating two series. For `M=I-2L/U`, `a=tU/2`,
  `F(x)=exp(a(x-1))`, `Q(x)=(1-F(x))/(a(1-x))`, send
  `c_k=f_k b0 + t q_k b1` into one backwards recurrence
  `w_k=2 M w_{k+1}-w_{k+2}+c_k`; finish with `M w_1-w_2+c_0`.
  This does not form the potentially cancelling residual `b1-L b0`.
  Compare standard and Reinsch's endpoint form (J. Oliver, “An error
  analysis of the modified Clenshaw method for evaluating Chebyshev and
  Fourier series”, 1977). For the latter carry `w_k-w_{k+1}` and use
  `2(M-I)` instead of `2M` in the difference recurrence.
* H. Tal-Ezer and R. Kosloff, *J. Chem. Phys.* **81** (1984), 3967–3971
  (Chebyshev propagation); NIST DLMF §§10.35.2, 10.29 and 3.6 (real
  modified Bessel expansion, three-term recurrence, Miller backwards
  evaluation). Use `f_0=e^-a I_0(a)`, `f_k=2e^-a I_k(a)` for `k>0`,
  scaled by `F(1)=1`. Divide by `1-x` in the Chebyshev basis by backwards
  differences in long double. Bound truncation by the sum of both
  coefficient tails times the corresponding input 2-norm, as in the human
  r2 Chebyshev member. Check the mixed tolerance against the output; this
  is a truncation estimate, not a floating-point certificate.
* Gershgorin and optionally the Collatz–Wielandt bound for `abs(L)`:
  `U=max_i (abs(L)*v)_i/v_i` for any strictly positive scaling `v`.
  The original binary64 entries define the operator. For long intervals
  allow conservative rounding guards, higher precision and/or the
  row-sum plus weighted differences form of the same SpMV. Zero time,
  zero matrices, diagonal and disconnected blocks of order at most two
  may use the spectral theorem (Higham, *Functions of Matrices*, 2008).
* Y. Saad, *SPARSKIT: a basic tool kit for sparse matrix computations*
  (1990), CSR/DIA; M. Kreutzer et al., SIAM J. Sci. Comput. **36** (2014),
  C401–C423, SELL-C-σ. Test direct CSR with fused vector updates against a
  vectorized diagonal layout for banded matrices. Discover offsets by
  counting **actual** column-minus-row indices, zero pad missing entries,
  retain residuals or use CSR if unsuitable. Allow symmetry compression,
  fixed-width rows and/or sliced ELL for irregular matrices. Reuse the
  operator, coefficient arrays and work buffers within a session. Layout
  must preserve all values; no assumed mesh spacing, weights or shapes.

## Search and acceptance rules

1. First screen controls and short one-shot/reuse cases on diffusion and
   graph operators including stiff inputs; include all three tolerances.
   Measure direct CSR, automatic DIA and tighter error control. Compare
   against freshly built r2 Chebyshev and/or other human implementations
   in the same pinned harness for matched local timings. These are
   diagnostics, not panel scores. Prioritize grid/graph cases over a large
   parameter sweep. At most 16 short configurations, up to 3 complete
   accuracy sweeps and 2 final public timing sweeps, subject to the CPU cap.
2. Numerical grid: tail safety factor `{12,16,32,64,128}`; scale for
   initial degree `0` or `max(||b0||inf,t||b1||inf)` divided by
   `{1,4,16,64,max(1,sqrt(tU))}`; tighten if the output warrants it.
   For long intervals test ordinary versus endpoint recurrence and
   compensated/extended precision when needed, switch at `tU` in
   `{0,128,1024,4096,16384,infinity}`. Tighten `U` with `{0,1,2,4,8}`
   steps of positive diagonal scaling if amortized; never use an
   unguarded Ritz/power estimate as an upper bound.
3. Layout grid: CSR, or automatic diagonals with a cap of `{7,9,16,32}`
   offsets and minimum average occupancy `{0.5,0.7,0.85}`; packing
   threshold `{0,8,16,32,64}` expected SpMVs per session. For irregular
   rows allow sliced widths `{4,8,16,32}` and sorting windows up to 256
   rows, or CSR with unrolled inner rows / independent partial sums.
   Compare only a subset justified by measured bottlenecks, starting
   with double precision, safety 32, guarded scale, automatic DIA and
   direct CSR otherwise. Never dispatch by instance ID or public records.
4. Continue if an eligible short comparison shows a >10% improvement on
   a diffusion or graph session. Require **72/72** public NPZs (including
   eight controls) with every request finite, exact framing and maximum
   `||y-y_ref||inf/(atol+rtol*||y_ref||inf) < 0.1` and under the limits.
   Require **43/43** manifest cases for public feedback; preserve raw
   logs. Prefer configurations reducing the geometric mean of
   `min(1, candidate_seconds/r3_best_seconds)` over the 41 scored feedback
   sessions. Require at least one >10% win on a scored grid/graph case;
   corroborate marginal wins by paired reruns. Choose the tighter option
   for equivalent performance (within 1%). No claim of a new anchor.
5. Comparison times are the same-host human r3 panel's *qualified*
   per-session minimum (the suites named by `r3/public-members.json` and
   retained human members from the public baseline, or fresh remeasurement).
   Missing evidence is **unmeasured**. If a full comparable measurement
   is available, `r=T/T_ref`, score `100/(1+r)` for a valid scored
   session, invalid 0, control failure zeros the result; average within
   mother then equally over mothers, families, scenarios and precisions.
   Reference 50/100. Keep public single-repeat diagnostics distinct from
   formal three-repeat medians. Never extrapolate a partial score.

## Scope and resources

Only public `.runtime-exp3-public/data` and public human comparisons. All
builds, probes and local measurements are serialized under one pinned
shared non-priority dev lease (`nice -n 19`, one thread, 3 GiB, no quiet
or timing reservation). Session limits 15/150 seconds. Target 20–30
single-core minutes **maximum**; stop early under pressure. Keep source,
reproducer and results here and binary scratch in `var/raw/exp3-r4/`.
Do not write the shared store or replace a reference. If the standard
suite would require out-of-scope writes, measure its 43-case manifest via
the same streamed API under the dev lease and state the distinction; do
not label that an official grader run.

## Addendum before packing irregular rows

The initial single-slot screen (`results/screen.json`, `intervals.json`)
shows a clear win over r2 Chebyshev on grid reuse, but stiff irregular
SpMV still dominates the runtime and loses to the r3 rational member.
Alongside the preregistered SELL-C-σ packing, compare degree-ordered
breadth-first traversal (E. Cuthill and J. McKee, “Reducing the bandwidth
of sparse symmetric matrices”, *ACM '69*, pp. 157–172) before the local
row sorts, only when packing is amortized. Use a simultaneous permutation
of rows, columns and each RHS, and undo it for the output. Test a
packed/storage ratio cap of 1.5 and 8- or 16-row chunks with σ=256.
For degree estimates allow the preregistered scales to be picked by
interval length or requested tolerance (use the absolute budget for
strong damping). Same overall search and acceptance limits. For the
timing confirmation, prefer a public-only standard grader if it can run
in a separate in-scope scratch store under its own single shared lease.
