# Galerkin AMG v4 strong reference

This is a budgeted implementation of reduction-based AMG (AMGr), member **F6**
of the v4 frontier: S. P. MacLachlan and Y. Saad,
[*A Greedy Strategy for Coarse-Grid Selection*](https://doi.org/10.1137/060654062),
SIAM Journal on Scientific Computing **29**(5), 1825–1853 (2007).

Run `./run.sh input.npz output.npz`. The offline submission needs only Python,
NumPy and SciPy.

## Algorithm

- **Greedy AMGr C/F splitting (Algorithm 3).** Begin with all points undecided.
  Finalize a point in F once its current diagonal dominance reaches the
  threshold. Repeatedly move the least dominant undecided point to C and
  update its undecided neighbors. A lazy heap avoids rescans; equal priorities
  are broken by index or descending graph degree, then index.
- **Approximate ideal interpolation.** Set \(P_C=I\) and approximate
  \(P_F=-A_{FF}^{-1}A_{FC}\) by truncated Jacobi. Intermediate rows keep
  at most twice the final row width. Final truncation is followed by rescaling
  to fit a diffusion candidate obtained by a few Jacobi sweeps on \(Ab=0\)
  starting from the constant. This is the sparse truncation and candidate
  rescaling used in [Zaman et al., *Generalizing reduction-based algebraic
  multigrid*](https://doi.org/10.1002/nla.2543), with truncated Jacobi in place
  of their SPAI construction. Small or cancelled row sums are not divided by.
- **Budgeted Galerkin recursion.** Every retained coarse matrix is the full,
  symmetrized \(P^\top A P\), with no matrix dropping. The more aggressive
  option composes two AMGr C/F transfers at the first level, truncates, and
  refits before forming that level's Galerkin matrix. If necessary, the
  setup reduces the dominance target or row width, or caps the last greedy
  split to fit a direct solve. It accounts for every nonzero and recursive
  application before emitting a cycle. The coarsest matrix has at most 24
  rows.
- **SSOR cycle tuning.** Setup applies its own short, fully reorthogonalized
  Lanczos probes to the given matrix and candidate cycles. All candidates
  are runs of the same AMGr method. They differ in setup parameters,
  permutation, smoother steps, and the budget split between smoothing
  and coarse recursion. The pre/post sweeps are transpose-paired. At the
  finest level an optional scaled stationary coarse polynomial is
  \(p(t)=1-(1-\eta t)^\gamma\); on deeper levels \(\eta=1\).

This is the AMGr construction lineage, not a claim that the original
two-grid theorem for its exact coarse solve applies to the tuned multilevel
cycle. SSOR is contractive in the energy norm for \(0<\omega<2\);
coarse injection gives each \(P\) full column rank. Every unscaled coarse
cycle therefore has spectrum in \((0,1]\) in its energy inner product.
The finest polynomial remains positive on this interval for the tested
\(0<\eta<2\), including when it overshoots one.

## Public tuning

The 12 public samples were used to screen setups. Wider comparisons and
the final protocol benchmark used the 48 public cases. Early sweeps compared
root-node smoothed aggregation (F3 lineage) with AMGr (F6 lineage).
For smoothed aggregation these varied coarsening ratios 4–11, interpolation
widths 2–4, strength and strength-distance parameters, and energy smoothing.
The best fixed F3 setup tested on all 48 scored \(E=0.2982\). The selected
solver runs AMGr only.

AMGr sweeps varied the dominance threshold (0.515–0.65), Jacobi degree
(3–12), row width (2–5), drop tolerance (0.02–0.15), candidate relaxation
(0–8), index/degree/RCM tie order, projected energy refinement, and one
or two coarsening passes. The later panel check also tried diagonal
equilibration for splitting. The wider fixed configurations sometimes
ran out of work or latency headroom in the lean regime. The final roster
uses the following globally frozen parameters:

- Base: dominance 0.523, nine Jacobi steps, width 3, relative drop 0.12,
  and four candidate sweeps (damping 0.65), with index ties.
- Equilibrated: apply the same C/F selection to \(D^{-s} A D^{-s}\),
  \(D=\operatorname{diag}(A)\), without rescaling the actual Galerkin
  matrices. Try \(s=0.25\) with seven Jacobi steps and the other base
  settings, and \(s=0.5\) with six steps, drop 0.15, and degree ties.
- Aggressive: fine/coarse dominance 0.530/0.540, seven Jacobi steps, width 4,
  drop 0.10, six candidate sweeps, degree ties, and two-stage composition
  on the first level. This profile is tried first in the lean work regime.
  Both regimes try the base and the two equilibrated profiles in that order.
- Cycle: RCM, coarse-first RCM, and fine-first RCM; fine-level SSOR
  damping 1.05–1.55, deeper damping 1.13; a grid of one to five fine sweeps
  and one to three coarse calls supplements the greedy schedules. Top-level coarse
  scale candidates are 1.0, 1.12, 1.20, 1.32 and 1.44. The program
  checks the integer work recursion for every allocation. A 2.60 s
  setup guard gives precedence to a complete legal hierarchy.

## Protocol and isolation

`entry.py` reads only the supplied CSR arrays and the three protocol
scalars (`n_coarse_max`, `gamma_max`, `time_limit_s`). It writes only the
protocol output. There are no repository imports in `strong/`, no
instance identifiers or family rules, no cached solutions, and no data
or network access. The manifest, generators, and evaluator are used on
the host only; the solver was replayed in the offline, read-only grader
sandbox with a single core.

## Measured results

The official Galerkin driver verified the frozen executable at a **5-second
wall cap**. On this host the final **48-case public error was
\(E=0.2066932754\)**, with 0 failures and 3.654 s maximum solver wall time.
The 12 sample cases scored \(E=0.1828780590\), with 0 failures and 3.510 s
maximum solver wall time. The combined 60-case error was \(0.2019302321\).
In a separate check on all 12 samples, the setup probe's applications agreed
with the official cycle and its integer work matched the verifier exactly.

48-case public breakdown, in raw log-condition error (lean / standard / mean):

- `aniso_swirl_2d`: 0.29657 / 0.09469 / 0.19563
- `cutcell_neumann_2d`: 0.16729 / 0.05987 / 0.11358
- `jump_coeff_3d`: 0.33456 / 0.19940 / 0.26698
- `spe10_channel_2d`: 0.29840 / 0.07934 / 0.18887
- `stretched_graded_2d`: 0.55320 / 0.16400 / 0.35860
- `suitesparse_graph`: 0.18330 / 0.04970 / 0.11650

The old NN12 `r3/strong` anchor reran at \(W_{\mathrm{old,public}}=0.6400870990\)
on the same 48 matrices. The new raw error is **67.7% lower**. The previously
reported \(W_{\mathrm{old,private}}=0.6490936438\) is a different split; no
private instances were read or measured for this rebuild. The unbalanced
compact AMGr executable scored 0.24016 on the same public protocol. In the
sample sweep, dropping cycle refinement gave 0.23637, the broad unbalanced
menu 0.22112, and the equilibrated menu 0.18463. Smaller and reordered
equilibrated menus did not improve on it (0.18840 and 0.18879).

What made the difference was replacing a piecewise-constant aggregate with
sparse, fitted approximate ideal interpolation. It transports smooth error
across weighted connections that a single aggregate indicator cannot
represent. Equilibrating only the dominance measurements, without modifying
any Galerkin operator, delivered the largest late gain: SPE10 improved from
0.34453 to 0.18887 after adding the equilibrated profiles. Keeping the
interpolation sparse made it possible to spend the remaining exact work
budget on the SSOR sweeps or coarse recursion that helped the actual matrix.

The raw metric is the nested equal-weight mean \(E\) of
\(\min(\log_{10}\max(\kappa(ZA),1),5)\), with a failure counted as 5.
The program score is 0 for \(E\ge U\), \(50(U-E)/(U-W)\) for \(W\le E<U\),
and \(100-50E/W\) for \(E<W\). Thus the frozen executable's **public
reference score is 50/100** at \(W=0.2066932754\). Using the rerun *old public*
anchor, the same raw error would be \(100-50(0.2066932754/0.6400870990)
=83.85/100\). A private \(W\) for this executable is not reported.

To reproduce the public protocol run from the repository root, use:

```bash
FRONTIERAM_AMG_VERSION=v4 OPENBLAS_NUM_THREADS=1 \
  python3 -m arena.operator_drivers.galerkin_amg \
  tasks/galerkin-amg/versions/v3/data/public/instances.json \
  tasks/galerkin-amg/references/r4/strong /tmp/amg-r4-public \
  --image frontieram-blackbox-cubature:amd64-v3 --cpuset 1 \
  --cgroup-parent system.slice --case-limit 5
```

For the samples, substitute `data/samples/instances.json` in that command.
`../public_sweep.py` also compares setup menus in-process with the driver's
same verifier. Run it with `--modes frozen compact no-refine --out /tmp/menus.json`.
Setup's elapsed-time guard may change the last tested parameters on a busy
host, so rerun the executable to measure an anchor.
