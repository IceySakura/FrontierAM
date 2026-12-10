# HSS v6 strong reference candidate

The base method is **Levitt–Martinsson (`LM24`), Algorithm 2** of [*Linear-Complexity Black-Box Randomized Compression of Rank-Structured Matrices*](https://arxiv.org/abs/2205.02990), SIAM J. Sci. Comput. 46(3), 2024: block nullification from a single pair of two-sided sketches and bottom-up transport of their residuals. The implementation uses the SVD version tested in [Amsel et al., §5.1](https://arxiv.org/html/2505.16937v2), and retains the LM24 discrepancy fit as the initializer. This is the approximate-matrix implementation of the LM24 lineage, not a claim that the exact-recovery result covers the benchmark's nonzero tails.

The coefficient solve uses the fixed-basis system of [Halikias–Townsend, §§3.3–3.4](https://arxiv.org/html/2212.09841v2) (the `HT24-SYM` lineage and its nonsymmetric extension). It fits the free leaf diagonals and directed sibling couplings by minimizing \(\|B\Omega-Y\|_F^2 + \|B^\top\Psi-Z\|_F^2\) on the same oracle products, with no new queries. The symmetric branch retains only the forward term and constrains \(B=B^\top\). The forward, transpose and least-squares adjoint are nested tree sweeps; block-Jacobi preconditioning solves small local Sylvester equations in eigen-coordinates, with no assembled sparse or normal matrix. The representation gives the free coefficients disjoint supports in orthonormal coordinates.

The rank-oversampled HSS fit is recompressed to the required rank using the bottom-up single-level projections of [Amsel et al., Algorithm 1 and §3.1](https://arxiv.org/html/2505.16937v2). The exterior Gramians are assembled from sibling couplings and transferred ancestor Gramians. No dense matrix is formed even for this step: it operates on the recovered HSS approximation, not the unknown matrix. The projection refinement holds the other spaces fixed and replaces one side (nonsymmetric) or one node (symmetric) by the leading eigenspace of the exterior Gramian weighted by those other spaces. These are conditional solves of the same two-sided projection objective. This submission does not claim a relative-error theorem for the tuned schedule.

## Public tuning

The tuning harness is [`../public_sweep.py`](../public_sweep.py). It aborts on a manifest digest mismatch, uses the driver's factor parser and scorer, and never opens a third split. The grids were global, with no case-family-specific choices:

- `initial` and `joint` (60 cases): Gaussian probes vs. row-orthogonalized groups of 1, 2, 4, or the largest fitting dyadic number of leaves. Intermediate rank multipliers included 1, 1.25, 1.5, 1.75, 2, 2.5, 3 and 4, all capped by the available sketch width.
- `fit`, `cap` and `polish` (12 samples): 0, 6, 12, 24, 30 and 40 steps in the wide fixed-basis solve, with and without block-Jacobi; 0, 3, 6 and 12 steps after rank truncation; correction ridge strengths up to 0.10 before truncation and 0.30 after it; testing and reusing the symmetry scout; exact projected cores of depths 0–3.
- `color` and `symmetric` (12 samples): a signed repeated-color component of \(0,0.35,0.7,1.4,2.8\) in the random frame, and 0–4 symmetric projection sweeps. `confirm`, `finish` and `rank-near` (60 cases) retested the contenders, up to 8 nonsymmetric projection sweeps, and refined the rank choices for the two budget ranges. The independent-seed checks add \(100003j\) to the dimension-based seed; the seed itself was not selected using outcomes.

## Frozen schedule

- After the two-column symmetry scout, use \(w=Q-2\) more forward probes if symmetric, or \(w=\lfloor(Q-2)/2\rfloor\) additional probes in each direction otherwise. The scout column is included in the corresponding sample bank. Non-symmetric banks use independent frame draws.
- Construct a Haar row frame separately for each largest fitting dyadic group of consecutive leaves: its \(2k\) rows per leaf fit within \(w\) columns, and before the scout is appended the group satisfies \(\Omega_g\Omega_g^\top=wI\). The seed is `20261210 + 17*N + 13*k + budget`.
- Use an internal cap of \(r=\max(k,\min(\operatorname{round}(c k),\lfloor(w+1)/3\rfloor))\), with \(c=1.375\) for \(Q<16k\) and \(c=2.5\) otherwise. Any node with at most \(r\) coordinates keeps them all.
- Use at most 12 block-Jacobi CGLS iterations on the wide fit, with zero damping, then recompress with two symmetric coordinate sweeps or four nonsymmetric alternating sweeps per level, as appropriate. Do not query an exact core, color the probes, or refit after recompressing.

Increasing the rank past the selected wide-budget value gave differences below \(0.001\) in the overall metric at 3.5–4, and made it worse at 5. The neighboring tight-rank cap of \(1.625k\) was substantially worse. In the refinement sweep, going from four to eight alternating sweeps improved the fixed-rank control by less than \(0.0006\) in either seed, while a second symmetric sweep was already within \(0.0002\) of four on the samples. The largest fitting frames and 12-step preconditioned solve delivered essentially all their observed gains without a post-truncation refit.

## Measured result

The official sandboxed driver returned **\(E=0.40904528\)** on all 60 sample/public cases (12 samples \(0.36748555\), 48 public \(0.41943521\)). It reproduced the selected in-process row within \(10^{-15}\) on every case. All cases passed the 5 s limit (maximum 3.129 s) and spent their exact budget, 48–280 columns. With the same implementation at two additional seeds the aggregate was \(0.40356648\) and \(0.41102761\); the shipped seed was fixed separately.

The raw \(E\) is the family/regime-balanced mean of \(\min(\log_{10}\max(\|A-B\|_F^2/\mathrm{LB},1),3)\). The old `r5/strong` reference rerun on these same cases had \(W=0.78385788\), and `r1/weak` had \(U=1.82822081\). This is a **47.8% reduction in the raw log-excess metric**, or \(100-50E/W=73.91/100\) on the old, matched public program scale. The legacy **private** \(W=0.8074\) is a different split; no private data were used and no new private calibration or installed anchor is claimed.

| Family | r6 tight | r6 moderate | r6 mean | r5 mean |
|---|---:|---:|---:|---:|
| `adversarial_coupled` | 0.55094 | 0.10176 | 0.32635 | 0.74688 |
| `bie_kernel` | 0.72560 | 0.21892 | 0.47226 | 0.67753 |
| `convdiff_exp` | 0.90996 | 0.33147 | 0.62072 | 0.84389 |
| `frac_laplacian` | 0.42478 | 0.29841 | 0.36160 | 0.88406 |
| `matern_kernel` | 0.44235 | 0.36251 | 0.40243 | 0.81403 |
| `suitesparse_schur` | 0.34792 | 0.19392 | 0.27092 | 0.73675 |
| **Equal-weight mean** | **0.56692** | **0.25117** | **0.40905** | **0.78386** |

The old reference already carried one two-sided sketch bank, but reserved \(2k\) queries for an exact root and estimated the remaining coefficients by separate local fits. Here those columns widen the locally orthogonal sketches, and the symmetry check nearly doubles the useful width relative to a two-sided split on symmetric operators. At a fixed rank and recompression setting, the wide least-squares fit lowered \(E\) from \(0.45198\) to \(0.42482\); repeating the fit after truncation instead hurt on the sample control (\(0.39931\) to \(0.43213\)). Compact recompression uses only the fitted HSS factors, so it can improve the projection without further queries or forming a dense matrix.

## Oracle and reproducibility

`./run.sh` launches the standalone JSON-lines solver. The solver uses only `N`, `L`, `k`, `budget`, its dimension-seeded RNG and the returned products. It ignores `id`; it has no case-family tags, matrix generators, data paths, lower bounds, or input files. Symmetry is inferred only from a charged forward/adjoint pair on a random vector. The oracle wrapper counts every column, including the scout.

Tuning uses only the v5 manifests inherited by v6: 12 `samples` and 48 `public` cases. The benchmark driver's matrix reconstruction, SHA-256 verification, factor validation, error cap and aggregation are used. Synthetic algebra tests and the tuning harness live one directory up. Final measurements are taken with the benchmark driver and the stock offline image, using only the solver directory and the JSON-lines protocol in the sandbox.

Use Python 3.11 with NumPy 2.2.6 and SciPy 1.17.1 for the oracle process to reproduce the manifests' matrix digests. The stock solver image `frontieram-blackbox-cubature:amd64-v3` has NumPy 2.1.3 and SciPy 1.17.1. From `r6/`, run `python -B -m unittest -v test_recovery` for synthetic checks, or `python -B public_sweep.py --phase frozen --out /tmp/hss-r6-public.json` for the in-process quality replay.

For the sandboxed replay, from the repository root with the pinned Python and local Docker image:

```bash
FRONTIERAM_HSS_VERSION=v6 python -B arena/operator_drivers/hss_approximation.py \
  tasks/hss-approximation/versions/v5/data/public/instances.json \
  tasks/hss-approximation/references/r6/strong /tmp/hss-r6-public \
  --image frontieram-blackbox-cubature:amd64-v3 --cpuset 0 \
  --cgroup-parent system.slice --case-limit 5
```

Repeat with `data/samples/instances.json` and a separate output directory. The regular v6 developer utility assumes a provisioned `/run/hss-samples/oracle.sock`; that socket was absent on this host. The tuning harness accelerates same-oracle experiments in memory, and final replay uses the existing grader directly, including its stock container rather than a stand-in.
