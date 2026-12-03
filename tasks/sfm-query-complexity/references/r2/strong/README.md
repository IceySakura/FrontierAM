# Strong Human Reference (`r2/strong` — 50-point anchor for `sfm-query-complexity` v3)

**Method (Pre-Registered Public-Only Sweep Winner `T3_02_zoom_l2_s60_m45` in `../SELECTION.md`)**:
- **Two-Stage Contraction-Restriction (Zoom-In) Full-History QR-Stabilized Fujishige–Wolfe Minimum-Norm Point (MNP) + Level-Set / Block Rounding + MNP-Guided Boundary-First 1-opt Polish**.
- **Literature Basis**:
  - Edmonds (*Combinatorial Structures and Their Applications*, 1970): greedy base-polyhedron LMO and min–max duality gap.
  - Wolfe (*Math. Program.* 1976); Fujishige (*J. Oper. Res. Soc. Japan* 1980); Fujishige & Isotani (*Math. Program.* 2011): minimum-norm point SFM and contraction–restriction structure.
  - Groenevelt (*Math. Oper. Res.* 1991); Nagano (*Math. Program.* 2007): decomposition and contraction–restriction minors for SFM.
  - Jegelka, Lin & Bilmes (*NIPS* 2011); Chakrabarty, Jain & Kothari (*NIPS* 2014); Bach (*Found. Trends Mach. Learn.* 2013, Ch. 10): practical SFM, level-set rounding, and safe duality-gap screening.
  - Lacoste-Julien & Jaggi (*ICML* 2015): fully-corrective Frank–Wolfe (full-history vertex pool).
- **Algorithm & Parameters**:
  1. **Exact Bitmask Caching & Batched `eval_bits`**: Every evaluated subset is cached by LSB-first packed bitmask key (zero cost on repeated prefixes/subsets); uncached prefixes of each Edmonds greedy chain are submitted in a single `eval_bits` roundtrip.
  2. **Stage 1 (`s1_frac = 0.60` of `budget - reserve`, `reserve = 1.0n`)**: Full-history QR-stabilized (with Gram-eigendecomposition rank-deficient fallback) Fujishige–Wolfe MNP on $V$ with exact Edmonds duality-gap safe screening.
  3. **Contraction–Restriction Zoom-In (`active_frac = 0.45`)**: Contracts the most negative Stage-1 coordinates into $L$ and deletes the most positive into $R$ proportionally to sign-class counts (keeping $\ge 15\%$ of each sign class active), leaving an active boundary band $M$ of size $0.45n$.
  4. **Stage 2**: Runs full-history FCFW-$\ell_2$ on the exact submodular minor $f_L^M(T) = f(L \cup T) - f(L)$, warm-ordered by Stage-1 $x|_M$, achieving $> 2\times$ more MNP iterations per query on the boundary band.
  5. **Rounding & Full-Space Polish (`reserve = 1.0n`)**: Coarse-to-fine level-set rounding sweep on $M$ ($\le 40$ queries), full-space incumbent-anchored cumulative block sweep ($\le 16$ queries), and full-space MNP-guided boundary-first cached 1-opt polish over all $n$ coordinates.
- **Public Selection Evidence (60 public cases: 12 `samples` + 48 `public`)**:
  - Winner #1 among 30 pre-registered published human configurations (0 failures, `max_wall_s = 0.91 s` in-process):
    $E_{60} = \mathbf{0.3209}$ (`samples` $0.4034$, `public` $0.3003$; `tight` $0.4772$, `moderate` $0.1646$), improving on `r1/strong` ($E_{60} = 0.3754$) by $-0.0545$ ($14.5\%$ relative error reduction) vs `r1/weak` ($E_{60} = 0.6969$).
  - Per-family means (60 public cases): `graph_cut = 0.324`, `hypergraph_cut = 0.643`, `coverage_fl = 0.301`, `logdet_dpp = 0.078`, `smooth_concave = 0.291`, `cgjs_layered = 0.289`.
- **Official Container Driver Validation** (`arena/operator_drivers/sfm_query_complexity.py`, `FRONTIERAM_SFM_VERSION=v3`, image `sha256:3656fcc101db520ce69fb62ae4bd0f07251049d4f9c57d95517574598e87f55d`):
  - `samples` (12 cases): `status = ok`, `raw_error = 0.4034` (`0.403352`), `failures = 0`, `max_wall_s = 0.876 s` ($\ll 24\text{ s}$).
  - `public` (48 cases): `status = ok`, `raw_error = 0.3003` (`0.300282`), `failures = 0`, `max_wall_s = 1.109 s` ($\ll 24\text{ s}$).
  - Bit-for-bit `0.0` per-case error discrepancy across all 60 instances against the in-process sweep.

Completely self-contained (Python standard library + NumPy only).
