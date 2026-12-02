# Strong Human Reference (`r1/strong` — 50-point anchor)

**Method (Pre-Registered Public-Only Sweep Winner in `../SELECTION.md`)**:
- **QR-Stabilized Cached Fujishige–Wolfe Minimum-Norm Point (MNP) + 1-opt Discrete Polish** (`init='rand'`, `polish_frac=1.0`).
- **Literature Basis**: Wolfe (*Math. Program.* 1976); Fujishige (*J. Oper. Res. Soc. Japan* 1980); Fujishige & Isotani (*Math. Program.* 2011); Jegelka, Lin & Bilmes (*NIPS* 2011); Chakrabarty, Jain & Kothari (*NIPS* 2014); Bach (*Found. Trends Mach. Learn.* 2013, Ch. 10).
- **Details**: Batches all uncached prefixes of each Edmonds greedy chain into a single `eval_bits` call, caches all evaluated subsets by packed bitmask key (zero duplicate queries), solves Wolfe affine minor cycles via QR (with SVD rank-deficient fallback), evaluates negative threshold sets $\{i : x_i < 0\}$, and reserves $1.0 n$ queries for cached multi-pass 1-opt coordinate polish.
- **Public Verification**: Unanimous #1 across both tight ($6n$) and moderate ($12n$) regimes on all 36 public cases (`samples` 12 + `public` 24), $W_{36} = 0.2770$ vs weak $U_{36} = 0.7057$, max wall time `< 0.5 s` per case ($\ll 24\text{ s}$).

Completely self-contained (stdlib + NumPy only).
