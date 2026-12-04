# blackbox-cubature v4-r2 Strong Reference (50-Point Anchor)

Per-dimension selection among 110 published human-literature cubature configurations evaluated on the 152 public `blackbox-cubature` v4 cases (`24` samples + `128` held-out feedback cases; see `SELECTION.md` and `data/selection.jsonl`).

## Final Selected Configuration (`CONFIG`)

| Dimension | Selected Method | Public Mean `e` (all / samples / feedback) | `v4` Ref Mean `e` | `max_s` (s) |
| --- | --- | --- | --- | --- |
| `d = 2` | `gauss-tensor` | `-5.2816` (`-6.3674` / `-5.0781`) | `-5.2816` (`gauss-tensor`) | `0.009` |
| `d = 3` | `bq-m52-p2` | `-4.7304` (`-4.1065` / `-4.8474`) | `-4.2023` (`gauss-tensor`) | `2.270` |
| `d = 5` | `bq-anova-m32-p2` | `-3.4225` (`-4.0341` / `-3.3079`) | `-3.2741` (`qreg-2`) | `6.518` |
| `d = 8` | `bq-port-mle-v2` | `-3.6668` (`-4.1470` / `-3.5768`) | `-3.4951` (`qreg-3`) | `8.538` |

Every selected method is deterministic given `(dimension, budget, seed)`, uses at most `2048` oracle evaluations in batches of at most `512` points, has `0` failures and `0` budget violations across all 152 public cases, and stays well below the 24 s single-core wall-time cap.

## Methods and Literature Sources

### `source/baselines.py` — Family 0 (Existing `v4` Baselines, 12 configs)
- `pcubature`: p-adaptive Clenshaw-Curtis cubature (S. G. Johnson, `cubature` library; Berntsen & Espelid).
- `hcubature`: h-adaptive Genz-Malik degree-7/5 cubature (Genz & Malik 1980, *J. Comput. Appl. Math.* 6(4), 295–302).
- `gauss-tensor`: Product Gauss-Legendre rule with `floor(budget^(1/d))` nodes per axis (Golub & Welsch 1969).
- `dnb2`, `lattice`, `lattice-baker`, `halton`: Owen-scrambled base-2 digital net (Owen 1995), randomly shifted rank-1 lattice (Sloan & Joe 1994), Baker's tent periodization (Hickernell 2002), and randomized Halton sequence (Halton 1960; Owen 2017) via QMCPy.
- `qreg-1..4`, `qreg-cv`: Quasi-regression / regression control variates with total-degree tensor Legendre polynomials on scrambled Sobol' points (Owen 1992, *Statist. Sinica* 2, 439–452; Glasserman 2004, *Monte Carlo Methods in Financial Engineering* §4.1).

### `source/qmc.py` — Family 1 (Higher-Order, Periodized & Median QMC, 10 configs)
- `ho-dnb2-a2`, `ho-dnb2-a3`: Higher-order digit-interlaced Owen-scrambled Sobol' digital nets with interlacing factor `alpha in {2, 3}` (Dick 2008, *SIAM J. Numer. Anal.* 46(3), 1519–1553).
- `lattice-sin1`, `lattice-sin2`, `lattice-poly3`: Smoothly periodized rank-1 lattice rules using Sidi's `sin^1` and `sin^2` transforms (Sidi 1993, *ISNM* 112, 359–373) and Korobov's cubic polynomial transform (Korobov 1963; Laurie 1996).
- `med-lattice-{baker,sin1,sin2}-r15`: Construction-free median-of-means random rank-1 lattice rules (Goda & L'Ecuyer 2022, *SIAM J. Sci. Comput.* 44(4), A2765–A2788).
- `med-rnet-r15`, `med-rnet-r7`: Median-of-means completely random base-2 digital nets over `F_2` (Pan & Owen 2023, *Math. Comp.*).

### `source/adaptive.py` — Family 2 (h-Adaptive & hp-Adaptive Cubature, 14 configs)
- `gk-h-k{3,5,7,9,11,15}-{dir,max}`: h-adaptive tensor-product Gauss-Kronrod `(G_k, K_{2k+1})` cubature with directional Kronrod error axis selection and parent-child safeguard (Kronrod 1965; Laurie 1997, *Math. Comp.* 66(219), 1133–1145; Shampine 2008, *J. Comput. Appl. Math.* 211(2), 131–140).
- `dcuhre-gm7`: Genz-Malik degree-7/5 h-adaptive cubature with multi-level embedded error safeguards and parent-child discrepancy check (Berntsen, Espelid & Genz 1991, *ACM TOMS* 17(4), 437–451).
- `stroud-h5`: h-adaptive Stroud `C_n: 5-2` degree-5/3 cubature (`2d^2 + 1` points per subregion; Stroud 1971, *Approximate Calculation of Multiple Integrals*).
- `hp-{gp,cc}-t{015,030}`: Anisotropic hp-adaptive nested Gauss-Patterson (Patterson 1968, *Math. Comp.* 22, 847–856) and Clenshaw-Curtis (Waldvogel 2006, *BIT* 46, 195–202) cubature (Gui & Babuška 1986; Gonnet 2010, *ACM TOMS* 37(3)).

### `source/sparse_grids.py` — Family 3 (Dimension-Adaptive & Spatially Adaptive Sparse Grids, 10 configs)
- `sg-{gp,cc,leja,trap}-{int,surp}-w{09,10}`: Dimension-adaptive generalized sparse grids (Smolyak 1963; Gerstner & Griebel 2003, *Computing* 71, 65–87) with Gauss-Patterson, Clenshaw-Curtis (Novak & Ritter 1999), symmetric R-Leja (Chkifa, Cohen & Schwab 2013; Narayan & Jakeman 2014, *Math. Comp.* 83), and nested trapezoidal rules, using scalar integral or L1 hierarchical surplus indicators (Klimke & Wohlmuth 2005, *ACM TOMS* 31(4), 561–579).
- `sasg-lin`, `sasg-modlin`: Spatially adaptive hierarchical piecewise-linear sparse grids with standard and boundary-modified hat bases (Bungartz & Griebel 2004, *Acta Numerica* 13, 147–269; Pflüger 2010).

### `source/regression.py` — Family 4 (Regularized & Sparse Quasi-Regression, 10 + 3 configs)
- `qreg-press-iso`, `qreg-ridge-{iso,hc,hccos,hcfour,hccos-wide,cos}-{dnb2,ho2}`: Sobolev-weighted Ridge quasi-regression control variates tuned via exact Leave-One-Out PRESS over isotropic, hyperbolic-cross/ANOVA Legendre, and orthonormal DCT/Fourier dictionaries (Hickernell, Lemieux & Owen 2005, *Statist. Sci.* 20(1); Portier & Segers 2019; South, Oates, Mira & Drovandi 2023, *Bayesian Analysis* 18(3), 865–888).
- `qreg-omp-{hc,hccos,iso}-{dnb2,ho2}`, `qreg-omp-cf-hc`: Sparse Orthogonal Matching Pursuit control variates with incremental modified LOO-CV stopping and 4-fold cross-fitting (Blatman & Sudret 2011, *J. Comput. Phys.* 230(6), 2345–2367; Doostan & Owhadi 2011, *J. Comput. Phys.* 230(8); Leluc, Portier & Segers 2021, *Stat. Comput.* 31, 50).

### `source/kernel_quadrature.py`, `source/rule_v2.py`, `source/rule_v3.py` — Family 5 & Rule v2/v3 (Bayesian Cubature & hp-Probe, 16 + 21 + 12 configs)
- `bq-fast-lattice-{baker,sin1}`: Fast `O(N log N)` FFT automatic Bayesian cubature on periodized rank-1 lattices (Jagadeeswaran & Hickernell 2019, *Stat. Comput.* 29, 1215–1229).
- `bq-{se,m72,m52,m32,m12}-p{0,1,2,3,4}`: Universal Kriging Bayesian cubature with ARD product Gaussian and Matérn kernels (exact closed-form kernel mean embeddings on `[0, 1]^d`) and Legendre polynomial trends, with Type-II REML hyperparameter optimization via analytical gradients (Larkin 1972; O'Hagan 1991, *JSPI* 29, 245–260; Harville 1974, *Biometrika* 61; Santner, Williams & Notz 2003; Rasmussen & Williams 2006; Briol et al. 2019, *Statist. Sci.* 34(1), 1–22).
- `bq-sob-{r1,r2,r3,auto}`: Unanchored weighted mixed Sobolev spline RKHS quadrature `prod_j (1 + gamma_j k_r(x_j, x'_j))` (Wahba 1990; Hickernell 1998, *Math. Comp.* 67).
- `bq-anova-{se,m52,m32,m12}-p{0,1,2,3}`: Centered ANOVA (order-1 + order-2 + order-3 + full product) composite kernel Bayesian cubature assembled in `O(d N^2)` via Newton's identities (Durrande, Ginsbourger & Roustant 2013, *SIAM/ASA J. UQ* 1(1), 40–66; Ginsbourger et al. 2016, *MCQMC 2014*).
- `bq-twoscale-p2`: Two-scale additive ARD composite kernel `SE(long) + w_s * Matern-3/2(short)` (Rasmussen & Williams 2006 §4.2.4).
- `bq-select-{mle,loo}`, `bq-port-{mle,loo}`, `bq-port-{mle,loo}-v2`, `bq-stack-loo`: Multi-kernel Bayesian cubature model selection by REML or exact Dubrule (1983) / Rippa (1999) Leave-One-Out CV MSE, plus simplex LOO-CV stacking (Breiman 1996, *Mach. Learn.* 24; Yao et al. 2018, *Bayesian Analysis* 13(3)).
- `hp-probe-{dcuhre,bq}-t*`, `hp-gp31-{dcuhre,bq}-t*`: Two-phase nested Gauss-Patterson smoothness probe switching between anisotropic p-refinement and `dcuhre-gm7` or scattered-data Universal Kriging Bayesian cubature (Gui & Babuška 1986; Gonnet 2010; Briol et al. 2019).

### `source/hybrid.py` — Family 6 (Two-Stage Control Variate + Neyman Stratification, 2 configs)
- `cv-strat-{omp,anova}`: Two-stage control variate + `MISER`-style recursive variance-minimizing stratification with Neyman allocation (Neyman 1934; Press & Farrar 1990, *Comput. Phys.* 4(2); Owen & Zhou 2000; Glasserman 2004 §4.3). Both configurations were disqualified during selection due to non-power-of-2 QMC sub-stratum failures.

## How to Run

- **JSON Lines protocol** (standard evaluation entrypoint):
  ```sh
  ./source/run.sh
  ```
  Reads `{"type":"init", "dimension":d, "budget":2048, "seed":s, ...}` on stdin, emits `{"type":"query", "points":[...]}` in batches of at most `512` points (total `<= budget`), and outputs `{"type":"result", "estimate":value}`. Override `CONFIG` via the `R4_CONFIG` JSON environment variable if needed.
- **Public sweep evaluation** (via the slot-broker harness):
  ```sh
  var/raw/cubature-v4-r2/kit/eval.sh tasks/blackbox-cubature/references/v4-r2/source gauss-tensor bq-m52-p2 bq-anova-m32-p2 bq-port-mle-v2
  ```
