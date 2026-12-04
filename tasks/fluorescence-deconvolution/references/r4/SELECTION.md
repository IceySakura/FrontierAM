# Selection Protocol — fluorescence-deconvolution v2 Reference r4

Written before the first invocation of `eval.sh` on 2026-12-03.

## 1. Selection Objective

Select the configuration achieving the lowest public capped mean normalized MSE:

$$E = \frac{1}{108}\sum_{i=1}^{108} \min\!\left(1,\; \frac{\operatorname{mean}((\hat{x}_i - x_i)^2)}{\max(\operatorname{mean}(x_i^2), 10^{-12})}\right)$$

evaluated across the 108 public cases (12 public-dev examples + 96 held-out feedback cases) via `var/raw/fluorescence-v2-r4/kit/eval.sh`, among all valid configurations that meet the resource constraints below.

## 2. Resource Constraints

- **Fresh-process wall time**: at most 1.0 s per case (0.8 × the 1.25 s grader hard limit) measured by `var/raw/fluorescence-v2-r4/kit/timing.sh` (`python3 -I -B solution.py INPUT.npz OUTPUT.npy`, 3 runs per public example on 1 leased core); target typical runs well below 0.8 s to provide margin under load.
- **CPU / memory**: 1 logical CPU core (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), memory at most 2 GiB, strictly deterministic.
- **Runtime dependencies**: Python 3 + NumPy 1.26.4 only (no PyTorch; SciPy is not even imported at inference to save ~170 ms cold-start latency).
- **Model weights**: float32 `.npz` files inside `source/`, at most 5 MB (5,000,000 bytes) in total.
- **Output validity**: nonnegative finite `float32` array matching input `(Z, Y, X)` shape, saved with `allow_pickle=False`.

## 3. Training-Data Policy

- All learned models are trained **strictly on synthetic 3D fluorescence microscopy volumes simulated solely from the public v2 problem specification** (`training/simulator.py`): 8,000 simulated training cases (seeds `100001` and `200002`, balanced across the 4 PSF families: Gaussian, tilted Gaussian, aberrated Born-Wolf widefield diffraction, and confocal; 32×32×32 specimens combining curved/branching filaments with varying width/brightness, oriented/clustered puncta, curved membrane sheets, textured cell bodies, and smooth background touching/crossing boundaries; exact zero-boundary 9×9×9 linear convolution; continuous Poisson + Gaussian read noise clipped at zero).
- Exact 16-fold joint `(volume, PSF)` 3D symmetry augmentation (Z-flip × $D_4(\text{XY})$) is applied during training.
- A separate synthetic validation set of 256 cases (seed `20261203`, 4 PSF kinds × 4 photon budgets × 16 cases) guides training checkpoint selection (best EMA checkpoint).
- The 12 public-dev examples are **not used for training** (used only for local diagnostic checks and public evaluation via `eval.sh`).
- The 96 held-out feedback cases are **never accessed as training data** and are used solely for evaluation and selection through `eval.sh`.

## 4. Candidate Space (Rule v1, 2026-12-03)

All candidates are based on published human literature (cited in `README.md`) and share an exact zero-boundary 3D linear convolution operator (`40×40×40` `rfftn`), a pure-NumPy de-censored Foi et al. (2008) blind Poisson-Gaussian noise estimator, and Tobit EM zero-censoring imputation (Tobin 1958; Dempster, Laird & Rubin 1977).

### Family 1: Classical Variational Deconvolution (No Learning)
- **Tobit-Censored Heteroscedastic Poisson-Gaussian Chambolle-Pock (PDHG)** with exact zero-boundary operators and TV + Frobenius-Hessian regularization (Chambolle & Pock 2011; Lefkimmiatis et al. 2012):
  - `CL_ITERS = 120`
  - `(CL_TV, CL_HESS) ∈ {(0.04, 0.0), (0.06, 0.0), (0.08, 0.0), (0.10, 0.0), (0.04, 0.04), (0.0, 0.06)}`

### Family 2: `DWDN-CARE-3D` (Exact Zero-Boundary Multi-Shift CG Wiener + FiLM 3D ResUNet)
- Exact zero-boundary Shifted CG (Jegerlehner 1996; Frommer 2003; DWDN: Dong, Roth & Schiele NeurIPS 2020) for `lambdas = (0.005, 0.025, 0.12, 0.50, 2.0)` + Space-to-Depth FiLM 3D Residual U-Net (`cs=(16,32,48,64)`, `blocks=(1,1,2)`, 939,399 params, 3.76 MB; CARE: Weigert et al. Nature Methods 2018; DRUNet: Zhang et al. TPAMI 2021; FiLM: Perez et al. AAAI 2018), trained 4,500 steps (`B=8`, AdamW + EMA).
- Grid:
  - `TTA_SYMS ∈ {(0,), (0, 1), (0, 1, 6), (0, 1, 6, 9)}` (1×, 2×, 3×, 4× exact joint `(volume, PSF)` geometric self-ensemble sharing one front-end; EDSR: Lim et al. CVPRW 2017)
  - `CG_ITERS ∈ {8, 10, 12}`

### Family 3: `MoDL-USRNet-3D` (Deep Unfolded Tobit-Heteroscedastic Weighted CG + Weight-Shared FiLM 3D ResUNet)
- Unrolled Half-Quadratic Splitting / Model-Based Deep Learning (Aggarwal et al. IEEE TMI 2019; USRNet: Zhang et al. CVPR 2020) alternating exact zero-boundary Tobit-heteroscedastic warm-started CG (`cg_iters=4`, noise/PSF-conditioned penalty $\lambda_k$) and a weight-shared FiLM 3D ResUNet prior.
- Architectures:
  - **`MoDL-USR-3S`**: 3 stages (`K=3`, `cs=(12,24,40,56)`, `blocks=(1,1,2)`, 681,913 params, 2.73 MB), trained from scratch for 2,500 steps (`B=8`, AdamW + EMA + deep supervision).
  - **`MoDL-USR-2S-M`**: 2 stages (`K=2`, `cs=(16,32,48,64)`, `blocks=(1,1,2)`, 947,896 params, 3.81 MB), warm-started from converged `DWDN-CARE-M` and trained end-to-end for 2,000 steps (`B=8`, AdamW + EMA + deep supervision).
- Grid:
  - `TTA_SYMS ∈ {(0,), (0, 1)}` (1× and 2× exact joint geometric self-ensemble)
  - `CG_ITERS ∈ {8, 10}`

### Family 4: `LPD-RLN-3D` (Learned Primal-Dual + Stabilized Richardson-Lucy Residual Network)
- Unrolled Learned Primal-Dual (Adler & Öktem IEEE TMI 2018) with measurement-space dual 3D CNN + stabilized Richardson-Lucy multiplicative update (RLN: Li et al. Nature Methods 2022) + weight-shared FiLM 3D ResUNet primal updater with primal/dual memory.
- Architecture:
  - **`LPD-RLN-2S-C`**: 2 stages (`K=2`, `dual_c=10`, `cs=(10,22,36,48)`, `blocks=(1,1,2)`, ~530k params, ~2.12 MB), trained from scratch for 3,000 steps (`B=8`, AdamW + EMA + deep supervision).
- Grid:
  - `TTA_SYMS ∈ {(0,), (0, 1), (0, 1, 6)}`
  - `CG_ITERS ∈ {8, 10}`

### Family 5: Multi-Architecture Ensemble (≤ 5.0 MB Total)
- Weighted average of **`MoDL-USR-3S`** (2.73 MB) + **`LPD-RLN-2S-C`** (~2.12 MB) = ~4.85 MB ≤ 5.0 MB, sharing one exact physics front-end (`TTA_SYMS = (0,)`, `CG_ITERS = 10`):
  - `ENSEMBLE_WEIGHTS ∈ {(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6)}`

## 5. Rule v2 (2026-12-04 11:15 UTC+8): Neyman-Pearson Null Detection & `CG_ITERS=8` TTA Grid

Following Rule v1 evaluation, `MoDL-USR-2S-M` (3.81 MB) achieved the best Rule v1 score (`E = 0.1388` with 2× TTA, `0.1397` with 1× TTA and `CG_ITERS=8`), ahead of `DWDN-CARE-M` (`0.1398` with 4× TTA), `MoDL-USR-3S + LPD-RLN-2S-C` ensemble (`0.1422`), `LPD-RLN-2S-C` (`0.1419`), `MoDL-USR-3S` (`0.1440`), and classical Tobit-PDHG (`0.2739`). Furthermore, both classical and neural methods exhibited one case with `nMSE > 10^5` (capped at 1.0), characteristic of an empty/blank field-of-view containing only zero-clipped read noise ($H_0: x \equiv 0$).

We append the following literature-grounded additions to the candidate space without removing any earlier candidates or results:

1. **Neyman-Pearson White-Noise / Matched-Filter Null Detector (`NULL_DETECT = True`)**:
   - Literature: **Kay**, *Fundamentals of Statistical Signal Processing: Detection Theory*, Prentice Hall, 1998; **Donoho & Johnstone**, *Biometrika* 1994.
   - Tests $H_0: x \equiv 0$ (all-zero or i.i.d. half-normal read noise $\max(\mathcal{N}(0,\sigma^2), 0)$) via three simultaneous criteria: `z_frac ∈ [0.45, 0.55]`, `2×2×2` block variance ratio $R_2 < 1.12$ (analytical null mean 1.0, std 0.022), and peak PSF matched-filter z-score $\max Z < 6.5$ ($p < 10^{-6}$ under $H_0$; zero false triggers across all 256 synthetic validation volumes and all 12 public-dev examples). Returns exact `0.0` when $H_0$ is accepted; adds ~0.2 ms overhead on non-null volumes.
2. **Additional `CG_ITERS = 8` TTA configurations** for the two top-performing Rule v1 models (`MoDL-USR-2S-M` and `DWDN-CARE-M`) to maximize accuracy per millisecond under the timing limit:
   - `MoDL-USR-2S-M` (`3.81 MB`): `NULL_DETECT = True`, `(CG_ITERS, TTA_SYMS) ∈ {(8, (0,)), (10, (0,)), (8, (0, 1)), (10, (0, 1))}`
   - `DWDN-CARE-M` (`3.77 MB`): `NULL_DETECT = True`, `(CG_ITERS, TTA_SYMS) ∈ {(8, (0, 1)), (8, (0, 1, 6)), (8, (0, 1, 6, 9)), (10, (0, 1, 6, 9))}`

## 6. Selection Results

All 35 `eval.sh` records (26 Rule v1 configurations + 8 Rule v2 configurations + 1 final verification run of frozen `source/`) are preserved unmodified in `data/selection.jsonl`. Summary of top configurations per family:

| Rule | Family / Configuration | Weights (MB) | `E` (108) | `E_samples` (12) | `E_feedback` (96) | `E_raw` | Max in-proc (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ref | r3 (Chambolle-Pock Poisson KL + TV) | 0.00 | 0.2779 | 0.2640 | 0.2797 | — | ~0.82 |
| v1 | Classical Tobit-PDHG (`CL_TV=0.08, CL_HESS=0`) | 0.00 | 0.2739 | 0.2445 | 0.2775 | 2.04e5 | 1.063 |
| v1 | `MoDL-USR-3S` (`tta=[0,1], cg=10`) | 2.75 | 0.1440 | 0.1243 | 0.1465 | — | 0.750 |
| v1 | `MoDL-USR-3S + LPD-RLN-2S-C` (`w=[0.4,0.6]`) | 4.91 | 0.1422 | 0.1225 | 0.1447 | — | 0.847 |
| v1 | `LPD-RLN-2S-C` (`tta=[0,1,6], cg=10`) | 2.16 | 0.1419 | 0.1221 | 0.1443 | — | 0.740 |
| v1 | `DWDN-CARE-M` (`tta=[0,1,6,9], cg=10`) | 3.77 | 0.1398 | 0.1216 | 0.1420 | 3973.6 | 0.502 |
| v1 | `MoDL-USR-2S-M` (`tta=[0,1], cg=10`) | 3.81 | 0.1388 | 0.1213 | 0.1410 | — | 0.785 |
| v2 | `DWDN-CARE-M` (`tta=[0,1,6,9], cg=8, null=True`) | 3.77 | 0.1305 | 0.1196 | 0.1318 | 0.1305 | 0.568 |
| v2 | `MoDL-USR-2S-M` (`tta=[0], cg=8, null=True`) | 3.81 | 0.1305 | 0.1199 | 0.1318 | 0.1305 | 0.339 |
| **v2** | **`MoDL-USR-2S-M` (`tta=[0,1], cg=8, null=True`) — SELECTED** | **3.81** | **0.1295** | **0.1194** | **0.1307** | **0.1295** | **0.605** |

### Selected Configuration & Verification
- **Winner**: `MoDL-USR-2S-M` (`modl_usr_2s_m.npz`, 3,810,615 bytes = 3.81 MB ≤ 5 MB) with `TTA_SYMS = (0, 1)`, `CG_ITERS = 8`, `NULL_DETECT = True`.
- **Frozen `source/` verification (`eval.sh`)**: `E = 0.129456`, `E_samples = 0.119409`, `E_feedback = 0.130712`, `E_raw = 0.129456` (zero cases capped at 1.0), `max_inprocess_s = 0.6045 s`.
- **Fresh-process timing (`timing.sh`, 36 runs, 1 core, `data/timing.jsonl`)**: `mean_wall_s = 0.6959 s`, `max_wall_s = 0.7793 s`, `over_1s = 0`, `36/36 ok`. Meets all resource constraints with substantial margin.
