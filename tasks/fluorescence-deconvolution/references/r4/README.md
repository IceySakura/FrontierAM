# fluorescence-deconvolution v2 Reference r4 (50-point anchor)

Physics-informed 3D fluorescence microscopy deconvolution in pure NumPy (float32 weights ≤ 5 MB, single CPU core, deterministic, zero PyTorch/SciPy dependency at runtime).

## 1. Techniques and Literature Sources

Every component of the r4 pipeline is grounded in published human literature:

1. **Exact Zero-Boundary 3D Linear Forward/Adjoint Operator**
   - Padded `40×40×40` 3D `rfftn`/`irfftn` implementing exact `same`-size linear convolution $A$ and exact adjoint $A^T$ with zero extension outside the clean grid, plus exact forward coverage $F_1 = A\mathbf{1}$ and adjoint sensitivity $S = A^T\mathbf{1}$ boundary maps (matching the forward physics of `problem.md` and standard boundary-corrected deconvolution: Bertero & Boccacci, *Introduction to Inverse Problems in Imaging*, 1998; Richardson 1972; Lucy 1974).

2. **Blind De-Censored Poisson-Gaussian Noise Estimation**
   - **Foi, Trimeche, Katkovnik & Egiazarian**, *"Practical Poissonian-Gaussian Noise Modeling and Fitting for Single-Image Raw-Data"*, *IEEE Trans. Image Processing* 17(10):1737–1754, 2008.
   - **Donoho & Johnstone**, *"Ideal Spatial Adaptation by Wavelet Shrinkage"*, *Biometrika* 81(3):425–455, 1994 (robust MAD variance estimation from the 3D Haar `HHH` detail subband).
   - Analytical de-censoring of clipped mean and variance moments for left-censored normal observations $Y = \max(\mathcal{N}(\mu, v), 0)$ combined with half-normal dark-block read-noise anchoring and iteratively reweighted least squares to estimate $(\hat{\alpha} = 1/\hat{G}, \hat{\sigma}_{\text{read}})$ in ~6 ms per volume.

3. **Tobit EM Imputation for Zero-Clipped Read Noise**
   - **Tobin**, *"Estimation of Relationships for Limited Dependent Variables"*, *Econometrica* 26(1):24–36, 1958.
   - **Dempster, Laird & Rubin**, *"Maximum Likelihood from Incomplete Data via the EM Algorithm"*, *JRSS-B* 39(1):1–38, 1977.
   - Replaces censored observations $y_i = 0$ by the conditional expectation $E[Y_i^* \mid Y_i^* \le 0] = \mu_i - \sqrt{v_i}\,\phi(\mu_i/\sqrt{v_i}) / \Phi(-\mu_i/\sqrt{v_i})$ (using the Laplace continued fraction for numerical stability), eliminating the systematic positive half-normal read-noise bias on dark background regions.

4. **Exact Zero-Boundary Multi-Shift Conjugate Gradient Feature Bank (Deep Wiener Adaptation)**
   - **Jegerlehner**, *"Krylov Space Solvers for Shifted Linear Systems"*, arXiv:hep-lat/9612014, 1996; **Frommer**, *"BiCGStab($\ell$) for Families of Shifted Linear Systems"*, *Computing* 70:87–109, 2003.
   - **Dong, Roth & Schiele**, *"Deep Wiener Deconvolution: Wiener Meets Deep Learning for Image Deblurring"*, *NeurIPS* 2020 (multi-regularization linear deconvolution feature bank fused by a deep restoration network, here adapted from periodic FFT Wiener filtering to exact zero-boundary Tikhonov systems $(A^T A + \lambda_m I) x_m = A^T y_{\text{tobit}}$ solved simultaneously for $\lambda_m \in \{0.005, 0.025, 0.12, 0.50, 2.0\}$ in a single 10-iteration Shifted CG sweep).

5. **Space-to-Depth FiLM 3D Residual U-Net Backbone (CARE / DRUNet)**
   - **Weigert et al.**, *"Content-aware image restoration: pushing the limits of fluorescence microscopy"*, *Nature Methods* 15:1090–1097, 2018 (CARE 3D U-Net for fluorescence microscopy).
   - **Çiçek et al.**, *"3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation"*, *MICCAI* 2016; **Zhang et al.**, *"Plug-and-Play Image Restoration with Deep Denoiser Prior"*, *IEEE TPAMI* 44(10):6360–6376, 2022 (DRUNet bias-friendly residual U-Net without BatchNorm).
   - **Shi et al.**, *"Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network"*, *CVPR* 2016 (3D Space-to-Depth / PixelShuffle down- and up-sampling for fast CPU BLAS GEMM execution).
   - **Perez et al.**, *"FiLM: Visual Reasoning with a General Conditioning Layer"*, *AAAI* 2018 (global modulation of residual blocks by a 16-dimensional PSF/noise physics descriptor).

6. **Deep Unfolded Model-Based Restoration (`MoDL-USRNet-3D` and `LPD-RLN-3D`)**
   - **Aggarwal, Mani & Jacob**, *"MoDL: Model-Based Deep Learning Architecture for Inverse Problems"*, *IEEE TMI* 38(2):394–405, 2019 (end-to-end differentiable CG data-consistency layers alternating with a weight-shared CNN prior).
   - **Zhang, Van Gool & Timofte**, *"Deep Unfolding Network for Image Super-Resolution"*, *CVPR* 2020 (USRNet: noise/PSF-conditioned Half-Quadratic Splitting penalty $\lambda_k$).
   - **Adler & Öktem**, *"Learned Primal-Dual Reconstruction"*, *IEEE TMI* 37(6):1322–1332, 2018 (unrolled dual measurement-space CNN + primal updater with memory channels).
   - **Li et al.**, *"Incorporating the image formation process into deep learning improves network performance"*, *Nature Methods* 19:1427–1437, 2022 (Richardson-Lucy Network, RLN: forward projection and stabilized multiplicative backprojection inside a 3D CNN).

7. **Classical Variational Baseline (Evaluated in Selection Sweep)**
   - **Chambolle & Pock**, *"A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging"*, *JMIV* 40:120–145, 2011.
   - **Lefkimmiatis, Bourquard & Unser**, *"Hessian-Based Norm Regularization for Image Restoration with Biomedical Applications"*, *IEEE TIP* 21(3):983–995, 2012.

8. **Joint `(Volume, PSF)` Geometric Self-Ensemble (TTA) & Optimization**
   - **Lim et al.**, *"Enhanced Deep Residual Networks for Single Image Super-Resolution"*, *CVPRW* 2017 (geometric self-ensemble averaging over exact 3D cube symmetries of both volume and PSF, sharing a single front-end evaluation).
   - **Polyak & Juditsky**, *"Acceleration of Stochastic Approximation by Averaging"*, *SIAM J. Control Optim.* 30(4):838–855, 1992 (EMA weight averaging); **Loshchilov & Hutter**, *ICLR* 2019 (AdamW + cosine annealing).
   - **Born & Wolf**, *Principles of Optics*, 1999; **Gibson & Lanni**, *JOSA A* 8(10):1601–1613, 1991 (scalar pupil diffraction quadrature with Zernike spherical aberration used solely to simulate synthetic widefield and confocal training PSFs).
   - **Kay**, *Fundamentals of Statistical Signal Processing: Detection Theory*, Prentice Hall, 1998 (Neyman-Pearson white-noise / matched-filter null detection test, if enabled in Rule v2).

## 2. Synthetic Training Data Simulation

All learned weights were trained **strictly on synthetic 32×32×32 volumes simulated from the public v2 problem specification** (`training/simulator.py`), with zero access to the 96 held-out feedback cases and with even the 12 public-dev examples held out of training:

- **Specimens (`training/simulator.py`)**: Random combinations of all five structures described in `problem.md`—curved/branching 3D filaments with smoothly varying radius and brightness, oriented/clustered 3D ellipsoidal puncta, curved membrane-like height-field sheets and partial shells with Euclidean thickness normalization, deformed textured cell bodies with smooth edges and optional internal cavities, and low-frequency smooth positive backgrounds—with control points extending beyond `[0, 31]` so structures frequently touch or cross boundaries.
- **PSFs (9×9×9, 4 equal families)**: axis-aligned anisotropic 3D Gaussians, 3D tilted Gaussians, aberrated widefield diffraction PSFs (24-point Gauss-Legendre Born-Wolf pupil integral with Zernike primary spherical aberration $Z_4^0 = 6\rho^4 - 6\rho^2 + 1$), and confocal diffraction PSFs (squared/pinhole-power aberrated Born-Wolf PSFs).
- **Forward & Noise Model**: Exact zero-boundary `same` linear convolution (`40×40×40` FFT), followed by continuous log-uniform photon budget $G \in [4.5, 500]$ (primary `[7.5, 260]`), continuous Gaussian read noise $\sigma_{\text{read}}$ (80% camera-electron model $\sigma_e / G$ with $\sigma_e \in [0.2, 5.5]$ e⁻, 20% decoupled floor), and clipping at zero.
- **Scale Equivariance**: Every input volume is normalized by its RMS $s = \sqrt{\operatorname{mean}(y^2)}$ before feature extraction and multiplied back by $s$ at output, guaranteeing exact scale equivariance.
- **Dataset Size**: 8,000 simulated training cases (`seed=100001` shard 0: 4,000; `seed=200002` shard 1: 4,000) with exact 16-fold Z-flip × $D_4(\text{XY})$ joint augmentation during training (128,000 distinct 3D views), plus a fixed 256-case synthetic validation set (`seed=20261203`, 4 PSF kinds × 4 photon budgets × 16 cases).

## 3. Reproducing Training

All scripts live in `training/`:

```sh
# 1. Generate synthetic validation and training shards (in PyTorch 2.2.2 CPU harness, 1 core):
python3 training/generate_dataset.py --out /work/data_shard0 --n 4000 --seed 100001
python3 training/generate_dataset.py --out /work/data_shard1 --n 4000 --seed 200002

# 2. Train candidate models (1 CPU core each, ~1.5-2.7 h per model):
python3 training/train.py --arch dwdn_care --cs 16,32,48,64 --blocks 1,1,2 --steps 4500 --batch-size 8 --lr 1.5e-3 --seed 101 --out-dir /work/runs/dwdn_care_m
python3 training/train.py --arch modl_usrnet --cs 12,24,40,56 --blocks 1,1,2 --stages 3 --cg-iters 4 --steps 2500 --batch-size 8 --lr 1.2e-3 --seed 202 --out-dir /work/runs/modl_usr_3s
python3 training/train.py --arch modl_usrnet --cs 16,32,48,64 --blocks 1,1,2 --stages 2 --cg-iters 4 --steps 2000 --batch-size 8 --lr 5e-4 --seed 303 --init-from /work/runs/dwdn_care_m/best_ema.pt --out-dir /work/runs/modl_usr_2s_m
python3 training/train.py --arch lpd_rln --cs 10,22,36,48 --blocks 1,1,2 --stages 2 --dual-c 10 --steps 3000 --batch-size 8 --lr 1.2e-3 --seed 404 --out-dir /work/runs/lpd_rln_2s_c
```

Each run verifies PyTorch ↔ pure-NumPy output parity (`max_abs_diff < 1e-5`) before training and exports best EMA weights to `best_ema.npz`.

## 4. Selected Configuration & Results

- **Selected model**: `MoDL-USR-2S-M` (`source/modl_usr_2s_m.npz`, 947,896 float32 parameters, 3,810,615 bytes = 3.81 MB ≤ 5 MB) — 2-stage deep unfolded Tobit-heteroscedastic weighted CG (`cg_iters = 4`) + weight-shared Space-to-Depth FiLM 3D Residual U-Net (`cs = (16, 32, 48, 64)`, `blocks = (1, 1, 2)`), initialized from `DWDN-CARE-M` and trained end-to-end strictly on simulated data.
- **Frozen runtime settings (`source/solution.py`)**: `WEIGHT_FILE = 'modl_usr_2s_m.npz'`, `TTA_SYMS = (0, 1)` (2-fold axial-flip equivariant self-ensemble sharing one front-end), `CG_ITERS = 8`, `NULL_DETECT = True` (Neyman-Pearson white-noise null detector, Kay 1998). Pure NumPy, deterministic, zero PyTorch/SciPy dependency.
- **Public evaluation (`eval.sh`, 108 cases, `data/selection.jsonl`)**:
  - **r4**: `E = 0.1295` (`E_samples = 0.1194`, `E_feedback = 0.1307`, `E_raw = 0.1295`, 0 cases capped at 1.0)
  - **r3 baseline**: `E = 0.2779` (`E_samples = 0.2640`, `E_feedback = 0.2797`)
  - Reduction: **2.15× lower capped nMSE** overall (**2.14×** on feedback, **2.21×** on samples).
- **Fresh-process wall-clock timing (`timing.sh`, 36 runs on 1 leased core, `data/timing.jsonl`)**:
  - `mean_wall_s = 0.696 s`, `max_wall_s = 0.779 s`, `over_1s = 0` (`36/36 ok`), vs r3's `mean 0.99 s / max 1.14 s` under current machine load (`<= 0.82 s` quiet).
- **Total training compute**: ~12 min dataset generation (8,000 simulated volumes across 2 parallel 1-core leases) + 4 model training runs (~8.5 CPU-core-hours total across 1-core leases; winning chain `DWDN-CARE-M` 109.8 min + `MoDL-USR-2S-M` 105.5 min = ~3.6 CPU-core-hours; see `training/TRAINING_SUMMARY.md`).
