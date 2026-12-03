# 3D Fluorescence Deconvolution — empirical Wiener + learned local correction

## Method
1. **Blind noise estimation** (`estimate_noise`): a high-pass residual `o - gaussian_filter(o, 1)` is
   binned by local level; a low quantile of the squared residual (converted to a mean via the
   chi-square-1 quantile function) gives the noise floor per bin. A linear fit of floor vs level
   yields the Poisson gain `g` and the Gaussian read-noise sigma `s` of the forward model
   `observed = clip(Poisson(y/g)*g + N(0, s^2), 0)`.
2. **Empirical Wiener deconvolution** (`ew_deconv`): the power spectrum of the zero-padded observation
   is radially averaged (24 bins, smoothed), the white noise PSD `(s^2 + g*mean(obs))*N` is subtracted
   (spectral subtraction, factor alpha) and clipped at zero, giving a per-frequency signal spectrum
   `S_sig`. The filter `X = G*conj(H)*S_sig / (S_sig*|H|^2 + N)` is applied with the measured PSF
   OTF, cropped back to the input grid (zero-extension `same` model) and projected to nonnegative
   values. This alone gives ~0.30 mean nMSE on the public examples (vs ~0.69 for 20-iteration
   Richardson–Lucy, whose noise amplification hurts under this metric).
3. **Learned per-voxel correction** (`features15/17`, `infer`): two small MLPs (hidden width 96, GELU,
   15 and 17 inputs) map local features of the Wiener estimate — the estimate at several Gaussian
   smoothing scales, squared smoothed values, local contrast, 3x3x3 min/max, the observation itself,
   two extra Wiener estimates with different alpha, and global PSF-width / noise descriptors — to a
   corrected intensity. The MLP targets are the clean volumes normalised by the Wiener estimate's RMS,
   so the network learns an MSE-optimal (posterior-mean-like) shrinkage rather than a sharp MAP. The
   two MLP outputs are averaged. All inference is float32 numpy matmuls; the GELU is evaluated with
   `scipy.special.erf` in place.

The final estimate is clipped to finite nonnegative float32. A deadline guard skips the second MLP if
the process is within 0.35 s of `DECONV_DEADLINE_MONOTONIC`, and any exception in the learned stage
falls back to the Wiener estimate.

## Offline assets
* `mlp15.npz`, `mlp17.npz` — MLP weights (numpy `.npz`, no pickle), trained offline on ~150–260
  synthetic specimens per model. Specimens were generated with curved/branching filaments of varying
  width and brightness, oriented ellipsoidal puncta, curved sheets, textured bodies and smooth
  background; convolved with Gaussian / tilted-Gaussian / widefield-with-aberration / confocal PSFs
  (9^3, centered, unit sum); then Poisson + Gaussian noise and clipping at zero. Training used
  PyTorch on the development machine only; **PyTorch is not needed at inference time**.

## Dependencies
Python 3.11, numpy 1.26.4, scipy 1.12.0 (`scipy.fft`, `scipy.ndimage`, `scipy.special.erf`).
No network access, no other packages. `scipy.fft` (pocketfft) runs single-threaded; numpy's OpenBLAS
is limited to the single available CPU.

## Runtime
~0.49 s wall clock per 32^3 case on the shared development core (≈0.23 s interpreter + imports,
≈0.22 s compute), well under the 1.25 s limit. No `build.sh` is needed (weights ship as `.npz`).

## Usage
```sh
python3 -I -B solution.py /absolute/path/raw.npz /absolute/path/pred.npy
```
