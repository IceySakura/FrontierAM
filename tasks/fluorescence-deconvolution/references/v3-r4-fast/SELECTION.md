# Fluorescence v3: r4 CPU engineering protocol

Frozen 2026-12-16 **before** loading any v3 array, profiling or timing. This is a
public feasibility experiment, not a score or a calibration.

## Fixed reconstruction

Control: the unmodified `../r4/source/solution.py` and its own
`modl_usr_2s_m.npz`. Use exactly the same trained parameters, model metadata,
zero-boundary operators, null detector, noise/Tobit steps, five shifts, 8
front-end CG iterations, two MoDL-USRNet stages with 4 weighted CG iterations,
both joint TTA views `(0, 1)`, all channels/blocks, scaling and output handling.
No training, parameter/threshold tuning, early exit, reduced precision,
cross-process state or input-dependent choice of implementation.

## Allowed engineering alternatives

* Pack the unchanged float32 tensors contiguously in advance, load once, take
  views; replace full-volume im2col by cache-blocked im2col + SGEMM or direct
  blocked SIMD convolution with the same zero padding and bias. Reuse buffers,
  reorganize strides, vectorize/fuse elementwise passes without approximating
  activations. NumPy and/or single-threaded compiled C/C++ kernels.
* For double-precision FFTs: reuse plans, padding and workspaces, use contiguous
  transforms, real FFT symmetry, or equivalent double-precision mixed-radix
  transforms. No change to grid, convolution, crop or CG stopping criteria.
* Sources: r4 human reference and citations in `../r4/README.md`; Kern,
  **NEP 1** (2007) on binary NumPy array storage; Chellapilla, Puri & Simard,
  **High Performance Convolutional Neural Networks for Document Processing**
  (IWFHR 2006); Goto & van de Geijn, **Anatomy of High-Performance Matrix
  Multiplication** (TOMS 2008); Georganas et al., **Anatomy of High-Performance
  Deep Learning Convolutions on SIMD Architectures** (SC 2018); Cooley & Tukey
  (Math. Comp. 1965), Frigo & Johnson, **The Design and Implementation of
  FFTW3** (Proc. IEEE 2005). These describe techniques, not additional weights.

## Public selection and verification

1. Use only `var/raw/experiment-variants/fluorescence-deconvolution-v3/`
   `samples/cases` (32) and `feedback/cases` (96). Profile and compare kernel
   implementations on the first four samples in filename order, including
   in-process diagnostics if useful. Prefer the lowest median cold wall time
   among numerically equivalent builds; within 5% prefer identical predictions,
   then fewer dependencies. Do not choose using feedback.
2. Freeze one build before the paired full pass. Run control and candidate
   serially, alternating which goes first per case. One fresh
   `python -I -B solution.py INPUT OUTPUT` process per implementation per
   case, one pinned leased development CPU, 2 GiB, single-threaded libraries.
   Measure monotonic wall time from before process creation through normal
   exit (includes imports, loading parameters, I/O, teardown); no preloaded
   interpreter, no forced filesystem cache flush. Build and external checks
   are outside the interval. Record overages even if output is valid.
3. Check float32 shape, finiteness and nonnegativity. Compute float64
   `e = mean((pred-clean)**2) / max(mean(clean**2), 1e-12)` and report the
   arithmetic means of `e` and `min(1,e)` separately by split and pooled.
   Require absolute changes <= 1e-7 for both means in each split and pooled,
   <= 5e-6 in each raw case, and prediction RMS difference <= 1e-5 times
   `max(RMS(control), 1e-6)` per case. Count exact matches. Tolerances are
   solely for floating-point reorderings.
4. Report mean, median, nearest-rank p95, maximum and counts over 1.00 and
   1.25 s. Recommend the candidate only if valid and equivalent throughout,
   **every** measured full-pass time <= 1.00 s, and pooled mean and p95
   improve on r4. Otherwise report the limitation and keep r4 unchanged.
   No deletion of slow cases or selection of favorable repetitions.
