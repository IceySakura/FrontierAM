# Polarization demosaicking (DoFP) — submission

## Interface

```python
def reconstruct(raw):        # raw: (1024, 1024) uint8 mosaic
    -> (4, 1024, 1024) float32   # channels 0, 45, 90, 135 degrees
```

No build step is needed (`build.sh` is intentionally absent): the solution is a
single pure-NumPy module with the trained parameters embedded in it, so nothing
has to be compiled or downloaded off-line.

## Mosaic geometry

With rows/columns numbered from 0 the polarizer angles sit on four period-2
sub-lattices:

| position            | angle |
|---------------------|-------|
| (even row, even col)| 90°   |
| (even row, odd col) | 45°   |
| (odd row, even col) | 135°  |
| (odd row, odd col)  | 0°    |

Each of the four planes is therefore sampled on a rectangular lattice of
spacing 2, the four lattices interleaving to cover every pixel exactly once.

## Method

**Exact algebraic reformulation.** Let `p0..p3` be the four angle planes and
define the Hadamard combination

```
A =  p0 + p1 + p2 + p3        (twice the "intensity" term)
v = -p0 + p1 + p2 - p3        (polarisation differences)
w = -p0 - p1 + p2 + p3
z =  p0 - p1 + p2 - p3        (deviation from the exact Malus relation)
```

Then the mosaic satisfies the *identity* (verified to machine precision)

```
M(r,c) = ( A + v*(-1)^r + w*(-1)^c + z*(-1)^(r+c) ) / 4
```

and the planes are recovered exactly from `(A, v, w, z)` by the inverse Hadamard
combination.  Reconstructing the planes is therefore a **linear estimation
problem**: recover four component images from one interleaved measurement.

**Polyphase filter bank.** The minimum-MSE *linear* estimator for this problem
is not an ordinary convolution: because the measurement pattern is period-2, the
optimal filter is "period-2 varying".  Implemented in the polyphase domain this
is simply

```
O[k, class] = sum_l  ( P_l * g[k, class, l] )      (half-resolution convolutions)
```

where `P_l` are the four half-resolution polyphase images of the mosaic and
`g` is a bank of small kernels, one per (target plane, target sub-lattice
class, input polyphase phase).  I trained that bank off-line by regularised
least squares on the public development scenes (a quarter of a million sampled
pixels per scene; polarisation-strength re-scaling, intensity re-scaling and
added noise were all tried as augmentations and systematically *hurt*
out-of-sample accuracy, so the final bank is trained on the plain scenes).

**Activity gating.** The reconstruction error is strongly concentrated in
textured and strongly polarised areas (the classical ambiguity between the
high-frequency content of the intensity term `A` and the low-frequency content
of the polarisation terms `v, w`).  The bank is therefore *gated*: a local
high-frequency-energy statistic measured from the mosaic alone splits the pixels
into sixteen activity bands, and a separately trained filter is used for each.
On the development scenes this removes about 4 % of the error.

**Data consistency.** Every mosaic sample *is* the target value of its own
plane at that pixel, so those pixels are copied through unchanged instead of
being filtered; only the three quarters of each plane that were never measured
are estimated.  Predictions are clipped to the valid [0, 255] range.

## Complexity / timing

For the 1024×1024 input the run-time work is

* 4 slice-view "gathers" producing a (262144 × 325) patch matrix,
* 16 masked BLAS matrix products of (n_k × 325) by (325 × 12), one per activity
  band (each pixel is touched exactly once, so the total work equals a single
  (262144 × 325) by (325 × 12) product),
* slice shuffles to scatter the 12 half-resolution estimates back into the
  four full-resolution planes.

Measured end-to-end (process start → result written), including interpreter
startup and the NumPy import: **≈ 0.69 s** on the shared development core (which
runs 10–30 % slow), i.e. roughly 0.5–0.6 s on an isolated core — a comfortable
margin under the 1.000 s per-scene limit.  Peak resident memory, measured with
`getrusage`, is **0.45 GiB** against the 8 GiB cap.  The reconstruction is fully
deterministic (no randomness at all), keeps no state between calls and reads
nothing but its own module, so every scene is handled identically in a fresh
process.

## Validation

Public development scenes:

| scene | mean RMSE over the four angles |
|-------|-------------------------------|
| 43    | 1.510                         |
| 55    | 1.336                         |
| 72    | 1.179                         |
| 91    | 1.495                         |
| 99    | 1.340                         |
| **mean** | **1.372**                 |

The same configuration evaluated leave-one-scene-out (train on four development
scenes, test on the fifth) gives 1.380, i.e. the filter bank transfers to unseen
scenes essentially without loss; the in-scene optimum (filter re-trained on the
scene itself) reaches 1.26, which bounds what any per-scene adaptation could
add.

For reference, plain per-plane bilinear interpolation of the same mosaics gives
a mean RMSE of 1.877, so the learned gated polyphase bank removes roughly 25 % of
the error.  The residual is close to the intrinsic noise floor of the reference
planes (per-pixel noise σ ≈ 1.2–1.3 counts, which alone contributes
σ·√(3/4) ≈ 1.1 RMSE on the unmeasured three quarters of every plane).
