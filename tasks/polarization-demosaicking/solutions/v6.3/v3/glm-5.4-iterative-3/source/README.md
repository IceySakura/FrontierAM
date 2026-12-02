# Polarization-mosaic demosaicking

Reconstructs the four intensity images (0°, 45°, 90°, 135°) from a single-channel
polarization mosaic.

## Interface

```python
def reconstruct(raw): ...   # (1024, 1024) uint8 -> (4, 1024, 1024) float32
```

Channels are ordered 0°, 45°, 90°, 135°. Only NumPy is required; there is no build step
(`build.sh` is not needed). A scene takes about 0.2–0.3 s end to end (including interpreter
start-up and imports) and peaks at ~200 MB.

## Model

Let `x_k` be the four planes and decompose

    S = (x_0 + x_45 + x_90 + x_135) / 4        D_k = x_k - S        ( sum_k D_k = 0 )

The mosaic measures one plane per pixel, so with `p(i,j)` the 2×2 parity

    raw(i,j) = S(i,j) + D_{p(i,j)}(i,j)

Two consequences drive the method:

1. **`S` is recoverable at full resolution.** Each of the four parity sub-grids is a
   *different phase sample of the same smooth field `S`*, perturbed only by that parity's
   small deviation. Upsampling the four sub-grids separately and averaging therefore cancels
   the `D` terms *and* the phase-dependent interpolation error — the average of four
   differently-phased interpolations has roughly half the error of any single one.
2. **`D_k` is observed on its own sub-grid.** It is a low-amplitude field, so it is
   upsampled from its own samples.

The estimate is `x_k = S + D_k`, and the observed sample is written back at the plane's own
pixels. That is exact there, so one quarter of every plane has zero error.

### Refinement

The mean of the four reconstructed planes is a second estimate of `S`: the independently
interpolated deviations do not sum to zero, and their mean is exactly the shared error that
the constraint `sum_k D_k = 0` says must vanish. Feeding this back into `S` and rebuilding
removes that leakage, which also sharpens `D` (it is recomputed from the improved `S`).

### Scene adaptation

How much `D` should be smoothed, and how much the refinement should be trusted, depend on
whether the plane deviations are noise-like or carry real structure. This varies between
scenes, so both are driven by one mosaic-only statistic: the correlation between the
horizontally adjacent sub-grids. Low correlation means the planes genuinely disagree
(structured deviations), so `D` is kept sharper and the refinement is weighted down; high
correlation means the deviations are mostly noise, so `D` is smoothed and the refinement is
trusted fully. The mapping is continuous, so intermediate scenes get intermediate treatment.

A high floor keeps most of the smoothing even for the most structured scenes: smoothing the
deviations costs little there, whereas a sharp kernel loses a lot in the noisy regime, which
is the more common case. No reference data or per-scene tuning is used at run time.

## Files

* `solution.py` — defines `reconstruct(raw)`; depends only on NumPy.
