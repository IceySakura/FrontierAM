# Polarization mosaic demosaicking

## Method

The sensor reports one polarizer orientation per pixel on a 2x2 repeating
pattern (even row/even column = 90 deg, even/odd = 45 deg, odd/even = 135 deg,
odd/odd = 0 deg), so every channel is sampled on its own sub-lattice and the
remaining three channels have to be estimated at each pixel.

`reconstruct(raw)` uses a **per-phase linear regression on the mosaic
neighbourhood**.  The mosaic is periodic with period 2 in both directions, so
the estimator is split into the four phases (row parity, column parity).  For
each phase a separate weight matrix maps the 7x7 mosaic window centred on the
pixel to the four output channels, plus a bias.  The prediction is averaged
with a second, more local model that uses only the centre 5x5 window (its
weights are indexed into the same window), which regularises the fit.  The
channel that is actually observed at a phase is copied verbatim from the input,
and the result is clipped to [0, 255] (the reference images are `uint8`).

The weights are translation invariant by construction (they are pure
correlations with the mosaic), so the same parameters apply to every scene.

## Training (offline, not part of the run)

`weights.npz` holds `W3` (4x49x4), `b3` (4x4), `W2` (4x25x4), `b2` (4x4) and
`idx2` (the 25 indices of the centre 5x5 inside the flattened 7x7 window).

They were fitted by ordinary least squares on the five public development
scenes only.  To improve generalisation to unseen scenes the training set was
augmented with the eight physically valid relabellings of the four polarizer
orientations (rotations/reflections of the angle of polarization, i.e. the
D4 subgroup of channel permutations that keeps opposite orientations
opposite) and with horizontal/vertical flips and transposes; the mosaic is
regenerated from each transformed reference so the sensor layout is unchanged.
Samples were subsampled (1/4 of the pixels of every augmented copy).

Leave-one-scene-out cross-validation on the development scenes gave
1.66 mean RMSE for the 5x5 model and 1.73 for the 7x7 model, versus 1.88 for
per-channel bilinear interpolation, which is why the two are averaged.

## Runtime

Only NumPy is used (no SciPy import).  A scene takes about 0.32 s for
`reconstruct` and about 0.42 s in total including interpreter start-up, NumPy
import and reading the input, against a 1.000 s limit.  No build step is
required; `build.sh` is not needed.

## Files

* `solution.py` - `reconstruct(raw) -> (4, H, W) float32`
* `weights.npz` - regression coefficients
