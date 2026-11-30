# Polarization demosaicing (2x2 DoFP mosaic, 0/45/90/135)

`solution.py` exposes `reconstruct(raw)`.  It takes a `(1024, 1024)` uint8
mosaic and returns a `(4, 1024, 1024)` float32 stack in channel order
0, 45, 90, 135 degrees.  Pure NumPy, no build step, about 0.4 s per scene.

## Model

Each pixel of the mosaic measures a single polarization direction.  Writing
`D` for the total intensity and `A`, `B` for the two Stokes differences
(halved), the four target images are

    I_c(p) = D(p) + a_c A(p) + b_c B(p) + s_c C(p)

where `(a, b)` are the +/-1 modulation patterns of the 0/90 and 45/135
sample pairs and `s` is the +/-1 pattern of a fourth component
`C = (I0 + I90 - I45 - I135)/4` that real (noisy) measurements do not
cancel.  The mosaic is the same expression evaluated at the one channel
sampled at each pixel, so

    raw(p) = D(p) + a_p A(p) + b_p B(p) + s_p C(p).

`A`, `B`, `C` are smooth, low-energy fields while `D` carries the image
structure.  A lightly smoothed intensity estimate is removed first (the
mean of the four edge neighbours), the three modulated residuals
`a_p (raw - D_hat)`, `b_p (raw - D_hat)`, `s_p (raw - D_hat)` are formed,
and each field is recovered with a learned 11x11 FIR filter.  The four
channels are then resynthesised,

    I_c(p) = raw(p) + (a_c - a_p) A + (b_c - b_p) B + (s_c - s_p) C,

which leaves the measured channel of every pixel exactly equal to the
observation.  Predictions are clipped to `[0, 255]` (the reference range).

## Training

The three filters are fitted offline by ridge regression on the public
development scenes.  Two regularisers matter for generalisation:

* each scene is weighted by the inverse RMS of its `(A, B, C)` signal, so
  scenes with weak polarization are not swamped by strong ones;
* a first-difference penalty on the filter coefficients keeps the kernels
  smooth.

## Files

* `solution.py` - implementation (NumPy only).
