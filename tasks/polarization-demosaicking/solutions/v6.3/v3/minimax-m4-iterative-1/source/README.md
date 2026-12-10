# Polarization mosaic reconstruction

`solution.py` defines `reconstruct(raw)`; it returns the four intensity
images (0°, 45°, 90°, 135°) as a `(4, H, W)` `float32` array.  Pure NumPy,
single threaded, deterministic, no external state, no build step.

## Model

With `z = 2*raw` the mosaic obeys at every pixel

    z = S_A + s_A*Q      on the {90°,0°} lattice   (s_A = -1 at 90°, +1 at 0°)
    z = S_B + s_B*U      on the {45°,135°} lattice (s_B = +1 at 45°, -1 at 135°)

where `S_A = I0+I90`, `S_B = I45+I135`, `Q = I0-I90`, `U = I45-I135`.  Every
plane can therefore be written relative to the observed value `y` of that
pixel,

    I_j = y + (D_j - n)/2 ,     n = s_A*Q + s_B*U ,   D_j = +Q,+U,-Q,-U ,

so the observed plane is reproduced exactly and the whole problem reduces to
estimating the smooth fields `Q`, `U` and the pair-sum difference
`E = S_A - S_B` (the four captures do not have identical gain, so the two
pair sums differ by a smooth field).

## Algorithm

1. **Polarisation-free pair sum.**  `S` is estimated at every pixel from the
   *other* lattice with a 4th-order stencil (4-neighbour mean `0.3125` plus the
   8 next-ring samples `-0.03125`); the stencil cancels the modulation of the
   neighbouring lattice to first order and cancels the signal Laplacian.
   `Q` is then measured on the A lattice and `U` on the B lattice and both are
   smoothed with a separable binomial kernel (the lattice fields have half
   density, hence the factor 2).
2. **Pair-sum difference.**  The same stencil field equals `S_B` on A pixels
   and `S_A` on B pixels, so `E` is the difference of its low-pass over the
   two lattices.
3. **Registration.**  The four reference planes are not always co-registered
   (shifts of several pixels occur).  A per-plane offset is estimated from
   the mosaic itself: band-passed lattices are correlated on a coarse grid,
   refined by Lucas-Kanade with Catmull-Rom resampling, and the common frame
   is chosen to minimise the interpolation blur.  When the offset is
   negligible the reconstruction is done directly, otherwise every lattice is
   resampled onto the common frame, the reconstruction is done there and the
   four planes are resampled back; the observed samples are always kept.
4. **Detail/noise trade-off.**  The estimate is blended with two independent
   alternatives using a weight driven by the local high-frequency energy of
   the polarisation-free intensity estimate (a Wiener-like shrinkage): the
   plain per-lattice bilinear interpolation and the estimate that takes the
   pair sum from the smoothed stencil field instead of from the observed
   sample.  Both are better than the main estimate where the image detail is
   below the noise level.  The observed sample of every plane is written back
   exactly after blending.

## Notes

* The error of the reconstruction is dominated by the sensor noise of the
  three unobserved planes, which is not predictable from the mosaic; the
  remaining part is the estimation error of the smooth fields.
* Runtime is about 0.25-0.45 s per 1024x1024 scene including interpreter
  start-up and NumPy import, well inside the 1 s limit.
