# Polarization demosaicking under a known scene model

A division-of-focal-plane polarization camera puts a micro-polarizer in front of every pixel. The 2 x 2 pattern
`[[90, 45], [135, 0]]` repeats over the sensor: pixel `(i, j)` measures the intensity behind a linear polarizer at the
angle in row `i mod 2`, column `j mod 2` of that pattern. Your program receives such a mosaic and must estimate, at
every pixel, the four intensity images behind polarizers at 0, 45, 90 and 135 degrees.

## The scenes

Every scene is drawn from a known probability model. `/workspace/generator.py` is its exact definition
(`make_scene(seed)`); in words:

- The image is a 256 x 256 periodic grid (a torus) covered by K materials, K uniform on {3, ..., 10}. Each material k
  has a smooth random field `Z_k` (a stationary Gaussian field whose correlation length and smoothness are drawn once
  per scene) plus a random offset `b_k`, and every point of the plane belongs to the material with the largest
  `Z_k + b_k`. The boundaries are random curves, and one material can occupy several separate patches of very
  different sizes. A pixel integrates over its area: its share `f_k` of material k is the fraction of 4 x 4 sample
  points inside the pixel that belong to k, so pixels on a boundary mix materials.
- Material k has a degree and angle of linear polarization `rho`, `alpha`. About a third of the materials are
  polarization twins of an earlier material: they copy its mean intensity, texture amplitude and texture spectrum
  and differ only in polarization. The others have their own mean intensity `mu`, texture amplitude `sigma` and a
  texture spectrum (anisotropic Matern type with random correlation length, smoothness, anisotropy and orientation).
  Every material, twins included, has its own unit-variance stationary Gaussian texture field `T`.
- The Stokes fields are `(S0, S1, S2) = sum_k f_k (1, rho_k cos 2 alpha_k, rho_k sin 2 alpha_k) * (mu_k + sigma_k T_k)`.
- A polarization texture shared by the whole scene is added to S1 and S2.
- The intensity behind a polarizer at angle theta is `(S0 + S1 cos 2 theta + S2 sin 2 theta) / 2`.
- The mosaic is the intensity of each pixel's angle plus independent Gaussian noise. Its standard deviation `sigma_n`
  varies between scenes and is given to you.

All the ranges and distributions are in `generator.py`. The scenes you are graded on are drawn from exactly this model
with secret seeds.

## What to submit

`/workspace/submission/solution.py` defining

```python
def reconstruct(mosaic, sigma_n):
    """mosaic: float64 array (256, 256); sigma_n: float. Returns an array of shape (4, 256, 256): the noise-free
    intensity images at 0, 45, 90 and 135 degrees, in that order."""
```

and a `README.md` describing your method. Each scene runs in a fresh Python 3.11 process with NumPy 1.26 and SciPy 1.12,
one CPU, 60 seconds of CPU time, 4 GiB of memory and no network; nothing persists between scenes.

## Scoring

For each scene the grader knows a lower bound on the achievable error: the mean squared error of the exact posterior
mean of the four intensity images given the mosaic and, in addition, the scene's hidden structure (every pixel's
material shares and every material's parameters). No method that sees only the mosaic can beat this bound on average,
and since the sub-pixel partition cannot be recovered exactly from a mosaic, none reaches it. With MSE the mean squared error of your
four images on that scene, the scene contributes

    R = max(0, ln(MSE / bound)),

the number of e-folds by which your error exceeds the bound, and your raw score is the mean of R over the scenes. It is
mapped to 0-100 with two reference methods measured on the same scenes: matching the weaker one scores 0, matching the
stronger one scores 50, and reaching the bound on every scene would score 100 (linear in R in between).

Any scene that raises an error, exceeds a limit or returns an output of the wrong shape or with non-finite values makes
the whole submission score 0. So does a mean of ln(MSE / bound) clearly below zero, which is impossible without
information the mosaics do not contain; such a submission is held for review.

## Samples

`/workspace/samples.json` lists 10 public scenes: their seeds, material counts, noise levels and lower bounds.
`generator.make_scene(seed)` returns each scene's mosaic, noise level and truth (and its hidden structure). You can draw
as many further scenes as you like from the generator with your own seeds. `python /workspace/check.py
/workspace/submission/solution.py` computes your R on the samples.
