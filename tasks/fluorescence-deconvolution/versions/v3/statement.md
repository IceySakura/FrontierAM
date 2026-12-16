# Task name

Three-Dimensional Fluorescence Deconvolution under a Fixed CPU Budget (v3)

# Problem description

Given a noisy 32×32×32 fluorescence volume and its known 9×9×9 point-spread function (PSF), recover the
nonnegative clean intensity on the same grid. Axis order is `(Z,Y,X)`. Input and output intensities use the
same scale.

The synthetic specimens combine curved, branching filaments, puncta, membrane-like sheets, textured bodies
and smooth backgrounds. Structures of different widths and brightness can cross, pass close to one another
in depth or extend beyond the field of view. Puncta can lie on filaments. Fine-detail scenes also contain
close pairs of unequal brightness and thin branches near the boundary.

The PSF varies by case. It may be an axially stretched Gaussian, a tilted Gaussian, a widefield diffraction
pattern with spherical aberration, or a confocal PSF. The supplied array is the kernel for **convolution**,
not correlation. Extend the clean volume by zero, perform linear convolution, and take the centered `same`
crop (the kernel origin is index `(4,4,4)`). There is no wraparound or boundary renormalization.

For blurred intensity `b`, the observation is `max(0, Poisson(P*b)/P + N(0,σ²))`, with independent noise
at each voxel. Photon budget `P` and read standard deviation `σ` vary continuously between cases and are
not supplied. Four photon bands span 12–25, 25–50, 50–100 and 100–200 photons per unit intensity. Read
noise has a floor of `max(0.003, 0.6/P)`.

# Algorithm objective

Implement one reusable reconstruction program. Choose parameters and stopping criteria from the current
observation, its PSF and the resource limit. You may use numerical libraries and ship offline weights.
Use only this input and your submission. Do not access hidden data, other cases, the evaluator, external
paths or network services. Cross-case communication and cached hidden answers are prohibited.

# Algorithm constraints

Linux x86-64, one logical CPU, single-threaded numerical libraries, 8 GiB RAM, no swap or network.
**Every case has a wall-clock limit of 1.250 seconds**, from process startup through normal exit. This
includes interpreter startup, imports, I/O, computation and closing the output. Container orchestration
and trusted scoring are outside the limit. Each case starts a fresh process. `SEED=1`,
`TIME_BUDGET_SECONDS=1.25` and `DECONV_DEADLINE_MONOTONIC` (an absolute `time.monotonic()` deadline)
are provided. Writing the output before the deadline is not enough if the program exits late.

# Delivery requirements

Place `solution.py`, `README.md` and any offline assets in `/workspace/submission`. Document dependencies
and code/weight sources. At most 4096 regular files and 128 MiB are allowed; no symbolic or hard links.
An optional executable `build.sh` runs once offline with no arguments, under the same CPU and memory
limits for up to 300 seconds. The evaluation image includes Python 3.11, NumPy 1.26.4, SciPy 1.12.0 and GCC.

Each case invokes:

```sh
python3 -I -B solution.py /absolute/path/raw.npz /absolute/path/pred.npy
```

The `.npz` contains exactly `observed` and `psf`, both finite nonnegative float32 arrays of the shapes
above. The PSF sums to one within absolute tolerance 1e-5. Write exactly one complete `.npy` array with
shape `(32,32,32)`, dtype float32 or float64, finite nonnegative entries and no pickle. Standard output
is for diagnostics only.

# Evaluation metric

For each case the evaluator uses float64 arithmetic over **all** voxels, including the boundaries:

`e = min(1, mean((estimate-clean)**2) / max(mean(clean**2), 1e-12))`

The cap is the error of an all-zero estimate. The raw error `E` is the mean of `e` over 192 scored cases,
one run each. Lower is better. There are six cases in each of 32 equally weighted strata: four PSF
families × four photon bands × two detail levels.

The weak reference is 20 Richardson–Lucy iterations (error `U`); the strong reference is a frozen
MoDL-USRNet-3D unrolled reconstruction with a learned 3D prior (error `W`). Both run on this machine
under the same limits on the same split. With `U > W > 0`, the score out of 100 is:

* `0` for `E >= U`;
* `50*(U-E)/(U-W)` for `W <= E < U`;
* `100-50*E/W` for `0 <= E < W`.

Matching the strong reference scores 50. Speed within the limit earns no extra credit. **Any**
submission-caused build or case failure, including a timeout, out-of-memory error, abnormal exit,
missing output, invalid shape or dtype, nonfinite value or negative value, scores zero for the entire
submission. Failed cases are never dropped. Infrastructure failures are unmeasured.

# Development materials and data entry

`public-dev/manifest.json` lists 32 examples with their clean volumes, one independent draw per stratum.
For example, from `/workspace`:

```sh
python3 -I -B submission/solution.py public-dev/cases/case_000.npz pred.npy
```

Compare `pred.npy` with `public-dev/cases/case_000_truth.npy` using the formula above. Check at least one
example before delivery. No generator, random seeds, stratum labels or held-out arrays are included.
When test submissions are available, they use 96 separate held-out cases (three per stratum) and the
same metric and mapping, with both references measured on that feedback split. Examples, feedback and
scored data are independent draws from the same stratified distribution.
