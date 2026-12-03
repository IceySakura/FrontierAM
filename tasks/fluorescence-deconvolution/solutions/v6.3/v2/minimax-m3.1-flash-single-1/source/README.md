# 3-D fluorescence deconvolution (v2) — submission

`python3 -I -B solution.py INPUT.npz OUTPUT.npy`

## What it does

The task gives a blurred, noisy 32×32×32 volume and the 9×9×9 PSF that produced it, and asks for the
non-negative clean volume.  The forward operator is the one stated in the task:

```
observed = max(0,  conv3(clean, psf, mode='same') + noise)
```

with zero extension outside the clean grid and a centred odd PSF.

`solution.py` solves the inverse problem

```
min_{x >= 0}   0.5 * || A x - b ||_2^2  +  lambda * TV(x)
```

where `A` is that exact forward operator and `TV` is the isotropic total variation of the 3-D volume.
Both terms are expressed in intensity units, so the single, dimensionless weight `lambda` behaves the
same way across PSF kinds and photon budgets.

### Operator

`A` (and its adjoint `A^T`) are evaluated with real FFTs on a grid of size `shape + psf - 1`
(40×40×40 here).  That grid is large enough for the *linear* convolution, so there is no wrap-around:
zero extension and the centred crop are reproduced exactly, including at the volume boundary where
objects are often cut off.  The adjoint uses the reversed PSF, and `A` is verified to be the exact
adjoint (`<Ax,y> == <x,A^T y>`) to machine precision.

### Solver

FISTA (accelerated projected gradient) with the non-negativity constraint enforced by projection:

```
x <- prox_{x>=0}( z - (1/L) * [ A^T(A z - b) + lambda * grad TV(z) ] )
```

`grad TV` is the exact gradient of the isotropic 3-D TV for the Charbonnier-regularised surrogate
`sum_v sqrt(|grad x_v|^2 + eps^2)`, computed with forward differences and their exact adjoint, so the
gradient is consistent and the surrogate only rounds the kink of the TV norm.  `eps` is set to 5 % of
the mean observed intensity, which keeps the surrogate close to the true TV at the intensity levels
present in the data.

`L = 20` is a deliberately conservative step size (the exact Lipschitz constant of `A^T A` is `||A||^2
<= 1` because the PSF sums to one); it costs a few iterations and buys numerical robustness.
130 FISTA iterations are used, which is where the public-set error has flattened out (100 and 200
iterations differ by less than 0.001 nMSE).

### Time / safety

The whole run takes ≈ 0.64 s per case on the development machine (interpreter start-up, `numpy` +
`scipy.fft` imports, input read, 130 iterations, output write), i.e. roughly half of the 1.250 s
limit.  Additional guards:

* the solver polls `time.monotonic()` against the deadline (`DECONV_DEADLINE_MONOTONIC`, falling back
  to `TIME_BUDGET_SECONDS`) and stops early, keeping a 0.10 s margin for writing the output and for
  the process to exit normally;
* every array is forced finite and non-negative, the PSF is renormalised to sum to one, and the output
  is written as float32 with `allow_pickle=False`;
* if anything in the solver raises, the program falls back to writing the (non-negative) observation
  instead of crashing, so the case still produces a valid output file.

## Public-set results

`python3 public-dev/check.py public-dev/cases/case_XX.npz public-dev/cases/case_XX_truth.npy out.npy`

| case | nMSE | case | nMSE | case | nMSE |
|---|---|---|---|---|---|
| 01 | 0.307 | 05 | 0.450 | 09 | 0.146 |
| 02 | 0.091 | 06 | 0.472 | 10 | 0.168 |
| 03 | 0.653 | 07 | 0.505 | 11 | 0.853 |
| 04 | 0.139 | 08 | 0.144 | 12 | 0.080 |

mean nMSE ≈ **0.334** (for reference, plain Richardson–Lucy with 20 iterations gives ≈ 0.76 and the
un-regularised observation itself gives ≈ 0.57 on the same cases).

## Dependencies

Only `numpy` (1.26.4) and `scipy` (1.12.0) from the base environment — no downloads, no extra
packages, no weights, no network access.  `scipy.fft` (pocketfft) is used when importable because it
is about twice as fast as `numpy.fft`; the code falls back to `numpy.fft` automatically otherwise.

## Files

* `solution.py` — the complete solver (single file, no build step required).
* `build.sh` — optional; it only checks that the dependencies import cleanly (nothing to compile).
