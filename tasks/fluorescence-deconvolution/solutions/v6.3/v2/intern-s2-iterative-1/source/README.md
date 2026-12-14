# 3D fluorescence deconvolution

## What it does

Recovers a nonnegative intensity volume `x` of shape `(Z, Y, X)` from a blurred,
noisy observation:

```
observed = max(psf * x + n_additive + n_poisson, 0)
```

`*` is zero-padded linear convolution returned in the "same" slice, as
`scipy.signal.fftconvolve(..., mode='same')` produces.

## Algorithm

Damped Richardson-Lucy (the EM iteration for the Poisson likelihood)

```
x <- x * (1 + alpha * (psf^T (obs / psf * x) - 1))
x <- max(x, 0)
```

run from a flat `x = 1` start, with two cheap additions that are the whole of
the improvement over the 20-iteration reference baseline:

1. **Background subtraction.** The additive (read-noise) floor is what makes
   plain RL diverge as iterations grow, so a small constant is subtracted from
   the observation before the ratio. The additive terms dominate the Poisson budget,
   so a value around 0.01 sits just below the typical pedestal.

2. **Per-case iteration count.** One split on the peak of the supplied PSF.
   Weak/broad PSFs (peak below the threshold) get a few iterations; sharp PSFs
   get one. Sharp PSFs over-fit almost immediately, so extra iterations hurt
   more than they help.

The split threshold sits in the middle of a natural gap in the PSF-peak
distribution (the public cases span ...0.097 and 0.246... on either side of it),
so the split is insensitive to the exact value: any threshold in that gap gives
identical results on the public set.

## Usage

```
python3 -I -B solution.py /absolute/path/input.npz /absolute/path/output.npy
```

* `input.npz` must contain exactly `observed` and `psf` (float32, finite,
  nonnegative).
* `output.npy` is written as a single `(Z, Y, X)` float32 array, finite and
  nonnegative.
* Diagnostics go to stderr; stdout is left free.

## Timing

On the development machine a full invocation (interpreter startup, imports,
input load, solve, write, exit) costs roughly **330 ms** — well under the
1.250 s hard wall-clock limit. The solve itself is a few milliseconds per RL
iteration; the Fourier plan is built once per case and reused.

## Accuracy

Measured as capped nMSE = `mean((estimate - truth)^2) / max(mean(truth^2), 1e-12)`,
capped at 1.0, then **meaned** over the 12 public cases (the held-out scored
set is an independent draw from the same distribution):

| Method | capped-mean nMSE | median | max |
|---|---|---|---|
| reference `U` = RL 20 iters, alpha=1 | 0.694 | 0.697 | — |
| raw observed (no deconvolution) | 0.547 | 0.499 | 1.244 |
| fixed RL 2 iters, alpha=1 | 0.353 | 0.267 | 0.858 |
| fixed RL 4 iters + bg=0.005 | 0.344 | 0.296 | 0.699 |
| **this solver (adaptive + bg)** | **0.304** | **0.251** | **0.681** |

Two things to note: the scored objective is the **mean of capped nMSE, not the
median**, and the per-case rule beats every fixed setting on that objective;
and the adaptive rule's worst case (0.681) is comfortably below the cap of 1.0,
so no single case can fail catastrophically.

## Files

* `solution.py` — the solver, self-contained, stdlib + numpy only.
* `README.md` — this file.
* `build.sh` — optional; nothing to compile, so it only verifies the solver
  against one public case and reports the wall-clock time.

## Assumptions derived from the task

* observation is always `32 x 32 x 32`, PSF always `9 x 9 x 9` (odd side
  lengths, sum 1); the linear-convolution grid is therefore `40 x 40 x 40` and
  the "same" slice is the centre at offset `(4, 4, 4)`.
* The PSF is embedded in the corner of the full grid; the adjoint embeds its
  input at the centre of the full grid and takes the corner slice. Both were
  cross-checked against `scipy.signal.fftconvolve` and against the identity
  `sum(x * A(y)) == sum(AT(x) * y)` to ~1e-12.

## Not done / deliberately left out

* **Primal-dual 3D isotropic TV.** It is the stronger model and wins at ~200
  iterations, but one iteration is ~9.5 ms of FFT work, so 200 iterations is
  already ~1.9 s — over the 1.250 s budget once startup and I/O are counted.
  Only ~40 iterations fit, and at that depth it did not beat the tuned RL
  point on the public cases. It is documented here because it is the natural
  next thing to try if the time budget were relaxed.
* **No external solver libraries.** The environment has no network and no
  installable packages beyond numpy/scipy; `numpy` and `scipy` are avoided in
  the hot path because `scipy.signal.fftconvolve` is slower than a hand-built
  `rfftn` plan with a reusable buffer.
