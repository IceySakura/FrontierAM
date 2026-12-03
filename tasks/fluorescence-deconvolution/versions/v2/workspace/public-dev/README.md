# Development examples

`cases/` holds twelve examples drawn from the same distribution as the scored cases. Each input is a compressed NumPy
`.npz` file with only `observed` and `psf`; the matching `*_truth.npy` is the clean volume, for local scoring. All
arrays are `float32`. `observed` is finite and nonnegative with shape `(Z,Y,X)`; `psf` is finite and nonnegative with
odd side lengths and sum 1.

There is no generator, generator source, random seed, noise parameter or category label here; `manifest.json`
records file hashes only. The scored cases and the held-out feedback cases are independent draws and reuse none of
these volumes.

`check.py INPUT TRUTH ESTIMATE` validates an output against one truth and prints its nMSE and the capped value that
the scoring averages. It is a development aid, not a formal score; measure the full solver invocation separately when
checking the 1.25-second limit.
