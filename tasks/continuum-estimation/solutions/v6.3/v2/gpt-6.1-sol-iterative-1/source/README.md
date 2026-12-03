# Continuum Estimator

## Run

```sh
/bin/sh /workspace/submission/run.sh
```

The default input is `/workspace/inputs/input.json`, containing equal-length
`x` and `y` arrays. The program creates `/workspace/result` and writes exactly
one finite numeric field to `/workspace/result/output.json`:

```json
{"estimate": 0.0}
```

Optional arguments replace the input and output paths:

```sh
/bin/sh /workspace/submission/run.sh INPUT.json OUTPUT.json
```

## Method

The estimator sorts and normalizes the observations, then compares models whose
corrections vanish at zero. The candidate families include ordinary and even
power series, fitted fractional orders, mixed fractional and integer powers,
logarithmic factors, and Euler-Maclaurin and alternating-series power patterns.
Both geometric and factorial coefficient-decay priors are considered.

Linear coefficients and the unknown error scale are marginalized analytically.
Leading orders and correction scales are integrated numerically, with bounded
adaptive refinement around likelihood peaks. Sparse power fits and consistency
checks for low-dimensional power/log models supply additional candidates.
Weak-leading-term fits are downweighted. A robust logarithmic-loss criterion
selects one limit instead of averaging incompatible extrapolations.

The native helper uses extended-precision Householder QR without forming normal
equations. Input-rounding floors, constant-data handling, finite-value fallbacks,
and an internal search deadline protect numerical and runtime edge cases.

## Files and Dependencies

- `continuum.py`: model integration, selection, and JSON input/output.
- `native.cpp`: complete C++17 source for the numerical helper.
- `native.so`: prebuilt Linux amd64 helper, using only libc and libm.
- `run.sh`: entry point; forces numerical libraries to use one thread.

Python 3, NumPy, and SciPy are supplied by the installed offline runtime. No
packages are downloaded. Each invocation uses only its input, submission files,
and installed dependencies, with no persistent state or network access.

To rebuild the helper locally:

```sh
cd /workspace/submission
g++ -std=c++17 -O3 -fPIC -shared native.cpp -o native.so
```

If the helper is absent, `run.sh` attempts this build when `g++` is available.
A NumPy implementation of the series calculations is also retained as a
fallback when the native library cannot be loaded.

## Local Check

```sh
sh /workspace/public/self_check.sh
```
