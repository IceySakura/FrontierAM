#!/usr/bin/env python3
"""Three-dimensional fluorescence deconvolution under a fixed CPU budget.

Method (per case, self-contained, no learned weights):

  1. Robust read-noise estimate sigma from the clipped-noise floor of the
     observation (fraction of exactly-zero voxels -> quantile of the
     half-normal noise floor).
  2. Richardson-Lucy iterations in Fourier space on the exact zero-padded
     'same' convolution operator, with
        * a constant background offset b = c0 * sigma  that removes the
          positive bias produced by clipping the (Poisson + Gaussian)
          observation at zero,
        * a constant (mean) start,
        * an iteration count chosen from the PSF blur width (second moment)
          which is the statistically dominant predictor of the optimal
          stopping time.
  3. Nonnegative, finite float32 output.

The iteration loop is guarded by an absolute monotonic deadline so the
process always finishes in time; on any internal failure a safe fallback
(the observation itself) is written instead.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

try:
    import scipy.fft as _sfft
except Exception:  # pragma: no cover - scipy expected to be present
    _sfft = None

# ---- tuned constants (selected on the public development cases) ------------
BG_MULT = 1.10 * 0.3989      # background offset as a fraction of sigma
K_PER_MOMENT = 0.45          # RL iterations per unit PSF second moment
K_MAX = 24
K_MIN = 1
SIGMA_CAL = 1.09             # calibration of the quantile noise estimator
SAFETY_SECONDS = 0.18        # reserved for output + interpreter shutdown


def _deadline() -> float:
    dl = os.environ.get("DECONV_DEADLINE_MONOTONIC")
    if dl:
        try:
            return float(dl)
        except ValueError:
            pass
    tb = os.environ.get("TIME_BUDGET_SECONDS")
    try:
        budget = float(tb) if tb else 1.25
    except ValueError:
        budget = 1.25
    return time.monotonic() + budget


def _operators(psf: np.ndarray, shape, dtype=np.float32):
    """FFT pair for the exact zero-padded 'same' convolution and its adjoint.

    Forward:      (Ax)_i = sum_j x_j h[i - j + c]   (zero extension)
    Adjoint:      correlation with zero padding == forward of reversed psf.
    """
    p = np.asarray(psf, dtype)
    p = p / p.sum(dtype=np.float64)
    P = tuple(int(n + m - 1) for n, m in zip(shape, p.shape))
    if _sfft is not None:
        Hf = _sfft.rfftn(p, P)
        Hr = _sfft.rfftn(p[::-1, ::-1, ::-1], P)
    else:  # pragma: no cover
        Hf = np.fft.rfftn(p, P)
        Hr = np.fft.rfftn(p[::-1, ::-1, ::-1], P)
    n = np.asarray(shape)
    o = (np.asarray(P) - n) // 2
    sl = tuple(slice(int(o[k]), int(o[k] + n[k])) for k in range(3))

    def A(x):
        F = _sfft.rfftn(x, P) if _sfft is not None else np.fft.rfftn(x, P)
        G = F * Hf
        return (_sfft.irfftn(G, P) if _sfft is not None else np.fft.irfftn(G, P))[sl]

    def AT(y):
        F = _sfft.rfftn(y, P) if _sfft is not None else np.fft.rfftn(y, P)
        G = F * Hr
        return (_sfft.irfftn(G, P) if _sfft is not None else np.fft.irfftn(G, P))[sl]
    return A, AT


def estimate_sigma(y: np.ndarray) -> float:
    """Read-noise sigma from the clipped-noise floor.

    Voxels with no signal observe max(0, n), n ~ N(0, sigma): that
    distribution has an atom of 1/2 at zero and its 75th percentile is
    0.6745 sigma.  With a fraction p0 of exact zeros, the signal-free
    fraction is ~2 p0, so the (0.75 * 2 p0) quantile of the volume is that
    percentile.
    """
    v = np.asarray(y, np.float64).ravel()
    if v.size == 0:
        return 0.0
    p0 = float(np.mean(v <= 0.0))
    q = min(1.0, 2.0 * p0)
    if q <= 0.02:
        return 0.0
    lvl = min(1.0, 0.75 * q)
    return float(np.quantile(v, lvl)) / 0.6745 * SIGMA_CAL


def psf_second_moment(psf: np.ndarray) -> float:
    p = np.asarray(psf, np.float64)
    p = p / p.sum()
    sm = 0.0
    for axis in range(p.ndim):
        idx = np.arange(p.shape[axis]) - (p.shape[axis] - 1) // 2
        coords = idx.reshape([(p.shape[axis] if k == axis else 1) for k in range(p.ndim)])
        sm += float((p * (coords ** 2)).sum())
    return sm


def solve(observed: np.ndarray, psf: np.ndarray, deadline: float) -> np.ndarray:
    y64 = np.asarray(observed, np.float64)
    y = y64.astype(np.float32)
    mean = float(y64.mean()) if y64.size else 0.0
    if mean <= 0.0 or not np.isfinite(mean):
        return np.zeros_like(y)

    sigma = estimate_sigma(y64)
    bg = np.float32(min(BG_MULT * sigma, 2.0 * mean)) if sigma > 0 else np.float32(0.0)

    sm = psf_second_moment(psf)
    k = int(np.clip(round(K_PER_MOMENT * sm), K_MIN, K_MAX))

    A, AT = _operators(psf, y.shape)
    eps = np.float32(max(1e-9, 1e-7 * mean))
    x = np.full(y.shape, mean, dtype=np.float32)
    for _ in range(k):
        if time.monotonic() > deadline - SAFETY_SECONDS:
            break
        u = A(x) + bg
        r = y / np.maximum(u, eps)
        x = x * AT(r)
        np.maximum(x, 0.0, out=x)
        if not np.isfinite(x).all():
            x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0), 0.0, None)
            break

    # --- amplitude (contrast) restoration ---------------------------------
    # Early stopping leaves the iterate damped: x_k ~ T_k(H) x_true, so the
    # peaks are too low and the background too high.  The damping factor is
    # estimated self-consistently as the regression slope of the (background
    # corrected) observation on the modelled observation A(x), which equals
    # 1 / T_k in the linearised regime, and undone as a mean-preserving
    # stretch (RL conserves the total intensity, so the mean is the right
    # pivot).
    if k > 0 and time.monotonic() < deadline - SAFETY_SECONDS:
        try:
            Ax = np.asarray(A(x), np.float64)
            yc = y64 - float(bg)
            dAx = Ax - Ax.mean()
            den = float(np.sum(dAx * dAx))
            if den > 0.0:
                num = float(np.sum(dAx * (yc - yc.mean())))
                alpha = num / den
                if np.isfinite(alpha):
                    alpha = min(max(alpha, 0.6), 2.0)
                    x64 = np.asarray(x, np.float64)
                    piv = x64.mean()
                    x64 = piv + alpha * (x64 - piv)
                    np.maximum(x64, 0.0, out=x64)
                    x = x64.astype(np.float32)
        except Exception:
            pass

    out = np.asarray(x, np.float64)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(out, 0.0, out=out)
    return out.astype(np.float32)


def main(argv) -> int:
    inp, outp = argv[1], argv[2]
    deadline = _deadline()
    result = None
    try:
        with np.load(inp, allow_pickle=False) as data:
            observed = np.asarray(data["observed"])
            psf = np.asarray(data["psf"])
        observed = np.asarray(observed, np.float64)
        psf = np.asarray(psf, np.float64)
        if observed.ndim != 3 or psf.ndim != 3:
            raise ValueError("unexpected array rank")
        result = solve(observed, psf, deadline)
    except Exception:
        try:
            if result is None:
                with np.load(inp, allow_pickle=False) as data:
                    observed = np.asarray(data["observed"], np.float64)
                result = np.maximum(np.nan_to_num(observed), 0.0)
        except Exception:
            result = np.zeros((32, 32, 32), dtype=np.float32)

    result = np.asarray(result, dtype=np.float32)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(result, 0.0, out=result)
    with open(outp, "wb") as fh:
        np.save(fh, result, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
