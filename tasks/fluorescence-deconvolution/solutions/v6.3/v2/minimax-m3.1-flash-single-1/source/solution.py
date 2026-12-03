#!/usr/bin/env python3
"""3-D fluorescence deconvolution under a hard 1.25 s wall-clock budget.

Forward model (as specified by the task):
    observed = max(0, conv3(clean, psf, mode='same') + noise)
with zero extension outside the clean grid and a centred odd PSF.

Reconstruction:
    min_{x >= 0}  0.5 * || A x - b ||_2^2  +  lambda * TV(x)

solved with FISTA (accelerated projected gradient) where TV is the isotropic
total variation of the 3-D volume and A is the exact zero-extension /
centred-crop convolution operator implemented with real FFTs.

The regularisation weight is dimensionless: the data term is measured in
intensity units while TV is measured in intensity units as well, so the same
lambda applies across photon budgets and PSF kinds.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

try:                                    # pocketfft is ~2x faster than numpy.fft
    from scipy import fft as _sfft
    _HAS_SCIPY = True
except Exception:                       # pragma: no cover - fallback path
    _sfft = np.fft
    _HAS_SCIPY = False

# --------------------------------------------------------------------------
# tunables (validated on the public development set)
# --------------------------------------------------------------------------
LAMBDA = 0.010        # TV weight
LIPSCHITZ = 20.0      # conservative step size for the data term (||A||^2 <= 1)
N_ITER = 130          # FISTA iterations
EPS_TV_REL = 0.05     # TV smoothing, relative to the mean observed intensity
SAFETY = 0.10         # seconds reserved for writing the output and exiting


# --------------------------------------------------------------------------
# forward / adjoint operators
# --------------------------------------------------------------------------
class Operator:
    """Exact linear convolution with zero extension and a centred crop.

    A x = crop( conv_full( pad(x), psf ) ) and A^T b = crop( conv_full( pad(b),
    reverse(psf) ) ).  Both are evaluated with real FFTs on a grid that is
    large enough for the *linear* convolution, so no wrap-around occurs and
    the zero-extension boundary condition is reproduced exactly.
    """

    def __init__(self, psf: np.ndarray, shape):
        psf = np.asarray(psf, dtype=np.float64)
        self.shape = tuple(int(s) for s in shape)
        self.n = [self.shape[d] + psf.shape[d] - 1 for d in range(3)]
        self.crop = [(psf.shape[d] - 1) // 2 for d in range(3)]
        self.slices = tuple(slice(c, c + self.shape[d])
                            for d, c in enumerate(self.crop))
        ps = psf.shape
        pad = np.zeros(self.n)
        pad[0:ps[0], 0:ps[1], 0:ps[2]] = psf
        self.f_psf = _sfft.rfftn(pad)
        pad_r = np.zeros(self.n)
        pad_r[0:ps[0], 0:ps[1], 0:ps[2]] = psf[::-1, ::-1, ::-1]
        self.f_psf_r = _sfft.rfftn(pad_r)

    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = np.zeros(self.n)
        xp[0:x.shape[0], 0:x.shape[1], 0:x.shape[2]] = x
        return _sfft.irfftn(_sfft.rfftn(xp) * self.f_psf, s=self.n)[self.slices]

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        yp = np.zeros(self.n)
        yp[0:y.shape[0], 0:y.shape[1], 0:y.shape[2]] = y
        return _sfft.irfftn(_sfft.rfftn(yp) * self.f_psf_r, s=self.n)[self.slices]


# --------------------------------------------------------------------------
# total variation helpers (forward differences, zero boundary)
# --------------------------------------------------------------------------
def grad3(x):
    gz = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx = np.zeros_like(x)
    gz[:-1] = x[1:] - x[:-1]
    gy[:, :-1] = x[:, 1:] - x[:, :-1]
    gx[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    return gz, gy, gx


def div3(pz, py, px):
    """Adjoint of grad3 (i.e. -divergence with the usual sign convention)."""
    d = np.zeros_like(pz)
    d[1:] += pz[:-1]
    d[:-1] -= pz[:-1]
    d[:, 1:] += py[:, :-1]
    d[:, :-1] -= py[:, :-1]
    d[:, :, 1:] += px[:, :, :-1]
    d[:, :, :-1] -= px[:, :, :-1]
    return d


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
def deconvolve(op: Operator, obs: np.ndarray, deadline: float) -> np.ndarray:
    """FISTA on  min_{x>=0} 0.5||Ax-b||^2 + lambda*TV(x)."""
    b = obs
    eps_tv = EPS_TV_REL * float(np.mean(b)) + 1e-12
    x = b.copy()
    z = x.copy()
    t = 1.0
    inv_l = 1.0 / LIPSCHITZ
    for k in range(N_ITER):
        mu = op.forward(z)
        grad = op.adjoint(mu - b)
        gz, gy, gx = grad3(z)
        nrm = np.sqrt(gz * gz + gy * gy + gx * gx + eps_tv * eps_tv)
        div = div3(gz / nrm, gy / nrm, gx / nrm)
        xn = z - inv_l * (grad + LAMBDA * div)
        np.maximum(xn, 0.0, out=xn)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = xn + ((t - 1.0) / t_new) * (xn - x)
        x = xn
        t = t_new
        if (k & 7) == 7 and time.monotonic() > deadline:
            break
    return x


# --------------------------------------------------------------------------
def main(argv) -> int:
    t0 = time.monotonic()
    if len(argv) < 3:
        sys.stderr.write("usage: solution.py INPUT.npz OUTPUT.npy\n")
        return 2
    in_path, out_path = argv[1], argv[2]

    budget = float(os.environ.get("TIME_BUDGET_SECONDS", "1.25") or 1.25)
    dl_env = os.environ.get("DECONV_DEADLINE_MONOTONIC")
    deadline = t0 + budget
    if dl_env:
        try:
            deadline = min(deadline, float(dl_env))
        except ValueError:
            pass
    # never spend the whole budget: keep a margin for output + exit
    hard = deadline - SAFETY
    if hard <= t0:          # the supplied deadline is already in the past
        hard = t0 + 0.03    # still return a sensible reconstruction

    with np.load(in_path, allow_pickle=False) as data:
        obs = np.asarray(data["observed"], dtype=np.float64)
        psf = np.asarray(data["psf"], dtype=np.float64)
    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(obs, 0.0, out=obs)
    psf = np.nan_to_num(psf, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(psf, 0.0, out=psf)
    s = float(psf.sum())
    if s > 0:
        psf /= s

    estimate = None
    try:
        op = Operator(psf, obs.shape)
        estimate = deconvolve(op, obs, hard)
    except Exception as exc:                        # pragma: no cover
        sys.stderr.write("deconvolution failed: %r\n" % (exc,))

    if estimate is None:
        estimate = obs
    estimate = np.nan_to_num(estimate, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(estimate, 0.0, out=estimate)
    out = np.ascontiguousarray(estimate, dtype=np.float32)
    with open(out_path, "wb") as fh:
        np.save(fh, out, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
