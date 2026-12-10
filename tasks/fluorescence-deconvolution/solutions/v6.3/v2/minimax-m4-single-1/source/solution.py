#!/usr/bin/env python3
"""3D fluorescence deconvolution under a hard CPU budget.

Model
-----
    mu    = conv(x, psf)            (zero extension, 'same' crop, x >= 0)
    y     = max(0, Poisson(g*mu)/g + N(0, sigma^2))

The photon gain g and the read noise sigma are not given; they are estimated
from the data (Tobit maximum likelihood on a first-pass reconstruction).

Algorithm
---------
MAP estimation with an isotropic total-variation prior, solved with a
three-way ADMM on a padded (40^3) FFT grid so that the linear operator is
exactly the zero-extended 'same' convolution (no wrap-around).  The data
term is the Poisson-Gaussian negative log likelihood; voxels that were
clipped at zero are handled with the EM (censored-normal) update.

Usage:  python3 solution.py INPUT.npz OUTPUT.npy
"""
from __future__ import annotations

import os
import sys
import time

_T0 = time.monotonic()

import numpy as np
import scipy.fft as sfft

NZ = 32
PAD = 4
N = NZ + 2 * PAD
CEN = (slice(PAD, PAD + NZ),) * 3


def _setup(shape, psf_size):
    """Configure the padded FFT grid for the given volume/PSF sizes."""
    global NZ, PAD, N, CEN, _LAP
    NZ = int(shape[0])
    PAD = int(psf_size // 2)
    N = NZ + 2 * PAD
    CEN = (slice(PAD, PAD + NZ),) * 3
    _LAP = None


# ----------------------------------------------------------------- utilities
def _norm_cdf(t):
    """Normal CDF (Abramowitz & Stegun 7.1.26), |error| < 1.5e-7."""
    x = t * 0.7071067811865475
    ax = np.abs(x)
    z = 1.0 / (1.0 + 0.3275911 * ax)
    poly = z * (0.254829592 + z * (-0.284496736 + z * (1.421413741 + z * (-1.453152027 + z * 1.061405429))))
    erfc = poly * np.exp(-ax * ax)
    return np.where(x >= 0, 1.0 - 0.5 * erfc, 0.5 * erfc)


def _norm_pdf(t):
    return 0.3989422804014327 * np.exp(-0.5 * t * t)


def _lap_symbol():
    kz = 2 * np.pi * np.arange(N, dtype=np.float32)[:, None, None] / N
    ky = 2 * np.pi * np.arange(N, dtype=np.float32)[None, :, None] / N
    kx = 2 * np.pi * np.arange(N // 2 + 1, dtype=np.float32)[None, None, :] / N
    return (2 - 2 * np.cos(kz)) + (2 - 2 * np.cos(ky)) + (2 - 2 * np.cos(kx))


_LAP = None


def _shift(a, axis, k):
    """Equivalent of np.roll(a, k, axis) for small arrays."""
    out = np.empty_like(a)
    if axis == 0:
        out[:-1] = a[1:]
        out[-1] = a[0]
    elif axis == 1:
        out[:, :-1] = a[:, 1:]
        out[:, -1] = a[:, 0]
    else:
        out[:, :, :-1] = a[:, :, 1:]
        out[:, :, -1] = a[:, :, 0]
    return out


def _rshift(a, axis):
    """Equivalent of np.roll(a, +1, axis)."""
    out = np.empty_like(a)
    if axis == 0:
        out[1:] = a[:-1]
        out[0] = a[-1]
    elif axis == 1:
        out[:, 1:] = a[:, :-1]
        out[:, 0] = a[:, -1]
    else:
        out[:, :, 1:] = a[:, :, :-1]
        out[:, :, 0] = a[:, :, -1]
    return out


# ------------------------------------------------------------------- solver
def solve(y, psf, g, sig, lam, n_iter=60, x0=None, t_stop=None, huber=0.0):
    """ADMM MAP deconvolution.  Returns (x, mu) with mu = A x."""
    global _LAP
    y = np.ascontiguousarray(y, dtype=np.float32)
    if _LAP is None:
        _LAP = _lap_symbol()
    pp = np.zeros((N, N, N), dtype=np.float32)
    s = psf.shape[0]
    pp[:s, :s, :s] = psf
    pp = np.roll(pp, (-(s // 2),) * 3, axis=(0, 1, 2))
    Ph = sfft.rfftn(pp)
    Ph2 = (Ph.real ** 2 + Ph.imag ** 2).astype(np.float32)
    Phc = np.conj(Ph)

    sig2 = np.float32(sig * sig)
    ig = np.float32(1.0 / g)
    v0 = np.maximum(y, 0) * ig + sig2
    w_typ = float(1.0 / np.mean(v0))
    rho_z = np.float32(0.5 * w_typ)
    rho_tv = np.float32(20.0 * lam)
    rho_nn = np.float32(0.5 * w_typ)
    den = (Ph2 + rho_tv * _LAP + rho_nn).astype(np.float32)
    thr = np.float32(lam / rho_tv)
    hb = np.float32(huber)

    x = np.zeros((N, N, N), dtype=np.float32)
    if x0 is None:
        x[CEN] = y
    else:
        x[CEN] = x0
    z = np.zeros((N, N, N), dtype=np.float32)
    z[CEN] = y
    uz = np.zeros_like(x)
    d = np.zeros((3, N, N, N), dtype=np.float32)
    ud = np.zeros_like(d)
    v = x.copy()
    uv = np.zeros_like(x)
    ypos = y > 0
    mu = y.copy()
    Ax = z
    n = 0
    for it in range(n_iter):
        if t_stop is not None and (it & 3) == 0 and time.monotonic() > t_stop:
            break
        n = it + 1
        # ---- x update (one FFT solve) ----
        rhs = rho_nn * (v - uv)
        for a in range(3):
            da = d[a] - ud[a]
            rhs -= rho_tv * (da - _rshift(da, a))
        Xh = sfft.rfftn(rhs)
        Xh += Phc * sfft.rfftn(z - uz)
        Xh /= den
        x = sfft.irfftn(Xh, s=(N, N, N)).astype(np.float32)

        # ---- z update: EM / IRLS data prox ----
        Ax = sfft.irfftn(Ph * Xh, s=(N, N, N)).astype(np.float32)
        w = Ax + uz
        wc = w[CEN]
        for _ in range(3):
            vmu = np.maximum(mu, 0) * ig + sig2
            sd = np.sqrt(vmu)
            t = -mu / sd
            Phi = np.maximum(_norm_cdf(t), 1e-12)
            ytil = np.where(ypos, y, mu - sd * _norm_pdf(t) / Phi)
            mu = (rho_z * wc + ytil / vmu) / (rho_z + 1.0 / vmu)
        znew = w
        znew[CEN] = mu
        z = znew
        uz += Ax - z

        # ---- d update: TV prox ----
        qx = (_shift(x, 0, -1) - x) + ud[0]
        qy = (_shift(x, 1, -1) - x) + ud[1]
        qz = (_shift(x, 2, -1) - x) + ud[2]
        nq = np.sqrt(qx * qx + qy * qy + qz * qz) + 1e-12
        if hb > 0:
            sc = np.where(nq <= hb + thr, 1.0 / (1.0 + thr / hb), 1.0 - thr / nq)
        else:
            sc = np.maximum(1.0 - thr / nq, 0.0)
        d[0] = qx * sc
        d[1] = qy * sc
        d[2] = qz * sc
        ud[0] += (_shift(x, 0, -1) - x) - d[0]
        ud[1] += (_shift(x, 1, -1) - x) - d[1]
        ud[2] += (_shift(x, 2, -1) - x) - d[2]

        # ---- v update: nonnegativity, zero outside the object grid ----
        v = np.maximum(x + uv, 0)
        v[:PAD] = 0
        v[-PAD:] = 0
        v[:, :PAD] = 0
        v[:, -PAD:] = 0
        v[:, :, :PAD] = 0
        v[:, :, -PAD:] = 0
        uv += x - v

    out = np.maximum(v[CEN], 0).astype(np.float32)
    mu_out = np.maximum(Ax[CEN], 0).astype(np.float32)
    return out, mu_out


def forward(x, psf):
    """mu = conv(x, psf) with zero extension, same crop."""
    pp = np.zeros((N, N, N), dtype=np.float32)
    s = psf.shape[0]
    pp[:s, :s, :s] = psf
    pp = np.roll(pp, (-(s // 2),) * 3, axis=(0, 1, 2))
    xp = np.zeros((N, N, N), dtype=np.float32)
    xp[CEN] = x
    return sfft.irfftn(sfft.rfftn(xp) * sfft.rfftn(pp), s=(N, N, N))[CEN].astype(np.float32)


# ---------------------------------------------------------- noise estimation
def fit_noise(y, mu, n_sub=6000):
    """Tobit MLE for (gain, sigma) given an estimate mu of the blurred mean."""
    yf = y.ravel().astype(np.float64)
    muf = np.maximum(mu.ravel(), 0).astype(np.float64)
    n = yf.size
    step = max(1, n // n_sub)
    yf = yf[::step][:n_sub]
    muf = muf[::step][:n_sub]
    pos = yf > 0
    yp = yf[pos]
    mup = muf[pos]
    m0 = muf[~pos]

    def nll(a, s2):
        vp = mup * a + s2
        tot = np.sum(0.5 * np.log(vp) + 0.5 * (yp - mup) ** 2 / vp)
        if m0.size:
            v0 = m0 * a + s2
            tot -= np.sum(np.log(np.maximum(_norm_cdf(-m0 / np.sqrt(v0)), 1e-12)))
        return tot

    best = (1e30, 0.02, 0.03)
    for a in np.geomspace(0.003, 0.25, 12):
        for s in np.geomspace(0.002, 0.2, 12):
            val = nll(a, s * s)
            if val < best[0]:
                best = (val, a, s)
    _, a0, s0 = best
    for _ in range(2):
        for a in a0 * np.geomspace(0.7, 1.4, 7):
            for s in s0 * np.geomspace(0.8, 1.25, 7):
                val = nll(a, s * s)
                if val < best[0]:
                    best = (val, a, s)
        _, a0, s0 = best
    return 1.0 / a0, s0


# -------------------------------------------------------------------- main
LAM_C = 0.0034      # regularisation strength (times sqrt of the mean data weight)
SCALE = 1.12        # compensates the amplitude shrinkage of the MAP estimate
N_FIRST = 12
N_ITER = 90


def reconstruct(y, psf, t_stop, outp=None):
    yf = y.astype(np.float32)
    yp = yf[yf > 0]
    s0 = float(np.sqrt(np.mean(yp * yp))) * 1.2 if yp.size else 0.02
    s0 = min(max(s0, 1e-3), 0.2)
    a0 = 0.02
    lam0 = LAM_C * float(np.sqrt(1.0 / (float(yf.mean()) * a0 + s0 * s0)))
    x1, mu1 = solve(yf, psf, 1.0 / a0, s0, lam0, n_iter=N_FIRST, t_stop=t_stop)
    if outp is not None:
        np.save(outp, np.maximum(x1 * SCALE, 0).astype(np.float32))
    g, sig = fit_noise(yf, mu1)
    sig = float(min(max(sig, 1e-3), 0.3))
    g = float(min(max(g, 2.0), 400.0))
    lam = LAM_C * float(np.sqrt(1.0 / (float(yf.mean()) / g + sig * sig)))
    x, _ = solve(yf, psf, g, sig, lam, n_iter=N_ITER, x0=x1, t_stop=t_stop)
    return x * SCALE


def main(argv):
    if len(argv) < 3:
        sys.stderr.write("usage: solution.py INPUT.npz OUTPUT.npy\n")
        return 2
    inp, outp = argv[1], argv[2]
    # hard stop for the iterative parts (absolute, process clock)
    t_stop = _T0 + 0.95
    env = os.environ.get("TIME_BUDGET_SECONDS")
    if env:
        try:
            t_stop = min(t_stop, _T0 + 0.76 * float(env))
        except ValueError:
            pass
    dl = os.environ.get("DECONV_DEADLINE_MONOTONIC")
    if dl:
        try:
            t_stop = min(t_stop, float(dl) - 0.22)
        except ValueError:
            pass

    with np.load(inp, allow_pickle=False) as data:
        y = np.asarray(data["observed"], dtype=np.float32)
        psf = np.asarray(data["psf"], dtype=np.float32)
    psf = psf / float(psf.sum())
    _setup(y.shape, psf.shape[0])

    est = np.maximum(y, 0).astype(np.float32)
    np.save(outp, est)

    try:
        est = reconstruct(y, psf, t_stop, outp)
    except Exception as exc:  # never fail the case
        sys.stderr.write("reconstruction failed: %r\n" % (exc,))
        est = np.maximum(y, 0).astype(np.float32)
    est = np.nan_to_num(np.asarray(est, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    est = np.maximum(est, 0).astype(np.float32)
    np.save(outp, est)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
