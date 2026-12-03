#!/usr/bin/env python3
"""3D fluorescence deconvolution under a fixed CPU budget.

Pipeline
  1. Blind noise estimation (Poisson gain + Gaussian read noise) from the observation.
  2. Empirical Wiener deconvolution: radially averaged power spectrum of the observation,
     spectral subtraction of the white noise PSD, per-frequency Wiener filter with the
     measured PSF OTF (zero-extension `same` model), nonnegative projection.
  3. Learned per-voxel correction (ensemble of two small MLPs, weights in mlp15.npz /
     mlp17.npz, trained offline on synthetic specimens with the same forward model):
     local features of the Wiener estimate(s) and the observation are mapped to a
     correction of the clean intensity. The two estimates are averaged.
The output is clipped to nonnegative finite float32. A deadline guard falls back to the
plain Wiener estimate if the process is running out of time.
"""
import os, sys, time
import numpy as np
from scipy.fft import rfftn, irfftn
from scipy import ndimage
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
DEADLINE = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', 'inf'))

def estimate_noise(obs):
    """Robust estimate of (gain g, sigma s) for obs = clip(Poisson(y/g)*g + N(0,s^2), 0)."""
    o = obs.astype(np.float64)
    lo = ndimage.gaussian_filter(o, 1.0)
    hi = o - lo
    k1 = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); k1 /= k1.sum()
    k0 = k1[3]; k2 = (k1 ** 2).sum()
    fac = 1 - 2 * k0 ** 3 + k2 ** 3
    lv = lo.ravel(); h2 = (hi.ravel() ** 2) / fac
    order = np.argsort(lv)
    lv_s = lv[order]; h2_s = h2[order]
    n = len(lv_s); nb = 24
    xs = np.empty(nb); vs = np.empty(nb)
    for b in range(nb):
        a = (b * n) // nb; e = ((b + 1) * n) // nb
        xs[b] = lv_s[a:e].mean()
        vs[b] = np.quantile(h2_s[a:e], 0.3) / 0.14847  # chi2_1 q=0.3 quantile / mean
    sel = slice(nb // 3, nb)
    A = np.stack([xs[sel], np.ones(nb - nb // 3)], 1)
    coef, *_ = np.linalg.lstsq(A, vs[sel], rcond=None)
    g = float(np.clip(coef[0], 1e-4, 0.5)); s = float(np.sqrt(np.clip(coef[1], 1e-8, 1e-2)))
    if not (np.isfinite(g) and np.isfinite(s)):
        g, s = 0.02, 0.02
    return g, s

def ew_deconv(obs, psf, g, s, alpha=0.5, smooth=1.5, nb=24, H=None, Hb=None, H2=None, G=None):
    Z, Y, X = obs.shape
    pz, py, px = psf.shape
    cz, cy, cx = pz // 2, py // 2, px // 2
    P = (Z + pz - 1, Y + py - 1, X + px - 1)
    if H is None:
        bigp = np.zeros(P, np.float64); bigp[:pz, :py, :px] = psf
        bigp = np.roll(bigp, (-cz, -cy, -cx), axis=(0, 1, 2))
        H = rfftn(bigp); Hb = np.conj(H); H2 = (H * Hb).real
        big = np.zeros(P, np.float64); big[cz:cz + Z, cy:cy + Y, cx:cx + X] = obs
        G = rfftn(big)
    S = G.real ** 2 + G.imag ** 2
    npts = float(np.prod(P))
    nv = (s * s + g * max(float(obs.mean()), 1e-6)) * npts
    fz = np.fft.fftfreq(P[0])[:, None, None]; fy = np.fft.fftfreq(P[1])[None, :, None]; fx = np.fft.rfftfreq(P[2])[None, None, :]
    r = np.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
    bins = (r / r.max() * nb).astype(np.intp).ravel()
    Ssum = np.bincount(bins, weights=S.ravel(), minlength=nb); Scnt = np.bincount(bins, minlength=nb)
    Srad = ndimage.gaussian_filter1d(Ssum / np.maximum(Scnt, 1), smooth)
    Ssig = np.maximum(Srad - alpha * nv, 0.0)[bins].reshape(S.shape)
    Xf = G * Hb * Ssig / (Ssig * H2 + nv)
    out = irfftn(Xf, s=P)[cz:cz + Z, cy:cy + Y, cx:cx + X]
    return np.maximum(out, 0.0)

def psf_feats(psf):
    zz, yy, xx = np.indices(psf.shape)
    w = psf / max(float(psf.sum()), 1e-12)
    c = np.array(psf.shape) // 2
    sz = np.sqrt((w * (zz - c[0]) ** 2).sum()); sy = np.sqrt((w * (yy - c[1]) ** 2).sum()); sx = np.sqrt((w * (xx - c[2]) ** 2).sum())
    return np.log(max(sz, 1e-3)), np.log(max(0.5 * (sy + sx), 1e-3))

def features15(obs, psf, g, s, x):
    """Feature stack matching mlp.py (15 features)."""
    sc = max(float(np.mean(x ** 2)) ** 0.5, 1e-6)
    xs = x / sc
    f = [xs]
    for sig in [0.7, 1.0, 1.5, 2.5]:
        f.append(ndimage.gaussian_filter(xs, sig))
    f.append(ndimage.gaussian_filter(xs, 1.0) ** 2)
    f.append(ndimage.gaussian_filter(xs, 2.5) ** 2)
    f.append(xs - ndimage.gaussian_filter(xs, 2.5))
    f.append(ndimage.minimum_filter(xs, 3))
    f.append(obs.astype(np.float64) / sc)
    f.append(ndimage.maximum_filter(xs, 3))
    lsz, lxy = psf_feats(psf)
    shp = xs.shape
    f.append(np.full(shp, lsz))
    f.append(np.full(shp, lxy))
    f.append(np.full(shp, np.log(s / sc + 1e-6)))
    f.append(np.full(shp, np.log(g * max(float(obs.mean()), 1e-6) / sc ** 2 + 1e-6)))
    F = np.stack(f)
    np.nan_to_num(F, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(F, -50, 50, out=F)
    return F, sc

def features17(obs, psf, g, s, x):
    """Feature stack matching train_ens.py (17 features)."""
    sc = max(float(np.mean(x ** 2)) ** 0.5, 1e-6)
    xs = x / sc
    f = [xs]
    for sig in [0.7, 1.0, 1.5, 2.5]:
        f.append(ndimage.gaussian_filter(xs, sig))
    f.append(ndimage.gaussian_filter(xs, 1.0) ** 2)
    f.append(ndimage.gaussian_filter(xs, 2.5) ** 2)
    f.append(xs - ndimage.gaussian_filter(xs, 2.5))
    f.append(ndimage.minimum_filter(xs, 3))
    f.append(ndimage.maximum_filter(xs, 3))
    f.append(obs.astype(np.float64) / sc)
    for a in (0.2, 0.8):
        f.append(ew_deconv(obs, psf, g, s, alpha=a) / sc)
    lsz, lxy = psf_feats(psf)
    shp = xs.shape
    f.append(np.full(shp, lsz))
    f.append(np.full(shp, lxy))
    f.append(np.full(shp, np.log(s / sc + 1e-6)))
    f.append(np.full(shp, np.log(g * max(float(obs.mean()), 1e-6) / sc ** 2 + 1e-6)))
    F = np.stack(f)
    np.nan_to_num(F, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(F, -50, 50, out=F)
    return F, sc

def mlp_infer(F, W):
    keys = sorted(W.keys(), key=lambda k: int(k.split('.')[1]))
    layers = [k for k in keys if k.endswith('weight')]
    h = F
    for i, k in enumerate(layers):
        h = h @ W[k].T
        h += W[k.replace('weight', 'bias')]
        if i < len(layers) - 1:
            t = h * np.float32(0.7071067811865476)
            erf(t, out=t)
            t += np.float32(1.0)
            t *= np.float32(0.5)
            h *= t  # exact GELU, in place
    return h[:, 0]

def infer(F, sc, shape, wpath):
    W = np.load(wpath)
    Ws = {k: np.asarray(W[k], np.float32) for k in W.files}
    Fin = np.ascontiguousarray(F.transpose(1, 2, 3, 0).reshape(-1, F.shape[0]), dtype=np.float32)
    pred = mlp_infer(Fin, Ws).reshape(shape) * sc
    return np.maximum(pred, 0.0)

def solve(obs, psf):
    obs = np.asarray(obs, np.float32); psf = np.asarray(psf, np.float32)
    g, s = estimate_noise(obs)
    x = ew_deconv(obs, psf, g, s)
    est = x  # fallback
    try:
        F, sc = features15(obs, psf, g, s, x)
        est = infer(F, sc, obs.shape, os.path.join(HERE, 'mlp15.npz'))
        if time.monotonic() < DEADLINE - 0.35:
            F2, sc2 = features17(obs, psf, g, s, x)
            est2 = infer(F2, sc2, obs.shape, os.path.join(HERE, 'mlp17.npz'))
            est = 0.5 * (est + est2)
    except Exception:
        pass
    est = np.asarray(est, np.float64)
    if not np.isfinite(est).all():
        est = np.nan_to_num(est, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(est, 0.0).astype(np.float32)

def main():
    t0 = time.monotonic()
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as data:
        obs = data['observed']; psf = data['psf']
    est = solve(obs, psf)
    np.save(outp, est, allow_pickle=False)
    print(f'done in {time.monotonic() - t0:.3f}s', file=sys.stderr)

if __name__ == '__main__':
    main()
