#!/usr/bin/env python3
"""3D fluorescence deconvolution under a fixed CPU budget.

Stage 1 (classical): noise-adaptive, bias-corrected Tikhonov (bi-Laplacian) inversion with nonnegativity.
  forward model: obs = max(0, Poisson(g*(H x))/g + N(0, sigma^2))
    - g estimated by regressing local high-pass variance on local mean (shot-noise slope)
    - sigma estimated from half-normal statistics in dark regions
    - closed-form regularised solution on a zero-padded FFT grid, 3 passes with clipping-bias correction
Stage 2 (learned): small 3D CNN refiner (numpy inference, weights shipped as .npz) predicting a residual
  correction to the classical estimate from 8 hand-made input channels.
"""
import os, sys, time
import numpy as np
import scipy.fft as sfft
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))

def k2_grid(shape):
    kz, ky = [2*np.sin(np.pi*np.fft.fftfreq(s))**2 for s in shape[:2]]
    kx = 2*np.sin(np.pi*np.fft.rfftfreq(shape[2]))**2
    return kz[:,None,None]+ky[None,:,None]+kx[None,None,:]

class Grid:
    def __init__(s, psf, n, pad):
        s.n=n; s.pad=pad; s.shape=(n+2*pad,)*3
        c = np.array(psf.shape)//2
        P = np.zeros(s.shape); P[:psf.shape[0],:psf.shape[1],:psf.shape[2]] = psf
        P = np.roll(P, -c, axis=(0,1,2))
        s.P = sfft.rfftn(P, workers=1); s.Pc = np.conj(s.P); s.P2 = np.abs(s.P)**2
        s.k2 = k2_grid(s.shape); s.k4 = s.k2*s.k2
    def emb(s, x):
        O = np.zeros(s.shape); p=s.pad; n=s.n
        O[p:p+n,p:p+n,p:p+n] = x; return O
    def crop(s, X):
        p=s.pad; n=s.n; return X[p:p+n,p:p+n,p:p+n]
    def fwd(s, x):
        return s.crop(sfft.irfftn(sfft.rfftn(s.emb(x), workers=1)*s.P, s.shape, workers=1))
    def tikh(s, y, lam):
        Yf = sfft.rfftn(s.emb(y), workers=1)
        return np.maximum(s.crop(sfft.irfftn(s.Pc*Yf/(s.P2+lam*s.k4), s.shape, workers=1)),0)
    def pg_l1(s, y, x0, lam, lam1, n_it):
        rhs = s.Pc*sfft.rfftn(s.emb(y), workers=1)
        Ainv = 1.0/(s.P2 + lam*s.k4)
        x = s.emb(x0)
        for _ in range(n_it):
            X = sfft.rfftn(x, workers=1)
            grad = (s.P2+lam*s.k4)*X - rhs
            x = np.maximum(x - sfft.irfftn(grad*Ainv, s.shape, workers=1) - lam1, 0)
        return s.crop(x)

def bias(c, gain, sig):
    s = np.sqrt(np.maximum(c/gain + sig*sig, 1e-12)); z = c/s
    return c*ndtr(z) + s*np.exp(-0.5*z*z)*0.3989422804014327

def estimate_gain(obs):
    nb = (np.roll(obs,1,0)+np.roll(obs,-1,0)+np.roll(obs,1,1)+np.roll(obs,-1,1)+np.roll(obs,1,2)+np.roll(obs,-1,2))/6
    d = obs - nb; m = nb
    qs = np.percentile(m, [60,75,90])
    xs=[]; ys=[]
    for lo,hi in zip([qs[0],qs[1],qs[2]], [qs[1],qs[2],m.max()]):
        sel=(m>=lo)&(m<=hi)
        if sel.sum()<200: continue
        xs.append(m[sel].mean()); ys.append(np.mean(d[sel]**2)*6/7)
    if len(xs)<2: return 30.0
    A=np.vstack([xs,np.ones(len(xs))]).T; sol=np.linalg.lstsq(A,ys,rcond=None)[0]
    return float(1/max(sol[0],1e-9))

def estimate_sigma_dark(obs):
    k = np.ones(5)/5; sm = obs.copy()
    for ax in range(3):
        sm = np.apply_along_axis(lambda m: np.convolve(m, k, 'same'), ax, sm)
    dark = sm < np.percentile(sm, 25)
    r = obs[dark]; nz = r[r>0]
    return float(np.median(nz)/0.6745) if nz.size>50 else 0.02

def classical(obs, psf, n_outer=3, lam_scale=1.0, extras=True):
    n = obs.shape[0]; pr = (np.array(psf.shape)//2).max(); pad = max(int(pr), 4)
    g = Grid(psf, n, pad)
    gain = estimate_gain(obs); sig = estimate_sigma_dark(obs)
    y = obs.copy(); x=None; lam=None
    for _ in range(n_outer):
        nv = sig**2 + max(y.mean(),0)/gain
        sp = max(np.mean(y**2), 1e-12)
        lam = lam_scale * nv/sp * 0.3
        x = g.tikh(y, lam)
        c = g.fwd(x)
        y = np.maximum(obs - bias(c, gain, sig) + c, 0)
    ex = dict(gain=gain, sig=sig, lam=lam, grid=g, y=y)
    if extras:
        ex['x_low'] = g.tikh(y, lam*0.25)
        ex['x_l1'] = g.pg_l1(y, x, lam, 0.005, 10)
    return x, ex

# ---------------- learned refiner (numpy inference) ----------------
def conv3d_relu(f, W, b):
    # W: (Cout, 27, Cin) with kernel offsets ordered (dz,dy,dx); f: (Z,Y,X,Cin) float32
    Z,Y,X,Cin = f.shape
    fp = np.zeros((Z+2,Y+2,X+2,Cin), np.float32); fp[1:-1,1:-1,1:-1] = f
    s = fp.strides
    cols = np.lib.stride_tricks.as_strided(fp, shape=(Z,Y,X,3,3,3,Cin), strides=(s[0],s[1],s[2],s[0],s[1],s[2],s[3]))
    cols = np.ascontiguousarray(cols).reshape(Z*Y*X, 27*Cin)
    out = (cols @ W.reshape(W.shape[0], -1).T + b).reshape(Z,Y,X,-1)
    np.maximum(out, 0, out=out)
    return out

def load_refiner(path):
    d = np.load(path)
    params = []; i = 0
    while f'net.{i}.weight' in d.files:
        params.append((d[f'net.{i}.weight'], d[f'net.{i}.bias'])); i += 2
    return params

def features(x, y, grid, scale, gain, sig, lam, psf_w, ex=None, n_in=10):
    from scipy import ndimage
    c = grid.fwd(x)
    gx, gy, gz = np.gradient(x)
    e2 = ndimage.uniform_filter(x*x, 3)
    feats = [x/scale, y/scale, c/scale,
             np.sqrt(gx*gx+gy*gy+gz*gz)/scale,
             e2/(scale*scale),
             np.full_like(x, sig/scale),
             np.full_like(x, np.sqrt(lam)),
             np.full_like(x, psf_w)]
    if n_in > 8:
        x_low = ex['x_low'] if (ex and 'x_low' in ex) else x
        x_l1 = ex['x_l1'] if (ex and 'x_l1' in ex) else x
        feats += [x_low/scale, x_l1/scale]
    return np.stack(feats, axis=-1).astype(np.float32)

def psf_width(psf):
    zz,yy,xx = np.meshgrid(*[np.arange(s) for s in psf.shape], indexing='ij')
    m = psf.sum(); c = [(psf*a).sum()/m for a in (zz,yy,xx)]
    v = (psf*((zz-c[0])**2+(yy-c[1])**2+(xx-c[2])**2)).sum()/m
    return float(np.sqrt(v))

def refine(F, params):
    h = F
    for i in range(len(params)-1):
        h = conv3d_relu(h, *params[i])
    W, b = params[-1]
    return (h @ W.T + b)[..., 0]

TTA_MODES = None
def tta_modes():
    global TTA_MODES
    if TTA_MODES is None:
        modes = [((0,1,2),(0,0,0)), ((0,1,2),(1,0,0)), ((0,1,2),(0,1,1)), ((2,1,0),(0,0,1))]
        TTA_MODES = [(np.array(p), np.array(f)) for p,f in modes]
    return TTA_MODES

def time_left(t_start):
    """Seconds until the hard deadline, from DECONV_DEADLINE_MONOTONIC if supplied (relative to time.monotonic()),
    else from a conservative 1.15 s budget measured from t_start (process launch)."""
    dl = os.environ.get('DECONV_DEADLINE_MONOTONIC')
    if dl:
        try: return float(dl) - time.monotonic()
        except Exception: pass
    return 1.15 - (time.monotonic() - (t_start if t_start is not None else time.monotonic()))

def solve(obs, psf, t_start=None):
    obs = obs.astype(np.float64); psf = psf.astype(np.float64)
    wpath = os.path.join(HERE, 'refiner.npz')
    n_in = 10
    if os.path.exists(wpath):
        try: n_in = int(np.load(wpath)['net.0.weight'].shape[2])
        except Exception: n_in = 10
    x, ex = classical(obs, psf, extras=(n_in > 8))
    if not os.path.exists(wpath):
        return np.maximum(x, 0).astype(np.float32)
    try:
        params = load_refiner(wpath)
        sc = max(float(np.percentile(obs, 99.5)), 1e-6)
        F = features(x, obs, ex['grid'], sc, ex['gain'], ex['sig'], ex['lam'], psf_width(psf), ex, n_in)
        acc = np.zeros_like(x); n_done = 0
        for perm, flips in tta_modes():
            # only start another pass if there is comfortable time left (one pass ~0.15-0.25 s + output write)
            if n_done > 0 and time_left(t_start) < 0.40:
                break
            f = np.transpose(F, list(perm)+[3])
            for ax in range(3):
                if flips[ax]: f = np.flip(f, axis=ax)
            r = refine(np.ascontiguousarray(f), params)
            if not np.isfinite(r).all(): break
            for ax in range(3):
                if flips[ax]: r = np.flip(r, axis=ax)
            r = np.transpose(r, np.argsort(perm))
            acc += r; n_done += 1
        if n_done > 0:
            xr = np.maximum(x + sc*acc/n_done, 0)
            if np.isfinite(xr).all(): x = xr
    except Exception as e:
        print('[solution] refiner failed:', e, file=sys.stderr)
    return np.maximum(x, 0).astype(np.float32)

def main():
    t0 = time.monotonic()
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as d:
        obs = np.asarray(d['observed']); psf = np.asarray(d['psf'])
    x = solve(obs, psf, t_start=t0)
    np.save(outp, x)
    print(f'[solution] {time.monotonic()-t0:.3f}s', file=sys.stderr)

if __name__ == '__main__':
    main()
