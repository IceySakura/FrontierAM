import numpy as np
from scipy.optimize import brentq, least_squares

BOX = dict(amin=-1.5, amax=1.5, bmin=-1.0, bmax=0.0,
           cmin=-0.4, cmax=0.0, pmin=0.5, pmax=3.0,
           qmin=0.4, qmax=2.0, tmin=-3.0, tmax=3.0)

WIDE = dict(amin=-2.5, amax=2.5, bmin=-2.0, bmax=0.0,
            cmin=-0.8, cmax=0.0, pmin=0.2, pmax=4.0,
            qmin=0.2, qmax=3.0, tmin=-5.0, tmax=5.0)

def _linfit(x, y, p, q):
    n = len(x)
    A = np.stack([np.ones(n), x**p, x**q, x**(q+1.5)], 1)
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return c

def _resid_scalar(x, y, p, q, k):
    n = len(x)
    A = np.stack([np.ones(n), x**p, x**q, x**(q+1.5)], 1)
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return (y - A @ c)[k]

def _theta_derivs(x, y, p, q):
    n = len(x)
    A = np.stack([np.ones(n), x**p, x**q, x**(q+1.5)], 1)
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    logx = np.log(x)
    r = q + 1.5
    dA_p = np.zeros((n, 4)); dA_p[:, 1] = x**p * logx
    dA_q = np.zeros((n, 4)); dA_q[:, 2] = x**q * logx; dA_q[:, 3] = x**r * 1.5 * logx
    Apinv = np.linalg.pinv(A)
    dcp = -Apinv @ (dA_p @ c)
    dcq = -Apinv @ (dA_q @ c)
    dP = np.concatenate([dcp, [1.0, 0.0]])
    dQ = np.concatenate([dcq, [0.0, 1.0]])
    return c, dP, dQ

def _coarea(x, y, p, q):
    c, dP, dQ = _theta_derivs(x, y, p, q)
    t, a, b, cc = c
    logx = np.log(x)
    Jm = np.empty((len(x), 6))
    Jm[:, 0] = 1.0; Jm[:, 1] = x**p; Jm[:, 2] = x**q; Jm[:, 3] = x**(q+1.5)
    Jm[:, 4] = a * x**p * logx
    Jm[:, 5] = b * x**q * logx + cc * x**(q+1.5) * 1.5 * logx
    s = np.linalg.svd(Jm, compute_uv=False)
    v = float(np.prod(s))
    return v

def _wmedian(vals, w):
    vals = np.asarray(vals, float); w = np.asarray(w, float)
    m = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    vals = vals[m]; w = w[m]
    if len(vals) == 0:
        return np.nan
    idx = np.argsort(vals); vals = vals[idx]; w = w[idx]
    cw = np.cumsum(w); cw /= cw[-1]
    return float(np.interp(0.5, cw, vals))

def _solve_batch(x, y, P, Q):
    np_, nq = P.shape; n = len(x)
    xp = x[None, None, :] ** P[:, :, None]
    xq = x[None, None, :] ** Q[:, :, None]
    xr = x[None, None, :] ** (Q[:, :, None] + 1.5)
    M = np.empty((np_, nq, n, 4))
    M[:, :, :, 0] = 1.0; M[:, :, :, 1] = xp; M[:, :, :, 2] = xq; M[:, :, :, 3] = xr
    MtM = np.einsum('pnij,pnik->pnjk', M, M)
    Mty = np.einsum('pnij,i->pnj', M, y)
    try:
        Minv = np.linalg.inv(MtM)
    except np.linalg.LinAlgError:
        Minv = np.linalg.pinv(MtM)
    c = np.einsum('pnjk,pnk->pnj', Minv, Mty)
    r = y[None, None, :] - np.einsum('pnij,pnj->pni', M, c)
    return c, r

def _box_ok(theta, box):
    t, a, b, c, p, q = theta
    return (box['amin'] <= a <= box['amax'] and box['bmin'] <= b <= box['bmax'] and
            box['cmin'] <= c <= box['cmax'] and box['pmin'] <= p <= box['pmax'] and
            box['qmin'] <= q - p <= box['qmax'] and box['tmin'] <= t <= box['tmax'])

def posterior_n5(x, y, box=BOX, dp=0.004, dq=0.004):
    ps = np.arange(box['pmin'], box['pmax'] + 1e-12, dp)
    offs = np.arange(box['qmin'], box['qmax'] + 1e-12, dq)
    P = np.repeat(ps[:, None], len(offs), axis=1); Q = P + offs[None, :]
    c, r = _solve_batch(x, y, P, Q)
    k = int(np.argmax(np.max(np.abs(r.reshape(-1, r.shape[-1])), axis=0)))
    s = r[:, :, k]
    ts = []; ws = []
    for i in range(len(ps)):
        for j in range(len(offs) - 1):
            a0, a1 = s[i, j], s[i, j + 1]
            if np.isfinite(a0) and np.isfinite(a1) and a0 * a1 < 0:
                p = ps[i]
                try:
                    q = brentq(lambda qq: _resid_scalar(x, y, p, qq, k),
                               Q[i, j], Q[i, j + 1], xtol=1e-13)
                except Exception:
                    continue
                th = np.array([*_linfit(x, y, p, q), p, q])
                if not _box_ok(th, box):
                    continue
                try:
                    h = 1e-5
                    sp = (_resid_scalar(x, y, p + h, q, k) - _resid_scalar(x, y, p - h, q, k)) / (2 * h)
                    sq = (_resid_scalar(x, y, p, q + h, k) - _resid_scalar(x, y, p, q - h, k)) / (2 * h)
                    if abs(sq) < 1e-13:
                        continue
                    dqdp = -sp / sq
                    _, dP, dQ = _theta_derivs(x, y, p, q)
                    dth = dP + dQ * dqdp
                    co = _coarea(x, y, p, q)
                    if not np.isfinite(co) or co <= 0:
                        continue
                    w = float(np.linalg.norm(dth)) * dp / co
                    if not np.isfinite(w) or w <= 0:
                        continue
                    ts.append(th[0]); ws.append(w)
                except Exception:
                    continue
    return _wmedian(ts, ws), ts, ws

def posterior_n4(x, y, box=BOX, dp=0.01, dq=0.01):
    ps = np.arange(box['pmin'], box['pmax'] + 1e-12, dp)
    ts = []; ws = []
    for p in ps:
        qs = np.arange(p + box['qmin'], p + box['qmax'] + 1e-12, dq)
        for q in qs:
            try:
                th = np.array([*_linfit(x, y, p, q), p, q])
            except Exception:
                continue
            if not _box_ok(th, box):
                continue
            try:
                _, dP, dQ = _theta_derivs(x, y, p, q)
                G = np.array([[dP @ dP, dP @ dQ], [dP @ dQ, dQ @ dQ]])
                det = np.linalg.det(G)
                if not np.isfinite(det) or det <= 0:
                    continue
                w = float(np.sqrt(det)) * dp * dq / _coarea(x, y, p, q)
                if not np.isfinite(w) or w <= 0:
                    continue
                ts.append(th[0]); ws.append(w)
            except Exception:
                continue
    return _wmedian(ts, ws), ts, ws

def map_fit(x, y, box=BOX):
    def res(v):
        t, a, b, c, p, q = v
        r = t + a * x**p + b * x**q + c * x**(q + 1.5) - y
        return np.concatenate([r / 1e-6, [(p - 1.5), (q - 2.5), a, (b + 0.5) / 0.3, (c + 0.2) / 0.15]])
    v0 = [y[-1], 0.0, -0.5, -0.2, 1.5, 2.5]
    try:
        r = least_squares(res, v0, bounds=([-20, -10, -10, -10, 0.1, 0.2],
                                           [20, 10, 10, 10, 6, 10]),
                          xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=50000)
        return float(r.x[0])
    except Exception:
        return None

def _plausible(est, y):
    if not np.isfinite(est):
        return False
    span = float(np.max(y) - np.min(y)) + 1.0
    return float(np.min(y)) - 10.0 * span <= est <= float(np.max(y)) + 10.0 * span


def _posterior(x, y, box, dp5, dq5, dp4, dq4):
    if len(x) == 5:
        return posterior_n5(x, y, box, dp=dp5, dq=dq5)
    if len(x) == 4:
        return posterior_n4(x, y, box, dp=dp4, dq=dq4)
    return np.nan, [], []


def estimate(x, y, box=BOX):
    x = np.asarray(x, float); y = np.asarray(y, float)
    order = np.argsort(x)[::-1]
    x = x[order]; y = y[order]
    n = len(x)
    est = np.nan
    npts = 0
    try:
        est, ts, ws = _posterior(x, y, box, 0.004, 0.004, 0.01, 0.01)
        npts = len(ts)
    except Exception:
        est = np.nan
    if not _plausible(est, y) or npts < 2:
        try:
            est2, ts2, ws2 = _posterior(x, y, WIDE, 0.006, 0.006, 0.02, 0.02)
            if _plausible(est2, y) and len(ts2) >= 3:
                return float(est2)
        except Exception:
            pass
    if not np.isfinite(est):
        est = map_fit(x, y, box)
    if est is None or not np.isfinite(est) or not _plausible(est, y):
        est = float(y[-1])
    return float(est)
