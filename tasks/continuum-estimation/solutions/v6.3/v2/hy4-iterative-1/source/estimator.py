"""Continuum-limit estimation from a few positive discretization levels.

y(x) is modelled as a smooth asymptotic expansion at x=0.  A large library of
short, ordered bases  x^p log(x)^k  is fitted to the data in extended
precision.  For each base we compute the exact interpolating intercept, the
sequence of lower-order intercepts (and its Aitken/geometric limit), and a
number of diagnostics (leave-one-out prediction, extrapolation to the finest
level, coefficient sizes, conditioning).  A weighted robust aggregate of the
best-scoring extrapolations is returned.
"""
import json
import math
import os
import sys

import numpy as np

LD = np.longdouble


def _solve(A, b):
    A = np.array(A, dtype=LD, copy=True)
    b = np.array(b, dtype=LD, copy=True)
    n = b.shape[0]
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        piv = A[k, k]
        if not np.isfinite(piv) or piv == 0:
            return None
        for i in range(k + 1, n):
            f = A[i, k] / piv
            if f != 0:
                A[i, k:] -= f * A[k, k:]
                b[i] -= f * b[k]
    c = np.zeros(n, dtype=LD)
    for k in range(n - 1, -1, -1):
        c[k] = (b[k] - np.dot(A[k, k + 1:], c[k + 1:])) / A[k, k]
    return c


def _qr_lstsq(A, b):
    A = np.array(A, dtype=LD, copy=True)
    b = np.array(b, dtype=LD, copy=True)
    n, m = A.shape
    Q = np.zeros((n, m), dtype=LD)
    R = np.zeros((m, m), dtype=LD)
    for j in range(m):
        v = A[:, j].copy()
        for _ in range(2):
            for i in range(j):
                d = np.dot(Q[:, i], v)
                v -= d * Q[:, i]
                R[i, j] += d
        nrm = np.sqrt(np.dot(v, v))
        if not np.isfinite(nrm) or nrm == 0:
            return None, None
        R[j, j] = nrm
        Q[:, j] = v / nrm
    qb = Q.T @ b
    c = np.zeros(m, dtype=LD)
    for k in range(m - 1, -1, -1):
        c[k] = (qb[k] - np.dot(R[k, k + 1:], c[k + 1:])) / R[k, k]
    return c, b - A @ c


def _columns(u, L, seq):
    cols = [np.ones(len(u), dtype=LD)]
    for p, k in seq:
        v = np.power(u, LD(p))
        if k:
            v = v * np.power(L, int(k))
        cols.append(v)
    return np.column_stack(cols)


PGRID = sorted(set(
    [0.25, 1/3, 0.5, 2/3, 0.75, 5/6, 1.0, 7/6, 1.25, 4/3, 1.5, 5/3, 1.75,
     2.0, 2.25, 2.5, 8/3, 2.75, 3.0, 3.25, 3.5, 11/3, 3.75, 4.0, 4.25, 4.5,
     4.75, 5.0, 5.5, 6.0, 7.0, 8.0]
    + [0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875, 2.125, 2.375,
       2.625, 2.875, 3.125, 3.375, 3.625, 3.875, 4.125, 4.375, 4.625]
))


FINE_EXTRA = sorted(set(list(np.arange(0.25, 6.0001, 0.0625))
                         + [1/3, 2/3, 4/3, 5/3, 8/3, 11/3]))


def sequences(n, fine=False):
    m = n - 1
    grid = FINE_EXTRA if fine else PGRID
    for p in grid:
        for step_name, d in (('s1', 1.0), ('sh', 0.5), ('s2', 2.0), ('sg', None)):
            if d is None:
                exps = [p * (k + 1) for k in range(m)]
            else:
                exps = [p + d * k for k in range(m)]
            if min(exps) <= 0 or max(exps) > 24:
                continue
            variants = []
            variants.append(('plain', [(q, 0) for q in exps], 1.0))
            v = []
            for q in exps:
                v.append((q, 0))
                if len(v) < m:
                    v.append((q, 1))
            variants.append(('logeach', v[:m], 0.55))
            v = [(p, 0), (p, 1)] + [(q, 0) for q in exps[1:]]
            variants.append(('loglead', v[:m], 0.55))
            v = [(p, 0), (p, 1), (p, 2)] + [(q, 0) for q in exps[1:]]
            variants.append(('logpow', v[:m], 0.32))
            v = []
            for q in exps:
                if len(v) < m:
                    v.append((q, 1))
                if len(v) < m:
                    v.append((q, 0))
            variants.append(('logfirst', v[:m], 0.35))
            pw = 1.0
            if abs(p - round(p)) < 1e-9:
                pw *= 1.5
            elif abs(p - round(p * 2) / 2) < 1e-9:
                pw *= 1.15
            if p > 5:
                pw *= 0.6
            if p < 0.4:
                pw *= 0.7
            if step_name == 'sh':
                pw *= 0.85
            elif step_name == 's2':
                pw *= 0.6
            elif step_name == 'sg':
                pw *= 0.5
            for vn, seq, vw in variants:
                if len(seq) == m:
                    yield (step_name + '_' + vn, pw * vw, p, seq)


def _aitken(s):
    a, b, c = s[-3], s[-2], s[-1]
    d1, d2 = b - a, c - b
    dd = d2 - d1
    if dd == 0 or not math.isfinite(dd):
        return c
    return c - d2 * d2 / dd


def _geom(s):
    d1, d2 = s[-2] - s[-3], s[-1] - s[-2]
    if d1 == 0 or not math.isfinite(d1):
        return s[-1]
    q = d2 / d1
    if not math.isfinite(q) or abs(q) >= 0.95:
        return s[-1]
    return s[-1] + d2 * q / (1.0 - q)


DEFAULT = dict(
    W_LOO=1.0, W_STAB=1.0, W_E1=0.0, W_COND=0.02, W_PRIOR=0.02,
    W_CORR=0.0, W_CMAX=0.0, W_R3=0.0, W_QDEV=0.0,
    TEMP=0.02, TOPK=40, AGG='wmedian', EST='t', MAX_EXTRAP=8.0,
    W_E2=0.0, W_RES2=0.0, W_MONO=0.0, W_RLOW=0.0, W_RFIRST=0.0,
)


def _candidates(x, y, fine=False, res_alpha=0.0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    n = len(x)
    u = np.asarray(x, dtype=LD) / LD(x[-1])
    L = np.log(u)
    yl = np.asarray(y, dtype=LD)
    scale = float(np.ptp(y))
    if scale <= 0:
        scale = max(1e-12, float(np.max(np.abs(y))) * 1e-8, 1e-12)
    m = n - 1
    if res_alpha:
        w = (x[-1] / x) ** res_alpha
        w = w / np.mean(w)
        sw = np.sqrt(np.asarray(w, dtype=LD))
    else:
        sw = None
    out = []
    for name, prior, p, seq in sequences(n, fine):
        A = _columns(u, L, seq)
        c = _solve(A, yl)
        if c is None or not np.all(np.isfinite(c)):
            continue
        t = float(c[0])
        cn = float(np.linalg.cond(np.asarray(A, dtype=float)))
        if not math.isfinite(cn) or cn > 1e15:
            continue
        # sequence of lower-order intercepts
        ts = []
        res = []
        for mm in range(1, m + 1):
            if sw is not None:
                cm, rm = _qr_lstsq(A[:, :mm + 1] * sw[:, None], yl * sw)
            else:
                cm, rm = _qr_lstsq(A[:, :mm + 1], yl)
            if cm is None:
                break
            ts.append(float(cm[0]))
            res.append(float(np.sqrt(np.dot(rm, rm))) / scale)
        if len(ts) != m:
            continue
        r2 = res[m - 2] if m >= 2 else res[0]
        rlow = res[m - 3] if m >= 3 else res[0]
        rfirst = res[0]
        zait = _aitken(ts)
        zgeo = _geom(ts)
        # leave-one-out with reduced model
        A2 = A[:, :m]
        errs = []
        ok = True
        for j in range(n):
            idx = [i for i in range(n) if i != j]
            cj = _solve(A2[idx, :], yl[idx])
            if cj is None or not np.all(np.isfinite(cj)):
                ok = False
                break
            errs.append(abs(float(np.dot(A2[j, :], cj) - yl[j])) / scale)
        if not ok:
            continue
        loo = sum(errs) / n
        e1, e2 = errs[0], errs[1]
        t2 = ts[-2]
        stab = abs(t - t2) / scale
        corr = abs(zgeo - t) / scale
        cmax = float(np.max(np.abs(c[1:]))) / scale
        # geometric consistency of the last differences
        if m >= 3:
            d1 = ts[-2] - ts[-3]
            d2 = ts[-1] - ts[-2]
            q = d2 / d1 if d1 != 0 else 0.0
            d0 = ts[-3] - ts[-4] if m >= 4 else d1
            q0 = d1 / d0 if d0 != 0 else 0.0
            qdev = abs(q - q0) if math.isfinite(q) and math.isfinite(q0) else 1e3
            mono = max(0.0, abs(d2) - abs(d1)) / scale
        else:
            q = 0.0
            qdev = 0.0
            mono = 0.0
        out.append(dict(name=name, p=p, prior=prior, seq=seq, t=t, t2=t2,
                        zait=zait, zgeo=zgeo, loo=loo, e1=e1, e2=e2,
                        stab=stab, corr=corr, cmax=cmax, cn=cn, r2=r2,
                        q=q, qdev=qdev, mono=mono, ts=ts,
                        rlow=rlow, rfirst=rfirst))
    return out, x, y, scale


def _score(d, cfg):
    s = (cfg['W_LOO'] * d['loo'] + cfg['W_STAB'] * d['stab']
         + cfg['W_E1'] * d['e1'] + cfg['W_E2'] * d['e2']
         + cfg['W_COND'] * math.log10(max(d['cn'], 1.0))
         + cfg['W_CORR'] * d['corr'] + cfg['W_CMAX'] * math.log1p(d['cmax'])
         + cfg['W_R3'] * d['r2'] + cfg['W_QDEV'] * min(d['qdev'], 10.0)
         + cfg['W_MONO'] * d['mono'] + cfg['W_RES2'] * d['r2']
         + cfg['W_RLOW'] * d['rlow'] + cfg['W_RFIRST'] * d['rfirst'])
    s -= cfg['W_PRIOR'] * math.log(max(d['prior'], 1e-6))
    return s


def estimate_from_cands(cands, xs, ys, scale, cfg=None):
    cfg = dict(DEFAULT) if cfg is None else dict(DEFAULT, **cfg)
    allowed = cfg.get('ALLOWED_P')
    if allowed:
        cands = [d for d in cands
                 if any(abs(d['p'] - a) < 1e-9 for a in allowed)]
        if not cands:
            return float(ys[0])
    for key, limit in (('stab', cfg.get('MAX_STAB')),
                       ('cmax', cfg.get('MAX_CMAX')),
                       ('cn', cfg.get('MAX_COND')),
                       ('e1', cfg.get('MAX_E1')),
                       ('e2', cfg.get('MAX_E2')),
                       ('loo', cfg.get('MAX_LOO')),
                       ('qdev', cfg.get('MAX_QDEV'))):
        if limit:
            f = [d for d in cands if d[key] < limit]
            if f:
                cands = f
    for d in cands:
        d['score'] = _score(d, cfg)
    cands.sort(key=lambda d: d['score'])
    best = cands[0]['score']
    if cfg.get('FAMILY_ENS'):
        groups = {}
        for d in cands:
            g = d['name']
            if g not in groups or d['score'] < groups[g]['score']:
                groups[g] = d
        top = sorted(groups.values(), key=lambda d: d['score'])
        K = len(top)
    else:
        K = min(int(cfg['TOPK']), len(cands))
        top = cands[:K]
    ws = np.array([math.exp(-(d['score'] - best) / max(cfg['TEMP'], 1e-9))
                   for d in top])
    est_key = cfg['EST']
    if est_key == 'mix':
        vals = np.array([0.5 * (d['t'] + d['zgeo']) for d in top])
    else:
        vals = np.array([d[est_key] for d in top])
    good = np.isfinite(vals)
    vals, ws = vals[good], ws[good]
    agg = cfg['AGG']
    if agg == 'best':
        z = float(vals[0])
    elif agg == 'wmean':
        z = float(np.dot(ws, vals) / np.sum(ws))
    else:
        order = np.argsort(vals)
        vv, ww = vals[order], ws[order]
        cw = np.cumsum(ww)
        j = int(np.searchsorted(cw, 0.5 * cw[-1]))
        z = float(vv[min(j, len(vv) - 1)])
    if not math.isfinite(z):
        z = float(ys[0])
    span = max(scale, float(np.max(np.abs(ys))) * 1e-6, 1e-9)
    lo = float(np.min(ys)) - cfg['MAX_EXTRAP'] * span
    hi = float(np.max(ys)) + cfg['MAX_EXTRAP'] * span
    z = min(max(z, lo), hi)
    return z


def estimate(x, y, config=None, details=False):
    cfg0 = dict(DEFAULT)
    if config:
        cfg0.update(config)
    cands, xs, ys, scale = _candidates(x, y, cfg0.get('FINE', False),
                                      cfg0.get('RES_ALPHA', 0.0))
    if not cands:
        return float(np.asarray(y)[np.argmin(np.asarray(x))])
    z = estimate_from_cands(cands, xs, ys, scale, config)
    if details:
        return z, cands
    return z


def _config():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')) as f:
            return dict(DEFAULT, **json.load(f))
    except Exception:
        return dict(DEFAULT)


def _finalize(vals, weights, xs, ys, scale, cfg):
    vals = np.asarray(vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    good = np.isfinite(vals)
    vals, weights = vals[good], weights[good]
    if len(vals) == 0:
        return float(ys[0])
    mix = cfg.get('MIX', 'median')
    if mix == 'mean':
        z = float(np.dot(weights, vals) / np.sum(weights))
    elif mix == 'first':
        z = float(vals[0])
    else:
        o = np.argsort(vals)
        v, w = vals[o], weights[o]
        if mix == 'median':
            z = float(np.median(v))
        else:
            cw = np.cumsum(w)
            z = float(v[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(v) - 1)])
    span = max(scale, float(np.max(np.abs(ys))) * 1e-6, 1e-9)
    lo = float(np.min(ys)) - cfg.get('MAX_EXTRAP', 12.0) * span
    hi = float(np.max(ys)) + cfg.get('MAX_EXTRAP', 12.0) * span
    return min(max(z, lo), hi)


def estimate_multi(x, y, cfg):
    variants = cfg.get('VARIANTS')
    if not variants:
        return estimate(x, y, cfg)
    import combo
    vals, weights = [], []
    sc = None
    cf = None
    for v in variants:
        typ = v.get('type', 'struct')
        if typ == 'struct':
            if sc is None:
                sc = _candidates(x, y, cfg.get('FINE', False),
                                 cfg.get('RES_ALPHA', 0.0))
            cands, xs, ys, scale = sc
            vals.append(estimate_from_cands(cands, xs, ys, scale, v.get('config')))
        elif typ == 'combo2':
            vals.append(combo.estimate_ext(x, y, v.get('config')))
        else:
            if cf is None:
                combos = combo.make_combos(len(x))
                cf = combo.features(x, y, combos) + (combos,)
            F, u, L, ys, scale, combos = cf
            vals.append(combo.estimate_from_features(F, combos, u, L, ys, scale,
                                                     v.get('config')))
        weights.append(v.get('weight', 1.0))
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    scale = max(float(np.ptp(ys)), 1e-12)
    return _finalize(vals, weights, xs, ys, scale, cfg)


def main():
    inp_path = sys.argv[1] if len(sys.argv) > 1 else '/workspace/inputs/input.json'
    out_path = sys.argv[2] if len(sys.argv) > 2 else '/workspace/result/output.json'
    z = 0.0
    data = None
    try:
        with open(inp_path) as f:
            data = json.load(f)
        cfg = _config()
        z = estimate_multi(data['x'], data['y'], cfg)
        if not math.isfinite(z):
            raise ValueError('non-finite estimate')
    except Exception:
        # Always produce a valid answer, even on unexpected numerical trouble.
        try:
            xx = np.asarray(data['x'], dtype=float)
            yy = np.asarray(data['y'], dtype=float)
            z = float(yy[int(np.argmin(xx))])
        except Exception:
            z = 0.0
        if not math.isfinite(z):
            z = 0.0
    try:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump({'estimate': float(z)}, f, allow_nan=False)
    except Exception:
        try:
            with open('/workspace/result/output.json', 'w') as f:
                json.dump({'estimate': 0.0}, f)
        except Exception:
            pass


if __name__ == '__main__':
    main()
