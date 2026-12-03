"""Vectorised library of arbitrary short power/log expansions.

For a case with n levels we enumerate combinations of n-1 basis functions
x**p log(x)**k on a grid of orders p.  All interpolation systems and their
leave-one-out diagnostics are solved together with batched LAPACK calls, so
tens of thousands of candidate extrapolations are cheap.  A scored, weighted
median of the best candidates is returned.
"""
import itertools
import math

import numpy as np

P = [0.25, 1/3, 0.5, 2/3, 0.75, 1.0, 1.25, 4/3, 1.5, 1.75, 2.0, 2.25,
     2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 6.0, 7.0]
TERMS = [(p, k) for p in P for k in (0, 1)]
_TINDEX = {t: i for i, t in enumerate(TERMS)}
_PS = np.array([t[0] for t in TERMS])
_KS = np.array([t[1] for t in TERMS])


def _bsolve(A, b):
    """Batched solve with a tiny diagonal fallback for singular systems."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        n = A.shape[-1]
        return np.linalg.solve(A + 1e-10 * np.eye(n)[None, :, :], b)


def make_combos(n):
    m = n - 1
    out = []
    for c in itertools.combinations(TERMS, m):
        ps = [t[0] for t in c]
        if any(ps[j] > ps[j + 1] for j in range(len(ps) - 1)):
            continue
        if sum(t[1] > 0 for t in c) > max(1, m - 2):
            continue
        out.append(c)
    return out


def features(x, y, combos):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    n = len(x)
    u = x / x[-1]
    L = np.log(u)
    m = n - 1
    N = len(combos)
    idx = np.array([[_TINDEX[t] for t in c] for c in combos])
    pp = _PS[idx]
    kk = _KS[idx]
    with np.errstate(all='ignore'):
        B = np.power(u[None, None, :], pp[:, :, None]) * np.where(
            kk[:, :, None] > 0, L[None, None, :], 1.0)
        A = np.concatenate([np.ones((N, 1, n)), B], axis=1).transpose(0, 2, 1)
        yy = np.broadcast_to(y, (N, n)).copy()
        C = _bsolve(A, yy)
        t = C[:, 0]
        cn = np.linalg.cond(A)
        scale = max(float(np.ptp(y)), 1e-12)
        Ar = A[:, :, :m]
        M = np.einsum('nij,nik->njk', Ar, Ar)
        rhs = np.einsum('nij,ni->nj', Ar, yy)
        C2 = _bsolve(M, rhs)
        t2 = C2[:, 0]
        loo = np.zeros(N)
        e1 = np.zeros(N)
        e2 = np.zeros(N)
        for j in range(n):
            ids = [k for k in range(n) if k != j]
            cj = _bsolve(Ar[:, ids, :], yy[:, ids])
            er = np.abs(np.einsum('ni,ni->n', Ar[:, j, :], cj) - y[j]) / scale
            loo += er / n
            if j == 0:
                e1 = er
            if j == 1:
                e2 = er
    l1 = np.sum(np.abs(C[:, 1:]), axis=1) / scale
    gaps = np.diff(pp, axis=1)
    prior = (np.sum(np.abs(gaps), axis=1) + 0.5 * np.sum(pp, axis=1) / m
             + 1.5 * np.sum(kk > 0, axis=1)
             + 0.6 * np.sum(np.abs(pp - np.round(pp * 2) / 2), axis=1))
    good = (np.isfinite(t) & np.isfinite(cn) & (cn < 1e13) & np.isfinite(t2)
            & np.isfinite(loo) & np.isfinite(l1) & (l1 < 1e8))
    return dict(t=t, cn=cn, loo=loo, e1=e1, e2=e2, stab=np.abs(t - t2) / scale,
                l1=l1, prior=prior, good=good), u, L, y, scale


COMBO_DEFAULT = dict(W_LOO=1.0, W_STAB=1.0, W_E1=0.0, W_E2=0.0, W_L1=0.0,
                     W_PRIOR=0.0, W_COND=0.0, TOPK=100, TEMP=0.02,
                     AGG='wmedian', MAX_EXTRAP=12.0, REFINE=50)


def estimate_from_features(F, combos, u, L, ys, scale, config=None):
    cfg = dict(COMBO_DEFAULT)
    if config:
        cfg.update(config)
    score = (cfg['W_LOO'] * F['loo'] + cfg['W_STAB'] * F['stab']
             + cfg['W_E1'] * F['e1'] + cfg['W_E2'] * F['e2']
             + cfg['W_L1'] * np.log1p(F['l1'])
             + cfg['W_PRIOR'] * F['prior']
             + cfg['W_COND'] * np.log10(np.maximum(F['cn'], 1.0)))
    score = np.where(F['good'], score, 1e30)
    K = min(int(cfg['TOPK']), len(score))
    top = np.argpartition(score, K)[:K]
    top = top[np.argsort(score[top])]
    best = score[top[0]]
    w = np.exp(-(score[top] - best) / max(cfg['TEMP'], 1e-9))
    vals = F['t'][top].copy()
    # refine the leading candidates in extended precision
    try:
        import estimator as EST
        LD = np.longdouble
        ul = np.asarray(u, dtype=LD)
        Ll = np.asarray(L, dtype=LD)
        yl = np.asarray(ys, dtype=LD)
        for q, j in enumerate(top[:int(cfg['REFINE'])]):
            A = EST._columns(ul, Ll, combos[j])
            c = EST._solve(A, yl)
            if c is not None and np.all(np.isfinite(c)):
                vals[q] = float(c[0])
    except Exception:
        pass
    if cfg['AGG'] == 'best':
        z = float(vals[0])
    else:
        o = np.argsort(vals)
        v, ww = vals[o], w[o]
        cw = np.cumsum(ww)
        z = float(v[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(v) - 1)])
    if not math.isfinite(z):
        z = float(ys[0])
    span = max(scale, float(np.max(np.abs(ys))) * 1e-6, 1e-9)
    lo = float(np.min(ys)) - cfg['MAX_EXTRAP'] * span
    hi = float(np.max(ys)) + cfg['MAX_EXTRAP'] * span
    return min(max(z, lo), hi)


def estimate(x, y, config=None):
    combos = make_combos(len(x))
    F, u, L, ys, scale = features(x, y, combos)
    return estimate_from_features(F, combos, u, L, ys, scale, config)


EXT_DEFAULT = dict(W_LOO=0.285, W_STAB=0.0, W_E1=0.0, W_E2=0.0045,
                   W_R2=2.815, W_MONO=0.524, W_QDEV=0.0256, W_CORR=0.0088,
                   W_CMAX=0.0023, W_COND=0.0, W_LOGP=2.89, TOPK=1,
                   MAX_EXTRAP=8.0)


def extended_features(x, y, combos):
    """Features for a structured-information score on arbitrary exponent sets."""
    F, u, L, ys, scale = features(x, y, combos)
    x = np.asarray(x, dtype=float)
    y = np.asarray(ys, dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    n = len(x)
    m = n - 1
    N = len(combos)
    idx = np.array([[_TINDEX[t] for t in c] for c in combos])
    pp = _PS[idx]
    kk = _KS[idx]
    lu = np.log(u)
    with np.errstate(all='ignore'):
        B = np.power(u[None, None, :], pp[:, :, None]) * np.where(
            kk[:, :, None] > 0, lu[None, None, :], 1.0)
        A = np.concatenate([np.ones((N, 1, n)), B], axis=1).transpose(0, 2, 1)
        yy = np.broadcast_to(y, (N, n)).copy()
        C = _bsolve(A, yy)
        Ar = A[:, :, :m]
        M = np.einsum('nij,nik->njk', Ar, Ar)
        rhs = np.einsum('nij,ni->nj', Ar, yy)
        C2 = _bsolve(M, rhs)
        r2 = np.sqrt(np.sum((np.einsum('nij,nj->ni', Ar, C2) - yy) ** 2, axis=1)) / scale
        cmax = np.max(np.abs(C[:, 1:]), axis=1) / scale
        ts = []
        for k in range(1, m + 1):
            Ak = A[:, :, :k + 1]
            Mk = np.einsum('nij,nik->njk', Ak, Ak)
            rk = np.einsum('nij,ni->nj', Ak, yy)
            ck = _bsolve(Mk, rk)
            ts.append(ck[:, 0])
        T = np.stack(ts, axis=1)
        d1 = T[:, m - 2] - T[:, m - 3] if m >= 3 else np.zeros(N)
        d2 = T[:, m - 1] - T[:, m - 2]
        safe1 = np.where(np.abs(d1) > 1e-300, d1, 1.0)
        q = np.where(np.abs(d1) > 1e-300, d2 / safe1, 2.0)
        qc = np.where(np.abs(q) < 0.95, q, 0.5)
        zgeo = T[:, m - 1] + np.where(np.abs(q) < 0.95, d2 * q / (1.0 - qc), 0.0)
        corr = np.abs(zgeo - T[:, m - 1]) / scale
        d0 = T[:, m - 3] - T[:, m - 4] if m >= 4 else d1
        safe0 = np.where(np.abs(d0) > 1e-300, d0, 1.0)
        q0 = np.where(np.abs(d0) > 1e-300, d1 / safe0, 2.0)
        qdev = np.minimum(np.abs(q - q0), 10.0)
        mono = np.maximum(0.0, np.abs(d2) - np.abs(d1)) / scale
        nice = np.where(np.abs(pp - np.round(pp)) < 1e-9, 0.4,
                        np.where(np.abs(pp - np.round(pp * 2) / 2) < 1e-9, 0.15, 0.0))
        gaps = np.diff(pp, axis=1)
        structured = np.sum(np.where(np.abs(gaps - 1) < 1e-9, 0.3,
                                     np.where(np.abs(gaps - 0.5) < 1e-9, 0.2, 0.0)), axis=1)
        logp = (np.sum(nice, axis=1) + structured - 0.5 * np.sum(kk > 0, axis=1)
                - 0.05 * np.sum(np.abs(gaps), axis=1))
    F.update(r2=r2, cmax=cmax, corr=corr, qdev=qdev, mono=mono,
             logp=logp, zgeo=zgeo)
    F['good'] = (F['good'] & np.isfinite(r2) & np.isfinite(cmax)
                 & np.isfinite(logp) & np.isfinite(zgeo))
    return F, u, L, ys, scale


def estimate_ext(x, y, config=None):
    cfg = dict(EXT_DEFAULT)
    if config:
        cfg.update(config)
    combos = make_combos(len(x))
    F, u, L, ys, scale = extended_features(x, y, combos)
    s = (cfg['W_LOO'] * F['loo'] + cfg['W_STAB'] * F['stab']
         + cfg['W_E1'] * F['e1'] + cfg['W_E2'] * F['e2']
         + cfg['W_R2'] * F['r2'] + cfg['W_MONO'] * F['mono']
         + cfg['W_QDEV'] * F['qdev'] + cfg['W_CORR'] * F['corr']
         + cfg['W_CMAX'] * np.log1p(F['cmax'])
         + cfg['W_COND'] * np.log10(np.maximum(F['cn'], 1.0))
         - cfg['W_LOGP'] * F['logp'])
    s = np.where(F['good'], s, 1e30)
    K = min(int(cfg['TOPK']), len(s))
    top = np.argpartition(s, K)[:K]
    top = top[np.argsort(s[top])]
    vals = F['t'][top].copy()
    try:
        import estimator as EST
        LD = np.longdouble
        ul = np.asarray(u, dtype=LD)
        Ll = np.asarray(L, dtype=LD)
        yl = np.asarray(ys, dtype=LD)
        for q, j in enumerate(top[:min(20, K)]):
            A = EST._columns(ul, Ll, combos[j])
            c = EST._solve(A, yl)
            if c is not None and np.all(np.isfinite(c)):
                vals[q] = float(c[0])
    except Exception:
        pass
    z = float(np.median(vals))
    if not math.isfinite(z):
        z = float(ys[0])
    span = max(scale, float(np.max(np.abs(ys))) * 1e-6, 1e-9)
    lo = float(np.min(ys)) - cfg['MAX_EXTRAP'] * span
    hi = float(np.max(ys)) + cfg['MAX_EXTRAP'] * span
    return min(max(z, lo), hi)
