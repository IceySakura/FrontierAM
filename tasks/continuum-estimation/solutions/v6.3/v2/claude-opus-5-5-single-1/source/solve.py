"""Continuum (h -> 0) estimation from 4-5 levels.

Method: Bayesian model selection over families of asymptotic error expansions
y(x) = L + sum_k c_k x^{e_k} (log x)^{m_k}.  Each family (arithmetic exponent
sequences, log-factor sequences, mixtures with integer sequences, two free
leading exponents) is scored by its REML marginal likelihood under a Gaussian
prior on the coefficients whose variance decays with the exponent (rate r).
Exponents are scanned on a grid and refined; "nice" exponents (integers and
half-integers) are tried exactly and free exponents pay a fixed penalty.
The best model's leading terms are then fitted exactly to give the limit.
"""
import json, math, os, sys, time

T0 = time.time()
BUDGET = 25.0          # seconds of search before falling back to best-so-far

def write(path, est):
    try:
        est = float(est)
    except Exception:
        est = 0.0
    if not math.isfinite(est):
        est = 0.0
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(json.dumps({'estimate': est}, allow_nan=False))
    os.replace(tmp, path)

def simple(x, y):
    """Two-finest-level first-order Richardson (fallback)."""
    pts = sorted(zip(x, y))
    if len(pts) == 1:
        return pts[0][1]
    (x1, y1), (x2, y2) = pts[0], pts[1]
    r = (x2 * y1 - x1 * y2) / (x2 - x1)
    return r if math.isfinite(r) else y1

import numpy as np
from scipy.optimize import minimize_scalar, minimize

LOG_S2 = np.linspace(-60, 40, 201)
S2G = np.exp(LOG_S2)[:, None]
NICE = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
RS = (0.01, 0.03, 0.1, 0.3, 1.0)
B_FREE, B_FREE2 = 8.0, 4.0

class Case:
    def __init__(self, x, y, eta_rel=1e-14):
        o = np.argsort(x); x = np.asarray(x, float)[o]; y = np.asarray(y, float)[o]
        self.x, self.y, self.n = x, y, len(x)
        self.xs = x / x.max(); self.lx = np.log(self.xs)
        self.ysc = float(np.max(np.abs(y - y.mean()))) or 1.0
        self.yn = (y - y[0]) / self.ysc
        self.eta2 = (eta_rel * max(1.0, float(np.max(np.abs(y)))) / self.ysc) ** 2 + 1e-300
        n = self.n
        Qf, _ = np.linalg.qr(np.column_stack([np.ones(n), np.eye(n)[:, :n - 1]]))
        self.Q = Qf[:, 1:]; self.z = self.Q.T @ self.yn

    def ll(self, ex, r, want_L=False):
        Phi = np.column_stack([self.xs ** e * (self.lx ** m) for e, m in ex])
        e = np.array([t[0] for t in ex]); D = r ** (2 * (e - e.min()))
        K = (Phi * D) @ Phi.T
        M = self.Q.T @ K @ self.Q
        lam, U = np.linalg.eigh(M); lam = np.maximum(lam, 0)
        w2 = (U.T @ self.z) ** 2
        V = S2G * lam[None, :] + self.eta2
        ll = -0.5 * np.sum(np.log(V) + w2[None, :] / V, axis=1)
        j = int(np.argmax(ll))
        if not want_L:
            return float(ll[j])
        m = min(len(ex), self.n - 1)
        A = np.column_stack([np.ones(self.n), Phi[:, :m]])
        cf = np.linalg.lstsq(A, self.yn, rcond=1e-14)[0]
        return float(ll[j]), float(cf[0] * self.ysc + self.y[0])

def ar(d, K): return lambda p: [(p + k * d, 0) for k in range(K)]
def logf(K): return lambda p: [(p + k // 2, 1 - k % 2) for k in range(K)]
def log1(K): return lambda p: [(p, 1)] + [(p + k, 0) for k in range(K - 1)]
def mix(q, dq, K): return lambda p: sorted(set([(p + k, 0) for k in range(6)] + [(q + k * dq, 0) for k in range(6)]))[:K]
FAMS = [
    ('ar1', ar(1, 8)), ('ar2', ar(2, 8)), ('log', logf(10)), ('log1', log1(8)),
    ('ar1s', ar(1, 3)), ('ar2s', ar(2, 3)), ('logs', logf(3)), ('log1s', log1(3)),
    ('mix1_1', mix(1.0, 1.0, 10)), ('mix2_2', mix(2.0, 2.0, 10)), ('mix1_2', mix(1.0, 2.0, 10)), ('mix2_1', mix(2.0, 1.0, 10)),
]
NICEFAMS = ('ar1', 'ar2', 'log', 'log1', 'ar1s', 'ar2s', 'logs', 'log1s')

def gp_estimate(x, y):
    c = Case(x, y)
    pgrid = np.round(np.arange(0.1, 6.001, 0.1), 3)
    best = [-np.inf, None]
    def add(ex, r, pen):
        try:
            llv, L = c.ll(ex, r, want_L=True)
            if math.isfinite(llv) and math.isfinite(L) and llv - pen > best[0]:
                best[0] = llv - pen; best[1] = L
        except Exception:
            pass
    def safe_ll(ex, r):
        try:
            v = c.ll(ex, r)
            return v if math.isfinite(v) else -np.inf
        except Exception:
            return -np.inf
    for fname, fam in FAMS:
        for r in RS:
            if time.time() - T0 > BUDGET and best[1] is not None:
                return best[1]
            if fname in NICEFAMS:
                for p in NICE:
                    add(fam(p), r, 0.0)
            lls = np.array([safe_ll(fam(p), r) for p in pgrid])
            j = int(np.argmax(lls)); p0 = float(pgrid[j])
            if not math.isfinite(lls[j]):
                continue
            try:
                sol = minimize_scalar(lambda p: -safe_ll(fam(p), r), bounds=(max(0.01, p0 - 0.1), p0 + 0.1),
                                      method='bounded', options={'xatol': 1e-7})
                if math.isfinite(sol.fun) and -sol.fun >= lls[j]:
                    p0 = float(sol.x)
            except Exception:
                pass
            add(fam(p0), r, B_FREE)
    tw = lambda p, q: sorted([(p + k, 0) for k in range(5)] + [(q + k, 0) for k in range(5)])
    g = np.arange(0.2, 6.01, 0.2)
    for r in (0.03, 0.1, 0.3):
        if time.time() - T0 > BUDGET and best[1] is not None:
            return best[1]
        bb = (-np.inf, None)
        for p in g:
            for q in g[(g > p + 0.05) & (g < p + 0.999)]:
                v = safe_ll(tw(p, q), r)
                if v > bb[0]:
                    bb = (v, (float(p), float(q)))
        if bb[1] is None:
            continue
        pq = bb[1]
        try:
            sol = minimize(lambda v: -safe_ll(tw(v[0], v[1]), r) if 0.01 < v[0] < v[1] - 1e-3 < 12 else np.inf,
                           np.array(pq), method='Nelder-Mead',
                           options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': 300})
            if math.isfinite(sol.fun) and -sol.fun >= bb[0]:
                pq = (float(sol.x[0]), float(sol.x[1]))
        except Exception:
            pass
        add(tw(pq[0], pq[1]), r, B_FREE2)
    return best[1]

def estimate(x, y):
    if len(x) > 10:       # not expected; keep the ten finest levels
        pts = sorted(zip(x, y))[:10]
        x = [a for a, b in pts]; y = [b for a, b in pts]
    n = len(x)
    if n < 4:
        return simple(x, y)
    yr = max(y) - min(y)
    if yr == 0:
        return y[0]
    est = gp_estimate(x, y)
    if est is None or not math.isfinite(est):
        return simple(x, y)
    # sanity: absurd extrapolations fall back to the simple estimate
    yf = min(zip(x, y))[1]
    if abs(est - yf) > 1e3 * yr:
        return simple(x, y)
    return est

def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else '/workspace/inputs/input.json'
    out = sys.argv[2] if len(sys.argv) > 2 else '/workspace/result/output.json'
    est = 0.0
    x = y = None
    try:
        with open(inp) as f:
            d = json.load(f)
        x = [float(v) for v in d['x']]; y = [float(v) for v in d['y']]
        m = min(len(x), len(y))
        pts = [(a, b) for a, b in zip(x[:m], y[:m]) if math.isfinite(a) and math.isfinite(b) and a > 0]
        x = [a for a, b in pts]; y = [b for a, b in pts]
        est = y[min(range(len(x)), key=lambda i: x[i])] if x else 0.0
        write(out, est)          # provisional answer in case anything below fails
        try:
            est = simple(x, y)
        except Exception:
            pass
        write(out, est)
        e2 = estimate(x, y)
        if e2 is not None and math.isfinite(e2):
            est = e2
    except Exception:
        pass
    write(out, est)

if __name__ == '__main__':
    main()
