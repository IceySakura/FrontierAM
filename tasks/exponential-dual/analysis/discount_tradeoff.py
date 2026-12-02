"""Worst-case ratio ||e^{-tA}b - lan_k|| / min_{deg p<k-c} ||e^{-tA}b - p(A)b|| over small diagonal instances,
||A|| = 1, t = z, for degree discounts c = 0, 1, 2. Adversarial Nelder-Mead in float64, maximizers rechecked in mpmath.

Usage: discount_tradeoff.py [SEED]   (mpmath, numpy, scipy; about 14 minutes on one core, run under
scripts/ops/with_lease.py --pin); writes discount_tradeoff.json beside this file. The 12-02 run used SEED 1."""

import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
GUARD = 1e-9


def lanczos(lam, b, k):
    Q = np.zeros((len(lam), k))
    Q[:, 0] = b / np.linalg.norm(b)
    for j in range(1, k):
        w = lam * Q[:, j - 1]
        for _ in range(2):
            w -= Q[:, :j] @ (Q[:, :j].T @ w)
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            return None
        Q[:, j] = w / nw
    return Q


def ratio(lam, b, t, k, c):
    Q = lanczos(lam, b, k)
    if Q is None:
        return 0.0
    f = np.exp(-t * lam) * b
    th, V = np.linalg.eigh(Q.T @ (lam[:, None] * Q))
    err = np.linalg.norm(f - Q @ (V @ (np.exp(-t * th) * (V.T @ (Q.T @ b)))))
    j = k - c
    E = np.linalg.norm(f) if j <= 0 else np.linalg.norm(f - Q[:, :j] @ (Q[:, :j].T @ f))
    return 0.0 if E < GUARD * np.linalg.norm(b) else err / E


def unpack(x, n):
    lam = np.concatenate([[1.0], 1 / (1 + np.exp(-x[:n - 1]))])
    b = np.exp(np.clip(x[n - 1:], -30, 30))
    return lam, b


def mp_ratio(lam, b, t, k, c):
    mp.mp.dps = 60
    lam = [mp.mpf(float(v)) for v in lam]
    b = [mp.mpf(float(v)) for v in b]
    n = len(lam)
    nb = mp.sqrt(sum(v * v for v in b))
    Q = [[v / nb for v in b]]
    for j in range(1, k):
        w = [lam[i] * Q[-1][i] for i in range(n)]
        for _ in range(2):
            for q in Q:
                d = sum(w[i] * q[i] for i in range(n))
                w = [w[i] - d * q[i] for i in range(n)]
        nw = mp.sqrt(sum(v * v for v in w))
        Q.append([v / nw for v in w])
    T = mp.matrix(k, k)
    for a in range(k):
        for bb in range(k):
            T[a, bb] = sum(Q[a][i] * lam[i] * Q[bb][i] for i in range(n))
    th, V = mp.eigsy(T)
    f = [mp.e ** (-t * lam[i]) * b[i] for i in range(n)]
    qb = [sum(Q[a][i] * b[i] for i in range(n)) for a in range(k)]
    y = [sum(V[a, m] * mp.e ** (-t * th[m]) * sum(V[bb, m] * qb[bb] for bb in range(k)) for m in range(k)) for a in range(k)]
    lan = [sum(Q[a][i] * y[a] for a in range(k)) for i in range(n)]
    err = mp.sqrt(sum((f[i] - lan[i]) ** 2 for i in range(n)))
    j = k - c
    if j <= 0:
        E = mp.sqrt(sum(v * v for v in f))
    else:
        proj = [sum(Q[a][i] * sum(Q[a][m] * f[m] for m in range(n)) for a in range(j)) for i in range(n)]
        E = mp.sqrt(sum((f[i] - proj[i]) ** 2 for i in range(n)))
    return float(err / E)


def search(z, k, c, n, starts=24):
    best = (0.0, None)
    for _ in range(starts):
        x0 = np.concatenate([rng.normal(0, 4, n - 1), rng.normal(0, 3, n)])
        obj = lambda x: -ratio(*unpack(x, n), z, k, c)
        res = minimize(obj, x0, method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-9, 'fatol': 1e-12})
        if -res.fun > best[0]:
            best = (-res.fun, res.x)
    lam, b = unpack(best[1], n)
    return best[0], mp_ratio(lam, b, z, k, c), lam.tolist(), b.tolist()


out = []
for c in (0, 1, 2):
    for k in (c + 1, c + 2, c + 3):
        for n in (k + 1, k + 3):
            for z in (10.0, 100.0, 1000.0, 10000.0):
                r64, rmp, lam, b = search(z, k, c, n)
                row = {'c': c, 'k': k, 'n': n, 'z': z, 'ratio_f64': r64, 'ratio_mp': rmp,
                       'ratio_over_sqrt_z': rmp / np.sqrt(z), 'lam': lam, 'b': b}
                out.append(row)
                print(json.dumps({x: row[x] for x in ('c', 'k', 'n', 'z', 'ratio_f64', 'ratio_mp', 'ratio_over_sqrt_z')}), flush=True)
json.dump(out, open(Path(__file__).with_suffix('.json'), 'w'))
