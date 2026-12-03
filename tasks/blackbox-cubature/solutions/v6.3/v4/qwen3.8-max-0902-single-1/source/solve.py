"""Black-box cubature on [0,1]^d under a fixed evaluation budget (JSON Lines protocol).

Strategy, chosen per dimension because the point economics differ sharply:

* d = 2  -- tensor Gauss-Legendre.  With ~2000 nodes a 2-D product Gauss rule has order ~90,
            which is essentially exact on smooth integrands and still competitive on rough ones;
            nothing we tried beat it there.
* d >= 3 -- scrambled Sobol' quasi-Monte Carlo with a total-degree-2 orthonormal Legendre
            control variate.  A product Gauss rule needs n^d nodes, so it collapses past d = 2,
            whereas the low-discrepancy set keeps its rate and the control variate removes the
            part of the discrepancy error that lies in the fitted polynomial space.  The estimate

                I_hat = mean(y) - c . mean(Psi),   c = argmin || (y - mean y) - Psi c ||^2

            has error equal to the QMC error of the residual f - p_hat, and Psi's exact integral
            over [0,1]^d is 0, so no extra evaluations are needed.

Everything is wrapped so that a finite estimate is always produced.
"""
import json
import math
import sys

import numpy as np


# ---------------------------------------------------------------- helpers
def _gl_nodes(n):
    """Gauss-Legendre nodes/weights mapped to [0, 1] (weights sum to 1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


def _sobol_points(d, n, seed):
    from scipy.stats import qmc
    eng = qmc.Sobol(d, scramble=True, seed=seed)
    m = int(math.floor(math.log2(n))) if n > 0 else 0
    if m > 0 and 2 ** m == n:
        pts = eng.random_base2(m)
    else:
        pts = eng.random(n)
    return np.clip(np.asarray(pts, dtype=float), 0.0, 1.0)


def _query_all(fn, pts):
    """Evaluate fn on pts in protocol-sized batches (<= 512 points each)."""
    out = []
    for i in range(0, len(pts), 512):
        out.append(np.asarray(fn(pts[i:i + 512]), dtype=float))
    return np.concatenate(out) if out else np.zeros(0)


def _legendre_cols(X, alphas):
    """Orthonormal Legendre tensor columns: L_k(2x-1)*sqrt(2k+1), (n, len(alphas))."""
    n, d = X.shape
    T = 2.0 * X - 1.0
    kmax = max((max(a) for a in alphas), default=0)
    P = np.zeros((kmax + 1, d, n))
    for j in range(d):
        t = T[:, j]
        P[0, j] = 1.0
        if kmax >= 1:
            P[1, j] = math.sqrt(3.0) * t
        for k in range(1, kmax):
            raw_k = P[k, j] / math.sqrt(2 * k + 1.0)
            raw_km1 = P[k - 1, j] / math.sqrt(2 * k - 1.0)
            P[k + 1, j] = math.sqrt(2 * k + 3.0) * ((2 * k + 1) * t * raw_k - k * raw_km1) / (k + 1)
    out = np.empty((n, len(alphas)))
    for i, a in enumerate(alphas):
        c = np.ones(n)
        for j, k in enumerate(a):
            if k:
                c *= P[k, j]
        out[:, i] = c
    return out


def _td_indices(d, total_deg):
    idx = [(0,) * d]
    frontier = [[(0,) * d]]
    for _ in range(total_deg):
        nxt = []
        for a in frontier[0]:
            for j in range(d):
                b = list(a)
                b[j] += 1
                b = tuple(b)
                if b not in idx:
                    idx.append(b)
                    nxt.append(b)
        frontier = [nxt]
        if not nxt:
            break
    return [a for a in idx if sum(a) <= total_deg]


# ---------------------------------------------------------------- methods
def tensor_gauss(fn, d, budget, rng):
    n = max(1, int(round(budget ** (1.0 / d))))
    while n ** d > budget and n > 1:
        n -= 1
    while (n + 1) ** d <= budget:
        n += 1
    x, w = _gl_nodes(n)
    mesh = np.meshgrid(*([x] * d), indexing='ij')
    pts = np.stack([g.ravel() for g in mesh], axis=1)
    W = np.ones(pts.shape[0])
    for g in np.meshgrid(*([w] * d), indexing='ij'):
        W = W * g.ravel()
    y = _query_all(fn, pts)
    y = np.where(np.isfinite(y), y, 0.0)
    return float(y @ W)


def sobol_cv(fn, d, budget, rng, total_deg=2):
    n = max(2, int(budget))
    pts = _sobol_points(d, n, int(rng.integers(1 << 31)))
    y = _query_all(fn, pts)
    y = np.where(np.isfinite(y), y, 0.0)
    ybar = float(y.mean())
    alphas = _td_indices(d, total_deg)
    if len(alphas) <= 1:
        return ybar
    Psi = _legendre_cols(pts, alphas)
    B = Psi[:, 1:]                      # drop the constant column
    Bbar = B.mean(axis=0)
    r = y - ybar
    Bc = B - Bbar
    m = Bc.shape[0]
    if m < Bc.shape[1] + 1:             # too few points for a safe least-squares fit
        lam = 1e-8 * m
        try:
            c = np.linalg.solve(Bc.T @ Bc + lam * np.eye(Bc.shape[1]), Bc.T @ r)
        except np.linalg.LinAlgError:
            return ybar
    else:
        try:
            c = np.linalg.lstsq(Bc, r, rcond=None)[0]
        except np.linalg.LinAlgError:
            return ybar
    if not np.all(np.isfinite(c)):
        return ybar
    est = ybar + float(c @ Bbar)
    return est if np.isfinite(est) else ybar


def integrate(fn, d, budget, rng):
    if d <= 2:
        return tensor_gauss(fn, d, budget, rng)
    return sobol_cv(fn, d, budget, rng)


# ---------------------------------------------------------------- protocol
def main():
    raw = sys.stdin.readline()
    if not raw.strip():
        return
    init = json.loads(raw)
    d = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init.get('seed', 0) or 0)
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    seen = []

    def ask(pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        sys.stdout.write(json.dumps({'type': 'query', 'points': pts.tolist()}) + '\n')
        sys.stdout.flush()
        reply = json.loads(sys.stdin.readline())
        vals = np.asarray(reply.get('values', []), dtype=float)
        if vals.size != pts.shape[0]:
            vals = np.resize(vals, pts.shape[0])
        seen.append(vals)
        return vals

    est = None
    try:
        est = integrate(ask, d, budget, rng)
    except Exception:
        est = None
    if est is None or not np.isfinite(est):
        try:
            v = np.concatenate(seen) if seen else np.zeros(1)
            v = v[np.isfinite(v)]
            est = float(v.mean()) if v.size else 0.0
        except Exception:
            est = 0.0
    if not np.isfinite(est):
        est = 0.0
    sys.stdout.write(json.dumps({'type': 'result', 'estimate': float(est)}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
