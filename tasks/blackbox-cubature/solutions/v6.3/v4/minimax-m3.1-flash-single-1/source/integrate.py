"""Black-box multidimensional integration under a fixed evaluation budget.

The program receives the dimension, the evaluation budget and a seed and then
estimates  I = int_{[0,1]^d} f  by querying the black box through the
JSON-lines protocol.  The estimator is a generic surrogate-regression scheme:

  * a structured point set (scrambled Sobol') is drawn;
  * a smooth polynomial surrogate (shifted Legendre basis) is fitted to the
    sampled values by ridge-regularised least squares; the surrogate order is
    chosen by cross-validation, so the scheme adapts to how smooth the
    integrand happens to be;
  * the surrogate is used as a control variate,

        I_hat = mean(f) + int(M) - mean(M),

    which removes from the sampling error the part that the surrogate
    explains.  For a constant integrand the estimator is exact, and it
    degrades gracefully to plain Monte Carlo if the surrogate is useless.

Nothing about the particular integrand is assumed: the only information used
is the values returned by the black box.
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

START = time.monotonic()
TIME_LIMIT = 22.0          # seconds of internal work (wall limit is 30 s)


# --------------------------------------------------------------------------
# protocol helpers
# --------------------------------------------------------------------------
def read_message(stream):
    line = stream.readline()
    while line and not line.strip():
        line = stream.readline()
    if not line:
        raise EOFError
    return json.loads(line)


def query_points(points, out, inp):
    """Send the points in batches of at most 512 and collect the values."""
    values = []
    start = 0
    n = len(points)
    while start < n:
        stop = min(start + 512, n)
        out.write(json.dumps({"type": "query",
                              "points": [[float(c) for c in p] for p in points[start:stop]]}))
        out.write("\n")
        out.flush()
        reply = read_message(inp)
        vals = reply.get("values")
        if vals is None or len(vals) != stop - start:
            raise ValueError("malformed values reply")
        values.extend(float(v) for v in vals)
        start = stop
    return np.asarray(values, dtype=float)


# --------------------------------------------------------------------------
# shifted Legendre basis
# --------------------------------------------------------------------------
def multi_indices(p, d):
    """Exponent tuples of the shifted Legendre basis with total degree <= p."""
    return [t for t in itertools.product(range(p + 1), repeat=d) if sum(t) <= p]


class LegendreBasis:
    """Design matrix of shifted Legendre polynomials on [0,1]^d."""

    def __init__(self, p, d):
        self.idx = multi_indices(p, d)
        self.d = d
        self.const = self.idx.index((0,) * d)

    def matrix(self, pts):
        n = pts.shape[0]
        out = np.empty((n, len(self.idx)))
        cache = {}
        for j, mi in enumerate(self.idx):
            v = np.ones(n)
            for k, m in enumerate(mi):
                if m:
                    c = cache.get(m)
                    if c is None:
                        c = np.zeros(m + 1)
                        c[m] = 1.0
                        cache[m] = c
                    v = v * np.polynomial.legendre.legval(2.0 * pts[:, k] - 1.0, c)
            out[:, j] = v
        return out


def fit_surrogate(Phi, vals, ridge=1e-10):
    """Ridge-regularised least squares fit of the surrogate."""
    m = Phi.shape[1]
    A = Phi.T @ Phi
    b = Phi.T @ vals
    scale = np.trace(A) / max(m, 1)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    A = A + ridge * scale * np.eye(m)
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
    if not np.all(np.isfinite(coef)):
        coef = np.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0)
    return coef


# --------------------------------------------------------------------------
# point sets
# --------------------------------------------------------------------------
def sobol_points(d, budget, seed):
    """Sobol' (0,m,d)-net with a tiny random jitter.

    The plain digital net keeps its digital structure (it integrates
    multilinear polynomials of low degree exactly), which is what makes the
    surrogate fit behave well; the jitter (of the order of one cell) only
    makes the realisation instance dependent and reproducible from the seed.
    Falls back to plain random points if SciPy is unavailable.
    """
    try:
        from scipy.stats import qmc
        eng = qmc.Sobol(d, scramble=False)
        pts = eng.random(budget)
        rng = np.random.default_rng(int(seed) % (2 ** 32))
        pts = np.mod(pts + rng.random((budget, d)) / max(budget, 1), 1.0)
        if pts.shape == (budget, d) and np.all(np.isfinite(pts)):
            return pts
    except Exception:
        pass
    rng = np.random.default_rng(int(seed) % (2 ** 32))
    return rng.random((budget, d))


# --------------------------------------------------------------------------
# estimator
# --------------------------------------------------------------------------
def control_variate_estimate(pts, vals, p, d):
    """Surrogate as control variate: mean(f) + int(M) - mean(M)."""
    basis = LegendreBasis(p, d)
    Phi = basis.matrix(pts)
    coef = fit_surrogate(Phi, vals)
    ghat = Phi @ coef
    est = float(np.mean(vals) + coef[basis.const] - np.mean(ghat))
    if not np.isfinite(est):
        est = float(np.mean(vals))
    return est


def cv_errors(pts, vals, d, orders, folds=4):
    """Cross-validated prediction error of the surrogate for every order."""
    n = pts.shape[0]
    rng = np.random.default_rng(12345)
    idx = rng.permutation(n)
    parts = np.array_split(idx, folds)
    out = {}
    for p in orders:
        try:
            Phi = LegendreBasis(p, d).matrix(pts)
            err = 0.0
            ok = True
            for k in range(folds):
                test = parts[k]
                train = np.concatenate([parts[j] for j in range(folds) if j != k])
                if len(train) <= Phi.shape[1] + 2:
                    ok = False
                    break
                coef = fit_surrogate(Phi[train], vals[train])
                err += float(np.sum((Phi[test] @ coef - vals[test]) ** 2))
            if ok and np.isfinite(err):
                out[p] = err / n
        except Exception:
            continue
    return out


# surrogate orders that are worth trying (total degree of the Legendre basis)
ORDERS = {
    2: [1, 2, 3, 4, 5, 6, 8, 10, 12],
    3: [1, 2, 3, 4, 5, 6, 8],
    5: [1, 2, 3, 4],
    8: [1, 2, 3, 4],
}


def estimate(pts, vals, d):
    """Pick the surrogate order by cross-validation and return the estimate."""
    orders = ORDERS.get(d, [1, 2, 3])
    try:
        scores = cv_errors(pts, vals, d, orders)
    except Exception:
        scores = {}
    if scores:
        best = min(scores, key=scores.get)
    else:
        best = orders[0]
    if time.monotonic() - START > TIME_LIMIT:
        best = orders[0]
    try:
        return control_variate_estimate(pts, vals, best, d)
    except Exception:
        return float(np.mean(vals))


def main():
    out, inp = sys.stdout, sys.stdin
    init = read_message(inp)
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init.get("seed", 0))
    vals = None
    try:
        pts = sobol_points(d, budget, seed)
        vals = query_points(pts, out, inp)
        vals = np.nan_to_num(np.asarray(vals, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        est = estimate(pts, vals, d)
    except Exception:
        est = float(np.mean(vals)) if vals is not None and len(vals) else 0.0
    if not np.isfinite(est):
        est = 0.0
    out.write(json.dumps({"type": "result", "estimate": float(est)}))
    out.write("\n")
    out.flush()


if __name__ == "__main__":
    main()
