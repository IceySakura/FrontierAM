#!/usr/bin/env python3
"""Black-box cubature on [0,1]^d under a fixed evaluation budget.

Kernel (Bayesian) quadrature with an anisotropic Matern kernel plus a small additive
(ANOVA) component.  Hyperparameters and the kernel smoothness are selected by
K-fold cross-validated predictive error, which is markedly more reliable for
integration than the marginal likelihood.  Quadrature weights are K^{-1} times the
kernel's average over the cube, estimated with free (unbudgeted) quasi-random points.

A hard wall-clock guard keeps the whole run inside the evaluation limit.
"""
import json
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

MAX_BATCH = 512
T_START = time.time()
TIME_LIMIT = 22.0          # seconds of compute we allow ourselves (limit is 30 incl. startup)


def time_left():
    return TIME_LIMIT - (time.time() - T_START)


# ---------------------------------------------------------------- io helpers
class Protocol:
    def __init__(self):
        self.out = sys.stdout
        init = json.loads(sys.stdin.readline())
        self.d = int(init["dimension"])
        self.budget = int(init["budget"])
        self.seed = int(init["seed"])
        self.used = 0

    def query(self, pts):
        pts = np.asarray(pts, float)
        out = []
        for i in range(0, len(pts), MAX_BATCH):
            chunk = pts[i:i + MAX_BATCH]
            if self.used + len(chunk) > self.budget:
                chunk = chunk[: self.budget - self.used]
            if len(chunk) == 0:
                break
            self.out.write(json.dumps({"type": "query", "points": chunk.tolist()}) + "\n")
            self.out.flush()
            out.extend(json.loads(sys.stdin.readline())["values"])
            self.used += len(chunk)
        return np.asarray(out, float)

    def result(self, est):
        self.out.write(json.dumps({"type": "result", "estimate": float(est)}) + "\n")
        self.out.flush()


# ---------------------------------------------------------------- kernels
def _dist2(A, B, ls):
    A = A / ls
    B = B / ls
    D2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(D2, 0.0)


def _m(D2, kind):
    if kind == 'se':
        return np.exp(-0.5 * D2)
    if kind == 'm32':
        r = np.sqrt(3.0 * D2)
        return (1 + r) * np.exp(-r)
    r = np.sqrt(5.0 * D2)
    return (1 + r + r * r / 3) * np.exp(-r)


def _additive_blocks(A, B, ls, kind):
    """List of per-coordinate kernel matrices (the additive component's building blocks)."""
    out = []
    for j in range(A.shape[1]):
        d2 = np.maximum((A[:, j][:, None] - B[:, j][None, :]) ** 2, 0.0) / (ls[j] ** 2)
        out.append(_m(d2, kind))
    return out


def kern(A, B, ls, amp, kind='m52', beta=0.0):
    """Anisotropic kernel; beta adds an additive (per-coordinate) component."""
    K = amp * _m(_dist2(A, B, ls), kind)
    if beta > 0.0:
        d = A.shape[1]
        Ka = np.zeros_like(K)
        for j in range(d):
            d2 = np.maximum((A[:, j][:, None] - B[:, j][None, :]) ** 2, 0.0) / (ls[j] ** 2)
            Ka += _m(d2, kind)
        K = K + (beta * amp / d) * Ka
    return K


# Gauss-Legendre rule for the exact 1-D integrals of the additive component
_GX, _GW = np.polynomial.legendre.leggauss(120)
_GX = 0.5 * (_GX + 1.0)
_GW = 0.5 * _GW


def kernel_average(X, ls, amp, kind, beta, Zn, seed=99):
    """E_{z~U[0,1]^d}[k(z, x_i)] for each design point x_i.

    The isotropic part is averaged over free quasi-random points; the additive part
    has an exact per-coordinate Gauss-Legendre integral.
    """
    d = X.shape[1]
    Z = qmc.Sobol(d, scramble=True, seed=seed).random(Zn)
    v = amp * _m(_dist2(Z, X, ls), kind).mean(0)
    if beta > 0.0:
        add = np.zeros(len(X))
        for j in range(d):
            d2 = (_GX[None, :] - X[:, j][:, None]) ** 2 / (ls[j] ** 2)
            add += (_m(d2, kind) @ _GW)
        v = v + (beta * amp / d) * add
    return v


# ------------------------------------------------- hyperparameter selection
def cv_loss(theta, X, y, kind, beta, folds):
    d = X.shape[1]
    ls = np.exp(theta[:d])
    amp = np.exp(theta[d])
    nug = np.exp(theta[d + 1])
    if not np.all(np.isfinite(ls)) or amp <= 0 or nug <= 0 or np.any(ls <= 0):
        return 1e10
    # per-coordinate 1-D kernels are shared by every fold
    per_coord = [np.maximum((X[:, j][:, None] - X[:, j][None, :]) ** 2, 0.0) / (ls[j] ** 2)
                 for j in range(d)]
    per_coord = [_m(p, kind) for p in per_coord]
    tot = 0.0
    for tr, te in folds:
        K = amp * _m(_dist2(X[tr], X[tr], ls), kind)
        if beta > 0.0:
            for p in per_coord:
                K = K + (beta * amp / d) * p[np.ix_(tr, tr)]
        K[np.diag_indices_from(K)] += nug
        try:
            cf = cho_factor(K, lower=True)
        except (np.linalg.LinAlgError, ValueError):
            return 1e10
        Ks = amp * _m(_dist2(X[te], X[tr], ls), kind)
        if beta > 0.0:
            for p in per_coord:
                Ks = Ks + (beta * amp / d) * p[np.ix_(te, tr)]
        pred = Ks @ cho_solve(cf, y[tr])
        tot += float(np.sum((pred - y[te]) ** 2))
    return tot


def make_folds(n, k, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(perm, k)
    return [(np.setdiff1d(perm, te), te) for te in parts]


def choose_hyper(Xs, ys, d, kinds, beta, deadline):
    """Pick kernel smoothness and hyperparameters by cross-validated predictive error."""
    sd = max(float(ys.std()), 1e-10)
    folds = make_folds(len(Xs), 4)
    best = None
    for kind in kinds:
        if time.time() > deadline and best is not None:
            break
        x0 = np.concatenate([np.log(np.full(d, 0.3)),
                             [np.log(sd), np.log(max(sd * sd * 1e-8, 1e-16))]])
        try:
            r = minimize(cv_loss, x0, args=(Xs, ys, kind, beta, folds),
                         method='L-BFGS-B', options={'maxiter': 25})
            if np.isfinite(r.fun) and (best is None or r.fun < best[0]):
                best = (float(r.fun), r.x.copy(), kind)
        except Exception:
            continue
    if best is None:
        return np.full(d, 0.5), sd, max(sd * sd * 1e-8, 1e-14), 'm52'
    _, th, kind = best
    ls = np.exp(th[:d])
    amp = float(np.exp(th[d]))
    nug = float(np.exp(th[d + 1]))
    if not (np.all(np.isfinite(ls)) and np.isfinite(amp) and amp > 0):
        ls, amp, nug = np.full(d, 0.5), sd, max(sd * sd * 1e-8, 1e-14)
    return ls, amp, max(nug, 1e-10 * amp), kind


# ---------------------------------------------------------------- main
def solve(io):
    d, budget, seed = io.d, io.budget, io.seed
    X = qmc.Sobol(d, scramble=True, seed=seed).random(budget)
    y = io.query(X)
    mu = float(np.mean(y))
    yc = y - mu

    # CV cost grows with the subsample size and with d (the additive component needs
    # d extra kernel matrices), so shrink the subsample in higher dimensions.
    nh = {2: 224, 3: 192, 5: 160, 8: 128}.get(d, 160)
    nh = min(nh, budget)
    idx = np.random.default_rng(seed).choice(budget, nh, replace=False)
    beta = 0.3
    kinds = ('m52', 'm32', 'se')
    # selection must leave time for the final solve
    deadline = T_START + 0.45 * TIME_LIMIT
    ls, amp, nug, kind = choose_hyper(X[idx], yc[idx], d, kinds, beta, deadline)

    K = kern(X, X, ls, amp, kind, beta)
    K[np.diag_indices_from(K)] += nug
    try:
        cf = cho_factor(K, lower=True)
    except (np.linalg.LinAlgError, ValueError):
        K = kern(X, X, ls, amp, kind, 0.0)
        K[np.diag_indices_from(K)] += max(nug, 1e-8 * amp)
        cf = cho_factor(K, lower=True)
        beta = 0.0
    Zn = 16384 if time_left() > 8 else 4096
    w = cho_solve(cf, kernel_average(X, ls, amp, kind, beta, Zn))
    est = mu + float(w @ yc)
    if not np.isfinite(est):
        est = mu
    return est


def main():
    io = Protocol()
    try:
        est = solve(io)
    except Exception:
        est = float('nan')
    if not np.isfinite(est):
        est = 0.0
    io.result(est)


if __name__ == "__main__":
    main()
