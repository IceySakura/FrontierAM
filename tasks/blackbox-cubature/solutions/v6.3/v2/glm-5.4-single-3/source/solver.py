#!/usr/bin/env python3
"""Adaptive cubature under a fixed function-evaluation budget.

Every function value requested (grid nodes, pilot points, validation points)
counts against the same budget.

Pipeline
  1. Training design: an anisotropic adaptive tensor Clenshaw-Curtis grid
     (greedy per-dimension refinement, pcubature style) for d <= 5, topped up
     with scrambled Sobol points.  A held-out block of scrambled Sobol points
     is reserved for validation / control-variate correction.
  2. Two integrand models: (a) the tensor CC interpolant, (b) an ARD squared
     exponential Gaussian process fitted by marginal likelihood on an augmented
     input space [x, v.x] (v = fitted ridge direction), integrated by Bayesian
     quadrature.
  3. Each model gives a control-variate estimate validated on the held-out
     block:  E_k = mean_R(y) + (integral(m_k) - mean_R m_k).
     Its residual spread estimates its error; estimates (and the plain QMC
     mean of all points) are combined by inverse variance.
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np

T_START = time.time()
TIME_BUDGET = 21.0  # wall seconds we allow for the whole computation


# ----------------------------------------------------------------------------
# Oracle
# ----------------------------------------------------------------------------
class Oracle:
    def __init__(self, budget, chunk=512):
        self.budget = int(budget)
        self.used = 0
        self.chunk = chunk
        self._in = sys.stdin.buffer
        self._out = sys.stdout.buffer

    def __call__(self, X):
        X = np.ascontiguousarray(np.asarray(X, dtype=float))
        n = len(X)
        if n == 0:
            return np.zeros(0)
        if self.used + n > self.budget:
            raise RuntimeError('evaluation budget exhausted')
        out = []
        for s in range(0, n, self.chunk):
            pts = np.clip(X[s:s + self.chunk], 0.0, 1.0)
            msg = json.dumps({'type': 'query', 'points': pts.tolist()})
            self._out.write((msg + '\n').encode('utf-8'))
            self._out.flush()
            line = self._in.readline()
            if not line:
                raise RuntimeError('oracle closed')
            ans = json.loads(line.decode('utf-8'))
            vals = ans.get('values')
            if vals is None or len(vals) != len(pts):
                raise RuntimeError('bad oracle reply')
            out.extend(float(v) for v in vals)
            self.used += len(pts)
        return np.asarray(out, dtype=float)


# ----------------------------------------------------------------------------
# Clenshaw-Curtis utilities
# ----------------------------------------------------------------------------
def cc_xw(m):
    """Nested Clenshaw-Curtis rule on [0,1]: level m has N=2^(m+1) intervals,
    N+1 ascending nodes; exact for polynomials of degree <= N."""
    N = 2 ** (m + 1)
    j = np.arange(N + 1)
    x = 0.5 * (1.0 - np.cos(np.pi * j / N))
    k = np.arange(N + 1)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[-1] = 2.0
    Dc = np.cos(np.pi * np.outer(j, k) / N)
    A = (2.0 / (N * c[:, None])) * (Dc / c[None, :])
    Ik = np.zeros(N + 1)
    ke = np.arange(0, N + 1, 2)
    Ik[ke] = 1.0 / (1.0 - ke.astype(float) ** 2)
    Ik[1] = 0.0
    w = Ik @ A
    return x, w


def cart(coords):
    g = np.meshgrid(*coords, indexing='ij')
    return np.stack([gi.ravel() for gi in g], axis=1)


def bary_matrix(t, x):
    """Barycentric interpolation matrix (len(t) x len(x)) for Chebyshev-Lobatto
    nodes x."""
    N = len(x)
    w = (-1.0) ** np.arange(N)
    w[0] *= 0.5
    w[-1] *= 0.5
    diff = t[:, None] - x[None, :]
    exact = np.abs(diff) < 1e-13
    safe = np.where(exact, 1.0, diff)
    C = w[None, :] / safe
    B = C / C.sum(axis=1, keepdims=True)
    rows = np.where(exact.any(axis=1))[0]
    if len(rows):
        B[rows] = exact[rows].astype(float)
    return B


class TensorCC:
    """Greedy anisotropic adaptive tensor Clenshaw-Curtis."""

    def __init__(self, d, oracle, cap, max_level=7):
        self.d = d
        self.oracle = oracle
        self.cap = cap
        self.max_level = max_level
        self.xc = {}
        self.wc = {}
        self.pts = []
        self.vals = []

    def x(self, l):
        if l not in self.xc:
            self.xc[l], self.wc[l] = cc_xw(l)
        return self.xc[l]

    def w(self, l):
        if l < 0:
            return np.ones(1)
        if l not in self.wc:
            self.xc[l], self.wc[l] = cc_xw(l)
        return self.wc[l]

    def _integral(self, V, levels):
        I = V
        for i in reversed(range(self.d)):
            I = np.tensordot(self.w(levels[i]), I, axes=([0], [i]))
        return float(I)

    def _reduced(self, V, levels, i):
        lv = list(levels)
        lv[i] -= 1
        if lv[i] < 0:
            idx = [1]
        else:
            idx = np.arange(0, V.shape[i], 2)
        return self._integral(np.take(V, idx, axis=i), lv)

    def _eval(self, pts):
        v = self.oracle(pts)
        self.pts.append(np.array(pts, dtype=float))
        self.vals.append(v)
        return v

    def run(self, deadline):
        d = self.d
        levels = [0] * d
        pts = cart([self.x(0)] * d)
        V = self._eval(pts).reshape([len(self.x(0))] * d)
        used = len(pts)
        ind = [0.0] * d
        while True:
            I = self._integral(V, levels)
            ind = [abs(I - self._reduced(V, levels, i)) for i in range(d)]
            scale = max(abs(I), 1e-300)
            if max(ind) <= 1e-12 * scale:
                break
            if time.time() > deadline:
                break
            order = [int(i) for i in np.argsort(ind)[::-1]]
            progressed = False
            for i in order:
                if levels[i] >= self.max_level:
                    continue
                shape = list(V.shape)
                shape[i] = 2 ** (levels[i] + 2) + 1
                new_count = int(np.prod(shape)) - V.size
                if used + new_count > self.cap:
                    continue
                coords = []
                for k in range(d):
                    if k == i:
                        coords.append(self.x(levels[i] + 1)[1::2])
                    else:
                        coords.append(self.x(levels[k]))
                new_pts = cart(coords)
                vals = self._eval(new_pts)
                used += len(new_pts)
                Vn = np.empty(shape)
                sl_src = [slice(None)] * d
                sl_src[i] = slice(0, None, 2)
                Vn[tuple(sl_src)] = V
                sl_new = [slice(None)] * d
                sl_new[i] = slice(1, None, 2)
                Vn[tuple(sl_new)] = vals.reshape([len(c) for c in coords])
                V = Vn
                levels[i] += 1
                progressed = True
                break
            if not progressed:
                break
        self.V = V
        self.levels = levels
        self.I = self._integral(V, levels)
        self.err_ind = float(sum(ind))
        return self.I

    def eval_model(self, X):
        """Evaluate the tensor CC interpolant at points X (n x d)."""
        X = np.asarray(X, dtype=float)
        n_eval = len(X)
        B = [bary_matrix(X[:, i], self.x(self.levels[i])) for i in range(self.d)]
        # row-wise Kronecker product via broadcasting: each factor gets shape
        # (n_eval, 1..,N_i,..1) so the eval index is shared.
        shape = [n_eval] + [1] * self.d
        BK = None
        for i in range(self.d):
            sh = list(shape)
            sh[i + 1] = B[i].shape[1]
            Bi = B[i].reshape(sh)
            BK = Bi if BK is None else BK * Bi
        BK = BK.reshape(n_eval, -1)
        return BK @ self.V.reshape(-1)


# ----------------------------------------------------------------------------
# Gaussian process (ARD squared exponential) + Bayesian quadrature
# ----------------------------------------------------------------------------
class _Timeout(Exception):
    pass


def _sqdist_matrix(a, b):
    return (a[:, None, :] - b[None, :, :]) ** 2


def fit_gp(Ztr, ytr, ZR, U, deadline, maxiter=60):
    """Fit an ARD-SE GP by marginal likelihood; return the control-variate
    pieces for the integral: (s*alpha^T Delta, s*alpha, K_R) so that
    E = mean(yR) + s*alpha @ Delta and the model values are
    ybar + s*K_R @ alpha.  Returns None on failure."""
    from scipy.linalg import cholesky, cho_solve, lapack
    from scipy.optimize import minimize

    n, dz = Ztr.shape
    ybar = float(np.mean(ytr))
    s = float(np.std(ytr))
    if not np.isfinite(s) or s <= 0:
        return None
    y = (ytr - ybar) / s
    D = np.empty((dz, n, n))
    for k in range(dz):
        diff = Ztr[:, k][:, None] - Ztr[None, :, k]
        D[k] = diff * diff
    eye = np.eye(n)
    best = {'nll': np.inf, 'theta': None}

    def nlg(theta):
        if time.time() > deadline:
            raise _Timeout()
        ell2 = np.exp(2.0 * theta[:dz])
        sf2 = math.exp(2.0 * theta[dz])
        sn2 = math.exp(2.0 * theta[dz + 1])
        E = np.tensordot(1.0 / ell2, D, axes=([0], [0]))      # n x n squared scaled distance
        np.multiply(E, -1.0, out=E)
        np.exp(E, out=E)
        E *= sf2                                              # noise-free kernel
        K = E + (sn2 + 1e-10 * sf2) * eye
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except Exception:
            return 1e25, np.zeros_like(theta)
        alpha = cho_solve((L, True), y, check_finite=False)
        nll = 0.5 * float(y @ alpha) + float(np.sum(np.log(np.diag(L))))
        Kinv, info = lapack.dpotri(L, lower=1)
        if info != 0:
            return 1e25, np.zeros_like(theta)
        Kinv = np.tril(Kinv)
        Kinv = Kinv + np.tril(Kinv, -1).T
        A = Kinv
        A -= np.outer(alpha, alpha)
        G = A * E
        g = np.empty(dz + 2)
        for k in range(dz):
            g[k] = float(np.sum(G * D[k])) / ell2[k]
        g[dz] = float(np.sum(G))
        g[dz + 1] = sn2 * float(np.trace(A))
        if nll < best['nll']:
            best['nll'] = nll
            best['theta'] = theta.copy()
        return nll, g

    # init: lengthscales ~0.5, unit signal, small noise
    theta0 = np.concatenate([np.log(0.5 * np.ones(dz)), [0.0, np.log(1e-3)]])
    lo = np.concatenate([np.log(0.02 * np.ones(dz)), [np.log(0.05), np.log(1e-7)]])
    hi = np.concatenate([np.log(20.0 * np.ones(dz)), [np.log(50.0), np.log(0.7)]])
    try:
        res = minimize(nlg, theta0, jac=True, method='L-BFGS-B',
                       bounds=list(zip(lo, hi)),
                       options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 1e-6})
        theta = res.x if (best['theta'] is None or res.fun <= best['nll']) else best['theta']
    except _Timeout:
        theta = best['theta']
    except Exception:
        theta = best['theta']
    if theta is None:
        theta = theta0
    ell = np.exp(theta[:dz])
    sf2 = math.exp(2.0 * theta[dz])
    sn2 = math.exp(2.0 * theta[dz + 1])
    E = np.zeros((n, n))
    for k in range(dz):
        E += D[k] / (ell[k] * ell[k])
    Knm = sf2 * np.exp(-E)
    K = Knm + (sn2 + 1e-10 * sf2) * eye
    try:
        L = cholesky(K, lower=True, check_finite=False)
        alpha = cho_solve((L, True), y, check_finite=False)
    except Exception:
        return None

    # kernel mean over the dense set U (approximates the integral over [0,1]^d)
    M = len(U)
    acc = np.zeros(n)
    blk = 512
    for s0 in range(0, M, blk):
        Ub = U[s0:s0 + blk]
        Es = np.zeros((n, len(Ub)))
        for k in range(dz):
            Es += (Ztr[:, k][:, None] - Ub[None, :, k]) ** 2 / (ell[k] * ell[k])
        acc += sf2 * np.exp(-Es).sum(axis=1)
    Kbar = acc / M
    # kernel between residual points and training points
    KR = np.zeros((len(ZR), n))
    for k in range(dz):
        KR += (ZR[:, k][:, None] - Ztr[None, :, k]) ** 2 / (ell[k] * ell[k])
    KR = sf2 * np.exp(-KR)
    Delta = Kbar - KR.mean(axis=0)
    return {'ybar': ybar, 's': s, 'alpha': alpha, 'KR': KR, 'Delta': Delta}


# ----------------------------------------------------------------------------
# Main solver
# ----------------------------------------------------------------------------
def sobol(d, seed, n):
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        eng = qmc.Sobol(d=d, scramble=True, seed=int(seed))
        return np.asarray(eng.random(n), dtype=float)


def solve(d, budget, seed, oracle):
    global T_START
    T_START = time.time()
    deadline = T_START + TIME_BUDGET
    d = int(d)
    budget = int(budget)
    seed = int(seed)
    if budget < 8:
        X = sobol(d, seed, budget)
        return float(np.mean(oracle(X)))

    if d <= 5:
        n_R = max(64, budget // 4)
    else:
        n_R = budget // 2
    n_R = min(n_R, budget - 16)
    n_train = budget - n_R

    # ---- training points ----
    X_list, y_list = [], []
    cc = None
    if d <= 5:
        cc = TensorCC(d, oracle, cap=n_train)
        try:
            cc.run(deadline=min(deadline, T_START + 8.0))
        except Exception:
            cc = None
    if cc is not None:
        X_list.extend(cc.pts)
        y_list.extend(cc.vals)
    used = sum(len(x) for x in X_list)
    extra = n_train - used
    if extra > 0:
        Xs = sobol(d, seed, extra)
        y_list.append(oracle(Xs))
        X_list.append(Xs)
    X_tr = np.vstack(X_list)
    y_tr = np.concatenate(y_list)

    # ---- held-out validation block ----
    X_R = sobol(d, seed + 7919, n_R)
    y_R = oracle(X_R)
    y_all = np.concatenate([y_tr, y_R])
    E_q = float(np.mean(y_all))
    if not np.isfinite(E_q):
        E_q = float(np.median(y_all))
    var_q = float(np.var(y_all)) if len(y_all) > 1 else 0.0
    cands = [(E_q, max(var_q / len(y_all), 0.0))]

    scale = max(abs(E_q), float(np.std(y_all)), 1e-300)

    # ---- model A: tensor CC interpolant ----
    if cc is not None and cc.I is not None and np.isfinite(cc.I):
        try:
            mR = cc.eval_model(X_R)
            resid = y_R - mR
            E_cc = float(np.mean(y_R) + (cc.I - np.mean(mR)))
            var_cc = float(np.var(resid)) / len(y_R)
            if np.isfinite(E_cc):
                cands.append((E_cc, var_cc))
        except Exception:
            pass

    # ---- model B: GP with ridge-augmented coordinates ----
    gp = None
    if time.time() < deadline - 1.0 and len(y_tr) >= 16:
        try:
            gp = _gp_model(X_tr, y_tr, X_R, y_R, d, seed,
                           min(deadline, T_START + 10.0))
        except Exception:
            gp = None
    if gp is not None:
        E_gp, var_gp = gp
        # The residual spread understates the GP's true integral error (the
        # residual QMC mean is itself correlated); inflate before weighting.
        var_gp *= 25.0
        # Only trust the GP when it explains nearly all of the variance on the
        # held-out block (residual spread far below the QMC spread); otherwise
        # it is not evidence of a better integral.
        if np.isfinite(E_gp) and var_gp * len(y_R) < 0.01 * max(var_q, 1e-300):
            cands.append((E_gp, var_gp))

    # ---- inverse-variance combination ----
    ws = []
    for E, v in cands:
        v = max(float(v), (1e-10 * scale) ** 2)
        ws.append(1.0 / v)
    ws = np.asarray(ws)
    ws = ws / ws.sum()
    E = float(np.sum(ws * np.asarray([c[0] for c in cands])))
    if not np.isfinite(E):
        E = E_q
    return E


def _gp_model(X_tr, y_tr, X_R, y_R, d, seed, deadline):
    n = len(y_tr)
    n_gp = min(n, 1024 if d <= 3 else 768)
    if n_gp < n:
        rs = np.random.default_rng(seed + 3)
        idx = rs.choice(n, size=n_gp, replace=False)
        Xg, yg = X_tr[idx], y_tr[idx]
    else:
        Xg, yg = X_tr, y_tr
    # ridge direction from a linear fit (standardized)
    ybar = float(np.mean(yg))
    s = float(np.std(yg)) or 1.0
    A = np.column_stack([np.ones(len(Xg)), Xg])
    coef, *_ = np.linalg.lstsq(A, (yg - ybar) / s, rcond=None)
    b = coef[1:]
    Zs = []
    for X in (Xg, X_R):
        Z = X
        nrm = float(np.linalg.norm(b))
        if nrm > 0 and float(np.sum((A @ coef - np.mean(A @ coef)) ** 2)) / max(len(Xg), 1) > 0.02:
            Z = np.column_stack([X, (X @ b) / nrm])
        Zs.append(Z)
    Zg, ZR = Zs
    dz = Zg.shape[1]
    U = sobol(d, seed + 104729, 8192)
    if dz > d:
        U = np.column_stack([U, (U @ b) / float(np.linalg.norm(b))])
    out = fit_gp(Zg, yg, ZR, U, deadline=deadline,
                 maxiter=60 if dz <= 6 else 50)
    if out is None:
        return None
    alpha, Delta, KR = out['alpha'], out['Delta'], out['KR']
    E_gp = float(np.mean(y_R) + out['s'] * float(alpha @ Delta))
    mR = out['ybar'] + out['s'] * (KR @ alpha)
    resid = y_R - mR
    var_gp = float(np.var(resid)) / len(y_R)
    return E_gp, var_gp


# ----------------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------------
def main():
    line = sys.stdin.buffer.readline()
    init = json.loads(line.decode('utf-8'))
    if init.get('type') != 'init':
        raise SystemExit('missing init')
    d = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init.get('seed', 0))
    oracle = Oracle(budget)
    try:
        est = solve(d, budget, seed, oracle)
    except Exception:
        # last resort: average whatever we have
        est = float('nan')
    if not (isinstance(est, float) and math.isfinite(est)):
        est = 0.0
        try:
            if oracle.used < oracle.budget:
                X = sobol(d, seed + 17, min(oracle.budget - oracle.used, 512))
                v = oracle(X)
                if len(v) and np.all(np.isfinite(v)):
                    est = float(np.mean(v))
        except Exception:
            pass
    sys.stdout.buffer.write((json.dumps({'type': 'result', 'estimate': float(est)}) + '\n').encode('utf-8'))
    sys.stdout.buffer.flush()


if __name__ == '__main__':
    main()
