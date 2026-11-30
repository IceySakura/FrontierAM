#!/usr/bin/env python3
"""Black-box Gaussian cubature for piecewise smooth integrands (JSON Lines protocol on stdin/stdout).

Branches (chosen from the values of a probe design; the program is never told the family):
  O  option-like  : f >= 0 with a positive fraction of exact zeros  -> pre-integration along the estimated
                    monotone direction (bracketing + bisection for the support, Gauss-Legendre on it), RQMC lines.
  R  rare jump    : isolated huge values (constant jump J on a rare set A) -> f = B + J 1_A split: E[B] by RQMC on
                    the jump-subtracted values, P(A) by a dedicated estimator (pre-integration or mixture IS).
  D  default      : gradient-covariance rotation (finite differences) + scrambled Sobol' RQMC with the rest.
Logs go to stderr; stdout carries protocol messages only.
"""
import sys
import json
import math
import time
import traceback
import warnings

import numpy as np

warnings.filterwarnings('ignore')
T_START = time.time()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class BudgetExceeded(Exception):
    pass


class Oracle:
    """Protocol client. All queries go through __call__, which enforces the budget and the coordinate bound."""

    def __init__(self, fin=None, fout=None, func=None, d=None, budget=None, seed=None, max_batch=4096):
        self.func = func
        if func is None:
            self.fin, self.fout = fin, fout
            init = json.loads(self.fin.readline())
            self.d = int(init['dimension'])
            self.budget = int(init['budget'])
            self.max_batch = int(init.get('max_batch', 4096))
            self.seed = int(init.get('seed', 0))
            self.time_limit = float(init.get('time_limit_s', 30))
        else:
            self.d, self.budget, self.seed, self.max_batch = d, budget, seed, max_batch
            self.time_limit = 30.0
        self.used = 0

    @property
    def left(self):
        return self.budget - self.used

    def __call__(self, pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        n = len(pts)
        if n == 0:
            return np.zeros(0)
        if self.used + n > self.budget:
            raise BudgetExceeded(f'{self.used}+{n}>{self.budget}')
        pts = np.nan_to_num(pts, nan=0.0, posinf=39.0, neginf=-39.0)
        pts = np.clip(pts, -39.5, 39.5)
        if self.func is not None:
            v = np.asarray(self.func(pts), dtype=float)
            self.used += n
        else:
            out = []
            for s in range(0, n, self.max_batch):
                b = pts[s:s + self.max_batch]
                self.fout.write(json.dumps({'type': 'query', 'points': b.tolist()}) + '\n')
                self.fout.flush()
                rep = json.loads(self.fin.readline())
                if rep.get('type') != 'values':
                    raise RuntimeError(f'unexpected reply {rep.get("type")}')
                vals = np.asarray(rep['values'], dtype=float)
                if len(vals) != len(b):
                    raise RuntimeError('wrong number of values')
                out.append(vals)
                self.used += len(b)
            v = np.concatenate(out)
        return np.where(np.isfinite(v), v, 0.0)

    def result(self, est, bound=None, conf=None):
        msg = {'type': 'result', 'estimate': float(est)}
        if bound is not None and np.isfinite(bound) and bound > 0:
            msg['error_bound'] = float(bound)
            msg['confidence'] = conf
        if self.func is None:
            self.fout.write(json.dumps(msg) + '\n')
            self.fout.flush()
        return msg


def elapsed():
    return time.time() - T_START


# ----------------------------------------------------------------------------------------------------------------
# Quasi-random helpers
# ----------------------------------------------------------------------------------------------------------------
from scipy.stats import qmc  # noqa: E402
from scipy.special import ndtri, ndtr  # noqa: E402


def sobol_u(n, d, seed):
    """First n points of an LMS+digital-shift scrambled Sobol' sequence in [0,1)^d (open-interval safe)."""
    s = qmc.Sobol(d, scramble=True, seed=seed)
    m = int(math.ceil(math.log2(max(n, 2))))
    u = s.random_base2(m)[:n]
    return np.clip(u, 1e-15, 1 - 1e-15)


def sobol_normal(n, d, seed):
    return ndtri(sobol_u(n, d, seed))


def complete_basis(V, d, rng):
    """Orthonormal d x d matrix whose first columns span V's columns (V assumed orthonormal)."""
    k = V.shape[1]
    if k >= d:
        return V[:, :d]
    R = rng.standard_normal((d, d - k))
    R -= V @ (V.T @ R)
    Q, _ = np.linalg.qr(R)
    return np.concatenate([V, Q], axis=1)


# ----------------------------------------------------------------------------------------------------------------
# Branch D: gradient-covariance rotation + RQMC
# ----------------------------------------------------------------------------------------------------------------
def fd_gradients(orc, base, fbase, h):
    d = orc.d
    n = len(base)
    pts = (base[:, None, :] + h * np.eye(d)[None, :, :]).reshape(n * d, d)
    fv = orc(pts).reshape(n, d)
    return (fv - fbase[:, None]) / h


def stein_hessian(probes):
    """Average-Hessian estimate from probe values only (Stein: E[f(sZ)(ZZ^T - I)] = s^2 E[Hess f(sZ)])."""
    Ms = None
    tot = 0
    for sc, X, fX in probes:
        Z = X / sc
        fc = fX - fX.mean()
        M = (Z * fc[:, None]).T @ Z / sc ** 2
        Ms = M if Ms is None else Ms + M
        tot += len(X)
    return Ms / max(tot, 1)


D_BASIS = 'hybrid'
D_GAP = 1e-3
D_FD_H = 0.05
OPEN_DIR = 'mean'
PCN_STEPS = 64
PCN_BURN = 32
PCN_STD_EXTRA = 1024
RARE_NB = 1024
RARE_REFIT = True
PRE_G = 10
PRE_ORDER = 'cov'


def jump_normals(orc, P, fP, G, h, info, max_normals=4):
    """Jump-type integrands: boundary points on segments between high- and low-valued probes (bisection on the
    mid level), confirmed as jumps when the value difference persists across a tiny final bracket; normals there by
    shifted bisections along the segment. Returns an orthonormal basis of the span of the normals, or None."""
    d = orc.d
    n = len(P)
    order = np.argsort(-fP)
    low = order[n // 2:]
    top = order[:max(n // 4, 1)]
    top = top[np.random.default_rng(len(P) + d).permutation(len(top))]
    normals = []
    tried = 0
    jumps = 0
    for ia in top[:12]:
        if len(normals) >= max_normals or tried >= 6:
            break
        cost = 22 + d * 16 + 4
        if orc.left < cost + 8192 + 8 * d:
            break
        tried += 1
        a = P[ia]
        ib = low[np.argmin(((P[low] - a) ** 2).sum(1))]
        bpt = P[ib]
        fa, fb = fP[ia], fP[ib]
        if not (fa - fb > 1e-9):
            continue
        mid_level = 0.5 * (fa + fb)
        v = a - bpt
        L = np.linalg.norm(v)
        v = v / L
        lo, hi = 0.0, L
        for _ in range(20):
            m = 0.5 * (lo + hi)
            if orc(bpt + m * v)[0] > mid_level:
                hi = m
            else:
                lo = m
        f_in, f_out = orc(np.stack([bpt + hi * v, bpt + lo * v]))
        if not (f_in - f_out > 0.3 * (fa - fb)):
            continue
        jumps += 1
        sc = bpt + 0.5 * (lo + hi) * v
        thr = 0.5 * (f_in + f_out)
        eps = 0.004
        base = sc[None, :] + eps * np.eye(d)
        dl = np.full(d, -0.03)
        dh = np.full(d, 0.03)
        for _ in range(2):
            cl = orc(base + dl[:, None] * v[None, :]) > thr
            ch = orc(base + dh[:, None] * v[None, :]) > thr
            if (~cl & ch).all():
                break
            dl = np.where(cl, dl * 4, dl)
            dh = np.where(~ch, dh * 4, dh)
        cl = orc(base + dl[:, None] * v[None, :]) > thr
        ch = orc(base + dh[:, None] * v[None, :]) > thr
        ok = ~cl & ch
        if ok.mean() < 0.8:
            continue
        lo_, hi_ = dl.copy(), dh.copy()
        for _ in range(11):
            m = 0.5 * (lo_ + hi_)
            c = orc(base + m[:, None] * v[None, :]) > thr
            hi_ = np.where(c, m, hi_)
            lo_ = np.where(c, lo_, m)
        tk = np.where(ok, 0.5 * (lo_ + hi_), 0.0)
        nv = -tk / eps
        nn = np.linalg.norm(nv)
        if np.isfinite(nn) and nn > 0:
            nv = nv / nn
            if nv @ v < 0:
                nv = -nv
            normals.append(nv)
            if len(normals) >= 3:
                sv = np.linalg.svd(np.array(normals), compute_uv=False)
                if np.sum(sv > 0.05 * sv[0]) < len(normals):
                    break  # the newest normal is dependent: low-dimensional structure confirmed
    info['jump_tests'] = int(tried)
    info['jumps'] = int(jumps)
    if len(normals) < 3 or jumps < max(2, tried // 2):
        return None
    Nm = np.array(normals)
    _, sv, Vt = np.linalg.svd(Nm, full_matrices=False)
    r_eff = int(np.sum(sv > 0.05 * sv[0]))
    info['n_normals'] = len(normals)
    info['normal_rank'] = r_eff
    if r_eff >= len(normals) and NORMAL_RULE == 'dependent':
        return None  # normals independent: no evidence of a low-dimensional jump surface
    return Vt[:r_eff].T


D_NORMALS = True
NORMAL_RULE = 'dependent'


def branch_default(orc, P, fP, rng, info, probes=None):
    d = orc.d
    n_main = 8192 if orc.left >= 8192 + 8 * d else 2 ** int(math.floor(math.log2(max(orc.left - 8 * d, 2))))
    R = (6 * 22 + 4 * (16 * d + 4)) if D_NORMALS else 0
    n_g = int(min(len(P), max(8, (orc.left - n_main - R) // d)))
    G = fd_gradients(orc, P[:n_g], fP[:n_g], D_FD_H)
    Un = jump_normals(orc, P[:n_g], fP[:n_g], G, D_FD_H, info) if D_NORMALS else None
    # spend what is left before the main net on further gradients
    n_more = int(min(len(P) - n_g, max(0, (orc.left - n_main) // d)))
    if n_more > 0:
        G2 = fd_gradients(orc, P[n_g:n_g + n_more], fP[n_g:n_g + n_more], D_FD_H)
        G = np.concatenate([G, G2])
        n_g += n_more
    C = G.T @ G / n_g
    w, V = np.linalg.eigh(C)
    o = np.argsort(-w)
    w, V = w[o], V[:, o]
    if D_BASIS == 'stein' and probes:
        Ms = stein_hessian(probes)
        w2, V2 = np.linalg.eigh(Ms)
        V = V2[:, np.argsort(-np.abs(w2))]
    if D_BASIS == 'hybrid' and probes:
        # keep the gradient directions that stand out from the bulk; order the rest by the Stein Hessian
        k_sig = int(np.sum(w > D_GAP * max(w[0], 1e-300)))
        k_sig = min(k_sig, d)
        info['k_sig'] = k_sig
        if k_sig < d:
            V1 = V[:, :k_sig]
            Ms = stein_hessian(probes)
            Pc = np.eye(d) - V1 @ V1.T
            Mc = Pc @ Ms @ Pc
            w2, V2 = np.linalg.eigh(Mc)
            V2 = V2[:, np.argsort(-np.abs(w2))]
            V2 = V2 - V1 @ (V1.T @ V2)
            V2, _ = np.linalg.qr(V2[:, :d - k_sig])
            V = np.concatenate([V1, V2], axis=1)
    if Un is not None and Un.shape[1] >= 1:
        # boundary normals first, then the previous ordering restricted to their orthogonal complement
        Vc = V - Un @ (Un.T @ V)
        nrm = np.linalg.norm(Vc, axis=0)
        Vc = Vc[:, np.argsort(-nrm)][:, :d - Un.shape[1]]
        Vb, _ = np.linalg.qr(np.concatenate([Un, Vc], axis=1))
        V = Vb
    seed = rng.integers(1 << 31)
    z = sobol_normal(n_main, d, seed) @ V.T
    fz = orc(z)
    info['branch'] = 'D'
    info['n_g'] = n_g
    info['n_main'] = n_main
    est_main = float(np.mean(fz))
    return est_main


# ----------------------------------------------------------------------------------------------------------------
# Line machinery (pre-integration along a direction theta)
# ----------------------------------------------------------------------------------------------------------------
_GL_CACHE = {}


def leggauss(n):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


def phi(t):
    return np.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)


def trunc_normal_gauss(a, b, n, M=160):
    """n-point Gauss rules for the weight phi(t) dt on [a_i, b_i] (discretized Stieltjes + Golub-Welsch).
    Returns nodes (L, n) and weights (L, n); weights sum to Phi(b) - Phi(a)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    L = len(a)
    x, w = leggauss(M)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    T = mid[:, None] + half[:, None] * x[None, :]
    W = half[:, None] * w[None, :] * phi(T)
    mass = W.sum(1)
    ok = mass > 1e-300
    Wn = np.where(ok[:, None], W / np.where(ok, mass, 1.0)[:, None], 1.0 / M)
    alpha = np.zeros((L, n))
    beta = np.zeros((L, n))
    p_prev = np.zeros_like(T)
    p = np.ones_like(T)
    nrm = Wn.sum(1)
    for k in range(n):
        alpha[:, k] = (Wn * T * p * p).sum(1) / nrm
        if k == n - 1:
            break
        p_next = (T - alpha[:, k, None]) * p - (beta[:, k, None] * p_prev if k > 0 else 0.0)
        nrm_next = (Wn * p_next * p_next).sum(1)
        beta[:, k + 1] = nrm_next / nrm
        p_prev, p, nrm = p, p_next, np.maximum(nrm_next, 1e-300)
    J = np.zeros((L, n, n))
    idx = np.arange(n)
    J[:, idx, idx] = alpha
    off = np.sqrt(np.maximum(beta[:, 1:], 0.0))
    J[:, idx[:-1], idx[1:]] = off
    J[:, idx[1:], idx[:-1]] = off
    ev, evec = np.linalg.eigh(J)
    wts = evec[:, 0, :] ** 2 * np.where(ok, mass, 0.0)[:, None]
    ev = np.clip(ev, a[:, None], b[:, None])
    return ev, wts


def line_points(X0, theta, t):
    """Points X0_i + t_i theta for arrays X0 (L, d), t (L,) or (L, m)."""
    t = np.asarray(t, float)
    if t.ndim == 1:
        return X0 + t[:, None] * theta[None, :]
    return (X0[:, None, :] + t[:, :, None] * theta[None, None, :]).reshape(-1, X0.shape[1])


def bisect_lines(orc, X0, theta, lo, hi, nb, positive_at_hi=True, thr=0.0):
    """Vectorized bisection on the predicate f > thr along lines; returns final brackets (lo, hi)."""
    lo = lo.copy()
    hi = hi.copy()
    for _ in range(nb):
        mid = 0.5 * (lo + hi)
        p = orc(line_points(X0, theta, mid)) > thr
        if positive_at_hi:
            hi = np.where(p, mid, hi)
            lo = np.where(p, lo, mid)
        else:
            lo = np.where(p, mid, lo)
            hi = np.where(p, hi, mid)
    return lo, hi


TMAX = 8.5
OPT_NTH = 8
OPT_NB = 12
OPT_NQ = 6
OPT_CALL_MODE = 'preint'
RARE_OPEN_PREINT = True
OPT_EXTRA_GRAD = True
DETECT_SCALES = [(0.75, 512), (1.5, 256), (2.0, 256)]


# ----------------------------------------------------------------------------------------------------------------
# Branch O: option-like integrands (f >= 0, zero on a large set, support monotone along a direction)
# ----------------------------------------------------------------------------------------------------------------
def option_direction(orc, P, fP, rng, info):
    d = orc.d
    pos = np.where(fP > 0)[0]
    vals = fP[pos]
    digital = (vals.max() - vals.min()) <= 1e-9 * max(abs(vals.max()), 1e-300)
    info['digital'] = int(digital)
    if not digital:
        # forward-difference gradients at positive points with mid-range values
        lv = np.log(vals)
        order = pos[np.argsort(np.abs(lv - np.median(lv)))]
        n_th = int(min(len(order), OPT_NTH))
        base = P[order[:n_th]]
        G = fd_gradients(orc, base, fP[order[:n_th]], 1e-4)
        nr = np.linalg.norm(G, axis=1)
        good = nr > 0
        U = G[good] / nr[good, None]
        theta = U.mean(0)
        theta /= np.linalg.norm(theta)
        cos = U @ theta
        keep = cos > 0.5
        if keep.sum() >= 2:
            theta = U[keep].mean(0)
            theta /= np.linalg.norm(theta)
        info['theta_cos_min'] = float(np.min(U @ theta))
        Gp = G[good] - np.outer(G[good] @ theta, theta)
        return theta, Gp, digital, None
    theta = digital_hyperplane(orc, P, fP, rng, info)
    c = float(np.median(vals))
    return theta, None, digital, c


def boundary_points(orc, P, fP, rng, M, nb=22):
    """Distinct (positive, zero) probe pairs; bisection on f > 0 along each segment; returns boundary points."""
    pos = np.where(fP > 0)[0]
    zero = np.where(fP == 0)[0]
    k = int(min(len(zero), max(1, math.ceil(M / max(len(pos), 1)))))
    pairs = []
    sel = pos[rng.permutation(len(pos))[:M]]
    for ip in sel:
        dz = ((P[zero] - P[ip]) ** 2).sum(1)
        for iz in zero[np.argsort(dz)[:k]]:
            pairs.append((ip, iz))
    pairs = pairs[:M]
    ia = np.array([p[0] for p in pairs])
    iz = np.array([p[1] for p in pairs])
    A, Bz = P[ia], P[iz]
    dirs = A - Bz
    lo = np.zeros(len(ia))
    hi = np.ones(len(ia))
    for _ in range(nb):
        mid = 0.5 * (lo + hi)
        p = orc(Bz + mid[:, None] * dirs) > 0
        hi = np.where(p, mid, hi)
        lo = np.where(p, lo, mid)
    return Bz + (0.5 * (lo + hi))[:, None] * dirs, dirs


def digital_hyperplane(orc, P, fP, rng, info):
    d = orc.d
    M = int(d + 16)
    S, dirs = boundary_points(orc, P, fP, rng, M)
    Sc = S - S.mean(0)
    _, sv, Vt = np.linalg.svd(Sc, full_matrices=False)
    theta = Vt[-1]
    if np.mean(dirs @ theta) < 0:
        theta = -theta
    info['hp_resid'] = float(sv[-1] / math.sqrt(len(S)))
    info['hp_cond'] = float(sv[-2] / max(sv[-1], 1e-300))
    return theta


def branch_option(orc, P, fP, rng, info):
    d = orc.d
    info['branch'] = 'O'
    theta, Gp, digital, cval = option_direction(orc, P, fP, rng, info)
    # basis of theta-perp, ordered by projected gradient covariance when available
    if Gp is not None and len(Gp) > 0:
        C = Gp.T @ Gp
        w, V = np.linalg.eigh(C)
        V = V[:, np.argsort(-w)]
        r = int(min(len(Gp), d - 1))
        V = V[:, :r]
        V -= np.outer(theta, theta @ V)
        V, _ = np.linalg.qr(V)
        W = complete_basis(np.concatenate([theta[:, None], V], axis=1), d, rng)[:, 1:]
    else:
        W = complete_basis(theta[:, None], d, rng)[:, 1:]
    if OPT_CALL_MODE == 'rqmc' and not digital:
        n = 8192 if orc.left >= 8192 else 2 ** int(math.floor(math.log2(orc.left)))
        Wf = np.concatenate([theta[:, None], W], axis=1)
        z = sobol_normal(n, d, rng.integers(1 << 31)) @ Wf.T
        info['support'] = 'rqmc'
        return float(np.mean(orc(z)))
    # pilot lines on a grid
    n_pilot = 32
    grid = np.linspace(-7.0, 7.0, 15)
    Xp = sobol_normal(n_pilot, d - 1, rng.integers(1 << 31)) @ W.T
    gv = orc(line_points(Xp, theta, np.tile(grid, (n_pilot, 1)))).reshape(n_pilot, len(grid))
    pos = gv > 0
    # support type: upper set {t >= t*} on every pilot line?
    nonempty = pos.any(1)
    upper = all(np.all(np.diff(row.astype(int)) >= 0) for row in pos) and nonempty.mean() >= 0.5
    info['support'] = 'upper' if upper else 'interval'
    if upper and not digital:
        # kink-vs-jump test on the pilot transitions: 12 bisection steps, then compare the value at the upper end
        # of the final bracket with the value one grid step above the transition (kink: ratio ~ 2^-12)
        rows = [i for i in range(n_pilot) if pos[i].any() and not pos[i].all()]
        if rows:
            j = np.array([int(np.argmax(pos[i])) for i in rows])
            Xr = Xp[rows]
            l2, h2 = bisect_lines(orc, Xr, theta, grid[j - 1], grid[j], 12, True)
            vv = orc(line_points(Xr, theta, np.stack([h2, h2 + 0.5], 1))).reshape(len(rows), 2)
            vh, ref = vv[:, 0], vv[:, 1]
            jump = vh > 0.05 * np.maximum(ref, 1e-300)
            info['jump_frac'] = float(jump.mean())
            kink_only = not bool(jump.any())
        else:
            kink_only = True
        if kink_only:
            # pure kink along the line (call-like): RQMC with theta first, 8192-point net; the budget left over is
            # spent on more gradients at positive probe points to order theta-perp (GPCA with theta forced first)
            n = 8192 if orc.left >= 8192 else 2 ** int(math.floor(math.log2(orc.left)))
            n_more = int(min((orc.left - n) // d, 256))
            posi = np.where(fP > 0)[0]
            if OPT_EXTRA_GRAD and n_more >= 4 and len(posi) > OPT_NTH:
                extra = posi[rng.permutation(len(posi))[:n_more]]
                G2 = fd_gradients(orc, P[extra], fP[extra], 1e-4)
                G2 = G2 - np.outer(G2 @ theta, theta)
                Gall = np.concatenate([Gp, G2]) if Gp is not None and len(Gp) else G2
                C = Gall.T @ Gall
                w, V = np.linalg.eigh(C)
                V = V[:, np.argsort(-w)]
                V -= np.outer(theta, theta @ V)
                r = int(min(len(Gall), d - 1))
                V, _ = np.linalg.qr(V[:, :r])
                W = complete_basis(np.concatenate([theta[:, None], V], axis=1), d, rng)[:, 1:]
                info['n_grad_extra'] = int(len(extra))
            Wf = np.concatenate([theta[:, None], W], axis=1)
            z = sobol_normal(n, d, rng.integers(1 << 31)) @ Wf.T
            info['support'] = 'kink-rqmc'
            info['n_main'] = n
            return float(np.mean(orc(z)))
    nq = OPT_NQ
    if upper:
        trans = []
        for row in pos:
            if row.any() and not row.all():
                j = int(np.argmax(row))
                trans.append(grid[j])
        if trans:
            t_lo = max(-7.5, min(trans) - 1.5)
            t_hi = min(7.5, max(trans) + 0.5)
        else:
            t_lo, t_hi = -3.0, 3.0
        nb = 17 if digital else OPT_NB
        cost_line = 2 + nb + (0 if digital else nq)
        n_lines = int((orc.left - 64) // cost_line)
        n_lines = max(16, n_lines)
        X0 = sobol_normal(n_lines, d - 1, rng.integers(1 << 31)) @ W.T
        L = n_lines
        lo = np.full(L, t_lo)
        hi = np.full(L, t_hi)
        v2 = orc(line_points(X0, theta, np.stack([lo, hi], 1))).reshape(L, 2)
        p_lo = v2[:, 0] > 0
        p_hi = v2[:, 1] > 0
        # lines positive already at t_lo: check -TMAX
        full = np.zeros(L, bool)
        empty = np.zeros(L, bool)
        ix = np.where(p_lo)[0]
        if len(ix):
            vv = orc(line_points(X0[ix], theta, np.full(len(ix), -TMAX))) > 0
            full[ix[vv]] = True
            hi[ix[~vv]] = t_lo
            lo[ix[~vv]] = -TMAX
        ix = np.where(~p_hi & ~p_lo)[0]
        if len(ix):
            vv = orc(line_points(X0[ix], theta, np.full(len(ix), TMAX))) > 0
            empty[ix[~vv]] = True
            lo[ix[vv]] = t_hi
            hi[ix[vv]] = TMAX
        act = np.where(~full & ~empty)[0]
        a = np.full(L, -TMAX)
        if len(act):
            l2, h2 = bisect_lines(orc, X0[act], theta, lo[act], hi[act], nb, True)
            a[act] = 0.5 * (l2 + h2)
        a[empty] = TMAX
        if digital:
            ints = cval * (ndtr(-a) - ndtr(-TMAX))
            ints[empty] = 0.0
        else:
            nodes, wts = trunc_normal_gauss(a, np.full(L, TMAX), nq)
            ne = np.where(~empty)[0]
            vals = orc(line_points(X0[ne], theta, nodes[ne])).reshape(len(ne), nq)
            ints = np.zeros(L)
            ints[ne] = (wts[ne] * vals).sum(1)
        info['n_lines'] = L
        return float(np.mean(ints))
    # interval-type (or sparse) support: pre-integration does not pay; RQMC with theta first
    n = orc.left
    Wf = np.concatenate([theta[:, None], W], axis=1)
    z = sobol_normal(n, d, rng.integers(1 << 31)) @ Wf.T
    fz = orc(z)
    info['n_main'] = n
    return float(np.mean(fz))


def branch_option_interval(orc, theta, W, grid, gv, rng, info, digital, cval):
    d = orc.d
    pos = gv > 0
    rows = np.where(pos.any(1))[0]
    if len(rows):
        tmin = grid[np.min([np.argmax(pos[r]) for r in rows])]
        tmax = grid[np.max([len(grid) - 1 - np.argmax(pos[r][::-1]) for r in rows])]
    else:
        tmin, tmax = -4.0, 4.0
    G = 10
    sgrid = np.linspace(max(-TMAX, tmin - 1.0), min(TMAX, tmax + 1.0), G)
    nq = 8
    est_cost = G + 0.5 * (2 * 17 + nq)
    n_lines = int(max(16, (orc.left - 64) // est_cost))
    sums = 0.0
    cnt = 0
    seed = rng.integers(1 << 31)
    allX = sobol_normal(n_lines, d - 1, seed) @ W.T
    chunk = 128
    i0 = 0
    while i0 < n_lines:
        X0 = allX[i0:i0 + chunk]
        L = len(X0)
        worst = L * (G + 2 * 17 + nq + 4)
        if orc.left < worst:
            break
        gv2 = orc(line_points(X0, theta, np.tile(sgrid, (L, 1)))).reshape(L, G)
        p = gv2 > 0
        ints = np.zeros(L)
        has = np.where(p.any(1))[0]
        if len(has):
            first = np.array([np.argmax(p[r]) for r in has])
            last = np.array([G - 1 - np.argmax(p[r][::-1]) for r in has])
            Xh = X0[has]
            # left end
            lo = np.where(first > 0, sgrid[np.maximum(first - 1, 0)], -TMAX)
            hi = sgrid[first]
            l2, h2 = bisect_lines(orc, Xh, theta, lo, hi, 17, True)
            a = np.where(first > 0, 0.5 * (l2 + h2), -TMAX)
            lo = sgrid[last]
            hi = np.where(last < G - 1, sgrid[np.minimum(last + 1, G - 1)], TMAX)
            l3, h3 = bisect_lines(orc, Xh, theta, lo, hi, 17, False)
            b = np.where(last < G - 1, 0.5 * (l3 + h3), TMAX)
            if digital:
                ints[has] = cval * (ndtr(b) - ndtr(a))
            else:
                nodes, wts = trunc_normal_gauss(a, b, nq)
                vals = orc(line_points(Xh, theta, nodes)).reshape(len(has), nq)
                ints[has] = (wts * vals).sum(1)
        sums += ints.sum()
        cnt += L
        i0 += L
    info['n_lines'] = cnt
    return sums / max(cnt, 1)


# ----------------------------------------------------------------------------------------------------------------
# Branch R: constant jump J on a rare set A:  f = B + J 1_A
# ----------------------------------------------------------------------------------------------------------------
def gauss_logpdf(X):
    return -0.5 * np.sum(X * X, axis=1) - 0.5 * X.shape[1] * math.log(2 * math.pi)


def estimate_jump(orc, xh, xo, thr, nb=44):
    """Bisection on f > thr along the segment from a non-hit xo to a hit xh; returns (J, boundary point)."""
    lo, hi = 0.0, 1.0
    v = xh - xo
    for _ in range(nb):
        mid = 0.5 * (lo + hi)
        if orc(xo + mid * v)[0] > thr:
            hi = mid
        else:
            lo = mid
    fin, fout = orc(np.stack([xo + hi * v, xo + lo * v]))
    if not (fin > thr >= fout):
        return float('nan'), xo + 0.5 * (lo + hi) * v
    return float(fin - fout), xo + 0.5 * (lo + hi) * v


def branch_rare(orc, Ps, fPs, m1, hits, rng, info, n_std=1024):
    """Ps, fPs: all probe points/values (scale-mixture); m1: median of the standard-normal probe values;
    hits: indices of probe points with f > m1 + 37.  Returns an estimate or None (structure check failed)."""
    d = orc.d
    info['branch'] = 'R'
    H = Ps[hits]
    # --- jump size from boundary bisection at up to 3 hits (segment to the closest non-hit standard probe)
    nonhit = np.where(fPs <= m1 + 37.0)[0]
    Js = []
    bpts = []
    for j in range(3):
        # three boundary points: distinct hits if available, otherwise the same hit paired with its j-th nearest
        # non-hit probe (so that the jump is measured at three different boundary points)
        xh = Ps[hits[j % len(hits)]]
        order = nonhit[np.argsort(((Ps[nonhit] - xh) ** 2).sum(1))]
        io = order[min(j // len(hits), len(order) - 1)]
        J, bp = estimate_jump(orc, xh, Ps[io], m1 + 37.0)
        Js.append(J)
        bpts.append(bp)
    Js = np.array(Js)
    Js = Js[np.isfinite(Js)]
    if len(Js) < 3:
        return None
    info['J'] = float(np.median(Js))
    if not (np.all(Js > 30) and (Js.max() - Js.min()) <= 1e-6 * abs(np.median(Js)) + 1e-6):
        info['J_spread'] = float(Js.max() - Js.min())
        return None
    J = float(np.median(Js))
    thr = m1 + 37.0

    def ind(X):
        return orc(X) > thr

    # --- conditional samples of phi restricted to A by pCN chains (reversible for phi|A)
    n1hit = hits[hits < n_std + PCN_STD_EXTRA]
    Hstart = Ps[n1hit] if len(n1hit) >= 2 else H
    S, acc = pcn_samples(orc, Hstart, thr, rng, nch=32, n_steps=PCN_STEPS, burn=PCN_BURN)
    info['pcn_acc'] = acc
    mu = S.mean(0)
    theta = mu / np.linalg.norm(mu)
    # --- shape test: from 4 chain states, go far along +theta; open (half-space-like) if f stays above thr
    k = 4
    Hs = S[rng.integers(0, len(S), k)]
    tt = Hs @ theta
    far = Hs + (38.0 - tt)[:, None] * theta[None, :]
    back = Hs + (-38.0 - tt)[:, None] * theta[None, :]
    still = ind(np.concatenate([far, back]))
    info['open_frac'] = float(still[:k].mean())
    # open (half-space-like) iff A persists far along +theta and is left far along -theta
    open_set = still[:k].mean() >= 0.75 and still[k:].mean() <= 0.25
    # --- background mean E[B] by RQMC on jump-subtracted standard-normal values
    nB = RARE_NB
    ZB = sobol_normal(nB, d, rng.integers(1 << 31))
    fB = orc(ZB)
    Bvals = fB - J * (fB > thr)
    EB = float(np.mean(Bvals))
    info['EB'] = EB
    global OUTS
    OUTS = Ps[:n_std][fPs[:n_std] <= thr]
    if open_set and RARE_OPEN_PREINT:
        if OPEN_DIR == 'hyperplane':
            # boundary points between chain states (inside) and standard non-hit probes (outside); total
            # least-squares plane through them; normal oriented toward the inside
            M = int(d + 16)
            ins = S[rng.integers(0, len(S), M)]
            outs_all = Ps[:n_std][fPs[:n_std] <= thr]
            outs = outs_all[rng.integers(0, len(outs_all), M)]
            dirs = ins - outs
            lo = np.zeros(M)
            hi = np.ones(M)
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                p = orc(outs + mid[:, None] * dirs) > thr
                hi = np.where(p, mid, hi)
                lo = np.where(p, lo, mid)
            Sb = outs + (0.5 * (lo + hi))[:, None] * dirs
            Sc = Sb - Sb.mean(0)
            _, _, Vt = np.linalg.svd(Sc, full_matrices=False)
            th2 = Vt[-1]
            if th2 @ (mu - Sb.mean(0)) < 0:
                th2 = -th2
            info['open_dir_cos'] = float(th2 @ theta)
            theta = th2
        if OPEN_DIR == 'mineig':
            # graph-like open set {x1 > h(v)}: the conditional law is tightest along x1 -> smallest-variance
            # eigenvector of the chain covariance (oriented toward the conditional mean)
            wS, VS = np.linalg.eigh(np.cov(S.T))
            th2 = VS[:, 0]
            if th2 @ mu < 0:
                th2 = -th2
            info['open_dir_cos'] = float(th2 @ theta)
            theta = th2
        pA = rare_preint(orc, S, theta, thr, rng, info)
    else:
        low_dim = False
        nl = None
        if RARE_CLOSED_PREINT and len(OUTS) and d >= 16:
            nl = set_normals(orc, S, OUTS, thr, rng, n_normals=3)
            if len(nl) >= 3:
                sv = np.linalg.svd(np.array(nl), compute_uv=False)
                r = int(np.sum(sv > PRE_SV * sv[0]))
                if r <= 2:
                    nl = nl + set_normals(orc, S, OUTS, thr, rng, n_normals=2)
                    sv = np.linalg.svd(np.array(nl), compute_uv=False)
                    r = int(np.sum(sv > PRE_SV * sv[0]))
                    low_dim = len(nl) >= 5 and r <= 2
                info['closed_rank'] = r
        if low_dim:
            pA = rare_preint(orc, S, theta, thr, rng, info, closed=True, normals=nl)
        else:
            pA = rare_is(orc, S, thr, rng, info)
    info['pA'] = pA
    return EB + J * pA


def pcn_samples(orc, H, thr, rng, nch=32, n_steps=48, burn=16):
    X = H[rng.integers(0, len(H), nch)].copy()
    s = 0.4
    samples = []
    rates = []
    for it in range(n_steps):
        prop = math.sqrt(1 - s * s) * X + s * rng.standard_normal(X.shape)
        acc = orc(prop) > thr
        X[acc] = prop[acc]
        rate = acc.mean()
        rates.append(rate)
        s = float(np.clip(s * math.exp(rate - 0.35), 0.05, 0.99))
        if it >= burn:
            samples.append(X.copy())
    return np.concatenate(samples), float(np.mean(rates))


def set_normals(orc, S, outs, thr, rng, n_normals=4, stop_dependent=False):
    """Normals of the boundary of A = {f > thr} at points found by bisection on segments from inside points S to
    outside points `outs` (shifted bisections along each segment). Returns a list of unit normals."""
    d = orc.d
    normals = []
    ii = rng.permutation(len(S))
    for t in range(min(n_normals, len(S))):
        cost = 24 + d * 17
        if orc.left < cost + 2048:
            break
        a = S[ii[t]]
        o = outs[np.argmin(((outs - a) ** 2).sum(1))]
        v = a - o
        L = np.linalg.norm(v)
        if L <= 0:
            continue
        v = v / L
        lo, hi = 0.0, L
        for _ in range(22):
            m = 0.5 * (lo + hi)
            if orc(o + m * v)[0] > thr:
                hi = m
            else:
                lo = m
        b = o + 0.5 * (lo + hi) * v
        eps = 0.004
        base = b[None, :] + eps * np.eye(d)
        dl = np.full(d, -0.03)
        dh = np.full(d, 0.03)
        for _ in range(2):
            cl = orc(base + dl[:, None] * v[None, :]) > thr
            ch = orc(base + dh[:, None] * v[None, :]) > thr
            if (~cl & ch).all():
                break
            dl = np.where(cl, dl * 4, dl)
            dh = np.where(~ch, dh * 4, dh)
        cl = orc(base + dl[:, None] * v[None, :]) > thr
        ch = orc(base + dh[:, None] * v[None, :]) > thr
        ok = ~cl & ch
        if ok.mean() < 0.8:
            continue
        lo_, hi_ = dl.copy(), dh.copy()
        for _ in range(11):
            m = 0.5 * (lo_ + hi_)
            c = orc(base + m[:, None] * v[None, :]) > thr
            hi_ = np.where(c, m, hi_)
            lo_ = np.where(c, lo_, m)
        nv = -np.where(ok, 0.5 * (lo_ + hi_), 0.0) / eps
        nn = np.linalg.norm(nv)
        if np.isfinite(nn) and nn > 0:
            nv = nv / nn
            normals.append(nv if nv @ v > 0 else -nv)
            if stop_dependent and len(normals) >= 3:
                sv = np.linalg.svd(np.array(normals), compute_uv=False)
                if np.sum(sv > PRE_SV * sv[0]) < len(normals):
                    break
    return normals


PRE_NORMALS = True
PRE_NN = 5
PRE_SV = 0.05
PRE_GC = 16
RARE_CLOSED_PREINT = False
OUTS = None


def rare_preint(orc, H, theta, thr, rng, info, closed=False, normals=None):
    """P(A) for an 'open' set: lines along theta in theta-perp; on each line a grid around the crossing region
    (plus the far ends) and bisection of every transition, so lines that cross several times are handled."""
    d = orc.d
    info['rare_mode'] = 'preint'
    Un = None
    if normals is not None or (PRE_NORMALS and OUTS is not None and len(OUTS)):
        nl = normals if normals is not None else set_normals(orc, H, OUTS, thr, rng, n_normals=PRE_NN)
        info['set_normals'] = len(nl)
        if len(nl) >= 2:
            _, sv, Vt = np.linalg.svd(np.array(nl), full_matrices=False)
            r = int(np.sum(sv > PRE_SV * sv[0]))
            Un = Vt[:max(r, 1)].T
            info['normal_rank'] = int(Un.shape[1])
            # direction inside the span of the normals (closest to the conditional-mean direction)
            th = Un @ (Un.T @ theta)
            if np.linalg.norm(th) > 0.3:
                theta = th / np.linalg.norm(th)
    W = complete_basis(theta[:, None], d, rng)[:, 1:]
    # order theta-perp: the projected conditional mean first (it points into the plane where A varies), then the
    # directions where the conditional covariance departs most from the identity
    Hp = H @ W
    if PRE_ORDER == 'mean_first':
        mp = Hp.mean(0)
        if np.linalg.norm(mp) > 0:
            u0 = mp / np.linalg.norm(mp)
            Hq = Hp - np.outer(Hp @ u0, u0)
            Cq = np.cov(Hq.T)
            w, V = np.linalg.eigh(np.atleast_2d(Cq))
            V = V[:, np.argsort(-np.abs(np.log(np.maximum(w, 1e-6))))]
            V = V - np.outer(u0, u0 @ V)
            V, _ = np.linalg.qr(np.concatenate([u0[:, None], V[:, :-1]], axis=1))
            W = W @ V
        else:
            W = W
    elif PRE_ORDER == 'cov':
        Cp = np.cov(Hp.T)
        w, V = np.linalg.eigh(np.atleast_2d(Cp))
        V = V[:, np.argsort(-np.abs(np.log(np.maximum(w, 1e-6))))]
        W = W @ V
    if Un is not None:
        R = Un - np.outer(theta, theta @ Un)
        Ru, sv, _ = np.linalg.svd(R, full_matrices=False)
        Ru = Ru[:, sv > 1e-6 * max(sv.max(), 1e-300)] if len(sv) else Ru[:, :0]
        if Ru.shape[1]:
            Wr = W - Ru @ (Ru.T @ W)
            nr = np.linalg.norm(Wr, axis=0)
            Wr = Wr[:, np.argsort(-nr)][:, :W.shape[1] - Ru.shape[1]]
            Wn, _ = np.linalg.qr(np.concatenate([Ru, Wr], axis=1))
            W = Wn
    tt = H @ theta
    if closed:
        t_lo = float(max(-TMAX + 0.5, np.min(tt) - 0.5))
        t_hi = float(min(TMAX - 0.5, np.max(tt) + 0.5))
        grid = np.concatenate([[-TMAX], np.linspace(t_lo, t_hi, PRE_GC), [TMAX]])
    else:
        t_lo = float(max(-TMAX + 0.5, np.min(tt) - 2.5))
        t_hi = float(min(TMAX - 0.5, np.max(tt) + 2.0))
        grid = np.concatenate([[-TMAX], np.linspace(t_lo, t_hi, PRE_G), [TMAX]])
    G = len(grid)
    nb = 15
    n_lines = int((orc.left - 64) // (G + 1.03 * nb))
    X0 = sobol_normal(n_lines, d - 1, rng.integers(1 << 31)) @ W.T
    L = n_lines
    gin = (orc(line_points(X0, theta, np.tile(grid, (L, 1)))) > thr).reshape(L, G)
    # transitions between consecutive grid points; keep a prefix of the lines whose bisections fit the budget
    ntr = np.sum(np.diff(gin.astype(int), axis=1) != 0, axis=1)
    keep = int(np.searchsorted(np.cumsum(ntr) * nb, orc.left - 8, side='right'))
    if keep < L:
        L = max(keep, 1)
        X0 = X0[:L]
        gin = gin[:L]
    tr_l, tr_k = np.where(np.diff(gin.astype(int), axis=1) != 0)
    info['multi_lines'] = int(np.sum(np.bincount(tr_l, minlength=L) > 1))
    ups = gin[tr_l, tr_k + 1]
    tstar = np.zeros(len(tr_l))
    if len(tr_l):
        # bisect all transitions at once: predicate "inside" increasing (up) or decreasing (down)
        lo = grid[tr_k].astype(float)
        hi = grid[tr_k + 1].astype(float)
        Xl = X0[tr_l]
        up_ix = np.where(ups)[0]
        dn_ix = np.where(~ups)[0]
        if len(up_ix):
            l2, h2 = bisect_lines(orc, Xl[up_ix], theta, lo[up_ix], hi[up_ix], nb, True, thr)
            tstar[up_ix] = 0.5 * (l2 + h2)
        if len(dn_ix):
            l2, h2 = bisect_lines(orc, Xl[dn_ix], theta, lo[dn_ix], hi[dn_ix], nb, False, thr)
            tstar[dn_ix] = 0.5 * (l2 + h2)
    # integrate the indicator over each line: sum of Phi(exit) - Phi(entry); entry at -TMAX if inside there
    vals = np.where(gin[:, 0], ndtr(TMAX) - ndtr(-TMAX), 0.0) * 0.0
    contrib = np.zeros(L)
    # line value = sum over up-transitions of Phibar(t) - sum over down-transitions of Phibar(t) (+ inside at -TMAX)
    sgn = np.where(ups, 1.0, -1.0)
    np.add.at(contrib, tr_l, sgn * (ndtr(-tstar) - ndtr(-TMAX)))
    contrib += np.where(gin[:, 0], ndtr(TMAX) - ndtr(-TMAX), 0.0)
    info['n_lines'] = L
    return float(np.mean(contrib))


def fit_gauss_spiked(S, wt, neff, infl=1.3):
    """Spiked Gaussian proposal: eigen-directions whose variance differs significantly from 1 and lies outside the
    Marchenko-Pastur band keep their variance (x infl); the others share their mean variance if it is
    significantly below 1, else 1; mean components below 3 standard errors are dropped."""
    d = S.shape[1]
    wt = wt / wt.sum()
    mu = wt @ S
    Xc = S - mu
    C = (Xc * wt[:, None]).T @ Xc
    w, V = np.linalg.eigh(C)
    neff = max(neff, 2.0)
    g = math.sqrt(d / neff)
    se = math.sqrt(2.0 / neff)
    lw = np.log(np.maximum(w, 1e-12))
    sig = (np.abs(lw) > 3 * se) & ((w < max(1 - g, 0.0) ** 2) | (w > (1 + g) ** 2))
    w2 = np.where(sig, w * infl, 1.0)
    rest = ~sig
    if rest.sum() >= 1:
        vbar = float(np.mean(w[rest]))
        if vbar < 1.0 - 3 * se / math.sqrt(rest.sum()):
            w2[rest] = vbar * infl
    m_c = V.T @ mu
    sem = np.sqrt(np.maximum(w, 1e-12) / neff)
    m_c = np.where(np.abs(m_c) > 3 * sem, m_c, 0.0)
    mu = V @ m_c
    w2 = np.clip(w2, 0.01, 4.0)
    Lc = V * np.sqrt(w2)[None, :]
    Linv = V / np.sqrt(w2)[None, :]
    return mu, Lc, Linv, float(np.sum(np.log(w2)))


FIT = 'mp'


def fit_gauss(S, wt, neff, infl=1.2):
    if FIT == 'spiked':
        return fit_gauss_spiked(S, wt, neff)
    """Gaussian proposal from (weighted) samples. Covariance eigenvalues inside the Marchenko-Pastur noise band
    of the bulk are replaced by the bulk mean; the rest are kept; all are inflated by `infl`."""
    d = S.shape[1]
    wt = wt / wt.sum()
    mu = wt @ S
    Xc = S - mu
    C = (Xc * wt[:, None]).T @ Xc
    w, V = np.linalg.eigh(C)
    g = math.sqrt(d / max(neff, 2.0))
    med = float(np.median(w))
    lo_b, hi_b = med * max(1 - g, 0.0) ** 2, med * (1 + g) ** 2
    bulk = (w >= lo_b) & (w <= hi_b)
    w = w.copy()
    if bulk.sum() >= 2:
        w[bulk] = float(np.mean(w[bulk]))
    # mean: drop components below 3 standard errors
    m_c = V.T @ mu
    se = np.sqrt(np.maximum(w, 1e-12) / max(neff, 2.0))
    m_c = np.where(np.abs(m_c) > 3 * se, m_c, 0.0)
    mu = V @ m_c
    w2 = np.clip(w * infl, 0.01, 4.0)
    Lc = V * np.sqrt(w2)[None, :]
    Linv = V / np.sqrt(w2)[None, :]
    return mu, Lc, Linv, float(np.sum(np.log(w2)))


def rare_is(orc, H, thr, rng, info):
    """P(A) by defensive-mixture importance sampling with a Gaussian fitted to pCN samples of phi restricted to A."""
    d = orc.d
    info['rare_mode'] = 'is'
    S = H
    mu, Lc, Linv, logdet = fit_gauss(S, np.ones(len(S)), len(S) / 6.0)
    # one refit from weighted proposal samples (cross-entropy step with likelihood-ratio weights on hits)
    nr = 1536 if RARE_REFIT else 0
    Ur = sobol_normal(max(nr, 1), d, rng.integers(1 << 31))[:nr]
    Zr = mu[None, :] + Ur @ Lc.T
    hr = orc(Zr) > thr if nr > 0 else np.zeros(0, bool)
    info['refit_hits'] = int(hr.sum())
    if hr.sum() >= 20:
        lp = gauss_logpdf(Zr[hr])
        Yr = (Zr[hr] - mu[None, :]) @ Linv
        lq = -0.5 * np.sum(Yr * Yr, axis=1) - 0.5 * d * math.log(2 * math.pi) - 0.5 * logdet
        wr = np.exp(lp - lq - np.max(lp - lq))
        ess = wr.sum() ** 2 / (wr ** 2).sum()
        info['refit_ess'] = float(ess / nr)
        Sall = np.concatenate([S, Zr[hr]])
        wall = np.concatenate([np.full(len(S), wr.sum() / len(S) * 0.5), wr])
        mu, Lc, Linv, logdet = fit_gauss(Sall, wall, min(len(S) / 6.0 + ess, len(Sall)))
    n_left = orc.left
    n0 = min(2048, n_left // 4)
    if RARE_REFIT and (hr.sum() < 20 or info.get('refit_ess', 0.0) < 0.01):
        n0 = n_left  # proposal unusable: plain RQMC on the indicator (alpha0 = 1)
    n1 = n_left - n0
    Z0 = sobol_normal(n0, d, rng.integers(1 << 31))
    U1 = sobol_normal(max(n1, 1), d, rng.integers(1 << 31))[:n1]
    Z1 = mu[None, :] + U1 @ Lc.T
    # main phase is independent of the fit: defensive deterministic mixture of n0 phi-points and n1 q-points,
    # balance-heuristic weights w = phi / (a0 phi + a1 q) <= 1/a0
    hv = np.concatenate([orc(Z0) > thr, orc(Z1) > thr if n1 > 0 else np.zeros(0, bool)])
    Z = np.concatenate([Z0, Z1])
    lp = gauss_logpdf(Z)
    Y = (Z - mu[None, :]) @ Linv
    lq = -0.5 * np.sum(Y * Y, axis=1) - 0.5 * d * math.log(2 * math.pi) - 0.5 * logdet
    ntot = n0 + n1
    a0 = n0 / ntot
    mx = np.maximum(lp, lq)
    wts = np.exp(lp - mx) / (a0 * np.exp(lp - mx) + (1 - a0) * np.exp(lq - mx))
    hitv = hv
    info['n_is'] = int(ntot)
    info['ess_frac'] = float((wts[hitv].sum() ** 2) / max((wts[hitv] ** 2).sum(), 1e-300) / max(hitv.sum(), 1))
    return float(np.mean(hitv * wts))


# ----------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------
def solve(orc, info):
    d = orc.d
    rng = np.random.default_rng([orc.seed, 20261130])
    # probe: i.i.d. standard normal points (classification, rare-set detection, gradient base points)
    n_probe = 1024
    P = rng.standard_normal((n_probe, d))
    fP = orc(P)
    info['probe_mean'] = float(np.mean(fP))
    zero_frac = float(np.mean(fP == 0.0))
    med = float(np.median(fP))
    info['zero_frac'] = zero_frac
    if zero_frac >= 0.01 and np.min(fP) >= 0 and np.any(fP > 0):
        info['class'] = 'option'
        return branch_option(orc, P, fP, rng, info)
    # rare-set detection: scale mixture of additional probes
    scales = DETECT_SCALES
    Ps = [P]
    fPs = [fP]
    probes = [(1.0, P, fP)]
    for sc, nn in scales:
        Zs = sc * rng.standard_normal((nn, d))
        Ps.append(Zs)
        fPs.append(orc(Zs))
        probes.append((sc, Zs, fPs[-1]))
    Pall = np.concatenate(Ps)
    fall = np.concatenate(fPs)
    hits = np.where(fall > med + 37.0)[0]
    info['n_hits'] = int(len(hits))
    if len(hits):
        info['class'] = 'rare'
        est = branch_rare(orc, Pall, fall, med, hits, rng, info)
        if est is not None and np.isfinite(est):
            return est
        info['class'] = 'rare-fallback'
    else:
        info['class'] = 'default'
    return branch_default(orc, P, fP, rng, info, probes)


def rescue(orc, info):
    """After an unexpected failure: plain scrambled-Sobol' RQMC with the remaining budget (largest power of two),
    falling back to the probe mean when nothing is left."""
    try:
        if orc.left >= 64 and elapsed() < 20.0:
            n = 2 ** int(math.floor(math.log2(orc.left)))
            z = sobol_normal(n, orc.d, (orc.seed * 7919 + 17) % (1 << 31))
            v = orc(z)
            info['rescue_n'] = n
            return float(np.mean(v))
    except Exception:
        log(traceback.format_exc())
    return info.get('probe_mean', 0.0)


def main():
    orc = Oracle(sys.stdin, sys.stdout)
    info = {}
    est = None
    try:
        est = solve(orc, info)
    except Exception:
        log(traceback.format_exc())
        est = None
    if est is None or not np.isfinite(est):
        est = rescue(orc, info)
    if est is None or not np.isfinite(est):
        est = info.get('probe_mean', 0.0)
        if not np.isfinite(est):
            est = 0.0
    log(json.dumps({k: v for k, v in info.items() if isinstance(v, (int, float, str))}), f'used={orc.used}',
        f't={elapsed():.2f}s')
    orc.result(est)


if __name__ == '__main__':
    main()
