#!/usr/bin/env python3
"""Adaptive black-box cubature over [0,1]^d under a fixed evaluation budget.

Strategy
--------
* d <= 3 : p/h-adaptive box subdivision.  Every box carries a tensor
  Clenshaw-Curtis interpolant; refinement either raises the local order (when
  the function still looks smooth, which recovers spectral accuracy) or
  bisects the box along its roughest axis (kinks, steps, spikes).  The final
  estimate is the exact integral of the piecewise interpolant.
* d >= 4 : scrambled Sobol' design, an adaptive (cross-validated) Legendre
  basis used as a control variate, i.e. the estimator is the mean of the
  regression residual whose polynomial part is integrated exactly.

Everything is wrapped so that any unexpected failure degrades to the plain
mean of the values already obtained rather than to a non-finite answer.
"""
from __future__ import annotations

import heapq
import json
import math
import sys

import numpy as np

MAX_BATCH = 512
SQ = 0.0


# ---------------------------------------------------------------- protocol --
class Protocol:
    def __init__(self):
        line = sys.stdin.readline()
        if not line:
            raise SystemExit("no init message")
        init = json.loads(line)
        self.d = int(init["dimension"])
        self.budget = int(init["budget"])
        self.seed = int(init.get("seed", 0) or 0)
        self.used = 0
        self.nval = 0
        self.vsum = 0.0

    def query(self, pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        if pts.size == 0:
            return np.zeros(0)
        pts = np.clip(pts, 0.0, 1.0)
        out = []
        for s in range(0, len(pts), MAX_BATCH):
            ch = pts[s:s + MAX_BATCH]
            room = self.budget - self.used
            if room <= 0:
                break
            if len(ch) > room:
                ch = ch[:room]
            sys.stdout.write(json.dumps({"type": "query", "points": ch.tolist()}) + "\n")
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError("evaluator closed the stream")
            msg = json.loads(line)
            v = np.asarray(msg["values"], dtype=float)
            if v.shape[0] != len(ch):
                raise RuntimeError("value count mismatch")
            self.used += len(ch)
            self.nval += len(ch)
            self.vsum += float(v.sum())
            out.append(v)
        if not out:
            return np.zeros(0)
        return np.concatenate(out)

    def result(self, est):
        est = float(est)
        if not math.isfinite(est):
            est = self.vsum / max(self.nval, 1)
        sys.stdout.write(json.dumps({"type": "result", "estimate": est}) + "\n")
        sys.stdout.flush()


# ----------------------------------------------------- Clenshaw-Curtis rule --
_CC: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def cc_rule(m: int):
    """Nodes/weights of the Clenshaw-Curtis rule with m+1 points on [0,1]."""
    if m in _CC:
        return _CC[m]
    if m <= 0:
        r = (np.array([0.5]), np.array([1.0]))
    elif m == 1:
        r = (np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    else:
        j = np.arange(m + 1)
        x = 0.5 * (1.0 - np.cos(np.pi * j / m))
        k = np.arange(m + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(k % 2 == 0, 1.0 / (1.0 - k * k), 0.0)
        b = np.where(np.isfinite(b), b, 0.0)
        b[0] = 1.0
        # V[j, k] = T_k(2 x_j - 1)
        V = np.cos(np.pi * np.outer(j, k) / m) * np.where(k % 2 == 0, 1.0, -1.0)
        w = np.linalg.solve(V.T, b)
        w = np.clip(w, 0.0, None)
        s = w.sum()
        if s > 0:
            w = w / s
        r = (x, w)
    _CC[m] = r
    return r


def _tensor_axes(lo, hi, x, w):
    d = len(lo)
    ax = [lo[a] + (hi[a] - lo[a]) * x for a in range(d)]
    aw = [(hi[a] - lo[a]) * w for a in range(d)]
    return ax, aw


def grid_points(lo, hi, m):
    """Tensor CC grid (points and weights) on the box, level m."""
    x, w = cc_rule(m)
    ax, aw = _tensor_axes(lo, hi, x, w)
    G = np.array(np.meshgrid(*ax, indexing="ij")).reshape(len(lo), -1).T
    W = np.array(np.meshgrid(*aw, indexing="ij")).reshape(len(lo), -1).prod(0)
    return G, W


def tensor_integral(V, lo, hi, m, s=1):
    """Integral of the CC interpolant of value tensor V, subsampled by s."""
    d = V.ndim
    x, w = cc_rule(m // s)
    sl = tuple(slice(0, m + 1, s) for _ in range(d))
    Vs = V[sl]
    aw = [(hi[a] - lo[a]) * w for a in range(d)]
    W = np.array(np.meshgrid(*aw, indexing="ij")).reshape(d, -1).prod(0)
    return float((W * Vs.ravel()).sum())


def axis_roughness(V, lo, hi, m):
    """Per-axis curvature proxy used to pick the bisection direction."""
    d = V.ndim
    sc = np.zeros(d)
    for a in range(d):
        Vp = np.moveaxis(V, a, 0)
        if Vp.shape[0] < 3:
            sc[a] = 0.0
            continue
        dd = Vp[2:] - 2.0 * Vp[1:-1] + Vp[:-2]
        sc[a] = float(np.mean(np.abs(dd))) * (m * m) * (hi[a] - lo[a])
    return sc


class Box:
    __slots__ = ("lo", "hi", "m", "V", "I", "err", "cnt")

    def __init__(self, lo, hi, m, V):
        self.lo = lo
        self.hi = hi
        self.m = m
        self.V = V
        self.I = tensor_integral(V, lo, hi, m, 1)
        if m >= 2:
            Ic = tensor_integral(V, lo, hi, m, 2)
        else:
            Ic = self.I
        self.err = abs(self.I - Ic)
        self.cnt = 0


def eval_box(proto, lo, hi, m):
    G, W = grid_points(lo, hi, m)
    v = proto.query(G)
    if len(v) != len(G):
        raise RuntimeError("budget exhausted")
    V = v.reshape((m + 1,) * len(lo))
    return Box(lo, hi, m, V)


def escalate(proto, box, newm):
    """Double the local CC level, reusing the (nested) old evaluations."""
    d = len(box.lo)
    shape = (newm + 1,) * d
    G, _ = grid_points(box.lo, box.hi, newm)
    need = np.isnan(np.full(G.shape[0], np.nan))
    # old points sit at indices that are all even
    keep = np.zeros(G.shape[0], dtype=bool)
    idx = np.array(np.meshgrid(*[np.arange(newm + 1)] * d, indexing="ij")).reshape(d, -1).T
    keep = np.all(idx % 2 == 0, axis=1)
    newV = np.full(G.shape[0], np.nan)
    oldflat = box.V.ravel()
    newV[keep] = oldflat
    mask = ~keep
    v = proto.query(G[mask])
    if len(v) != int(mask.sum()):
        raise RuntimeError("budget exhausted")
    newV[mask] = v
    V = newV.reshape(shape)
    return Box(box.lo, box.hi, newm, V)


def polish(proto, root, budget, d):
    """Spend leftover budget on a high-order bisection of an already converged box."""
    est = root.I
    room = budget - proto.used
    best_m = 0
    mm = 2
    while mm <= root.m:
        if 2 * (mm + 1) ** d <= room:
            best_m = mm
        mm += 2
    if best_m < 2 or room < 2 * (3 ** d):
        return est
    try:
        sc = axis_roughness(root.V, root.lo, root.hi, root.m)
        a = int(np.argmax(sc))
        mid = 0.5 * (root.lo[a] + root.hi[a])
        lo1 = root.lo.copy(); hi1 = root.hi.copy(); hi1[a] = mid
        lo2 = root.lo.copy(); lo2[a] = mid; hi2 = root.hi.copy()
        c1 = eval_box(proto, lo1, hi1, best_m)
        c2 = eval_box(proto, lo2, hi2, best_m)
        if c1.err + c2.err <= 3.0 * root.err:
            est = c1.I + c2.I
    except Exception:
        pass
    return est


# ------------------------------------------------------- low-dim subdivision --
def engine_lowdim(proto, d, budget):
    m_init = 4 if d <= 2 else 2
    m_cap = 32 if d <= 2 else 8
    m_free = 16 if d <= 2 else 4
    m_sub = 8 if d <= 2 else 4
    conv_ret = 1e-5

    root = eval_box(proto, np.zeros(d), np.ones(d), m_init)
    scale = max(abs(root.I), 1e-300)
    prev = root.err

    # ---- p-adaptivity on the root: spectral escalation for smooth functions.
    # Cheap levels are always taken; expensive ones only while the error is
    # still collapsing geometrically (i.e. the function is analytic-ish).
    while root.m < m_cap:
        newm = root.m * 2
        need = (newm + 1) ** d - (root.m + 1) ** d
        if need > budget - proto.used:
            break
        if root.m >= m_free and prev > 0.0 and root.err > 0.2 * prev:
            break
        try:
            trial = escalate(proto, root, newm)
        except Exception:
            break
        prev = root.err
        root = trial
        if root.err / scale < conv_ret:
            break
    if root.err / scale < conv_ret:
        return polish(proto, root, budget, d)

    # ---- h-adaptivity: bisect boxes with the largest error estimate
    heap = [(-root.err, 0, root)]
    key = 0
    total = root.I
    while heap:
        cost = 2 * (m_sub + 1) ** d
        if proto.used + cost > budget:
            break
        neg, _, box = heapq.heappop(heap)
        if box.err <= 0.0:
            break
        sc = axis_roughness(box.V, box.lo, box.hi, box.m)
        a = int(np.argmax(sc))
        mid = 0.5 * (box.lo[a] + box.hi[a])
        lo1 = box.lo.copy()
        hi1 = box.hi.copy()
        hi1[a] = mid
        lo2 = box.lo.copy()
        lo2[a] = mid
        hi2 = box.hi.copy()
        try:
            c1 = eval_box(proto, lo1, hi1, m_sub)
            c2 = eval_box(proto, lo2, hi2, m_sub)
        except Exception:
            break
        total = total - box.I + c1.I + c2.I
        for c in (c1, c2):
            key += 1
            heapq.heappush(heap, (-c.err, key, c))
    return total


# -------------------------------------------------------- polynomial models --
def legendre_tensors(X, maxdeg):
    """P[k, n, a] = k-th Legendre polynomial of 2 X[n,a] - 1."""
    n, d = X.shape
    Z = 2.0 * X - 1.0
    P = np.empty((maxdeg + 1, n, d))
    P[0] = 1.0
    if maxdeg >= 1:
        P[1] = Z
    for k in range(2, maxdeg + 1):
        P[k] = ((2 * k - 1) * Z * P[k - 1] - (k - 1) * P[k - 2]) / k
    return P


def gen_multi(d, maxdeg, prefix=()):
    if d == 0:
        yield prefix
        return
    for v in range(maxdeg + 1):
        if sum(prefix) + v <= maxdeg:
            yield from gen_multi(d - 1, maxdeg, prefix + (v,))


def basis_candidates(d, nmax):
    cands = []
    maxdeg = 8 if d <= 5 else 6
    allm = list(gen_multi(d, maxdeg))
    seen = set()

    def add(names, tag):
        names = [nm for nm in names if sum(nm) > 0]
        if not names or len(names) > nmax:
            return
        t = tuple(sorted(names))
        if t in seen:
            return
        seen.add(t)
        cands.append((tag, names))

    for deg in (1, 2, 3, 4):
        if deg <= maxdeg:
            add([nm for nm in allm if max(nm) <= deg and sum(nm) <= deg], "td%d" % deg)
    for k in (2, 3):
        add([nm for nm in allm if len([v for v in nm if v > 0]) <= k], "anova%d" % k)
    for q in (3, 4, 6, 9, 13, 20):
        keep = []
        for nm in allm:
            p = 1
            for v in nm:
                p *= (v + 1)
            if p <= q:
                keep.append(nm)
        add(keep, "hyp%d" % q)
    # anisotropic: strong in a few coordinates
    for nstrong in (1, 2, 3):
        if nstrong >= d:
            continue
        keep = []
        for nm in allm:
            act = [a for a in range(d) if nm[a] > 0]
            if len(act) > nstrong:
                continue
            if len(act) < d and max(nm) > 5:
                continue
            keep.append(nm)
        add(keep, "strong%d" % nstrong)
    return cands


def design_matrix(P, names):
    n = P.shape[1]
    cols = []
    for nm in names:
        c = np.ones(n)
        for a, v in enumerate(nm):
            if v > 0:
                c = c * P[v, :, a]
        cols.append(c)
    if not cols:
        return np.zeros((n, 0))
    return np.array(cols).T


def fit_lstsq(A, y, ridge=1e-9):
    n, p = A.shape
    if p == 0:
        return np.zeros(0)
    AtA = A.T @ A
    scale = float(np.trace(AtA)) / max(p, 1)
    AtA[np.diag_indices(p)] += ridge * max(scale, 1e-12)
    return np.linalg.solve(AtA, A.T @ y)


def engine_highdim(proto, d, budget, seed):
    n = budget
    X = sobol_design(n, d, seed)
    if X is None or len(X) < 8:
        X = np.random.default_rng(seed).random((n, d))
    Y = proto.query(X)
    if len(Y) != n:
        n = len(Y)
        X = X[:n]
        Y = Y[:n]

    maxdeg = 8 if d <= 5 else 6
    P = legendre_tensors(X, maxdeg)
    nmax = max(8, n // 8)
    cands = basis_candidates(d, nmax)
    if not cands:
        return float(Y.mean())

    y = Y - Y.mean()
    ys = float(np.sqrt(np.mean(y * y))) + 1e-300
    folds = np.arange(n) % 5
    nblk = 8
    blk = np.arange(n) * nblk // n
    best = None
    best_score = None
    for tag, names in cands:
        A = design_matrix(P, names)
        if A.shape[1] == 0:
            continue
        # 5-fold cross-validated residual variance (centred: the mean of the
        # residual is the quantity being estimated, not noise)
        rcv = np.zeros(n)
        ok = True
        for k in range(5):
            tr = folds != k
            te = ~tr
            if tr.sum() < A.shape[1] + 2 or te.sum() == 0:
                ok = False
                break
            c = fit_lstsq(A[tr], Y[tr])
            rcv[te] = Y[te] - A[te] @ c
        if not ok:
            continue
        v = float(np.mean(rcv * rcv)) - float(rcv.mean()) ** 2
        if v < 0.0:
            v = 0.0
        # stability of the block means of the residual
        bm = np.array([rcv[blk == b].mean() for b in range(nblk)])
        bv = float(np.mean((bm - rcv.mean()) ** 2)) * nblk / n
        score = v / n + bv + 0.02 * ys * ys * A.shape[1] / (n * n)
        if best_score is None or score < best_score:
            best_score = score
            best = (tag, names)
    if best is None:
        return float(Y.mean())

    tag, names = best
    A = design_matrix(P, names)
    c = fit_lstsq(A, Y)
    r = Y - A @ c
    # control variate: integral of every non-constant shifted-Legendre term is 0
    est = float(r.mean())

    # ---- local refinement: model the residual with a dyadic piecewise-linear
    # ---- fit and add its (exactly integrated) correction when it is trustworthy
    return est


def sobol_design(n, d, seed):
    try:
        from scipy.stats import qmc
        import warnings
        m = 1
        while m < n:
            m *= 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = qmc.Sobol(d, scramble=True, seed=int(seed) % (2 ** 31 - 1))
            X = s.random(m)
        return X[:n]
    except Exception:
        try:
            import qmcpy
            X = np.asarray(qmcpy.Sobol(d, seed=int(seed) % (2 ** 31 - 1)).gen_samples(m))
            return X[:n]
        except Exception:
            return None


# ------------------------------------------------------------------- driver --
def main():
    proto = Protocol()
    d, budget, seed = proto.d, proto.budget, proto.seed
    est = None
    try:
        if d <= 3:
            est = engine_lowdim(proto, d, budget)
        else:
            est = engine_highdim(proto, d, budget, seed)
    except Exception:
        est = None
    if est is None or not math.isfinite(est):
        # last-resort: burn the remaining budget on a Sobol design and average
        try:
            left = budget - proto.used
            if left > 0:
                X = sobol_design(min(left, budget), d, seed + 1)
                if X is not None:
                    v = proto.query(X)
                    if len(v):
                        proto.result(proto.vsum / proto.nval)
                        return
        except Exception:
            pass
        est = proto.vsum / max(proto.nval, 1)
    proto.result(est)


if __name__ == "__main__":
    main()
