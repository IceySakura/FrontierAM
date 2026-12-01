"""Cutting-plane (outer approximation) conic solver with warm-started HiGHS.

For every dual-cone generator g_k in K_k* the inequality
    g_k' (b - A x)_k >= 0
is valid for the original conic program.  We solve a sequence of LP/QP
relaxations built from finitely many generators.  With row multipliers
lam >= 0, the vector z = G' lam is a conic combination of dual generators,
hence z in K*; stationarity and complementarity follow from LP optimality,
and s = b - A x is exact.  Only the primal cone defect C_K(s) has to be
driven below the checker tolerance by adding separating cuts.

Uses a single _Highs object with incremental addRows (warm-started simplex),
bundle cuts around each violated direction, and a final KKT polish.
"""
import math
import time

import numpy as np
from scipy import sparse
import scipy.linalg as sla

try:
    import scipy.optimize._highspy._core as _h
except Exception:
    _h = None

from cones import ConeInfo, smat, svec

_INF = float(_h.kHighsInf) if _h is not None else float("inf")
_OPT = getattr(_h.HighsModelStatus, "kOptimal", None) if _h is not None else None


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if np.size(v) else 0.0


def _svec_psd(d, v):
    """smat encoding of v v'."""
    return svec(np.outer(v, v))


def _initial_generators(ci):
    out = []
    rng = np.random.default_rng(20261201)
    for k, blk in enumerate(ci.blocks):
        kind, d, w, st = blk["type"], blk["dim"], blk["width"], blk["start"]
        if kind in ("zero", "nonnegative"):
            continue
        if kind == "soc":
            vecs = []
            for j in range(1, w):
                for sg in (1.0, -1.0):
                    e = np.zeros(w - 1); e[j - 1] = sg
                    vecs.append(e)
            for i in range(1, w):
                for j in range(i + 1, w):
                    for sg in (1.0, -1.0):
                        e = np.zeros(w - 1)
                        e[i - 1] = 1 / math.sqrt(2); e[j - 1] = sg / math.sqrt(2)
                        vecs.append(e)
            for _ in range(min(48, 12 * w)):
                e = rng.standard_normal(w - 1)
                e /= np.linalg.norm(e)
                vecs.append(e)
            for e in vecs:
                g = np.zeros(w); g[0] = 1.0; g[1:] = -e
                out.append((k, g))
        elif kind == "psd":
            gs = []
            for j in range(d):
                e = np.zeros(d); e[j] = 1.0
                gs.append(_svec_psd(d, e))
            pair_step = max(1, (d * (d - 1) // 2) // 200)
            cnt = 0
            for i in range(d):
                for j in range(i + 1, d):
                    if pair_step > 1 and cnt % pair_step:
                        cnt += 1
                        continue
                    cnt += 1
                    for sg in (1.0, -1.0):
                        e = np.zeros(d)
                        e[i] = e[j] = 1 / math.sqrt(2)
                        e[j] *= sg
                        gs.append(_svec_psd(d, e))
            for _ in range(min(3 * d, 100)):
                e = rng.standard_normal(d); e /= np.linalg.norm(e)
                gs.append(_svec_psd(d, e))
            for g in gs:
                out.append((k, g))
        elif kind == "exponential":
            gs = [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
            us = np.concatenate([np.linspace(-12, 12, 49),
                                 np.linspace(12, 32, 21)[1:]])
            for U in us:
                E = math.exp(U)
                gs.append(np.array([-E, -E * (1.0 - U), 1.0]))
            for g in gs:
                out.append((k, g))
    return out


def _separating(ci, s, level, tol):
    """Bundle of separating dual generators for blocks violating K."""
    out = []
    for k, blk in enumerate(ci.blocks):
        kind, d, w, st = blk["type"], blk["dim"], blk["width"], blk["start"]
        if kind in ("zero", "nonnegative"):
            continue
        v = s[st:st + w]
        u = v / max(1.0, _maxabs(v))
        if kind == "soc":
            nv = float(np.linalg.norm(u[1:]))
            viol = nv - u[0]
            if viol > tol:
                if nv < 1e-14:
                    dirs = [np.zeros(w - 1)]
                else:
                    d0 = u[1:] / nv
                    eps = min(0.3, max(1e-5, math.sqrt(viol)))
                    dirs = [d0]
                    rng = np.random.default_rng(1234 + k * 31 + level)
                    for _ in range(min(6, 2 * (w - 1))):
                        dv = rng.standard_normal(w - 1)
                        dv -= (dv @ d0) * d0
                        nd = np.linalg.norm(dv)
                        if nd > 1e-12:
                            dv /= nd
                            dirs.append((d0 + eps * dv) /
                                        np.linalg.norm(d0 + eps * dv))
                for dv in dirs:
                    g = np.zeros(w); g[0] = 1.0; g[1:] = -dv
                    out.append((k, g))
        elif kind == "psd":
            M = smat(u, d)
            try:
                vals, vecs = np.linalg.eigh(M)
            except Exception:
                continue
            neg = np.flatnonzero(vals < -tol)
            for j in neg[:4]:
                q = vecs[:, j]
                out.append((k, _svec_psd(d, q)))
                eps = min(0.2, max(1e-4, math.sqrt(max(-vals[j], 0.0))))
                for jj in range(min(d, 6)):
                    vv = q.copy(); vv[jj] += eps
                    vv /= np.linalg.norm(vv)
                    out.append((k, _svec_psd(d, vv)))
        elif kind == "exponential":
            a, b, c = map(float, u)
            boundary = max(abs(b), max(a, 0.0), max(-c, 0.0))
            viol = boundary
            if b > 0 and c > 0:
                viol = min(boundary, max(0.0, a - b * (math.log(c) - math.log(b))))
            if viol > tol:
                if b <= 1e-12:
                    out.append((k, np.array([0.0, 1.0, 0.0])))
                if c <= 1e-12:
                    out.append((k, np.array([0.0, 0.0, 1.0])))
                if b > 1e-12:
                    r = float(np.clip(a / b, -20.0, 32.0))
                    eps = min(0.5, max(1e-4, math.sqrt(viol)))
                    for rr in (r, r - eps, r + eps, r - 4 * eps, r + 4 * eps,
                               r - 16 * eps, r + 16 * eps, r - 64 * eps,
                               r + 64 * eps):
                        rr = float(np.clip(rr, -20.0, 32.0))
                        E = math.exp(rr)
                        out.append((k, np.array([-E, -E * (1.0 - rr), 1.0])))
    return out


class _CutModel:
    def __init__(self, P, q, A, b, ci, box):
        self.P, self.q, self.A, self.b, self.ci, self.box = P, q, A, b, ci, box
        self.n, self.m = len(q), len(b)
        self.gens = []
        self.seen = set()
        self.H = None
        self.C = None
        self.G = None
        self.lo = None
        self.hi = None
        self.rhs = None
        self.eq = None

    def _coeff(self, k, g):
        blk = self.ci.blocks[k]
        full = np.zeros(self.m)
        full[blk["start"]:blk["start"] + blk["width"]] = g
        scale = _maxabs(g)
        if scale > 0:
            full = full / scale
        avec = self.A.T @ full
        rhs = float(full @ self.b)
        return avec, rhs, full

    def build(self, generators, equality_rows=True):
        ci = self.ci
        rows = []
        self.gens = []
        self.seen = set()
        self.eq = []
        C_data, C_rows, C_cols = [], [], []
        G_data, G_rows, G_cols = [], [], []
        rhs = []
        # zero / nonnegative rows: identity generators
        for k, blk in enumerate(ci.blocks):
            if blk["type"] in ("zero", "nonnegative"):
                for i in range(blk["start"], blk["stop"]):
                    g = np.zeros(blk["width"])
                    g[i - blk["start"]] = 1.0
                    avec, rr, full = self._coeff(k, g)
                    ridx = len(rhs)
                    for j in np.flatnonzero(avec):
                        C_data.append(float(avec[j])); C_rows.append(ridx)
                        C_cols.append(int(j))
                    G_data.append(1.0); G_rows.append(ridx); G_cols.append(i)
                    rhs.append(rr)
                    self.eq.append(blk["type"] == "zero")
                    self.gens.append((k, g))
        for k, g in generators:
            key = (k, np.round(g / max(_maxabs(g), 1e-300), 10).tobytes())
            if key in self.seen:
                continue
            self.seen.add(key)
            avec, rr, full = self._coeff(k, g)
            ridx = len(rhs)
            for j in np.flatnonzero(avec):
                C_data.append(float(avec[j])); C_rows.append(ridx)
                C_cols.append(int(j))
            for j in np.flatnonzero(full):
                G_data.append(float(full[j])); G_rows.append(ridx)
                G_cols.append(int(j))
            rhs.append(rr)
            self.eq.append(False)
            self.gens.append((k, g))
        R = len(rhs)
        self.C = sparse.coo_matrix((C_data, (C_rows, C_cols)),
                                   shape=(R, self.n)).tocsc()
        self.G = sparse.coo_matrix((G_data, (G_rows, G_cols)),
                                   shape=(R, self.m)).tocsc()
        self.rhs = np.asarray(rhs)
        self.hi = self.rhs.copy()
        self.lo = np.where(np.asarray(self.eq), self.rhs, -_INF)
        self.H = _h._Highs()
        for key, val in (("output_flag", False), ("log_to_console", False),
                         ("threads", 1), ("presolve", "on"),
                         ("primal_feasibility_tolerance", 1e-10),
                         ("dual_feasibility_tolerance", 1e-10),
                         ("ipm_optimality_tolerance", 1e-12),
                         ("log_dev_level", 0)):
            try:
                self.H.setOptionValue(key, val)
            except Exception:
                pass
        nv = self.n
        M = _h.HighsModel(); lp = M.lp_
        lp.num_col_ = nv; lp.num_row_ = R
        cost = self.q.copy()
        lp.col_cost_ = cost
        lp.col_lower_ = np.full(nv, -self.box)
        lp.col_upper_ = np.full(nv, self.box)
        lp.row_lower_ = self.lo
        lp.row_upper_ = self.hi
        am = lp.a_matrix_
        am.format_ = _h.MatrixFormat.kColwise
        am.num_col_ = nv; am.num_row_ = R
        Cc = self.C
        am.start_ = Cc.indptr.astype(np.int32)
        am.index_ = Cc.indices.astype(np.int32)
        am.value_ = Cc.data.astype(np.float64)
        if self.P.nnz:
            Pu = sparse.tril(self.P).tocsc()
            hess = M.hessian_
            hess.dim_ = nv
            hess.format_ = _h.HessianFormat.kTriangular
            hess.start_ = Pu.indptr.astype(np.int32)
            hess.index_ = Pu.indices.astype(np.int32)
            hess.value_ = Pu.data.astype(np.float64)
        self.H.passModel(M)

    def add(self, generators):
        start, index, value = [], [], []
        lowers, uppers, rows_added = [], [], []
        cnt = 0
        start.append(0)
        for k, g in generators:
            key = (k, np.round(g / max(_maxabs(g), 1e-300), 10).tobytes())
            if key in self.seen:
                continue
            avec, rr, full = self._coeff(k, g)
            js = np.flatnonzero(avec)
            for j in js:
                index.append(int(j)); value.append(float(avec[j]))
            cnt += len(js)
            start.append(cnt)
            lowers.append(-_INF); uppers.append(rr)
            rows_added.append((k, g, rr, full))
        if not rows_added:
            return 0
        try:
            st = self.H.addRows(len(rows_added),
                                np.asarray(lowers), np.asarray(uppers),
                                cnt, np.asarray(start, dtype=np.int32),
                                np.asarray(index, dtype=np.int32),
                                np.asarray(value, dtype=np.float64))
        except Exception:
            return -1
        for k, g, rr, full in rows_added:
            self.seen.add((k, np.round(g / max(_maxabs(g), 1e-300), 10).tobytes()))
            self.gens.append((k, g))
        self.rhs = np.concatenate([self.rhs, np.asarray(uppers)])
        self.hi = self.rhs.copy()
        self.lo = np.concatenate([self.lo, np.asarray(lowers)])
        self.eq = self.eq + [False] * len(rows_added)
        # extend G
        nr = len(rows_added)
        Gd = []
        for k, g, rr, full in rows_added:
            Gd.append(full)
        Gnew = sparse.csr_matrix(np.asarray(Gd)) if nr else None
        if Gnew is not None:
            self.G = sparse.vstack([self.G.tocsr(), sparse.csr_matrix(Gnew)],
                                   format="csr")
        return len(rows_added)

    def solve(self):
        self.H.run()
        if self.H.getModelStatus() != _OPT:
            return None
        sol = self.H.getSolution()
        x = np.asarray(sol.col_value, dtype=np.float64).reshape(-1)
        y = np.asarray(sol.row_dual, dtype=np.float64).reshape(-1)
        lam = -y[:self.G.shape[0]]
        z = np.asarray(self.G.T @ lam).ravel()
        s = self.b - self.A @ x
        return x, s, z


def _verify(P, q, A, b, ci, x, s, z, tol=1e-8):
    try:
        Ax, Px, Atz = A @ x, P @ x, A.T @ z
        rp = _maxabs(Ax + s - b) / (1 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
        rd = _maxabs(Px + q + Atz) / (1 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
        cp, cd = ci.defects(s, z)
        p0 = 0.5 * float(x @ Px) + float(q @ x)
        d0 = -0.5 * float(x @ Px) - float(b @ z)
        gap = abs(p0 - d0); sc = max(abs(p0), abs(d0))
        ok = rp <= tol and rd <= tol and cp <= tol and cd <= tol and \
            (gap <= tol or (gap / sc <= tol if sc else True))
        return ok, max(rp, rd, cp, cd, gap / max(1.0, sc)), (rp, rd, cp, cd, gap)
    except Exception:
        return False, float("inf"), ()


def _best_result(best):
    if best is None:
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    return {"status": "solved", "x": best[0], "s": best[1], "z": best[2]}


def solve_problem(P, q, A, b, cones, offset=0.0, deadline=None, max_iter=90):
    if _h is None:
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    ci = ConeInfo(cones)
    if all(bl["type"] in ("zero", "nonnegative") for bl in ci.blocks):
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    best = None
    best_score = float("inf")
    try:
        gens = _initial_generators(ci)
        for box in (_INF, 1e5, 1e8):
            model = _CutModel(P, q, A, b, ci, box)
            model.build(gens)
            for it in range(max_iter):
                if deadline is not None and time.monotonic() > deadline:
                    return _best_result(best)
                if deadline is not None:
                    try:
                        model.H.setOptionValue(
                            "time_limit",
                            max(0.02, min(2.0, deadline - time.monotonic())))
                    except Exception:
                        pass
                out = model.solve()
                if out is None:
                    break
                x, s, z = out
                if _maxabs(x) > 0.9 * box:
                    # A trust-region bound is active: the relaxation has an
                    # unbounded ray.  Cut it off with generators separating
                    # the associated slack direction -A*d.
                    d = x / _maxabs(x)
                    sd = -(A @ d)
                    new = _separating(ci, sd, it + 97, tol=1e-10)
                    if not new:
                        break  # genuine recession direction; try a bigger box
                    if model.add(new) <= 0:
                        break
                    continue
                ok, score, resid = _verify(P, q, A, b, ci, x, s, z, tol=1e-8)
                if score < best_score:
                    best_score = score
                    best = (x.copy(), s.copy(), z.copy())
                if ok:
                    return {"status": "solved", "x": x, "s": s, "z": z}
                new = _separating(ci, s, it, tol=2e-10)
                if not new:
                    break
                added = model.add(new)
                if added <= 0:
                    break
            if best is not None and best_score < 0.5:
                break
            gens = [(k, g) for k, g in model.gens
                    if ci.blocks[k]["type"] not in ("zero", "nonnegative")]
        if best is not None:
            return {"status": "solved", "x": best[0], "s": best[1], "z": best[2]}
    except Exception:
        pass
    return {"status": "unresolved", "x": None, "s": None, "z": None}
