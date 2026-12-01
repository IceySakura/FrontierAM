"""Infeasibility certificates for general cone programs via auxiliary LPs.

primal_infeasible: find z in K* with A'z = 0 and -b'z = 1.  We write z as a
conic combination of finitely many dual-cone generators (plus free
multipliers on zero-cone rows) and solve a small LP with HiGHS.  Any LP
solution is automatically in K* because each generator is.

dual_infeasible: find x with P x = 0, -A x in K, q'x = -1.  Cone membership
of s = -A x is enforced by the same outer-approximation cuts used by the
primal solver, with separating cuts added when a candidate violates K.
"""
import math
import time

import numpy as np
from scipy import sparse

try:
    import scipy.optimize._highspy._core as _h
except Exception:
    _h = None

from cones import ConeInfo
import cutplane as _cp

_INF = float(_h.kHighsInf) if _h is not None else float("inf")
_OPT = getattr(_h.HighsModelStatus, "kOptimal", None) if _h is not None else None


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if np.size(v) else 0.0


def _lp(cost, lo, hi, C, rlo, rhi, deadline):
    """Solve min cost'v s.t. lo<=v<=hi, rlo<=Cv<=rhi. Return v or None."""
    if _h is None or time.monotonic() > deadline:
        return None
    C = sparse.csc_matrix(C, dtype=np.float64)
    C.sum_duplicates()
    nv, nr = C.shape[1], C.shape[0]
    h = _h._Highs()
    for k, v in (("output_flag", False), ("log_to_console", False),
                 ("log_dev_level", 0), ("threads", 1),
                 ("primal_feasibility_tolerance", 1e-11),
                 ("dual_feasibility_tolerance", 1e-11),
                 ("time_limit", max(0.03, min(deadline - time.monotonic(), 5.0)))):
        try:
            h.setOptionValue(k, v)
        except Exception:
            pass
    lp = _h.HighsLp()
    lp.num_col_ = nv; lp.num_row_ = nr
    lp.col_cost_ = np.asarray(cost, np.float64)
    lp.col_lower_ = np.asarray(lo, np.float64)
    lp.col_upper_ = np.asarray(hi, np.float64)
    lp.row_lower_ = np.asarray(rlo, np.float64)
    lp.row_upper_ = np.asarray(rhi, np.float64)
    am = lp.a_matrix_
    am.format_ = _h.MatrixFormat.kColwise
    am.num_col_ = nv; am.num_row_ = nr
    am.start_ = np.asarray(C.indptr, np.int32)
    am.index_ = np.asarray(C.indices, np.int32)
    am.value_ = np.asarray(C.data, np.float64)
    try:
        h.passModel(lp)
        h.run()
        if h.getModelStatus() != _OPT:
            return None
        return np.asarray(h.getSolution().col_value, np.float64).reshape(-1)
    except Exception:
        return None


def _generators(ci, dense=False):
    """Full-length dual-cone generators and their block indices."""
    gens = _cp._initial_generators(ci)
    out = []
    for k, g in gens:
        full = np.zeros(ci.m)
        blk = ci.blocks[k]
        full[blk["start"]:blk["start"] + blk["width"]] = g
        scale = _maxabs(full)
        if scale > 0:
            full /= scale
        out.append(full)
    # Nonnegative rows use the identity generator with a nonnegative
    # multiplier; zero-cone rows have free dual multipliers.
    for blk in ci.blocks:
        if blk["type"] == "nonnegative":
            for i in range(blk["start"], blk["stop"]):
                e = np.zeros(ci.m); e[i] = 1.0
                out.append(e)
    zero_gen = []
    for i in ci.zero_rows:
        e = np.zeros(ci.m); e[i] = 1.0
        zero_gen.append(e)
    return out, zero_gen


def primal_certificate(P, q, A, b, cones, deadline, tol=1e-8):
    """Return z (Farkas ray) or None."""
    try:
        ci = ConeInfo(cones)
        n, m = len(q), len(b)
        if n + m > 6000 or m > 700 or time.monotonic() > deadline - 0.02:
            return None
        gens, zgen = _generators(ci)
        # A dense generator matrix with thousands of columns makes both the
        # assembly and the auxiliary LP far too slow for a 1 s budget.
        if len(gens) > 200:
            step = int(np.ceil(len(gens) / 200.0))
            gens = gens[::step][:200]
        if time.monotonic() > deadline - 0.02:
            return None
        J, E = len(gens), len(zgen)
        if J == 0 and E == 0:
            return None
        allg = gens + zgen
        M = np.column_stack(allg) if allg else np.zeros((m, 0))
        # columns: lambda (J, >=0), zE (E, free), t (>=0)
        nv = J + E + 1
        ri, ci_, da = [], [], []

        def add(row, col, val):
            if val != 0.0 and np.isfinite(val):
                ri.append(row); ci_.append(col); da.append(float(val))

        row = 0
        At = A.T.tocsr()
        # stationarity: A' (M [lam;zE]) = 0
        if time.monotonic() > deadline - 0.02:
            return None
        AM = At @ M if M.shape[1] else np.zeros((n, 0))
        for k_ in range(n):
            for j in range(M.shape[1]):
                add(row, j, AM[k_, j])
            row += 1
        # normalization: b'z = -1
        bM = b @ M if M.shape[1] else np.zeros(0)
        for j in range(M.shape[1]):
            add(row, j, bM[j])
        rlo = np.concatenate([np.zeros(n), np.array([-1.0])])
        rhi = rlo.copy()
        row += 1
        # box: -t <= (M v)_i <= t
        boxlo, boxhi = [], []
        for i in range(m):
            if (i & 127) == 0 and time.monotonic() > deadline - 0.02:
                return None
            for j in range(M.shape[1]):
                if M[i, j] != 0:
                    add(row, j, M[i, j])
            add(row, J + E, -1.0)
            boxlo.append(-_INF); boxhi.append(0.0); row += 1
            for j in range(M.shape[1]):
                if M[i, j] != 0:
                    add(row, j, -M[i, j])
            add(row, J + E, -1.0)
            boxlo.append(-_INF); boxhi.append(0.0); row += 1
        C = sparse.coo_matrix((da, (ri, ci_)), shape=(row, nv)).tocsc()
        cost = np.zeros(nv); cost[-1] = 1.0
        lo = np.concatenate([np.zeros(J), np.full(E, -_INF), np.array([0.0])])
        hi = np.full(nv, _INF)
        rlo = np.concatenate([rlo, np.asarray(boxlo)])
        rhi = np.concatenate([rhi, np.asarray(boxhi)])
        v = _lp(cost, lo, hi, C, rlo, rhi, deadline)
        if v is None:
            return None
        z = M @ v[:M.shape[1]]
        nz = _maxabs(z)
        if nz <= 0 or _maxabs(A.T @ z) > 1e-9 * max(1.0, _maxabs(A.data)):
            return None
        beta = -float(b @ (z / nz)) / max(1.0, _maxabs(b))
        if beta <= tol:
            return None
        _, cd = ci.defects(z / nz, z / nz)
        if cd / beta > tol:
            return None
        return z
    except Exception:
        return None


def dual_certificate(P, q, A, b, cones, deadline, tol=1e-8):
    """Return (x, s) recession direction or None."""
    try:
        ci = ConeInfo(cones)
        n, m = len(q), len(b)
        if n > 2500 or n + m > 6000:
            return None
        gens, _ = _generators(ci)
        # rows for cone cuts use full-length generators; zero rows are
        # equalities, nonnegative rows are one-sided inequalities.
        rows_g = list(gens)
        for blk in ci.blocks:
            if blk["type"] in ("zero", "nonnegative"):
                for i in range(blk["start"], blk["stop"]):
                    e = np.zeros(m); e[i] = 1.0
                    rows_g.append(e)
        for it in range(12):
            if time.monotonic() > deadline:
                break
            K = len(rows_g)
            # variables: x (n), t (1)
            nv = n + 1
            ri, ci_, da = [], [], []

            def add(r, c, val):
                if val != 0.0 and np.isfinite(val):
                    ri.append(r); ci_.append(c); da.append(float(val))
            row = 0
            rlo, rhi = [], []
            hp = _maxabs(P.data) or 1.0
            Pd = np.asarray(P.todense()) / hp
            for i in range(n):
                for j in np.flatnonzero(Pd[i]):
                    add(row, j, Pd[i, j])
                rlo.append(0.0); rhi.append(0.0); row += 1
            # q'x = -1 (normalised by ||q||_inf)
            nq = _maxabs(q) or 1.0
            for j in np.flatnonzero(q):
                add(row, j, q[j] / nq)
            rlo.append(-1.0); rhi.append(-1.0); row += 1
            # cone cuts: (A'g)'x <= 0 ; zero-cone rows are equalities A_i x = 0
            At = A.T.tocsr()
            zero_set = set(int(i) for i in ci.zero_rows)
            for g in rows_g:
                idx = np.flatnonzero(g)
                is_zero = len(idx) == 1 and int(idx[0]) in zero_set
                avec = At @ g
                for j in np.flatnonzero(avec):
                    add(row, j, avec[j])
                if is_zero:
                    rlo.append(0.0); rhi.append(0.0)
                else:
                    rlo.append(-_INF); rhi.append(0.0)
                row += 1
            # box: -t <= x_j <= t
            for j in range(n):
                add(row, j, 1.0); add(row, n, -1.0)
                rlo.append(-_INF); rhi.append(0.0); row += 1
                add(row, j, -1.0); add(row, n, -1.0)
                rlo.append(-_INF); rhi.append(0.0); row += 1
            C = sparse.coo_matrix((da, (ri, ci_)), shape=(row, nv)).tocsc()
            cost = np.zeros(nv); cost[-1] = 1.0
            lo = np.concatenate([np.full(n, -_INF), np.array([0.0])])
            hi = np.full(nv, _INF)
            v = _lp(cost, lo, hi, C, np.asarray(rlo), np.asarray(rhi), deadline)
            if v is None:
                return None
            x = v[:n]
            s = -(A @ x)
            nx = _maxabs(x)
            if nx <= 0:
                return None
            xh = x / nx
            nq = _maxabs(q)
            alpha = -float((q / nq) @ xh)
            if alpha <= tol:
                return None
            a = _maxabs(A.data) or 1.0
            cp, _ = ci.defects(s / (nx * a), s / (nx * a))
            quad = _maxabs((P / (max(1.0, _maxabs(P.data)))) @ xh) / alpha
            if quad <= tol and cp / alpha <= tol:
                return x, s
            new = _cp._separating(ci, s, it, tol=1e-10)
            added = 0
            for k, g in new:
                full = np.zeros(m)
                blk = ci.blocks[k]
                full[blk["start"]:blk["start"] + blk["width"]] = g
                sc = _maxabs(full)
                if sc > 0:
                    full /= sc
                    rows_g.append(full)
                    added += 1
            if added == 0:
                return None
        return None
    except Exception:
        return None


def find_certificates(P, q, A, b, cones, deadline):
    """Try both certificate types; return a result dict or None."""
    try:
        ci = ConeInfo(cones)
        nonlinear = sum(1 for blk in ci.blocks
                        if blk["type"] not in ("zero", "nonnegative"))
        # Building dense initial generator sets for many cone blocks costs
        # far more than the tiny LP is worth on a 1 s budget.
        if nonlinear > 20 or ci.m > 700 or len(q) + ci.m > 6000:
            return None
    except Exception:
        return None
    z = primal_certificate(P, q, A, b, cones, deadline)
    if z is not None:
        return {"status": "primal_infeasible", "x": None, "s": None, "z": z}
    d = dual_certificate(P, q, A, b, cones, deadline)
    if d is not None:
        return {"status": "dual_infeasible", "x": d[0], "s": d[1], "z": None}
    return None
