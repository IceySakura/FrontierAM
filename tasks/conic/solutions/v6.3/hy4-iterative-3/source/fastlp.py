"""Direct HiGHS LP/QP path with sparse KKT refinement.

Used for zero/nonnegative-cone instances.  A single HiGHS solve gives x and
the duals; for quadratic objectives the HiGHS 1.8 QP active-set duals are
only ~1e-7 accurate, so a sparse equality-constrained KKT system on the
active rows is solved with iterative refinement.  Everything stays sparse,
so instances with 10^5-10^6 rows are handled without dense temporaries.
"""
import time

import numpy as np
from scipy import sparse
import scipy.sparse.linalg as spla

try:
    import scipy.optimize._highspy._core as _h
except Exception:
    _h = None

_INF = float(_h.kHighsInf) if _h is not None else float("inf")
_OPT = getattr(_h.HighsModelStatus, "kOptimal", None) if _h is not None else None


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if np.size(v) else 0.0


def _solve(P, q, A, b, cones, deadline):
    n, m = len(q), len(b)
    Ac = A.tocsc()
    rows = []
    pos = 0
    for c in cones:
        w = c["dim"]
        rows.append((c["type"], pos, pos + w))
        pos += w
    lo = np.full(m, -_INF)
    hi = b.copy()
    for kind, s, e in rows:
        if kind == "zero":
            lo[s:e] = b[s:e]
        else:
            hi[s:e] = b[s:e]
    h = _h._Highs()
    for k, v in (("output_flag", False), ("log_to_console", False),
                 ("log_dev_level", 0), ("threads", 1),
                 ("primal_feasibility_tolerance", 1e-10),
                 ("dual_feasibility_tolerance", 1e-10),
                 ("time_limit", max(0.05, min(deadline - time.monotonic(), 30.0)))):
        try:
            h.setOptionValue(k, v)
        except Exception:
            pass
    lp = _h.HighsLp()
    lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = np.asarray(q, np.float64)
    lp.col_lower_ = np.full(n, -_INF)
    lp.col_upper_ = np.full(n, _INF)
    lp.row_lower_ = lo
    lp.row_upper_ = hi
    am = lp.a_matrix_
    am.format_ = _h.MatrixFormat.kColwise
    am.num_col_ = n; am.num_row_ = m
    am.start_ = np.asarray(Ac.indptr, np.int32)
    am.index_ = np.asarray(Ac.indices, np.int32)
    am.value_ = np.asarray(Ac.data, np.float64)
    model = _h.HighsModel()
    model.lp_ = lp
    if P.nnz:
        Pu = sparse.tril(P).tocsc()
        hess = model.hessian_
        hess.dim_ = n
        hess.format_ = _h.HessianFormat.kTriangular
        hess.start_ = np.asarray(Pu.indptr, np.int32)
        hess.index_ = np.asarray(Pu.indices, np.int32)
        hess.value_ = np.asarray(Pu.data, np.float64)
    h.passModel(model)
    h.run()
    if h.getModelStatus() != _OPT:
        return None
    sol = h.getSolution()
    x = np.asarray(sol.col_value, np.float64).reshape(-1)
    z = -np.asarray(sol.row_dual, np.float64).reshape(-1)
    return x, z


def _refine(P, q, A, b, cones, x, z, tol=1e-10):
    """Sparse active-set KKT refinement (QP duals only)."""
    n, m = len(q), len(b)
    if n + m > 120000:
        return x, z
    s = b - A @ x
    zero = np.zeros(m, bool)
    pos = 0
    for c in cones:
        w = c["dim"]
        if c["type"] == "zero":
            zero[pos:pos + w] = True
        pos += w
    bscale = 1.0 + _maxabs(b)
    act = zero | (s <= 1e-7 * bscale)
    act &= np.isfinite(s)
    z = np.where(act, z, 0.0)
    # Keep only independent active rows via a sparse LU-based correction.
    Aa = A[act].tocsr()
    na = Aa.shape[0]
    if na == 0 or na > 20000 or n > 50000:
        return x, z
    try:
        K = sparse.bmat([[P, Aa.T], [Aa, None]], format="csc")
        lu = spla.splu(K)
        for _ in range(4):
            rd = P @ x + q + A.T @ z
            rp = Aa @ x - b[act]
            rhs = np.concatenate([-rd, -rp])
            d = lu.solve(rhs)
            x = x + d[:n]
            z[act] = z[act] + d[n:]
            if max(_maxabs(rd), _maxabs(rp)) <= tol * (1.0 + _maxabs(q)):
                break
        if not np.isfinite(x).all() or not np.isfinite(z).all():
            return None
    except Exception:
        return x, z
    return x, z


def solve_problem(P, q, A, b, cones, offset=0.0, deadline=None):
    """Return {'status','x','s','z'} or None when HiGHS cannot solve."""
    if _h is None:
        return None
    if deadline is None:
        deadline = time.monotonic() + 5.0
    try:
        out = _solve(P, q, A, b, cones, deadline)
        if out is None:
            return None
        x, z = out
        if P.nnz:
            rz = _refine(P, q, A, b, cones, x, z)
            if rz is None:
                return None
            x, z = rz
        s = b - A @ x
        # cheap internal verification (no cone library needed)
        Ax = A @ x
        Px = P @ x
        Atz = A.T @ z
        rp = _maxabs(Ax + s - b) / (1 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
        rd = _maxabs(Px + q + Atz) / (1 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
        pos = 0
        cp = cd = 0.0
        for c in cones:
            w = c["dim"]
            blk = s[pos:pos + w]; blz = z[pos:pos + w]
            sc = max(1.0, _maxabs(blk))
            if c["type"] == "zero":
                cp = max(cp, _maxabs(blk) / max(1.0, _maxabs(blk)))
            else:
                u = blk / sc
                uz = blz / max(1.0, _maxabs(blz))
                cp = max(cp, max(0.0, -float(np.min(u))))
                cd = max(cd, max(0.0, -float(np.min(uz))))
            pos += w
        p0 = 0.5 * float(x @ Px) + float(q @ x)
        d0 = -0.5 * float(x @ Px) - float(b @ z)
        gap = abs(p0 - d0)
        sc = max(abs(p0), abs(d0))
        if (rp > 1e-8 or rd > 1e-8 or cp > 1e-8 or cd > 1e-8
                or (gap > 1e-8 and (gap / sc > 1e-8 if sc else True))):
            return None
        return {"status": "solved", "x": x, "s": s, "z": z}
    except Exception:
        return None
