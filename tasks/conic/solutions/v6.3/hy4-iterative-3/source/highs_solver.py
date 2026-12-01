#!/usr/bin/env python3
"""HiGHS LP/QP path for the conic program

    min  .5 x'P x + q'x + c0      s.t.  A x + s = b,  s in K.

This module owns the case where every cone block is ``zero`` or
``nonnegative`` (an LP when P = 0, otherwise a convex QP), plus a
best-effort polyhedral-outer-approximation path for the other cones that is
only used when this module is called directly on such a problem.  The main
dispatcher routes mixed-cone problems to the interior-point solver.

Numerical conventions (HiGHS 1.8.0 through scipy 1.16.3):

* With ``min`` objective and rows ``lo <= C x <= hi``, HiGHS returns
  ``row_dual = y`` and the KKT multiplier is ``z = -y``.  In particular
  ``z_i >= 0`` on active upper-bounded rows and ``z_i`` is free on equality
  rows.
* ``passHessian(..., HessianFormat.kTriangular, ...)`` expects the **lower**
  triangle in column-wise CSC order (for column j, row indices i >= j); the
  full symmetric Hessian is reconstructed from it.  Passing ``sparse.triu``
  silently drops every off-diagonal and yields a wrong QP.
* The QP active-set solver of HiGHS 1.8.0 returns primal/dual values that are
  only accurate to ~1e-7 (independently of primal/dual feasibility options).
  We therefore polish the optimum: the active set is taken from the HiGHS
  solution and the resulting KKT saddle-point system is solved in double
  precision (with iterative refinement).  This gives residuals ~1e-15.

Infeasibility is certified by two auxiliary LPs (Farkas ray and decreasing
direction), also solved with HiGHS.  Every returned answer is checked with an
in-module reimplementation of the published acceptance conditions; when the
published checker is importable it is consulted as well.  The public function
never raises and never prints.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
from scipy import sparse

try:
    import scipy.optimize._highspy._core as _h
except Exception:  # pragma: no cover - the core is bundled with scipy 1.16.3
    _h = None

_INF = float(_h.kHighsInf) if _h is not None else float("inf")
_OPTIMAL = getattr(_h.HighsModelStatus, "kOptimal", None) if _h is not None else None
_INFEASIBLE = getattr(_h.HighsModelStatus, "kInfeasible", None) if _h is not None else None
_UNBOUNDED = getattr(_h.HighsModelStatus, "kUnbounded", None) if _h is not None else None
_UNBOUNDED_OR_INFEASIBLE = (getattr(_h.HighsModelStatus, "kUnboundedOrInfeasible", None)
                            if _h is not None else None)

TOL = 1e-8


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _maxabs(v):
    if v is None or np.size(v) == 0:
        return 0.0
    return float(np.max(np.abs(v)))


def _unresolved():
    return {"status": "unresolved", "x": None, "s": None, "z": None}


def _finite_vec(v):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite coefficient")
    return v


def _deadline(start, time_limit):
    """Accept either a duration (seconds) or an absolute monotonic deadline.

    The dispatcher supplies ``T0 + budget`` (an absolute monotonic stamp);
    direct callers usually supply a duration.  Both interpretations are
    considered and the earlier deadline is used, so a misread can only make
    the solver finish sooner, never overrun.
    """
    now = time.monotonic()
    if time_limit is None:
        return start + 25.0
    try:
        value = float(time_limit)
    except Exception:
        return start + 25.0
    if not math.isfinite(value) or value <= 0.0:
        return now
    out = start + value
    # A plausible absolute monotonic timestamp is close to ``now``; a plain
    # duration (1..300) is far below a normal system uptime.
    if value >= 1.0 and now - 5.0 <= value <= now + 7200.0:
        out = min(out, value)
    return out


def _remaining(deadline):
    return deadline - time.monotonic()


# ---------------------------------------------------------------------------
# problem preparation
# ---------------------------------------------------------------------------
class _Context:
    __slots__ = ("P", "q", "A", "b", "cones", "offset", "n", "m", "blocks",
                 "zero", "nonneg", "linear_only", "a_scale", "h_scale",
                 "b_scale", "q_scale", "deadline", "problem")

    def __init__(self, **kw):
        for key, val in kw.items():
            setattr(self, key, val)


def _prepare(P, q, A, b, cones, objective_offset, deadline):
    q = _finite_vec(q)
    b = _finite_vec(b)
    n, m = q.size, b.size
    P = sparse.csc_matrix(P, dtype=np.float64)
    A = sparse.csc_matrix(A, dtype=np.float64)
    if P.shape != (n, n) or A.shape != (m, n):
        raise ValueError("dimension mismatch")
    for mat in (P, A):
        mat.sum_duplicates()
        mat.sort_indices()
        if not np.isfinite(mat.data).all():
            raise ValueError("nonfinite matrix coefficient")
    blocks = []
    pos = 0
    for cone in cones:
        kind = str(cone["type"])
        dim = int(cone["dim"])
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        if width <= 0 or pos + width > m:
            raise ValueError("invalid cone block")
        blocks.append((kind, pos, width, dim))
        pos += width
    if pos != m:
        raise ValueError("cone blocks do not partition rows")
    zero = np.zeros(m, dtype=bool)
    nonneg = np.zeros(m, dtype=bool)
    for kind, st, w, _d in blocks:
        if kind == "zero":
            zero[st:st + w] = True
        elif kind == "nonnegative":
            nonneg[st:st + w] = True
    linear_only = all(kind in ("zero", "nonnegative") for kind, *_ in blocks)
    a_scale = _maxabs(A.data) or 1.0
    h_scale = _maxabs(P.data) or 1.0
    ctx = _Context(P=P, q=q, A=A, b=b, cones=cones, offset=float(objective_offset),
                   n=n, m=m, blocks=blocks, zero=zero, nonneg=nonneg,
                   linear_only=linear_only, a_scale=a_scale, h_scale=h_scale,
                   b_scale=_maxabs(b), q_scale=_maxabs(q), deadline=deadline,
                   problem=SimpleNamespace(P=P, q=q, A=A, b=b, cones=cones,
                                           objective_offset=float(objective_offset)))
    return ctx


# ---------------------------------------------------------------------------
# cone defects, exactly as in samples/io/check.py (needed for self-checks)
# ---------------------------------------------------------------------------
def _exp_violation(v):
    a, b, c = float(v[0]), float(v[1]), float(v[2])
    boundary = max(abs(b), max(a, 0.0), max(-c, 0.0))
    if b > 0.0 and c > 0.0:
        interior = max(0.0, a - b * (math.log(c) - math.log(b)))
        return min(interior, boundary)
    return boundary


def _smat(u, dim):
    mat = np.zeros((dim, dim), dtype=np.float64)
    pos = 0
    for col in range(dim):
        vals = np.asarray(u[pos:pos + col + 1], dtype=np.float64).copy()
        vals[:col] /= math.sqrt(2.0)
        mat[:col + 1, col] = vals
        mat[col, :col + 1] = vals
        pos += col + 1
    return mat


def _cone_defect(v, blocks, dual):
    worst = 0.0
    for kind, st, width, dim in blocks:
        blk = np.asarray(v[st:st + width], dtype=np.float64)
        u = blk / max(1.0, _maxabs(blk))
        if kind == "zero":
            viol = 0.0 if dual else _maxabs(u)
        elif kind == "nonnegative":
            viol = max(0.0, -float(np.min(u)))
        elif kind == "soc":
            viol = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0]))
        elif kind == "exponential":
            if dual:
                u = (-u[1], -u[0], math.e * u[2])
            viol = _exp_violation(u)
        elif kind == "psd":
            eig = np.linalg.eigvalsh(_smat(u, dim))
            viol = max(0.0, -float(eig[0]))
        else:
            viol = float("inf")
        worst = max(worst, float(viol))
        if not math.isfinite(worst):
            return float("inf")
    return worst


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def _verify_solved(ctx, x, s, z, tol=TOL):
    P, q, A, b = ctx.P, ctx.q, ctx.A, ctx.b
    if x is None or s is None or z is None:
        return False, {}, float("inf")
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if x.size != ctx.n or s.size != ctx.m or z.size != ctx.m:
        return False, {}, float("inf")
    if not (np.isfinite(x).all() and np.isfinite(s).all() and np.isfinite(z).all()):
        return False, {}, float("inf")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            Ax, Px, Atz = A @ x, P @ x, A.T @ z
            rp = _maxabs(Ax + s - b) / (1.0 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
            rd = _maxabs(Px + q + Atz) / (1.0 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
            cp = _cone_defect(s, ctx.blocks, False)
            cd = _cone_defect(z, ctx.blocks, True)
            p0 = 0.5 * float(x @ Px) + float(q @ x)
            d0 = -0.5 * float(x @ Px) - float(b @ z)
            gap = abs(p0 - d0)
            sc = max(abs(p0), abs(d0))
            rel = gap / sc if sc else 0.0
            gap_term = min(gap, rel)
            res = {"primal": rp, "dual": rd, "primal_cone": cp, "dual_cone": cd,
                   "gap_absolute": gap, "gap_relative": rel,
                   "complementarity_absolute": abs(float(s @ z))}
            ok = (rp <= tol and rd <= tol and cp <= tol and cd <= tol
                  and (gap <= tol or rel <= tol))
            score = max(rp / tol, rd / tol, cp / tol, cd / tol, gap_term / tol)
            return bool(ok), res, float(score)
    except Exception:
        return False, {}, float("inf")


def _verify_primal_cert(ctx, z, tol=TOL):
    A, b = ctx.A, ctx.b
    if z is None:
        return False, {}
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if z.size != ctx.m or not np.isfinite(z).all():
        return False, {}
    nz, nb = _maxabs(z), _maxabs(b)
    if nz <= 0.0 or nb <= 0.0:
        return False, {}
    try:
        zh = z / nz
        beta = -float((b / nb) @ zh)
        if not (beta > tol):
            return False, {"certificate_margin_normalized": beta}
        lin = _maxabs((A / ctx.a_scale).T @ zh) / beta
        cd = _cone_defect(zh, ctx.blocks, True) / beta
        res = {"certificate_margin_normalized": beta,
               "certificate_linear": lin, "dual_cone": cd}
        return bool(lin <= tol and cd <= tol), res
    except Exception:
        return False, {}


def _verify_dual_cert(ctx, x, s, tol=TOL):
    P, q, A, b = ctx.P, ctx.q, ctx.A, ctx.b
    if x is None or s is None:
        return False, {}
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if x.size != ctx.n or s.size != ctx.m or not (np.isfinite(x).all() and np.isfinite(s).all()):
        return False, {}
    nx, nq = _maxabs(x), _maxabs(q)
    if nx <= 0.0 or nq <= 0.0:
        return False, {}
    try:
        xh, sh = x / nx, s / nx
        alpha = -float((q / nq) @ xh)
        if not (alpha > tol):
            return False, {"certificate_margin_normalized": alpha}
        quad = _maxabs((P / ctx.h_scale) @ xh) / alpha
        lin = _maxabs((A / ctx.a_scale) @ xh + (sh / ctx.a_scale)) / alpha
        cp = _cone_defect(sh / ctx.a_scale, ctx.blocks, False) / alpha
        res = {"certificate_margin_normalized": alpha,
               "certificate_quadratic": quad, "certificate_linear": lin,
               "primal_cone": cp}
        return bool(all(v <= tol for v in (quad, lin, cp))), res
    except Exception:
        return False, {}


_OFFICIAL_CHECKER = None
_OFFICIAL_TRIED = False


def _official(result, ctx):
    """Consult the published checker when it is available; never required."""
    global _OFFICIAL_CHECKER, _OFFICIAL_TRIED
    if not _OFFICIAL_TRIED:
        _OFFICIAL_TRIED = True
        import os
        import sys
        candidates = [os.environ.get("CONIC_CHECKER_DIR", ""),
                      "/workspace/samples/io", "/workspace/public-dev/io"]
        here = os.path.dirname(os.path.abspath(__file__))
        candidates += [os.path.join(here, "..", "samples", "io"),
                       os.path.join(here, "..", "public-dev", "io")]
        for path in candidates:
            if not path or not os.path.isdir(path):
                continue
            if path not in sys.path:
                sys.path.insert(0, path)
            try:
                from check import check_solution as fn  # type: ignore
                _OFFICIAL_CHECKER = fn
                break
            except Exception:
                continue
    if _OFFICIAL_CHECKER is None:
        return True
    try:
        rep = _OFFICIAL_CHECKER(ctx.problem, result, tol=TOL)
        return bool(rep.get("passed", False))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# HiGHS driver
# ---------------------------------------------------------------------------
def _make_highs(deadline, options=None):
    if _h is None:
        raise RuntimeError("HiGHS core unavailable")
    h = _h._Highs()
    left = _remaining(deadline)
    if left <= 0.0:
        raise TimeoutError("no time left")
    settings = {
        "output_flag": False,
        "log_to_console": False,
        "threads": 1,
        "presolve": "on",
        "solver": "choose",
        "primal_feasibility_tolerance": 1e-10,
        "dual_feasibility_tolerance": 1e-10,
        "ipm_optimality_tolerance": 1e-12,
        "time_limit": max(0.05, min(left, 300.0)),
    }
    if options:
        settings.update(options)
    for key, val in settings.items():
        try:
            h.setOptionValue(key, val)
        except Exception:
            pass
    return h


def _pass_lp(h, cost, col_lower, col_upper, C, row_lower, row_upper, Q=None):
    """C: (num_row, num_col) scipy sparse; Q: lower-triangular CSC Hessian."""
    C = sparse.csc_matrix(C, dtype=np.float64)
    C.sum_duplicates()
    n, rows = C.shape[1], C.shape[0]
    lp = _h.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = rows
    lp.col_cost_ = np.asarray(cost, dtype=np.float64)
    lp.col_lower_ = np.asarray(col_lower, dtype=np.float64)
    lp.col_upper_ = np.asarray(col_upper, dtype=np.float64)
    lp.row_lower_ = np.asarray(row_lower, dtype=np.float64)
    lp.row_upper_ = np.asarray(row_upper, dtype=np.float64)
    am = lp.a_matrix_
    am.format_ = _h.MatrixFormat.kColwise
    am.num_col_ = n
    am.num_row_ = rows
    am.start_ = np.asarray(C.indptr, dtype=np.int32)
    am.index_ = np.asarray(C.indices, dtype=np.int32)
    am.value_ = np.asarray(C.data, dtype=np.float64)
    st = h.passModel(lp)
    if Q is not None and Q.nnz:
        Q = sparse.csc_matrix(Q, dtype=np.float64)
        Q.sum_duplicates()
        h.passHessian(n, Q.nnz, _h.HessianFormat.kTriangular,
                      np.asarray(Q.indptr, dtype=np.int32),
                      np.asarray(Q.indices, dtype=np.int32),
                      np.asarray(Q.data, dtype=np.float64))
    return st


class _SilenceFD:
    """HiGHS 1.8 prints a few bound-shift debug lines straight to fd 1.

    Those cannot be turned off with output_flag/log options, so the native
    descriptor is pointed at /dev/null for the duration of a solve.  Python
    level stdout is untouched and the descriptor is always restored.
    """
    __slots__ = ("saved", "devnull", "target")

    def __init__(self, target=1):
        self.target = target
        self.saved = None
        self.devnull = None

    def __enter__(self):
        try:
            self.saved = os.dup(self.target)
            self.devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(self.devnull, self.target)
        except Exception:
            self.saved = None
        return self

    def __exit__(self, *exc):
        try:
            # HiGHS logs through C stdio, which is block buffered: flush it
            # while the descriptor still points at /dev/null, otherwise the
            # buffered lines would be emitted after the descriptor is restored.
            import ctypes
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        try:
            if self.saved is not None:
                os.dup2(self.saved, self.target)
                os.close(self.saved)
            if self.devnull is not None:
                os.close(self.devnull)
        except Exception:
            pass
        return False


def _highs_solve(cost, col_lower, col_upper, C, row_lower, row_upper, Q,
                 deadline, options=None):
    with _SilenceFD(1), _SilenceFD(2):
        h = _make_highs(deadline, options)
        _pass_lp(h, cost, col_lower, col_upper, C, row_lower, row_upper, Q)
        h.run()
        status = h.getModelStatus()
        sol = h.getSolution()
        x = np.array(sol.col_value, dtype=np.float64).reshape(-1)
        y = np.array(sol.row_dual, dtype=np.float64).reshape(-1)
    return status, x, y, h


def _base_model(ctx):
    """Linear rows for the zero/nonnegative parts; dual map is the identity."""
    A, b, m, n = ctx.A, ctx.b, ctx.m, ctx.n
    lo = np.full(m, -_INF, dtype=np.float64)
    hi = np.array(b, dtype=np.float64, copy=True)
    lo[ctx.zero] = b[ctx.zero]
    return lo, hi


def _lower_hessian(P):
    Q = sparse.tril(P, format="csc")
    Q.sum_duplicates()
    Q.eliminate_zeros()
    Q.sort_indices()
    return Q


# ---------------------------------------------------------------------------
# KKT polishing for the (Q)P optimum
# ---------------------------------------------------------------------------
def _solve_linear(K, rhs):
    """Solve a (possibly singular) saddle-point system without emitting warnings."""
    size = K.shape[0]
    if size > 6000:
        return None
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        if size <= 1100:
            Kd = K.toarray() if sparse.issparse(K) else np.asarray(K, dtype=np.float64)
            try:
                from scipy.linalg import lu_factor, lu_solve
                fac = lu_factor(Kd, check_finite=False)
                w = lu_solve(fac, rhs, check_finite=False)
                for _ in range(2):
                    resid = Kd @ w - rhs
                    if not np.isfinite(resid).all():
                        w = None
                        break
                    if _maxabs(resid) <= 1e-13 * (1.0 + _maxabs(rhs)):
                        break
                    w = w + lu_solve(fac, -resid, check_finite=False)
                if w is not None and np.isfinite(w).all():
                    return w
            except Exception:
                pass
            try:
                w, *_ = np.linalg.lstsq(Kd, rhs, rcond=None)
                if np.isfinite(w).all():
                    return w
            except Exception:
                return None
            return None
        try:
            from scipy.sparse.linalg import splu
            Kc = K.tocsc() if sparse.issparse(K) else sparse.csc_matrix(K)
            fac = splu(Kc)
            w = fac.solve(rhs)
            for _ in range(2):
                resid = Kc @ w - rhs
                if not np.isfinite(resid).all():
                    return None
                if _maxabs(resid) <= 1e-12 * (1.0 + _maxabs(rhs)):
                    break
                w = w + fac.solve(-resid)
            return w if np.isfinite(w).all() else None
        except Exception:
            pass
        try:
            from scipy.sparse.linalg import lsqr
            out = lsqr(K, rhs, atol=1e-14, btol=1e-14, iter_lim=max(300, 8 * size))
            w = np.asarray(out[0], dtype=np.float64)
            return w if np.isfinite(w).all() else None
        except Exception:
            return None


def _polish_solution(ctx, x0, z0, max_iter=8):
    """Active-set KKT polish; yields (x, s, z) candidates with exact residuals."""
    if ctx.n + ctx.m > 4000:
        return
    P, q, A, b = ctx.P, ctx.q, ctx.A, ctx.b
    n, m = ctx.n, ctx.m
    zero = ctx.zero
    bscale = 1.0 + _maxabs(b)
    zscale = 1.0 + _maxabs(z0)
    s0 = b - A @ x0
    act = zero | (s0 <= 1e-7 * bscale) | (np.abs(z0) > 1e-7 * zscale)
    act &= np.isfinite(s0)
    act[zero] = True
    seen = set()
    for _ in range(max_iter):
        if _remaining(ctx.deadline) <= 0.05:
            return
        idx = np.flatnonzero(act)
        key = idx.tobytes()
        if key in seen:
            return
        seen.add(key)
        Ar = A[idx, :].tocsc()
        K = sparse.bmat([[P, Ar.T], [Ar, None]], format="csc")
        rhs = np.concatenate([-q, b[idx]])
        w = _solve_linear(K, rhs)
        if w is None or w.size != n + idx.size or not np.isfinite(w).all():
            return
        x = np.asarray(w[:n], dtype=np.float64)
        lam = np.asarray(w[n:], dtype=np.float64)
        s = b - A @ x
        z = np.zeros(m, dtype=np.float64)
        z[idx] = lam
        yield x, s, z
        # tiny negative multipliers: clip as an extra inexpensive candidate
        if np.any((z < 0.0) & ctx.nonneg):
            small = (z < 0.0) & ctx.nonneg & (z > -1e-7 * zscale)
            if np.any(small):
                zc = z.copy()
                zc[small] = 0.0
                yield x, s, zc
        neg = idx[(lam < -1e-8 * zscale) & ~zero[idx]]
        viol = np.flatnonzero((s < -1e-9 * bscale) & ctx.nonneg & ~act)
        if neg.size == 0 and viol.size == 0:
            return
        act[neg] = False
        act[viol] = True
        act[zero] = True


def _polish_bvls(ctx, x0, z0):
    """KKT refinement written as a bounded least-squares problem.

    Unlike a plain saddle-point solve this also works when the active rows
    are linearly dependent (degenerate optima): the dual variables on the
    nonnegative rows are simply constrained to be nonnegative.  A dense BVLS
    solve on small systems is very fast; larger ones use sparse TRF/LSMR.
    Large instances skip polishing entirely: HiGHS's LP/QP result is already
    exact and a dense KKT system would cost gigabytes.
    """
    if ctx.n + ctx.m > 4000 or _remaining(ctx.deadline) < 0.15:
        return
    n, m = ctx.n, ctx.m
    s0 = ctx.b - ctx.A @ x0
    bscale = 1.0 + _maxabs(ctx.b)
    for tol_mult in (1e-7, 1e-5, 1e-9):
        if _remaining(ctx.deadline) < 0.1:
            return
        act = ctx.zero | (s0 <= tol_mult * bscale)
        idx = np.flatnonzero(act)
        if idx.size == 0 or idx.size > 3000:
            continue
        size = n + idx.size
        if size > 1400:
            continue
        Ar = ctx.A[idx, :].toarray()
        K = np.zeros((size, size), dtype=np.float64)
        K[:n, :n] = ctx.P.toarray()
        K[:n, n:] = Ar.T
        K[n:, :n] = Ar
        rhs = np.concatenate([-ctx.q, ctx.b[idx]])
        lb = np.full(size, -np.inf)
        ub = np.full(size, np.inf)
        lb[n:][ctx.nonneg[idx]] = 0.0
        try:
            from scipy.optimize import lsq_linear
            with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore",
                                                         divide="ignore"):
                warnings.simplefilter("ignore")
                out = lsq_linear(K, rhs, bounds=(lb, ub), method="bvls",
                                 tol=1e-13, max_iter=min(200, max(60, 2 * size)))
            w = np.asarray(out.x, dtype=np.float64)
        except Exception:
            continue
        if w.size != size or not np.isfinite(w).all():
            continue
        x = w[:n]
        z = np.zeros(m, dtype=np.float64)
        z[idx] = w[n:]
        s = ctx.b - ctx.A @ x
        yield x, s, z


def _candidate_ok(ctx, x, s, z, status="solved", strict=True):
    if status == "solved":
        ok, res, score = _verify_solved(ctx, x, s, z, tol=TOL if strict else TOL)
        if not ok:
            return False, res, score
        result = {"status": "solved", "x": np.asarray(x, dtype=np.float64),
                  "s": np.asarray(s, dtype=np.float64), "z": np.asarray(z, dtype=np.float64)}
        if not _official(result, ctx):
            return False, res, float("inf")
        return True, res, score
    raise ValueError("unsupported status")


# ---------------------------------------------------------------------------
# optimum: main LP/QP path
# ---------------------------------------------------------------------------
def _try_optimum(ctx, options=None):
    A, b, q, P = ctx.A, ctx.b, ctx.q, ctx.P
    n, m = ctx.n, ctx.m
    lo, hi = _base_model(ctx)
    cost = q
    col_lower = np.full(n, -_INF, dtype=np.float64)
    col_upper = np.full(n, _INF, dtype=np.float64)
    Q = _lower_hessian(P) if P.nnz else None
    status, x0, y, _h_obj = _highs_solve(cost, col_lower, col_upper, A, lo, hi,
                                         Q, ctx.deadline, options)
    # HiGHS 1.8's QP active-set solver occasionally mislabels a bounded QP as
    # unbounded while col_value still contains a usable iterate.  Verification
    # (not the status flag) decides whether a candidate is accepted.
    if x0.size != n or not np.isfinite(x0).all():
        return status, None, None, None, None
    best = None
    best_score = float("inf")
    best_res = None

    def consider(x, s, z):
        nonlocal best, best_score, best_res
        if x is None:
            return
        ok, res, score = _candidate_ok(ctx, x, s, z)
        if ok and score < best_score:
            best = (np.asarray(x, dtype=np.float64), np.asarray(s, dtype=np.float64),
                    np.asarray(z, dtype=np.float64))
            best_score, best_res = score, res
            return True
        return False

    s0 = b - A @ x0
    for sign in (-1.0, 1.0):
        z = sign * y
        if consider(x0, s0, z) and best_score <= 0.9:
            return status, best, best_res, best_score, x0
    # HiGHS QP duals (and sometimes primal values) need polishing.  The
    # active-set saddle-point solve is cheap, so try it before the slower
    # bounded least-squares variant.
    if _remaining(ctx.deadline) > 0.1:
        for x, s, z in _polish_solution(ctx, x0, -y):
            if consider(x, s, z) and best_score <= 0.9:
                return status, best, best_res, best_score, x0
        for x, s, z in _polish_bvls(ctx, x0, -y):
            if consider(x, s, z) and best_score <= 0.9:
                return status, best, best_res, best_score, x0
    if best is not None:
        return status, best, best_res, best_score, x0
    return status, None, None, None, x0


def _linprog_crosscheck(ctx):
    """Second opinion for pure LPs using scipy.optimize.linprog(method='highs')."""
    if ctx.P.nnz:
        return None
    try:
        from scipy.optimize import linprog
    except Exception:
        return None
    A, b, q = ctx.A, ctx.b, ctx.q
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = linprog(
                q,
                A_ub=A[ctx.nonneg, :] if np.any(ctx.nonneg) else None,
                b_ub=b[ctx.nonneg] if np.any(ctx.nonneg) else None,
                A_eq=A[ctx.zero, :] if np.any(ctx.zero) else None,
                b_eq=b[ctx.zero] if np.any(ctx.zero) else None,
                bounds=[(None, None)] * ctx.n, method="highs")
        if not res.success or res.x is None:
            return None
        x = np.asarray(res.x, dtype=np.float64)
        s = b - A @ x
        z = np.zeros(ctx.m, dtype=np.float64)
        if ctx.zero.any() and getattr(res, "eqlin", None) is not None:
            z[ctx.zero] = np.asarray(res.eqlin.marginals, dtype=np.float64)
        if ctx.nonneg.any() and getattr(res, "ineqlin", None) is not None:
            z[ctx.nonneg] = np.asarray(res.ineqlin.marginals, dtype=np.float64)
        out = None
        for sign in (-1.0, 1.0):
            ok, rep, score = _candidate_ok(ctx, x, s, sign * z)
            if ok:
                out = (x, s, sign * z, rep, score)
        for xk, sk, zk in _polish_bvls(ctx, x, z):
            ok, rep, score = _candidate_ok(ctx, xk, sk, zk)
            if ok:
                out = (xk, sk, zk, rep, score)
        for xk, sk, zk in _polish_solution(ctx, x, z):
            ok, rep, score = _candidate_ok(ctx, xk, sk, zk)
            if ok:
                out = (xk, sk, zk, rep, score)
        return out
    except Exception:
        return None


# ---------------------------------------------------------------------------
# infeasibility certificates
# ---------------------------------------------------------------------------
def _farkas_cert(ctx):
    """Farkas ray:  A'z = 0, b'z = -1, z in K*, ||z||_inf minimal."""
    A, b, m, n = ctx.A, ctx.b, ctx.m, ctx.n
    if _maxabs(b) <= 0.0:
        return None
    N = m + 1
    cost = np.zeros(N, dtype=np.float64)
    cost[-1] = 1.0
    cl = np.full(N, -_INF, dtype=np.float64)
    cl[np.flatnonzero(ctx.nonneg)] = 0.0
    cl[-1] = 0.0
    cu = np.full(N, _INF, dtype=np.float64)
    eye = sparse.eye(m, format="csc")
    ones = sparse.csc_matrix(np.ones((m, 1), dtype=np.float64))
    top = sparse.hstack([A.T, sparse.csc_matrix((n, 1))], format="csc")
    br = sparse.csc_matrix(np.append(b, 0.0).reshape(1, -1))
    C = sparse.vstack([top, br,
                       sparse.hstack([eye, -ones], format="csc"),
                       sparse.hstack([-eye, -ones], format="csc")], format="csc")
    lo = np.concatenate([np.zeros(n), np.array([-1.0]), np.full(2 * m, -_INF)])
    hi = np.concatenate([np.zeros(n), np.array([-1.0]), np.zeros(2 * m)])
    for opts in (None, {"presolve": "off"}):
        if _remaining(ctx.deadline) <= 0.1:
            break
        try:
            status, sol, _y, _ = _highs_solve(cost, cl, cu, C, lo, hi, None,
                                              ctx.deadline, opts)
        except Exception:
            continue
        if status != _OPTIMAL or sol.size != N:
            continue
        z = np.asarray(sol[:m], dtype=np.float64).copy()
        z[ctx.nonneg] = np.maximum(z[ctx.nonneg], 0.0)
        ok, rep = _verify_primal_cert(ctx, z)
        if ok and _official({"status": "primal_infeasible", "z": z}, ctx):
            return z
    return None


def _dual_direction_cert(ctx):
    """Decreasing direction:  Px=0, Ax+s=0, s in K, ||x||_inf <= 1."""
    P, q, A, b = ctx.P, ctx.q, ctx.A, ctx.b
    n, m = ctx.n, ctx.m
    zero, nonneg = ctx.zero, ctx.nonneg
    if _maxabs(q) <= 0.0:
        return None
    rows, los, his = [], [], []
    if P.nnz:
        rows.append(P)
        los.append(np.zeros(n))
        his.append(np.zeros(n))
    if zero.any():
        rows.append(A[zero, :])
        los.append(np.zeros(int(zero.sum())))
        his.append(np.zeros(int(zero.sum())))
    if nonneg.any():
        rows.append(A[nonneg, :])
        los.append(np.full(int(nonneg.sum()), -_INF))
        his.append(np.zeros(int(nonneg.sum())))
    if not rows:
        # Unconstrained LP: any x with q'x < 0 is a recession direction.
        if P.nnz:
            return None
        qs = _maxabs(q)
        x = np.clip(-q / qs, -1.0, 1.0)
        s = -A @ x
        s[zero] = 0.0
        s[nonneg] = np.maximum(s[nonneg], 0.0)
        ok, rep = _verify_dual_cert(ctx, x, s)
        if ok and _official({"status": "dual_infeasible", "x": x, "s": s}, ctx):
            return x, s
        return None
    C = sparse.vstack(rows, format="csc")
    lo = np.concatenate(los)
    hi = np.concatenate(his)
    cl = np.full(n, -1.0)
    cu = np.full(n, 1.0)
    for opts in (None, {"presolve": "off"}):
        if _remaining(ctx.deadline) <= 0.1:
            break
        try:
            status, sol, _y, _ = _highs_solve(q, cl, cu, C, lo, hi, None,
                                              ctx.deadline, opts)
        except Exception:
            continue
        if status != _OPTIMAL or sol.size != n:
            continue
        x = np.asarray(sol, dtype=np.float64)
        s = -A @ x
        s[zero] = 0.0
        s[nonneg] = np.maximum(s[nonneg], 0.0)
        ok, rep = _verify_dual_cert(ctx, x, s)
        if ok and _official({"status": "dual_infeasible", "x": x, "s": s}, ctx):
            return x, s
        # Sometimes a tiny clip makes the certificate exact.
        if _maxabs(x) > 0:
            xr = x / _maxabs(x)
            sr = -A @ xr
            sr[zero] = 0.0
            sr[nonneg] = np.maximum(sr[nonneg], 0.0)
            ok, rep = _verify_dual_cert(ctx, xr, sr)
            if ok and _official({"status": "dual_infeasible", "x": xr, "s": sr}, ctx):
                return xr, sr
    return None


# ---------------------------------------------------------------------------
# polyhedral outer approximation for non-LP cones (best effort only)
#
# Every nonlinear cone is outer-approximated by valid linear inequalities
# g' s >= 0 with g in K*.  Written in the x-space these are (g'A) x <= g'b.
# HiGHS solves the resulting LP/QP; with z = G'(-row_dual) the KKT conditions,
# dual-cone membership and complementarity all hold by LP duality, so the
# only thing that has to converge is the primal cone defect of s = b - A x.
# ---------------------------------------------------------------------------
def _psd_encode(v):
    d = v.size
    out = np.empty(d * (d + 1) // 2, dtype=np.float64)
    pos = 0
    for j in range(d):
        for i in range(j + 1):
            out[pos] = v[i] * v[j] * (math.sqrt(2.0) if i < j else 1.0)
            pos += 1
    return out


def _psd_diagonal_generators(dim):
    out = []
    for j in range(dim):
        g = np.zeros(dim * (dim + 1) // 2, dtype=np.float64)
        g[j * (j + 3) // 2] = 1.0
        out.append(g)
    return out


def _soc_generator(width, w):
    """g = (1, -w) is in K_soc* whenever ||w|| <= 1."""
    g = np.zeros(width, dtype=np.float64)
    g[0] = 1.0
    g[1:] = -w
    return g


def _initial_generators(kind, dim, width):
    """Coarse (but bounded) first relaxation for one nonlinear block."""
    out = []
    if kind == "soc":
        d = width - 1
        out.append(_soc_generator(width, np.zeros(d)))
        for j in range(d):
            for sign in (1.0, -1.0):
                w = np.zeros(d)
                w[j] = sign
                out.append(_soc_generator(width, w))
        rng = np.random.default_rng(9127)
        for _ in range(min(4 + 2 * d, 18)):
            w = rng.standard_normal(d)
            nw = np.linalg.norm(w)
            if nw > 0.0:
                out.append(_soc_generator(width, w / nw))
    elif kind == "exponential":
        out.append(np.array([0.0, 1.0, 0.0]))
        out.append(np.array([0.0, 0.0, 1.0]))
        for r in np.linspace(-8.0, 8.0, 25):
            out.append(np.array([-1.0, r - 1.0, math.exp(-r)]))
    elif kind == "psd":
        out.extend(_psd_diagonal_generators(dim))
        inv = 1.0 / math.sqrt(2.0)
        # All 2x2 principal minors: S_ii + S_jj +/- 2 S_ij >= 0.  Valid for
        # every PSD matrix, and they stop the relaxation from exploiting a few
        # unconstrained off-diagonal directions.
        pairs = dim * (dim - 1)
        step = 1 if pairs <= 3200 else max(1, pairs // 3200)
        for i in range(dim):
            for j in range(i + 1, dim):
                if step > 1 and (i * dim + j) % step:
                    continue
                for sign in (1.0, -1.0):
                    v = np.zeros(dim)
                    v[i], v[j] = inv, sign * inv
                    out.append(_psd_encode(v))
        out.append(_psd_encode(np.full(dim, 1.0 / math.sqrt(dim))))
        rng = np.random.default_rng(20261201)
        for _ in range(min(2 * dim, 100)):
            v = rng.standard_normal(dim)
            nw = np.linalg.norm(v)
            if nw > 0.0:
                out.append(_psd_encode(v / nw))
    return out


def _violation_generators(kind, dim, width, s_blk, target):
    """Bundle of dual-cone generators separating s_blk from its cone."""
    out = []
    scale = max(1.0, _maxabs(s_blk))
    u = s_blk / scale
    if kind == "soc":
        viol = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0]))
        if viol > target:
            v = s_blk[1:]
            nv = float(np.linalg.norm(v))
            w = v / nv if nv > 0.0 else np.zeros(width - 1)
            out.append(_soc_generator(width, w))
            # Curvature bundle: the finer the current defect, the finer the
            # nearby directions (Kelley's method converges linearly in delta^2).
            # Tangent-envelope error near a cut is ~delta^2/2, so choosing
            # delta ~ sqrt(violation) halves the violation each round and
            # still covers the neighbouring directions the LP may jump to.
            delta = float(np.clip(0.5 * math.sqrt(max(viol, 1e-14)), 1e-5, 0.25))
            for j in range(min(width - 1, 3)):
                for sign in (-1.0, 1.0):
                    wk = w.copy()
                    wk[j] += sign * delta
                    nw = np.linalg.norm(wk)
                    if nw > 0.0:
                        out.append(_soc_generator(width, wk / nw))
    elif kind == "exponential":
        a, b, c = float(s_blk[0]), float(s_blk[1]), float(s_blk[2])
        viol = _exp_violation(u)
        if viol > target:
            r = float(np.clip(a / b, -10.0, 10.0)) if b > 1e-10 else 0.0
            base = max(1.0, abs(c), abs(b) * math.exp(r))
            eps = float(np.clip(math.sqrt(2.0 * 1e-9 / base), 1e-6, 0.1))
            for mult in (0.0, -1.0, 1.0, -4.0, 4.0, -16.0, 16.0):
                rr = float(np.clip(r + mult * eps, -10.0, 10.0))
                out.append(np.array([-1.0, rr - 1.0, math.exp(-rr)]))
            if b <= 1e-10 or c <= 0.0:
                out.append(np.array([0.0, 1.0, 0.0]))
                out.append(np.array([0.0, 0.0, 1.0]))
    elif kind == "psd":
        try:
            vals, vecs = np.linalg.eigh(_smat(u, dim))
        except Exception:
            return out
        neg = np.flatnonzero(vals < -target)
        delta = float(np.clip(0.5 * math.sqrt(max(-vals[0], 1e-14)), 1e-5, 0.25))
        for k in neg[:6]:
            v = vecs[:, k]
            out.append(_psd_encode(v))
            for j in range(min(dim, 3)):
                for sign in (-1.0, 1.0):
                    w = v.copy()
                    w[j] += sign * delta
                    nw = np.linalg.norm(w)
                    if nw > 0.0:
                        out.append(_psd_encode(w / nw))
    return out


def _polish_cut_kkt(ctx, C, G, rhs_arr, row_eq, x0, lam0):
    """Exact bounded KKT solve on the active cut rows (needed for QP cuts)."""
    n, m = ctx.n, ctx.m
    is_eq = np.asarray(row_eq, dtype=bool)
    slack = rhs_arr - C @ x0
    scale = 1.0 + _maxabs(lam0)
    act = is_eq | (np.abs(lam0) > 1e-9 * scale) | (slack < 1e-7 * (1.0 + _maxabs(rhs_arr)))
    idx = np.flatnonzero(act)
    size = n + idx.size
    if idx.size == 0 or size > 900:
        return
    K = np.zeros((size, size), dtype=np.float64)
    K[:n, :n] = ctx.P.toarray()
    Cr = C[idx, :].toarray()
    K[:n, n:] = Cr.T
    K[n:, :n] = Cr
    rhs = np.concatenate([-ctx.q, rhs_arr[idx]])
    lb = np.full(size, -np.inf)
    ub = np.full(size, np.inf)
    lb[n:][~is_eq[idx]] = 0.0
    try:
        from scipy.optimize import lsq_linear
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore",
                                                     divide="ignore"):
            warnings.simplefilter("ignore")
            out = lsq_linear(K, rhs, bounds=(lb, ub), method="bvls",
                             tol=1e-14, max_iter=max(200, 4 * size))
        w = np.asarray(out.x, dtype=np.float64)
    except Exception:
        return
    if w.size != size or not np.isfinite(w).all():
        return
    x = w[:n]
    z = np.asarray(G[idx, :].T @ w[n:]).ravel()
    s = ctx.b - ctx.A @ x
    yield x, s, z


def _solve_other_cones(ctx):
    A, b, q, P = ctx.A, ctx.b, ctx.q, ctx.P
    n, m = ctx.n, ctx.m
    if _h is None:
        return None
    # Honour the caller's deadline (up to a generous hard cap).  A polyhedral
    # approximation of a big PSD cone may need many iterations.
    cut_deadline = min(ctx.deadline, time.monotonic() + 60.0)
    ctx.deadline = cut_deadline
    nonlinear = [blk for blk in ctx.blocks if blk[0] not in ("zero", "nonnegative")]
    has_large_psd = any(kind == "psd" and dim >= 16 for kind, _s, _w, dim in nonlinear)

    # COO triplets for C (rows x n), G (rows x m: dual-cone generators).
    c_data, c_rows, c_cols = [], [], []
    g_data, g_rows, g_cols = [], [], []
    rhs, row_eq = [], []
    seen = set()

    def add_generator(block_start, generator, equality=False):
        scale = _maxabs(generator)
        if not (scale > 0.0) or not np.isfinite(generator).all():
            return 0
        key = (block_start, np.round(generator / scale, 9).tobytes())
        if key in seen:
            return 0
        seen.add(key)
        gv = np.zeros(m, dtype=np.float64)
        gv[block_start:block_start + generator.size] = generator
        avec = A.T @ gv
        ridx = len(rhs)
        for j in np.flatnonzero(avec):
            c_data.append(float(avec[j]))
            c_rows.append(ridx)
            c_cols.append(int(j))
        for j in np.flatnonzero(gv):
            g_data.append(float(gv[j]))
            g_rows.append(ridx)
            g_cols.append(int(j))
        rhs.append(float(gv @ b))
        row_eq.append(bool(equality))
        return 1

    one = np.ones(1, dtype=np.float64)
    for i in np.flatnonzero(ctx.zero | ctx.nonneg):
        add_generator(int(i), one, equality=bool(ctx.zero[i]))
    for kind, st, width, dim in nonlinear:
        for g in _initial_generators(kind, dim, width):
            add_generator(st, g)
    if not rhs:
        return None

    Q = _lower_hessian(P) if P.nnz else None
    # A slack trust region makes the *first* relaxation bounded.  Whenever a
    # bound is active HiGHS has a nonzero col_dual, which breaks stationarity
    # of the original problem, so such a solution is never accepted; the box
    # is simply enlarged and the relaxation re-solved.
    box = 30.0 * max(1.0, _maxabs(b)) / max(1.0, _maxabs(q))
    box = float(np.clip(box, 10.0, 1e4))
    best, best_score = None, float("inf")
    target = 2e-10
    best_defect, last_improve = float("inf"), 0
    max_iters = 220
    for iteration in range(max_iters):
        if _remaining(cut_deadline) <= 0.15:
            break
        R = len(rhs)
        C = sparse.coo_matrix((c_data, (c_rows, c_cols)), shape=(R, n)).tocsc()
        G = sparse.coo_matrix((g_data, (g_rows, g_cols)), shape=(R, m)).tocsc()
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        is_eq = np.asarray(row_eq, dtype=bool)
        lo = np.where(is_eq, rhs_arr, -_INF)
        hi = rhs_arr.copy()
        col_lower = np.full(n, -box, dtype=np.float64)
        col_upper = np.full(n, box, dtype=np.float64)
        free_lower = np.full(n, -_INF, dtype=np.float64)
        free_upper = np.full(n, _INF, dtype=np.float64)
        try:
            status, xb, yb, _ = _highs_solve(q, col_lower, col_upper, C, lo, hi,
                                             Q, cut_deadline)
            status_p, xp, yp, _ = _highs_solve(q, free_lower, free_upper, C, lo, hi,
                                               Q, cut_deadline)
        except Exception:
            break
        if xb.size != n or not np.isfinite(xb).all():
            break
        box_active = _maxabs(xb) >= 0.999 * box

        def consider(xk, sk, zk):
            nonlocal best, best_score
            ok, rep, score = _verify_solved(ctx, xk, sk, zk)
            if ok and score < best_score:
                result = {"status": "solved", "x": xk, "s": sk, "z": zk}
                if _official(result, ctx):
                    best, best_score = result, score
                    return True
            return False

        # The unboxed LP has no bound duals, so its row duals give an exact
        # KKT multiplier whenever the relaxation is bounded.
        if status_p == _OPTIMAL and xp.size == n and np.isfinite(xp).all():
            lamp = -yp
            if np.isfinite(lamp).all():
                if consider(xp, b - A @ xp, np.asarray(G.T @ lamp).ravel()) and best_score <= 0.9:
                    return best
        if not box_active:
            lamb = -yb
            if np.isfinite(lamb).all():
                if consider(xb, b - A @ xb, np.asarray(G.T @ lamb).ravel()) and best_score <= 0.9:
                    return best
        # Exact bounded KKT solve on the active rows.  It ignores the trust
        # region (so it works even while the box is active) and removes the
        # ~1e-7 error in HiGHS QP duals.
        lam0 = -yb if np.isfinite(yb).all() else np.zeros(R)
        if _remaining(cut_deadline) > 0.25:
            for xk, sk, zk in _polish_cut_kkt(ctx, C, G, rhs_arr, row_eq, xb, lam0):
                if consider(xk, sk, zk) and best_score <= 0.9:
                    return best

        # Generate separating cuts from both iterates (each is a point of the
        # relaxation, so every cut is valid).  The boxed iterate typically
        # exposes the recession directions; the unboxed one is closer to the
        # optimum once the relaxation becomes bounded.
        iterates = [xb]
        if xp.size == n and np.isfinite(xp).all() and _maxabs(xp) < 1e6 * max(1.0, box):
            iterates.append(xp)
        added, defect = 0, 0.0
        for xgen in iterates:
            sgen = b - A @ xgen
            for kind, st, width, dim in nonlinear:
                blk = sgen[st:st + width]
                defect = max(defect, _cone_defect(blk, [(kind, 0, width, dim)], False))
                for g in _violation_generators(kind, dim, width, blk, target):
                    added += add_generator(st, g)
        if added == 0 and not box_active:
            break
        if defect < 0.5 * best_defect:
            best_defect, last_improve = defect, iteration
        elif has_large_psd and iteration - last_improve >= 18:
            break
        if status != _OPTIMAL and not box_active:
            # Weak relaxation: a few extra global rank-1 directions help.
            for kind, st, width, dim in nonlinear:
                if kind == "psd":
                    rng = np.random.default_rng(17 + iteration)
                    for _ in range(min(dim, 40)):
                        v = rng.standard_normal(dim)
                        nw = np.linalg.norm(v)
                        if nw > 0.0:
                            add_generator(st, _psd_encode(v / nw))
    return best


def _dual_recover(ctx, C, G, rhs_arr, row_eq, x):
    """Keep x fixed and recover an exact KKT multiplier from the cut rows.

    min ||C_R' lam + Px+q|| with lam >= 0 on inequality rows.  The support is
    restricted to near-active rows so that complementarity s'z stays tiny;
    z = G_R' lam is then a conic combination of dual-cone generators, hence
    lies in K*.  HiGHS's own (possibly inaccurate QP) duals are not needed.
    """
    n = ctx.n
    is_eq = np.asarray(row_eq, dtype=bool)
    slack = rhs_arr - C @ x
    R = np.flatnonzero(is_eq | (slack <= 1e-7 * (1.0 + _maxabs(rhs_arr))))
    if R.size == 0 or R.size > 1200:
        return None
    CR = C[R, :].T.tocsc()
    rhs = -(ctx.P @ x + ctx.q)
    lb = np.where(is_eq[R], -np.inf, 0.0)
    ub = np.full(R.size, np.inf)
    try:
        from scipy.optimize import lsq_linear
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore",
                                                     divide="ignore"):
            warnings.simplefilter("ignore")
            if n * R.size <= 120000:
                out = lsq_linear(CR.toarray(), rhs, bounds=(lb, ub),
                                 method="bvls", tol=1e-14, max_iter=400)
            else:
                out = lsq_linear(CR, rhs, bounds=(lb, ub),
                                 method="trf", tol=1e-12, max_iter=120)
        lam = np.asarray(out.x, dtype=np.float64)
    except Exception:
        return None
    if lam.size != R.size or not np.isfinite(lam).all():
        return None
    z = np.asarray(G[R, :].T @ lam).ravel()
    return x, ctx.b - ctx.A @ x, z


def _solve_cones_proximal(ctx, budget):
    """Proximal-bundle outer approximation with fixed-x dual recovery.

    A quadratic proximal term keeps the iterates near the (finite) optimum,
    so the separating cuts converge to the boundary directions of the true
    dual certificate.  This is the fast path for SOC/exponential cones; the
    plain cutting-plane loop in _solve_other_cones remains the fallback.
    """
    A, b, q, P = ctx.A, ctx.b, ctx.q, ctx.P
    n, m = ctx.n, ctx.m
    nonlinear_blocks = [blk for blk in ctx.blocks if blk[0] not in ("zero", "nonnegative")]
    if len(nonlinear_blocks) > 24:
        return None  # many blocks: the plain cut loop is much cheaper
    deadline = min(ctx.deadline, time.monotonic() + budget)
    c_data, c_rows, c_cols = [], [], []
    g_data, g_rows, g_cols = [], [], []
    rhs, row_eq, seen = [], [], set()

    def add_generator(st, g, equality=False):
        sc = _maxabs(g)
        if not (sc > 0.0) or not np.isfinite(g).all():
            return 0
        key = (st, np.round(g / sc, 9).tobytes())
        if key in seen:
            return 0
        seen.add(key)
        gv = np.zeros(m, dtype=np.float64)
        gv[st:st + g.size] = g
        avec = A.T @ gv
        ri = len(rhs)
        for j in np.flatnonzero(avec):
            c_data.append(float(avec[j])); c_rows.append(ri); c_cols.append(int(j))
        for j in np.flatnonzero(gv):
            g_data.append(float(gv[j])); g_rows.append(ri); g_cols.append(int(j))
        rhs.append(float(gv @ b)); row_eq.append(bool(equality))
        return 1

    one = np.ones(1, dtype=np.float64)
    for i in np.flatnonzero(ctx.zero | ctx.nonneg):
        add_generator(int(i), one, bool(ctx.zero[i]))
    nonlinear = [blk for blk in ctx.blocks if blk[0] not in ("zero", "nonnegative")]
    for kind, st, width, dim in nonlinear:
        for g in _initial_generators(kind, dim, width):
            add_generator(st, g)
    if not rhs:
        return None
    I = sparse.eye(n, format="csc")
    cl = np.full(n, -_INF); cu = np.full(n, _INF)
    center = np.zeros(n)
    rho = 0.35
    best_def = float("inf")
    for _it in range(90):
        if _remaining(deadline) <= 0.2:
            break
        R = len(rhs)
        C = sparse.coo_matrix((c_data, (c_rows, c_cols)), shape=(R, n)).tocsc()
        G = sparse.coo_matrix((g_data, (g_rows, g_cols)), shape=(R, m)).tocsc()
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        lo = np.where(np.asarray(row_eq, bool), rhs_arr, -_INF)
        hi = rhs_arr.copy()
        Qh = _lower_hessian(P + rho * I)
        cost = q - rho * center
        try:
            status, x, y, _ = _highs_solve(cost, cl, cu, C, lo, hi, Qh, deadline)
        except Exception:
            break
        if status != _OPTIMAL or x.size != n or not np.isfinite(x).all():
            break
        s = b - A @ x
        cands = []
        dr = _dual_recover(ctx, C, G, rhs_arr, row_eq, x)
        if dr is not None:
            cands.append(dr)
        if np.isfinite(y).all():
            cands.append((x, s, np.asarray(G.T @ (-y)).ravel()))
        for xk, sk, zk in cands:
            ok, rep, score = _verify_solved(ctx, xk, sk, zk)
            if ok and _official({"status": "solved", "x": xk, "s": sk, "z": zk}, ctx):
                return {"status": "solved", "x": xk, "s": sk, "z": zk}
        defect = 0.0
        for kind, st, width, dim in nonlinear:
            blk = s[st:st + width]
            defect = max(defect, _cone_defect(blk, [(kind, 0, width, dim)], False))
        if defect < 0.9 * best_def:
            best_def = defect
            center = x.copy()
            rho = max(rho * 0.8, 1e-3)
        else:
            rho = min(rho * 1.5, 50.0)
        added = 0
        for kind, st, width, dim in nonlinear:
            for g in _violation_generators(kind, dim, width, s[st:st + width], 2e-10):
                added += add_generator(st, g)
        if added == 0:
            break
    return None


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def solve_problem(P, q, A, b, cones, objective_offset=0.0, time_limit=None):
    """Solve the LP/QP (zero/nonnegative cone) instance.

    Returns ``{'status','x','s','z'}`` with one of solved /
    primal_infeasible / dual_infeasible / unresolved.  Never raises, never
    prints.  ``time_limit`` may be a duration in seconds or an absolute
    ``time.monotonic()`` deadline (the dispatcher passes the latter).
    """
    start = time.monotonic()
    try:
        deadline = _deadline(start, time_limit)
        ctx = _prepare(P, q, A, b, cones, objective_offset, deadline)
        if not ctx.linear_only:
            left = _remaining(deadline)
            try:
                ans = _solve_cones_proximal(ctx, min(3.0, 0.45 * max(left, 0.0)))
            except Exception:
                ans = None
            if ans is not None:
                return ans
            ans = _solve_other_cones(ctx)
            if ans is not None:
                return ans
            return _unresolved()

        variants = [None,
                    {"presolve": "off"},
                    {"presolve": "off", "simplex_strategy": 1},
                    {"presolve": "on", "simplex_strategy": 2}]
        seen_status = []
        for opts in variants:
            if _remaining(deadline) <= 0.05:
                break
            try:
                status, sol, res, score, _x0 = _try_optimum(ctx, opts)
            except Exception:
                continue
            seen_status.append(status)
            if sol is not None:
                return {"status": "solved", "x": sol[0], "s": sol[1], "z": sol[2]}
        # Prefer a definite infeasibility diagnosis over an inconclusive one.
        last_status = None
        for st in seen_status:
            if st in (_INFEASIBLE, _UNBOUNDED_OR_INFEASIBLE):
                last_status = st
                break
        if last_status is None:
            for st in seen_status:
                if st == _UNBOUNDED:
                    last_status = st
                    break
        if last_status is None and seen_status:
            last_status = seen_status[0]

        # Pure LP: independent cross-check through scipy.optimize.linprog.
        if not ctx.P.nnz and _remaining(deadline) > 0.1 and last_status != _INFEASIBLE:
            cross = _linprog_crosscheck(ctx)
            if cross is not None:
                return {"status": "solved", "x": cross[0], "s": cross[1], "z": cross[2]}

        # Infeasibility / unboundedness certificates.
        want_primal = last_status in (_INFEASIBLE, _UNBOUNDED_OR_INFEASIBLE)
        want_dual = last_status in (_UNBOUNDED, _UNBOUNDED_OR_INFEASIBLE)
        order = (["primal", "dual"] if want_primal and want_dual else
                 ["primal"] if want_primal else ["dual"] if want_dual else [])
        for which in order:
            if _remaining(deadline) <= 0.1:
                break
            if which == "primal":
                z = _farkas_cert(ctx)
                if z is not None:
                    return {"status": "primal_infeasible", "x": None, "s": None, "z": z}
            else:
                out = _dual_direction_cert(ctx)
                if out is not None:
                    return {"status": "dual_infeasible", "x": out[0], "s": out[1], "z": None}
        # If HiGHS was inconclusive, certificates are still worth trying.
        if not order and _remaining(deadline) > 0.3:
            z = _farkas_cert(ctx)
            if z is not None:
                return {"status": "primal_infeasible", "x": None, "s": None, "z": z}
            out = _dual_direction_cert(ctx)
            if out is not None:
                return {"status": "dual_infeasible", "x": out[0], "s": out[1], "z": None}
        return _unresolved()
    except BaseException:
        return _unresolved()
