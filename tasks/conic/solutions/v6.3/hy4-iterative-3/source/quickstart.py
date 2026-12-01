"""Ultra-low-startup LP/QP path (numpy + raw HiGHS extension only).

`scipy/__init__.py` and `scipy.sparse` take a large fraction of a 1 s budget
to import.  For instances whose cones are all zero/nonnegative (an LP or QP)
we can read the CSC arrays straight from the NPZ and feed them directly to
the bundled HiGHS 1.8 shared object without importing scipy at all.  All
verification is done with numpy operations on the raw CSC triplets.

Returns True when a verified result has been written, False otherwise (the
caller then falls back to the full solver).
"""
import glob
import importlib.util
import json
import math
import os
import sys
import sysconfig
import time

import numpy as np

_TOL = 1e-8
_H = None
_TRIED = False


def _highs_core():
    global _H, _TRIED
    if _TRIED:
        return _H
    _TRIED = True
    try:
        roots = [sysconfig.get_paths().get("purelib", ""),
                 sysconfig.get_paths().get("platlib", "")]
        for root in roots:
            pat = os.path.join(root, "scipy", "optimize", "_highspy",
                               "_core*.so")
            for path in glob.glob(pat):
                # Register under the canonical module name so that a later
                # ``import scipy.optimize._highspy._core`` reuses this module
                # instead of re-initialising pybind11 (which would fail).
                name = "scipy.optimize._highspy._core"
                spec = importlib.util.spec_from_file_location(name, path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                try:
                    spec.loader.exec_module(mod)
                except Exception:
                    sys.modules.pop(name, None)
                    continue
                if hasattr(mod, "_Highs"):
                    _H = mod
                    return _H
                sys.modules.pop(name, None)
    except Exception:
        pass
    return None


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if v.size else 0.0


def _csc_mv(indptr, indices, data, v, nrow, transpose=False):
    """A @ v (transpose=False) or A.T @ v (transpose=True), duplicates summed."""
    if not transpose:
        out = np.zeros(nrow)
        cols = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        np.add.at(out, indices, data * v[cols])
        return out
    out = np.zeros(len(indptr) - 1)
    cols = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    np.add.at(out, cols, data * v[indices])
    return out


def _lower_hessian(indptr, indices, data, n):
    """Lower triangle (row >= col) of a symmetric CSC matrix.

    HiGHS expects sorted row indices inside each column and no duplicates,
    so sort by (column, row) and combine repeated positions.
    """
    cols = np.repeat(np.arange(n), np.diff(indptr))
    keep = indices >= cols
    rows, dat, colsk = indices[keep], data[keep], cols[keep]
    if rows.size == 0:
        return (np.zeros(n + 1, np.int32), np.zeros(0, np.int32),
                np.zeros(0, np.float64))
    order = np.lexsort((rows, colsk))
    rows, dat, colsk = rows[order], dat[order], colsk[order]
    same = np.empty(rows.size, bool)
    same[0] = False
    same[1:] = (colsk[1:] == colsk[:-1]) & (rows[1:] == rows[:-1])
    starts = np.flatnonzero(~same)
    group_sum = np.add.reduceat(dat, starts)
    ur, uc = rows[starts], colsk[starts]
    counts = np.bincount(uc, minlength=n)
    newptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=newptr[1:])
    return (newptr.astype(np.int32), ur.astype(np.int32),
            group_sum.astype(np.float64))


def _dense_csc(indptr, indices, data, nrow, ncol):
    cols = np.repeat(np.arange(ncol), np.diff(indptr))
    out = np.zeros((nrow, ncol))
    if data.size:
        np.add.at(out, (indices, cols), data)
    return out


def _refine_qp(q, b, cones, Ap, Ai, Ad, Pp, Pi, Pd, x, z, n, m):
    """Active-set KKT refinement for HiGHS 1.8's ~1e-7 accurate QP duals."""
    if n > 2200 or m > 12000 or not Pd.size:
        return x, z
    try:
        P = _dense_csc(Pp, Pi, Pd, n, n)
        cols = np.repeat(np.arange(n), np.diff(Ap))
        zero = np.zeros(m, bool)
        pos = 0
        for c in cones:
            w = c["dim"]
            if c["type"] == "zero":
                zero[pos:pos + w] = True
            pos += w
        Ax = np.zeros(m)
        np.add.at(Ax, Ai, Ad * x[cols])
        s = b - Ax
        act = zero | (s <= 1e-7 * (1.0 + _maxabs(b)))
        na = int(act.sum())
        if na == 0 or na > n + m // 2:
            return x, z
        rowmap = np.full(m, -1, dtype=np.int64)
        rowmap[act] = np.arange(na)
        mask = rowmap[Ai] >= 0
        Aa = np.zeros((na, n))
        np.add.at(Aa, (rowmap[Ai[mask]], cols[mask]), Ad[mask])
        z = np.where(act, z, 0.0)
        K = np.zeros((n + na, n + na))
        K[:n, :n] = P
        K[:n, n:] = Aa.T
        K[n:, :n] = Aa
        for _ in range(4):
            Px = P @ x
            Atz = Aa.T @ z[act]
            rd = Px + q + Atz
            rp = Aa @ x - b[act]
            rhs = np.concatenate([-rd, -rp])
            try:
                d = np.linalg.solve(K, rhs)
            except Exception:
                d = np.linalg.lstsq(K, rhs, rcond=None)[0]
            if not np.isfinite(d).all():
                break
            x = x + d[:n]
            z[act] = z[act] + d[n:]
            if max(_maxabs(rd), _maxabs(rp)) <= 1e-11 * (1.0 + _maxabs(q)):
                break
        if not (np.isfinite(x).all() and np.isfinite(z).all()):
            return None
    except Exception:
        return None
    return x, z


def _cone_defects(s, z, cones):
    wp = wd = 0.0
    pos = 0
    for c in cones:
        w = c["dim"]
        sp, zp = s[pos:pos + w], z[pos:pos + w]
        us = sp / max(1.0, _maxabs(sp))
        uz = zp / max(1.0, _maxabs(zp))
        if c["type"] == "zero":
            wp = max(wp, _maxabs(us))
        else:
            wp = max(wp, max(0.0, -float(np.min(us))))
            wd = max(wd, max(0.0, -float(np.min(uz))))
        pos += w
    return wp, wd


def _polyhedral_cones(cones):
    """Return per-row plan for cones that are exactly polyhedral, else None."""
    plan = []
    pos = 0
    for c in cones:
        kind, dim = c["type"], c["dim"]
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        if kind == "zero":
            for i in range(pos, pos + width):
                plan.append(("eq", i, None))
        elif kind == "nonnegative":
            for i in range(pos, pos + width):
                plan.append(("le", i, None))
        elif kind == "psd" and dim == 1:
            plan.append(("le", pos, None))
        elif kind == "soc" and dim == 2:
            plan.append(("soc2", pos, pos + 1))
        else:
            return None
        pos += width
    return plan


def _poly_defects(s, z, cones):
    wp = wd = 0.0
    pos = 0
    for c in cones:
        kind, dim = c["type"], c["dim"]
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        sp, zp = s[pos:pos + width], z[pos:pos + width]
        us = sp / max(1.0, _maxabs(sp))
        uz = zp / max(1.0, _maxabs(zp))
        if kind == "zero":
            wp = max(wp, _maxabs(us))
        elif kind in ("nonnegative", "psd"):
            wp = max(wp, max(0.0, -float(np.min(us))))
            wd = max(wd, max(0.0, -float(np.min(uz))))
        elif kind == "soc":
            vp = max(0.0, abs(float(us[1])) - float(us[0]))
            vd = max(0.0, abs(float(uz[1])) - float(uz[0]))
            wp = max(wp, vp); wd = max(wd, vd)
        pos += width
    return wp, wd


def try_solve_polyhedral(input_path, output_path, deadline):
    """Exact LP/QP for zero, nonnegative, PSD(1) and SOC(2) cones."""
    try:
        with np.load(input_path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata_json"]))
            cones = meta["cones"]
            if all(c["type"] in ("zero", "nonnegative") for c in cones):
                return False  # handled by try_solve
            plan = _polyhedral_cones(cones)
            if plan is None:
                return False
            q = np.asarray(d["q"], np.float64).reshape(-1)
            b = np.asarray(d["b"], np.float64).reshape(-1)
            Ai = np.asarray(d["A_indices"], np.int64).reshape(-1)
            Ap = np.asarray(d["A_indptr"], np.int64).reshape(-1)
            Ad = np.asarray(d["A_data"], np.float64).reshape(-1)
            Pi = np.asarray(d["P_indices"], np.int64).reshape(-1)
            Pp = np.asarray(d["P_indptr"], np.int64).reshape(-1)
            Pd = np.asarray(d["P_data"], np.float64).reshape(-1)
        n, m = q.size, b.size
        if Ap.size != n + 1 or Pp.size != n + 1 or Ad.size > 60000:
            return False
        hcore = _highs_core()
        if hcore is None:
            return False
        INF = float(hcore.kHighsInf)
        # Map each original A row to one or two HiGHS rows with coefficients.
        nrows = 0
        r0 = np.zeros(m, np.int64)
        r1 = np.zeros(m, np.int64)
        k0 = np.ones(m, np.float64)
        k1 = np.ones(m, np.float64)
        cnt = np.ones(m, np.int64)
        rhs = np.zeros(0)
        lo_parts, hi_parts, recon = [], [], []
        for kind, i, j in plan:
            if kind == "eq":
                r0[i] = nrows
                lo_parts.append(b[i]); hi_parts.append(b[i])
                recon.append(("single", i, nrows))
                nrows += 1
            elif kind == "le":
                r0[i] = nrows
                lo_parts.append(-INF); hi_parts.append(b[i])
                recon.append(("single", i, nrows))
                nrows += 1
            else:
                e1, e2 = nrows, nrows + 1
                r0[i], r1[i] = e1, e2
                k0[i], k1[i] = 1.0, 1.0
                cnt[i] = 2
                r0[j], r1[j] = e1, e2
                k0[j], k1[j] = -1.0, 1.0
                cnt[j] = 2
                lo_parts.extend([-INF, -INF])
                hi_parts.extend([b[i] - b[j], b[i] + b[j]])
                recon.append(("soc2", i, j, e1, e2))
                nrows += 2
        lo = np.asarray(lo_parts, np.float64)
        hi = np.asarray(hi_parts, np.float64)
        cols = np.repeat(np.arange(n), np.diff(Ap))
        mask2 = cnt[Ai] == 2
        R = np.concatenate([r0[Ai], r1[Ai[mask2]]]).astype(np.int64)
        C = np.concatenate([cols, cols[mask2]]).astype(np.int64)
        V = np.concatenate([k0[Ai] * Ad,
                            k1[Ai[mask2]] * Ad[mask2]]).astype(np.float64)
        keep = V != 0.0
        R, C, V = R[keep], C[keep], V[keep]
        order = np.lexsort((R, C))
        R, C, V = R[order], C[order], V[order]
        # HiGHS needs duplicate (row,column) positions summed and sorted.
        if R.size:
            new_group = np.empty(R.size, bool)
            new_group[0] = True
            new_group[1:] = (C[1:] != C[:-1]) | (R[1:] != R[:-1])
            starts = np.flatnonzero(new_group)
            if starts.size < R.size:
                V = np.add.reduceat(V, starts)
                R, C = R[starts], C[starts]
        cptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(C, minlength=n), out=cptr[1:])
        h = hcore._Highs()
        for k, v in (("output_flag", False), ("log_to_console", False),
                     ("log_dev_level", 0), ("threads", 1),
                     ("primal_feasibility_tolerance", 1e-10),
                     ("dual_feasibility_tolerance", 1e-10),
                     ("time_limit", max(0.03, min(deadline - time.monotonic(), 0.5)))):
            try:
                h.setOptionValue(k, v)
            except Exception:
                pass
        model = hcore.HighsModel()
        lp = model.lp_
        lp.num_col_ = n; lp.num_row_ = nrows
        lp.col_cost_ = q
        lp.col_lower_ = np.full(n, -INF)
        lp.col_upper_ = np.full(n, INF)
        lp.row_lower_ = lo
        lp.row_upper_ = hi
        am = lp.a_matrix_
        am.format_ = hcore.MatrixFormat.kColwise
        am.num_col_ = n; am.num_row_ = nrows
        am.start_ = cptr.astype(np.int32)
        am.index_ = R.astype(np.int32)
        am.value_ = V
        if Pd.size:
            hp, hi_, hd = _lower_hessian(Pp, Pi, Pd, n)
            hs = model.hessian_
            hs.dim_ = n
            hs.format_ = hcore.HessianFormat.kTriangular
            hs.start_ = hp; hs.index_ = hi_; hs.value_ = hd
        h.passModel(model)
        h.run()
        if h.getModelStatus() != hcore.HighsModelStatus.kOptimal:
            return False
        sol = h.getSolution()
        x = np.asarray(sol.col_value, np.float64).reshape(-1)[:n].copy()
        y = np.asarray(sol.row_dual, np.float64).reshape(-1)[:nrows]
        lam = -y
        z = np.zeros(m)
        for item in recon:
            if item[0] == "single":
                z[item[1]] = lam[item[2]]
            else:
                _, i, j, e1, e2 = item
                z[i] = lam[e1] + lam[e2]
                z[j] = -lam[e1] + lam[e2]
        Ax = _csc_mv(Ap, Ai, Ad, x, m)
        Px = _csc_mv(Pp, Pi, Pd, x, n) if Pd.size else np.zeros(n)
        Atz = _csc_mv(Ap, Ai, Ad, z, n, transpose=True)
        s = b - Ax
        rp = _maxabs(Ax + s - b) / (1.0 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
        rd = _maxabs(Px + q + Atz) / (1.0 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
        cp, cd = _poly_defects(s, z, cones)
        xPx = float(x @ Px)
        p0 = 0.5 * xPx + float(q @ x)
        d0 = -0.5 * xPx - float(b @ z)
        gap = abs(p0 - d0); sc = max(abs(p0), abs(d0))
        if not (rp <= _TOL and rd <= _TOL and cp <= _TOL and cd <= _TOL
                and (gap <= _TOL or (gap / sc <= _TOL if sc else True))):
            return False
        arrays = {"metadata_json": np.array(json.dumps(
            {"schema_version": 1, "status": "solved"})),
            "x": x, "s": s, "z": z}
        tmp = output_path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, output_path)
        return True
    except Exception:
        return False


def try_solve(input_path, output_path, deadline):
    """Fast LP/QP solve; write result and return True on success."""
    try:
        with np.load(input_path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata_json"]))
            cones = meta["cones"]
            if any(c["type"] not in ("zero", "nonnegative") for c in cones):
                return False
            q = np.asarray(d["q"], np.float64).reshape(-1)
            b = np.asarray(d["b"], np.float64).reshape(-1)
            Ai = np.asarray(d["A_indices"], np.int64).reshape(-1)
            Ap = np.asarray(d["A_indptr"], np.int64).reshape(-1)
            Ad = np.asarray(d["A_data"], np.float64).reshape(-1)
            Pi = np.asarray(d["P_indices"], np.int64).reshape(-1)
            Pp = np.asarray(d["P_indptr"], np.int64).reshape(-1)
            Pd = np.asarray(d["P_data"], np.float64).reshape(-1)
        n, m = q.size, b.size
        if Ap.size != n + 1 or Pp.size != n + 1:
            return False
        hcore = _highs_core()
        if hcore is None:
            return False
        INF = float(hcore.kHighsInf)
        lo = np.full(m, -INF)
        hi = b.copy()
        pos = 0
        for c in cones:
            w = c["dim"]
            if c["type"] == "zero":
                lo[pos:pos + w] = b[pos:pos + w]
            pos += w
        if pos != m:
            return False
        h = hcore._Highs()
        for k, v in (("output_flag", False), ("log_to_console", False),
                     ("log_dev_level", 0), ("threads", 1),
                     ("primal_feasibility_tolerance", 1e-10),
                     ("dual_feasibility_tolerance", 1e-10),
                     ("time_limit", max(0.05, min(deadline - time.monotonic(), 20.0)))):
            try:
                h.setOptionValue(k, v)
            except Exception:
                pass
        model = hcore.HighsModel()
        lp = model.lp_
        lp.num_col_ = n; lp.num_row_ = m
        lp.col_cost_ = q
        lp.col_lower_ = np.full(n, -INF)
        lp.col_upper_ = np.full(n, INF)
        lp.row_lower_ = lo
        lp.row_upper_ = hi
        am = lp.a_matrix_
        am.format_ = hcore.MatrixFormat.kColwise
        am.num_col_ = n; am.num_row_ = m
        am.start_ = Ap.astype(np.int32)
        am.index_ = Ai.astype(np.int32)
        am.value_ = Ad
        if Pd.size:
            hp, hi_, hd = _lower_hessian(Pp, Pi, Pd, n)
            hs = model.hessian_
            hs.dim_ = n
            hs.format_ = hcore.HessianFormat.kTriangular
            hs.start_ = hp
            hs.index_ = hi_
            hs.value_ = hd
        h.passModel(model)
        h.run()
        if h.getModelStatus() != hcore.HighsModelStatus.kOptimal:
            return False
        sol = h.getSolution()
        x = np.asarray(sol.col_value, np.float64).reshape(-1)[:n].copy()
        z = -np.asarray(sol.row_dual, np.float64).reshape(-1)[:m].copy()
        if Pd.size:
            rz = _refine_qp(q, b, cones, Ap, Ai, Ad, Pp, Pi, Pd, x, z, n, m)
            if rz is None:
                return False
            x, z = rz
        Ax = _csc_mv(Ap, Ai, Ad, x, m)
        Px = _csc_mv(Pp, Pi, Pd, x, n) if Pd.size else np.zeros(n)
        Atz = _csc_mv(Ap, Ai, Ad, z, n, transpose=True)
        s = b - Ax
        rp = _maxabs(Ax + s - b) / (1.0 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
        rd = _maxabs(Px + q + Atz) / (1.0 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
        cp, cd = _cone_defects(s, z, cones)
        xPx = float(x @ Px)
        p0 = 0.5 * xPx + float(q @ x)
        d0 = -0.5 * xPx - float(b @ z)
        gap = abs(p0 - d0)
        sc = max(abs(p0), abs(d0))
        ok = (rp <= _TOL and rd <= _TOL and cp <= _TOL and cd <= _TOL
              and (gap <= _TOL or (gap / sc <= _TOL if sc else True)))
        if not ok:
            return False
        metaout = {"schema_version": 1, "status": "solved"}
        arrays = {"metadata_json": np.array(json.dumps(metaout)),
                  "x": x, "s": s, "z": z}
        tmp = output_path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, output_path)
        return True
    except Exception:
        return False
