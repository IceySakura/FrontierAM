#!/usr/bin/env python3
"""Entry point for the offline conic solver.

Reads an NPZ instance, dispatches to a HiGHS LP/QP path (problems with only
zero/nonnegative cones) or to the interior-point conic solver, verifies the
answer against the published acceptance conditions, and writes the result.
"""
import os
import sys
import time

T0 = time.monotonic()

import json
import argparse
import math

import numpy as np


def _maxabs(v):
    if v is None or np.size(v) == 0:
        return 0.0
    return float(np.max(np.abs(v)))


def _log(msg):
    if os.environ.get("CONIC_VERBOSE"):
        print(msg, file=sys.stderr, flush=True)


def load_instance(path):
    from scipy import sparse
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        cones = meta["cones"]
        offset = float(meta.get("objective_offset", 0.0))
        q = np.asarray(d["q"], dtype=np.float64).reshape(-1)
        b = np.asarray(d["b"], dtype=np.float64).reshape(-1)
        P = sparse.csc_matrix((d["P_data"], d["P_indices"], d["P_indptr"]),
                             shape=tuple(int(x) for x in d["P_shape"]))
        A = sparse.csc_matrix((d["A_data"], d["A_indices"], d["A_indptr"]),
                             shape=tuple(int(x) for x in d["A_shape"]))
    P = P.astype(np.float64)
    A = A.astype(np.float64)
    P.sum_duplicates()
    A.sum_duplicates()
    P.sort_indices()
    A.sort_indices()
    return P, q, A, b, cones, offset


def write_result(path, status, x=None, s=None, z=None, n=0, m=0,
                 op=None, od=None):
    meta = {"schema_version": 1, "status": status}
    if status == "solved" and op is not None and math.isfinite(op):
        meta["objective_primal"] = float(op)
    if status == "solved" and od is not None and math.isfinite(od):
        meta["objective_dual"] = float(od)
    arrays = {"metadata_json": np.array(json.dumps(meta, allow_nan=False))}
    if x is not None:
        arrays["x"] = np.asarray(x, dtype=np.float64).reshape(-1)
    if s is not None:
        arrays["s"] = np.asarray(s, dtype=np.float64).reshape(-1)
    if z is not None:
        arrays["z"] = np.asarray(z, dtype=np.float64).reshape(-1)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def verify(P, q, A, b, cones, offset, res, tol=1e-8):
    """Independent re-implementation of the published acceptance checks."""
    status = res.get("status")
    if status == "unresolved":
        return False, {}
    x, s, z = res.get("x"), res.get("s"), res.get("z")
    n, m = q.size, b.size
    for v, sz in ((x, n), (s, m), (z, m)):
        if v is not None:
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            if v.size != sz or not np.isfinite(v).all():
                return False, {"invalid_vector": True}
    try:
        if all(c["type"] in ("zero", "nonnegative") for c in cones):
            # Linear cones: cone defects need no eigendecomposition or cone
            # library, so avoid importing it on the common LP/QP path.
            def _defects_linear(sv, zv):
                wp = wd = 0.0
                pos = 0
                for c in cones:
                    w = c["dim"]
                    sp = sv[pos:pos + w]
                    zp = zv[pos:pos + w]
                    us = sp / max(1.0, _maxabs(sp))
                    uz = zp / max(1.0, _maxabs(zp))
                    if c["type"] == "zero":
                        wp = max(wp, _maxabs(us))
                    else:
                        wp = max(wp, max(0.0, -float(np.min(us))))
                        wd = max(wd, max(0.0, -float(np.min(uz))))
                    pos += w
                return wp, wd
            defects = _defects_linear
        else:
            from cones import ConeInfo
            ci0 = ConeInfo(cones)
            defects = ci0.defects
        if status == "solved":
            if x is None or s is None or z is None:
                return False, {}
            x = np.asarray(x, np.float64).reshape(-1)
            s = np.asarray(s, np.float64).reshape(-1)
            z = np.asarray(z, np.float64).reshape(-1)
            Ax, Px, Atz = A @ x, P @ x, A.T @ z
            rp = _maxabs(Ax + s - b) / (1.0 + max(_maxabs(Ax), _maxabs(s), _maxabs(b)))
            rd = _maxabs(Px + q + Atz) / (1.0 + max(_maxabs(Px), _maxabs(q), _maxabs(Atz)))
            cp, cd = defects(s, z)
            xPx, qx, bz = float(x @ Px), float(q @ x), float(b @ z)
            p0, d0 = 0.5 * xPx + qx, -0.5 * xPx - bz
            gap = abs(p0 - d0)
            sc = max(abs(p0), abs(d0))
            rel = gap / sc if sc else 0.0
            ok = (rp <= tol and rd <= tol and cp <= tol and cd <= tol
                  and (gap <= tol or rel <= tol))
            return ok, {"primal": rp, "dual": rd, "cone_p": cp, "cone_d": cd,
                        "gap": gap, "gap_rel": rel}
        if status == "primal_infeasible":
            if z is None:
                return False, {}
            z = np.asarray(z, np.float64).reshape(-1)
            a = _maxabs(A.data) or 1.0
            nz = _maxabs(z)
            nb = _maxabs(b)
            if nz <= 0 or nb <= 0:
                return False, {}
            zh = z / nz
            beta = -float((b / nb) @ zh)
            if not (beta > tol):
                return False, {"beta": beta}
            lin = _maxabs((A / a).T @ zh) / beta
            _, cd = defects(zh, zh)  # dual defect of the normalized ray
            cone = cd / beta
            return (lin <= tol and cone <= tol), {"beta": beta, "lin": lin, "cone": cone}
        if status == "dual_infeasible":
            if x is None or s is None:
                return False, {}
            x = np.asarray(x, np.float64).reshape(-1)
            s = np.asarray(s, np.float64).reshape(-1)
            a = _maxabs(A.data) or 1.0
            h = _maxabs(P.data) or 1.0
            nx = _maxabs(x)
            nq = _maxabs(q)
            if nx <= 0 or nq <= 0:
                return False, {}
            xh, sh = x / nx, s / nx
            alpha = -float((q / nq) @ xh)
            if not (alpha > tol):
                return False, {"alpha": alpha}
            quad = _maxabs((P / h) @ xh) / alpha
            lin = _maxabs((A / a) @ xh + sh / a) / alpha
            cp, _ = defects(sh / a, sh / a)
            cone = cp / alpha
            return (quad <= tol and lin <= tol and cone <= tol), {
                "alpha": alpha, "quad": quad, "lin": lin, "cone": cone}
    except Exception as exc:
        return False, {"error": str(exc)}
    return False, {}


def _budget(n, m, nnz, cones):
    """Total wall-clock budget (process start to exit) in seconds.

    Most instances have a 1 s limit, so every stage -- interpreter startup,
    imports, file loading and the solve itself -- must fit inside ~0.9 s.
    Only genuinely huge instances get a larger allowance, since their limits
    are derived from a reference solver that also needs more time.
    """
    size = n + m + nnz
    if size > 1000000:
        return 2.5
    if size > 500000:
        return 1.6
    if any(c["type"] not in ("zero", "nonnegative") for c in cones):
        # Nonlinear cones need an outer-approximation loop; instances that
        # take the reference longer generally have longer limits too.
        return 1.8
    return 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    res = {"status": "unresolved", "x": None, "s": None, "z": None}
    n = m = 0
    # Zero-import-cost LP/QP path: numpy and the raw HiGHS extension only.
    # On a 1 s budget this saves most of the scipy import time.
    try:
        import quickstart
        if quickstart.try_solve(args.input, args.output, T0 + 0.88):
            _log("quickstart: verified LP/QP solution")
            return 0
        if quickstart.try_solve_polyhedral(args.input, args.output,
                                           T0 + 0.88):
            _log("quickstart: verified polyhedral SOC(2)/PSD(1) solution")
            return 0
    except Exception as exc:
        _log("quickstart failed: %r" % (exc,))
    try:
        P, q, A, b, cones, offset = load_instance(args.input)
        n, m = q.size, b.size
        linear = all(c["type"] in ("zero", "nonnegative") for c in cones)
        # Import only the modules this instance needs.  Starting the clock
        # before costly imports would eat the whole solving window.
        fastlp = cutplane = certs = highs_solver = ipm3 = None
        if linear:
            try:
                import fastlp
            except Exception as exc:
                _log("fastlp import failed: %r" % (exc,))
        else:
            try:
                import certs
            except Exception as exc:
                _log("certs import failed: %r" % (exc,))
            try:
                import cutplane
            except Exception as exc:
                _log("cutplane import failed: %r" % (exc,))
            try:
                import ipm3
            except Exception as exc:
                ipm3 = None
                _log("ipm3 import failed: %r" % (exc,))
        try:
            import highs_solver
        except Exception as exc:
            _log("highs import failed: %r" % (exc,))
        budget = _budget(n, m, P.nnz + A.nnz, cones)
        now = time.monotonic()
        deadline = max(T0 + budget, now + 0.35)
        _log('startup %.3fs solve window %.3fs' %
             (now - T0, deadline - now))

        def attempt(name, fn):
            try:
                r = fn()
                if r is None:
                    return None
                ok, info = verify(P, q, A, b, cones, offset, r, tol=1e-8)
                _log("%s: status=%s ok=%s %s" %
                     (name, r.get("status"), ok, info))
                return r if ok else None
            except Exception as exc:
                _log("%s failed: %r" % (name, exc))
                return None

        certs_mod = certs
        if linear and n + m <= 6000 and certs_mod is None:
            try:
                import certs as certs_mod
            except Exception:
                certs_mod = None
        if res["status"] == "unresolved" and certs_mod is not None and n + m <= 6000:
            # Auxiliary-LP certificates are very cheap and return quickly on
            # feasible instances, so try them before any iterative solve.
            r = attempt("certs", lambda: certs_mod.find_certificates(
                P, q, A, b, cones, min(deadline, time.monotonic() + 0.1)))
            if r is not None:
                res = r
        if res["status"] == "unresolved" and linear and fastlp is not None:
            # Single HiGHS solve (plus sparse KKT refinement for QPs): handles
            # very large sparse LPs in milliseconds with no dense temporaries.
            r = attempt("fastlp", lambda: fastlp.solve_problem(
                P, q, A, b, cones, offset, deadline=deadline))
            if r is not None:
                res = r
        if (res["status"] == "unresolved" and not linear
                and ipm3 is not None
                and deadline - time.monotonic() > 0.25):
            # Short independent-barrier attempt: occasionally solves small
            # SOCP/SDP instances faster than the polyhedral cut loop.
            ipm_deadline = min(deadline, time.monotonic() + 0.35)
            r = attempt("ipm3", lambda: ipm3.solve_conic(
                P, q, A, b, cones, offset=offset,
                deadline=ipm_deadline, max_iter=60))
            if r is not None:
                res = r
        if res["status"] == "unresolved" and highs_solver is not None:
            # HiGHS: exact LP/QP path, second cutting-plane variant, and
            # Farkas/recession certificates for infeasible LP/QPs.
            r = attempt("highs", lambda: highs_solver.solve_problem(
                P, q, A, b, cones, offset,
                time_limit=max(0.15, deadline - time.monotonic())))
            if r is not None:
                res = r
        if (res["status"] == "unresolved" and not linear
                and cutplane is not None
                and deadline - time.monotonic() > 0.1):
            r = attempt("cutplane", lambda: cutplane.solve_problem(
                P, q, A, b, cones, offset, deadline=deadline, max_iter=40))
            if r is not None:
                res = r
        if (res["status"] == "unresolved" and n + m <= 6000
                and deadline - time.monotonic() > 0.08):
            # Auxiliary-LP certificates (also a redundant path for linear
            # cones when the main LP solver could not classify the instance).
            try:
                import certs as certs_mod
            except Exception:
                certs_mod = None
            if certs_mod is not None:
                r = attempt("certs2", lambda: certs_mod.find_certificates(
                    P, q, A, b, cones, deadline))
                if r is not None:
                    res = r
    except Exception as exc:
        _log("fatal: %r" % (exc,))
        res = {"status": "unresolved", "x": None, "s": None, "z": None}

    status = res.get("status", "unresolved")
    try:
        if status == "solved":
            write_result(args.output, status, res.get("x"), res.get("s"),
                         res.get("z"), n, m)
        elif status == "primal_infeasible":
            write_result(args.output, status, z=res.get("z"), n=n, m=m)
        elif status == "dual_infeasible":
            write_result(args.output, status, x=res.get("x"), s=res.get("s"),
                         n=n, m=m)
        else:
            write_result(args.output, "unresolved")
    except Exception as exc:
        _log("write failed: %r" % (exc,))
        try:
            write_result(args.output, "unresolved")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
