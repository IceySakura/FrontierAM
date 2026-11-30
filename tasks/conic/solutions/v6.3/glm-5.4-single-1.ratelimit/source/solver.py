#!/usr/bin/env python3
"""Conic optimization solver: LP/QP through SciPy's native HiGHS, with a
best-effort primal-barrier conic interior-point solver for SOC/PSD/exponential
cones.  The external contract is the NPZ input/output format from INSTRUCTION.md.
"""

import argparse
import json
import math
import sys
import time

import numpy as np
from scipy import sparse

import scipy.optimize._highspy._core as highs

INF = highs.kHighsInf


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def load_problem(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        if meta.get("schema_version") != 1:
            raise ValueError("unsupported input schema")
        mats = {}
        for prefix in ("P", "A"):
            mats[prefix] = sparse.csc_matrix(
                (data[prefix + "_data"], data[prefix + "_indices"],
                 data[prefix + "_indptr"]),
                shape=tuple(data[prefix + "_shape"]))
        P, A = mats["P"], mats["A"]
        q = np.asarray(data["q"], dtype=np.float64).reshape(-1)
        b = np.asarray(data["b"], dtype=np.float64).reshape(-1)
    P = P.astype(np.float64)
    A = A.astype(np.float64)
    for M in (P, A):
        M.sum_duplicates()
        M.eliminate_zeros()
        M.sort_indices()
    return P, q, A, b, meta


def save_result(path, status, x=None, s=None, z=None, objective_primal=None,
                objective_dual=None):
    arrays = {"metadata_json": np.array(json.dumps(
        {"schema_version": 1, "status": status}, sort_keys=True))}
    if x is not None:
        arrays["x"] = np.asarray(x, dtype=np.float64).reshape(-1)
    if s is not None:
        arrays["s"] = np.asarray(s, dtype=np.float64).reshape(-1)
    if z is not None:
        arrays["z"] = np.asarray(z, dtype=np.float64).reshape(-1)
    if objective_primal is not None:
        arrays["objective_primal"] = np.float64(objective_primal)
    if objective_dual is not None:
        arrays["objective_dual"] = np.float64(objective_dual)
    with open(path, "wb") as stream:
        np.savez_compressed(stream, **arrays)


def save_unresolved(path):
    save_result(path, "unresolved")


# ----------------------------------------------------------------------------
# Cone bookkeeping and independent residual checks
# ----------------------------------------------------------------------------

def cone_rows(cones):
    """Return (zero_rows, nonnegative_rows, other_present)."""
    zero, nn, other = [], [], False
    start = 0
    for cone in cones:
        kind = cone["type"]
        dim = int(cone["dim"])
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        if kind == "zero":
            zero.extend(range(start, start + width))
        elif kind == "nonnegative":
            nn.extend(range(start, start + width))
        else:
            other = True
        start += width
    return (np.asarray(zero, dtype=np.int64),
            np.asarray(nn, dtype=np.int64), other)


def _exp_violation(v):
    x, y, z = map(float, v)
    boundary = max(abs(y), max(x, 0.0), max(-z, 0.0))
    if y > 0.0 and z > 0.0:
        interior = max(0.0, x - y * (math.log(z) - math.log(y)))
        return min(interior, boundary)
    return boundary


def _smat(v, d):
    X = np.zeros((d, d))
    k = 0
    for j in range(d):
        if j:
            vals = v[k:k + j] / math.sqrt(2.0)
            X[:j, j] = vals
            X[j, :j] = vals
            k += j
        X[j, j] = v[k]
        k += 1
    return X


def cone_defect(v, cones, dual):
    worst = 0.0
    start = 0
    for cone in cones:
        kind, dim = cone["type"], int(cone["dim"])
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        block = v[start:start + width]
        start += width
        u = block / max(1.0, float(np.max(np.abs(block), initial=0.0)))
        if kind == "zero":
            violation = 0.0 if dual else float(np.max(np.abs(u), initial=0.0))
        elif kind == "nonnegative":
            violation = max(0.0, -float(np.min(u, initial=0.0)))
        elif kind == "soc":
            violation = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0]))
        elif kind == "exponential":
            t = (-u[1], -u[0], math.e * u[2]) if dual else tuple(u)
            violation = _exp_violation(t)
        else:
            try:
                ev = np.linalg.eigvalsh(_smat(u, dim))
                violation = max(0.0, -float(ev[0]))
            except Exception:
                violation = 1.0
        worst = max(worst, violation)
    return worst


def solution_residuals(P, q, A, b, cones, x, s, z):
    Ax = A @ x
    Px = P @ x
    Atz = A.T @ z
    if not (np.all(np.isfinite(Ax)) and np.all(np.isfinite(Px)) and
            np.all(np.isfinite(Atz))):
        return np.inf
    primal = float(np.max(np.abs(Ax + s - b), initial=0.0)) / (
        1.0 + max(float(np.max(np.abs(Ax), initial=0.0)),
                  float(np.max(np.abs(s), initial=0.0)),
                  float(np.max(np.abs(b), initial=0.0))))
    dual = float(np.max(np.abs(Px + q + Atz), initial=0.0)) / (
        1.0 + max(float(np.max(np.abs(Px), initial=0.0)),
                  float(np.max(np.abs(q), initial=0.0)),
                  float(np.max(np.abs(Atz), initial=0.0))))
    p0 = 0.5 * float(x @ Px) + float(q @ x)
    d0 = -0.5 * float(x @ Px) - float(b @ z)
    gap = abs(p0 - d0)
    rel = gap / max(abs(p0), abs(d0)) if max(abs(p0), abs(d0)) else 0.0
    pc = cone_defect(s, cones, False)
    dc = cone_defect(z, cones, True)
    return max(primal, dual, pc, dc, min(gap, rel))


# ----------------------------------------------------------------------------
# Native HiGHS LP/QP
# ----------------------------------------------------------------------------

def _highs_options(h, is_qp):
    h.setOptionValue("output_flag", False)
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.setOptionValue("ipm_optimality_tolerance", 1e-12)
    h.setOptionValue("time_limit", 0.75)


def _build_highs(P, q, A, b, zero_rows, nn_rows):
    n, m = P.shape[0], A.shape[0]
    lp = highs.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = m
    lp.col_cost_ = np.asarray(q, dtype=np.float64)
    lp.col_lower_ = np.full(n, -INF)
    lp.col_upper_ = np.full(n, INF)
    rl = np.full(m, -INF)
    ru = np.full(m, INF)
    if len(zero_rows):
        rl[zero_rows] = b[zero_rows]
        ru[zero_rows] = b[zero_rows]
    if len(nn_rows):
        ru[nn_rows] = b[nn_rows]
    lp.row_lower_ = rl
    lp.row_upper_ = ru
    mat = highs.HighsSparseMatrix()
    mat.num_col_ = n
    mat.num_row_ = m
    mat.format_ = highs.MatrixFormat.kColwise
    mat.start_ = A.indptr.astype(np.int32)
    mat.index_ = A.indices.astype(np.int32)
    mat.value_ = A.data.astype(np.float64)
    lp.a_matrix_ = mat

    h = highs._Highs()
    if P.nnz:
        T = sparse.tril(P, k=0, format="csc")
        T.sum_duplicates()
        T = T.astype(np.float64)
        hess = highs.HighsHessian()
        hess.dim_ = n
        hess.format_ = highs.HessianFormat.kTriangular
        hess.start_ = T.indptr.astype(np.int32)
        hess.index_ = T.indices.astype(np.int32)
        hess.value_ = T.data.astype(np.float64)
        model = highs.HighsModel()
        model.lp_ = lp
        model.hessian_ = hess
        st = h.passModel(model)
    else:
        st = h.passModel(lp)
    if st != highs.HighsStatus.kOk:
        raise RuntimeError("HiGHS passModel failed")
    return h


def solve_highs(P, q, A, b, zero_rows, nn_rows):
    h = _build_highs(P, q, A, b, zero_rows, nn_rows)
    _highs_options(h, P.nnz > 0)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    sol = h.getSolution()
    x = np.asarray(sol.col_value, dtype=np.float64)
    row_dual = np.asarray(sol.row_dual, dtype=np.float64)
    z = -row_dual
    return x, z, status


def polish_qp(P, q, A, b, cones, x, z):
    """Active-set polish of a HiGHS LP/QP solution.

    Equality (zero-cone) rows are always active.  Nonnegative rows with tiny
    slack are treated as active; violated inactive rows are added, and active
    rows with a negative multiplier are dropped.  The KKT system is solved by
    sparse LU, with a least-squares fallback.
    """
    n, m = P.shape[0], A.shape[0]
    kinds = []
    for cone in cones:
        kind = cone["type"]
        width = (int(cone["dim"]) * (int(cone["dim"]) + 1) // 2
                 if kind == "psd" else int(cone["dim"]))
        kinds.extend([kind] * width)
    s = b - A @ x
    active = [i for i in range(m) if kinds[i] == "zero" or
              (kinds[i] == "nonnegative" and
               s[i] <= 1e-7 * (1.0 + abs(float(b[i]))))]
    active = sorted(set(active))
    best = None
    best_res = np.inf
    for _ in range(30):
        Aact = A[active, :] if active else sparse.csc_matrix((0, n))
        pscale = max(1.0, float(np.max(np.abs(P.data), initial=0.0)))
        rhs = np.concatenate([-q, b[active] if active else np.zeros(0)])
        sol = None
        if n + len(active) <= 1200:
            K = sparse.bmat([[P, Aact.T], [Aact, None]], format="csc")
            try:
                sol = np.linalg.lstsq(K.toarray(), rhs, rcond=None)[0]
            except Exception:
                sol = None
        else:
            from scipy.sparse import linalg as splinalg
            delta = 1e-12 * pscale
            K = sparse.bmat([[P + delta * sparse.eye(n, format="csc"), Aact.T],
                             [Aact, -delta * sparse.eye(len(active), format="csc")]],
                            format="csc")
            try:
                lu = splinalg.splu(K, permc_spec="COLAMD", diag_pivot_thresh=0.1)
                sol = lu.solve(rhs)
            except Exception:
                sol = None
        if sol is None or not np.all(np.isfinite(sol)):
            break
        xn = sol[:n]
        zn = np.zeros(m)
        if active:
            zn[active] = sol[n:]
        sn = b - A @ xn
        res = solution_residuals(P, q, A, b, cones, xn, sn, zn)
        if res < best_res:
            best_res = res
            best = (xn.copy(), sn.copy(), zn.copy())
        bad = []
        for i in range(m):
            if kinds[i] == "nonnegative" and i not in active:
                if sn[i] < -1e-9 * (1.0 + abs(float(b[i]))):
                    bad.append(i)
        neg = []
        for i in active:
            if kinds[i] == "nonnegative" and zn[i] < -1e-9:
                neg.append(i)
        if not bad and not neg:
            break
        if bad:
            active = sorted(set(active + bad))
        elif neg:
            active = sorted(set(active) - set(neg))
        else:
            break
    if best is not None and best_res < np.inf:
        return best
    return x, s, z


def certificate_primal_infeasible(P, q, A, b, cones, zero_rows, nn_rows):
    """max -b'z  s.t. A'z=0, z in K*, |z|_inf <= 1."""
    m, n = A.shape
    h = highs._Highs()
    h.setOptionValue("output_flag", False)
    lp = highs.HighsLp()
    lp.num_col_ = m
    # rows: A'z = 0
    lp.num_row_ = n
    lp.col_cost_ = np.asarray(b, dtype=np.float64)
    lb = np.full(m, -1.0)
    ub = np.full(m, 1.0)
    if len(nn_rows):
        lb[nn_rows] = 0.0
    lp.col_lower_ = lb
    lp.col_upper_ = ub
    lp.row_lower_ = np.zeros(n)
    lp.row_upper_ = np.zeros(n)
    mat = highs.HighsSparseMatrix()
    mat.num_col_ = m
    mat.num_row_ = n
    mat.format_ = highs.MatrixFormat.kColwise
    AT = A.T.tocsc()
    mat.start_ = AT.indptr.astype(np.int32)
    mat.index_ = AT.indices.astype(np.int32)
    mat.value_ = AT.data.astype(np.float64)
    lp.a_matrix_ = mat
    h.passModel(lp)
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    if status not in ("Optimal",):
        return None
    z = np.asarray(h.getSolution().col_value, dtype=np.float64)
    obj = float(b @ z)
    norm = float(np.max(np.abs(z), initial=0.0))
    if norm > 0 and obj < -1e-8 * max(1.0, float(np.max(np.abs(b), initial=0.0))):
        return z / norm
    return None


def certificate_dual_infeasible(P, q, A, b, cones, zero_rows, nn_rows):
    """min q'x  s.t. Px=0, Ax+s=0, s in K, |x|,|s| <= 1."""
    m, n = A.shape
    # variables [x (n), s (m)]
    h = highs._Highs()
    h.setOptionValue("output_flag", False)
    lp = highs.HighsLp()
    lp.num_col_ = n + m
    lp.num_row_ = n + m
    cost = np.concatenate([q, np.zeros(m)])
    lp.col_cost_ = np.asarray(cost, dtype=np.float64)
    lb = np.concatenate([np.full(n, -1.0), np.full(m, -1.0)])
    ub = np.concatenate([np.full(n, 1.0), np.full(m, 1.0)])
    if len(zero_rows):
        lb[n + zero_rows] = 0.0
        ub[n + zero_rows] = 0.0
    if len(nn_rows):
        lb[n + nn_rows] = 0.0
    lp.col_lower_ = lb
    lp.col_upper_ = ub
    lp.row_lower_ = np.zeros(n + m)
    lp.row_upper_ = np.zeros(n + m)
    mat = highs.HighsSparseMatrix()
    mat.num_col_ = n + m
    mat.num_row_ = n + m
    mat.format_ = highs.MatrixFormat.kColwise
    blocks = [[P, None], [A, sparse.eye(m, format="csc")]]
    M = sparse.bmat(blocks, format="csc")
    mat.start_ = M.indptr.astype(np.int32)
    mat.index_ = M.indices.astype(np.int32)
    mat.value_ = M.data.astype(np.float64)
    lp.a_matrix_ = mat
    h.passModel(lp)
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    if status != "Optimal":
        return None
    sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
    x, s = sol[:n], sol[n:]
    obj = float(q @ x)
    norm = float(np.max(np.abs(x), initial=0.0))
    if norm > 0 and obj < -1e-8 * max(1.0, float(np.max(np.abs(q), initial=0.0))):
        return x / norm, s / norm
    return None


def check_primal_certificate(A, b, cones, z):
    norm = float(np.max(np.abs(z), initial=0.0))
    if not np.isfinite(norm) or norm <= 0.0:
        return False
    z = z / norm
    bnorm = float(np.max(np.abs(b), initial=0.0))
    if bnorm <= 0.0:
        return False
    beta = -float((b / bnorm) @ z)
    if not np.isfinite(beta) or beta <= 1e-8:
        return False
    ascale = float(np.max(np.abs(A.data), initial=0.0)) or 1.0
    lin = float(np.max(np.abs(A.T @ (z / ascale)), initial=0.0)) / beta
    if not np.isfinite(lin) or lin > 1e-8:
        return False
    cd = cone_defect(z, cones, True) / beta
    return np.isfinite(cd) and cd <= 1e-8


def check_dual_certificate(P, q, A, b, cones, x, s):
    norm = float(np.max(np.abs(x), initial=0.0))
    if not np.isfinite(norm) or norm <= 0.0:
        return False
    x = x / norm
    s = s / norm
    qnorm = float(np.max(np.abs(q), initial=0.0))
    if qnorm <= 0.0:
        return False
    alpha = -float((q / qnorm) @ x)
    if not np.isfinite(alpha) or alpha <= 1e-8:
        return False
    ascale = float(np.max(np.abs(A.data), initial=0.0)) or 1.0
    hscale = float(np.max(np.abs(P.data), initial=0.0)) or 1.0
    quad = float(np.max(np.abs((P / hscale) @ x), initial=0.0)) / alpha
    if not np.isfinite(quad) or quad > 1e-8:
        return False
    lin = float(np.max(np.abs((A / ascale) @ x + s / ascale), initial=0.0)) / alpha
    if not np.isfinite(lin) or lin > 1e-8:
        return False
    cd = cone_defect(s / ascale, cones, False) / alpha
    return np.isfinite(cd) and cd <= 1e-8


def solve_lp_qp(P, q, A, b, cones, deadline):
    zero_rows, nn_rows, other = cone_rows(cones)
    if other:
        return None
    x, z, status = solve_highs(P, q, A, b, zero_rows, nn_rows)
    s = b - A @ x
    res0 = solution_residuals(P, q, A, b, cones, x, s, z)
    if res0 <= 1e-8:
        return {"status": "solved", "x": x, "s": s, "z": z}
    if status == "Optimal" or status in ("Unbounded", "UnboundedOrInfeasible"):
        xn, sn, zn = polish_qp(P, q, A, b, cones, x, z)
        res = solution_residuals(P, q, A, b, cones, xn, sn, zn)
        if res <= 1e-8:
            return {"status": "solved", "x": xn, "s": sn, "z": zn}
    if status == "Optimal":
        return {"status": "unresolved"}
    if status in ("Infeasible", "UnboundedOrInfeasible"):
        cert = certificate_primal_infeasible(P, q, A, b, cones, zero_rows, nn_rows)
        if cert is not None and check_primal_certificate(A, b, cones, cert):
            return {"status": "primal_infeasible", "z": cert}
    if status in ("Unbounded", "UnboundedOrInfeasible"):
        cert = certificate_dual_infeasible(P, q, A, b, cones, zero_rows, nn_rows)
        if cert is not None:
            xcert, scert = cert
            if check_dual_certificate(P, q, A, b, cones, xcert, scert):
                return {"status": "dual_infeasible", "x": xcert, "s": scert}
    return {"status": "unresolved"}


# ----------------------------------------------------------------------------
# Best-effort conic IPM
# ----------------------------------------------------------------------------

def solve_conic(P, q, A, b, cones, deadline):
    try:
        from conic import ConicIPM
    except Exception:
        return {"status": "unresolved"}
    try:
        solver = ConicIPM(P, q, A, b, cones, tol=1e-9)
        res = solver.solve(max_outer=45, max_inner=40, mu0=1.0, sigma=0.35,
                           deadline=time.time() + 0.7)
    except Exception:
        return {"status": "unresolved"}
    if res.get("status") != "solved":
        return {"status": "unresolved"}
    x, s, z = res["x"], res["s"], res["z"]
    # Try to reduce the dual residual by projecting z onto A'z = -Px-q.
    try:
        rd = np.asarray(P @ x + q + A.T @ z).ravel()
        dz = -np.linalg.lstsq(A.T.toarray(), rd, rcond=None)[0]
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            z2 = z + alpha * dz
            if solution_residuals(P, q, A, b, cones, x, s, z2) <= 1e-8:
                return {"status": "solved", "x": x, "s": s, "z": z2}
    except Exception:
        pass
    if solution_residuals(P, q, A, b, cones, x, s, z) <= 1e-8:
        return {"status": "solved", "x": x, "s": s, "z": z}
    return {"status": "unresolved"}


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    start = time.time()
    try:
        P, q, A, b, meta = load_problem(args.input)
        cones = meta.get("cones", [])
        result = solve_lp_qp(P, q, A, b, cones, start + 0.85)
        if result is None:
            result = solve_conic(P, q, A, b, cones, start + 0.85)
    except Exception:
        result = {"status": "unresolved"}
    status = result.get("status", "unresolved")
    if status == "solved":
        save_result(args.output, "solved", result.get("x"), result.get("s"),
                    result.get("z"))
    elif status == "primal_infeasible" and "z" in result:
        save_result(args.output, "primal_infeasible", z=result["z"])
    elif status == "dual_infeasible" and "x" in result and "s" in result:
        save_result(args.output, "dual_infeasible", x=result["x"], s=result["s"])
    else:
        save_unresolved(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
