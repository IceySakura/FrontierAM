import importlib.util
import os
import sysconfig

import numpy as np
from scipy import sparse


_core = None


def core():
    global _core
    if _core is None:
        # Load the preinstalled extension directly, without scipy.optimize's imports.
        base = sysconfig.get_path("platlib")
        directory = os.path.join(base, "scipy", "optimize", "_highspy")
        filename = next(name for name in os.listdir(directory) if name.startswith("_core.") and name.endswith(".so"))
        spec = importlib.util.spec_from_file_location("_core", os.path.join(directory, filename))
        _core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_core)
    return _core


def run_model(A, q, lower, upper, P=None, col_lower=None, col_upper=None, presolve=True,
              time_limit=250.0):
    c = core()
    n, m = len(q), len(upper)
    lp = c.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = q
    lp.col_lower_ = np.full(n, -np.inf) if col_lower is None else col_lower
    lp.col_upper_ = np.full(n, np.inf) if col_upper is None else col_upper
    lp.row_lower_, lp.row_upper_ = lower, upper
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
    lp.a_matrix_.format_ = c.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.asarray(A.indptr, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(A.indices, dtype=np.int32)
    lp.a_matrix_.value_ = A.data
    model = c.HighsModel()
    model.lp_ = lp
    if P is not None and P.nnz:
        hh = c.HighsHessian()
        hh.dim_ = n
        hh.format_ = c.HessianFormat.kSquare
        hh.start_ = np.asarray(P.indptr, dtype=np.int32)
        hh.index_ = np.asarray(P.indices, dtype=np.int32)
        hh.value_ = P.data
        model.hessian_ = hh
    h = c._Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("parallel", "off")
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.setOptionValue("ipm_optimality_tolerance", 1e-12)
    h.setOptionValue("small_matrix_value", 1e-12)
    h.setOptionValue("qp_regularization_value", 1e-12)
    h.setOptionValue("qp_iteration_limit", 20000)
    h.setOptionValue("time_limit", time_limit)
    if not presolve:
        h.setOptionValue("presolve", "off")
    h.passModel(model)
    h.run()
    return h


def zero_rows(problem):
    mask = np.zeros(problem.m, dtype=bool)
    start = 0
    for block in problem.cones:
        d = block["dim"]
        if block["type"] == "zero":
            mask[start:start + d] = True
        start += d
    return mask


def extract_bounds(problem, mask):
    A = problem.A.tocsr()
    counts = np.diff(A.indptr)
    singles = np.flatnonzero(counts == 1)
    columns = A.indices[A.indptr[singles]]
    coefficients = A.data[A.indptr[singles]]
    values = problem.b[singles] / coefficients
    lo, hi = np.full(problem.n, -np.inf), np.full(problem.n, np.inf)
    lower = (coefficients < 0) | mask[singles]
    upper = (coefficients > 0) | mask[singles]
    np.maximum.at(lo, columns[lower], values[lower])
    np.minimum.at(hi, columns[upper], values[upper])
    lorow, hirow = np.full(problem.n, problem.m), np.full(problem.n, problem.m)
    lower &= values == lo[columns]
    upper &= values == hi[columns]
    np.minimum.at(lorow, columns[lower], singles[lower])
    np.minimum.at(hirow, columns[upper], singles[upper])
    keep = np.ones(problem.m, dtype=bool)
    keep[singles] = False
    return lo, hi, lorow, hirow, keep, A


def bound_duals(problem, z, grad, lo, hi, lorow, hirow, csr, x=None):
    rows = np.where(grad >= 0, lorow, hirow)
    present = rows < problem.m
    if x is not None:
        with np.errstate(invalid="ignore"):
            atlower = np.isfinite(lo) & (np.abs(x - lo) < 1e-8 * (1 + np.abs(x) + np.abs(lo)))
            atupper = np.isfinite(hi) & (np.abs(x - hi) < 1e-8 * (1 + np.abs(x) + np.abs(hi)))
        present &= np.where(grad >= 0, atlower, atupper)
    rows = rows[present]
    coefficients = csr.data[csr.indptr[rows]]
    z[rows] += -grad[present] / coefficients
    return z


def separable(problem, lo, hi, lorow, hirow, csr):
    from problem import norm
    P = problem.P
    columns = np.repeat(np.arange(problem.n), np.diff(P.indptr))
    if P.nnz and np.any(P.indices != columns):
        return None
    diagonal = P.diagonal()
    positive = diagonal > 0
    x = np.zeros(problem.n)
    x[positive] = -problem.q[positive] / diagonal[positive]
    lower = ~positive & (problem.q > 0)
    upper = ~positive & (problem.q < 0)
    descent = (lower & ~np.isfinite(lo)) | (upper & ~np.isfinite(hi))
    if descent.any():
        direction = np.zeros(problem.n)
        direction[descent] = -np.sign(problem.q[descent])
        return {"status": "dual_infeasible", "x": direction, "s": -problem.A @ direction}
    x[lower] = lo[lower]
    x[upper] = hi[upper]
    x = np.minimum(hi, np.maximum(lo, x))
    grad = diagonal * x + problem.q
    z = bound_duals(problem, np.zeros(problem.m), grad, lo, hi, lorow, hirow, csr)
    return {"status": "solved", "x": x, "s": problem.b - problem.A @ x, "z": z}


def solve(problem, presolve=True):
    if not problem.A.nnz:
        from problem import Problem
        from verify import cone_defect, check
        if cone_defect(problem.b, problem.cones) <= 1e-12:
            empty = sparse.csc_matrix((0, problem.n))
            p = Problem(problem.P, problem.q, empty, np.zeros(0), [])
            lo, hi = np.full(p.n, -np.inf), np.full(p.n, np.inf)
            rows = np.zeros(p.n, dtype=int)
            result = separable(p, lo, hi, rows, rows, empty.tocsr())
            if result is None:
                result = unconstrained(p)
            if "s" in result:
                result["s"] = problem.b.copy() if result["status"] == "solved" else np.zeros(problem.m)
            if "z" in result:
                result["z"] = np.zeros(problem.m)
            if check(problem, result):
                return result
        else:
            mask = zero_rows(problem)
            z = np.where(mask, -problem.b, np.maximum(-problem.b, 0.0))
            result = {"status": "primal_infeasible", "z": z}
            if check(problem, result):
                return result
        return {"status": "unresolved"}
    lower = np.full(problem.m, -np.inf)
    mask = zero_rows(problem)
    lower[mask] = problem.b[mask]
    bounds = None
    if problem.m > 20:
        bounds = extract_bounds(problem, mask)
        lo, hi, lorow, hirow, keep, csr = bounds
        if np.any(lo > hi):
            j = int(np.flatnonzero(lo > hi)[0])
            rows = np.array([lorow[j], hirow[j]])
            z = np.zeros(problem.m)
            coefs = csr.data[csr.indptr[rows]]
            z[rows] = np.array([-1.0, 1.0]) / coefs
            result = {"status": "primal_infeasible", "z": z}
            from verify import check
            if check(problem, result):
                return result
            result = primal_certificate(problem, mask)
            return result if result is not None else {"status": "unresolved"}
        if not keep.any():
            result = separable(problem, lo, hi, lorow, hirow, csr)
            if result is not None:
                return result
        fixed = np.isfinite(lo) & (lo == hi)
        free = ~fixed
        xfixed = np.zeros(problem.n)
        xfixed[fixed] = lo[fixed]
        Akeep = problem.A[keep, :].tocsc()
        if fixed.any():
            Ared = Akeep[:, free].tocsc()
            bred = problem.b[keep] - Akeep[:, fixed] @ xfixed[fixed]
            lowerred = lower[keep].copy()
            lowerred[mask[keep]] = bred[mask[keep]]
            qred = (problem.q + problem.P @ xfixed)[free]
            Pred = problem.P[free, :][:, free].tocsc()
        else:
            Ared, bred, lowerred, qred, Pred = Akeep, problem.b[keep], lower[keep], problem.q, problem.P
        if not free.any():
            z = bound_duals(problem, np.zeros(problem.m), problem.P @ xfixed + problem.q,
                             lo, hi, lorow, hirow, csr)
            result = {"status": "solved", "x": xfixed, "s": problem.b - problem.A @ xfixed, "z": z}
            from verify import check
            if check(problem, result):
                return result
            cert = primal_certificate(problem, mask)
            return cert if cert is not None else {"status": "unresolved"}
        if Pred.nnz and len(qred) >= 800:
            import ipm
            problem._ipm_tried = True
            try:
                result = ipm.solve(problem, max_iter=80)
                if result["status"] != "unresolved":
                    return result
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
        h = run_model(Ared, qred, lowerred, bred, Pred, lo[free], hi[free], presolve=presolve)
    else:
        h = run_model(problem.A, problem.q, lower, problem.b, problem.P, presolve=presolve)
    status = h.getModelStatus()
    c = core()
    if status == c.HighsModelStatus.kOptimal:
        sol = h.getSolution()
        if bounds is None:
            x = np.asarray(sol.col_value)
        else:
            x = xfixed.copy()
            x[free] = np.asarray(sol.col_value)
        if bounds is None:
            z = -np.asarray(sol.row_dual)
        else:
            z = np.zeros(problem.m)
            z[keep] = -np.asarray(sol.row_dual)
            gradient = problem.P @ x + problem.q + problem.A.T @ z
            z = bound_duals(problem, z, gradient, lo, hi, lorow, hirow, csr, x)
        result = {"status": "solved", "x": x, "s": problem.b - problem.A @ x, "z": z}
        if problem.P.nnz:
            from verify import check
            if not check(problem, result):
                result = polish(problem, result, mask)
        return result
    if status in (c.HighsModelStatus.kInfeasible, c.HighsModelStatus.kUnboundedOrInfeasible):
        cert = primal_certificate(problem, mask)
        if cert is not None:
            return cert
    if status in (c.HighsModelStatus.kUnbounded, c.HighsModelStatus.kUnboundedOrInfeasible):
        cert = dual_certificate(problem, mask)
        if cert is not None:
            return cert
    return {"status": "unresolved"}


def unconstrained(problem):
    from scipy.sparse import linalg as spla
    from verify import check
    from problem import norm
    direction = np.ones(problem.n)
    if norm(problem.P @ direction) < 1e-14 * (norm(problem.P.data) or 1):
        slope = problem.q @ direction
        if slope:
            direction *= -np.sign(slope)
            result = {"status": "dual_infeasible", "x": direction, "s": np.zeros(0)}
            if check(problem, result):
                return result
    try:
        x = spla.spsolve(problem.P, -problem.q)
        result = {"status": "solved", "x": x, "s": np.zeros(0), "z": np.zeros(0)}
        if check(problem, result):
            return result
    except (RuntimeError, ValueError):
        pass
    x = spla.lsmr(problem.P, -problem.q, atol=1e-13, btol=1e-13, maxiter=2000)[0]
    result = {"status": "solved", "x": x, "s": np.zeros(0), "z": np.zeros(0)}
    if check(problem, result):
        return result
    direction = -problem.q - problem.P @ x
    if norm(direction):
        direction /= norm(direction)
        result = {"status": "dual_infeasible", "x": direction, "s": np.zeros(0)}
        if check(problem, result):
            return result
    return {"status": "unresolved"}


def polish(problem, result, mask):
    from scipy import linalg
    from scipy.sparse import linalg as spla
    from problem import norm
    x, z = result["x"].copy(), result["z"].copy()
    slack = problem.b - problem.A @ x
    active = mask | (np.abs(slack) < 1e-7 * (1 + np.abs(problem.b))) | (z > 1e-8)
    rows = np.flatnonzero(active)
    B = problem.A[rows, :]
    za = z[rows].copy()
    K = sparse.bmat([[problem.P, B.T], [B, None]], format="csc")
    rhs = np.r_[-problem.P @ x - problem.q - B.T @ za, problem.b[rows] - B @ x]
    try:
        lu = spla.splu(K)
        delta = lu.solve(rhs)
        for _ in range(3):
            delta += lu.solve(rhs - K @ delta)
    except RuntimeError:
        if K.shape[0] < 1500:
            delta = linalg.lstsq(K.toarray(), rhs, cond=1e-13, check_finite=False)[0]
        else:
            delta = spla.lsmr(K, rhs, atol=1e-13, btol=1e-13, maxiter=2000)[0]
    x += delta[:problem.n]
    za += delta[problem.n:]
    z[:] = 0.0
    z[rows] = za
    return {"status": "solved", "x": x, "s": problem.b - problem.A @ x, "z": z}


def primal_certificate(problem, mask=None):
    if mask is None:
        mask = zero_rows(problem)
    bs = np.max(np.abs(problem.b), initial=0.0)
    if not bs:
        return None
    aa = np.max(np.abs(problem.A.data), initial=0.0) or 1.0
    A = (problem.A.T / aa).tocsc()
    h = run_model(A, problem.b / bs, np.zeros(problem.n), np.zeros(problem.n),
                  col_lower=np.where(mask, -1.0, 0.0), col_upper=np.ones(problem.m),
                  time_limit=.3)
    sol = h.getSolution()
    if sol.value_valid:
        z = np.asarray(sol.col_value)
        if problem.b @ z < -1e-9 * bs:
            result = {"status": "primal_infeasible", "z": z}
            from verify import check
            if check(problem, result):
                return result
    return None


def dual_certificate(problem, mask=None):
    if mask is None:
        mask = zero_rows(problem)
    qs = np.max(np.abs(problem.q), initial=0.0)
    if not qs:
        return None
    aa = np.max(np.abs(problem.A.data), initial=0.0) or 1.0
    A = problem.A / aa
    lower = np.where(mask, 0.0, -np.inf)
    upper = np.zeros(problem.m)
    if problem.P.nnz:
        pp = np.max(np.abs(problem.P.data))
        A = sparse.vstack((A, problem.P / pp), format="csc")
        lower = np.r_[lower, np.zeros(problem.n)]
        upper = np.r_[upper, np.zeros(problem.n)]
    h = run_model(A, problem.q / qs, lower, upper,
                  col_lower=-np.ones(problem.n), col_upper=np.ones(problem.n), time_limit=.3)
    sol = h.getSolution()
    if sol.value_valid:
        x = np.asarray(sol.col_value)
        if problem.q @ x < -1e-9 * qs:
            result = {"status": "dual_infeasible", "x": x, "s": -problem.A @ x}
            from verify import check
            if check(problem, result):
                return result
    return None
