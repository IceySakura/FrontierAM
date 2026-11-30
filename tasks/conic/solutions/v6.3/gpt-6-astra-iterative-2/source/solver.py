"""Sparse convex conic optimization, with original-coordinate verification."""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
_numpy_exports = np.__all__
try:
    # SciPy's array API compatibility layer otherwise imports testing/f2py.
    np.__all__ = [s for s in _numpy_exports if s not in ("testing", "f2py", "ma", "polynomial", "char", "rec", "strings")]
    from scipy import sparse
finally:
    np.__all__ = _numpy_exports

START = time.monotonic()
DEBUG = bool(os.environ.get("CONIC_DEBUG"))


def norm(x):
    return float(np.max(np.abs(x), initial=0.0))


class Problem:
    def __init__(self, P, q, A, b, cones):
        self.P, self.q, self.A, self.b, self.cones = P, q, A, b, cones
        self.n, self.m = len(q), len(b)
        self.polyhedral = all(c["type"] in ("zero", "nonnegative") for c in cones)
        self.at = A.T.tocsc()
        self.ascale = norm(A.data) or 1.0
        self.pscale = norm(P.data) or 1.0

    @property
    def A_csr(self):
        if not hasattr(self, "_A_csr"):
            self._A_csr = self.A.tocsr()
        return self._A_csr

    @property
    def A_unit(self):
        if not hasattr(self, "_A_unit"):
            self._A_unit = sparse.csc_matrix((self.A.data / self.ascale, self.A.indices,
                                              self.A.indptr), shape=self.A.shape)
        return self._A_unit

    @property
    def P_unit(self):
        if not hasattr(self, "_P_unit"):
            self._P_unit = sparse.csc_matrix((self.P.data / self.pscale, self.P.indices,
                                              self.P.indptr), shape=self.P.shape)
        return self._P_unit

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata_json"]))
            mats = []
            for k in ("P", "A"):
                mat = sparse.csc_matrix(
                    (f[k + "_data"], f[k + "_indices"], f[k + "_indptr"]),
                    shape=tuple(f[k + "_shape"]),
                    dtype=np.float64,
                )
                mat.sum_duplicates()
                mat.eliminate_zeros()
                mat.sort_indices()
                mats.append(mat)
            return cls(mats[0], np.asarray(f["q"], dtype=np.float64), mats[1],
                       np.asarray(f["b"], dtype=np.float64), meta["cones"])

    def residuals(self, x, s, z):
        ax, px, az = self.A @ x, self.P @ x, self.at @ z
        p = 0.5 * (x @ px) + self.q @ x
        d = -0.5 * (x @ px) - self.b @ z
        return (
            norm(ax + s - self.b) / (1 + max(norm(ax), norm(s), norm(self.b))),
            norm(px + self.q + az) / (1 + max(norm(px), norm(self.q), norm(az))),
            abs(p - d) / max(1.0, abs(p), abs(d)),
        )


def cone_checks(p):
    if not hasattr(p, "_cone_checks"):
        from cones import Cones
        p._cone_checks = Cones(p.cones)
    return p._cone_checks


def bound_data(prob):
    if hasattr(prob, "_bounds"):
        return prob._bounds
    eq = np.zeros(prob.m, dtype=bool)
    k = 0
    for c in prob.cones:
        if c["type"] == "zero":
            eq[k:k + c["dim"]] = True
        k += c["dim"]

    csr = prob.A_csr
    rownnz = np.diff(csr.indptr)
    single = np.flatnonzero(rownnz == 1)
    columns = csr.indices[csr.indptr[single]]
    values = csr.data[csr.indptr[single]]
    bounds = prob.b[single] / values
    islower = (values < 0.) | eq[single]
    isupper = (values > 0.) | eq[single]
    clower = np.full(prob.n, -np.inf)
    cupper = np.full(prob.n, np.inf)
    np.maximum.at(clower, columns[islower], bounds[islower])
    np.minimum.at(cupper, columns[isupper], bounds[isupper])
    lowerrow = np.full(prob.n, prob.m, dtype=int)
    upperrow = np.full(prob.n, prob.m, dtype=int)
    mask = islower & (bounds == clower[columns])
    np.minimum.at(lowerrow, columns[mask], single[mask])
    mask = isupper & (bounds == cupper[columns])
    np.minimum.at(upperrow, columns[mask], single[mask])
    keep = np.flatnonzero(rownnz != 1)
    prob._bounds = eq, csr, clower, cupper, lowerrow, upperrow, keep
    return prob._bounds


def box_solve(prob):
    if prob.P.nnz > prob.n:
        return None
    if prob.P.nnz:
        pc = np.repeat(np.arange(prob.n), np.diff(prob.P.indptr))
        if not np.array_equal(prob.P.indices, pc):
            return None
    csr = prob.A_csr
    if np.max(np.diff(csr.indptr), initial=0) > 1:
        return None
    eq, csr, lo, hi, lr, ur, keep = bound_data(prob)
    bad = np.flatnonzero((np.diff(csr.indptr) == 0) & np.where(eq, prob.b != 0., prob.b < 0.))
    if len(bad):
        j = bad[0]
        z = np.zeros(prob.m)
        z[j] = -np.sign(prob.b[j])
        return dict(status="primal_infeasible", z=z)
    conflict = np.flatnonzero(lo > hi)
    if len(conflict):
        j = conflict[0]
        z = np.zeros(prob.m)
        z[lr[j]] -= 1 / csr.data[csr.indptr[lr[j]]]
        z[ur[j]] += 1 / csr.data[csr.indptr[ur[j]]]
        return dict(status="primal_infeasible", z=z)
    diagonal = prob.P.diagonal()
    curved = diagonal > 0.
    descending = (~curved) & (((prob.q > 0.) & np.isneginf(lo)) |
                             ((prob.q < 0.) & np.isposinf(hi)))
    if np.any(descending):
        x = np.where(descending, -np.sign(prob.q), 0.)
        return dict(status="dual_infeasible", x=x, s=-(prob.A @ x))
    x = np.zeros(prob.n)
    x[curved] = -prob.q[curved] / diagonal[curved]
    x[(~curved) & (prob.q > 0.)] = lo[(~curved) & (prob.q > 0.)]
    x[(~curved) & (prob.q < 0.)] = hi[(~curved) & (prob.q < 0.)]
    x = np.minimum(hi, np.maximum(lo, x))
    gradient = diagonal * x + prob.q
    rows = np.where(gradient >= 0., lr, ur)
    valid = rows < prob.m
    z = np.zeros(prob.m)
    rr = rows[valid]
    z[rr] = -gradient[valid] / csr.data[csr.indptr[rr]]
    return dict(status="solved", x=x, s=prob.b - prob.A @ x, z=z)


def linear_solve(prob):
    from highs_api import module, run as run_arrays
    h = module()
    eq, csr, clower, cupper, lowerrow, upperrow, keep = bound_data(prob)

    def run(A, c, lower, upper, clower=None, cupper=None, P=None):
        n, m = A.shape[1], A.shape[0]
        hessian = None
        if P is not None and P.nnz:
            tri = sparse.tril(P, format="csc")
            hessian = (tri.indptr, tri.indices, tri.data)
        return run_arrays(n, m, A.indptr, A.indices, A.data, c, lower, upper,
                          clower, cupper, hessian)

    conflict = np.flatnonzero(clower > cupper)
    if len(conflict):
        j = conflict[0]
        lo, hi = lowerrow[j], upperrow[j]
        z = np.zeros(prob.m)
        z[lo] -= 1 / csr.data[csr.indptr[lo]]
        z[hi] += 1 / csr.data[csr.indptr[hi]]
        return dict(status="primal_infeasible", z=z)
    lower = np.where(eq[keep], prob.b[keep], -h.kHighsInf)
    solver = run(prob.A[keep].tocsc(), prob.q, lower, prob.b[keep],
                 clower, cupper, P=prob.P)
    status = solver.getModelStatus()
    if DEBUG:
        print("HiGHS", status, file=sys.stderr)
    sol = solver.getSolution()
    if status == h.HighsModelStatus.kOptimal or (sol.value_valid and sol.dual_valid):
        x = np.asarray(sol.col_value)
        z = np.zeros(prob.m)
        z[keep] = -np.asarray(sol.row_dual)
        reduced = np.asarray(sol.col_dual)
        rows = np.where(reduced >= 0., lowerrow, upperrow)
        valid = rows < prob.m
        rr = rows[valid]
        z[rr] = -reduced[valid] / csr.data[csr.indptr[rr]]
        s = prob.b - prob.A @ x
        error = max(prob.residuals(x, s, z))
        if error > 2e-10 and prob.P.nnz and (status == h.HighsModelStatus.kOptimal or error < 1e-3):
            x, s, z = polish_qp(prob, x, s, z, eq)
        candidate = dict(status="solved", x=x, s=s, z=z)
        if valid_result(prob, candidate):
            return candidate
    if status in (h.HighsModelStatus.kInfeasible, h.HighsModelStatus.kUnboundedOrInfeasible):
        bs = norm(prob.b) or 1.0
        cert = run(prob.at / prob.ascale, prob.b / bs,
                   np.zeros(prob.n), np.zeros(prob.n),
                   np.where(eq, -1., 0.), np.ones(prob.m))
        if cert.getModelStatus() == h.HighsModelStatus.kOptimal:
            z = np.asarray(cert.getSolution().col_value)
            if prob.b @ z < -1e-9 * bs:
                return dict(status="primal_infeasible", z=z)
    if status in (h.HighsModelStatus.kUnbounded, h.HighsModelStatus.kUnboundedOrInfeasible):
        A = sparse.vstack((prob.A / prob.ascale, prob.P / prob.pscale), format="csc")
        lo = np.r_[np.where(eq, 0., -h.kHighsInf), np.zeros(prob.n)]
        hi = np.zeros(prob.m + prob.n)
        cert = run(A, prob.q / (norm(prob.q) or 1.), lo, hi,
                   -np.ones(prob.n), np.ones(prob.n))
        if cert.getModelStatus() == h.HighsModelStatus.kOptimal:
            x = np.asarray(cert.getSolution().col_value)
            if prob.q @ x < -1e-9 * (norm(prob.q) or 1.):
                return dict(status="dual_infeasible", x=x, s=-(prob.A @ x))
    return None


def polish_factor(K, primal):
    from scipy.sparse.linalg import splu
    scale = np.ones(K.shape[0])
    Ks = K.copy()
    for _ in range(3):
        largest = np.asarray(abs(Ks).max(axis=0).toarray()).ravel()
        d = 1 / np.sqrt(np.where(largest > 1e-20, largest, 1.))
        scale *= d
        Ks = (sparse.diags(d) @ Ks @ sparse.diags(d)).tocsc()
    reg = np.r_[np.full(primal, 1e-11), np.full(K.shape[0] - primal, -1e-11)]
    lu = splu(Ks + sparse.diags(reg), diag_pivot_thresh=0.1)
    return lambda rhs: scale * lu.solve(scale * rhs)


def polish_qp(p, x, s, z, eq, active=None):
    _, csr, lo, hi, _, _, _ = bound_data(p)
    both = np.isfinite(lo) & np.isfinite(hi)
    center = np.zeros(p.n)
    center[both] = .5 * lo[both] + .5 * hi[both]
    typical = np.maximum(np.abs(x), 1 / np.sqrt(np.maximum(np.abs(p.P.diagonal()), 1e-12)))
    width = np.zeros(p.n)
    width[both] = hi[both] - lo[both]
    boxed = both & (width > 0.)
    typical[boxed] = width[boxed]
    rowscale = np.maximum(np.abs(p.b - p.A @ center) + abs(p.A) @ typical, 1e-30)
    allscalar = np.flatnonzero(np.diff(csr.indptr) == 1)
    scol = csr.indices[csr.indptr[allscalar]]
    aval = csr.data[csr.indptr[allscalar]]
    rowscale[allscalar] = np.maximum(np.abs(aval) * typical[scol], 1e-30)
    near = np.abs(s) <= (1e-7 if active is None else 1e-5) * rowscale
    if active is None:
        active = eq | near
    else:
        active = active.copy()
        active[allscalar] = eq[allscalar] | near[allscalar]
    best = max(p.residuals(x, s, z))
    scalar = np.flatnonzero(active & (np.diff(csr.indptr) == 1))
    if len(scalar) > p.n // 10:
        col = csr.indices[csr.indptr[scalar]]
        val = csr.data[csr.indptr[scalar]]
        fixed = np.unique(col)
        free = np.setdiff1d(np.arange(p.n), fixed)
        xx = x.copy()
        xx[col] = p.b[scalar] / val
        other = np.flatnonzero(active & (np.diff(csr.indptr) != 1))
        zz = np.zeros(p.m)
        zz[other] = z[other]
        A = p.A[other][:, free].tocsc()
        relevant = np.flatnonzero(np.asarray(abs(A).sum(axis=1)).ravel() > 0.)
        other = other[relevant]
        A = A[relevant].tocsc()
        if len(free):
            Pf = p.P[free][:, free]
            K = sparse.bmat([[Pf, A.T], [A, None]], format="csc")
            try:
                solve_system = polish_factor(K, len(free))
                for _ in range(4):
                    rd = (p.P @ xx + p.q + p.at @ zz)[free]
                    rp = (p.A @ xx - p.b)[other]
                    delta = solve_system(-np.r_[rd, rp])
                    xx[free] += delta[:len(free)]
                    zz[other] += delta[len(free):]
            except RuntimeError:
                pass
        gradient = p.P @ xx + p.q + p.at @ zz
        selected = np.full(p.n, p.m, dtype=int)
        compatible = eq[scalar] | (gradient[col] * val <= 0.)
        np.minimum.at(selected, col[compatible], scalar[compatible])
        js = np.flatnonzero(selected < p.m)
        rr = selected[js]
        zz[rr] = -gradient[js] / csr.data[csr.indptr[rr]]
        ss = p.b - p.A @ xx
        err = max(p.residuals(xx, ss, zz))
        if DEBUG:
            print("bound polish", len(free), len(other), err, norm(ss[eq]),
                  np.min(ss[~eq], initial=0.), np.min(zz[~eq], initial=0.), file=sys.stderr)
        if err < min(best, 8e-9) and valid_result(p, dict(status="solved", x=xx, s=ss, z=zz)):
            return xx, ss, zz
    for _ in range(4):
        idx = np.flatnonzero(active)
        A = p.A[idx]
        K = sparse.bmat([[p.P, A.T], [A, None]], format="csc")
        rhs = np.r_[-p.q, p.b[idx]]
        try:
            solve_system = polish_factor(K, p.n)
            sol = np.r_[x, z[idx]]
            for _ in range(5):
                sol += solve_system(rhs - K @ sol)
        except RuntimeError:
            break
        xx = sol[:p.n]
        zz = np.zeros(p.m)
        zz[idx] = sol[p.n:]
        ss = p.b - p.A @ xx
        err = max(p.residuals(xx, ss, zz))
        if err < best and valid_result(p, dict(status="solved", x=xx, s=ss, z=zz)):
            return xx, ss, zz
        bad = (~eq) & (ss < -1e-8 * rowscale)
        dualscale = max(1., norm(zz * rowscale))
        neg = active & (~eq) & (zz * rowscale < -1e-8 * dualscale)
        active |= bad
        active[neg] = False
    return x, s, z


def valid_result(p, result, cone=None):
    if not result or result.get("status") == "unresolved":
        return False
    cone = cone or cone_checks(p)
    if any(not np.isfinite(result[key]).all() for key in ("x", "s", "z") if key in result):
        return False
    status = result["status"]
    if status == "solved":
        x, s, z = result["x"], result["s"], result["z"]
        err = p.residuals(x, s, z)
        return bool(np.isfinite(err).all() and max(err) <= 1e-8 and
                    cone.defect(s) <= 1e-8 and cone.defect(z, True) <= 1e-8)
    if status == "primal_infeasible":
        zn, bn = norm(result["z"]), norm(p.b)
        if not zn or not bn:
            return False
        z = result["z"] / zn
        margin = -(p.b / bn) @ z
        return bool(margin > 1e-8 and norm(p.A_unit.T @ z) <= 1e-8 * margin and
                    cone.defect(z, True) <= 1e-8 * margin)
    if status == "dual_infeasible":
        xn, qn = norm(result["x"]), norm(p.q)
        if not xn or not qn:
            return False
        x, s = result["x"] / xn, result["s"] / xn
        margin = -(p.q / qn) @ x
        return bool(margin > 1e-8 and norm(p.P_unit @ x) <= 1e-8 * margin and
                    norm(p.A_unit @ x + s / p.ascale) <= 1e-8 * margin and
                    cone.defect(s / p.ascale) <= 1e-8 * margin)
    return False


def solve_core(prob):
    polyhedral = prob.polyhedral
    if polyhedral:
        result = box_solve(prob)
        if valid_result(prob, result):
            return result
    if norm(prob.q) == 0.:
        cone = cone_checks(prob)
        if cone.defect(prob.b) <= 1e-10:
            return dict(status="solved", x=np.zeros(prob.n), s=prob.b.copy(), z=np.zeros(prob.m))
    else:
        free = (np.diff(prob.A.indptr) == 0) & (np.diff(prob.P.indptr) == 0)
        free &= np.abs(prob.q) > 1e-8 * norm(prob.q)
        if np.any(free):
            j = np.flatnonzero(free)[0]
            x = np.zeros(prob.n)
            x[j] = -np.sign(prob.q[j])
            return dict(status="dual_infeasible", x=x, s=np.zeros(prob.m))
    from presolve import obvious_certificate
    result = obvious_certificate(prob, cone_checks(prob))
    if valid_result(prob, result):
        return result
    result = None
    qp_mode = os.environ.get("CONIC_QP", "auto")
    interior_qp = prob.P.nnz and (qp_mode == "1" or (
        qp_mode == "auto" and (prob.n >= 20 or prob.m >= 300)))
    if polyhedral and not interior_qp:
        result = linear_solve(prob)
        if valid_result(prob, result):
            return result
    from conic import solve
    result = solve(prob)
    if valid_result(prob, result):
        return result
    families = {cone["type"] for cone in prob.cones}
    if {"psd", "exponential"} <= families and prob.n + prob.m < 1000:
        prob.exp_pd = True
        prob.stable_exp_ds = True
        result = solve(prob)
        if valid_result(prob, result):
            return result
    if polyhedral and interior_qp:
        result = linear_solve(prob)
        if valid_result(prob, result):
            return result
    return None


def optimize(prob):
    from presolve import fixed_variables, fixed_bounds
    if prob.polyhedral and prob.P.nnz <= prob.n:
        result = box_solve(prob)
        if valid_result(prob, result):
            return result
    reduced, recoveries = prob, []
    for _ in range(3):
        old_n, changes = reduced.n, 0
        for transform in (fixed_variables, fixed_bounds):
            next_problem, recover = transform(reduced)
            if recover is not None:
                recoveries.append(recover)
                reduced = next_problem
                changes += 1
        if not changes or (old_n > 1000 and reduced.n > .95 * old_n):
            break
    if recoveries:
        def recover_all(result):
            for recover in reversed(recoveries):
                result = recover(result)
            return result
        try:
            original_cones = cone_checks(prob)
            reduced.verifier = lambda r: valid_result(prob, recover_all(r), original_cones)
            result = recover_all(solve_core(reduced))
            if valid_result(prob, result):
                return result
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
    return solve_core(prob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = None
    try:
        prob = Problem.load(args.input)
        result = optimize(prob)
    except Exception:
        if DEBUG:
            import traceback
            traceback.print_exc()
    if result is None:
        result = dict(status="unresolved")
    arrays = {k: result[k] for k in ("x", "s", "z") if k in result}
    arrays["metadata_json"] = np.array(json.dumps(
        dict(schema_version=1, status=result["status"]), allow_nan=False))
    with open(args.output, "wb") as f:
        np.savez(f, **arrays)
    if DEBUG:
        print("time", time.monotonic() - START, file=sys.stderr)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
