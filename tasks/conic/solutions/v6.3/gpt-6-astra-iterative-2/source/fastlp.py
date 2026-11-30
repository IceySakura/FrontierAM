"""LP path using NumPy, native CSC kernels, and HiGHS; no SciPy Python imports."""
import os
import numpy as np
from kernels import library
from highs_api import module, run, retry_simplex


def norm(v):
    return float(np.max(np.abs(v), initial=0.))


class LinearProblem:
    def __init__(self, data, meta):
        self.q = np.asarray(data["q"], dtype=np.float64)
        self.b = np.asarray(data["b"], dtype=np.float64)
        self.ptr = np.asarray(data["A_indptr"], dtype=np.int32)
        self.ind = np.asarray(data["A_indices"], dtype=np.int32)
        self.val = np.asarray(data["A_data"], dtype=np.float64)
        self.n, self.m = len(self.q), len(self.b)
        self.cones = meta["cones"]
        self.eq = np.zeros(self.m, dtype=bool)
        offset = 0
        for cone in self.cones:
            if cone["type"] == "zero":
                self.eq[offset:offset + cone["dim"]] = True
            offset += cone["dim"]
        self.ascale = norm(self.val) or 1.
        self.qnorm, self.bnorm = norm(self.q), norm(self.b)
        self.lib = library()

    def canonical(self):
        if len(self.ind) < 2:
            return True
        bad = self.ind[1:] <= self.ind[:-1]
        boundaries = self.ptr[1:-1] - 1
        boundaries = boundaries[(boundaries >= 0) & (boundaries < len(bad))]
        bad[boundaries] = False
        return not np.any(bad)

    def multiply(self, x, transpose=False, scaled=False):
        y = np.empty(self.n if transpose else self.m)
        value = self.val
        if scaled:
            if not hasattr(self, "_scaled_value"):
                self._scaled_value = self.val / self.ascale
            value = self._scaled_value
        self.lib.csc_multiply(self.n, self.m, self.ptr, self.ind, value, x, y, int(transpose))
        return y

    def cone_error(self, v, dual=False):
        offset, error = 0, 0.
        for cone in self.cones:
            block = v[offset:offset + cone["dim"]]
            offset += cone["dim"]
            scale = max(1., norm(block))
            if cone["type"] == "zero":
                if not dual:
                    error = max(error, norm(block) / scale)
            else:
                error = max(error, -float(np.min(block)) / scale)
        return error

    def verify(self, result):
        if not result or any(not np.isfinite(result[k]).all() for k in ("x", "s", "z") if k in result):
            return False
        status = result["status"]
        if status == "solved":
            x, s, z = result["x"], result["s"], result["z"]
            ax = result.get("_Ax")
            if ax is None:
                ax = self.multiply(x)
            az = self.multiply(z, True)
            primal, dual = self.q @ x, -(self.b @ z)
            errors = [
                norm(ax + s - self.b) / (1 + max(norm(ax), norm(s), self.bnorm)),
                norm(az + self.q) / (1 + max(norm(az), self.qnorm)),
                abs(primal - dual) / max(1., abs(primal), abs(dual)),
                self.cone_error(s), self.cone_error(z, True),
            ]
            return bool(np.isfinite(errors).all() and max(errors) <= 1e-8)
        if status == "primal_infeasible":
            scale = norm(result["z"])
            if not scale or not self.bnorm:
                return False
            z = result["z"] / scale
            margin = -(self.b / self.bnorm) @ z
            return bool(margin > 1e-8 and norm(self.multiply(z, True, True)) <= 1e-8 * margin
                        and self.cone_error(z, True) <= 1e-8 * margin)
        if status == "dual_infeasible":
            scale = norm(result["x"])
            if not scale or not self.qnorm:
                return False
            x, s = result["x"] / scale, result["s"] / scale
            margin = -(self.q / self.qnorm) @ x
            return bool(margin > 1e-8 and norm(self.multiply(x, scaled=True) + s / self.ascale) <= 1e-8 * margin
                        and self.cone_error(s / self.ascale) <= 1e-8 * margin)
        return False

    def solve(self):
        if not self.canonical():
            return None
        if self.qnorm == 0. and self.cone_error(self.b) <= 1e-10:
            return dict(status="solved", x=np.zeros(self.n), s=self.b.copy(), z=np.zeros(self.m))
        free = np.flatnonzero((np.diff(self.ptr) == 0) & (np.abs(self.q) > 1e-8 * self.qnorm))
        if len(free):
            x = np.zeros(self.n)
            x[free[0]] = -np.sign(self.q[free[0]])
            return dict(status="dual_infeasible", x=x, s=np.zeros(self.m))
        count = np.empty(self.m, dtype=np.int32)
        column = np.empty(self.m, dtype=np.int32)
        value = np.empty(self.m)
        self.lib.csc_rows(self.n, self.m, self.ptr, self.ind, self.val, count, column, value)
        constant = (count == 0) & np.where(self.eq, self.b != 0., self.b < 0.)
        if np.any(constant):
            z = np.zeros(self.m)
            z[constant] = -np.sign(self.b[constant])
            candidate = dict(status="primal_infeasible", z=z)
            if self.verify(candidate):
                return candidate
        linked = self.eq & (count > 0) & (count <= 2)
        if (os.environ.get("CONIC_FAST_PRESOLVE", "0") == "1" and self.n > 1000
                and np.count_nonzero(linked) > .2 * self.n):
            return None
        rows = np.flatnonzero(count == 1)
        cols, coefficients = column[rows], value[rows]
        bound = self.b[rows] / coefficients
        lower = np.full(self.n, -np.inf)
        upper = np.full(self.n, np.inf)
        islower = (coefficients < 0.) | self.eq[rows]
        isupper = (coefficients > 0.) | self.eq[rows]
        np.maximum.at(lower, cols[islower], bound[islower])
        np.minimum.at(upper, cols[isupper], bound[isupper])
        lr, ur = np.full(self.n, self.m, dtype=np.int32), np.full(self.n, self.m, dtype=np.int32)
        mask = islower & (bound == lower[cols])
        np.minimum.at(lr, cols[mask], rows[mask])
        mask = isupper & (bound == upper[cols])
        np.minimum.at(ur, cols[mask], rows[mask])
        conflict = np.flatnonzero(lower > upper)
        if len(conflict):
            j = conflict[0]
            z = np.zeros(self.m)
            z[lr[j]] -= 1. / value[lr[j]]
            z[ur[j]] += 1. / value[ur[j]]
            candidate = dict(status="primal_infeasible", z=z)
            return candidate if self.verify(candidate) else None
        keep = np.flatnonzero(count != 1)
        if len(keep) == self.m:
            ptr, ind, val = self.ptr, self.ind, self.val
        else:
            mapping = np.full(self.m, -1, dtype=np.int32)
            mapping[keep] = np.arange(len(keep), dtype=np.int32)
            ptr = np.empty(self.n + 1, dtype=np.int32)
            nz = int(np.sum(count[keep], dtype=np.int64))
            ind, val = np.empty(nz, dtype=np.int32), np.empty(nz)
            self.lib.csc_filter(self.n, self.ptr, self.ind, self.val, mapping, ptr, ind, val)
        solver = run(self.n, len(keep), ptr, ind, val, self.q,
                     np.where(self.eq[keep], self.b[keep], -np.inf), self.b[keep], lower, upper)
        h = module()
        status = solver.getModelStatus()
        def point(current):
            solution = current.getSolution()
            if not (solution.value_valid and solution.dual_valid):
                return None
            x = np.asarray(solution.col_value, dtype=np.float64)
            z = np.zeros(self.m)
            z[keep] = -np.asarray(solution.row_dual)
            reduced = np.asarray(solution.col_dual)
            selected = np.where(reduced >= 0., lr, ur)
            valid = selected < self.m
            z[selected[valid]] = -reduced[valid] / value[selected[valid]]
            ax = self.multiply(x)
            candidate = dict(status="solved", x=x, s=self.b - ax, z=z, _Ax=ax)
            if self.verify(candidate):
                return candidate
            return None
        candidate = point(solver)
        if candidate is not None:
            return candidate
        certificate_statuses = (h.HighsModelStatus.kInfeasible, h.HighsModelStatus.kUnbounded,
                                h.HighsModelStatus.kUnboundedOrInfeasible)
        if status not in certificate_statuses:
            retry_simplex(solver)
            candidate = point(solver)
            if candidate is not None:
                return candidate
            status = solver.getModelStatus()
        if status in (h.HighsModelStatus.kInfeasible, h.HighsModelStatus.kUnboundedOrInfeasible):
            bp = np.empty(self.m + 1, dtype=np.int32)
            bi, bv = np.empty(len(self.val), dtype=np.int32), np.empty(len(self.val))
            code = self.lib.csc_transpose(self.n, self.m, self.ptr, self.ind, self.val, bp, bi, bv)
            if code == 0 and self.bnorm:
                bv /= self.ascale
                certificate = run(self.m, self.n, bp, bi, bv, self.b / self.bnorm,
                                  np.zeros(self.n), np.zeros(self.n), np.where(self.eq, -1., 0.),
                                  np.ones(self.m))
                for attempt in range(2):
                    if certificate.getModelStatus() == h.HighsModelStatus.kOptimal:
                        candidate = dict(status="primal_infeasible", z=np.asarray(certificate.getSolution().col_value))
                        if self.verify(candidate):
                            return candidate
                    if attempt == 0:
                        retry_simplex(certificate)
        if status in (h.HighsModelStatus.kUnbounded, h.HighsModelStatus.kUnboundedOrInfeasible) and self.qnorm:
            certificate = run(self.n, self.m, self.ptr, self.ind, self.val / self.ascale,
                              self.q / self.qnorm, np.where(self.eq, 0., -np.inf), np.zeros(self.m),
                              -np.ones(self.n), np.ones(self.n))
            for attempt in range(2):
                if certificate.getModelStatus() == h.HighsModelStatus.kOptimal:
                    x = np.asarray(certificate.getSolution().col_value)
                    candidate = dict(status="dual_infeasible", x=x, s=-self.multiply(x))
                    if self.verify(candidate):
                        return candidate
                if attempt == 0:
                    retry_simplex(certificate)
        return None
