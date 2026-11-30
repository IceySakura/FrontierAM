import os
import time
import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from cones import Cones
from problem import Problem, norm
from verify import check, smat


def equilibrate(problem, iterations=5):
    P, A = problem.P.copy(), problem.A.copy()
    q, b = problem.q.copy(), problem.b.copy()
    D, E = np.ones(problem.n), np.ones(problem.m)
    for _ in range(iterations):
        ac = np.asarray(abs(A).max(axis=0).toarray()).ravel()
        if P.nnz:
            ac = np.maximum(ac, np.asarray(abs(P).max(axis=0).toarray()).ravel())
        dc = 1.0 / np.sqrt(np.maximum(ac, 1e-8))
        dc = np.clip(dc, 1e-3, 1e3)
        A = A @ sparse.diags(dc, format="csc")
        P = sparse.diags(dc, format="csc") @ P @ sparse.diags(dc, format="csc")
        D *= dc
        q *= dc
        ar = np.asarray(abs(A).max(axis=1).toarray()).ravel()
        start = 0
        for block in problem.cones:
            d, kind = block["dim"], block["type"]
            w = d * (d + 1) // 2 if kind == "psd" else d
            if kind not in ("zero", "nonnegative"):
                ar[start:start + w] = np.max(ar[start:start + w], initial=0.0)
            start += w
        er = np.clip(1.0 / np.sqrt(np.maximum(ar, 1e-8)), 1e-3, 1e3)
        A = sparse.diags(er, format="csc") @ A
        E *= er
        b *= er
    cost = 1.0 / max(norm(q), norm(P.data), 1e-8)
    cost = np.clip(cost, 1e-8, 1e8)
    P *= cost
    q *= cost
    P, A = P.tocsc(), A.tocsc()
    P.sort_indices()
    A.sort_indices()
    return Problem(P, q, A, b, problem.cones), D, E, cost


def polish_candidate(p, result):
    x, s, z = result["x"], result["s"], result["z"]
    Ax, Px, Atz = p.A @ x, p.P @ x, p.A.T @ z
    rp = norm(Ax + s - p.b) / (1 + max(norm(Ax), norm(s), norm(p.b)))
    rd = norm(Px + p.q + Atz) / (1 + max(norm(Px), norm(p.q), norm(Atz)))
    p0, d0 = .5 * (x @ Px) + p.q @ x, -.5 * (x @ Px) - p.b @ z
    if max(rp, rd) > 3e-5 or abs(p0 - d0) > 3e-5 * max(1, abs(p0), abs(d0)):
        return None
    bz = p.b @ z
    target = -x @ Px - p.q @ x
    if bz and target / bz > 0:
        scaled = {"status": "solved", "x": x, "s": s, "z": z * (target / bz)}
        if check(p, scaled):
            return scaled
        scaled["s"] = p.b - Ax
        if check(p, scaled):
            return scaled
    if any(c["type"] == "soc" for c in p.cones):
        from polish import nonlinear
        try:
            polished = nonlinear(p, result)
            if polished is not None:
                return polished
        except (ValueError, np.linalg.LinAlgError):
            pass
    if max(rp, rd) > 3e-6 or abs(p0 - d0) > 3e-6 * max(1, abs(p0), abs(d0)):
        return None
    correction = spla.lsmr(p.A.T, -Px - p.q - Atz, atol=1e-13, btol=1e-13,
                           maxiter=min(1000, max(100, 2 * p.n)))[0]
    trial = {"status": "solved", "x": x, "s": s, "z": z + correction}
    if check(p, trial):
        return trial
    trial["s"] = p.b - Ax
    if check(p, trial):
        return trial
    return None


class SparseSystem:
    def __init__(self, problem, cones):
        self.problem, self.cones = problem, cones

    def factor(self):
        p, c = self.problem, self.cones
        H = c.sparse_hessian(include_psd=True)
        if c.large_soc:
            ri, ci, vv = [], [], []
            for j, item in enumerate(c.large_soc):
                rows = np.arange(item["start"], item["start"] + item["width"])
                ri.append(rows)
                ci.append(np.full(len(rows), j))
                vv.append(np.sqrt(2.0) * item["beta"] * item["w"])
            U = sparse.coo_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))),
                                  shape=(p.m, len(c.large_soc))).tocsc()
            Z = sparse.csc_matrix((p.n, len(c.large_soc)))
            self.K = sparse.bmat([[p.P, p.A.T, Z], [p.A, -H, U],
                                  [Z.T, U.T, sparse.eye(len(c.large_soc), format="csc")]], format="csc")
        else:
            self.K = sparse.bmat([[p.P, p.A.T], [p.A, -H]], format="csc")
        reg = np.r_[np.full(p.n, 1e-9), np.full(p.m, -1e-9), np.full(len(c.large_soc), 1e-9)]
        self.lu = spla.splu(self.K + sparse.diags(reg, format="csc"),
                           permc_spec="COLAMD", diag_pivot_thresh=0.01)

    def solve(self, r1, r2):
        rhs = np.r_[r1, r2, np.zeros(len(self.cones.large_soc))]
        sol = self.lu.solve(rhs)
        for _ in range(6):
            residual = rhs - self.K @ sol
            if norm(residual) < 1e-13 * (1 + norm(rhs)):
                break
            sol += self.lu.solve(residual)
        return sol[:self.problem.n], sol[self.problem.n:self.problem.n + self.problem.m]


class DenseSchurSystem:
    def __init__(self, problem, cones):
        self.problem, self.cones = problem, cones
        self.A0 = problem.A[cones.zero, :].toarray()
        self.eq = self.A0.shape[0]
        for item in cones.other:
            if item["type"] != "psd":
                continue
            aa = problem.A[item["slice"], :].tocsc()
            cols = np.flatnonzero(np.diff(aa.indptr))
            data = aa[:, cols].toarray()
            matrices = (np.stack([smat(data[:, j], item["d"]) for j in range(len(cols))])
                        if len(cols) else np.empty((0, item["d"], item["d"])))
            item["Acols"], item["Amat"] = cols, matrices

    def factor(self):
        p, c = self.problem, self.cones
        Hi = c.sparse_hessian(inverse=True)
        C = (p.P + p.A.T @ Hi @ p.A).toarray()
        for item in c.large_soc:
            w = item["w"].copy()
            w[1:] *= -1
            g = p.A[item["slice"], :].T @ w
            C += (2 / item["beta"] ** 2) * np.outer(g, g)
        for item in c.other:
            if item["type"] != "psd":
                continue
            Ri, mat, cols = item["Ri"], item["Amat"], item["Acols"]
            if not len(cols):
                continue
            B = Ri @ mat @ Ri.T
            B = B.reshape(len(cols), -1)
            C[np.ix_(cols, cols)] += B @ B.T
        C = .5 * (C + C.T)
        if self.eq:
            M = np.block([[C, self.A0.T], [self.A0, np.zeros((self.eq, self.eq))]])
        else:
            M = C
        self.M = M
        reg = min(1e-5, 1e-12 * max(1.0, norm(np.diag(C))))
        regdiag = np.r_[np.full(p.n, reg), np.full(self.eq, -reg)]
        self.lu = linalg.lu_factor(M + np.diag(regdiag), check_finite=False)

    def solve(self, r1, r2):
        p, c = self.problem, self.cones
        h2 = c.apply(r2, inverse=True)
        rhs = np.r_[r1 + p.A.T @ h2, r2[c.zero]]
        sol = linalg.lu_solve(self.lu, rhs, check_finite=False)
        for _ in range(6):
            residual = rhs - self.M @ sol
            if norm(residual) < 1e-13 * (1 + norm(rhs)):
                break
            sol += linalg.lu_solve(self.lu, residual, check_finite=False)
        dx = sol[:p.n]
        dz = c.apply(p.A @ dx - r2, inverse=True)
        dz[c.zero] = sol[p.n:]
        return dx, dz


def solve(original, max_iter=100, exp_correction=0, scale=True):
    verbose = bool(os.environ.get("SOLVER_VERBOSE"))
    t0 = time.monotonic()
    if scale:
        p, D, E, cost = equilibrate(original)
    else:
        p, D, E, cost = original, np.ones(original.n), np.ones(original.m), 1.0
    c = Cones(p.cones, p.m)
    system = DenseSchurSystem(p, c) if c.has_psd else SparseSystem(p, c)
    x = np.zeros(p.n)
    s, z = c.initial()
    tau = kappa = 1.0
    best = {"status": "unresolved"}
    last_candidate = None
    for iteration in range(max_iter):
        Px, Ax, Atz = p.P @ x, p.A @ x, p.A.T @ z
        rp = Ax + s - p.b * tau
        rd = Px + Atz + p.q * tau
        xPx = x @ Px
        rg = p.q @ x + p.b @ z + xPx / tau + kappa
        mu = (s @ z + tau * kappa) / c.nu
        if not np.isfinite(mu) or mu <= 0 or tau <= 0 or kappa <= 0:
            break
        if tau > 1e-16:
            result = {"status": "solved", "x": D * x / tau,
                      "s": s / (E * tau), "z": E * z / (cost * tau)}
            last_candidate = result
            if check(original, result):
                return result
            if iteration > 5:
                polished = polish_candidate(original, result)
                if polished is not None:
                    return polished
        if iteration >= 3:
            result = {"status": "primal_infeasible", "z": E * z / cost}
            if norm(original.b) and check(original, result):
                return result
            result = {"status": "dual_infeasible", "x": D * x, "s": s / E}
            if norm(original.q) and norm(x) and check(original, result):
                result["s"] = -original.A @ result["x"]
                if check(original, result):
                    return result
        if verbose:
            print(f"it={iteration} mu={mu:.3g} tau={tau:.3g} k={kappa:.3g} "
                  f"rp={norm(rp):.3g} rd={norm(rd):.3g} rg={rg:.3g} "
                  f"t={time.monotonic()-t0:.3f}", file=__import__("sys").stderr)
        try:
            c.update(s, z, mu)
            if (c.has_psd and isinstance(system, DenseSchurSystem) and p.m < 3000
                    and mu / (tau * tau) < 1e-5):
                system = SparseSystem(p, c)
            system.factor()
            ux, uz = system.solve(-p.q, p.b)
            qbar = p.q + 2 * Px / tau
            denom = qbar @ ux + p.b @ uz - kappa / tau - xPx / (tau * tau)

            def direction(rcom, rt, rho=1.0, gap_correction=0.0):
                vx, vz = system.solve(-rho * rd, -rho * rp - rcom)
                dt = (-rho * rg - rt / tau - gap_correction - qbar @ vx - p.b @ vz) / denom
                dx, dz = vx + ux * dt, vz + uz * dt
                ds = -rho * rp - p.A @ dx + p.b * dt
                dk = (rt - kappa * dt) / tau
                return dx, ds, dz, dt, dk

            aff = direction(-s, -tau * kappa)
            dx, ds, dz, dt, dk = aff
            a = c.step(s, z, ds, dz, tau, kappa, dt, dk)
            mua = ((s + a * ds) @ (z + a * dz)
                   + (tau + a * dt) * (kappa + a * dk)) / c.nu
            sigma = np.clip((max(0.0, mua) / mu) ** 3, .001 if not c.has_exp else .05, .95)
            rcom = c.corrector(s, z, sigma * mu, ds, dz, mu, exp_correction)
            rt = sigma * mu - tau * kappa - dt * dk
            gap_correction = 0.0
            if p.P.nnz:
                diff = dx - x * (dt / tau)
                gap_correction = (diff @ (p.P @ diff)) / tau
            dx, ds, dz, dt, dk = direction(rcom, rt, 1.0 - sigma, gap_correction)
            alpha = .99 * c.step(s, z, ds, dz, tau, kappa, dt, dk)
            if verbose:
                print(f"  a={alpha:.4g} sig={sigma:.3g}", file=__import__("sys").stderr)
            if alpha < 1e-10:
                break
            x += alpha * dx
            s += alpha * ds
            z += alpha * dz
            tau += alpha * dt
            kappa += alpha * dk
            total = max(norm(x), norm(s), norm(z), tau, kappa)
            if total > 1e8:
                x /= total
                s /= total
                z /= total
                tau /= total
                kappa /= total
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError, ZeroDivisionError) as error:
            if verbose:
                print(type(error).__name__, str(error), file=__import__("sys").stderr)
            break
    if c.has_exp and last_candidate is not None:
        from polish import nonlinear
        try:
            result = nonlinear(original, last_candidate, max_iter=5)
            if result is not None:
                return result
        except (ValueError, np.linalg.LinAlgError):
            pass
    return best
