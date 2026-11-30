"""Homogeneous predictor-corrector conic solver."""
import os
import sys
import time

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from cones import Cones
from solver import Problem, norm

DEBUG = bool(os.environ.get("CONIC_DEBUG"))


def equilibrate(p, cone):
    A, P, b, q = p.A.copy(), p.P.copy(), p.b.copy(), p.q.copy()
    D, E = np.ones(p.n), np.ones(p.m)
    for _ in range(6):
        ac = np.asarray(abs(A).max(axis=0).toarray()).ravel() if p.m else np.zeros(p.n)
        pc = np.asarray(abs(P).max(axis=0).toarray()).ravel() if p.n else np.zeros(p.n)
        col = np.maximum(ac, pc)
        col = 1 / np.sqrt(np.where(col > 1e-12, col, 1.))
        col = np.clip(col, 1e-3, 1e3)
        row = np.asarray(abs(A).max(axis=1).toarray()).ravel() if p.n else np.zeros(p.m)
        row = cone.row_scale(row)
        row = 1 / np.sqrt(np.where(row > 1e-12, row, 1.))
        row = np.clip(row, 1e-3, 1e3)
        D *= col
        E *= row
        A = (sparse.diags(row) @ A @ sparse.diags(col)).tocsc()
        P = (sparse.diags(col) @ P @ sparse.diags(col)).tocsc()
        b *= row
        q *= col
    cost = 1 / max(norm(q), norm(P.data), 1e-6)
    if not norm(q) and not P.nnz:
        cost = 1.
    return Problem(P * cost, q * cost, A, b, p.cones), D, E, cost


class KKT:
    def __init__(self, p, cone):
        self.p, self.cone = p, cone
        default_order = "MMD_AT_PLUS_A" if p.polyhedral and p.P.nnz else "COLAMD"
        self.order = os.environ.get("CONIC_ORDER", default_order)
        self.lu_options = {"Equil": False, "SymmetricMode": self.order == "MMD_AT_PLUS_A"}
        self.native = None
        self.using_native = False
        self.native_stable = True
        self.dense = None
        self.want_dense = False
        self.using_dense = False
        self.Pblock = p.P.copy()
        self.Pdiag = p.P.diagonal()
        self.Pblock.setdiag(self.Pdiag)
        self.sparse_psd = False
        large = p.n * p.m > 15000000 or os.environ.get("CONIC_SPARSE_PSD")
        self.psd_entries = []
        if cone.psd and large and p.n + len(cone.zero) < 3500:
            self.sparse_psd = True
            for d, ix in cone.psd:
                ac = p.A[ix].tocoo()
                if ac.nnz > 6000:
                    self.sparse_psd = False
                    break
                j, i = np.tril_indices(d)
                ii, jj = i[ac.row], j[ac.row]
                weights = ac.data / np.where(ii == jj, np.sqrt(2.), 1.)
                T = sparse.csr_matrix((weights, (np.arange(ac.nnz), ac.col)), shape=(ac.nnz, p.n))
                self.psd_entries.append((ii, jj, T))
        self.reduced = bool(cone.psd) and p.n + len(cone.zero) < 3500 and (p.n * p.m < 30000000 or self.sparse_psd)
        if len(cone.exp) and p.n + p.m < 4000 and sum(len(ix)**2 for _, ix in cone.psd) < 250000:
            self.reduced = False
        if self.reduced:
            self.Pd = p.P.toarray()
            self.Ae = p.A[cone.zero].toarray()
            if self.sparse_psd:
                psd_rows = np.concatenate([ix for _, ix in cone.psd])
                self.other = np.setdiff1d(cone.nz, psd_rows)
                self.Aother = p.A[self.other]
            else:
                self.Ad = p.A.toarray()
        self.elim = np.empty(0, dtype=int)
        self.ret = np.arange(p.m)
        self.Ar, self.Atr = p.A, p.at
        if not self.reduced and not cone.psd and os.environ.get("CONIC_ELIM_BOUNDS", "1") == "1":
            csr = p.A_csr
            eligible = cone.pos[np.diff(csr.indptr)[cone.pos] == 1]
            if len(eligible) > 20 and len(eligible) > p.m * .1:
                self.elim = eligible
                self.ec = csr.indices[csr.indptr[eligible]]
                self.ea = csr.data[csr.indptr[eligible]]
                self.ep = np.searchsorted(cone.pos, eligible)
                kept = np.ones(p.m, dtype=bool)
                kept[eligible] = False
                self.ret = np.flatnonzero(kept)
                self.rowmap = np.full(p.m, -1, dtype=int)
                self.rowmap[self.ret] = np.arange(len(self.ret))
                self.Ar = p.A[self.ret].tocsc()
                self.Atr = self.Ar.T.tocsc()

    def factor(self):
        p, cone = self.p, self.cone
        if self.reduced:
            if self.sparse_psd:
                K = self.Pd.copy()
                for cache, entry in zip(cone.psd_cache, self.psd_entries):
                    V = cache[5]
                    i, j, T = entry
                    G = V[i[:, None], i] * V[j[:, None], j]
                    G += V[i[:, None], j] * V[j[:, None], i]
                    K += (T.T @ G) @ T
                if len(cone.pos):
                    Ap = p.A[cone.pos]
                    K += (Ap.T @ Ap.multiply((1 / cone.diag)[:, None])).toarray()
                for cache in cone.soc_cache:
                    d, ix, w, beta, lam = cache
                    B = p.A[ix.ravel()].toarray().reshape(len(ix), d, p.n)
                    ww = w.copy()
                    ww[:, 1:] *= -1
                    HB = 2 * ww[:, :, None] * np.sum(ww[:, :, None] * B, axis=1)[:, None, :] + B
                    HB[:, 0] -= 2 * B[:, 0]
                    HB /= beta[:, None, None]
                    K += B.reshape(-1, p.n).T @ HB.reshape(-1, p.n)
                if len(cone.exp):
                    B = p.A[cone.exp.ravel()].toarray().reshape(len(cone.exp), 3, p.n)
                    HB = cone.exp_solve(B)
                    K += B.reshape(-1, p.n).T @ HB.reshape(-1, p.n)
            else:
                BA = cone.sqrt_inverse(self.Ad)
                K = self.Pd + BA.T @ BA
            ne = len(cone.zero)
            if ne:
                K = np.block([[K, self.Ae.T], [self.Ae, np.zeros((ne, ne))]])
            diag = np.maximum(np.sqrt(np.abs(np.diag(K))), 1e-10)
            if ne:
                diag[p.n:] = np.sqrt(np.max(np.abs(K[p.n:, :p.n] / diag[:p.n]), axis=1))
                diag[p.n:] = np.maximum(diag[p.n:], 1e-10)
            self.scale = 1 / diag
            self.K = K * self.scale[:, None] * self.scale[None, :]
            Kreg = self.K.copy()
            Kreg[np.arange(p.n), np.arange(p.n)] += 1e-15
            if ne:
                Kreg[p.n + np.arange(ne), p.n + np.arange(ne)] -= 1e-15
            self.lu = linalg.lu_factor(Kreg, check_finite=False)
            if not self.sparse_psd:
                self.BA = BA
            return
        H, lifts = cone.sparse_H()
        Pb = self.Pblock
        if len(self.elim):
            self.eh = cone.diag[self.ep]
            self.theta = np.bincount(self.ec, weights=self.ea**2 / self.eh, minlength=p.n)
            Pb = self.Pblock.copy()
            Pb.setdiag(self.Pdiag + self.theta)
            H = H[self.ret][:, self.ret]
        K = sparse.bmat([[Pb, self.Atr], [self.Ar, -H]], format="csc")
        extra = 0
        if lifts:
            rr, cc, vv, signs = [], [], [], []
            for ix, v, sign in lifts:
                rr.append(p.n + (self.rowmap[ix.ravel()] if len(self.elim) else ix.ravel()))
                cc.append(np.repeat(np.arange(extra, extra + len(ix)), ix.shape[1]))
                vv.append(v.ravel())
                signs.append(np.full(len(ix), sign))
                extra += len(ix)
            U = sparse.csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                                  shape=(p.n + len(self.ret), extra))
            K = sparse.bmat([[K, U], [U.T, sparse.diags(np.concatenate(signs))]], format="csc")
        self.extra = extra
        self.K = K
        diag = np.r_[np.full(p.n, 1e-10), np.full(len(self.ret), -1e-12), np.zeros(self.extra)]
        self.using_native = False
        self.using_dense = False
        dense_mode = os.environ.get("CONIC_DENSE", "auto")
        dense_eligible = dense_mode != "0" and K.shape[0] <= 3000
        if dense_eligible and (self.want_dense or dense_mode == "1" or K.nnz > .2 * K.shape[0]**2):
            try:
                from dense import DenseLDL
                if self.dense is None:
                    self.dense = DenseLDL()
                self.dense.factor(K, p.n)
                self.using_dense = True
                return
            except np.linalg.LinAlgError:
                self.want_dense = False
        native_mode = os.environ.get("CONIC_NATIVE", "auto")
        use_native = native_mode == "1" or (native_mode == "auto" and K.shape[0] > 1000 and K.nnz < 50 * K.shape[0] and not cone.psd)
        if use_native and self.native_stable:
            try:
                from native import LDL
                Kr = K.copy()
                Kr.setdiag(K.diagonal() + diag)
                self.Kregularized = Kr
                if self.native is None:
                    self.native = LDL(Kr)
                else:
                    self.native.factor(Kr)
                if dense_eligible and self.native.fill > .2 * K.shape[0]**2:
                    self.want_dense = True
                self.using_native = True
                return
            except (RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError):
                self.native = None
        for reg in (1., 100., 10000.):
            try:
                self.lu = splu(K + sparse.diags(diag * reg), permc_spec=self.order,
                              diag_pivot_thresh=0.1, options=self.lu_options)
                if dense_eligible and self.lu.nnz > .2 * K.shape[0]**2:
                    self.want_dense = True
                break
            except RuntimeError:
                if reg == 10000.:
                    raise

    def solve(self, rhs):
        p, cone = self.p, self.cone
        if self.reduced:
            r1, r2 = rhs[:p.n], rhs[p.n:]
            if self.sparse_psd:
                hi = cone.sqrt_inverse(cone.sqrt_inverse(r2), transpose=True)
                r = np.r_[r1 + p.at @ hi, r2[cone.zero]] * self.scale
            else:
                br = cone.sqrt_inverse(r2)
                r = np.r_[r1 + self.BA.T @ br, r2[cone.zero]] * self.scale
            sol = linalg.lu_solve(self.lu, r, check_finite=False)
            for _ in range(5):
                res = r - self.K @ sol
                if norm(res) < 1e-14 * (1 + norm(r)):
                    break
                sol += linalg.lu_solve(self.lu, res, check_finite=False)
            sol *= self.scale
            dx = sol[:p.n]
            if self.sparse_psd:
                dz = cone.sqrt_inverse(cone.sqrt_inverse(p.A @ dx - r2), transpose=True)
            else:
                dz = cone.sqrt_inverse(self.BA @ dx - br, transpose=True)
            dz[cone.zero] = sol[p.n:]
            for _ in range(3):
                residual = r1 - p.P @ dx - p.at @ dz
                er = r2[cone.zero] - self.Ae @ dx
                if max(norm(residual), norm(er)) < 2e-12 * (1 + norm(r1)):
                    break
                correction = linalg.lu_solve(self.lu, np.r_[residual, er] * self.scale,
                                              check_finite=False) * self.scale
                ddx = correction[:p.n]
                if self.sparse_psd:
                    ddz = cone.sqrt_inverse(cone.sqrt_inverse(p.A @ ddx), transpose=True)
                else:
                    ddz = cone.sqrt_inverse(self.BA @ ddx, transpose=True)
                ddz[cone.zero] = correction[p.n:]
                dx += ddx
                dz += ddz
            return np.r_[dx, dz]
        if len(self.elim):
            r1, r2 = rhs[:p.n], rhs[p.n:]
            shift = np.bincount(self.ec, weights=self.ea * r2[self.elim] / self.eh,
                                minlength=p.n)
            r = np.r_[r1 + shift, r2[self.ret], np.zeros(self.extra)]
        else:
            r = np.r_[rhs, np.zeros(self.extra)]
        factor = self.dense if self.using_dense else (self.native if self.using_native else self.lu)
        sol = factor.solve(r)
        for _ in range(3):
            res = r - self.K @ sol
            if norm(res) < 1e-11 * (1 + norm(r)):
                break
            ds = factor.solve(res)
            if not np.isfinite(ds).all():
                break
            sol += ds
        if self.using_native and norm(r - self.K @ sol) > 1e-11 * (1 + norm(r)):
            self.native_stable = False
            self.using_native = False
            self.lu = splu(self.Kregularized, permc_spec=self.order,
                           diag_pivot_thresh=0.1, options=self.lu_options)
            sol = self.lu.solve(r)
            for _ in range(3):
                res = r - self.K @ sol
                if norm(res) < 1e-11 * (1 + norm(r)):
                    break
                sol += self.lu.solve(res)
        if len(self.elim):
            dx = sol[:p.n]
            dz = np.zeros(p.m)
            dz[self.ret] = sol[p.n:p.n + len(self.ret)]
            dz[self.elim] = (self.ea * dx[self.ec] - r2[self.elim]) / self.eh
            residual = r1 - p.P @ dx - p.at @ dz
            use = self.theta[self.ec] > 1.
            gain = self.ea[use] / self.eh[use] / self.theta[self.ec[use]]
            dz[self.elim[use]] += gain * residual[self.ec[use]]
            return np.r_[dx, dz]
        return sol[:p.n + p.m]


def polish_dual(p, cone, x, s, z):
    """Project a nearly optimal multiplier onto its affine KKT equations."""
    target = -(p.P @ x + p.q + p.at @ z)
    if norm(target) == 0.:
        return None
    B = p.at
    if norm(p.b):
        B = sparse.vstack((B, sparse.csr_matrix(p.b / max(1., np.linalg.norm(p.b)))),
                          format="csc")
        target = np.r_[target, 0.]
    diag = np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel())
    scale = 1 / np.maximum(diag, 1e-12)
    B = (sparse.diags(scale) @ B).tocsc()
    rhs = target * scale
    G = (B @ B.T).tocsc()
    try:
        lu = splu(G + sparse.eye(G.shape[0], format="csc") * 1e-14)
        y = lu.solve(rhs)
        for _ in range(2):
            y += lu.solve(rhs - G @ y)
        zz = z + B.T @ y
        err = p.residuals(x, s, zz)
        if max(err) <= 9e-9 and cone.defect(s) <= 9e-9 and cone.defect(zz, True) <= 9e-9:
            return dict(status="solved", x=x, s=s, z=zz)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        pass
    return None


def solve(original):
    cone = Cones(original.cones)
    default_exp = bool(len(cone.exp) >= 32 and not cone.psd)
    configured_exp = os.environ.get("CONIC_EXP_BFGS")
    cone.exp_pd = (configured_exp == "1") if configured_exp is not None else getattr(original, "exp_pd", default_exp)
    cone.soc_lift = int(os.environ.get("CONIC_SOC_LIFT", "32"))
    cone.soc_spectral = os.environ.get("CONIC_SOC_SPECTRAL") == "1"
    verify = getattr(original, "verifier", lambda result: True)
    p, D, E, cost = equilibrate(original, cone)
    n, m = p.n, p.m
    kkt = KKT(p, cone)
    x = np.zeros(n)
    s, z = cone.initial()
    tau = kap = 1.
    start_mode = os.environ.get("CONIC_START", "auto")
    if start_mode == "auto":
        start_mode = "none"
        if p.P.nnz and p.polyhedral and len(cone.pos):
            from solver import bound_data
            _, _, lower, upper, _, _, _ = bound_data(p)
            if np.count_nonzero(np.isfinite(lower) & np.isfinite(upper)) >= .5 * n:
                start_mode = "midpoint"
    if p.P.nnz and p.polyhedral and len(cone.pos) and start_mode != "none":
        try:
            if start_mode == "midpoint":
                from solver import bound_data
                _, _, lower, upper, _, _, _ = bound_data(p)
                xx = np.clip(np.zeros(n), lower, upper)
                boxed = np.isfinite(lower) & np.isfinite(upper)
                xx[boxed] = .5 * lower[boxed] + .5 * upper[boxed]
                zz = z.copy()
            else:
                cone.update(s, z, 1.)
                kkt.factor()
                rhs = np.r_[-p.q if start_mode == "ls" else np.zeros(n), p.b]
                initial = kkt.solve(rhs)
                xx, zz = initial[:n], initial[n:]
                if start_mode == "split":
                    initial = kkt.solve(np.r_[-(p.P @ xx + p.q), np.zeros(m)])
                    zz = initial[n:]
            ss = p.b - p.A @ xx
            if ((start_mode == "midpoint" or norm(ss[cone.zero]) < 1e-5 * (1 + norm(p.b)))
                    and norm(xx) < 1e10 * (1 + norm(p.b))):
                ss[cone.zero] = 0.
                ss[cone.pos] += max(0., 1. - np.min(ss[cone.pos]))
                zz[cone.pos] += max(0., 1. - np.min(zz[cone.pos]))
                if np.isfinite(ss @ zz) and np.isfinite(xx).all() and np.isfinite(zz).all():
                    x, s, z = xx, ss, zz
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
    best = None
    besterr = np.inf
    polishing_attempts = 0
    start = time.monotonic()
    for it in range(100):
        ox, os_, oz = D * x / tau, s / E / tau, E * z / cost / tau
        err = original.residuals(ox, os_, oz)
        candidate = dict(status="solved", x=ox, s=os_, z=oz)
        if all(np.isfinite(err)) and max(err) < besterr:
            besterr = max(err)
            best = candidate
        if np.isfinite(err).all() and max(err) < 8e-9 and cone.defect(os_) < 5e-9 and cone.defect(oz, True) < 5e-9 and verify(candidate):
            return candidate
        if (original.P.nnz and not cone.soc and not cone.psd and not len(cone.exp)
                and original.n < 20000 and polishing_attempts < 2
                and it >= 10 + 10 * polishing_attempts and max(err) < 2e-5):
            from solver import polish_qp, valid_result
            eq = np.zeros(m, dtype=bool)
            eq[cone.zero] = True
            active = eq.copy()
            active[cone.pos] = s[cone.pos] < .01 * z[cone.pos]
            xx, ss, zz = polish_qp(original, ox, os_, oz, eq, active)
            polishing_attempts += 1
            result = dict(status="solved", x=xx, s=ss, z=zz)
            if valid_result(original, result, cone) and verify(result):
                return result
        if cone.psd and err[0] < 8e-9 and err[2] < 8e-9 and err[1] < 1e-5:
            polished = polish_dual(original, cone, ox, os_, oz)
            if polished is not None and verify(polished):
                return polished
        if kap / tau > 1. and it > 3:
            zz = E * z / cost
            zn = norm(zz)
            if zn and norm(original.b):
                zz /= zn
                margin = -(original.b / norm(original.b)) @ zz
                if margin > 1e-8 and norm(original.A_unit.T @ zz) < 4e-9 * margin and cone.defect(zz, True) < 4e-9 * margin:
                    result = dict(status="primal_infeasible", z=zz)
                    if verify(result):
                        return result
            xx, ss = D * x, s / E
            xn = norm(xx)
            if xn and norm(original.q):
                xx, ss = xx / xn, ss / xn
                margin = -(original.q / norm(original.q)) @ xx
                if margin > 1e-8 and norm(original.P_unit @ xx) < 4e-9 * margin and norm(original.A_unit @ xx + ss / original.ascale) < 4e-9 * margin and cone.defect(ss / original.ascale) < 4e-9 * margin:
                    result = dict(status="dual_infeasible", x=xx, s=ss)
                    if verify(result):
                        return result
        if len(cone.exp):
            current_mu = (s @ z + tau * kap) / (cone.nu + 1)
            if np.isfinite(current_mu) and current_mu > 0.:
                cone.balance_exponential(s, z, current_mu)
        px = p.P @ x
        rd = -(px + p.q * tau + p.at @ z)
        rp = -(p.A @ x + s - p.b * tau)
        rg = -(p.q @ x + p.b @ z + (x @ px) / tau + kap)
        mu = (s @ z + tau * kap) / (cone.nu + 1)
        if DEBUG:
            print(f"{it:2} err {err[0]:.2e} {err[1]:.2e} {err[2]:.2e} mu {mu:.2e} tau {tau:.2e} kap {kap:.2e}", file=sys.stderr)
        if mu <= 0. or not np.isfinite(mu) or tau <= 0.:
            break
        try:
            cone.update(s, z, mu)
            kkt.factor()
            v = kkt.solve(np.r_[-p.q, p.b])
        except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError):
            break
        w = np.r_[p.q + 2 * px / tau, p.b]
        den = kap / tau + (x @ px) / tau**2 - w @ v

        def direction(h, ht, eta, curvature=0.):
            rr = np.r_[eta * rd, eta * rp - h]
            u = kkt.solve(rr)
            dt = (w @ u - eta * rg + ht / tau + curvature) / den
            u += v * dt
            dx, dz = u[:n], u[n:]
            ds = h - cone.apply(dz)
            stable_exp = getattr(original, "stable_exp_ds", False)
            if cone.psd or (len(cone.exp) and stable_exp):
                stable_ds = eta * rp - p.A @ dx + p.b * dt
                for _, ix in cone.psd:
                    ds[ix] = stable_ds[ix]
                if len(cone.exp) and stable_exp:
                    ds[cone.exp] = stable_ds[cone.exp]
            dk = (ht - kap * dt) / tau
            return dx, ds, dz, dt, dk

        def maxstep(d):
            dx, ds, dz, dt, dk = d
            a = min(1., -tau / dt if dt < 0. else 1., -kap / dk if dk < 0. else 1.)
            return cone.step(ds, dz, a)

        try:
            affine = direction(cone.rhs(0.), -tau * kap, 1.)
            alpha = maxstep(affine)
        except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError):
            break
        dx, ds, dz, dt, dk = affine
        mua = ((s + alpha * ds) @ (z + alpha * dz) + (tau + alpha * dt) * (kap + alpha * dk)) / (cone.nu + 1)
        sigma = min(1., max(0., mua / mu)) ** 3
        try:
            if len(cone.exp) and sigma > 0.7:
                corrector = direction(cone.rhs(mu), -tau * kap + mu, 0.)
            else:
                curvature = 0.
                if p.P.nnz and os.environ.get("CONIC_QP_CURVE", "1" if p.polyhedral else "0") == "1":
                    # Second-order term of the quadratic perspective x'Px/tau.
                    tangent = dx - (dt / tau) * x
                    curvature = max(0., tangent @ (p.P @ tangent) / tau)
                corrector = direction(cone.rhs(sigma * mu, (ds, dz)),
                                      -tau * kap + sigma * mu - dt * dk, 1. - sigma, curvature)
            alpha = .99 * maxstep(corrector)
            if len(cone.exp) and alpha < .05 and sigma < .7:
                centered = direction(cone.rhs(mu), -tau * kap + mu, 0.)
                centering_step = .99 * maxstep(centered)
                if centering_step > alpha:
                    corrector, alpha, sigma = centered, centering_step, 1.
        except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError):
            break
        dx, ds, dz, dt, dk = corrector
        if DEBUG:
            print(f"   alpha {alpha:.3g} sigma {sigma:.3g}", file=sys.stderr)
        if len(cone.exp) and alpha < 1e-5 and not cone.exp_pd:
            cone.exp_pd = True
            original.exp_pd = True
            continue
        if alpha < 1e-10:
            break
        x += alpha * dx
        s += alpha * ds
        z += alpha * dz
        tau += alpha * dt
        kap += alpha * dk
        if time.monotonic() - start > 290:
            break
    if best is not None and besterr < 1e-8 and cone.defect(best["s"]) <= 1e-8 and cone.defect(best["z"], True) <= 1e-8 and verify(best):
        return best
    return None
