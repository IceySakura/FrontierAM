"""Interior-point solver for convex cone programs.

Problem:  min  .5 x'Px + q'x   s.t.  A x + s = b,  s in K.

For a log-homogeneous self-concordant barrier Phi on int(K),

    Phi(s*tau) = Phi(s) - nu log tau,
    grad Phi(s)^T s = -nu,   Hess Phi(s) s = -grad Phi(s),

so z = -mu grad Phi(s) = mu H(s) s lies in the dual cone K* and s'z = mu*nu.

Phase A (path following): an infeasible-start Newton method on
    F1 = P x + q + A' z,  F2 = A x + s - b,  z_B = -mu grad Phi(s_B),
with a predictor step that folds the decrease mu -> sigma*mu into the RHS.
Zero-cone rows are equalities whose multipliers are free dual variables.

Phase B (polish): near the central path, s and z are strictly interior and
F1, F2 are LINEAR in (x,s,z).  A few Newton steps with the identity Hessian
scaling (dz_B = -ds_B) drive F1,F2 to machine precision; all corrections are
tiny so s stays in K, z stays in K*, and the gap s'z stays of order mu*nu.
This removes the cancellation error of evaluating -mu*grad Phi(s) for slacks
that have already reached the boundary of an SOC/PSD/exponential cone.
"""
import math
import time

import numpy as np
from scipy import sparse
import scipy.linalg as sla
import scipy.sparse.linalg as spla

from cones import ConeInfo

DENSE_MAX = 2600
BLOCKW_MAX = 24
EULER = math.e


def _maxabs(v):
    return float(np.max(np.abs(v), initial=0.0)) if np.size(v) else 0.0


def _colmax(M, n):
    out = np.zeros(n)
    np.maximum.at(out, M.indices, np.abs(M.data))
    return out


def _scaling(P, q, A, b, ci, enabled=True):
    """Cone-block row scaling r, column scaling e, objective scale c.

    Scaled problem: Ps = c E P E, qs = c E q, As = R A E, bs = R b.
    Inverse map:   x = E xs,  s = R^{-1} ss,  z = R zs / c.
    """
    n, m = q.size, b.size
    if not enabled:
        return np.ones(n), np.ones(m), 1.0
    Ac = A.tocsr().astype(np.float64)
    Pc = P.tocsr().astype(np.float64)
    e = np.ones(n)
    r = np.ones(m)
    try:
        for _ in range(3):
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
            col = np.zeros(n)
            if As.nnz:
                col = _colmax(As, n)
            if Ps.nnz:
                col = np.maximum(col, _colmax(Ps, n))
            col = np.maximum(col, np.abs(q * e))
            de = np.clip(1.0 / np.sqrt(np.maximum(1.0, col)), 1e-4, 1e4)
            e = e * de
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            bs = b * r
            Aabs = abs(As).tocsr()
            for blk in ci.blocks:
                sl = slice(blk["start"], blk["stop"])
                sub = Aabs[sl]
                mx = float(sub.data.max()) if sub.nnz else 0.0
                mx = max(mx, float(np.abs(bs[sl]).max(initial=0.0)))
                dr = min(max(1.0 / math.sqrt(max(1.0, mx)), 1e-4), 1e4)
                r[sl] *= dr
        qs = q * e
        Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
        bs = b * r
        pm = float(np.abs(Ps.data).max(initial=0.0)) if Ps.nnz else 0.0
        c = 1.0 / max(1.0, float(np.abs(qs).max(initial=0.0)), pm,
                      float(np.abs(bs).max(initial=0.0)))
    except Exception:
        return np.ones(n), np.ones(m), 1.0
    if not (np.isfinite(e).all() and np.isfinite(r).all() and math.isfinite(c)):
        return np.ones(n), np.ones(m), 1.0
    return e, r, c


def _dual_view(ci, z):
    """Map z (in K*) to a vector in K (identity except exponential cones)."""
    out = z.copy()
    for b in ci.blocks:
        if b["type"] == "exponential":
            st = b["start"]
            a, bb, cc = out[st], out[st + 1], out[st + 2]
            out[st] = -bb
            out[st + 1] = -a
            out[st + 2] = EULER * cc
    return out


class _Work:
    """Precomputed scaled data and Newton-factorisation helpers."""

    def __init__(self, P, q, A, b, cones):
        n, m = q.size, b.size
        self.n, self.m = n, m
        self.ci = ConeInfo(cones)
        ci = self.ci
        self.zero = np.asarray(ci.zero_rows, dtype=np.int64)
        self.mE = self.zero.size
        self.isbar = np.ones(m, dtype=bool)
        self.isbar[self.zero] = False
        self.bar_rows = np.flatnonzero(self.isbar)
        self.nu = max(1.0, float(ci.nu))
        self.bar_blocks = [k for k, bl in enumerate(ci.blocks)
                           if bl["type"] != "zero"]
        self.e, self.r, self.c = _scaling(P, q, A, b, ci)
        E = sparse.diags(self.e, format="csr")
        R = sparse.diags(self.r, format="csr")
        self.As = (R @ A @ E).tocsr()
        self.Ps = (self.c * (E @ P @ E)).tocsr()
        self.qs = self.c * (self.e * q)
        self.bs = self.r * b
        self.At = self.As.T.tocsr()
        self.Pdense = self.Ps.toarray() if n <= DENSE_MAX else None
        self.AEdense = (self.As[self.zero].toarray()
                        if self.mE else None)
        self.AE = self.As[self.zero].tocsr() if self.mE else None
        self.blocks = []
        if n <= 20000:
            for k in self.bar_blocks:
                bl = ci.blocks[k]
                sl = slice(bl["start"], bl["stop"])
                Ak = self.As[sl].tocsr()
                self.blocks.append((k, bl["width"], sl, Ak))
        self.use_dense = n <= DENSE_MAX and len(self.blocks) > 0
        self.sparse_path_ok = (not self.use_dense) and len(self.blocks) > 0 \
            and all(w <= BLOCKW_MAX for _, w, _, _ in self.blocks)
        self.Kdense = None
        if self.use_dense:
            self.Kdense = np.zeros((n + self.mE, n + self.mE))
            if self.mE:
                self.Kdense[:n, n:] = self.AEdense.T
                self.Kdense[n:, :n] = self.AEdense

    def hessian_apply(self, k, s, V, identity):
        if identity:
            return V
        return self.ci.block_hessian_apply(k, s, V)

    def newton(self, s, F1t, F2, zt0, z, mu_scale, identity=False):
        """Solve the Newton system; return (dx, ds, dz) or None."""
        n, mE, zero = self.n, self.mE, self.zero
        rhs_E = -F2[zero] if mE else np.empty(0)
        HVlist = []
        if self.use_dense:
            M = self.Pdense.copy()
            AHF2 = np.zeros(n)
            for k, w, sl, Ak in self.blocks:
                Akd = Ak.toarray()
                V = np.empty((w, n + 1))
                V[:, :n] = Akd
                V[:, n] = F2[sl]
                try:
                    HV = self.hessian_apply(k, s, V, identity)
                except Exception:
                    return None
                if HV is None or not np.isfinite(HV).all():
                    return None
                HVlist.append((k, sl, HV))
                M += mu_scale * (Ak.T @ HV[:, :n])
                AHF2 += mu_scale * (Ak.T @ HV[:, n])
            M.flat[::n + 1] += 1e-12 * max(1.0, float(np.abs(M).max(initial=0.0)))
            rhs_x = -F1t - AHF2
            K = self.Kdense.copy()
            K[:n, :n] = M
            d2vals = (0.0, 1e-11, 1e-8, 1e-6) if mE else (0.0,)
            lu = None
            for d2 in d2vals:
                if mE and d2:
                    K[n:, n:] = -d2 * np.eye(mE)
                try:
                    lu = sla.lu_factor(K, check_finite=False)
                    break
                except Exception:
                    continue
            if lu is None:
                return None
            try:
                sol = sla.lu_solve(lu, np.concatenate([rhs_x, rhs_E]),
                                   check_finite=False)
            except Exception:
                return None
            if not np.isfinite(sol).all():
                return None
            dx = sol[:n]
            dzE = sol[n:]
            ds = -F2 - self.As @ dx
            ds[zero] = 0.0
            dz = zt0 - z
            for k, sl, HV in HVlist:
                dz[sl] += mu_scale * (HV[:, :n] @ dx + HV[:, n])
            dz[zero] = dzE
            return dx, ds, dz
        if self.sparse_path_ok:
            Bs = []
            for k, w, sl, Ak in self.blocks:
                Hk = self.hessian_apply(k, s, np.eye(w), identity)
                try:
                    Dk = np.linalg.inv(mu_scale * Hk)
                except Exception:
                    Dk = np.eye(w) / mu_scale
                Bs.append(sparse.csr_matrix(-Dk))
            if not Bs:
                return None
            D = sparse.block_diag(Bs, format="csr")
            A_B = self.As[self.bar_rows].tocsr()
            rows = [[self.Ps + 1e-12 * sparse.eye(n, format="csr"), A_B.T,
                     self.AE.T if mE else sparse.csr_matrix((n, 0))],
                    [A_B, D, sparse.csr_matrix((len(self.bar_rows), mE))],
                    [self.AE if mE else sparse.csr_matrix((0, n)),
                     sparse.csr_matrix((mE, len(self.bar_rows))),
                     -1e-10 * sparse.eye(mE, format="csr")]]
            K = sparse.bmat(rows, format="csc")
            rhs = np.concatenate([-F1t, -F2[self.bar_rows], rhs_E])
            try:
                sol = spla.splu(K).solve(rhs)
            except Exception:
                return None
            if not np.isfinite(sol).all():
                return None
            dx = sol[:n]
            dyB = sol[n:n + len(self.bar_rows)]
            dzE = sol[n + len(self.bar_rows):] if mE else np.empty(0)
            ds = -F2 - self.As @ dx
            ds[zero] = 0.0
            dz = zt0 - z
            dz[self.bar_rows] += dyB
            dz[zero] = dzE
            return dx, ds, dz
        return None

    def F(self, x, s, z):
        return (self.Ps @ x + self.qs + self.At @ z,
                self.As @ x + s - self.bs)

    def step_limits(self, s, ds, z, dz):
        try:
            amax_s = self.ci.step_limit(s, ds)
            amax_z = self.ci.step_limit(_dual_view(self.ci, z),
                                        _dual_view(self.ci, dz))
        except Exception:
            return 1.0
        amax = min(amax_s, amax_z)
        if not math.isfinite(amax) or amax <= 0:
            return 1.0
        return amax

    def interiors(self, s, z):
        try:
            return (self.ci.interior(s)
                    and self.ci.interior(_dual_view(self.ci, z)))
        except Exception:
            return False


def solve_conic(P, q, A, b, cones, offset=0.0, deadline=None, max_iter=55,
                verbose=False):
    """Solve a conic program; returns {'status','x','s','z'} in original coords."""
    n, m = q.size, b.size
    best = None
    best_score = float("inf")
    W = None
    try:
        W = _Work(P, q, A, b, cones)
        ci, zero, isbar = W.ci, W.zero, W.isbar
        nu = W.nu
        s = ci.initial_point()
        x = np.zeros(n)
        lam = np.zeros(W.mE)
        mu = 1.0
        mu_min = 2e-11 / nu
        sigma = 0.22

        def record(x, s, z, mu, fnorm, fscale, gap, p0s):
            nonlocal best, best_score
            quality = max(fnorm / (1e-9 * fscale),
                          gap / (3e-10 * (1.0 + abs(p0s))))
            if np.isfinite(quality) and quality < best_score:
                best_score = quality
                best = (x.copy(), s.copy(), z.copy(), mu)

        # ---------------- Phase A: barrier path following ----------------
        for it in range(max_iter):
            if deadline is not None and time.monotonic() > deadline:
                break
            g = ci.gradient(s)
            z = -mu * g
            if W.mE:
                z[zero] = lam
            F1, F2 = W.F(x, s, z)
            fscale = 1.0 + max(_maxabs(F1), _maxabs(F2),
                              _maxabs(W.qs), _maxabs(W.bs))
            fnorm = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
            gap = max(0.0, float(s @ z))
            p0s = 0.5 * float(x @ (W.Ps @ x)) + float(W.qs @ x)
            record(x, s, z, mu, fnorm, fscale, gap, p0s)
            if verbose:
                print("A %d mu %.2e |F| %.3e gap %.3e" %
                      (it, mu, fnorm, gap), flush=True)
            if mu <= mu_min and fnorm <= 1e-9 * fscale:
                break
            mu_t = max(mu * sigma, mu_min)
            zt0 = -mu_t * g
            if W.mE:
                zt0[zero] = lam
            F1t = W.Ps @ x + W.qs + W.At @ zt0
            out = W.newton(s, F1t, F2, zt0, z, mu_t)
            if out is None:
                break
            dx, ds, dz = out
            dl = dz[zero] if W.mE else np.empty(0)
            amax = ci.step_limit(s, ds)
            if not math.isfinite(amax) or amax <= 0:
                amax = 1.0
            alpha = min(1.0, 0.995 * amax)
            base = math.sqrt(float(F1t @ F1t) + float(F2 @ F2))
            accepted = False
            for _ls in range(30):
                xt, st = x + alpha * dx, s + alpha * ds
                st[zero] = 0.0
                if not ci.interior(st):
                    alpha *= 0.5
                    continue
                ztt = -mu_t * ci.gradient(st)
                if W.mE:
                    ztt[zero] = lam + alpha * dl
                F1tt, F2tt = W.F(xt, st, ztt)
                ft = math.sqrt(float(F1tt @ F1tt) + float(F2tt @ F2tt))
                if np.isfinite(ft) and (ft <= base * (1.0 - 1e-4 * alpha) + 1e-14
                                        or ft <= 1e-12 * fscale):
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha < 1e-10:
                break
            x, s, lam, mu = (x + alpha * dx, s + alpha * ds,
                             lam + alpha * dl, mu_t)
            s[zero] = 0.0

        if best is None:
            return {"status": "unresolved", "x": None, "s": None, "z": None}
        x, s, z, mu = best[0].copy(), best[1].copy(), best[2].copy(), best[3]

        # ---------------- Phase B: linear KKT polish ----------------
        for j in range(4):
            if deadline is not None and time.monotonic() > deadline:
                break
            F1, F2 = W.F(x, s, z)
            fscale = 1.0 + max(_maxabs(F1), _maxabs(F2),
                              _maxabs(W.qs), _maxabs(W.bs))
            fnorm = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
            gap = max(0.0, float(s @ z))
            p0s = 0.5 * float(x @ (W.Ps @ x)) + float(W.qs @ x)
            record(x, s, z, mu, fnorm, fscale, gap, p0s)
            if fnorm <= 1e-12 * fscale:
                break
            zt0 = z.copy()
            out = W.newton(s, F1, F2, zt0, z, 1.0, identity=True)
            if out is None:
                break
            dx, ds, dz = out
            amax = W.step_limits(s, ds, z, dz)
            alpha = min(1.0, 0.995 * amax)
            accepted = False
            for _ls in range(25):
                xt, st, zt = x + alpha * dx, s + alpha * ds, z + alpha * dz
                st[zero] = 0.0
                if not W.interiors(st, zt):
                    alpha *= 0.5
                    continue
                F1tt, F2tt = W.F(xt, st, zt)
                ft = math.sqrt(float(F1tt @ F1tt) + float(F2tt @ F2tt))
                if np.isfinite(ft) and ft <= fnorm * (1.0 - 1e-3 * alpha) + 1e-15:
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha < 1e-10:
                break
            x, s, z = x + alpha * dx, s + alpha * ds, z + alpha * dz
            s[zero] = 0.0
            F1, F2 = W.F(x, s, z)
            fnorm = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
            gap = max(0.0, float(s @ z))
            p0s = 0.5 * float(x @ (W.Ps @ x)) + float(W.qs @ x)
            record(x, s, z, mu, fnorm, fscale, gap, p0s)

        return _assemble(best, W)
    except Exception:
        return _assemble(best, W) if W is not None else {
            "status": "unresolved", "x": None, "s": None, "z": None}


def _assemble(best, W):
    if best is None or W is None:
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    xs, ss, zs, mu = best
    if not (np.isfinite(xs).all() and np.isfinite(ss).all()
            and np.isfinite(zs).all()):
        return {"status": "unresolved", "x": None, "s": None, "z": None}
    zs = zs.copy()
    if W.mE:
        r1 = W.Ps @ xs + W.qs + W.At @ zs
        AE = W.AEdense
        try:
            dlam, *_ = sla.lstsq(AE.T, -r1, check_finite=False)
            r1b = r1 + AE.T @ dlam
            if _maxabs(r1b) < _maxabs(r1):
                zs[W.zero] = zs[W.zero] + dlam
        except Exception:
            pass
    return {"status": "solved", "x": W.e * xs, "s": ss / W.r,
            "z": W.r * zs / W.c}
