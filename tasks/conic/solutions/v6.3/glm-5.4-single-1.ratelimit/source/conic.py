"""Sparse conic interior-point solver for zero/nonnegative/SOC/PSD/exponential cones.

The algorithm is a primal barrier path-following method.  Given
    min 0.5 x'Px + q'x  s.t.  Ax + s = b,  s in K,
with K a product of the supported cones, the code solves
    min 0.5 x'Px + q'x + mu * phi(s)  s.t.  Ax + s = b
for a decreasing sequence of mu.  The barrier gradient is kept exact,
z = -mu grad phi(s), so z always lies in the dual cone.  Newton steps on
the condensed system
    (P + mu A_C' H A_C) dx + A_E' dz_E = rhs
are solved with dense Cholesky/Schur complements for small problems.
"""

import numpy as np
from scipy import sparse, linalg


def _svec(X):
    d = X.shape[0]
    out = np.empty(d * (d + 1) // 2)
    k = 0
    for j in range(d):
        if j:
            out[k:k + j] = np.sqrt(2.0) * X[:j, j]
            k += j
        out[k] = X[j, j]
        k += 1
    return out


def _smat(v, d):
    X = np.zeros((d, d))
    k = 0
    for j in range(d):
        if j:
            vals = v[k:k + j] / np.sqrt(2.0)
            X[:j, j] = vals
            X[j, :j] = vals
            k += j
        X[j, j] = v[k]
        k += 1
    return X


def _exp_parts(u, v, w):
    a = np.exp(u / v)
    t = u / v
    f = w - v * a
    return a, t, f


def exp_grad(s):
    u, v, w = s
    a, t, f = _exp_parts(u, v, w)
    return np.array([a / f, -a * (t - 1.0) / f - 1.0 / v, -1.0 / f])


def exp_hess(s):
    u, v, w = s
    a, t, f = _exp_parts(u, v, w)
    fu = np.array([-a, a * (t - 1.0), 1.0])
    fuu = -a / v
    fuv = a * t / v
    fvv = -a * t * t / v
    f2 = np.array([[fuu, fuv, 0.0], [fuv, fvv, 0.0], [0.0, 0.0, 0.0]])
    H = -f2 / f + np.outer(fu, fu) / (f * f)
    H[1, 1] += 1.0 / (v * v)
    return H


def soc_grad(s):
    t = s[0]
    v = s[1:]
    r = v @ v
    delta = t * t - r
    g = np.empty_like(s)
    g[0] = -2.0 * t / delta
    g[1:] = 2.0 * v / delta
    return g


def soc_hess(s):
    t = s[0]
    v = s[1:]
    k = v.size
    r = v @ v
    delta = t * t - r
    a = t * t + r
    H = np.empty((k + 1, k + 1))
    H[0, 0] = 2.0 * a
    H[0, 1:] = -4.0 * t * v
    H[1:, 0] = -4.0 * t * v
    H[1:, 1:] = 2.0 * delta * np.eye(k) + 4.0 * np.outer(v, v)
    H /= delta * delta
    return H


def soc_max_step(s, ds):
    t, v = s[0], s[1:]
    dt, dv = ds[0], ds[1:]
    # delta(alpha) = delta0 + 2 alpha (t dt - v.dv) + alpha^2 (dt^2 - |dv|^2)
    c0 = t * t - v @ v
    c1 = 2.0 * (t * dt - v @ dv)
    c2 = dt * dt - dv @ dv
    if c2 <= 0.0:
        if c1 >= 0.0:
            return np.inf
        return max(0.0, -c0 / c1)
    disc = c1 * c1 - 4.0 * c2 * c0
    if disc <= 0.0:
        return np.inf
    sq = np.sqrt(disc)
    r1 = (-c1 - sq) / (2.0 * c2)
    r2 = (-c1 + sq) / (2.0 * c2)
    roots = [r for r in (r1, r2) if r > 0.0]
    return min(roots) if roots else np.inf


def exp_max_step(s, ds, max_alpha=np.inf):
    u, v, w = s
    du, dv, dw = ds
    if dv < 0.0:
        max_alpha = min(max_alpha, -v / dv)
    a, t, f = _exp_parts(u, v, w)
    f0 = f
    fp = -a * du + a * (t - 1.0) * dv + dw
    if fp >= 0.0:
        return max_alpha
    bound = f0 / (-fp)
    bound = min(bound, max_alpha)
    if not np.isfinite(bound):
        return max_alpha
    # f is concave; f(0)>0 and f(bound)<=0.  Bisect for the boundary.
    lo, hi = 0.0, bound
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        um, vm, wm = u + mid * du, v + mid * dv, w + mid * dw
        if vm <= 0.0:
            hi = mid
            continue
        am, tm, fm = _exp_parts(um, vm, wm)
        if fm > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def psd_hess_cols(Sinv, Ab, d):
    """Apply H(E)=svec(Sinv E Sinv) to each column of Ab (svec coordinates)."""
    ncols = Ab.shape[1]
    E = np.zeros((d, d, ncols))
    k = 0
    for j in range(d):
        E[j, j, :] = Ab[k, :]
        k += 1
        if j + 1 < d:
            vals = Ab[k:k + j + 1, :] / np.sqrt(2.0)
            E[:j + 1, j, :] = vals
            E[j, :j + 1, :] = vals
            k += j + 1
    HE = np.einsum('ia,abc,bm->cim', Sinv, E, Sinv, optimize=True)
    out = np.empty((d * (d + 1) // 2, ncols))
    k = 0
    for j in range(d):
        out[k, :] = HE[:, j, j]
        k += 1
        if j + 1 < d:
            out[k:k + j + 1, :] = np.sqrt(2.0) * HE[:, :j + 1, j].T
            k += j + 1
    return out


class ConicIPM:
    def __init__(self, P, q, A, b, cones, tol=1e-9, verbose=False):
        self.P = sparse.csc_matrix(P, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64).reshape(-1)
        self.A = sparse.csc_matrix(A, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64).reshape(-1)
        self.cones = cones
        self.n = self.P.shape[0]
        self.m = self.A.shape[0]
        self.tol = tol
        self.verbose = verbose
        self._setup()

    def _setup(self):
        n, m = self.n, self.m
        self.Pd = self.P.toarray() if n <= 1600 else None
        zero_rows, nn_rows = [], []
        self.soc_blocks, self.psd_blocks, self.exp_blocks = [], [], []
        start = 0
        for cone in self.cones:
            kind = cone['type']
            dim = int(cone['dim'])
            width = dim * (dim + 1) // 2 if kind == 'psd' else dim
            rows = np.arange(start, start + width)
            if kind == 'zero':
                zero_rows.extend(rows.tolist())
            elif kind == 'nonnegative':
                nn_rows.extend(rows.tolist())
            elif kind == 'soc':
                Ab = self.A[rows, :].toarray()
                cols = np.unique(np.nonzero(Ab)[1])
                self.soc_blocks.append({'rows': rows, 'dim': dim, 'Ab': Ab,
                                        'cols': cols, 'Abc': Ab[:, cols] if cols.size else Ab[:, :0]})
            elif kind == 'psd':
                Ab = self.A[rows, :].toarray()
                cols = np.unique(np.nonzero(Ab)[1])
                self.psd_blocks.append({'rows': rows, 'dim': dim, 'Ab': Ab,
                                        'cols': cols, 'Abc': Ab[:, cols] if cols.size else Ab[:, :0]})
            elif kind == 'exponential':
                Ab = self.A[rows, :].toarray()
                cols = np.unique(np.nonzero(Ab)[1])
                self.exp_blocks.append({'rows': rows, 'Ab': Ab,
                                        'cols': cols, 'Abc': Ab[:, cols] if cols.size else Ab[:, :0]})
            else:
                raise ValueError('unsupported cone ' + kind)
            start += width
        self.zero_rows = np.asarray(zero_rows, dtype=np.int64)
        self.nn_rows = np.asarray(nn_rows, dtype=np.int64)
        self.A_E = self.A[self.zero_rows, :] if len(self.zero_rows) else sparse.csc_matrix((0, n))
        self.b_E = self.b[self.zero_rows] if len(self.zero_rows) else np.zeros(0)
        self.A_nn = self.A[self.nn_rows, :] if len(self.nn_rows) else sparse.csc_matrix((0, n))
        self.b_nn = self.b[self.nn_rows] if len(self.nn_rows) else np.zeros(0)
        self.cone_rows = np.setdiff1d(np.arange(m), self.zero_rows)
        self.A_C = self.A[self.cone_rows, :]
        self.b_C = self.b[self.cone_rows]
        self.s = np.zeros(m)
        self.x = np.zeros(n)
        self.z_E = np.zeros(len(self.zero_rows))
        self._init_s()

    def _init_s(self):
        self.s[:] = 0.0
        self.s[self.nn_rows] = 1.0
        for blk in self.soc_blocks:
            self.s[blk['rows'][0]] = 1.0
        for blk in self.psd_blocks:
            d = blk['dim']
            self.s[blk['rows']] = _svec(np.eye(d))
        for blk in self.exp_blocks:
            self.s[blk['rows']] = np.array([-1.0, 1.0, 1.0])
        self.s[self.zero_rows] = 0.0

    def _grad(self):
        g = np.zeros(self.m)
        if len(self.nn_rows):
            g[self.nn_rows] = -1.0 / self.s[self.nn_rows]
        for blk in self.soc_blocks:
            rows = blk['rows']
            g[rows] = soc_grad(self.s[rows])
        for blk in self.psd_blocks:
            rows = blk['rows']
            S = _smat(self.s[rows], blk['dim'])
            Si = np.linalg.inv(S)
            g[rows] = -_svec(Si)
        for blk in self.exp_blocks:
            rows = blk['rows']
            g[rows] = exp_grad(self.s[rows])
        return g

    def _hess_apply(self, r):
        """Apply H_C to a vector r defined on cone rows; result on cone rows."""
        out = np.zeros(self.m)
        if len(self.nn_rows):
            h = 1.0 / (self.s[self.nn_rows] ** 2)
            out[self.nn_rows] = h * r[self.nn_rows]
        for blk in self.soc_blocks:
            rows = blk['rows']
            out[rows] = soc_hess(self.s[rows]) @ r[rows]
        for blk in self.psd_blocks:
            rows = blk['rows']
            d = blk['dim']
            S = _smat(self.s[rows], d)
            Si = np.linalg.inv(S)
            E = _smat(r[rows], d)
            out[rows] = _svec(Si @ E @ Si)
        for blk in self.exp_blocks:
            rows = blk['rows']
            out[rows] = exp_hess(self.s[rows]) @ r[rows]
        return out

    def _build_K(self, mu):
        n = self.n
        K = self.Pd.copy() if self.Pd is not None else np.zeros((n, n))
        if len(self.nn_rows):
            h = 1.0 / (self.s[self.nn_rows] ** 2)
            Ann = self.A_nn
            K += mu * (Ann.T @ Ann.multiply(h[:, None])).toarray()
        for blk in self.soc_blocks:
            H = soc_hess(self.s[blk['rows']])
            Abc = blk['Abc']
            cols = blk['cols']
            if cols.size:
                Kadd = Abc.T @ H @ Abc
                K[np.ix_(cols, cols)] += mu * Kadd
        for blk in self.psd_blocks:
            rows = blk['rows']
            d = blk['dim']
            S = _smat(self.s[rows], d)
            Si = np.linalg.inv(S)
            Abc = blk['Abc']
            cols = blk['cols']
            if cols.size:
                Hcols = psd_hess_cols(Si, Abc, d)
                Kadd = Abc.T @ Hcols
                K[np.ix_(cols, cols)] += mu * Kadd
        for blk in self.exp_blocks:
            H = exp_hess(self.s[blk['rows']])
            Abc = blk['Abc']
            cols = blk['cols']
            if cols.size:
                Kadd = Abc.T @ H @ Abc
                K[np.ix_(cols, cols)] += mu * Kadd
        return K

    def _solve_saddle(self, K, r1, r2):
        nE = len(self.zero_rows)
        if nE == 0:
            return np.linalg.solve(K, r1), np.zeros(0)
        S = np.block([[K, self.A_E.T.toarray()],
                      [self.A_E.toarray(), np.zeros((nE, nE))]])
        try:
            sol = np.linalg.solve(S, np.concatenate([r1, r2]))
        except Exception:
            sol = np.linalg.lstsq(S, np.concatenate([r1, r2]), rcond=None)[0]
        return sol[:self.n], sol[self.n:]

    def _max_step(self, ds):
        amax = np.inf
        if len(self.nn_rows):
            s = self.s[self.nn_rows]
            d = ds[self.nn_rows]
            neg = d < 0.0
            if np.any(neg):
                amax = min(amax, np.min(-s[neg] / d[neg]))
        for blk in self.soc_blocks:
            rows = blk['rows']
            amax = min(amax, soc_max_step(self.s[rows], ds[rows]))
        for blk in self.psd_blocks:
            rows = blk['rows']
            d = blk['dim']
            S = _smat(self.s[rows], d)
            dS = _smat(ds[rows], d)
            try:
                ev = linalg.eigh(dS, S, eigvals_only=True, check_finite=False)
                lam = float(np.min(ev))
                if lam < 0.0:
                    amax = min(amax, -1.0 / lam)
            except Exception:
                # conservative fallback: use a Cholesky-based fraction
                try:
                    L = np.linalg.cholesky(S)
                    Li = np.linalg.inv(L)
                    B = Li @ dS @ Li.T
                    lam = float(np.min(np.linalg.eigvalsh(B)))
                    if lam < 0.0:
                        amax = min(amax, -1.0 / lam)
                except Exception:
                    amax = 0.0
        for blk in self.exp_blocks:
            rows = blk['rows']
            amax = min(amax, exp_max_step(self.s[rows], ds[rows], amax))
        return amax

    def _residuals(self, mu):
        g = self._grad()
        z = -mu * g
        z[self.zero_rows] = self.z_E
        Ax = self.A @ self.x
        Px = self.P @ self.x
        r_p = Ax + self.s - self.b
        r_d = Px + self.q + self.A.T @ z
        return r_p, r_d, z, Px

    def solve(self, max_outer=80, max_inner=60, mu0=None, sigma=0.12, deadline=None):
        scale = max(1.0, float(np.max(np.abs(self.b), initial=0.0)),
                    float(np.max(np.abs(self.q), initial=0.0)),
                    float(np.max(np.abs(self.P.data), initial=0.0)))
        if mu0 is None:
            mu0 = 1.0
        mu = float(mu0)
        best = None
        best_err = np.inf
        import time as _time
        for outer in range(max_outer):
            if deadline is not None and _time.time() > deadline:
                break
            inner_ok = False
            for inner in range(max_inner):
                r_p, r_d, z, Px = self._residuals(mu)
                rp = max(float(np.max(np.abs(r_p), initial=0.0)),
                         float(np.max(np.abs(r_d), initial=0.0)))
                if rp <= 1e-9 * scale:
                    inner_ok = True
                    break
                K = self._build_K(mu)
                # rhs1 = -r_d - mu A_C' H r_pC
                r_pC = r_p[self.cone_rows]
                Hrp = self._hess_apply(r_p)
                rhs1 = -r_d.copy()
                # subtract mu * A_C' H rp on cone rows: full A' with zero rows
                Hfull = np.zeros(self.m)
                Hfull[self.cone_rows] = Hrp[self.cone_rows]
                rhs1 -= mu * (self.A.T @ Hfull)
                rhs2 = -r_p[self.zero_rows]
                # regularize K
                tr = float(np.trace(K)) / max(1, self.n)
                delta = 1e-13 * max(1.0, tr)
                K[np.diag_indices(self.n)] += delta
                dx, dz_E = self._solve_saddle(K, rhs1, rhs2)
                ds = -r_p.copy()
                ds[self.cone_rows] -= self.A_C @ dx
                ds[self.zero_rows] = 0.0
                amax = self._max_step(ds)
                alpha = min(1.0, 0.995 * amax) if np.isfinite(amax) else 1.0
                if not np.isfinite(alpha) or alpha <= 0.0:
                    break
                self.x = self.x + alpha * dx
                self.s = self.s + alpha * ds
                self.z_E = self.z_E + alpha * dz_E
                self.s[self.zero_rows] = 0.0
                # keep strictly interior
                self.s[self.nn_rows] = np.maximum(self.s[self.nn_rows], 1e-300)
            r_p, r_d, z, Px = self._residuals(mu)
            p0 = 0.5 * self.x @ Px + self.q @ self.x
            d0 = -0.5 * self.x @ Px - self.b @ z
            gap = p0 - d0
            err = max(float(np.max(np.abs(r_p), initial=0.0)),
                      float(np.max(np.abs(r_d), initial=0.0)),
                      abs(gap) / max(1.0, abs(p0), abs(d0)))
            if err < best_err:
                best_err = err
                best = (self.x.copy(), self.s.copy(), z.copy())
            if err <= self.tol:
                return {'status': 'solved', 'x': self.x.copy(), 's': self.s.copy(),
                        'z': z.copy(), 'err': err, 'mu': mu, 'outer': outer}
            mu *= sigma
            if mu < 1e-16:
                break
        if best is not None and best_err <= max(1e-7, self.tol * 100):
            x, s, z = best
            return {'status': 'solved', 'x': x, 's': s, 'z': z, 'err': best_err,
                    'mu': mu, 'outer': max_outer}
        return {'status': 'unresolved', 'err': best_err, 'mu': mu}
