"""Per-cone barriers: gradient, Hessian, step length, interior points.

Cone encoding matches the task: `soc` blocks are (t, v) with t >= ||v||;
`psd` blocks store the upper triangle column by column with sqrt(2) weights;
`exponential` blocks are (u, v, w) with v>0 and v*exp(u/v) <= w.

For a cone K with barrier phi, the dual cone of the exponential cone is the
image of K under T(u,v,w) = (-v,-u,e*w); every other cone here is self-dual.
So all dual quantities are obtained from the primal barrier.
"""
import numpy as np

SQRT2 = np.sqrt(2.0)


def psd_index(d):
    """Return (ii, jj, scale) for the svec encoding of order d."""
    ii, jj, sc = [], [], []
    for col in range(d):
        for i in range(col + 1):
            ii.append(i)
            jj.append(col)
            sc.append(SQRT2 if i < col else 1.0)
    return np.array(ii), np.array(jj), np.array(sc)


def smat(v, ii, jj, sc, d):
    M = np.zeros((d, d))
    vals = v / sc
    M[ii, jj] = vals
    M[jj, ii] = vals
    return M


def mat(M, ii, jj, sc):
    return M[ii, jj] * sc


class Zero:
    kind = "zero"
    is_diag = True

    def __init__(self, start, width):
        self.start = start
        self.width = width

    def interior(self, scale):
        return np.zeros(self.width)

    def grad(self, s):
        return np.zeros(self.width)

    def hess_diag(self, s):
        return np.zeros(self.width)

    def max_step(self, s, ds):
        return np.inf

    def max_step_dual(self, z, dz):
        return np.inf

    def nu(self):
        return 0.0


class Nonneg:
    kind = "nonnegative"
    is_diag = True

    def __init__(self, start, width):
        self.start = start
        self.width = width

    def interior(self, scale):
        return np.full(self.width, scale)

    def grad(self, s):
        return -1.0 / s

    def hess_diag(self, s):
        return 1.0 / (s * s)

    def max_step(self, s, ds):
        neg = ds < 0.0
        if not np.any(neg):
            return np.inf
        return float(np.min(-s[neg] / ds[neg]))

    def max_step_dual(self, z, dz):
        return self.max_step(z, dz)

    def nu(self):
        return float(self.width)


class Soc:
    kind = "soc"
    is_diag = False

    def __init__(self, start, width):
        self.start = start
        self.width = width

    def interior(self, scale):
        v = np.zeros(self.width)
        v[0] = scale
        return v

    def grad(self, s):
        t = s[0]
        v = s[1:]
        w = t * t - float(v @ v)
        g = np.empty(self.width)
        g[0] = -2.0 * t / w
        g[1:] = 2.0 * v / w
        return g

    def hess(self, s):
        t = s[0]
        v = s[1:]
        w = t * t - float(v @ v)
        r = np.empty(self.width)
        r[0] = t
        r[1:] = -v
        H = (4.0 / (w * w)) * np.outer(r, r)
        H[0, 0] -= 2.0 / w
        H[1:, 1:] += (2.0 / w) * np.eye(self.width - 1)
        return H

    def hess_mul(self, s, u):
        return self.hess(s) @ u

    def max_step(self, s, ds):
        # largest a >= 0 with (t+a dt)^2 >= ||v+a dv||^2
        t, v = s[0], s[1:]
        dt, dv = ds[0], ds[1:]
        # q(a) = (t+a dt)^2 - ||v+a dv||^2 = A a^2 + B a + C, q(0) >= 0
        A = dt * dt - float(dv @ dv)
        B = 2.0 * (t * dt - float(v @ dv))
        C = t * t - float(v @ v)
        if A > 0.0:
            # opens upward: q < 0 only between the two roots; since q(0) >= 0,
            # feasibility is lost only if the smaller root is positive
            disc = B * B - 4.0 * A * C
            if disc <= 0.0:
                return np.inf
            sq = np.sqrt(disc)
            r1 = (-B - sq) / (2.0 * A)
            if r1 <= 0.0:
                return np.inf
            return r1
        if A == 0.0:
            if B >= 0.0:
                return np.inf
            return -C / B if C > 0.0 else np.inf
        # A < 0: opens downward; q -> -inf, so the positive root bounds the step
        disc = B * B - 4.0 * A * C
        if disc <= 0.0:
            return np.inf
        sq = np.sqrt(disc)
        r2 = (-B + sq) / (2.0 * A)
        r1 = (-B - sq) / (2.0 * A)
        hi = max(r1, r2)
        return hi if hi > 0.0 else np.inf

    def max_step_dual(self, z, dz):
        return self.max_step(z, dz)

    def nu(self):
        return 2.0


class Exp:
    kind = "exponential"
    is_diag = False

    def __init__(self, start):
        self.start = start
        self.width = 3

    def interior(self, scale):
        return scale * np.array([0.0, 1.0, 2.0])

    @staticmethod
    def _parts(s):
        a, b, c = s[0], s[1], s[2]
        u = a / b
        E = np.exp(u)
        w = c - b * E
        P = E / w
        Q = P * (1.0 - u)
        return u, E, w, P, Q

    def grad(self, s):
        u, E, w, P, Q = self._parts(s)
        g = np.empty(3)
        g[0] = P
        g[1] = Q - 1.0 / s[1]
        g[2] = -1.0 / w
        return g

    def hess(self, s):
        a, b, c = s[0], s[1], s[2]
        u, E, w, P, Q = self._parts(s)
        H = np.empty((3, 3))
        H[0, 0] = P / b + P * P
        H[0, 1] = H[1, 0] = -P * u / b - P * P * (u - 1.0)
        H[0, 2] = H[2, 0] = -P / w
        H[1, 1] = P * u * u / b + Q * Q + 1.0 / (b * b)
        H[1, 2] = H[2, 1] = -Q / w
        H[2, 2] = 1.0 / (w * w)
        return H

    def hess_mul(self, s, u):
        return self.hess(s) @ u

    @staticmethod
    def _slack(s):
        return s[2] - s[1] * np.exp(s[0] / s[1])

    def max_step(self, s, ds):
        """Largest a >= 0 with s + a*ds in the interior of the primal cone."""
        a0, b0, c0 = s
        da, db, dc = ds
        hi = np.inf
        if db < 0.0:
            hi = -b0 / db
        if dc < 0.0:
            hi = min(hi, -c0 / dc)
        if not np.isfinite(hi):
            return np.inf
        def f(al):
            bb = b0 + al * db
            cc = c0 + al * dc
            return cc - bb * np.exp((a0 + al * da) / bb)
        if not np.isfinite(hi):
            return np.inf
        hi = hi * (1.0 - 1e-15)
        if f(hi) > 0.0:
            return hi
        lo = 0.0
        # f is concave on [0, hi]; bisect for f = 0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return max(lo, 0.0)

    def max_step_dual(self, z, dz):
        # T z must stay in the interior of the primal cone
        return self.max_step(T_of(z), np.array([-dz[1], -dz[0], np.e * dz[2]]))

    def nu(self):
        return 2.0


def T_of(z):
    return np.array([-z[1], -z[0], np.e * z[2]])


class Psd:
    kind = "psd"
    is_diag = False

    def __init__(self, start, d):
        self.start = start
        self.dim = d
        self.width = d * (d + 1) // 2
        self.ii, self.jj, self.sc = psd_index(d)

    def interior(self, scale):
        v = np.zeros(self.width)
        v[self.ii == self.jj] = scale
        return v

    def mat(self, M):
        return mat(M, self.ii, self.jj, self.sc)

    def smat(self, v):
        return smat(v, self.ii, self.jj, self.sc, self.dim)

    def grad(self, s):
        S = self.smat(s)
        Sinv = np.linalg.inv(S)
        return -self.mat(Sinv)

    def hess(self, s):
        S = self.smat(s)
        Sinv = np.linalg.inv(S)
        # H = Sinv (x) Sinv in the svec metric: build via Kronecker on the fly
        d = self.dim
        H = np.zeros((self.width, self.width))
        for k in range(self.width):
            e = np.zeros(self.width)
            e[k] = 1.0
            H[:, k] = self.mat(Sinv @ self.smat(e) @ Sinv)
        return H

    def hess_mul(self, s, u):
        S = self.smat(s)
        Sinv = np.linalg.inv(S)
        U = self.smat(u)
        return self.mat(Sinv @ U @ Sinv)

    def max_step(self, s, ds):
        S = self.smat(s)
        dS = self.smat(ds)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 0.0
        Y = np.linalg.solve(L, dS)
        Y = np.linalg.solve(L, Y.T)
        # Y ~ L^{-1} dS L^{-T}; symmetrize for safety
        ev = np.linalg.eigvalsh(0.5 * (Y + Y.T))
        lam = ev[0]
        if lam >= 0.0:
            return np.inf
        return -1.0 / lam

    def max_step_dual(self, z, dz):
        return self.max_step(z, dz)

    def nu(self):
        return float(self.dim)


def make_blocks(cones):
    blocks = []
    row = 0
    for c in cones:
        kind = c["type"]
        dim = int(c["dim"])
        if kind == "zero":
            b = Zero(row, dim)
        elif kind == "nonnegative":
            b = Nonneg(row, dim)
        elif kind == "soc":
            b = Soc(row, dim)
        elif kind == "exponential":
            b = Exp(row)
        elif kind == "psd":
            b = Psd(row, dim)
        else:
            raise ValueError("unknown cone " + str(kind))
        blocks.append(b)
        row += b.width
    return blocks
