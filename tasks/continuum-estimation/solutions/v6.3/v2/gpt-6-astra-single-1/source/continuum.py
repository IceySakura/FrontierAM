"""Small-data Bayesian extrapolation with asymptotic power-series kernels."""

import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar


_TERMS = 13
_FACTORIAL = np.sqrt(
    np.asarray([math.factorial(k) for k in range(_TERMS)], dtype=float)
)
_ORDERS = np.asarray([1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5])
_ORDER_MASS = np.asarray([0.23, 0.22, 0.025, 0.12, 0.01, 0.01, 0.01, 0.005])
_LOW_ORDER = 0.15
_HIGH_ORDER = 6.5
_ORDER_GRID = np.linspace(_LOW_ORDER, _HIGH_ORDER, 80)
_CONTINUOUS_MASS = 0.37
_ORDER_NORMALIZER = 4.0 * (
    math.exp(-_LOW_ORDER / 4.0) - math.exp(-_HIGH_ORDER / 4.0)
)
_REFINEMENT = np.asarray(
    [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
)


class Extrapolator:
    def __init__(self, x, y, noise):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.dy = np.diff(self.y)
        self.n = len(self.x)
        self.noise = noise
        self.identity = np.eye(self.n)
        self.logx = np.log(self.x)

    def features(self, p, rho, kind):
        p, rho = np.broadcast_arrays(np.asarray(p), np.asarray(rho))
        p = p.reshape(-1, 1, 1)
        rho = rho.reshape(-1, 1, 1)
        x = self.x.reshape(1, -1, 1)
        logx = self.logx.reshape(1, -1, 1)
        if kind.startswith("ls"):
            a = x**p
            if kind == "lslog":
                a = np.concatenate((a, 0.5 * a * logx), axis=-1)
            elif kind == "lsstep1":
                a = np.concatenate((a, 0.5 * a * x), axis=-1)
            elif kind == "lsstep2":
                a = np.concatenate((a, 0.5 * a * x * x), axis=-1)
            elif kind == "lsend":
                a = np.concatenate(
                    (a, np.broadcast_to(0.5 * x * x, a.shape)), axis=-1
                )
            return np.concatenate((a, rho * self.identity[None, :, :]), axis=-1)
        k = np.arange(_TERMS).reshape(1, 1, -1)
        gap = 2.0 if kind in ("even", "logeven", "endpoint") else 1.0
        if kind.startswith("gap"):
            gap = float(kind[3:])
        powers = p + gap * k
        if kind == "endpoint":
            powers = np.where(k == 0, p, 2 * k)
        a = x**powers * rho**k / _FACTORIAL
        if kind.startswith("log"):
            a = np.concatenate((a, 0.5 * x**p * logx), axis=-1)
        return a

    def evaluate(self, p, rho, kind):
        b = self.features(p, rho, kind)
        jitter = np.broadcast_to(
            self.noise * self.identity, (len(b), self.n, self.n)
        )
        b = np.concatenate((b, jitter), axis=-1)

        # Factor the feature differences, not their nearly singular Gram matrix.
        # This also removes the unknown constant without subtracting large fits.
        db = np.diff(b, axis=1)
        q, r = np.linalg.qr(db.swapaxes(-1, -2), mode="reduced")
        v = np.linalg.solve(
            r.swapaxes(-1, -2),
            np.broadcast_to(self.dy, (len(b), len(self.dy))),
        )
        rss = np.sum(v * v, axis=-1)
        logdet = np.sum(
            np.log(np.abs(np.diagonal(r, axis1=-1, axis2=-2))), axis=-1
        )
        loglike = -logdet - len(self.dy) / 2.0 * np.log(rss)
        qb0 = np.einsum("mki,mk->mi", q, b[:, 0, :])
        prediction = self.y[0] - np.sum(qb0 * v, axis=-1)
        residual = b[:, 0, :] - np.einsum("mki,mi->mk", q, qb0)
        sigma = np.linalg.norm(residual, axis=-1) * np.sqrt(rss / len(self.dy))
        return prediction, sigma, loglike

    def integrate_order(self, rho, kind):
        def score(p):
            return self.evaluate(p, rho, kind)[2][0] - p / 4.0

        grid = _ORDER_GRID
        ll = self.evaluate(grid, rho, kind)[2] - grid / 4.0
        peaks = np.flatnonzero((ll[1:-1] >= ll[:-2]) & (ll[1:-1] >= ll[2:])) + 1
        extra = []
        maximum = np.max(ll)
        for i in peaks:
            if ll[i] < maximum - 12.0:
                continue
            result = minimize_scalar(
                lambda p: -score(p),
                bounds=(grid[i - 1], grid[i + 1]),
                method="bounded",
                options={"xatol": 1e-11},
            )
            p, peak = result.x, -result.fun
            if peak < maximum - 10.0:
                continue
            h = 1e-5
            curvature = (2 * peak - score(p - h) - score(p + h)) / h**2
            width = min(0.08, max(1e-8, 1 / math.sqrt(max(curvature, 1e-30))))
            for _ in range(5):
                h = width * 0.2
                curvature = (2 * peak - score(p - h) - score(p + h)) / h**2
                new = min(0.08, max(1e-8, 1 / math.sqrt(max(curvature, 1e-30))))
                if 0.8 * width < new < 1.2 * width:
                    width = new
                    break
                width = new
            extra.extend(p + width * _REFINEMENT)
            extra.extend(p - width * _REFINEMENT)
        grid = np.unique(np.concatenate((grid, extra)))
        grid = grid[(grid >= _LOW_ORDER) & (grid <= _HIGH_ORDER)]
        delta = np.diff(grid)
        weights = np.concatenate(
            ([delta[0]], delta[:-1] + delta[1:], [delta[-1]])
        ) / 2.0
        z, s, ll = self.evaluate(grid, rho, kind)
        ll += -grid / 4.0 + np.log(weights) - math.log(_ORDER_NORMALIZER)
        return z, s, ll

    def family(self, kind, rhos, mass):
        p = np.repeat(_ORDERS, len(rhos))
        rho = np.tile(rhos, len(_ORDERS))
        prior = np.repeat(_ORDER_MASS, len(rhos))
        z, s, ll = self.evaluate(p, rho, kind)
        normalizer = math.log(mass / len(rhos))
        result = [(z, s, ll + np.log(prior) + normalizer)]
        for rho in rhos:
            z, s, ll = self.integrate_order(rho, kind)
            result.append((z, s, ll + math.log(_CONTINUOUS_MASS) + normalizer))
        return result

    def posterior(self):
        result = []
        rhos = np.geomspace(0.01, 2.0, 20)
        for kind, mass in (
            ("ordinary", 0.45),
            ("even", 0.30),
            ("endpoint", 0.10),
            ("logordinary", 0.03),
            ("logeven", 0.015),
        ):
            result.extend(self.family(kind, rhos, mass))
        flexible = (
            "gap0.3", "gap0.6", "gap0.85", "gap1.15", "gap1.4",
            "gap1.7", "gap2.2", "gap2.6", "gap3.2",
        )
        for kind in flexible:
            result.extend(self.family(kind, np.geomspace(0.003, 2.0, 10), 0.1 / len(flexible)))
        # Four-parameter least-squares models need a fifth observation to
        # distinguish a genuinely small residual from exact interpolation.
        if self.n >= 5:
            simple = ("lslog", "lsstep1", "lsstep2", "lsend", "lsone")
            for kind in simple:
                result.extend(self.family(kind, np.geomspace(1e-10, 0.1, 25), 0.3 / len(simple)))
        return tuple(np.concatenate([row[j] for row in result]) for j in range(3))


def exact_fit(x, y, noise):
    """Recognize overdetermined elementary models, never saturated interpolants."""
    if x[-1] / x[0] < 1.5:
        return None
    tolerance = max(2e-14, 5 * noise)
    lx = np.log(x)
    mid = min(range(1, len(x) - 1), key=lambda i: abs(lx[i] - 0.5 * lx[0]))
    d0, d1 = y[mid] - y[0], y[-1] - y[mid]

    if d0 * d1 > 0:
        target = math.log(abs(d0 / d1))
        left, right = lx[mid] - lx[0], lx[-1] - lx[mid]

        def log_expm1(t):
            return math.log(math.expm1(t)) if t < 40 else t + math.log1p(-math.exp(-t))

        def ratio(p):
            return log_expm1(p * left) - log_expm1(p * right) - p * left - target

        if ratio(1e-4) * ratio(16.0) < 0:
            p = brentq(ratio, 1e-4, 16.0, xtol=1e-13, rtol=1e-14)
            for _ in range(3):
                a = x**p
                matrix = np.column_stack((np.ones(len(x)), a))
                c = np.linalg.lstsq(matrix, y, rcond=1e-14)[0]
                residual = y - matrix @ c
                jacobian = np.column_stack((matrix, c[1] * a * lx))
                delta = np.linalg.lstsq(jacobian, residual, rcond=1e-14)[0][2]
                if abs(delta) > 0.1 * p:
                    break
                p += delta
            a = x**p
            matrix = np.column_stack((np.ones(len(x)), a))
            c = np.linalg.lstsq(matrix, y, rcond=1e-14)[0]
            if p > 0 and np.max(np.abs(matrix @ c - y)) <= tolerance:
                return float(c[0])

    candidates = []
    for start in (1, 2, 3, 4):
        for gap in (1, 2):
            for terms in range(1, len(x) - 1):
                powers = start + gap * np.arange(terms)
                matrix = np.column_stack((np.ones(len(x)), x[:, None] ** powers))
                c = np.linalg.lstsq(matrix, y, rcond=1e-14)[0]
                if np.max(np.abs(matrix @ c - y)) <= tolerance:
                    condition = np.linalg.cond(matrix)
                    if condition < 1e7:
                        candidates.append((terms, condition, float(c[0])))
    return min(candidates)[2] if candidates else None


def select_limit(z, sigma, logweight):
    valid = np.isfinite(z) & np.isfinite(sigma) & np.isfinite(logweight)
    z, sigma, logweight = z[valid], sigma[valid], logweight[valid]
    if not len(z):
        return 0.0
    w = np.exp(logweight - np.max(logweight))
    w /= np.sum(w)
    order = np.argsort(z)
    # Center each mass so reversing the sign of every observation reverses the
    # estimate, including when the median lies between distinct model modes.
    cdf = np.cumsum(w[order]) - 0.5 * w[order]
    return float(np.interp(0.5, cdf, z[order]))


def estimate(x, y):
    order = np.argsort(x)
    x = np.asarray(x, dtype=float)[order]
    raw = np.asarray(y, dtype=float)[order]
    fallback = float(raw[0])
    if len(x) < 3 or np.all(raw == raw[0]):
        return fallback

    # Extended precision preserves input differences while also avoiding overflow.
    wide = raw.astype(np.longdouble)
    magnitude = np.max(np.abs(wide))
    if magnitude == 0:
        return fallback
    offset = wide[0]
    spread = np.ptp(wide)
    if spread <= 8 * np.finfo(float).eps * magnitude:
        return fallback
    yy = np.asarray((wide - offset) / spread, dtype=float)
    x = x / x[-1]
    if np.any(x <= 0) or x[0] < 1e-100:
        return fallback
    noise = max(1e-13, float(0.5 * np.finfo(float).eps * magnitude / spread))
    value = exact_fit(x, yy, noise)
    if value is not None:
        result = offset + spread * value
        if np.isfinite(result) and abs(result) <= np.finfo(float).max:
            return float(result)
    solver = Extrapolator(x, yy, noise)
    z, sigma, logweight = solver.posterior()
    value = select_limit(z, sigma, logweight)
    result = offset + spread * value
    if not np.isfinite(result) or abs(result) > np.finfo(float).max:
        return fallback
    return float(result)
