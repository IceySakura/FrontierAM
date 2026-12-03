"""Small-sample extrapolation with a mixture of asymptotic error models."""

import math
import time

import numpy as np
from scipy.optimize import minimize_scalar


ORDERS = ((0.5, 0.02), (1.0, 0.19), (1.5, 0.01), (2.0, 0.22),
          (2.5, 0.01), (3.0, 0.06), (4.0, 0.12), (5.0, 0.015),
          (6.0, 0.015), (8.0, 0.005))
P_MIN, P_MAX = 0.08, 6.2
P_GRID = np.linspace(P_MIN, P_MAX, 96)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(4)
PEAK_OFFSETS = np.array([-12., -6., -3., -1.7, -.8, -.3, 0.,
                         .3, .8, 1.7, 3., 6., 12.])
PROJECT = True

# The exact orders are useful for standard formulas; continuous orders cover
# singular endpoints, series tails, and noninteger asymptotic expansions.
FAMILIES = (
    ("power", .38, ((1., .65), (2., .35))),
    ("finite", .03, ((1., .65), (2., .35))),
    ("loglead", .08, ((1., .65), (2., .35))),
    ("endpoint", .10, ((2., .35),)),
    ("endpointlog", .04, ((2., .35),)),
    ("regpower1", .0025, ((1., .65),)),
    ("regpower2", .005, ((1., .65), (2., .35))),
    ("reglog", .036, ((1., .65),)),
    ("regendpoint", .0015, ((1., .65), (2., .35))),
)
EXTRA_FAMILIES = (
    ("power", .08, ((.5, .12), (.75, .08), (1.25, .20), (1.5, .20),
                    (2.5, .20), (3., .20))),
    ("log2", .075, ((1., .65), (2., .35))),
    ("endpoint", .006, ((1., 1.),)),
    ("endpointlog", .0025, ((1., 1.),)),
)


class ErrorModel:
    def __init__(self, logx, y, noise, kind, q, rho):
        self.logx = logx
        self.n = len(y)
        self.rhs = np.column_stack((np.ones(self.n), y))
        self.kind = kind
        self.q = q
        k = np.arange(24)
        base = np.exp((q * logx[:, None] + math.log(rho)) * k[None, :])
        self.independent = None
        self.dependent = base
        if kind == "finite":
            self.dependent[:, self.n - 1:] *= .02
        elif kind == "loglead":
            self.dependent = np.column_stack((base, .5 * logx))
        elif kind == "logfull":
            self.dependent = np.column_stack((base, .5 * logx[:, None] * base))
        elif kind == "log2":
            self.dependent = np.column_stack((base, .5 * logx, .25 * logx**2))
        elif kind in ("endpoint", "endpointlog"):
            self.independent = np.exp(
                (q * logx[:, None] + math.log(rho)) * (k[None, :] + 1))
            if kind == "endpoint":
                self.dependent = np.ones((self.n, 1))
            else:
                self.dependent = np.column_stack((np.ones(self.n), .5 * logx))
        elif kind == "regpower1":
            self.dependent = np.ones((self.n, 1))
        elif kind == "regpower2":
            self.dependent = np.column_stack((np.ones(self.n),
                                              .5 * np.exp(q * logx)))
        elif kind == "reglog":
            self.dependent = np.column_stack((np.ones(self.n), .5 * logx))
        elif kind == "regendpoint":
            self.dependent = np.ones((self.n, 1))
            self.independent = (.5 * np.exp(q * logx))[:, None]
        self.noise = (rho if kind.startswith("reg") else noise) * np.eye(self.n)

    def posterior(self, p):
        ps = np.atleast_1d(p)
        xp = np.exp(ps[:, None] * self.logx[None, :])
        features = xp[:, :, None] * self.dependent[None, :, :]
        if self.independent is not None:
            other = np.broadcast_to(self.independent,
                                    (len(ps), *self.independent.shape))
            features = np.concatenate((features, other), axis=2)
        diagonal = np.broadcast_to(self.noise, (len(ps), self.n, self.n))
        features = np.concatenate((features, diagonal), axis=2)

        # Factor the feature matrix rather than forming a covariance matrix.
        # This preserves accuracy when four levels are tightly clustered.
        _, upper = np.linalg.qr(features.transpose(0, 2, 1), mode="reduced")
        rhs = np.broadcast_to(self.rhs, (len(ps), self.n, 2))
        white = np.linalg.solve(upper.transpose(0, 2, 1), rhs)
        a, b = white[:, :, 0], white[:, :, 1]
        precision = np.sum(a * a, axis=1)
        estimate = np.sum(a * b, axis=1) / precision
        residual = np.sum((b - estimate[:, None] * a)**2, axis=1)
        df = self.n - 1
        sigma = np.sqrt(residual / (df * precision))
        log_density = -np.log(np.abs(upper.diagonal(axis1=1, axis2=2))).sum(axis=1)
        log_density -= .5 * np.log(precision) + .5 * df * np.log(residual)
        return np.column_stack((estimate, sigma, log_density))

    def interpolate(self, p, fallback):
        ps = np.atleast_1d(p)
        if self.kind.startswith("reg") or np.max(np.abs(self.logx)) < 1e-3:
            return fallback
        lx = self.logx
        xp = np.exp(ps[:, None] * lx[None, :])
        if self.kind in ("endpoint", "endpointlog"):
            count = self.n - (3 if self.kind == "endpointlog" else 2)
            powers = self.q * np.arange(1, count + 1)
            regular = np.exp(lx[:, None] * powers[None, :])
            regular = np.broadcast_to(regular, (len(ps), self.n, count))
            columns = [regular, xp[:, :, None]]
            if self.kind == "endpointlog":
                columns.append((xp * lx[None, :])[:, :, None])
            features = np.concatenate(columns, axis=2)
            stable = np.all(np.abs(ps[:, None] - powers[None, :]) > 1e-7, axis=1)
        elif self.kind in ("loglead", "log2", "logfull"):
            columns = []
            if self.kind == "log2":
                columns = [xp, xp * lx, xp * lx**2]
                if self.n == 5:
                    columns.append(xp * np.exp(self.q * lx))
            elif self.kind == "logfull":
                for k in range(2):
                    term = xp * np.exp(k * self.q * lx)
                    columns.extend((term, term * lx))
            else:
                for k in range(self.n - 2):
                    columns.append(xp * np.exp(k * self.q * lx))
                columns.append(xp * lx)
            features = np.stack(columns[:self.n - 1], axis=2)
            stable = np.ones(len(ps), dtype=bool)
        else:
            powers = ps[:, None] + self.q * np.arange(self.n - 1)
            features = np.exp(powers[:, None, :] * lx[None, :, None])
            stable = np.ones(len(ps), dtype=bool)
        matrix = np.concatenate((np.ones((len(ps), self.n, 1)), features), axis=2)
        result = np.array(fallback, copy=True)
        if not np.any(stable):
            return result
        try:
            rhs = np.broadcast_to(self.rhs[:, 1], (np.count_nonzero(stable), self.n))
            coefficients = np.linalg.solve(matrix[stable], rhs)
            proposed = coefficients[:, 0]
            old = result[stable]
            result[stable] = np.where(np.isfinite(proposed), proposed, old)
        except np.linalg.LinAlgError:
            pass
        return result

    def integrate_order(self):
        values = self.posterior(P_GRID)
        maxima = [i for i in range(1, len(P_GRID) - 1)
                  if values[i, 2] > values[i - 1, 2]
                  and values[i, 2] > values[i + 1, 2]]
        maxima = sorted(maxima, key=lambda i: values[i, 2], reverse=True)[:6]
        extra = []
        for i in maxima:
            def objective(p):
                return -self.posterior(p)[0, 2]

            fit = minimize_scalar(
                objective, bounds=(P_GRID[i - 1], P_GRID[i + 1]),
                method="bounded", options={"xatol": 2e-10})
            if not math.isfinite(fit.fun):
                continue
            p, peak = fit.x, -fit.fun
            h = 1e-4
            vals = self.posterior((p - h, p + h))[:, 2]
            curvature = (2 * peak - vals.sum()) / h**2
            if not math.isfinite(curvature) or curvature < 1:
                continue
            h = min(.05, 1 / math.sqrt(curvature))
            for _ in range(3):
                vals = self.posterior((p - h, p + h))[:, 2]
                curvature = max((2 * peak - vals.sum()) / h**2, 1)
                h = min(.06, 1 / math.sqrt(curvature))
            extra.extend(p + h * PEAK_OFFSETS)
        points = np.unique(np.r_[P_GRID, extra])
        points = points[(points >= P_MIN) & (points <= P_MAX)]
        midpoints = .5 * (points[1:] + points[:-1])
        halfwidths = .5 * np.diff(points)
        orders = (midpoints[:, None] + halfwidths[:, None] * NODES).ravel()
        weights = (halfwidths[:, None] * WEIGHTS).ravel()
        values = self.posterior(orders)
        if PROJECT:
            values[:, 0] = self.interpolate(orders, values[:, 0])
        values[:, 2] += np.log(.35 * weights / (P_MAX - P_MIN))
        return values


def normalized_estimate(logx, y, noise, deadline):
    batches = []
    smooth_rhos = np.exp(np.linspace(math.log(.006), math.log(.94), 16))
    residual_rhos = np.exp(np.linspace(math.log(1e-7), math.log(.6), 18))
    extra_rhos = np.exp(np.linspace(math.log(.008), math.log(.92), 12))
    families = [(kind, weight, spacings,
                 residual_rhos if kind.startswith("reg") else smooth_rhos)
                for kind, weight, spacings in FAMILIES]
    families.extend((kind, weight, spacings, extra_rhos)
                    for kind, weight, spacings in EXTRA_FAMILIES)
    for kind, family_weight, spacings, rhos in families:
        logarithmic = kind in ("loglead", "logfull", "log2", "endpointlog", "reglog")
        discrete_multiplier = .1 if logarithmic else .6
        for q, spacing_weight in spacings:
            log_weight = math.log(family_weight * spacing_weight / len(rhos))
            for rho in rhos:
                if time.monotonic() > deadline:
                    return summarize(batches, y[0])
                model = ErrorModel(logx, y, noise, kind, q, rho)
                continuous = model.integrate_order()
                continuous[:, 2] += log_weight
                batches.append(continuous)
                for p, weight in ORDERS:
                    if kind == "endpoint" and q == 2 and abs(p / q - round(p / q)) < 1e-9:
                        continue
                    value = model.posterior(p)
                    if PROJECT:
                        value[:, 0] = model.interpolate(p, value[:, 0])
                    value[:, 2] += log_weight + math.log(weight * discrete_multiplier)
                    batches.append(value)
    return summarize(batches, y[0])


def summarize(batches, fallback):
    if not batches:
        return float(fallback)
    values = np.concatenate(batches)
    good = np.all(np.isfinite(values), axis=1)
    values = values[good]
    if not len(values):
        return float(fallback)
    peak = np.max(values[:, 2])
    values = values[values[:, 2] > peak - 45]
    indices = np.argsort(values[:, 0])
    values = values[indices]
    weights = np.exp(values[:, 2] - peak)
    cumulative = np.cumsum(weights)
    index = min(len(values) - 1, np.searchsorted(cumulative, .5 * cumulative[-1]))
    return float(values[index, 0])


def resolved_simple_model(logx, y, noise, anchor, scale):
    n = len(y)
    tolerance = max(1e-14, 6 * noise)
    candidates = []

    def consider(features, nonlinear=False, derivative=None):
        matrix = np.column_stack((np.ones(n), features))
        coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=2e-14)
        if rank < matrix.shape[1]:
            return None
        residual = matrix @ coefficients - y
        if np.max(np.abs(residual)) > tolerance:
            return None
        jacobian = matrix
        if nonlinear:
            if derivative is None:
                derivative = coefficients[1] * features[:, 0] * logx
            jacobian = np.column_stack((matrix, derivative))
            singular = np.linalg.svd(jacobian, compute_uv=False)
            if singular[-1] <= 2e-13 * singular[0]:
                return None
        weights = np.linalg.pinv(jacobian, rcond=2e-14)[0]
        uncertainty = tolerance * np.linalg.norm(weights)
        limit = anchor + scale * coefficients[0]
        if uncertainty * scale > 2e-9 * max(1., abs(limit)):
            return None
        candidates.append((matrix.shape[1] + int(nonlinear),
                           float(coefficients[0]), uncertainty))
        return coefficients

    for p, _ in ORDERS:
        for q in (1., 2.):
            for k in range(1, n - 1):
                powers = p + q * np.arange(k)
                consider(np.exp(logx[:, None] * powers[None, :]))
        xp = np.exp(p * logx)
        consider(np.column_stack((xp, xp * logx)))
        if n == 5:
            for q in (1., 2.):
                consider(np.column_stack((xp, xp * logx, np.exp((p + q) * logx))))
                if abs(p - q) > 1e-8 and abs(p - 2 * q) > 1e-8:
                    consider(np.column_stack((xp, np.exp(q * logx),
                                              np.exp(2 * q * logx))))

    differences = np.diff(y)
    if np.all(differences > 0) or np.all(differences < 0):
        def fit_power(p):
            f = np.exp(p * logx)
            a = np.column_stack((np.ones(n), f))
            c = np.linalg.lstsq(a, y, rcond=2e-14)[0]
            return a @ c - y, f, c

        def objective(p):
            residual, _, _ = fit_power(p)
            return residual @ residual

        grid = np.linspace(.005, 12., 50)
        costs = np.array([objective(p) for p in grid])
        j = int(np.argmin(costs))
        left, right = max(0, j - 1), min(len(grid) - 1, j + 1)
        if left < right:
            fit = minimize_scalar(objective, bounds=(grid[left], grid[right]),
                                  method="bounded", options={"xatol": 2e-14})
            p = fit.x
            for _ in range(5):
                residual, f, c = fit_power(p)
                matrix = np.column_stack((np.ones(n), f))
                derivative = c[1] * f * logx
                derivative -= matrix @ np.linalg.lstsq(matrix, derivative, rcond=2e-14)[0]
                norm = derivative @ derivative
                if norm <= 1e-30:
                    break
                delta = float(residual @ derivative / norm)
                if not math.isfinite(delta) or not .001 < p - delta < 14:
                    break
                p -= delta
            consider(np.exp(p * logx)[:, None], nonlinear=True)

    if n == 5:
        specifications = (("series", 1.), ("series", 2.), ("log", 1.),
                          ("endpoint", 1.), ("endpoint", 2.))
        grid = np.linspace(.005, 10., 56)
        for kind, q in specifications:
            def fit_compact(p):
                xp = np.exp(p * logx)
                if kind == "log":
                    features = np.column_stack((xp, xp * logx))
                elif kind == "endpoint":
                    features = np.column_stack((xp, np.exp(q * logx)))
                else:
                    features = np.column_stack((xp, xp * np.exp(q * logx)))
                matrix = np.column_stack((np.ones(n), features))
                c = np.linalg.lstsq(matrix, y, rcond=2e-14)[0]
                residual = matrix @ c - y
                if kind == "endpoint":
                    derivative = c[1] * xp * logx
                else:
                    derivative = (features @ c[1:]) * logx
                return residual, features, matrix, derivative

            def compact_objective(p):
                residual, _, _, _ = fit_compact(p)
                return residual @ residual

            costs = np.array([compact_objective(p) for p in grid])
            minima = [j for j in range(1, len(grid) - 1)
                      if costs[j] < costs[j - 1] and costs[j] < costs[j + 1]]
            if costs[0] < costs[1]:
                minima.append(0)
            if costs[-1] < costs[-2]:
                minima.append(len(grid) - 1)
            for j in sorted(minima, key=lambda j: costs[j])[:3]:
                fit = minimize_scalar(
                    compact_objective,
                    bounds=(grid[max(0, j - 1)], grid[min(len(grid) - 1, j + 1)]),
                    method="bounded", options={"xatol": 2e-14})
                p = fit.x
                for _ in range(5):
                    residual, _, matrix, derivative = fit_compact(p)
                    projected = derivative - matrix @ np.linalg.lstsq(
                        matrix, derivative, rcond=2e-14)[0]
                    norm = projected @ projected
                    if norm <= 1e-30:
                        break
                    delta = float(residual @ projected / norm)
                    if not math.isfinite(delta) or not .001 < p - delta < 14:
                        break
                    p -= delta
                _, features, _, derivative = fit_compact(p)
                consider(features, nonlinear=True, derivative=derivative)

    if not candidates:
        return None
    complexity = min(c[0] for c in candidates)
    candidates = [c for c in candidates if c[0] == complexity]
    centers = [c[1] for c in candidates]
    spread = max(centers) - min(centers)
    allowance = max(1e-11, 20 * max(c[2] for c in candidates))
    if spread > allowance:
        return None
    return float(np.median(centers))


def estimate(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    anchor = float(y[0])
    scale = float(np.max(y) - np.min(y))
    if scale == 0:
        return anchor
    if not math.isfinite(scale):
        scale = float(np.max(np.abs(y)))
        normalized = y / scale
        anchor = 0.
    else:
        normalized = (y - anchor) / scale
    ratio = x / x[-1]
    logx = np.empty_like(x)
    close = ratio > .5
    logx[close] = np.log1p((x[close] - x[-1]) / x[-1])
    ordinary = (~close) & (ratio > 0)
    logx[ordinary] = np.log(ratio[ordinary])
    remote = (~close) & (~ordinary)
    logx[remote] = np.log(x[remote]) - math.log(float(x[-1]))
    noise = max(2e-15, 2e-16 * abs(anchor) / scale)
    with np.errstate(all="ignore"):
        value = resolved_simple_model(logx, normalized, noise, anchor, scale)
        if value is None:
            value = normalized_estimate(logx, normalized, noise, time.monotonic() + 43)
    result = anchor + scale * value
    return float(result) if math.isfinite(result) else float(y[0])
