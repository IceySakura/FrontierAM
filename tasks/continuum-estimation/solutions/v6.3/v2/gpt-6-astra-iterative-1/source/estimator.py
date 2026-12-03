"""Small-sample extrapolation using asymptotic-series model evidence."""

import json
import math
import os
import signal
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar, brentq
from scipy.special import logsumexp, gammaln
from rational import components as rational_components
from calculations import verified as verified_calculation
from two_power import components as two_power_components


RATIOS = np.array([0.0001, 0.001, 0.005, 0.015, 0.04, 0.09,
                   0.18, 0.32, 0.52, 0.75, 0.94])
RATIO_PRIOR = np.array([0.025, 0.035, 0.05, 0.07, 0.10, 0.13,
                        0.17, 0.17, 0.13, 0.08, 0.04])
RATIO_PRIOR /= RATIO_PRIOR.sum()
MIN_ORDER = .03
ORDERS = np.array([1., 2., 3., 4., 5., 6., 8.])
ORDER_PRIOR = np.array([.335, .30, .06, .25, .02, .025, .01])
FAMILIES = [
    ("power", 1., .45),
    ("power", 2., .20),
    ("series", 1., .10),
    ("log", 1., .10),
    ("log", 2., .045),
    ("logfull", 1., .045),
    ("quad", 2., .035),
    ("quad", 4., .025),
    ("quadlog", 2., .06),
    ("quadlog", 4., .03),
]
FAMILY_TOTAL = sum(row[2] for row in FAMILIES)
FAMILIES = [(kind, gap, prior/FAMILY_TOTAL) for kind, gap, prior in FAMILIES]


class SearchDeadline(Exception):
    pass


def basis(x, p, kind, gap, count=16, with_logs=False):
    if kind == "power":
        offsets = np.arange(count) * gap
        powers = p + offsets
        logs = np.zeros(count)
        decay = np.arange(count, dtype=float)
    elif kind == "series":
        offsets = np.r_[0., 1., np.arange(2., 2. * (count-1), 2.)]
        powers = p + offsets
        logs = np.zeros(count)
        decay = offsets
    elif kind == "log":
        offsets = np.r_[0., 0., np.arange(1., count-1) * gap]
        powers = p + offsets
        logs = np.zeros(count)
        logs[1] = 1.
        decay = np.r_[0., 0., np.arange(1., count-1)]
    elif kind == "logfull":
        offsets = np.arange(count) // 2 * gap
        powers = p + offsets
        logs = np.arange(count) % 2
        decay = np.arange(count) // 2
    elif kind == "quadlog":
        powers = np.r_[p, p, gap + 2.*np.arange(count-2)]
        logs = np.r_[0., 1., np.zeros(count-2)]
        order = np.lexsort((logs, powers))
        powers, logs = powers[order], logs[order]
        decay = (powers-powers[0])/2.
    else:
        powers = np.sort(np.r_[p, gap + 2. * np.arange(count-1)])
        logs = np.zeros(count)
        decay = (powers-powers[0])/2.
    b = np.exp(np.outer(np.log(x), powers))
    if np.any(logs):
        b *= np.where(logs[None, :] > 0, np.log(x)[:, None]-2., 1.)
    return (b, decay, logs) if with_logs else (b, decay)


class Model:
    def __init__(self, x, y, noise, kind, gap, deadline=None):
        self.x = x
        self.y = y
        self.noise = noise
        self.kind = kind
        self.gap = gap
        self.m = len(x) - 1
        self.cache = {}
        self.coefficients = {}
        self.roots = []
        self.deadline = deadline
        # Normalizing levels shifts logarithms and correlates their coefficients.
        log_scale = 2. if kind == "quadlog" else gap
        self.log_offsets = 2.-np.clip(-np.log(RATIOS)/log_scale, .5, 4.)

    def evaluate(self, p):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise SearchDeadline()
        p = float(p)
        if p in self.cache:
            return self.cache[p]
        if self.kind.startswith("quad") and p >= self.gap and abs((p-self.gap)/2-round((p-self.gap)/2)) < 1e-9:
            result = (np.full(len(RATIOS), -1e200), np.zeros(len(RATIOS)), np.ones(len(RATIOS)))
            self.cache[p] = result
            self.coefficients[p] = None
            return result
        m = self.m
        b, decay, logs = basis(self.x, p, self.kind, self.gap, with_logs=True)
        a = np.column_stack((np.ones(m+1), b[:, :m]))
        try:
            sign, logdet_a = np.linalg.slogdet(a)
            if sign == 0:
                raise np.linalg.LinAlgError()
            if self.kind.startswith("quad") and np.linalg.cond(a) > 1e12:
                raise np.linalg.LinAlgError()
            inverse = np.linalg.inv(a)
            c = inverse @ self.y
            self.coefficients[p] = c
            z = inverse @ b
            # The leading columns are exactly the interpolation basis. Setting
            # these entries explicitly avoids cancellation for clustered levels.
            z[:, :m] = np.vstack((np.zeros(m), np.eye(m)))
            variance = RATIOS[:, None] ** (2. * decay[None, :])
            if np.any(logs):
                transformed = np.broadcast_to(z, (len(RATIOS), *z.shape)).copy()
                for column in np.flatnonzero(logs):
                    transformed[:, :, column] += self.log_offsets[:, None]*z[:, column-1]
                v = (transformed*variance[:, None, :]) @ np.swapaxes(transformed, 1, 2)
            else:
                v = (z[None, :, :] * variance[:, None, :]) @ z.T
            v += self.noise ** 2 * (inverse @ inverse.T)[None, :, :]
            cov = v[:, 1:, 1:]
            sgn, logdet = np.linalg.slogdet(cov)
            w = np.linalg.solve(cov, np.broadcast_to(c[1:], (len(RATIOS), m)))
            raw_rss = w @ c[1:]
            rss = np.maximum(1e-300, raw_rss)
            means = c[0] - np.einsum("ri,ri->r", v[:, 0, 1:], w)
            reduction = np.einsum("ri,ri->r", v[:, 0, 1:],
                                  np.linalg.solve(cov, v[:, 1:, 0]))
            cond = np.maximum(self.noise**2, v[:, 0, 0] - reduction)
            widths = np.sqrt(cond * rss / m)
            loglike = -logdet_a - .5 * logdet - .5 * m * np.log(rss)
            loglike[(sgn <= 0) | (raw_rss <= 0) | ~np.isfinite(loglike) |
                    ~np.isfinite(means) | ~np.isfinite(widths)] = -1e200
            result = loglike, means, widths
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            self.coefficients[p] = None
            result = (np.full(len(RATIOS), -1e200), np.zeros(len(RATIOS)),
                      np.ones(len(RATIOS)))
        self.cache[p] = result
        return result

    def evidence(self, p):
        return logsumexp(self.evaluate(p)[0] + np.log(RATIO_PRIOR)) - .16 * p

    def finite(self, p, nonlinear=False):
        m = self.m
        k = m-1 if nonlinear else m
        b, decay, logs = basis(self.x, p, self.kind, self.gap, with_logs=True)
        a = np.column_stack((np.ones(m+1), b[:, :k]))
        try:
            c, _, rank, singular = np.linalg.lstsq(a, self.y, rcond=None)
            if rank < k+1 or singular[-1] < 1e-12*singular[0]:
                raise np.linalg.LinAlgError()
            if np.max(np.abs(a@c-self.y)) > max(1e-8, self.noise*100):
                raise np.linalg.LinAlgError()
            if nonlinear:
                db = b[:, :k]*np.log(self.x)[:, None]
                if self.kind.startswith("quad"):
                    plus = basis(self.x, p+1e-5, self.kind, self.gap)[0][:, :k]
                    minus = basis(self.x, p-1e-5, self.kind, self.gap)[0][:, :k]
                    db = (plus-minus)/2e-5
                jac = np.column_stack((a, db@c[1:]))
            else:
                jac = a
            sign, determinant = np.linalg.slogdet(jac)
            if sign == 0 or np.linalg.cond(jac) > 1e13:
                raise np.linalg.LinAlgError()
            influence = np.linalg.inv(jac)[0]
            variance = RATIOS[:, None]**(2*decay[None, :k])
            transformed = np.broadcast_to(c[1:], (len(RATIOS), k)).copy()
            for column in np.flatnonzero(logs[:k]):
                transformed[:, column-1] -= self.log_offsets*transformed[:, column]
            rss = np.maximum(1e-300, np.sum(transformed**2/variance, axis=1))
            loglike = (-determinant-.5*np.log(variance).sum(axis=1) -
                       .5*k*np.log(rss) + gammaln(k/2)-gammaln(m/2) +
                       .5*(m-k)*math.log(math.pi))
            means = np.full(len(RATIOS), c[0])
            widths = np.full(len(RATIOS), self.noise*np.linalg.norm(influence))
            return loglike, means, widths
        except (ValueError, np.linalg.LinAlgError):
            return np.full(len(RATIOS), -1e200), np.zeros(len(RATIOS)), np.ones(len(RATIOS))


def continuous_nodes(model, lower, upper):
    grid = np.linspace(lower, upper, 69)
    vals = np.array([model.evidence(p) for p in grid])
    additions = []
    roots = []
    def last_coefficient(p):
        model.evaluate(p)
        c = model.coefficients[float(p)]
        return float(c[-1]) if c is not None else float("nan")
    coefficients = [last_coefficient(p) for p in grid]
    for i in range(len(grid)-1):
        if not coefficients[i]*coefficients[i+1] < 0:
            continue
        try:
            root = brentq(last_coefficient, grid[i], grid[i+1], xtol=2e-13)
            c = model.coefficients[root]
            if c is None or abs(c[-1]) > 1e-5*max(1., np.linalg.norm(c[:-1])):
                continue
            if model.evidence(root) < np.max(vals)-20:
                continue
            roots.append(root)
        except (ValueError, np.linalg.LinAlgError):
            pass
    model.roots = roots.copy()
    for i in range(1, len(grid)-1):
        if vals[i] < vals[i-1] or vals[i] < vals[i+1]:
            continue
        if vals[i] < np.max(vals) - 16:
            continue
        fit = minimize_scalar(lambda p: -model.evidence(p),
                              bounds=(grid[i-1], grid[i+1]), method="bounded",
                              options={"xatol": 2e-11, "maxiter": 60})
        peak = fit.x
        roots.append(peak)
    for peak in roots:
        offsets = np.geomspace(2e-10, .09, 54)
        additions.extend(np.r_[peak-offsets, peak, peak+offsets])
    nodes = np.unique(np.r_[grid, additions])
    nodes = nodes[(nodes >= lower) & (nodes <= upper)]
    weights = np.r_[nodes[1]-nodes[0], nodes[2:]-nodes[:-2],
                    nodes[-1]-nodes[-2]] * .5
    weights *= np.exp(-.16*nodes)
    weights /= (math.exp(-.16*lower)-math.exp(-.16*upper))/.16
    return nodes, weights


def verified_sparse(x, y, noise):
    n = len(x)
    tolerance = max(4e-14, 8*noise)
    candidates = []
    lx = np.log(x)

    def fit(powers, logs=None, extra=0):
        b = np.exp(np.outer(lx, powers))
        if logs is not None:
            b *= np.where(np.array(logs)[None, :] > 0, lx[:, None], 1.)
        a = np.column_stack((np.ones(n), b))
        c, _, _, s = np.linalg.lstsq(a, y, rcond=None)
        residual = np.max(np.abs(a@c-y))
        stable = s[-1] > 1e-10*s[0]
        if extra:
            jac = np.column_stack((a, (b*lx[:, None])@c[1:]))
            stable = stable and np.linalg.cond(jac) < 1e12
        if residual < tolerance and stable:
            candidates.append((len(powers)+extra, residual, c[0]))
        return residual

    for p in ORDERS:
        for q in (1., 2.):
            for k in range(1, n-1):
                fit(p+q*np.arange(k))
        fit([p, p], [0, 1])
        if n == 5:
            fit([p, p, p+1], [0, 1, 0])
            fit([p, p, p+2], [0, 1, 0])

    def free_model(offsets):
        k = len(offsets)
        # Use widely separated observations for the scalar root, then verify
        # every observation, including at least one not used by that root.
        subset = np.rint(np.linspace(0, n-1, k+2)).astype(int)
        xs, ys = lx[subset], y[subset]
        def residual(p):
            b = np.column_stack((np.ones(k+2),
                                 np.exp(np.outer(xs, p+offsets))))
            u, _, _ = np.linalg.svd(b, full_matrices=True)
            return float(u[:, -1]@ys)
        grid = np.linspace(.02, 12., 150)
        vals = [residual(p) for p in grid]
        for i in range(len(grid)-1):
            if vals[i]*vals[i+1] >= 0:
                continue
            try:
                p = brentq(residual, grid[i], grid[i+1], xtol=2e-14)
                fit(p+offsets, extra=1)
            except (ValueError, np.linalg.LinAlgError):
                pass

    free_model(np.array([0.]))
    if n >= 5:
        free_model(np.array([0., 1.]))
        free_model(np.array([0., 2.]))
    if not candidates:
        return None
    candidates.sort()
    return float(candidates[0][2])


def select_estimate(means, widths, logweights, floor=1e-14):
    logweights = np.asarray(logweights)
    weights = np.exp(logweights-logsumexp(logweights))
    keep = weights > 1e-10
    if np.count_nonzero(keep) > 50000:
        keep = np.argpartition(weights, -50000)[-50000:]
    means = np.asarray(means)[keep]
    widths = np.asarray(widths)[keep]
    weights = weights[keep]
    weights /= weights.sum()
    widths = np.maximum(floor, .65 * widths)
    # The evaluation measures logarithmic error. Its Bayes action is generally
    # near a well-supported mode, rather than the mean of incompatible limits.
    def objective(z):
        return .5 * np.dot(weights, np.log((z-means)**2 + widths**2))
    top = np.argsort(weights)[-80:]
    options = means[top].tolist()
    options += [float(np.dot(weights, means))]
    scores = np.array([objective(z) for z in options])
    for index in np.argsort(scores)[:8]:
        z = options[index]
        for _ in range(60):
            w = weights / ((z-means)**2 + widths**2)
            new = float(np.dot(w, means)/w.sum())
            if abs(new-z) < 1e-13 * max(1., abs(z)):
                break
            z = new
        options.append(z)
    return min(options, key=objective), weights, means, widths


def order_integral(model, prior=1., finite=True):
    nodes, weights = continuous_nodes(model, MIN_ORDER, 6.)
    ps = list(nodes)
    pws = list(.45 * weights)
    values = [model.evaluate(p) for p in nodes]
    mus = np.array([v[1] for v in values])
    changes = np.abs(mus[1:]-mus[:-1])
    zero = np.zeros((1, len(RATIOS)))
    delta = np.maximum(np.r_[changes, zero], np.r_[zero, changes])
    integrated_widths = np.sqrt(np.array([v[2] for v in values])**2 +
                                (.25*delta)**2)
    for p, w in zip(ORDERS, ORDER_PRIOR):
        ps.append(p)
        pws.append(.55*w)
    means, widths, logs, labels = [], [], [], []
    for index, (p, pw) in enumerate(zip(ps, pws)):
        loglike, mu, sd = model.evaluate(p)
        if index < len(nodes):
            sd = integrated_widths[index]
        lw = loglike + np.log(RATIO_PRIOR) + math.log(pw*prior*(.9 if finite else 1.))
        means.extend(mu)
        widths.extend(sd)
        logs.extend(lw)
        labels.extend([(model.kind, model.gap, p, r) for r in RATIOS])
    if finite:
        normalizer = (math.exp(-.16*MIN_ORDER)-math.exp(-.16*6.))/.16
        candidates = [(p, .55*w, False) for p,w in zip(ORDERS, ORDER_PRIOR)]
        candidates += [(p, .45*math.exp(-.16*p)/normalizer, True) for p in model.roots]
        for p, pw, nonlinear in candidates:
            loglike, mu, sd = model.finite(p, nonlinear)
            means.extend(mu)
            widths.extend(sd)
            logs.extend(loglike+np.log(RATIO_PRIOR)+math.log(prior*.1*pw))
            labels.extend([("finite-"+model.kind, model.gap, p, r) for r in RATIOS])
    return np.array(means), np.array(widths), np.array(logs), labels


def free_spacing(x, y, noise, deadline=None):
    nodes = np.array([.35, .5, .65, .8, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.4, 2.8, 3.4, 4.])
    weights = np.r_[nodes[1]-nodes[0], nodes[2:]-nodes[:-2],
                    nodes[-1]-nodes[-2]]*.5
    weights *= np.exp(-nodes/2.)
    weights /= 2*(math.exp(-nodes[0]/2.)-math.exp(-nodes[-1]/2.))
    means, widths, logs, labels = [], [], [], []
    for q, w in zip(nodes, weights):
        model = Model(x, y, noise, "power", q, deadline)
        mu, sd, lw, ls = order_integral(model, finite=False)
        means.extend(mu)
        widths.extend(sd)
        logs.extend(lw+math.log(w*.15))
        labels.extend([("freegap", g, p, r) for _,g,p,r in ls])
    return means, widths, logs, labels


def estimate(x, y, diagnostics=False):
    deadline = time.monotonic()+35.
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    base = y[0]
    differences = y.astype(np.longdouble)-np.longdouble(base)
    scale = np.max(differences)-np.min(differences)
    if not np.isfinite(scale):
        return (float(base), []) if diagnostics else float(base)
    if scale <= 2e-15 * max(1., float(np.max(np.abs(y)))):
        return (float(base), []) if diagnostics else float(base)
    x /= x[-1]
    yn = np.asarray(differences/scale, dtype=float)
    noise = max(2e-15, float(5e-16 * max(1., float(np.max(np.abs(y)))) / scale))
    precision = max(1e-14, float(1e-12*max(1., abs(base))/scale))
    sparse = verified_sparse(x, yn, noise)
    if sparse is None:
        try:
            sparse = verified_calculation(x, yn, noise, precision)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            pass
    if sparse is not None:
        result = float(np.longdouble(base)+scale*sparse)
        if math.isfinite(result):
            if diagnostics == "full":
                return result, (np.array([sparse]), np.array([noise]),
                                np.array([0.]), [("verified", 1., 0., 1.)])
            if diagnostics:
                return result, ([("verified", 1., 1.)],
                                [(("verified", 1., 0., 1.), 1., sparse, noise)])
            return result
    all_means, all_widths, all_weights, labels = [], [], [], []
    family_rows = []
    try:
        for kind, gap, prior in FAMILIES:
            model = Model(x, yn, noise, kind, gap, deadline)
            means, widths, lw, ls = order_integral(model, prior*(.85 if len(x)==5 else 1.))
            all_means.extend(means)
            all_widths.extend(widths)
            all_weights.extend(lw)
            labels.extend(ls)
            family_rows.append((kind, gap, logsumexp(lw)))
        if len(x) == 5:
            means, widths, lw, ls = free_spacing(x, yn, noise, deadline)
            all_means.extend(means)
            all_widths.extend(widths)
            all_weights.extend(lw)
            labels.extend(ls)
            family_rows.append(("freegap", 0., logsumexp(lw)))
    except SearchDeadline:
        if not all_means:
            return (float(base), []) if diagnostics else float(base)
    all_weights = [w+math.log(.9) for w in all_weights]
    family_rows = [(k, q, w+math.log(.9)) for k,q,w in family_rows]
    means, widths, lw, ls = rational_components(x, yn, noise, ORDERS, ORDER_PRIOR,
                                              RATIOS, RATIO_PRIOR)
    all_means.extend(means)
    all_widths.extend(widths)
    all_weights.extend(lw)
    labels.extend(ls)
    family_rows.append(("rational", 0., logsumexp(lw) if len(lw) else -math.inf))
    if len(x) == 5 and time.monotonic() < deadline:
        all_weights = [w+math.log(.95) for w in all_weights]
        family_rows = [(k, q, w+math.log(.95)) for k,q,w in family_rows]
        means, widths, lw, ls = two_power_components(x, yn, noise, RATIOS, RATIO_PRIOR,
                                                    MIN_ORDER)
        all_means.extend(means)
        all_widths.extend(widths)
        all_weights.extend(lw)
        labels.extend(ls)
        family_rows.append(("two-power", 0., logsumexp(lw) if len(lw) else -math.inf))
    floor = precision
    z, weights, means, widths = select_estimate(all_means, all_widths, all_weights, floor)
    if not math.isfinite(z) or abs(z) > 1e6:
        z = 0.
    result = float(np.longdouble(base)+scale*z)
    if not math.isfinite(result):
        result = float(base)
    if diagnostics == "full":
        return result, (np.array(all_means), np.array(all_widths),
                        np.array(all_weights), labels)
    if diagnostics:
        logs = np.array(all_weights)
        ws = np.exp(logs-logsumexp(logs))
        rows = [(labels[i], ws[i], all_means[i], all_widths[i])
                for i in np.argsort(ws)[-20:][::-1]]
        ftotal = logsumexp([row[2] for row in family_rows])
        return result, ([(k, q, math.exp(v-ftotal)) for k,q,v in family_rows], rows)
    return result


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    with open(input_path, encoding="utf-8") as stream:
        data = json.load(stream)
    def time_limit(signum, frame):
        raise TimeoutError("computation time limit")
    signal.signal(signal.SIGALRM, time_limit)
    signal.alarm(50)
    try:
        with np.errstate(all="ignore"):
            result = estimate(data["x"], data["y"])
    except Exception:
        # Numerical degeneracies must still produce a finite estimate.
        result = float(data["y"][min(range(len(data["x"])), key=data["x"].__getitem__)])
    finally:
        signal.alarm(0)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as stream:
        json.dump({"estimate": result}, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
