"""Limit estimation from a short sequence of positive discretization levels."""

import itertools
import json
import math
import signal
import sys
import time
from pathlib import Path

START = time.monotonic()

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from quadrature import em_shape
from sparse import add_sparse
from structured import add_structured
from tails import slow, sumtail
from templates import add_templates


def categorical(values, weights):
    w = np.asarray(weights, dtype=float)
    return np.asarray(values, dtype=float), w / w.sum()


def grid(*rules):
    coords = np.meshgrid(*(r[0] for r in rules), indexing="ij")
    weights = np.meshgrid(*(r[1] for r in rules), indexing="ij")
    return (*[u.ravel() for u in coords], np.prod(weights, axis=0).ravel())


def logrule(lo, hi, n, center, sd, anchors=()):
    lo, hi, ctr = np.log([lo, hi, center])
    edges = np.linspace(lo, hi, n + 1)
    if len(anchors):
        k = np.log(np.asarray(anchors))
        k = k[(lo < k) & (k < hi)]
        edges = np.sort(np.concatenate([edges, k]))
    d = np.diff(edges)
    m = edges[:-1] + 0.5 * d
    good = d > 0
    return categorical(np.exp(m[good]), (d * np.exp(-0.5 * ((m - ctr) / sd) ** 2))[good])


STANDARD_P = categorical(
    [0.25, 1/3, 0.5, 2/3, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8],
    [0.1, 0.25, 1.5, 0.4, 0.35, 10.0, 0.2, 1.5, .2, 10.0, .55, 1.3, 7., .35, 1., .45],
)
RADII = logrule(0.003, 1.43, 16, 0.43, 1.17)
STEPS = categorical([0.4, 0.5, 0.7, 1., 1.35, 1.65, 2., 2.45, 3.], [1, 3, 2, 9, 2, 2, 7, 1.5, 1])
NUMERICAL_ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)
MODEL_WEIGHTS = {
    "mixed": .65,
    "flat": 1.52,
    "endpoint": .86,
    "endpoint_log": .93,
    "warped": 1.06,
    "exact_one_free": .78,
    "exact_two_free": .58,
    "exact_shifted_series": .74,
}


class Deadline(Exception):
    """Stop the estimator before a pathological fit consumes the case budget."""


def _timed_out(_signal, _frame):
    raise Deadline


def obslog(x):
    out = np.log(x) - math.log(x[-1])
    nearby = x > 0.125 * x[-1]
    out[nearby] = np.log1p((x[nearby] - x[-1]) / x[-1])
    out[-1] = 0.
    return out


def secant(g, p):
    return np.exp(g[1:] * p) * (-np.expm1(np.diff(g) * (-p)))


def effective_orders(g, y):
    """Solve the shape equation for a single power on observation triples."""
    n = len(g)
    solved = []
    for i, j, k in itertools.combinations(range(n), 3):
        dy1, dy2 = y[j] - y[i], y[k] - y[j]
        if not dy1 or not dy2 or (dy1 > 0) != (dy2 > 0):
            continue
        goal = math.log(abs(dy2)) - math.log(abs(dy1))
        a, b = g[j] - g[i], g[k] - g[j]
        if min(a, b) <= 0:
            continue

        def f(p):
            return (b * p + math.log(-math.expm1(-b * p))
                    - math.log(-math.expm1(-a * p)) - goal)

        if f(0.045) < 0 < f(20.):
            solved.append((i, j, k, brentq(f, 0.045, 20., xtol=1e-12)))
    return solved


def p_rule(orders, n, lo=0.12, hi=10., discrete=0.57):
    anchors = []
    for _, _, _, p in orders:
        for d in [-.055, -.014, -.0035, -.00065, 0., .00065, .0035, .014, .055]:
            anchors.append(p * (1.+d))
    p, w = logrule(lo, hi, n, 1.35, 0.83, anchors)
    d, a = STANDARD_P
    active = (lo <= d) & (d <= hi)
    a = a[active]
    return np.r_[p, d[active]], np.r_[(1.-discrete)*w, discrete*a/a.sum()]


class Posterior:
    """Marginalize linear corrections and an unknown common amplitude."""

    def __init__(self, g, y, noise):
        self.g = g
        self.y = y
        self.n = len(g)
        self.d = self.n - 1
        self.noise = noise
        self.nrows = np.zeros((self.n, self.n))
        self.nrows[0, :] = -noise
        self.nrows[1:, :self.d] = np.eye(self.d) * noise
        self.pieces = []

    def powers(self, p):
        pg = p[:, :, None] * self.g
        f = np.exp(pg)
        f[:, :, :-1] = f[:, :, 1:]  # Store first differences, then -f at x[0].
        f[:, :, :-1] *= -np.expm1(pg[:, :, :1]-pg[:, :, 1:])
        f[:, :, -1] = -np.exp(pg[:, :, 0])
        return f

    def logpowers(self, p, order):
        pg = p[:, :, None] * self.g
        gl = self.g**order
        f = np.exp(pg[:, :, 1:]) * (
            (gl[1:] - gl[0]) - gl[0] * np.expm1(pg[:, :, :1]-pg[:, :, 1:]))
        return np.concatenate([f, -(np.exp(pg[:, :, :1])*gl[0])], axis=-1)

    def add(self, f, w, name):
        # QR of the feature factors avoids squaring their condition number.
        for s in range(0, len(f), 4096):
            fs = f[s:s+4096]
            a = np.empty((len(fs), fs.shape[1]+self.n, self.n))
            a[:, :fs.shape[1], :] = fs
            a[:, fs.shape[1]:, :] = self.nrows
            r = np.linalg.qr(a, mode="r")
            v = np.empty((len(r), self.d))
            ld = np.zeros(len(r))
            for j in range(self.d):
                v[:, j] = (self.y[j+1] - np.sum(r[:, :j, j] * v[:, :j], axis=1)) / r[:, j, j]
                ld += np.log(abs(r[:, j, j]))
            a_hat = np.linalg.norm(v, axis=1)
            m = np.sum(r[:, :self.d, -1] * v, axis=1)
            b = abs(r[:, -1, -1]) * a_hat
            lw = np.log(w[s:s+4096]) - ld - self.d * np.log(a_hat)
            ok = np.isfinite(lw) & np.isfinite(m) & np.isfinite(b) & (b > 0)
            if np.any(ok):
                self.pieces.append((name, m[ok], b[ok], lw[ok]))

    def series(self, orders, mass=0.55):
        p, k, a, w = grid(p_rule(orders, 120), STEPS, RADII)
        j = np.arange(14)
        f = self.powers(p[:, None] + k[:, None]*j)
        f *= (a[:, None]**j * np.exp(-0.025*j**2))[..., None]
        self.add(f, mass*w, "series")

    def mixed(self, orders, mass=0.26):
        # Endpoint singularities often coexist with an even-power error series.
        p, a, b, mode, w = grid(
            p_rule(orders, 108, lo=.16, hi=6., discrete=.27),
            RADII,
            categorical([.035, .15, .5, 1.6, 5.5], [.11, .20, .35, .26, .08]),
            categorical([0, 1, 2], [.68, .14, .18]),
        )
        j = np.arange(11)
        q = 2. + 2.*j + (mode == 2)[:, None]*(-1.)
        h = self.powers(np.c_[p, q])
        scales = a[:, None]**j * np.exp(-0.050*j**2)
        h[:, 1:, :] *= (b[:, None]*scales)[..., None]
        f = self.powers(p[:, None] + np.arange(1, 6))
        f *= (((mode == 1)*.40)[:, None] * a[:, None]**np.arange(1, 6))[..., None]
        self.add(np.concatenate([h, f], axis=1), mass*w, "mixed")

    def logs(self, orders, mass=0.16):
        p, a, b, k, w = grid(
            p_rule(orders, 97, lo=.2, hi=6., discrete=.47),
            RADII,
            categorical([.045, .15, .40, .95], [1., 2., 2., .75]),
            categorical([1., 2.], [3, 2]),
        )
        j = np.arange(11)
        f = self.powers(p[:, None] + k[:, None]*j)
        f *= (a[:, None]**j * np.exp(-.035*j*j))[..., None]
        lp = p[:, None] + k[:, None]*np.arange(3)
        fl = self.logpowers(lp, 1) * (b[:, None] * a[:, None]**np.arange(3))[..., None]
        fl2 = self.logpowers(p[:, None], 2) * (.27*b*b)[:, None, None]
        self.add(np.concatenate([f, fl, fl2], axis=1), mass*w, "log")

    def flat(self, mass=.03):
        b, c, r, w = grid(
            logrule(.35, 17., 100, 2., .95),
            categorical([.5, 1., 2.], [1., 3., 1.]),
            RADII,
        )
        q = -b[:, None] * np.expm1(np.minimum(700., -c[:, None]*self.g))
        j = np.arange(11)
        lg = q[:, None, :] + j[None, :, None]*self.g
        # Here the whole signal is flatter than any power.
        v = np.exp(lg)
        f = np.concatenate([v[:, :, 1:]-v[:, :, :1], -v[:, :, :1]], axis=-1)
        f *= (r[:, None]**j * np.exp(-.035*j*j))[..., None]
        self.add(f, mass*w, "flat")

    def arrays(self, weights=None):
        kept = [(m, a, lw) if weights is None else (m, a, lw+math.log(weights.get(name, 1.)))
                for name, m, a, lw in self.pieces if weights is None or weights.get(name, 1.) > 0.]
        m, a, lw = [np.concatenate(c) for c in zip(*kept)]
        keep = lw > np.max(lw) - 26.
        return m[keep], a[keep], lw[keep]


def condense(m, a, w, budget=14000):
    """Stratify the light components without changing their total mass."""
    if len(w) <= budget:
        return m, a, w
    heavy = w >= .95/budget
    lo = np.nonzero(~heavy)[0]
    if len(lo) == 0:
        return m, a, w
    # The order controls which nearby components can share a stratum.
    i = lo[np.lexsort((m[lo], np.floor(np.log(a[lo])*.88)))]
    cw = np.cumsum(w[i])
    if cw[-1] <= 0.:
        return m[heavy], a[heavy], w[heavy]
    n = max(50, budget - np.count_nonzero(heavy))
    take = i[np.searchsorted(cw, (np.arange(n)+.5) * (cw[-1]/n))]
    out_m = np.r_[m[heavy], m[take]]
    out_a = np.r_[a[heavy], a[take]]
    out_w = np.r_[w[heavy], np.full(n, cw[-1]/n)]
    return out_m, out_a, out_w


def loss_decision(m, a, lw, d, floor, details=False):
    """Approximate the Bayes action for clipped log absolute error."""
    w = np.exp(lw - np.max(lw))
    w /= np.sum(w)
    a = np.maximum(a, 1.35 * floor)
    m, a, w = condense(m, a, w)
    la = np.log(a)

    def objective(z):
        u = (z-m)/a
        rr = 1./(1.+u*u)
        if d == 3:
            val = .5*np.log1p(u*u)-rr
        else:
            v = u*np.sqrt(rr)
            val = .5*np.arcsinh(u)*v*(3.-v*v)-.5*rr-math.log(2.)
        return float(w @ (la + val))

    idx = np.argsort(m)
    mt, wt, at = m[idx], w[idx], a[idx]
    cum = np.cumsum(wt)
    qs = np.interp(np.linspace(.001, .999, 81), cum, mt)
    med = np.interp(.5, cum, mt)
    scale = at[int(np.searchsorted(cum, .5))]
    top = np.argsort(w/(a**.30))[-48:]
    xx = np.unique(np.r_[qs, m[top], med + scale*np.linspace(-1., 1., 11), 0.])
    yy = np.array([objective(v) for v in xx])
    best = (float(yy.min()), float(xx[np.argmin(yy)]))
    ismin = np.nonzero((yy <= np.r_[np.inf, yy[:-1]]) & (yy <= np.r_[yy[1:], np.inf]))[0]
    for k in ismin[np.argsort(yy[ismin])[:7]]:
        l, r = int(max(0, k-1)), int(min(len(xx)-1, k+1))
        if xx[r]-xx[l] <= .01*floor:
            continue
        # Center the coordinate so bounded search works on narrow components.
        z0, sz = xx[k], xx[r]-xx[l]
        opt = minimize_scalar(lambda v: objective(z0+sz*v),
                              bounds=((xx[l]-z0)/sz, (xx[r]-z0)/sz),
                              method="bounded", options={"xatol": min(1e-6, .001*floor/sz+1e-13),
                                                         "maxiter": 48})
        if opt.fun < best[0]:
            best = (float(opt.fun), float(z0+sz*opt.x))
    return (best[1], best[0]) if details else best[1]


def estimate(x, y, diagnostics=False, *, sparse=True, structured=True, templates=True,
             weights=None, penalty=None):
    idx = np.argsort(x)
    x, y = np.asarray(x, dtype=float)[idx], np.asarray(y, dtype=float)[idx]
    first = float(y[0])
    if len(x) not in (4, 5) or np.all(y == first):
        return first
    g = obslog(x)
    if np.any(np.diff(g) <= 0) or -g[0] < 2e-7:
        return first
    base = np.asarray(y, dtype=np.longdouble)-np.longdouble(first)
    sc = np.max(np.abs(base))
    if not sc:
        return first
    yn = np.asarray(base / sc, dtype=float)
    ym = max(abs(y))
    noise = max(1.3e-16, float(np.longdouble(ym) / sc)*1.8e-16)
    floor = max(2e-16, float(np.longdouble(max(1., abs(first))) / sc * np.longdouble(1e-12)))
    if noise > 0.035 or floor >= 200. or g[0] < -125.:
        return first
    orders = effective_orders(g, yn)
    post = Posterior(g, yn, noise)
    post.series(orders)
    post.mixed(orders)
    post.logs(orders)
    post.flat()
    if structured and -g[0] >= .018:
        try:
            add_structured(post, STANDARD_P)
            em_shape(post, STANDARD_P)
            sumtail(post, STANDARD_P)
            slow(post, orders)
        except NUMERICAL_ERRORS:
            pass
    if sparse:
        try:
            add_sparse(post, orders, STANDARD_P)
        except NUMERICAL_ERRORS:
            pass
    if templates and -g[0] >= .065:
        try:
            add_templates(post, orders, STANDARD_P)
        except NUMERICAL_ERRORS:
            pass
    if not post.pieces:
        return first
    m, a, lw = post.arrays(weights)
    if penalty is not None:
        mag, strength = penalty
        lw -= strength*np.log1p((m/mag)**2+(a/(1.9*mag))**2)
    z = loss_decision(m, a, lw, len(x)-1, floor)
    result = float(np.longdouble(first) + np.longdouble(z) * sc)
    if not math.isfinite(result) or abs(result) / max(1., ym) > 1e3:
        result = first
    if diagnostics:
        return result, first, float(sc), post
    return result


def main():
    inp = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json")
    data = json.loads(inp.read_text())
    fallback = float(data["y"][min(range(len(data["x"])), key=data["x"].__getitem__)])
    signal.signal(signal.SIGALRM, _timed_out)
    signal.setitimer(signal.ITIMER_REAL, max(.05, 47. - (time.monotonic()-START)))
    with np.errstate(all="ignore"):
        try:
            result = estimate(data["x"], data["y"], weights=MODEL_WEIGHTS, penalty=(6.5,.32))
        except (Deadline, *NUMERICAL_ERRORS):
            result = fallback
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"estimate": result}, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
