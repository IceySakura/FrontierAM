"""Continuum estimation by marginalizing generalized asymptotic expansions."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import sparse
import numerical
import forms
import tails


def normalized(weights):
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def order_density(p):
    return np.exp(-0.5 * (np.log(p / 1.6) / 0.79) ** 2) / p


def exponent_grid():
    edges = np.r_[np.linspace(0.055, 0.4, 23)[:-1],
                  np.linspace(0.4, 4.0, 145)[:-1],
                  np.linspace(4.0, 7.0, 61)[:-1],
                  np.linspace(7.0, 12.0, 26)]
    p = 0.5 * (edges[1:] + edges[:-1])
    return p, order_density(p) * np.diff(edges), edges


def cross(*args):
    """Cartesian product of the given weighted parameter levels."""
    levels, weights = zip(*args)
    a = np.meshgrid(*levels, indexing="ij")
    w = np.meshgrid(*[normalized(w) for w in weights], indexing="ij")
    return [x.ravel() for x in a], np.prod(w, axis=0).ravel()


class Observations:
    def __init__(self, x, y):
        self.x = x
        self.y0 = y[0]
        self.n = len(x)
        self.m = self.n - 1
        self.z = x / x[-1]
        self.lz = np.log(x) - math.log(x[-1])
        use = self.z >= 1e-200
        self.lz[use] = np.log(self.z[use])
        self.lz[-1] = 0.0
        self.dy = y - y[0]
        self.scale = np.ptp(self.dy)
        self.noise = np.finfo(float).eps * (1.5 * np.max(abs(y)) / self.scale + 2.0)
        self.floor = max(2.0 * self.noise, 6e-13 * max(1.0, np.max(abs(y))) / self.scale)
        diff = np.diff(np.eye(self.n), axis=0)
        # A common observation-space preconditioner, independent of the model.
        ref = np.exp(np.array([.09, .25, .6, 1., 1.7, 2.6, 4., 6., 9.])[:, None] *
                     self.lz[None, :])
        a = np.concatenate((np.diff(ref, axis=1).T, diff * self.noise), axis=1)
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        self.whiten = (u / np.maximum(s, s[0] * 1e-14)).T
        self.data = self.whiten @ np.diff(self.dy / self.scale)
        self.extra = np.column_stack((diff.T @ self.whiten.T, np.eye(self.n)[:, 0])) * self.noise
        self.parts = {}

    def pow(self, p):
        return np.exp(np.asarray(p)[..., None] * self.lz)

    def fit(self, basis):
        nr = len(basis)
        diff = np.diff(basis, axis=-1) @ self.whiten.T
        mat = np.empty((nr, basis.shape[1] + self.n, self.n))
        mat[:, :basis.shape[1], :-1] = diff
        mat[:, :basis.shape[1], -1] = basis[:, :, 0]
        mat[:, basis.shape[1]:, :] = self.extra

        # QR of the features gives the Cholesky factor of their Gram matrix
        # without squaring the condition number.
        r = np.linalg.qr(mat, mode="r")
        diag = np.maximum(abs(np.diagonal(r, axis1=-2, axis2=-1)), 1e-100)
        sol = np.broadcast_to(self.data, (nr, self.m)).copy()
        for j in range(self.m):
            sol[:, j] /= np.where(r[:, j, j] == 0, 1e-100, r[:, j, j])
            sol[:, j + 1:] -= sol[:, j, None] * r[:, j, j + 1:self.m]
        energy = np.maximum(np.einsum("ij,ij->i", sol, sol), 1e-200)
        mu = np.einsum("ij,ij->i", sol, r[:, :self.m, -1])
        # The conditional law is Student t. Convert its scale to the
        # parameter of the log potential (exact for df=3).
        spread = diag[:, -1] * np.sqrt(energy) * (1.0 if self.m == 3 else .82436)
        spread = np.hypot(spread, self.floor)
        log_w = -np.log(diag[:, :self.m]).sum(axis=1) - (self.m / 2) * np.log(energy)
        return mu, spread, log_w

    def add(self, label, mass, weights, result):
        mu, spread, log_w = result
        log_w += np.log(weights * mass)
        keep = (np.isfinite(mu) & np.isfinite(spread) &
                np.isfinite(log_w) & (abs(mu) < 1e5))
        self.parts.setdefault(label, []).append(
            np.stack((mu[keep], spread[keep], log_w[keep]), axis=1))

    def family(self, label, mass, p_levels, hyper, model, density=order_density):
        if mass <= 0:
            return
        if len(p_levels) == 2:
            args, w = cross(p_levels, *hyper)
            self.add(label, mass, w, self.fit(model(*args)))
            return
        p, prior, edges = p_levels
        args, w = cross((p, prior), *hyper)
        shape = (len(p), len(w) // len(p))
        params, hw = cross(*hyper)
        mu, b, logw = self.fit(model(*args))
        mu, b, logw = [a.reshape(shape) for a in (mu, b, logw)]
        slopes = np.gradient(mu, p, axis=0)
        b = np.hypot(b, .48 * slopes * np.diff(edges)[:, None])

        # Reintegrate around sharp peaks with a local tangent-coordinate rule.
        # The tail of the tangent map covers the whole removed p interval.
        peak = np.argmax(logw, axis=0)
        h = np.arange(shape[1])
        lo_i = np.maximum(peak - 1, 0)
        hi_i = np.minimum(peak + 1, shape[0] - 1)
        sharp = ((logw[peak, h] - .5 * (logw[lo_i, h] + logw[hi_i, h])) > .65)
        sharp &= (logw[peak, h] + np.log(hw) >
                  np.nanmax(logw[peak, h] + np.log(hw)) - 19.)
        if sharp.any():
            h = h[sharp]
            lo_i, hi_i, peak = lo_i[sharp], hi_i[sharp], peak[sharp]
            pars = [a[h] for a in params]
            fold = (edges[lo_i], edges[hi_i + 1])
            pl, ph = p[lo_i], p[hi_i]
            for _ in range(55):
                dl = .3819660112501051 * (ph - pl)
                a, c = pl + dl, ph - dl
                vals = self.fit(model(np.r_[a, c], *[np.tile(z, 2) for z in pars]))[2]
                isleft = vals[:len(a)] > vals[len(a):]
                pl, ph = np.where(isleft, pl, a), np.where(isleft, c, ph)
            pp = (pl + ph) * .5
            peak_val = self.fit(model(pp, *pars))[2]
            dl, dr = np.zeros_like(pp), np.maximum(pp - fold[0], fold[1] - pp)
            signs = np.where(pp - fold[0] > fold[1] - pp, -1., 1.)
            for _ in range(42):
                mid = (dl + dr) * .5
                val = self.fit(model(pp + signs * mid, *pars))[2]
                bleft = val > peak_val - 1.
                dl, dr = np.where(bleft, mid, dl), np.where(bleft, dr, mid)
            width = np.maximum(.5 * (dl + dr), 2e-14)
            angles = np.arctan((np.asarray(fold) - pp) / width)
            a_mid = angles.mean(axis=0)
            a_wid = .5 * (angles[1] - angles[0])
            phi = a_mid[:, None] + a_wid[:, None] * QUAD_X
            ppnew = (pp[:, None] + width[:, None] * np.tan(phi))
            quadw = width[:, None] * a_wid[:, None] * QUAD_W / np.cos(phi) ** 2
            cw = (quadw * density(ppnew) * hw[h, None] / prior.sum()).ravel()
            nr = len(QUAD_X)
            mm, bb, lw = self.fit(model(ppnew.ravel(), *[np.repeat(z, nr) for z in pars]))
            local = np.abs(np.diff(mm.reshape(-1, nr), axis=1) /
                           np.diff(ppnew, axis=1))
            local = np.column_stack((local[:, 0], local)).ravel()
            bb = np.hypot(bb, .48 * local * quadw.ravel())
            self.add(label, mass, cw, (mm, bb, lw))
            replaced = ((np.arange(len(p))[:, None] >= lo_i) &
                        (np.arange(len(p))[:, None] <= hi_i))
            logw[:, h] = np.where(replaced, -np.inf, logw[:, h])
        self.add(label, mass, w, (mu.ravel(), b.ravel(), logw.ravel()))


ORDERS = ([1., 2., 3., 4., 5., 6., 8., 10., 12.],
          [1.3, 1.9, .16, 1.25, .06, .20, .15, .05, .03])
HALFORDERS = ([.5, 1.5, 2.5, 3.5, 4.5, 5.5],
              [.24, .28, .22, .09, .04, .02])
DECAY = ([.007, .018, .043, .095, .19, .34, .54, .74, .93],
         [.025, .044, .075, .12, .16, .18, .18, .14, .076])
DENSE_STEP = ([1., 2.], [.61, .39])
GEN_STEP = ([.45, .72, 1., 1.45, 2., 2.8], [.10, .13, .33, .12, .25, .07])
QUAD_X, QUAD_W = np.polynomial.legendre.leggauss(24)


def add_regular(obs, p_levels, label, mass, step, decay=DECAY):
    k = np.arange(7)[None, :]

    def model(p, d, q):
        return obs.pow(p[:, None] + d[:, None] * k) * q[:, None, None] ** k[..., None]

    obs.family(label, mass, p_levels, (step, decay), model)


def add_log(obs, p_levels, label, mass):
    decay = ([.01, .035, .10, .22, .43, .7], [.09, .12, .21, .24, .22, .12])
    step = ([.65, 1., 2., 3.], [.10, .38, .42, .10])
    k = np.arange(1., 6.)

    def model(p, q, d):
        a = obs.pow(p)
        tail = obs.pow(p[:, None] + d[:, None] * k) * q[:, None, None] ** k[None, :, None]
        return np.concatenate((a[:, None, :], (.65 * a * obs.lz)[:, None, :], tail), axis=1)

    obs.family(label, mass, p_levels, (decay, step), model)


def add_gap(obs, p_levels, label, mass):
    stride = ([.28, .51, .81, 1.27, 1.62, 2.35, 3.25, 4.1, 5.4],
              [.07, .10, .12, .14, .15, .15, .13, .10, .04])
    decay = ([.021, .065, .15, .32, .62, 1.1], [.075, .13, .22, .28, .20, .095])
    k = np.arange(5)[None, :]

    def model(p, gap, q):
        tail = obs.pow(p[:, None] + gap[:, None] + k) * (
            q[:, None, None] * np.minimum(.65, q[:, None, None]) ** k[..., None])
        return np.concatenate((obs.pow(p)[:, None, :], tail), axis=1)

    obs.family(label, mass, p_levels, (stride, decay), model)


def add_singular(obs, p_levels, label, mass):
    hyper = (
        ([1., 2., 4.], [.08, .75, .17]),
        ([.023, .065, .17, .37, .65], [.13, .19, .28, .27, .13]),
        ([.035, .19, .73, 2.], [.15, .35, .35, .15]))
    k = np.arange(4)[None, :]
    # Singular endpoint contributions and ordinary Euler-Maclaurin terms.
    def model(p, d, q, b):
        f = obs.pow(p[:, None] + k) * (.65 * q[:, None, None]) ** k[..., None]
        g = (obs.pow(d[:, None] + 2 * k) * b[:, None, None] *
             q[:, None, None] ** k[..., None])
        return np.concatenate((f, g), axis=1)

    obs.family(label, mass, p_levels, hyper, model)


def add_rational(obs, p_levels, label, mass):
    amp = ([-.7, -.42, .35, .9, 2.3, 5.], [.09, .15, .20, .26, .21, .09])
    dec = ([.035, .12, .29, .57], [.13, .30, .37, .20])
    k = np.arange(6)[None, :, None]

    def model(p, d, a, q):
        zz = obs.pow(d)
        den = 1.0 + a[:, None] * zz
        rational_x = ((1.0 + a[:, None]) * zz / den)
        lead = obs.pow(p) * ((1.0 + a[:, None]) / den)
        return lead[:, None, :] * (q[:, None, None] * rational_x[:, None, :]) ** k

    obs.family(label, mass, p_levels, (DENSE_STEP, amp, dec), model)


def build_models(obs):
    grid = exponent_grid()
    add_regular(obs, ORDERS, "integer", .28, DENSE_STEP)
    add_regular(obs, HALFORDERS, "half", .032, DENSE_STEP)
    add_regular(obs, grid, "power", .32, GEN_STEP)
    add_gap(obs, ORDERS, "integer-gap", .047)
    add_gap(obs, grid, "gap", .13)
    add_log(obs, ORDERS, "integer-log", .036)
    add_log(obs, HALFORDERS, "half-log", .018)
    add_log(obs, grid, "log", .097)
    add_singular(obs, grid, "singular", .11)
    add_rational(obs, ORDERS, "integer-rational", .026)
    add_rational(obs, grid, "rational", .038)
    for fun, args in (
            (sparse.two_free, (.055,)),
            (sparse.one_free, (.052,)),
            (numerical.add_models, (grid,)),
            (forms.add_truncated, (grid, ORDERS, HALFORDERS)),
            (forms.add_taylor, (ORDERS, .083, numerical.subdivisions(obs.x) is not None)),
            (forms.add_correlated, (ORDERS, HALFORDERS, .085)),
            (forms.add_moment_models, (.13,)),
            (tails.add_logs, (grid, ORDERS, HALFORDERS, .088)),
            (tails.add_coarse, (grid, ORDERS, .085))):
        try:
            fun(obs, *args)
        except (np.linalg.LinAlgError, ArithmeticError, ValueError):
            # The basic model collection is available if a specialist
            # encounters a numerically unresolvable fit.
            continue


def choose_action(rows, fallback=0.0):
    if not len(rows):
        return fallback
    c, b, log_w = rows.T
    w = np.exp(log_w - np.max(log_w))
    # Ignore the negligible end of the quadrature, to keep the search cheap.
    idx = np.argsort(w)[::-1]
    w = w[idx] / w.sum()
    k = np.searchsorted(w.cumsum(), 1.0 - 3e-7) + 1
    c, b, w = c[idx[:k]], b[idx[:k]], w[:k]
    si = np.argsort(c)
    q = np.interp(np.linspace(.001, .999, 100), w[si].cumsum(), c[si])
    s = np.argpartition(w / b**.4, -min(len(w), 30))[-30:]
    vals = np.unique(np.r_[q, c[s], c[:24], fallback])
    b2 = b * b

    def potential(a):
        z = (a - c) ** 2 + b2
        return (0.5 * np.log(z) - b2 / z) @ w

    risks = np.array([potential(a) for a in vals])
    best = int(risks.argmin())
    ans = vals[best]
    best_risk = risks[best]
    for j in np.argsort(risks)[:4]:
        lo = vals[max(0, j - 1)]
        hi = vals[min(len(vals) - 1, j + 1)]
        if hi > lo:
            result = minimize_scalar(potential, bounds=(lo, hi), method="bounded",
                                     options={"xatol": max(3e-16, b.min() * .03)})
            if result.fun < best_risk:
                best_risk = result.fun
                ans = result.x
    return float(ans)


def collect(obs, multipliers=None):
    out = []
    for label, chunks in obs.parts.items():
        adj = 1.0 if multipliers is None else multipliers.get(label, 1.0)
        if adj > 0:
            r = np.concatenate(chunks, axis=0)
            r[:, 2] += math.log(adj)
            out.append(r)
    return np.concatenate(out, axis=0) if out else np.empty((0, 3))


def calibrate(rows, fraction):
    """Include a small remainder allowance when models disagree on the limit."""
    if len(rows) == 0 or fraction <= 0.0:
        return rows
    c, b, lw = rows.T
    w = np.exp(lw - np.max(lw))

    def quant(values, fraction):
        order = np.argsort(values)
        cum = np.cumsum(w[order])
        return np.interp(fraction * cum[-1], cum, values[order])

    width = quant(c + .46 * b, .82) - quant(c - .46 * b, .18)
    rows[:, 1] = np.hypot(b, fraction * max(0.0, width))
    return rows


def estimate(x, y):
    idx = np.argsort(x)
    x, y = np.asarray(x, dtype=float)[idx], np.asarray(y, dtype=float)[idx]
    if len(x) < 3 or np.ptp(y / 2) == 0.0:
        return float(y[0])
    # Rescale extreme ordinates before taking differences.
    factor = max(abs(y)) if max(abs(y)) > 1e290 else 1.0
    ys = y / factor
    try:
        obs = Observations(x, ys)
        build_models(obs)
        rec = numerical.subdivisions(obs.x) is not None
        a = choose_action(calibrate(collect(obs), .075 if rec else .15))
        ans = (obs.y0 - obs.scale * a) * factor
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
        ans = y[0]
    return float(ans if np.isfinite(ans) else y[0])


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json")
    data = json.loads(src.read_text())
    ans = estimate(data["x"], data["y"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"estimate": ans}, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
