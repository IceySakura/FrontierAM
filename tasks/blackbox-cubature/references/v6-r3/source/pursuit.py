"""Projection pursuit with a coarse dictionary and off-grid refinement.

The score of a feature is the reduction of the residual sum of squares
*conditional* on all columns selected so far. All restarts of one type are
optimized together: a common QR and matrix products replace per-start fits.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ridges import Atom, Fit, trend

TAU = 2 * np.pi


def directions(d, m, rng):
    z = rng.standard_normal((m, d))
    if d >= 3:
        # Both dense and coordinate-sparse projections.
        keep = rng.uniform(.15, .8, size=(m // 2, 1))
        mask = rng.random((m // 2, d)) < keep
        mask[np.arange(len(mask)), rng.integers(d, size=len(mask))] = True
        z[:len(mask)] *= mask
    return z / np.linalg.norm(z, axis=1)[:, None]


def wave_grid(d, rng):
    boxes = []
    if d <= 3:
        t = np.arange(-18, 19) * .5 if d == 2 else np.arange(-10, 11) * .55
        w = np.array(list(itertools.product(t, repeat=d)))
        boxes.append(w[(w[:, 0] > 0) & (np.linalg.norm(w, axis=1) >= .65)])
    else:
        ij = np.array(list(itertools.combinations(range(d), 2)))
        pair = np.stack(np.meshgrid(np.arange(1, 8), np.arange(-7, 8)), -1).reshape(-1, 2)
        grid = np.zeros((len(ij), len(pair), d))
        grid[np.arange(len(ij))[:, None, None], np.arange(len(pair))[None, :, None],
             ij[:, None, :]] = .7 * pair[None, :, :]
        boxes.append(grid.reshape(-1, d))
    boxes.append((np.eye(d)[:, None, :] * np.arange(.5, 15., .5)[None, :, None]).reshape(-1, d))
    m = {2: 512, 3: 1024, 5: 4096, 8: 6144}[d]
    z = directions(d, m, rng)
    boxes.append(z * np.exp(rng.uniform(-.3, 2.3, (m, 1))))
    return TAU * np.vstack(boxes)


def hyperplanes(d, rng):
    if d == 2:
        ang = np.arange(96) * (np.pi / 96)
        u = np.column_stack((np.cos(ang), np.sin(ang)))
    else:
        u = directions(d, {3: 288, 5: 704, 8: 896}[d], rng)
    u = np.vstack([np.eye(d), u])
    b = np.arange(-4, 5) * .096
    return np.column_stack([np.repeat(u, len(b), 0), np.tile(b, len(u))])


def top_indices(gains, params, m, gap):
    """Nonmaximum suppression, including the antipodal equivalence."""
    cut = min(len(gains), 5 * m)
    ids = np.argpartition(-gains, cut - 1)[:cut]
    out = []
    for idx in ids[np.argsort(-gains[ids])]:
        if out:
            p, q = params[idx], params[out]
            r = np.minimum(np.sum((p - q)**2, axis=1), np.sum((p + q)**2, axis=1))
            if r.min() < gap**2:
                continue
        out.append(idx)
        if len(out) == m:
            break
    return out


def sqnorm(a):
    return np.einsum("ij,ij->j", a, a)


class Dictionary:
    """Cheap single-precision screening. All least squares are float64."""

    def __init__(self, x, base, rng, kinds, broaden=False):
        self.kinds = kinds
        self.n = n = min(1024, len(x))
        d = x.shape[1]
        q = np.linalg.qr(base[:n], mode="reduced")[0].astype("f")
        xx = x[:n].astype("f")

        def energy(a):
            return np.maximum(sqnorm(a) - sqnorm(q.T @ a), 8.e-5 * n)

        self.w = wave_grid(d, rng)
        if broaden:
            shell = directions(d, 4096, rng) * rng.uniform(4., 16., (4096, 1))
            self.w = np.vstack((self.w, TAU * shell))
        t = xx @ self.w.T.astype("f")
        self.cos = np.cos(t)
        self.sin = np.sin(t)
        self.ew = energy(self.cos) + energy(self.sin)
        self.planes = hyperplanes(d, rng)
        if "hinge" in kinds or "jump" in kinds:
            p = self.planes.astype("f")
            v = xx @ p[:, :-1].T + p[:, -1]
            self.h = np.maximum(v, 0)
            self.j = expit(60 * v)
            self.eh, self.ej = energy(self.h), energy(self.j)

    def starts(self, r, x):
        a = r.astype("f")
        sc = ((a @ self.cos)**2 + (a @ self.sin)**2) / self.ew
        yield "wave", self.w[top_indices(sc, self.w, 8, 2.5)]
        for kind in ("hinge", "jump"):
            if kind in self.kinds:
                mat, denom = (self.h, self.eh) if kind == "hinge" else (self.j, self.ej)
                z = (a @ mat)**2 / denom
                yield kind, self.planes[top_indices(z, self.planes, 5, .14)]
        if "local" in self.kinds:
            idx = np.argsort(-np.abs(a))
            pts = []
            for i in idx[:80]:
                if all(np.sum((x[i] - t)**2) > .11**2 for t in pts):
                    pts.append(x[i])
                    if len(pts) == 4:
                        break
            loc = np.asarray(pts)
            ell = min(.22, .06 * x.shape[1])
            yield "local", np.column_stack((loc, np.full_like(loc, np.log(ell))))


class Conditional:
    def __init__(self, fit, n):
        self.x = fit.x[:n]
        self.q = np.linalg.qr(fit.z[:n], mode="reduced")[0]
        r = self.project(fit.residual[:n])
        self.r = r / max(np.linalg.norm(r), 1.e-15)
        self.ridge = 1.e-8 * n

    def project(self, a):
        return a - self.q @ (self.q.T @ a)

    def wave(self, w):
        t = self.x @ w.T
        c, s = np.cos(t), np.sin(t)
        pc, ps = self.project(c), self.project(s)
        cc, ss = sqnorm(pc) + self.ridge, sqnorm(ps) + self.ridge
        cs = np.einsum("ij,ij->j", pc, ps)
        rc, rs = self.r @ pc, self.r @ ps
        det = cc * ss - cs * cs
        a, b = (ss * rc - cs * rs) / det, (cc * rs - cs * rc) / det
        err = self.r[:, None] - a * pc - b * ps
        grad = (2 * err * (b * c - a * s)).T @ self.x
        return rc * a + rs * b, grad

    def single(self, col):
        pc = self.project(col)
        rc = self.r @ pc
        c = rc / (sqnorm(pc) + self.ridge)
        return rc * c, 2 * c * (self.r[:, None] - c * pc)

    def plane(self, params, kind, sharpness):
        scale = np.maximum(np.linalg.norm(params[:, :-1], axis=1, keepdims=True), 1.e-8)
        p = params / scale
        t = self.x @ p[:, :-1].T + p[:, -1]
        if kind == "hinge":
            col = np.maximum(t, 0.)
            df = t > 0
        else:
            col = expit(sharpness * t)
            df = sharpness * col * (1 - col)
        gain, g = self.single(col)
        g *= df
        grad = np.column_stack((g.T @ self.x, g.sum(axis=0)))
        grad[:, :-1] -= p[:, :-1] * np.sum(grad * p, axis=1, keepdims=True)
        return gain, grad / scale

    def local(self, params):
        c, log_l = np.split(params, 2, axis=1)
        inv = np.exp(-2 * log_l)
        delta = self.x[:, None, :] - c[None, :, :]
        sq = delta * delta
        col = np.exp(-.5 * np.einsum("ijk,jk->ij", sq, inv))
        gain, g = self.single(col)
        g *= col
        return gain, np.column_stack((np.einsum("ij,ijk->jk", g, delta) * inv,
                                      np.einsum("ij,ijk->jk", g, sq) * inv))

    def polish(self, kind, starts):
        params = starts
        bounds = None
        if kind == "local":
            d = self.x.shape[1]
            bounds = ([(-.63, .63)] * d + [(-3.9, 1.55)] * d) * len(starts)
        for k in ([45, 210] if kind == "jump" else [45]):
            def eval_at(p):
                if kind == "wave":
                    return self.wave(p)
                if kind == "local":
                    return self.local(p)
                return self.plane(p, kind, k)

            def objective(v):
                gain, grad = eval_at(v.reshape(starts.shape))
                return -gain.sum(), -grad.ravel()

            res = minimize(objective, params.ravel(), method="L-BFGS-B", jac=True, bounds=bounds,
                           options=dict(maxiter=14, ftol=1.e-8, maxls=8))
            params = res.x.reshape(starts.shape)
        gains, _ = eval_at(params)
        return [Atom(kind, params[i]).updated(0.) for i in np.argsort(-gains)[:2]]


def choose_atom(fit, dictionary):
    obj = Conditional(fit, dictionary.n)
    cand = []
    for kind, starts in dictionary.starts(obj.r, obj.x):
        cand.extend(obj.polish(kind, starts))
    full = Conditional(fit, len(fit.x))
    best, gain = None, 0.
    for atom in cand:
        col = atom.column(fit.x)
        a = full.project(col)
        cc = a.T @ a
        cc.flat[::len(cc) + 1] += full.ridge
        rc = full.r @ a
        red = float(rc @ np.linalg.solve(cc, rc))
        if atom.kind == "local":
            eff = float(np.sum(col**2)**2 / max(np.sum(col**4), 1.e-30))
            red *= .88 * min(1., eff / 14)
        elif atom.kind == "hinge":
            red *= 1.01
        elif atom.kind == "jump":
            red *= .97
        if red > gain:
            best, gain = atom, red
    return best, gain


def optimize(x, y, base, atoms, iterations):
    if any(a.kind == "jump" for a in atoms):
        for sharpness in (190., 950.):
            atoms = Fit(x, y, base, atoms, sharpness).refine(3).atoms
    return Fit(x, y, base, atoms).refine(iterations)


def pursue(x, y, seed, max_atoms=12, kinds=("wave", "hinge", "jump", "local")):
    """Nested designs: last quarter for model complexity, then refit."""
    n = 3 * len(x) // 4
    base = trend(x)
    fit = Fit(x[:n], y[:n], base[:n], [])
    rng = np.random.default_rng(seed)
    dictionary = Dictionary(x[:n], base[:n], rng, kinds)
    path = []
    best = 0
    for count in range(max_atoms + 1):
        err = y[n:] - fit.predict(x[n:])
        valid = float(np.mean(err**2))
        path.append((valid, fit))
        if valid < path[best][0]:
            best = count
        if count == max_atoms or count - best >= 3 or fit.rss < n * 1.e-22:
            break
        atom, reduction = choose_atom(fit, dictionary)
        if atom is None or reduction < .012:
            break
        fit = optimize(x[:n], y[:n], base[:n], fit.atoms + [atom], 7)
    del dictionary
    fit = optimize(x, y, base, path[best][1].atoms, 16)
    return fit, path, best


def extend(fit, seed):
    """Additional pursuit after locking the verified interface controls.

    The suffix is a complexity heuristic only: some of these responses
    already influenced interface selection. It is not a test of accuracy.
    """
    x, y, base = fit.x, fit.y, fit.base
    d = x.shape[1]
    n = len(x) - 320
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    dictionary = Dictionary(x[:n], base[:n], rng, ("wave", "hinge", "local"), broaden=True)
    current = Fit(x[:n], y[:n], base[:n], fit.atoms).refine(4)
    picked = current
    mse = np.mean((y[n:] - picked.predict(x[n:]))**2)
    cap = {3: 24, 5: 21, 8: 17}[d]
    for _ in range(max(0, cap - len(current.atoms))):
        if len(current.atoms) >= len(picked.atoms) + 3 or current.rss < n * 1.e-21:
            break
        atom, gain = choose_atom(current, dictionary)
        if atom is None or gain < .012:
            break
        current = Fit(x[:n], y[:n], base[:n], current.atoms + [atom]).refine(6)
        val = np.mean((y[n:] - current.predict(x[n:]))**2)
        if val < .997 * mse:
            picked, mse = current, val
    if len(picked.atoms) == len(fit.atoms):
        return fit
    return Fit(x, y, base, picked.atoms).refine(18)
