"""Legendre high-pass ridge search on a full 45 x 45 Gauss rule.

Only a *correction* to the Gauss rule is estimated. For a step the two
pre-existing bracketing pairs are refined simultaneously using 22 probes.
"""
from __future__ import annotations

import numpy as np

from ridges import Atom


def tensor():
    r, w = np.polynomial.legendre.leggauss(45)
    z = (r + 1) / 2
    nodes = np.stack(np.meshgrid(z, z, indexing="ij"), -1).reshape(-1, 2)
    return nodes, np.outer(.5 * w, .5 * w), r, .5 * w


class HighPass:
    def __init__(self, nodes, weight, r, w, order=31):
        self.x = nodes - .5
        self.weight = weight
        self.root = np.sqrt(weight)
        self.bary = (-1.)**np.arange(len(r)) * np.sqrt(w * (1 - r*r))
        self.axis = .5 * r
        u = np.polynomial.legendre.legvander(r, order - 1)
        v = np.sqrt(w[:, None] * (1 + 2 * np.arange(order))) * u
        self.low = v @ v.T
        self.angles = np.arange(180) * np.pi / 180
        t = self.x @ np.vstack((np.cos(self.angles), np.sin(self.angles)))
        self.order = np.argsort(t.T)
        self.t = np.take_along_axis(t.T, self.order, axis=1)

    def high(self, y):
        z = y * self.root
        return z - (self.low @ z) @ self.low

    def start(self, residual, hinge):
        vals = (self.root * residual).ravel()[self.order]
        accum = np.cumsum(vals, axis=1)
        cuts = .5 * (self.t[:, 1:] + self.t[:, :-1])
        corr = -accum[:, :-1]
        if hinge:
            corr = cuts * accum[:, :-1] - np.cumsum(vals * self.t, axis=1)[:, :-1]
        corr = np.abs(corr)
        corr[:, :12] = corr[:, -12:] = 0.
        offsets = corr.argmax(axis=1)
        peaks = corr[np.arange(len(offsets)), offsets]
        ids = []
        for k in np.argsort(-peaks):
            if all(min(abs(k - j), 180 - abs(k - j)) >= 3 for j in ids):
                ids.append(k)
            if len(ids) == 8:
                break
        return np.column_stack([self.angles[ids], -cuts[ids, offsets[ids]]])

    def project(self, p, hinge, residual):
        normals = np.stack((np.cos(p[:, 0]), np.sin(p[:, 0])), axis=1)
        t = normals @ self.x.T + p[:, 1:]
        columns = np.maximum(t, 0.) if hinge else (t > 0)
        h = self.high(columns.reshape((-1,) + residual.shape)).reshape(len(t), -1)
        dots = h @ residual.ravel()
        amp = dots / (np.einsum("ij,ij->i", h, h) + 1.e-20)
        return dots * amp, amp

    def best(self, residual, hinge):
        p = self.start(residual, hinge)
        moves = np.array([(0., 0.)] + [(t, u) for t in (0., -1., 1.) for u in (0., -1., 1.) if t or u])
        for j in range(9):
            steps = np.array([.016, .006]) * (.6**j)
            cand = (p[:, None, :] + moves * steps).reshape(-1, 2)
            score, amp = self.project(cand, hinge, residual)
            ids = np.argmax(score.reshape(len(p), -1), axis=1) + len(moves) * np.arange(len(p))
            p = cand[ids]
        gain, amp = self.project(p, hinge, residual)
        idx = np.argmax(gain)
        theta, b = p[idx]
        best = gain[idx]
        coef = amp[idx]
        if hinge:
            # Sub-grid variable projection of the corner, using the
            # derivative in angle and the derivative in offset.
            for _ in range(9):
                a = np.array([np.cos(theta), np.sin(theta)])
                t = self.x @ a + b
                active = t > 0
                z = np.stack([np.maximum(t, 0.), active * (self.x @ [-a[1], a[0]]), active])
                columns = self.high(z.reshape((-1,) + residual.shape)).reshape(3, -1)
                c = np.linalg.lstsq(columns.T, residual.ravel(), rcond=1.e-10)[0]
                if abs(c[0]) < 1.e-12:
                    break
                pp = np.array([[theta, b]]) + c[1:] / c[0]
                score, amp = self.project(pp, hinge, residual)
                if score[0] <= best:
                    break
                theta, b = pp[0]
                best, coef = score[0], amp[0]
        atom = Atom("hinge" if hinge else "jump", np.array([np.cos(theta), np.sin(theta), b]))
        return best / max(float(np.sum(residual**2)), 1.e-30), atom, coef

    def verify(self, query, y, step, coef):
        """Use the existing tensor lines as endpoints and smooth interpolants."""
        n = len(self.axis)
        axis = int(np.argmax(np.abs(step.par[:2])))
        mask = step.column(self.x).reshape(n, n)
        values = y.reshape(n, n)
        if axis == 0:
            mask, values = mask.T, values.T
        change = np.diff(mask, axis=1)
        rows = np.flatnonzero(np.any(change, axis=1))
        if len(rows) < 4 or abs(coef) < 1.e-10:
            return None
        rows = rows[[len(rows) // 5, -1 - len(rows) // 5]]
        j = np.argmax(np.abs(change[rows]), axis=1)
        left = j + mask[rows, j].astype(int)
        right = 2 * j + 1 - left
        lo, hi = self.axis[left], self.axis[right]
        y0, y1 = values[rows, left], values[rows, right]
        curves = values[rows] - coef * mask[rows]
        points = np.zeros((2, 2))
        points[:, 1 - axis] = self.axis[rows]
        for _ in range(11):
            mid = .5 * (lo + hi)
            points[:, axis] = mid
            ym = query(points + .5)
            frac = self.bary / (mid[:, None] - self.axis)
            interp = np.sum(frac * curves, axis=1) / frac.sum(axis=1)
            upper = (ym - interp) / coef > .5
            lo[~upper], y0[~upper] = mid[~upper], ym[~upper]
            hi[upper], y1[upper] = mid[upper], ym[upper]
        ratio = (y1 - y0) / coef
        if np.max(np.abs(ratio - 1.)) > .3 or np.ptp(ratio) > .12:
            return None
        points[:, axis] = .5 * (lo + hi)
        du, dv = points[0] - points[1]
        a = np.array([-dv, du])
        if np.linalg.norm(a) < .075:
            return None
        a /= np.linalg.norm(a)
        a *= np.sign(a @ step.par[:2])
        updated = Atom("jump", np.r_[a, -a @ points[0]])
        if np.sum(step.column(self.x) != updated.column(self.x)) > 6:
            return None
        return updated, float(np.mean(y1 - y0))


def filtered_rule(query, *, combine=True):
    nodes, weight, r, w = tensor()
    values = query(nodes)
    gauss = float(values @ weight.ravel())
    high_pass = HighPass(nodes, weight, r, w)
    scale = max(float(np.std(values)), 1.e-15)
    y = values.reshape(weight.shape)
    verified = False
    step_correction = hinge_correction = 0.
    hinges = 0
    for _ in range(4):
        residual = high_pass.high(y)
        if np.linalg.norm(residual) < 1.e-8 * scale:
            break
        step = high_pass.best(residual, False) if not verified else (0., None, None)
        hinge = high_pass.best(residual, True)
        if step[0] > max(.13, hinge[0]):
            verified = True
            checked = high_pass.verify(query, y, step[1], step[2])
            if checked is None:
                break
            atom, coef = checked
        elif hinge[0] > .32:
            _, atom, coef = hinge
            hinges += 1
        else:
            break
        col = atom.column(high_pass.x).ravel()
        correction = coef * (atom.mean()[0] - weight.ravel() @ col)
        if atom.kind == "jump":
            step_correction += correction
        else:
            hinge_correction += correction
        y = y - coef * col.reshape(y.shape)
    jump = gauss + step_correction
    both = jump + hinge_correction
    return (both if combine else jump), {"step": jump, "combined": both}, {
        "jump": int(step_correction != 0.), "hinge": hinges,
    }
