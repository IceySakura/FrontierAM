"""Active normal sections for *proposed* step and hinge controls.

A fitted step is only a hypothesis. Require a resolvable edge, consistent
amplitudes and redundant cross-section locations before using its control.
The probes are never appended to a uniform-weight integration design.
"""
from __future__ import annotations

import numpy as np

from ridges import Atom


def sections(x, plane, count, distance):
    """Greedy D-optimal section origins, with space on both sides."""
    a = plane[:-1]
    sites = x - np.outer(x @ a + plane[-1], a)
    mask = np.all(np.abs(sites) + distance * np.abs(a) < .5, axis=1)
    sites = sites[mask]
    z = np.column_stack((sites, np.ones(len(sites))))
    inv = np.eye(z.shape[1]) * 1000.
    chosen = []
    for _ in range(min(count, len(sites))):
        v = z @ inv
        scores = np.einsum("ij,ij->i", z, v)
        j = scores.argmax()
        if scores[j] <= 0:
            break
        chosen.append(j)
        inv -= np.outer(v[j], v[j]) / (1 + scores[j])
        z[np.sum((sites - sites[j])**2, axis=1) < .0064] = 0.
    return sites[chosen]


def confirm(hits, amplitudes, direction, kind, tolerance):
    """Total least squares and a redundant amplitude consistency check."""
    d = len(direction)
    if len(hits) <= d:
        return None
    middle = np.median(amplitudes)
    if not abs(middle) > 1.e-7:
        return None
    keep = np.abs(amplitudes / middle - 1.) < .015
    hits, amplitudes = hits[keep], amplitudes[keep]
    while len(hits) >= d + 1:
        midpoint = hits.mean(axis=0)
        _, s, vh = np.linalg.svd(hits - midpoint, full_matrices=False)
        u = vh[-1]
        gaps = np.abs((hits - midpoint) @ u)
        if gaps.max() < tolerance and s[-2] > .035 and abs(u @ direction) > .95:
            if u @ direction < 0:
                u = -u
            amplitude = np.median(amplitudes)
            if kind == "hinge":
                amplitude /= u @ direction
            return Atom(kind, np.r_[u, -u @ midpoint]), float(amplitude)
        keep = np.arange(len(hits)) != np.argmax(gaps)
        hits, amplitudes = hits[keep], amplitudes[keep]
    return None


def step_trace(observe, fit, atom, coeff, limit):
    d = fit.x.shape[1]
    m = min(d + 7, limit // 15)
    a = atom.par[:-1]
    s = sections(fit.x, atom.par, m, .036)
    if len(s) <= d:
        return None

    def eval_at(points):
        vals = observe(points)
        corrected = vals - fit.predict(points) + coeff * atom.column(points).ravel()
        return vals, corrected

    grid = np.array([-.035, -.009, 0., .009, .035])
    probe = s[:, None, :] + np.outer(grid, a)
    y, z = eval_at(probe.reshape(-1, d))
    y, z = (v.reshape(len(s), -1) for v in (y, z))
    diffs = np.diff(z, axis=1) / coeff
    idx = diffs.argmax(axis=1)
    hit = np.flatnonzero(diffs.max(axis=1) > .32)
    if len(hit) <= d:
        return None
    loc = idx[hit]
    left, right = grid[loc], grid[loc + 1]
    y0, y1 = y[hit, loc], y[hit, loc + 1]
    z0, z1 = z[hit, loc], z[hit, loc + 1]
    rounds = min(32, (limit - 5 * len(s)) // len(hit))
    s = s[hit]
    for k in range(rounds):
        mid = .5 * (left + right)
        ym, zm = eval_at(s + np.outer(mid, a))
        lower = (zm - .5 * (z0 + z1)) * coeff > 0
        right[lower], z1[lower], y1[lower] = mid[lower], zm[lower], ym[lower]
        left[~lower], z0[~lower], y0[~lower] = mid[~lower], zm[~lower], ym[~lower]
        if k == 5 and np.sum((y1 - y0) / coeff > .23) <= d:
            return None
    valid = (y1 - y0) / coeff > .23
    hits = s + np.outer(.5 * (left + right), a)
    return confirm(hits[valid], (y1 - y0)[valid], a, "jump", (right - left).max() + 1.e-10)


def fold_trace(observe, fit, atom, coeff, limit):
    d = fit.x.shape[1]
    a = atom.par[:-1]
    s = sections(fit.x, atom.par, min(d + 5, limit // 27), .048)
    if len(s) <= d:
        return None
    grid = np.arange(-4., 5.)
    cuts = np.linspace(-2.9, 2.9, 291)
    bank = np.diff(np.maximum(grid[None, :] - cuts[:, None], 0.), n=4, axis=1)
    norms = np.linalg.norm(bank, axis=1)
    bank /= norms[:, None]
    for h in (.009, .0009, .00009):
        points = s[:, None, :] + np.outer(grid * h, a)
        y = observe(points.reshape(-1, d)).reshape(len(s), -1)
        signal = np.diff(y, n=4, axis=1) / h
        responses = (signal @ bank.T) * np.sign(coeff)
        idx = np.argmax(responses, axis=1)
        peak = responses.max(axis=1)
        matches = peak / np.maximum(np.linalg.norm(signal, axis=1), 1.e-15)
        keep = (matches > .82) & (peak / norms[idx] > .17 * abs(coeff))
        if np.sum(keep) <= d:
            return None
        if h > .0001:
            s = s[keep] + np.outer(h * cuts[idx[keep]], a)
        else:
            s, y = s[keep], y[keep]

    # Extrapolate the function and its derivative to the centre from
    # either side, and intersect the two tangents at sub-grid precision.
    left, right = y[:, 3:0:-1], y[:, 5:8]
    jump = ((right + left) @ np.array([-2.5, 4., -1.5])) / h
    level = (left - right) @ np.array([3., -3., 1.])
    off = level / np.where(np.abs(jump) > 1.e-12, jump, 1.)
    valid = (np.abs(off) < .96 * h) & (jump / coeff > .15)
    return confirm((s + np.outer(off, a))[valid], jump[valid], a, "hinge", 3.e-6)


def trace(query, fit, mean, scale, reserve):
    remaining = reserve

    def observe(x):
        nonlocal remaining
        if len(x) > remaining:
            raise ValueError("normal section cost exceeded reserve")
        remaining -= len(x)
        return (query(np.clip(x + .5, 0., 1.)) - mean) / scale

    candidates = []
    shift = fit.base.shape[1]
    for i, (atom, col) in enumerate(zip(fit.atoms, fit.cols)):
        weight = float(fit.beta[shift])
        shift += col.shape[1]
        if atom.kind in ("jump", "hinge") and abs(weight) > 1.e-5:
            candidates.append((atom.kind == "jump", abs(weight) * np.std(col), i, weight))
    candidates.sort(reverse=True)
    confirmed = {}
    for j, (is_jump, _, i, weight) in enumerate(candidates[:5]):
        steps = min(3, sum(t[0] for t in candidates[j:])) if is_jump else 1
        limit = remaining // steps
        how = step_trace if is_jump else fold_trace
        control = how(observe, fit, fit.atoms[i], weight, limit)
        if control is not None:
            confirmed[i] = control
    return confirmed, remaining
