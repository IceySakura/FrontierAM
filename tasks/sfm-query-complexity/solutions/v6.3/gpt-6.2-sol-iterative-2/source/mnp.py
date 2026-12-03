"""Fully corrective search over the convex hull of oracle greedy bases."""
from __future__ import annotations

import os
import sys
import numpy as np


def chain(o, order):
    sets = [0]
    for i in order:
        sets.append(sets[-1] | o.bits[i])
    vals = o.query(sets)
    out = np.empty(o.n)
    out[order] = np.diff(vals)
    return out


def project(G, weights, prev):
    # Small affine least-squares problems; dropping inactive bases is Wolfe's minor cycle.
    k = len(G)
    y = G * weights
    lam = np.zeros(k)
    if prev is None:
        lam[-1] = 1
    else:
        lam[:-1] = prev
    active = list(range(k))
    for _ in range(5 * k + 8):
        if len(active) == 1:
            v = np.ones(1)
        else:
            Y = y[active]
            a = np.linalg.lstsq((Y[1:] - Y[:1]).T, -Y[0], rcond=1e-11)[0]
            v = np.r_[1.0 - np.sum(a), a]
        if np.min(v) >= -1e-10:
            lam[:] = 0
            lam[active] = np.maximum(v, 0.)
            lam /= lam.sum()
            point = lam @ y
            f = y @ point
            q = int(np.argmin(f))
            if q in active or f[q] >= np.dot(point, point) - 1e-11 * max(1.0, np.max(np.abs(f))):
                break
            active.append(q)
            continue
        old = lam[active]
        neg = v < -1e-10
        steps = np.full(len(active), np.inf)
        steps[neg] = old[neg] / (old[neg] - v[neg])
        idx = int(np.argmin(steps))
        step = steps[idx]
        lam[active] = np.maximum(0., old + step * (v - old))
        active.pop(idx)
    return lam


def next_order(x, scale, order):
    by = x / scale
    return np.lexsort((order, by))


def optimize(o, first, maxq, width):
    """Reserve `maxq` queries for the chains and sign guesses."""
    if maxq <= 0:
        return []
    n = o.n
    initial = o.used
    G, lam = [], None
    z = (width / np.median(width)) ** .52
    z = np.clip(z, .1, 10.)
    queried = set()
    points = []
    order = np.argsort(first, kind="stable")
    for t in range(22):
        if o.used - initial >= maxq:
            break
        if tuple(order) in queried:
            order = np.argsort(y / z ** 2 + 0.01 * np.std(y / z ** 2) * o.rng.normal(size=n))
        if tuple(order) in queried:
            break
        end = 0
        open_queries = 0
        for i in order[:-1]:
            end |= o.bits[i]
            open_queries += end not in o.cache
        if o.used - initial + open_queries > maxq:
            break
        queried.add(tuple(order))
        g = chain(o, order)
        if np.any(~np.isfinite(g)):
            break
        G.append(g)
        lam = project(G, 1. / z, lam)
        y = lam @ np.array(G)
        candidates = [o.from_mask(y < 0)]
        if t >= 1 and o.used - initial + len(candidates) + 6 <= maxq:
            for d in (.025, .075):
                edge = np.quantile(np.abs(y / z ** 2), d)
                candidates += [o.from_mask(y / z ** 2 < -edge), o.from_mask(y / z ** 2 <= edge)]
        if o.used - initial + len(candidates) <= maxq:
            o.query(candidates)
        points.append((y, g))
        if os.environ.get("SFM_DEBUG"):
            print("mnp", t, o.used, round(o.value, 8), o.best.bit_count(),
                  np.round(lam, 4), round(np.minimum(y, 0).sum(), 8), file=sys.stderr)
        if o.value <= np.minimum(y, 0).sum() + 1e-9 * np.max(width):
            break
        order = next_order(y, z ** 2, o.rng.permutation(n))
        live = lam > 1e-12
        if not np.all(live):
            G = [g for g, is_live in zip(G, live) if is_live]
            lam = lam[live]
    return points
