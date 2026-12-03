"""A residual-marginal restart, used only if the main search leaves queries."""
from __future__ import annotations

import numpy as np

from dynamics import conditional_moves, smooth_center
from structure import cscale


def rescue(search):
    o, n = search.o, search.n
    if not search.frames:
        return
    first, g = next(iter(search.frames.items()))
    if not np.all(np.isfinite(g)):
        return
    d = search.width
    ratio = np.clip(-search.high / d, .001, .999)
    residual = np.clip((g - search.high) / d, .0002, .9998)
    affinity = 1. - residual
    center = affinity - smooth_center(affinity, np.log(d))
    crossing = np.log(ratio) / np.log(residual)
    s = cscale(-affinity, .035) - .08 * cscale(ratio, .018)
    a = g / d
    fields = [s, cscale(a, .02), cscale(np.log(crossing), .10),
              .75 * s - .45 * cscale(center, .02), .70 * s + .35 * cscale(a, .03)]
    choices = []
    for j, field in enumerate(fields):
        order = np.argsort(field)
        fractions = (.34, .44, .50, .56, .66) if j < 3 else (.42, .50, .58)
        choices.extend(sum(o.bits[i] for i in order[:round(p * n)]) for p in fractions)
    order = np.argsort(d)
    for field in (s, s - .35 * cscale(center, .025), fields[-1]):
        for p in (.36, .50, .62):
            take = []
            for ids in np.array_split(order, min(12, max(5, n // 28))):
                ranks = ids[np.argsort(field[ids])]
                take.extend(ranks[:round(p * len(ranks))])
            choices.append(sum(o.bits[i] for i in take))
    o.query(choices)
    starters = [sum(o.bits[i] for i in np.argsort(s)[:round(.52 * n)])]
    for k in (max(5, n // 30), max(6, n // 25)):
        take = []
        for part in np.array_split(order, k):
            ranks = part[np.argsort(s[part])]
            take.extend(ranks[:round(.50 * len(ranks))])
        starters.append(sum(o.bits[i] for i in take))
    o.query(starters)
    if o.value < -.003 * np.sum(d) and (o.best ^ first).bit_count() >= n // 11:
        t = o.best
    else:
        t = min((x for x in starters if x in o.cache), key=o.cache.__getitem__,
                default=search.best_interior(.15))
    if t not in search.frames and t in o.cache and o.remaining() > n + 18:
        last = search.frame(t)
        if np.all(np.isfinite(last)):
            conditional_moves(search, t, last, count=4)
    search.polish(o.remaining())
