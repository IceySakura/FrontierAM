"""Conditional searches in scale bands and response-based regions."""
from __future__ import annotations

import numpy as np

from structure import kmeans, cscale


def group_pool(search):
    o, n = search.o, search.n
    width = search.width
    C = np.log(width)
    ws = [C, np.log(np.maximum(-search.high, max(1e-15, np.min(width) * .02)))]
    out = []
    for order0 in ws:
        order = np.argsort(order0)
        for k in (4, 7, 11):
            for ix in np.array_split(order, k):
                if len(ix) > 4:
                    out.append(sum(o.bits[i] for i in ix))
    fs = [(s, g) for s,g in list(search.frames.items())[-4:] if np.all(np.isfinite(g))]
    if fs:
        P = [cscale(np.log(width)) * .65, cscale(search.low / width) * .3]
        for s,g in fs:
            if search.symmetric:
                v = (g - search.mid) / width
            else:
                v = -np.log1p(-np.clip(search.low / width, .001, .999)) / -np.log(
                    np.clip((g - search.high) / width, .001, .999))
                v = np.log(np.maximum(.05, np.minimum(4., v)))
            P.append(cscale(v, .035))
        A = np.stack(P, axis=1)
        weights = (width / np.median(width)) ** .14
        for k in (7, 12):
            lab = kmeans(A, k, weights, search.rng, tries=3)
            for j in np.unique(lab):
                ids = np.flatnonzero(lab == j)
                if 5 <= len(ids) <= .35*n:
                    out.append(sum(o.bits[i] for i in ids))
    return list(dict.fromkeys(out))


def one_sided_regions(search, budget, max_rounds=2):
    o, n = search.o, search.n
    if budget < 49 or o.best in (0, o.full) or not search.frames:
        return
    here = o.used
    groups = group_pool(search)
    for _ in range(max_rounds):
        rem = min(o.remaining(), budget + here - o.used)
        if rem < 45:
            break
        s = o.best
        near = min(search.frames, key=lambda a:(a ^ s).bit_count())
        gr = search.frames[near]
        opts = []
        for a in groups:
            for g in (s & a, a & ~s):
                if 3 <= g.bit_count() <= rem // 3:
                    opts.append((s ^ g, g))
        opts = list(dict.fromkeys(opts))
        if len(opts) > rem // 2:
            opts = [opts[i] for i in o.rng.choice(len(opts), size=rem//2, replace=False)]
        o.query([p for p, g in opts])
        # Compare energy changes relative to the interaction scale of each region.
        ranked = []
        for t, g in opts:
            if t not in o.cache:
                continue
            ids = [i for i,b in enumerate(o.bits) if b & g]
            w = search.width[ids].sum()
            pred = gr[ids].sum() * (-1 if g & s else 1)
            key = ((o.cache[t] - o.cache[s]) + .25 * pred) / w
            ranked.append((key, t, g, ids))
        ranked.sort(key=lambda x:x[0])
        inspected = []
        for key, t, g, ids in ranked:
            rem = min(o.remaining(), budget + here - o.used)
            if rem < 10:
                break
            if len(ids)+4 > rem or any((g & p).bit_count() > .65*g.bit_count() for p in inspected):
                continue
            if len(inspected) > 2 and key > .22:
                break
            inspected.append(g)
            vals = o.query([t ^ o.bits[i] for i in ids])
            if np.any(~np.isfinite(vals)):
                break
            delta = vals - o.cache[t]
            optimal = sum(o.bits[i] for i in np.array(ids)[delta < 0])
            more = [t ^ optimal]
            ix = np.argsort(delta / np.sqrt(search.width[ids]))
            for nr in (len(ids) // 3, len(ids)*2 // 3):
                if nr:
                    more.append(t ^ sum(o.bits[i] for i in np.array(ids)[ix[:nr]]))
            o.query(more)
        if s == o.best:
            break
    search.report("one-sided regions", o.used - here, o.best.bit_count(), o.value)
