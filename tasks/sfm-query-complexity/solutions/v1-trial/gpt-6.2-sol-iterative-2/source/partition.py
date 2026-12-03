"""Use oracle-checked partitions to generate collective moves."""
from __future__ import annotations

import numpy as np

from mnp import chain, optimize, project
from repair import refine
from structure import coarse


def to_groups(o, order, cuts):
    div = [0] + sorted(set(c for c in cuts if 0 < c < o.n)) + [o.n]
    return [sum(o.bits[i] for i in order[a:b]) for a, b in zip(div, div[1:])]


def gap_cuts(v, howmany, minsize):
    dif = np.diff(v)
    cuts = []
    for j in np.argsort(dif)[::-1]:
        j = int(j) + 1
        if min(j, len(v)-j) < minsize or any(abs(c-j) < minsize for c in cuts):
            continue
        cuts.append(j)
        if len(cuts) >= howmany:
            break
    return cuts


def scale_groups(o, logd, target=None, mingap=.07):
    order = np.argsort(logd)
    if target is not None:
        cuts = gap_cuts(logd[order], target - 1, max(4, o.n // 25))
    else:
        z = logd[order]
        cuts = [k for k in gap_cuts(z, 13, max(4, o.n // 25))
                if z[k] - z[k-1] >= max(mingap, np.max(np.diff(z)) * .22)]
    return to_groups(o, order, cuts)


def minimize_coarse(search, groups, allowance, seed=None):
    """Tiny MNP problem on the contracted ground set; evaluate greedy group moves too."""
    o = search.o
    k = len(groups)
    used0 = o.used
    if k == 1 or allowance < 2 * k:
        return
    single = o.query(groups)
    comp = o.query([o.full ^ s for s in groups])
    if np.any(~np.isfinite(single)) or np.any(~np.isfinite(comp)):
        return
    width = np.maximum(single + comp, .01 * np.median(single + comp) + 1e-14)
    d = width / max(1e-10, np.median(width))
    if seed is None:
        order = np.argsort((single - comp) / d ** .5)
    else:
        order = np.argsort(single / d ** .5 - 2 * np.std(single / d ** .5) *
                           np.array([(seed & p).bit_count() / p.bit_count() for p in groups]))
    lam = None
    G = []
    last = set()
    while o.used - used0 <= allowance - k - 4 and len(G) < 7:
        key = tuple(order)
        if key in last:
            break
        last.add(key)
        pref = [0]
        for i in order:
            pref.append(pref[-1] | groups[i])
        v = o.query(pref)
        if np.any(~np.isfinite(v)):
            return
        g = np.empty(k)
        g[order] = np.diff(v)
        G.append(g)
        lam = project(G, 1. / d ** .5, lam)
        y = lam @ np.array(G)
        o.query([sum(p for p, s in zip(groups, y) if s < 0.)])
        if np.minimum(y, 0).sum() >= o.value - 1e-10:
            break
        order = np.argsort(y / d)
    if o.used - used0 <= allowance - k:
        o.query([o.best ^ p for p in groups])


def report(search, *args):
    # Debug is injected by the caller; the oracle sees only requests.
    if hasattr(search, "report"):
        search.report(*args)


def directed_repair(search, count=3, partition=None):
    o, n = search.o, search.n
    for _ in range(count):
        s = o.best
        if o.remaining() < n + 16 or s in (0, o.full) or s in search.frames:
            break
        g = search.frame(s)
        if np.any(~np.isfinite(g)):
            break
        x = o.mask(s)
        a = o.from_mask(~x & (g < 0.0))
        b = o.from_mask(x & (g > 0.0))
        o.query([s | a, s ^ b, s ^ (a | b)])
        report(search, "local", s.bit_count(), a.bit_count(), b.bit_count(), o.used, o.value)
        if o.best == s:
            break
    if partition is not None and o.best not in (0, o.full):
        s = o.best
        masks = []
        for p in partition:
            if s & p:
                masks.append(s & ~p)
            if s & p != p:
                masks.append(s | p)
        o.query(masks)


def polarity_probe(search, groups, anchor, g):
    o, n = search.o, search.n
    r = (search.mid - g) / search.width
    a = search.mid / search.width
    x = o.mask(anchor)
    blocks = [o.mask(p) for p in groups]
    center = r.copy()
    for p in blocks:
        center[p] -= np.median(r[p])
    scores = [-r + t * a for t in (0., .25, .55, .85, 1.25, 1.8)]
    scores += [-center + t * a for t in (0., .30, .65)]
    ones = [o.from_mask(z < 0.) for z in scores]
    o.query(ones)
    search.scan(scores[::2], grid=8, lo=.24, hi=.76, extra=(-4, 4))
    out = []
    for idx, block in enumerate(blocks):
        ids = np.flatnonzero(block)
        if len(ids) <= 5:
            out.append(groups[idx])
            continue
        b = r[ids]
        gap = np.diff(np.sort(b))
        minimal = max(2, len(ids) // 5)
        j = minimal + int(np.argmax(gap[minimal-1:len(ids)-minimal])) - 1
        border = (np.sort(b)[j] + np.sort(b)[j+1]) * .5
        part = ids[b > border]
        if not len(part) or len(part) == len(ids):
            out.append(groups[idx])
            continue
        p = sum(o.bits[i] for i in part)
        out.extend((p, groups[idx] ^ p))
    report(search, "polarity", anchor.bit_count(), round(o.cache[anchor], 6), o.used,
           round(o.value, 6), "r scales",
           [(round(np.ptp(r[b]), 3), round(np.mean(x[b]), 3)) for b in blocks])
    return out


def cut_polarity(search):
    o, n = search.o, search.n
    groups = scale_groups(o, np.log(search.width))
    if not 3 <= len(groups) <= 12:
        groups = scale_groups(o, np.log(search.width), 7)
    a = search.mid / search.width
    s = o.from_mask(a < 0)
    g = search.frame(s)
    if np.any(~np.isfinite(g)):
        return
    small = polarity_probe(search, groups, s, g)
    k = len(small)
    if search.quadratic and k <= 18 and o.remaining() > k * (k + 3) // 2 + n // 2:
        coarse(o, small, k * (k + 3) // 2 + 12, quadratic=True)
    else:
        minimize_coarse(search, small, min(85, n // 3), seed=o.best)
    if o.remaining() >= 2 * n and (o.value < 0 or o.remaining() >= 3 * n):
        if o.value < 0:
            s = o.best
        else:
            s = o.from_mask((search.mid - g) / search.width > 0.)
        if s not in search.frames:
            g = search.frame(s)
            if np.any(~np.isfinite(g)):
                return
            small = polarity_probe(search, groups, s, g)
    directed_repair(search, 1, small)
    if o.budget >= 8 * n and o.best not in (0, o.full) and o.value < -.001 * np.sum(search.width):
        refine(search, min(o.remaining() - n // 2, 3 * n), thorough=True)
    if o.remaining() >= n + n // 2:
        if o.value < -.008 * np.sum(search.width):
            score = search.base_scores[0]
            score = score + np.std(score) * (1. - 2 * o.mask(o.best))
        else:
            score = search.base_scores[0]
        optimize(o, score, o.remaining() - n // 2, search.width)
    search.polish(o.remaining())
    if o.remaining() > 50 and o.best not in (0, o.full):
        refine(search, o.remaining(), thorough=False)
    report(search, "best counts", [(p & o.best).bit_count() for p in groups])
