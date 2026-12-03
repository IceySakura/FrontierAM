"""Threshold and monotone moves from contextual marginal measurements."""
from __future__ import annotations

import numpy as np

from mnp import optimize
from partition import directed_repair
from repair import refine
from structure import cscale


def smooth_center(x, logw):
    """Moving median in order of the endpoint interaction scale."""
    n = len(x)
    size = max(13, n // 9)
    i = np.argsort(logw)
    z = np.empty(n)
    start = np.clip(np.arange(n) - size // 2, 0, n - size)
    windows = np.lib.stride_tricks.sliding_window_view(x[i], size)
    z[i] = np.median(windows[start], axis=1)
    return z


def balanced_mask(search, prob, blocks=12):
    n, o, rng = search.n, search.o, search.rng
    if np.isscalar(prob):
        prob = np.full(n, prob)
    order = np.argsort(search.width)
    x = np.zeros(n, dtype=bool)
    for ids in np.array_split(order, blocks):
        rates = prob[ids]
        count = min(len(ids), max(0, int(round(rates.sum()))))
        if count:
            count = min(count, np.count_nonzero(rates > 0))
            x[rng.choice(ids, size=count, replace=False, p=rates / rates.sum())] = True
    return o.from_mask(x)


def random_envelope(search):
    n, o, rng = search.n, search.o, search.rng
    p = np.array([.12, .23, .35, .46, .58, .7, .82, .91])
    sets = []
    for _ in range(3):
        order = rng.permutation(n)
        pref = [0]
        for i in order:
            pref.append(pref[-1] | o.bits[i])
        sets.extend(pref[int(round(pi * n))] for pi in p)
    costs = o.query(sets).reshape(-1, len(p)).mean(axis=0)
    return p[np.argmax(costs)], costs / sum(search.width)


def conditional_moves(search, anchor, grad, count=8, dim_type="nonlinear", old=None):
    o, n = search.o, search.n
    g, w = grad, search.width
    logd = np.log(w)
    x = o.mask(anchor)
    add = o.from_mask(~x & (g < 0))
    drop = o.from_mask(x & (g > 0))
    o.query([anchor | add, anchor ^ drop, anchor ^ (add | drop)])
    res = np.clip((search.low - g) / w, 1e-6, 1. - 1e-6)
    raw = g / w
    base = search.mid / w
    orders = [raw, g / w ** .48, raw - .34 * base, raw + .55 * base]
    if dim_type == "hyper":
        center = res - smooth_center(res, logd)
        orders += [-res, -center, -res + .30 * base, -center + .38 * base,
                   -res + .16 * base, -center + .18 * base]
        if old is not None:
            rz = np.clip((search.low - old) / w, 1e-6, 1. - 1e-6)
            merged = (.55 * cscale(res - smooth_center(res, logd), .03) +
                      .45 * cscale(rz - smooth_center(rz, logd), .03))
            orders.append(-merged + .26 * cscale(base, .03))
        fields = orders[4:]
    else:
        # Estimated break-even density in a homogeneous coverage model.
        trade = np.clip(search.low / w, 1e-6, 1. - 1e-6)
        p_turn = np.log1p(-trade) / np.log1p(-res)
        orders += [p_turn, p_turn * w ** -.12, raw - smooth_center(raw, logd) * .55]
        fields = [p_turn, raw, raw - .34 * base]
    here = o.used
    search.scan(orders, grid=count, lo=.13, hi=.87, extra=(-4, 4))
    prob = max(.2, min(.8, np.mean(x)))
    selected = []
    for field in fields:
        j = np.argsort(field, kind="stable")
        for p in (.41, .50, .59, prob):
            selected.append(sum(o.bits[i] for i in j[:int(round(p * n))]))
    o.query(selected)
    search.report("responses", dim_type, o.used - here, anchor.bit_count(), round(o.cache[anchor], 7),
                  "move", (add.bit_count(), drop.bit_count()), "best", o.best.bit_count(),
                  round(o.value, 7))
    return fields, selected


def best_context(search, candidates, exclude=(), novelty=0.0):
    o, n = search.o, search.n
    choices = [s for s in candidates if s in o.cache and .16 * n <= s.bit_count() <= .84 * n]
    if not choices:
        return search.best_interior(.15)
    scale = sum(search.width)

    def objective(s):
        bias = min((a ^ s).bit_count() / n for a in exclude) if exclude else 0.
        r = s.bit_count() / n
        return (o.cache[s] / scale) / max(.13, r * (1. - r)) - novelty * bias

    return min(choices, key=objective)


def hyper_dynamics(search):
    o, n = search.o, search.n
    a = search.mid / search.width
    sign = o.from_mask(a < 0.)
    o.query([sign, o.full ^ sign])
    s = sign
    first = search.frame(s)
    if np.any(~np.isfinite(first)):
        return
    _, opts = conditional_moves(search, s, first, count=6, dim_type="hyper")
    for phase in range(2 if o.budget < 8 * n else 5):
        if o.remaining() < n + max(45, n // 3):
            break
        cand = best_context(search, opts + [o.best], [sign, s],
                            novelty=.035 if phase == 0 else .01)
        if phase == 0 and (o.best ^ sign).bit_count() < .09 * n:
            # Deliberately look outside an unchanged modular-sign basin.
            alt = [b for b in opts if (b ^ sign).bit_count() >= .15 * n]
            if alt:
                cand = best_context(search, alt, [s])
        if cand in search.frames or cand in (0, o.full):
            break
        s = cand
        before = o.value
        g = search.frame(s)
        if np.any(~np.isfinite(g)):
            break
        _, opts = conditional_moves(search, s, g, count=6, dim_type="hyper", old=first)
        if o.budget >= 8 * n and phase >= 2 and o.value >= before - .0003 * sum(search.width):
            break
        opts.append(o.best)
    if o.remaining() >= n + max(50, n // 2):
        f = search.base_scores[0]
        if o.value < o.cache[sign] - .003 * sum(search.width):
            f = f + .55 * np.std(f) * (1 - 2 * o.mask(o.best))
        optimize(o, f, o.remaining() - int(.9 * n), search.width)
    directed_repair(search, 2)
    search.polish(o.remaining())


def nonsym_dynamics(search):
    o, n = search.o, search.n
    peak, env = random_envelope(search)
    search.report("envelope", peak, np.round(env, 5))
    if env[1] < 1.04 * env[5]:
        optimize(o, search.base_scores[0], o.remaining() - n // 2, search.width)
        search.polish(o.remaining())
        return
    rel = -search.high / search.width
    _, freq = np.unique(np.round(rel, 7), return_counts=True)
    sharp = np.max(freq) >= .14 * n
    search.scan(search.base_scores, grid=8, lo=.14, hi=.86)
    if o.budget >= 8 * n:
        s = o.from_mask(search.mid < 0.)
        if not .13 * n <= s.bit_count() <= .87 * n:
            s = balanced_mask(search, peak)
    else:
        s = balanced_mask(search, np.clip(peak - .03, .22, .65))
    if s in (0, o.full):
        s = balanced_mask(search, .38)
    g = search.frame(s)
    if np.any(~np.isfinite(g)):
        return
    _, opts = conditional_moves(search, s, g, count=7)
    max_stars = 2 if o.budget < 8 * n else 3
    for _ in range(max_stars - 1):
        if o.remaining() < n + n // 2:
            break
        nxt = best_context(search, opts + [o.best, search.best_interior(.16)], [s])
        if o.value >= 0 or (nxt ^ s).bit_count() < max(5, .07 * n):
            ss = [a for a in opts if (s ^ a).bit_count() > .1 * n]
            if ss:
                nxt = best_context(search, ss, [s], novelty=.025)
        if nxt in search.frames or nxt in (0, o.full):
            break
        s = nxt
        g = search.frame(s)
        if np.any(~np.isfinite(g)):
            break
        _, opts = conditional_moves(search, s, g, count=6)
    if not sharp and o.best not in (0, o.full) and o.budget >= 8 * n:
        refine(search, min(o.remaining() - n // 2, 2 * n), thorough=True)
    if o.remaining() >= n + n // 2:
        f = search.base_scores[0]
        if o.best != 0:
            f = f + .68 * np.std(f) * (1 - 2 * o.mask(o.best))
        optimize(o, f, o.remaining() - n // 2, search.width)
    directed_repair(search, 2)
    search.polish(o.remaining())
    if not sharp and o.remaining() >= max(40, n // 4) and o.best not in (0, o.full):
        refine(search, min(o.remaining(), n), thorough=False)
        search.polish(o.remaining())
    if o.remaining() >= n // 3 and o.value >= -.002 * np.sum(search.width):
        from saturation import rescue

        rescue(search)
