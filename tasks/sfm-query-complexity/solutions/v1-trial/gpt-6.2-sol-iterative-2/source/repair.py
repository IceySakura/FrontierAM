"""Restricted-neighborhood optimization around a queried incumbent."""
from __future__ import annotations

from collections import deque

import numpy as np

from mnp import project


def mincut_selection(single, interact):
    """Source-reachable vertices in a cut representing the submodular quadratic."""
    n = len(single)
    s, t = n, n + 1
    weight = np.maximum(0., -(interact + interact.T) * .5)
    unary = single - weight.sum(axis=1)
    adj = [[] for _ in range(n + 2)]

    def edge(i, j, c, d=0.):
        adj[i].append([j, len(adj[j]), c])
        adj[j].append([i, len(adj[i]) - 1, d])

    for i in range(n):
        if unary[i] < 0:
            edge(s, i, -float(unary[i]))
        elif unary[i] > 0:
            edge(i, t, float(unary[i]))
        for j in range(i):
            if weight[i, j] > 0:
                w = float(weight[i, j])
                edge(i, j, w, w)

    tol = 5e-12 * max(1., np.max(np.abs(single)))
    while True:
        lev = [-1] * (n + 2)
        lev[s] = 0
        que = deque([s])
        while que:
            i = que.popleft()
            for j, _, v in adj[i]:
                if v > tol and lev[j] < 0:
                    lev[j] = lev[i] + 1
                    que.append(j)
        if lev[t] < 0:
            return [j for j in range(n) if lev[j] >= 0]
        nxt = [0] * (n + 2)

        def send(i, mass):
            if i == t:
                return mass
            while nxt[i] < len(adj[i]):
                a = adj[i][nxt[i]]
                j, rev, v = a
                if lev[j] == lev[i] + 1 and v > tol:
                    push = send(j, min(v, mass))
                    if push > tol:
                        a[2] -= push
                        adj[j][rev][2] += push
                        return push
                nxt[i] += 1
            return 0.

        while send(s, np.inf) > tol:
            pass


def quadratic_restrict(o, s, free, maxq):
    k = len(free)
    if k < 2 or maxq < 3 + k * (k + 1) // 2:
        return
    bits = [o.bits[i] for i in free]
    base = s & ~sum(bits)
    single_v = o.query([base] + [base | b for b in bits])
    if np.any(~np.isfinite(single_v)):
        return
    q = np.zeros((k, k))
    ii, jj = np.tril_indices(k, -1)
    v = o.query([base | bits[i] | bits[j] for i, j in zip(ii, jj)])
    if not np.all(np.isfinite(v)):
        return
    q[ii, jj] = v - single_v[1:][ii] - single_v[1:][jj] + single_v[0]
    sel = mincut_selection(single_v[1:] - single_v[0], q)
    o.query([base | sum(bits[i] for i in sel)])


def restricted_chains(o, s, free, ordering, widths, q):
    if len(free) < 2:
        return
    bits = [o.bits[i] for i in free]
    base = s & ~sum(bits)
    used = o.used
    G, lam = [], None
    k = len(bits)
    scales = widths ** .43
    start = np.argsort(ordering, kind="stable")
    rank = start
    seen = set()
    while o.used - used + k + 2 <= q and len(G) < 10:
        key = tuple(rank)
        if key in seen:
            rank = np.argsort(y / scales ** 2 + o.rng.random(k) * np.std(y / scales ** 2) * .03)
            key = tuple(rank)
            if key in seen:
                break
        seen.add(key)
        pref = [base]
        for j in rank:
            pref.append(pref[-1] | bits[j])
        v = o.query(pref)
        if np.any(~np.isfinite(v)):
            return
        g = np.empty(k)
        g[rank] = np.diff(v)
        G.append(g)
        lam = project(G, 1. / scales, lam)
        y = lam @ np.array(G)
        s1 = base | sum(bits[i] for i in np.flatnonzero(y < 0))
        o.query([s1])
        if o.value <= v[0] + np.minimum(y, 0).sum() + 1e-10 * max(1, abs(o.value)):
            break
        rank = np.argsort(y / scales ** 2, kind="stable")


def flip_groups(search, s, gradients, budget):
    o, n = search.o, search.n
    m = o.mask(s)
    w = search.width
    g = gradients
    proposals = []
    bands = []
    for f in (np.log(w), (search.low / w)):
        for a in np.array_split(np.argsort(f), 7):
            if len(a):
                bands.append(a)
    for side in (True, False):
        pool = np.flatnonzero(m == side)
        d = -1. if side else 1.
        for f in (d * g, d * g / w ** .65, d * g / w):
            cand = pool[np.argsort(f[pool])]
            for k in (3, 6, 10, int(.09*n), int(.16*n), int(.27*n), int(.37*n)):
                if 2 <= k <= len(cand):
                    proposals.append(s ^ sum(o.bits[i] for i in cand[:k]))
        for a in bands:
            pool = a[m[a] == side]
            if len(pool) >= 2:
                proposals.append(s ^ sum(o.bits[i] for i in pool))
    # Deduplicate so the allowance covers distinct candidates, then rank large groups as rescue moves.
    proposals = list(dict.fromkeys(x for x in proposals if x not in o.cache))
    if len(proposals) > budget:
        perm = o.rng.permutation(len(proposals))
        proposals = [proposals[i] for i in perm[:budget]]
    o.query(proposals)
    return [a for a in proposals if a in o.cache]


def break_barrier(search, s, guesses, budget):
    o, n = search.o, search.n
    old = o.used
    for turn in (False, True):
        # The best wide move on this side may itself be uphill. Re-optimize
        # within it from the opposite side of the barrier.
        cand = [z for z in guesses if (((z | s) == s) if turn else ((z | s) == z)) and
                3 <= (z ^ s).bit_count() <= .36 * n]
        cand.sort(key=lambda s2: (o.cache[s2] - o.cache[s]) /
                  np.sqrt((s ^ s2).bit_count()))
        selected = cand[:1] if budget < .40 * n else cand[:2]
        for z in selected:
            ids = [i for i,b in enumerate(o.bits) if b & (s ^ z)]
            if len(ids) + 1 > budget - (o.used - old):
                continue
            vals = o.query([z ^ o.bits[i] for i in ids])
            good = [i for i,v in zip(ids, vals) if v < o.cache[z]]
            o.query([z ^ sum(o.bits[i] for i in good)])


def uncross(search, allowance, levels=2):
    """Check lattice combinations of elite, meaningfully different oracle answers."""
    o, n = search.o, search.n
    spent = o.used
    for _ in range(levels):
        s = o.best
        rem = min(allowance + spent - o.used, o.remaining())
        if rem <= 5:
            break
        elites = [s] if s not in (0, o.full) else []
        cover = max(4, n // 19)
        for z in sorted(o.cache, key=o.cache.__getitem__):
            if not .12*n <= z.bit_count() <= .88*n:
                continue
            if any((z ^ a).bit_count() < cover for a in elites):
                continue
            elites.append(z)
            if len(elites) >= 13:
                break
        if len(elites) <= 1:
            break
        wants = []
        for b in elites[1:]:
            wants += [elites[0] & b, elites[0] | b]
        for i in range(1, min(len(elites), 7)):
            for j in range(i + 1, min(len(elites), 9)):
                a, b = elites[i], elites[j]
                wants += [a & b, a | b]
        # Level sets of the average membership vector combine more than two proposals.
        signals = np.array([o.mask(a) for a in elites[:9]])
        for k in (len(signals), len(signals)-1, 2, 3, len(signals)//2):
            if 1 < k < len(signals):
                wants.append(o.from_mask(np.count_nonzero(signals, axis=0) >= k))
        wants = list(dict.fromkeys(x for x in wants if x not in o.cache))
        o.query(wants[:rem])
        if o.best == s:
            break


def refine(search, allowance, thorough=True):
    o, n = search.o, search.n
    here = o.used
    if o.best in (0, o.full) or allowance < max(32, n // 4):
        return
    cap = min(o.budget, here + allowance)
    if allowance >= max(80, n // 2):
        uncross(search, min(n // 6, allowance // 5))
    # Budgets in inner routines count fresh requests, including any base query.
    for tt in range(3 if thorough else 1):
        s = o.best
        rem = cap - o.used
        if rem < 24 or s in (0, o.full):
            break
        if s in search.frames:
            g = search.frames[s]
        elif rem > n + n // 4:
            g = search.frame(s)
        else:
            opts = [a for a,g in search.frames.items() if np.all(np.isfinite(g))]
            if opts:
                z = min(opts, key=lambda a: (a ^ s).bit_count())
                g = search.frames[z]
            else:
                g = search.mid
        if np.any(~np.isfinite(g)):
            return
        last = o.best
        rem = cap - o.used
        if rem < 12:
            break
        cand = flip_groups(search, last, g, min(rem // 2, max(26, n // 4)))
        if o.best != last:
            continue
        rem = cap - o.used
        if rem <= 38:
            break
        w = np.maximum(search.width, 1e-12)
        signed = g * np.where(o.mask(last), -1, 1)
        if search.quadratic and rem > 76:
            k = min(45, int(np.sqrt(2.0 * (rem * .9 - 4))) - 1)
            ranks = [np.argsort(signed), np.argsort(signed / w ** .65)]
            free = list(dict.fromkeys([i for pair in zip(*ranks) for i in pair]))[:k]
            quadratic_restrict(o, last, free, min(rem, 3 + k * (k + 1) // 2))
        else:
            break_barrier(search, last, cand, min(n // 2, rem // 2))
            if o.best == last:
                rem = cap - o.used
                k = min(n // 4, max(6, rem // 4))
                rank = np.argsort(signed / w ** .5)
                free = rank[:k]
                restricted_chains(o, last, free, g[free], w[free], rem)
        search.report("restricted", tt, o.used - here, o.best.bit_count(), o.value)
        if o.best == last:
            break


def finish(search):
    """Spend unused queries on small, same-direction neighborhoods."""
    o, n = search.o, search.n
    if o.remaining() < 10 or o.best in (0, o.full):
        return
    if not search.frames or not hasattr(search, "width"):
        return
    for turn in range(3):
        s = o.best
        rem = o.remaining()
        if rem < 8:
            return
        known = [(a, g) for a, g in search.frames.items() if np.all(np.isfinite(g))]
        if not known:
            return
        near, grad = min(known, key=lambda pair: (pair[0] ^ s).bit_count())
        w = search.width
        inside = o.mask(s)
        v = grad * np.where(inside, -1, 1)
        for i, b in enumerate(o.bits):
            if (s ^ b) in o.cache:
                v[i] = o.cache[s ^ b] - o.cache[s]
        z = v / w ** 0.56
        d = np.median(w) ** 0.44
        if rem >= 40 and turn == 0:
            small = min(25, int(np.sqrt(2 * (rem * .63 - 4))) - 1)
            r1, r2 = np.argsort(v), np.argsort(z)
            free = list(dict.fromkeys(i for pair in zip(r1, r2) for i in pair))[:small]
            quadratic_restrict(o, s, free, rem)
            if o.best != s:
                continue
        pool = []
        for flag in (False, True):
            ids = np.flatnonzero(inside == flag)
            cand = list(dict.fromkeys(
                list(ids[np.argsort(z[ids])][:13]) + list(ids[np.argsort(v[ids])][:11])))
            for i in cand:
                for j in cand:
                    if i >= j:
                        continue
                    ss = s ^ o.bits[i] ^ o.bits[j]
                    if ss in o.cache:
                        continue
                    relative = abs(np.log(w[i] / w[j]))
                    merit = z[i] + z[j] + .006 * d * relative
                    pool.append((merit, ss))
        pool.sort()
        m = min(o.remaining(), n // 2, len(pool))
        o.query([p for _, p in pool[:m]])
        if o.best != s:
            search.polish(o.remaining())
        else:
            break
