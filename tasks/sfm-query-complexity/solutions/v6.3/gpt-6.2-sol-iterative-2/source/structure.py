"""Interaction sketches and coarse minimization for budgeted SFM."""
from __future__ import annotations

import numpy as np


def cscale(x, floor=0.0, cap=4.5):
    mid = np.median(x)
    return np.clip((x - mid) / max(np.std(x), floor, 1e-15), -cap, cap)


def kmeans(X, k, weight, rng, tries=5):
    """Small weighted K-means with distance-proportional seeding."""
    n = len(X)
    best_labels, best_loss = None, np.inf
    sq = np.sum(X * X, axis=1)
    for _ in range(tries):
        ids = [rng.choice(n, p=weight / weight.sum())]
        d = np.sum((X - X[ids[0]]) ** 2, axis=1)
        for _ in range(1, k):
            p = d * weight
            if p.sum() <= 1e-15:
                break
            i = rng.choice(n, p=p / p.sum())
            ids.append(i)
            d = np.minimum(d, np.sum((X - X[i]) ** 2, axis=1))
        C = X[ids].copy()
        labels = np.full(n, -1)
        for _ in range(16):
            dst = (sq[:, None] + np.sum(C * C, axis=1)) - 2.0 * (X @ C.T)
            new_labels = np.argmin(dst, axis=1)
            loss = np.dot(weight, dst[np.arange(n), new_labels])
            if loss < best_loss:
                best_loss, best_labels = loss, new_labels
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(len(C)):
                r = labels == j
                if np.any(r):
                    C[j] = (weight[r] @ X[r]) / np.sum(weight[r])
    return best_labels


def union(groups, ids):
    return sum(groups[i] for i in ids)


def coarse(o, groups, allowance, quadratic=False, bias=None):
    """Small-dimensional structured proposals. For cuts, fit the coarse quadratic exactly."""
    k = len(groups)
    if k < 2 or allowance < 2 * k:
        return
    here = o.used
    caps = min(allowance, o.remaining())
    a = o.query(groups)
    comp = o.query([o.full ^ s for s in groups])
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(comp)):
        return
    elems = np.array([g.bit_count() for g in groups])
    signs = (a - comp) * 0.5 / np.sqrt(elems)
    orders = [
        np.argsort(signs), np.argsort(a / np.sqrt(elems)),
        np.argsort(-comp / np.sqrt(elems)),
    ]
    if bias is not None:
        orders.append(np.argsort(bias))
    masks = []
    if quadratic and k <= 18 and caps + here - o.used >= k * (k - 1) // 2 + 3:
        ii, jj = np.tril_indices(k, -1)
        v = o.query([groups[i] | groups[j] for i, j in zip(ii, jj)])
        adj = np.zeros((k, k))
        adj[ii, jj] = (v - a[ii] - a[jj])
        idx = np.arange(1 << k, dtype=np.int32)
        grid = ((idx[:, None] >> np.arange(k)) & 1).astype(float)
        loss = grid @ a + np.einsum("bi,bi->b", grid @ adj, grid)
        top = np.argsort(loss)[:5]
        masks += [union(groups, np.flatnonzero(grid[i])) for i in top]
    else:
        for r in orders:
            masks.extend(union(groups, r[:i]) for i in range(2, k - 1))
        pairs = [(i, j) for i in orders[0] for j in orders[0] if i < j]
        pairs.sort(key=lambda ij: signs[ij[0]] + signs[ij[1]])
        masks.extend(groups[i] | groups[j] for i, j in pairs[:max(3, k // 2)])
        pairs.reverse()
        masks.extend(o.full ^ (groups[i] | groups[j]) for i, j in pairs[:max(3, k // 2)])
    missing = list(dict.fromkeys(s for s in masks if s not in o.cache))
    o.query(missing[:max(0, caps + here - o.used)])
    choices = list(groups)
    if o.best not in (0, o.full):
        choices += [o.best & g for g in groups]
    for _ in range(4):
        if o.used - here >= caps:
            break
        s = o.best
        cand = [s ^ g for g in groups] + [s & ~g for g in groups] + [s | g for g in groups]
        missing = list(dict.fromkeys(x for x in cand if x not in o.cache))
        if not missing:
            break
        o.query(missing[:max(0, caps + here - o.used)])
        if s == o.best:
            break


def exact_quadratic(search):
    """Check background invariance of mixed marginal differences on random rectangles."""
    o, n, rng = search.o, search.n, search.rng
    r = []
    for _ in range(3):
        p = rng.permutation(n)
        a = sum(o.bits[i] for i in p[:n//13])
        b = sum(o.bits[i] for i in p[n//13:n//6])
        c = sum(o.bits[i] for i in p[n//6:n//2])
        r += [a, b, a | b, c, c | a, c | b, c | a | b]
    v = o.query(r).reshape(-1, 7)
    d = v[:, 2] - v[:, 0] - v[:, 1] - (v[:, 6] - v[:, 4] - v[:, 5] + v[:, 3])
    return bool(np.max(np.abs(d)) < 5e-9 * np.sum(search.width))


def modular_complement_test(search):
    """Test whether the complement contrast is additive on disjoint subsets."""
    o, n = search.o, search.n
    probes = []
    for _ in range(3):
        p = search.rng.permutation(n)
        a = sum(o.bits[i] for i in p[:n//5])
        b = sum(o.bits[i] for i in p[n//5:n//2])
        probes.extend((a,b,a|b))
    v = o.query(probes + [o.full ^ s for s in probes])
    w = v[:len(probes)] - v[len(probes):]
    resid = w.reshape(-1,3) @ np.array([1,1,-1])
    return bool(np.max(np.abs(resid)) < 1e-8 * max(1e-8, np.max(np.abs(v))))

