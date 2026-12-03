"""Paired bases when a complement-symmetric interaction is detected."""

import numpy as np

from chains import chain, update_base


def reflect_fit(o, rng, allowance, *, richer=False):
    n = o.n
    initial_used = o.used
    if allowance < 2*n:
        return False
    order = np.argsort(rng.random(n), kind="stable")
    g1 = chain(o, order)
    g2 = chain(o, order[::-1])
    if g1 is None or g2 is None:
        return False
    a = .5*(g1 + g2)
    tol = max(1e-12, np.abs(a).sum() * 5e-10)
    masks = [o.as_mask(rng.random(n) < j) for j in (.24, .38, .52, .64, .81)]
    for key in masks:
        if abs(o.one(key) - o.one(o.full ^ key) -
                (2. * a[o.as_bool(key)].sum() - a.sum())) > tol:
            return False

    # The modular component itself is in the base polyhedron. The other
    # base from a measured chain is obtained by reflection about this point.
    V = a[:, None]
    z = a.copy()
    w = np.ones(1)
    gram_scale = max(1e-15, np.quantile(np.abs(a), .75))
    last = None
    for step in range(25):
        rem = min(o.left, allowance - (o.used - initial_used))
        priority = z
        if last is not None and np.array_equal(np.argsort(priority, kind="stable"), last):
            priority = z + gram_scale * (.01 if step < 3 else .04) * rng.normal(size=n)
        order = np.argsort(priority, kind="stable")
        poses = np.cumsum(z[order] < 0)
        k = int(poses[-1])
        if rem < n:
            if rem > 5:
                # Spend a small residual on guesses along the last greedy
                # order, rather than starting a base we cannot complete.
                counts = set(range(max(1, k - 12), min(n, k + 13), 2))
                counts |= {n//4, n//2, 3*n//4, k}
                acc = 0
                keys = []
                for i, j in enumerate(order, 1):
                    acc |= o.bits[j]
                    if i in counts:
                        keys.append(acc)
                o.eval(keys, limit=min(max(0, rem // 5), len(keys)))
            break
        v = chain(o, order)
        if v is None:
            break
        last = order
        V, w = update_base(V, w, v)
        V, w = update_base(V, w, 2*a - v)
        z = V @ w
        neg = o.as_mask(z < -gram_scale * 1e-11)
        # If the minimum along the reverse chain might be new, add that
        # single reflected prefix to the batch of primal proposals.
        chain_bits = []
        cur = 0
        for i in order:
            cur |= o.bits[i]
            chain_bits.append(cur)
        rev_key = min(chain_bits, key=lambda s: o.cache[s] - 2*a[o.as_bool(s)].sum())
        again = np.argsort(z, kind="stable")
        k = neg.bit_count()
        idx = [max(0, min(n, k + dx)) for dx in (-2, 2, -4, 4)]
        keys = [neg, o.full ^ rev_key]
        keys += [sum(o.bits[i] for i in again[:j]) for j in idx]
        if richer:
            sign_a = o.as_mask(a < 0)
            keys += [neg & sign_a, neg | sign_a]
        o.eval(keys, limit=min(len(keys), allowance - (o.used - initial_used)))
        if (o.best_val - np.minimum(z, 0).sum()) <= tol:
            break
    return True
