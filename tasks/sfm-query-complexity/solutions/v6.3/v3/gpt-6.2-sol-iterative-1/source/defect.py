"""Value-only defect coarsening and separation envelopes.

Masks are Python integers. The caller supplies a cached value function on masks.
No access to an explicit representation of the set function is needed.
"""
from __future__ import annotations

import math


def submasks(mask):
    """All submasks, with a fixed tie order."""
    out = [0]
    t = mask
    while t:
        out.append(t)
        t = (t - 1) & mask
    return out


def ceil_log2(k):
    return max(0, (k - 1).bit_length())


def coarsen_bound(k):
    """Extra queries, with singleton and empty values available."""
    return (k - 1) * (3 * ceil_log2(k) + 2)


def defect_pair(blocks, value, rng, eps=0.0):
    """Sample a pair according to its ordered mixed difference.

    The supplied order is used for this call. Returns None on zero defect.
    All block values must be cached by the caller (calls below may be free).
    """
    if len(blocks) < 2:
        return None
    zero = value(0)
    prefix = [0]
    v = [0.0]
    for B in blocks:
        prefix.append(prefix[-1] | B)
        v.append(v[-1] + (value(B) - zero))
    total = v[-1] - (value(prefix[-1]) - zero)
    if total <= eps:
        return None
    u = rng.random() * total
    # Avoid upper-endpoint rounding in the float implementation.
    u = min(u, math.nextafter(total, -math.inf))

    def phi(k):
        if k <= 1:
            return 0.0
        return v[k] - (value(prefix[k]) - zero)

    lo, hi = 1, len(blocks)
    while hi - lo > 1:
        k = (hi + lo) // 2
        if phi(k) > u:
            hi = k
        else:
            lo = k
    j = hi - 1
    residual = u - phi(j)
    B = blocks[j]
    vb = value(B)

    def psi(k):
        return (vb - value(prefix[k] | B)) + (value(prefix[k]) - zero)

    lo, hi = 0, j
    while hi - lo > 1:
        k = (hi + lo) // 2
        if psi(k) > residual:
            hi = k
        else:
            lo = k
    return blocks[hi - 1], B


def coarsen(blocks, cap, value, rng, eps=0.0):
    """Coarsen one window to completion; oversize collisions freeze both sides."""
    active = list(blocks)
    frozen = []
    for B in active:
        value(B)
    while len(active) > 1:
        rng.shuffle(active)
        edge = defect_pair(active, value, rng, eps)
        if edge is None:
            break
        A, B = edge
        active.remove(A)
        active.remove(B)
        C = A | B
        if C.bit_count() <= cap:
            active.append(C)
            value(C)
        else:
            frozen.extend(edge)
    return frozen + active


def separated_minimum(parts, value):
    """Query the lower-dimensional factors, then return their assembled minimizer."""
    s = 0
    zero = value(0)
    ideal = zero
    gap = math.inf
    for B in parts:
        # Leading with subset size selects the minimum-cardinality tied minimizer.
        rows = sorted((value(T), T.bit_count(), T) for T in submasks(B))
        best = rows[0]
        ideal += best[0] - zero
        s |= best[2]
        gap = min(gap, rows[1][0] - best[0])
    return s, ideal, gap


def finish_bound(k, cap):
    """Uncached proper nonsingleton submasks across any k-element partition.

    Counts the complete block value as well, deliberately allowing for it even
    though coarsening has already evaluated it.
    """
    cap = min(k, cap)
    full, rem = divmod(k, cap)
    return full*((1 << cap)-1-cap) + ((1 << rem)-1-rem)


def window_minor(o, sides, cap, rng, context=0, remove=False, certificate=False):
    """Run coarsening on every window and minimize the assembled envelope.

    `sides` is an ordered list of windows, each a list of distinct singleton
    masks. For removal, the argument of the minor is the set of deletions.
    """
    def transform(s):
        return (context ^ s) if remove else (context | s)

    def value(s):
        t = transform(s)
        if t in o.cache:
            return o.cache[t]
        return float(o.eval([t])[0])

    o.eval([context] + [transform(b) for win in sides for b in win])
    scale = max((abs(value(b)-value(0)) for win in sides for b in win), default=0.0)
    parts = []
    for win in sides:
        parts.extend(coarsen(win, cap, value, rng, 5e-12 * max(scale,1e-300)))
    s, lo, gap = separated_minimum(parts, value)
    score = value(s)
    W = 0
    for B in parts:
        W |= B
    if certificate or transform(W) in o.cache:
        defect = 0.0 - (value(W) - value(0))
        defect += sum(value(B)-value(0) for B in parts)
    else:
        defect = None
    return transform(s), score, parts, lo, defect, gap


def sided_round(o, base, left, right, cap, rng, certificate=False):
    """Assemble the deletion and addition optima of two window partitions."""
    D = window_minor(o,left,cap,rng,base,True,certificate)
    A = window_minor(o,right,cap,rng,base,False,certificate)
    return D,A
